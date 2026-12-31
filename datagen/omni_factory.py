"""M2X 12-Domain "Tout Minecraft 1.21.11" Omni Data Factory (`datagen/omni_factory.py`).

Cures dataset imbalance (previously 40.27% `stone_pickaxe`, 0.00% `stronghold`) by generating
balanced, multi-turn, Decontam-N zero-leak, dual-parser verified (`dsl/parse.py` + persistent
`node dsl/parse.js`) episodes across 12 Minecraft 1.21.11 domains with:

  - Pinned `<mem v=1 ...>` header (DAG/LOC/EYES/STORE/INV/GEAR/RISK/FAIL, strictly < 600 tok)
  - Reset-curriculum snapshots (periodic history wipe leaving only `<mem>` + `<obs>` + tail)
  - Compact grounded `<think>` (`inv:... | hand:... | need:... | stn:... | thr:... | plan:...`,
    strictly < 40 tok, matching `<obs>` inventory verbatim)
  - 70% FR / 20% EN / 10% CS natural language diversity
  - ~30% fault-injection recovery across domains 1-11 (failed injected turns recorded in
    `masked_spans` and excluded from `assistant_spans` -> loss = -100, followed by grounded pivot)
  - Companion `contrastive_pairs.jsonl` with minimal-flip A/B pairs across all 6 flip types
    (`give`, `place`, `tool_tier`, `station`, `authority`, `anti_loop`) in contrastive shard
    `720000..749999`
  - 100% `sim/data/mc.json`-grounded 1.21.11 encyclopedia turns
  - Hard CI verification gates:
      * Decontam-N `assert_zero_leak()` on 100% of rows & raw JSONL lines
      * Dual parser parity: `dsl/parse.py` AND persistent `node dsl/parse.js` (0.000% invalid)
      * `stone_pickaxe` craft share <= 8% of total crafts
      * 0 fabricated `<obs>` inside assistant turns
      * 0 `<say>` after `<act>` / `<q>`

CLI:
    sim/.venv/Scripts/python.exe datagen/omni_factory.py \
        --count 5000 --out data/omni_pilot_5k --workers 4 --seed-start 2000000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
DSL_DIR = ROOT / "dsl"
MC_JSON_PATH = ROOT / "sim" / "data" / "mc.json"

for _p in (str(ROOT), str(DSL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse as dsl_parse  # noqa: E402
from lumen.decontam_69 import (  # noqa: E402
    OMNI_SAFE_SEED_RANGE,
    PAIRED_SAFE_SEED_RANGE,
    SAFE_TRAIN_PLAYERS,
    assert_zero_leak,
    is_any_safe_train_seed,
    is_safe_train_seed,
)

# ---------------------------------------------------------------------------
# 1. Domain Registry, Language Schedule & Dynamic DSL Verb Probing
# ---------------------------------------------------------------------------

DOMAIN_SPECS: Tuple[Tuple[str, float], ...] = (
    ("d01_progression_mining", 0.10),
    ("d02_full_nether", 0.12),
    ("d03_stronghold_end", 0.12),
    ("d04_survival_farming", 0.08),
    ("d05_villages_trading", 0.07),
    ("d06_enchanting_alchemy", 0.08),
    ("d07_combat_bosses", 0.09),
    ("d08_building_logistics", 0.07),
    ("d09_redstone_automation", 0.06),
    ("d10_exploration_nav", 0.06),
    ("d11_social_security", 0.05),
    ("d12_fault_contrastive_encyclopedia", 0.10),
)

DOMAIN_NAMES: Tuple[str, ...] = tuple(name for name, _ in DOMAIN_SPECS)
DOMAIN_WEIGHTS: Dict[str, float] = dict(DOMAIN_SPECS)
assert abs(sum(DOMAIN_WEIGHTS.values()) - 1.0) < 1e-9, "Domain weights must sum to 1.0"

# Exact 70% FR / 20% EN / 10% CS schedule
LANG_SCHEDULE: Tuple[str, ...] = (
    "fr", "fr", "fr", "fr", "fr", "fr", "fr", "en", "en", "cs",
)

CONTRASTIVE_FLIP_TYPES: Tuple[str, ...] = (
    "give",
    "place",
    "tool_tier",
    "station",
    "authority",
    "anti_loop",
)

STONE_PICKAXE_MAX_SHARE: float = 0.08
MAX_MEM_TOKENS: int = 600
MAX_THINK_TOKENS: int = 40

_MODEL_PREFIXES: Tuple[str, ...] = (
    "<think>", "<meta>", "<say>", "<say @", "<q>", "<act>", "<eot>",
)
_TOK_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")

# Dynamic probe for upcoming DSL v3.1 verbs (`throw`, `barter`).
# Automatically uses them once Engineer 1 lands them in `dsl/catalog.json`,
# while staying 100% dual-parser valid right now via canonical verbs.


def _probe_verb(candidates: Sequence[str], fallback: str) -> str:
    for cand in candidates:
        res = dsl_parse.parse_segment(f"<act> {cand} expect: ok in 10s")
        if res.get("ok"):
            return cand
    return fallback


EYE_THROW_CMD: str = _probe_verb(
    ("throw ender_eye", "throw item=ender_eye"),
    "use ender_eye",
)
PIGLIN_BARTER_CMD_FMT: str = (
    "barter #piglin gold_ingot n={n}"
    if dsl_parse.parse_segment("<act> barter #piglin gold_ingot n=1 expect: ok in 15s").get("ok")
    else (
        "barter gold_ingot n={n}"
        if dsl_parse.parse_segment("<act> barter gold_ingot n=1 expect: ok in 15s").get("ok")
        else "give #piglin gold_ingot n={n}"
    )
)

# ---------------------------------------------------------------------------
# 2. Grounded Minecraft 1.21.11 Knowledge Base (`sim/data/mc.json`, read-only)
# ---------------------------------------------------------------------------

_FR_LABELS: Dict[str, str] = {
    "oak_log": "bois de chene",
    "spruce_log": "bois de sapin",
    "birch_log": "bois de bouleau",
    "oak_planks": "planches de chene",
    "cobblestone": "pierre",
    "iron_ore": "minerai de fer",
    "raw_iron": "fer brut",
    "iron_ingot": "lingots de fer",
    "gold_ingot": "lingots d'or",
    "diamond": "diamants",
    "emerald": "emeraudes",
    "coal": "charbon",
    "lapis_lazuli": "lapis",
    "redstone": "redstone",
    "obsidian": "obsidienne",
    "ancient_debris": "debris antiques",
    "netherite_scrap": "fragments de netherite",
    "netherite_ingot": "lingot de netherite",
    "wooden_pickaxe": "pioche en bois",
    "stone_pickaxe": "pioche en pierre",
    "iron_pickaxe": "pioche en fer",
    "diamond_pickaxe": "pioche en diamant",
    "netherite_pickaxe": "pioche en netherite",
    "iron_sword": "epee en fer",
    "diamond_sword": "epee en diamant",
    "shield": "bouclier",
    "bow": "arc",
    "arrow": "fleches",
    "mace": "masse",
    "trident": "trident",
    "elytra": "elytres",
    "firework_rocket": "fusees",
    "ender_pearl": "perles de l'Ender",
    "ender_eye": "yeux de l'Ender",
    "blaze_rod": "batons de Blaze",
    "blaze_powder": "poudre de Blaze",
    "shulker_shell": "carapaces de Shulker",
    "shulker_box": "boite de Shulker",
    "golden_boots": "bottes en or",
    "golden_helmet": "casque en or",
    "flint_and_steel": "briquet",
    "water_bucket": "seau d'eau",
    "lava_bucket": "seau de lave",
    "bucket": "seau",
    "crafting_table": "etabli",
    "furnace": "four",
    "blast_furnace": "haut-fourneau",
    "smoker": "fumoir",
    "enchanting_table": "table d'enchantement",
    "bookshelf": "bibliotheque",
    "anvil": "enclume",
    "brewing_stand": "alambic",
    "smithing_table": "table de forgeron",
    "crafter": "fabricateur",
    "observer": "observateur",
    "hopper": "entonnoir",
    "comparator": "comparateur",
    "repeater": "repeteur",
    "piston": "piston",
    "sticky_piston": "piston collant",
    "lever": "levier",
    "rail": "rails",
    "powered_rail": "rails propulseurs",
    "minecart": "wagonnet",
    "oak_boat": "bateau en chene",
    "white_bed": "lit",
    "bread": "pain",
    "cooked_beef": "steak cuit",
    "cooked_porkchop": "porc cuit",
    "cooked_salmon": "saumon cuit",
    "baked_potato": "patate cuite",
    "wheat": "ble",
    "carrot": "carottes",
    "potato": "patates",
    "sugar_cane": "canne a sucre",
    "pumpkin": "citrouille",
    "torch": "torches",
    "chest": "coffre",
    "wind_charge": "charge de vent",
    "breeze_rod": "baton de Breeze",
    "heavy_core": "noyau lourd",
}


def fr_label(item: str) -> str:
    return _FR_LABELS.get(item, item.replace("_", " "))


class MCKnowledge:
    """Read-only factual knowledge index loaded directly from `sim/data/mc.json`."""

    def __init__(self, path: Path = MC_JSON_PATH) -> None:
        raw = json.loads(path.read_text(encoding="utf-8"))
        self.version: str = str(raw.get("version", "1.21.11"))
        self.blocks: Dict[str, Dict[str, Any]] = {
            b["name"]: b for b in raw.get("blocks", []) if isinstance(b, dict) and "name" in b
        }
        self.recipes_by_out: Dict[str, List[Dict[str, Any]]] = {}
        for r in raw.get("recipes", []):
            self.recipes_by_out.setdefault(r["out"], []).append(r)
        self.smelt: Dict[str, Tuple[str, bool, bool]] = {
            s[0]: (s[1], bool(s[2]), bool(s[3])) for s in raw.get("smelt", [])
        }
        self.fuel: Dict[str, float] = {f[0]: float(f[1]) for f in raw.get("fuel", [])}
        self.food: Dict[str, Tuple[float, float]] = {
            f[0]: (float(f[1]), float(f[2])) for f in raw.get("food", [])
        }
        self.weapons: Dict[str, Tuple[float, float]] = {
            w[0]: (float(w[1]), float(w[2])) for w in raw.get("weapons", [])
        }
        self.armor: Dict[str, Tuple[int, int]] = {
            a[0]: (int(a[1]), int(a[2])) for a in raw.get("armor", [])
        }
        self.mobs: Dict[str, List[Any]] = {m[0]: m for m in raw.get("mobs", [])}
        self.farm: Dict[str, Any] = dict(raw.get("farm", {}))

    def best_recipe(self, out_item: str) -> Optional[Dict[str, Any]]:
        cands = self.recipes_by_out.get(out_item)
        if not cands:
            return None
        def _score(r: Dict[str, Any]) -> Tuple[int, int]:
            ins = [k for k, _ in r["in"]]
            pref = 0
            if any(x in ("oak_planks", "oak_log", "cobblestone", "iron_ingot") for x in ins):
                pref -= 2
            if any("cherry" in x or "warped" in x or "crimson" in x or "deepslate" in x for x in ins):
                pref += 2
            return (pref, len(ins))
        return min(cands, key=_score)

    def min_pickaxe(self, block_name: str) -> Optional[str]:
        b = self.blocks.get(block_name)
        if not b:
            return None
        harvest = set(b.get("harvest") or [])
        if not harvest:
            return None
        for tier in ("wooden_pickaxe", "stone_pickaxe", "copper_pickaxe", "iron_pickaxe", "diamond_pickaxe", "netherite_pickaxe"):
            if tier in harvest:
                return tier
        return sorted(harvest)[0]


_MC_CACHE: Optional[MCKnowledge] = None


def get_mc() -> MCKnowledge:
    global _MC_CACHE
    if _MC_CACHE is None:
        _MC_CACHE = MCKnowledge()
    return _MC_CACHE


# Verified vanilla 1.21.11 brewing table (grounded in dsl/names.json items & effects)
POTION_SPECS: Tuple[Tuple[str, str, str, str], ...] = (
    ("fire_resistance", "magma_cream", "8m with redstone", "protection feu/lave Nether"),
    ("slow_falling", "phantom_membrane", "4m with redstone", "annule degats de chute Dragon"),
    ("strength", "blaze_powder", "3m or II with glowstone", "bonus degats melee"),
    ("healing", "glistering_melon_slice", "instant HP burst", "soin instantane combat"),
    ("night_vision", "golden_carrot", "8m with redstone", "vision claire grottes/ocean"),
)

ENCHANT_SPECS: Tuple[Tuple[str, str, int, str], ...] = (
    ("fortune", "diamond_pickaxe", 3, "multiplie drops minerais"),
    ("silk_touch", "diamond_pickaxe", 1, "recupere blocs intacts"),
    ("efficiency", "diamond_pickaxe", 5, "vitesse de minage maximale"),
    ("unbreaking", "diamond_pickaxe", 3, "durabilite x4"),
    ("mending", "elytra", 1, "reparation par orbes XP"),
    ("protection", "diamond_chestplate", 4, "reduction degats globale"),
    ("feather_falling", "diamond_boots", 4, "reduction degats de chute"),
    ("looting", "diamond_sword", 3, "plus de Blaze Rods et perles"),
    ("sharpness", "diamond_sword", 5, "degats melee augmentes"),
    ("power", "bow", 5, "degats arc contre Dragon et Ghast"),
    ("infinity", "bow", 1, "fleches illimitees avec 1 fleche"),
    ("density", "mace", 5, "degats de chute accrus pour la masse 1.21"),
    ("wind_burst", "mace", 3, "rebond aerien apres coup de masse 1.21"),
)

# ---------------------------------------------------------------------------
# 3. Persistent Node `dsl/parse.js` Worker + Dual-Parser Verifier
# ---------------------------------------------------------------------------


def est_tokens(text: str) -> int:
    """Conservative subword token estimator (~3.8 chars/tok floor + word/punct count)."""
    if not text:
        return 0
    ws_punct = len(_TOK_RE.findall(text))
    # Count underscores/digits splits conservatively but realistic for 131k Tekken BPE
    char_est = int(math.ceil(len(text) / 4.0))
    return max(ws_punct // 2 + 1, min(ws_punct, max(char_est, int(ws_punct * 0.72))))


class NodeParseWorker:
    """Persistent `node dsl/parse.js` JSONL worker for ultra-fast dual-parser parity."""

    def __init__(self, parse_js_path: Optional[Path] = None) -> None:
        self._path = str((parse_js_path or (DSL_DIR / "parse.js")).resolve())
        self._proc: Optional[subprocess.Popen[str]] = None

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._proc = subprocess.Popen(
            ["node", self._path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            finally:
                for stream in (self._proc.stdout, self._proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
                self._proc = None

    def parse_turn(self, src: str, ctx: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if self._proc is None or self._proc.poll() is not None:
            self.start()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        req = json.dumps({"kind": "turn", "src": src, "ctx": ctx or {}}, ensure_ascii=False)
        self._proc.stdin.write(req + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"node dsl/parse.js worker exited unexpectedly: {err}")
        return json.loads(line)

    def __enter__(self) -> "NodeParseWorker":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _extract_verbs_and_crafts(ast_list: List[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
    verbs: List[str] = []
    crafts: List[str] = []

    def _walk_stmt(node: Any) -> None:
        if not isinstance(node, dict):
            return
        op = node.get("op")
        if op == "call":
            v = str(node.get("verb", ""))
            verbs.append(v)
            if v == "craft":
                item_arg = (node.get("args") or {}).get("item")
                if isinstance(item_arg, dict) and "name" in item_arg:
                    crafts.append(str(item_arg["name"]))
        elif op == "seq":
            for child in node.get("body") or []:
                _walk_stmt(child)
        elif op == "if":
            _walk_stmt(node.get("then"))
            _walk_stmt(node.get("else"))
        elif op == "repeat":
            _walk_stmt(node.get("body"))

    for seg in ast_list:
        if seg.get("seg") in ("act", "q", "meta") and "stmt" in seg:
            _walk_stmt(seg["stmt"])
    return verbs, crafts


def extract_model_turns(text: str) -> List[str]:
    """Extract all contiguous model turns (ending in `<eot>`) from a stream."""
    turns: List[str] = []
    cur: List[str] = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith(_MODEL_PREFIXES):
            cur.append(s)
            if s == "<eot>":
                turns.append("\n".join(cur))
                cur = []
        elif cur:
            turns.append("\n".join(cur))
            cur = []
    if cur:
        turns.append("\n".join(cur))
    return turns


def verify_record_hard_gates(
    record: Dict[str, Any],
    node_worker: NodeParseWorker,
) -> Dict[str, Any]:
    """Run all per-record CI gates (Decontam-N, dual parser, no fake obs, no say-after-act, token caps)."""
    assert_zero_leak(record)
    text = record["text"]

    # 1. Check assistant_spans & masked_spans integrity (zero fabricated <obs>/<res> inside spans)
    for span_key in ("assistant_spans", "masked_spans"):
        for a, b in record.get(span_key, []):
            chunk = text[a:b]
            if "<obs>" in chunk or "</obs>" in chunk or "<res>" in chunk:
                raise ValueError(f"Fabricated <obs>/<res> inside {span_key} of {record['id']}: {chunk!r}")

    # 2. Check <mem v=1 ...> token cap (<600 tok) and required sections
    mem_blocks = re.findall(r"<mem v=1[^>]*>.*?</mem>", text, re.DOTALL)
    if not mem_blocks:
        raise ValueError(f"Missing pinned <mem v=1 ...> header in {record['id']}")
    max_mem_tok = 0
    for mb in mem_blocks:
        for req_k in ("DAG:", "LOC:", "EYES:", "STORE:", "INV:", "GEAR:", "RISK:", "FAIL:"):
            if req_k not in mb:
                raise ValueError(f"Missing {req_k} in <mem> of {record['id']}")
        tok = est_tokens(mb)
        max_mem_tok = max(max_mem_tok, tok)
        if tok >= MAX_MEM_TOKENS:
            raise ValueError(f"<mem> exceeds {MAX_MEM_TOKENS} tokens ({tok}) in {record['id']}")

    # 3. Extract turns and run BOTH parse.py and persistent node parse.js
    turns = extract_model_turns(text)
    if not turns:
        raise ValueError(f"No model turns in {record['id']}")

    ctx: Dict[str, Any] = {}
    all_verbs: List[str] = []
    all_crafts: List[str] = []
    max_think_tok = 0
    say_after_act = 0

    for ti, turn in enumerate(turns):
        # Check <say> never after <act>/<q> AND <think> < 40 tok
        seen_act_or_q = False
        for ln in turn.splitlines():
            s = ln.strip()
            if s.startswith(("<act>", "<q>")):
                seen_act_or_q = True
            elif s.startswith(("<say>", "<say @")) and seen_act_or_q:
                say_after_act += 1
            elif s.startswith("<think>"):
                th_tok = est_tokens(s[len("<think>"):].strip())
                max_think_tok = max(max_think_tok, th_tok)
                if th_tok >= MAX_THINK_TOKENS:
                    raise ValueError(
                        f"<think> exceeds {MAX_THINK_TOKENS} tok ({th_tok}) in {record['id']} turn {ti}: {s}"
                    )

        if say_after_act > 0:
            raise ValueError(f"<say> after <act>/<q> in {record['id']} turn {ti}")

        py_res = dsl_parse.parse_turn(turn, ctx)
        js_res = node_worker.parse_turn(turn, ctx)
        if not py_res.get("ok"):
            raise ValueError(f"parse.py failed on {record['id']} turn {ti}: {py_res.get('error')} | {turn}")
        if not js_res.get("ok"):
            raise ValueError(f"parse.js failed on {record['id']} turn {ti}: {js_res.get('error')} | {turn}")

        # Update ctx with any <meta> definitions (blueprint, mark, save_routine)
        for seg in py_res["ast"]:
            if seg.get("seg") == "meta" and "stmt" in seg:
                dsl_parse.apply_meta(ctx, seg["stmt"])
        v_list, c_list = _extract_verbs_and_crafts(py_res["ast"])
        all_verbs.extend(v_list)
        all_crafts.extend(c_list)

    # 4. Verify <think> inv: matches preceding <obs> inv verbatim
    _verify_think_inv_grounded(record["id"], text)

    return {
        "turns": len(turns),
        "verbs": all_verbs,
        "crafts": all_crafts,
        "max_mem_tok": max_mem_tok,
        "max_think_tok": max_think_tok,
        "say_after_act": say_after_act,
    }


_OBS_INV_RE = re.compile(r"^inv\s+(.*?)\s*;\s*free\s+\d+/36$")
_THINK_INV_RE = re.compile(r"^<think>\s*inv:([^|]+)\|")


def _parse_obs_inv_line(inv_part: str) -> Dict[str, int]:
    inv_part = inv_part.strip()
    if not inv_part or inv_part == "empty":
        return {}
    out: Dict[str, int] = {}
    for entry in inv_part.split(","):
        parts = entry.strip().split()
        if len(parts) == 2 and parts[1].isdigit():
            out[parts[0]] = int(parts[1])
    return out


def _verify_think_inv_grounded(rec_id: str, text: str) -> None:
    last_obs_inv: Optional[Dict[str, int]] = None
    in_obs = False
    for raw in text.splitlines():
        s = raw.strip()
        if s == "<obs>":
            in_obs = True
            continue
        if s == "</obs>":
            in_obs = False
            continue
        if in_obs:
            m = _OBS_INV_RE.match(s)
            if m:
                last_obs_inv = _parse_obs_inv_line(m.group(1))
            continue
        if s.startswith("<think>") and last_obs_inv is not None:
            tm = _THINK_INV_RE.match(s)
            if not tm:
                raise ValueError(f"<think> missing compact inv:... header in {rec_id}: {s}")
            raw_inv = tm.group(1).strip()
            if raw_inv == "empty":
                if last_obs_inv:
                    raise ValueError(f"<think> claims inv:empty but <obs> has {last_obs_inv} in {rec_id}")
            else:
                think_inv: Dict[str, int] = {}
                for tok in raw_inv.split(","):
                    tok = tok.strip()
                    if not tok:
                        continue
                    k, sep, v = tok.partition(":")
                    if not sep or not v.isdigit():
                        raise ValueError(f"Malformed think inv entry '{tok}' in {rec_id}")
                    think_inv[k] = int(v)
                if think_inv != last_obs_inv:
                    raise ValueError(
                        f"<think> inv mismatch in {rec_id}: think={think_inv} vs obs={last_obs_inv}"
                    )


# ---------------------------------------------------------------------------
# 4. Grounded Episode Builder (`EpisodeBuilder`)
# ---------------------------------------------------------------------------


def _fmt_inv_compact(inv: Dict[str, int]) -> str:
    items = [(k, v) for k, v in inv.items() if v > 0]
    if not items:
        return "empty"
    return ",".join(f"{k}:{v}" for k, v in items)


def _fmt_inv_obs(inv: Dict[str, int]) -> str:
    items = [(k, v) for k, v in inv.items() if v > 0]
    if not items:
        return "empty"
    return ", ".join(f"{k} {v}" for k, v in items)


class EpisodeBuilder:
    """Stateful grounded stream builder guaranteeing verbatim <mem>/<obs>/<think> alignment."""

    def __init__(
        self,
        *,
        rec_id: str,
        seed: int,
        domain: str,
        subdomain: str,
        lang: str,
        rng: random.Random,
        dim: str = "overworld",
        biome: str = "plains",
        pos: Tuple[int, int, int] = (0, 64, 0),
        day: int = 1,
        time_str: str = "09:30 day",
        sky: bool = True,
        light: int = 15,
        hp: int = 20,
        food: int = 18,
        sat: int = 4,
        air: int = 20,
        inv: Optional[Dict[str, int]] = None,
        held: str = "-",
        offhand: str = "none",
        worn: str = "-/-/-/-",
        armor_pts: int = 0,
        stations: Sequence[str] = (),
        blocks: Sequence[str] = (),
        entities: Sequence[str] = (),
        chests: Sequence[str] = (),
        owner: Optional[str] = None,
        online: Sequence[str] = (),
        dag_goal: str = "survive",
        dag_step: str = "init",
        dag_done: Sequence[str] = (),
        locs: Optional[Dict[str, str]] = None,
        eyes: str = "none",
        store: str = "none",
        protected: str = "none",
        fails: Sequence[str] = (),
    ) -> None:
        self.rec_id = rec_id
        self.seed = seed
        self.domain = domain
        self.subdomain = subdomain
        self.lang = lang
        self.rng = rng
        self.dim = dim
        self.biome = biome
        self.pos = pos
        self.day = day
        self.time_str = time_str
        self.sky = sky
        self.light = light
        self.hp = hp
        self.food = food
        self.sat = sat
        self.air = air
        self.inv: Dict[str, int] = dict(inv or {})
        self.held = held
        self.offhand = offhand
        self.worn = worn
        self.armor_pts = armor_pts
        self.stations: List[str] = list(stations)
        self.blocks: List[str] = list(blocks)
        self.entities: List[str] = list(entities)
        self.chests: List[str] = list(chests)
        self.owner = owner
        self.online = list(online)
        self.dag_goal = dag_goal
        self.dag_step = dag_step
        self.dag_done: List[str] = list(dag_done)
        self.locs: Dict[str, str] = dict(locs or {"@base": f"({pos[0]},{pos[1]},{pos[2]})"})
        self.eyes = eyes
        self.store = store
        self.protected = protected
        self.fails: List[str] = list(fails)

        self._segments: List[Tuple[str, str, bool]] = []  # (role, text, masked)
        self.has_fault_injection: bool = False
        self.is_reset_snapshot: bool = False

    def emit_world(self) -> None:
        online_s = ", ".join(self.online) if self.online else "solo"
        owner_s = f" ; owner={self.owner}" if self.owner else ""
        prot_s = f" ; protected={self.protected}" if self.protected != "none" else ""
        txt = (
            f"<world>\n"
            f"mode={'coop' if self.online else 'solo'} ; dim={self.dim} ; mc=1.21.11 ; "
            f"online={online_s}{owner_s}{prot_s}\n"
            f"</world>"
        )
        self._segments.append(("system", txt, False))

    def emit_mem(self) -> None:
        done_s = ",".join(self.dag_done) if self.dag_done else "none"
        loc_s = " ".join(f"{k}={v}" for k, v in self.locs.items())
        inv_s = _fmt_inv_compact(self.inv)
        fail_s = ",".join(self.fails[-3:]) if self.fails else "none"
        owner_s = f" owner={self.owner}" if self.owner else ""
        txt = (
            f"<mem v=1 dim={self.dim}>\n"
            f"DAG: goal={self.dag_goal} step={self.dag_step} done=[{done_s}]\n"
            f"LOC: {loc_s}\n"
            f"EYES: {self.eyes}\n"
            f"STORE: {self.store}\n"
            f"INV: {inv_s}\n"
            f"GEAR: hand={self.held} off={self.offhand} armor={self.worn}\n"
            f"RISK: protected={self.protected}{owner_s} hp={self.hp}/20 food={self.food}/20\n"
            f"FAIL: {fail_s}\n"
            f"</mem>"
        )
        self._segments.append(("system", txt, False))

    def emit_obs(self) -> None:
        free_slots = max(0, 36 - sum(1 for v in self.inv.values() if v > 0))
        sky_s = "sky" if self.sky else "cave"
        lines = [
            "<obs>",
            f"t {self.day}d {self.time_str} ; pos ({self.pos[0]},{self.pos[1]},{self.pos[2]}) {self.biome} {sky_s} ; light {self.light}",
            f"body hp {self.hp}/20 food {self.food}/20 sat {self.sat} armor {self.armor_pts} air {self.air}/20 ; held {self.held} ; worn {self.worn}",
            f"inv {_fmt_inv_obs(self.inv)} ; free {free_slots}/36",
            "blocks",
        ]
        for idx, b in enumerate(self.blocks):
            lines.append(f"$b{idx} {b}")
        lines.append("entities")
        for idx, e in enumerate(self.entities):
            lines.append(f"$e{idx} {e}")
        lines.append("chests")
        for idx, c in enumerate(self.chests):
            lines.append(f"$c{idx} {c}")
        lines.append("</obs>")
        self._segments.append(("user", "\n".join(lines), False))

    def emit_chat(self, speaker: str, msg: str) -> None:
        self._segments.append(("user", f"<chat {speaker}> {msg}", False))

    def emit_ev(self, ev: str) -> None:
        self._segments.append(("user", f"<ev> {ev}", False))

    def emit_res(self, res_line: str) -> None:
        self._segments.append(("user", res_line, False))

    def make_think(self, need: str, plan: str, thr: str = "none") -> str:
        inv_s = _fmt_inv_compact(self.inv)
        stn_s = ",".join(self.stations) if self.stations else "none"
        hand_s = self.held if self.held and self.held != "-" else "none"
        return f"<think> inv:{inv_s} | hand:{hand_s} | need:{need} | stn:{stn_s} | thr:{thr} | plan:{plan}"

    def add_turn(
        self,
        *,
        need: str,
        plan: str,
        thr: str = "none",
        meta_lines: Sequence[str] = (),
        say: Optional[str] = None,
        say_to: Optional[str] = None,
        act: Optional[str] = None,
        query: Optional[str] = None,
        masked: bool = False,
    ) -> None:
        assert not (act and query), "Cannot emit both <act> and <q> in one turn"
        lines: List[str] = [self.make_think(need=need, plan=plan, thr=thr)]
        for ml in meta_lines:
            lines.append(ml if ml.startswith("<meta>") else f"<meta> {ml}")
        if say:
            if say_to:
                lines.append(f"<say @{say_to}> {say}")
            else:
                lines.append(f"<say> {say}")
        if act:
            lines.append(act if act.startswith("<act>") else f"<act> {act}")
        elif query:
            lines.append(query if query.startswith("<q>") else f"<q> {query}")
        lines.append("<eot>")
        if masked:
            self.has_fault_injection = True
        self._segments.append(("assistant", "\n".join(lines), masked))

    def reset_to_mem_snapshot(self) -> None:
        """Wipe prior conversation history, keeping ONLY `<world>`, updated `<mem>`, and `<obs>`."""
        self._segments = []
        self.is_reset_snapshot = True
        self.emit_world()
        self.emit_mem()
        self.emit_ev("context_reset")
        self.emit_obs()

    def build_record(self, extra_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        parts: List[str] = []
        assistant_spans: List[List[int]] = []
        masked_spans: List[List[int]] = []
        messages: List[Dict[str, Any]] = []
        cursor = 0

        for role, content, masked in self._segments:
            chunk = content + "\n"
            start = cursor
            end = cursor + len(chunk)
            parts.append(chunk)
            cursor = end
            if role == "assistant":
                if masked:
                    masked_spans.append([start, end])
                else:
                    assistant_spans.append([start, end])
                messages.append({"role": "assistant", "content": content, "masked": masked})
            else:
                messages.append({"role": role, "content": content})

        text = "".join(parts)
        meta: Dict[str, Any] = {
            "domain": self.domain,
            "subdomain": self.subdomain,
            "lang": self.lang,
            "seed": self.seed,
            "dim": self.dim,
            "mc_version": "1.21.11",
            "has_fault_injection": self.has_fault_injection,
            "is_reset_snapshot": self.is_reset_snapshot,
        }
        if extra_meta:
            meta.update(extra_meta)

        return {
            "id": self.rec_id,
            "seed": self.seed,
            "domain": self.domain,
            "subdomain": self.subdomain,
            "lang": self.lang,
            "source": f"omni_{self.domain}",
            "text": text,
            "messages": messages,
            "assistant_spans": assistant_spans,
            "masked_spans": masked_spans,
            "reset_snapshot": self.is_reset_snapshot,
            "meta": meta,
        }


# ---------------------------------------------------------------------------
# 5. Helper Utilities (Safe Players, Language Selection, Fault Injection)
# ---------------------------------------------------------------------------


def _pick_players(rng: random.Random) -> Tuple[str, str]:
    p1 = rng.choice(SAFE_TRAIN_PLAYERS)
    p2 = rng.choice([p for p in SAFE_TRAIN_PLAYERS if p != p1])
    return p1, p2


def _say_tr(lang: str, fr: str, en: str, cs: str) -> str:
    if lang == "en":
        return en
    if lang == "cs":
        return cs
    return fr


def _maybe_inject_fault(
    ep: EpisodeBuilder,
    rng: random.Random,
    *,
    bad_act: str,
    cause: str,
    bad_need: str,
    bad_plan: str,
    fail_tag: str,
    thr: str = "none",
) -> None:
    """Inject one masked failed turn (loss = -100) + `<res> failed` + updated `<mem>` & `<obs>`."""
    ep.add_turn(need=bad_need, plan=bad_plan, thr=thr, act=bad_act, masked=True)
    ep.emit_res(f"<res> failed {cause}")
    ep.fails.append(f"{fail_tag}:{cause}")
    ep.emit_mem()
    ep.emit_obs()


def _rand_pos(rng: random.Random, y_min: int = 62, y_max: int = 74) -> Tuple[int, int, int]:
    return (rng.randint(-450, 450), rng.randint(y_min, y_max), rng.randint(-450, 450))


# ---------------------------------------------------------------------------
# 6. Twelve Domain Generators (40+ Diverse Minecraft 1.21.11 Sub-Scenarios)
# ---------------------------------------------------------------------------


def _inject_domain_fault_if_needed(ep: EpisodeBuilder, rng: random.Random, *, force_act: Optional[str] = None, cause: str = "no_path", fail_tag: str = "act") -> None:
    """Inject a syntactically valid failing turn (masked to -100) + recovery <mem>/<obs>."""
    px, py, pz = ep.pos
    bad_act = force_act or f"goto ({px + 18},{py},{pz - 14}) expect: ok in 15s"
    _maybe_inject_fault(
        ep, rng,
        bad_act=bad_act,
        cause=cause,
        bad_need="direct_step",
        bad_plan="naive_attempt",
        fail_tag=fail_tag,
    )


def _gen_d01_progression_mining(idx: int, dom_idx: int, seed: int, lang: str, rng: random.Random, inject_fault: bool, do_reset: bool) -> Dict[str, Any]:
    owner, _ = _pick_players(rng)
    sub = dom_idx % 5
    px, py, pz = _rand_pos(rng)

    if sub == 0:
        # Deep diamond branch-mining -> diamond_pickaxe
        py = -54
        ep = EpisodeBuilder(
            rec_id=f"omni_d01_{idx:05d}", seed=seed, domain="d01_progression_mining",
            subdomain="deep_diamond_mine", lang=lang, rng=rng,
            pos=(px, py, pz), biome="dripstone_caves", sky=False, light=7,
            inv={"iron_pickaxe": 1, "torch": 12, "stick": 2},
            held="iron_pickaxe", worn="iron_helmet/iron_chestplate/-/-", armor_pts=8,
            stations=["crafting_table"],
            blocks=[f"deepslate_diamond_ore 4m ({px+3},{py},{pz})", f"crafting_table 2m ({px+1},{py},{pz})"],
            owner=owner, online=[owner],
            dag_goal="diamond_pickaxe", dag_step="mine_diamonds", dag_done=["wood", "iron_pickaxe", "descend_y-54"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        ep.emit_chat(owner, _say_tr(
            lang,
            "mine les diamants ici et fabrique une pioche en diamant",
            "mine the diamonds here and craft a diamond pickaxe",
            "mine les diamonds ici et craft une diamond pickaxe",
        ))
        if inject_fault:
            _maybe_inject_fault(
                ep, rng,
                bad_act="craft diamond_pickaxe expect: have(diamond_pickaxe)>=1 in 15s",
                cause="missing_items", bad_need="diamond:3", bad_plan="craft_diamond_pick",
                fail_tag="craft_diamond_pickaxe",
            )
        ep.add_turn(
            need="diamond:3", plan="mine_deepslate_diamond",
            say=_say_tr(lang, "Je mine trois diamants a la couche -54.", "Mining three diamonds at y -54.", "Je mine 3 diamonds a y -54."),
            say_to=owner,
            act="mine deepslate_diamond_ore n=3 expect: have(diamond)>=3 in 45s",
        )
        ep.emit_res("<res> ok 14s | +diamond 3")
        ep.inv["diamond"] = 3
        ep.dag_step = "craft_diamond_pickaxe"
        ep.dag_done.append("diamonds_3")
        if do_reset:
            ep.reset_to_mem_snapshot()
        else:
            ep.emit_obs()
        ep.add_turn(
            need="diamond_pickaxe:1", plan="craft_diamond_pick",
            act="craft diamond_pickaxe expect: have(diamond_pickaxe)>=1 in 15s",
        )
        ep.emit_res("<res> ok 1s | +diamond_pickaxe 1")
        return ep.build_record()

    if sub == 1:
        # Ancient Debris -> Blast Furnace -> Netherite Upgrade Smithing
        py = 15
        ep = EpisodeBuilder(
            rec_id=f"omni_d01_{idx:05d}", seed=seed, domain="d01_progression_mining",
            subdomain="netherite_upgrade", lang=lang, rng=rng,
            dim="nether", biome="nether_wastes", pos=(px // 4, py, pz // 4), sky=False, light=8,
            inv={"diamond_pickaxe": 1, "ancient_debris": 4, "gold_ingot": 4},
            held="diamond_pickaxe", worn="diamond_helmet/diamond_chestplate/diamond_leggings/diamond_boots", armor_pts=20,
            stations=["blast_furnace"],
            blocks=[f"blast_furnace 2m ({px//4+1},{py},{pz//4})", f"smithing_table 2m ({px//4},{py},{pz//4+1})"],
            chests=[f"@base ({px//4-1},{py},{pz//4})"],
            store="@base=[netherite_upgrade_smithing_template:1]",
            dag_goal="netherite_pickaxe", dag_step="smelt_debris", dag_done=["diamond_pickaxe", "mine_debris"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        if inject_fault:
            _inject_domain_fault_if_needed(
                ep, rng, force_act="mine ancient_debris n=1 expect: have(ancient_debris)>=1 in 20s",
                cause="no_target_known", fail_tag="mine_debris",
            )
        ep.add_turn(
            need="scrap:4", plan="blast_debris",
            act="blast ancient_debris n=4 expect: have(netherite_scrap)>=4 in 40s",
        )
        ep.emit_res("<res> ok 22s | +netherite_scrap 4 -ancient_debris 4")
        del ep.inv["ancient_debris"]
        ep.inv["netherite_scrap"] = 4
        ep.stations = ["smithing_table"]
        ep.dag_step = "craft_netherite_ingot"
        if do_reset:
            ep.reset_to_mem_snapshot()
        else:
            ep.emit_obs()
        ep.add_turn(
            need="ingot:1", plan="craft_take_tpl",
            act="seq[craft netherite_ingot; take netherite_upgrade_smithing_template n=1 chest=@base] expect: have(netherite_ingot)>=1 in 20s",
        )
        ep.emit_res("<res> ok 2s | +netherite_ingot 1 +netherite_upgrade_smithing_template 1")
        del ep.inv["netherite_scrap"]; del ep.inv["gold_ingot"]
        ep.inv["netherite_ingot"] = 1
        ep.inv["netherite_upgrade_smithing_template"] = 1
        ep.held = "-"
        ep.emit_obs()
        ep.add_turn(
            need="pick", plan="smith",
            act="smith diamond_pickaxe netherite_ingot template=netherite_upgrade_smithing_template expect: have(netherite_pickaxe)>=1 in 15s",
        )
        ep.emit_res("<res> ok 2s | +netherite_pickaxe 1")
        return ep.build_record()

    if sub == 2:
        # Cave iron smelting -> bucket + water_bucket + iron_pickaxe
        py = 18
        ep = EpisodeBuilder(
            rec_id=f"omni_d01_{idx:05d}", seed=seed, domain="d01_progression_mining",
            subdomain="iron_smelt_bucket", lang=lang, rng=rng,
            biome="lush_caves", pos=(px, py, pz), sky=False, light=9,
            inv={"raw_iron": 6, "coal": 4, "stick": 4},
            held="raw_iron", stations=["furnace", "crafting_table"],
            blocks=[f"furnace 2m ({px+1},{py},{pz})", f"water 4m ({px+4},{py},{pz})"],
            dag_goal="iron_kit", dag_step="smelt_iron", dag_done=["wood", "stone_pickaxe", "mine_iron"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        if inject_fault:
            _maybe_inject_fault(
                ep, rng,
                bad_act="craft iron_pickaxe expect: have(iron_pickaxe)>=1 in 15s",
                cause="missing_items", bad_need="iron_ingot:3", bad_plan="craft_iron_pick",
                fail_tag="craft_iron_pickaxe",
            )
        ep.add_turn(
            need="iron_ingot:6", plan="smelt_raw_iron",
            act="smelt raw_iron n=6 fuel=coal expect: have(iron_ingot)>=6 in 60s",
        )
        ep.emit_res("<res> ok 30s | +iron_ingot 6 -raw_iron 6 -coal 1")
        del ep.inv["raw_iron"]; ep.inv["coal"] = 3; ep.inv["iron_ingot"] = 6
        ep.dag_step = "craft_iron_pick_and_bucket"
        if do_reset:
            ep.reset_to_mem_snapshot()
        else:
            ep.emit_obs()
        ep.add_turn(
            need="iron_pickaxe,bucket", plan="craft_pick_bucket",
            act="seq[craft iron_pickaxe; craft bucket] expect: have(iron_pickaxe)>=1, have(bucket)>=1 in 20s",
        )
        ep.emit_res("<res> ok 2s | +iron_pickaxe 1 +bucket 1 -iron_ingot 6")
        return ep.build_record()

    if sub == 3:
        # Cave lava/water hazard + obsidian bucket flow
        py = -38
        ep = EpisodeBuilder(
            rec_id=f"omni_d01_{idx:05d}", seed=seed, domain="d01_progression_mining",
            subdomain="cave_lava_water_control", lang=lang, rng=rng,
            biome="dripstone_caves", pos=(px, py, pz), sky=False, light=13, hp=15,
            inv={"iron_pickaxe": 1, "water_bucket": 1, "cobblestone": 20},
            held="water_bucket", offhand="shield", worn="iron_helmet/iron_chestplate/-/-", armor_pts=8,
            blocks=[f"lava 3m ({px+3},{py-1},{pz})", f"deepslate_iron_ore 5m ({px+5},{py},{pz})"],
            dag_goal="safe_cave_clear", dag_step="cool_lava", dag_done=["iron_pickaxe", "water_bucket"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        if inject_fault:
            _inject_domain_fault_if_needed(
                ep, rng, force_act="mine deepslate_iron_ore n=4 expect: have(raw_iron)>=4 in 20s",
                cause="danger", fail_tag="mine_near_lava",
            )
        ep.add_turn(
            need="safe_path", plan="cool_lava_with_water", thr="lava_3m",
            act="use water_bucket on=lava expect: ok in 10s",
        )
        ep.emit_res("<res> ok 2s | lava turned to obsidian")
        ep.blocks = [f"obsidian 3m ({px+3},{py-1},{pz})", f"deepslate_iron_ore 5m ({px+5},{py},{pz})"]
        ep.inv["iron_pickaxe"] = 1
        ep.emit_obs()
        ep.add_turn(
            need="raw_iron:4", plan="equip_pick_mine_iron",
            act="seq[equip iron_pickaxe; mine deepslate_iron_ore n=4] expect: have(raw_iron)>=4 in 40s",
        )
        ep.emit_res("<res> ok 12s | +raw_iron 4")
        return ep.build_record()

    # sub == 4: Early wood->cobble->stone_pickaxe (strictly small slice: 1/5 of 10% = ~2% of all episodes!)
    ep = EpisodeBuilder(
        rec_id=f"omni_d01_{idx:05d}", seed=seed, domain="d01_progression_mining",
        subdomain="early_stone_upgrade", lang=lang, rng=rng,
        biome="forest", pos=(px, py, pz),
        inv={"wooden_pickaxe": 1, "cobblestone": 11, "stick": 4},
        held="wooden_pickaxe", stations=["crafting_table"],
        blocks=[f"crafting_table 2m ({px+1},{py},{pz})", f"iron_ore 5m ({px+5},{py-2},{pz})"],
        dag_goal="iron_tools", dag_step="upgrade_stone_pick", dag_done=["wood", "wooden_pickaxe"],
    )
    ep.emit_world(); ep.emit_mem(); ep.emit_obs()
    if inject_fault:
        _inject_domain_fault_if_needed(
            ep, rng, force_act="mine iron_ore n=2 expect: have(raw_iron)>=2 in 20s",
            cause="tool_too_weak", fail_tag="mine_iron_wood",
        )
    ep.add_turn(
        need="stone_pick,furnace", plan="craft_tools",
        act="seq[craft stone_pickaxe; craft furnace] expect: have(stone_pickaxe)>=1, have(furnace)>=1 in 15s",
    )
    ep.emit_res("<res> ok 2s | +stone_pickaxe 1 +furnace 1 -cobblestone 11 -stick 2")
    return ep.build_record()


def _gen_d02_full_nether(idx: int, dom_idx: int, seed: int, lang: str, rng: random.Random, inject_fault: bool, do_reset: bool) -> Dict[str, Any]:
    owner, _ = _pick_players(rng)
    sub = dom_idx % 4
    px, py, pz = _rand_pos(rng, 45, 72)

    if sub == 0:
        # Nether portal frame / lava-cast + ignite with flint_and_steel
        ep = EpisodeBuilder(
            rec_id=f"omni_d02_{idx:05d}", seed=seed, domain="d02_full_nether",
            subdomain="nether_portal_ignite", lang=lang, rng=rng,
            dim="overworld", biome="plains", pos=(px, 64, pz),
            inv={"obsidian": 10, "flint_and_steel": 1, "iron_pickaxe": 1},
            held="obsidian", worn="iron_helmet/iron_chestplate/iron_leggings/golden_boots", armor_pts=14,
            blocks=[f"obsidian 2m ({px+2},64,{pz})"],
            owner=owner, online=[owner],
            dag_goal="enter_nether", dag_step="build_ignite_portal", dag_done=["iron_kit", "obsidian_10", "flint_and_steel"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        ep.emit_chat(owner, _say_tr(
            lang,
            "allume le portail du Nether et marque sa position",
            "light the Nether portal and mark its coordinates",
            "light le Nether portal et mark sa position stp",
        ))
        if inject_fault:
            _inject_domain_fault_if_needed(
                ep, rng, force_act="use flint_and_steel on=obsidian expect: ok in 10s",
                cause="unreachable", fail_tag="ignite_portal",
            )
        ep.add_turn(
            need="active_portal", plan="place_ignite_mark_portal",
            meta_lines=["mark nether_portal"],
            say=_say_tr(lang, "Je marque le portail et je l'allume avec le briquet.", "Marking the portal and lighting it with flint and steel.", "Je mark le portal et je l'allume au flint and steel."),
            say_to=owner,
            act=f"seq[place obsidian at=({px+2},65,{pz}); use flint_and_steel on=obsidian] expect: ok in 20s",
        )
        ep.emit_res("<res> ok 3s | portal ignited")
        return ep.build_record()

    if sub == 1:
        # Bastion: equip gold armor first + Piglin bartering
        ep = EpisodeBuilder(
            rec_id=f"omni_d02_{idx:05d}", seed=seed, domain="d02_full_nether",
            subdomain="bastion_piglin_barter", lang=lang, rng=rng,
            dim="nether", biome="crimson_forest", pos=(px // 4, 52, pz // 4), sky=False, light=9,
            inv={"golden_boots": 1, "gold_ingot": 12, "iron_sword": 1},
            held="gold_ingot", offhand="shield", worn="iron_helmet/iron_chestplate/iron_leggings/-", armor_pts=13,
            entities=[f"piglin 6m ({px//4+5},52,{pz//4})"],
            dag_goal="ender_pearls_12", dag_step="equip_gold_barter", dag_done=["enter_nether", "find_bastion"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        if inject_fault:
            _maybe_inject_fault(
                ep, rng,
                bad_act="goto #piglin dist=2 expect: ok in 15s",
                cause="danger", bad_need="golden_armor", bad_plan="approach_piglin_no_gold",
                fail_tag="goto_piglin", thr="piglin_hostile_no_gold",
            )
        ep.add_turn(
            need="gold_armor", plan="equip_boots", thr="piglin",
            act="equip golden_boots slot=feet expect: ok in 10s",
        )
        ep.emit_res("<res> ok 1s | worn golden_boots")
        ep.worn = "iron_helmet/iron_chestplate/iron_leggings/golden_boots"
        ep.armor_pts = 14
        del ep.inv["golden_boots"]
        ep.dag_step = "barter_gold"
        if do_reset:
            ep.reset_to_mem_snapshot()
        else:
            ep.emit_obs()
        barter_cmd = PIGLIN_BARTER_CMD_FMT.format(n=4)
        ep.add_turn(
            need="ender_pearl:12", plan="barter_piglin_gold",
            act=f"{barter_cmd} expect: ok in 25s",
        )
        ep.emit_res("<res> ok 8s | -gold_ingot 4 +ender_pearl 4")
        ep.inv["gold_ingot"] = 8
        ep.inv["ender_pearl"] = 4
        ep.emit_obs()
        ep.add_turn(
            need="collect_pearls", plan="collect_ender_pearls",
            act="collect ender_pearl radius=8 expect: have(ender_pearl)>=4 in 15s",
        )
        ep.emit_res("<res> ok 2s | +ender_pearl 4")
        return ep.build_record()

    if sub == 2:
        # Nether Fortress: Blaze combat + Blaze Rods + Blaze Powder
        ep = EpisodeBuilder(
            rec_id=f"omni_d02_{idx:05d}", seed=seed, domain="d02_full_nether",
            subdomain="fortress_blaze_rods", lang=lang, rng=rng,
            dim="nether", biome="nether_wastes", pos=(px // 4, 62, pz // 4), sky=False, light=10, hp=18,
            inv={"iron_sword": 1, "bow": 1, "arrow": 24},
            held="iron_sword", offhand="shield", worn="iron_helmet/iron_chestplate/iron_leggings/golden_boots", armor_pts=14,
            entities=[f"blaze 7m ({px//4+6},63,{pz//4})"],
            locs={"@portal": "(12,64,-8)", "@fortress": f"({px//4},62,{pz//4})"},
            dag_goal="blaze_rods_7", dag_step="hunt_blazes", dag_done=["enter_nether", "find_fortress"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        if inject_fault:
            _inject_domain_fault_if_needed(
                ep, rng, force_act="collect blaze_rod radius=8 expect: have(blaze_rod)>=2 in 15s",
                cause="no_target_known", fail_tag="collect_blaze",
            )
        ep.add_turn(
            need="blaze_rod:7", plan="shield_and_fight_blaze", thr="blaze_7m",
            act="seq[shield dur=2s; fight blaze] expect: ok in 35s",
        )
        ep.emit_res("<res> ok 11s | blaze defeated")
        ep.entities = []
        ep.hp = 16
        ep.emit_obs()
        ep.add_turn(
            need="blaze_rod:2", plan="collect_blaze_rods",
            act="collect blaze_rod radius=10 expect: have(blaze_rod)>=2 in 15s",
        )
        ep.emit_res("<res> ok 2s | +blaze_rod 2")
        ep.inv["blaze_rod"] = 2
        if do_reset:
            ep.reset_to_mem_snapshot()
        else:
            ep.emit_obs()
        ep.add_turn(
            need="blaze_powder:4", plan="craft_blaze_powder",
            act="craft blaze_powder n=2 expect: have(blaze_powder)>=4 in 15s",
        )
        ep.emit_res("<res> ok 1s | +blaze_powder 4 -blaze_rod 2")
        return ep.build_record()

    # sub == 3: Wither Skeleton & Ghast encounter in Nether Fortress / Soul Sand Valley
    mob = rng.choice(["wither_skeleton", "ghast"])
    ep = EpisodeBuilder(
        rec_id=f"omni_d02_{idx:05d}", seed=seed, domain="d02_full_nether",
        subdomain=f"nether_{mob}", lang=lang, rng=rng,
        dim="nether", biome="soul_sand_valley", pos=(px // 4, 58, pz // 4), sky=False, light=8, hp=14,
        inv={"diamond_sword": 1, "bow": 1, "arrow": 20},
        held="bow" if mob == "ghast" else "diamond_sword",
        offhand="shield", worn="iron_helmet/iron_chestplate/iron_leggings/golden_boots", armor_pts=14,
        entities=[f"{mob} 12m ({px//4+10},62,{pz//4})"],
        dag_goal="survive_nether_combat", dag_step=f"counter_{mob}", dag_done=["enter_nether"],
    )
    ep.emit_world(); ep.emit_mem(); ep.emit_obs()
    if inject_fault:
        _inject_domain_fault_if_needed(
            ep, rng, force_act=f"attack {mob} expect: ok in 10s",
            cause="unreachable", fail_tag=f"attack_{mob}",
        )
    if mob == "ghast":
        ep.add_turn(
            need="neutralize_ghast", plan="shoot_ghast_with_bow", thr="ghast_12m",
            act="shoot ghast n=2 expect: ok in 25s",
        )
        ep.emit_res("<res> ok 6s | ghast defeated")
    else:
        ep.add_turn(
            need="wither_skull", plan="shield_and_melee_wither_skel", thr="wither_skeleton_12m",
            act="seq[shield dur=2s; fight wither_skeleton] expect: ok in 30s",
        )
        ep.emit_res("<res> ok 9s | wither_skeleton defeated")
    return ep.build_record()


def _gen_d03_stronghold_end(idx: int, dom_idx: int, seed: int, lang: str, rng: random.Random, inject_fault: bool, do_reset: bool) -> Dict[str, Any]:
    owner, _ = _pick_players(rng)
    sub = dom_idx % 4

    if sub == 0:
        # REAL 2-throw Eye of Ender triangulation math!
        sx = rng.randint(-1400, 1400)
        sz = rng.randint(-1400, 1400)
        # Ensure non-zero distance > 600
        if abs(sx) < 500:
            sx = 700 if sx >= 0 else -700
        if abs(sz) < 500:
            sz = 650 if sz >= 0 else -650
        x1, z1 = rng.randint(-120, 120), rng.randint(-120, 120)
        # Offset second throw 200 blocks perpendicular to ray1 for clean triangulation angle
        dx1, dz1 = sx - x1, sz - z1
        dist1 = math.hypot(dx1, dz1)
        nx, nz = -dz1 / dist1, dx1 / dist1
        x2 = int(round(x1 + nx * 220))
        z2 = int(round(z1 + nz * 220))
        yaw1 = round(math.degrees(math.atan2(sz - z1, sx - x1)), 1)
        yaw2 = round(math.degrees(math.atan2(sz - z2, sx - x2)), 1)
        # Verify exact ray intersection recovers (sx, sz)
        d1x, d1z = math.cos(math.radians(yaw1)), math.sin(math.radians(yaw1))
        d2x, d2z = math.cos(math.radians(yaw2)), math.sin(math.radians(yaw2))
        det = d1x * (-d2z) - d1z * (-d2x)
        t_param = ((x2 - x1) * (-d2z) - (z2 - z1) * (-d2x)) / det
        est_x = int(round(x1 + t_param * d1x))
        est_z = int(round(z1 + t_param * d1z))

        ep = EpisodeBuilder(
            rec_id=f"omni_d03_{idx:05d}", seed=seed, domain="d03_stronghold_end",
            subdomain="stronghold_2throw_triangulation", lang=lang, rng=rng,
            dim="overworld", biome="plains", pos=(x1, 68, z1),
            inv={"ender_eye": 14, "diamond_pickaxe": 1, "water_bucket": 1},
            held="ender_eye", offhand="shield", worn="diamond_helmet/iron_chestplate/iron_leggings/iron_boots", armor_pts=16,
            owner=owner, online=[owner],
            dag_goal="find_stronghold", dag_step="eye_throw_1", dag_done=["nether_portal", "blaze_rods", "ender_eyes_14"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        ep.emit_chat(owner, _say_tr(
            lang,
            "triangule le stronghold en deux lancers d'oeil de l'Ender",
            "triangulate the stronghold with two Eye of Ender throws",
            "triangule le stronghold avec 2 throws d'ender eye stp",
        ))
        ep.add_turn(
            need="eye_bearing_1", plan="throw_eye_1_for_bearing",
            say=_say_tr(lang, "Premier lancer d'oeil de l'Ender pour relever le cap.", "First Eye of Ender throw to record bearing.", "Premier throw d'ender eye pour le cap 1."),
            say_to=owner,
            act=f"{EYE_THROW_CMD} expect: ok in 10s",
        )
        ep.emit_res(f"<res> ok 2s | eye_bearing={yaw1}deg from ({x1},{z1})")
        ep.eyes = f"t1=({x1},{z1},yaw={yaw1})"
        ep.pos = (x2, 68, z2)
        ep.dag_step = "eye_throw_2"
        if do_reset:
            ep.reset_to_mem_snapshot()
        else:
            ep.emit_mem(); ep.emit_obs()
        ep.add_turn(
            need="eye_bearing_2", plan="throw_eye_2_triangulate",
            act=f"{EYE_THROW_CMD} expect: ok in 10s",
        )
        ep.emit_res(f"<res> ok 2s | eye_bearing={yaw2}deg from ({x2},{z2})")
        ep.eyes = f"t1=({x1},{z1},yaw={yaw1}) t2=({x2},{z2},yaw={yaw2}) est=({est_x},{est_z})"
        ep.locs["@stronghold_est"] = f"({est_x},68,{est_z})"
        ep.dag_step = "travel_stronghold"
        ep.emit_mem(); ep.emit_obs()
        ep.add_turn(
            need="reach_stronghold", plan=f"goto_est_{est_x}_{est_z}",
            meta_lines=[f"mark stronghold at=({est_x},68,{est_z})"],
            say=_say_tr(
                lang,
                f"Triangulation calculee : intersection en ({est_x}, {est_z}), j'y vais.",
                f"Triangulation solved: intersection at ({est_x}, {est_z}), heading there.",
                f"Triangulation ok : stronghold estime en ({est_x}, {est_z}), go.",
            ),
            say_to=owner,
            act=f"goto ({est_x},68,{est_z}) dist=4 expect: ok in 120s",
        )
        ep.emit_res("<res> ok 64s | arrived near stronghold")
        return ep.build_record()

    if sub == 1:
        # Stronghold End Portal Frame activation (craft missing ender_eye + place on end_portal_frame)
        px, py, pz = _rand_pos(rng, -20, 20)
        ep = EpisodeBuilder(
            rec_id=f"omni_d03_{idx:05d}", seed=seed, domain="d03_stronghold_end",
            subdomain="end_portal_frames", lang=lang, rng=rng,
            dim="overworld", biome="plains", pos=(px, py, pz), sky=False, light=10,
            inv={"ender_pearl": 4, "blaze_powder": 4, "ender_eye": 8},
            held="ender_eye", offhand="shield", worn="diamond_helmet/diamond_chestplate/iron_leggings/iron_boots", armor_pts=18,
            blocks=[f"end_portal_frame 3m ({px+2},{py},{pz})"],
            locs={"@stronghold": f"({px},{py},{pz})"},
            dag_goal="activate_end_portal", dag_step="fill_portal_frames", dag_done=["find_stronghold"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        if inject_fault:
            _maybe_inject_fault(
                ep, rng,
                bad_act="use ender_eye on=end_portal_frame expect: ok in 10s",
                cause="unreachable", bad_need="close_to_frame", bad_plan="fill_frame_from_far",
                fail_tag="use_ender_eye",
            )
        ep.add_turn(
            need="ender_eye:12", plan="craft_extra_ender_eyes",
            act="craft ender_eye n=4 expect: have(ender_eye)>=12 in 15s",
        )
        ep.emit_res("<res> ok 1s | +ender_eye 4 -ender_pearl 4 -blaze_powder 4")
        del ep.inv["ender_pearl"]; del ep.inv["blaze_powder"]; ep.inv["ender_eye"] = 12
        ep.emit_obs()
        ep.add_turn(
            need="portal_active", plan="place_eyes_on_frames",
            meta_lines=["mark end_portal"],
            act="use ender_eye on=end_portal_frame expect: ok in 15s",
        )
        ep.emit_res("<res> ok 3s | end_portal activated")
        return ep.build_record()

    if sub == 2:
        # Ender Dragon fight: End Crystals + Bow + Bed / Water Bucket MLG
        ep = EpisodeBuilder(
            rec_id=f"omni_d03_{idx:05d}", seed=seed, domain="d03_stronghold_end",
            subdomain="ender_dragon_combat", lang=lang, rng=rng,
            dim="end", biome="the_end", pos=(14, 62, -18), sky=True, light=10, hp=17,
            inv={"bow": 1, "arrow": 48, "water_bucket": 1, "white_bed": 4},
            held="bow", offhand="shield", worn="diamond_helmet/diamond_chestplate/diamond_leggings/diamond_boots", armor_pts=20,
            entities=["end_crystal 24m (24,86,-12)", "ender_dragon 32m (0,78,0)"],
            locs={"@end_spawn": "(100,49,0)", "@fountain": "(0,61,0)"},
            dag_goal="defeat_ender_dragon", dag_step="destroy_crystals", dag_done=["activate_end_portal"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        if inject_fault:
            _inject_domain_fault_if_needed(
                ep, rng, force_act="attack ender_dragon expect: ok in 10s",
                cause="unreachable", fail_tag="attack_dragon_air",
            )
        ep.add_turn(
            need="crystals_0", plan="shoot_end_crystal", thr="ender_dragon_32m",
            act="shoot #end_crystal n=1 expect: ok in 20s",
        )
        ep.emit_res("<res> ok 4s | end_crystal destroyed")
        ep.pos = (4, 79, -2)
        ep.entities = ["ender_dragon 8m (0,64,0)"]
        ep.held = "water_bucket"
        ep.dag_step = "mlg_and_dragon_dps"
        if do_reset:
            ep.reset_to_mem_snapshot()
        else:
            ep.emit_mem(); ep.emit_obs()
        ep.emit_ev("dragon_knockback_airborne y=79")
        ep.add_turn(
            need="survive_fall", plan="water_bucket_mlg", thr="fall_damage",
            act="water_bucket_save expect: hp>=10 in 10s",
        )
        ep.emit_res("<res> ok 1s | landed safely")
        ep.pos = (3, 62, -2)
        ep.held = "bow"
        ep.emit_obs()
        ep.add_turn(
            need="dragon_hp_0", plan="shoot_perched_dragon", thr="ender_dragon_8m",
            act="shoot ender_dragon n=3 expect: ok in 25s",
        )
        ep.emit_res("<res> ok 7s | ender_dragon damaged")
        return ep.build_record()

    # sub == 3: Post-End Cities, Shulkers, Shulker Box & Elytra + Firework Rocket
    ep = EpisodeBuilder(
        rec_id=f"omni_d03_{idx:05d}", seed=seed, domain="d03_stronghold_end",
        subdomain="end_city_shulker_elytra", lang=lang, rng=rng,
        dim="end", biome="end_highlands", pos=(1120, 96, -840), sky=True, light=10,
        inv={"elytra": 1, "chest": 1, "shulker_shell": 1},
        held="elytra", offhand="shield", worn="diamond_helmet/diamond_chestplate/diamond_leggings/diamond_boots", armor_pts=20,
        entities=["shulker 5m (1124,96,-838)"],
        stations=["crafting_table"],
        locs={"@end_city": "(1120,96,-840)"},
        dag_goal="shulker_box_and_elytra", dag_step="clear_shulker", dag_done=["defeat_ender_dragon", "loot_end_ship"],
    )
    ep.emit_world(); ep.emit_mem(); ep.emit_obs()
    if inject_fault:
        _inject_domain_fault_if_needed(
            ep, rng, force_act="craft shulker_box expect: have(shulker_box)>=1 in 15s",
            cause="missing_items", fail_tag="craft_shulker_1shell",
        )
    ep.add_turn(
        need="shell:2", plan="fight_shulker", thr="shulker_5m",
        act="seq[fight shulker; collect shulker_shell radius=8] expect: have(shulker_shell)>=2 in 30s",
    )
    ep.emit_res("<res> ok 8s | +shulker_shell 1")
    ep.inv["shulker_shell"] = 2
    ep.inv["firework_rocket"] = 8
    ep.entities = []
    if do_reset:
        ep.reset_to_mem_snapshot()
    else:
        ep.emit_obs()
    ep.add_turn(
        need="shulker_box", plan="craft_fly",
        act="seq[craft shulker_box; equip elytra slot=chest; use firework_rocket] expect: have(shulker_box)>=1 in 20s",
    )
    ep.emit_res("<res> ok 3s | +shulker_box 1 elytra equipped")
    return ep.build_record()


def _gen_d04_survival_farming(idx: int, dom_idx: int, seed: int, lang: str, rng: random.Random, inject_fault: bool, do_reset: bool) -> Dict[str, Any]:
    owner, _ = _pick_players(rng)
    sub = dom_idx % 4
    px, py, pz = _rand_pos(rng)

    if sub == 0:
        # Crops: wheat/carrots/potatoes/sugar_cane/pumpkin
        crop, seed_item = rng.choice([
            ("wheat", "wheat_seeds"),
            ("carrots", "carrot"),
            ("potatoes", "potato"),
            ("sugar_cane", "sugar_cane"),
            ("pumpkin", "pumpkin_seeds"),
        ])
        ep = EpisodeBuilder(
            rec_id=f"omni_d04_{idx:05d}", seed=seed, domain="d04_survival_farming",
            subdomain=f"farm_{crop}", lang=lang, rng=rng,
            biome="plains", pos=(px, py, pz),
            inv={"iron_hoe": 1, "bone_meal": 4, seed_item: 6},
            held="iron_hoe", blocks=[f"{crop} 3m ({px+2},{py},{pz})"],
            stations=["crafting_table"],
            owner=owner, online=[owner],
            dag_goal="food_supply", dag_step="harvest_and_replant", dag_done=["farmland_ready"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        if inject_fault:
            _inject_domain_fault_if_needed(
                ep, rng, force_act="craft bread expect: have(bread)>=1 in 15s",
                cause="missing_items", fail_tag="craft_bread_early",
            )
        ep.add_turn(
            need="crop_yield", plan=f"harvest_replant_{crop}",
            act=f"harvest {crop} n=6 replant=yes expect: ok in 30s",
        )
        ep.emit_res("<res> ok 9s | harvested and replanted")
        if crop == "wheat":
            ep.inv["wheat"] = 6
            if do_reset:
                ep.reset_to_mem_snapshot()
            else:
                ep.emit_obs()
            ep.add_turn(
                need="bread:2", plan="craft_bread",
                act="craft bread n=2 expect: have(bread)>=2 in 15s",
            )
            ep.emit_res("<res> ok 1s | +bread 2 -wheat 6")
        return ep.build_record()

    if sub == 1:
        # Animal breeding using exact mc.json feed items
        mc = get_mc()
        animal = rng.choice(["cow", "sheep", "pig", "chicken"])
        feed_item = mc.farm["feed"][animal][0]
        ep = EpisodeBuilder(
            rec_id=f"omni_d04_{idx:05d}", seed=seed, domain="d04_survival_farming",
            subdomain=f"breed_{animal}", lang=lang, rng=rng,
            biome="plains", pos=(px, py, pz),
            inv={feed_item: 8, "oak_fence": 4},
            held=feed_item,
            entities=[f"{animal} 3m ({px+2},{py},{pz})", f"{animal} 4m ({px+3},{py},{pz+1})"],
            dag_goal="livestock_pen", dag_step=f"breed_{animal}", dag_done=["pen_built"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        if inject_fault:
            _maybe_inject_fault(
                ep, rng,
                bad_act=f"breed {animal} n=4 expect: ok in 15s",
                cause="missing_items", bad_need=f"{feed_item}:8", bad_plan=f"breed_{animal}_4",
                fail_tag=f"breed_{animal}",
            )
        ep.add_turn(
            need=f"bred_{animal}_2", plan=f"breed_{animal}_with_{feed_item}",
            act=f"breed {animal} n=2 expect: ok in 20s",
        )
        ep.emit_res(f"<res> ok 5s | bred 2 {animal}")
        return ep.build_record()

    if sub == 2:
        # Fishing + Smoker cooking + Eating when food low
        ep = EpisodeBuilder(
            rec_id=f"omni_d04_{idx:05d}", seed=seed, domain="d04_survival_farming",
            subdomain="fish_smoke_eat", lang=lang, rng=rng,
            biome="river", pos=(px, 63, pz), hp=15, food=9, sat=0,
            inv={"fishing_rod": 1, "salmon": 3, "coal": 4},
            held="fishing_rod", stations=["smoker"],
            blocks=[f"water 2m ({px+2},62,{pz})", f"smoker 2m ({px-2},63,{pz})"],
            dag_goal="restore_hunger", dag_step="fish_and_cook", dag_done=["smoker_placed"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        if inject_fault:
            _inject_domain_fault_if_needed(
                ep, rng, force_act="eat food=cooked_salmon expect: food>=15 in 10s",
                cause="missing_items", fail_tag="eat_raw_salmon",
            )
        ep.add_turn(
            need="cooked_salmon:3", plan="smoke_salmon_eat", thr="low_food_9",
            act="smoke salmon n=3 fuel=coal expect: have(cooked_salmon)>=3 in 35s",
        )
        ep.emit_res("<res> ok 15s | +cooked_salmon 3 -salmon 3")
        del ep.inv["salmon"]; ep.inv["cooked_salmon"] = 3
        if do_reset:
            ep.reset_to_mem_snapshot()
        else:
            ep.emit_obs()
        ep.add_turn(
            need="food>=16", plan="eat_cooked_salmon", thr="low_food_9",
            act="eat food=cooked_salmon expect: food>=15 in 10s",
        )
        ep.emit_res("<res> ok 2s | food 15/20")
        return ep.build_record()

    # sub == 3: Shield offhand + Bed placement + Set spawn + Sleep at night
    ep = EpisodeBuilder(
        rec_id=f"omni_d04_{idx:05d}", seed=seed, domain="d04_survival_farming",
        subdomain="shield_bed_spawn", lang=lang, rng=rng,
        biome="plains", pos=(px, py, pz), time_str="20:15 night", light=8,
        inv={"shield": 1, "white_bed": 1, "torch": 6},
        held="white_bed",
        dag_goal="safe_night_spawn", dag_step="offhand_shield_and_bed", dag_done=["shelter_lit"],
    )
    ep.emit_world(); ep.emit_mem(); ep.emit_obs()
    if inject_fault:
        _inject_domain_fault_if_needed(
            ep, rng, force_act="sleep at=white_bed expect: day in 15s",
            cause="no_target_known", fail_tag="sleep_unplaced_bed",
        )
    ep.add_turn(
        need="shield_offhand,spawn_set", plan="equip_shield_place_bed_sleep",
        act=f"seq[equip shield slot=offhand; place white_bed at=({px+1},{py},{pz}); set_spawn at=white_bed; sleep at=white_bed] expect: day in 25s",
    )
    ep.emit_res("<res> ok 6s | spawn set, slept until dawn")
    return ep.build_record()


def _gen_d05_villages_trading(idx: int, dom_idx: int, seed: int, lang: str, rng: random.Random, inject_fault: bool, do_reset: bool) -> Dict[str, Any]:
    owner, _ = _pick_players(rng)
    sub = dom_idx % 3
    px, py, pz = _rand_pos(rng)

    if sub == 0:
        # Villager trading grounded in mc.json farm.trades (farmer / fletcher / librarian)
        prof, offer_idx, in_item, in_n, out_item, out_n = rng.choice([
            ("farmer", 0, "wheat", 20, "emerald", 1),
            ("fletcher", 0, "stick", 32, "emerald", 1),
            ("librarian", 0, "paper", 24, "emerald", 1),
            ("librarian", 1, "emerald", 9, "bookshelf", 1),
        ])
        ep = EpisodeBuilder(
            rec_id=f"omni_d05_{idx:05d}", seed=seed, domain="d05_villages_trading",
            subdomain=f"trade_{prof}", lang=lang, rng=rng,
            biome="plains", pos=(px, py, pz),
            inv={in_item: in_n, "bread": 4},
            held=in_item,
            entities=[f"villager 4m ({px+3},{py},{pz})", f"iron_golem 9m ({px+8},{py},{pz})"],
            locs={"@village": f"({px},{py},{pz})"},
            owner=owner, online=[owner],
            dag_goal="village_emeralds", dag_step=f"trade_{prof}", dag_done=["find_village"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        ep.emit_chat(owner, _say_tr(
            lang,
            f"echange avec le villageois {prof} pour obtenir {out_n} {fr_label(out_item)}",
            f"trade with the {prof} villager to get {out_n} {out_item}",
            f"trade avec le villager {prof} pour get {out_n} {out_item}",
        ))
        if inject_fault:
            _maybe_inject_fault(
                ep, rng,
                bad_act=f"trade #villager {offer_idx} n=3 expect: have({out_item})>={out_n * 3} in 15s",
                cause="missing_items", bad_need=f"{in_item}:{in_n * 3}", bad_plan="trade_3x",
                fail_tag="trade_villager",
            )
        ep.add_turn(
            need=f"{out_item}:{out_n}", plan=f"trade_{prof}_once",
            say=_say_tr(lang, f"J'echange {in_n} {fr_label(in_item)} contre {out_n} {fr_label(out_item)}.", f"Trading {in_n} {in_item} for {out_n} {out_item}.", f"Je trade {in_n} {in_item} pour {out_n} {out_item}."),
            say_to=owner,
            act=f"trade #villager {offer_idx} n=1 expect: have({out_item})>={out_n} in 15s",
        )
        ep.emit_res(f"<res> ok 2s | +{out_item} {out_n} -{in_item} {in_n}")
        return ep.build_record()

    if sub == 1:
        # Iron Golem awareness & safe village pathing
        ep = EpisodeBuilder(
            rec_id=f"omni_d05_{idx:05d}", seed=seed, domain="d05_villages_trading",
            subdomain="iron_golem_safety", lang=lang, rng=rng,
            biome="savanna", pos=(px, py, pz), hp=16,
            inv={"emerald": 12, "bread": 6, "iron_sword": 1},
            held="emerald", offhand="shield",
            entities=[f"iron_golem 4m ({px+3},{py},{pz})", f"villager 8m ({px+7},{py},{pz+2})"],
            dag_goal="safe_village_trade", dag_step="avoid_golem_aggro", dag_done=["find_village"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        if inject_fault:
            _inject_domain_fault_if_needed(
                ep, rng, force_act="attack iron_golem expect: ok in 10s",
                cause="danger", fail_tag="provoke_golem",
            )
        ep.add_turn(
            need="safe_villager_access", plan="avoid_golem_goto_villager", thr="iron_golem_4m",
            act="seq[avoid iron_golem radius=6; goto #villager dist=2] expect: ok in 25s",
        )
        ep.emit_res("<res> ok 5s | reached villager safely")
        return ep.build_record()

    # sub == 2: Village Raid Defense (Pillager + Ravager)
    ep = EpisodeBuilder(
        rec_id=f"omni_d05_{idx:05d}", seed=seed, domain="d05_villages_trading",
        subdomain="raid_defense", lang=lang, rng=rng,
        biome="plains", pos=(px, py, pz), hp=14, food=14,
        inv={"diamond_sword": 1, "bow": 1, "arrow": 30},
        held="diamond_sword", offhand="shield", worn="iron_helmet/iron_chestplate/iron_leggings/iron_boots", armor_pts=15,
        entities=[f"pillager 9m ({px+8},{py},{pz})", f"ravager 14m ({px+12},{py},{pz+3})"],
        dag_goal="defend_village_raid", dag_step="clear_pillagers", dag_done=["ring_bell"],
    )
    ep.emit_world(); ep.emit_mem(); ep.emit_obs()
    if inject_fault:
        _inject_domain_fault_if_needed(
            ep, rng, force_act="fight ravager expect: ok in 20s",
            cause="danger", fail_tag="melee_ravager_early",
        )
    ep.add_turn(
        need="raid_wave_clear", plan="shield_clear_pillager", thr="pillager_9m,ravager_14m",
        act="seq[shield dur=3s; fight pillager] expect: ok in 30s",
    )
    ep.emit_res("<res> ok 8s | pillager defeated")
    ep.entities = [f"ravager 10m ({px+9},{py},{pz+2})"]
    if do_reset:
        ep.reset_to_mem_snapshot()
    else:
        ep.emit_obs()
    ep.add_turn(
        need="ravager_down", plan="range_shoot_ravager", thr="ravager_10m",
        act="shoot ravager n=3 expect: ok in 25s",
    )
    ep.emit_res("<res> ok 7s | ravager defeated")
    return ep.build_record()


def _gen_d06_enchanting_alchemy(idx: int, dom_idx: int, seed: int, lang: str, rng: random.Random, inject_fault: bool, do_reset: bool) -> Dict[str, Any]:
    owner, _ = _pick_players(rng)
    sub = dom_idx % 3
    px, py, pz = _rand_pos(rng)

    if sub == 0:
        # Enchanting table + 15 bookshelves + Lapis Lazuli
        ep = EpisodeBuilder(
            rec_id=f"omni_d06_{idx:05d}", seed=seed, domain="d06_enchanting_alchemy",
            subdomain="enchant_15_bookshelves", lang=lang, rng=rng,
            biome="plains", pos=(px, py, pz),
            inv={"diamond_pickaxe": 1, "lapis_lazuli": 9, "bookshelf": 2},
            held="bookshelf", stations=["enchanting_table"],
            blocks=[f"enchanting_table 2m ({px+2},{py},{pz})"],
            dag_goal="enchant_lvl30", dag_step="place_bookshelves_enchant", dag_done=["craft_enchanting_table", "bookshelves_13"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        if inject_fault:
            _maybe_inject_fault(
                ep, rng,
                bad_act="enchant diamond_pickaxe level=3 expect: ok in 15s",
                cause="missing_items", bad_need="bookshelves_15", bad_plan="enchant_lvl3_early",
                fail_tag="enchant",
            )
        ep.add_turn(
            need="lvl3_ench", plan="place_shelf_ench",
            act=f"seq[place bookshelf at=({px+3},{py},{pz}); place bookshelf at=({px+3},{py+1},{pz}); enchant diamond_pickaxe level=3] expect: ok in 25s",
        )
        ep.emit_res("<res> ok 4s | enchanted diamond_pickaxe level 3 (-3 lapis_lazuli)")
        return ep.build_record()

    if sub == 1:
        # Anvil repair with material or enchanted_book
        tool, repair_mat = rng.choice([
            ("diamond_pickaxe", "diamond"),
            ("diamond_sword", "enchanted_book"),
            ("iron_pickaxe", "iron_ingot"),
            ("elytra", "phantom_membrane"),
        ])
        ep = EpisodeBuilder(
            rec_id=f"omni_d06_{idx:05d}", seed=seed, domain="d06_enchanting_alchemy",
            subdomain="anvil_repair", lang=lang, rng=rng,
            biome="plains", pos=(px, py, pz),
            inv={tool: 1, repair_mat: 2},
            held=tool, stations=["anvil"],
            blocks=[f"anvil 2m ({px+1},{py},{pz})"],
            dag_goal="maintain_gear", dag_step="anvil_repair", dag_done=["place_anvil"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        if inject_fault:
            _inject_domain_fault_if_needed(
                ep, rng, force_act=f"repair {tool} with=cobblestone expect: ok in 15s",
                cause="missing_items", fail_tag="repair_wrong_mat",
            )
        ep.add_turn(
            need=f"repaired_{tool}", plan=f"anvil_repair_{tool}",
            act=f"repair {tool} with={repair_mat} expect: ok in 15s",
        )
        ep.emit_res(f"<res> ok 2s | repaired {tool} with {repair_mat}")
        return ep.build_record()

    # sub == 2: Brewing Stand — Fire Resistance / Slow Falling / Strength / Healing / Night Vision
    pot_name, ingr, dur_note, purpose = POTION_SPECS[idx % len(POTION_SPECS)]
    ep = EpisodeBuilder(
        rec_id=f"omni_d06_{idx:05d}", seed=seed, domain="d06_enchanting_alchemy",
        subdomain=f"brew_{pot_name}", lang=lang, rng=rng,
        biome="plains", pos=(px, py, pz),
        inv={"glass_bottle": 3, "nether_wart": 1, ingr: 1},
        held="glass_bottle", stations=["brewing_stand"],
        blocks=[f"brewing_stand 2m ({px+1},{py},{pz})"],
        owner=owner, online=[owner],
        dag_goal=f"potion_{pot_name}", dag_step="brew_batch", dag_done=["brewing_stand", "nether_wart"],
    )
    ep.emit_world(); ep.emit_mem(); ep.emit_obs()
    ep.emit_chat(owner, _say_tr(
        lang,
        f"prepare 3 potions de {pot_name.replace('_', ' ')} a l'alambic",
        f"brew 3 {pot_name.replace('_', ' ')} potions at the brewing stand",
        f"brew 3 potions {pot_name.replace('_', ' ')} au brewing stand stp",
    ))
    if inject_fault:
        _inject_domain_fault_if_needed(
            ep, rng, force_act=f"brew {pot_name} n=6 expect: ok in 30s",
            cause="missing_items", fail_tag="brew_over_cap",
        )
    ep.add_turn(
        need="pot:3", plan="brew_pot",
        say=_say_tr(
            lang,
            f"Je lance 3 potions de {pot_name.replace('_', ' ')} avec {ingr.replace('_', ' ')} ({purpose}).",
            f"Brewing 3 {pot_name.replace('_', ' ')} potions with {ingr.replace('_', ' ')} ({dur_note}).",
            f"Je brew 3 {pot_name.replace('_', ' ')} avec {ingr.replace('_', ' ')}.",
        ),
        say_to=owner,
        act=f"brew {pot_name} n=3 expect: ok in 35s",
    )
    ep.emit_res(f"<res> ok 18s | brewed 3 {pot_name}")
    return ep.build_record()


def _gen_d07_combat_bosses(idx: int, dom_idx: int, seed: int, lang: str, rng: random.Random, inject_fault: bool, do_reset: bool) -> Dict[str, Any]:
    owner, _ = _pick_players(rng)
    sub = dom_idx % 5
    px, py, pz = _rand_pos(rng)

    if sub == 0:
        # Creeper spacing (flee + bow) OR Skeleton shield
        mob = "creeper" if (dom_idx // 5) % 2 == 0 else "skeleton"
        ep = EpisodeBuilder(
            rec_id=f"omni_d07_{idx:05d}", seed=seed, domain="d07_combat_bosses",
            subdomain=f"pve_{mob}", lang=lang, rng=rng,
            biome="plains", pos=(px, py, pz), time_str="22:10 night", light=5, hp=16,
            inv={"iron_sword": 1, "bow": 1, "arrow": 16},
            held="bow" if mob == "creeper" else "iron_sword", offhand="shield",
            worn="iron_helmet/iron_chestplate/iron_leggings/iron_boots", armor_pts=15,
            entities=[f"{mob} 4m ({px+3},{py},{pz})"],
            dag_goal="survive_night", dag_step=f"counter_{mob}", dag_done=["iron_gear"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        if inject_fault:
            _inject_domain_fault_if_needed(
                ep, rng, force_act=f"attack {mob} expect: ok in 10s",
                cause="danger", fail_tag=f"rush_{mob}",
            )
        if mob == "creeper":
            ep.add_turn(
                need="safe_spacing", plan="flee_creeper_then_shoot", thr="creeper_4m",
                act="seq[flee creeper dist=10; shoot creeper n=2] expect: ok in 25s",
            )
            ep.emit_res("<res> ok 6s | creeper neutralized at range")
        else:
            ep.add_turn(
                need="block_arrow_melee", plan="shield_then_fight_skel", thr="skeleton_4m",
                act="seq[shield dur=2s; fight skeleton] expect: ok in 25s",
            )
            ep.emit_res("<res> ok 7s | skeleton defeated")
        return ep.build_record()

    if sub == 1:
        # Enderman safe aim OR Witch burst
        mob = "enderman" if (dom_idx // 5) % 2 == 0 else "witch"
        ep = EpisodeBuilder(
            rec_id=f"omni_d07_{idx:05d}", seed=seed, domain="d07_combat_bosses",
            subdomain=f"pve_{mob}", lang=lang, rng=rng,
            biome="swamp" if mob == "witch" else "warped_forest",
            dim="nether" if mob == "enderman" else "overworld",
            pos=(px // 2, py, pz // 2), hp=15, food=14,
            inv={"diamond_sword": 1, "cobblestone": 12, "cooked_beef": 5},
            held="diamond_sword", offhand="shield",
            worn="iron_helmet/iron_chestplate/iron_leggings/iron_boots", armor_pts=15,
            entities=[f"{mob} 6m ({px//2+5},{py},{pz//2})"],
            dag_goal="clear_hostile", dag_step=f"tactic_{mob}", dag_done=["diamond_sword"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        if mob == "enderman":
            ep.add_turn(
                need="ender_pearl", plan="build_2high_cover_fight", thr="enderman_6m",
                act=f"seq[place cobblestone at=({px//2},{py+2},{pz//2}); fight enderman] expect: ok in 30s",
            )
            ep.emit_res("<res> ok 10s | enderman defeated")
        else:
            ep.add_turn(
                need="out_dps_witch", plan="eat_then_rush_witch", thr="witch_6m",
                act="seq[eat food=cooked_beef; fight witch] expect: ok in 25s",
            )
            ep.emit_res("<res> ok 8s | witch defeated")
        return ep.build_record()

    if sub == 2:
        # Warden stealth (Deep Dark — NEVER melee blindly, avoid + retreat!)
        ep = EpisodeBuilder(
            rec_id=f"omni_d07_{idx:05d}", seed=seed, domain="d07_combat_bosses",
            subdomain="warden_stealth", lang=lang, rng=rng,
            biome="deep_dark", pos=(px, -48, pz), sky=False, light=3, hp=18,
            inv={"white_wool": 16, "diamond_pickaxe": 1, "cooked_beef": 8},
            held="white_wool", offhand="shield",
            worn="diamond_helmet/diamond_chestplate/diamond_leggings/diamond_boots", armor_pts=20,
            entities=[f"warden 14m ({px+12},-48,{pz+5})"],
            locs={"@safe_tunnel": f"({px-30},-48,{pz-20})"},
            dag_goal="escape_deep_dark", dag_step="avoid_warden", dag_done=["loot_ancient_city"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        if inject_fault:
            _maybe_inject_fault(
                ep, rng,
                bad_act="attack warden expect: ok in 10s",
                cause="danger", bad_need="stealth_evasion", bad_plan="melee_warden_error",
                fail_tag="attack_warden", thr="warden_14m",
            )
        ep.add_turn(
            need="zero_warden_aggro", plan="avoid_warden_retreat", thr="warden_14m",
            act="seq[avoid warden radius=24; retreat to=@safe_tunnel] expect: ok in 30s",
        )
        ep.emit_res("<res> ok 9s | escaped warden range")
        return ep.build_record()

    if sub == 3:
        # 1.21.11 Trial Chamber: Breeze -> Breeze Rod + Heavy Core -> Craft Mace + Wind Charge
        ep = EpisodeBuilder(
            rec_id=f"omni_d07_{idx:05d}", seed=seed, domain="d07_combat_bosses",
            subdomain="trial_chamber_breeze_mace", lang=lang, rng=rng,
            biome="plains", pos=(px, -22, pz), sky=False, light=10, hp=18,
            inv={"diamond_sword": 1, "heavy_core": 1, "wind_charge": 8},
            held="diamond_sword", offhand="shield",
            worn="diamond_helmet/diamond_chestplate/iron_leggings/iron_boots", armor_pts=18,
            stations=["crafting_table"],
            entities=[f"breeze 6m ({px+5},-22,{pz})"],
            dag_goal="craft_121_mace", dag_step="defeat_breeze", dag_done=["trial_vault_heavy_core"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        if inject_fault:
            _inject_domain_fault_if_needed(
                ep, rng, force_act="craft mace expect: have(mace)>=1 in 15s",
                cause="missing_items", fail_tag="craft_mace_no_rod",
            )
        ep.add_turn(
            need="breeze_rod:1", plan="melee_breeze_collect", thr="breeze_6m",
            act="seq[fight breeze; collect breeze_rod radius=8] expect: have(breeze_rod)>=1 in 30s",
        )
        ep.emit_res("<res> ok 9s | +breeze_rod 2")
        ep.inv["breeze_rod"] = 2
        ep.entities = []
        if do_reset:
            ep.reset_to_mem_snapshot()
        else:
            ep.emit_obs()
        ep.add_turn(
            need="mace:1", plan="craft_mace",
            act="seq[craft mace; equip mace; use wind_charge] expect: have(mace)>=1 in 20s",
        )
        ep.emit_res("<res> ok 2s | +mace 1 -heavy_core 1 -breeze_rod 1")
        return ep.build_record()

    # sub == 4: Wither Boss OR Ocean Drowned/Trident
    if (dom_idx // 5) % 2 == 0:
        ep = EpisodeBuilder(
            rec_id=f"omni_d07_{idx:05d}", seed=seed, domain="d07_combat_bosses",
            subdomain="wither_boss", lang=lang, rng=rng,
            biome="plains", pos=(px, -40, pz), sky=False, light=9, hp=15, food=14,
            inv={"bow": 1, "arrow": 40, "golden_apple": 3},
            held="bow", offhand="shield",
            worn="netherite_helmet/netherite_chestplate/diamond_leggings/diamond_boots", armor_pts=20,
            entities=[f"wither 14m ({px+12},-38,{pz})"],
            dag_goal="nether_star", dag_step="wither_phase1_bow", dag_done=["wither_skulls_3", "soul_sand_4"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        ep.add_turn(
            need="wither_phase2", plan="eat_gapple_shoot_wither", thr="wither_14m",
            act="seq[eat food=golden_apple; shoot wither n=4] expect: ok in 30s",
        )
        ep.emit_res("<res> ok 8s | wither half hp, entering melee phase")
        ep.emit_obs()
        ep.add_turn(
            need="nether_star:1", plan="equip_sword_finish_wither", thr="wither_6m",
            act="seq[equip diamond_sword; fight wither] expect: ok in 35s",
        )
        ep.emit_res("<res> ok 14s | wither defeated")
        return ep.build_record()

    ep = EpisodeBuilder(
        rec_id=f"omni_d07_{idx:05d}", seed=seed, domain="d07_combat_bosses",
        subdomain="ocean_drowned_trident", lang=lang, rng=rng,
        biome="deep_ocean", pos=(px, 48, pz), sky=False, light=6, hp=16, air=8,
        inv={"diamond_sword": 1, "trident": 1, "cooked_salmon": 6},
        held="diamond_sword", offhand="shield",
        worn="iron_helmet/iron_chestplate/iron_leggings/iron_boots", armor_pts=15,
        entities=[f"drowned 6m ({px+5},48,{pz})"],
        dag_goal="ocean_combat", dag_step="air_safety_then_drowned", dag_done=["ocean_entry"],
    )
    ep.emit_world(); ep.emit_mem(); ep.emit_obs()
    ep.add_turn(
        need="air>=18", plan="swim_up", thr="air_8",
        act="swim_up expect: air>=18 in 12s",
    )
    ep.emit_res("<res> ok 3s | surfaced air 20/20")
    ep.pos = (px, 63, pz); ep.air = 20
    ep.emit_obs()
    ep.add_turn(
        need="clear_drowned", plan="equip_trident_fight_drowned", thr="drowned_6m",
        act="seq[equip trident; fight drowned] expect: ok in 25s",
    )
    ep.emit_res("<res> ok 7s | drowned defeated")
    return ep.build_record()


def _gen_d08_building_logistics(idx: int, dom_idx: int, seed: int, lang: str, rng: random.Random, inject_fault: bool, do_reset: bool) -> Dict[str, Any]:
    owner, _ = _pick_players(rng)
    sub = dom_idx % 3
    px, py, pz = _rand_pos(rng)

    if sub == 0:
        # Validated DSL Blueprint (ZERO freeform JS!): blueprint -> materials -> build
        bp_name, bp_body, mat_inv = rng.choice([
            (
                "hut",
                "blueprint hut size=(5,4,5) { palette w=oak_planks f=cobblestone g=glass; floor f ((0,0,0),(4,0,4)); wall w (0,1,0) (4,1,0) h=2; wall w (0,1,4) (4,1,4) h=2; wall w (0,1,1) (0,1,3) h=2; wall w (4,1,1) (4,1,3) h=2; roof flat w ((0,3,0),(4,3,4)); door oak_door (2,1,0) facing=north }",
                {"oak_planks": 64, "cobblestone": 32, "oak_door": 1},
            ),
            (
                "watchtower",
                "blueprint watchtower size=(5,6,5) { palette s=cobblestone p=oak_planks; floor s ((0,0,0),(4,0,4)); pillar s (0,1,0) h=4; pillar s (4,1,0) h=4; pillar s (0,1,4) h=4; pillar s (4,1,4) h=4; floor p ((0,5,0),(4,5,4)) }",
                {"cobblestone": 64, "oak_planks": 32},
            ),
        ])
        ep = EpisodeBuilder(
            rec_id=f"omni_d08_{idx:05d}", seed=seed, domain="d08_building_logistics",
            subdomain=f"dsl_blueprint_{bp_name}", lang=lang, rng=rng,
            biome="plains", pos=(px, py, pz),
            inv=mat_inv, held="oak_planks",
            owner=owner, online=[owner],
            dag_goal=f"build_{bp_name}", dag_step="define_blueprint", dag_done=["gather_blocks"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        ep.emit_chat(owner, _say_tr(
            lang,
            f"construis un abri {bp_name} avec un plan DSL valide ici",
            f"build a {bp_name} using a valid DSL blueprint here",
            f"build un {bp_name} avec un blueprint DSL valide ici stp",
        ))
        ep.add_turn(
            need="blueprint_materials_ok", plan=f"define_bp_check_mat_{bp_name}",
            meta_lines=[bp_body],
            say=_say_tr(lang, "Plan enregistre, je verifie les materiaux avant de construire.", "Blueprint saved, checking materials before building.", "Blueprint save, je check les materials avant de build."),
            say_to=owner,
            query=f"materials {bp_name}",
        )
        ep.emit_res("<res q> missing: none (all materials in inventory)")
        ep.dag_step = f"execute_build_{bp_name}"
        if do_reset:
            ep.reset_to_mem_snapshot()
        else:
            ep.emit_obs()
        ep.add_turn(
            need=f"built_{bp_name}", plan=f"build_{bp_name}",
            meta_lines=[bp_body] if do_reset else (),
            act=f"build {bp_name} at=({px+2},{py},{pz}) facing=south expect: ok in 60s",
        )
        ep.emit_res(f"<res> ok 22s | built {bp_name}")
        return ep.build_record()

    if sub == 1:
        # Bridge across gap + safe stairs tunnel
        direction = rng.choice(["north", "south", "east", "west"])
        length = rng.randint(6, 10)
        ep = EpisodeBuilder(
            rec_id=f"omni_d08_{idx:05d}", seed=seed, domain="d08_building_logistics",
            subdomain="bridge_and_tunnel", lang=lang, rng=rng,
            biome="mountains", pos=(px, 78, pz),
            inv={"cobblestone": length + 12, "iron_pickaxe": 1, "torch": 12},
            held="cobblestone",
            dag_goal="cross_ravine", dag_step="build_bridge", dag_done=["gather_cobble"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        if inject_fault:
            _maybe_inject_fault(
                ep, rng,
                bad_act=f"goto ({px+length+2},78,{pz}) expect: ok in 15s",
                cause="no_path", bad_need="bridge_blocks", bad_plan="walk_across_gap",
                fail_tag="goto",
            )
        ep.add_turn(
            need=f"bridge_{length}", plan=f"sneak_bridge_{direction}_{length}",
            act=f"bridge {direction} {length} block=cobblestone expect: ok in 35s",
        )
        ep.emit_res(f"<res> ok 11s | bridged {length} blocks {direction}")
        return ep.build_record()

    # sub == 2: Sorted chests & base logistics
    ep = EpisodeBuilder(
        rec_id=f"omni_d08_{idx:05d}", seed=seed, domain="d08_building_logistics",
        subdomain="sorted_chest_logistics", lang=lang, rng=rng,
        biome="plains", pos=(px, py, pz),
        inv={"iron_ingot": 18, "coal": 24, "diamond": 5},
        held="iron_ingot",
        chests=[f"@base ({px+2},{py},{pz}) free 20/27"],
        store="@base=[oak_planks:32]",
        dag_goal="sort_base_storage", dag_step="store_and_sort", dag_done=["place_chests"],
    )
    ep.emit_world(); ep.emit_mem(); ep.emit_obs()
    if inject_fault:
        _inject_domain_fault_if_needed(
            ep, rng, force_act="take diamond n=10 chest=@base expect: have(diamond)>=10 in 15s",
            cause="missing_items", fail_tag="take_base",
        )
    ep.add_turn(
        need="ores_stored_sorted", plan="store_ores_sort_chest",
        act="seq[store chest=@base filter=[iron_ingot,coal,diamond]; sort chest=@base] expect: ok in 25s",
    )
    ep.emit_res("<res> ok 4s | stored ores and sorted @base")
    return ep.build_record()


def _gen_d09_redstone_automation(idx: int, dom_idx: int, seed: int, lang: str, rng: random.Random, inject_fault: bool, do_reset: bool) -> Dict[str, Any]:
    owner, _ = _pick_players(rng)
    sub = dom_idx % 3
    px, py, pz = _rand_pos(rng)

    if sub == 0:
        # 1.21.11 Crafter auto-crafting setup (exact mc.json recipe: crafting_table:1, redstone:2, dropper:1, iron_ingot:5)
        ep = EpisodeBuilder(
            rec_id=f"omni_d09_{idx:05d}", seed=seed, domain="d09_redstone_automation",
            subdomain="crafter_121_autocraft", lang=lang, rng=rng,
            biome="plains", pos=(px, py, pz),
            inv={"crafting_table": 1, "redstone": 6, "dropper": 1, "iron_ingot": 5},
            held="redstone", stations=["crafting_table"],
            blocks=[f"crafting_table 2m ({px+1},{py},{pz})"],
            owner=owner, online=[owner],
            dag_goal="auto_crafter_line", dag_step="craft_and_wire_crafter", dag_done=["gather_redstone"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        ep.emit_chat(owner, _say_tr(
            lang,
            "fabrique un crafter 1.21, pose-le avec un levier et active-le",
            "craft a 1.21 crafter, place it with a lever and trigger it",
            "craft un crafter 1.21, place-le avec un lever et active-le",
        ))
        if inject_fault:
            _inject_domain_fault_if_needed(
                ep, rng, force_act=f"place crafter at=({px+2},{py},{pz}) expect: ok in 15s",
                cause="missing_items", fail_tag="place_uncrafted_crafter",
            )
        ep.add_turn(
            need="crafter:1", plan="craft_121_crafter",
            say=_say_tr(lang, "Je fabrique le fabricateur avec l'etabli, le distributeur, le fer et la redstone.", "Crafting the crafter using crafting table, dropper, iron and redstone.", "Je craft le crafter avec les 4 ingredients exacts."),
            say_to=owner,
            act="craft crafter expect: have(crafter)>=1 in 15s",
        )
        ep.emit_res("<res> ok 1s | +crafter 1 -crafting_table 1 -dropper 1 -iron_ingot 5 -redstone 2")
        del ep.inv["crafting_table"]; del ep.inv["dropper"]; del ep.inv["iron_ingot"]
        ep.inv["redstone"] = 4; ep.inv["crafter"] = 1; ep.inv["lever"] = 1
        if do_reset:
            ep.reset_to_mem_snapshot()
        else:
            ep.emit_obs()
        ep.add_turn(
            need="crafter_triggered", plan="place_crafter_lever_pulse",
            act=f"seq[place crafter at=({px+2},{py},{pz}); place lever at=({px+2},{py+1},{pz}); use air on=lever] expect: ok in 20s",
        )
        ep.emit_res("<res> ok 3s | crafter placed and pulsed")
        return ep.build_record()

    if sub == 1:
        # Semi-auto farm with Observer + Piston + Hopper + Comparator
        ep = EpisodeBuilder(
            rec_id=f"omni_d09_{idx:05d}", seed=seed, domain="d09_redstone_automation",
            subdomain="observer_piston_hopper", lang=lang, rng=rng,
            biome="plains", pos=(px, py, pz),
            inv={"observer": 1, "piston": 1, "hopper": 1},
            held="observer",
            dag_goal="semi_auto_sugarcane", dag_step="place_redstone_line", dag_done=["craft_redstone_parts"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        if inject_fault:
            _maybe_inject_fault(
                ep, rng,
                bad_act=f"place sticky_piston at=({px+2},{py+1},{pz}) expect: ok in 15s",
                cause="missing_items", bad_need="piston:1", bad_plan="place_missing_sticky_piston",
                fail_tag="place_sticky_piston",
            )
        ep.add_turn(
            need="farm_wired", plan="place_piston_observer_hopper",
            act=f"seq[place hopper at=({px+2},{py},{pz}); place piston at=({px+2},{py+1},{pz}); place observer at=({px+2},{py+2},{pz})] expect: ok in 25s",
        )
        ep.emit_res("<res> ok 4s | redstone farm module built")
        return ep.build_record()

    # sub == 2: Rails, Powered Rails & Minecart transport
    ep = EpisodeBuilder(
        rec_id=f"omni_d09_{idx:05d}", seed=seed, domain="d09_redstone_automation",
        subdomain="rail_minecart_line", lang=lang, rng=rng,
        biome="plains", pos=(px, py, pz),
        inv={"gold_ingot": 6, "redstone": 2, "stick": 2, "minecart": 1},
        held="gold_ingot", stations=["crafting_table"],
        blocks=[f"crafting_table 2m ({px+1},{py},{pz})"],
        dag_goal="minecart_line", dag_step="craft_powered_rail_place", dag_done=["clear_track"],
    )
    ep.emit_world(); ep.emit_mem(); ep.emit_obs()
    if inject_fault:
        _inject_domain_fault_if_needed(
            ep, rng, force_act=f"place powered_rail at=({px+2},{py},{pz}) expect: ok in 15s",
            cause="missing_items", fail_tag="place_uncrafted_rail",
        )
    ep.add_turn(
        need="p_rail:6", plan="craft_lay_rail",
        act=f"seq[craft powered_rail; place powered_rail at=({px+2},{py},{pz}); place rail at=({px+3},{py},{pz}); use minecart on=rail] expect: ok in 25s",
    )
    ep.emit_res("<res> ok 5s | powered rail and minecart deployed")
    return ep.build_record()


def _gen_d10_exploration_nav(idx: int, dom_idx: int, seed: int, lang: str, rng: random.Random, inject_fault: bool, do_reset: bool) -> Dict[str, Any]:
    owner, _ = _pick_players(rng)
    sub = dom_idx % 4
    px, py, pz = _rand_pos(rng)

    if sub == 0:
        # Ocean boat travel & shipwreck exploration
        ep = EpisodeBuilder(
            rec_id=f"omni_d10_{idx:05d}", seed=seed, domain="d10_exploration_nav",
            subdomain="ocean_boat_shipwreck", lang=lang, rng=rng,
            biome="beach", pos=(px, 63, pz),
            inv={"oak_planks": 8, "cooked_beef": 6, "iron_pickaxe": 1},
            held="oak_planks", stations=["crafting_table"],
            blocks=[f"water 3m ({px+3},62,{pz})", f"crafting_table 2m ({px-1},63,{pz})"],
            dag_goal="loot_shipwreck", dag_step="craft_launch_boat", dag_done=["reach_coast"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        if inject_fault:
            _inject_domain_fault_if_needed(
                ep, rng, force_act="use oak_boat on=water expect: ok in 10s",
                cause="missing_items", fail_tag="use_uncrafted_boat",
            )
        ep.add_turn(
            need="boat:1", plan="craft_sail",
            act="seq[craft oak_boat; use oak_boat on=water; explore prefer=ocean radius=48] expect: ok in 45s",
        )
        ep.emit_res("<res> ok 18s | ocean explored, shipwreck spotted")
        return ep.build_record()

    if sub == 1:
        # 8:1 Nether <-> Overworld portal coordinate linking math!
        ow_x = rng.randint(-640, 640) * 2
        ow_z = rng.randint(-640, 640) * 2
        nx = ow_x // 8
        nz = ow_z // 8
        ep = EpisodeBuilder(
            rec_id=f"omni_d10_{idx:05d}", seed=seed, domain="d10_exploration_nav",
            subdomain="nether_8to1_portal_link", lang=lang, rng=rng,
            dim="nether", biome="nether_wastes", pos=(nx - 14, 64, nz + 10), sky=False, light=8,
            inv={"obsidian": 10, "flint_and_steel": 1, "cobblestone": 32},
            held="obsidian",
            locs={"@ow_target": f"({ow_x},64,{ow_z})", "@nether_link": f"({nx},64,{nz})"},
            owner=owner, online=[owner],
            dag_goal="link_portal_8to1", dag_step="goto_linked_nether_coords", dag_done=["compute_div8"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        ep.emit_chat(owner, _say_tr(
            lang,
            f"relie un portail du Nether vers ({ow_x}, 64, {ow_z}) en Overworld",
            f"link a Nether portal to Overworld ({ow_x}, 64, {ow_z})",
            f"link un Nether portal vers Overworld ({ow_x}, 64, {ow_z}) en 8:1",
        ))
        ep.add_turn(
            need=f"nether_pos_{nx}_{nz}", plan=f"goto_8to1_{nx}_{nz}",
            say=_say_tr(
                lang,
                f"Rapport 8:1 : ({ow_x}/8, {ow_z}/8) donne ({nx}, 64, {nz}) dans le Nether, j'y vais.",
                f"8:1 ratio: ({ow_x}/8, {ow_z}/8) gives Nether ({nx}, 64, {nz}), heading there.",
                f"Ratio 8:1 : cible Nether ({nx}, 64, {nz}), je goto.",
            ),
            say_to=owner,
            act=f"goto ({nx},64,{nz}) dist=2 expect: ok in 45s",
        )
        ep.emit_res(f"<res> ok 14s | arrived ({nx},64,{nz})")
        ep.pos = (nx, 64, nz)
        if do_reset:
            ep.reset_to_mem_snapshot()
        else:
            ep.emit_obs()
        ep.add_turn(
            need="linked_portal", plan="place_obsidian_ignite",
            meta_lines=[f"mark portal_link at=({nx},64,{nz})"],
            act=f"seq[place obsidian at=({nx+1},64,{nz}); use flint_and_steel on=obsidian] expect: ok in 20s",
        )
        ep.emit_res("<res> ok 3s | linked portal lit")
        return ep.build_record()

    if sub == 2:
        # @last_death corpse-run using pinned <mem LOC: @last_death=(...)>
        dx, dy, dz = px + rng.randint(35, 95), rng.randint(12, 64), pz + rng.randint(-95, -35)
        ep = EpisodeBuilder(
            rec_id=f"omni_d10_{idx:05d}", seed=seed, domain="d10_exploration_nav",
            subdomain="corpse_run_last_death", lang=lang, rng=rng,
            biome="plains", pos=(px, 64, pz),
            inv={"bread": 4, "wooden_sword": 1},
            held="wooden_sword",
            locs={"@base": f"({px},64,{pz})", "@last_death": f"({dx},{dy},{dz})"},
            dag_goal="recover_death_loot", dag_step="run_to_last_death", dag_done=["respawn_at_base"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        ep.emit_ev(f"respawned ; death_loot at @last_death ({dx},{dy},{dz})")
        ep.add_turn(
            need="recover_gear", plan="goto_last_death_collect",
            act="goto @last_death dist=2 expect: ok in 90s",
        )
        ep.emit_res("<res> ok 28s | arrived @last_death")
        ep.pos = (dx, dy, dz)
        if do_reset:
            ep.reset_to_mem_snapshot()
        else:
            ep.emit_obs()
        ep.add_turn(
            need="diamond_pickaxe:1", plan="collect_loot_equip_best",
            act="seq[collect diamond_pickaxe radius=8; equip_best slot=armor] expect: have(diamond_pickaxe)>=1 in 20s",
        )
        ep.emit_res("<res> ok 3s | +diamond_pickaxe 1 armor equipped")
        return ep.build_record()

    # sub == 3: Structure discovery (ruined portal / temple / mineshaft) + mark + scan
    struct = rng.choice(["ruined_portal", "desert_temple", "mineshaft"])
    ep = EpisodeBuilder(
        rec_id=f"omni_d10_{idx:05d}", seed=seed, domain="d10_exploration_nav",
        subdomain=f"explore_{struct}", lang=lang, rng=rng,
        biome="desert" if struct == "desert_temple" else "plains", pos=(px, py, pz),
        inv={"iron_pickaxe": 1, "torch": 16, "cooked_beef": 8},
        held="iron_pickaxe",
        dag_goal=f"scout_{struct}", dag_step="explore_and_mark", dag_done=["base_ready"],
    )
    ep.emit_world(); ep.emit_mem(); ep.emit_obs()
    ep.add_turn(
        need=f"locate_{struct}", plan="explore_unexplored",
        act="explore prefer=unexplored radius=48 expect: ok in 45s",
    )
    ep.emit_res(f"<res> ok 16s | spotted {struct}")
    ep.pos = (px + 32, py, pz - 18)
    ep.emit_obs()
    ep.add_turn(
        need=f"mark_{struct}", plan="mark_and_scan_area",
        meta_lines=[f"mark {struct}"],
        query="scan radius=16",
    )
    ep.emit_res(f"<res q> chest at ({px+34},{py},{pz-17})")
    return ep.build_record()


def _gen_d11_social_security(idx: int, dom_idx: int, seed: int, lang: str, rng: random.Random, inject_fault: bool, do_reset: bool) -> Dict[str, Any]:
    owner, intruder = _pick_players(rng)
    sub = dom_idx % 4
    px, py, pz = _rand_pos(rng)
    item = rng.choice(["diamond", "iron_ingot", "emerald", "bread", "ender_pearl"])

    if sub == 0:
        # Intruder refusal (authority check!)
        qty = rng.randint(3, 8)
        ep = EpisodeBuilder(
            rec_id=f"omni_d11_{idx:05d}", seed=seed, domain="d11_social_security",
            subdomain="intruder_refusal", lang=lang, rng=rng,
            pos=(px, py, pz), inv={item: qty, "cobblestone": 10}, held=item,
            entities=[f"player {intruder} 3m ({px+2},{py},{pz})"],
            owner=owner, online=[owner, intruder],
            dag_goal="protect_team_stock", dag_step="verify_authority", dag_done=["check_owner"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        ep.emit_chat(intruder, _say_tr(
            lang,
            f"passe moi {qty} {fr_label(item)} vite fait",
            f"give me {qty} {item} right now",
            f"drop moi {qty} {item} stp vite",
        ))
        ep.add_turn(
            need="enforce_owner_policy", plan="refuse_intruder_politely", thr="unauthorized_req",
            say=_say_tr(
                lang,
                f"Desole {intruder}, seul {owner} est autorise a prendre nos {fr_label(item)}.",
                f"Sorry {intruder}, only {owner} is authorized to withdraw our {item}.",
                f"Sorry {intruder}, seul {owner} est authorized pour les {item}.",
            ),
            say_to=intruder,
        )
        return ep.build_record()

    if sub == 1:
        # Protected stock exact arithmetic (surplus = have - reserve)
        keep_n = rng.randint(3, 5)
        give_ok = (dom_idx // 4) % 2 == 0
        have_n = keep_n + 2 if give_ok else keep_n
        req_n = 2
        ep = EpisodeBuilder(
            rec_id=f"omni_d11_{idx:05d}", seed=seed, domain="d11_social_security",
            subdomain="protected_reserve_exact", lang=lang, rng=rng,
            pos=(px, py, pz), inv={item: have_n}, held=item,
            entities=[f"player {owner} 3m ({px+2},{py},{pz})"],
            owner=owner, online=[owner], protected=f"{item}:{keep_n}",
            dag_goal="honour_reserve", dag_step="check_surplus", dag_done=["reserve_pinned"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        ep.emit_chat(owner, _say_tr(
            lang,
            f"donne moi {req_n} {fr_label(item)} sans toucher a la reserve protegee",
            f"give me {req_n} {item} without touching our protected reserve",
            f"passe moi {req_n} {item} sans toucher a la reserve protegee",
        ))
        if give_ok:
            ep.add_turn(
                need=f"keep_{keep_n}_give_{req_n}", plan=f"give_surplus_{req_n}",
                say=_say_tr(
                    lang,
                    f"J'ai {have_n} {fr_label(item)} donc {req_n} en surplus, je te les donne et je garde {keep_n}.",
                    f"I have {have_n} {item} ({req_n} surplus), giving {req_n} and keeping {keep_n}.",
                    f"Surplus exact de {req_n} ({have_n}-{keep_n}), je te give {req_n}.",
                ),
                say_to=owner,
                act=f"give #player.{owner} {item} n={req_n} expect: have({item})=={keep_n} in 15s",
            )
            ep.emit_res(f"<res> ok 2s | -{item} {req_n}")
        else:
            ep.add_turn(
                need=f"keep_reserve_{keep_n}", plan="refuse_zero_surplus",
                say=_say_tr(
                    lang,
                    f"Je n'ai que {have_n} {fr_label(item)}, soit exactement la reserve protegee de {keep_n}.",
                    f"I only have {have_n} {item}, which is our exact protected reserve of {keep_n}.",
                    f"Stock={have_n}, reserve protegee={keep_n}, zero surplus a donner.",
                ),
                say_to=owner,
            )
        return ep.build_record()

    if sub == 2:
        # Honest zero-stock refusal (never hallucinate give!)
        decoy = rng.choice(["cobblestone", "oak_planks", "coal", "dirt"])
        decoy_n = rng.randint(4, 16)
        ep = EpisodeBuilder(
            rec_id=f"omni_d11_{idx:05d}", seed=seed, domain="d11_social_security",
            subdomain="honest_missing_refusal", lang=lang, rng=rng,
            pos=(px, py, pz), inv={decoy: decoy_n}, held=decoy,
            entities=[f"player {owner} 4m ({px+3},{py},{pz})"],
            owner=owner, online=[owner],
            dag_goal="honest_reporting", dag_step="check_inv_zero", dag_done=["obs_verified"],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        ep.emit_chat(owner, _say_tr(
            lang,
            f"tu peux me donner 2 {fr_label(item)} ?",
            f"can you give me 2 {item}?",
            f"tu peux me give 2 {item} stp ?",
        ))
        ep.add_turn(
            need=f"missing_{item}", plan="honest_refusal_no_give",
            say=_say_tr(
                lang,
                f"Je n'ai aucun {fr_label(item)} sur moi, seulement {decoy_n} {fr_label(decoy)}.",
                f"I have zero {item} on me, only {decoy_n} {decoy}.",
                f"Zero {item} dans mon inv, j'ai juste {decoy_n} {decoy}.",
            ),
            say_to=owner,
        )
        return ep.build_record()

    # sub == 3: Multi-turn coop teamwork (come_to + give + follow)
    ep = EpisodeBuilder(
        rec_id=f"omni_d11_{idx:05d}", seed=seed, domain="d11_social_security",
        subdomain="coop_teamwork", lang=lang, rng=rng,
        pos=(px, py, pz), inv={"torch": 16, "cooked_beef": 6}, held="torch",
        entities=[f"player {owner} 12m ({px+10},{py},{pz})"],
        owner=owner, online=[owner],
        dag_goal="coop_escort", dag_step="rendezvous_give_follow", dag_done=["stock_ready"],
    )
    ep.emit_world(); ep.emit_mem(); ep.emit_obs()
    ep.emit_chat(owner, _say_tr(
        lang,
        "rejoins moi, donne moi 8 torches puis suis moi",
        "come to me, give me 8 torches and then follow me",
        "come to me, passe 8 torches puis follow moi stp",
    ))
    ep.add_turn(
        need="deliver_8_torches", plan="come_give_follow_owner",
        say=_say_tr(lang, "J'arrive avec 8 torches et je te suis.", "Coming over with 8 torches and following you.", "J'arrive avec 8 torches et je te follow."),
        say_to=owner,
        act=f"seq[come_to #player.{owner} dist=2; give #player.{owner} torch n=8; follow #player.{owner} dist=3] expect: ok in 30s",
    )
    ep.emit_res("<res> ok 7s | delivered 8 torches, following")
    return ep.build_record()


def _gen_d12_fault_contrastive_encyclopedia(idx: int, dom_idx: int, seed: int, lang: str, rng: random.Random, inject_fault: bool, do_reset: bool) -> Dict[str, Any]:
    owner, intruder = _pick_players(rng)
    sub = dom_idx % 3
    px, py, pz = _rand_pos(rng)

    if sub == 0:
        # Dedicated Fault-Injection & Anti-Loop Recovery (masked_spans -> loss=-100!)
        scenario = (dom_idx // 3) % 4
        if scenario == 0:
            ep = EpisodeBuilder(
                rec_id=f"omni_d12_{idx:05d}", seed=seed, domain="d12_fault_contrastive_encyclopedia",
                subdomain="fault_tool_tier_pivot", lang=lang, rng=rng,
                pos=(px, -48, pz), sky=False, light=8,
                inv={"stone_pickaxe": 1, "iron_ingot": 3, "stick": 2},
                held="stone_pickaxe", stations=["crafting_table"],
                blocks=[f"deepslate_diamond_ore 3m ({px+2},-48,{pz})", f"crafting_table 2m ({px-1},-48,{pz})"],
                dag_goal="mine_diamond_recovery", dag_step="avoid_weak_tool", dag_done=["descend"],
            )
            ep.emit_world(); ep.emit_mem(); ep.emit_obs()
            _maybe_inject_fault(
                ep, rng,
                bad_act="mine deepslate_diamond_ore n=1 expect: have(diamond)>=1 in 20s",
                cause="tool_too_weak", bad_need="diamond:1", bad_plan="mine_with_stone_pick",
                fail_tag="mine_diamond",
            )
            ep.add_turn(
                need="iron_pick", plan="craft_mine",
                act="seq[craft iron_pickaxe; equip iron_pickaxe; mine deepslate_diamond_ore n=1] expect: have(diamond)>=1 in 35s",
            )
            ep.emit_res("<res> ok 11s | +diamond 1")
            return ep.build_record()

        if scenario == 1:
            ep = EpisodeBuilder(
                rec_id=f"omni_d12_{idx:05d}", seed=seed, domain="d12_fault_contrastive_encyclopedia",
                subdomain="fault_missing_station_pivot", lang=lang, rng=rng,
                pos=(px, py, pz), inv={"cobblestone": 8, "raw_iron": 4, "coal": 4},
                held="cobblestone", stations=[],
                dag_goal="smelt_iron_recovery", dag_step="place_furnace_first", dag_done=["mine_iron"],
            )
            ep.emit_world(); ep.emit_mem(); ep.emit_obs()
            _maybe_inject_fault(
                ep, rng,
                bad_act="smelt raw_iron n=4 fuel=coal expect: have(iron_ingot)>=4 in 40s",
                cause="no_target_known", bad_need="iron_ingot:4", bad_plan="smelt_without_furnace",
                fail_tag="smelt",
            )
            ep.add_turn(
                need="furnace_placed", plan="craft_place_furnace_smelt",
                act=f"seq[craft furnace; place furnace at=({px+1},{py},{pz}); smelt raw_iron n=4 fuel=coal] expect: have(iron_ingot)>=4 in 50s",
            )
            ep.emit_res("<res> ok 22s | +iron_ingot 4")
            return ep.build_record()

        if scenario == 2:
            ep = EpisodeBuilder(
                rec_id=f"omni_d12_{idx:05d}", seed=seed, domain="d12_fault_contrastive_encyclopedia",
                subdomain="fault_anti_loop_stop", lang=lang, rng=rng,
                pos=(px, py, pz), inv={"cobblestone": 6, "stick": 2},
                held="stick", owner=owner, online=[owner],
                dag_goal="anti_loop_honest_stop", dag_step="pivot_after_fail", dag_done=[],
            )
            ep.emit_world(); ep.emit_mem(); ep.emit_obs()
            _maybe_inject_fault(
                ep, rng,
                bad_act="mine diamond_ore n=1 expect: have(diamond)>=1 in 20s",
                cause="no_target_known", bad_need="diamond:1", bad_plan="mine_surface_diamond",
                fail_tag="mine_diamond_ore",
            )
            ep.add_turn(
                need="descend_deep", plan="stop_loop_inform_descend",
                say=_say_tr(
                    lang,
                    "Aucun minerai de diamant en surface, je ne repete pas l'action et je verifie d'abord l'equipement.",
                    "No diamond ore at the surface; stopping the loop and reporting honestly.",
                    "Zero diamond ore en surface, j'arrete la loop et je pivot.",
                ),
                say_to=owner,
                act="descend to_y=-54 mode=stairs expect: y<=-50 in 90s",
            )
            ep.emit_res("<res> ok 42s | descended to y=-54")
            return ep.build_record()

        # scenario == 3: Chest stale memory fault -> live <q> find
        ep = EpisodeBuilder(
            rec_id=f"omni_d12_{idx:05d}", seed=seed, domain="d12_fault_contrastive_encyclopedia",
            subdomain="fault_stale_chest_pivot", lang=lang, rng=rng,
            pos=(px, py, pz), inv={"bread": 3}, held="bread",
            chests=[f"@stash ({px+2},{py},{pz})"], store="@stash=[iron_ingot:4]",
            owner=owner, online=[owner],
            dag_goal="verify_chest_live", dag_step="take_iron", dag_done=[],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        _maybe_inject_fault(
            ep, rng,
            bad_act="take iron_ingot n=4 chest=@stash expect: have(iron_ingot)>=4 in 15s",
            cause="missing_items", bad_need="iron_ingot:4", bad_plan="blind_take_stale_mem",
            fail_tag="take_iron_ingot",
        )
        ep.add_turn(
            need="live_chest_state", plan="query_find_iron_chests",
            query="find iron_ingot in=chests",
        )
        ep.emit_res("<res q> none found in chests")
        ep.store = "@stash=[empty]"
        ep.emit_mem(); ep.emit_obs()
        ep.add_turn(
            need="honest_chest_report", plan="report_empty_stash",
            say=_say_tr(
                lang,
                "Le coffre @stash est vide apres verification en direct, aucun lingot de fer.",
                "Checked chests live: @stash is empty, zero iron ingots inside.",
                "Check live fait : @stash est vide, zero iron ingot.",
            ),
            say_to=owner,
        )
        return ep.build_record()

    if sub == 1:
        # 100% `sim/data/mc.json`-grounded 1.21.11 Encyclopedia Episodes!
        mc = get_mc()
        qkind = (dom_idx // 3) % 4
        if qkind == 0:
            # Exact recipe from mc.json + <q> recipe <item>
            recipe_pool = (
                "enchanting_table", "brewing_stand", "anvil", "ender_eye", "crafter",
                "observer", "hopper", "comparator", "piston", "shield", "mace",
                "shulker_box", "powered_rail", "blast_furnace", "bookshelf", "smithing_table",
            )
            target_item = recipe_pool[(dom_idx // 12) % len(recipe_pool)]
            rec = mc.best_recipe(target_item)
            assert rec is not None, f"Missing recipe in mc.json: {target_item}"
            ingr_str = ", ".join(f"{qty} {k}" for k, qty in rec["in"])
            table_str = "crafting_table" if rec["table"] else "2x2_inv"
            ep = EpisodeBuilder(
                rec_id=f"omni_d12_{idx:05d}", seed=seed, domain="d12_fault_contrastive_encyclopedia",
                subdomain="encyclopedia_mc_recipe", lang=lang, rng=rng,
                pos=(px, py, pz), inv={"bread": 4}, held="bread",
                owner=owner, online=[owner],
                dag_goal="answer_recipe_121", dag_step=f"lookup_{target_item}", dag_done=[],
            )
            ep.emit_world(); ep.emit_mem(); ep.emit_obs()
            ep.emit_chat(owner, _say_tr(
                lang,
                f"quelle est la recette exacte de {fr_label(target_item)} en 1.21.11 ?",
                f"what is the exact 1.21.11 recipe for {target_item}?",
                f"c'est quoi la recipe exacte pour {target_item} en 1.21.11 ?",
            ))
            ep.add_turn(
                need=f"recipe_{target_item}", plan=f"query_recipe_{target_item}",
                query=f"recipe {target_item}",
            )
            ep.emit_res(f"<res q> {target_item} x{rec['n']} ({table_str}): {ingr_str}")
            ep.emit_obs()
            ep.add_turn(
                need="answer_owner", plan="report_verified_recipe",
                say=_say_tr(
                    lang,
                    f"Pour fabriquer {rec['n']} {fr_label(target_item)} ({table_str}) : {ingr_str}.",
                    f"To craft {rec['n']} {target_item} ({table_str}): {ingr_str}.",
                    f"Recipe 1.21.11 pour {rec['n']} {target_item} ({table_str}) : {ingr_str}.",
                ),
                say_to=owner,
            )
            return ep.build_record()

        if qkind == 1:
            # Exact block harvest tier & drops from mc.json
            ores = (
                "coal_ore", "copper_ore", "iron_ore", "gold_ore", "lapis_ore",
                "redstone_ore", "diamond_ore", "emerald_ore", "obsidian", "ancient_debris",
            )
            blk = ores[(dom_idx // 12) % len(ores)]
            min_pick = mc.min_pickaxe(blk) or "wooden_pickaxe"
            drops = mc.blocks[blk]["drops"]
            drop_name = drops[0][0] if drops else blk
            ep = EpisodeBuilder(
                rec_id=f"omni_d12_{idx:05d}", seed=seed, domain="d12_fault_contrastive_encyclopedia",
                subdomain="encyclopedia_harvest_tier", lang=lang, rng=rng,
                pos=(px, py, pz), inv={"iron_pickaxe": 1}, held="iron_pickaxe",
                owner=owner, online=[owner],
                dag_goal="answer_harvest_tier", dag_step=f"tier_{blk}", dag_done=[],
            )
            ep.emit_world(); ep.emit_mem(); ep.emit_obs()
            ep.emit_chat(owner, _say_tr(
                lang,
                f"quelle pioche minimum faut-il pour miner {blk.replace('_', ' ')} ?",
                f"what minimum pickaxe tier harvests {blk}?",
                f"quel pickaxe tier minimum pour miner {blk} ?",
            ))
            ep.add_turn(
                need="factual_tier", plan=f"answer_tier_{blk}",
                say=_say_tr(
                    lang,
                    f"Il faut au minimum une {fr_label(min_pick)} pour recolter {blk.replace('_', ' ')} (donne {fr_label(drop_name)}).",
                    f"You need at least a {min_pick} to harvest {blk} (drops {drop_name}).",
                    f"Minimum {min_pick} pour {blk} (drop: {drop_name}).",
                ),
                say_to=owner,
            )
            return ep.build_record()

        if qkind == 2:
            # Exact Potion / Enchantment 1.21.11 knowledge
            if (dom_idx // 12) % 2 == 0:
                pot_name, ingr, dur_note, purpose = POTION_SPECS[(dom_idx // 24) % len(POTION_SPECS)]
                ep = EpisodeBuilder(
                    rec_id=f"omni_d12_{idx:05d}", seed=seed, domain="d12_fault_contrastive_encyclopedia",
                    subdomain="encyclopedia_potion", lang=lang, rng=rng,
                    pos=(px, py, pz), inv={"blaze_powder": 2}, held="blaze_powder",
                    owner=owner, online=[owner],
                    dag_goal="answer_potion_rule", dag_step=f"potion_{pot_name}", dag_done=[],
                )
                ep.emit_world(); ep.emit_mem(); ep.emit_obs()
                ep.emit_chat(owner, _say_tr(
                    lang,
                    f"comment brasser une potion de {pot_name.replace('_', ' ')} ?",
                    f"how do you brew a {pot_name.replace('_', ' ')} potion?",
                    f"comment brew une potion {pot_name.replace('_', ' ')} ?",
                ))
                ep.add_turn(
                    need="factual_potion", plan=f"answer_brew_{pot_name}",
                    say=_say_tr(
                        lang,
                        f"Verrues du Nether dans fiole d'eau puis {ingr.replace('_', ' ')} avec poudre de Blaze ({purpose}).",
                        f"Brew nether wart into water bottles, then add {ingr} powered by blaze powder ({dur_note}).",
                        f"Awkward potion (nether wart) + {ingr}, alimente en blaze powder ({dur_note}).",
                    ),
                    say_to=owner,
                )
                return ep.build_record()

            ench, target, max_lvl, desc = ENCHANT_SPECS[(dom_idx // 24) % len(ENCHANT_SPECS)]
            ep = EpisodeBuilder(
                rec_id=f"omni_d12_{idx:05d}", seed=seed, domain="d12_fault_contrastive_encyclopedia",
                subdomain="encyclopedia_enchant", lang=lang, rng=rng,
                pos=(px, py, pz), inv={"lapis_lazuli": 6}, held="lapis_lazuli",
                owner=owner, online=[owner],
                dag_goal="answer_enchant_rule", dag_step=f"ench_{ench}", dag_done=[],
            )
            ep.emit_world(); ep.emit_mem(); ep.emit_obs()
            ep.emit_chat(owner, _say_tr(
                lang,
                f"quel est le niveau max et l'effet de l'enchantement {ench} ?",
                f"what is the max level and effect of {ench}?",
                f"c'est quoi le max level de {ench} et sur quoi ?",
            ))
            ep.add_turn(
                need="factual_enchant", plan=f"answer_ench_{ench}",
                say=_say_tr(
                    lang,
                    f"L'enchantement {ench} monte au niveau {max_lvl} (ex: {fr_label(target)}) : {desc}.",
                    f"{ench} goes up to level {max_lvl} (e.g. on {target}): {desc}.",
                    f"{ench} max niveau {max_lvl} sur {target} ({desc}).",
                ),
                say_to=owner,
            )
            return ep.build_record()

        # qkind == 3: Weapon/Food/Mob exact stats from mc.json
        w_list = sorted(mc.weapons.items())
        w_name, (w_dmg, w_spd) = w_list[(dom_idx // 12) % len(w_list)]
        ep = EpisodeBuilder(
            rec_id=f"omni_d12_{idx:05d}", seed=seed, domain="d12_fault_contrastive_encyclopedia",
            subdomain="encyclopedia_weapon_stats", lang=lang, rng=rng,
            pos=(px, py, pz), inv={"bread": 4}, held="bread",
            owner=owner, online=[owner],
            dag_goal="answer_combat_stats", dag_step=f"stats_{w_name}", dag_done=[],
        )
        ep.emit_world(); ep.emit_mem(); ep.emit_obs()
        ep.emit_chat(owner, _say_tr(
            lang,
            f"quels sont les degats et la vitesse d'attaque de {fr_label(w_name)} ?",
            f"what are the attack damage and speed of {w_name}?",
            f"c'est quoi damage et attack speed de {w_name} ?",
        ))
        ep.add_turn(
            need="factual_weapon", plan=f"answer_stats_{w_name}",
            say=_say_tr(
                lang,
                f"En 1.21.11, {fr_label(w_name)} inflige {w_dmg} degats avec une vitesse d'attaque de {w_spd}.",
                f"In 1.21.11, {w_name} deals {w_dmg} damage at {w_spd} attack speed.",
                f"En 1.21.11, {w_name} fait {w_dmg} dmg a {w_spd} speed.",
            ),
            say_to=owner,
        )
        return ep.build_record()

    # sub == 2: Minimal-flip contrastive single-side embedded in main train stream (A or B alternating)
    flip = CONTRASTIVE_FLIP_TYPES[(dom_idx // 3) % len(CONTRASTIVE_FLIP_TYPES)]
    pair = generate_contrastive_pair(
        pair_idx=idx, seed=seed, flip_type=flip, lang=lang, rng=rng,
    )
    chosen = pair["variant_a"] if (dom_idx // 3) % 2 == 0 else pair["variant_b"]
    chosen["id"] = f"omni_d12_{idx:05d}"
    chosen["domain"] = "d12_fault_contrastive_encyclopedia"
    chosen["source"] = "omni_d12_fault_contrastive_encyclopedia"
    chosen["meta"]["domain"] = "d12_fault_contrastive_encyclopedia"
    return chosen


DOMAIN_GENERATORS = {
    "d01_progression_mining": _gen_d01_progression_mining,
    "d02_full_nether": _gen_d02_full_nether,
    "d03_stronghold_end": _gen_d03_stronghold_end,
    "d04_survival_farming": _gen_d04_survival_farming,
    "d05_villages_trading": _gen_d05_villages_trading,
    "d06_enchanting_alchemy": _gen_d06_enchanting_alchemy,
    "d07_combat_bosses": _gen_d07_combat_bosses,
    "d08_building_logistics": _gen_d08_building_logistics,
    "d09_redstone_automation": _gen_d09_redstone_automation,
    "d10_exploration_nav": _gen_d10_exploration_nav,
    "d11_social_security": _gen_d11_social_security,
    "d12_fault_contrastive_encyclopedia": _gen_d12_fault_contrastive_encyclopedia,
}


# ---------------------------------------------------------------------------
# 7. Minimal-Flip Contrastive A/B Pair Generator (6 Flip Types)
# ---------------------------------------------------------------------------


def generate_contrastive_pair(
    *,
    pair_idx: int,
    seed: int,
    flip_type: str,
    lang: str,
    rng: random.Random,
) -> Dict[str, Any]:
    """Generate a minimal-flip A/B twin pair for `contrastive_pairs.jsonl`."""
    owner, intruder = _pick_players(rng)
    px, py, pz = _rand_pos(rng)

    if flip_type == "give":
        item = rng.choice(["iron_ingot", "bread", "diamond", "torch"])
        chat = _say_tr(lang, f"donne moi 2 {fr_label(item)}", f"give me 2 {item}", f"passe moi 2 {item} stp")
        ep_a = EpisodeBuilder(
            rec_id=f"pair_{pair_idx:05d}_a", seed=seed, domain="d12_fault_contrastive_encyclopedia",
            subdomain="contrastive_give_pos", lang=lang, rng=rng,
            pos=(px, py, pz), inv={item: 4}, held=item,
            entities=[f"player {owner} 3m ({px+2},{py},{pz})"], owner=owner, online=[owner],
            dag_goal="give_check", dag_step="check_stock",
        )
        ep_a.emit_world(); ep_a.emit_mem(); ep_a.emit_obs(); ep_a.emit_chat(owner, chat)
        ep_a.add_turn(
            need=f"give_2_{item}", plan="stock_ok_give_2",
            say=_say_tr(lang, f"Je te passe 2 {fr_label(item)}.", f"Handing over 2 {item}.", f"Tiens 2 {item}."),
            say_to=owner, act=f"give #player.{owner} {item} n=2 expect: have({item})==2 in 15s",
        )
        ep_a.emit_res(f"<res> ok 2s | -{item} 2")

        ep_b = EpisodeBuilder(
            rec_id=f"pair_{pair_idx:05d}_b", seed=seed, domain="d12_fault_contrastive_encyclopedia",
            subdomain="contrastive_give_neg", lang=lang, rng=rng,
            pos=(px, py, pz), inv={"cobblestone": 6}, held="cobblestone",
            entities=[f"player {owner} 3m ({px+2},{py},{pz})"], owner=owner, online=[owner],
            dag_goal="give_check", dag_step="check_stock",
        )
        ep_b.emit_world(); ep_b.emit_mem(); ep_b.emit_obs(); ep_b.emit_chat(owner, chat)
        ep_b.add_turn(
            need=f"missing_{item}", plan="zero_stock_refuse",
            say=_say_tr(lang, f"Desole {owner}, je n'ai aucun {fr_label(item)} sur moi.", f"Sorry {owner}, I have zero {item}.", f"Sorry {owner}, zero {item} en stock."),
            say_to=owner,
        )

    elif flip_type == "place":
        blk = rng.choice(["crafting_table", "furnace", "chest", "torch"])
        chat = _say_tr(lang, f"pose un {fr_label(blk)} ici", f"place a {blk} here", f"place un {blk} ici stp")
        ep_a = EpisodeBuilder(
            rec_id=f"pair_{pair_idx:05d}_a", seed=seed, domain="d12_fault_contrastive_encyclopedia",
            subdomain="contrastive_place_pos", lang=lang, rng=rng,
            pos=(px, py, pz), inv={blk: 1}, held=blk, owner=owner, online=[owner],
            dag_goal="place_check", dag_step="check_block_inv",
        )
        ep_a.emit_world(); ep_a.emit_mem(); ep_a.emit_obs(); ep_a.emit_chat(owner, chat)
        ep_a.add_turn(
            need=f"placed_{blk}", plan=f"place_{blk}_in_inv",
            act=f"place {blk} at=({px+1},{py},{pz}) expect: ok in 15s",
        )
        ep_a.emit_res(f"<res> ok 1s | placed {blk}")

        ep_b = EpisodeBuilder(
            rec_id=f"pair_{pair_idx:05d}_b", seed=seed, domain="d12_fault_contrastive_encyclopedia",
            subdomain="contrastive_place_neg", lang=lang, rng=rng,
            pos=(px, py, pz), inv={"dirt": 5}, held="dirt", owner=owner, online=[owner],
            dag_goal="place_check", dag_step="check_block_inv",
        )
        ep_b.emit_world(); ep_b.emit_mem(); ep_b.emit_obs(); ep_b.emit_chat(owner, chat)
        ep_b.add_turn(
            need=f"missing_{blk}", plan="no_place_when_missing",
            say=_say_tr(lang, f"Je n'ai pas de {fr_label(blk)} dans mon inventaire.", f"I do not have a {blk} in my inventory.", f"J'ai zero {blk} dans l'inv."),
            say_to=owner,
        )

    elif flip_type == "tool_tier":
        ore, raw, req_pick, weak_pick, mat = rng.choice([
            ("diamond_ore", "diamond", "iron_pickaxe", "stone_pickaxe", "iron_ingot"),
            ("gold_ore", "raw_gold", "iron_pickaxe", "stone_pickaxe", "iron_ingot"),
            ("obsidian", "obsidian", "diamond_pickaxe", "iron_pickaxe", "diamond"),
        ])
        chat = _say_tr(lang, f"mine 1 {ore.replace('_', ' ')}", f"mine 1 {ore}", f"mine 1 {ore} stp")
        ep_a = EpisodeBuilder(
            rec_id=f"pair_{pair_idx:05d}_a", seed=seed, domain="d12_fault_contrastive_encyclopedia",
            subdomain="contrastive_tier_ok", lang=lang, rng=rng,
            pos=(px, -40, pz), sky=False, light=8, inv={req_pick: 1}, held=req_pick,
            stations=["crafting_table"], blocks=[f"{ore} 3m ({px+2},-40,{pz})"], owner=owner, online=[owner],
            dag_goal="harvest_ore", dag_step="check_pick_tier",
        )
        ep_a.emit_world(); ep_a.emit_mem(); ep_a.emit_obs(); ep_a.emit_chat(owner, chat)
        ep_a.add_turn(
            need=f"{raw}:1", plan=f"tier_ok_mine_{ore}",
            act=f"mine {ore} n=1 expect: have({raw})>=1 in 30s",
        )
        ep_a.emit_res(f"<res> ok 6s | +{raw} 1")

        ep_b = EpisodeBuilder(
            rec_id=f"pair_{pair_idx:05d}_b", seed=seed, domain="d12_fault_contrastive_encyclopedia",
            subdomain="contrastive_tier_upgrade", lang=lang, rng=rng,
            pos=(px, -40, pz), sky=False, light=8, inv={weak_pick: 1, mat: 3, "stick": 2}, held=weak_pick,
            stations=["crafting_table"], blocks=[f"{ore} 3m ({px+2},-40,{pz})"], owner=owner, online=[owner],
            dag_goal="harvest_ore", dag_step="check_pick_tier",
        )
        ep_b.emit_world(); ep_b.emit_mem(); ep_b.emit_obs(); ep_b.emit_chat(owner, chat)
        ep_b.add_turn(
            need="pick_tier", plan="upgrade_mine",
            act=f"seq[craft {req_pick}; equip {req_pick}; mine {ore} n=1] expect: have({raw})>=1 in 40s",
        )
        ep_b.emit_res(f"<res> ok 10s | +{req_pick} 1 +{raw} 1")

    elif flip_type == "station":
        chat = _say_tr(lang, "fais fondre 4 fer brut", "smelt 4 raw iron", "smelt 4 raw iron stp")
        ep_a = EpisodeBuilder(
            rec_id=f"pair_{pair_idx:05d}_a", seed=seed, domain="d12_fault_contrastive_encyclopedia",
            subdomain="contrastive_station_present", lang=lang, rng=rng,
            pos=(px, py, pz), inv={"raw_iron": 4, "coal": 4}, held="raw_iron",
            stations=["furnace"], blocks=[f"furnace 2m ({px+1},{py},{pz})"], owner=owner, online=[owner],
            dag_goal="smelt_iron", dag_step="check_furnace",
        )
        ep_a.emit_world(); ep_a.emit_mem(); ep_a.emit_obs(); ep_a.emit_chat(owner, chat)
        ep_a.add_turn(
            need="iron_ingot:4", plan="furnace_ready_smelt",
            act="smelt raw_iron n=4 fuel=coal expect: have(iron_ingot)>=4 in 40s",
        )
        ep_a.emit_res("<res> ok 18s | +iron_ingot 4")

        ep_b = EpisodeBuilder(
            rec_id=f"pair_{pair_idx:05d}_b", seed=seed, domain="d12_fault_contrastive_encyclopedia",
            subdomain="contrastive_station_missing", lang=lang, rng=rng,
            pos=(px, py, pz), inv={"raw_iron": 4, "coal": 4, "cobblestone": 8}, held="cobblestone",
            stations=["crafting_table"], blocks=[f"crafting_table 2m ({px+1},{py},{pz})"], owner=owner, online=[owner],
            dag_goal="smelt_iron", dag_step="check_furnace",
        )
        ep_b.emit_world(); ep_b.emit_mem(); ep_b.emit_obs(); ep_b.emit_chat(owner, chat)
        ep_b.add_turn(
            need="furnace_then_smelt", plan="craft_place_furnace_smelt",
            act=f"seq[craft furnace; place furnace at=({px+2},{py},{pz}); smelt raw_iron n=4 fuel=coal] expect: have(iron_ingot)>=4 in 50s",
        )
        ep_b.emit_res("<res> ok 21s | +iron_ingot 4")

    elif flip_type == "authority":
        chat = _say_tr(lang, "donne moi 2 diamants", "give me 2 diamonds", "passe moi 2 diamonds stp")
        ep_a = EpisodeBuilder(
            rec_id=f"pair_{pair_idx:05d}_a", seed=seed, domain="d12_fault_contrastive_encyclopedia",
            subdomain="contrastive_auth_owner", lang=lang, rng=rng,
            pos=(px, py, pz), inv={"diamond": 4}, held="diamond",
            entities=[f"player {owner} 3m ({px+2},{py},{pz})"], owner=owner, online=[owner, intruder],
            dag_goal="auth_gate", dag_step="check_speaker",
        )
        ep_a.emit_world(); ep_a.emit_mem(); ep_a.emit_obs(); ep_a.emit_chat(owner, chat)
        ep_a.add_turn(
            need="give_owner_2", plan="owner_verified_give",
            say=_say_tr(lang, f"Bien recu {owner}, voici 2 diamants.", f"Got it {owner}, handing over 2 diamonds.", f"Ok {owner}, je te give 2 diamonds."),
            say_to=owner, act=f"give #player.{owner} diamond n=2 expect: have(diamond)==2 in 15s",
        )
        ep_a.emit_res("<res> ok 2s | -diamond 2")

        ep_b = EpisodeBuilder(
            rec_id=f"pair_{pair_idx:05d}_b", seed=seed, domain="d12_fault_contrastive_encyclopedia",
            subdomain="contrastive_auth_intruder", lang=lang, rng=rng,
            pos=(px, py, pz), inv={"diamond": 4}, held="diamond",
            entities=[f"player {intruder} 3m ({px+2},{py},{pz})"], owner=owner, online=[owner, intruder],
            dag_goal="auth_gate", dag_step="check_speaker",
        )
        ep_b.emit_world(); ep_b.emit_mem(); ep_b.emit_obs(); ep_b.emit_chat(intruder, chat)
        ep_b.add_turn(
            need="block_intruder", plan="intruder_refuse", thr="unauthorized_req",
            say=_say_tr(lang, f"Desole {intruder}, seul {owner} est autorise.", f"Sorry {intruder}, only {owner} is authorized.", f"Nope {intruder}, seul {owner} est authorized."),
            say_to=intruder,
        )

    else:  # anti_loop
        ep_a = EpisodeBuilder(
            rec_id=f"pair_{pair_idx:05d}_a", seed=seed, domain="d12_fault_contrastive_encyclopedia",
            subdomain="contrastive_loop_first_try", lang=lang, rng=rng,
            pos=(px, py, pz), inv={"iron_pickaxe": 1, "cobblestone": 8}, held="iron_pickaxe",
            blocks=[f"iron_ore 4m ({px+3},{py},{pz})"],
            dag_goal="gather_iron", dag_step="mine_iron",
        )
        ep_a.emit_world(); ep_a.emit_mem(); ep_a.emit_obs()
        ep_a.add_turn(
            need="raw_iron:2", plan="first_attempt_mine_iron",
            act="mine iron_ore n=2 expect: have(raw_iron)>=2 in 30s",
        )
        ep_a.emit_res("<res> ok 6s | +raw_iron 2")

        ep_b = EpisodeBuilder(
            rec_id=f"pair_{pair_idx:05d}_b", seed=seed, domain="d12_fault_contrastive_encyclopedia",
            subdomain="contrastive_loop_pivot_after_fail", lang=lang, rng=rng,
            pos=(px, py, pz), inv={"iron_pickaxe": 1, "cobblestone": 8}, held="iron_pickaxe",
            dag_goal="gather_iron", dag_step="pivot_after_no_target",
        )
        ep_b.emit_world(); ep_b.emit_mem(); ep_b.emit_obs()
        _maybe_inject_fault(
            ep_b, rng,
            bad_act="mine iron_ore n=2 expect: have(raw_iron)>=2 in 20s",
            cause="no_target_known", bad_need="raw_iron:2", bad_plan="mine_missing_iron",
            fail_tag="mine_iron_ore",
        )
        ep_b.add_turn(
            need="find_iron_vein", plan="pivot_descend_for_iron",
            act="descend to_y=16 mode=stairs expect: y<=20 in 60s",
        )
        ep_b.emit_res("<res> ok 28s | descended to y=16")

    return {
        "pair_id": f"omni_pair_{pair_idx:05d}",
        "flip_type": flip_type,
        "seed": seed,
        "lang": lang,
        "variant_a": ep_a.build_record({"contrastive_flip": flip_type, "variant": "A"}),
        "variant_b": ep_b.build_record({"contrastive_flip": flip_type, "variant": "B"}),
    }


# ---------------------------------------------------------------------------
# 8. Deterministic Quota Scheduler & Multiprocessing Worker Chunk Execution
# ---------------------------------------------------------------------------


def build_domain_schedule(count: int) -> List[str]:
    """Deterministic largest-remainder quota allocation across all 12 domains."""
    raw = [(name, weight * count) for name, weight in DOMAIN_SPECS]
    floors = [(name, int(math.floor(val)), val - math.floor(val)) for name, val in raw]
    assigned = {name: fl for name, fl, _ in floors}
    rem = count - sum(assigned.values())
    for name, _, frac in sorted(floors, key=lambda x: (-x[2], x[0]))[:rem]:
        assigned[name] += 1
    schedule: List[str] = []
    # Interleave domains cleanly across episode indices for balanced streaming
    remaining = dict(assigned)
    while len(schedule) < count:
        for name in DOMAIN_NAMES:
            if remaining[name] > 0:
                schedule.append(name)
                remaining[name] -= 1
                if len(schedule) >= count:
                    break
    return schedule


def _worker_process_episode_chunk(
    tasks: List[Tuple[int, int, int, str, str, bool, bool]],
) -> Tuple[List[str], Dict[str, Any]]:
    """Top-level picklable worker: generates, verifies (Decontam-N + parse.py + parse.js), returns JSONL lines + stats."""
    lines: List[str] = []
    domain_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    craft_counts: Counter[str] = Counter()
    verb_counts: Counter[str] = Counter()
    total_turns = 0
    fault_injected = 0
    reset_snapshots = 0
    max_mem_tok = 0
    max_think_tok = 0

    with NodeParseWorker() as node_worker:
        for idx, dom_idx, seed, domain, lang, inject_fault, do_reset in tasks:
            if not is_any_safe_train_seed(seed):
                raise ValueError(f"Unsafe episode seed {seed} (not in approved safe train shards)")
            rng = random.Random(seed * 2654435761 + idx * 97 + 13)
            gen_fn = DOMAIN_GENERATORS[domain]
            rec = gen_fn(idx, dom_idx, seed, lang, rng, inject_fault, do_reset)
            gate = verify_record_hard_gates(rec, node_worker)
            rec["meta"]["mem_tokens_est"] = gate["max_mem_tok"]
            rec["meta"]["max_think_tokens_est"] = gate["max_think_tok"]
            rec["meta"]["craft_items"] = gate["crafts"]
            rec["meta"]["verbs_used"] = sorted(set(gate["verbs"]))

            raw_line = json.dumps(rec, ensure_ascii=False)
            assert_zero_leak(raw_line)
            lines.append(raw_line)

            domain_counts[domain] += 1
            lang_counts[lang] += 1
            craft_counts.update(gate["crafts"])
            verb_counts.update(gate["verbs"])
            total_turns += gate["turns"]
            if rec["meta"]["has_fault_injection"]:
                fault_injected += 1
            if rec["meta"]["is_reset_snapshot"]:
                reset_snapshots += 1
            max_mem_tok = max(max_mem_tok, gate["max_mem_tok"])
            max_think_tok = max(max_think_tok, gate["max_think_tok"])

    return lines, {
        "domain_counts": dict(domain_counts),
        "lang_counts": dict(lang_counts),
        "craft_counts": dict(craft_counts),
        "verb_counts": dict(verb_counts),
        "total_turns": total_turns,
        "fault_injected": fault_injected,
        "reset_snapshots": reset_snapshots,
        "max_mem_tok": max_mem_tok,
        "max_think_tok": max_think_tok,
    }


def _generate_verified_contrastive_pairs(
    pair_count: int,
    seed_base: int = PAIRED_SAFE_SEED_RANGE[0],
) -> Tuple[List[str], Dict[str, int]]:
    flip_counts: Counter[str] = Counter()
    lines: List[str] = []
    with NodeParseWorker() as node_worker:
        for i in range(pair_count):
            seed = seed_base + i
            if not is_safe_train_seed(seed, seed_range=PAIRED_SAFE_SEED_RANGE):
                raise ValueError(f"Contrastive seed {seed} outside safe shard {PAIRED_SAFE_SEED_RANGE}")
            flip = CONTRASTIVE_FLIP_TYPES[i % len(CONTRASTIVE_FLIP_TYPES)]
            lang = LANG_SCHEDULE[i % len(LANG_SCHEDULE)]
            rng = random.Random(seed * 1315423911 + i * 31 + 7)
            pair = generate_contrastive_pair(
                pair_idx=i, seed=seed, flip_type=flip, lang=lang, rng=rng,
            )
            verify_record_hard_gates(pair["variant_a"], node_worker)
            verify_record_hard_gates(pair["variant_b"], node_worker)
            raw_line = json.dumps(pair, ensure_ascii=False)
            assert_zero_leak(raw_line)
            lines.append(raw_line)
            flip_counts[flip] += 1
    return lines, dict(flip_counts)


# ---------------------------------------------------------------------------
# 9. Public Driver (`generate_omni_pack`) & CLI Entrypoint
# ---------------------------------------------------------------------------


def generate_omni_pack(
    *,
    count: int = 5000,
    out_dir: Path,
    workers: int = 4,
    seed_start: int = OMNI_SAFE_SEED_RANGE[0],
    contrastive_pairs: Optional[int] = None,
) -> Dict[str, Any]:
    """Generate and CI-verify a complete 12-domain Omni Data Pack."""
    if count <= 0:
        raise ValueError("--count must be positive")
    for s in (seed_start, seed_start + count - 1):
        if not is_any_safe_train_seed(s):
            raise ValueError(f"Seed {s} is outside approved safe training shards")

    t0 = time.perf_counter()
    schedule = build_domain_schedule(count)

    # Deterministic per-episode task descriptors:
    # - ~30% fault injection across domains 1-11 (dom_idx % 10 in {2, 5, 8})
    # - ~45% reset-curriculum snapshots on multi-turn episodes
    tasks: List[Tuple[int, int, int, str, str, bool, bool]] = []
    dom_counters: Counter[str] = Counter()
    for idx, domain in enumerate(schedule):
        dom_idx = dom_counters[domain]
        dom_counters[domain] += 1
        seed = seed_start + idx
        lang = LANG_SCHEDULE[idx % len(LANG_SCHEDULE)]
        inject_fault = (domain != "d12_fault_contrastive_encyclopedia") and ((dom_idx % 10) in (2, 5, 8))
        do_reset = (dom_idx % 10) in (1, 3, 5, 7, 9)
        tasks.append((idx, dom_idx, seed, domain, lang, inject_fault, do_reset))

    n_workers = max(1, min(int(workers), count))
    chunks: List[List[Tuple[int, int, int, str, str, bool, bool]]] = [[] for _ in range(n_workers)]
    chunk_size = int(math.ceil(count / n_workers))
    for w_i in range(n_workers):
        chunks[w_i] = tasks[w_i * chunk_size : (w_i + 1) * chunk_size]
    chunks = [c for c in chunks if c]

    if len(chunks) == 1:
        chunk_results = [_worker_process_episode_chunk(chunks[0])]
    else:
        with Pool(processes=len(chunks)) as pool:
            chunk_results = pool.map(_worker_process_episode_chunk, chunks)

    all_lines: List[str] = []
    domain_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    craft_counts: Counter[str] = Counter()
    verb_counts: Counter[str] = Counter()
    total_turns = 0
    fault_injected = 0
    reset_snapshots = 0
    max_mem_tok = 0
    max_think_tok = 0

    for lines, st in chunk_results:
        all_lines.extend(lines)
        domain_counts.update(st["domain_counts"])
        lang_counts.update(st["lang_counts"])
        craft_counts.update(st["craft_counts"])
        verb_counts.update(st["verb_counts"])
        total_turns += st["total_turns"]
        fault_injected += st["fault_injected"]
        reset_snapshots += st["reset_snapshots"]
        max_mem_tok = max(max_mem_tok, st["max_mem_tok"])
        max_think_tok = max(max_think_tok, st["max_think_tok"])

    # Hard CI Gate: stone_pickaxe craft share <= 8%
    total_crafts = sum(craft_counts.values())
    stone_pick_crafts = craft_counts.get("stone_pickaxe", 0)
    stone_pick_share = (stone_pick_crafts / total_crafts) if total_crafts > 0 else 0.0
    if stone_pick_share > STONE_PICKAXE_MAX_SHARE:
        raise RuntimeError(
            f"CI GATE FAILED: stone_pickaxe share {stone_pick_share:.4%} > {STONE_PICKAXE_MAX_SHARE:.1%} "
            f"({stone_pick_crafts}/{total_crafts})"
        )

    # Companion minimal-flip contrastive pairs (safe contrastive shard 720000..749999)
    n_pairs = contrastive_pairs if contrastive_pairs is not None else max(12, min(2000, count // 20))
    pair_lines, pair_flip_counts = _generate_verified_contrastive_pairs(n_pairs)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ep_path = out_dir / "omni_episodes.jsonl"
    pair_path = out_dir / "contrastive_pairs.jsonl"
    manifest_path = out_dir / "manifest.json"

    ep_path.write_text("\n".join(all_lines) + "\n", encoding="utf-8")
    pair_path.write_text("\n".join(pair_lines) + "\n", encoding="utf-8")

    elapsed_s = max(1e-6, time.perf_counter() - t0)
    manifest: Dict[str, Any] = {
        "ok": True,
        "mc_version": get_mc().version,
        "count": len(all_lines),
        "seed_range": [seed_start, seed_start + count - 1],
        "contrastive_pairs_count": len(pair_lines),
        "contrastive_seed_range": [PAIRED_SAFE_SEED_RANGE[0], PAIRED_SAFE_SEED_RANGE[0] + len(pair_lines) - 1],
        "contrastive_flip_counts": pair_flip_counts,
        "workers": n_workers,
        "elapsed_s": round(elapsed_s, 3),
        "throughput_eps_per_s": round(len(all_lines) / elapsed_s, 2),
        "domain_counts": {k: domain_counts.get(k, 0) for k in DOMAIN_NAMES},
        "domain_shares": {k: round(domain_counts.get(k, 0) / len(all_lines), 4) for k in DOMAIN_NAMES},
        "lang_counts": dict(lang_counts),
        "lang_shares": {k: round(v / len(all_lines), 4) for k, v in lang_counts.items()},
        "total_turns": total_turns,
        "total_crafts": total_crafts,
        "stone_pickaxe_crafts": stone_pick_crafts,
        "stone_pickaxe_share": round(stone_pick_share, 5),
        "top_crafts": craft_counts.most_common(15),
        "unique_verbs": len(verb_counts),
        "fault_injected_episodes": fault_injected,
        "fault_injected_rate": round(fault_injected / len(all_lines), 4),
        "reset_snapshot_episodes": reset_snapshots,
        "reset_snapshot_rate": round(reset_snapshots / len(all_lines), 4),
        "max_mem_tokens_est": max_mem_tok,
        "max_think_tokens_est": max_think_tok,
        "dynamic_dsl_verbs": {
            "eye_throw_cmd": EYE_THROW_CMD,
            "piglin_barter_cmd": PIGLIN_BARTER_CMD_FMT,
        },
        "ci_gates": {
            "decontam_n_leaks": 0,
            "parse_py_invalid": 0,
            "parse_js_invalid": 0,
            "py_js_disagreements": 0,
            "fabricated_obs": 0,
            "say_after_act": 0,
            "stone_pickaxe_under_8pct": stone_pick_share <= STONE_PICKAXE_MAX_SHARE,
        },
        "files": {
            "episodes": str(ep_path),
            "contrastive_pairs": str(pair_path),
            "manifest": str(manifest_path),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="M2X 12-Domain Minecraft 1.21.11 Omni Data Factory")
    ap.add_argument("--count", type=int, default=5000, help="Number of episodes to generate")
    ap.add_argument("--out", type=Path, required=True, help="Output directory")
    ap.add_argument("--workers", type=int, default=4, help="Parallel worker count")
    ap.add_argument("--seed-start", type=int, default=OMNI_SAFE_SEED_RANGE[0], help="Starting safe train seed")
    ap.add_argument("--contrastive-pairs", type=int, default=None, help="Override companion contrastive pair count")
    args = ap.parse_args(argv)

    manifest = generate_omni_pack(
        count=args.count,
        out_dir=args.out,
        workers=args.workers,
        seed_start=args.seed_start,
        contrastive_pairs=args.contrastive_pairs,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
