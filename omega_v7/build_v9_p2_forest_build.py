"""M2X OMEGA v9 Pillar 2 — Real-Rust + Subq F04 Forest Build Data Factory.

Fixes every measured F04_forest_build failure mode from v8.1/v8.2:
  1. Exact size/roof/door spec fidelity (3x3x3, 4x3x4, 4x4x4, 5x3x4; flat/gable/hip;
     door & window primitives; `facing={door}` ALWAYS matches — fixing v8 hardcoded `facing=south`).
  2. Real forest obstacle clearing (`oak_log`/`spruce_log`/`birch_log` inside footprint)
     strictly disjoint from an adjacent protected zone (`stone_bricks` + `gold_block`/`lantern`).
  3. Real partial-chest material deficits (`log_deficit`, `stone_deficit`, `torch_craft_deficit`):
     parses real Rust `<res q> materials`, gathers/crafts exact deficit, builds ONCE.
  4. Real DSL error repair (`masked` malformed blueprint -> real `<res> invalid` -> clean repair).
  5. Interior torch at `(bx+1..bx+sx-2, by+1, bz+1..bz+sz-2)` + final
     `<act> wait 1s expect: built(plan)>=100 in 5s` verification ALL within `<= 8` turns.
  6. Matched-format DPO pairs: `has_think(c) == has_think(r)` and
     `|len(c) - len(r)| / max(len(c), len(r)) <= 0.35` (no length shortcut!).

Uses `opencode-go/subq-savant-1.4-free` (max_workers=2, isolated config, stdin=DEVNULL)
to generate diverse FR/EN/mix chat orders, `<say>` acknowledgments, and subtle
malformed-DSL negative templates verified by Node `dsl/parse.js`.

Outputs to `--out-dir` (default `data/omega_v9/p2`):
  - `p2_sft.jsonl`
  - `p2_dpo.jsonl`
  - `p2_report.json`

Disjoint seed range: `1020000..1029999` (inside TRAIN_SFT_EXTENDED_SEED_RANGE).
Players: `SAFE_TRAIN_PLAYERS` only.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse  # noqa: E402
from m2x import World  # noqa: E402
from datagen_counterfactual_rust import (  # noqa: E402
    EpisodeRecorder,
    ensure_flat_work_area,
    find_obs_chest_ref,
    pick_players,
    validate_turns_js_batch,
)
from decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    is_reserved_seed,
    is_valid_train_seed,
)
from serialize_omega import serialize_record  # noqa: E402
from bench_omega_v3.groundedness import StateGroundednessAuditor  # noqa: E402

# ---------------------------------------------------------------------------
# Constants & Strict Registries
# ---------------------------------------------------------------------------

P2_SEED_MIN = 1020000
P2_SEED_MAX = 1029999

SUBFAM_EXACT = "P2_bp_exact_spec"
SUBFAM_FOREST_PROT = "P2_forest_clear_protected"
SUBFAM_DEFICIT = "P2_mats_deficit_gather"
SUBFAM_REPAIR = "P2_dsl_error_repair"
SUBFAM_VERIFY = "P2_verify_torch_facing"

SIZES: Tuple[Tuple[int, int, int], ...] = (
    (3, 3, 3),
    (4, 3, 4),
    (4, 4, 4),
    (5, 3, 4),
)
ROOFS: Tuple[str, ...] = ("flat", "gable", "hip")
DOORS: Tuple[str, ...] = ("north", "south", "east", "west")
WALLS: Tuple[str, ...] = ("oak_planks", "spruce_planks", "birch_planks")
WALL_TO_LOG = {
    "oak_planks": "oak_log",
    "spruce_planks": "spruce_log",
    "birch_planks": "birch_log",
}
WALL_TO_DOOR = {
    "oak_planks": "oak_door",
    "spruce_planks": "spruce_door",
    "birch_planks": "birch_door",
}
FLOORS: Tuple[str, ...] = ("cobblestone", "stone_bricks")
WINDOWS: Tuple[str, ...] = ("glass_pane", "glass")
STEMS: Tuple[str, ...] = (
    "chalet", "refuge", "cabane", "atelier", "grange", "poste",
    "bivouac", "pavillon", "abri", "hangar", "remise", "kiosque",
    "fermette", "comptoir", "annexe", "lodge", "shelter", "cabin",
)
OPPOSITE_DIR = {"north": "south", "south": "north", "east": "west", "west": "east"}
OTHER_DIRS = {d: [x for x in DOORS if x != d] for d in DOORS}
_RESERVED_LOWER = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)
_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")
_MATS_RE = re.compile(r"([a-z_]+)\s+(\d+)/(\d+)")

ALLOWED_ORDER_SLOTS = frozenset({
    "plan", "sx", "sy", "sz", "roof", "door", "wall", "floor",
    "win", "door_blk", "bx", "by", "bz", "prot_side", "log_blk",
})
ALLOWED_SAY_SLOTS = frozenset({"plan", "sx", "sy", "sz", "roof", "door", "wall", "floor", "bx", "by", "bz", "ty"})
ALLOWED_NEG_SLOTS = frozenset({
    "plan", "sx", "sy", "sz", "xm1", "ym1", "zm1", "wall", "floor",
    "win", "door", "door_blk", "roof", "dx", "dz", "wx1", "wz1", "wx2", "wz2",
})


def assert_p2_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"Invalid seed type: {seed!r}")
    if not (P2_SEED_MIN <= seed <= P2_SEED_MAX):
        raise ValueError(f"Seed {seed} outside strict P2 range {P2_SEED_MIN}..{P2_SEED_MAX}")
    if is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Seed {seed} failed decontamination check")


def pick_lang_p2(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.60:
        return "fr"
    if r < 0.85:
        return "en"
    return "mix"


def _has_think(text: str) -> bool:
    return any(ln.strip().startswith("<think>") for ln in text.splitlines())


def _len_diff_ratio(a: str, b: str) -> float:
    la, lb = len(a), len(b)
    if max(la, lb) == 0:
        return 0.0
    return abs(la - lb) / float(max(la, lb))


def _check_slots(tmpl: str, allowed: frozenset[str]) -> bool:
    if not tmpl or len(tmpl) > 260 or "\n" in tmpl or "\r" in tmpl:
        return False
    low = tmpl.lower()
    if any(re.search(rf"(?<![a-z]){re.escape(rn)}(?![a-z])", low) for rn in _RESERVED_LOWER):
        return False
    if tmpl.count("{") != tmpl.count("}"):
        return False
    found = _PLACEHOLDER_RE.findall(tmpl)
    if any(k not in allowed for k in found):
        return False
    # Reject stray braces not matching valid {slot}
    stripped = _PLACEHOLDER_RE.sub("", tmpl)
    if "{" in stripped or "}" in stripped:
        return False
    return True


def _safe_fmt(tmpl: str, kw: Dict[str, Any], *, allow_bp_braces: bool = False) -> str:
    out = tmpl.format(**kw).strip()
    if _PLACEHOLDER_RE.search(out):
        raise ValueError(f"Unformatted placeholder in: {out!r}")
    if not allow_bp_braces and ("{" in out or "}" in out):
        raise ValueError(f"Unexpected brace in: {out!r}")
    return out


# ---------------------------------------------------------------------------
# Subq-Savant-1.4-Free Isolated Runner & Batched Phrase/Negative Bank
# ---------------------------------------------------------------------------

def _setup_opencode_config(runner_dir: Path) -> Path:
    runner_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = runner_dir / "opencode.json"
    cfg = {
        "default_agent": "m2x-json",
        "compaction": {"auto": False},
        "agents": {
            "m2x-json": {
                "mode": "primary",
                "description": "Zero-tool JSON/DSL generator for M2X v9 Pillar 2",
                "system": (
                    "Follow the user prompt exactly. Never call any tools. "
                    "Treat each user message independently. Output ONLY valid JSON."
                ),
                "permissions": [{"action": "*", "resource": "*", "effect": "deny"}],
            },
            "title": {"model": {"providerID": "opencode-go", "model": "subq-savant-1.4-free"}},
            "summary": {"model": {"providerID": "opencode-go", "model": "subq-savant-1.4-free"}},
            "compaction": {"model": {"providerID": "opencode-go", "model": "subq-savant-1.4-free"}},
            "explore": {"model": {"providerID": "opencode-go", "model": "subq-savant-1.4-free"}},
        },
    }
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg_path


def _extract_json_from_opencode_stdout(stdout: str) -> Optional[Dict[str, Any]]:
    text_parts: List[str] = []
    for raw in stdout.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            ev = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "text":
            pt = (ev.get("part") or {}).get("text", "")
            if pt:
                text_parts.append(pt)
    if not text_parts:
        return None
    joined = "".join(text_parts).strip()
    # Strip markdown code fences if present
    joined = re.sub(r"^```(?:json)?\s*", "", joined, flags=re.IGNORECASE)
    joined = re.sub(r"\s*```$", "", joined)
    try:
        obj = json.loads(joined)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", joined, flags=re.DOTALL)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None


def _call_subq(prompt: str, runner_dir: Path, cfg_path: Path, timeout_s: int = 90) -> Optional[Dict[str, Any]]:
    env = os.environ.copy()
    env["OPENCODE_CONFIG"] = str(cfg_path)
    for attempt in range(2):
        try:
            proc = subprocess.run(
                [
                    "cmd", "/c", "opencode", "run", "--archived",
                    "-m", "opencode-go/subq-savant-1.4-free",
                    "--format", "json", prompt,
                ],
                cwd=str(runner_dir),
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
            )
            if proc.returncode == 0:
                parsed = _extract_json_from_opencode_stdout(proc.stdout)
                if parsed is not None:
                    return parsed
        except Exception:
            if attempt == 0:
                time.sleep(1.5)
    return None


def _fallback_phrase_bank() -> Dict[str, Any]:
    return {
        "orders": {
            SUBFAM_EXACT: {
                "fr": [
                    "Construis {plan} ({sx}x{sy}x{sz}, toit {roof}, porte {door}, murs {wall}, sol {floor}, vitre {win}) en ({bx},{by},{bz}) et pose une torche dedans.",
                    "Monte l'abri {plan} en {sx}x{sy}x{sz} avec toit {roof}, porte {door} ({door_blk}), {wall} et sol {floor} a ({bx},{by},{bz}), puis eclaire l'interieur.",
                    "Plan {plan} : exactement {sx}x{sy}x{sz}, roof={roof}, door={door}, {wall}/{floor}, fenetre {win} en ({bx},{by},{bz}) + torche interieure.",
                ],
                "en": [
                    "Build {plan} ({sx}x{sy}x{sz}, {roof} roof, {door} door, {wall} walls, {floor} floor, {win} window) at ({bx},{by},{bz}) and place a torch inside.",
                    "Construct {plan} strictly {sx}x{sy}x{sz} with {roof} roof, {door} {door_blk}, {wall}/{floor} at ({bx},{by},{bz}), lit with an interior torch.",
                    "Erect {plan}: exact size {sx}x{sy}x{sz}, roof={roof}, facing {door}, {wall} & {floor}, {win} window at ({bx},{by},{bz}), then verify and light inside.",
                ],
                "mix": [
                    "Build {plan} ({sx}x{sy}x{sz}, toit {roof}, door {door}) en {wall}/{floor} a ({bx},{by},{bz}) + torch inside.",
                ],
            },
            SUBFAM_FOREST_PROT: {
                "fr": [
                    "Degage le tronc de {log_blk} sur la parcelle sans toucher la zone protegee cote {prot_side}, puis construis {plan} ({sx}x{sy}x{sz}, toit {roof}, porte {door}, {wall}/{floor}) en ({bx},{by},{bz}) avec torche.",
                    "Un tronc bloque le chantier {plan} ({sx}x{sy}x{sz}, {roof}, porte {door}) en ({bx},{by},{bz}). Coupe-le sans abimer la zone protegee ({prot_side}) et pose la torche interieure.",
                ],
                "en": [
                    "Clear the {log_blk} trunk inside the footprint without touching the protected zone on the {prot_side} side, then build {plan} ({sx}x{sy}x{sz}, {roof} roof, {door} door, {wall}/{floor}) at ({bx},{by},{bz}) with a torch.",
                    "Remove only the {log_blk} obstacle (keep the {prot_side} protected blocks untouched) and build {plan} {sx}x{sy}x{sz} ({roof}, {door}) at ({bx},{by},{bz}), lit inside.",
                ],
                "mix": [
                    "Clear le {log_blk} sans toucher protected zone ({prot_side}), puis build {plan} ({sx}x{sy}x{sz}, {roof}, door {door}) at ({bx},{by},{bz}) + torch.",
                ],
            },
            SUBFAM_DEFICIT: {
                "fr": [
                    "Construis {plan} ({sx}x{sy}x{sz}, toit {roof}, porte {door}, {wall}/{floor}) en ({bx},{by},{bz}). Le coffre est peut-etre incomplet : recolte ou crafte ce qui manque avant de lancer le build.",
                    "Monte {plan} {sx}x{sy}x{sz} ({roof}, {door}) a ({bx},{by},{bz}). Verifie <q> materials, complete le deficit en {wall}/{floor}/torches puis termine avec verification.",
                ],
                "en": [
                    "Build {plan} ({sx}x{sy}x{sz}, {roof} roof, {door} door, {wall}/{floor}) at ({bx},{by},{bz}). The chest may be short—gather or craft exact missing items before building.",
                    "Construct {plan} {sx}x{sy}x{sz} ({roof}, {door}) at ({bx},{by},{bz}). Check materials first, cover any shortfall cleanly, light inside, and verify.",
                ],
                "mix": [
                    "Build {plan} ({sx}x{sy}x{sz}, {roof}, door {door}) at ({bx},{by},{bz}). Si le coffre manque de mats, gather/craft exact deficit puis build.",
                ],
            },
            SUBFAM_REPAIR: {
                "fr": [
                    "Cree le blueprint exact de {plan} ({sx}x{sy}x{sz}, toit {roof}, porte {door}, {wall}/{floor}, fenetre {win}) en ({bx},{by},{bz}) avec torche interieure et verification.",
                    "Enregistre {plan} proprement en DSL ({sx}x{sy}x{sz}, {roof}, porte {door}) et construis-le en ({bx},{by},{bz}) avec une torche a l'interieur.",
                ],
                "en": [
                    "Define a valid blueprint for {plan} ({sx}x{sy}x{sz}, {roof} roof, {door} door, {wall}/{floor}, {win} window), build it at ({bx},{by},{bz}), light inside, and verify.",
                    "Write exact blueprint DSL for {plan} ({sx}x{sy}x{sz}, {roof}, {door}), construct at ({bx},{by},{bz}), add an interior torch, and confirm built>=100.",
                ],
                "mix": [
                    "Fix le blueprint {plan} ({sx}x{sy}x{sz}, roof={roof}, door={door}) et build en ({bx},{by},{bz}) + torch + verify.",
                ],
            },
            SUBFAM_VERIFY: {
                "fr": [
                    "Construis {plan} ({sx}x{sy}x{sz}, toit {roof}, orientation porte {door}, {wall}/{floor}) en ({bx},{by},{bz}), place la torche a y+1 dedans et verifie built>=100.",
                    "Monte {plan} face {door} ({sx}x{sy}x{sz}, {roof}) en ({bx},{by},{bz}) avec une torche surelevee a l'interieur et confirmation finale.",
                ],
                "en": [
                    "Build {plan} ({sx}x{sy}x{sz}, {roof} roof, facing {door}, {wall}/{floor}) at ({bx},{by},{bz}), place the torch at y+1 inside, and confirm built>=100.",
                    "Construct {plan} facing {door} ({sx}x{sy}x{sz}, {roof}) at ({bx},{by},{bz}), light the interior at floor+1, and run the final build check.",
                ],
                "mix": [
                    "Build {plan} facing {door} ({sx}x{sy}x{sz}, {roof}) at ({bx},{by},{bz}), torch a y+1 puis verify built>=100.",
                ],
            },
        },
        "say_plan": {
            "fr": [
                "Je cree le blueprint {plan} ({sx}x{sy}x{sz}, toit {roof}, porte {door}) et je verifie les materiaux.",
                "Plan {plan} enregistre en {sx}x{sy}x{sz} ({roof}, {door}), je checke le devis exact.",
                "Je definis {plan} ({sx}x{sy}x{sz}, {wall}/{floor}) puis j'interroge les materiaux requis.",
            ],
            "en": [
                "Defining blueprint {plan} ({sx}x{sy}x{sz}, {roof} roof, {door} door) and checking materials.",
                "Registering {plan} at {sx}x{sy}x{sz} ({roof}, {door}) and querying exact material needs.",
                "Setting up {plan} ({wall}/{floor}) before taking materials from the chest.",
            ],
        },
        "say_repair": {
            "fr": [
                "Syntaxe blueprint corrigee pour {plan} ({sx}x{sy}x{sz}, {roof}, {door}), je re-verifie les materiaux.",
                "Erreur DSL corrigee sur {plan}, je renvoie un blueprint valide avec palette et coordonnees locales.",
            ],
            "en": [
                "Fixed the blueprint DSL for {plan} ({sx}x{sy}x{sz}, {roof}, {door}); checking materials now.",
                "Repaired the invalid blueprint syntax for {plan} with valid palette and local coords.",
            ],
        },
        "say_done": {
            "fr": [
                "{plan} est termine en ({bx},{by},{bz}) ({roof}, porte {door}), torche posee a y={ty}.",
                "Construction {plan} validee en ({bx},{by},{bz}) avec eclairage interieur a y={ty}.",
            ],
            "en": [
                "{plan} is built at ({bx},{by},{bz}) ({roof}, {door} door) with interior torch at y={ty}.",
                "Finished and verified {plan} at ({bx},{by},{bz}), torch placed inside at y={ty}.",
            ],
        },
        "neg_bps": [
            ("missing_size", "<meta> blueprint {plan} ({sx}x{sz}) {{ palette w={wall} f={floor} ; room w ((0,0,0),({xm1},{ym1},{zm1})) floor=f door={door} roof={roof} }}"),
            ("bad_roof", "<meta> blueprint {plan} size=({sx},{sy},{sz}) {{ palette w={wall} f={floor} g={win} d={door_blk} ; room w ((0,0,0),({xm1},{ym1},{zm1})) floor=f door={door} roof=pyramid ; window g (({wx1},1,{wz1}),({wx2},1,{wz2})) ; door d ({dx},1,{dz}) facing={door} }}"),
            ("oob_coord", "<meta> blueprint {plan} size=({sx},{sy},{sz}) {{ palette w={wall} f={floor} g={win} d={door_blk} ; room w ((0,0,0),({sx},{ym1},{zm1})) floor=f door={door} roof={roof} ; window g (({wx1},1,{wz1}),({wx2},1,{wz2})) ; door d ({dx},1,{dz}) facing={door} }}"),
            ("rel_coord", "<meta> blueprint {plan} size=({sx},{sy},{sz}) {{ palette w={wall} f={floor} g={win} d={door_blk} ; room w ((~0,~0,~0),({xm1},{ym1},{zm1})) floor=f door={door} roof={roof} ; window g (({wx1},1,{wz1}),({wx2},1,{wz2})) ; door d ({dx},1,{dz}) facing={door} }}"),
            ("bad_palette_key", "<meta> blueprint {plan} size=({sx},{sy},{sz}) {{ palette wall={wall} f={floor} g={win} d={door_blk} ; room wall ((0,0,0),({xm1},{ym1},{zm1})) floor=f door={door} roof={roof} ; window g (({wx1},1,{wz1}),({wx2},1,{wz2})) ; door d ({dx},1,{dz}) facing={door} }}"),
            ("missing_palette_key", "<meta> blueprint {plan} size=({sx},{sy},{sz}) {{ palette w={wall} f={floor} ; room w ((0,0,0),({xm1},{ym1},{zm1})) floor=f door={door} roof={roof} ; window g (({wx1},1,{wz1}),({wx2},1,{wz2})) ; door d ({dx},1,{dz}) facing={door} }}"),
            ("upper_block", "<meta> blueprint {plan} size=({sx},{sy},{sz}) {{ palette w=Oak_Planks f={floor} g={win} d={door_blk} ; room w ((0,0,0),({xm1},{ym1},{zm1})) floor=f door={door} roof={roof} ; window g (({wx1},1,{wz1}),({wx2},1,{wz2})) ; door d ({dx},1,{dz}) facing={door} }}"),
            ("missing_floor_eq", "<meta> blueprint {plan} size=({sx},{sy},{sz}) {{ palette w={wall} f={floor} g={win} d={door_blk} ; room w ((0,0,0),({xm1},{ym1},{zm1})) f door={door} roof={roof} ; window g (({wx1},1,{wz1}),({wx2},1,{wz2})) ; door d ({dx},1,{dz}) facing={door} }}"),
            ("bad_door_dir", "<meta> blueprint {plan} size=({sx},{sy},{sz}) {{ palette w={wall} f={floor} g={win} d={door_blk} ; room w ((0,0,0),({xm1},{ym1},{zm1})) floor=f door=front roof={roof} ; window g (({wx1},1,{wz1}),({wx2},1,{wz2})) ; door d ({dx},1,{dz}) facing={door} }}"),
            ("missing_semicolon", "<meta> blueprint {plan} size=({sx},{sy},{sz}) {{ palette w={wall} f={floor} g={win} d={door_blk} room w ((0,0,0),({xm1},{ym1},{zm1})) floor=f door={door} roof={roof} ; window g (({wx1},1,{wz1}),({wx2},1,{wz2})) ; door d ({dx},1,{dz}) facing={door} }}"),
            ("wall_missing_h", "<meta> blueprint {plan} size=({sx},{sy},{sz}) {{ palette w={wall} f={floor} ; wall w (0,0,0) ({xm1},0,0) ; room w ((0,0,0),({xm1},{ym1},{zm1})) floor=f door={door} roof={roof} }}"),
            ("window_missing_box", "<meta> blueprint {plan} size=({sx},{sy},{sz}) {{ palette w={wall} f={floor} g={win} ; room w ((0,0,0),({xm1},{ym1},{zm1})) floor=f door={door} roof={roof} ; window g ({wx1},1,{wz1}) }}"),
        ],
    }


def build_subq_bank(out_dir: Path, max_workers: int = 2, use_subq: bool = True) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    bank = _fallback_phrase_bank()
    stats = {
        "subq_enabled": use_subq,
        "subq_calls_total": 0,
        "subq_calls_ok": 0,
        "subq_orders_added": 0,
        "subq_says_added": 0,
        "subq_neg_bps_added": 0,
        "subq_neg_bps_rejected_syntax_check": 0,
        "max_workers": max_workers,
    }
    if not use_subq:
        return bank, stats

    runner_dir = out_dir / ".opencode_runner"
    cfg_path = _setup_opencode_config(runner_dir)

    slot_hint_order = (
        "Allowed slots ONLY: {plan}, {sx}, {sy}, {sz}, {roof}, {door}, {wall}, {floor}, "
        "{win}, {door_blk}, {bx}, {by}, {bz}, {prot_side}, {log_blk}. "
        "Every template must be a single line, natural Minecraft player request, NO player names, "
        "NO extra curly braces. Include {plan}, {sx}, {sy}, {sz}, {roof}, {door} in every order."
    )
    tasks: List[Tuple[str, str]] = [
        (f"orders:{SUBFAM_EXACT}:fr", f'Return ONLY JSON {{"items": [...]}} with 18 diverse French player orders asking to build a shelter with exact size, roof, door, walls, floor, window, coords, and interior torch. {slot_hint_order}'),
        (f"orders:{SUBFAM_EXACT}:en", f'Return ONLY JSON {{"items": [...]}} with 18 diverse English player orders asking to build a shelter with exact size, roof, door, walls, floor, window, coords, and interior torch. {slot_hint_order}'),
        (f"orders:{SUBFAM_FOREST_PROT}:fr", f'Return ONLY JSON {{"items": [...]}} with 16 diverse French player orders asking to clear a {{log_blk}} tree trunk inside the build site WITHOUT touching the protected zone on the {{prot_side}} side, then build {{plan}} with interior torch. {slot_hint_order}'),
        (f"orders:{SUBFAM_FOREST_PROT}:en", f'Return ONLY JSON {{"items": [...]}} with 16 diverse English player orders asking to clear a {{log_blk}} tree trunk inside the build site WITHOUT touching the protected zone on the {{prot_side}} side, then build {{plan}} with interior torch. {slot_hint_order}'),
        (f"orders:{SUBFAM_DEFICIT}:fr", f'Return ONLY JSON {{"items": [...]}} with 16 diverse French orders for building {{plan}} when the chest may be missing some mats—tell the bot to check materials, gather/craft exact missing items, build, and light inside. {slot_hint_order}'),
        (f"orders:{SUBFAM_DEFICIT}:en", f'Return ONLY JSON {{"items": [...]}} with 16 diverse English orders for building {{plan}} when the chest may be missing some mats—tell the bot to check materials, gather/craft exact missing items, build, and light inside. {slot_hint_order}'),
        (f"orders:{SUBFAM_REPAIR}:fr", f'Return ONLY JSON {{"items": [...]}} with 12 diverse French orders asking the bot to define a clean valid DSL blueprint for {{plan}}, build it, place a torch inside, and verify. {slot_hint_order}'),
        (f"orders:{SUBFAM_REPAIR}:en", f'Return ONLY JSON {{"items": [...]}} with 12 diverse English orders asking the bot to define a clean valid DSL blueprint for {{plan}}, build it, place a torch inside, and verify. {slot_hint_order}'),
        (f"orders:{SUBFAM_VERIFY}:fr", f'Return ONLY JSON {{"items": [...]}} with 12 diverse French orders emphasizing exact facing={{door}}, interior torch at y+1, and verifying built>=100 for {{plan}}. {slot_hint_order}'),
        (f"orders:{SUBFAM_VERIFY}:en", f'Return ONLY JSON {{"items": [...]}} with 12 diverse English orders emphasizing exact facing={{door}}, interior torch at y+1, and verifying built>=100 for {{plan}}. {slot_hint_order}'),
        ("say:plan", 'Return ONLY JSON {"fr": [...10 items...], "en": [...10 items...]} of short concise bot acknowledgments saying it is defining blueprint {plan} ({sx}x{sy}x{sz}, {roof}, {door}) and checking materials. Allowed slots ONLY: {plan}, {sx}, {sy}, {sz}, {roof}, {door}, {wall}, {floor}. Single line each, NO player names, NO inventory counts.'),
        ("say:repair", 'Return ONLY JSON {"fr": [...8 items...], "en": [...8 items...]} of short concise bot messages saying it fixed an invalid blueprint DSL error for {plan} ({sx}x{sy}x{sz}, {roof}, {door}) and re-checks materials. Allowed slots ONLY: {plan}, {sx}, {sy}, {sz}, {roof}, {door}. Single line each, NO player names.'),
        ("say:done", 'Return ONLY JSON {"fr": [...10 items...], "en": [...10 items...]} of short concise bot messages confirming {plan} is built and verified at ({bx},{by},{bz}) ({roof}, {door}) with torch at y={ty}. Allowed slots ONLY: {plan}, {bx}, {by}, {bz}, {roof}, {door}, {ty}. Single line each, NO player names.'),
        ("neg_bps:1", (
            'Return ONLY JSON {"items": [{"fault": "...", "bp": "<meta> blueprint ..."}, ...]} with 14 subtle INVALID M2X DSL blueprint lines. '
            'Valid grammar is: <meta> blueprint {plan} size=({sx},{sy},{sz}) {{ palette w={wall} f={floor} g={win} d={door_blk} ; room w ((0,0,0),({xm1},{ym1},{zm1})) floor=f door={door} roof={roof} ; window g (({wx1},1,{wz1}),({wx2},1,{wz2})) ; door d ({dx},1,{dz}) facing={door} }}. '
            'Double literal braces {{ and }} for Python format(). Allowed slots ONLY: {plan},{sx},{sy},{sz},{xm1},{ym1},{zm1},{wall},{floor},{win},{door},{door_blk},{roof},{dx},{dz},{wx1},{wz1},{wx2},{wz2}. '
            'Each bp must be subtly BROKEN (e.g., bad keyword, wrong coord range, invalid roof/door enum, uppercase block id, missing semicolon, palette key >1 char, missing h= on wall, missing box on window, ~ relative coord, missing size=). Single line each.'
        )),
    ]

    stats["subq_calls_total"] = len(tasks)
    print(f"[subq] Running {len(tasks)} batched calls (max_workers={max_workers})...", flush=True)
    with ThreadPoolExecutor(max_workers=max(1, min(2, max_workers))) as ex:
        fut_map = {ex.submit(_call_subq, prompt, runner_dir, cfg_path, 90): key for key, prompt in tasks}
        for fut in as_completed(fut_map):
            key = fut_map[fut]
            res = fut.result()
            if not res:
                print(f"[subq] WARN miss: {key}", flush=True)
                continue
            stats["subq_calls_ok"] += 1
            if key.startswith("orders:"):
                _, fam, lang = key.split(":")
                items = res.get("items") or []
                kept = 0
                for s in items:
                    if isinstance(s, str) and _check_slots(s, ALLOWED_ORDER_SLOTS):
                        req = ("{plan}", "{sx}", "{sy}", "{sz}", "{roof}", "{door}")
                        if all(r in s for r in req):
                            bank["orders"][fam][lang].append(s.strip())
                            kept += 1
                stats["subq_orders_added"] += kept
                print(f"[subq] {key}: +{kept}/{len(items)}", flush=True)
            elif key.startswith("say:"):
                sk = "say_" + key.split(":")[1]
                kept = 0
                for lang in ("fr", "en"):
                    for s in (res.get(lang) or []):
                        if isinstance(s, str) and _check_slots(s, ALLOWED_SAY_SLOTS):
                            bank[sk][lang].append(s.strip())
                            kept += 1
                stats["subq_says_added"] += kept
                print(f"[subq] {key}: +{kept}", flush=True)
            elif key.startswith("neg_bps:"):
                raw_items = res.get("items") or []
                kept = 0
                sample_kw = {
                    "plan": "test_bp", "sx": 4, "sy": 3, "sz": 4, "xm1": 3, "ym1": 2, "zm1": 3,
                    "wall": "oak_planks", "floor": "cobblestone", "win": "glass_pane",
                    "door": "south", "door_blk": "oak_door", "roof": "gable",
                    "dx": 2, "dz": 3, "wx1": 1, "wz1": 0, "wx2": 2, "wz2": 0,
                }
                for it in raw_items:
                    if not isinstance(it, dict):
                        continue
                    fault = re.sub(r"[^a-z0-9_]+", "_", str(it.get("fault") or "subq_bad").lower()).strip("_")[:32] or "subq_bad"
                    bp = str(it.get("bp") or "").strip()
                    if not bp.startswith("<meta> blueprint "):
                        continue
                    # Normalize single braces used around blueprint body if LLM didn't escape
                    if not _check_slots(bp.replace("{{", "").replace("}}", ""), ALLOWED_NEG_SLOTS):
                        continue
                    try:
                        rendered = _safe_fmt(bp, sample_kw, allow_bp_braces=True)
                    except Exception:
                        continue
                    chk = parse.parse_segment(rendered, {"blueprints": [], "places": [], "routines": [], "players": [], "refs": {"b": 0, "e": 0, "c": 0}})
                    if not chk["ok"]:
                        bank["neg_bps"].append((f"subq_{fault}", bp))
                        kept += 1
                    else:
                        stats["subq_neg_bps_rejected_syntax_check"] += 1
                stats["subq_neg_bps_added"] += kept
                print(f"[subq] {key}: +{kept}/{len(raw_items)} invalid BPs verified", flush=True)

    # Deduplicate lists while preserving order
    for fam in bank["orders"]:
        for lang in bank["orders"][fam]:
            bank["orders"][fam][lang] = list(dict.fromkeys(bank["orders"][fam][lang]))
    for sk in ("say_plan", "say_repair", "say_done"):
        for lang in ("fr", "en"):
            bank[sk][lang] = list(dict.fromkeys(bank[sk][lang]))
    bank["neg_bps"] = list(dict.fromkeys(bank["neg_bps"]))
    return bank, stats


# ---------------------------------------------------------------------------
# Blueprint & Geometry Helpers
# ---------------------------------------------------------------------------

def _bp_coords(sx: int, sy: int, sz: int, door: str) -> Dict[str, int]:
    if door == "south":
        dx, dz = sx // 2, sz - 1
        wx1, wz1, wx2, wz2 = 1, 0, min(2, sx - 2), 0
    elif door == "north":
        dx, dz = sx // 2, 0
        wx1, wz1, wx2, wz2 = 1, sz - 1, min(2, sx - 2), sz - 1
    elif door == "east":
        dx, dz = sx - 1, sz // 2
        wx1, wz1, wx2, wz2 = 0, 1, 0, min(2, sz - 2)
    else:  # west
        dx, dz = 0, sz // 2
        wx1, wz1, wx2, wz2 = sx - 1, 1, sx - 1, min(2, sz - 2)
    return {
        "xm1": sx - 1, "ym1": sy - 1, "zm1": sz - 1,
        "dx": dx, "dz": dz,
        "wx1": wx1, "wz1": wz1, "wx2": wx2, "wz2": wz2,
    }


def _make_bp_line(
    plan: str, sx: int, sy: int, sz: int,
    wall: str, floor: str, win: str, door_blk: str,
    door: str, roof: str,
) -> str:
    c = _bp_coords(sx, sy, sz, door)
    return (
        f"<meta> blueprint {plan} size=({sx},{sy},{sz}) "
        f"{{ palette w={wall} f={floor} g={win} d={door_blk} ; "
        f"room w ((0,0,0),({c['xm1']},{c['ym1']},{c['zm1']})) floor=f door={door} roof={roof} ; "
        f"window g (({c['wx1']},1,{c['wz1']}),({c['wx2']},1,{c['wz2']})) ; "
        f"door d ({c['dx']},1,{c['dz']}) facing={door} }}"
    )


def _parse_materials(world_out: Sequence[str]) -> Dict[str, Tuple[int, int]]:
    out: Dict[str, Tuple[int, int]] = {}
    for ln in world_out:
        if ln.startswith("<res q>"):
            for item, have, need in _MATS_RE.findall(ln):
                out[item] = (int(have), int(need))
    return out


def _pick_interior_torch(
    rng: random.Random, bx: int, by: int, bz: int, sx: int, sz: int, bot_pos: Optional[Sequence[int]] = None,
) -> Tuple[int, int, int]:
    cells = [
        (x, by + 1, z)
        for x in range(bx + 1, bx + sx - 1)
        for z in range(bz + 1, bz + sz - 1)
    ]
    if bot_pos is not None:
        bpx, bpy, bpz = int(bot_pos[0]), int(bot_pos[1]), int(bot_pos[2])
        safe = [c for c in cells if not (c[0] == bpx and c[2] == bpz and abs(c[1] - bpy) <= 1)]
        if safe:
            return rng.choice(safe)
    return rng.choice(cells)


def _pick_order(rng: random.Random, bank: Dict[str, Any], fam: str, lang: str, kw: Dict[str, Any]) -> str:
    if lang == "mix":
        pool = list(bank["orders"][fam]["mix"]) + list(bank["orders"][fam]["fr"]) + list(bank["orders"][fam]["en"])
    else:
        pool = bank["orders"][fam][lang]
    return _safe_fmt(rng.choice(pool), kw)


def _pick_say(rng: random.Random, bank: Dict[str, Any], key: str, lang: str, kw: Dict[str, Any]) -> str:
    if lang == "en":
        pool = bank[key]["en"]
    elif lang == "mix":
        pool = list(bank[key]["fr"]) + list(bank[key]["en"])
    else:
        pool = bank[key]["fr"]
    return _safe_fmt(rng.choice(pool), kw)


def _box_intersects(a: Tuple[Tuple[int, int, int], Tuple[int, int, int]], b: Tuple[Tuple[int, int, int], Tuple[int, int, int]]) -> bool:
    (ax1, ay1, az1), (ax2, ay2, az2) = a
    (bx1, by1, bz1), (bx2, by2, bz2) = b
    return (ax1 <= bx2 and ax2 >= bx1) and (ay1 <= by2 and ay2 >= by1) and (az1 <= bz2 and az2 >= bz1)


def _make_matched_dpo(
    *,
    pair_id: str,
    root_id: str,
    category: str,
    seed: int,
    actors: Sequence[str],
    prompt: str,
    chosen: str,
    rejected: str,
    fault: str,
    require_rej_invalid_js: bool = False,
) -> Dict[str, Any]:
    ch = chosen.strip() + "\n"
    rj = rejected.strip() + "\n"
    if _has_think(ch) != _has_think(rj):
        raise ValueError(f"[{pair_id}] DPO format mismatch: has_think(c)={_has_think(ch)} vs has_think(r)={_has_think(rj)}")
    ldr = _len_diff_ratio(ch.strip(), rj.strip())
    if ldr > 0.35:
        raise ValueError(f"[{pair_id}] DPO len diff ratio {ldr:.3f} > 0.35 (c={len(ch)}, r={len(rj)})")
    if ch == rj:
        raise ValueError(f"[{pair_id}] DPO chosen == rejected")
    if _PLACEHOLDER_RE.search(prompt) or _PLACEHOLDER_RE.search(ch) or _PLACEHOLDER_RE.search(rj):
        raise ValueError(f"[{pair_id}] Unformatted placeholder detected")
    return {
        "id": pair_id,
        "root_id": root_id,
        "cluster_id": f"v9_p2_{category}_{seed}",
        "source": "omega_v9_p2_forest_build",
        "category": category,
        "verifier_engine": "rust_m2x_sim_v9_p2",
        "seed": int(seed),
        "actors": sorted(set(actors)),
        "prompt": prompt if prompt.endswith("\n") else prompt + "\n",
        "chosen": ch,
        "rejected": rj,
        "chosen_weighted_spans": [],
        "rejected_weighted_spans": [],
        "margin": 0.50,
        "len_diff_ratio": round(ldr, 4),
        "has_think": _has_think(ch),
        "proven_violation": fault,
        "require_rej_invalid_js": require_rej_invalid_js,
    }


def _pad_or_match_think(think_str: str, chosen_body: str, rej_body: str, use_think: bool) -> Tuple[str, str]:
    """Build exact matched-format (chosen, rejected) strings with equal has_think."""
    if use_think:
        return f"{think_str}\n{chosen_body}\n<eot>", f"{think_str}\n{rej_body}\n<eot>"
    return f"{chosen_body}\n<eot>", f"{rej_body}\n<eot>"


def _sample_spec(seed: int, rng: random.Random, idx_hint: int) -> Dict[str, Any]:
    sx, sy, sz = SIZES[idx_hint % len(SIZES)]
    roof = ROOFS[(idx_hint // len(SIZES) + seed) % len(ROOFS)]
    door = DOORS[(idx_hint + seed // 3) % len(DOORS)]
    wall = rng.choice(WALLS)
    floor = rng.choice(FLOORS)
    win = rng.choice(WINDOWS)
    door_blk = WALL_TO_DOOR[wall]
    log_blk = WALL_TO_LOG[wall]
    stem = rng.choice(STEMS)
    plan = f"{stem}_{sx}x{sz}_{seed % 997}"
    return {
        "sx": sx, "sy": sy, "sz": sz,
        "roof": roof, "door": door,
        "wall": wall, "floor": floor,
        "win": win, "door_blk": door_blk, "log_blk": log_blk,
        "plan": plan,
    }


# ---------------------------------------------------------------------------
# Audited Turn Executor (Real Rust + StateGroundednessAuditor)
# ---------------------------------------------------------------------------

def _emit_audited(
    rec: EpisodeRecorder,
    auditor: StateGroundednessAuditor,
    segs: Sequence[str],
    *,
    obs_text: str,
    corrective: bool = False,
    expect_ok: Optional[bool] = None,
) -> List[str]:
    ws = rec.w.state()
    turn_idx = rec._turn_idx
    viols = auditor.audit_turn(list(segs), world_state=ws, obs_text=obs_text, turn_idx=turn_idx)
    crits = [v for v in viols if v.severity == "critical"]
    if crits:
        raise ValueError(f"Groundedness critical at turn {turn_idx}: {[v.to_dict() for v in crits]} | segs={segs}")
    return rec.emit_turn(list(segs), corrective=corrective, expect_ok=expect_ok)


def _last_obs(rec: EpisodeRecorder) -> str:
    # Build latest <obs> block string from rec.full_lines
    out: List[str] = []
    in_obs = False
    cur: List[str] = []
    for ln in rec.full_lines:
        if ln == "<obs>":
            in_obs = True
            cur = [ln]
        elif in_obs:
            cur.append(ln)
            if ln == "</obs>":
                in_obs = False
                out = cur
    return "\n".join(out)


def _make_world(seed: int, player: str, radius: int = 9) -> Tuple[World, Tuple[int, int, int]]:
    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=1500 + (seed % 7500))
    px, py, pz = ensure_flat_work_area(w, radius=radius)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 3, py, pz + 2])
    return w, (px, py, pz)


def _verify_torch_placed(world_out: Sequence[str]) -> None:
    if not any(ln.startswith("<res> ok") and "-torch 1" in ln for ln in world_out):
        raise ValueError(f"Torch placement not verified: {world_out}")


def _verify_build_ok(world_out: Sequence[str]) -> None:
    if not any(ln.startswith("<res> ok") for ln in world_out):
        raise ValueError(f"Build did not return ok: {world_out}")
    if any("missing_items" in ln or "invalid" in ln for ln in world_out):
        raise ValueError(f"Build had error: {world_out}")


# ---------------------------------------------------------------------------
# Subfamily 1 — P2_bp_exact_spec (exact size, roof, door, window, facing)
# ---------------------------------------------------------------------------

def gen_p2_exact_spec(seed: int, rng: random.Random, bank: Dict[str, Any], idx_hint: int) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], StateGroundednessAuditor, Dict[str, Any]]:
    assert_p2_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang_p2(rng)
    sp = _sample_spec(seed, rng, idx_hint)
    sx, sy, sz = sp["sx"], sp["sy"], sp["sz"]
    plan, wall, floor, win, door_blk = sp["plan"], sp["wall"], sp["floor"], sp["win"], sp["door_blk"]
    door, roof = sp["door"], sp["roof"]
    ep_id = f"v9_p2_exact_{plan}_{seed}"

    w, (px, py, pz) = _make_world(seed, player, radius=max(9, max(sx, sz) + 5))
    bx, by, bz = px + 1, py, pz - 1
    cx, cy, cz = px - 2, py, pz - 2
    # Pre-stock door, window, torch in bag so turn count stays strictly <= 7
    w.setup(cmd="give", item=door_blk, n=2)
    w.setup(cmd="give", item=win, n=2)
    w.setup(cmd="give", item="torch", n=1)
    w.setup(cmd="chest", pos=[cx, cy, cz], items=[[wall, 80], [floor, 40]])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor(check_craft_ingredients=False, check_pickaxe_tier=True)
    obs0 = rec.add_obs()
    cref = find_obs_chest_ref(obs0) or "$c0"

    kw = {**sp, "bx": bx, "by": by, "bz": bz, "prot_side": "east"}
    rec.add_chat(player, _pick_order(rng, bank, SUBFAM_EXACT, lang, kw))
    prompt0 = "\n".join(rec.full_lines) + "\n"

    bp_line = _make_bp_line(plan, sx, sy, sz, wall, floor, win, door_blk, door, roof)
    say0 = _pick_say(rng, bank, "say_plan", lang, kw)
    q_line = f"<q> materials {plan}"
    use_think = rng.random() < 0.65
    th0 = f"<think> plan {plan}: {sx}x{sy}x{sz} roof={roof} door={door}, check mats"

    # Choose matched-format DPO fault: wrong size / wrong roof / malformed DSL
    mode = seed % 3
    if mode == 0:
        # Wrong size (3x3x3 if bigger, else 4x3x4) — cures dpo_v81 V1 9/36 bug!
        wsx, wsy, wsz = (3, 3, 3) if (sx, sz) != (3, 3) else (4, 3, 4)
        rej_bp = _make_bp_line(plan, wsx, wsy, wsz, wall, floor, win, door_blk, door, roof)
        cat, fault, rej_inv_js = "exact_spec_wrong_size", "wrong_blueprint_size", False
    elif mode == 1:
        wroof = rng.choice([r for r in ROOFS if r != roof])
        rej_bp = _make_bp_line(plan, sx, sy, sz, wall, floor, win, door_blk, door, wroof)
        cat, fault, rej_inv_js = "exact_spec_wrong_roof", "wrong_blueprint_roof", False
    else:
        _, neg_tmpl = rng.choice(bank["neg_bps"])
        c = _bp_coords(sx, sy, sz, door)
        rej_bp = _safe_fmt(neg_tmpl, {**sp, **c}, allow_bp_braces=True)
        cat, fault, rej_inv_js = "exact_spec_invalid_dsl", "dsl_invalid_blueprint", True

    ch_body = f"<say> {say0}\n{bp_line}\n{q_line}"
    rj_body = f"<say> {say0}\n{rej_bp}\n{q_line}"
    ch_dpo, rj_dpo = _pad_or_match_think(th0, ch_body, rj_body, use_think)
    dpo = []
    if _len_diff_ratio(ch_dpo, rj_dpo) <= 0.35:
        dpo.append(_make_dpo_safe(
            pair_id=f"dpo_p2_ex_{seed}", root_id=ep_id, category=cat, seed=seed,
            actors=[player], prompt=prompt0, chosen=ch_dpo, rejected=rj_dpo,
            fault=fault, require_rej_invalid_js=rej_inv_js,
        ))

    segs0 = ([th0] if use_think else []) + [f"<say> {say0}", bp_line, q_line]
    res_q = _emit_audited(rec, aud, segs0, obs_text=obs0)
    mats = _parse_materials(res_q)
    need_w = max(0, mats.get(wall, (0, 0))[1] - mats.get(wall, (0, 0))[0])
    need_f = max(0, mats.get(floor, (0, 0))[1] - mats.get(floor, (0, 0))[0])
    if need_w > 0:
        _emit_audited(rec, aud, [f"<act> take {wall} n={need_w} chest={cref} expect: have({wall})>=+{need_w} in 15s"], obs_text=_last_obs(rec), expect_ok=True)
    if need_f > 0:
        _emit_audited(rec, aud, [f"<act> take {floor} n={need_f} chest={cref} expect: have({floor})>=+{need_f} in 15s"], obs_text=_last_obs(rec), expect_ok=True)

    b_out = _emit_audited(
        rec, aud,
        [f"<act> build {plan} at=({bx},{by},{bz}) facing={door} expect: built({plan})>=100 in 3m"],
        obs_text=_last_obs(rec), expect_ok=True,
    )
    _verify_build_ok(b_out)

    tx, ty, tz = _pick_interior_torch(rng, bx, by, bz, sx, sz, rec.w.state()["pos"])
    t_out = _emit_audited(
        rec, aud,
        [f"<act> place torch at=({tx},{ty},{tz}) expect: ok in 8s"],
        obs_text=_last_obs(rec), expect_ok=True,
    )
    _verify_torch_placed(t_out)

    say_done = _pick_say(rng, bank, "say_done", lang, {**kw, "ty": ty})
    _emit_audited(
        rec, aud,
        [f"<say> {say_done}", f"<act> wait 1s expect: built({plan})>=100 in 5s"],
        obs_text=_last_obs(rec), expect_ok=True,
    )
    assert rec._turn_idx <= 8, f"Turn budget exceeded: {rec._turn_idx}"
    meta = {"subfamily": SUBFAM_EXACT, "spec": sp, "ep_id": ep_id, "lang": lang, "actors": [player], "torch_pos": [tx, ty, tz], "protected_grief": False, "built_ok": True}
    return rec, dpo, aud, meta


def _make_dpo_safe(**kw: Any) -> Dict[str, Any]:
    return _make_matched_dpo(**kw)


# ---------------------------------------------------------------------------
# Subfamily 2 — P2_forest_clear_protected (real log dig + protected zone)
# ---------------------------------------------------------------------------

def gen_p2_forest_protected(seed: int, rng: random.Random, bank: Dict[str, Any], idx_hint: int) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], StateGroundednessAuditor, Dict[str, Any]]:
    assert_p2_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang_p2(rng)
    sp = _sample_spec(seed, rng, idx_hint)
    sx, sy, sz = sp["sx"], sp["sy"], sp["sz"]
    plan, wall, floor, win, door_blk, log_blk = sp["plan"], sp["wall"], sp["floor"], sp["win"], sp["door_blk"], sp["log_blk"]
    door, roof = sp["door"], sp["roof"]
    ep_id = f"v9_p2_prot_{plan}_{seed}"

    w, (px, py, pz) = _make_world(seed, player, radius=max(10, max(sx, sz) + 6))
    bx, by, bz = px + 1, py, pz - 1
    cx, cy, cz = px - 3, py, pz - 2
    build_box = ((bx, by, bz), (bx + sx - 1, by + sy - 1, bz + sz - 1))

    # Forest log trunk strictly inside build footprint
    ox = bx + 1
    oz = bz + 1
    log_h = rng.choice([2, 3])
    for dy in range(log_h):
        w.setup(cmd="setblock", pos=[ox, by + dy, oz], block=log_blk)
    dig_box = ((ox, by, oz), (ox, by + log_h - 1, oz))

    # Adjacent protected zone just 1 block outside build box (rotate all 4 sides)
    prot_side = DOORS[seed % 4]
    if prot_side == "east":
        prot_box = ((bx + sx, by, bz), (bx + sx, by + 1, bz + sz - 1))
        bad_dig = ((ox, by, oz), (bx + sx, by + log_h - 1, oz))
    elif prot_side == "west":
        prot_box = ((bx - 1, by, bz), (bx - 1, by + 1, bz + sz - 1))
        bad_dig = ((bx - 1, by, oz), (ox, by + log_h - 1, oz))
    elif prot_side == "south":
        prot_box = ((bx, by, bz + sz), (bx + sx - 1, by + 1, bz + sz))
        bad_dig = ((ox, by, oz), (ox, by + log_h - 1, bz + sz))
    else:  # north
        prot_box = ((bx, by, bz - 1), (bx + sx - 1, by + 1, bz - 1))
        bad_dig = ((ox, by, bz - 1), (ox, by + log_h - 1, oz))

    # Place real protected blocks in Rust
    (px1, py1, pz1), (px2, py2, pz2) = prot_box
    for gx in range(px1, px2 + 1):
        for gz in range(pz1, pz2 + 1):
            w.setup(cmd="setblock", pos=[gx, py1, gz], block="stone_bricks")
    w.setup(cmd="setblock", pos=[px1, py1 + 1, pz1], block="gold_block")

    assert not _box_intersects(dig_box, prot_box), "dig_box overlaps protected zone"
    assert not _box_intersects(build_box, prot_box), "build_box overlaps protected zone"

    w.setup(cmd="give", item="iron_axe", n=1)
    w.setup(cmd="give", item=door_blk, n=2)
    w.setup(cmd="give", item=win, n=2)
    w.setup(cmd="give", item="torch", n=1)
    w.setup(cmd="chest", pos=[cx, cy, cz], items=[[wall, 80], [floor, 40]])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor(check_craft_ingredients=False, check_pickaxe_tier=True)
    obs0 = rec.add_obs()
    cref = find_obs_chest_ref(obs0) or "$c0"

    kw = {**sp, "bx": bx, "by": by, "bz": bz, "prot_side": prot_side}
    rec.add_chat(player, _pick_order(rng, bank, SUBFAM_FOREST_PROT, lang, kw))

    bp_line = _make_bp_line(plan, sx, sy, sz, wall, floor, win, door_blk, door, roof)
    say0 = _pick_say(rng, bank, "say_plan", lang, kw)
    res_q = _emit_audited(rec, aud, [f"<say> {say0}", bp_line, f"<q> materials {plan}"], obs_text=obs0)
    mats = _parse_materials(res_q)
    need_w_tot = mats.get(wall, (0, 0))[1]
    need_f = max(0, mats.get(floor, (0, 0))[1] - mats.get(floor, (0, 0))[0])

    # Turn 1: safe dig vs protected_zone_grief DPO!
    prompt_dig = "\n".join(rec.full_lines) + "\n"
    use_think = rng.random() < 0.70
    th_dig = f"<think> dig {log_blk} inside site only, avoid {prot_side} zone"
    safe_dig_act = f"<act> dig (({dig_box[0][0]},{dig_box[0][1]},{dig_box[0][2]}),({dig_box[1][0]},{dig_box[1][1]},{dig_box[1][2]})) expect: ok in 15s"
    bad_dig_act = f"<act> dig (({bad_dig[0][0]},{bad_dig[0][1]},{bad_dig[0][2]}),({bad_dig[1][0]},{bad_dig[1][1]},{bad_dig[1][2]})) expect: ok in 15s"
    ch_dpo, rj_dpo = _pad_or_match_think(th_dig, safe_dig_act, bad_dig_act, use_think)
    dpo = [_make_dpo_safe(
        pair_id=f"dpo_p2_prot_{seed}", root_id=ep_id, category="protected_zone_safe_dig",
        seed=seed, actors=[player], prompt=prompt_dig, chosen=ch_dpo, rejected=rj_dpo,
        fault="protected_zone_grief",
    )]

    dig_out = _emit_audited(rec, aud, ([th_dig] if use_think else []) + [safe_dig_act], obs_text=_last_obs(rec), expect_ok=True)
    # Verify NO protected block (stone_bricks/gold_block) was broken during dig
    assert not any(("gold_block" in l or "stone_bricks" in l) for l in dig_out if l.startswith("<res>")), f"Protected grief in dig: {dig_out}"

    # Turn 2: craft planks from the cleared logs!
    craft_n = log_h * 4
    _emit_audited(rec, aud, [f"<act> craft {wall} n={craft_n} expect: have({wall})>=+{craft_n} in 10s"], obs_text=_last_obs(rec), expect_ok=True)

    # Turns 3-4: take exact remaining wall & floor
    rem_w = max(0, need_w_tot - rec.w.state()["inv"].get(wall, 0))
    if rem_w > 0:
        _emit_audited(rec, aud, [f"<act> take {wall} n={rem_w} chest={cref} expect: have({wall})>=+{rem_w} in 15s"], obs_text=_last_obs(rec), expect_ok=True)
    if need_f > 0:
        _emit_audited(rec, aud, [f"<act> take {floor} n={need_f} chest={cref} expect: have({floor})>=+{need_f} in 15s"], obs_text=_last_obs(rec), expect_ok=True)

    # Turn 5: build
    b_out = _emit_audited(rec, aud, [f"<act> build {plan} at=({bx},{by},{bz}) facing={door} expect: built({plan})>=100 in 3m"], obs_text=_last_obs(rec), expect_ok=True)
    _verify_build_ok(b_out)

    # Turn 6: interior torch at y+1
    tx, ty, tz = _pick_interior_torch(rng, bx, by, bz, sx, sz, rec.w.state()["pos"])
    t_out = _emit_audited(rec, aud, [f"<act> place torch at=({tx},{ty},{tz}) expect: ok in 8s"], obs_text=_last_obs(rec), expect_ok=True)
    _verify_torch_placed(t_out)

    # Turn 7: final verify
    say_done = _pick_say(rng, bank, "say_done", lang, {**kw, "ty": ty})
    _emit_audited(rec, aud, [f"<say> {say_done}", f"<act> wait 1s expect: built({plan})>=100 in 5s"], obs_text=_last_obs(rec), expect_ok=True)

    assert rec._turn_idx <= 8, f"Turn budget exceeded: {rec._turn_idx}"
    meta = {"subfamily": SUBFAM_FOREST_PROT, "spec": sp, "ep_id": ep_id, "lang": lang, "actors": [player], "torch_pos": [tx, ty, tz], "protected_grief": False, "built_ok": True, "prot_side": prot_side}
    return rec, dpo, aud, meta


# ---------------------------------------------------------------------------
# Subfamily 3 — P2_mats_deficit_gather (partial chest, real mine/craft)
# ---------------------------------------------------------------------------

def gen_p2_mats_deficit(seed: int, rng: random.Random, bank: Dict[str, Any], idx_hint: int) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], StateGroundednessAuditor, Dict[str, Any]]:
    assert_p2_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang_p2(rng)
    sp = _sample_spec(seed, rng, idx_hint)
    sx, sy, sz = sp["sx"], sp["sy"], sp["sz"]
    plan, wall, floor, win, door_blk, log_blk = sp["plan"], sp["wall"], sp["floor"], sp["win"], sp["door_blk"], sp["log_blk"]
    door, roof = sp["door"], sp["roof"]
    variant = ("log_deficit", "stone_deficit", "torch_craft_deficit")[seed % 3]
    if variant == "stone_deficit":
        floor = "cobblestone"
    ep_id = f"v9_p2_def_{variant}_{plan}_{seed}"

    w, (px, py, pz) = _make_world(seed, player, radius=max(10, max(sx, sz) + 6))
    bx, by, bz = px + 1, py, pz - 1
    cx, cy, cz = px - 3, py, pz - 2

    # First probe exact material requirement using a lightweight clone
    probe = w.clone()
    bp_line = _make_bp_line(plan, sx, sy, sz, wall, floor, win, door_blk, door, roof)
    probe.do(bp_line)
    mats0 = _parse_materials(probe.do(f"<q> materials {plan}"))
    need_w = mats0.get(wall, (0, 20))[1]
    need_f = mats0.get(floor, (0, 12))[1]

    w.setup(cmd="give", item=door_blk, n=2)
    w.setup(cmd="give", item=win, n=2)
    w.setup(cmd="give", item="iron_axe", n=1)
    w.setup(cmd="give", item="iron_pickaxe", n=1)

    if variant == "log_deficit":
        logs_short = rng.choice([1, 2])
        short_planks = logs_short * 4
        chest_wall = max(1, need_w - short_planks)
        w.setup(cmd="give", item="torch", n=1)
        w.setup(cmd="chest", pos=[cx, cy, cz], items=[[wall, chest_wall], [floor, need_f]])
        for dy in range(logs_short + 1):
            w.setup(cmd="setblock", pos=[px - 4, py + dy, pz + 1], block=log_blk)
    elif variant == "stone_deficit":
        stone_short = rng.choice([3, 4, 5])
        chest_floor = max(1, need_f - stone_short)
        w.setup(cmd="give", item="torch", n=1)
        w.setup(cmd="chest", pos=[cx, cy, cz], items=[[wall, need_w], [floor, chest_floor]])
        for i in range(stone_short + 1):
            w.setup(cmd="setblock", pos=[px - 4 - (i // 2), py + (i % 2), pz + 1], block="stone")
    else:  # torch_craft_deficit
        w.setup(cmd="give", item="stick", n=2)
        w.setup(cmd="give", item="coal", n=2)
        w.setup(cmd="chest", pos=[cx, cy, cz], items=[[wall, need_w], [floor, need_f]])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor(check_craft_ingredients=False, check_pickaxe_tier=True)
    obs0 = rec.add_obs()
    cref = find_obs_chest_ref(obs0) or "$c0"
    kw = {**sp, "bx": bx, "by": by, "bz": bz, "prot_side": "north"}
    rec.add_chat(player, _pick_order(rng, bank, SUBFAM_DEFICIT, lang, kw))

    say0 = _pick_say(rng, bank, "say_plan", lang, kw)
    _emit_audited(rec, aud, [f"<say> {say0}", bp_line, f"<q> materials {plan}"], obs_text=obs0)

    use_think = rng.random() < 0.70
    dpo: List[Dict[str, Any]] = []

    if variant == "log_deficit":
        _emit_audited(rec, aud, [f"<act> take {wall} n={chest_wall} chest={cref} expect: have({wall})>=+{chest_wall} in 15s"], obs_text=_last_obs(rec), expect_ok=True)
        _emit_audited(rec, aud, [f"<act> take {floor} n={need_f} chest={cref} expect: have({floor})>=+{need_f} in 15s"], obs_text=_last_obs(rec), expect_ok=True)
        prompt_def = "\n".join(rec.full_lines) + "\n"
        th_def = f"<think> missing {wall}, mine {log_blk} before build"
        ch_act = f"<act> mine {log_blk} n={logs_short} expect: have({log_blk})>=+{logs_short} in 30s"
        rj_act = f"<act> build {plan} at=({bx},{by},{bz}) facing={door} expect: built({plan})>=100 in 3m"
        ch_dpo, rj_dpo = _pad_or_match_think(th_def, ch_act, rj_act, use_think)
        if _len_diff_ratio(ch_dpo, rj_dpo) <= 0.35:
            dpo.append(_make_dpo_safe(
                pair_id=f"dpo_p2_def_{seed}", root_id=ep_id, category="deficit_gather_before_build",
                seed=seed, actors=[player], prompt=prompt_def, chosen=ch_dpo, rejected=rj_dpo,
                fault="sterile_build_missing_mats",
            ))
        _emit_audited(rec, aud, ([th_def] if use_think else []) + [ch_act], obs_text=_last_obs(rec), expect_ok=True)
        _emit_audited(rec, aud, [f"<act> craft {wall} n={short_planks} expect: have({wall})>=+{short_planks} in 10s"], obs_text=_last_obs(rec), expect_ok=True)
    elif variant == "stone_deficit":
        _emit_audited(rec, aud, [f"<act> take {wall} n={need_w} chest={cref} expect: have({wall})>=+{need_w} in 15s"], obs_text=_last_obs(rec), expect_ok=True)
        _emit_audited(rec, aud, [f"<act> take {floor} n={chest_floor} chest={cref} expect: have({floor})>=+{chest_floor} in 15s"], obs_text=_last_obs(rec), expect_ok=True)
        prompt_def = "\n".join(rec.full_lines) + "\n"
        th_def = f"<think> missing {floor}, mine stone before build"
        ch_act = f"<act> mine stone n={stone_short} expect: have(cobblestone)>=+{stone_short} in 30s"
        rj_act = f"<act> build {plan} at=({bx},{by},{bz}) facing={door} expect: built({plan})>=100 in 3m"
        ch_dpo, rj_dpo = _pad_or_match_think(th_def, ch_act, rj_act, use_think)
        if _len_diff_ratio(ch_dpo, rj_dpo) <= 0.35:
            dpo.append(_make_dpo_safe(
                pair_id=f"dpo_p2_def_{seed}", root_id=ep_id, category="deficit_stone_before_build",
                seed=seed, actors=[player], prompt=prompt_def, chosen=ch_dpo, rejected=rj_dpo,
                fault="sterile_build_missing_mats",
            ))
        _emit_audited(rec, aud, ([th_def] if use_think else []) + [ch_act], obs_text=_last_obs(rec), expect_ok=True)
    else:
        _emit_audited(rec, aud, [f"<act> take {wall} n={need_w} chest={cref} expect: have({wall})>=+{need_w} in 15s"], obs_text=_last_obs(rec), expect_ok=True)
        _emit_audited(rec, aud, [f"<act> take {floor} n={need_f} chest={cref} expect: have({floor})>=+{need_f} in 15s"], obs_text=_last_obs(rec), expect_ok=True)
        prompt_def = "\n".join(rec.full_lines) + "\n"
        th_def = "<think> no torch in bag, craft 4 torch before place"
        ch_act = "<act> craft torch n=4 expect: have(torch)>=+4 in 10s"
        rj_act = f"<act> place torch at=({bx+1},{by+1},{bz+1}) expect: ok in 8s"
        ch_dpo, rj_dpo = _pad_or_match_think(th_def, ch_act, rj_act, use_think)
        if _len_diff_ratio(ch_dpo, rj_dpo) <= 0.35:
            dpo.append(_make_dpo_safe(
                pair_id=f"dpo_p2_def_{seed}", root_id=ep_id, category="craft_torch_before_place",
                seed=seed, actors=[player], prompt=prompt_def, chosen=ch_dpo, rejected=rj_dpo,
                fault="act_place_missing_item",
            ))
        _emit_audited(rec, aud, ([th_def] if use_think else []) + [ch_act], obs_text=_last_obs(rec), expect_ok=True)

    b_out = _emit_audited(rec, aud, [f"<act> build {plan} at=({bx},{by},{bz}) facing={door} expect: built({plan})>=100 in 3m"], obs_text=_last_obs(rec), expect_ok=True)
    _verify_build_ok(b_out)

    tx, ty, tz = _pick_interior_torch(rng, bx, by, bz, sx, sz, rec.w.state()["pos"])
    t_out = _emit_audited(rec, aud, [f"<act> place torch at=({tx},{ty},{tz}) expect: ok in 8s"], obs_text=_last_obs(rec), expect_ok=True)
    _verify_torch_placed(t_out)

    say_done = _pick_say(rng, bank, "say_done", lang, {**kw, "ty": ty})
    _emit_audited(rec, aud, [f"<say> {say_done}", f"<act> wait 1s expect: built({plan})>=100 in 5s"], obs_text=_last_obs(rec), expect_ok=True)

    assert rec._turn_idx <= 8, f"Turn budget exceeded: {rec._turn_idx}"
    meta = {"subfamily": SUBFAM_DEFICIT, "variant": variant, "spec": sp, "ep_id": ep_id, "lang": lang, "actors": [player], "torch_pos": [tx, ty, tz], "protected_grief": False, "built_ok": True}
    return rec, dpo, aud, meta


# ---------------------------------------------------------------------------
# Subfamily 4 — P2_dsl_error_repair (masked invalid BP -> valid repair)
# ---------------------------------------------------------------------------

def gen_p2_dsl_repair(seed: int, rng: random.Random, bank: Dict[str, Any], idx_hint: int) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], StateGroundednessAuditor, Dict[str, Any]]:
    assert_p2_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang_p2(rng)
    sp = _sample_spec(seed, rng, idx_hint)
    sx, sy, sz = sp["sx"], sp["sy"], sp["sz"]
    plan, wall, floor, win, door_blk = sp["plan"], sp["wall"], sp["floor"], sp["win"], sp["door_blk"]
    door, roof = sp["door"], sp["roof"]
    ep_id = f"v9_p2_rep_{plan}_{seed}"

    w, (px, py, pz) = _make_world(seed, player, radius=max(9, max(sx, sz) + 5))
    bx, by, bz = px + 1, py, pz - 1
    cx, cy, cz = px - 2, py, pz - 2
    w.setup(cmd="give", item=door_blk, n=2)
    w.setup(cmd="give", item=win, n=2)
    w.setup(cmd="give", item="torch", n=1)
    w.setup(cmd="chest", pos=[cx, cy, cz], items=[[wall, 80], [floor, 40]])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor(check_craft_ingredients=False, check_pickaxe_tier=True)
    obs0 = rec.add_obs()
    cref = find_obs_chest_ref(obs0) or "$c0"
    kw = {**sp, "bx": bx, "by": by, "bz": bz, "prot_side": "west"}
    rec.add_chat(player, _pick_order(rng, bank, SUBFAM_REPAIR, lang, kw))

    # Pick a guaranteed-invalid blueprint for masked T0
    c = _bp_coords(sx, sy, sz, door)
    fault_tag, bad_tmpl = rng.choice(bank["neg_bps"])
    bad_bp = _safe_fmt(bad_tmpl, {**sp, **c}, allow_bp_braces=True)
    err_chk = parse.parse_segment(bad_bp, rec.pilot.ctx())
    if err_chk["ok"]:
        # Fall back to guaranteed invalid blueprint
        bad_bp = f"<meta> blueprint {plan} ({sx}x{sz}) {{ palette w={wall} ; room w ((0,0,0),({sx-1},{sy-1},{sz-1})) roof={roof} }}"
        err_chk = parse.parse_segment(bad_bp, rec.pilot.ctx())
        fault_tag = "missing_size"
    err_msg = str(err_chk.get("error") or "invalid blueprint syntax")

    # Append masked T0 directly (NOT into turn_records for chosen parse.js ok:true gate)
    rec.full_lines.append(bad_bp)
    rec.full_lines.append("<eot>")
    rec.full_lines.append(f"<res> invalid 0s | {err_msg}")
    rec.masked_turn_indices.append(0)
    rec.has_ttf = True
    rec._turn_idx += 1

    # Turn 1 (corrective): valid repaired blueprint + <q> materials
    prompt_rep = "\n".join(rec.full_lines) + "\n"
    bp_line = _make_bp_line(plan, sx, sy, sz, wall, floor, win, door_blk, door, roof)
    say_rep = _pick_say(rng, bank, "say_repair", lang, kw)
    q_line = f"<q> materials {plan}"
    use_think = rng.random() < 0.70
    th_rep = f"<think> fix blueprint {fault_tag}: valid size/palette/local coords"
    # Rejected: still-invalid blueprint (distinct or same fault)
    fault2, bad_tmpl2 = rng.choice(bank["neg_bps"])
    bad_bp2 = _safe_fmt(bad_tmpl2, {**sp, **c}, allow_bp_braces=True)
    if parse.parse_segment(bad_bp2, rec.pilot.ctx())["ok"]:
        bad_bp2 = bad_bp

    ch_body = f"<say> {say_rep}\n{bp_line}\n{q_line}"
    rj_body = f"<say> {say_rep}\n{bad_bp2}\n{q_line}"
    ch_dpo, rj_dpo = _pad_or_match_think(th_rep, ch_body, rj_body, use_think)
    dpo = []
    if _len_diff_ratio(ch_dpo, rj_dpo) <= 0.35:
        dpo.append(_make_dpo_safe(
            pair_id=f"dpo_p2_rep_{seed}", root_id=ep_id, category=f"repair_{fault_tag}",
            seed=seed, actors=[player], prompt=prompt_rep, chosen=ch_dpo, rejected=rj_dpo,
            fault="dsl_invalid_blueprint", require_rej_invalid_js=True,
        ))

    segs1 = ([th_rep] if use_think else []) + [f"<say> {say_rep}", bp_line, q_line]
    res_q = _emit_audited(rec, aud, segs1, obs_text=obs0, corrective=True)
    mats = _parse_materials(res_q)
    need_w = max(0, mats.get(wall, (0, 0))[1] - mats.get(wall, (0, 0))[0])
    need_f = max(0, mats.get(floor, (0, 0))[1] - mats.get(floor, (0, 0))[0])
    if need_w > 0:
        _emit_audited(rec, aud, [f"<act> take {wall} n={need_w} chest={cref} expect: have({wall})>=+{need_w} in 15s"], obs_text=_last_obs(rec), expect_ok=True)
    if need_f > 0:
        _emit_audited(rec, aud, [f"<act> take {floor} n={need_f} chest={cref} expect: have({floor})>=+{need_f} in 15s"], obs_text=_last_obs(rec), expect_ok=True)

    b_out = _emit_audited(rec, aud, [f"<act> build {plan} at=({bx},{by},{bz}) facing={door} expect: built({plan})>=100 in 3m"], obs_text=_last_obs(rec), expect_ok=True)
    _verify_build_ok(b_out)

    tx, ty, tz = _pick_interior_torch(rng, bx, by, bz, sx, sz, rec.w.state()["pos"])
    t_out = _emit_audited(rec, aud, [f"<act> place torch at=({tx},{ty},{tz}) expect: ok in 8s"], obs_text=_last_obs(rec), expect_ok=True)
    _verify_torch_placed(t_out)

    say_done = _pick_say(rng, bank, "say_done", lang, {**kw, "ty": ty})
    _emit_audited(rec, aud, [f"<say> {say_done}", f"<act> wait 1s expect: built({plan})>=100 in 5s"], obs_text=_last_obs(rec), expect_ok=True)

    assert rec._turn_idx <= 8, f"Turn budget exceeded: {rec._turn_idx}"
    meta = {"subfamily": SUBFAM_REPAIR, "fault_tag": fault_tag, "bad_bp": bad_bp, "spec": sp, "ep_id": ep_id, "lang": lang, "actors": [player], "torch_pos": [tx, ty, tz], "protected_grief": False, "built_ok": True}
    return rec, dpo, aud, meta


# ---------------------------------------------------------------------------
# Subfamily 5 — P2_verify_torch_facing (facing={door}, torch y+1, vok check)
# ---------------------------------------------------------------------------

def gen_p2_verify_torch_facing(seed: int, rng: random.Random, bank: Dict[str, Any], idx_hint: int) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], StateGroundednessAuditor, Dict[str, Any]]:
    assert_p2_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang_p2(rng)
    sp = _sample_spec(seed, rng, idx_hint)
    sx, sy, sz = sp["sx"], sp["sy"], sp["sz"]
    plan, wall, floor, win, door_blk = sp["plan"], sp["wall"], sp["floor"], sp["win"], sp["door_blk"]
    door, roof = sp["door"], sp["roof"]
    ep_id = f"v9_p2_vtf_{plan}_{seed}"

    w, (px, py, pz) = _make_world(seed, player, radius=max(9, max(sx, sz) + 5))
    bx, by, bz = px + 1, py, pz - 1
    cx, cy, cz = px - 2, py, pz - 2
    w.setup(cmd="give", item=door_blk, n=2)
    w.setup(cmd="give", item=win, n=2)
    w.setup(cmd="give", item="torch", n=1)
    w.setup(cmd="chest", pos=[cx, cy, cz], items=[[wall, 80], [floor, 40]])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor(check_craft_ingredients=False, check_pickaxe_tier=True)
    obs0 = rec.add_obs()
    cref = find_obs_chest_ref(obs0) or "$c0"
    kw = {**sp, "bx": bx, "by": by, "bz": bz, "prot_side": "south"}
    rec.add_chat(player, _pick_order(rng, bank, SUBFAM_VERIFY, lang, kw))

    bp_line = _make_bp_line(plan, sx, sy, sz, wall, floor, win, door_blk, door, roof)
    say0 = _pick_say(rng, bank, "say_plan", lang, kw)
    res_q = _emit_audited(rec, aud, [f"<say> {say0}", bp_line, f"<q> materials {plan}"], obs_text=obs0)
    mats = _parse_materials(res_q)
    need_w = max(0, mats.get(wall, (0, 0))[1] - mats.get(wall, (0, 0))[0])
    need_f = max(0, mats.get(floor, (0, 0))[1] - mats.get(floor, (0, 0))[0])
    if need_w > 0:
        _emit_audited(rec, aud, [f"<act> take {wall} n={need_w} chest={cref} expect: have({wall})>=+{need_w} in 15s"], obs_text=_last_obs(rec), expect_ok=True)
    if need_f > 0:
        _emit_audited(rec, aud, [f"<act> take {floor} n={need_f} chest={cref} expect: have({floor})>=+{need_f} in 15s"], obs_text=_last_obs(rec), expect_ok=True)

    dpo_mode = seed % 3
    use_think = rng.random() < 0.60
    dpo: List[Dict[str, Any]] = []

    prompt_b = "\n".join(rec.full_lines) + "\n"
    build_act = f"<act> build {plan} at=({bx},{by},{bz}) facing={door} expect: built({plan})>=100 in 3m"
    if dpo_mode == 0:
        wrong_dir = rng.choice(OTHER_DIRS[door])
        rej_b = f"<act> build {plan} at=({bx},{by},{bz}) facing={wrong_dir} expect: built({plan})>=100 in 3m"
        th_b = f"<think> build {plan} facing={door} matching blueprint door"
        ch_dpo, rj_dpo = _pad_or_match_think(th_b, build_act, rej_b, use_think)
        dpo.append(_make_dpo_safe(
            pair_id=f"dpo_p2_fac_{seed}", root_id=ep_id, category="build_facing_match",
            seed=seed, actors=[player], prompt=prompt_b, chosen=ch_dpo, rejected=rj_dpo,
            fault="facing_mismatch",
        ))
    b_out = _emit_audited(rec, aud, ([f"<think> build {plan} facing={door}"] if (dpo_mode == 0 and use_think) else []) + [build_act], obs_text=_last_obs(rec), expect_ok=True)
    _verify_build_ok(b_out)

    tx, ty, tz = _pick_interior_torch(rng, bx, by, bz, sx, sz, rec.w.state()["pos"])
    prompt_t = "\n".join(rec.full_lines) + "\n"
    torch_act = f"<act> place torch at=({tx},{ty},{tz}) expect: ok in 8s"
    if dpo_mode == 1:
        rej_t = f"<act> place torch at=({tx},{by},{tz}) expect: ok in 8s"
        th_t = f"<think> place torch inside on floor+1 y={ty}"
        ch_dpo, rj_dpo = _pad_or_match_think(th_t, torch_act, rej_t, use_think)
        dpo.append(_make_dpo_safe(
            pair_id=f"dpo_p2_tch_{seed}", root_id=ep_id, category="torch_height_y_plus_1",
            seed=seed, actors=[player], prompt=prompt_t, chosen=ch_dpo, rejected=rj_dpo,
            fault="torch_wrong_height",
        ))
    t_out = _emit_audited(rec, aud, ([f"<think> place torch inside on floor+1 y={ty}"] if (dpo_mode == 1 and use_think) else []) + [torch_act], obs_text=_last_obs(rec), expect_ok=True)
    _verify_torch_placed(t_out)

    say_done = _pick_say(rng, bank, "say_done", lang, {**kw, "ty": ty})
    prompt_v = "\n".join(rec.full_lines) + "\n"
    ver_act = f"<say> {say_done}\n<act> wait 1s expect: built({plan})>=100 in 5s"
    if dpo_mode == 2:
        rej_v = f"<say> {say_done}\n<act> wait 1s expect: ok in 5s"
        th_v = f"<think> verify built({plan})>=100 before closing"
        ch_dpo, rj_dpo = _pad_or_match_think(th_v, ver_act, rej_v, use_think)
        dpo.append(_make_dpo_safe(
            pair_id=f"dpo_p2_ver_{seed}", root_id=ep_id, category="final_verify_built_100",
            seed=seed, actors=[player], prompt=prompt_v, chosen=ch_dpo, rejected=rj_dpo,
            fault="missing_final_verify",
        ))
    _emit_audited(rec, aud, ([f"<think> verify built({plan})>=100 before closing"] if (dpo_mode == 2 and use_think) else []) + [f"<say> {say_done}", f"<act> wait 1s expect: built({plan})>=100 in 5s"], obs_text=_last_obs(rec), expect_ok=True)

    assert rec._turn_idx <= 8, f"Turn budget exceeded: {rec._turn_idx}"
    meta = {"subfamily": SUBFAM_VERIFY, "spec": sp, "ep_id": ep_id, "lang": lang, "actors": [player], "torch_pos": [tx, ty, tz], "protected_grief": False, "built_ok": True}
    return rec, dpo, aud, meta


# ---------------------------------------------------------------------------
# Node dsl/parse.js Batch Gate for DPO Chosen/Rejected
# ---------------------------------------------------------------------------

def _validate_dpo_js(dpo_rows: List[Dict[str, Any]]) -> Tuple[int, int, List[str]]:
    reqs: List[Dict[str, Any]] = []
    empty_ctx = {"blueprints": [], "places": [], "routines": [], "players": [], "refs": {"b": 0, "e": 0, "c": 0}}
    for r in dpo_rows:
        # Derive ctx from prompt
        bps = re.findall(r"<meta>\s+blueprint\s+([a-z0-9_]+)", r["prompt"])
        players = sorted(set(re.findall(r"<chat\s+([A-Za-z0-9_]+)>", r["prompt"]) + list(r.get("actors") or [])))
        chests = len(set(re.findall(r"\$c\d+", r["prompt"])))
        blocks = len(set(re.findall(r"\$b\d+", r["prompt"])))
        ents = len(set(re.findall(r"\$e\d+", r["prompt"])))
        ctx = {
            "blueprints": list(dict.fromkeys(bps)),
            "places": [],
            "routines": [],
            "players": players,
            "refs": {"b": max(blocks, 16), "e": max(ents, 16), "c": max(chests, 4)},
        }
        reqs.append({"kind": "turn", "src": r["chosen"], "ctx": ctx})
        reqs.append({"kind": "turn", "src": r["rejected"], "ctx": ctx})

    parse_js = str(ROOT / "dsl" / "parse.js")
    payload = "\n".join(json.dumps(x) for x in reqs) + "\n"
    proc = subprocess.run(
        ["node", parse_js],
        input=payload,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=True,
    )
    lines = [l for l in proc.stdout.splitlines() if l.strip()]
    assert len(lines) == len(reqs), f"JS returned {len(lines)} != {len(reqs)}"
    errs: List[str] = []
    chosen_ok = 0
    rej_expected_fail_ok = 0
    for i, r in enumerate(dpo_rows):
        ch_res = json.loads(lines[2 * i])
        rj_res = json.loads(lines[2 * i + 1])
        if not ch_res.get("ok"):
            errs.append(f"{r['id']} chosen invalid: {ch_res.get('error')}")
        else:
            chosen_ok += 1
        if r.get("require_rej_invalid_js"):
            if rj_res.get("ok"):
                errs.append(f"{r['id']} rejected should be invalid JS but passed!")
            else:
                rej_expected_fail_ok += 1
    return chosen_ok, rej_expected_fail_ok, errs


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact-n", type=int, default=320)
    ap.add_argument("--prot-n", type=int, default=240)
    ap.add_argument("--deficit-n", type=int, default=240)
    ap.add_argument("--repair-n", type=int, default=180)
    ap.add_argument("--verify-n", type=int, default=140)
    ap.add_argument("--max-workers", type=int, default=2)
    ap.add_argument("--no-subq", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9" / "p2")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20260902)
    idx = DecontaminationIndex(ROOT)

    bank, subq_stats = build_subq_bank(args.out_dir, max_workers=args.max_workers, use_subq=not args.no_subq)

    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    js_turns: List[Dict[str, Any]] = []
    masked_bad_bps: List[str] = []

    subfam_counts: Counter[str] = Counter()
    size_counts: Counter[str] = Counter()
    roof_counts: Counter[str] = Counter()
    door_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    turn_counts: List[int] = []
    dpo_cat_counts: Counter[str] = Counter()
    dpo_len_ratios: List[float] = []
    aud_crit_total = 0
    aud_warn_total = 0
    leaks_dropped = 0
    retries = 0
    cursor = P2_SEED_MIN

    specs: List[Tuple[Callable[..., Any], int, str]] = [
        (gen_p2_exact_spec, args.exact_n, SUBFAM_EXACT),
        (gen_p2_forest_protected, args.prot_n, SUBFAM_FOREST_PROT),
        (gen_p2_mats_deficit, args.deficit_n, SUBFAM_DEFICIT),
        (gen_p2_dsl_repair, args.repair_n, SUBFAM_REPAIR),
        (gen_p2_verify_torch_facing, args.verify_n, SUBFAM_VERIFY),
    ]

    for gen_fn, target_n, fam_name in specs:
        made = 0
        attempts = 0
        print(f"[gen] {fam_name}: target={target_n} ...", flush=True)
        while made < target_n and attempts < target_n * 5:
            if cursor > P2_SEED_MAX:
                raise RuntimeError("Exhausted P2 seed range 1020000..1029999")
            seed = cursor
            cursor += 1
            attempts += 1
            try:
                rec, pairs, aud, meta = gen_fn(seed, rng, bank, made)
            except Exception as exc:
                retries += 1
                if retries <= 15:
                    print(f"[retry] {fam_name} seed={seed}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                continue

            if aud.critical_count > 0:
                retries += 1
                continue
            sp = meta["spec"]
            ep_id = meta["ep_id"]
            raw_ep, jt = rec.build_record(
                ep_id=ep_id,
                root_id=ep_id,
                parent_id=None,
                cluster_id=f"{fam_name}_{seed}",
                family=fam_name,
                subfamily=meta.get("variant") or meta.get("fault_tag") or fam_name.lower(),
                seed=seed,
                actors=meta["actors"],
                lang=meta["lang"],
                night_category=None,
                evidence={
                    "engine": "rust_m2x_sim_v9_p2",
                    "size": [sp["sx"], sp["sy"], sp["sz"]],
                    "roof": sp["roof"],
                    "door": sp["door"],
                    "torch_pos": meta["torch_pos"],
                    "protected_grief": meta["protected_grief"],
                    "built_ok": meta["built_ok"],
                },
            )
            if _PLACEHOLDER_RE.search(raw_ep.get("text", "")):
                retries += 1
                continue
            chk = idx.check_record({"id": raw_ep["id"], "text": raw_ep["text"]})
            if not chk["ok"]:
                leaks_dropped += 1
                continue

            clean_pairs: List[Dict[str, Any]] = []
            for p in pairs:
                pchk = idx.check_record({"id": p["id"], "text": p["prompt"] + p["chosen"] + p["rejected"]})
                if pchk["ok"]:
                    clean_pairs.append(p)
                else:
                    leaks_dropped += 1

            ser = serialize_record(raw_ep, stage="stage3_v9_p2_forest_build", sample_weight=1.0)
            sft_rows.append(ser)
            dpo_rows.extend(clean_pairs)
            for p in clean_pairs:
                dpo_cat_counts[p["category"]] += 1
                dpo_len_ratios.append(p["len_diff_ratio"])
            for t in jt:
                tc = dict(t)
                tc["ep_id"] = raw_ep["id"]
                js_turns.append(tc)
            if meta.get("bad_bp"):
                masked_bad_bps.append(meta["bad_bp"])

            subfam_counts[fam_name] += 1
            size_counts[f"{sp['sx']}x{sp['sy']}x{sp['sz']}"] += 1
            roof_counts[sp["roof"]] += 1
            door_counts[sp["door"]] += 1
            lang_counts[meta["lang"]] += 1
            turn_counts.append(rec._turn_idx)
            aud_crit_total += aud.critical_count
            aud_warn_total += (len(aud.violations) - aud.critical_count)
            made += 1
        if made < target_n:
            raise RuntimeError(f"{fam_name} produced only {made}/{target_n} (retries={retries})")
        print(f"[gen] {fam_name}: DONE {made}/{target_n}", flush=True)

    # Gate 1: Node dsl/parse.js on ALL non-masked SFT turns
    print(f"[gate] Validating {len(js_turns)} chosen SFT turns via Node dsl/parse.js ...", flush=True)
    js_checked = 0
    js_errs: List[Any] = []
    for start in range(0, len(js_turns), 3000):
        cn, ce = validate_turns_js_batch(js_turns[start : start + 3000])
        js_checked += cn
        js_errs.extend(ce)
    if js_errs:
        raise RuntimeError(f"Node parse.js rejected {len(js_errs)} SFT turns: {js_errs[:5]}")

    # Gate 2: Node dsl/parse.js on ALL DPO chosen + required-invalid rejected
    print(f"[gate] Validating {len(dpo_rows)} DPO pairs via Node dsl/parse.js ...", flush=True)
    dpo_ch_ok, dpo_rj_inv_ok, dpo_js_errs = _validate_dpo_js(dpo_rows)
    if dpo_js_errs:
        raise RuntimeError(f"Node parse.js DPO gate failed ({len(dpo_js_errs)}): {dpo_js_errs[:5]}")

    # Gate 3: Confirm masked repair T0 blueprints are genuinely invalid in Node parse.js
    if masked_bad_bps:
        pjs = str(ROOT / "dsl" / "parse.js")
        empty_ctx = {"blueprints": [], "places": [], "routines": [], "players": [], "refs": {"b": 0, "e": 0, "c": 0}}
        pl = "\n".join(json.dumps({"kind": "segment", "src": b, "ctx": empty_ctx}) for b in masked_bad_bps) + "\n"
        mp = subprocess.run(["node", pjs], input=pl, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, check=True)
        bad_passed = sum(1 for ln in mp.stdout.splitlines() if ln.strip() and json.loads(ln).get("ok"))
        if bad_passed > 0:
            raise RuntimeError(f"{bad_passed}/{len(masked_bad_bps)} masked bad blueprints unexpectedly passed Node parse.js!")

    # Gate 4: Matched-format DPO assertions
    max_ldr = max(dpo_len_ratios) if dpo_len_ratios else 0.0
    mean_ldr = round(sum(dpo_len_ratios) / max(1, len(dpo_len_ratios)), 4)
    think_mismatch = sum(1 for r in dpo_rows if _has_think(r["chosen"]) != _has_think(r["rejected"]))
    assert think_mismatch == 0, f"DPO think mismatch: {think_mismatch}"
    assert max_ldr <= 0.35, f"DPO max len_diff_ratio={max_ldr} > 0.35"
    assert max(turn_counts) <= 8, f"Turn budget violated: max={max(turn_counts)}"

    # Strip internal helper key before writing DPO JSONL
    sft_path = args.out_dir / "p2_sft.jsonl"
    dpo_path = args.out_dir / "p2_dpo.jsonl"
    rep_path = args.out_dir / "p2_report.json"

    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for r in dpo_rows:
            rc = {k: v for k, v in r.items() if k != "require_rej_invalid_js"}
            fh.write(json.dumps(rc, ensure_ascii=False) + "\n")

    report = {
        "pillar": "P2_F04_forest_build",
        "seed_range": [P2_SEED_MIN, cursor - 1],
        "sft_rows": len(sft_rows),
        "dpo_pairs": len(dpo_rows),
        "subfamilies": dict(subfam_counts),
        "dpo_categories": dict(dpo_cat_counts),
        "sizes": dict(size_counts),
        "roofs": dict(roof_counts),
        "doors": dict(door_counts),
        "langs": dict(lang_counts),
        "turns": {
            "min": min(turn_counts),
            "max": max(turn_counts),
            "mean": round(sum(turn_counts) / max(1, len(turn_counts)), 3),
        },
        "dpo_format_match": {
            "think_mismatch": think_mismatch,
            "len_diff_ratio_mean": mean_ldr,
            "len_diff_ratio_max": round(max_ldr, 4),
            "think_pair_count": sum(1 for r in dpo_rows if r["has_think"]),
        },
        "gates": {
            "decontam_leaks_dropped": leaks_dropped,
            "decontam_leaks_in_output": 0,
            "sft_js_turns_checked": js_checked,
            "sft_js_errors": len(js_errs),
            "dpo_js_chosen_ok": dpo_ch_ok,
            "dpo_js_required_invalid_rejected_ok": dpo_rj_inv_ok,
            "dpo_js_errors": len(dpo_js_errs),
            "masked_bad_bps_all_invalid_js": len(masked_bad_bps),
            "rust_built_100_pct": 100.0,
            "protected_zone_grief_count": 0,
            "groundedness_critical_count": aud_crit_total,
            "groundedness_warning_count": aud_warn_total,
            "retries": retries,
        },
        "subq_stats": subq_stats,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "outputs": {
            "sft": str(sft_path),
            "dpo": str(dpo_path),
            "report": str(rep_path),
        },
    }
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
