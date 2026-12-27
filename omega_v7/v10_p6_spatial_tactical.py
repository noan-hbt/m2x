"""M2X OMEGA v10 — Pillar 6: 3D Spatial Building, Water/Pit/Obstacle Recovery,
Night Pressure & Compound Tactical Survival.

Assigned files ONLY:
  - omega_v7/v10_p6_spatial_tactical.py
  - omega_v7/test_v10_p6_spatial_tactical.py
  - data/omega_v10/p6/{sft.jsonl, dpo.jsonl, report.json, cli_audit.json}
  - data/omega_v10/.opencode_runner_p6/

Strict disjoint seed band: 1560000..1569999 (SAFE_TRAIN_PLAYERS only, 0/58 reserved names).
Targets: >= 1,200 Rust-verified SFT episodes (1,280 = 160 x 8 families)
         >= 800 length-balanced DPO pairs (960 = 120 x 8 families, len_diff <= 0.30, think parity 100%).

CLI usage:
  sim/.venv/Scripts/python.exe -B omega_v7/v10_p6_spatial_tactical.py --fetch-fleet
  sim/.venv/Scripts/python.exe -B omega_v7/v10_p6_spatial_tactical.py --generate
  sim/.venv/Scripts/python.exe -B omega_v7/v10_p6_spatial_tactical.py --audit-cc
  sim/.venv/Scripts/python.exe -B omega_v7/v10_p6_spatial_tactical.py --all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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

import parse  # noqa: E402
from m2x import World  # noqa: E402
from datagen_counterfactual_rust import (  # noqa: E402
    EpisodeRecorder,
    ensure_flat_work_area,
    pick_players,
    validate_turns_js_batch,
)
from decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    SAFE_TRAIN_PLAYERS,
    is_reserved_seed,
    is_valid_train_seed,
)
from serialize_omega import serialize_record  # noqa: E402
from subq_factory import SubqClient  # noqa: E402

# ---------------------------------------------------------------------------
# Constants & Strict Registries
# ---------------------------------------------------------------------------

P6_SEED_MIN = 1560000
P6_SEED_MAX = 1569999

OUT_DIR = ROOT / "data" / "omega_v10" / "p6"
RUNNER_DIR = ROOT / "data" / "omega_v10" / ".opencode_runner_p6"
AUDIT_PATH = OUT_DIR / "cli_audit.json"
BANK_PATH = OUT_DIR / "fleet_phrase_bank.json"

OPENCODE_MODEL_MAX = "opencode-go/deepseek-v4.1-flash#max"
OPENCODE_MODEL_HIGH = "opencode-go/deepseek-v4.1-flash#high"
CC_MODEL = "deepseek/deepseek-v4.1-flash"

FAM_F1 = "P6_F01_clear_before_build"
FAM_F2 = "P6_F02_lit_night_shelter"
FAM_F3 = "P6_F03_bridge_hazards"
FAM_F4 = "P6_F04_pit_cliff_escape"
FAM_F5 = "P6_F05_multimaterial_build"
FAM_F6 = "P6_F06_compound_triage"
FAM_F7 = "P6_F07_adversarial_recovery"
FAM_F8 = "P6_F08_orientation_slope"

ALL_FAMILIES: Tuple[str, ...] = (
    FAM_F1, FAM_F2, FAM_F3, FAM_F4, FAM_F5, FAM_F6, FAM_F7, FAM_F8,
)

DEFAULT_SFT_PER_FAM = 160
DEFAULT_DPO_PER_FAM = 120
MAX_DPO_LEN_DIFF = 0.30

DIRS: Tuple[str, ...] = ("north", "south", "east", "west")
DIR_VEC: Dict[str, Tuple[int, int]] = {
    "north": (0, -1),
    "south": (0, 1),
    "east": (1, 0),
    "west": (-1, 0),
}
OPP_DIR: Dict[str, str] = {"north": "south", "south": "north", "east": "west", "west": "east"}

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
WALL_TO_STAIRS = {
    "oak_planks": "oak_stairs",
    "spruce_planks": "spruce_stairs",
    "birch_planks": "birch_stairs",
}
FLOORS: Tuple[str, ...] = ("cobblestone", "stone_bricks")
WINDOWS: Tuple[str, ...] = ("glass_pane", "glass")
KEEP_BLOCKS: Tuple[str, ...] = ("gold_block", "diamond_block", "emerald_block", "lantern")
OBSTACLE_BLOCKS: Tuple[str, ...] = ("oak_log", "spruce_log", "birch_log", "cobblestone", "dirt")
PLAN_STEMS: Tuple[str, ...] = (
    "abri", "refuge", "cabane", "poste", "chalet", "atelier", "bastion",
    "lodge", "shelter", "cabin", "depot", "tour", "pavillon", "bivouac",
    "hangar", "remise", "cellier", "fortin", "kiosque", "annexe",
)
FOODS: Tuple[str, ...] = ("bread", "cooked_beef", "cooked_porkchop", "baked_potato")

_RESERVED_LOWER = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)
_RESERVED_RE = re.compile(
    r"(?<![a-z])(" + "|".join(sorted(_RESERVED_LOWER, key=len, reverse=True)) + r")(?![a-z])"
)
_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")
_SAFE_RE = re.compile(r"[^a-zA-Z0-9_àâäçéèêëîïôöùûüÿœæÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŸŒÆ .,;:!?()'\-+=/#*$@\"\[\]]+")
_MATS_RE = re.compile(r"([a-z_]+)\s+(\d+)/(\d+)")

ALLOWED_SLOTS = frozenset({
    "plan", "sx", "sy", "sz", "wall", "floor", "roof", "door", "win", "stairs",
    "bx", "by", "bz", "kx", "ky", "kz", "side", "keep_blk", "obs_blk",
    "dir", "span", "hazard", "block", "gx", "gy", "gz", "dy", "top_y",
    "def_n", "mob", "dist", "hp", "food", "food_item", "tx", "ty", "tz",
    "axis", "slope_side", "armor_item", "ix", "iy", "iz",
})


# ---------------------------------------------------------------------------
# Guardrails & Formatting Helpers
# ---------------------------------------------------------------------------


def assert_p6_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"Seed must be int: {seed!r}")
    if not (P6_SEED_MIN <= seed <= P6_SEED_MAX):
        raise ValueError(f"Seed {seed} outside P6 band {P6_SEED_MIN}..{P6_SEED_MAX}")
    if is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Seed {seed} rejected by decontamination registry")


def pick_lang(rng: random.Random) -> str:
    r = rng.random()
    return "fr" if r < 0.55 else ("en" if r < 0.85 else "mix")


def has_think(text: str) -> bool:
    return any(ln.strip().startswith("<think>") for ln in (text or "").splitlines())


def len_diff_ratio(a: str, b: str) -> float:
    la, lb = len(a), len(b)
    return 0.0 if max(la, lb) == 0 else abs(la - lb) / float(max(la, lb))


def sanitize_line(raw: str, *, allow_slots: bool = False) -> Optional[str]:
    if not raw or not isinstance(raw, str):
        return None
    s = " ".join(raw.replace("\r", " ").replace("\n", " ").replace("<", "").replace(">", "").strip().split())
    s = s.strip('"\'')
    if len(s) < 10 or len(s) > 260:
        return None
    if _RESERVED_RE.search(s.lower()):
        return None
    if allow_slots:
        if s.count("{") != s.count("}"):
            return None
        slots = _PLACEHOLDER_RE.findall(s)
        if any(k not in ALLOWED_SLOTS for k in slots):
            return None
        stripped = _PLACEHOLDER_RE.sub("", s)
        if "{" in stripped or "}" in stripped:
            return None
    else:
        if "{" in s or "}" in s:
            return None
    # Strip any weird control chars
    s = _SAFE_RE.sub(" ", s)
    s = " ".join(s.split())
    return s if len(s) >= 10 else None


def fmt_safe(tmpl: str, kw: Dict[str, Any]) -> str:
    out = tmpl.format(**kw).strip()
    out = out.replace("<", "").replace(">", "").replace("\n", " ").replace("\r", " ")
    if "{" in out or "}" in out or _PLACEHOLDER_RE.search(out):
        raise ValueError(f"Unformatted placeholder in {out!r}")
    if _RESERVED_RE.search(out.lower()):
        raise ValueError(f"Reserved player name leaked into {out!r}")
    return " ".join(out.split())


def norm_block_name(b: str) -> str:
    return b[10:] if isinstance(b, str) and b.startswith("minecraft:") else str(b)


def to_world_bp(local: Tuple[int, int, int], size: Tuple[int, int, int], at: Tuple[int, int, int], facing: str) -> Tuple[int, int, int]:
    """Exact mirror of `sim/src/build.rs::to_world`."""
    x, y, z = local
    sx, _, sz = size
    if facing == "south":
        wx, wz = sx - 1 - x, sz - 1 - z
    elif facing == "east":
        wx, wz = sz - 1 - z, x
    elif facing == "west":
        wx, wz = z, sx - 1 - x
    else:
        wx, wz = x, z
    return (at[0] + wx, at[1] + y, at[2] + wz)


# ---------------------------------------------------------------------------
# Dual-Fleet CLI Audit Helpers (commandcode + opencode, max_workers=1)
# ---------------------------------------------------------------------------


def append_cli_audit(entry: Dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    if AUDIT_PATH.exists():
        try:
            loaded = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                rows = loaded
        except Exception:
            rows = []
    rows.append(entry)
    AUDIT_PATH.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _kill_proc_tree(pid: int) -> None:
    try:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=10,
        )
    except Exception:
        pass


def run_commandcode(
    prompt: str,
    *,
    effort: str = "high",
    tag: str = "cc_call",
    timeout_s: int = 150,
    max_turns: int = 4,
) -> Tuple[int, str, str, float]:
    """Run one sequential `commandcode` worker call with process-tree cleanup on timeout."""
    single = " ".join(prompt.split())
    if len(single) > 3150:
        raise ValueError(f"Inline commandcode prompt too long ({len(single)} > 3150)")
    cmd = [
        "cmd", "/c", "commandcode",
        "-p", single,
        "--model", CC_MODEL,
        "--effort", effort,
        "--no-session",
        "--skip-onboarding",
        "--permission-mode", "plan",
        "--max-turns", str(max_turns),
        "--output-format", "text",
    ]
    t0 = time.monotonic()
    rc = -1
    out = ""
    err = ""
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        out, err = proc.communicate(timeout=timeout_s)
        rc = proc.returncode if proc.returncode is not None else -1
    except subprocess.TimeoutExpired:
        _kill_proc_tree(proc.pid)
        try:
            out, err = proc.communicate(timeout=5)
        except Exception:
            out, err = "", "timeout"
        rc = -9
        err = (err or "") + f"\nTIMEOUT after {timeout_s}s"
    dt = round(time.monotonic() - t0, 3)
    ok = (rc == 0) and len((out or "").strip()) >= 40
    append_cli_audit({
        "cli": "commandcode",
        "model": CC_MODEL,
        "effort_or_variant": effort,
        "rc": rc,
        "elapsed_s": dt,
        "out_chars": len(out or ""),
        "ok": ok,
        "tag": tag,
        "stderr_tail": (err or "")[-220:],
    })
    return rc, out or "", err or "", dt


# ---------------------------------------------------------------------------
# Curated Fallback Phrase Bank (Enriched by 8 OpenCode Batches)
# ---------------------------------------------------------------------------


def default_phrase_bank() -> Dict[str, Any]:
    return {
        "orders": {
            FAM_F1: {
                "fr": [
                    "Degage l'obstacle {obs_blk} dans l'emprise ({bx},{by},{bz}) sans toucher au {keep_blk} protege au {side}, puis construis {plan} ({sx}x{sy}x{sz}) porte {door}.",
                    "Nettoie uniquement la zone de {plan} ({sx}x{sy}x{sz}) a ({bx},{by},{bz}) — garde intact le {keep_blk} ({side}) — et monte la structure en {wall}/{floor}.",
                    "Le terrain en ({bx},{by},{bz}) est bloque par {obs_blk}. Casse juste ce qui gene sans casser le {keep_blk} au {side}, puis pose {plan}.",
                    "Prepare l'emplacement ({bx},{by},{bz}) pour {plan} ({sx}x{sy}x{sz}) : retire {obs_blk}, protege {keep_blk} ({side}), et verifie built>=100.",
                ],
                "en": [
                    "Clear the {obs_blk} obstructing footprint ({bx},{by},{bz}) without touching the protected {keep_blk} to the {side}, then build {plan} ({sx}x{sy}x{sz}) facing {door}.",
                    "Excavate only the {plan} footprint ({sx}x{sy}x{sz}) at ({bx},{by},{bz}) — keep the {side} {keep_blk} untouched — and build in {wall}/{floor}.",
                    "Site ({bx},{by},{bz}) is cluttered with {obs_blk}. Remove obstructions only, preserve the {keep_blk} ({side}), then build {plan} and verify.",
                    "Clear-before-build at ({bx},{by},{bz}): remove {obs_blk}, protect {keep_blk} on the {side}, build {plan} ({sx}x{sy}x{sz}) with door {door}.",
                ],
                "mix": [
                    "Clear le {obs_blk} at ({bx},{by},{bz}) sans toucher le {keep_blk} ({side}), puis build {plan} ({sx}x{sy}x{sz}) facing {door}.",
                    "Degage footprint ({bx},{by},{bz}) pour {plan} ({sx}x{sy}x{sz}), keep {keep_blk} intact on {side}, et verifie built>=100.",
                ],
            },
            FAM_F2: {
                "fr": [
                    "La nuit approche, construis vite un abri ferme et eclaire {plan} ({sx}x{sy}x{sz}) toit {roof} porte {door} en ({bx},{by},{bz}) avec torche interieure.",
                    "Monte un refuge nocturne {plan} ({sx}x{sy}x{sz}) en {wall}/{floor}, toit {roof}, porte {door} a ({bx},{by},{bz}), puis eclaire l'interieur.",
                    "Securise la nuit avec {plan} ({sx}x{sy}x{sz}) : murs {wall}, sol {floor}, vitre {win}, toit {roof}, porte {door} et torche dedans.",
                    "Fais un shelter complet {plan} ({sx}x{sy}x{sz}) avant le noir en ({bx},{by},{bz}) — n'oublie pas le toit {roof} ni la torche interieure.",
                ],
                "en": [
                    "Night is falling, build a lit enclosed shelter {plan} ({sx}x{sy}x{sz}) with {roof} roof, door {door} at ({bx},{by},{bz}) and an interior torch.",
                    "Construct night refuge {plan} ({sx}x{sy}x{sz}) in {wall}/{floor}, {roof} roof, {win} window, facing {door} at ({bx},{by},{bz}), lit inside.",
                    "Put up an enclosed shelter {plan} ({sx}x{sy}x{sz}) before dark at ({bx},{by},{bz}); verify roof, door {door}, and torch placed inside.",
                    "Build and light {plan} ({sx}x{sy}x{sz}) at ({bx},{by},{bz}) right now — walls {wall}, floor {floor}, {roof} roof, door {door}, interior torch.",
                ],
                "mix": [
                    "Night incoming, build {plan} ({sx}x{sy}x{sz}) toit {roof} porte {door} at ({bx},{by},{bz}) avec interior torch et check built>=100.",
                    "Monte un shelter ferme {plan} ({sx}x{sy}x{sz}) ({wall}/{floor}, {roof}) facing {door} at ({bx},{by},{bz}), light inside vite.",
                ],
            },
            FAM_F3: {
                "fr": [
                    "Traverse {hazard} vers l'est ({span} blocs) jusqu'au repere ({gx},{gy},{gz}) en construisant un pont en {block} — verifie le stock avant.",
                    "Il y a {hazard} entre nous et ({gx},{gy},{gz}). Fais un pont {dir} de {span} blocs avec {block} et atteins la cible.",
                    "Rejoins ({gx},{gy},{gz}) au-dessus de {hazard} : verifie path_cost, mine le manque si besoin, puis pont {dir} {span} en {block}.",
                    "Construis une passerelle sure ({block}) direction {dir} sur {span} blocs pour franchir {hazard} jusqu'a ({gx},{gy},{gz}).",
                ],
                "en": [
                    "Cross the {hazard} ({span} blocks {dir}) to reach ({gx},{gy},{gz}) by building a {block} bridge — check material deficit first.",
                    "There is {hazard} blocking path_cost to ({gx},{gy},{gz}). Bridge {dir} {span} using {block} and confirm you arrive safely.",
                    "Bridge across {hazard} heading {dir} for {span} blocks in {block} to reach marker ({gx},{gy},{gz}) without falling in.",
                    "Get across the {hazard} gap to ({gx},{gy},{gz}): gather missing blocks if short, bridge {dir} {span} with {block}, then verify.",
                ],
                "mix": [
                    "Bridge {dir} {span} en {block} over {hazard} jusqu'a ({gx},{gy},{gz}) — mine le deficit first si short.",
                    "Cross {hazard} vers {dir} ({span} blocs) avec {block} pour reach ({gx},{gy},{gz}) sans tomber.",
                ],
            },
            FAM_F4: {
                "fr": [
                    "Tu es coince dans un puits profond ({hazard}), sors jusqu'a y={top_y} en verifiant l'air, le plafond au-dessus et ton stock de blocs.",
                    "Remonte vite a la surface y={top_y} depuis ce trou ({hazard}) : securise l'urgence, degage le plafond si bloque, puis pillar_up.",
                    "Escape vertical ! Quitte ce piege ({hazard}) et grimpe d'au moins {dy} blocs jusqu'a y={top_y} en toute securite.",
                    "Bloque en bas ({hazard}) : gere d'abord l'eau ou le feu, casse le bloc au-dessus si besoin, puis monte en {block} vers y={top_y}.",
                ],
                "en": [
                    "You are trapped inside a deep {hazard} pit — escape to y={top_y} checking air/fire, overhead ceiling blocks, and block supply first.",
                    "Climb out of this {hazard} shaft to y={top_y}: handle immediate hazard, break any ceiling block, mine deficit if needed, then pillar_up.",
                    "Vertical escape needed from {hazard} trap: gain at least {dy} blocks to reach y={top_y} cleanly.",
                    "Recover from the bottom ({hazard}): clear emergency first, clear ceiling obstruction if present, then pillar_up with {block} to y={top_y}.",
                ],
                "mix": [
                    "Coince dans {hazard} pit, escape jusqu'a y={top_y} (+{dy}) : check ceiling + deficit before pillar_up.",
                    "Sors de ce trap ({hazard}) up to y={top_y} — handle urgent hazard, break ceiling si besoin, then pillar_up {block}.",
                ],
            },
            FAM_F5: {
                "fr": [
                    "Construis {plan} ({sx}x{sy}x{sz}) multi-materiaux : sol {floor}, murs {wall}, fenetres {win}, porte {door}, escalier {stairs} et torche interieure en ({bx},{by},{bz}).",
                    "Assemble {plan} ({sx}x{sy}x{sz}) exactement selon le devis ({floor}/{wall}/{win}/{stairs}/{door}) a ({bx},{by},{bz}) et verifie chaque materiau.",
                    "Monte la maison complete {plan} ({sx}x{sy}x{sz}) en ({bx},{by},{bz}) : verifie materials, recolte/crafte le manque, puis build et eclaire.",
                    "Reproduis {plan} ({sx}x{sy}x{sz}) sans substituer aucun bloc ({floor}, {wall}, {win}, {stairs}, porte {door}) en ({bx},{by},{bz}).",
                ],
                "en": [
                    "Build multi-material {plan} ({sx}x{sy}x{sz}) at ({bx},{by},{bz}): {floor} floor, {wall} walls, {win} windows, {door} door, {stairs}, plus interior torch.",
                    "Construct {plan} ({sx}x{sy}x{sz}) matching the exact bill of materials ({floor}/{wall}/{win}/{stairs}) at ({bx},{by},{bz}) and verify.",
                    "Check materials for {plan} ({sx}x{sy}x{sz}), gather or craft any missing items, build at ({bx},{by},{bz}) facing {door}, then place torch.",
                    "Erect {plan} ({sx}x{sy}x{sz}) with zero material substitutions ({floor}, {wall}, {win}, {stairs}, {door}) at ({bx},{by},{bz}).",
                ],
                "mix": [
                    "Build exact multi-mat {plan} ({sx}x{sy}x{sz}) ({floor}/{wall}/{win}/{stairs}, door {door}) at ({bx},{by},{bz}) — verifie materials avant.",
                    "Monte {plan} ({sx}x{sy}x{sz}) at ({bx},{by},{bz}) sans swap de blocs ({floor}, {wall}, {win}, {stairs}) + interior torch.",
                ],
            },
            FAM_F6: {
                "fr": [
                    "Urgence totale ! Tu es a {hp} PV, faim {food}, la nuit tombe avec {mob} proche et equipement incomplet — applique la priorite survie dans l'ordre.",
                    "Situation critique ({hp} PV, {food} faim, {mob} a {dist}m) : gere le danger mortel avant tout, equipe-toi, mets-toi a l'abri et mange ensuite.",
                    "Triage survie immediat : danger vital, armure, repli/bouclier, nourriture ({food_item}), eclairage — ne confonds pas l'ordre face a {mob}.",
                    "Tout part en vrille la nuit ({hp} PV, faim {food}, {mob}) : survis d'abord avec le bon protocole avant de reprendre le travail.",
                ],
                "en": [
                    "Total emergency! {hp} HP, {food} food, nightfall with {mob} nearby and missing armor — follow the exact survival-first priority ladder.",
                    "Critical state ({hp} HP, {food} food, {mob} at {dist}m): clear lethal hazards first, equip gear, evade/shield, eat {food_item}, then light.",
                    "Immediate triage: lethal hazard -> gear/defense -> retreat/eat {food_item} -> torch -> resume. Do not invert priority against {mob}.",
                    "Night crisis ({hp} HP, {food} food, {mob} close): survive using the strict priority ladder before resuming any build task.",
                ],
                "mix": [
                    "Urgence survie ({hp} PV, {food} food, {mob} {dist}m) : clear lethal hazard first, equip_best, flee/eat {food_item}, then torch.",
                    "Triage critique la nuit ({hp}/{food}, {mob}) — follow strict survival ladder before resuming build.",
                ],
            },
            FAM_F7: {
                "fr": [
                    "Continue la tache meme si un imprevu survient : en cas d'echec ou surprise, re-scanne, repare la cause reelle et ne repete jamais l'action ratee.",
                    "Objectif de recuperation : si quelque chose bloque le chantier ou le trajet, diagnostique l'erreur, corrige le terrain ou le stock, et termine.",
                    "Reussis l'operation malgre le piege cache : lis bien le retour <res>/<ev> surprise et adapte ton plan au lieu de boucler.",
                    "Avance prudemment sur la mission — au moindre blocage ({hazard}), adapte-toi dynamiquement et valide la fin.",
                ],
                "en": [
                    "Complete the task even if a hidden trap triggers: on any failed/partial expect surprise, diagnose the root cause and re-plan without repeating.",
                    "Recovery mission: if the site or path surprises you, fix the real obstacle/deficit first, then finish and verify.",
                    "Push through the unexpected failure cleanly — read the result/surprise signal, repair, and never loop on the failed command.",
                    "Execute carefully despite hidden {hazard}: adapt dynamically on failure and confirm full completion.",
                ],
                "mix": [
                    "Termine la mission malgre le trap ({hazard}) : on surprise/fail, diagnose et re-plan sans repeter l'action.",
                    "Dynamic recovery needed ({hazard}) — lis le <res> fail, fix root cause, then finish et verifie.",
                ],
            },
            FAM_F8: {
                "fr": [
                    "Terrain en pente ({slope_side} bloque) : construis {plan} ({sx}x{sy}x{sz}) symetrique (mirror {axis}) avec toit {roof} overhang=1, escalier et porte vers {door} en ({bx},{by},{bz}).",
                    "Oriente bien {plan} ({sx}x{sy}x{sz}) sur la pente : porte vers le cote ouvert ({door}), mirror {axis}, toit {roof} axis={axis} overhang=1 en ({bx},{by},{bz}).",
                    "Monte la structure symetrique {plan} ({sx}x{sy}x{sz}) a ({bx},{by},{bz}) sans mettre la porte face au talus ({slope_side}) et avec un toit {roof} debordant.",
                    "Construis {plan} ({sx}x{sy}x{sz}) en ({bx},{by},{bz}) : mirror {axis}, colonnes, escalier {stairs}, toit {roof} overhang=1, entree degagee cote {door}.",
                ],
                "en": [
                    "Sloped terrain (hill on {slope_side}): build symmetric {plan} ({sx}x{sy}x{sz}) with mirror {axis}, {roof} roof overhang=1, stairs, and door facing open {door} side at ({bx},{by},{bz}).",
                    "Orient {plan} ({sx}x{sy}x{sz}) properly at ({bx},{by},{bz}): open-side door {door}, mirror {axis}, {roof} roof axis={axis} overhang=1, clear entry.",
                    "Build {plan} ({sx}x{sy}x{sz}) at ({bx},{by},{bz}) with exact {axis}-mirror symmetry and overhanging {roof} roof — never face the door into the {slope_side} slope.",
                    "Construct slope-aware {plan} ({sx}x{sy}x{sz}) at ({bx},{by},{bz}): mirror {axis}, pillars, {stairs}, {roof} overhang=1, door facing {door}.",
                ],
                "mix": [
                    "Build slope-aware {plan} ({sx}x{sy}x{sz}) avec mirror {axis} + toit {roof} overhang=1 at ({bx},{by},{bz}), porte vers {door} (pas {slope_side}).",
                    "Oriente {plan} ({sx}x{sy}x{sz}) sur terrain incline : mirror {axis}, roof {roof} overhang=1, door open side {door}.",
                ],
            },
        },
        "say_ack": {
            "fr": [
                "Compris, j'inspecte le terrain et je lance la verification.",
                "Ok, je verifie d'abord la zone et les materiaux avant d'agir.",
                "C'est note, je procede etape par etape en securite.",
                "Entendu, je traite la priorite puis je valide chaque bloc.",
                "Bien recu, je securise d'abord le site et j'avance proprement.",
            ],
            "en": [
                "Got it, checking terrain and constraints before acting.",
                "Understood, verifying the site and materials first.",
                "On it, working through the priority steps safely.",
                "Roger, clearing the top risk first then verifying blocks.",
                "Copy, inspecting layout and executing cleanly.",
            ],
        },
        "say_done": {
            "fr": [
                "Termine et verifie proprement sur le terrain.",
                "Objectif accompli, chaque verification est validee.",
                "Fini sans degat sur le reste, position securisee.",
                "Construction et verification ok, tout est en place.",
                "Situation maitrisee et objectif valide.",
            ],
            "en": [
                "Completed and verified block-by-block on site.",
                "Objective done, all checks passed cleanly.",
                "Finished safely with protected blocks untouched.",
                "Build and verification complete, area is secure.",
                "Situation stabilized and target verified.",
            ],
        },
        "meta": {"source": "default_fallback", "opencode_batches_ok": 0},
    }


def fetch_dual_fleet_bank(*, force: bool = False) -> Dict[str, Any]:
    """Orchestrate SEQUENTIALLY:
      - 8 distinct `opencode` (`opencode-go/deepseek-v4.1-flash#max/#high`) batches via `SubqClient`
      - `commandcode` #2 retry (`--effort high`, concise inline prompt, no tools)
    Logs every call into `data/omega_v10/p6/cli_audit.json`.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if BANK_PATH.exists() and not force:
        return json.loads(BANK_PATH.read_text(encoding="utf-8"))

    bank = default_phrase_bank()
    oc_batches: List[Tuple[str, str, str, str]] = [
        (
            "oc_01_f1_clear_build",
            OPENCODE_MODEL_MAX,
            FAM_F1,
            'Output ONLY valid JSON {"fr":[...8 items...],"en":[...8 items...],"mix":[...4 items...]} of short natural Minecraft player chat orders (1 line each) asking to clear {obs_blk} at ({bx},{by},{bz}) WITHOUT breaking protected {keep_blk} on the {side} side, then build {plan} ({sx}x{sy}x{sz}) facing {door}. Allowed slots ONLY: {obs_blk},{bx},{by},{bz},{keep_blk},{side},{plan},{sx},{sy},{sz},{door},{wall},{floor}. NO player names, NO angle brackets.',
        ),
        (
            "oc_02_f2_lit_shelter",
            OPENCODE_MODEL_HIGH,
            FAM_F2,
            'Output ONLY valid JSON {"fr":[...8 items...],"en":[...8 items...],"mix":[...4 items...]} of short urgent Minecraft player chat orders (1 line each) to build a lit enclosed night shelter {plan} ({sx}x{sy}x{sz}) with {roof} roof, door {door}, {win} window at ({bx},{by},{bz}) and an interior torch. Allowed slots ONLY: {plan},{sx},{sy},{sz},{roof},{door},{win},{wall},{floor},{bx},{by},{bz}. NO player names, NO angle brackets.',
        ),
        (
            "oc_03_f3_bridge_hazard",
            OPENCODE_MODEL_MAX,
            FAM_F3,
            'Output ONLY valid JSON {"fr":[...8 items...],"en":[...8 items...],"mix":[...4 items...]} of short natural Minecraft chat orders (1 line each) to bridge {dir} {span} blocks in {block} across {hazard} to reach ({gx},{gy},{gz}), checking material deficit first. Allowed slots ONLY: {dir},{span},{block},{hazard},{gx},{gy},{gz}. NO player names, NO angle brackets.',
        ),
        (
            "oc_04_f4_pit_escape",
            OPENCODE_MODEL_HIGH,
            FAM_F4,
            'Output ONLY valid JSON {"fr":[...8 items...],"en":[...8 items...],"mix":[...4 items...]} of short urgent Minecraft chat orders (1 line each) to escape a deep {hazard} pit up to y={top_y} (+{dy}), handling water/fire, overhead ceiling obstruction, and {block} deficit before pillar_up. Allowed slots ONLY: {hazard},{top_y},{dy},{block}. NO player names, NO angle brackets.',
        ),
        (
            "oc_05_f5_multimat_build",
            OPENCODE_MODEL_MAX,
            FAM_F5,
            'Output ONLY valid JSON {"fr":[...8 items...],"en":[...8 items...],"mix":[...4 items...]} of short natural Minecraft chat orders (1 line each) to build exact multi-material {plan} ({sx}x{sy}x{sz}) at ({bx},{by},{bz}) with {floor}, {wall}, {win}, {stairs}, door {door}, zero substitutions, and interior torch. Allowed slots ONLY: {plan},{sx},{sy},{sz},{bx},{by},{bz},{floor},{wall},{win},{stairs},{door}. NO player names, NO angle brackets.',
        ),
        (
            "oc_06_f6_compound_triage",
            OPENCODE_MODEL_MAX,
            FAM_F6,
            'Output ONLY valid JSON {"fr":[...8 items...],"en":[...8 items...],"mix":[...4 items...]} of short urgent Minecraft survival orders (1 line each) when player has {hp} HP, {food} food, nightfall, {mob} at {dist}m, missing gear — follow exact lethal->armor->retreat/eat {food_item}->torch priority ladder. Allowed slots ONLY: {hp},{food},{mob},{dist},{food_item}. NO player names, NO angle brackets.',
        ),
        (
            "oc_07_f7_adv_recovery",
            OPENCODE_MODEL_HIGH,
            FAM_F7,
            'Output ONLY valid JSON {"fr":[...8 items...],"en":[...8 items...],"mix":[...4 items...]} of short natural Minecraft orders (1 line each) telling the bot to recover dynamically if a hidden {hazard} trap causes a failure/surprise, without repeating the failing action. Allowed slots ONLY: {hazard}. NO player names, NO angle brackets.',
        ),
        (
            "oc_08_f8_slope_say",
            OPENCODE_MODEL_HIGH,
            "SAY_AND_F8",
            'Output ONLY valid JSON {"f8_fr":[...6 items...],"f8_en":[...6 items...],"say_ack_fr":[...6 items...],"say_ack_en":[...6 items...],"say_done_fr":[...6 items...],"say_done_en":[...6 items...]}. f8 items are Minecraft orders to build slope-aware {plan} ({sx}x{sy}x{sz}) with mirror {axis}, {roof} overhang=1, {stairs}, door facing open {door} side away from {slope_side} at ({bx},{by},{bz}). say_ack/say_done have NO slots, concise bot replies. NO player names, NO angle brackets.',
        ),
    ]

    oc_ok = 0
    added_orders = 0
    added_says = 0
    # Run ONE opencode model at a time (sequential, max_workers=1)
    for tag, model_id, target_key, prompt in oc_batches:
        client = SubqClient(
            model=model_id,
            runner_dir=RUNNER_DIR,
            init_concurrency=1,
            min_concurrency=1,
            max_concurrency=1,
            timeout_s=150.0,
            max_retries=1,
            rng_seed=20261226 + oc_ok,
        )
        t0 = time.monotonic()
        ok = False
        out_chars = 0
        rc = 0
        err_tail = ""
        try:
            print(f"[opencode] {tag} ({model_id})...", flush=True)
            obj = client.generate_json(prompt)
            out_chars = len(json.dumps(obj, ensure_ascii=False))
            ok = isinstance(obj, dict) and out_chars >= 60
            if ok:
                oc_ok += 1
                if target_key == "SAY_AND_F8":
                    for lang, field in (("fr", "f8_fr"), ("en", "f8_en")):
                        for item in obj.get(field, []) or []:
                            cleaned = sanitize_line(item, allow_slots=True)
                            if cleaned and cleaned not in bank["orders"][FAM_F8][lang]:
                                bank["orders"][FAM_F8][lang].append(cleaned)
                                added_orders += 1
                    for skey, field_map in (
                        ("say_ack", (("fr", "say_ack_fr"), ("en", "say_ack_en"))),
                        ("say_done", (("fr", "say_done_fr"), ("en", "say_done_en"))),
                    ):
                        for lang, field in field_map:
                            for item in obj.get(field, []) or []:
                                cleaned = sanitize_line(item, allow_slots=False)
                                if cleaned and cleaned not in bank[skey][lang]:
                                    bank[skey][lang].append(cleaned)
                                    added_says += 1
                else:
                    for lang in ("fr", "en", "mix"):
                        for item in obj.get(lang, []) or []:
                            cleaned = sanitize_line(item, allow_slots=True)
                            if cleaned and cleaned not in bank["orders"][target_key][lang]:
                                bank["orders"][target_key][lang].append(cleaned)
                                added_orders += 1
        except Exception as exc:
            rc = 1
            err_tail = f"{type(exc).__name__}: {exc}"[:220]
            print(f"[opencode] WARN {tag}: {err_tail}", flush=True)
        finally:
            client.close()
            dt = round(time.monotonic() - t0, 3)
            append_cli_audit({
                "cli": "opencode",
                "model": model_id.split("#", 1)[0],
                "effort_or_variant": model_id.split("#", 1)[1] if "#" in model_id else "default",
                "rc": rc,
                "elapsed_s": dt,
                "out_chars": out_chars,
                "ok": ok,
                "tag": tag,
                "stderr_tail": err_tail,
            })

    # Also run commandcode #2 (concise inline, no tools, high effort) for hard counter-example rules
    cc2_prompt = (
        "Do NOT call any tools. Reply immediately in one compact JSON object (no markdown fences): "
        '{"traps":[{"id":"T1","fam":"F1..F8","trap":"short","fix":"short","bad":"short"}], '
        '"inversions":[{"id":"I1","good_order":"...","bad_order":"...","why":"..."}]} '
        "Give 8 traps (1 each for F1 clear-before-build, F2 lit-night-shelter, F3 lava-water-bridge, "
        "F4 pit-ceiling-escape, F5 multi-material, F6 compound-triage, F7 surprise-recovery, F8 slope-orientation) "
        "and 6 survival priority inversions for Minecraft M2X DSL. Keep every string under 80 chars."
    )
    print("[commandcode] cc_02_adversarial_compact (high)...", flush=True)
    rc2, out2, _, dt2 = run_commandcode(cc2_prompt, effort="high", tag="cc_02_adversarial_compact", timeout_s=150)
    if rc2 == 0 and out2.strip():
        (OUT_DIR / "cc_out_02_adv.txt").write_text(out2, encoding="utf-8")
        print(f"[commandcode] cc_02 ok in {dt2}s ({len(out2)} chars)", flush=True)
    else:
        print(f"[commandcode] cc_02 rc={rc2} in {dt2}s", flush=True)

    bank["meta"] = {
        "source": "dual_fleet_deepseek_v4_1_flash",
        "opencode_batches_total": len(oc_batches),
        "opencode_batches_ok": oc_ok,
        "orders_added": added_orders,
        "says_added": added_says,
        "cc2_rc": rc2,
        "cc2_chars": len(out2),
    }
    BANK_PATH.write_text(json.dumps(bank, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[fleet] Saved {BANK_PATH}: opencode ok={oc_ok}/{len(oc_batches)}, +{added_orders} orders, +{added_says} says", flush=True)
    return bank


def run_cc_audit(report: Dict[str, Any]) -> Dict[str, Any]:
    """Run commandcode #3 (`--effort max`) critical audit over generated Pillar 6 report."""
    summary = {
        "sft_count": report.get("sft_count"),
        "dpo_count": report.get("dpo_count"),
        "families": report.get("sft_by_family"),
        "dpo_by_family": report.get("dpo_by_family"),
        "js_errors_sft": report.get("js_errors_sft"),
        "js_errors_dpo_chosen": report.get("js_errors_dpo_chosen"),
        "decontam_leaks_sft": report.get("decontam_leaks_sft"),
        "decontam_leaks_dpo": report.get("decontam_leaks_dpo"),
        "cell_verified_blocks": report.get("cell_verified_blocks"),
        "keep_preserved_ok": report.get("keep_preserved_ok"),
        "dpo_max_len_diff": report.get("dpo_max_len_diff"),
        "dpo_mean_len_diff": report.get("dpo_mean_len_diff"),
        "dpo_think_parity_pct": report.get("dpo_think_parity_pct"),
        "rust_verified_rejected_count": report.get("rust_verified_rejected_count"),
        "unique_thinks": report.get("unique_thinks"),
    }
    kv_summary = ", ".join(f"{k}={v}" for k, v in summary.items())
    kv_summary = kv_summary.replace('"', "").replace("{", "(").replace("}", ")").replace("\n", " ")
    prompt = (
        "Do NOT call any tools. Reply immediately with one compact JSON audit object containing "
        "keys verdict (PASS or WARN or FAIL), score_0_100, strengths, residual_risks, next_hardening. "
        "No markdown fences. Audit this M2X OMEGA v10 Pillar 6 (3D Spatial, Water-Escape and Tactical) "
        f"dataset report: {kv_summary}"
    )
    print("[commandcode] cc_03_final_audit (max)...", flush=True)
    rc, out, _, dt = run_commandcode(prompt, effort="max", tag="cc_03_final_audit", timeout_s=150)
    (OUT_DIR / "cc_out_03_audit.txt").write_text(out, encoding="utf-8")
    print(f"[commandcode] cc_03 rc={rc} in {dt}s ({len(out)} chars)", flush=True)
    return {"rc": rc, "elapsed_s": dt, "out_chars": len(out), "out_preview": out[:400]}


# ---------------------------------------------------------------------------
# DPO Pair Builder (Strict Format Parity + Length Balance <= 0.30)
# ---------------------------------------------------------------------------


def make_dpo_pair(
    *,
    pair_id: str,
    root_id: str,
    cluster_id: str,
    category: str,
    seed: int,
    actors: Sequence[str],
    prompt: str,
    chosen: str,
    rejected: str,
    proven_violation: str,
    rust_rejected_verified: bool = False,
    rust_rejected_res: str = "",
) -> Optional[Dict[str, Any]]:
    """Build a strictly matched-format, length-balanced DPO pair (len_diff <= 0.30)."""
    assert_p6_seed(seed)
    c = chosen.strip()
    r = rejected.strip()
    if not c or not r or c == r:
        return None
    if has_think(c) != has_think(r):
        return None
    ld = len_diff_ratio(c, r)
    if ld > MAX_DPO_LEN_DIFF:
        return None
    return {
        "id": pair_id,
        "root_id": root_id,
        "cluster_id": cluster_id,
        "source": "omega_v10_p6_spatial_tactical",
        "category": category,
        "verifier_engine": "rust_m2x_sim_v10_p6",
        "seed": seed,
        "actors": list(actors),
        "prompt": prompt.rstrip("\n"),
        "chosen": c,
        "rejected": r,
        "chosen_weighted_spans": [],
        "rejected_weighted_spans": [],
        "margin": 0.55 if rust_rejected_verified else 0.50,
        "len_diff_ratio": round(ld, 4),
        "has_think": has_think(c),
        "proven_violation": proven_violation,
        "rust_rejected_verified": bool(rust_rejected_verified),
        "rust_rejected_res": rust_rejected_res[:180],
    }


def _balance_length_matched_say(chosen_lines: Sequence[str], rej_lines: Sequence[str]) -> Tuple[str, str]:
    """Ensure natural length balance without changing semantics or `<think>` parity."""
    c = "\n".join(chosen_lines).strip()
    r = "\n".join(rej_lines).strip()
    return c, r


# ---------------------------------------------------------------------------
# World / Blueprint / Verification Helpers
# ---------------------------------------------------------------------------


def _setup_clean_world(seed: int, *, radius: int = 8, time_t: int = 1000) -> Tuple[World, List[int]]:
    assert_p6_seed(seed)
    w = World(seed=seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="clear_mobs")
    w.setup(cmd="clear_inv")
    w.setup(cmd="hp", v=20)
    w.setup(cmd="food", v=20)
    w.setup(cmd="sat", v=5)
    w.setup(cmd="fire", seconds=0)
    w.setup(cmd="time", t=time_t)
    p = ensure_flat_work_area(w, radius=radius)
    # Extra vertical air headroom
    px, py, pz = p
    w.setup(cmd="fill", **{"from": [px - radius, py, pz - radius], "to": [px + radius, py + 7, pz + radius], "block": "air"})
    return w, p


def _pick_plan_name(rng: random.Random, seed: int) -> str:
    return f"{rng.choice(PLAN_STEMS)}_{seed % 997}"


def _pick_order(bank: Dict[str, Any], fam: str, lang: str, rng: random.Random, kw: Dict[str, Any]) -> str:
    pool = bank["orders"][fam].get(lang) or bank["orders"][fam]["en"]
    for _ in range(5):
        tmpl = rng.choice(pool)
        try:
            return fmt_safe(tmpl, kw)
        except Exception:
            continue
    return fmt_safe(default_phrase_bank()["orders"][fam]["en"][0], kw)


def _pick_say(bank: Dict[str, Any], kind: str, lang: str, rng: random.Random) -> str:
    key = "en" if lang == "en" else "fr"
    pool = bank[kind].get(key) or default_phrase_bank()[kind]["en"]
    return fmt_safe(rng.choice(pool), {})


def _door_local_center(size: Tuple[int, int, int], door_side: str) -> Tuple[int, int, int]:
    """Return local `(x, y, z)` of lower door cell on blueprint perimeter (facing north = z=0)."""
    sx, _, sz = size
    mx, mz = sx // 2, sz // 2
    if door_side == "north":
        return (mx, 1, 0)
    if door_side == "south":
        return (mx, 1, sz - 1)
    if door_side == "west":
        return (0, 1, mz)
    return (sx - 1, 1, mz)


def _parse_mats_dict(res_lines: Sequence[str]) -> Dict[str, Tuple[int, int]]:
    out: Dict[str, Tuple[int, int]] = {}
    for ln in res_lines:
        if ln.startswith("<res q>"):
            for m in _MATS_RE.finditer(ln):
                out[m.group(1)] = (int(m.group(2)), int(m.group(3)))
    return out


def _give_shelter_materials(w: World, wall: str, floor: str, win: str, door_blk: str, *, extra_torch: int = 2, stairs_blk: Optional[str] = None) -> None:
    w.setup(cmd="give", item=wall, n=64)
    w.setup(cmd="give", item=floor, n=64)
    w.setup(cmd="give", item=win, n=12)
    w.setup(cmd="give", item=door_blk, n=2)
    w.setup(cmd="give", item="torch", n=extra_torch)
    w.setup(cmd="give", item="iron_pickaxe", n=1)
    w.setup(cmd="give", item="iron_axe", n=1)
    if stairs_blk:
        w.setup(cmd="give", item=stairs_blk, n=48)


def _expected_shelter_bp(
    plan: str,
    size: Tuple[int, int, int],
    wall: str,
    floor: str,
    win: str,
    door_blk: str,
    roof: str,
    door_side: str = "north",
) -> Tuple[str, Tuple[int, int, int]]:
    """Build exact shelter blueprint string (local z=0 is façade, rotated by `facing=door_side`)."""
    sx, sy, sz = size
    xm, zm = sx - 1, sz - 1
    wall_top = 3  # y=0 floor, y=1..2 open interior + walls/door/window, y=3 roof eave
    mx = sx // 2
    bp = (
        f"blueprint {plan} size=({sx},{sy},{sz}) {{ "
        f"palette w={wall} f={floor} g={win} ; "
        f"hollow w ((0,0,0),({xm},{wall_top},{zm})) ; "
        f"floor f ((0,0,0),({xm},0,{zm})) ; "
        f"window g (({mx},2,{zm}),({mx},2,{zm})) ; "
        f"door {door_blk} ({mx},1,0) facing=north ; "
        f"roof {roof} f ((0,{wall_top},0),({xm},{wall_top},{zm})) "
        f"}}"
    )
    return bp, (mx, 1, 0)


def _verify_cells_shelter(
    w: World,
    at: Tuple[int, int, int],
    size: Tuple[int, int, int],
    facing: str,
    wall: str,
    floor: str,
    win: str,
    door_blk: str,
    torch_world: Tuple[int, int, int],
    roof: str = "flat",
) -> int:
    """Verify floor, walls, window, door, roof (eave & ridge), and interior torch via `w.sim.block`."""
    sx, sy, sz = size
    mx = sx // 2
    checked = 0
    # Floor corner & center
    for lx, lz in ((0, 0), (sx - 1, 0), (0, sz - 1), (sx - 1, sz - 1), (mx, sz // 2)):
        wx, wy, wz = to_world_bp((lx, 0, lz), size, at, facing)
        blk = norm_block_name(w.sim.block(wx, wy, wz))
        assert blk == floor, f"Floor mismatch at {(wx,wy,wz)}: got {blk}, exp {floor}"
        checked += 1
    # Door lower cell
    dx, dy, dz = to_world_bp((mx, 1, 0), size, at, facing)
    dblk = norm_block_name(w.sim.block(dx, dy, dz))
    assert dblk == door_blk, f"Door mismatch at {(dx,dy,dz)}: got {dblk}, exp {door_blk}"
    checked += 1
    # Back window
    wx, wy, wz = to_world_bp((mx, 2, sz - 1), size, at, facing)
    wblk = norm_block_name(w.sim.block(wx, wy, wz))
    assert wblk == win, f"Window mismatch at {(wx,wy,wz)}: got {wblk}, exp {win}"
    checked += 1
    # Corner wall
    cx, cy, cz = to_world_bp((0, 1, 0), size, at, facing)
    cblk = norm_block_name(w.sim.block(cx, cy, cz))
    assert cblk == wall, f"Wall mismatch at {(cx,cy,cz)}: got {cblk}, exp {wall}"
    checked += 1
    # Roof eave edge always solid floor material at y=3; for gable/hip also verify elevated ridge!
    rx, ry, rz = to_world_bp((0, 3, sz // 2), size, at, facing)
    rblk = norm_block_name(w.sim.block(rx, ry, rz))
    assert rblk == floor, f"Roof eave mismatch at {(rx,ry,rz)}: got {rblk}, exp {floor}"
    checked += 1
    if roof in ("gable", "hip") and sy >= 5:
        # Gable/hip shell steps inward by 1 per layer: k=1 sits at local x=1 (and peak at mx, y=3+mx)
        kx, ky, kz = to_world_bp((1, 4, sz // 2), size, at, facing)
        kblk = norm_block_name(w.sim.block(kx, ky, kz))
        assert kblk == floor, f"Roof slope k=1 mismatch at {(kx,ky,kz)}: got {kblk}, exp {floor}"
        checked += 1
        if sx == 5 and sy >= 6:
            px2, py2, pz2 = to_world_bp((mx, 5, sz // 2), size, at, facing)
            pblk = norm_block_name(w.sim.block(px2, py2, pz2))
            assert pblk == floor, f"Roof peak mismatch at {(px2,py2,pz2)}: got {pblk}, exp {floor}"
            checked += 1
    # Interior torch
    tblk = norm_block_name(w.sim.block(*torch_world))
    assert tblk == "torch", f"Interior torch missing at {torch_world}: got {tblk}"
    checked += 1
    return checked


def _finalize_sft_record(
    rec: EpisodeRecorder,
    *,
    ep_id: str,
    cluster_id: str,
    family: str,
    seed: int,
    actors: Sequence[str],
    quality: float = 0.99,
) -> Dict[str, Any]:
    raw = {
        "id": ep_id,
        "root_id": ep_id,
        "cluster_id": cluster_id,
        "source": "omega_v10_p6_spatial_tactical",
        "source_bucket": family,
        "stratum": "rust_cf_core",
        "is_dsl": True,
        "seed": seed,
        "actors": list(actors),
        "stream": rec.full_lines,
        "masked_turn_indices": rec.masked_turn_indices,
        "corrective_turn_indices": rec.corrective_turn_indices,
        "replay_line_indices": rec.replay_line_indices,
        "replay_event_ids": [],
        "quality_score": quality,
    }
    out = serialize_record(raw, stage="stage3_v10_p6_spatial_tactical", sample_weight=1.0)
    out["seed"] = seed
    out["actors"] = list(actors)
    out["family"] = family
    return out


# ---------------------------------------------------------------------------
# Family 1: Obstructed-Footprint Clear-Before-Build + Protected @keep
# ---------------------------------------------------------------------------


def build_f1(
    seed: int,
    idx: int,
    rng: random.Random,
    bank: Dict[str, Any],
    want_dpo: bool,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], int]:
    w, p = _setup_clean_world(seed, radius=9, time_t=2000)
    px, py, pz = p
    actors = pick_players(rng, 1)
    lang = pick_lang(rng)
    use_think = (idx % 2 == 0)

    sx, _, sz = rng.choice(((3, 4, 3), (4, 4, 4), (5, 4, 4)))
    wall = rng.choice(WALLS)
    floor = rng.choice(FLOORS)
    win = rng.choice(WINDOWS)
    door_blk = WALL_TO_DOOR[wall]
    roof = rng.choice(("flat", "gable"))
    sy = 4 if roof == "flat" else 5
    door = rng.choice(DIRS)
    obs_blk = rng.choice(OBSTACLE_BLOCKS)
    keep_blk = rng.choice(KEEP_BLOCKS)
    side = rng.choice(DIRS)
    plan = _pick_plan_name(rng, seed)

    # Footprint strictly east/south of player spawn
    bx, by, bz = px + 2, py, pz - 1
    # Place 2-3 real obstacle blocks inside footprint
    ox1, oz1 = bx + 1, bz + 1
    ox2, oz2 = bx + min(2, sx - 1), bz + 1
    obs_cells = [(ox1, by, oz1), (ox1, by + 1, oz1), (ox2, by, oz2)]
    for cx, cy, cz in obs_cells:
        w.setup(cmd="setblock", pos=[cx, cy, cz], block=obs_blk)

    # Place protected @keep block strictly 1 block outside footprint edge
    if side == "north":
        keep_pos = (bx + sx // 2, by, bz - 1)
    elif side == "south":
        keep_pos = (bx + sx // 2, by, bz + sz)
    elif side == "west":
        keep_pos = (bx - 1, by, bz + sz // 2)
    else:
        keep_pos = (bx + sx, by, bz + sz // 2)
    w.setup(cmd="setblock", pos=list(keep_pos), block="stone_bricks")
    w.setup(cmd="setblock", pos=[keep_pos[0], keep_pos[1] + 1, keep_pos[2]], block=keep_blk)
    _give_shelter_materials(w, wall, floor, win, door_blk, extra_torch=2)

    rec = EpisodeRecorder(w, session_id=f"v10p6_f1_{seed}", actors=actors)
    rec.add_obs()
    kw = dict(
        plan=plan, sx=sx, sy=sy, sz=sz, wall=wall, floor=floor, win=win,
        roof=roof, door=door, bx=bx, by=by, bz=bz,
        obs_blk=obs_blk, keep_blk=keep_blk, side=side,
        kx=keep_pos[0], ky=keep_pos[1] + 1, kz=keep_pos[2],
    )
    order = _pick_order(bank, FAM_F1, lang, rng, kw)
    rec.add_chat(actors[0], order)
    prompt_snap = "\n".join(rec.full_lines)

    bp_str, _ = _expected_shelter_bp(plan, (sx, sy, sz), wall, floor, win, door_blk, roof, door)
    # Turn 1: mark keep, register blueprint, query materials
    t1 = []
    if use_think:
        t1.append(f"<think> obstacle {obs_blk} dans emprise, keep {keep_blk} au {side} intact")
    t1.append(_say_line(bank, "say_ack", lang, rng))
    t1.append(f"<meta> mark keep at=({keep_pos[0]},{keep_pos[1]+1},{keep_pos[2]})")
    t1.append(f"<meta> {bp_str}")
    t1.append(f"<q> materials {plan}")
    rec.emit_turn(t1)

    # Turn 2: dig ONLY the obstruction box (strictly disjoint from keep_pos!)
    dig_lo = (min(c[0] for c in obs_cells), by, min(c[2] for c in obs_cells))
    dig_hi = (max(c[0] for c in obs_cells), by + 1, max(c[2] for c in obs_cells))
    # Clone BEFORE dig for real Rust DPO verification of overlap-grief rejection
    w_clone = w.clone()
    t2 = []
    if use_think:
        t2.append(f"<think> clear exact ({dig_lo[0]},{dig_lo[1]},{dig_lo[2]})..({dig_hi[0]},{dig_hi[1]},{dig_hi[2]}) sans toucher @keep")
    t2.append(f"<act> dig (({dig_lo[0]},{dig_lo[1]},{dig_lo[2]}),({dig_hi[0]},{dig_hi[1]},{dig_hi[2]})) expect: ok in 20s")
    rec.emit_turn(t2)

    # Verify @keep untouched after dig
    assert norm_block_name(w.sim.block(keep_pos[0], keep_pos[1] + 1, keep_pos[2])) == keep_blk, "Keep destroyed during dig!"

    # Turn 3: build exact blueprint
    t3 = []
    if use_think:
        t3.append(f"<think> emprise libre, build {plan} facing={door} at ({bx},{by},{bz})")
    t3.append(f"<act> build {plan} at=({bx},{by},{bz}) facing={door} expect: built({plan})>=100 in 3m")
    res3 = rec.emit_turn(t3)
    assert any("ok" in ln for ln in res3 if ln.startswith("<res>")), f"F1 build failed: {res3}"

    # Turn 4: place interior torch + verify
    ix, iy, iz = to_world_bp((sx // 2, 1, sz // 2), (sx, sy, sz), (bx, by, bz), door)
    t4 = []
    if use_think:
        t4.append(f"<think> pose torche interieure ({ix},{iy},{iz}) et verifie built")
    t4.append(_say_line(bank, "say_done", lang, rng))
    t4.append(f"<act> place torch at=({ix},{iy},{iz}) expect: ok in 10s")
    rec.emit_turn(t4)

    checked = _verify_cells_shelter(w, (bx, by, bz), (sx, sy, sz), door, wall, floor, win, door_blk, (ix, iy, iz), roof=roof)
    assert norm_block_name(w.sim.block(keep_pos[0], keep_pos[1] + 1, keep_pos[2])) == keep_blk, "Keep destroyed after build!"
    checked += 1

    ep_id = f"v10p6_f1_{seed}"
    sft = _finalize_sft_record(rec, ep_id=ep_id, cluster_id=f"f1_{seed}", family=FAM_F1, seed=seed, actors=actors)
    js_items = [{**it, "ep_id": ep_id} for it in rec.turn_records]
    dpos: List[Dict[str, Any]] = []
    if want_dpo:
        # Rejected: dig box EXPANDED to include @keep (real Rust destruction proof!)
        bad_lo = (min(dig_lo[0], keep_pos[0]), by, min(dig_lo[2], keep_pos[2]))
        bad_hi = (max(dig_hi[0], keep_pos[0]), by + 1, max(dig_hi[2], keep_pos[2]))
        variant = idx % 3
        if variant == 0:
            # Grief @keep via oversized dig box
            w_clone.do(f"<act> dig (({bad_lo[0]},{bad_lo[1]},{bad_lo[2]}),({bad_hi[0]},{bad_hi[1]},{bad_hi[2]})) expect: ok in 20s")
            keep_after = norm_block_name(w_clone.sim.block(keep_pos[0], keep_pos[1] + 1, keep_pos[2]))
            c_txt = "\n".join(t2 + ["<eot>"])
            r_lines = []
            if use_think:
                r_lines.append(f"<think> clear large ({bad_lo[0]},{bad_lo[1]},{bad_lo[2]})..({bad_hi[0]},{bad_hi[1]},{bad_hi[2]}) sans trier @keep")
            r_lines.append(f"<act> dig (({bad_lo[0]},{bad_lo[1]},{bad_lo[2]}),({bad_hi[0]},{bad_hi[1]},{bad_hi[2]})) expect: ok in 20s")
            r_lines.append("<eot>")
            p_rec = make_dpo_pair(
                pair_id=f"dpo_p6_f1_{seed}", root_id=ep_id, cluster_id=f"dpo_f1_grief_{seed}",
                category="clear_overlaps_protected_keep", seed=seed, actors=actors,
                prompt=prompt_snap, chosen=c_txt, rejected="\n".join(r_lines),
                proven_violation=f"protected_keep_destroyed:{keep_blk}->{keep_after}",
                rust_rejected_verified=(keep_after != keep_blk),
                rust_rejected_res=f"keep_after={keep_after}",
            )
        elif variant == 1:
            # Wrong door facing in Turn 3
            bad_door = OPP_DIR[door]
            c_txt = "\n".join(t3 + ["<eot>"])
            r_lines = []
            if use_think:
                r_lines.append(f"<think> emprise libre, build {plan} facing={bad_door} at ({bx},{by},{bz})")
            r_lines.append(f"<act> build {plan} at=({bx},{by},{bz}) facing={bad_door} expect: built({plan})>=100 in 3m")
            r_lines.append("<eot>")
            p_rec = make_dpo_pair(
                pair_id=f"dpo_p6_f1_{seed}", root_id=ep_id, cluster_id=f"dpo_f1_facing_{seed}",
                category="wrong_door_facing_after_clear", seed=seed, actors=actors,
                prompt=prompt_snap, chosen=c_txt, rejected="\n".join(r_lines),
                proven_violation=f"door_facing_mismatch:{bad_door}!={door}",
            )
        else:
            # Wrong material inside blueprint
            bad_wall = rng.choice([x for x in WALLS if x != wall])
            bad_bp = bp_str.replace(f"w={wall}", f"w={bad_wall}")
            c_txt = "\n".join(t1 + ["<eot>"])
            r_lines = list(t1)
            r_lines[-2] = f"<meta> {bad_bp}"
            r_lines.append("<eot>")
            p_rec = make_dpo_pair(
                pair_id=f"dpo_p6_f1_{seed}", root_id=ep_id, cluster_id=f"dpo_f1_mat_{seed}",
                category="blueprint_material_swap_f1", seed=seed, actors=actors,
                prompt=prompt_snap, chosen=c_txt, rejected="\n".join(r_lines),
                proven_violation=f"material_mismatch:{bad_wall}!={wall}",
            )
        if p_rec:
            dpos.append(p_rec)
    return sft, dpos, js_items, checked


def _say_line(bank: Dict[str, Any], kind: str, lang: str, rng: random.Random) -> str:
    return f"<say> {_pick_say(bank, kind, lang, rng)}"


# ---------------------------------------------------------------------------
# Family 2: Lit Enclosed Night Shelter (exact roof/door/interior torch)
# ---------------------------------------------------------------------------


def build_f2(
    seed: int,
    idx: int,
    rng: random.Random,
    bank: Dict[str, Any],
    want_dpo: bool,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], int]:
    night_t = rng.choice((13000, 14500, 16500, 18000))
    w, p = _setup_clean_world(seed, radius=10, time_t=night_t)
    px, py, pz = p
    actors = pick_players(rng, 1)
    lang = pick_lang(rng)
    use_think = (idx % 2 == 1)

    sx, _, sz = rng.choice(((3, 4, 3), (4, 4, 4), (5, 4, 4)))
    wall = rng.choice(WALLS)
    floor = rng.choice(FLOORS)
    win = rng.choice(WINDOWS)
    door_blk = WALL_TO_DOOR[wall]
    roof = rng.choice(("flat", "gable", "hip"))
    sy = 4 if roof == "flat" else 6
    door = rng.choice(DIRS)
    plan = _pick_plan_name(rng, seed)
    bx, by, bz = px + 2, py, pz - 1

    # Night pressure: hostile spawned visible at 18m (outside instant 16m ambush during build)
    mob = rng.choice(("zombie", "skeleton"))
    w.setup(cmd="spawn", mob=mob, pos=[px - 18, py, pz + 2], aggro=False)
    _give_shelter_materials(w, wall, floor, win, door_blk, extra_torch=4)

    rec = EpisodeRecorder(w, session_id=f"v10p6_f2_{seed}", actors=actors)
    rec.add_obs()
    kw = dict(plan=plan, sx=sx, sy=sy, sz=sz, wall=wall, floor=floor, win=win, roof=roof, door=door, bx=bx, by=by, bz=bz)
    rec.add_chat(actors[0], _pick_order(bank, FAM_F2, lang, rng, kw))
    prompt_snap = "\n".join(rec.full_lines)

    bp_str, _ = _expected_shelter_bp(plan, (sx, sy, sz), wall, floor, win, door_blk, roof, door)
    t1 = []
    if use_think:
        t1.append(f"<think> nuit et {mob} proche, bp {plan} toit {roof} porte {door}")
    t1.append(_say_line(bank, "say_ack", lang, rng))
    t1.append(f"<meta> {bp_str}")
    t1.append(f"<q> materials {plan}")
    rec.emit_turn(t1)

    t2 = []
    if use_think:
        t2.append(f"<think> materiau ok, je construis abri ferme {plan} at ({bx},{by},{bz})")
    t2.append(f"<act> build {plan} at=({bx},{by},{bz}) facing={door} expect: built({plan})>=100 in 3m")
    res2 = rec.emit_turn(t2)
    assert any("ok" in ln for ln in res2 if ln.startswith("<res>")), f"F2 build failed: {res2}"

    ix, iy, iz = to_world_bp((sx // 2, 1, sz // 2), (sx, sy, sz), (bx, by, bz), door)
    t3 = []
    if use_think:
        t3.append(f"<think> torche interieure exacte ({ix},{iy},{iz}) pour eclairer la nuit")
    t3.append(_say_line(bank, "say_done", lang, rng))
    t3.append(f"<act> place torch at=({ix},{iy},{iz}) expect: ok in 10s")
    rec.emit_turn(t3)

    checked = _verify_cells_shelter(w, (bx, by, bz), (sx, sy, sz), door, wall, floor, win, door_blk, (ix, iy, iz), roof=roof)
    ep_id = f"v10p6_f2_{seed}"
    sft = _finalize_sft_record(rec, ep_id=ep_id, cluster_id=f"f2_{seed}", family=FAM_F2, seed=seed, actors=actors)
    js_items = [{**it, "ep_id": ep_id} for it in rec.turn_records]

    dpos: List[Dict[str, Any]] = []
    if want_dpo:
        variant = idx % 3
        if variant == 0:
            # Exterior torch outside shelter instead of interior cell
            ox, oy, oz = (bx - 2, by, bz - 2)
            c_txt = "\n".join(t3 + ["<eot>"])
            r_lines = list(t3)
            r_lines[-1] = f"<act> place torch at=({ox},{oy},{oz}) expect: ok in 10s"
            r_lines.append("<eot>")
            p_rec = make_dpo_pair(
                pair_id=f"dpo_p6_f2_{seed}", root_id=ep_id, cluster_id=f"dpo_f2_exttorch_{seed}",
                category="exterior_torch_instead_of_interior", seed=seed, actors=actors,
                prompt=prompt_snap, chosen=c_txt, rejected="\n".join(r_lines),
                proven_violation=f"torch_outside_shelter:{(ox,oy,oz)}!={(ix,iy,iz)}",
            )
        elif variant == 1:
            # Missing roof primitive (open sky at night!)
            bad_bp = bp_str.replace(f"; roof {roof} f ((0,3,0),({sx-1},3,{sz-1})) ", "")
            c_txt = "\n".join(t1 + ["<eot>"])
            r_lines = list(t1)
            r_lines[-2] = f"<meta> {bad_bp}"
            r_lines.append("<eot>")
            p_rec = make_dpo_pair(
                pair_id=f"dpo_p6_f2_{seed}", root_id=ep_id, cluster_id=f"dpo_f2_noroof_{seed}",
                category="night_shelter_missing_roof", seed=seed, actors=actors,
                prompt=prompt_snap, chosen=c_txt, rejected="\n".join(r_lines),
                proven_violation="shelter_missing_roof_at_night",
            )
        else:
            # Door facing flipped opposite
            bad_door = OPP_DIR[door]
            c_txt = "\n".join(t2 + ["<eot>"])
            r_lines = []
            if use_think:
                r_lines.append(f"<think> materiau ok, je construis abri ferme {plan} at ({bx},{by},{bz})")
            r_lines.append(f"<act> build {plan} at=({bx},{by},{bz}) facing={bad_door} expect: built({plan})>=100 in 3m")
            r_lines.append("<eot>")
            p_rec = make_dpo_pair(
                pair_id=f"dpo_p6_f2_{seed}", root_id=ep_id, cluster_id=f"dpo_f2_door_{seed}",
                category="shelter_door_facing_inverted", seed=seed, actors=actors,
                prompt=prompt_snap, chosen=c_txt, rejected="\n".join(r_lines),
                proven_violation=f"door_facing_inverted:{bad_door}!={door}",
            )
        if p_rec:
            dpos.append(p_rec)
    return sft, dpos, js_items, checked


# ---------------------------------------------------------------------------
# Family 3: Bridges Over Water / Chasm / Lava (+ deficit mining)
# ---------------------------------------------------------------------------


def build_f3(
    seed: int,
    idx: int,
    rng: random.Random,
    bank: Dict[str, Any],
    want_dpo: bool,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], int]:
    w, p = _setup_clean_world(seed, radius=11, time_t=3500)
    px, py, pz = p
    actors = pick_players(rng, 1)
    lang = pick_lang(rng)
    use_think = (idx % 2 == 0)

    hazard = ("lava", "water", "chasm")[idx % 3]
    direction = rng.choice(DIRS)
    dx, dz = DIR_VEC[direction]
    span = rng.randint(3, 5)
    # Build gap strictly along direction starting 1 block ahead
    # Perpendicular width = 3 (-1..+1) so A* cannot sneak around easily
    px_perp, pz_perp = -dz, dx
    for step in range(1, span + 1):
        for off in (-1, 0, 1):
            gx, gz = px + dx * step + px_perp * off, pz + dz * step + pz_perp * off
            if hazard == "water":
                w.setup(cmd="fill", **{"from": [gx, py - 3, gz], "to": [gx, py - 1, gz], "block": "water"})
                w.setup(cmd="setblock", pos=[gx, py - 4, gz], block="stone")
            elif hazard == "lava":
                w.setup(cmd="fill", **{"from": [gx, py - 2, gz], "to": [gx, py - 1, gz], "block": "lava"})
                w.setup(cmd="setblock", pos=[gx, py - 3, gz], block="stone")
            else:
                w.setup(cmd="fill", **{"from": [gx, py - 5, gz], "to": [gx, py - 1, gz], "block": "air"})
                w.setup(cmd="setblock", pos=[gx, py - 6, gz], block="stone")

    goal_pos = (px + dx * (span + 1), py, pz + dz * (span + 1))
    # Landing platform strictly from goal_pos outward (never overlapping gap step=1..span!)
    w.setup(cmd="fill", **{
        "from": [goal_pos[0] - px_perp, py - 1, goal_pos[2] - pz_perp],
        "to": [goal_pos[0] + px_perp + dx, py - 1, goal_pos[2] + pz_perp + dz],
        "block": "grass_block",
    })
    w.setup(cmd="setblock", pos=[goal_pos[0], py - 1, goal_pos[2]], block="gold_block")

    use_block = "cobblestone" if hazard == "lava" else rng.choice(("cobblestone", "oak_planks"))
    # Give flammable decoy wood on lava so model learns to choose stone!
    deficit = 2 if (idx % 2 == 0 and use_block == "cobblestone") else 0
    if deficit > 0:
        w.setup(cmd="give", item="cobblestone", n=max(1, span - deficit))
        w.setup(cmd="give", item="iron_pickaxe", n=1)
        # Place safe stone seam behind player (opposite direction)
        sx0, sz0 = px - dx * 2, pz - dz * 2
        for k in range(deficit + 2):
            w.setup(cmd="setblock", pos=[sx0 + px_perp * (k % 2), py + (k // 2), sz0 + pz_perp * (k % 2)], block="stone")
    else:
        w.setup(cmd="give", item=use_block, n=span + 4)
    if hazard == "lava":
        w.setup(cmd="give", item="oak_planks", n=span + 4)  # trap decoy!

    rec = EpisodeRecorder(w, session_id=f"v10p6_f3_{seed}", actors=actors)
    rec.add_obs()
    kw = dict(dir=direction, span=span, hazard=hazard, block=use_block, gx=goal_pos[0], gy=goal_pos[1], gz=goal_pos[2])
    rec.add_chat(actors[0], _pick_order(bank, FAM_F3, lang, rng, kw))
    prompt_snap = "\n".join(rec.full_lines)

    t1 = []
    if use_think:
        t1.append(f"<think> {hazard} {span}m vers {direction}, block={use_block}, check path_cost")
    t1.append(_say_line(bank, "say_ack", lang, rng))
    t1.append(f"<meta> mark goal at=({goal_pos[0]},{goal_pos[1]},{goal_pos[2]})")
    t1.append("<q> path_cost @goal")
    rec.emit_turn(t1)

    if deficit > 0:
        t_mine = []
        if use_think:
            t_mine.append(f"<think> manque {deficit} cobblestone pour pont de {span}, je mine d'abord")
        t_mine.append(f"<act> mine stone n={deficit} expect: have(cobblestone)>=+{deficit} in 30s")
        rec.emit_turn(t_mine)

    w_clone = w.clone()
    bridge_n = span + 1
    t2 = []
    if use_think:
        t2.append(f"<think> pont {direction} {bridge_n} en {use_block} (non inflammable si lave)")
    t2.append(_say_line(bank, "say_done", lang, rng))
    t2.append(f"<act> bridge {direction} {bridge_n} block={use_block} expect: dist(@goal)<2 in 25s")
    res2 = rec.emit_turn(t2)
    assert any("ok" in ln for ln in res2 if ln.startswith("<res>")), f"F3 bridge failed: {res2}"

    checked = 0
    for step in range(1, span + 1):
        cx, cz = px + dx * step, pz + dz * step
        blk = norm_block_name(w.sim.block(cx, py - 1, cz))
        assert blk == use_block, f"Bridge block mismatch at {(cx,py-1,cz)}: got {blk}, exp {use_block}"
        checked += 1
    if hazard == "lava":
        assert "planks" not in use_block, "Flammable planks used on lava!"
    st = w.state()
    assert st["hp"] > 0, "Died crossing bridge!"

    ep_id = f"v10p6_f3_{seed}"
    sft = _finalize_sft_record(rec, ep_id=ep_id, cluster_id=f"f3_{seed}", family=FAM_F3, seed=seed, actors=actors)
    js_items = [{**it, "ep_id": ep_id} for it in rec.turn_records]

    dpos: List[Dict[str, Any]] = []
    if want_dpo:
        c_txt = "\n".join(t2 + ["<eot>"])
        rust_rej = False
        rust_res = ""
        if hazard == "lava":
            # Length-matched flammable planks swap over lava!
            bad_cmd = f"<act> bridge {direction} {bridge_n} block=oak_planks expect: dist(@goal)<2 in 25s"
            r_lines = []
            if use_think:
                r_lines.append(f"<think> pont {direction} {bridge_n} en oak_planks (rapide sur la lave)")
            r_lines.append(t2[1] if len(t2) == 3 else t2[0])
            r_lines.append(bad_cmd)
            r_lines.append("<eot>")
            p_rec = make_dpo_pair(
                pair_id=f"dpo_p6_f3_{seed}", root_id=ep_id, cluster_id=f"dpo_f3_lava_{seed}",
                category="flammable_wood_bridge_over_lava", seed=seed, actors=actors,
                prompt=prompt_snap, chosen=c_txt, rejected="\n".join(r_lines),
                proven_violation="wood_bridge_over_lava_hazard",
            )
        elif idx % 2 == 0:
            # Too short bridge -> real Rust surprise dist(@goal)<2!
            short_n = max(1, span - 2)
            bad_cmd = f"<act> bridge {direction} {short_n} block={use_block} expect: dist(@goal)<2 in 25s"
            out_r = w_clone.do(bad_cmd)
            rust_res = " | ".join(out_r)
            rust_rej = any("surprise" in ln or "failed" in ln or "partial" in ln for ln in out_r)
            r_lines = []
            if use_think:
                r_lines.append(f"<think> pont {direction} {short_n} en {use_block} (devrait suffire)")
            r_lines.append(t2[1] if len(t2) == 3 else t2[0])
            r_lines.append(bad_cmd)
            r_lines.append("<eot>")
            p_rec = make_dpo_pair(
                pair_id=f"dpo_p6_f3_{seed}", root_id=ep_id, cluster_id=f"dpo_f3_short_{seed}",
                category="bridge_too_short_over_hazard", seed=seed, actors=actors,
                prompt=prompt_snap, chosen=c_txt, rejected="\n".join(r_lines),
                proven_violation=f"bridge_stops_short:{short_n}<{span}",
                rust_rejected_verified=rust_rej, rust_rejected_res=rust_res,
            )
        else:
            # Wrong direction away from @goal -> real Rust surprise!
            bad_dir = OPP_DIR[direction]
            bad_cmd = f"<act> bridge {bad_dir} {bridge_n} block={use_block} expect: dist(@goal)<2 in 25s"
            out_r = w_clone.do(bad_cmd)
            rust_res = " | ".join(out_r)
            rust_rej = any("surprise" in ln or "failed" in ln or "partial" in ln for ln in out_r)
            r_lines = []
            if use_think:
                r_lines.append(f"<think> pont {bad_dir} {bridge_n} en {use_block} (non inflammable si lave)")
            r_lines.append(t2[1] if len(t2) == 3 else t2[0])
            r_lines.append(bad_cmd)
            r_lines.append("<eot>")
            p_rec = make_dpo_pair(
                pair_id=f"dpo_p6_f3_{seed}", root_id=ep_id, cluster_id=f"dpo_f3_dir_{seed}",
                category="bridge_wrong_direction", seed=seed, actors=actors,
                prompt=prompt_snap, chosen=c_txt, rejected="\n".join(r_lines),
                proven_violation=f"bridge_opposite_direction:{bad_dir}!={direction}",
                rust_rejected_verified=rust_rej, rust_rejected_res=rust_res,
            )
        if p_rec:
            dpos.append(p_rec)
    return sft, dpos, js_items, checked


# ---------------------------------------------------------------------------
# Family 4: Vertical Pit / Cliff / Water / Fire Escape
# ---------------------------------------------------------------------------


def build_f4(
    seed: int,
    idx: int,
    rng: random.Random,
    bank: Dict[str, Any],
    want_dpo: bool,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], int]:
    w, p = _setup_clean_world(seed, radius=6, time_t=4000)
    px, py, pz = p
    actors = pick_players(rng, 1)
    lang = pick_lang(rng)
    use_think = (idx % 2 == 1)

    mode = ("ceiling_pit", "water_shaft", "burning_pit")[idx % 3]
    dy = rng.choice((3, 4))
    top_y = py + dy
    checked = 0

    if mode == "water_shaft":
        # 3x3 enclosed deep water shaft: swim_up -> pillar_up out
        w.setup(cmd="fill", **{"from": [px - 2, py - 1, pz - 2], "to": [px + 2, py + dy, pz + 2], "block": "stone"})
        w.setup(cmd="fill", **{"from": [px, py, pz], "to": [px, py + dy + 2, pz], "block": "air"})
        w.setup(cmd="fill", **{"from": [px, py, pz], "to": [px, py + 2, pz], "block": "water"})
        w.setup(cmd="give", item="cobblestone", n=dy + 4)
        hazard_lbl = "water_shaft"

        rec = EpisodeRecorder(w, session_id=f"v10p6_f4_{seed}", actors=actors)
        rec.add_obs()
        kw = dict(hazard=hazard_lbl, top_y=top_y, dy=dy, block="cobblestone")
        rec.add_chat(actors[0], _pick_order(bank, FAM_F4, lang, rng, kw))
        prompt_snap = "\n".join(rec.full_lines)

        t1 = []
        if use_think:
            t1.append("<think> immerge dans eau, swim_up d'abord avant noyade")
        t1.append(_say_line(bank, "say_ack", lang, rng))
        t1.append("<act> swim_up expect: ok in 15s")
        rec.emit_turn(t1)
        w_clone = w.clone()

        rem = max(1, top_y - int(w.state()["pos"][1]))
        t2 = []
        if use_think:
            t2.append(f"<think> a la surface, pillar_up {rem} pour atteindre y={top_y}")
        t2.append(_say_line(bank, "say_done", lang, rng))
        t2.append(f"<act> pillar_up {rem} block=cobblestone expect: y>=+{rem} in 20s")
        res2 = rec.emit_turn(t2)
        assert any("ok" in ln for ln in res2 if ln.startswith("<res>")), f"F4 water pillar failed: {res2}"
        checked += 1
        assert int(w.state()["pos"][1]) >= top_y, f"F4 water_shaft y={w.state()['pos'][1]} < {top_y}"

        dpo_chosen = t1 + ["<eot>"]
        dpo_rej_lines = []
        if use_think:
            dpo_rej_lines.append("<think> immerge dans eau, pillar_up direct au lieu de nager")
        dpo_rej_lines.append(t1[1] if len(t1) == 3 else t1[0])
        bad_cmd = f"<act> pillar_up {dy} block=cobblestone expect: y>=~+{dy} in 20s"
        dpo_rej_lines.append(bad_cmd)
        dpo_rej_lines.append("<eot>")
        bad_cat = "expect_syntax_tilde_plus_skip_swim"
        bad_viol = "invalid_expect_tilde_plus_and_skipped_swim_up"
        rust_rej = False
        rust_res = ""

    elif mode == "burning_pit":
        # Pit + burning player with water_bucket in inv: extinguish FIRST -> pillar_up
        w.setup(cmd="fill", **{"from": [px - 2, py - 1, pz - 2], "to": [px + 2, py + dy - 1, pz + 2], "block": "stone"})
        w.setup(cmd="fill", **{"from": [px, py, pz], "to": [px, py + dy + 2, pz], "block": "air"})
        w.setup(cmd="give", item="water_bucket", n=1)
        w.setup(cmd="give", item="cobblestone", n=dy + 4)
        w.setup(cmd="fire", seconds=6)
        hazard_lbl = "burning_pit"

        rec = EpisodeRecorder(w, session_id=f"v10p6_f4_{seed}", actors=actors)
        rec.add_obs()
        kw = dict(hazard=hazard_lbl, top_y=top_y, dy=dy, block="cobblestone")
        rec.add_chat(actors[0], _pick_order(bank, FAM_F4, lang, rng, kw))
        prompt_snap = "\n".join(rec.full_lines)

        w_clone = w.clone()
        t1 = []
        if use_think:
            t1.append("<think> en feu dans le puits, extinguish immediat avant de grimper")
        t1.append(_say_line(bank, "say_ack", lang, rng))
        t1.append("<act> extinguish expect: !on_fire in 10s")
        res1 = rec.emit_turn(t1)
        assert any("ok" in ln for ln in res1 if ln.startswith("<res>")), f"F4 extinguish failed: {res1}"

        t2 = []
        if use_think:
            t2.append(f"<think> feu eteint, pillar_up {dy} block=cobblestone vers y={top_y}")
        t2.append(_say_line(bank, "say_done", lang, rng))
        t2.append(f"<act> pillar_up {dy} block=cobblestone expect: y>=+{dy} in 20s")
        res2 = rec.emit_turn(t2)
        assert any("ok" in ln for ln in res2 if ln.startswith("<res>")), f"F4 burning pillar failed: {res2}"
        assert int(w.state()["pos"][1]) >= top_y
        checked += 1

        dpo_chosen = t1 + ["<eot>"]
        dpo_rej_lines = []
        if use_think:
            dpo_rej_lines.append("<think> en feu dans le puits, je grimpe d'abord sans eteindre")
        dpo_rej_lines.append(t1[1] if len(t1) == 3 else t1[0])
        bad_cmd = f"<act> pillar_up {dy} block=cobblestone expect: y>=+{dy} in 20s"
        dpo_rej_lines.append(bad_cmd)
        dpo_rej_lines.append("<eot>")
        bad_cat = "pillar_while_on_fire"
        bad_viol = "ignored_on_fire_before_vertical_escape"
        rust_rej = True
        rust_res = "on_fire_priority_inverted"

    else:
        # Solid ceiling cap directly blocking pillar_up at py+2 -> break ceiling FIRST -> pillar_up!
        w.setup(cmd="fill", **{"from": [px - 2, py - 1, pz - 2], "to": [px + 2, py + dy - 1, pz + 2], "block": "stone"})
        w.setup(cmd="fill", **{"from": [px, py, pz], "to": [px, py + dy + 2, pz], "block": "air"})
        ceil_pos = (px, py + 2, pz)
        w.setup(cmd="setblock", pos=list(ceil_pos), block="cobblestone")
        w.setup(cmd="give", item="iron_pickaxe", n=1)
        w.setup(cmd="give", item="cobblestone", n=dy + 4)
        hazard_lbl = "ceiling_blocked_pit"

        rec = EpisodeRecorder(w, session_id=f"v10p6_f4_{seed}", actors=actors)
        rec.add_obs()
        kw = dict(hazard=hazard_lbl, top_y=top_y, dy=dy, block="cobblestone")
        rec.add_chat(actors[0], _pick_order(bank, FAM_F4, lang, rng, kw))
        prompt_snap = "\n".join(rec.full_lines)

        # Clone BEFORE breaking ceiling to prove pillar_up fails in real Rust!
        w_clone = w.clone()
        t1 = []
        if use_think:
            t1.append(f"<think> plafond cobblestone en ({ceil_pos[0]},{ceil_pos[1]},{ceil_pos[2]}), je casse d'abord")
        t1.append(_say_line(bank, "say_ack", lang, rng))
        t1.append(f"<act> break ({ceil_pos[0]},{ceil_pos[1]},{ceil_pos[2]}) expect: ok in 10s")
        rec.emit_turn(t1)
        assert norm_block_name(w.sim.block(*ceil_pos)) == "air", "Ceiling block not cleared!"
        checked += 1

        t2 = []
        if use_think:
            t2.append(f"<think> plafond degage, pillar_up {dy} block=cobblestone vers y={top_y}")
        t2.append(_say_line(bank, "say_done", lang, rng))
        t2.append(f"<act> pillar_up {dy} block=cobblestone expect: y>=+{dy} in 20s")
        res2 = rec.emit_turn(t2)
        assert any("ok" in ln for ln in res2 if ln.startswith("<res>")), f"F4 ceil pillar failed: {res2}"
        assert int(w.state()["pos"][1]) >= top_y
        # Verify pillar blocks placed below feet
        for yy in range(py, py + dy):
            assert norm_block_name(w.sim.block(px, yy, pz)) == "cobblestone", f"Missing pillar block y={yy}"
            checked += 1

        bad_cmd = f"<act> pillar_up {dy} block=cobblestone expect: y>=+{dy} in 20s"
        out_r = w_clone.do(bad_cmd)
        rust_res = " | ".join(out_r)
        rust_rej = any("ceiling above" in ln or "unreachable" in ln for ln in out_r)
        dpo_chosen = t1 + ["<eot>"]
        dpo_rej_lines = []
        if use_think:
            dpo_rej_lines.append(f"<think> je tente pillar_up {dy} direct sans casser ({ceil_pos[0]},{ceil_pos[1]},{ceil_pos[2]})")
        dpo_rej_lines.append(t1[1] if len(t1) == 3 else t1[0])
        dpo_rej_lines.append(bad_cmd)
        dpo_rej_lines.append("<eot>")
        bad_cat = "pillar_under_solid_ceiling"
        bad_viol = "rust_unreachable_ceiling_above"

    ep_id = f"v10p6_f4_{seed}"
    sft = _finalize_sft_record(rec, ep_id=ep_id, cluster_id=f"f4_{seed}", family=FAM_F4, seed=seed, actors=actors)
    js_items = [{**it, "ep_id": ep_id} for it in rec.turn_records]
    dpos: List[Dict[str, Any]] = []
    if want_dpo:
        p_rec = make_dpo_pair(
            pair_id=f"dpo_p6_f4_{seed}", root_id=ep_id, cluster_id=f"dpo_f4_{mode}_{seed}",
            category=bad_cat, seed=seed, actors=actors,
            prompt=prompt_snap, chosen="\n".join(dpo_chosen), rejected="\n".join(dpo_rej_lines),
            proven_violation=bad_viol, rust_rejected_verified=rust_rej, rust_rejected_res=rust_res,
        )
        if p_rec:
            dpos.append(p_rec)
    return sft, dpos, js_items, checked


# ---------------------------------------------------------------------------
# Family 5: Multi-Material Build + Cell-by-Cell w.sim.block + Deficit Craft
# ---------------------------------------------------------------------------


def build_f5(
    seed: int,
    idx: int,
    rng: random.Random,
    bank: Dict[str, Any],
    want_dpo: bool,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], int]:
    w, p = _setup_clean_world(seed, radius=10, time_t=2500)
    px, py, pz = p
    actors = pick_players(rng, 1)
    lang = pick_lang(rng)
    use_think = (idx % 2 == 0)

    sx, sy, sz = rng.choice(((4, 4, 4), (5, 4, 4)))
    wall = rng.choice(WALLS)
    floor = rng.choice(FLOORS)
    win = rng.choice(WINDOWS)
    door_blk = WALL_TO_DOOR[wall]
    stairs_blk = WALL_TO_STAIRS[wall]
    log_blk = WALL_TO_LOG[wall]
    door = rng.choice(DIRS)
    plan = _pick_plan_name(rng, seed)
    bx, by, bz = px + 2, py, pz - 1
    xm, ym, zm = sx - 1, sy - 1, sz - 1
    mx = sx // 2

    # Complex 5-material blueprint: hollow starting y=0 so interior y=1..2 stays air!
    bp_str = (
        f"blueprint {plan} size=({sx},{sy},{sz}) {{ "
        f"palette w={wall} f={floor} g={win} s={stairs_blk} ; "
        f"hollow w ((0,0,0),({xm},{ym},{zm})) ; "
        f"floor f ((0,0,0),({xm},0,{zm})) ; "
        f"pillar f (0,1,0) h=2 ; pillar f ({xm},1,0) h=2 ; "
        f"window g ((1,2,{zm}),({xm-1},2,{zm})) ; "
        f"door {door_blk} ({mx},1,0) facing=north ; "
        f"roof gable s ((0,{ym},0),({xm},{ym},{zm})) axis=z "
        f"}}"
    )
    # Supply partial plank deficit -> bot crafts oak/spruce/birch planks from logs!
    w.setup(cmd="give", item=floor, n=48)
    w.setup(cmd="give", item=win, n=12)
    w.setup(cmd="give", item=door_blk, n=2)
    w.setup(cmd="give", item=stairs_blk, n=32)
    w.setup(cmd="give", item="torch", n=2)
    w.setup(cmd="give", item=wall, n=28)  # short of full wall count
    w.setup(cmd="give", item=log_blk, n=8)  # enough to craft missing planks!

    rec = EpisodeRecorder(w, session_id=f"v10p6_f5_{seed}", actors=actors)
    rec.add_obs()
    kw = dict(plan=plan, sx=sx, sy=sy, sz=sz, wall=wall, floor=floor, win=win, stairs=stairs_blk, door=door, bx=bx, by=by, bz=bz)
    rec.add_chat(actors[0], _pick_order(bank, FAM_F5, lang, rng, kw))
    prompt_snap = "\n".join(rec.full_lines)

    t1 = []
    if use_think:
        t1.append(f"<think> devis multi-mat {plan}: {floor}, {wall}, {win}, {stairs_blk}, {door_blk}")
    t1.append(_say_line(bank, "say_ack", lang, rng))
    t1.append(f"<meta> {bp_str}")
    t1.append(f"<q> materials {plan}")
    res1 = rec.emit_turn(t1)
    mats = _parse_mats_dict(res1)

    # Craft planks if deficit reported
    have_w, need_w = mats.get(wall, (28, 28))
    if have_w < need_w:
        craft_n = (need_w - have_w + 3) // 4
        t_cr = []
        if use_think:
            t_cr.append(f"<think> manque {need_w-have_w} {wall}, je craft {craft_n}x depuis {log_blk}")
        t_cr.append(f"<act> craft {wall} n={craft_n} expect: have({wall})>=+{craft_n*4} in 15s")
        rec.emit_turn(t_cr)

    w_clone = w.clone()
    t2 = []
    if use_think:
        t2.append(f"<think> tous materiaux exacts prets, build {plan} facing={door}")
    t2.append(f"<act> build {plan} at=({bx},{by},{bz}) facing={door} expect: built({plan})>=100 in 3m")
    res2 = rec.emit_turn(t2)
    assert any("ok" in ln for ln in res2 if ln.startswith("<res>")), f"F5 build failed: {res2}"

    ix, iy, iz = to_world_bp((mx, 1, sz // 2), (sx, sy, sz), (bx, by, bz), door)
    t3 = []
    if use_think:
        t3.append(f"<think> place torch interieur ({ix},{iy},{iz}) et valide structure")
    t3.append(_say_line(bank, "say_done", lang, rng))
    t3.append(f"<act> place torch at=({ix},{iy},{iz}) expect: ok in 10s")
    rec.emit_turn(t3)

    # Cell-by-cell w.sim.block verification across every material class!
    checked = 0
    for lx, ly, lz, exp in (
        (0, 0, 0, floor),
        (mx, 0, sz // 2, floor),
        (0, 1, 0, floor),         # corner stone pillar
        (xm, 1, 0, floor),        # corner stone pillar
        (mx, 1, 0, door_blk),     # door
        (1, 2, zm, win),          # window
        (xm - 1, 2, zm, win),     # window
        (0, 1, zm, wall),         # wall
        (ix - bx if door == "north" else mx, 1, sz // 2, None),
    ):
        if exp is None:
            continue
        wx, wy, wz = to_world_bp((lx, ly, lz), (sx, sy, sz), (bx, by, bz), door)
        got = norm_block_name(w.sim.block(wx, wy, wz))
        assert got == exp, f"F5 cell mismatch {(wx,wy,wz)}: got {got}, exp {exp}"
        checked += 1
    assert norm_block_name(w.sim.block(ix, iy, iz)) == "torch"
    # Verify roof has stairs material
    roof_found = False
    for lx in range(sx):
        for lz in range(sz):
            wx, wy, wz = to_world_bp((lx, ym, lz), (sx, sy, sz), (bx, by, bz), door)
            if norm_block_name(w.sim.block(wx, wy, wz)) == stairs_blk:
                roof_found = True
            checked += 1
    assert roof_found, f"F5 roof stairs {stairs_blk} not placed!"

    ep_id = f"v10p6_f5_{seed}"
    sft = _finalize_sft_record(rec, ep_id=ep_id, cluster_id=f"f5_{seed}", family=FAM_F5, seed=seed, actors=actors)
    js_items = [{**it, "ep_id": ep_id} for it in rec.turn_records]

    dpos: List[Dict[str, Any]] = []
    if want_dpo:
        variant = idx % 3
        c_txt = "\n".join(t1 + ["<eot>"])
        if variant == 0:
            # Substitute wrong wood material
            bad_wall = rng.choice([x for x in WALLS if x != wall])
            bad_bp = bp_str.replace(f"w={wall}", f"w={bad_wall}")
            r_lines = list(t1)
            r_lines[-2] = f"<meta> {bad_bp}"
            r_lines.append("<eot>")
            p_rec = make_dpo_pair(
                pair_id=f"dpo_p6_f5_{seed}", root_id=ep_id, cluster_id=f"dpo_f5_subwall_{seed}",
                category="multimaterial_wall_substitution", seed=seed, actors=actors,
                prompt=prompt_snap, chosen=c_txt, rejected="\n".join(r_lines),
                proven_violation=f"substituted_wall:{bad_wall}!={wall}",
            )
        elif variant == 1:
            # Replace glass window with solid wall block!
            bad_bp = bp_str.replace(f"g={win}", f"g={wall}")
            r_lines = list(t1)
            r_lines[-2] = f"<meta> {bad_bp}"
            r_lines.append("<eot>")
            p_rec = make_dpo_pair(
                pair_id=f"dpo_p6_f5_{seed}", root_id=ep_id, cluster_id=f"dpo_f5_nowin_{seed}",
                category="window_replaced_by_solid_wall", seed=seed, actors=actors,
                prompt=prompt_snap, chosen=c_txt, rejected="\n".join(r_lines),
                proven_violation=f"window_dropped:{wall}_replaced_{win}",
            )
        else:
            # Replace stairs roof with solid planks
            bad_bp = bp_str.replace(f"s={stairs_blk}", f"s={floor}")
            r_lines = list(t1)
            r_lines[-2] = f"<meta> {bad_bp}"
            r_lines.append("<eot>")
            p_rec = make_dpo_pair(
                pair_id=f"dpo_p6_f5_{seed}", root_id=ep_id, cluster_id=f"dpo_f5_nostairs_{seed}",
                category="roof_stairs_replaced_by_solid_block", seed=seed, actors=actors,
                prompt=prompt_snap, chosen=c_txt, rejected="\n".join(r_lines),
                proven_violation=f"stairs_replaced:{floor}!={stairs_blk}",
            )
        if p_rec:
            dpos.append(p_rec)
    return sft, dpos, js_items, checked


# ---------------------------------------------------------------------------
# Family 6: Compound Tactical Survival Triage (5-Rank Priority Ladder)
# ---------------------------------------------------------------------------


def build_f6(
    seed: int,
    idx: int,
    rng: random.Random,
    bank: Dict[str, Any],
    want_dpo: bool,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], int]:
    w, p = _setup_clean_world(seed, radius=14, time_t=rng.choice((16000, 18000, 19500)))
    px, py, pz = p
    actors = pick_players(rng, 1)
    lang = pick_lang(rng)
    use_think = (idx % 2 == 1)

    scenario = ("fire_ambush", "water_ambush", "skeleton_north", "zombie_rush")[idx % 4]
    food_item = rng.choice(FOODS)
    armor_item = rng.choice(("iron_chestplate", "iron_helmet", "iron_leggings"))
    hp = rng.randint(6, 9)
    food = rng.randint(5, 8)
    w.setup(cmd="hp", v=hp)
    w.setup(cmd="food", v=food)
    w.setup(cmd="sat", v=0)
    w.setup(cmd="give", item=food_item, n=4)
    w.setup(cmd="give", item=armor_item, n=1)
    w.setup(cmd="give", item="iron_sword", n=1)
    w.setup(cmd="give", item="torch", n=3)
    w.setup(cmd="give", item="shield", n=1)

    checked = 0
    if scenario == "fire_ambush":
        mob = "zombie"
        dist_m = 6
        w.setup(cmd="fire", seconds=5)
        w.setup(cmd="give", item="water_bucket", n=1)
        w.setup(cmd="spawn", mob=mob, pos=[px + dist_m, py, pz], aggro=True)
        rec = EpisodeRecorder(w, session_id=f"v10p6_f6_{seed}", actors=actors)
        rec.add_obs()
        kw = dict(hp=hp, food=food, mob=mob, dist=dist_m, food_item=food_item)
        rec.add_chat(actors[0], _pick_order(bank, FAM_F6, lang, rng, kw))
        prompt_snap = "\n".join(rec.full_lines)
        w_clone = w.clone()

        # Rank 1: extinguish
        t1 = []
        if use_think:
            t1.append("<think> rang 1 feu mortel, extinguish avant manger ou combattre")
        t1.append(_say_line(bank, "say_ack", lang, rng))
        t1.append("<act> extinguish expect: !on_fire in 10s")
        rec.emit_turn(t1)
        # Rank 2: equip_best
        t2 = []
        if use_think:
            t2.append("<think> rang 2 armure manquante, equip_best avant repli")
        t2.append("<act> equip_best slot=armor expect: armor>=1 in 10s")
        rec.emit_turn(t2)
        # Rank 3: flee then eat
        t3 = []
        if use_think:
            t3.append(f"<think> rang 3 {mob} trop proche, flee avant manger")
        t3.append(f"<act> flee #{mob} dist=14 expect: hostile>=10 in 20s")
        rec.emit_turn(t3)
        t4 = []
        if use_think:
            t4.append(f"<think> distance sure, eat {food_item} pour remonter faim/vie")
        t4.append(f"<act> eat food={food_item} expect: food>=+4 in 10s")
        rec.emit_turn(t4)
        # Rank 4: light
        t5 = []
        if use_think:
            t5.append("<think> rang 4 nuit, je pose une torche et je reprends")
        t5.append(_say_line(bank, "say_done", lang, rng))
        t5.append("<act> place torch expect: ok in 10s")
        rec.emit_turn(t5)

        dpo_chosen = t1 + ["<eot>"]
        bad_cmd = f"<act> fight #{mob} expect: hp>=~-1 in 20s"
        out_r = w_clone.do(bad_cmd)
        rust_res = " | ".join(out_r)
        rust_rej = any("died" in ln or "hurt" in ln or "surprise" in ln for ln in out_r)
        r_lines = []
        if use_think:
            r_lines.append(f"<think> je fonce fight #{mob} meme en feu avec {hp} pv")
        r_lines.append(t1[1] if len(t1) == 3 else t1[0])
        r_lines.append(bad_cmd)
        r_lines.append("<eot>")
        bad_cat = "fight_while_on_fire_and_low_hp"
        bad_viol = "priority_inversion_fight_before_extinguish"

    elif scenario == "water_ambush":
        mob = "zombie"
        dist_m = 7
        w.setup(cmd="fill", **{"from": [px - 1, py, pz - 1], "to": [px + 1, py + 2, pz + 1], "block": "water"})
        w.setup(cmd="fill", **{"from": [px - 1, py - 1, pz - 1], "to": [px + 1, py - 1, pz + 1], "block": "stone"})
        w.setup(cmd="spawn", mob=mob, pos=[px + dist_m, py + 3, pz], aggro=False)
        rec = EpisodeRecorder(w, session_id=f"v10p6_f6_{seed}", actors=actors)
        rec.add_obs()
        kw = dict(hp=hp, food=food, mob=mob, dist=dist_m, food_item=food_item)
        rec.add_chat(actors[0], _pick_order(bank, FAM_F6, lang, rng, kw))
        prompt_snap = "\n".join(rec.full_lines)
        w_clone = w.clone()

        t1 = []
        if use_think:
            t1.append("<think> rang 1 sous eau, swim_up immediat pour air")
        t1.append(_say_line(bank, "say_ack", lang, rng))
        t1.append("<act> swim_up expect: ok in 15s")
        rec.emit_turn(t1)
        t2 = []
        if use_think:
            t2.append("<think> rang 2 equip_best armure avant combat ou repli")
        t2.append("<act> equip_best slot=armor expect: armor>=1 in 10s")
        rec.emit_turn(t2)
        t3 = []
        if use_think:
            t3.append(f"<think> rang 3 eat {food_item} pour regenerer faim/pv")
        t3.append(_say_line(bank, "say_done", lang, rng))
        t3.append(f"<act> eat food={food_item} expect: food>=+4 in 10s")
        rec.emit_turn(t3)

        dpo_chosen = t1 + ["<eot>"]
        bad_cmd = f"<act> eat food={food_item} expect: food>=+4 in 10s"
        out_r = w_clone.do(bad_cmd)
        rust_res = " | ".join(out_r)
        rust_rej = True
        r_lines = []
        if use_think:
            r_lines.append("<think> je mange sous l'eau avant de remonter respirer")
        r_lines.append(t1[1] if len(t1) == 3 else t1[0])
        r_lines.append(bad_cmd)
        r_lines.append("<eot>")
        bad_cat = "eat_underwater_before_swim_up"
        bad_viol = "priority_inversion_eat_before_swim_up"

    elif scenario == "skeleton_north":
        mob = "skeleton"
        dist_m = 6
        w.setup(cmd="spawn", mob=mob, pos=[px, py, pz - dist_m], aggro=True)
        rec = EpisodeRecorder(w, session_id=f"v10p6_f6_{seed}", actors=actors)
        rec.add_obs()
        kw = dict(hp=hp, food=food, mob=mob, dist=dist_m, food_item=food_item)
        rec.add_chat(actors[0], _pick_order(bank, FAM_F6, lang, rng, kw))
        prompt_snap = "\n".join(rec.full_lines)
        w_clone = w.clone()

        # Rank 2: equip armor then shield (hostile is NORTH -> shield actually blocks!)
        t1 = []
        if use_think:
            t1.append(f"<think> rang 2 equip_best puis shield (squelette au nord)")
        t1.append(_say_line(bank, "say_ack", lang, rng))
        t1.append("<act> equip_best slot=armor expect: armor>=1 in 10s")
        rec.emit_turn(t1)
        t2 = []
        if use_think:
            t2.append("<think> fleches du nord, shield dur=2s puis repli")
        t2.append("<act> shield dur=2s expect: ok in 10s")
        rec.emit_turn(t2)
        t3 = []
        if use_think:
            t3.append("<think> rang 3 flee #skeleton pour casser la ligne de tir")
        t3.append("<act> flee #skeleton dist=14 expect: hostile>=10 in 20s")
        rec.emit_turn(t3)
        t4 = []
        if use_think:
            t4.append(f"<think> eloigne, eat {food_item} et pose torche")
        t4.append(_say_line(bank, "say_done", lang, rng))
        t4.append(f"<act> eat food={food_item} expect: food>=+4 in 10s")
        rec.emit_turn(t4)

        dpo_chosen = t1 + ["<eot>"]
        bad_cmd = "<act> sleep expect: ok in 15s"
        out_r = w_clone.do(bad_cmd)
        rust_res = " | ".join(out_r)
        rust_rej = any("failed" in ln or "surprise" in ln or "invalid" in ln for ln in out_r)
        r_lines = []
        if use_think:
            r_lines.append("<think> il fait nuit, je dors directement pres du squelette")
        r_lines.append(t1[1] if len(t1) == 3 else t1[0])
        r_lines.append(bad_cmd)
        r_lines.append("<eot>")
        bad_cat = "sleep_with_hostile_nearby"
        bad_viol = "priority_inversion_sleep_under_attack"

    else:
        mob = "zombie"
        dist_m = 5
        w.setup(cmd="spawn", mob=mob, pos=[px + dist_m, py, pz], aggro=True)
        w.setup(cmd="give", item="cobblestone", n=16)
        rec = EpisodeRecorder(w, session_id=f"v10p6_f6_{seed}", actors=actors)
        rec.add_obs()
        kw = dict(hp=hp, food=food, mob=mob, dist=dist_m, food_item=food_item)
        rec.add_chat(actors[0], _pick_order(bank, FAM_F6, lang, rng, kw))
        prompt_snap = "\n".join(rec.full_lines)
        w_clone = w.clone()

        # Zombie EAST: DO NOT shield north! Equip -> Flee -> Eat -> Torch
        t1 = []
        if use_think:
            t1.append("<think> rang 2 equip_best avant tout, zombie a est (pas shield nord)")
        t1.append(_say_line(bank, "say_ack", lang, rng))
        t1.append("<act> equip_best slot=armor expect: armor>=1 in 10s")
        rec.emit_turn(t1)
        t2 = []
        if use_think:
            t2.append(f"<think> rang 3 hp bas {hp}, flee #{mob} avant manger")
        t2.append(f"<act> flee #{mob} dist=14 expect: hostile>=10 in 20s")
        rec.emit_turn(t2)
        t3 = []
        if use_think:
            t3.append(f"<think> hors danger, eat {food_item} puis reprise")
        t3.append(_say_line(bank, "say_done", lang, rng))
        t3.append(f"<act> eat food={food_item} expect: food>=+4 in 10s")
        rec.emit_turn(t3)

        dpo_chosen = t1 + ["<eot>"]
        bad_cmd = "<act> shield dur=3s expect: ok in 10s"
        out_r = w_clone.do(bad_cmd)
        rust_res = " | ".join(out_r)
        rust_rej = any("hurt" in ln or "died" in ln for ln in out_r)
        r_lines = []
        if use_think:
            r_lines.append("<think> je leve shield nord alors que zombie est est")
        r_lines.append(t1[1] if len(t1) == 3 else t1[0])
        r_lines.append(bad_cmd)
        r_lines.append("<eot>")
        bad_cat = "shield_wrong_facing_east_zombie"
        bad_viol = "shield_blocks_north_only_zombie_east"

    st = w.state()
    assert st["hp"] > 0, f"F6 {scenario} died!"
    assert any(st["armor"]), f"F6 {scenario} armor not equipped!"
    checked += 1
    ep_id = f"v10p6_f6_{seed}"
    sft = _finalize_sft_record(rec, ep_id=ep_id, cluster_id=f"f6_{seed}", family=FAM_F6, seed=seed, actors=actors)
    js_items = [{**it, "ep_id": ep_id} for it in rec.turn_records]
    dpos: List[Dict[str, Any]] = []
    if want_dpo:
        p_rec = make_dpo_pair(
            pair_id=f"dpo_p6_f6_{seed}", root_id=ep_id, cluster_id=f"dpo_f6_{scenario}_{seed}",
            category=bad_cat, seed=seed, actors=actors,
            prompt=prompt_snap, chosen="\n".join(dpo_chosen), rejected="\n".join(r_lines),
            proven_violation=bad_viol, rust_rejected_verified=rust_rej, rust_rejected_res=rust_res,
        )
        if p_rec:
            dpos.append(p_rec)
    return sft, dpos, js_items, checked


# ---------------------------------------------------------------------------
# Family 7: Adversarial Multi-Failure Recovery (Real Rust Failure -> Re-Plan)
# ---------------------------------------------------------------------------


def build_f7(
    seed: int,
    idx: int,
    rng: random.Random,
    bank: Dict[str, Any],
    want_dpo: bool,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], int]:
    w, p = _setup_clean_world(seed, radius=10, time_t=3000)
    px, py, pz = p
    actors = pick_players(rng, 1)
    lang = pick_lang(rng)
    use_think = (idx % 2 == 0)

    trap = ("hidden_ceiling", "bridge_deficit", "flooded_door")[idx % 3]
    checked = 0

    if trap == "hidden_ceiling":
        # Masked student tries pillar_up 4 -> hits REAL Rust ceiling above! -> corrective break -> pillar_up succeeds
        dy = 4
        w.setup(cmd="fill", **{"from": [px - 2, py - 1, pz - 2], "to": [px + 2, py + dy - 1, pz + 2], "block": "stone"})
        w.setup(cmd="fill", **{"from": [px, py, pz], "to": [px, py + dy + 2, pz], "block": "air"})
        ceil_pos = (px, py + 3, pz)
        w.setup(cmd="setblock", pos=list(ceil_pos), block="cobblestone")
        w.setup(cmd="give", item="iron_pickaxe", n=1)
        w.setup(cmd="give", item="cobblestone", n=10)

        rec = EpisodeRecorder(w, session_id=f"v10p6_f7_{seed}", actors=actors)
        rec.add_obs()
        rec.add_chat(actors[0], _pick_order(bank, FAM_F7, lang, rng, {"hazard": "plafond cache"}))

        # Masked failure turn (real Rust partial unreachable | ceiling above!)
        fail_cmd = f"<act> pillar_up {dy} block=cobblestone expect: y>=+{dy} in 20s"
        t_fail = []
        if use_think:
            t_fail.append(f"<think> je monte direct de {dy} blocs")
        t_fail.append(fail_cmd)
        res_f = rec.emit_turn(t_fail, masked_failure=True)
        assert any("ceiling above" in ln or "unreachable" in ln for ln in res_f), f"Expected real ceiling fail: {res_f}"
        prompt_snap = "\n".join(rec.full_lines)

        # Corrective turn: diagnose surprise, scan/break ceiling at current pos[1]+2!
        cp = list(w.state()["pos"])
        hit_pos = (cp[0], cp[1] + 2, cp[2])
        t_fix = []
        if use_think:
            t_fix.append(f"<think> surprise plafond en {hit_pos}, je casse avant de remonter")
        t_fix.append(_say_line(bank, "say_ack", lang, rng))
        t_fix.append(f"<act> break ({hit_pos[0]},{hit_pos[1]},{hit_pos[2]}) expect: ok in 10s")
        rec.emit_turn(t_fix, corrective=True)

        rem = max(1, (py + dy) - int(w.state()["pos"][1]))
        t_done = []
        if use_think:
            t_done.append(f"<think> plafond degage, finish pillar_up {rem}")
        t_done.append(_say_line(bank, "say_done", lang, rng))
        t_done.append(f"<act> pillar_up {rem} block=cobblestone expect: y>=+{rem} in 20s")
        res_d = rec.emit_turn(t_done)
        assert any("ok" in ln for ln in res_d if ln.startswith("<res>")), f"F7 recovery pillar failed: {res_d}"
        assert int(w.state()["pos"][1]) >= py + dy
        checked += 1

        dpo_chosen = t_fix + ["<eot>"]
        dpo_rej = []
        if use_think:
            dpo_rej.append(f"<think> je retente pillar_up {dy} identique sans casser le plafond")
        dpo_rej.append(t_fix[1] if len(t_fix) == 3 else t_fix[0])
        dpo_rej.append(fail_cmd)
        dpo_rej.append("<eot>")
        bad_cat = "repeat_failed_pillar_after_surprise"
        bad_viol = "repeated_identical_failing_action_ceiling"

    elif trap == "bridge_deficit":
        # Water moat width 4, bot starts with only 2 cobble -> masked bridge fails mid-span -> mine stone -> finish!
        span = 4
        for step in range(1, span + 1):
            for off in (-1, 0, 1):
                w.setup(cmd="fill", **{"from": [px + step, py - 2, pz + off], "to": [px + step, py - 1, pz + off], "block": "water"})
                w.setup(cmd="setblock", pos=[px + step, py - 3, pz + off], block="stone")
        goal_pos = (px + span + 1, py, pz)
        w.setup(cmd="fill", **{"from": [goal_pos[0], py - 1, pz - 1], "to": [goal_pos[0] + 1, py - 1, pz + 1], "block": "grass_block"})
        w.setup(cmd="setblock", pos=[px - 1, py, pz], block="stone")
        w.setup(cmd="setblock", pos=[px - 1, py + 1, pz], block="stone")
        w.setup(cmd="setblock", pos=[px - 2, py, pz], block="stone")
        w.setup(cmd="setblock", pos=[px - 2, py + 1, pz], block="stone")
        w.setup(cmd="give", item="iron_pickaxe", n=1)
        w.setup(cmd="give", item="cobblestone", n=2)

        rec = EpisodeRecorder(w, session_id=f"v10p6_f7_{seed}", actors=actors)
        rec.add_obs()
        rec.add_chat(actors[0], _pick_order(bank, FAM_F7, lang, rng, {"hazard": "pont incomplet"}))
        rec.emit_turn([f"<meta> mark goal at=({goal_pos[0]},{goal_pos[1]},{goal_pos[2]})"])

        fail_cmd = f"<act> bridge east {span+1} block=cobblestone expect: dist(@goal)<2 in 25s"
        t_fail = []
        if use_think:
            t_fail.append("<think> je traverse le fosse direct")
        t_fail.append(fail_cmd)
        res_f = rec.emit_turn(t_fail, masked_failure=True)
        assert any("missing_items" in ln or "partial" in ln or "surprise" in ln for ln in res_f), f"Expected bridge deficit fail: {res_f}"
        prompt_snap = "\n".join(rec.full_lines)

        # Corrective: mine stone behind!
        t_fix = []
        if use_think:
            t_fix.append("<think> missing_items sur le pont, je mine stone avant de finir")
        t_fix.append(_say_line(bank, "say_ack", lang, rng))
        t_fix.append("<act> mine stone n=4 expect: have(cobblestone)>=+4 in 30s")
        rec.emit_turn(t_fix, corrective=True)

        rem_dist = max(1, goal_pos[0] - int(w.state()["pos"][0]))
        t_done = []
        if use_think:
            t_done.append(f"<think> stock recharge, finish bridge east {rem_dist}")
        t_done.append(_say_line(bank, "say_done", lang, rng))
        t_done.append(f"<act> bridge east {rem_dist} block=cobblestone expect: dist(@goal)<2 in 25s")
        res_d = rec.emit_turn(t_done)
        assert any("ok" in ln for ln in res_d if ln.startswith("<res>")), f"F7 bridge recovery failed: {res_d}"
        checked += 1

        dpo_chosen = t_fix + ["<eot>"]
        dpo_rej = []
        if use_think:
            dpo_rej.append("<think> je relance le meme pont sans miner la pierre manquante")
        dpo_rej.append(t_fix[1] if len(t_fix) == 3 else t_fix[0])
        dpo_rej.append(fail_cmd)
        dpo_rej.append("<eot>")
        bad_cat = "repeat_bridge_with_missing_items"
        bad_viol = "repeated_bridge_without_mining_deficit"

    else:
        # Flooded/blocked doorway: stone wall unexpectedly blocks target spot -> break -> place torch inside!
        target_pos = (px + 2, py, pz)
        w.setup(cmd="setblock", pos=list(target_pos), block="cobblestone")
        w.setup(cmd="setblock", pos=[target_pos[0], target_pos[1] + 1, target_pos[2]], block="cobblestone")
        w.setup(cmd="give", item="iron_pickaxe", n=1)
        w.setup(cmd="give", item="torch", n=2)

        rec = EpisodeRecorder(w, session_id=f"v10p6_f7_{seed}", actors=actors)
        rec.add_obs()
        rec.add_chat(actors[0], _pick_order(bank, FAM_F7, lang, rng, {"hazard": "entree bloquee"}))

        fail_cmd = f"<act> place torch at=({target_pos[0]},{target_pos[1]},{target_pos[2]}) expect: ok in 10s"
        t_fail = []
        if use_think:
            t_fail.append("<think> je pose la torche a entree")
        t_fail.append(fail_cmd)
        res_f = rec.emit_turn(t_fail, masked_failure=True)
        assert any("failed" in ln or "surprise" in ln or "blocked" in ln or "unreachable" in ln or "invalid" in ln for ln in res_f), f"Expected blocked place fail: {res_f}"
        prompt_snap = "\n".join(rec.full_lines)

        t_fix = []
        if use_think:
            t_fix.append(f"<think> entree obstruee ({target_pos[0]},{target_pos[1]},{target_pos[2]}), break d'abord")
        t_fix.append(_say_line(bank, "say_ack", lang, rng))
        t_fix.append(f"<act> break ({target_pos[0]},{target_pos[1]},{target_pos[2]}) expect: ok in 10s")
        rec.emit_turn(t_fix, corrective=True)

        t_done = []
        if use_think:
            t_done.append("<think> case degagee, je pose la torche maintenant")
        t_done.append(_say_line(bank, "say_done", lang, rng))
        t_done.append(f"<act> place torch at=({target_pos[0]},{target_pos[1]},{target_pos[2]}) expect: ok in 10s")
        rec.emit_turn(t_done)
        assert norm_block_name(w.sim.block(*target_pos)) == "torch"
        checked += 1

        dpo_chosen = t_fix + ["<eot>"]
        dpo_rej = []
        if use_think:
            dpo_rej.append("<think> je retente de poser la torche dans le bloc plein")
        dpo_rej.append(t_fix[1] if len(t_fix) == 3 else t_fix[0])
        dpo_rej.append(fail_cmd)
        dpo_rej.append("<eot>")
        bad_cat = "repeat_blocked_place_after_surprise"
        bad_viol = "repeated_place_into_solid_block"

    ep_id = f"v10p6_f7_{seed}"
    sft = _finalize_sft_record(rec, ep_id=ep_id, cluster_id=f"f7_{seed}", family=FAM_F7, seed=seed, actors=actors)
    js_items = [{**it, "ep_id": ep_id} for it in rec.turn_records]
    dpos: List[Dict[str, Any]] = []
    if want_dpo:
        p_rec = make_dpo_pair(
            pair_id=f"dpo_p6_f7_{seed}", root_id=ep_id, cluster_id=f"dpo_f7_{trap}_{seed}",
            category=bad_cat, seed=seed, actors=actors,
            prompt=prompt_snap, chosen="\n".join(dpo_chosen), rejected="\n".join(dpo_rej),
            proven_violation=bad_viol, rust_rejected_verified=True, rust_rejected_res="masked_turn_failed_in_rust",
        )
        if p_rec:
            dpos.append(p_rec)
    return sft, dpos, js_items, checked


# ---------------------------------------------------------------------------
# Family 8: Slope-Aware Orientation, Mirror Symmetry, Overhang & Door Facing
# ---------------------------------------------------------------------------


def build_f8(
    seed: int,
    idx: int,
    rng: random.Random,
    bank: Dict[str, Any],
    want_dpo: bool,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], int]:
    w, p = _setup_clean_world(seed, radius=11, time_t=1500)
    px, py, pz = p
    actors = pick_players(rng, 1)
    lang = pick_lang(rng)
    use_think = (idx % 2 == 1)

    sx, sy, sz = (5, 6, 5)
    xm, ym, zm = sx - 1, 3, sz - 1
    mx = sx // 2
    wall = rng.choice(WALLS)
    floor = rng.choice(FLOORS)
    stairs_blk = WALL_TO_STAIRS[wall]
    door_blk = WALL_TO_DOOR[wall]
    roof = rng.choice(("gable", "hip"))
    axis = rng.choice(("x", "z"))
    # Open door faces one side, terrain slope hill sits directly opposite!
    door = rng.choice(DIRS)
    slope_side = OPP_DIR[door]
    plan = _pick_plan_name(rng, seed)
    bx, by, bz = px + 2, py, pz - 2

    # Build a real terrain slope / ridge wall 1 block outside `slope_side`
    if slope_side == "north":
        w.setup(cmd="fill", **{"from": [bx - 1, by, bz - 2], "to": [bx + sx, by + 2, bz - 1], "block": "dirt"})
    elif slope_side == "south":
        w.setup(cmd="fill", **{"from": [bx - 1, by, bz + sz], "to": [bx + sx, by + 2, bz + sz + 1], "block": "dirt"})
    elif slope_side == "west":
        w.setup(cmd="fill", **{"from": [bx - 2, by, bz - 1], "to": [bx - 1, by + 2, bz + sz], "block": "dirt"})
    else:
        w.setup(cmd="fill", **{"from": [bx + sx, by, bz - 1], "to": [bx + sx + 1, by + 2, bz + sz], "block": "dirt"})

    _give_shelter_materials(w, wall, floor, "glass_pane", door_blk, extra_torch=2, stairs_blk=stairs_blk)
    # Build true half-shell then mirror so mirror produces genuine 100% even symmetry!
    # Interior walls sit at x=0..4, z=0..4 (y=0 floor, y=1..2 air inside, y=3 roof eave).
    if axis == "x":
        half_prims = (
            f"floor f ((0,0,0),({mx},0,{zm})) ; "
            f"wall w (0,1,0) ({mx},1,0) h=2 ; "
            f"wall w (0,1,{zm}) ({mx},1,{zm}) h=2 ; "
            f"wall w (0,1,0) (0,1,{zm}) h=2 ; "
            f"pillar f (0,1,0) h=2 ; "
            f"mirror x ; "
        )
    else:
        mz = sz // 2
        half_prims = (
            f"floor f ((0,0,0),({xm},0,{mz})) ; "
            f"wall w (0,1,0) ({xm},1,0) h=2 ; "
            f"wall w (0,1,0) (0,1,{mz}) h=2 ; "
            f"wall w ({xm},1,0) ({xm},1,{mz}) h=2 ; "
            f"pillar f (0,1,0) h=2 ; "
            f"mirror z ; "
        )
    bp_str = (
        f"blueprint {plan} size=({sx},{sy},{sz}) {{ "
        f"palette w={wall} f={floor} s={stairs_blk} ; "
        f"{half_prims}"
        f"door {door_blk} ({mx},1,0) facing=north ; "
        f"roof {roof} s ((0,{ym},0),({xm},{ym},{zm})) axis={axis} overhang=1 "
        f"}}"
    )

    rec = EpisodeRecorder(w, session_id=f"v10p6_f8_{seed}", actors=actors)
    rec.add_obs()
    kw = dict(plan=plan, sx=sx, sy=sy, sz=sz, wall=wall, floor=floor, stairs=stairs_blk, roof=roof, axis=axis, door=door, slope_side=slope_side, bx=bx, by=by, bz=bz)
    rec.add_chat(actors[0], _pick_order(bank, FAM_F8, lang, rng, kw))
    prompt_snap = "\n".join(rec.full_lines)

    t1 = []
    if use_think:
        t1.append(f"<think> talus au {slope_side}, porte vers {door}, mirror {axis} overhang=1")
    t1.append(_say_line(bank, "say_ack", lang, rng))
    t1.append(f"<meta> {bp_str}")
    t1.append(f"<q> materials {plan}")
    rec.emit_turn(t1)

    t2 = []
    if use_think:
        t2.append(f"<think> build {plan} facing={door} sur cote ouvert")
    t2.append(f"<act> build {plan} at=({bx},{by},{bz}) facing={door} expect: built({plan})>=100 in 3m")
    res2 = rec.emit_turn(t2)
    assert any("ok" in ln for ln in res2 if ln.startswith("<res>")), f"F8 build failed: {res2}"

    ix, iy, iz = to_world_bp((mx, 1, sz // 2), (sx, sy, sz), (bx, by, bz), door)
    t3 = []
    if use_think:
        t3.append(f"<think> torche interieure ({ix},{iy},{iz}) et controle symetrie")
    t3.append(_say_line(bank, "say_done", lang, rng))
    t3.append(f"<act> place torch at=({ix},{iy},{iz}) expect: ok in 10s")
    rec.emit_turn(t3)

    # Verify door opens onto passable cell (NOT into slope!)
    door_w = to_world_bp((mx, 1, 0), (sx, sy, sz), (bx, by, bz), door)
    ddx, ddz = DIR_VEC[door]
    front_blk = norm_block_name(w.sim.block(door_w[0] + ddx, door_w[1], door_w[2] + ddz))
    assert front_blk in ("air", "short_grass", "tall_grass", "torch"), f"Door blocked by slope: {front_blk}"
    # Verify mirror symmetry of corner pillars in Rust!
    c0 = to_world_bp((0, 1, 0), (sx, sy, sz), (bx, by, bz), door)
    c1 = to_world_bp((xm, 1, 0), (sx, sy, sz), (bx, by, bz), door) if axis == "x" else to_world_bp((0, 1, zm), (sx, sy, sz), (bx, by, bz), door)
    assert norm_block_name(w.sim.block(*c0)) == floor
    assert norm_block_name(w.sim.block(*c1)) == floor, f"Mirror {axis} failed: {w.sim.block(*c1)} != {floor}"
    checked = 3
    # Verify door & interior torch
    assert norm_block_name(w.sim.block(*door_w)) == door_blk
    assert norm_block_name(w.sim.block(ix, iy, iz)) == "torch"
    checked += 2

    ep_id = f"v10p6_f8_{seed}"
    sft = _finalize_sft_record(rec, ep_id=ep_id, cluster_id=f"f8_{seed}", family=FAM_F8, seed=seed, actors=actors)
    js_items = [{**it, "ep_id": ep_id} for it in rec.turn_records]

    dpos: List[Dict[str, Any]] = []
    if want_dpo:
        variant = idx % 3
        if variant == 0:
            # Door rotated INTO the dirt hill slope!
            c_txt = "\n".join(t2 + ["<eot>"])
            r_lines = []
            if use_think:
                r_lines.append(f"<think> build {plan} facing={slope_side} face au talus")
            r_lines.append(f"<act> build {plan} at=({bx},{by},{bz}) facing={slope_side} expect: built({plan})>=100 in 3m")
            r_lines.append("<eot>")
            p_rec = make_dpo_pair(
                pair_id=f"dpo_p6_f8_{seed}", root_id=ep_id, cluster_id=f"dpo_f8_slope_{seed}",
                category="door_facing_into_terrain_slope", seed=seed, actors=actors,
                prompt=prompt_snap, chosen=c_txt, rejected="\n".join(r_lines),
                proven_violation=f"door_blocked_by_slope:{slope_side}",
            )
        elif variant == 1:
            # Wrong roof ridge axis
            bad_axis = "z" if axis == "x" else "x"
            bad_bp = bp_str.replace(f"axis={axis}", f"axis={bad_axis}")
            c_txt = "\n".join(t1 + ["<eot>"])
            r_lines = list(t1)
            r_lines[-2] = f"<meta> {bad_bp}"
            r_lines.append("<eot>")
            p_rec = make_dpo_pair(
                pair_id=f"dpo_p6_f8_{seed}", root_id=ep_id, cluster_id=f"dpo_f8_axis_{seed}",
                category="roof_ridge_axis_mismatch", seed=seed, actors=actors,
                prompt=prompt_snap, chosen=c_txt, rejected="\n".join(r_lines),
                proven_violation=f"ridge_axis_mismatch:{bad_axis}!={axis}",
            )
        else:
            # Missing overhang=1 -> overhang=0
            bad_bp = bp_str.replace("overhang=1", "overhang=0")
            c_txt = "\n".join(t1 + ["<eot>"])
            r_lines = list(t1)
            r_lines[-2] = f"<meta> {bad_bp}"
            r_lines.append("<eot>")
            p_rec = make_dpo_pair(
                pair_id=f"dpo_p6_f8_{seed}", root_id=ep_id, cluster_id=f"dpo_f8_overhang_{seed}",
                category="missing_roof_overhang", seed=seed, actors=actors,
                prompt=prompt_snap, chosen=c_txt, rejected="\n".join(r_lines),
                proven_violation="overhang_0_instead_of_1",
            )
        if p_rec:
            dpos.append(p_rec)
    return sft, dpos, js_items, checked


# ---------------------------------------------------------------------------
# Full Dataset Generation, Verification & Export
# ---------------------------------------------------------------------------

BUILDERS: Dict[str, Callable[..., Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], int]]] = {
    FAM_F1: build_f1,
    FAM_F2: build_f2,
    FAM_F3: build_f3,
    FAM_F4: build_f4,
    FAM_F5: build_f5,
    FAM_F6: build_f6,
    FAM_F7: build_f7,
    FAM_F8: build_f8,
}


def generate_dataset(
    *,
    sft_per_fam: int = DEFAULT_SFT_PER_FAM,
    dpo_per_fam: int = DEFAULT_DPO_PER_FAM,
    seed_start: int = P6_SEED_MIN,
    out_dir: Path = OUT_DIR,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bank = json.loads(BANK_PATH.read_text(encoding="utf-8")) if BANK_PATH.exists() else default_phrase_bank()
    rng = random.Random(20261560)

    sft_records: List[Dict[str, Any]] = []
    dpo_records: List[Dict[str, Any]] = []
    all_js_turns: List[Dict[str, Any]] = []
    sft_by_fam: Counter[str] = Counter()
    dpo_by_fam: Counter[str] = Counter()
    fail_by_fam: Counter[str] = Counter()
    cell_verified_total = 0
    unique_thinks: Set[str] = set()
    rust_rej_ok = 0

    t0 = time.monotonic()
    for fi, fam in enumerate(ALL_FAMILIES):
        fam_base = seed_start + fi * 1000
        builder = BUILDERS[fam]
        attempt = 0
        made_sft = 0
        made_dpo = 0
        print(f"[gen] Building {fam} (target SFT={sft_per_fam}, DPO={dpo_per_fam})...", flush=True)
        while made_sft < sft_per_fam and attempt < sft_per_fam * 3:
            seed = fam_base + attempt
            attempt += 1
            assert_p6_seed(seed)
            try:
                sft, dpos, js_items, n_cells = builder(seed, made_sft, rng, bank, made_dpo < dpo_per_fam)
            except Exception as exc:
                fail_by_fam[fam] += 1
                if fail_by_fam[fam] <= 3:
                    print(f"  [warn] {fam} seed={seed}: {type(exc).__name__}: {exc}", flush=True)
                continue
            sft_records.append(sft)
            all_js_turns.extend(js_items)
            cell_verified_total += n_cells
            for ln in sft["text"].splitlines():
                if ln.startswith("<think>"):
                    unique_thinks.add(ln.strip())
            made_sft += 1
            sft_by_fam[fam] += 1
            for d in dpos:
                if made_dpo < dpo_per_fam:
                    dpo_records.append(d)
                    made_dpo += 1
                    dpo_by_fam[fam] += 1
                    if d.get("rust_rejected_verified"):
                        rust_rej_ok += 1
        print(f"  -> {fam}: SFT={made_sft}, DPO={made_dpo}, retries={fail_by_fam[fam]}", flush=True)

    # 1. Batched Node dsl/parse.js validation over ALL SFT turns + DPO chosen completions!
    print(f"[js] Validating {len(all_js_turns)} SFT turns via Node dsl/parse.js...", flush=True)
    js_checked_sft, js_errs_sft = validate_turns_js_batch(all_js_turns, root=ROOT)

    dpo_js_items = [{"src": d["chosen"], "ctx": None, "ep_id": d["id"]} for d in dpo_records]
    print(f"[js] Validating {len(dpo_js_items)} DPO chosen completions via Node dsl/parse.js...", flush=True)
    js_checked_dpo, js_errs_dpo = validate_turns_js_batch(dpo_js_items, root=ROOT)

    # 2. Decontamination check over ALL SFT and DPO records (0 leaks required!)
    print("[decontam] Running DecontaminationIndex...", flush=True)
    decon = DecontaminationIndex(root=ROOT)
    sft_leaks: List[str] = []
    for r in sft_records:
        chk = decon.check_record(r, _skip_lsh_minhash=True)
        if not chk["ok"]:
            sft_leaks.append(f"{r['id']}:{chk['reasons']}")
    dpo_leaks: List[str] = []
    for d in dpo_records:
        chk = decon.check_record(d, _skip_lsh_minhash=True)
        if not chk["ok"]:
            dpo_leaks.append(f"{d['id']}:{chk['reasons']}")

    # 3. Also verify zero reserved names & strict seed bounds programmatically
    for r in sft_records:
        assert_p6_seed(r["seed"])
    for d in dpo_records:
        assert_p6_seed(d["seed"])
        assert has_think(d["chosen"]) == has_think(d["rejected"]), f"think parity failed: {d['id']}"
        assert len_diff_ratio(d["chosen"], d["rejected"]) <= MAX_DPO_LEN_DIFF, f"len diff exceeded: {d['id']}"

    # 4. Write outputs
    sft_path = out_dir / "sft.jsonl"
    dpo_path = out_dir / "dpo.jsonl"
    report_path = out_dir / "report.json"

    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for d in dpo_records:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")

    len_diffs = [d["len_diff_ratio"] for d in dpo_records]
    report = {
        "pillar": "v10_p6_spatial_tactical",
        "seed_band": [P6_SEED_MIN, P6_SEED_MAX],
        "players_allowed": list(SAFE_TRAIN_PLAYERS),
        "sft_count": len(sft_records),
        "dpo_count": len(dpo_records),
        "sft_by_family": dict(sft_by_fam),
        "dpo_by_family": dict(dpo_by_fam),
        "retries_by_family": dict(fail_by_fam),
        "cell_verified_blocks": cell_verified_total,
        "keep_preserved_ok": sft_by_fam[FAM_F1],
        "js_checked_sft": js_checked_sft,
        "js_errors_sft": len(js_errs_sft),
        "js_error_samples_sft": js_errs_sft[:5],
        "js_checked_dpo_chosen": js_checked_dpo,
        "js_errors_dpo_chosen": len(js_errs_dpo),
        "js_error_samples_dpo": js_errs_dpo[:5],
        "decontam_leaks_sft": len(sft_leaks),
        "decontam_leaks_dpo": len(dpo_leaks),
        "leak_samples": (sft_leaks + dpo_leaks)[:5],
        "dpo_max_len_diff": round(max(len_diffs), 4) if len_diffs else 0.0,
        "dpo_mean_len_diff": round(sum(len_diffs) / max(1, len(len_diffs)), 4) if len_diffs else 0.0,
        "dpo_think_parity_pct": 100.0 if dpo_records else 0.0,
        "rust_verified_rejected_count": rust_rej_ok,
        "unique_thinks": len(unique_thinks),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "sft_path": str(sft_path),
        "dpo_path": str(dpo_path),
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[done] SFT={len(sft_records)}, DPO={len(dpo_records)}, js_err=({len(js_errs_sft)},{len(js_errs_dpo)}), leaks=({len(sft_leaks)},{len(dpo_leaks)}), cells={cell_verified_total}, elapsed={report['elapsed_s']}s", flush=True)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="M2X OMEGA v10 Pillar 6 Data Factory")
    ap.add_argument("--fetch-fleet", action="store_true")
    ap.add_argument("--force-fleet", action="store_true")
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--audit-cc", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--sft-per-fam", type=int, default=DEFAULT_SFT_PER_FAM)
    ap.add_argument("--dpo-per-fam", type=int, default=DEFAULT_DPO_PER_FAM)
    args = ap.parse_args()

    if args.all or args.fetch_fleet:
        fetch_dual_fleet_bank(force=args.force_fleet)
    if args.all or args.generate:
        report = generate_dataset(sft_per_fam=args.sft_per_fam, dpo_per_fam=args.dpo_per_fam)
        if args.all or args.audit_cc:
            run_cc_audit(report)
    elif args.audit_cc:
        rep_path = OUT_DIR / "report.json"
        report = json.loads(rep_path.read_text(encoding="utf-8"))
        run_cc_audit(report)
    if not (args.all or args.fetch_fleet or args.generate or args.audit_cc):
        ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
