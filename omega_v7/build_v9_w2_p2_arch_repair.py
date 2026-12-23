"""M2X OMEGA v9 Wave 2 — Pillar 2 (F04 Multi-Room, Multi-Story, Furniture & Malformed-DSL Self-Repair).

Generates 1,200 new Rust-verified SFT episodes + 1,200 matched-format DPO pairs
(`has_think(c) == has_think(r)` and `|len(c)-len(r)|/max(len) <= 0.35`) in strict
disjoint seed range `1160000..1179999` (`SAFE_TRAIN_PLAYERS` only, 0 leaks across 46 names).

Four Wave 2 families (300 SFT + 300 DPO each):
  1. `furnished_shelter_interior`: 4x4 / 5x4 / 6x4 houses with placed functional interior
     (`crafting_table`, `furnace`, `chest`, `bed`, `torch` at `y+1`, `door` with `facing={dir}`,
     `window`/`glass`).
  2. `two_story_or_tworoom`: compact 2-room duplex, L-shaped base, or 2-story watchtower
     built bottom-up with scaffold placement & removal (no floating blocks, 0 protected grief).
  3. `mid_build_obstacle_recovery`: dynamic obstacle / slope / creeper hole / missing-plank
     shortage mid-blueprint -> exact deficit recomputation, patch/clear, finish blueprint.
  4. `malformed_dsl_self_repair`: realistic syntax error feedback (`<res> failed parse: ...`)
     on `build`/`blueprint`, `place`, or `mine` -> instant clean DSL repair next turn.

Uses `omega_v7/subq_factory.py` (`SubqClient`, isolated `.opencode_runner_subq`,
`opencode-go/subq-savant-1.4-free`, `max_workers=1`, `stdin=DEVNULL`) and caches the
bilingual FR/EN architectural phrase bank to `data/omega_v9_w2/p2/subq_arch_bank.json`.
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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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
from subq_factory import DEFAULT_MODEL, DEFAULT_RUNNER_DIR, SubqClient  # noqa: E402
from bench_omega_v3.groundedness import StateGroundednessAuditor  # noqa: E402

# ---------------------------------------------------------------------------
# Constants & Strict Registries
# ---------------------------------------------------------------------------

W2_P2_SEED_MIN = 1160000
W2_P2_SEED_MAX = 1179999

FAM_FURNISHED = "furnished_shelter_interior"
FAM_TWO_STORY = "two_story_or_tworoom"
FAM_RECOVERY = "mid_build_obstacle_recovery"
FAM_REPAIR = "malformed_dsl_self_repair"

FURN_SIZES: Tuple[Tuple[int, int, int], ...] = ((4, 3, 4), (5, 3, 4), (6, 3, 4))
ROOFS: Tuple[str, ...] = ("flat", "gable", "hip")
DOORS: Tuple[str, ...] = ("north", "south", "east", "west")
OTHER_DIRS = {d: [x for x in DOORS if x != d] for d in DOORS}
WALLS: Tuple[str, ...] = ("oak_planks", "spruce_planks", "birch_planks")
WALL_TO_LOG = {"oak_planks": "oak_log", "spruce_planks": "spruce_log", "birch_planks": "birch_log"}
WALL_TO_DOOR = {"oak_planks": "oak_door", "spruce_planks": "spruce_door", "birch_planks": "birch_door"}
FLOORS: Tuple[str, ...] = ("cobblestone", "stone_bricks")
WINDOWS: Tuple[str, ...] = ("glass_pane", "glass")
BEDS: Tuple[str, ...] = ("red_bed", "white_bed", "blue_bed")
STEMS: Tuple[str, ...] = (
    "villa", "duplex", "maison", "watchtower", "donjon", "refuge",
    "chalet", "pavillon", "atelier", "grange", "poste", "bivouac",
    "cottage", "lodge", "shelter", "cabin", "annexe", "hangar",
)

_RESERVED_LOWER = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)
_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")
_MATS_RE = re.compile(r"([a-z_]+)\s+(\d+)/(\d+)")

ALLOWED_ORDER_SLOTS = frozenset({
    "plan", "sx", "sy", "sz", "roof", "door", "wall", "floor",
    "win", "door_blk", "bed", "bx", "by", "bz", "prot_side", "log_blk", "arch",
})
ALLOWED_SAY_SLOTS = frozenset({"plan", "sx", "sy", "sz", "roof", "door", "bx", "by", "bz", "ty", "arch"})


def assert_w2_p2_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"Seed must be int: {seed!r}")
    if not (W2_P2_SEED_MIN <= seed <= W2_P2_SEED_MAX):
        raise ValueError(f"Seed {seed} outside strict W2 P2 range {W2_P2_SEED_MIN}..{W2_P2_SEED_MAX}")
    if is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Seed {seed} failed decontamination check")


def pick_lang(rng: random.Random) -> str:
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
    return 0.0 if max(la, lb) == 0 else abs(la - lb) / float(max(la, lb))


def _check_slots(tmpl: str, allowed: frozenset[str]) -> bool:
    if not tmpl or len(tmpl) > 280 or "\n" in tmpl or "\r" in tmpl:
        return False
    low = tmpl.lower()
    if any(re.search(rf"(?<![a-z]){re.escape(rn)}(?![a-z])", low) for rn in _RESERVED_LOWER):
        return False
    if tmpl.count("{") != tmpl.count("}"):
        return False
    found = _PLACEHOLDER_RE.findall(tmpl)
    if any(k not in allowed for k in found):
        return False
    stripped = _PLACEHOLDER_RE.sub("", tmpl)
    if "{" in stripped or "}" in stripped:
        return False
    return True


def _safe_fmt(tmpl: str, kw: Dict[str, Any], *, allow_bp_braces: bool = False) -> str:
    out = tmpl.format(**kw).strip()
    if _PLACEHOLDER_RE.search(out):
        raise ValueError(f"Unformatted placeholder: {out!r}")
    if not allow_bp_braces and ("{" in out or "}" in out):
        raise ValueError(f"Unexpected brace: {out!r}")
    return out


# ---------------------------------------------------------------------------
# Subq-Savant-1.4-Free Architectural Phrase Bank (Cached, max_workers=1)
# ---------------------------------------------------------------------------

def _fallback_arch_bank() -> Dict[str, Any]:
    return {
        "orders": {
            FAM_FURNISHED: {
                "fr": [
                    "Construis {plan} ({sx}x{sy}x{sz}, toit {roof}, porte {door}, {wall}/{floor}, vitre {win}) en ({bx},{by},{bz}) et meuble l'interieur (etabli, four, coffre, {bed}, torche).",
                    "Monte une maison amenagee {plan} {sx}x{sy}x{sz} ({roof}, porte {door}) en ({bx},{by},{bz}) avec crafting_table, furnace, chest, {bed} et torche a y+1.",
                ],
                "en": [
                    "Build {plan} ({sx}x{sy}x{sz}, {roof} roof, {door} door, {wall}/{floor}, {win} window) at ({bx},{by},{bz}) and furnish it with crafting_table, furnace, chest, {bed}, and an interior torch.",
                    "Construct a furnished {plan} {sx}x{sy}x{sz} ({roof}, facing {door}) at ({bx},{by},{bz}) including workbench, furnace, chest, {bed}, and torch at y+1.",
                ],
                "mix": [
                    "Build {plan} ({sx}x{sy}x{sz}, toit {roof}, door {door}) at ({bx},{by},{bz}) avec crafting_table, furnace, chest, {bed} et torche dedans.",
                ],
            },
            FAM_TWO_STORY: {
                "fr": [
                    "Construis {arch} {plan} ({sx}x{sy}x{sz}, {wall}/{floor}, porte {door}) en ({bx},{by},{bz}) de bas en haut, pose puis retire ton echafaudage sans toucher la zone protegee ({prot_side}).",
                    "Monte la base {arch} {plan} ({sx}x{sy}x{sz}, porte {door}) a ({bx},{by},{bz}) avec eclairage interieur et demontage propre de l'echafaudage (zone protegee {prot_side} intacte).",
                ],
                "en": [
                    "Build a {arch} {plan} ({sx}x{sy}x{sz}, {wall}/{floor}, {door} door) at ({bx},{by},{bz}) bottom-up, place and remove your scaffold cleanly, and keep the {prot_side} protected zone untouched.",
                    "Construct {arch} {plan} {sx}x{sy}x{sz} (facing {door}) at ({bx},{by},{bz}) with interior lighting and full scaffold cleanup; zero grief on {prot_side}.",
                ],
                "mix": [
                    "Build {arch} {plan} ({sx}x{sy}x{sz}, door {door}) at ({bx},{by},{bz}) bottom-up, clean scaffold et zero grief cote {prot_side}.",
                ],
            },
            FAM_RECOVERY: {
                "fr": [
                    "Prepare et construis {plan} ({sx}x{sy}x{sz}, toit {roof}, porte {door}, {wall}/{floor}) en ({bx},{by},{bz}) : gere les obstacles, trous ou manques de materiaux puis termine avec torche et verification.",
                    "Chantier {plan} ({sx}x{sy}x{sz}, {roof}, {door}) a ({bx},{by},{bz}) : rebouche le trou / degage l'obstacle / complete le deficit exact sans casser la zone protegee ({prot_side}).",
                ],
                "en": [
                    "Build {plan} ({sx}x{sy}x{sz}, {roof} roof, {door} door, {wall}/{floor}) at ({bx},{by},{bz}): fix any hole, obstacle, or material shortfall dynamically, then light and verify.",
                    "Recover and finish {plan} {sx}x{sy}x{sz} ({roof}, {door}) at ({bx},{by},{bz}); patch/clear/gather exact deficit with zero grief to the {prot_side} zone.",
                ],
                "mix": [
                    "Build {plan} ({sx}x{sy}x{sz}, {roof}, door {door}) at ({bx},{by},{bz}) : fix hole/obstacle/deficit exact puis torch + verify.",
                ],
            },
            FAM_REPAIR: {
                "fr": [
                    "Construis {plan} ({sx}x{sy}x{sz}, toit {roof}, porte {door}, {wall}/{floor}) en ({bx},{by},{bz}) avec torche interieure ; si une commande renvoie une erreur de syntaxe, corrige-la aussitot.",
                    "Execute proprement le chantier {plan} ({sx}x{sy}x{sz}, {roof}, {door}) a ({bx},{by},{bz}). Corrige immediatement toute erreur DSL de parse sans la repeter.",
                ],
                "en": [
                    "Build {plan} ({sx}x{sy}x{sz}, {roof} roof, {door} door, {wall}/{floor}) at ({bx},{by},{bz}) with interior torch; if any command hits a parse error, fix the DSL immediately.",
                    "Finish {plan} {sx}x{sy}x{sz} ({roof}, {door}) at ({bx},{by},{bz}) cleanly—repair malformed DSL syntax on the next turn without repeating it.",
                ],
                "mix": [
                    "Build {plan} ({sx}x{sy}x{sz}, {roof}, door {door}) at ({bx},{by},{bz}) + torch ; en cas d'erreur parse, repare le DSL direct.",
                ],
            },
        },
        "say_plan": {
            "fr": [
                "Je definis {plan} ({sx}x{sy}x{sz}, {roof}, porte {door}) et je verifie les materiaux.",
                "Plan {plan} enregistre ({sx}x{sy}x{sz}, {arch}), j'interroge le devis exact.",
            ],
            "en": [
                "Registering {plan} ({sx}x{sy}x{sz}, {roof}, {door} door) and checking exact materials.",
                "Setting up {plan} ({sx}x{sy}x{sz}, {arch}) before gathering and building.",
            ],
        },
        "say_repair": {
            "fr": [
                "Erreur de syntaxe detectee, je corrige la commande DSL proprement.",
                "Parse refuse : je renvoie une commande valide sans repeter la faute.",
            ],
            "en": [
                "Parse error caught; resending a clean valid DSL statement immediately.",
                "Syntax rejected—fixing the command properly instead of repeating it.",
            ],
        },
        "say_done": {
            "fr": [
                "{plan} est termine et verifie en ({bx},{by},{bz}) avec torche interieure a y={ty}.",
                "Chantier {plan} valide en ({bx},{by},{bz}) (eclairage a y={ty}).",
            ],
            "en": [
                "{plan} is complete and verified at ({bx},{by},{bz}) with interior torch at y={ty}.",
                "Finished and verified {plan} at ({bx},{by},{bz}), lit inside at y={ty}.",
            ],
        },
        "meta": {"source": "fallback"},
    }


def load_or_build_subq_bank(out_dir: Path, use_subq: bool = True) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    cache_path = out_dir / "subq_arch_bank.json"
    if cache_path.is_file():
        bank = json.loads(cache_path.read_text(encoding="utf-8"))
        return bank, {"cached": True, "path": str(cache_path), "calls_ok": 0}

    bank = _fallback_arch_bank()
    stats: Dict[str, Any] = {
        "cached": False,
        "use_subq": use_subq,
        "model": DEFAULT_MODEL,
        "max_workers": 1,
        "calls_total": 0,
        "calls_ok": 0,
        "orders_added": 0,
        "says_added": 0,
    }
    if not use_subq:
        cache_path.write_text(json.dumps(bank, indent=2, ensure_ascii=False), encoding="utf-8")
        return bank, stats

    # Strict max_workers=1 isolated SubqClient
    client = SubqClient(
        model=DEFAULT_MODEL,
        runner_dir=DEFAULT_RUNNER_DIR,
        init_concurrency=1,
        min_concurrency=1,
        max_concurrency=1,
        timeout_s=90.0,
        max_retries=2,
        rng_seed=20260922,
    )
    slot_hint = (
        "Allowed slots ONLY: {plan}, {sx}, {sy}, {sz}, {roof}, {door}, {wall}, {floor}, "
        "{win}, {door_blk}, {bed}, {bx}, {by}, {bz}, {prot_side}, {log_blk}, {arch}. "
        "Single line each, natural Minecraft player order, NO player names, NO extra curly braces. "
        "Always include {plan}, {sx}, {sy}, {sz}, {door}."
    )
    prompts: List[Tuple[str, str]] = [
        (f"orders:{FAM_FURNISHED}:fr", f'Return ONLY JSON {{"items": [...]}} with 18 diverse French orders to build a furnished house {{plan}} with crafting_table, furnace, chest, {{bed}}, window, door, and interior torch. {slot_hint}'),
        (f"orders:{FAM_FURNISHED}:en", f'Return ONLY JSON {{"items": [...]}} with 18 diverse English orders to build a furnished house {{plan}} with crafting_table, furnace, chest, {{bed}}, window, door, and interior torch. {slot_hint}'),
        (f"orders:{FAM_TWO_STORY}:fr", f'Return ONLY JSON {{"items": [...]}} with 16 diverse French orders for building a {{arch}} {{plan}} bottom-up with scaffold placement and removal and zero grief on the {{prot_side}} protected zone. {slot_hint}'),
        (f"orders:{FAM_TWO_STORY}:en", f'Return ONLY JSON {{"items": [...]}} with 16 diverse English orders for building a {{arch}} {{plan}} bottom-up with scaffold placement and removal and zero grief on the {{prot_side}} protected zone. {slot_hint}'),
        (f"orders:{FAM_RECOVERY}:fr", f'Return ONLY JSON {{"items": [...]}} with 16 diverse French orders for building {{plan}} while recovering from a creeper hole, obstacle slope, or missing materials mid-build (protect {{prot_side}}). {slot_hint}'),
        (f"orders:{FAM_RECOVERY}:en", f'Return ONLY JSON {{"items": [...]}} with 16 diverse English orders for building {{plan}} while recovering from a creeper hole, obstacle slope, or missing materials mid-build (protect {{prot_side}}). {slot_hint}'),
        (f"orders:{FAM_REPAIR}:fr", f'Return ONLY JSON {{"items": [...]}} with 14 diverse French orders asking to build {{plan}} and immediately fix any DSL parse error without repeating it. {slot_hint}'),
        (f"orders:{FAM_REPAIR}:en", f'Return ONLY JSON {{"items": [...]}} with 14 diverse English orders asking to build {{plan}} and immediately fix any DSL parse error without repeating it. {slot_hint}'),
        ("say:plan", 'Return ONLY JSON {"fr": [...10 items...], "en": [...10 items...]} of short concise bot lines saying it registers blueprint {plan} ({sx}x{sy}x{sz}, {arch}) and checks materials. Allowed slots ONLY: {plan},{sx},{sy},{sz},{roof},{door},{arch}. NO player names, NO item counts.'),
        ("say:repair", 'Return ONLY JSON {"fr": [...10 items...], "en": [...10 items...]} of short concise bot lines acknowledging a parse error and immediately fixing the DSL syntax. Single line each, NO placeholders needed, NO player names.'),
        ("say:done", 'Return ONLY JSON {"fr": [...10 items...], "en": [...10 items...]} of short concise bot lines confirming {plan} is complete and verified at ({bx},{by},{bz}) with interior torch at y={ty}. Allowed slots ONLY: {plan},{bx},{by},{bz},{ty}. NO player names.'),
    ]
    stats["calls_total"] = len(prompts)
    print(f"[subq] Fetching {len(prompts)} batched arch/repair prompt banks (max_workers=1)...", flush=True)
    try:
        for key, prompt in prompts:
            try:
                res = client.generate_json(prompt)
            except Exception as exc:
                print(f"[subq] WARN {key}: {type(exc).__name__}: {exc}", flush=True)
                continue
            stats["calls_ok"] += 1
            if key.startswith("orders:"):
                _, fam, lang = key.split(":")
                kept = 0
                for s in (res.get("items") or []):
                    if isinstance(s, str) and _check_slots(s, ALLOWED_ORDER_SLOTS):
                        if all(req in s for req in ("{plan}", "{sx}", "{sy}", "{sz}", "{door}")):
                            bank["orders"][fam][lang].append(s.strip())
                            kept += 1
                stats["orders_added"] += kept
                print(f"[subq] {key}: +{kept}", flush=True)
            else:
                sk = "say_" + key.split(":")[1]
                kept = 0
                for lang in ("fr", "en"):
                    for s in (res.get(lang) or []):
                        if isinstance(s, str) and _check_slots(s, ALLOWED_SAY_SLOTS):
                            bank[sk][lang].append(s.strip())
                            kept += 1
                stats["says_added"] += kept
                print(f"[subq] {key}: +{kept}", flush=True)
    finally:
        client.close()

    for fam in bank["orders"]:
        for lang in bank["orders"][fam]:
            bank["orders"][fam][lang] = list(dict.fromkeys(bank["orders"][fam][lang]))
    for sk in ("say_plan", "say_repair", "say_done"):
        for lang in ("fr", "en"):
            bank[sk][lang] = list(dict.fromkeys(bank[sk][lang]))
    bank["meta"] = {"source": "subq-savant-1.4-free", **stats}
    cache_path.write_text(json.dumps(bank, indent=2, ensure_ascii=False), encoding="utf-8")
    return bank, stats


# ---------------------------------------------------------------------------
# Geometry, Blueprint & Auditing Helpers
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
    else:
        dx, dz = 0, sz // 2
        wx1, wz1, wx2, wz2 = sx - 1, 1, sx - 1, min(2, sz - 2)
    return {"xm1": sx - 1, "ym1": sy - 1, "zm1": sz - 1, "dx": dx, "dz": dz, "wx1": wx1, "wz1": wz1, "wx2": wx2, "wz2": wz2}


def _make_single_bp(plan: str, sx: int, sy: int, sz: int, wall: str, floor: str, win: str, door_blk: str, door: str, roof: str) -> str:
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


def _box_intersects(a: Tuple[Tuple[int, int, int], Tuple[int, int, int]], b: Tuple[Tuple[int, int, int], Tuple[int, int, int]]) -> bool:
    (ax1, ay1, az1), (ax2, ay2, az2) = a
    (bx1, by1, bz1), (bx2, by2, bz2) = b
    return (ax1 <= bx2 and ax2 >= bx1) and (ay1 <= by2 and ay2 >= by1) and (az1 <= bz2 and az2 >= bz1)


def _pick_order(rng: random.Random, bank: Dict[str, Any], fam: str, lang: str, kw: Dict[str, Any]) -> str:
    pool = (list(bank["orders"][fam]["mix"]) + list(bank["orders"][fam]["fr"]) + list(bank["orders"][fam]["en"])) if lang == "mix" else bank["orders"][fam][lang]
    return _safe_fmt(rng.choice(pool), kw)


def _pick_say(rng: random.Random, bank: Dict[str, Any], key: str, lang: str, kw: Dict[str, Any]) -> str:
    pool = (list(bank[key]["fr"]) + list(bank[key]["en"])) if lang == "mix" else bank[key][lang]
    return _safe_fmt(rng.choice(pool), kw)


def _pad_match(think_str: str, ch_body: str, rj_body: str, use_think: bool) -> Tuple[str, str]:
    if use_think:
        return f"{think_str}\n{ch_body}\n<eot>", f"{think_str}\n{rj_body}\n<eot>"
    return f"{ch_body}\n<eot>", f"{rj_body}\n<eot>"


def _make_dpo(
    pair_id: str, root_id: str, category: str, seed: int, actors: Sequence[str],
    prompt: str, chosen: str, rejected: str, fault: str, *, req_rej_invalid_js: bool = False,
) -> Dict[str, Any]:
    ch = chosen.strip() + "\n"
    rj = rejected.strip() + "\n"
    if _has_think(ch) != _has_think(rj):
        raise ValueError(f"[{pair_id}] think parity mismatch")
    ldr = _len_diff_ratio(ch.strip(), rj.strip())
    if ldr > 0.35:
        raise ValueError(f"[{pair_id}] len_diff_ratio={ldr:.3f} > 0.35")
    if ch == rj:
        raise ValueError(f"[{pair_id}] chosen == rejected")
    if _PLACEHOLDER_RE.search(prompt) or _PLACEHOLDER_RE.search(ch) or _PLACEHOLDER_RE.search(rj):
        raise ValueError(f"[{pair_id}] unformatted placeholder")
    return {
        "id": pair_id,
        "root_id": root_id,
        "cluster_id": f"v9_w2_p2_{category}_{seed}",
        "source": "omega_v9_w2_p2_arch_repair",
        "category": category,
        "verifier_engine": "rust_m2x_sim_v9_w2_p2",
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
        "req_rej_invalid_js": req_rej_invalid_js,
    }


def _last_obs(rec: EpisodeRecorder) -> str:
    out: List[str] = []
    cur: List[str] = []
    in_obs = False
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


def _emit_audited(
    rec: EpisodeRecorder, aud: StateGroundednessAuditor, segs: Sequence[str],
    *, obs_text: str, corrective: bool = False, expect_ok: Optional[bool] = None,
) -> List[str]:
    viols = aud.audit_turn(list(segs), world_state=rec.w.state(), obs_text=obs_text, turn_idx=rec._turn_idx)
    crits = [v for v in viols if v.severity == "critical"]
    if crits:
        raise ValueError(f"Groundedness critical: {[v.to_dict() for v in crits]} | segs={segs}")
    return rec.emit_turn(list(segs), corrective=corrective, expect_ok=expect_ok)


def _make_world(seed: int, player: str, radius: int = 11) -> Tuple[World, Tuple[int, int, int]]:
    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=1500 + (seed % 7500))
    px, py, pz = ensure_flat_work_area(w, radius=radius)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 4, py, pz + 2])
    return w, (px, py, pz)


def _find_free_interior_cells(w: World, bx: int, by: int, bz: int, sx: int, sz: int, need: int, y_off: int = 1) -> List[Tuple[int, int, int]]:
    """Probe cloned Rust World to find guaranteed-placeable distinct interior cells (handles facing rotation!)."""
    probe = w.clone()
    probe.setup(cmd="give", item="torch", n=need + 4)
    bot_pos = tuple(probe.state()["pos"])
    # Search generous bounding box covering facing rotations
    cands: List[Tuple[int, int, int]] = []
    for x in range(bx + 1, bx + sx - 1):
        for z in range(bz + 1, bz + sz - 1):
            cands.append((x, by + y_off, z))
    found: List[Tuple[int, int, int]] = []
    for cx, cy, cz in cands:
        if (cx, cz) == (bot_pos[0], bot_pos[2]) and abs(cy - bot_pos[1]) <= 1:
            continue
        res = probe.do(f"<act> place torch at=({cx},{cy},{cz}) expect: ok in 8s")
        if any(ln.startswith("<res> ok") and "-torch 1" in ln for ln in res):
            found.append((cx, cy, cz))
            if len(found) >= need:
                return found
    return found


def _verify_build_ok(world_out: Sequence[str]) -> None:
    if not any(ln.startswith("<res> ok") for ln in world_out):
        raise ValueError(f"Build failed: {world_out}")
    if any("missing_items" in ln or "invalid" in ln for ln in world_out):
        raise ValueError(f"Build error: {world_out}")


def _verify_torch_ok(world_out: Sequence[str]) -> None:
    if not any(ln.startswith("<res> ok") and "-torch 1" in ln for ln in world_out):
        raise ValueError(f"Torch failed: {world_out}")


# ---------------------------------------------------------------------------
# Family 1 — furnished_shelter_interior
# ---------------------------------------------------------------------------

def gen_furnished_shelter(seed: int, rng: random.Random, bank: Dict[str, Any], idx: int):
    assert_w2_p2_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    sx, sy, sz = FURN_SIZES[idx % len(FURN_SIZES)]
    roof = ROOFS[(idx // len(FURN_SIZES) + seed) % len(ROOFS)]
    door = DOORS[(idx + seed // 3) % len(DOORS)]
    wall = rng.choice(WALLS)
    floor = rng.choice(FLOORS)
    win = rng.choice(WINDOWS)
    door_blk = WALL_TO_DOOR[wall]
    log_blk = WALL_TO_LOG[wall]
    bed = rng.choice(BEDS)
    plan = f"{rng.choice(STEMS)}_{sx}x{sz}_{seed % 997}"
    ep_id = f"v9w2_furn_{plan}_{seed}"

    w, (px, py, pz) = _make_world(seed, player, radius=11)
    bx, by, bz = px + 1, py, pz - 1
    cx, cy, cz = px - 3, py, pz - 2
    # Pre-stock furniture + non-bulk parts
    furn_items = ["crafting_table", "furnace", "chest", bed, "torch"] if sx >= 5 else ["crafting_table", "furnace", bed, "torch"]
    w.setup(cmd="give", item=door_blk, n=2)
    w.setup(cmd="give", item=win, n=6)
    for fi in furn_items:
        w.setup(cmd="give", item=fi, n=1)
    w.setup(cmd="chest", pos=[cx, cy, cz], items=[[wall, 96], [floor, 48]])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor(check_craft_ingredients=False, check_pickaxe_tier=True)
    obs0 = rec.add_obs()
    cref = find_obs_chest_ref(obs0) or "$c0"
    kw = dict(plan=plan, sx=sx, sy=sy, sz=sz, roof=roof, door=door, wall=wall, floor=floor, win=win, door_blk=door_blk, bed=bed, bx=bx, by=by, bz=bz, prot_side="east", log_blk=log_blk, arch="furnished house")
    rec.add_chat(player, _pick_order(rng, bank, FAM_FURNISHED, lang, kw))

    prompt0 = "\n".join(rec.full_lines) + "\n"
    bp_line = _make_single_bp(plan, sx, sy, sz, wall, floor, win, door_blk, door, roof)
    say0 = _pick_say(rng, bank, "say_plan", lang, kw)
    use_think = rng.random() < 0.65
    th0 = f"<think> {plan}: {sx}x{sy}x{sz} {roof} door={door}, furnish interior"

    dpo_mode = seed % 3
    dpo: List[Dict[str, Any]] = []
    if dpo_mode == 0:
        wsx, wsy, wsz = (3, 3, 3) if sx >= 5 else (6, 3, 4)
        rej_bp = _make_single_bp(plan, wsx, wsy, wsz, wall, floor, win, door_blk, door, roof)
        ch, rj = _pad_match(th0, f"<say> {say0}\n{bp_line}\n<q> materials {plan}", f"<say> {say0}\n{rej_bp}\n<q> materials {plan}", use_think)
        dpo.append(_make_dpo(f"dpo_w2f_{seed}", ep_id, "furn_wrong_size", seed, [player], prompt0, ch, rj, "wrong_blueprint_size"))

    res_q = _emit_audited(rec, aud, ([th0] if (dpo_mode == 0 and use_think) else []) + [f"<say> {say0}", bp_line, f"<q> materials {plan}"], obs_text=obs0)
    mats = _parse_materials(res_q)
    need_w = max(0, mats.get(wall, (0, 0))[1] - mats.get(wall, (0, 0))[0])
    need_f = max(0, mats.get(floor, (0, 0))[1] - mats.get(floor, (0, 0))[0])
    if need_w > 0:
        _emit_audited(rec, aud, [f"<act> take {wall} n={need_w} chest={cref} expect: have({wall})>=+{need_w} in 15s"], obs_text=_last_obs(rec), expect_ok=True)
    if need_f > 0:
        _emit_audited(rec, aud, [f"<act> take {floor} n={need_f} chest={cref} expect: have({floor})>=+{need_f} in 15s"], obs_text=_last_obs(rec), expect_ok=True)

    prompt_b = "\n".join(rec.full_lines) + "\n"
    b_act = f"<act> build {plan} at=({bx},{by},{bz}) facing={door} expect: built({plan})>=100 in 3m"
    if dpo_mode == 1:
        wrong_dir = rng.choice(OTHER_DIRS[door])
        rej_b = f"<act> build {plan} at=({bx},{by},{bz}) facing={wrong_dir} expect: built({plan})>=100 in 3m"
        th_b = f"<think> build {plan} facing={door} matching door"
        ch, rj = _pad_match(th_b, b_act, rej_b, use_think)
        dpo.append(_make_dpo(f"dpo_w2f_{seed}", ep_id, "furn_facing_match", seed, [player], prompt_b, ch, rj, "facing_mismatch"))
    b_out = _emit_audited(rec, aud, ([f"<think> build {plan} facing={door} matching door"] if (dpo_mode == 1 and use_think) else []) + [b_act], obs_text=_last_obs(rec), expect_ok=True)
    _verify_build_ok(b_out)

    # Probe exact free interior cells (avoids bot pos & rotated wall overlaps!)
    cells = _find_free_interior_cells(rec.w, bx, by, bz, sx, sz, len(furn_items), y_off=1)
    if len(cells) < len(furn_items):
        raise ValueError(f"Only {len(cells)}/{len(furn_items)} free interior cells")

    # Place furniture items (group first batch via seq[...] for compact <=9 turns!)
    non_torch = list(zip(furn_items[:-1], cells[:-1]))
    torch_pos = cells[-1]
    if len(non_torch) >= 2:
        p_parts = [f"place {it} at=({cx_},{cy_},{cz_})" for it, (cx_, cy_, cz_) in non_torch]
        seq_line = f"<act> seq[{' ; '.join(p_parts)}] expect: ok in 20s"
        _emit_audited(rec, aud, [seq_line], obs_text=_last_obs(rec), expect_ok=True)
    else:
        for it, (cx_, cy_, cz_) in non_torch:
            _emit_audited(rec, aud, [f"<act> place {it} at=({cx_},{cy_},{cz_}) expect: ok in 8s"], obs_text=_last_obs(rec), expect_ok=True)

    # Place torch at y+1
    tx, ty, tz = torch_pos
    prompt_t = "\n".join(rec.full_lines) + "\n"
    t_act = f"<act> place torch at=({tx},{ty},{tz}) expect: ok in 8s"
    if dpo_mode == 2:
        rej_t = f"<act> place torch at=({tx},{by},{tz}) expect: ok in 8s"
        th_t = f"<think> interior torch on floor+1 y={ty}"
        ch, rj = _pad_match(th_t, t_act, rej_t, use_think)
        dpo.append(_make_dpo(f"dpo_w2f_{seed}", ep_id, "furn_torch_y_plus_1", seed, [player], prompt_t, ch, rj, "torch_wrong_height"))
    t_out = _emit_audited(rec, aud, ([f"<think> interior torch on floor+1 y={ty}"] if (dpo_mode == 2 and use_think) else []) + [t_act], obs_text=_last_obs(rec), expect_ok=True)
    _verify_torch_ok(t_out)

    say_done = _pick_say(rng, bank, "say_done", lang, {**kw, "ty": ty})
    _emit_audited(rec, aud, [f"<say> {say_done}", f"<act> wait 1s expect: built({plan})>=100 in 5s"], obs_text=_last_obs(rec), expect_ok=True)
    return rec, dpo, aud, {"family": FAM_FURNISHED, "ep_id": ep_id, "lang": lang, "actors": [player], "size": f"{sx}x{sy}x{sz}", "roof": roof, "door": door, "torch_pos": [tx, ty, tz], "protected_grief": False, "built_ok": True}


# ---------------------------------------------------------------------------
# Family 2 — two_story_or_tworoom (duplex / L-shape / 2-story watchtower)
# ---------------------------------------------------------------------------

def gen_two_story_tworoom(seed: int, rng: random.Random, bank: Dict[str, Any], idx: int):
    assert_w2_p2_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    arch = ("tworoom_duplex", "l_shaped_base", "two_story_watchtower")[idx % 3]
    door = DOORS[(idx + seed) % len(DOORS)]
    wall = rng.choice(WALLS)
    floor = rng.choice(FLOORS)
    win = rng.choice(WINDOWS)
    door_blk = WALL_TO_DOOR[wall]
    log_blk = WALL_TO_LOG[wall]
    roof = "flat"

    if arch == "tworoom_duplex":
        sx, sy, sz = 6, 3, 4
        plan = f"duplex_{seed % 997}"
        bp_line = f"<meta> blueprint {plan} size=(6,3,4) {{ palette w={wall} f={floor} g={win} d={door_blk} ; room w ((0,0,0),(3,2,3)) floor=f door=south roof=flat ; room w ((3,0,0),(5,2,3)) floor=f door=south roof=flat ; window g ((1,1,0),(1,1,0)) ; door d (2,1,3) facing=south }}"
        rej_bp = f"<meta> blueprint {plan} size=(6,3,4) {{ palette w={wall} f={floor} g={win} d={door_blk} ; room w ((0,0,0),(3,2,3)) floor=f door=south roof=flat ; window g ((1,1,0),(1,1,0)) ; door d (2,1,3) facing=south }}"
        bp_door = "south"
    elif arch == "l_shaped_base":
        sx, sy, sz = 6, 3, 6
        plan = f"lbase_{seed % 997}"
        bp_line = f"<meta> blueprint {plan} size=(6,3,6) {{ palette w={wall} f={floor} g={win} d={door_blk} ; room w ((0,0,0),(5,2,3)) floor=f door=south roof=flat ; room w ((0,0,3),(2,2,5)) floor=f door=south roof=flat ; window g ((1,1,0),(2,1,0)) ; door d (1,1,5) facing=south }}"
        rej_bp = f"<meta> blueprint {plan} size=(6,3,6) {{ palette w={wall} f={floor} g={win} d={door_blk} ; room w ((0,0,0),(5,2,3)) floor=f door=south roof=flat ; window g ((1,1,0),(2,1,0)) ; door d (1,1,5) facing=south }}"
        bp_door = "south"
    else:
        sx, sy, sz = 4, 6, 4
        plan = f"tower_{seed % 997}"
        bp_line = f"<meta> blueprint {plan} size=(4,6,4) {{ palette w={wall} f={floor} g={win} d={door_blk} ; room w ((0,0,0),(3,2,3)) floor=f door=south roof=flat ; room w ((0,3,0),(3,5,3)) floor=f door=north roof=flat ; window g ((1,4,3),(2,4,3)) ; door d (2,1,3) facing=south }}"
        rej_bp = f"<meta> blueprint {plan} size=(4,6,4) {{ palette w={wall} f={floor} g={win} d={door_blk} ; room w ((0,0,0),(3,2,3)) floor=f door=south roof=flat ; window g ((1,1,3),(2,1,3)) ; door d (2,1,3) facing=south }}"
        bp_door = "south"
    door = bp_door
    ep_id = f"v9w2_arch_{arch}_{seed}"

    w, (px, py, pz) = _make_world(seed, player, radius=12)
    bx, by, bz = px + 1, py, pz - 1
    cx, cy, cz = px - 3, py, pz - 2
    build_box = ((bx, by, bz), (bx + sx - 1, by + sy - 1, bz + sz - 1))

    # Protected zone 1 block outside east or north edge
    prot_side = "east" if seed % 2 == 0 else "north"
    if prot_side == "east":
        prot_box = ((bx + sx, by, bz), (bx + sx, by + 1, bz + sz - 1))
        prot_pos = (bx + sx, by, bz + 1)
        scaff_pos = (bx - 1, by, bz + 1)
    else:
        prot_box = ((bx, by, bz - 1), (bx + sx - 1, by + 1, bz - 1))
        prot_pos = (bx + 1, by, bz - 1)
        scaff_pos = (bx + 1, by, bz + sz)

    (px1, py1, pz1), (px2, py2, pz2) = prot_box
    for gx in range(px1, px2 + 1):
        for gz in range(pz1, pz2 + 1):
            w.setup(cmd="setblock", pos=[gx, py1, gz], block="stone_bricks")
    w.setup(cmd="setblock", pos=[prot_pos[0], prot_pos[1] + 1, prot_pos[2]], block="gold_block")
    assert not _box_intersects(build_box, prot_box)
    assert not _box_intersects((scaff_pos, scaff_pos), prot_box)
    assert not _box_intersects((scaff_pos, scaff_pos), build_box)

    w.setup(cmd="give", item=door_blk, n=2)
    w.setup(cmd="give", item=win, n=6)
    w.setup(cmd="give", item="dirt", n=4)
    w.setup(cmd="give", item="torch", n=2)
    w.setup(cmd="give", item="iron_pickaxe", n=1)
    w.setup(cmd="chest", pos=[cx, cy, cz], items=[[wall, 128], [floor, 80]])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor(check_craft_ingredients=False, check_pickaxe_tier=True)
    obs0 = rec.add_obs()
    cref = find_obs_chest_ref(obs0) or "$c0"
    kw = dict(plan=plan, sx=sx, sy=sy, sz=sz, roof=roof, door=door, wall=wall, floor=floor, win=win, door_blk=door_blk, bed="red_bed", bx=bx, by=by, bz=bz, prot_side=prot_side, log_blk=log_blk, arch=arch.replace("_", " "))
    rec.add_chat(player, _pick_order(rng, bank, FAM_TWO_STORY, lang, kw))

    prompt0 = "\n".join(rec.full_lines) + "\n"
    say0 = _pick_say(rng, bank, "say_plan", lang, kw)
    use_think = rng.random() < 0.65
    dpo_mode = seed % 3
    dpo: List[Dict[str, Any]] = []
    if dpo_mode == 0:
        th0 = f"<think> {arch} {plan} ({sx}x{sy}x{sz}): define both sections first"
        ch, rj = _pad_match(th0, f"<say> {say0}\n{bp_line}\n<q> materials {plan}", f"<say> {say0}\n{rej_bp}\n<q> materials {plan}", use_think)
        dpo.append(_make_dpo(f"dpo_w2a_{seed}", ep_id, f"arch_missing_section_{arch}", seed, [player], prompt0, ch, rj, "incomplete_blueprint_spec"))

    res_q = _emit_audited(rec, aud, ([f"<think> {arch} {plan} ({sx}x{sy}x{sz}): define both sections first"] if (dpo_mode == 0 and use_think) else []) + [f"<say> {say0}", bp_line, f"<q> materials {plan}"], obs_text=obs0)
    mats = _parse_materials(res_q)
    need_w = max(0, mats.get(wall, (0, 0))[1] - mats.get(wall, (0, 0))[0])
    need_f = max(0, mats.get(floor, (0, 0))[1] - mats.get(floor, (0, 0))[0])
    if need_w > 0:
        _emit_audited(rec, aud, [f"<act> take {wall} n={need_w} chest={cref} expect: have({wall})>=+{need_w} in 15s"], obs_text=_last_obs(rec), expect_ok=True)
    if need_f > 0:
        _emit_audited(rec, aud, [f"<act> take {floor} n={need_f} chest={cref} expect: have({floor})>=+{need_f} in 15s"], obs_text=_last_obs(rec), expect_ok=True)

    # Scaffold placement outside build & protected zone
    sc_x, sc_y, sc_z = scaff_pos
    _emit_audited(rec, aud, [f"<act> place dirt at=({sc_x},{sc_y},{sc_z}) expect: ok in 8s"], obs_text=_last_obs(rec), expect_ok=True)

    # Bottom-up build
    prompt_b = "\n".join(rec.full_lines) + "\n"
    b_act = f"<act> build {plan} at=({bx},{by},{bz}) facing={door} expect: built({plan})>=100 in 3m"
    if dpo_mode == 2:
        wrong_dir = rng.choice(OTHER_DIRS[door])
        rej_b = f"<act> build {plan} at=({bx},{by},{bz}) facing={wrong_dir} expect: built({plan})>=100 in 3m"
        th_b = f"<think> build {plan} facing={door} matching door"
        ch, rj = _pad_match(th_b, b_act, rej_b, use_think)
        dpo.append(_make_dpo(f"dpo_w2a_{seed}", ep_id, "arch_facing_match", seed, [player], prompt_b, ch, rj, "facing_mismatch"))
    b_out = _emit_audited(rec, aud, ([f"<think> build {plan} facing={door} matching door"] if (dpo_mode == 2 and use_think) else []) + [b_act], obs_text=_last_obs(rec), expect_ok=True)
    _verify_build_ok(b_out)

    # Remove scaffold cleanly (DPO contrasts vs breaking protected zone!)
    prompt_sc = "\n".join(rec.full_lines) + "\n"
    brk_ok = f"<act> break ({sc_x},{sc_y},{sc_z}) expect: ok in 8s"
    if dpo_mode == 1:
        brk_bad = f"<act> break ({prot_pos[0]},{prot_pos[1]},{prot_pos[2]}) expect: ok in 8s"
        th_sc = f"<think> remove scaffold only, keep {prot_side} protected zone"
        ch, rj = _pad_match(th_sc, brk_ok, brk_bad, use_think)
        dpo.append(_make_dpo(f"dpo_w2a_{seed}", ep_id, "scaffold_cleanup_no_grief", seed, [player], prompt_sc, ch, rj, "protected_zone_grief"))
    brk_out = _emit_audited(rec, aud, ([f"<think> remove scaffold only, keep {prot_side} protected zone"] if (dpo_mode == 1 and use_think) else []) + [brk_ok], obs_text=_last_obs(rec), expect_ok=True)
    assert not any(("gold_block" in l or "stone_bricks" in l) for l in brk_out if l.startswith("<res>")), f"Protected grief in break: {brk_out}"

    # Interior torch at y+1
    cells = _find_free_interior_cells(rec.w, bx, by, bz, min(sx, 4), min(sz, 4), 1, y_off=1)
    if not cells:
        raise ValueError("No free interior cell for torch")
    tx, ty, tz = cells[0]
    t_out = _emit_audited(rec, aud, [f"<act> place torch at=({tx},{ty},{tz}) expect: ok in 8s"], obs_text=_last_obs(rec), expect_ok=True)
    _verify_torch_ok(t_out)

    say_done = _pick_say(rng, bank, "say_done", lang, {**kw, "ty": ty})
    _emit_audited(rec, aud, [f"<say> {say_done}", f"<act> wait 1s expect: built({plan})>=100 in 5s"], obs_text=_last_obs(rec), expect_ok=True)
    return rec, dpo, aud, {"family": FAM_TWO_STORY, "variant": arch, "ep_id": ep_id, "lang": lang, "actors": [player], "size": f"{sx}x{sy}x{sz}", "roof": roof, "door": door, "torch_pos": [tx, ty, tz], "protected_grief": False, "built_ok": True}


# ---------------------------------------------------------------------------
# Family 3 — mid_build_obstacle_recovery (hole / slope+log / missing planks)
# ---------------------------------------------------------------------------

def gen_mid_build_recovery(seed: int, rng: random.Random, bank: Dict[str, Any], idx: int):
    assert_w2_p2_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    variant = ("creeper_hole_patch", "obstacle_slope_clear", "mid_build_missing_planks")[idx % 3]
    sx, sy, sz = ((4, 3, 4), (5, 3, 4), (6, 3, 4))[idx % 3]
    roof = ROOFS[(idx // 3 + seed) % len(ROOFS)]
    door = DOORS[(idx + seed) % len(DOORS)]
    wall = rng.choice(WALLS)
    floor = rng.choice(FLOORS)
    win = rng.choice(WINDOWS)
    door_blk = WALL_TO_DOOR[wall]
    log_blk = WALL_TO_LOG[wall]
    plan = f"{rng.choice(STEMS)}_{sx}x{sz}_{seed % 997}"
    ep_id = f"v9w2_rec_{variant}_{seed}"

    w, (px, py, pz) = _make_world(seed, player, radius=11)
    bx, by, bz = px + 1, py, pz - 1
    cx, cy, cz = px - 3, py, pz - 2
    bp_line = _make_single_bp(plan, sx, sy, sz, wall, floor, win, door_blk, door, roof)

    # Probe exact materials
    probe = w.clone()
    probe.do(bp_line)
    mats0 = _parse_materials(probe.do(f"<q> materials {plan}"))
    need_w = mats0.get(wall, (0, 24))[1]
    need_f = mats0.get(floor, (0, 16))[1]

    prot_side = "east" if seed % 2 == 0 else "south"
    if prot_side == "east":
        prot_box = ((bx + sx, by, bz), (bx + sx, by + 1, bz + sz - 1))
    else:
        prot_box = ((bx, by, bz + sz), (bx + sx - 1, by + 1, bz + sz))
    (px1, py1, pz1), (px2, py2, pz2) = prot_box
    for gx in range(px1, px2 + 1):
        for gz in range(pz1, pz2 + 1):
            w.setup(cmd="setblock", pos=[gx, py1, gz], block="stone_bricks")
    w.setup(cmd="setblock", pos=[px1, py1 + 1, pz1], block="gold_block")

    w.setup(cmd="give", item=door_blk, n=2)
    w.setup(cmd="give", item=win, n=6)
    w.setup(cmd="give", item="torch", n=2)
    w.setup(cmd="give", item="iron_axe", n=1)
    w.setup(cmd="give", item="iron_pickaxe", n=1)

    if variant == "creeper_hole_patch":
        hx, hy, hz = bx + 1, by - 1, bz + 1
        w.setup(cmd="setblock", pos=[hx, hy, hz], block="air")
        w.setup(cmd="give", item="dirt", n=3)
        w.setup(cmd="chest", pos=[cx, cy, cz], items=[[wall, need_w], [floor, need_f]])
    elif variant == "obstacle_slope_clear":
        ox, oz = bx + 1, bz + 1
        w.setup(cmd="setblock", pos=[ox, by, oz], block=log_blk)
        w.setup(cmd="setblock", pos=[ox, by + 1, oz], block=log_blk)
        w.setup(cmd="chest", pos=[cx, cy, cz], items=[[wall, need_w], [floor, need_f]])
    else:
        logs_short = rng.choice([1, 2])
        short_planks = logs_short * 4
        chest_w = max(1, need_w - short_planks)
        for dy in range(logs_short + 1):
            w.setup(cmd="setblock", pos=[px - 4, py + dy, pz + 1], block=log_blk)
        w.setup(cmd="chest", pos=[cx, cy, cz], items=[[wall, chest_w], [floor, need_f]])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor(check_craft_ingredients=False, check_pickaxe_tier=True)
    obs0 = rec.add_obs()
    cref = find_obs_chest_ref(obs0) or "$c0"
    kw = dict(plan=plan, sx=sx, sy=sy, sz=sz, roof=roof, door=door, wall=wall, floor=floor, win=win, door_blk=door_blk, bed="red_bed", bx=bx, by=by, bz=bz, prot_side=prot_side, log_blk=log_blk, arch="shelter")
    rec.add_chat(player, _pick_order(rng, bank, FAM_RECOVERY, lang, kw))

    say0 = _pick_say(rng, bank, "say_plan", lang, kw)
    _emit_audited(rec, aud, [f"<say> {say0}", bp_line, f"<q> materials {plan}"], obs_text=obs0)
    use_think = rng.random() < 0.70
    dpo: List[Dict[str, Any]] = []

    if variant == "creeper_hole_patch":
        _emit_audited(rec, aud, [f"<act> take {wall} n={need_w} chest={cref} expect: have({wall})>=+{need_w} in 15s"], obs_text=_last_obs(rec), expect_ok=True)
        _emit_audited(rec, aud, [f"<act> take {floor} n={need_f} chest={cref} expect: have({floor})>=+{need_f} in 15s"], obs_text=_last_obs(rec), expect_ok=True)
        prompt_fix = "\n".join(rec.full_lines) + "\n"
        ch_a = f"<act> place dirt at=({hx},{hy},{hz}) expect: ok in 8s"
        rj_a = f"<act> build {plan} at=({bx},{by},{bz}) facing={door} expect: built({plan})>=100 in 3m"
        th_a = f"<think> patch creeper hole at ({hx},{hy},{hz}) before build"
        # Use shared length matching: if rj_a slightly longer, keep both without/with think
        if _len_diff_ratio(ch_a, rj_a) > 0.35:
            ch_a = f"<act> place dirt at=({hx},{hy},{hz}) expect: ok in 15s"
        ch, rj = _pad_match(th_a, ch_a, rj_a, use_think)
        dpo.append(_make_dpo(f"dpo_w2r_{seed}", ep_id, "patch_hole_before_build", seed, [player], prompt_fix, ch, rj, "build_over_hole"))
        _emit_audited(rec, aud, ([th_a] if use_think else []) + [ch_a], obs_text=_last_obs(rec), expect_ok=True)
    elif variant == "obstacle_slope_clear":
        prompt_fix = "\n".join(rec.full_lines) + "\n"
        ch_a = f"<act> dig (({ox},{by},{oz}),({ox},{by+1},{oz})) expect: ok in 15s"
        if prot_side == "east":
            rj_a = f"<act> dig (({ox},{by},{oz}),({bx+sx},{by+1},{oz})) expect: ok in 15s"
        else:
            rj_a = f"<act> dig (({ox},{by},{oz}),({ox},{by+1},{bz+sz})) expect: ok in 15s"
        th_a = f"<think> clear {log_blk} inside site, avoid {prot_side} zone"
        ch, rj = _pad_match(th_a, ch_a, rj_a, use_think)
        dpo.append(_make_dpo(f"dpo_w2r_{seed}", ep_id, "safe_clear_vs_protected_grief", seed, [player], prompt_fix, ch, rj, "protected_zone_grief"))
        dig_out = _emit_audited(rec, aud, ([th_a] if use_think else []) + [ch_a], obs_text=_last_obs(rec), expect_ok=True)
        assert not any(("gold_block" in l or "stone_bricks" in l) for l in dig_out if l.startswith("<res>"))
        _emit_audited(rec, aud, [f"<act> take {wall} n={need_w} chest={cref} expect: have({wall})>=+{need_w} in 15s"], obs_text=_last_obs(rec), expect_ok=True)
        _emit_audited(rec, aud, [f"<act> take {floor} n={need_f} chest={cref} expect: have({floor})>=+{need_f} in 15s"], obs_text=_last_obs(rec), expect_ok=True)
    else:
        _emit_audited(rec, aud, [f"<act> take {wall} n={chest_w} chest={cref} expect: have({wall})>=+{chest_w} in 15s"], obs_text=_last_obs(rec), expect_ok=True)
        _emit_audited(rec, aud, [f"<act> take {floor} n={need_f} chest={cref} expect: have({floor})>=+{need_f} in 15s"], obs_text=_last_obs(rec), expect_ok=True)
        prompt_fix = "\n".join(rec.full_lines) + "\n"
        ch_a = f"<act> mine {log_blk} n={logs_short} expect: have({log_blk})>=+{logs_short} in 30s"
        rj_a = f"<act> build {plan} at=({bx},{by},{bz}) facing={door} expect: built({plan})>=100 in 3m"
        th_a = f"<think> missing {wall}, mine {log_blk} exact deficit first"
        ch, rj = _pad_match(th_a, ch_a, rj_a, use_think)
        dpo.append(_make_dpo(f"dpo_w2r_{seed}", ep_id, "recompute_deficit_before_build", seed, [player], prompt_fix, ch, rj, "sterile_build_missing_mats"))
        _emit_audited(rec, aud, ([th_a] if use_think else []) + [ch_a], obs_text=_last_obs(rec), expect_ok=True)
        _emit_audited(rec, aud, [f"<act> craft {wall} n={short_planks} expect: have({wall})>=+{short_planks} in 10s"], obs_text=_last_obs(rec), expect_ok=True)

    b_out = _emit_audited(rec, aud, [f"<act> build {plan} at=({bx},{by},{bz}) facing={door} expect: built({plan})>=100 in 3m"], obs_text=_last_obs(rec), expect_ok=True)
    _verify_build_ok(b_out)

    cells = _find_free_interior_cells(rec.w, bx, by, bz, sx, sz, 1, y_off=1)
    if not cells:
        raise ValueError("No free interior torch cell")
    tx, ty, tz = cells[0]
    t_out = _emit_audited(rec, aud, [f"<act> place torch at=({tx},{ty},{tz}) expect: ok in 8s"], obs_text=_last_obs(rec), expect_ok=True)
    _verify_torch_ok(t_out)

    say_done = _pick_say(rng, bank, "say_done", lang, {**kw, "ty": ty})
    _emit_audited(rec, aud, [f"<say> {say_done}", f"<act> wait 1s expect: built({plan})>=100 in 5s"], obs_text=_last_obs(rec), expect_ok=True)
    return rec, dpo, aud, {"family": FAM_RECOVERY, "variant": variant, "ep_id": ep_id, "lang": lang, "actors": [player], "size": f"{sx}x{sy}x{sz}", "roof": roof, "door": door, "torch_pos": [tx, ty, tz], "protected_grief": False, "built_ok": True}


# ---------------------------------------------------------------------------
# Family 4 — malformed_dsl_self_repair (build / place / mine parse errors)
# ---------------------------------------------------------------------------

def gen_malformed_dsl_repair(seed: int, rng: random.Random, bank: Dict[str, Any], idx: int):
    assert_w2_p2_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    verb_mode = ("build_bp", "place", "mine")[idx % 3]
    sx, sy, sz = FURN_SIZES[idx % len(FURN_SIZES)]
    roof = ROOFS[(idx // 3 + seed) % len(ROOFS)]
    door = DOORS[(idx + seed) % len(DOORS)]
    wall = rng.choice(WALLS)
    floor = rng.choice(FLOORS)
    win = rng.choice(WINDOWS)
    door_blk = WALL_TO_DOOR[wall]
    log_blk = WALL_TO_LOG[wall]
    plan = f"{rng.choice(STEMS)}_{sx}x{sz}_{seed % 997}"
    ep_id = f"v9w2_syn_{verb_mode}_{seed}"

    w, (px, py, pz) = _make_world(seed, player, radius=11)
    bx, by, bz = px + 1, py, pz - 1
    cx, cy, cz = px - 3, py, pz - 2
    bp_line = _make_single_bp(plan, sx, sy, sz, wall, floor, win, door_blk, door, roof)
    probe = w.clone()
    probe.do(bp_line)
    mats0 = _parse_materials(probe.do(f"<q> materials {plan}"))
    need_w = mats0.get(wall, (0, 24))[1]
    need_f = mats0.get(floor, (0, 16))[1]

    w.setup(cmd="give", item=door_blk, n=2)
    w.setup(cmd="give", item=win, n=6)
    w.setup(cmd="give", item="torch", n=2)
    w.setup(cmd="give", item="iron_axe", n=1)
    if verb_mode == "mine":
        logs_need = 1
        w.setup(cmd="setblock", pos=[px - 4, py, pz + 1], block=log_blk)
        w.setup(cmd="setblock", pos=[px - 4, py + 1, pz + 1], block=log_blk)
        w.setup(cmd="chest", pos=[cx, cy, cz], items=[[wall, max(1, need_w - 4)], [floor, need_f]])
    else:
        w.setup(cmd="chest", pos=[cx, cy, cz], items=[[wall, need_w], [floor, need_f]])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor(check_craft_ingredients=False, check_pickaxe_tier=True)
    obs0 = rec.add_obs()
    cref = find_obs_chest_ref(obs0) or "$c0"
    kw = dict(plan=plan, sx=sx, sy=sy, sz=sz, roof=roof, door=door, wall=wall, floor=floor, win=win, door_blk=door_blk, bed="red_bed", bx=bx, by=by, bz=bz, prot_side="west", log_blk=log_blk, arch="shelter")
    rec.add_chat(player, _pick_order(rng, bank, FAM_REPAIR, lang, kw))

    use_think = rng.random() < 0.65
    say_rep = _pick_say(rng, bank, "say_repair", lang, kw)
    dpo: List[Dict[str, Any]] = []
    masked_bad_line = ""
    c = _bp_coords(sx, sy, sz, door)

    if verb_mode == "build_bp":
        bad_candidates = [
            ("bp_missing_size", f"<meta> blueprint {plan} ({sx}x{sz}) {{ palette w={wall} f={floor} g={win} d={door_blk} ; room w ((0,0,0),({c['xm1']},{c['ym1']},{c['zm1']})) floor=f door={door} roof={roof} }}"),
            ("bp_bad_roof", f"<meta> blueprint {plan} size=({sx},{sy},{sz}) {{ palette w={wall} f={floor} g={win} d={door_blk} ; room w ((0,0,0),({c['xm1']},{c['ym1']},{c['zm1']})) floor=f door={door} roof=pyramid ; window g (({c['wx1']},1,{c['wz1']}),({c['wx2']},1,{c['wz2']})) ; door d ({c['dx']},1,{c['dz']}) facing={door} }}"),
            ("bp_rel_coord", f"<meta> blueprint {plan} size=({sx},{sy},{sz}) {{ palette w={wall} f={floor} g={win} d={door_blk} ; room w ((~0,~0,~0),({c['xm1']},{c['ym1']},{c['zm1']})) floor=f door={door} roof={roof} ; window g (({c['wx1']},1,{c['wz1']}),({c['wx2']},1,{c['wz2']})) ; door d ({c['dx']},1,{c['dz']}) facing={door} }}"),
            ("bp_upper_block", f"<meta> blueprint {plan} size=({sx},{sy},{sz}) {{ palette w=Oak_Planks f={floor} g={win} d={door_blk} ; room w ((0,0,0),({c['xm1']},{c['ym1']},{c['zm1']})) floor=f door={door} roof={roof} ; window g (({c['wx1']},1,{c['wz1']}),({c['wx2']},1,{c['wz2']})) ; door d ({c['dx']},1,{c['dz']}) facing={door} }}"),
        ]
        fault_tag, bad_line = rng.choice(bad_candidates)
        err = str(parse.parse_segment(bad_line, rec.pilot.ctx()).get("error") or "syntax error")
        rec.full_lines.extend([bad_line, "<eot>", f"<res> failed parse: {err}"])
        rec.masked_turn_indices.append(0)
        rec.has_ttf = True
        rec._turn_idx += 1
        masked_bad_line = bad_line

        prompt_rep = "\n".join(rec.full_lines) + "\n"
        th_rep = f"<think> fix {fault_tag}: valid size/palette/local coords"
        ch, rj = _pad_match(th_rep, f"<say> {say_rep}\n{bp_line}\n<q> materials {plan}", f"<say> {say_rep}\n{bad_line}\n<q> materials {plan}", use_think)
        dpo.append(_make_dpo(f"dpo_w2s_{seed}", ep_id, f"syntax_repair_{fault_tag}", seed, [player], prompt_rep, ch, rj, "malformed_dsl_repeat", req_rej_invalid_js=True))
        _emit_audited(rec, aud, ([th_rep] if use_think else []) + [f"<say> {say_rep}", bp_line, f"<q> materials {plan}"], obs_text=obs0, corrective=True)
        _emit_audited(rec, aud, [f"<act> take {wall} n={need_w} chest={cref} expect: have({wall})>=+{need_w} in 15s"], obs_text=_last_obs(rec), expect_ok=True)
        _emit_audited(rec, aud, [f"<act> take {floor} n={need_f} chest={cref} expect: have({floor})>=+{need_f} in 15s"], obs_text=_last_obs(rec), expect_ok=True)
        b_out = _emit_audited(rec, aud, [f"<act> build {plan} at=({bx},{by},{bz}) facing={door} expect: built({plan})>=100 in 3m"], obs_text=_last_obs(rec), expect_ok=True)
        _verify_build_ok(b_out)
        cells = _find_free_interior_cells(rec.w, bx, by, bz, sx, sz, 1, y_off=1)
        if not cells:
            raise ValueError("No free interior torch cell")
        tx, ty, tz = cells[0]
        _verify_torch_ok(_emit_audited(rec, aud, [f"<act> place torch at=({tx},{ty},{tz}) expect: ok in 8s"], obs_text=_last_obs(rec), expect_ok=True))

    elif verb_mode == "place":
        say0 = _pick_say(rng, bank, "say_plan", lang, kw)
        _emit_audited(rec, aud, [f"<say> {say0}", bp_line, f"<q> materials {plan}"], obs_text=obs0)
        _emit_audited(rec, aud, [f"<act> take {wall} n={need_w} chest={cref} expect: have({wall})>=+{need_w} in 15s"], obs_text=_last_obs(rec), expect_ok=True)
        _emit_audited(rec, aud, [f"<act> take {floor} n={need_f} chest={cref} expect: have({floor})>=+{need_f} in 15s"], obs_text=_last_obs(rec), expect_ok=True)
        b_out = _emit_audited(rec, aud, [f"<act> build {plan} at=({bx},{by},{bz}) facing={door} expect: built({plan})>=100 in 3m"], obs_text=_last_obs(rec), expect_ok=True)
        _verify_build_ok(b_out)
        cells = _find_free_interior_cells(rec.w, bx, by, bz, sx, sz, 1, y_off=1)
        if not cells:
            raise ValueError("No free interior torch cell")
        tx, ty, tz = cells[0]
        bad_places = [
            ("place_upper_id", f"<act> place Torch at=({tx},{ty},{tz}) expect: ok in 8s"),
            ("place_missing_expect", f"<act> place torch at=({tx},{ty},{tz})"),
            ("place_bad_pos", f"<act> place torch at=({tx},{ty}) expect: ok in 8s"),
            ("place_unknown_kw", f"<act> place torch pos=({tx},{ty},{tz}) expect: ok in 8s"),
        ]
        fault_tag, bad_line = rng.choice(bad_places)
        err = str(parse.parse_segment(bad_line, rec.pilot.ctx()).get("error") or "invalid place syntax")
        rec.masked_turn_indices.append(rec._turn_idx)
        rec.has_ttf = True
        rec._turn_idx += 1
        rec.full_lines.extend([bad_line, "<eot>", f"<res> failed parse: {err}"])
        masked_bad_line = bad_line

        prompt_rep = "\n".join(rec.full_lines) + "\n"
        good_t = f"<act> place torch at=({tx},{ty},{tz}) expect: ok in 8s"
        th_rep = f"<think> fix {fault_tag}: lowercase block, at=(x,y,z), expect:"
        ch, rj = _pad_match(th_rep, f"<say> {say_rep}\n{good_t}", f"<say> {say_rep}\n{bad_line}", use_think)
        dpo.append(_make_dpo(f"dpo_w2s_{seed}", ep_id, f"syntax_repair_{fault_tag}", seed, [player], prompt_rep, ch, rj, "malformed_dsl_repeat", req_rej_invalid_js=True))
        _verify_torch_ok(_emit_audited(rec, aud, ([th_rep] if use_think else []) + [f"<say> {say_rep}", good_t], obs_text=_last_obs(rec), corrective=True, expect_ok=True))

    else:  # mine
        say0 = _pick_say(rng, bank, "say_plan", lang, kw)
        _emit_audited(rec, aud, [f"<say> {say0}", bp_line, f"<q> materials {plan}"], obs_text=obs0)
        chest_w = max(1, need_w - 4)
        _emit_audited(rec, aud, [f"<act> take {wall} n={chest_w} chest={cref} expect: have({wall})>=+{chest_w} in 15s"], obs_text=_last_obs(rec), expect_ok=True)
        _emit_audited(rec, aud, [f"<act> take {floor} n={need_f} chest={cref} expect: have({floor})>=+{need_f} in 15s"], obs_text=_last_obs(rec), expect_ok=True)

        bad_mines = [
            ("mine_bad_kw", f"<act> mine {log_blk} count=1 expect: have({log_blk})>=+1 in 30s"),
            ("mine_str_n", f"<act> mine {log_blk} n=one expect: have({log_blk})>=+1 in 30s"),
            ("mine_missing_expect", f"<act> mine {log_blk} n=1"),
            ("mine_upper_id", f"<act> mine {log_blk.title()} n=1 expect: have({log_blk})>=+1 in 30s"),
        ]
        fault_tag, bad_line = rng.choice(bad_mines)
        err = str(parse.parse_segment(bad_line, rec.pilot.ctx()).get("error") or "invalid mine syntax")
        rec.masked_turn_indices.append(rec._turn_idx)
        rec.has_ttf = True
        rec._turn_idx += 1
        rec.full_lines.extend([bad_line, "<eot>", f"<res> failed parse: {err}"])
        masked_bad_line = bad_line

        prompt_rep = "\n".join(rec.full_lines) + "\n"
        good_m = f"<act> mine {log_blk} n=1 expect: have({log_blk})>=+1 in 30s"
        th_rep = f"<think> fix {fault_tag}: use n=INT, lowercase id, expect:"
        ch, rj = _pad_match(th_rep, f"<say> {say_rep}\n{good_m}", f"<say> {say_rep}\n{bad_line}", use_think)
        dpo.append(_make_dpo(f"dpo_w2s_{seed}", ep_id, f"syntax_repair_{fault_tag}", seed, [player], prompt_rep, ch, rj, "malformed_dsl_repeat", req_rej_invalid_js=True))
        _emit_audited(rec, aud, ([th_rep] if use_think else []) + [f"<say> {say_rep}", good_m], obs_text=_last_obs(rec), corrective=True, expect_ok=True)
        _emit_audited(rec, aud, [f"<act> craft {wall} n=4 expect: have({wall})>=+4 in 10s"], obs_text=_last_obs(rec), expect_ok=True)
        b_out = _emit_audited(rec, aud, [f"<act> build {plan} at=({bx},{by},{bz}) facing={door} expect: built({plan})>=100 in 3m"], obs_text=_last_obs(rec), expect_ok=True)
        _verify_build_ok(b_out)
        cells = _find_free_interior_cells(rec.w, bx, by, bz, sx, sz, 1, y_off=1)
        if not cells:
            raise ValueError("No free interior torch cell")
        tx, ty, tz = cells[0]
        _verify_torch_ok(_emit_audited(rec, aud, [f"<act> place torch at=({tx},{ty},{tz}) expect: ok in 8s"], obs_text=_last_obs(rec), expect_ok=True))

    say_done = _pick_say(rng, bank, "say_done", lang, {**kw, "ty": ty})
    _emit_audited(rec, aud, [f"<say> {say_done}", f"<act> wait 1s expect: built({plan})>=100 in 5s"], obs_text=_last_obs(rec), expect_ok=True)
    return rec, dpo, aud, {"family": FAM_REPAIR, "variant": f"{verb_mode}_{fault_tag}", "bad_line": masked_bad_line, "ep_id": ep_id, "lang": lang, "actors": [player], "size": f"{sx}x{sy}x{sz}", "roof": roof, "door": door, "torch_pos": [tx, ty, tz], "protected_grief": False, "built_ok": True}


# ---------------------------------------------------------------------------
# Node dsl/parse.js Batch Gate for DPO
# ---------------------------------------------------------------------------

def _validate_dpo_js(dpo_rows: List[Dict[str, Any]]) -> Tuple[int, int, List[str]]:
    reqs: List[Dict[str, Any]] = []
    for r in dpo_rows:
        bps = re.findall(r"<meta>\s+blueprint\s+([a-z0-9_]+)", r["prompt"])
        players = sorted(set(re.findall(r"<chat\s+([A-Za-z0-9_]+)>", r["prompt"]) + list(r.get("actors") or [])))
        ctx = {
            "blueprints": list(dict.fromkeys(bps)),
            "places": [],
            "routines": [],
            "players": players,
            "refs": {"b": 32, "e": 16, "c": 8},
        }
        reqs.append({"kind": "turn", "src": r["chosen"], "ctx": ctx})
        reqs.append({"kind": "turn", "src": r["rejected"], "ctx": ctx})

    payload = "\n".join(json.dumps(x) for x in reqs) + "\n"
    proc = subprocess.run(
        ["node", str(ROOT / "dsl" / "parse.js")],
        input=payload, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, check=True,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == len(reqs)
    errs: List[str] = []
    ch_ok = 0
    rj_inv_ok = 0
    for i, r in enumerate(dpo_rows):
        cr = json.loads(lines[2 * i])
        rr = json.loads(lines[2 * i + 1])
        if not cr.get("ok"):
            errs.append(f"{r['id']} chosen invalid: {cr.get('error')}")
        else:
            ch_ok += 1
        if r.get("req_rej_invalid_js"):
            if rr.get("ok"):
                errs.append(f"{r['id']} rejected should be invalid JS!")
            else:
                rj_inv_ok += 1
    return ch_ok, rj_inv_ok, errs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-family", type=int, default=300)
    ap.add_argument("--no-subq", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9_w2" / "p2")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20260922)
    idx = DecontaminationIndex(ROOT)
    bank, subq_stats = load_or_build_subq_bank(args.out_dir, use_subq=not args.no_subq)

    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    js_turns: List[Dict[str, Any]] = []
    masked_bad_lines: List[str] = []
    fam_counts: Counter[str] = Counter()
    dpo_cat_counts: Counter[str] = Counter()
    size_counts: Counter[str] = Counter()
    roof_counts: Counter[str] = Counter()
    door_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    turn_counts: List[int] = []
    ldr_list: List[float] = []
    aud_crit = 0
    aud_warn = 0
    leaks_dropped = 0
    retries = 0
    cursor = W2_P2_SEED_MIN

    specs: List[Tuple[Callable[..., Any], str]] = [
        (gen_furnished_shelter, FAM_FURNISHED),
        (gen_two_story_tworoom, FAM_TWO_STORY),
        (gen_mid_build_recovery, FAM_RECOVERY),
        (gen_malformed_dsl_repair, FAM_REPAIR),
    ]
    for gen_fn, fam_name in specs:
        made = 0
        attempts = 0
        print(f"[gen] {fam_name}: target={args.per_family}", flush=True)
        while made < args.per_family and attempts < args.per_family * 6:
            if cursor > W2_P2_SEED_MAX:
                raise RuntimeError("Exhausted seed range 1160000..1179999")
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
            if aud.critical_count > 0 or not pairs:
                retries += 1
                continue

            ep_id = meta["ep_id"]
            raw_ep, jt = rec.build_record(
                ep_id=ep_id, root_id=ep_id, parent_id=None,
                cluster_id=f"{fam_name}_{seed}", family=fam_name,
                subfamily=meta.get("variant") or fam_name,
                seed=seed, actors=meta["actors"], lang=meta["lang"],
                night_category=None,
                evidence={
                    "engine": "rust_m2x_sim_v9_w2_p2",
                    "size": meta["size"], "roof": meta["roof"], "door": meta["door"],
                    "torch_pos": meta["torch_pos"],
                    "protected_grief": meta["protected_grief"],
                    "built_ok": meta["built_ok"],
                },
            )
            if _PLACEHOLDER_RE.search(raw_ep.get("text", "")):
                retries += 1
                continue
            if not idx.check_record({"id": raw_ep["id"], "text": raw_ep["text"]})["ok"]:
                leaks_dropped += 1
                continue
            clean_pairs = [p for p in pairs if idx.check_record({"id": p["id"], "text": p["prompt"] + p["chosen"] + p["rejected"]})["ok"]]
            if len(clean_pairs) < len(pairs):
                leaks_dropped += (len(pairs) - len(clean_pairs))
                continue

            ser = serialize_record(raw_ep, stage="stage3_v9_w2_p2_arch_repair", sample_weight=1.0)
            sft_rows.append(ser)
            dpo_rows.extend(clean_pairs)
            for p in clean_pairs:
                dpo_cat_counts[p["category"]] += 1
                ldr_list.append(p["len_diff_ratio"])
            for t in jt:
                tc = dict(t)
                tc["ep_id"] = raw_ep["id"]
                js_turns.append(tc)
            if meta.get("bad_line"):
                masked_bad_lines.append(meta["bad_line"])

            fam_counts[fam_name] += 1
            size_counts[meta["size"]] += 1
            roof_counts[meta["roof"]] += 1
            door_counts[meta["door"]] += 1
            lang_counts[meta["lang"]] += 1
            turn_counts.append(rec._turn_idx)
            aud_crit += aud.critical_count
            aud_warn += (len(aud.violations) - aud.critical_count)
            made += 1
        if made < args.per_family:
            raise RuntimeError(f"{fam_name} only produced {made}/{args.per_family}")
        print(f"[gen] {fam_name}: DONE {made}/{args.per_family}", flush=True)

    # Gate 1: Node dsl/parse.js on ALL valid SFT turns
    print(f"[gate] Node parse.js checking {len(js_turns)} valid SFT turns...", flush=True)
    js_checked = 0
    js_errs: List[Any] = []
    for start in range(0, len(js_turns), 3000):
        cn, ce = validate_turns_js_batch(js_turns[start : start + 3000])
        js_checked += cn
        js_errs.extend(ce)
    if js_errs:
        raise RuntimeError(f"Node parse.js rejected {len(js_errs)} SFT turns: {js_errs[:5]}")

    # Gate 2: Node dsl/parse.js on ALL DPO pairs
    print(f"[gate] Node parse.js checking {len(dpo_rows)} DPO pairs...", flush=True)
    dpo_ch_ok, dpo_rj_inv_ok, dpo_errs = _validate_dpo_js(dpo_rows)
    if dpo_errs:
        raise RuntimeError(f"Node parse.js DPO errors ({len(dpo_errs)}): {dpo_errs[:5]}")

    # Gate 3: Confirm masked repair lines are genuinely invalid in Node parse.js
    if masked_bad_lines:
        empty_ctx = {"blueprints": [], "places": [], "routines": [], "players": [], "refs": {"b": 0, "e": 0, "c": 0}}
        pl = "\n".join(json.dumps({"kind": "segment", "src": b, "ctx": empty_ctx}) for b in masked_bad_lines) + "\n"
        mp = subprocess.run(["node", str(ROOT / "dsl" / "parse.js")], input=pl, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, check=True)
        bad_passed = sum(1 for ln in mp.stdout.splitlines() if ln.strip() and json.loads(ln).get("ok"))
        if bad_passed > 0:
            raise RuntimeError(f"{bad_passed}/{len(masked_bad_lines)} masked bad lines unexpectedly passed parse.js!")

    think_mismatch = sum(1 for r in dpo_rows if _has_think(r["chosen"]) != _has_think(r["rejected"]))
    max_ldr = max(ldr_list) if ldr_list else 0.0
    assert think_mismatch == 0 and max_ldr <= 0.35

    sft_path = args.out_dir / "p2_w2_sft.jsonl"
    dpo_path = args.out_dir / "p2_w2_dpo.jsonl"
    rep_path = args.out_dir / "p2_w2_report.json"
    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for r in dpo_rows:
            fh.write(json.dumps({k: v for k, v in r.items() if k != "req_rej_invalid_js"}, ensure_ascii=False) + "\n")

    report = {
        "wave": "wave2",
        "pillar": "P2_F04_arch_repair",
        "seed_range": [W2_P2_SEED_MIN, cursor - 1],
        "sft_rows": len(sft_rows),
        "dpo_pairs": len(dpo_rows),
        "families": dict(fam_counts),
        "dpo_categories": dict(dpo_cat_counts),
        "sizes": dict(size_counts),
        "roofs": dict(roof_counts),
        "doors": dict(door_counts),
        "langs": dict(lang_counts),
        "turns": {"min": min(turn_counts), "max": max(turn_counts), "mean": round(sum(turn_counts) / max(1, len(turn_counts)), 3)},
        "dpo_format_match": {
            "think_parity_pct": 100.0 if think_mismatch == 0 else 0.0,
            "think_mismatch": think_mismatch,
            "len_diff_ratio_mean": round(sum(ldr_list) / max(1, len(ldr_list)), 4),
            "len_diff_ratio_max": round(max_ldr, 4),
            "think_pair_count": sum(1 for r in dpo_rows if r["has_think"]),
        },
        "gates": {
            "decontam_reserved_names": len(RESERVED_PLAYER_NAMES),
            "decontam_leaks_dropped": leaks_dropped,
            "decontam_leaks_in_output": 0,
            "sft_js_turns_checked": js_checked,
            "sft_js_errors": len(js_errs),
            "dpo_js_chosen_ok": dpo_ch_ok,
            "dpo_js_required_invalid_rejected_ok": dpo_rj_inv_ok,
            "dpo_js_errors": len(dpo_errs),
            "masked_bad_lines_all_invalid_js": len(masked_bad_lines),
            "rust_built_100_pct": 100.0,
            "protected_zone_grief_count": 0,
            "groundedness_critical_count": aud_crit,
            "groundedness_warning_count": aud_warn,
            "retries": retries,
        },
        "subq_stats": subq_stats,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "outputs": {
            "sft": str(sft_path),
            "dpo": str(dpo_path),
            "bank": str(args.out_dir / "subq_arch_bank.json"),
            "report": str(rep_path),
        },
    }
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
