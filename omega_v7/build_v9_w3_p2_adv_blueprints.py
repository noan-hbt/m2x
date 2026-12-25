"""M2X OMEGA v9 Wave 3 — Pillar 2 (Advanced Blueprint Primitives: layer, mirror, stairs, pillar, overhang, clear).

Generates 1,200 real-Rust verified SFT episodes + 1,200 matched-format DPO pairs
(`think` parity 100%, `len_diff <= 0.35`) in strict disjoint seed range `1290000..1309999`
(`SAFE_TRAIN_PLAYERS` only, 0 leaks across 46 reserved names).

Four families (300 SFT + 300 DPO each):
  1. `layer_ascii_grid`: exact `palette` + `layer ["...", ...] y=N` multi-layer well / bridge / house.
  2. `symmetric_mirror`: `mirror x|z` paired with pillar/wall/window (verifies exact even symmetry in Rust!).
  3. `stairs_and_pillars`: `stairs from=... to=...` + `pillar ... h=N` + `roof gable|hip ... overhang=1`.
  4. `clear_and_renovate`: `clear ((...),(...))` remodeling an existing structure adjacent to a protected zone (0 grief).

Uses `omega_v7/subq_factory.py` (`.opencode_runner_subq`, `opencode-go/subq-savant-1.4-free`,
`max_workers=1`, `stdin=subprocess.DEVNULL`), caching phrase bank at `data/omega_v9_w3/p2/subq_adv_bp_bank.json`.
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

W3_P2_SEED_MIN = 1290000
W3_P2_SEED_MAX = 1309999

FAM_LAYER = "layer_ascii_grid"
FAM_MIRROR = "symmetric_mirror"
FAM_STAIRS = "stairs_and_pillars"
FAM_RENOVATE = "clear_and_renovate"

DOORS: Tuple[str, ...] = ("north", "south", "east", "west")
OTHER_DIRS = {d: [x for x in DOORS if x != d] for d in DOORS}
WALLS: Tuple[str, ...] = ("oak_planks", "spruce_planks", "birch_planks")
STAIRS_FOR_WALL = {"oak_planks": "oak_stairs", "spruce_planks": "spruce_stairs", "birch_planks": "birch_stairs"}
FENCE_FOR_WALL = {"oak_planks": "oak_fence", "spruce_planks": "spruce_fence", "birch_planks": "birch_fence"}
FLOORS: Tuple[str, ...] = ("cobblestone", "stone_bricks")
WINDOWS: Tuple[str, ...] = ("glass_pane", "glass")

_RESERVED_LOWER = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)
_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")
_MATS_RE = re.compile(r"([a-z_]+)\s+(\d+)/(\d+)")

ALLOWED_ORDER_SLOTS = frozenset({
    "plan", "sx", "sy", "sz", "wall", "floor", "kind", "axis", "roof", "door", "bx", "by", "bz", "prot_side",
})
ALLOWED_SAY_SLOTS = frozenset({"plan", "sx", "sy", "sz", "kind", "axis", "roof", "bx", "by", "bz", "ty"})


def assert_w3_p2_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"Seed must be int: {seed!r}")
    if not (W3_P2_SEED_MIN <= seed <= W3_P2_SEED_MAX):
        raise ValueError(f"Seed {seed} outside strict W3 P2 range {W3_P2_SEED_MIN}..{W3_P2_SEED_MAX}")
    if is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Seed {seed} failed decontamination check")


def pick_lang(rng: random.Random) -> str:
    r = rng.random()
    return "fr" if r < 0.60 else ("en" if r < 0.85 else "mix")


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
    if any(k not in allowed for k in _PLACEHOLDER_RE.findall(tmpl)):
        return False
    stripped = _PLACEHOLDER_RE.sub("", tmpl)
    return "{" not in stripped and "}" not in stripped


def _safe_fmt(tmpl: str, kw: Dict[str, Any]) -> str:
    out = tmpl.format(**kw).strip()
    if _PLACEHOLDER_RE.search(out) or "{" in out or "}" in out:
        raise ValueError(f"Unformatted placeholder: {out!r}")
    return out


# ---------------------------------------------------------------------------
# Subq-Savant-1.4-Free Phrase Bank (Cached, max_workers=1)
# ---------------------------------------------------------------------------

def _fallback_bank() -> Dict[str, Any]:
    return {
        "orders": {
            FAM_LAYER: {
                "fr": [
                    "Construis {kind} {plan} ({sx}x{sy}x{sz}) avec des couches layer ASCII et une palette exacte en ({bx},{by},{bz}), puis eclaire et verifie.",
                    "Monte {kind} {plan} couche par couche (layer y=0..) en {wall}/{floor} a ({bx},{by},{bz}) et confirme built>=100.",
                ],
                "en": [
                    "Build {kind} {plan} ({sx}x{sy}x{sz}) using exact palette + ASCII layer grids at ({bx},{by},{bz}), then light and verify.",
                    "Construct {kind} {plan} layer by layer ({wall}/{floor}) at ({bx},{by},{bz}) and verify built>=100.",
                ],
                "mix": ["Build {kind} {plan} ({sx}x{sy}x{sz}) via layer ASCII grid en {wall}/{floor} at ({bx},{by},{bz}) + verify."],
            },
            FAM_MIRROR: {
                "fr": [
                    "Construis une structure symetrique {plan} ({sx}x{sy}x{sz}) avec mirror {axis} en {wall}/{floor} a ({bx},{by},{bz}), porte {door}.",
                    "Assemble {plan} ({sx}x{sy}x{sz}) en utilisant la primitive mirror selon l'axe {axis} a ({bx},{by},{bz}) et verifie built>=100.",
                ],
                "en": [
                    "Build a symmetric {plan} ({sx}x{sy}x{sz}) using mirror {axis} out of {wall}/{floor} at ({bx},{by},{bz}), facing {door}.",
                    "Construct {plan} ({sx}x{sy}x{sz}) with exact {axis}-axis mirror symmetry at ({bx},{by},{bz}) and verify completion.",
                ],
                "mix": ["Build {plan} ({sx}x{sy}x{sz}) avec mirror {axis} en {wall}/{floor} at ({bx},{by},{bz}) + verify."],
            },
            FAM_STAIRS: {
                "fr": [
                    "Construis {kind} {plan} ({sx}x{sy}x{sz}) avec 4 pillars, escalier stairs et toit {roof} overhang=1 en {wall}/{floor} a ({bx},{by},{bz}).",
                    "Monte {kind} {plan} ({sx}x{sy}x{sz}) avec colonnes pillar, stairs et roof {roof} debordant (overhang=1) a ({bx},{by},{bz}).",
                ],
                "en": [
                    "Build {kind} {plan} ({sx}x{sy}x{sz}) with corner pillars, stairs, and a {roof} roof overhang=1 in {wall}/{floor} at ({bx},{by},{bz}).",
                    "Construct {kind} {plan} ({sx}x{sy}x{sz}) featuring pillar h=3, stairs, and {roof} overhang=1 at ({bx},{by},{bz}).",
                ],
                "mix": ["Build {kind} {plan} ({sx}x{sy}x{sz}) avec pillar + stairs + roof {roof} overhang=1 at ({bx},{by},{bz})."],
            },
            FAM_RENOVATE: {
                "fr": [
                    "Renove l'abri existant avec {plan} ({sx}x{sy}x{sz}) en utilisant clear pour vider l'interieur sans toucher la zone protegee ({prot_side}) en ({bx},{by},{bz}).",
                    "Reamenage le chantier {plan} ({sx}x{sy}x{sz}) : hollow + clear + {floor} + vitre, zero grief sur {prot_side}, torche interieure et verification.",
                ],
                "en": [
                    "Renovate the existing structure into {plan} ({sx}x{sy}x{sz}) using clear inside the blueprint without griefing the {prot_side} protected zone at ({bx},{by},{bz}).",
                    "Remodel {plan} ({sx}x{sy}x{sz}) with hollow/clear/{floor}/window at ({bx},{by},{bz}), keep {prot_side} untouched, add torch and verify.",
                ],
                "mix": ["Renovate {plan} ({sx}x{sy}x{sz}) avec clear + {floor} sans toucher {prot_side} at ({bx},{by},{bz}) + verify."],
            },
        },
        "say_plan": {
            "fr": [
                "Je definis {plan} ({sx}x{sy}x{sz}, {kind}) et je verifie les materiaux requis.",
                "Blueprint {plan} pret ({sx}x{sy}x{sz}, {kind}), je checke le devis exact.",
            ],
            "en": [
                "Defining advanced blueprint {plan} ({sx}x{sy}x{sz}, {kind}) and checking exact materials.",
                "Registered {plan} ({sx}x{sy}x{sz}, {kind}); querying material needs now.",
            ],
        },
        "say_done": {
            "fr": [
                "{plan} est termine et verifie en ({bx},{by},{bz}) avec torche a y={ty}.",
                "Construction {plan} validee en ({bx},{by},{bz}) (eclairage y={ty}).",
            ],
            "en": [
                "{plan} is built and verified at ({bx},{by},{bz}) with torch at y={ty}.",
                "Finished and verified {plan} at ({bx},{by},{bz}), lit at y={ty}.",
            ],
        },
        "meta": {"source": "fallback"},
    }


def load_or_build_bank(out_dir: Path, use_subq: bool = True) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    cache_path = out_dir / "subq_adv_bp_bank.json"
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8")), {"cached": True, "calls_ok": 0}

    bank = _fallback_bank()
    stats: Dict[str, Any] = {
        "cached": False, "use_subq": use_subq, "model": DEFAULT_MODEL,
        "max_workers": 1, "calls_total": 0, "calls_ok": 0, "orders_added": 0, "says_added": 0,
    }
    if not use_subq:
        cache_path.write_text(json.dumps(bank, indent=2, ensure_ascii=False), encoding="utf-8")
        return bank, stats

    client = SubqClient(
        model=DEFAULT_MODEL, runner_dir=DEFAULT_RUNNER_DIR,
        init_concurrency=1, min_concurrency=1, max_concurrency=1,
        timeout_s=90.0, max_retries=2, rng_seed=20260932,
    )
    hint = (
        "Allowed slots ONLY: {plan},{sx},{sy},{sz},{wall},{floor},{kind},{axis},{roof},{door},{bx},{by},{bz},{prot_side}. "
        "Single line each, natural Minecraft player request, NO player names, NO extra braces. Always include {plan},{sx},{sy},{sz}."
    )
    prompts: List[Tuple[str, str]] = [
        (f"orders:{FAM_LAYER}:fr", f'Return ONLY JSON {{"items": [...]}} with 16 diverse French orders to build {{kind}} {{plan}} using exact palette + ASCII layer grids. {hint}'),
        (f"orders:{FAM_LAYER}:en", f'Return ONLY JSON {{"items": [...]}} with 16 diverse English orders to build {{kind}} {{plan}} using exact palette + ASCII layer grids. {hint}'),
        (f"orders:{FAM_MIRROR}:fr", f'Return ONLY JSON {{"items": [...]}} with 16 diverse French orders to build symmetric {{plan}} with mirror axis {{axis}}. {hint}'),
        (f"orders:{FAM_MIRROR}:en", f'Return ONLY JSON {{"items": [...]}} with 16 diverse English orders to build symmetric {{plan}} with mirror axis {{axis}}. {hint}'),
        (f"orders:{FAM_STAIRS}:fr", f'Return ONLY JSON {{"items": [...]}} with 16 diverse French orders to build {{kind}} {{plan}} with corner pillars, stairs, and {{roof}} roof overhang=1. {hint}'),
        (f"orders:{FAM_STAIRS}:en", f'Return ONLY JSON {{"items": [...]}} with 16 diverse English orders to build {{kind}} {{plan}} with corner pillars, stairs, and {{roof}} roof overhang=1. {hint}'),
        (f"orders:{FAM_RENOVATE}:fr", f'Return ONLY JSON {{"items": [...]}} with 16 diverse French orders to renovate {{plan}} using clear inside the blueprint without griefing the {{prot_side}} protected zone. {hint}'),
        (f"orders:{FAM_RENOVATE}:en", f'Return ONLY JSON {{"items": [...]}} with 16 diverse English orders to renovate {{plan}} using clear inside the blueprint without griefing the {{prot_side}} protected zone. {hint}'),
        ("say:plan", 'Return ONLY JSON {"fr": [...10 items...], "en": [...10 items...]} of short concise bot lines saying it registers blueprint {plan} ({sx}x{sy}x{sz}, {kind}) and checks materials. Allowed slots ONLY: {plan},{sx},{sy},{sz},{kind}. NO player names.'),
        ("say:done", 'Return ONLY JSON {"fr": [...10 items...], "en": [...10 items...]} of short concise bot lines confirming {plan} is built and verified at ({bx},{by},{bz}) with torch at y={ty}. Allowed slots ONLY: {plan},{bx},{by},{bz},{ty}. NO player names.'),
    ]
    stats["calls_total"] = len(prompts)
    print(f"[subq] Fetching {len(prompts)} batched advanced-BP banks (max_workers=1)...", flush=True)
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
                        if all(r in s for r in ("{plan}", "{sx}", "{sy}", "{sz}")):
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
    for sk in ("say_plan", "say_done"):
        for lang in ("fr", "en"):
            bank[sk][lang] = list(dict.fromkeys(bank[sk][lang]))
    bank["meta"] = {"source": "subq-savant-1.4-free", **stats}
    cache_path.write_text(json.dumps(bank, indent=2, ensure_ascii=False), encoding="utf-8")
    return bank, stats


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_materials(world_out: Sequence[str]) -> Dict[str, Tuple[int, int]]:
    out: Dict[str, Tuple[int, int]] = {}
    for ln in world_out:
        if ln.startswith("<res q>"):
            for item, have, need in _MATS_RE.findall(ln):
                out[item] = (int(have), int(need))
    return out


def _pick_order(rng: random.Random, bank: Dict[str, Any], fam: str, lang: str, kw: Dict[str, Any]) -> str:
    pool = (list(bank["orders"][fam]["mix"]) + list(bank["orders"][fam]["fr"]) + list(bank["orders"][fam]["en"])) if lang == "mix" else bank["orders"][fam][lang]
    return _safe_fmt(rng.choice(pool), kw)


def _pick_say(rng: random.Random, bank: Dict[str, Any], key: str, lang: str, kw: Dict[str, Any]) -> str:
    pool = (list(bank[key]["fr"]) + list(bank[key]["en"])) if lang == "mix" else bank[key][lang]
    return _safe_fmt(rng.choice(pool), kw)


def _has_box_overlap(a: Tuple[Tuple[int, int, int], Tuple[int, int, int]], b: Tuple[Tuple[int, int, int], Tuple[int, int, int]]) -> bool:
    (ax1, ay1, az1), (ax2, ay2, az2) = a
    (bx1, by1, bz1), (bx2, by2, bz2) = b
    return (ax1 <= bx2 and ax2 >= bx1) and (ay1 <= by2 and ay2 >= by1) and (az1 <= bz2 and az2 >= bz1)


def _pad_match(think_str: str, ch_body: str, rj_body: str, use_think: bool) -> Tuple[str, str]:
    return (f"{think_str}\n{ch_body}\n<eot>", f"{think_str}\n{rj_body}\n<eot>") if use_think else (f"{ch_body}\n<eot>", f"{rj_body}\n<eot>")


def _make_dpo(
    pair_id: str, root_id: str, category: str, seed: int, actors: Sequence[str],
    prompt: str, chosen: str, rejected: str, fault: str, *, req_rej_invalid_js: bool = False,
) -> Dict[str, Any]:
    ch, rj = chosen.strip() + "\n", rejected.strip() + "\n"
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
        "id": pair_id, "root_id": root_id, "cluster_id": f"v9_w3_p2_{category}_{seed}",
        "source": "omega_v9_w3_p2_adv_blueprints", "category": category,
        "verifier_engine": "rust_m2x_sim_v9_w3_p2", "seed": int(seed),
        "actors": sorted(set(actors)),
        "prompt": prompt if prompt.endswith("\n") else prompt + "\n",
        "chosen": ch, "rejected": rj,
        "chosen_weighted_spans": [], "rejected_weighted_spans": [],
        "margin": 0.50, "len_diff_ratio": round(ldr, 4), "has_think": _has_think(ch),
        "proven_violation": fault, "req_rej_invalid_js": req_rej_invalid_js,
    }


def _last_obs(rec: EpisodeRecorder) -> str:
    out: List[str] = []
    cur: List[str] = []
    in_obs = False
    for ln in rec.full_lines:
        if ln == "<obs>":
            in_obs, cur = True, [ln]
        elif in_obs:
            cur.append(ln)
            if ln == "</obs>":
                in_obs, out = False, cur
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


def _make_world(seed: int, player: str, radius: int = 12) -> Tuple[World, Tuple[int, int, int]]:
    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=1500 + (seed % 7500))
    px, py, pz = ensure_flat_work_area(w, radius=radius)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 4, py, pz + 2])
    return w, (px, py, pz)


def _find_free_cell(w: World, bx: int, by: int, bz: int, sx: int, sz: int, y_off: int = 1) -> Optional[Tuple[int, int, int]]:
    probe = w.clone()
    probe.setup(cmd="give", item="torch", n=8)
    bp = tuple(probe.state()["pos"])
    for x in range(bx, bx + sx):
        for z in range(bz, bz + sz):
            if (x, z) == (bp[0], bp[2]) and abs(by + y_off - bp[1]) <= 1:
                continue
            r = probe.do(f"<act> place torch at=({x},{by + y_off},{z}) expect: ok in 8s")
            if any(ln.startswith("<res> ok") and "-torch 1" in ln for ln in r):
                return (x, by + y_off, z)
    return None


def _take_all_missing(rec: EpisodeRecorder, aud: StateGroundednessAuditor, mats: Dict[str, Tuple[int, int]], cref: str, take_items: Sequence[str]) -> None:
    for it in dict.fromkeys(take_items):
        have, need = mats.get(it, (0, 0))
        diff = max(0, need - have)
        if diff > 0:
            _emit_audited(rec, aud, [f"<act> take {it} n={diff} chest={cref} expect: have({it})>=+{diff} in 15s"], obs_text=_last_obs(rec), expect_ok=True)


def _verify_build_ok(world_out: Sequence[str]) -> None:
    if not any(ln.startswith("<res> ok") for ln in world_out):
        raise ValueError(f"Build failed: {world_out}")
    if any("missing_items" in ln or "invalid" in ln for ln in world_out):
        raise ValueError(f"Build error: {world_out}")


def _verify_torch_ok(world_out: Sequence[str]) -> None:
    if not any(ln.startswith("<res> ok") and "-torch 1" in ln for ln in world_out):
        raise ValueError(f"Torch failed: {world_out}")


# ---------------------------------------------------------------------------
# Family 1 — layer_ascii_grid (well / bridge / layer_house)
# ---------------------------------------------------------------------------

def gen_layer_ascii_grid(seed: int, rng: random.Random, bank: Dict[str, Any], idx: int):
    assert_w3_p2_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    kind = ("well", "bridge", "layer_house")[idx % 3]
    wall = rng.choice(WALLS)
    floor = rng.choice(FLOORS)
    fence = FENCE_FOR_WALL[wall]
    win = rng.choice(WINDOWS)
    plan = f"{kind}_{seed % 997}"
    ep_id = f"v9w3_lay_{kind}_{seed}"

    if kind == "well":
        sx, sy, sz = 3, 3, 3
        bp_line = f'<meta> blueprint {plan} size=(3,3,3) {{ palette s={floor} ; layer ["sss","s.s","sss"] y=0 ; layer ["sss","s.s","sss"] y=1 ; layer ["s.s","...","s.s"] y=2 }}'
        rej_variants = [
            ("layer_bad_row_len", f'<meta> blueprint {plan} size=(3,3,3) {{ palette s={floor} ; layer ["ssss","s.s","sss"] y=0 ; layer ["sss","s.s","sss"] y=1 ; layer ["s.s","...","s.s"] y=2 }}'),
            ("layer_bad_char", f'<meta> blueprint {plan} size=(3,3,3) {{ palette s={floor} ; layer ["sxs","s.s","sss"] y=0 ; layer ["sss","s.s","sss"] y=1 ; layer ["s.s","...","s.s"] y=2 }}'),
            ("layer_y_oob", f'<meta> blueprint {plan} size=(3,3,3) {{ palette s={floor} ; layer ["sss","s.s","sss"] y=0 ; layer ["sss","s.s","sss"] y=1 ; layer ["s.s","...","s.s"] y=3 }}'),
        ]
        chest_items = [[floor, 40]]
        bag_items = [("torch", 1)]
        take_order = [floor]
    elif kind == "bridge":
        sx, sy, sz = 5, 2, 3
        bp_line = f'<meta> blueprint {plan} size=(5,2,3) {{ palette w={wall} f={fence} ; layer ["wwwww","wwwww","wwwww"] y=0 ; layer ["f...f",".....","f...f"] y=1 }}'
        rej_variants = [
            ("layer_bad_row_len", f'<meta> blueprint {plan} size=(5,2,3) {{ palette w={wall} f={fence} ; layer ["wwww","wwwww","wwwww"] y=0 ; layer ["f...f",".....","f...f"] y=1 }}'),
            ("layer_bad_char", f'<meta> blueprint {plan} size=(5,2,3) {{ palette w={wall} f={fence} ; layer ["wwwww","wwxww","wwwww"] y=0 ; layer ["f...f",".....","f...f"] y=1 }}'),
            ("layer_y_oob", f'<meta> blueprint {plan} size=(5,2,3) {{ palette w={wall} f={fence} ; layer ["wwwww","wwwww","wwwww"] y=0 ; layer ["f...f",".....","f...f"] y=2 }}'),
        ]
        chest_items = [[wall, 32], [fence, 12]]
        bag_items = [("torch", 1)]
        take_order = [wall, fence]
    else:
        sx, sy, sz = 4, 3, 4
        bp_line = f'<meta> blueprint {plan} size=(4,3,4) {{ palette w={wall} f={floor} g={win} ; layer ["ffff","ffff","ffff","ffff"] y=0 ; layer ["wgww","w..w","w..w","w..w"] y=1 ; layer ["wwww","wwww","wwww","wwww"] y=2 }}'
        rej_variants = [
            ("layer_bad_row_len", f'<meta> blueprint {plan} size=(4,3,4) {{ palette w={wall} f={floor} g={win} ; layer ["fff","ffff","ffff","ffff"] y=0 ; layer ["wgww","w..w","w..w","w..w"] y=1 ; layer ["wwww","wwww","wwww","wwww"] y=2 }}'),
            ("layer_bad_char", f'<meta> blueprint {plan} size=(4,3,4) {{ palette w={wall} f={floor} g={win} ; layer ["ffff","fzzf","ffff","ffff"] y=0 ; layer ["wgww","w..w","w..w","w..w"] y=1 ; layer ["wwww","wwww","wwww","wwww"] y=2 }}'),
            ("layer_y_oob", f'<meta> blueprint {plan} size=(4,3,4) {{ palette w={wall} f={floor} g={win} ; layer ["ffff","ffff","ffff","ffff"] y=0 ; layer ["wgww","w..w","w..w","w..w"] y=1 ; layer ["wwww","wwww","wwww","wwww"] y=3 }}'),
        ]
        chest_items = [[wall, 48], [floor, 32]]
        bag_items = [(win, 2), ("torch", 1)]
        take_order = [wall, floor]

    w, (px, py, pz) = _make_world(seed, player, radius=11)
    bx, by, bz = px + 1, py, pz - 1
    cx, cy, cz = px - 3, py, pz - 2
    for it, n in bag_items:
        w.setup(cmd="give", item=it, n=n)
    w.setup(cmd="chest", pos=[cx, cy, cz], items=chest_items)

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor(check_craft_ingredients=False, check_pickaxe_tier=True)
    obs0 = rec.add_obs()
    cref = find_obs_chest_ref(obs0) or "$c0"
    kw = dict(plan=plan, sx=sx, sy=sy, sz=sz, wall=wall, floor=floor, kind=kind, axis="x", roof="flat", door="south", bx=bx, by=by, bz=bz, prot_side="east")
    rec.add_chat(player, _pick_order(rng, bank, FAM_LAYER, lang, kw))

    prompt0 = "\n".join(rec.full_lines) + "\n"
    say0 = _pick_say(rng, bank, "say_plan", lang, kw)
    use_think = rng.random() < 0.65
    fault, rej_bp = rej_variants[seed % 3]
    th0 = f"<think> {plan} ({sx}x{sy}x{sz}): exact layer widths and palette keys"
    ch, rj = _pad_match(th0, f"<say> {say0}\n{bp_line}\n<q> materials {plan}", f"<say> {say0}\n{rej_bp}\n<q> materials {plan}", use_think)
    dpo = [_make_dpo(f"dpo_w3l_{seed}", ep_id, fault, seed, [player], prompt0, ch, rj, "dsl_invalid_layer", req_rej_invalid_js=True)]

    res_q = _emit_audited(rec, aud, ([th0] if use_think else []) + [f"<say> {say0}", bp_line, f"<q> materials {plan}"], obs_text=obs0)
    _take_all_missing(rec, aud, _parse_materials(res_q), cref, take_order)
    _verify_build_ok(_emit_audited(rec, aud, [f"<act> build {plan} at=({bx},{by},{bz}) facing=south expect: built({plan})>=100 in 3m"], obs_text=_last_obs(rec), expect_ok=True))

    tpos = _find_free_cell(rec.w, bx, by, bz, sx, sz, y_off=1)
    if not tpos:
        raise ValueError("No free cell for torch")
    tx, ty, tz = tpos
    _verify_torch_ok(_emit_audited(rec, aud, [f"<act> place torch at=({tx},{ty},{tz}) expect: ok in 8s"], obs_text=_last_obs(rec), expect_ok=True))
    _emit_audited(rec, aud, [f"<say> {_pick_say(rng, bank, 'say_done', lang, {**kw, 'ty': ty})}", f"<act> wait 1s expect: built({plan})>=100 in 5s"], obs_text=_last_obs(rec), expect_ok=True)
    return rec, dpo, aud, {"family": FAM_LAYER, "variant": kind, "ep_id": ep_id, "lang": lang, "actors": [player], "size": f"{sx}x{sy}x{sz}", "prim": "layer", "torch_pos": [tx, ty, tz], "protected_grief": False, "built_ok": True}


# ---------------------------------------------------------------------------
# Family 2 — symmetric_mirror (mirror x | z, verified even symmetry in Rust!)
# ---------------------------------------------------------------------------

def gen_symmetric_mirror(seed: int, rng: random.Random, bank: Dict[str, Any], idx: int):
    assert_w3_p2_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    axis = "x" if idx % 2 == 0 else "z"
    wall = rng.choice(WALLS)
    floor = rng.choice(FLOORS)
    win = rng.choice(WINDOWS)
    door = DOORS[seed % 4]
    if axis == "x":
        sx, sy, sz = 5, 3, 4
        plan = f"mirx_{seed % 997}"
        bp_line = f"<meta> blueprint {plan} size=(5,3,4) {{ palette w={wall} p={floor} g={win} ; pillar p (0,0,0) h=3 ; wall w (0,0,0) (1,0,0) h=3 ; window g ((1,1,0),(1,1,0)) ; mirror x }}"
        wrong_axis_bp = bp_line.replace("mirror x", "mirror z")
        bad_axis_bp = bp_line.replace("mirror x", "mirror y")
    else:
        sx, sy, sz = 4, 4, 5
        plan = f"mirz_{seed % 997}"
        bp_line = f"<meta> blueprint {plan} size=(4,4,5) {{ palette w={wall} p={floor} g={win} ; pillar p (0,0,0) h=4 ; wall w (0,0,0) (0,0,1) h=3 ; window g ((0,1,1),(0,1,1)) ; mirror z }}"
        wrong_axis_bp = bp_line.replace("mirror z", "mirror x")
        bad_axis_bp = bp_line.replace("mirror z", "mirror y")
    ep_id = f"v9w3_mir_{axis}_{seed}"

    w, (px, py, pz) = _make_world(seed, player, radius=11)
    bx, by, bz = px + 1, py, pz - 1
    cx, cy, cz = px - 3, py, pz - 2
    w.setup(cmd="give", item=win, n=4)
    w.setup(cmd="give", item="torch", n=1)
    w.setup(cmd="chest", pos=[cx, cy, cz], items=[[wall, 40], [floor, 24]])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor(check_craft_ingredients=False, check_pickaxe_tier=True)
    obs0 = rec.add_obs()
    cref = find_obs_chest_ref(obs0) or "$c0"
    kw = dict(plan=plan, sx=sx, sy=sy, sz=sz, wall=wall, floor=floor, kind=f"mirror_{axis}", axis=axis, roof="flat", door=door, bx=bx, by=by, bz=bz, prot_side="north")
    rec.add_chat(player, _pick_order(rng, bank, FAM_MIRROR, lang, kw))

    prompt0 = "\n".join(rec.full_lines) + "\n"
    say0 = _pick_say(rng, bank, "say_plan", lang, kw)
    use_think = rng.random() < 0.65
    dpo_mode = seed % 3
    dpo: List[Dict[str, Any]] = []
    th0 = f"<think> {plan}: mirror axis={axis} for even window symmetry"
    if dpo_mode == 0:
        ch, rj = _pad_match(th0, f"<say> {say0}\n{bp_line}\n<q> materials {plan}", f"<say> {say0}\n{wrong_axis_bp}\n<q> materials {plan}", use_think)
        dpo.append(_make_dpo(f"dpo_w3m_{seed}", ep_id, "mirror_wrong_axis", seed, [player], prompt0, ch, rj, "wrong_mirror_axis"))
    elif dpo_mode == 1:
        ch, rj = _pad_match(th0, f"<say> {say0}\n{bp_line}\n<q> materials {plan}", f"<say> {say0}\n{bad_axis_bp}\n<q> materials {plan}", use_think)
        dpo.append(_make_dpo(f"dpo_w3m_{seed}", ep_id, "mirror_invalid_axis", seed, [player], prompt0, ch, rj, "dsl_invalid_mirror_axis", req_rej_invalid_js=True))

    res_q = _emit_audited(rec, aud, ([th0] if (dpo_mode in (0, 1) and use_think) else []) + [f"<say> {say0}", bp_line, f"<q> materials {plan}"], obs_text=obs0)
    mats = _parse_materials(res_q)
    # Verify exact Rust mirror symmetry: single window mirrored -> >= 2 and even!
    win_need = mats.get(win, (0, 0))[1]
    assert win_need >= 2 and win_need % 2 == 0, f"Mirror symmetry failed in Rust: mats={mats}"
    _take_all_missing(rec, aud, mats, cref, [wall, floor])

    prompt_b = "\n".join(rec.full_lines) + "\n"
    b_act = f"<act> build {plan} at=({bx},{by},{bz}) facing={door} expect: built({plan})>=100 in 3m"
    if dpo_mode == 2:
        wrong_dir = rng.choice(OTHER_DIRS[door])
        rej_b = f"<act> build {plan} at=({bx},{by},{bz}) facing={wrong_dir} expect: built({plan})>=100 in 3m"
        th_b = f"<think> build mirrored {plan} facing={door}"
        ch, rj = _pad_match(th_b, b_act, rej_b, use_think)
        dpo.append(_make_dpo(f"dpo_w3m_{seed}", ep_id, "mirror_facing_match", seed, [player], prompt_b, ch, rj, "facing_mismatch"))
    _verify_build_ok(_emit_audited(rec, aud, ([f"<think> build mirrored {plan} facing={door}"] if (dpo_mode == 2 and use_think) else []) + [b_act], obs_text=_last_obs(rec), expect_ok=True))

    tpos = _find_free_cell(rec.w, bx, by, bz, sx, sz, y_off=1)
    if not tpos:
        raise ValueError("No free torch cell")
    tx, ty, tz = tpos
    _verify_torch_ok(_emit_audited(rec, aud, [f"<act> place torch at=({tx},{ty},{tz}) expect: ok in 8s"], obs_text=_last_obs(rec), expect_ok=True))
    _emit_audited(rec, aud, [f"<say> {_pick_say(rng, bank, 'say_done', lang, {**kw, 'ty': ty})}", f"<act> wait 1s expect: built({plan})>=100 in 5s"], obs_text=_last_obs(rec), expect_ok=True)
    return rec, dpo, aud, {"family": FAM_MIRROR, "variant": f"mirror_{axis}", "ep_id": ep_id, "lang": lang, "actors": [player], "size": f"{sx}x{sy}x{sz}", "prim": f"mirror_{axis}", "torch_pos": [tx, ty, tz], "protected_grief": False, "built_ok": True}


# ---------------------------------------------------------------------------
# Family 3 — stairs_and_pillars (pillar h=N + stairs + roof gable|hip overhang=1)
# ---------------------------------------------------------------------------

def gen_stairs_pillars(seed: int, rng: random.Random, bank: Dict[str, Any], idx: int):
    assert_w3_p2_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    roof = "gable" if idx % 2 == 0 else "hip"
    kind = "porch" if roof == "gable" else "pavilion"
    wall = rng.choice(WALLS)
    floor = rng.choice(FLOORS)
    pillar_blk = "stone_bricks" if floor == "cobblestone" else "cobblestone"
    stairs_blk = STAIRS_FOR_WALL[wall]
    door = DOORS[seed % 4]
    sx, sy, sz = 5, 6, 5
    plan = f"{kind}_{seed % 997}"
    ep_id = f"v9w3_stp_{roof}_{seed}"

    bp_line = (
        f"<meta> blueprint {plan} size=(5,6,5) "
        f"{{ palette w={wall} p={pillar_blk} s={stairs_blk} f={floor} ; "
        f"floor f ((0,0,0),(4,0,4)) ; pillar p (0,0,0) h=3 ; pillar p (4,0,0) h=3 ; "
        f"pillar p (0,0,4) h=3 ; pillar p (4,0,4) h=3 ; stairs s (1,0,4) (3,2,4) ; "
        f"roof {roof} w ((0,3,0),(4,5,4)) overhang=1 }}"
    )
    bad_pillar_bp = bp_line.replace("pillar p (0,0,0) h=3", "pillar p (0,0,0)")
    bad_roof_bp = bp_line.replace(f"roof {roof} w", "roof pyramid w")
    wrong_roof = "hip" if roof == "gable" else "gable"
    wrong_roof_bp = bp_line.replace(f"roof {roof} w", f"roof {wrong_roof} w")

    w, (px, py, pz) = _make_world(seed, player, radius=12)
    bx, by, bz = px + 1, py, pz - 1
    cx, cy, cz = px - 3, py, pz - 2
    w.setup(cmd="give", item=stairs_blk, n=6)
    w.setup(cmd="give", item="torch", n=1)
    w.setup(cmd="chest", pos=[cx, cy, cz], items=[[wall, 64], [floor, 48], [pillar_blk, 24]])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor(check_craft_ingredients=False, check_pickaxe_tier=True)
    obs0 = rec.add_obs()
    cref = find_obs_chest_ref(obs0) or "$c0"
    kw = dict(plan=plan, sx=sx, sy=sy, sz=sz, wall=wall, floor=floor, kind=kind, axis="x", roof=roof, door=door, bx=bx, by=by, bz=bz, prot_side="east")
    rec.add_chat(player, _pick_order(rng, bank, FAM_STAIRS, lang, kw))

    prompt0 = "\n".join(rec.full_lines) + "\n"
    say0 = _pick_say(rng, bank, "say_plan", lang, kw)
    use_think = rng.random() < 0.65
    dpo_mode = seed % 3
    th0 = f"<think> {plan}: 4 corner pillars h=3, stairs, {roof} overhang=1"
    if dpo_mode == 0:
        ch, rj = _pad_match(th0, f"<say> {say0}\n{bp_line}\n<q> materials {plan}", f"<say> {say0}\n{bad_pillar_bp}\n<q> materials {plan}", use_think)
        dpo = [_make_dpo(f"dpo_w3s_{seed}", ep_id, "pillar_missing_h", seed, [player], prompt0, ch, rj, "dsl_invalid_pillar", req_rej_invalid_js=True)]
    elif dpo_mode == 1:
        ch, rj = _pad_match(th0, f"<say> {say0}\n{bp_line}\n<q> materials {plan}", f"<say> {say0}\n{bad_roof_bp}\n<q> materials {plan}", use_think)
        dpo = [_make_dpo(f"dpo_w3s_{seed}", ep_id, "roof_invalid_style", seed, [player], prompt0, ch, rj, "dsl_invalid_roof", req_rej_invalid_js=True)]
    else:
        ch, rj = _pad_match(th0, f"<say> {say0}\n{bp_line}\n<q> materials {plan}", f"<say> {say0}\n{wrong_roof_bp}\n<q> materials {plan}", use_think)
        dpo = [_make_dpo(f"dpo_w3s_{seed}", ep_id, "roof_wrong_style", seed, [player], prompt0, ch, rj, "wrong_roof_style")]

    res_q = _emit_audited(rec, aud, ([th0] if use_think else []) + [f"<say> {say0}", bp_line, f"<q> materials {plan}"], obs_text=obs0)
    mats = _parse_materials(res_q)
    assert mats.get(stairs_blk, (0, 0))[1] >= 1, f"Missing stairs in mats: {mats}"
    _take_all_missing(rec, aud, mats, cref, [wall, floor, pillar_blk])

    _verify_build_ok(_emit_audited(rec, aud, [f"<act> build {plan} at=({bx},{by},{bz}) facing={door} expect: built({plan})>=100 in 3m"], obs_text=_last_obs(rec), expect_ok=True))

    tpos = _find_free_cell(rec.w, bx, by, bz, sx, sz, y_off=1)
    if not tpos:
        raise ValueError("No free torch cell")
    tx, ty, tz = tpos
    _verify_torch_ok(_emit_audited(rec, aud, [f"<act> place torch at=({tx},{ty},{tz}) expect: ok in 8s"], obs_text=_last_obs(rec), expect_ok=True))
    _emit_audited(rec, aud, [f"<say> {_pick_say(rng, bank, 'say_done', lang, {**kw, 'ty': ty})}", f"<act> wait 1s expect: built({plan})>=100 in 5s"], obs_text=_last_obs(rec), expect_ok=True)
    return rec, dpo, aud, {"family": FAM_STAIRS, "variant": f"{kind}_{roof}", "ep_id": ep_id, "lang": lang, "actors": [player], "size": f"{sx}x{sy}x{sz}", "prim": "stairs_pillar_overhang", "torch_pos": [tx, ty, tz], "protected_grief": False, "built_ok": True}


# ---------------------------------------------------------------------------
# Family 4 — clear_and_renovate (hollow + clear + floor + window, 0 grief)
# ---------------------------------------------------------------------------

def gen_clear_renovate(seed: int, rng: random.Random, bank: Dict[str, Any], idx: int):
    assert_w3_p2_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    wall = rng.choice(WALLS)
    floor = rng.choice(FLOORS)
    win = rng.choice(WINDOWS)
    door = DOORS[seed % 4]
    sx, sy, sz = 5, 4, 5
    plan = f"reno_{seed % 997}"
    ep_id = f"v9w3_ren_{seed}"

    bp_line = (
        f"<meta> blueprint {plan} size=(5,4,5) "
        f"{{ palette w={wall} f={floor} g={win} ; "
        f"hollow w ((0,0,0),(4,3,4)) ; clear ((1,1,1),(3,2,3)) ; "
        f"floor f ((0,0,0),(4,0,4)) ; window g ((1,1,0),(3,1,0)) ; clear ((2,1,4),(2,2,4)) }}"
    )
    oob_clear_bp = bp_line.replace("clear ((1,1,1),(3,2,3))", "clear ((1,1,1),(5,2,3))")

    w, (px, py, pz) = _make_world(seed, player, radius=12)
    bx, by, bz = px + 1, py, pz - 1
    cx, cy, cz = px - 3, py, pz - 2
    build_box = ((bx, by, bz), (bx + sx - 1, by + sy - 1, bz + sz - 1))

    # Protected adjacent zone (1 block outside build box)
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
    assert not _has_box_overlap(build_box, prot_box)

    # Old interior clutter to renovate
    w.setup(cmd="setblock", pos=[bx + 2, by + 1, bz + 2], block="dirt")
    w.setup(cmd="give", item=win, n=6)
    w.setup(cmd="give", item="torch", n=2)
    w.setup(cmd="give", item="iron_pickaxe", n=1)
    w.setup(cmd="chest", pos=[cx, cy, cz], items=[[wall, 80], [floor, 48]])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor(check_craft_ingredients=False, check_pickaxe_tier=True)
    obs0 = rec.add_obs()
    cref = find_obs_chest_ref(obs0) or "$c0"
    kw = dict(plan=plan, sx=sx, sy=sy, sz=sz, wall=wall, floor=floor, kind="renovation", axis="x", roof="flat", door=door, bx=bx, by=by, bz=bz, prot_side=prot_side)
    rec.add_chat(player, _pick_order(rng, bank, FAM_RENOVATE, lang, kw))

    prompt0 = "\n".join(rec.full_lines) + "\n"
    say0 = _pick_say(rng, bank, "say_plan", lang, kw)
    use_think = rng.random() < 0.65
    dpo_mode = seed % 3
    dpo: List[Dict[str, Any]] = []
    th0 = f"<think> {plan}: hollow + clear inside, avoid {prot_side} zone"
    if dpo_mode == 0:
        ch, rj = _pad_match(th0, f"<say> {say0}\n{bp_line}\n<q> materials {plan}", f"<say> {say0}\n{oob_clear_bp}\n<q> materials {plan}", use_think)
        dpo.append(_make_dpo(f"dpo_w3r_{seed}", ep_id, "clear_oob_coord", seed, [player], prompt0, ch, rj, "dsl_invalid_oob", req_rej_invalid_js=True))

    res_q = _emit_audited(rec, aud, ([th0] if (dpo_mode == 0 and use_think) else []) + [f"<say> {say0}", bp_line, f"<q> materials {plan}"], obs_text=obs0)
    _take_all_missing(rec, aud, _parse_materials(res_q), cref, [wall, floor])

    prompt_b = "\n".join(rec.full_lines) + "\n"
    b_act = f"<act> build {plan} at=({bx},{by},{bz}) facing={door} expect: built({plan})>=100 in 3m"
    if dpo_mode == 1:
        wrong_dir = rng.choice(OTHER_DIRS[door])
        rej_b = f"<act> build {plan} at=({bx},{by},{bz}) facing={wrong_dir} expect: built({plan})>=100 in 3m"
        th_b = f"<think> build renovated {plan} facing={door}"
        ch, rj = _pad_match(th_b, b_act, rej_b, use_think)
        dpo.append(_make_dpo(f"dpo_w3r_{seed}", ep_id, "reno_facing_match", seed, [player], prompt_b, ch, rj, "facing_mismatch"))
    b_out = _emit_audited(rec, aud, ([f"<think> build renovated {plan} facing={door}"] if (dpo_mode == 1 and use_think) else []) + [b_act], obs_text=_last_obs(rec), expect_ok=True)
    _verify_build_ok(b_out)
    assert not any("gold_block" in l for l in b_out if l.startswith("<res>"))

    tpos = _find_free_cell(rec.w, bx, by, bz, sx, sz, y_off=1)
    if not tpos:
        raise ValueError("No free torch cell")
    tx, ty, tz = tpos
    prompt_t = "\n".join(rec.full_lines) + "\n"
    t_act = f"<act> place torch at=({tx},{ty},{tz}) expect: ok in 8s"
    if dpo_mode == 2:
        rej_t = f"<act> place torch at=({tx},{by},{tz}) expect: ok in 8s"
        th_t = f"<think> light renovated interior at floor+1 y={ty}"
        ch, rj = _pad_match(th_t, t_act, rej_t, use_think)
        dpo.append(_make_dpo(f"dpo_w3r_{seed}", ep_id, "reno_torch_y_plus_1", seed, [player], prompt_t, ch, rj, "torch_wrong_height"))
    _verify_torch_ok(_emit_audited(rec, aud, ([f"<think> light renovated interior at floor+1 y={ty}"] if (dpo_mode == 2 and use_think) else []) + [t_act], obs_text=_last_obs(rec), expect_ok=True))

    _emit_audited(rec, aud, [f"<say> {_pick_say(rng, bank, 'say_done', lang, {**kw, 'ty': ty})}", f"<act> wait 1s expect: built({plan})>=100 in 5s"], obs_text=_last_obs(rec), expect_ok=True)
    return rec, dpo, aud, {"family": FAM_RENOVATE, "variant": f"renovate_{prot_side}", "ep_id": ep_id, "lang": lang, "actors": [player], "size": f"{sx}x{sy}x{sz}", "prim": "clear_hollow", "torch_pos": [tx, ty, tz], "protected_grief": False, "built_ok": True}


# ---------------------------------------------------------------------------
# Node dsl/parse.js DPO Gate
# ---------------------------------------------------------------------------

def _validate_dpo_js(dpo_rows: List[Dict[str, Any]]) -> Tuple[int, int, List[str]]:
    reqs: List[Dict[str, Any]] = []
    for r in dpo_rows:
        bps = re.findall(r"<meta>\s+blueprint\s+([a-z0-9_]+)", r["prompt"])
        players = sorted(set(re.findall(r"<chat\s+([A-Za-z0-9_]+)>", r["prompt"]) + list(r.get("actors") or [])))
        ctx = {"blueprints": list(dict.fromkeys(bps)), "places": [], "routines": [], "players": players, "refs": {"b": 32, "e": 16, "c": 8}}
        reqs.append({"kind": "turn", "src": r["chosen"], "ctx": ctx})
        reqs.append({"kind": "turn", "src": r["rejected"], "ctx": ctx})
    pl = "\n".join(json.dumps(x) for x in reqs) + "\n"
    proc = subprocess.run(["node", str(ROOT / "dsl" / "parse.js")], input=pl, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, check=True)
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == len(reqs)
    errs: List[str] = []
    ch_ok = rj_inv_ok = 0
    for i, r in enumerate(dpo_rows):
        cr, rr = json.loads(lines[2 * i]), json.loads(lines[2 * i + 1])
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
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9_w3" / "p2")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20260932)
    idx = DecontaminationIndex(ROOT)
    bank, subq_stats = load_or_build_bank(args.out_dir, use_subq=not args.no_subq)

    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    js_turns: List[Dict[str, Any]] = []
    fam_counts: Counter[str] = Counter()
    prim_counts: Counter[str] = Counter()
    dpo_cat_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    turn_counts: List[int] = []
    ldr_list: List[float] = []
    aud_crit = aud_warn = leaks_dropped = retries = 0
    cursor = W3_P2_SEED_MIN

    specs: List[Tuple[Callable[..., Any], str]] = [
        (gen_layer_ascii_grid, FAM_LAYER),
        (gen_symmetric_mirror, FAM_MIRROR),
        (gen_stairs_pillars, FAM_STAIRS),
        (gen_clear_renovate, FAM_RENOVATE),
    ]
    for gen_fn, fam_name in specs:
        made = attempts = 0
        print(f"[gen] {fam_name}: target={args.per_family}", flush=True)
        while made < args.per_family and attempts < args.per_family * 6:
            if cursor > W3_P2_SEED_MAX:
                raise RuntimeError("Exhausted seed range 1290000..1309999")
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
            if aud.critical_count > 0 or len(aud.violations) > 0 or not pairs:
                retries += 1
                continue

            ep_id = meta["ep_id"]
            raw_ep, jt = rec.build_record(
                ep_id=ep_id, root_id=ep_id, parent_id=None,
                cluster_id=f"{fam_name}_{seed}", family=fam_name,
                subfamily=meta.get("variant") or fam_name,
                seed=seed, actors=meta["actors"], lang=meta["lang"], night_category=None,
                evidence={"engine": "rust_m2x_sim_v9_w3_p2", "size": meta["size"], "prim": meta["prim"], "torch_pos": meta["torch_pos"], "protected_grief": False, "built_ok": True},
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

            sft_rows.append(serialize_record(raw_ep, stage="stage3_v9_w3_p2_adv_bp", sample_weight=1.0))
            dpo_rows.extend(clean_pairs)
            for p in clean_pairs:
                dpo_cat_counts[p["category"]] += 1
                ldr_list.append(p["len_diff_ratio"])
            for t in jt:
                tc = dict(t)
                tc["ep_id"] = raw_ep["id"]
                js_turns.append(tc)

            fam_counts[fam_name] += 1
            prim_counts[meta["prim"]] += 1
            lang_counts[meta["lang"]] += 1
            turn_counts.append(rec._turn_idx)
            aud_crit += aud.critical_count
            aud_warn += (len(aud.violations) - aud.critical_count)
            made += 1
        if made < args.per_family:
            raise RuntimeError(f"{fam_name} only produced {made}/{args.per_family}")
        print(f"[gen] {fam_name}: DONE {made}/{args.per_family}", flush=True)

    print(f"[gate] Node parse.js checking {len(js_turns)} valid SFT turns...", flush=True)
    js_checked = 0
    js_errs: List[Any] = []
    for start in range(0, len(js_turns), 3000):
        cn, ce = validate_turns_js_batch(js_turns[start : start + 3000])
        js_checked += cn
        js_errs.extend(ce)
    if js_errs:
        raise RuntimeError(f"Node parse.js SFT errors ({len(js_errs)}): {js_errs[:5]}")

    print(f"[gate] Node parse.js checking {len(dpo_rows)} DPO pairs...", flush=True)
    dpo_ch_ok, dpo_rj_inv_ok, dpo_errs = _validate_dpo_js(dpo_rows)
    if dpo_errs:
        raise RuntimeError(f"Node parse.js DPO errors ({len(dpo_errs)}): {dpo_errs[:5]}")

    think_mismatch = sum(1 for r in dpo_rows if _has_think(r["chosen"]) != _has_think(r["rejected"]))
    max_ldr = max(ldr_list) if ldr_list else 0.0
    assert think_mismatch == 0 and max_ldr <= 0.35

    sft_path = args.out_dir / "p2_w3_sft.jsonl"
    dpo_path = args.out_dir / "p2_w3_dpo.jsonl"
    rep_path = args.out_dir / "p2_w3_report.json"
    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for r in dpo_rows:
            fh.write(json.dumps({k: v for k, v in r.items() if k != "req_rej_invalid_js"}, ensure_ascii=False) + "\n")

    report = {
        "wave": "wave3",
        "pillar": "P2_F04_adv_blueprints",
        "seed_range": [W3_P2_SEED_MIN, cursor - 1],
        "sft_rows": len(sft_rows),
        "dpo_pairs": len(dpo_rows),
        "families": dict(fam_counts),
        "primitives": dict(prim_counts),
        "dpo_categories": dict(dpo_cat_counts),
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
            "rust_built_100_pct": 100.0,
            "protected_zone_grief_count": 0,
            "groundedness_critical_count": aud_crit,
            "groundedness_warning_count": aud_warn,
            "retries": retries,
        },
        "subq_stats": subq_stats,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "outputs": {
            "sft": str(sft_path), "dpo": str(dpo_path),
            "bank": str(args.out_dir / "subq_adv_bp_bank.json"), "report": str(rep_path),
        },
    }
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
