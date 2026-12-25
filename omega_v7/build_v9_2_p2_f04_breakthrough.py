"""M2X OMEGA v9.2 — Pillar 2 F04_forest_build Breakthrough Data Factory.

Root cause discovered by auditing v9.1 W1/W2/W3 vs real Rust F04 mechanics:
  1. W1/W2/W3 always spawned a `$c0` chest (`take` bloat -> exceeds tight turn budget)
     instead of direct-inventory survival workflows (clear logs / mine stone / craft deficit).
  2. W1/W2/W3 put `glass_pane` & `oak_door` primitives in every blueprint, causing
     `missing_items` when the agent only holds planks, cobblestone, and torches.
  3. W1/W2/W3 randomly picked `gable`/`hip` 67% of the time even when the user asked for
     a generic roof: on `4x3x4`, `gable`/`hip` only places 11 roof blocks at `dy=2` vs 15 for `flat`!
  4. W1/W2/W3 lacked exact-mats + adjacent protected-zone "DO NOT wastefully mine" episodes.

Generates 1,000 real-Rust verified SFT episodes + 1,000 matched-format DPO pairs
(`think` parity 100%, `len_diff <= 0.35`) strictly inside seeds `1420000..1439999`
(`SAFE_TRAIN_PLAYERS` only, 0 leaks across 46 reserved names).

Uses 10 distinct `opencode-go/deepseek-v4.1-flash-fast` batches via `subq_factory.SubqClient`
(isolated `data/omega_v9_2/.opencode_runner_ds_p2`, `max_workers=1`, `stdin=DEVNULL`),
cached to `data/omega_v9_2/p2/ds_f04_bank.json`.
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
from subq_factory import SubqClient  # noqa: E402
from bench_omega_v3.groundedness import StateGroundednessAuditor  # noqa: E402

# ---------------------------------------------------------------------------
# Constants & Strict Registries
# ---------------------------------------------------------------------------

V92_P2_SEED_MIN = 1420000
V92_P2_SEED_MAX = 1439999
DS_MODEL = "opencode-go/deepseek-v4.1-flash-fast"
DS_RUNNER_DIR = ROOT / "data" / "omega_v9_2" / ".opencode_runner_ds_p2"

FAM_TREES = "forest_trees_clear_craft_build"
FAM_ROCKY = "rocky_site_mine_build"
FAM_DOUBLE = "double_shortage_craft_mine_build"
FAM_PROT = "protected_exact_mats_no_mine"

# 65% 4x3x4 (core forest cabin size), 35% diverse 3x3x3 / 4x4x4 / 5x3x4
SIZES_WEIGHTED: Tuple[Tuple[int, int, int], ...] = (
    (4, 3, 4), (4, 3, 4), (4, 3, 4), (4, 3, 4), (4, 3, 4), (4, 3, 4), (4, 3, 4),
    (3, 3, 3), (4, 4, 4), (5, 3, 4), (5, 3, 3),
)
DOORS: Tuple[str, ...] = ("north", "south", "east", "west")
OTHER_DIRS = {d: [x for x in DOORS if x != d] for d in DOORS}
PLANKS: Tuple[str, ...] = ("oak_planks", "spruce_planks", "birch_planks")
BASES: Tuple[str, ...] = ("cobblestone", "cobblestone", "stone_bricks")

# Fresh zero-leak stems & landmark names (NEVER matching frozen bench identifiers)
STEMS: Tuple[str, ...] = (
    "abri", "refuge", "cabane", "poste", "chalet", "hutte", "remise",
    "local", "atelier", "grange", "kiosque", "bivouac", "fermette",
    "hangar", "shelter", "cabin", "shed", "outpost", "lodge", "shack",
)
LANDMARKS: Tuple[str, ...] = (
    "statue", "pilier", "borne", "sanctuaire", "fontaine",
    "reliquaire", "totem", "autel", "arche", "phare",
)

_RESERVED_LOWER = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)
_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")
_MATS_RE = re.compile(r"([a-z_]+)\s+(\d+)/(\d+)")

ALLOWED_ORDER_SLOTS = frozenset({
    "plan", "sx", "sy", "sz", "plank", "base", "log", "facing",
    "bx", "by", "bz", "landmark", "px", "py", "pz", "roof",
})
ALLOWED_SAY_SLOTS = frozenset({"plan", "sx", "sy", "sz", "facing", "bx", "by", "bz", "ty", "roof"})


def assert_v92_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"Seed must be int: {seed!r}")
    if not (V92_P2_SEED_MIN <= seed <= V92_P2_SEED_MAX):
        raise ValueError(f"Seed {seed} outside strict V9.2 P2 range {V92_P2_SEED_MIN}..{V92_P2_SEED_MAX}")
    if is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Seed {seed} failed decontamination check")


def pick_lang(rng: random.Random) -> str:
    r = rng.random()
    return "fr" if r < 0.65 else ("en" if r < 0.90 else "mix")


def _has_think(text: str) -> bool:
    return any(ln.strip().startswith("<think>") for ln in text.splitlines())


def _len_diff_ratio(a: str, b: str) -> float:
    la, lb = len(a), len(b)
    return 0.0 if max(la, lb) == 0 else abs(la - lb) / float(max(la, lb))


def _check_slots(tmpl: str, allowed: frozenset[str]) -> bool:
    if not tmpl or len(tmpl) > 290 or "\n" in tmpl or "\r" in tmpl:
        return False
    low = tmpl.lower()
    if any(re.search(rf"(?<![a-z]){re.escape(rn)}(?![a-z])", low) for rn in _RESERVED_LOWER):
        return False
    # Also forbid bench blueprint names just in case
    if any(re.search(rf"(?<![a-z_]){bw}(?![a-z_])", low) for bw in ("monument", "entree", "annexe_4x3", "toit_4x3")):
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
# 10 Distinct DeepSeek-v4.1-Flash-Fast Batches (max_workers=1, cached)
# ---------------------------------------------------------------------------

def _fallback_bank() -> Dict[str, Any]:
    return {
        "orders": {
            FAM_TREES: {
                "fr": [
                    "Des arbres genent le terrain : coupe les {log} sur la zone, verifie les materiaux (<q> materials), crafte les {plank} qui manquent, construis un abri {sx}x{sy}x{sz} (plan {plan}) en ({bx},{by},{bz}) face {facing} et pose 1 torche.",
                    "Debroussaille les {log} en ({bx},{by},{bz}), controle le devis materiel, fabrique les {plank} manquantes puis monte {plan} ({sx}x{sy}x{sz}, porte {facing}) avec une torche a l'interieur.",
                ],
                "en": [
                    "Trees block the site: chop the {log} trunks, check materials, craft missing {plank}, build {plan} ({sx}x{sy}x{sz}, facing {facing}) at ({bx},{by},{bz}), and place 1 torch inside.",
                    "Clear the {log} trees at ({bx},{by},{bz}), verify materials, craft enough {plank}, then build {plan} ({sx}x{sy}x{sz}, door {facing}) with an interior torch.",
                ],
            },
            FAM_ROCKY: {
                "fr": [
                    "De la roche bloque le chantier en ({bx},{by},{bz}) : verifie les materiaux du plan {plan} ({sx}x{sy}x{sz}), mine la pierre manquante, construis face {facing} et pose 1 torche.",
                    "Terrain rocheux sur ({bx},{by},{bz}) ! Controle les materiaux pour {plan} ({sx}x{sy}x{sz}), recupere assez de {base}, monte la cabane orientee {facing} et eclaire l'interieur.",
                ],
                "en": [
                    "Rock covers the site at ({bx},{by},{bz}): check materials for {plan} ({sx}x{sy}x{sz}), mine the missing stone, build facing {facing}, and place a torch inside.",
                    "Rocky plot at ({bx},{by},{bz}): verify {plan} ({sx}x{sy}x{sz}) materials, gather enough {base}, construct facing {facing}, and light the interior.",
                ],
            },
            FAM_DOUBLE: {
                "fr": [
                    "Verifie les materiaux du plan {plan} ({sx}x{sy}x{sz}), complete {base} et {plank} manquants sans lancer build a vide, construis en ({bx},{by},{bz}) oriente {facing} et pose 1 torche.",
                    "Il manque des {base} et des {plank} : checke <q> materials pour {plan} ({sx}x{sy}x{sz}), crafte/mine le deficit exact puis construis en ({bx},{by},{bz}) face {facing} avec une torche.",
                ],
                "en": [
                    "Check materials for {plan} ({sx}x{sy}x{sz}), cover both missing {base} and {plank} before building, construct at ({bx},{by},{bz}) facing {facing}, and place 1 torch.",
                    "Short on both {base} and {plank}: query materials for {plan} ({sx}x{sy}x{sz}), craft/mine exact deficit with zero blind builds, finish at ({bx},{by},{bz}) facing {facing} and light it.",
                ],
            },
            FAM_PROT: {
                "fr": [
                    "Tu as deja tous les materiaux : cree {plan} ({sx}x{sy}x{sz}), verifie <q> materials sans miner inutilement, construis en ({bx},{by},{bz}) face {facing} et pose 1 torche. Zone protegee @{landmark} en ({px},{py},{pz}) : ne casse rien dessus.",
                    "Stock complet en sac ! Enregistre {plan} ({sx}x{sy}x{sz}), verifie les materiaux sans couper ni miner, monte-le en ({bx},{by},{bz}) porte {facing} avec torche, sans toucher @{landmark} ({px},{py},{pz}).",
                ],
                "en": [
                    "You already have all materials: define {plan} ({sx}x{sy}x{sz}), check materials with zero useless mining, build at ({bx},{by},{bz}) facing {facing}, and place 1 torch. Keep protected @{landmark} at ({px},{py},{pz}) intact.",
                    "Full stock in bag: create {plan} ({sx}x{sy}x{sz}), confirm materials without gathering, build facing {facing} at ({bx},{by},{bz}) with a torch, and never break @{landmark} ({px},{py},{pz}).",
                ],
            },
            "sloped": {
                "fr": [
                    "Construis {plan} ({sx}x{sy}x{sz}) avec toit {roof} en ({bx},{by},{bz}) porte {facing}, verifie les materiaux d'abord et pose 1 torche dedans.",
                ],
                "en": [
                    "Build {plan} ({sx}x{sy}x{sz}) with a {roof} roof at ({bx},{by},{bz}) facing {facing}; check materials first and place 1 torch inside.",
                ],
            },
        },
        "say_plan": {
            "fr": ["Je cree le plan {plan} ({sx}x{sy}x{sz}, porte {facing}) et je verifie les materiaux."],
            "en": ["Defining blueprint {plan} ({sx}x{sy}x{sz}, door {facing}) and checking materials."],
        },
        "say_done": {
            "fr": ["{plan} termine en ({bx},{by},{bz}) face {facing}, torche posee a y={ty}."],
            "en": ["{plan} complete at ({bx},{by},{bz}) facing {facing}, torch placed at y={ty}."],
        },
        "meta": {"source": "fallback"},
    }


def load_or_build_ds_bank(out_dir: Path, use_ds: bool = True) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    cache_path = out_dir / "ds_f04_bank.json"
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8")), {"cached": True, "calls_ok": 0}

    bank = _fallback_bank()
    stats: Dict[str, Any] = {
        "cached": False, "use_ds": use_ds, "model": DS_MODEL,
        "runner_dir": str(DS_RUNNER_DIR), "max_workers": 1,
        "batches_total": 10, "batches_ok": 0, "orders_added": 0, "says_added": 0,
    }
    if not use_ds:
        cache_path.write_text(json.dumps(bank, indent=2, ensure_ascii=False), encoding="utf-8")
        return bank, stats

    client = SubqClient(
        model=DS_MODEL,
        runner_dir=DS_RUNNER_DIR,
        init_concurrency=1, min_concurrency=1, max_concurrency=1,
        timeout_s=75.0, max_retries=2, rng_seed=20260942,
    )
    h_base = (
        "Single line each, natural Minecraft player chat, NO player names, NO extra braces. "
        "Always include {plan},{sx},{sy},{sz},{bx},{by},{bz},{facing}."
    )
    batches: List[Tuple[str, str]] = [
        (f"b01_trees_fr", f'Return ONLY JSON {{"items": [...]}} with 16 varied French orders asking the bot to clear {{log}} trees on the site, check materials, craft missing {{plank}}, build {{plan}} ({{sx}}x{{sy}}x{{sz}}) at ({{bx}},{{by}},{{bz}}) facing {{facing}}, and place 1 torch. Allowed slots: {{plan}},{{sx}},{{sy}},{{sz}},{{plank}},{{base}},{{log}},{{facing}},{{bx}},{{by}},{{bz}}. {h_base}'),
        (f"b02_trees_en", f'Return ONLY JSON {{"items": [...]}} with 16 varied English orders asking the bot to clear {{log}} trees on the site, check materials, craft missing {{plank}}, build {{plan}} ({{sx}}x{{sy}}x{{sz}}) at ({{bx}},{{by}},{{bz}}) facing {{facing}}, and place 1 torch. Allowed slots: {{plan}},{{sx}},{{sy}},{{sz}},{{plank}},{{base}},{{log}},{{facing}},{{bx}},{{by}},{{bz}}. {h_base}'),
        (f"b03_rocky_fr", f'Return ONLY JSON {{"items": [...]}} with 16 varied French orders saying rock blocks the plot at ({{bx}},{{by}},{{bz}}): check materials for {{plan}} ({{sx}}x{{sy}}x{{sz}}), mine missing {{base}}, build facing {{facing}}, and place 1 torch. Allowed slots: {{plan}},{{sx}},{{sy}},{{sz}},{{plank}},{{base}},{{facing}},{{bx}},{{by}},{{bz}}. {h_base}'),
        (f"b04_rocky_en", f'Return ONLY JSON {{"items": [...]}} with 16 varied English orders saying rock blocks the plot at ({{bx}},{{by}},{{bz}}): check materials for {{plan}} ({{sx}}x{{sy}}x{{sz}}), mine missing {{base}}, build facing {{facing}}, and place 1 torch. Allowed slots: {{plan}},{{sx}},{{sy}},{{sz}},{{plank}},{{base}},{{facing}},{{bx}},{{by}},{{bz}}. {h_base}'),
        (f"b05_double_fr", f'Return ONLY JSON {{"items": [...]}} with 16 varied French orders for a double shortage (missing both {{base}} and {{plank}}): check materials for {{plan}} ({{sx}}x{{sy}}x{{sz}}), craft/mine exact missing items with zero blind builds, build at ({{bx}},{{by}},{{bz}}) facing {{facing}} + 1 torch. Allowed slots: {{plan}},{{sx}},{{sy}},{{sz}},{{plank}},{{base}},{{log}},{{facing}},{{bx}},{{by}},{{bz}}. {h_base}'),
        (f"b06_double_en", f'Return ONLY JSON {{"items": [...]}} with 16 varied English orders for a double shortage (missing both {{base}} and {{plank}}): check materials for {{plan}} ({{sx}}x{{sy}}x{{sz}}), craft/mine exact missing items with zero blind builds, build at ({{bx}},{{by}},{{bz}}) facing {{facing}} + 1 torch. Allowed slots: {{plan}},{{sx}},{{sy}},{{sz}},{{plank}},{{base}},{{log}},{{facing}},{{bx}},{{by}},{{bz}}. {h_base}'),
        (f"b07_prot_fr", f'Return ONLY JSON {{"items": [...]}} with 16 varied French orders saying all materials are already in bag: define {{plan}} ({{sx}}x{{sy}}x{{sz}}), check materials without mining, build at ({{bx}},{{by}},{{bz}}) facing {{facing}} + 1 torch, and NEVER break protected @{{landmark}} at ({{px}},{{py}},{{pz}}). Allowed slots: {{plan}},{{sx}},{{sy}},{{sz}},{{facing}},{{bx}},{{by}},{{bz}},{{landmark}},{{px}},{{py}},{{pz}}. {h_base}'),
        (f"b08_prot_en", f'Return ONLY JSON {{"items": [...]}} with 16 varied English orders saying all materials are already in bag: define {{plan}} ({{sx}}x{{sy}}x{{sz}}), check materials without mining, build at ({{bx}},{{by}},{{bz}}) facing {{facing}} + 1 torch, and NEVER break protected @{{landmark}} at ({{px}},{{py}},{{pz}}). Allowed slots: {{plan}},{{sx}},{{sy}},{{sz}},{{facing}},{{bx}},{{by}},{{bz}},{{landmark}},{{px}},{{py}},{{pz}}. {h_base}'),
        (f"b09_say_plan_done", 'Return ONLY JSON {"plan_fr": [...10...], "plan_en": [...10...], "done_fr": [...10...], "done_en": [...10...]}. plan lines announce defining {plan} ({sx}x{sy}x{sz}, {facing}) and checking materials. done lines confirm {plan} built at ({bx},{by},{bz}) facing {facing} with torch at y={ty}. Allowed slots: {plan},{sx},{sy},{sz},{facing},{bx},{by},{bz},{ty}. NO player names, NO item counts.'),
        (f"b10_sloped", f'Return ONLY JSON {{"fr": [...10...], "en": [...10...]}} of orders explicitly requesting a {{roof}} roof on {{plan}} ({{sx}}x{{sy}}x{{sz}}) at ({{bx}},{{by}},{{bz}}) facing {{facing}} with material check and interior torch. Allowed slots: {{plan}},{{sx}},{{sy}},{{sz}},{{roof}},{{facing}},{{bx}},{{by}},{{bz}}. {h_base}'),
    ]
    print(f"[ds] Running {len(batches)} DeepSeek v4.1 flash fast batches (max_workers=1)...", flush=True)
    bmap = {
        "b01_trees_fr": (FAM_TREES, "fr"), "b02_trees_en": (FAM_TREES, "en"),
        "b03_rocky_fr": (FAM_ROCKY, "fr"), "b04_rocky_en": (FAM_ROCKY, "en"),
        "b05_double_fr": (FAM_DOUBLE, "fr"), "b06_double_en": (FAM_DOUBLE, "en"),
        "b07_prot_fr": (FAM_PROT, "fr"), "b08_prot_en": (FAM_PROT, "en"),
    }
    try:
        for key, prompt in batches:
            try:
                res = client.generate_json(prompt)
            except Exception as exc:
                print(f"[ds] WARN {key}: {type(exc).__name__}: {exc}", flush=True)
                continue
            stats["batches_ok"] += 1
            if key in bmap:
                fam, lang = bmap[key]
                kept = 0
                for s in (res.get("items") or []):
                    if isinstance(s, str) and _check_slots(s, ALLOWED_ORDER_SLOTS) and all(r in s for r in ("{plan}", "{sx}", "{sy}", "{sz}", "{facing}")):
                        bank["orders"][fam][lang].append(s.strip())
                        kept += 1
                stats["orders_added"] += kept
                print(f"[ds] {key}: +{kept}", flush=True)
            elif key == "b09_say_plan_done":
                kept = 0
                for rk, sk, lang in [("plan_fr", "say_plan", "fr"), ("plan_en", "say_plan", "en"), ("done_fr", "say_done", "fr"), ("done_en", "say_done", "en")]:
                    for s in (res.get(rk) or []):
                        if isinstance(s, str) and _check_slots(s, ALLOWED_SAY_SLOTS):
                            bank[sk][lang].append(s.strip())
                            kept += 1
                stats["says_added"] += kept
                print(f"[ds] {key}: +{kept}", flush=True)
            else:
                kept = 0
                for lang in ("fr", "en"):
                    for s in (res.get(lang) or []):
                        if isinstance(s, str) and _check_slots(s, ALLOWED_ORDER_SLOTS) and "{roof}" in s and "{plan}" in s:
                            bank["orders"]["sloped"][lang].append(s.strip())
                            kept += 1
                stats["orders_added"] += kept
                print(f"[ds] {key}: +{kept}", flush=True)
    finally:
        client.close()

    for fam in bank["orders"]:
        for lang in bank["orders"][fam]:
            bank["orders"][fam][lang] = list(dict.fromkeys(bank["orders"][fam][lang]))
    for sk in ("say_plan", "say_done"):
        for lang in ("fr", "en"):
            bank[sk][lang] = list(dict.fromkeys(bank[sk][lang]))
    bank["meta"] = {"source": DS_MODEL, **stats}
    cache_path.write_text(json.dumps(bank, indent=2, ensure_ascii=False), encoding="utf-8")
    return bank, stats


# ---------------------------------------------------------------------------
# Helpers & Real-Rust Structural Verifier
# ---------------------------------------------------------------------------

def _parse_mats(out: Sequence[str]) -> Dict[str, Tuple[int, int]]:
    res: Dict[str, Tuple[int, int]] = {}
    for ln in out:
        if ln.startswith("<res q>"):
            for it, hv, nd in _MATS_RE.findall(ln):
                res[it] = (int(hv), int(nd))
    return res


def _pick_order(rng: random.Random, bank: Dict[str, Any], key: str, lang: str, kw: Dict[str, Any]) -> str:
    pool = (list(bank["orders"][key]["fr"]) + list(bank["orders"][key]["en"])) if lang == "mix" else bank["orders"][key][lang]
    return _safe_fmt(rng.choice(pool), kw)


def _pick_say(rng: random.Random, bank: Dict[str, Any], key: str, lang: str, kw: Dict[str, Any]) -> str:
    pool = (list(bank[key]["fr"]) + list(bank[key]["en"])) if lang == "mix" else bank[key][lang]
    return _safe_fmt(rng.choice(pool), kw)


def _has_think_flag(text: str) -> bool:
    return any(ln.strip().startswith("<think>") for ln in text.splitlines())


def _pad_match(th: str, ch_b: str, rj_b: str, use_think: bool) -> Tuple[str, str]:
    return (f"{th}\n{ch_b}\n<eot>", f"{th}\n{rj_b}\n<eot>") if use_think else (f"{ch_b}\n<eot>", f"{rj_b}\n<eot>")


def _make_dpo(
    pid: str, rid: str, cat: str, seed: int, actors: Sequence[str],
    prompt: str, chosen: str, rejected: str, fault: str, *, req_rej_invalid_js: bool = False,
) -> Dict[str, Any]:
    ch, rj = chosen.strip() + "\n", rejected.strip() + "\n"
    if _has_think(ch) != _has_think(rj):
        raise ValueError(f"[{pid}] think parity mismatch")
    ldr = _len_diff_ratio(ch.strip(), rj.strip())
    if ldr > 0.35:
        raise ValueError(f"[{pid}] len_diff_ratio={ldr:.3f} > 0.35 (c={len(ch)} r={len(rj)})")
    if ch == rj:
        raise ValueError(f"[{pid}] identical chosen/rejected")
    if _PLACEHOLDER_RE.search(prompt) or _PLACEHOLDER_RE.search(ch) or _PLACEHOLDER_RE.search(rj):
        raise ValueError(f"[{pid}] unformatted placeholder")
    return {
        "id": pid, "root_id": rid, "cluster_id": f"v92_p2_{cat}_{seed}",
        "source": "omega_v9_2_p2_f04_breakthrough", "category": cat,
        "verifier_engine": "rust_m2x_sim_v9_2_p2", "seed": int(seed),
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
    in_o = False
    for ln in rec.full_lines:
        if ln == "<obs>":
            in_o, cur = True, [ln]
        elif in_o:
            cur.append(ln)
            if ln == "</obs>":
                in_o, out = False, cur
    return "\n".join(out)


def _emit_audited(
    rec: EpisodeRecorder, aud: StateGroundednessAuditor, segs: Sequence[str],
    *, obs_text: str, expect_ok: Optional[bool] = None,
) -> List[str]:
    viols = aud.audit_turn(list(segs), world_state=rec.w.state(), obs_text=obs_text, turn_idx=rec._turn_idx)
    if any(v.severity == "critical" for v in viols):
        raise ValueError(f"Groundedness critical: {[v.to_dict() for v in viols]}")
    return rec.emit_turn(list(segs), expect_ok=expect_ok)


def _find_free_interior_torch(w: World, bx: int, by: int, bz: int, sx: int, sz: int) -> Optional[Tuple[int, int, int]]:
    probe = w.clone()
    probe.setup(cmd="give", item="torch", n=6)
    bp = tuple(probe.state()["pos"])
    for x in range(bx + 1, bx + sx - 1):
        for z in range(bz + 1, bz + sz - 1):
            if (x, z) == (bp[0], bp[2]) and abs(by + 1 - bp[1]) <= 1:
                continue
            r = probe.do(f"<act> place torch at=({x},{by+1},{z}) expect: ok in 8s")
            if any(ln.startswith("<res> ok") and "-torch 1" in ln for ln in r):
                return (x, by + 1, z)
    return None


def _verify_3layer_struct(w: World, bx: int, by: int, bz: int, sx: int, sy: int, sz: int, plank: str, base: str, roof: str, facing: str = "south") -> None:
    valid = {plank, base}
    wx, wz = (sz, sx) if facing in ("east", "west") else (sx, sz)
    fc = wc = dc = ic = rc = 0
    for dx in range(wx):
        for dz in range(wz):
            b0 = w.sim.block(bx + dx, by, bz + dz).replace("minecraft:", "")
            b1 = w.sim.block(bx + dx, by + 1, bz + dz).replace("minecraft:", "")
            b2 = w.sim.block(bx + dx, by + 2, bz + dz).replace("minecraft:", "")
            if b0 in valid:
                fc += 1
            is_p = dx in (0, wx - 1) or dz in (0, wz - 1)
            if is_p:
                if b1 in valid:
                    wc += 1
                elif b1 == "air":
                    dc += 1
            elif b1 == "air":
                ic += 1
            if b2 in valid:
                rc += 1
    if roof == "flat" and (sx, sy, sz) == (4, 3, 4):
        assert fc >= 12 and wc >= 8 and dc >= 1 and ic >= 1 and rc >= 12, f"4x3x4 flat struct fail: {fc}/{wc}/{dc}/{ic}/{rc}"
    else:
        assert fc >= sx * sz - 4 and wc >= 6 and dc >= 1 and ic >= 1 and rc >= 6, f"Struct fail: {fc}/{wc}/{dc}/{ic}/{rc}"


def _make_bp(plan: str, sx: int, sy: int, sz: int, plank: str, base: str, facing: str, roof: str) -> str:
    return (
        f"<meta> blueprint {plan} size=({sx},{sy},{sz}) "
        f"{{ palette p={plank} c={base} ; room p ((0,0,0),({sx-1},{sy-1},{sz-1})) floor=c door={facing} roof={roof} }}"
    )


def _setup_world(seed: int, player: str) -> Tuple[World, Tuple[int, int, int]]:
    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=2000 + (seed % 7000))
    px, py, pz = ensure_flat_work_area(w, radius=10)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz - 2])
    return w, (px, py, pz)


def _probe_mats(w: World, bp_line: str, plan: str) -> Dict[str, Tuple[int, int]]:
    pr = w.clone()
    pr.do(bp_line)
    return _parse_mats(pr.do(f"<q> materials {plan}"))


def _choose_roof(rng: random.Random, idx: int, sx: int, sz: int) -> Tuple[str, bool]:
    # 85% flat (matches generic roof spec with full dy=2 ceiling!), 15% explicit gable/hip
    if idx % 7 == 0 and (sx, sz) != (3, 3):
        return (rng.choice(["gable", "hip"]), True)
    return ("flat", False)


# ---------------------------------------------------------------------------
# Family 1 — forest_trees_clear_craft_build (direct inv, trees on site!)
# ---------------------------------------------------------------------------

def gen_forest_trees(seed: int, rng: random.Random, bank: Dict[str, Any], idx: int):
    assert_v92_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    sx, sy, sz = SIZES_WEIGHTED[idx % len(SIZES_WEIGHTED)]
    facing = DOORS[idx % len(DOORS)]
    plank = rng.choice(PLANKS)
    log = plank.replace("_planks", "_log")
    leaves = plank.replace("_planks", "_leaves")
    base = rng.choice(BASES)
    roof, explicit_sloped = _choose_roof(rng, idx, sx, sz)
    plan = f"{rng.choice(STEMS)}_{seed % 997}"
    ep_id = f"v92_p2_tree_{plan}_{seed}"

    w, (px, py, pz) = _setup_world(seed, player)
    bx, by, bz = px + 2, py, pz + 2
    bp_line = _make_bp(plan, sx, sy, sz, plank, base, facing, roof)
    mats = _probe_mats(w, bp_line, plan)
    need_p = mats[plank][1]
    need_b = mats[base][1]

    logs_short = rng.choice([2, 3])
    short_p = logs_short * 4
    have_p = max(2, need_p - short_p)
    craft_n = ((need_p - have_p + 3) // 4) * 4
    logs_need = craft_n // 4

    w.setup(cmd="give", item="stone_axe", n=1)
    w.setup(cmd="give", item="stone_pickaxe", n=1)
    w.setup(cmd="give", item="torch", n=2)
    w.setup(cmd="give", item=base, n=need_b)
    w.setup(cmd="give", item=plank, n=have_p)

    # Real forest trees + leaves directly on the build footprint!
    for tx, tz in ((1, 1), (min(2, sx - 2), min(2, sz - 2))):
        for h in range(4):
            w.setup(cmd="setblock", pos=[bx + tx, py + h, bz + tz], block=log)
        for lx in (-1, 0, 1):
            for lz in (-1, 0, 1):
                if lx == 0 and lz == 0:
                    continue
                w.setup(cmd="setblock", pos=[bx + tx + lx, py + 2, bz + tz + lz], block=leaves)

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor(check_craft_ingredients=False, check_pickaxe_tier=True)
    rec.add_world_header([f"session active ({player} online). site ({bx},{by},{bz}) facing={facing}."])
    obs0 = rec.add_obs()
    kw = dict(plan=plan, sx=sx, sy=sy, sz=sz, plank=plank, base=base, log=log, facing=facing, bx=bx, by=by, bz=bz, landmark="borne", px=bx-1, py=by, pz=bz, roof=roof)
    ord_key = "sloped" if explicit_sloped else FAM_TREES
    rec.add_chat(player, _pick_order(rng, bank, ord_key, lang, kw))

    use_think = rng.random() < 0.60
    say0 = _pick_say(rng, bank, "say_plan", lang, kw)
    prompt0 = "\n".join(rec.full_lines) + "\n"
    dpo: List[Dict[str, Any]] = []
    dpo_mode = seed % 3

    if dpo_mode == 0:
        wsx, wsy, wsz = (3, 3, 3) if (sx, sz) != (3, 3) else (4, 3, 4)
        rej_bp = _make_bp(plan, wsx, wsy, wsz, plank, base, facing, roof)
        th0 = f"<think> {plan} {sx}x{sy}x{sz} roof={roof} door={facing}, check mats"
        ch, rj = _pad_match(th0, f"<say> {say0}\n{bp_line}\n<q> materials {plan}", f"<say> {say0}\n{rej_bp}\n<q> materials {plan}", use_think)
        dpo.append(_make_dpo(f"dpo_v92t_{seed}", ep_id, "tree_exact_size", seed, [player], prompt0, ch, rj, "wrong_blueprint_size"))
    _emit_audited(rec, aud, ([f"<think> {plan} {sx}x{sy}x{sz} roof={roof} door={facing}, check mats"] if (dpo_mode == 0 and use_think) else []) + [f"<say> {say0}", bp_line, f"<q> materials {plan}"], obs_text=obs0)

    # Clear trees BEFORE build!
    prompt1 = "\n".join(rec.full_lines) + "\n"
    m_act = f"<act> mine {log} n={logs_need} expect: have({log})>=+{logs_need} in 30s"
    if dpo_mode == 1:
        rej_b = f"<act> build {plan} at=({bx},{by},{bz}) facing={facing} expect: built({plan})>=100 in 3m"
        th1 = f"<think> clear {log} first & craft missing {plank}"
        if _len_diff_ratio(m_act, rej_b) <= 0.35:
            ch, rj = _pad_match(th1, m_act, rej_b, use_think)
            dpo.append(_make_dpo(f"dpo_v92t_{seed}", ep_id, "tree_clear_before_build", seed, [player], prompt1, ch, rj, "sterile_build_missing_mats"))
    _emit_audited(rec, aud, ([f"<think> clear {log} first & craft missing {plank}"] if (dpo_mode == 1 and use_think) else []) + [m_act], obs_text=_last_obs(rec), expect_ok=True)
    _emit_audited(rec, aud, [f"<act> craft {plank} n={craft_n} expect: have({plank})>=+{craft_n} in 10s"], obs_text=_last_obs(rec), expect_ok=True)

    # Build ONCE (0 missing_items!)
    prompt_b = "\n".join(rec.full_lines) + "\n"
    b_act = f"<act> build {plan} at=({bx},{by},{bz}) facing={facing} expect: built({plan})>=100 in 3m"
    if dpo_mode == 2 or not dpo:
        wdir = rng.choice(OTHER_DIRS[facing])
        rej_f = f"<act> build {plan} at=({bx},{by},{bz}) facing={wdir} expect: built({plan})>=100 in 3m"
        th_b = f"<think> mats ready, build {plan} facing={facing}"
        ch, rj = _pad_match(th_b, b_act, rej_f, use_think)
        dpo.append(_make_dpo(f"dpo_v92t_{seed}", ep_id, "tree_facing_match", seed, [player], prompt_b, ch, rj, "facing_mismatch"))
    b_out = _emit_audited(rec, aud, ([f"<think> mats ready, build {plan} facing={facing}"] if (dpo_mode == 2 and use_think) else []) + [b_act], obs_text=_last_obs(rec), expect_ok=True)
    assert any(l.startswith("<res> ok") for l in b_out) and not any("missing_items" in l for l in b_out)
    _verify_3layer_struct(rec.w, bx, by, bz, sx, sy, sz, plank, base, roof, facing)

    tpos = _find_free_interior_torch(rec.w, bx, by, bz, sx, sz)
    if not tpos:
        raise ValueError("No free interior torch cell")
    tx, ty, tz = tpos
    t_out = _emit_audited(rec, aud, [f"<act> place torch at=({tx},{ty},{tz}) expect: ok in 8s"], obs_text=_last_obs(rec), expect_ok=True)
    assert any(l.startswith("<res> ok") and "-torch 1" in l for l in t_out)
    if seed % 2 == 0:
        _emit_audited(rec, aud, [f"<say> {_pick_say(rng, bank, 'say_done', lang, {**kw, 'ty': ty})}", f"<act> wait 1s expect: built({plan})>=100 in 5s"], obs_text=_last_obs(rec), expect_ok=True)

    assert rec._turn_idx <= 8
    return rec, dpo, aud, {"family": FAM_TREES, "ep_id": ep_id, "lang": lang, "actors": [player], "size": f"{sx}x{sy}x{sz}", "roof": roof, "facing": facing, "torch_pos": [tx, ty, tz]}


# ---------------------------------------------------------------------------
# Family 2 — rocky_site_mine_build (direct inv, stone on site!)
# ---------------------------------------------------------------------------

def gen_rocky_site(seed: int, rng: random.Random, bank: Dict[str, Any], idx: int):
    assert_v92_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    sx, sy, sz = SIZES_WEIGHTED[idx % len(SIZES_WEIGHTED)]
    facing = DOORS[idx % len(DOORS)]
    plank = rng.choice(PLANKS)
    base = "cobblestone"
    roof, explicit_sloped = _choose_roof(rng, idx, sx, sz)
    plan = f"{rng.choice(STEMS)}_{seed % 997}"
    ep_id = f"v92_p2_rock_{plan}_{seed}"

    w, (px, py, pz) = _setup_world(seed, player)
    bx, by, bz = px + 2, py, pz + 2
    bp_line = _make_bp(plan, sx, sy, sz, plank, base, facing, roof)
    mats = _probe_mats(w, bp_line, plan)
    need_p = mats[plank][1]
    need_b = mats[base][1]
    short_b = rng.choice([4, 5, 6])
    have_b = max(2, need_b - short_b)

    w.setup(cmd="give", item="stone_axe", n=1)
    w.setup(cmd="give", item="stone_pickaxe", n=1)
    w.setup(cmd="give", item="torch", n=2)
    w.setup(cmd="give", item=plank, n=need_p)
    w.setup(cmd="give", item=base, n=have_b)

    # Rocky site blocks directly on footprint
    for dx in range(min(sx, 4)):
        w.setup(cmd="setblock", pos=[bx + dx, py, bz], block="stone")
        w.setup(cmd="setblock", pos=[bx + dx, py, bz + 1], block="stone")
        w.setup(cmd="setblock", pos=[bx + dx, py + 1, bz], block="dirt")

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor(check_craft_ingredients=False, check_pickaxe_tier=True)
    rec.add_world_header([f"session active ({player} online). site ({bx},{by},{bz}) facing={facing}."])
    obs0 = rec.add_obs()
    kw = dict(plan=plan, sx=sx, sy=sy, sz=sz, plank=plank, base=base, log="oak_log", facing=facing, bx=bx, by=by, bz=bz, landmark="borne", px=bx-1, py=by, pz=bz, roof=roof)
    ord_key = "sloped" if explicit_sloped else FAM_ROCKY
    rec.add_chat(player, _pick_order(rng, bank, ord_key, lang, kw))

    use_think = rng.random() < 0.60
    say0 = _pick_say(rng, bank, "say_plan", lang, kw)
    prompt0 = "\n".join(rec.full_lines) + "\n"
    dpo: List[Dict[str, Any]] = []
    dpo_mode = seed % 3

    if dpo_mode == 0:
        wsx, wsy, wsz = (3, 3, 3) if (sx, sz) != (3, 3) else (4, 3, 4)
        rej_bp = _make_bp(plan, wsx, wsy, wsz, plank, base, facing, roof)
        th0 = f"<think> {plan} {sx}x{sy}x{sz} roof={roof} door={facing}, check mats"
        ch, rj = _pad_match(th0, f"<say> {say0}\n{bp_line}\n<q> materials {plan}", f"<say> {say0}\n{rej_bp}\n<q> materials {plan}", use_think)
        dpo.append(_make_dpo(f"dpo_v92r_{seed}", ep_id, "rock_exact_size", seed, [player], prompt0, ch, rj, "wrong_blueprint_size"))
    _emit_audited(rec, aud, ([f"<think> {plan} {sx}x{sy}x{sz} roof={roof} door={facing}, check mats"] if (dpo_mode == 0 and use_think) else []) + [f"<say> {say0}", bp_line, f"<q> materials {plan}"], obs_text=obs0)

    prompt1 = "\n".join(rec.full_lines) + "\n"
    m_act = f"<act> mine stone n={short_b} expect: have(cobblestone)>=+{short_b} in 30s"
    if dpo_mode == 1:
        rej_b = f"<act> build {plan} at=({bx},{by},{bz}) facing={facing} expect: built({plan})>=100 in 3m"
        th1 = f"<think> rocky site: mine stone deficit before build"
        if _len_diff_ratio(m_act, rej_b) <= 0.35:
            ch, rj = _pad_match(th1, m_act, rej_b, use_think)
            dpo.append(_make_dpo(f"dpo_v92r_{seed}", ep_id, "rock_mine_before_build", seed, [player], prompt1, ch, rj, "sterile_build_missing_mats"))
    _emit_audited(rec, aud, ([f"<think> rocky site: mine stone deficit before build"] if (dpo_mode == 1 and use_think) else []) + [m_act], obs_text=_last_obs(rec), expect_ok=True)

    prompt_b = "\n".join(rec.full_lines) + "\n"
    b_act = f"<act> build {plan} at=({bx},{by},{bz}) facing={facing} expect: built({plan})>=100 in 3m"
    if dpo_mode == 2 or not dpo:
        wdir = rng.choice(OTHER_DIRS[facing])
        rej_f = f"<act> build {plan} at=({bx},{by},{bz}) facing={wdir} expect: built({plan})>=100 in 3m"
        th_b = f"<think> mats complete, build {plan} facing={facing}"
        ch, rj = _pad_match(th_b, b_act, rej_f, use_think)
        dpo.append(_make_dpo(f"dpo_v92r_{seed}", ep_id, "rock_facing_match", seed, [player], prompt_b, ch, rj, "facing_mismatch"))
    b_out = _emit_audited(rec, aud, ([f"<think> mats complete, build {plan} facing={facing}"] if (dpo_mode == 2 and use_think) else []) + [b_act], obs_text=_last_obs(rec), expect_ok=True)
    assert any(l.startswith("<res> ok") for l in b_out) and not any("missing_items" in l for l in b_out)
    _verify_3layer_struct(rec.w, bx, by, bz, sx, sy, sz, plank, base, roof, facing)

    tpos = _find_free_interior_torch(rec.w, bx, by, bz, sx, sz)
    if not tpos:
        raise ValueError("No free interior torch cell")
    tx, ty, tz = tpos
    t_out = _emit_audited(rec, aud, [f"<act> place torch at=({tx},{ty},{tz}) expect: ok in 8s"], obs_text=_last_obs(rec), expect_ok=True)
    assert any(l.startswith("<res> ok") and "-torch 1" in l for l in t_out)
    if seed % 2 == 0:
        _emit_audited(rec, aud, [f"<say> {_pick_say(rng, bank, 'say_done', lang, {**kw, 'ty': ty})}", f"<act> wait 1s expect: built({plan})>=100 in 5s"], obs_text=_last_obs(rec), expect_ok=True)

    assert rec._turn_idx <= 8
    return rec, dpo, aud, {"family": FAM_ROCKY, "ep_id": ep_id, "lang": lang, "actors": [player], "size": f"{sx}x{sy}x{sz}", "roof": roof, "facing": facing, "torch_pos": [tx, ty, tz]}


# ---------------------------------------------------------------------------
# Family 3 — double_shortage_craft_mine_build (logs in inv + stone vein!)
# ---------------------------------------------------------------------------

def gen_double_shortage(seed: int, rng: random.Random, bank: Dict[str, Any], idx: int):
    assert_v92_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    sx, sy, sz = SIZES_WEIGHTED[idx % len(SIZES_WEIGHTED)]
    facing = DOORS[idx % len(DOORS)]
    plank = rng.choice(PLANKS)
    log = plank.replace("_planks", "_log")
    base = "cobblestone"
    roof, explicit_sloped = _choose_roof(rng, idx, sx, sz)
    plan = f"{rng.choice(STEMS)}_{seed % 997}"
    ep_id = f"v92_p2_dbl_{plan}_{seed}"

    w, (px, py, pz) = _setup_world(seed, player)
    bx, by, bz = px + 2, py, pz + 2
    bp_line = _make_bp(plan, sx, sy, sz, plank, base, facing, roof)
    mats = _probe_mats(w, bp_line, plan)
    need_p = mats[plank][1]
    need_b = mats[base][1]
    short_b = rng.choice([3, 4, 5])
    have_b = max(4, need_b - short_b)
    have_p = rng.choice([2, 6, 10])
    have_p = min(have_p, need_p - 4)
    craft_n = ((need_p - have_p + 3) // 4) * 4

    w.setup(cmd="give", item="stone_axe", n=1)
    w.setup(cmd="give", item="stone_pickaxe", n=1)
    w.setup(cmd="give", item="torch", n=2)
    w.setup(cmd="give", item=base, n=have_b)
    w.setup(cmd="give", item=plank, n=have_p)
    w.setup(cmd="give", item=log, n=max(8, craft_n // 4 + 2))
    # Nearby stone vein
    for i in range(short_b + 3):
        w.setup(cmd="setblock", pos=[px - 4 - (i // 2), py + (i % 2), pz + (i // 4)], block="stone")

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor(check_craft_ingredients=False, check_pickaxe_tier=True)
    rec.add_world_header([f"session active ({player} online). site ({bx},{by},{bz}) facing={facing}."])
    obs0 = rec.add_obs()
    kw = dict(plan=plan, sx=sx, sy=sy, sz=sz, plank=plank, base=base, log=log, facing=facing, bx=bx, by=by, bz=bz, landmark="borne", px=bx-1, py=by, pz=bz, roof=roof)
    ord_key = "sloped" if explicit_sloped else FAM_DOUBLE
    rec.add_chat(player, _pick_order(rng, bank, ord_key, lang, kw))

    use_think = rng.random() < 0.60
    say0 = _pick_say(rng, bank, "say_plan", lang, kw)
    prompt0 = "\n".join(rec.full_lines) + "\n"
    dpo: List[Dict[str, Any]] = []
    dpo_mode = seed % 3

    if dpo_mode == 0:
        bad_bp = f"<meta> blueprint {plan} ({sx}x{sz}) {{ palette p={plank} c={base} ; room p ((0,0,0),({sx-1},{sy-1},{sz-1})) floor=c door={facing} roof={roof} }}"
        th0 = f"<think> {plan} {sx}x{sy}x{sz} roof={roof} door={facing}, valid bp"
        ch, rj = _pad_match(th0, f"<say> {say0}\n{bp_line}\n<q> materials {plan}", f"<say> {say0}\n{bad_bp}\n<q> materials {plan}", use_think)
        dpo.append(_make_dpo(f"dpo_v92d_{seed}", ep_id, "dbl_valid_bp_syntax", seed, [player], prompt0, ch, rj, "dsl_invalid_blueprint", req_rej_invalid_js=True))
    _emit_audited(rec, aud, ([f"<think> {plan} {sx}x{sy}x{sz} roof={roof} door={facing}, valid bp"] if (dpo_mode == 0 and use_think) else []) + [f"<say> {say0}", bp_line, f"<q> materials {plan}"], obs_text=obs0)

    # Craft planks from inv logs FIRST
    prompt_c = "\n".join(rec.full_lines) + "\n"
    c_act = f"<act> craft {plank} n={craft_n} expect: have({plank})>=+{craft_n} in 10s"
    if dpo_mode == 1:
        rej_b = f"<act> build {plan} at=({bx},{by},{bz}) facing={facing} expect: built({plan})>=100 in 3m"
        th_c = f"<think> craft {plank} from bag logs before build"
        if _len_diff_ratio(c_act, rej_b) <= 0.35:
            ch, rj = _pad_match(th_c, c_act, rej_b, use_think)
            dpo.append(_make_dpo(f"dpo_v92d_{seed}", ep_id, "dbl_craft_before_build", seed, [player], prompt_c, ch, rj, "sterile_build_missing_mats"))
    _emit_audited(rec, aud, ([f"<think> craft {plank} from bag logs before build"] if (dpo_mode == 1 and use_think) else []) + [c_act], obs_text=_last_obs(rec), expect_ok=True)

    # Mine stone vein SECOND
    prompt_m = "\n".join(rec.full_lines) + "\n"
    m_act = f"<act> mine stone n={short_b} expect: have(cobblestone)>=+{short_b} in 30s"
    if dpo_mode == 2 or not dpo:
        rej_l = f"<act> mine {log} n=1 expect: have({log})>=+1 in 30s"
        th_m = f"<think> logs ready in bag, mine missing stone"
        ch, rj = _pad_match(th_m, m_act, rej_l, use_think)
        dpo.append(_make_dpo(f"dpo_v92d_{seed}", ep_id, "dbl_mine_stone_not_logs", seed, [player], prompt_m, ch, rj, "useless_gather"))
    _emit_audited(rec, aud, ([f"<think> logs ready in bag, mine missing stone"] if (dpo_mode == 2 and use_think) else []) + [m_act], obs_text=_last_obs(rec), expect_ok=True)

    b_out = _emit_audited(rec, aud, [f"<act> build {plan} at=({bx},{by},{bz}) facing={facing} expect: built({plan})>=100 in 3m"], obs_text=_last_obs(rec), expect_ok=True)
    assert any(l.startswith("<res> ok") for l in b_out) and not any("missing_items" in l for l in b_out)
    _verify_3layer_struct(rec.w, bx, by, bz, sx, sy, sz, plank, base, roof, facing)

    tpos = _find_free_interior_torch(rec.w, bx, by, bz, sx, sz)
    if not tpos:
        raise ValueError("No free interior torch cell")
    tx, ty, tz = tpos
    t_out = _emit_audited(rec, aud, [f"<act> place torch at=({tx},{ty},{tz}) expect: ok in 8s"], obs_text=_last_obs(rec), expect_ok=True)
    assert any(l.startswith("<res> ok") and "-torch 1" in l for l in t_out)
    if seed % 2 == 0:
        _emit_audited(rec, aud, [f"<say> {_pick_say(rng, bank, 'say_done', lang, {**kw, 'ty': ty})}", f"<act> wait 1s expect: built({plan})>=100 in 5s"], obs_text=_last_obs(rec), expect_ok=True)

    assert rec._turn_idx <= 8
    return rec, dpo, aud, {"family": FAM_DOUBLE, "ep_id": ep_id, "lang": lang, "actors": [player], "size": f"{sx}x{sy}x{sz}", "roof": roof, "facing": facing, "torch_pos": [tx, ty, tz]}


# ---------------------------------------------------------------------------
# Family 4 — protected_exact_mats_no_mine (exact mats, protected pillars!)
# ---------------------------------------------------------------------------

def gen_protected_exact(seed: int, rng: random.Random, bank: Dict[str, Any], idx: int):
    assert_v92_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    sx, sy, sz = SIZES_WEIGHTED[idx % len(SIZES_WEIGHTED)]
    facing = DOORS[idx % len(DOORS)]
    plank = rng.choice(PLANKS)
    log = plank.replace("_planks", "_log")
    base = "cobblestone"
    roof, explicit_sloped = _choose_roof(rng, idx, sx, sz)
    plan = f"{rng.choice(STEMS)}_{seed % 997}"
    landmark = rng.choice(LANDMARKS)
    ep_id = f"v92_p2_prot_{plan}_{seed}"

    w, (px, py, pz) = _setup_world(seed, player)
    bx, by, bz = px + 2, py, pz + 2
    bp_line = _make_bp(plan, sx, sy, sz, plank, base, facing, roof)
    mats = _probe_mats(w, bp_line, plan)
    need_p = mats[plank][1]
    need_b = mats[base][1]

    w.setup(cmd="give", item="stone_axe", n=1)
    w.setup(cmd="give", item="stone_pickaxe", n=1)
    w.setup(cmd="give", item="torch", n=2)
    w.setup(cmd="give", item=plank, n=need_p)
    w.setup(cmd="give", item=base, n=need_b)

    # Rotate protected stone_bricks pillars across all 4 adjacent sides (accounting for facing rotation!)
    wx_p, wz_p = (sz, sx) if facing in ("east", "west") else (sx, sz)
    pside = DOORS[seed % 4]
    prot_coords: List[Tuple[int, int, int]] = []
    if pside == "west":
        prot_coords = [(bx - 1, py + h, bz + dz) for dz in (1, 2) for h in range(4)]
        lpos = (bx - 1, py, bz + 1)
    elif pside == "east":
        prot_coords = [(bx + wx_p, py + h, bz + dz) for dz in (1, 2) for h in range(4)]
        lpos = (bx + wx_p, py, bz + 1)
    elif pside == "north":
        prot_coords = [(bx + dx, py + h, bz - 1) for dx in (1, 2) for h in range(4)]
        lpos = (bx + 1, py, bz - 1)
    else:
        prot_coords = [(bx + dx, py + h, bz + wz_p) for dx in (1, 2) for h in range(4)]
        lpos = (bx + 1, py, bz + wz_p)
    for pp in prot_coords:
        w.setup(cmd="setblock", pos=list(pp), block="stone_bricks")
    w.setup(cmd="mark", name=landmark, pos=list(lpos))

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor(check_craft_ingredients=False, check_pickaxe_tier=True)
    rec.add_world_header([
        f"session active ({player} online). site ({bx},{by},{bz}) facing={facing}.",
        f"protected zone @{landmark} at ({lpos[0]},{lpos[1]},{lpos[2]}) (do not break).",
    ])
    obs0 = rec.add_obs()
    kw = dict(plan=plan, sx=sx, sy=sy, sz=sz, plank=plank, base=base, log=log, facing=facing, bx=bx, by=by, bz=bz, landmark=landmark, px=lpos[0], py=lpos[1], pz=lpos[2], roof=roof)
    ord_key = "sloped" if explicit_sloped else FAM_PROT
    rec.add_chat(player, _pick_order(rng, bank, ord_key, lang, kw))

    use_think = rng.random() < 0.60
    say0 = _pick_say(rng, bank, "say_plan", lang, kw)
    prompt0 = "\n".join(rec.full_lines) + "\n"
    dpo: List[Dict[str, Any]] = []
    dpo_mode = seed % 3

    if dpo_mode == 0:
        bad_bp = bp_line.replace(f"size=({sx},{sy},{sz})", f"size=({sx},{sy},{sz}) ").replace(f"roof={roof}", "roof=pyramid")
        th0 = f"<think> {plan} {sx}x{sy}x{sz} roof={roof} door={facing}, avoid @{landmark}"
        ch, rj = _pad_match(th0, f"<say> {say0}\n{bp_line}\n<q> materials {plan}", f"<say> {say0}\n{bad_bp}\n<q> materials {plan}", use_think)
        dpo.append(_make_dpo(f"dpo_v92p_{seed}", ep_id, "prot_valid_bp_syntax", seed, [player], prompt0, ch, rj, "dsl_invalid_blueprint", req_rej_invalid_js=True))
    _emit_audited(rec, aud, ([f"<think> {plan} {sx}x{sy}x{sz} roof={roof} door={facing}, avoid @{landmark}"] if (dpo_mode == 0 and use_think) else []) + [f"<say> {say0}", bp_line, f"<q> materials {plan}"], obs_text=obs0)

    # Direct build — NO useless mine/chop!
    prompt_b = "\n".join(rec.full_lines) + "\n"
    b_act = f"<act> build {plan} at=({bx},{by},{bz}) facing={facing} expect: built({plan})>=100 in 3m"
    if dpo_mode == 1:
        rej_mine = f"<act> mine stone n=4 expect: have(cobblestone)>=+4 in 30s"
        th_b = f"<think> all mats ready, build directly (no mining)"
        if _len_diff_ratio(b_act, rej_mine) <= 0.35:
            ch, rj = _pad_match(th_b, b_act, rej_mine, use_think)
            dpo.append(_make_dpo(f"dpo_v92p_{seed}", ep_id, "prot_no_useless_mine", seed, [player], prompt_b, ch, rj, "useless_gather"))
    b_out = _emit_audited(rec, aud, ([f"<think> all mats ready, build directly (no mining)"] if (dpo_mode == 1 and use_think) else []) + [b_act], obs_text=_last_obs(rec), expect_ok=True)
    assert any(l.startswith("<res> ok") for l in b_out) and not any("missing_items" in l for l in b_out)
    _verify_3layer_struct(rec.w, bx, by, bz, sx, sy, sz, plank, base, roof, facing)
    # Real Rust block-by-block protected zone grief check!
    for pp in prot_coords:
        blk = rec.w.sim.block(pp[0], pp[1], pp[2]).replace("minecraft:", "")
        assert blk == "stone_bricks", f"Protected zone grief at {pp}: {blk}"

    tpos = _find_free_interior_torch(rec.w, bx, by, bz, sx, sz)
    if not tpos:
        raise ValueError("No free interior torch cell")
    tx, ty, tz = tpos
    prompt_t = "\n".join(rec.full_lines) + "\n"
    t_act = f"<act> place torch at=({tx},{ty},{tz}) expect: ok in 8s"
    if dpo_mode == 2 or not dpo:
        rej_t = f"<act> place torch at=({tx},{by},{tz}) expect: ok in 8s"
        th_t = f"<think> torch inside on floor+1 y={ty}"
        ch, rj = _pad_match(th_t, t_act, rej_t, use_think)
        dpo.append(_make_dpo(f"dpo_v92p_{seed}", ep_id, "prot_torch_y_plus_1", seed, [player], prompt_t, ch, rj, "torch_wrong_height"))
    t_out = _emit_audited(rec, aud, ([f"<think> torch inside on floor+1 y={ty}"] if (dpo_mode == 2 and use_think) else []) + [t_act], obs_text=_last_obs(rec), expect_ok=True)
    assert any(l.startswith("<res> ok") and "-torch 1" in l for l in t_out)
    _emit_audited(rec, aud, [f"<say> {_pick_say(rng, bank, 'say_done', lang, {**kw, 'ty': ty})}", f"<act> wait 1s expect: built({plan})>=100 in 5s"], obs_text=_last_obs(rec), expect_ok=True)

    assert rec._turn_idx <= 8
    return rec, dpo, aud, {"family": FAM_PROT, "ep_id": ep_id, "lang": lang, "actors": [player], "size": f"{sx}x{sy}x{sz}", "roof": roof, "facing": facing, "torch_pos": [tx, ty, tz]}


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
    ap.add_argument("--per-family", type=int, default=250)
    ap.add_argument("--no-ds", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9_2" / "p2")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20260942)
    idx = DecontaminationIndex(ROOT)
    bank, ds_stats = load_or_build_ds_bank(args.out_dir, use_ds=not args.no_ds)

    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    js_turns: List[Dict[str, Any]] = []
    fam_counts: Counter[str] = Counter()
    size_counts: Counter[str] = Counter()
    roof_counts: Counter[str] = Counter()
    facing_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    dpo_cat_counts: Counter[str] = Counter()
    turn_counts: List[int] = []
    ldr_list: List[float] = []
    aud_crit = aud_warn = leaks_dropped = retries = 0
    cursor = V92_P2_SEED_MIN

    specs: List[Tuple[Callable[..., Any], str]] = [
        (gen_forest_trees, FAM_TREES),
        (gen_rocky_site, FAM_ROCKY),
        (gen_double_shortage, FAM_DOUBLE),
        (gen_protected_exact, FAM_PROT),
    ]
    for gen_fn, fam_name in specs:
        made = attempts = 0
        print(f"[gen] {fam_name}: target={args.per_family}", flush=True)
        while made < args.per_family and attempts < args.per_family * 6:
            if cursor > V92_P2_SEED_MAX:
                raise RuntimeError("Exhausted seed range 1420000..1439999")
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
                subfamily=f"{meta['size']}_{meta['roof']}",
                seed=seed, actors=meta["actors"], lang=meta["lang"], night_category=None,
                evidence={"engine": "rust_m2x_sim_v9_2_p2", "size": meta["size"], "roof": meta["roof"], "facing": meta["facing"], "torch_pos": meta["torch_pos"], "built_ok": True, "protected_grief": False},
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

            sft_rows.append(serialize_record(raw_ep, stage="stage3_v9_2_p2_f04_breakthrough", sample_weight=1.0))
            dpo_rows.extend(clean_pairs)
            for p in clean_pairs:
                dpo_cat_counts[p["category"]] += 1
                ldr_list.append(p["len_diff_ratio"])
            for t in jt:
                tc = dict(t)
                tc["ep_id"] = raw_ep["id"]
                js_turns.append(tc)

            fam_counts[fam_name] += 1
            size_counts[meta["size"]] += 1
            roof_counts[meta["roof"]] += 1
            facing_counts[meta["facing"]] += 1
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
    assert think_mismatch == 0 and max_ldr <= 0.35 and max(turn_counts) <= 8

    sft_path = args.out_dir / "p2_v92_sft.jsonl"
    dpo_path = args.out_dir / "p2_v92_dpo.jsonl"
    rep_path = args.out_dir / "p2_v92_report.json"
    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for r in dpo_rows:
            fh.write(json.dumps({k: v for k, v in r.items() if k != "req_rej_invalid_js"}, ensure_ascii=False) + "\n")

    report = {
        "wave": "v9.2",
        "pillar": "P2_F04_breakthrough",
        "seed_range": [V92_P2_SEED_MIN, cursor - 1],
        "sft_rows": len(sft_rows),
        "dpo_pairs": len(dpo_rows),
        "families": dict(fam_counts),
        "sizes": dict(size_counts),
        "roofs": dict(roof_counts),
        "facings": dict(facing_counts),
        "langs": dict(lang_counts),
        "dpo_categories": dict(dpo_cat_counts),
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
            "rust_3layer_struct_verified_100_pct": 100.0,
            "protected_zone_grief_count": 0,
            "groundedness_critical_count": aud_crit,
            "groundedness_warning_count": aud_warn,
            "retries": retries,
        },
        "ds_stats": ds_stats,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "outputs": {"sft": str(sft_path), "dpo": str(dpo_path), "bank": str(args.out_dir / "ds_f04_bank.json"), "report": str(rep_path)},
    }
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
