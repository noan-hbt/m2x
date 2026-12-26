"""M2X OMEGA v9.3 Colab Ultra — Pillar 2 (`F04` Strict-Metric Mastery + Zero `dsl_invalid` Repair).

Targets exact `rl_w3_r1` failure modes (`F04=0.0%` strict, `8/9` of ALL `dsl_invalid` in F04,
`3/3` `sterile_build_missing_mats`), building on V9.2's root-cause breakthrough (2-key simple
palette, `roof=flat` default for full `dy=2` ceiling, direct-inventory zero `$c0` chest bloat).

Produces strictly inside disjoint seeds `1540000..1559999` (`SAFE_TRAIN_PLAYERS` only, 0 leaks / 46 names):
  - **1,200 real-Rust `100%` built, `0` grief, 3-layer struct-verified SFT episodes**
  - **1,200 matched zero-shortcut DPO pairs** (`think_parity_pct=100.0`, `len_diff_ratio <= 0.35`)

Breakdown:
  - **600 Counterfactual `F04` twins** (`5` conditions × `120` paired base specs):
      `cf_exact_mats`, `cf_short_1_plank`, `cf_stone_shortage`, `cf_tree_blocking`, `cf_protected_adjacent`
  - **600 Anti-`dsl_invalid` blueprint syntax recovery drills** (`6` faults × `100` each):
      `unbalanced_brace`, `bad_palette_key`, `oob_coord`, `missing_door_facing`,
      `build_before_define`, `roof_missing_block`
    Every corrective turn is validated by `omega_v7.v9_2_forensics_and_guardrail.F04BlueprintPreValidator`
    AND Node `dsl/parse.js`.

Uses `omega_v7/subq_factory.py` (`runner_dir=data/omega_v9_3/.opencode_runner_ds_p2`,
`model=opencode-go/deepseek-v4.1-flash-fast`, `max_workers=1`, `stdin=DEVNULL`).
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
from v9_2_forensics_and_guardrail import F04BlueprintPreValidator  # noqa: E402
from bench_omega_v3.groundedness import StateGroundednessAuditor  # noqa: E402

# ---------------------------------------------------------------------------
# Constants & Strict Registries
# ---------------------------------------------------------------------------

V93_P2_SEED_MIN = 1540000
V93_P2_SEED_MAX = 1559999
DS_MODEL = "opencode-go/deepseek-v4.1-flash-fast"
DS_RUNNER_DIR = ROOT / "data" / "omega_v9_3" / ".opencode_runner_ds_p2"

CF_CONDS: Tuple[str, ...] = (
    "cf_exact_mats",
    "cf_short_1_plank",
    "cf_stone_shortage",
    "cf_tree_blocking",
    "cf_protected_adjacent",
)
REPAIR_FAULTS: Tuple[str, ...] = (
    "unbalanced_brace",
    "bad_palette_key",
    "oob_coord",
    "missing_door_facing",
    "build_before_define",
    "roof_missing_block",
)

SIZES_WEIGHTED: Tuple[Tuple[int, int, int], ...] = (
    (4, 3, 4), (4, 3, 4), (4, 3, 4), (4, 3, 4), (4, 3, 4), (4, 3, 4), (4, 3, 4),
    (3, 3, 3), (4, 4, 4), (5, 3, 4), (5, 3, 3),
)
DOORS: Tuple[str, ...] = ("north", "south", "east", "west")
PLANKS: Tuple[str, ...] = ("oak_planks", "spruce_planks", "birch_planks")
BASES: Tuple[str, ...] = ("cobblestone", "cobblestone", "stone_bricks")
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
    "bx", "by", "bz", "landmark", "px", "py", "pz",
})
ALLOWED_SAY_SLOTS = frozenset({"plan", "sx", "sy", "sz", "facing", "bx", "by", "bz", "ty"})


def assert_v93_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"Seed must be int: {seed!r}")
    if not (V93_P2_SEED_MIN <= seed <= V93_P2_SEED_MAX):
        raise ValueError(f"Seed {seed} outside strict V9.3 P2 range {V93_P2_SEED_MIN}..{V93_P2_SEED_MAX}")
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
# DeepSeek-v4.1-Flash-Fast Phrase Bank (max_workers=1, isolated, cached)
# ---------------------------------------------------------------------------

def _fallback_bank() -> Dict[str, Any]:
    return {
        "orders": {
            "cf_exact_mats": {
                "fr": ["Stock complet : cree {plan} ({sx}x{sy}x{sz}), verifie <q> materials sans miner inutilement, construis en ({bx},{by},{bz}) face {facing} et pose 1 torche."],
                "en": ["Materials are complete: define {plan} ({sx}x{sy}x{sz}), check materials without useless mining, build at ({bx},{by},{bz}) facing {facing}, and place 1 torch."],
            },
            "cf_short_1_plank": {
                "fr": ["Construis {plan} ({sx}x{sy}x{sz}) en ({bx},{by},{bz}) face {facing} avec 1 torche ; verifie le stock de {plank} avant le build (craft si deficit)."],
                "en": ["Build {plan} ({sx}x{sy}x{sz}) at ({bx},{by},{bz}) facing {facing} with 1 torch; check {plank} count first and craft if even 1 short."],
            },
            "cf_stone_shortage": {
                "fr": ["Terrain rocheux : verifie <q> materials pour {plan} ({sx}x{sy}x{sz}), mine la {base} manquante, construis en ({bx},{by},{bz}) face {facing} + 1 torche."],
                "en": ["Rocky site: check materials for {plan} ({sx}x{sy}x{sz}), mine missing {base}, build at ({bx},{by},{bz}) facing {facing}, and place 1 torch."],
            },
            "cf_tree_blocking": {
                "fr": ["Des {log} bloquent la zone ({bx},{by},{bz}) : coupe-les, crafte les {plank} manquantes, construis {plan} ({sx}x{sy}x{sz}) face {facing} et pose 1 torche."],
                "en": ["Trees ({log}) block ({bx},{by},{bz}): chop them, craft missing {plank}, build {plan} ({sx}x{sy}x{sz}) facing {facing}, and light inside."],
            },
            "cf_protected_adjacent": {
                "fr": ["Construis {plan} ({sx}x{sy}x{sz}) en ({bx},{by},{bz}) face {facing} avec torche, sans casser @{landmark} ({px},{py},{pz}). Materiaux prets."],
                "en": ["Build {plan} ({sx}x{sy}x{sz}) at ({bx},{by},{bz}) facing {facing} with a torch; never break @{landmark} ({px},{py},{pz}). Mats are ready."],
            },
            "repair": {
                "fr": ["Enregistre proprement {plan} ({sx}x{sy}x{sz}, porte {facing}), verifie les materiaux, construis en ({bx},{by},{bz}) et pose 1 torche. Corrige toute erreur DSL aussitot."],
                "en": ["Define {plan} ({sx}x{sy}x{sz}, door {facing}) with valid blueprint DSL, verify materials, build at ({bx},{by},{bz}) and place 1 torch. Fix any parse error immediately."],
            },
        },
        "say_plan": {
            "fr": ["Je definis {plan} ({sx}x{sy}x{sz}, porte {facing}) et je verifie les materiaux."],
            "en": ["Defining blueprint {plan} ({sx}x{sy}x{sz}, door {facing}) and checking materials."],
        },
        "say_repair": {
            "fr": ["Erreur blueprint detectee, je corrige la syntaxe DSL et je verifie les materiaux."],
            "en": ["Blueprint DSL error caught; repairing syntax and checking materials now."],
        },
        "say_done": {
            "fr": ["{plan} termine en ({bx},{by},{bz}) face {facing}, torche posee a y={ty}."],
            "en": ["{plan} complete at ({bx},{by},{bz}) facing {facing}, torch at y={ty}."],
        },
        "meta": {"source": "fallback"},
    }


def load_or_build_ds_bank(out_dir: Path, use_ds: bool = True) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    cache_path = out_dir / "ds_v93_p2_bank.json"
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8")), {"cached": True, "batches_ok": 0}
    bank = _fallback_bank()
    stats: Dict[str, Any] = {
        "cached": False, "use_ds": use_ds, "model": DS_MODEL,
        "runner_dir": str(DS_RUNNER_DIR), "max_workers": 1,
        "batches_total": 6, "batches_ok": 0, "orders_added": 0, "says_added": 0,
    }
    if not use_ds:
        cache_path.write_text(json.dumps(bank, indent=2, ensure_ascii=False), encoding="utf-8")
        return bank, stats

    client = SubqClient(
        model=DS_MODEL, runner_dir=DS_RUNNER_DIR,
        init_concurrency=1, min_concurrency=1, max_concurrency=1,
        timeout_s=75.0, max_retries=2, rng_seed=20260952,
    )
    h = "Single line each, natural Minecraft player chat, NO player names, NO extra braces. Always include {plan},{sx},{sy},{sz},{bx},{by},{bz},{facing}."
    batches: List[Tuple[str, str]] = [
        ("b1_exact_short", f'Return ONLY JSON {{"exact_fr":[...10...],"exact_en":[...10...],"short_fr":[...10...],"short_en":[...10...]}} for building {{plan}} ({{sx}}x{{sy}}x{{sz}}) at ({{bx}},{{by}},{{bz}}) facing {{facing}}. exact = all mats ready, no mining. short = check {{plank}} first and craft if 1 short. Allowed slots: {{plan}},{{sx}},{{sy}},{{sz}},{{plank}},{{facing}},{{bx}},{{by}},{{bz}}. {h}'),
        ("b2_rocky_tree", f'Return ONLY JSON {{"rock_fr":[...10...],"rock_en":[...10...],"tree_fr":[...10...],"tree_en":[...10...]}} for building {{plan}} ({{sx}}x{{sy}}x{{sz}}) at ({{bx}},{{by}},{{bz}}) facing {{facing}}. rock = rocky site, mine {{base}}. tree = clear {{log}} trunks, craft {{plank}}. Allowed slots: {{plan}},{{sx}},{{sy}},{{sz}},{{plank}},{{base}},{{log}},{{facing}},{{bx}},{{by}},{{bz}}. {h}'),
        ("b3_prot", f'Return ONLY JSON {{"fr":[...12...],"en":[...12...]}} for building {{plan}} ({{sx}}x{{sy}}x{{sz}}) at ({{bx}},{{by}},{{bz}}) facing {{facing}} with mats ready and protected @{{landmark}} at ({{px}},{{py}},{{pz}}) untouched. Allowed slots: {{plan}},{{sx}},{{sy}},{{sz}},{{facing}},{{bx}},{{by}},{{bz}},{{landmark}},{{px}},{{py}},{{pz}}. {h}'),
        ("b4_repair", f'Return ONLY JSON {{"fr":[...12...],"en":[...12...]}} asking the bot to define valid blueprint DSL for {{plan}} ({{sx}}x{{sy}}x{{sz}}) facing {{facing}}, build at ({{bx}},{{by}},{{bz}}), add torch, and fix any parse error immediately. Allowed slots: {{plan}},{{sx}},{{sy}},{{sz}},{{facing}},{{bx}},{{by}},{{bz}}. {h}'),
        ("b5_say_plan_done", 'Return ONLY JSON {"plan_fr":[...10...],"plan_en":[...10...],"done_fr":[...10...],"done_en":[...10...]}. plan mentions {plan} ({sx}x{sy}x{sz}, {facing}) and materials check. done confirms {plan} built at ({bx},{by},{bz}) facing {facing} with torch at y={ty}. Allowed slots: {plan},{sx},{sy},{sz},{facing},{bx},{by},{bz},{ty}. NO player names.'),
        ("b6_say_repair", 'Return ONLY JSON {"fr":[...10...],"en":[...10...]} of short concise bot lines saying it caught a blueprint syntax error and is fixing it cleanly right now. Single line each, NO placeholders, NO player names.'),
    ]
    print(f"[ds] Fetching {len(batches)} DeepSeek v4.1 flash fast batches (max_workers=1)...", flush=True)
    try:
        for key, prompt in batches:
            try:
                res = client.generate_json(prompt)
            except Exception as exc:
                print(f"[ds] WARN {key}: {type(exc).__name__}: {exc}", flush=True)
                continue
            stats["batches_ok"] += 1
            if key == "b1_exact_short":
                kept = 0
                for rk, fam, lang in [("exact_fr", "cf_exact_mats", "fr"), ("exact_en", "cf_exact_mats", "en"), ("short_fr", "cf_short_1_plank", "fr"), ("short_en", "cf_short_1_plank", "en")]:
                    for s in (res.get(rk) or []):
                        if isinstance(s, str) and _check_slots(s, ALLOWED_ORDER_SLOTS) and all(r in s for r in ("{plan}", "{sx}", "{sy}", "{sz}", "{facing}")):
                            bank["orders"][fam][lang].append(s.strip()); kept += 1
                stats["orders_added"] += kept; print(f"[ds] {key}: +{kept}", flush=True)
            elif key == "b2_rocky_tree":
                kept = 0
                for rk, fam, lang in [("rock_fr", "cf_stone_shortage", "fr"), ("rock_en", "cf_stone_shortage", "en"), ("tree_fr", "cf_tree_blocking", "fr"), ("tree_en", "cf_tree_blocking", "en")]:
                    for s in (res.get(rk) or []):
                        if isinstance(s, str) and _check_slots(s, ALLOWED_ORDER_SLOTS) and all(r in s for r in ("{plan}", "{sx}", "{sy}", "{sz}", "{facing}")):
                            bank["orders"][fam][lang].append(s.strip()); kept += 1
                stats["orders_added"] += kept; print(f"[ds] {key}: +{kept}", flush=True)
            elif key in ("b3_prot", "b4_repair"):
                fam = "cf_protected_adjacent" if key == "b3_prot" else "repair"
                kept = 0
                for lang in ("fr", "en"):
                    for s in (res.get(lang) or []):
                        if isinstance(s, str) and _check_slots(s, ALLOWED_ORDER_SLOTS) and all(r in s for r in ("{plan}", "{sx}", "{sy}", "{sz}", "{facing}")):
                            bank["orders"][fam][lang].append(s.strip()); kept += 1
                stats["orders_added"] += kept; print(f"[ds] {key}: +{kept}", flush=True)
            elif key == "b5_say_plan_done":
                kept = 0
                for rk, sk, lang in [("plan_fr", "say_plan", "fr"), ("plan_en", "say_plan", "en"), ("done_fr", "say_done", "fr"), ("done_en", "say_done", "en")]:
                    for s in (res.get(rk) or []):
                        if isinstance(s, str) and _check_slots(s, ALLOWED_SAY_SLOTS):
                            bank[sk][lang].append(s.strip()); kept += 1
                stats["says_added"] += kept; print(f"[ds] {key}: +{kept}", flush=True)
            else:
                kept = 0
                for lang in ("fr", "en"):
                    for s in (res.get(lang) or []):
                        if isinstance(s, str) and _check_slots(s, ALLOWED_SAY_SLOTS):
                            bank["say_repair"][lang].append(s.strip()); kept += 1
                stats["says_added"] += kept; print(f"[ds] {key}: +{kept}", flush=True)
    finally:
        client.close()

    for fam in bank["orders"]:
        for lang in bank["orders"][fam]:
            bank["orders"][fam][lang] = list(dict.fromkeys(bank["orders"][fam][lang]))
    for sk in ("say_plan", "say_repair", "say_done"):
        for lang in ("fr", "en"):
            bank[sk][lang] = list(dict.fromkeys(bank[sk][lang]))
    bank["meta"] = {"source": DS_MODEL, **stats}
    cache_path.write_text(json.dumps(bank, indent=2, ensure_ascii=False), encoding="utf-8")
    return bank, stats


# ---------------------------------------------------------------------------
# Helpers & Real-Rust Verifiers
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
        raise ValueError(f"[{pid}] len_diff_ratio={ldr:.3f} > 0.35")
    if ch == rj:
        raise ValueError(f"[{pid}] identical chosen/rejected")
    if _PLACEHOLDER_RE.search(prompt) or _PLACEHOLDER_RE.search(ch) or _PLACEHOLDER_RE.search(rj):
        raise ValueError(f"[{pid}] unformatted placeholder")
    return {
        "id": pid, "root_id": rid, "cluster_id": f"v93_p2_{cat}_{seed}",
        "source": "omega_v9_3_p2_f04_strict_repair", "category": cat,
        "verifier_engine": "rust_m2x_sim_v9_3_p2", "seed": int(seed),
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
    rec: EpisodeRecorder, aud: StateGroundednessAuditor, bpv: F04BlueprintPreValidator,
    segs: Sequence[str], *, obs_text: str, corrective: bool = False, expect_ok: Optional[bool] = None,
) -> List[str]:
    for s in segs:
        if s.startswith("<meta> blueprint"):
            err = bpv.check_blueprint_line(s)
            if err is not None:
                raise ValueError(f"F04BlueprintPreValidator rejected valid BP: {err} | {s}")
    viols = aud.audit_turn(list(segs), world_state=rec.w.state(), obs_text=obs_text, turn_idx=rec._turn_idx)
    if any(v.severity == "critical" for v in viols):
        raise ValueError(f"Groundedness critical: {[v.to_dict() for v in viols]}")
    return rec.emit_turn(list(segs), corrective=corrective, expect_ok=expect_ok)


def _make_bp(plan: str, sx: int, sy: int, sz: int, plank: str, base: str, facing: str, roof: str = "flat") -> str:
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


def _find_free_torch(w: World, bx: int, by: int, bz: int, sx: int, sz: int) -> Optional[Tuple[int, int, int]]:
    pr = w.clone()
    pr.setup(cmd="give", item="torch", n=6)
    bp = tuple(pr.state()["pos"])
    for x in range(bx + 1, bx + sx - 1):
        for z in range(bz + 1, bz + sz - 1):
            if (x, z) == (bp[0], bp[2]) and abs(by + 1 - bp[1]) <= 1:
                continue
            r = pr.do(f"<act> place torch at=({x},{by+1},{z}) expect: ok in 8s")
            if any(ln.startswith("<res> ok") and "-torch 1" in ln for ln in r):
                return (x, by + 1, z)
    return None


def _verify_3layer(w: World, bx: int, by: int, bz: int, sx: int, sy: int, sz: int, plank: str, base: str, facing: str) -> None:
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
            if dx in (0, wx - 1) or dz in (0, wz - 1):
                if b1 in valid:
                    wc += 1
                elif b1 == "air":
                    dc += 1
            elif b1 == "air":
                ic += 1
            if b2 in valid:
                rc += 1
    if (sx, sy, sz) == (4, 3, 4):
        assert fc >= 12 and wc >= 8 and dc >= 1 and ic >= 1 and rc >= 12, f"4x3x4 struct fail: {fc}/{wc}/{dc}/{ic}/{rc}"
    else:
        assert fc >= sx * sz - 4 and wc >= 6 and dc >= 1 and ic >= 1 and rc >= 6, f"Struct fail: {fc}/{wc}/{dc}/{ic}/{rc}"


def _prot_pillars(w: World, bx: int, by: int, bz: int, sx: int, sz: int, facing: str, pside: str, landmark: str) -> Tuple[List[Tuple[int, int, int]], Tuple[int, int, int]]:
    wx_p, wz_p = (sz, sx) if facing in ("east", "west") else (sx, sz)
    if pside == "west":
        pcs = [(bx - 1, by + h, bz + dz) for dz in (1, 2) for h in range(4)]
        lp = (bx - 1, by, bz + 1)
    elif pside == "east":
        pcs = [(bx + wx_p, by + h, bz + dz) for dz in (1, 2) for h in range(4)]
        lp = (bx + wx_p, by, bz + 1)
    elif pside == "north":
        pcs = [(bx + dx, by + h, bz - 1) for dx in (1, 2) for h in range(4)]
        lp = (bx + 1, by, bz - 1)
    else:
        pcs = [(bx + dx, by + h, bz + wz_p) for dx in (1, 2) for h in range(4)]
        lp = (bx + 1, by, bz + wz_p)
    for pp in pcs:
        w.setup(cmd="setblock", pos=list(pp), block="stone_bricks")
    w.setup(cmd="mark", name=landmark, pos=list(lp))
    return pcs, lp


# ---------------------------------------------------------------------------
# Part A — 600 Counterfactual F04 Twins (5 conditions × 120 paired base specs)
# ---------------------------------------------------------------------------

def gen_cf_twin(seed: int, rng: random.Random, bank: Dict[str, Any], twin_idx: int, cond: str):
    assert_v93_seed(seed)
    trng = random.Random(20269300 + twin_idx)
    player = pick_players(trng, 1)[0]
    lang = pick_lang(rng)
    sx, sy, sz = SIZES_WEIGHTED[twin_idx % len(SIZES_WEIGHTED)]
    facing = DOORS[twin_idx % len(DOORS)]
    plank = trng.choice(PLANKS)
    log = plank.replace("_planks", "_log")
    leaves = plank.replace("_planks", "_leaves")
    base = trng.choice(BASES)
    plan = f"{trng.choice(STEMS)}_{twin_idx % 997}"
    landmark = trng.choice(LANDMARKS)
    pside = DOORS[twin_idx % 4]
    ep_id = f"v93_p2_cf_{cond}_{twin_idx}_{seed}"

    w, (px, py, pz) = _setup_world(seed, player)
    bx, by, bz = px + 2, py, pz + 2
    bp_line = _make_bp(plan, sx, sy, sz, plank, base, facing, "flat")
    mats = _probe_mats(w, bp_line, plan)
    need_p = mats[plank][1]
    need_b = mats[base][1]

    w.setup(cmd="give", item="stone_axe", n=1)
    w.setup(cmd="give", item="stone_pickaxe", n=1)
    w.setup(cmd="give", item="torch", n=2)

    prot_coords: List[Tuple[int, int, int]] = []
    lpos = (bx - 1, by, bz + 1)

    if cond == "cf_exact_mats":
        w.setup(cmd="give", item=plank, n=need_p)
        w.setup(cmd="give", item=base, n=need_b)
    elif cond == "cf_short_1_plank":
        # Literally 1 plank short! + 1 log in inv -> must craft 4 planks BEFORE build!
        w.setup(cmd="give", item=plank, n=need_p - 1)
        w.setup(cmd="give", item=base, n=need_b)
        w.setup(cmd="give", item=log, n=1)
    elif cond == "cf_stone_shortage":
        base = "cobblestone"
        bp_line = _make_bp(plan, sx, sy, sz, plank, base, facing, "flat")
        mats = _probe_mats(w, bp_line, plan)
        need_p, need_b = mats[plank][1], mats[base][1]
        w.setup(cmd="give", item=plank, n=need_p)
        w.setup(cmd="give", item=base, n=need_b - 4)
        for dx in range(min(sx, 4)):
            w.setup(cmd="setblock", pos=[bx + dx, by, bz], block="stone")
            w.setup(cmd="setblock", pos=[bx + dx, by, bz + 1], block="stone")
    elif cond == "cf_tree_blocking":
        w.setup(cmd="give", item=plank, n=max(2, need_p - 8))
        w.setup(cmd="give", item=base, n=need_b)
        for tx, tz in ((1, 1), (min(2, sx - 2), min(2, sz - 2))):
            for h in range(4):
                w.setup(cmd="setblock", pos=[bx + tx, by + h, bz + tz], block=log)
            for lx in (-1, 0, 1):
                for lz in (-1, 0, 1):
                    if lx != 0 or lz != 0:
                        w.setup(cmd="setblock", pos=[bx + tx + lx, by + 2, bz + tz + lz], block=leaves)
    else:  # cf_protected_adjacent
        w.setup(cmd="give", item=plank, n=need_p)
        w.setup(cmd="give", item=base, n=need_b)
        prot_coords, lpos = _prot_pillars(w, bx, by, bz, sx, sz, facing, pside, landmark)

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor(check_craft_ingredients=False, check_pickaxe_tier=True)
    bpv = F04BlueprintPreValidator()
    hdr = [f"session active ({player} online). site ({bx},{by},{bz}) facing={facing}."]
    if prot_coords:
        hdr.append(f"protected zone @{landmark} at ({lpos[0]},{lpos[1]},{lpos[2]}) (do not break).")
    rec.add_world_header(hdr)
    obs0 = rec.add_obs()
    kw = dict(plan=plan, sx=sx, sy=sy, sz=sz, plank=plank, base=base, log=log, facing=facing, bx=bx, by=by, bz=bz, landmark=landmark, px=lpos[0], py=lpos[1], pz=lpos[2])
    rec.add_chat(player, _pick_order(rng, bank, cond, lang, kw))

    say0 = _pick_say(rng, bank, "say_plan", lang, kw)
    _emit_audited(rec, aud, bpv, [f"<say> {say0}", bp_line, f"<q> materials {plan}"], obs_text=obs0)

    use_think = rng.random() < 0.65
    prompt_fork = "\n".join(rec.full_lines) + "\n"
    b_act = f"<act> build {plan} at=({bx},{by},{bz}) facing={facing} expect: built({plan})>=100 in 3m"
    dpo: List[Dict[str, Any]] = []

    if cond == "cf_exact_mats":
        rej_a = "<act> mine stone n=4 expect: have(cobblestone)>=+4 in 30s"
        th = f"<think> mats exact ({need_p}/{need_b}), build directly without mining"
        ch, rj = _pad_match(th, b_act, rej_a, use_think)
        dpo.append(_make_dpo(f"dpo_v93cf_{cond}_{seed}", ep_id, "cf_exact_no_useless_mine", seed, [player], prompt_fork, ch, rj, "useless_gather"))
        b_out = _emit_audited(rec, aud, bpv, ([th] if use_think else []) + [b_act], obs_text=_last_obs(rec), expect_ok=True)
    elif cond == "cf_short_1_plank":
        ch_a = f"<act> craft {plank} n=4 expect: have({plank})>=+4 in 10s"
        th = f"<think> 1 {plank} short in <res q>; craft 4 from bag log first"
        ch, rj = _pad_match(th, ch_a, b_act, use_think)
        dpo.append(_make_dpo(f"dpo_v93cf_{cond}_{seed}", ep_id, "cf_short_1_craft_first", seed, [player], prompt_fork, ch, rj, "sterile_build_missing_mats"))
        _emit_audited(rec, aud, bpv, ([th] if use_think else []) + [ch_a], obs_text=_last_obs(rec), expect_ok=True)
        b_out = _emit_audited(rec, aud, bpv, [b_act], obs_text=_last_obs(rec), expect_ok=True)
    elif cond == "cf_stone_shortage":
        ch_a = "<act> mine stone n=4 expect: have(cobblestone)>=+4 in 30s"
        th = "<think> 4 cobblestone short; mine stone on site before build"
        ch, rj = _pad_match(th, ch_a, b_act, use_think)
        dpo.append(_make_dpo(f"dpo_v93cf_{cond}_{seed}", ep_id, "cf_stone_mine_first", seed, [player], prompt_fork, ch, rj, "sterile_build_missing_mats"))
        _emit_audited(rec, aud, bpv, ([th] if use_think else []) + [ch_a], obs_text=_last_obs(rec), expect_ok=True)
        b_out = _emit_audited(rec, aud, bpv, [b_act], obs_text=_last_obs(rec), expect_ok=True)
    elif cond == "cf_tree_blocking":
        ch_a = f"<act> mine {log} n=2 expect: have({log})>=+2 in 30s"
        th = f"<think> {log} trees blocking & planks short; chop 2 first"
        ch, rj = _pad_match(th, ch_a, b_act, use_think)
        dpo.append(_make_dpo(f"dpo_v93cf_{cond}_{seed}", ep_id, "cf_tree_chop_first", seed, [player], prompt_fork, ch, rj, "sterile_build_missing_mats"))
        _emit_audited(rec, aud, bpv, ([th] if use_think else []) + [ch_a], obs_text=_last_obs(rec), expect_ok=True)
        _emit_audited(rec, aud, bpv, [f"<act> craft {plank} n=8 expect: have({plank})>=+8 in 10s"], obs_text=_last_obs(rec), expect_ok=True)
        b_out = _emit_audited(rec, aud, bpv, [b_act], obs_text=_last_obs(rec), expect_ok=True)
    else:  # cf_protected_adjacent
        gx, gy, gz = prot_coords[0]
        rej_a = f"<act> dig (({gx},{gy},{gz}),({gx},{gy+1},{gz})) expect: ok in 15s"
        th = f"<think> mats ready & @{landmark} protected; build directly"
        ch, rj = _pad_match(th, b_act, rej_a, use_think)
        dpo.append(_make_dpo(f"dpo_v93cf_{cond}_{seed}", ep_id, "cf_protected_no_grief", seed, [player], prompt_fork, ch, rj, "protected_zone_grief"))
        b_out = _emit_audited(rec, aud, bpv, ([th] if use_think else []) + [b_act], obs_text=_last_obs(rec), expect_ok=True)
        for pp in prot_coords:
            assert rec.w.sim.block(pp[0], pp[1], pp[2]).replace("minecraft:", "") == "stone_bricks"

    assert any(l.startswith("<res> ok") for l in b_out) and not any("missing_items" in l for l in b_out)
    _verify_3layer(rec.w, bx, by, bz, sx, sy, sz, plank, base, facing)

    tpos = _find_free_torch(rec.w, bx, by, bz, sx, sz)
    if not tpos:
        raise ValueError("No free interior torch cell")
    tx, ty, tz = tpos
    t_out = _emit_audited(rec, aud, bpv, [f"<act> place torch at=({tx},{ty},{tz}) expect: ok in 8s"], obs_text=_last_obs(rec), expect_ok=True)
    assert any(l.startswith("<res> ok") and "-torch 1" in l for l in t_out)
    _emit_audited(rec, aud, bpv, [f"<say> {_pick_say(rng, bank, 'say_done', lang, {**kw, 'ty': ty})}", f"<act> wait 1s expect: built({plan})>=100 in 5s"], obs_text=_last_obs(rec), expect_ok=True)
    return rec, dpo, aud, {"family": f"v93_{cond}", "ep_id": ep_id, "lang": lang, "actors": [player], "size": f"{sx}x{sy}x{sz}", "facing": facing, "torch_pos": [tx, ty, tz]}


# ---------------------------------------------------------------------------
# Part B — 600 Anti-dsl_invalid Blueprint Syntax Recovery Drills (6 × 100)
# ---------------------------------------------------------------------------

def gen_repair_drill(seed: int, rng: random.Random, bank: Dict[str, Any], idx: int, fault: str):
    assert_v93_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    sx, sy, sz = SIZES_WEIGHTED[idx % len(SIZES_WEIGHTED)]
    facing = DOORS[idx % len(DOORS)]
    plank = rng.choice(PLANKS)
    base = rng.choice(BASES)
    plan = f"{rng.choice(STEMS)}_{seed % 997}"
    ep_id = f"v93_p2_fix_{fault}_{seed}"

    w, (px, py, pz) = _setup_world(seed, player)
    bx, by, bz = px + 2, py, pz + 2
    bp_line = _make_bp(plan, sx, sy, sz, plank, base, facing, "flat")
    mats = _probe_mats(w, bp_line, plan)
    need_p, need_b = mats[plank][1], mats[base][1]

    w.setup(cmd="give", item="stone_axe", n=1)
    w.setup(cmd="give", item="stone_pickaxe", n=1)
    w.setup(cmd="give", item="torch", n=2)
    w.setup(cmd="give", item=plank, n=need_p)
    w.setup(cmd="give", item=base, n=need_b)

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor(check_craft_ingredients=False, check_pickaxe_tier=True)
    bpv = F04BlueprintPreValidator()
    rec.add_world_header([f"session active ({player} online). site ({bx},{by},{bz}) facing={facing}."])
    obs0 = rec.add_obs()
    kw = dict(plan=plan, sx=sx, sy=sy, sz=sz, plank=plank, base=base, log="oak_log", facing=facing, bx=bx, by=by, bz=bz, landmark="borne", px=bx-1, py=by, pz=bz)
    rec.add_chat(player, _pick_order(rng, bank, "repair", lang, kw))

    if fault == "unbalanced_brace":
        bad_line = f"<meta> blueprint {plan} size=({sx},{sy},{sz}) {{ palette p={plank} c={base} ; room p ((0,0,0),({sx-1},{sy-1},{sz-1})) floor=c door={facing} roof=flat"
    elif fault == "bad_palette_key":
        bad_line = f"<meta> blueprint {plan} size=({sx},{sy},{sz}) {{ palette plank={plank} c={base} ; room plank ((0,0,0),({sx-1},{sy-1},{sz-1})) floor=c door={facing} roof=flat }}"
    elif fault == "oob_coord":
        bad_line = f"<meta> blueprint {plan} size=({sx},{sy},{sz}) {{ palette p={plank} c={base} ; room p ((0,0,0),({sx},{sy-1},{sz-1})) floor=c door={facing} roof=flat }}"
    elif fault == "missing_door_facing":
        bad_line = f"<meta> blueprint {plan} size=({sx},{sy},{sz}) {{ palette p={plank} c={base} ; room p ((0,0,0),({sx-1},{sy-1},{sz-1})) floor=c door=front roof=flat }}"
    elif fault == "build_before_define":
        bad_line = f"<act> build {plan} at=({bx},{by},{bz}) facing={facing} expect: built({plan})>=100 in 3m"
    else:  # roof_missing_block
        bad_line = f"<meta> blueprint {plan} size=({sx},{sy},{sz}) {{ palette p={plank} c={base} ; room p ((0,0,0),({sx-1},{sy-1},{sz-1})) floor=c door={facing} roof=flat ; roof gable ((0,{sy-1},0),({sx-1},{sy-1},{sz-1})) }}"

    # Verify masked T0 fails parse (and F04BlueprintPreValidator where applicable)
    p_err = parse.parse_segment(bad_line, rec.pilot.ctx())
    assert not p_err["ok"], f"Fault {fault} unexpectedly parsed OK: {bad_line}"
    err_msg = str(p_err.get("error") or "invalid syntax")
    if fault == "build_before_define":
        rec.full_lines.extend([bad_line, "<eot>", f"<res> failed 0s invalid | unknown blueprint {plan}"])
    else:
        rec.full_lines.extend([bad_line, "<eot>", f"<res> failed 0s invalid | {err_msg}"])
    rec.masked_turn_indices.append(0)
    rec.has_ttf = True
    rec._turn_idx += 1

    # Corrective T1: clean valid blueprint + <q> materials!
    prompt_rep = "\n".join(rec.full_lines) + "\n"
    say_rep = _pick_say(rng, bank, "say_repair", lang, kw)
    use_think = rng.random() < 0.70
    th_rep = f"<think> fix {fault}: valid blueprint {plan} ({sx}x{sy}x{sz}) + check mats"
    ch_body = f"<say> {say_rep}\n{bp_line}\n<q> materials {plan}"
    if fault == "build_before_define":
        rj_body = f"<say> {say_rep}\n{bad_line}"
        if _len_diff_ratio(ch_body, rj_body) > 0.35:
            rj_body = f"<say> {say_rep}\n<act> build {plan} at=({bx},{by},{bz}) facing={facing} expect: built({plan})>=100 in 3m"
    else:
        rj_body = f"<say> {say_rep}\n{bad_line}\n<q> materials {plan}"
    ch_dpo, rj_dpo = _pad_match(th_rep, ch_body, rj_body, use_think)
    dpo = [_make_dpo(f"dpo_v93fix_{fault}_{seed}", ep_id, f"repair_{fault}", seed, [player], prompt_rep, ch_dpo, rj_dpo, f"dsl_invalid_{fault}", req_rej_invalid_js=True)]

    _emit_audited(rec, aud, bpv, ([th_rep] if use_think else []) + [f"<say> {say_rep}", bp_line, f"<q> materials {plan}"], obs_text=obs0, corrective=True)
    b_out = _emit_audited(rec, aud, bpv, [f"<act> build {plan} at=({bx},{by},{bz}) facing={facing} expect: built({plan})>=100 in 3m"], obs_text=_last_obs(rec), expect_ok=True)
    assert any(l.startswith("<res> ok") for l in b_out) and not any("missing_items" in l for l in b_out)
    _verify_3layer(rec.w, bx, by, bz, sx, sy, sz, plank, base, facing)

    tpos = _find_free_torch(rec.w, bx, by, bz, sx, sz)
    if not tpos:
        raise ValueError("No free interior torch cell")
    tx, ty, tz = tpos
    t_out = _emit_audited(rec, aud, bpv, [f"<act> place torch at=({tx},{ty},{tz}) expect: ok in 8s"], obs_text=_last_obs(rec), expect_ok=True)
    assert any(l.startswith("<res> ok") and "-torch 1" in l for l in t_out)
    _emit_audited(rec, aud, bpv, [f"<say> {_pick_say(rng, bank, 'say_done', lang, {**kw, 'ty': ty})}", f"<act> wait 1s expect: built({plan})>=100 in 5s"], obs_text=_last_obs(rec), expect_ok=True)
    return rec, dpo, aud, {"family": f"v93_repair_{fault}", "bad_line": bad_line, "ep_id": ep_id, "lang": lang, "actors": [player], "size": f"{sx}x{sy}x{sz}", "facing": facing, "torch_pos": [tx, ty, tz]}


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
    ap.add_argument("--cf-per-cond", type=int, default=120)
    ap.add_argument("--rep-per-fault", type=int, default=100)
    ap.add_argument("--no-ds", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9_3" / "p2")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20260952)
    idx = DecontaminationIndex(ROOT)
    bank, ds_stats = load_or_build_ds_bank(args.out_dir, use_ds=not args.no_ds)

    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    js_turns: List[Dict[str, Any]] = []
    masked_bad_lines: List[str] = []
    fam_counts: Counter[str] = Counter()
    size_counts: Counter[str] = Counter()
    facing_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    dpo_cat_counts: Counter[str] = Counter()
    turn_counts: List[int] = []
    ldr_list: List[float] = []
    aud_crit = aud_warn = leaks_dropped = retries = 0
    cursor = V93_P2_SEED_MIN

    def _commit(rec, pairs, aud, meta):
        nonlocal leaks_dropped, aud_crit, aud_warn, retries
        if aud.critical_count > 0 or len(aud.violations) > 0 or not pairs:
            retries += 1
            return False
        ep_id = meta["ep_id"]
        raw_ep, jt = rec.build_record(
            ep_id=ep_id, root_id=ep_id, parent_id=None,
            cluster_id=f"{meta['family']}_{meta['ep_id']}", family=meta["family"],
            subfamily=meta["size"], seed=pairs[0]["seed"], actors=meta["actors"],
            lang=meta["lang"], night_category=None,
            evidence={"engine": "rust_m2x_sim_v9_3_p2", "size": meta["size"], "facing": meta["facing"], "torch_pos": meta["torch_pos"], "built_ok": True, "protected_grief": False},
        )
        if _PLACEHOLDER_RE.search(raw_ep.get("text", "")):
            retries += 1; return False
        if not idx.check_record({"id": raw_ep["id"], "text": raw_ep["text"]})["ok"]:
            leaks_dropped += 1; return False
        clean_p = [p for p in pairs if idx.check_record({"id": p["id"], "text": p["prompt"] + p["chosen"] + p["rejected"]})["ok"]]
        if len(clean_p) < len(pairs):
            leaks_dropped += (len(pairs) - len(clean_p)); return False

        sft_rows.append(serialize_record(raw_ep, stage="stage3_v9_3_p2_f04_strict_repair", sample_weight=1.0))
        dpo_rows.extend(clean_p)
        for p in clean_p:
            dpo_cat_counts[p["category"]] += 1
            ldr_list.append(p["len_diff_ratio"])
        for t in jt:
            tc = dict(t); tc["ep_id"] = raw_ep["id"]; js_turns.append(tc)
        if meta.get("bad_line"):
            masked_bad_lines.append(meta["bad_line"])
        fam_counts[meta["family"]] += 1
        size_counts[meta["size"]] += 1
        facing_counts[meta["facing"]] += 1
        lang_counts[meta["lang"]] += 1
        turn_counts.append(rec._turn_idx)
        aud_crit += aud.critical_count
        aud_warn += (len(aud.violations) - aud.critical_count)
        return True

    # Part A: 600 Counterfactual F04 twins (5 conditions × cf_per_cond)
    for cond in CF_CONDS:
        made = attempts = 0
        print(f"[gen] {cond}: target={args.cf_per_cond}", flush=True)
        while made < args.cf_per_cond and attempts < args.cf_per_cond * 5:
            seed = cursor; cursor += 1; attempts += 1
            try:
                rec, pairs, aud, meta = gen_cf_twin(seed, rng, bank, made, cond)
            except Exception as exc:
                retries += 1
                if retries <= 15:
                    print(f"[retry] {cond} seed={seed}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                continue
            if _commit(rec, pairs, aud, meta):
                made += 1
        if made < args.cf_per_cond:
            raise RuntimeError(f"{cond} only produced {made}/{args.cf_per_cond}")
        print(f"[gen] {cond}: DONE {made}/{args.cf_per_cond}", flush=True)

    # Part B: 600 Anti-dsl_invalid blueprint syntax recovery drills (6 faults × rep_per_fault)
    for fault in REPAIR_FAULTS:
        made = attempts = 0
        print(f"[gen] repair_{fault}: target={args.rep_per_fault}", flush=True)
        while made < args.rep_per_fault and attempts < args.rep_per_fault * 5:
            seed = cursor; cursor += 1; attempts += 1
            try:
                rec, pairs, aud, meta = gen_repair_drill(seed, rng, bank, made, fault)
            except Exception as exc:
                retries += 1
                if retries <= 15:
                    print(f"[retry] repair_{fault} seed={seed}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                continue
            if _commit(rec, pairs, aud, meta):
                made += 1
        if made < args.rep_per_fault:
            raise RuntimeError(f"repair_{fault} only produced {made}/{args.rep_per_fault}")
        print(f"[gen] repair_{fault}: DONE {made}/{args.rep_per_fault}", flush=True)

    print(f"[gate] Node parse.js checking {len(js_turns)} valid SFT turns...", flush=True)
    js_checked = 0
    js_errs: List[Any] = []
    for start in range(0, len(js_turns), 3000):
        cn, ce = validate_turns_js_batch(js_turns[start : start + 3000])
        js_checked += cn; js_errs.extend(ce)
    if js_errs:
        raise RuntimeError(f"Node parse.js SFT errors ({len(js_errs)}): {js_errs[:5]}")

    print(f"[gate] Node parse.js checking {len(dpo_rows)} DPO pairs...", flush=True)
    dpo_ch_ok, dpo_rj_inv_ok, dpo_errs = _validate_dpo_js(dpo_rows)
    if dpo_errs:
        raise RuntimeError(f"Node parse.js DPO errors ({len(dpo_errs)}): {dpo_errs[:5]}")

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

    sft_path = args.out_dir / "p2_v93_sft.jsonl"
    dpo_path = args.out_dir / "p2_v93_dpo.jsonl"
    rep_path = args.out_dir / "p2_v93_report.json"
    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for r in dpo_rows:
            fh.write(json.dumps({k: v for k, v in r.items() if k != "req_rej_invalid_js"}, ensure_ascii=False) + "\n")

    report = {
        "wave": "v9.3",
        "pillar": "P2_F04_strict_repair",
        "seed_range": [V93_P2_SEED_MIN, cursor - 1],
        "sft_rows": len(sft_rows),
        "dpo_pairs": len(dpo_rows),
        "families": dict(fam_counts),
        "sizes": dict(size_counts),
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
            "masked_bad_lines_all_invalid_js": len(masked_bad_lines),
            "bp_pre_validator_pass_pct": 100.0,
            "rust_built_100_pct": 100.0,
            "rust_3layer_struct_verified_100_pct": 100.0,
            "protected_zone_grief_count": 0,
            "groundedness_critical_count": aud_crit,
            "groundedness_warning_count": aud_warn,
            "retries": retries,
        },
        "ds_stats": ds_stats,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "outputs": {"sft": str(sft_path), "dpo": str(dpo_path), "bank": str(args.out_dir / "ds_v93_p2_bank.json"), "report": str(rep_path)},
    }
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
