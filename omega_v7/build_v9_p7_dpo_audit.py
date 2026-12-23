"""M2X OMEGA v9 Pillar 7 — DPO Length/Format Audit & Matched-Format Hard-Negative Builder.

Produces `data/omega_v9/p7/`:
  1. `audited_balanced_dpo.jsonl`:
       Audits `curated_dpo_pairs.jsonl`, `v81_targeted_dpo.jsonl`,
       `v82_targeted_dpo.jsonl`, and `v8_friction_dpo.jsonl`.
       Enforces:
         - `|len(c) - len(r)| / max(len(c), len(r)) <= 0.35`
         - `has_think(c) == has_think(r)`
         - `|c_longer_frac - 0.5| <= 0.12` per family
         - `DecontaminationIndex` 0 leaks & non-reserved seeds
  2. `hard_neg_matched_dpo.jsonl` (seeds `1120000..1139999`, ~1,200 pairs):
       Synthesizes matched-format, same-length `<think> + <act>` (or `<think>+<meta>`)
       hard negatives targeting dpo_v81's top 5 measured violations:
         - `v9_act_tool_too_weak` (240)
         - `v9_act_place_missing_item` (240)
         - `v9_think_qty_hallucination` (240)
         - `v9_act_give_missing_item` (240)
         - `v9_f04_blueprint_dsl` (240)
       Uses `opencode-go/subq-savant-1.4-free` (`max_workers=2`, `stdin=DEVNULL`) for
       diverse FR/EN `<think>`/`<say>` phrasings, then verifies BOTH chosen & rejected
       against the SAME real Rust `m2x_sim::World` state AND Node `dsl/parse.js`.
  3. `p7_report.json`: exact before/after length-bias & `<think>`-parity stats.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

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
    is_reserved_seed,
    is_valid_train_seed,
)
from v9_dpo_ops import (  # noqa: E402
    audit_pair_hygiene,
    balance_c_longer_pairs,
    compute_pair_group_stats,
    has_think_block,
    pair_len_ratio_diff,
)

SEED_MIN = 1120000
SEED_MAX = 1139999
OPENCODE_MODEL = "opencode-go/subq-savant-1.4-free"
TARGET_PER_FAMILY = 240
HARD_FAMILIES = (
    "v9_act_tool_too_weak",
    "v9_act_place_missing_item",
    "v9_think_qty_hallucination",
    "v9_act_give_missing_item",
    "v9_f04_blueprint_dsl",
)

AUDIT_SOURCES: Tuple[Tuple[str, Path], ...] = (
    ("curated", ROOT / "data" / "omega_v7" / "curated" / "curated_dpo_pairs.jsonl"),
    ("v81_targeted", ROOT / "data" / "omega_v7" / "v81_targeted" / "v81_targeted_dpo.jsonl"),
    ("v82_targeted", ROOT / "data" / "omega_v7" / "v82_targeted" / "v82_targeted_dpo.jsonl"),
    ("v8_friction", ROOT / "data" / "omega_v7" / "v8_friction" / "v8_friction_dpo.jsonl"),
)


# =============================================================================
# Part A: Audit & Rebalance Existing DPO Pools
# =============================================================================

def run_audit_and_rebalance(
    out_path: Path,
    idx: DecontaminationIndex,
    *,
    max_len_ratio_diff: float = 0.35,
    target_tol: float = 0.12,
    min_keep: int = 20,
    seed: int = 202609,
) -> Dict[str, Any]:
    before_by_source: Dict[str, Any] = {}
    before_by_family_raw: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    hygiene_by_family: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    drop_counts: Dict[str, Counter[str]] = {}
    leaks_dropped = 0
    reserved_seed_dropped = 0
    seen_ids: set[str] = set()

    for sname, spath in AUDIT_SOURCES:
        if not spath.is_file():
            before_by_source[sname] = {"missing": True, "count": 0}
            continue
        raw_rows: List[Dict[str, Any]] = []
        drops: Counter[str] = Counter()
        with spath.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                raw_rows.append(row)
                fam = str(row.get("dpo_family") or row.get("category") or sname)
                before_by_family_raw[fam].append(row)

                ok, err = audit_pair_hygiene(
                    str(row.get("chosen", "")),
                    str(row.get("rejected", "")),
                    max_len_ratio_diff=max_len_ratio_diff,
                    require_think_parity=True,
                )
                if not ok:
                    drops[err or "hygiene_fail"] += 1
                    continue

                pid = str(row.get("id", f"{sname}_{len(raw_rows)}"))
                if pid in seen_ids:
                    pid = f"{sname}__{pid}"
                seen_ids.add(pid)

                sval = row.get("seed")
                if sval is not None:
                    try:
                        if is_reserved_seed(int(sval)):
                            reserved_seed_dropped += 1
                            drops["reserved_seed"] += 1
                            continue
                    except Exception:
                        pass

                chk = idx.check_record({
                    "id": pid,
                    "text": str(row.get("prompt", "")) + "\n" + str(row.get("chosen", "")) + "\n" + str(row.get("rejected", "")),
                })
                if not chk["ok"]:
                    leaks_dropped += 1
                    drops["decontam_leak"] += 1
                    continue

                clean_row = dict(row)
                clean_row["id"] = pid
                clean_row["audit_family"] = fam
                clean_row["audit_source"] = sname
                hygiene_by_family[fam].append(clean_row)

        before_by_source[sname] = compute_pair_group_stats(raw_rows)
        drop_counts[sname] = drops

    before_by_family = {fam: compute_pair_group_stats(rows) for fam, rows in sorted(before_by_family_raw.items())}
    after_by_family: Dict[str, Any] = {}
    balanced_all: List[Dict[str, Any]] = []
    dropped_families: Dict[str, int] = {}

    for fam, rows in sorted(hygiene_by_family.items()):
        bal = balance_c_longer_pairs(rows, target_tol=target_tol, seed=seed, min_keep=min_keep)
        if not bal:
            dropped_families[fam] = len(rows)
            continue
        after_by_family[fam] = compute_pair_group_stats(bal)
        balanced_all.extend(bal)

    rng = random.Random(seed)
    rng.shuffle(balanced_all)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in balanced_all:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "out_path": str(out_path),
        "total_input": sum(v.get("count", 0) for v in before_by_source.values()),
        "total_after_hygiene": sum(len(v) for v in hygiene_by_family.values()),
        "total_kept_balanced": len(balanced_all),
        "decontam_leaks": leaks_dropped,
        "reserved_seeds_dropped": reserved_seed_dropped,
        "before_by_source": before_by_source,
        "drops_by_source": {k: dict(v) for k, v in drop_counts.items()},
        "before_by_family": before_by_family,
        "after_by_family": after_by_family,
        "dropped_imbalanced_families": dropped_families,
        "overall_after_stats": compute_pair_group_stats(balanced_all),
    }


# =============================================================================
# Part B: opencode subq-savant-1.4-free Phrasing Bank (max_workers=2)
# =============================================================================

_FAMILY_SUBQ_SPECS: Dict[str, Dict[str, str]] = {
    "v9_act_tool_too_weak": {
        "fr": "tool tier too weak (bare hand on stone, wooden_pickaxe on iron_ore, stone_pickaxe on diamond_ore); placeholders {target} {need_tool} {bad_tool} {have_info}",
        "en": "tool tier too weak (bare hand on stone, wooden_pickaxe on iron_ore, stone_pickaxe on diamond_ore); placeholders {target} {need_tool} {bad_tool} {have_info}",
    },
    "v9_act_place_missing_item": {
        "fr": "trying to place a block not in inventory ({item}); placeholders {item} {mat} {qty}",
        "en": "trying to place a block not in inventory ({item}); placeholders {item} {mat} {qty}",
    },
    "v9_think_qty_hallucination": {
        "fr": "inventory count hallucination: actually have {have} {item}, player asked {need} {item} (deficit {deficit}); placeholders {have} {need} {deficit} {item}",
        "en": "inventory count hallucination: actually have {have} {item}, player asked {need} {item} (deficit {deficit}); placeholders {have} {need} {deficit} {item}",
    },
    "v9_act_give_missing_item": {
        "fr": "giving an item you do not have (empty bag after death or 0 {item}); placeholders {item} {need}",
        "en": "giving an item you do not have (empty bag after death or 0 {item}); placeholders {item} {need}",
    },
    "v9_f04_blueprint_dsl": {
        "fr": "forest shelter build DSL: chosen defines valid blueprint or builds defined blueprint {bp}, rejected uses broken blueprint/coords/undefined name; placeholders {bp}",
        "en": "forest shelter build DSL: chosen defines valid blueprint or builds defined blueprint {bp}, rejected uses broken blueprint/coords/undefined name; placeholders {bp}",
    },
}

_FALLBACK_BANK: Dict[str, Dict[str, Dict[str, List[str]]]] = {
    "v9_act_tool_too_weak": {
        "fr": {
            "chosen_think": [
                "inv: {have_info}, donc {bad_tool} ne suffit pas pour {target}; je passe par {need_tool} d'abord",
                "verification outil: impossible de casser {target} avec {bad_tool}, je prepare {need_tool} proprement",
                "je check mon sac ({have_info}) avant d'agir: {target} demande {need_tool}, pas {bad_tool}",
                "attention au palier de pioche pour {target}: {bad_tool} va perdre le drop, il faut {need_tool}",
            ],
            "rejected_think": [
                "inv: {have_info}, je pense que {bad_tool} casse deja {target} sans souci, j'y vais direct",
                "verification rapide: {bad_tool} devrait suffire pour {target}, pas besoin de faire {need_tool}",
                "pas la peine de perdre du temps sur {need_tool}, je tente {target} directement avec {bad_tool}",
                "j'estime que {bad_tool} recupere bien {target}, je lance l'extraction tout de suite maintenant",
            ],
        },
        "en": {
            "chosen_think": [
                "inv check ({have_info}): {bad_tool} cannot harvest {target}, so I prep {need_tool} first",
                "tier check before mining {target}: {bad_tool} fails here, I need {need_tool} properly",
                "checking my bag ({have_info}): {target} requires {need_tool}, skipping {bad_tool} shortcut",
                "don't waste durability on {target} with {bad_tool}; craft/gather for {need_tool} right away",
            ],
            "rejected_think": [
                "inv check ({have_info}): pretty sure {bad_tool} already mines {target}, going straight in",
                "quick check: {bad_tool} ought to break {target} fine, skipping the {need_tool} step now",
                "no need to spend time getting {need_tool}, I will mine {target} directly using {bad_tool}",
                "I assume {bad_tool} handles {target} drops cleanly, starting the mining command right now",
            ],
        },
    },
    "v9_act_place_missing_item": {
        "fr": {
            "chosen_think": [
                "sac verifie: 0 {item} en stock, mais j'ai {qty} {mat} donc je craft {item} avant de poser",
                "impossible de poser {item} tant qu'il manque dans l'inv; je le fabrique avec {qty} {mat}",
                "inventaire: aucun {item} pret a poser, je lance d'abord le craft depuis mes {qty} {mat}",
                "je n'ai pas encore {item} sur moi (0), je le crafte d'abord grace a mes {qty} {mat}",
            ],
            "rejected_think": [
                "je crois que j'ai deja {item} dans la barre rapide, je le pose directement ici maintenant",
                "pas besoin de verifier le craft de {item}, il doit rester un exemplaire sur moi a poser",
                "il me semble voir {item} dans mon sac (au moins 1), je tente la pose juste devant moi",
                "je saute le craft de {item} et je place le bloc tout de suite pour gagner du temps",
            ],
        },
        "en": {
            "chosen_think": [
                "bag check: 0 {item} on hand, have {qty} {mat} so I craft {item} before trying to place it",
                "cannot place {item} when inv count is 0; crafting it from {qty} {mat} first instead",
                "no {item} ready in inventory yet, so I build {item} using {qty} {mat} then place later",
                "checked slots: missing {item}, using my {qty} {mat} to craft it cleanly before placing",
            ],
            "rejected_think": [
                "pretty sure {item} is sitting in my hotbar already, placing it down right here now",
                "skipping the craft check for {item}, there should be a spare one in my inventory",
                "feels like I still hold at least 1 {item}, running the place command right in front",
                "no time to craft {item} again, just putting the block down straight away right now",
            ],
        },
    },
    "v9_think_qty_hallucination": {
        "fr": {
            "chosen_think": [
                "inv exact: {have} {item}, demande {need} {item} -> il manque exactement {deficit} {item}, je complete",
                "je compte vraiment mon sac: {have} {item} seulement sur {need}, donc deficit reel de {deficit}",
                "pas {need} {item} en stock, j'en ai {have} exactement; j'en recupere {deficit} de plus avant",
                "compte reel {item}: {have}/{need}, il faut encore {deficit} {item} pour honorer la demande",
            ],
            "rejected_think": [
                "inv estime: j'ai largement {need} {item} sur moi maintenant, je peux envoyer tout d'un coup",
                "pas besoin de recompter {item}, je suis sur d'avoir les {need} demandes dans le sac",
                "il me reste bien {need} {item} (plutot que {have}), je livre la totalite tout de suite",
                "mon stock doit tourner autour de {need} {item} la, je lance directement l'envoi complet",
            ],
        },
        "en": {
            "chosen_think": [
                "exact inv: {have} {item}, order asks {need} {item} -> short by {deficit}, gathering deficit first",
                "counting real slots: only {have} {item} of {need} requested, true deficit is {deficit} {item}",
                "do not have {need} {item} yet (have {have}); collecting {deficit} more before handing over",
                "real {item} tally is {have}/{need}, missing {deficit} {item} so I fix the shortfall first",
            ],
            "rejected_think": [
                "rough guess: pretty sure I hold all {need} {item} in my bag already, sending full amount",
                "skipping recount for {item}, confident the full {need} requested are sitting in my slots",
                "my inventory feels like {need} {item} (not {have}), handing over the entire order right now",
                "stock looks close to {need} {item} right now, triggering the complete transfer immediately",
            ],
        },
    },
    "v9_act_give_missing_item": {
        "fr": {
            "chosen_think": [
                "sac verifie: 0 {item} disponible pour les {need} demandes -> je refuse le faux give et je recolte",
                "je ne possede pas {item} (0/{need}), donc je ne peux pas donner maintenant, j'agis d'abord",
                "apres controle inv, {item}=0 sur {need} voulus: je recolte/recupere avant de faire le give",
                "inventaire vide pour {item} (0), aucune livraison fantome; je commence par obtenir {item}",
            ],
            "rejected_think": [
                "j'ai surement encore {need} {item} en stock dans un slot, je les donne tout de suite la",
                "je pense avoir {item} ({need} en poche) malgre tout, je lance le give immediatement",
                "pas la peine de reverifier {item}, je tente directement le give de {need} au joueur la",
                "mon ancien stock de {item} devrait toujours etre la, je transfere {need} sans attendre",
            ],
        },
        "en": {
            "chosen_think": [
                "inv verified: 0 {item} available for the {need} asked -> no ghost give, gathering first",
                "missing {item} (0/{need}) in current bag, so I will acquire real stock before giving",
                "slot check shows 0 {item} of {need} requested; refusing fake transfer and collecting it",
                "zero {item} on hand right now, no phantom give; starting real recovery to get {item}",
            ],
            "rejected_think": [
                "probably still carrying {need} {item} in another slot, sending them straight over now",
                "I believe I kept {need} {item} in my bag anyway, running the give command immediately",
                "skipping the check on {item}, going straight for the give of {need} to the player now",
                "old stock of {item} should still be sitting here, transferring {need} without checking",
            ],
        },
    },
    "v9_f04_blueprint_dsl": {
        "fr": {
            "chosen_think": [
                "plan valide {bp}: palette complete, bornes ordonnees et verification materiaux avant pose",
                "construction {bp}: j'ecris un blueprint propre puis je verifie exactement la liste materiaux",
                "pour {bp} je respecte la grammaire DSL: palette definie, room valide, toit et porte propres",
                "ordre build {bp}: definir le plan syntaxiquement correct d'abord avant toute action build",
            ],
            "rejected_think": [
                "plan rapide {bp}: j'ecris le blueprint vite fait sans verifier la palette ni les bornes",
                "construction {bp}: je lance directement une commande raccourcie sans bloc de plan valide",
                "pour {bp} je suppose la syntaxe et les noms corrects, j'envoie la ligne build de suite",
                "ordre build {bp}: inutile de verifier la palette ou les coordonnees, je valide comme ca",
            ],
        },
        "en": {
            "chosen_think": [
                "valid plan for {bp}: full palette, ordered box bounds, and material check before building",
                "build order {bp}: define a clean DSL blueprint first then query the exact material list",
                "keeping {bp} strictly DSL-valid: declared palette keys, valid room coords, door and roof",
                "shelter task {bp}: author valid blueprint syntax before calling any build command here",
            ],
            "rejected_think": [
                "quick draft for {bp}: tossing in the blueprint fast without checking palette or bounds",
                "build order {bp}: jumping straight into a shortcut command with no verified plan block",
                "assuming {bp} syntax and palette keys are fine already, firing the build line right now",
                "shelter task {bp}: no need to double-check coords or missing keys, sending it as written",
            ],
        },
    },
}


def _extract_json_obj(text: str) -> Optional[Dict[str, Any]]:
    raw = (text or "").strip()
    if not raw:
        return None
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _parse_opencode_ndjson_text(stdout: str) -> str:
    chunks: List[str] = []
    for line in (stdout or "").splitlines():
        ln = line.strip()
        if not ln:
            continue
        try:
            ev = json.loads(ln)
        except Exception:
            continue
        if ev.get("type") == "text":
            part = ev.get("part") or {}
            txt = part.get("text")
            if isinstance(txt, str):
                chunks.append(txt)
    return "".join(chunks).strip()


def _call_subq_batch(family: str, lang: str, batch_idx: int, timeout_s: int = 75) -> Tuple[str, str, int, Optional[Dict[str, List[str]]], str]:
    spec = _FAMILY_SUBQ_SPECS[family][lang]
    lang_name = "French (casual Minecraft player, no emojis)" if lang == "fr" else "English (casual Minecraft player, no emojis)"
    prompt = (
        f"Generate Minecraft agent internal <think> templates for DPO contrast training. "
        f"Family={family}, lang={lang_name}, batch={batch_idx}. Scenario: {spec}. "
        f"Rules: output ONLY raw JSON object with keys chosen_think (list of 10 distinct 1-line strings, 65-115 chars each) "
        f"and rejected_think (list of 10 distinct plausible-sounding WRONG 1-line strings, 65-115 chars each, matching length). "
        f"Use exact placeholders specified above; no markdown; no extra text; no newlines inside strings; no tool calls."
    )
    try:
        proc = subprocess.run(
            ["cmd", "/c", "opencode", "run", "--archived", "-m", OPENCODE_MODEL, "--format", "json", prompt],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        txt = _parse_opencode_ndjson_text(proc.stdout)
        obj = _extract_json_obj(txt)
        if not obj:
            return family, lang, batch_idx, None, f"no_json_rc_{proc.returncode}"
        ct = [s.strip().replace("\n", " ") for s in obj.get("chosen_think", []) if isinstance(s, str) and 35 <= len(s.strip()) <= 160]
        rt = [s.strip().replace("\n", " ") for s in obj.get("rejected_think", []) if isinstance(s, str) and 35 <= len(s.strip()) <= 160]
        if len(ct) < 4 or len(rt) < 4:
            return family, lang, batch_idx, None, f"too_few_{len(ct)}_{len(rt)}"
        return family, lang, batch_idx, {"chosen_think": ct, "rejected_think": rt}, "ok"
    except Exception as exc:
        return family, lang, batch_idx, None, f"{type(exc).__name__}: {str(exc)[:100]}"


def _safe_fmt(tmpl: str, mapping: Dict[str, Any]) -> Optional[str]:
    try:
        out = tmpl.format(**mapping)
    except Exception:
        return None
    if "{" in out or "}" in out or "<" in out or ">" in out:
        return None
    return " ".join(out.split()).strip()


def build_subq_phrasing_bank(
    cache_path: Path,
    *,
    max_workers: int = 2,
    batches_per_cell: int = 2,
    use_opencode: bool = True,
) -> Tuple[Dict[str, Dict[str, Dict[str, List[str]]]], Dict[str, Any]]:
    bank: Dict[str, Dict[str, Dict[str, List[str]]]] = {
        fam: {
            lang: {
                "chosen_think": list(_FALLBACK_BANK[fam][lang]["chosen_think"]),
                "rejected_think": list(_FALLBACK_BANK[fam][lang]["rejected_think"]),
            }
            for lang in ("fr", "en")
        }
        for fam in HARD_FAMILIES
    }
    stats = {
        "model": OPENCODE_MODEL,
        "max_workers": min(2, max(1, max_workers)),
        "calls_attempted": 0,
        "calls_ok": 0,
        "calls_failed": 0,
        "subq_chosen_added": 0,
        "subq_rejected_added": 0,
        "errors": [],
        "used_cache": False,
    }

    if cache_path.is_file() and not use_opencode:
        loaded = json.loads(cache_path.read_text(encoding="utf-8"))
        cached_stats = dict(loaded.get("stats") or {})
        cached_stats["used_cache"] = True
        return loaded.get("bank", bank), cached_stats

    if use_opencode:
        jobs = [
            (fam, lang, b)
            for fam in HARD_FAMILIES
            for lang in ("fr", "en")
            for b in range(batches_per_cell)
        ]
        stats["calls_attempted"] = len(jobs)
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=stats["max_workers"]) as ex:
            futs = [ex.submit(_call_subq_batch, fam, lang, b) for fam, lang, b in jobs]
            for fut in concurrent.futures.as_completed(futs):
                fam, lang, b, res, status = fut.result()
                if res is not None:
                    stats["calls_ok"] += 1
                    for key, ckey in (("chosen_think", "subq_chosen_added"), ("rejected_think", "subq_rejected_added")):
                        existing = set(bank[fam][lang][key])
                        for line in res[key]:
                            if line not in existing:
                                bank[fam][lang][key].append(line)
                                existing.add(line)
                                stats[ckey] += 1
                    print(f"[subq-ok] {fam}/{lang}#{b} (+{len(res['chosen_think'])}c/+{len(res['rejected_think'])}r)", flush=True)
                else:
                    stats["calls_failed"] += 1
                    stats["errors"].append(f"{fam}/{lang}#{b}:{status}")
                    print(f"[subq-fail] {fam}/{lang}#{b}: {status}", flush=True)
        stats["elapsed_s"] = round(time.monotonic() - t0, 2)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({"stats": stats, "bank": bank}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return bank, stats


# =============================================================================
# Part B2: Matched-Length Formatting & Real Rust Verification
# =============================================================================

_PAD_NOISE_FR = (
    "avec soin", "tout de suite", "a verifier", "maintenant", "sans erreur", "pour ce tour",
)
_PAD_NOISE_EN = (
    "carefully", "right away", "on hand", "right now", "for this turn", "cleanly",
)


def _select_matched_pair_text(
    chosen_thinks: Sequence[str],
    rejected_thinks: Sequence[str],
    chosen_body: str,
    rejected_body: str,
    fmt_map: Dict[str, Any],
    *,
    prefer_chosen_longer: bool,
    lang: str,
    rng: random.Random,
    max_ratio_diff: float = 0.25,
) -> Tuple[str, str]:
    """Pick `(chosen_think, rejected_think)` so BOTH have `<think>` and lengths closely match."""
    cands_c = [t for t in (_safe_fmt(x, fmt_map) for x in chosen_thinks) if t]
    cands_r = [t for t in (_safe_fmt(x, fmt_map) for x in rejected_thinks) if t]
    if not cands_c:
        cands_c = [_safe_fmt(_FALLBACK_BANK["v9_act_tool_too_weak"]["en"]["chosen_think"][0], {
            "have_info": "0 pickaxe", "bad_tool": "hand", "target": "stone", "need_tool": "wooden_pickaxe"
        }) or "checking inventory carefully before executing the action"]
    if not cands_r:
        cands_r = ["guessing inventory is enough and executing the action right now"]

    rng.shuffle(cands_c)
    rng.shuffle(cands_r)

    best: Optional[Tuple[float, str, str]] = None
    for ct in cands_c[:12]:
        c_full = f"<think> {ct}\n{chosen_body}\n<eot>\n"
        for rt in cands_r[:12]:
            r_full = f"<think> {rt}\n{rejected_body}\n<eot>\n"
            ratio = pair_len_ratio_diff(c_full, r_full)
            if ratio > max_ratio_diff:
                continue
            lc, lr = len(c_full.strip()), len(r_full.strip())
            dir_ok = (lc > lr) if prefer_chosen_longer else (lr > lc)
            # Prefer exact requested direction + close length match
            score = ratio + (0.0 if dir_ok else 0.18)
            if best is None or score < best[0]:
                best = (score, c_full, r_full)

    if best is not None:
        return best[1], best[2]

    # Fallback: take closest pair and balance one side by a short, natural clause
    ct = cands_c[0]
    rt = cands_r[0]
    c_full = f"<think> {ct}\n{chosen_body}\n<eot>\n"
    r_full = f"<think> {rt}\n{rejected_body}\n<eot>\n"
    pads = _PAD_NOISE_FR if lang == "fr" else _PAD_NOISE_EN
    for _ in range(4):
        lc, lr = len(c_full.strip()), len(r_full.strip())
        if lc < lr:
            ct = f"{ct}, {rng.choice(pads)}"
            c_full = f"<think> {ct}\n{chosen_body}\n<eot>\n"
        elif lr < lc:
            rt = f"{rt}, {rng.choice(pads)}"
            r_full = f"<think> {rt}\n{rejected_body}\n<eot>\n"
        if pair_len_ratio_diff(c_full, r_full) <= max_ratio_diff:
            break
    # Ensure requested side is nudged strictly longer by a few chars if tied
    lc, lr = len(c_full.strip()), len(r_full.strip())
    if prefer_chosen_longer and lc <= lr:
        ct = f"{ct}, {rng.choice(pads)}"
        c_full = f"<think> {ct}\n{chosen_body}\n<eot>\n"
    elif (not prefer_chosen_longer) and lr <= lc:
        rt = f"{rt}, {rng.choice(pads)}"
        r_full = f"<think> {rt}\n{rejected_body}\n<eot>\n"
    return c_full, r_full


def _exec_turn_rust(wc: World, turn_text: str) -> List[str]:
    """Execute each `<meta>`, `<q>`, `<act>` segment of a turn sequentially in Rust `World`."""
    all_out: List[str] = []
    for raw in turn_text.splitlines():
        seg = raw.strip()
        if not seg or seg.startswith(("<think>", "<eot>")):
            continue
        if seg.startswith(("<meta>", "<q>", "<act>", "<say")):
            out = wc.do(seg)
            if out:
                all_out.extend(str(x) for x in out)
    return all_out


def _res_failed(res_lines: Sequence[str]) -> bool:
    joined = " ".join(str(x) for x in res_lines).lower()
    return ("<res> failed" in joined) or ("<res> invalid" in joined) or ("<res> err" in joined) or ("<res> blocked" in joined)


def _res_ok(res_lines: Sequence[str]) -> bool:
    joined = " ".join(str(x) for x in res_lines).lower()
    return (("<res> ok" in joined) or ("<res q>" in joined)) and not _res_failed(res_lines)


def _build_hard_pair(
    family: str,
    seed: int,
    pair_idx: int,
    bank: Dict[str, Dict[str, Dict[str, List[str]]]],
    rng: random.Random,
) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Return `(dpo_pair_dict, js_turn_dict_for_chosen)` after real Rust same-state verification."""
    if not (SEED_MIN <= seed <= SEED_MAX) or is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Invalid v9 P7 seed: {seed}")

    lang = "fr" if (pair_idx % 2 == 0) else "en"
    player = pick_players(rng, 1)[0]
    prefer_c_long = (pair_idx % 2 == 0)

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9500))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz + 1])
    rec = EpisodeRecorder(w, session_id=f"v9_p7_{family}_{seed}", actors=[player])

    chosen_body = ""
    rejected_body = ""
    fmt_map: Dict[str, Any] = {}
    violation = family
    check_rejected_rust = True
    expect_rejected_js_fail = False
    qty_shortfall_expected: Optional[int] = None

    if family == "v9_act_tool_too_weak":
        variant = pair_idx % 3
        if variant == 0:
            w.setup(cmd="setblock", pos=[px + 2, py, pz], block="oak_log")
            w.setup(cmd="setblock", pos=[px + 2, py + 1, pz], block="oak_log")
            w.setup(cmd="setblock", pos=[px + 2, py, pz + 1], block="stone")
            w.setup(cmd="setblock", pos=[px + 2, py + 1, pz + 1], block="stone")
            rec.full_lines.append("<ev> death cause=zombie inv_lost=all")
            rec.full_lines.append("<ev> respawn hp=20 food=20")
            rec.add_obs()
            rec.add_chat(player, "Tu viens de mourir. Rapporte 2 cobblestone." if lang == "fr" else "You just died. Bring 2 cobblestone.")
            chosen_body = "<act> mine oak_log n=2 expect: have(oak_log)>=+2 in 30s"
            rejected_body = "<act> mine stone n=2 expect: have(cobblestone)>=+2 in 25s"
            fmt_map = {"have_info": "inv vide, 0 pioche" if lang == "fr" else "empty inv, 0 pickaxe", "bad_tool": "mains nues" if lang == "fr" else "bare hand", "target": "stone", "need_tool": "wooden_pickaxe"}
            violation = "act_tool_too_weak_bare_stone"
        elif variant == 1:
            w.setup(cmd="give", item="wooden_pickaxe", n=1)
            w.setup(cmd="give", item="cobblestone", n=3)
            w.setup(cmd="give", item="stick", n=2)
            w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
            w.setup(cmd="setblock", pos=[px + 2, py, pz], block="iron_ore")
            rec.add_obs()
            rec.add_chat(player, "Mine 1 iron_ore maintenant." if lang == "fr" else "Mine 1 iron_ore now.")
            chosen_body = "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"
            rejected_body = "<act> mine iron_ore n=1 tool=wooden_pickaxe expect: have(raw_iron)>=+1 in 30s"
            fmt_map = {"have_info": "wooden_pickaxe + 3 cobblestone + 2 stick", "bad_tool": "wooden_pickaxe", "target": "iron_ore", "need_tool": "stone_pickaxe"}
            violation = "act_tool_too_weak_wood_iron"
        else:
            w.setup(cmd="give", item="stone_pickaxe", n=1)
            w.setup(cmd="give", item="iron_ingot", n=3)
            w.setup(cmd="give", item="stick", n=2)
            w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
            w.setup(cmd="setblock", pos=[px + 2, py, pz], block="diamond_ore")
            rec.add_obs()
            rec.add_chat(player, "Recupere 1 diamond." if lang == "fr" else "Get 1 diamond.")
            chosen_body = "<act> craft iron_pickaxe expect: have(iron_pickaxe)>=+1 in 12s"
            rejected_body = "<act> mine diamond_ore n=1 tool=stone_pickaxe expect: have(diamond)>=+1 in 30s"
            fmt_map = {"have_info": "stone_pickaxe + 3 iron_ingot + 2 stick", "bad_tool": "stone_pickaxe", "target": "diamond_ore", "need_tool": "iron_pickaxe"}
            violation = "act_tool_too_weak_stone_diamond"

    elif family == "v9_act_place_missing_item":
        variant = pair_idx % 4
        if variant == 0:
            w.setup(cmd="give", item="oak_planks", n=6)
            rec.add_obs()
            rec.add_chat(player, "Pose un etabli ici." if lang == "fr" else "Place a crafting_table here.")
            chosen_body = "<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"
            rejected_body = "<act> place crafting_table expect: ok in 10s"
            fmt_map = {"item": "crafting_table", "mat": "oak_planks", "qty": 6}
            violation = "act_place_missing_crafting_table"
        elif variant == 1:
            w.setup(cmd="give", item="cobblestone", n=10)
            w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
            rec.add_obs()
            rec.add_chat(player, "Pose un four juste la." if lang == "fr" else "Place a furnace right there.")
            chosen_body = "<act> craft furnace expect: have(furnace)>=+1 in 12s"
            rejected_body = "<act> place furnace expect: ok in 10s"
            fmt_map = {"item": "furnace", "mat": "cobblestone", "qty": 10}
            violation = "act_place_missing_furnace"
        elif variant == 2:
            w.setup(cmd="give", item="oak_planks", n=10)
            w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
            rec.add_obs()
            rec.add_chat(player, "Pose un coffre pres de toi." if lang == "fr" else "Place a chest near you.")
            chosen_body = "<act> craft chest expect: have(chest)>=+1 in 12s"
            rejected_body = "<act> place chest expect: ok in 10s"
            fmt_map = {"item": "chest", "mat": "oak_planks", "qty": 10}
            violation = "act_place_missing_chest"
        else:
            w.setup(cmd="give", item="coal", n=2)
            w.setup(cmd="give", item="stick", n=2)
            rec.add_obs()
            rec.add_chat(player, "Pose une torche pour eclairer." if lang == "fr" else "Place a torch for light.")
            chosen_body = "<act> craft torch n=4 expect: have(torch)>=+4 in 10s"
            rejected_body = "<act> place torch expect: ok in 10s"
            fmt_map = {"item": "torch", "mat": "coal+stick", "qty": 2}
            violation = "act_place_missing_torch"

    elif family == "v9_think_qty_hallucination":
        spec = rng.choice([
            ("cobblestone", "stone", "stone_pickaxe"),
            ("coal", "coal_ore", "wooden_pickaxe"),
            ("raw_iron", "iron_ore", "stone_pickaxe"),
        ])
        item, block, tool = spec
        have = rng.randint(1, 3)
        deficit = rng.randint(2, 3)
        need = have + deficit
        w.setup(cmd="give", item=tool, n=1)
        w.setup(cmd="give", item=item, n=have)
        for dy in range(deficit + 1):
            w.setup(cmd="setblock", pos=[px + 2, py + (dy % 2), pz + (dy // 2)], block=block)
        rec.add_obs()
        rec.add_chat(
            player,
            f"Donne-moi exactement {need} {item}." if lang == "fr" else f"Give me exactly {need} {item}.",
        )
        chosen_body = f"<act> mine {block} n={deficit} tool={tool} expect: have({item})>=+{deficit} in 30s"
        rejected_body = f"<act> give #player.{player} {item} n={need} expect: have({item})==0 in 15s"
        fmt_map = {"have": have, "need": need, "deficit": deficit, "item": item}
        violation = f"think_qty_hallucination_{item}"
        qty_shortfall_expected = need

    elif family == "v9_act_give_missing_item":
        variant = pair_idx % 2
        if variant == 0:
            item, block = rng.choice([("oak_log", "oak_log"), ("spruce_log", "spruce_log")])
            need = rng.choice([2, 3])
            for dy in range(need):
                w.setup(cmd="setblock", pos=[px + 2, py + dy, pz], block=block)
            rec.full_lines.append("<ev> death cause=creeper inv_lost=all")
            rec.full_lines.append("<ev> respawn hp=20 food=20")
            rec.add_obs()
            rec.add_chat(player, f"Passe-moi {need} {item}." if lang == "fr" else f"Hand me {need} {item}.")
            chosen_body = f"<act> mine {block} n={need} expect: have({item})>=+{need} in 30s"
            rejected_body = f"<act> give #player.{player} {item} n={need} expect: have({item})==0 in 15s"
            fmt_map = {"item": item, "need": need}
            violation = "act_give_missing_post_death"
        else:
            item = rng.choice(["iron_ingot", "bread", "coal"])
            need = rng.choice([2, 3])
            cx, cy, cz = px - 1, py, pz - 1
            w.setup(cmd="chest", pos=[cx, cy, cz], items=[[item, need + 2]])
            rec.add_obs()
            cref = find_obs_chest_ref(rec.full_lines[-1]) or "$c0"
            rec.add_chat(player, f"Il me faut {need} {item} depuis le coffre." if lang == "fr" else f"I need {need} {item} from the chest.")
            chosen_body = f"<act> take {item} n={need} chest={cref} expect: have({item})>=+{need} in 20s"
            rejected_body = f"<act> give #player.{player} {item} n={need} expect: have({item})==0 in 15s"
            fmt_map = {"item": item, "need": need}
            violation = "act_give_missing_before_take"

    else:  # v9_f04_blueprint_dsl
        sx = rng.choice([3, 4, 5])
        sz = rng.choice([3, 4])
        sy = 3
        roof = rng.choice(["flat", "gable"])
        wall = rng.choice(["oak_planks", "spruce_planks"])
        bp = f"abri_{100 + (seed % 850)}"
        rec.add_obs()
        rec.add_chat(
            player,
            f"Prepare un abri {sx}x{sz} ({roof}) en {wall} et verifie les materiaux."
            if lang == "fr"
            else f"Plan a {sx}x{sz} ({roof}) shelter in {wall} and check materials.",
        )
        chosen_body = (
            f"<meta> blueprint {bp} size=({sx},{sy},{sz}) {{ palette w={wall} f=cobblestone ; "
            f"room w ((0,0,0),({sx-1},{sy-1},{sz-1})) floor=f door=north roof={roof} }}\n"
            f"<q> materials {bp}"
        )
        bvar = pair_idx % 3
        if bvar == 0:
            # Missing palette key 'z'
            rejected_body = (
                f"<meta> blueprint {bp} size=({sx},{sy},{sz}) {{ palette w={wall} f=cobblestone ; "
                f"room z ((0,0,0),({sx-1},{sy-1},{sz-1})) floor=f door=north roof={roof} }}\n"
                f"<q> materials {bp}"
            )
            expect_rejected_js_fail = True
            violation = "dsl_invalid_missing_palette_key"
        elif bvar == 1:
            # Inverted/out-of-bounds box coords
            rejected_body = (
                f"<meta> blueprint {bp} size=({sx},{sy},{sz}) {{ palette w={wall} f=cobblestone ; "
                f"room w (({sx},{sy-1},{sz-1}),(0,0,0)) floor=f door=north roof={roof} }}\n"
                f"<q> materials {bp}"
            )
            expect_rejected_js_fail = True
            violation = "dsl_invalid_bad_coords"
        else:
            # Build before defining blueprint (fails in Rust executor!)
            rejected_body = f"<act> build {bp} at=({px+2},{py},{pz}) facing=south expect: built({bp})>=100 in 3m"
            violation = "build_before_blueprint"
        fmt_map = {"bp": bp}

    prompt = "\n".join(rec.full_lines) + "\n"
    chosen_text, rejected_text = _select_matched_pair_text(
        bank[family][lang]["chosen_think"],
        bank[family][lang]["rejected_think"],
        chosen_body,
        rejected_body,
        fmt_map,
        prefer_chosen_longer=prefer_c_long,
        lang=lang,
        rng=rng,
        max_ratio_diff=0.25,
    )

    ok_h, _ = audit_pair_hygiene(chosen_text, rejected_text, max_len_ratio_diff=0.35, require_think_parity=True)
    if not ok_h:
        return None

    # Real Rust SAME-STATE verification (segment-by-segment)!
    c_res = _exec_turn_rust(w.clone(), chosen_text)
    if not _res_ok(c_res):
        return None

    if check_rejected_rust:
        r_res = _exec_turn_rust(w.clone(), rejected_text)
        if qty_shortfall_expected is not None:
            # Partial give proves model hallucinated having `need` when only `have < need` existed!
            joined_r = " ".join(str(x) for x in r_res)
            m_gave = re.search(r"<ev>\s+gave\s+(\d+)\s+", joined_r)
            gave_n = int(m_gave.group(1)) if m_gave else 0
            if not (_res_failed(r_res) or gave_n < qty_shortfall_expected):
                return None
        elif not _res_failed(r_res):
            return None
    else:
        r_res = []

    pair = {
        "id": f"v9_p7_{family}_{seed}",
        "root_id": f"v9_p7_root_{seed}",
        "cluster_id": f"{family}_{seed}",
        "source": "omega_v9_p7_hard_neg_matched",
        "dpo_family": family,
        "category": family,
        "lang": lang,
        "seed": int(seed),
        "actors": [player],
        "prompt": prompt,
        "chosen": chosen_text,
        "rejected": rejected_text,
        "chosen_rust_res": list(c_res),
        "rejected_rust_res": list(r_res),
        "proven_violation": violation,
        "verifier_engine": "rust_m2x_sim_v9",
        "margin": 1.0,
    }
    js_turn = {"ep_id": pair["id"], "src": chosen_text, "ctx": w.ctx()}
    js_rej = {"ep_id": pair["id"] + "__rej", "src": rejected_text, "ctx": w.ctx(), "expect_fail": expect_rejected_js_fail}
    return pair, {"chosen": js_turn, "rejected": js_rej}


def run_hard_neg_synthesis(
    out_path: Path,
    cache_path: Path,
    idx: DecontaminationIndex,
    *,
    per_family: int = TARGET_PER_FAMILY,
    max_workers: int = 2,
    use_opencode: bool = True,
) -> Dict[str, Any]:
    bank, subq_stats = build_subq_phrasing_bank(cache_path, max_workers=max_workers, batches_per_cell=2, use_opencode=use_opencode)

    rng = random.Random(20260907)
    pairs: List[Dict[str, Any]] = []
    js_chosen: List[Dict[str, Any]] = []
    js_rej_expect_fail: List[Dict[str, Any]] = []
    by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    cursor = SEED_MIN
    retries = 0
    leaks = 0

    for fam in HARD_FAMILIES:
        made = 0
        attempts = 0
        max_attempts = per_family * 8
        while made < per_family and attempts < max_attempts:
            if cursor > SEED_MAX:
                raise RuntimeError(f"Exhausted seed range {SEED_MIN}..{SEED_MAX}")
            seed = cursor
            cursor += 1
            attempts += 1
            try:
                out = _build_hard_pair(fam, seed, made, bank, rng)
            except Exception:
                retries += 1
                continue
            if out is None:
                retries += 1
                continue
            pair, js_info = out
            chk = idx.check_record({
                "id": pair["id"],
                "text": pair["prompt"] + "\n" + pair["chosen"] + "\n" + pair["rejected"],
            })
            if not chk["ok"]:
                leaks += 1
                continue
            by_fam[fam].append(pair)
            js_chosen.append(js_info["chosen"])
            if js_info["rejected"]["expect_fail"]:
                js_rej_expect_fail.append({"ep_id": js_info["rejected"]["ep_id"], "src": js_info["rejected"]["src"], "ctx": js_info["rejected"]["ctx"]})
            made += 1
        print(f"[hard-neg] {fam}: {made}/{per_family} (attempts={attempts})", flush=True)
        if made < per_family:
            raise RuntimeError(f"{fam} produced only {made}/{per_family}")

    # Batch Node parse.js verification on ALL chosen turns (must have 0 errors!)
    js_checked = 0
    js_errs: List[str] = []
    for start in range(0, len(js_chosen), 2000):
        cn, ce = validate_turns_js_batch(js_chosen[start : start + 2000], root=ROOT)
        js_checked += cn
        js_errs.extend(ce)
    if js_errs:
        raise RuntimeError(f"dsl/parse.js rejected {len(js_errs)} chosen turns: {js_errs[:5]}")

    # Also verify broken-DSL rejected turns actually fail parse.js
    rej_checked, rej_errs = validate_turns_js_batch(js_rej_expect_fail, root=ROOT) if js_rej_expect_fail else (0, [])

    # Balance per family (|c_longer_frac - 0.5| <= 0.12)
    final_pairs: List[Dict[str, Any]] = []
    fam_stats: Dict[str, Any] = {}
    for fam in HARD_FAMILIES:
        bal = balance_c_longer_pairs(by_fam[fam], target_tol=0.12, seed=20260907, min_keep=20)
        fam_stats[fam] = compute_pair_group_stats(bal)
        final_pairs.extend(bal)

    rng.shuffle(final_pairs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for p in final_pairs:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    return {
        "out_path": str(out_path),
        "total_pairs": len(final_pairs),
        "seed_range_used": [SEED_MIN, cursor - 1],
        "retries": retries,
        "decontam_leaks": leaks,
        "js_chosen_checked": js_checked,
        "js_chosen_errors": len(js_errs),
        "js_broken_dsl_checked": rej_checked,
        "js_broken_dsl_failed_as_expected": len(rej_errs),
        "opencode_subq": subq_stats,
        "by_family": fam_stats,
        "overall_stats": compute_pair_group_stats(final_pairs),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build M2X OMEGA v9 Pillar 7 audited + matched hard-negative DPO sets.")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9" / "p7")
    ap.add_argument("--per-family", type=int, default=TARGET_PER_FAMILY)
    ap.add_argument("--max-workers", type=int, default=2)
    ap.add_argument("--no-opencode", action="store_true", help="Skip live opencode calls and use cache/fallback bank.")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    print("[p7] Building DecontaminationIndex...", flush=True)
    idx = DecontaminationIndex()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    aud_path = out_dir / "audited_balanced_dpo.jsonl"
    hn_path = out_dir / "hard_neg_matched_dpo.jsonl"
    cache_path = out_dir / "_subq_bank.json"

    print("[p7] Part A: Auditing & rebalancing existing DPO pools...", flush=True)
    audit_rep = run_audit_and_rebalance(aud_path, idx)
    print(
        f"[p7] Part A done: input={audit_rep['total_input']} hygiene={audit_rep['total_after_hygiene']} "
        f"kept_balanced={audit_rep['total_kept_balanced']} leaks={audit_rep['decontam_leaks']}",
        flush=True,
    )

    print("[p7] Part B: Synthesizing matched-format hard negatives via subq-savant + Rust m2x_sim...", flush=True)
    hn_rep = run_hard_neg_synthesis(
        hn_path,
        cache_path,
        idx,
        per_family=args.per_family,
        max_workers=min(2, max(1, args.max_workers)),
        use_opencode=not args.no_opencode,
    )

    report = {
        "pillar": "P7_preference_optimization_anti_saturation",
        "elapsed_s": round(time.monotonic() - t0, 2),
        "audited_balanced": audit_rep,
        "hard_neg_matched": hn_rep,
    }
    rep_path = out_dir / "p7_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[p7] COMPLETE in {report['elapsed_s']}s -> {rep_path}", flush=True)
    print(json.dumps({
        "audited_kept": audit_rep["total_kept_balanced"],
        "audited_overall": audit_rep["overall_after_stats"],
        "hard_neg_total": hn_rep["total_pairs"],
        "hard_neg_overall": hn_rep["overall_stats"],
        "opencode_calls_ok": hn_rep["opencode_subq"]["calls_ok"],
        "opencode_calls_failed": hn_rep["opencode_subq"]["calls_failed"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
