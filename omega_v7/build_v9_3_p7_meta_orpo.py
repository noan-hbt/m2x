"""M2X OMEGA v9.3 — Pillar 7 Meta-ORPO Zero-Shortcut Auditor, Purger & Counterfactual Twins.

Produces `data/omega_v9_3/p7/`:
  1. `meta_orpo_v93_pool.jsonl`:
       - Re-balanced & deduplicated W1..W4 + v9.2 DPO/ORPO leaf pools where EVERY
         surviving per-source AND global `c_longer_frac` sits strictly inside `[0.45, 0.55]`,
         `think_parity == 1.0`, `len_ratio_diff <= 0.35`, `exact_dup == 0`, `0` leaks.
       - PLUS `1,000` new real-Rust **counterfactual twin ORPO pairs** (`500` twins x 2
         swapped world states, seeds `1620000..1639999`) where completion `X` is chosen in
         State 1 and rejected in State 2 while completion `Y` flips roles — mathematically
         zeroing out EVERY surface shortcut on the twins!
  2. `meta_orpo_v93_report.json`:
       Exact BEFORE vs AFTER `cv_logreg_acc`, per-source `c_longer_frac`, `exact_dup=0`,
       twins shortcut audit, DeepSeek batch stats, Rust/JS/groundedness/decontam counts.

RAM Safety:
  - Uses `omega_v7/subq_factory.py::SubqClient`
  - `runner_dir = "data/omega_v9_3/.opencode_runner_ds_p7"`
  - `model = "opencode-go/deepseek-v4.1-flash-fast"`
  - `max_workers = 1`, `stdin = subprocess.DEVNULL`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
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
from bench_omega_v3.groundedness import StateGroundednessAuditor  # noqa: E402
from datagen_counterfactual_rust import (  # noqa: E402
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
from audit_v9_w3_dpo_shortcuts import audit_dpo_shortcuts  # noqa: E402
from subq_factory import SubqClient  # noqa: E402

DS_MODEL = "opencode-go/deepseek-v4.1-flash-fast"
DS_RUNNER_DIR = ROOT / "data" / "omega_v9_3" / ".opencode_runner_ds_p7"
SEED_MIN = 1620000
SEED_MAX = 1639999
TWINS_PER_FAMILY = 100  # 5 families * 100 twins * 2 states = 1,000 counterfactual twin pairs

LEAF_POOL_GLOBS: Tuple[str, ...] = (
    "data/omega_v9/p1/p1_dpo.jsonl",
    "data/omega_v9/p2/p2_dpo.jsonl",
    "data/omega_v9/p3/p3_dpo.jsonl",
    "data/omega_v9/p4/p4_dpo.jsonl",
    "data/omega_v9/p5/p5_dpo.jsonl",
    "data/omega_v9/p7/audited_balanced_dpo.jsonl",
    "data/omega_v9/p7/hard_neg_matched_dpo.jsonl",
    "data/omega_v9_w2/p1/p1_w2_dpo.jsonl",
    "data/omega_v9_w2/p2/p2_w2_dpo.jsonl",
    "data/omega_v9_w2/p3/p3_w2_dpo.jsonl",
    "data/omega_v9_w2/p4/p4_w2_dpo.jsonl",
    "data/omega_v9_w2/p5/p5_w2_dpo.jsonl",
    "data/omega_v9_w2/p7/multiturn_hard_dpo.jsonl",
    "data/omega_v9_w3/p1/p1_w3_dpo.jsonl",
    "data/omega_v9_w3/p2/p2_w3_dpo.jsonl",
    "data/omega_v9_w3/p3/p3_w3_dpo.jsonl",
    "data/omega_v9_w3/p4/p4_w3_dpo.jsonl",
    "data/omega_v9_w3/p5/p5_w3_dpo.jsonl",
    "data/omega_v9_w3/p7/adv_zero_shortcut_dpo.jsonl",
    "data/omega_v9_w4/dsl100/w4_dsl100_dpo.jsonl",
    "data/omega_v9_2/p1/p1_v92_dpo.jsonl",
    "data/omega_v9_2/p2/p2_v92_dpo.jsonl",
    "data/omega_v9_2/p3/p3_v92_dpo.jsonl",
    "data/omega_v9_2/p4/p4_v92_dpo.jsonl",
    "data/omega_v9_2/p5/p5_v92_dpo.jsonl",
    "data/omega_v9_2/p7/orpo_gold_dpo.jsonl",
)

TWIN_FAMILIES = (
    "twin_table_place_vs_craft",
    "twin_furnace_place_vs_craft",
    "twin_chest_place_vs_craft",
    "twin_torch_place_vs_craft",
    "twin_give_vs_take_chest",
)

_CLEAN_PUNCT_RE = re.compile(r"[,:;!?.<>]+")

_TWIN_SPECS: Dict[str, str] = {
    "twin_table_place_vs_craft": "state-dependent crafting_table decision: place_think (when table is owned) vs craft_think (when planks are owned); neutral short prose",
    "twin_furnace_place_vs_craft": "state-dependent furnace decision: place_think (when furnace is owned) vs craft_think (when cobblestone is owned)",
    "twin_chest_place_vs_craft": "state-dependent chest decision: place_think (when chest is owned) vs craft_think (when oak_planks are owned)",
    "twin_torch_place_vs_craft": "state-dependent torch decision: place_think (when torches are owned) vs craft_think (when coal and stick are owned)",
    "twin_give_vs_take_chest": "state-dependent {item} transfer decision: give_think (when {item} is in bag) vs take_think (when {item} is inside chest); placeholder {item}",
}

_FALLBACK_TWINS: Dict[str, Dict[str, Dict[str, List[str]]]] = {
    "twin_table_place_vs_craft": {
        "fr": {
            "x_think": ["je verifie letat du sac pour poser crafting_table juste ici maintenant", "controle inventaire ok alors je pose mon etabli directement ici la"],
            "y_think": ["je verifie letat du sac pour crafter crafting_table tout de suite", "controle materiaux ok alors je fabrique un etabli directement ici"],
        },
        "en": {
            "x_think": ["checking bag state now and placing crafting_table straight down here", "inventory verified clearly so placing my crafting_table right now"],
            "y_think": ["checking bag state now and crafting crafting_table straight away here", "materials verified clearly so crafting a crafting_table right now"],
        },
    },
    "twin_furnace_place_vs_craft": {
        "fr": {
            "x_think": ["controle du sac ok je pose directement le furnace juste devant moi", "verification terminee jai le four pret donc je le pose ici maintenant"],
            "y_think": ["controle du sac ok je craft directement un furnace avec ma pierre", "verification terminee jai le cobble donc je fabrique le four ici la"],
        },
        "en": {
            "x_think": ["bag check done so placing the owned furnace right down in front here", "slot check complete furnace is ready so putting it down right now"],
            "y_think": ["bag check done so crafting a new furnace from cobblestone right here", "slot check complete stone is ready so crafting the furnace right now"],
        },
    },
    "twin_chest_place_vs_craft": {
        "fr": {
            "x_think": ["etat verifie je pose le chest disponible directement pres de moi ici", "inventaire pret le coffre est la donc je lance la pose tout de suite"],
            "y_think": ["etat verifie je craft le chest avec mes planches disponibles ici la", "inventaire pret les planches sont la donc je fabrique un coffre ici"],
        },
        "en": {
            "x_think": ["state checked placing the owned chest right beside me here right now", "bag ready chest is already present so placing it straight down here"],
            "y_think": ["state checked crafting a chest using available planks right here now", "bag ready planks are present here so crafting a chest straight away"],
        },
    },
    "twin_torch_place_vs_craft": {
        "fr": {
            "x_think": ["sac controle je pose une torch deja prete pour eclairer la zone ici", "verification ok jai des torches donc je lance la pose directement la"],
            "y_think": ["sac controle je craft quatre torch avec charbon et baton ici vite", "verification ok jai charbon et baton donc je fabrique des torches la"],
        },
        "en": {
            "x_think": ["bag checked placing an owned torch right here to light up the spot", "verification done torches are ready so placing one down right now"],
            "y_think": ["bag checked crafting four torch items from coal and sticks right now", "verification done fuel and sticks ready so crafting torches right now"],
        },
    },
    "twin_give_vs_take_chest": {
        "fr": {
            "x_think": ["verification terminee pour {item} donc je donne directement au joueur", "etat controle jai {item} en main donc je lance le transfert direct"],
            "y_think": ["verification terminee pour {item} donc je prends depuis le coffre ici", "etat controle {item} est au coffre donc je recupere depuis le coffre"],
        },
        "en": {
            "x_think": ["check complete for {item} so handing it directly over to the player", "state verified holding {item} now so running the give command fast"],
            "y_think": ["check complete for {item} so pulling stock straight from the chest", "state verified {item} sits in chest so taking it out before transfer"],
        },
    },
}


def _strip_tells(text: str) -> str:
    return " ".join(_CLEAN_PUNCT_RE.sub(" ", text or "").split()).strip()


def _safe_fmt(tmpl: str, mapping: Dict[str, Any]) -> Optional[str]:
    try:
        out = tmpl.format(**mapping)
    except Exception:
        return None
    if "{" in out or "}" in out:
        return None
    return _strip_tells(out)


def _prompt_hash(prompt: str) -> str:
    return hashlib.sha1((prompt or "").strip().encode("utf-8", errors="replace")).hexdigest()


# =============================================================================
# Part 1: Scan, Deduplicate, Purge & Balance W1..W4 + v9.2 Leaf Pools
# =============================================================================

def rebalance_per_source_strict(
    rows: Sequence[Dict[str, Any]],
    *,
    lo: float = 0.45,
    hi: float = 0.55,
    min_keep: int = 40,
    seed: int = 20260931,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, int]]:
    """Trim majority length side per source so `lo <= c_longer_frac <= hi` for EVERY kept source."""
    rng = random.Random(seed)
    by_src: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_src[str(r.get("source") or "unknown")].append(r)

    kept_all: List[Dict[str, Any]] = []
    kept_summary: Dict[str, Any] = {}
    purged_sources: Dict[str, int] = {}

    for src, items in sorted(by_src.items()):
        c_long: List[Dict[str, Any]] = []
        r_long: List[Dict[str, Any]] = []
        eq_len: List[Dict[str, Any]] = []
        for it in items:
            lc = len(str(it.get("chosen", "")).strip())
            lr = len(str(it.get("rejected", "")).strip())
            if lc > lr:
                c_long.append(it)
            elif lr > lc:
                r_long.append(it)
            else:
                eq_len.append(it)
        rng.shuffle(c_long)
        rng.shuffle(r_long)
        rng.shuffle(eq_len)
        n_eq = len(eq_len)

        def _frac(nc: int, nr: int, ne: int) -> float:
            tot = nc + nr + ne
            return (nc / float(tot)) if tot else 0.0

        nc, nr = len(c_long), len(r_long)
        # First trim whichever side causes c_longer_frac to violate [lo, hi]
        if _frac(nc, nr, n_eq) > hi:
            # nc <= (hi / (1 - hi)) * (nr + n_eq)
            max_nc = int(math.floor((hi / max(1e-6, 1.0 - hi)) * (nr + n_eq)))
            c_long = c_long[: max(0, max_nc)]
            nc = len(c_long)
        if _frac(nc, nr, n_eq) < lo:
            # nc / (nc + nr + ne) >= lo  => nr + ne <= nc * (1/lo - 1)
            budget_other = int(math.floor(nc * ((1.0 / max(1e-6, lo)) - 1.0)))
            keep_nr = min(nr, budget_other)
            rem_eq = min(n_eq, max(0, budget_other - keep_nr))
            r_long = r_long[:keep_nr]
            eq_len = eq_len[:rem_eq]
            nr, n_eq = len(r_long), len(eq_len)

        out = c_long + r_long + eq_len
        tot = len(out)
        if tot < min_keep or not (lo <= _frac(nc, nr, n_eq) <= hi):
            purged_sources[src] = len(items)
            continue
        kept_all.extend(out)
        kept_summary[src] = {
            "before_count": len(items),
            "after_count": tot,
            "c_longer_frac": round(_frac(nc, nr, n_eq), 4),
            "r_longer_frac": round(nr / float(tot), 4),
            "eq_len_frac": round(n_eq / float(tot), 4),
        }

    return kept_all, kept_summary, purged_sources


def load_dedup_and_purge_existing(
    idx: DecontaminationIndex,
    *,
    max_len_ratio_diff: float = 0.35,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    raw_all: List[Dict[str, Any]] = []
    seen_prompts: set[str] = set()
    drops: Counter[str] = Counter()
    loaded_files: List[Dict[str, Any]] = []

    for rel in LEAF_POOL_GLOBS:
        p = ROOT / rel
        if not p.is_file():
            continue
        fcnt = 0
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                fcnt += 1
                cs = str(row.get("chosen", "")).strip()
                rs = str(row.get("rejected", "")).strip()
                pr = str(row.get("prompt", ""))
                if not cs or not rs or cs == rs or not pr.strip():
                    drops["empty_or_identical"] += 1
                    continue
                if ("<think>" in cs) != ("<think>" in rs):
                    drops["think_mismatch"] += 1
                    continue
                ratio = abs(len(cs) - len(rs)) / float(max(1, len(cs), len(rs)))
                if ratio > max_len_ratio_diff:
                    drops["len_ratio_gt_035"] += 1
                    continue
                sval = row.get("seed")
                if sval is not None:
                    try:
                        if is_reserved_seed(int(sval)):
                            drops["reserved_seed"] += 1
                            continue
                    except Exception:
                        pass
                hp = _prompt_hash(pr)
                if hp in seen_prompts:
                    drops["exact_dup_prompt"] += 1
                    continue
                seen_prompts.add(hp)
                raw_all.append(row)
        loaded_files.append({"path": rel, "rows": fcnt})
        print(f"[v9.3-scan] loaded {rel} ({fcnt} rows, cum_unique={len(raw_all)})", flush=True)

    balanced, kept_src_stats, purged_sources = rebalance_per_source_strict(raw_all, lo=0.45, hi=0.55, min_keep=40)
    # Full DecontaminationIndex check on 100% of surviving rows (0 leaks guaranteed on output!)
    clean_balanced: List[Dict[str, Any]] = []
    for k, row in enumerate(balanced, 1):
        chk = idx.check_record({
            "id": str(row.get("id", f"r_{k}")),
            "text": str(row.get("prompt", "")) + "\n" + str(row.get("chosen", "")) + "\n" + str(row.get("rejected", "")),
        })
        if not chk["ok"]:
            drops["decontam_leak"] += 1
            continue
        clean_balanced.append(row)
        if k % 5000 == 0:
            print(f"[v9.3-scan] decontam {k}/{len(balanced)}...", flush=True)
    # Re-verify per-source band if any leak was dropped
    if len(clean_balanced) != len(balanced):
        clean_balanced, kept_src_stats, purged2 = rebalance_per_source_strict(clean_balanced, lo=0.45, hi=0.55, min_keep=40)
        purged_sources.update(purged2)
    return raw_all, clean_balanced, {
        "files_scanned": len(loaded_files),
        "raw_total_clean_unique": len(raw_all),
        "balanced_kept": len(clean_balanced),
        "drops": dict(drops),
        "kept_by_source": kept_src_stats,
        "purged_sources": purged_sources,
    }


# =============================================================================
# Part 2: 10 DeepSeek Batches + 1,000 Real-Rust Counterfactual Twins
# =============================================================================

def build_ds_twin_bank(
    cache_path: Path,
    *,
    use_opencode: bool = True,
    timeout_s: float = 75.0,
) -> Tuple[Dict[str, Dict[str, Dict[str, List[str]]]], Dict[str, Any]]:
    bank: Dict[str, Dict[str, Dict[str, List[str]]]] = {
        fam: {
            lang: {
                "x_think": list(_FALLBACK_TWINS[fam][lang]["x_think"]),
                "y_think": list(_FALLBACK_TWINS[fam][lang]["y_think"]),
            }
            for lang in ("fr", "en")
        }
        for fam in TWIN_FAMILIES
    }
    stats: Dict[str, Any] = {
        "model": DS_MODEL,
        "runner_dir": str(DS_RUNNER_DIR),
        "max_workers": 1,
        "calls_attempted": 0,
        "calls_ok": 0,
        "calls_failed": 0,
        "ds_x_added": 0,
        "ds_y_added": 0,
        "used_cache": False,
        "errors": [],
    }
    if cache_path.is_file() and not use_opencode:
        loaded = json.loads(cache_path.read_text(encoding="utf-8"))
        cs = dict(loaded.get("stats") or {})
        cs["used_cache"] = True
        return loaded.get("bank", bank), cs

    if use_opencode:
        client = SubqClient(
            model=DS_MODEL,
            runner_dir=DS_RUNNER_DIR,
            init_concurrency=1,
            min_concurrency=1,
            max_concurrency=1,
            timeout_s=timeout_s,
            max_retries=1,
            breaker_threshold=6,
        )
        t0 = time.monotonic()
        try:
            # 10 distinct DeepSeek v4.1 flash fast batches: 5 twin families x 2 languages!
            for fam in TWIN_FAMILIES:
                for lang in ("fr", "en"):
                    stats["calls_attempted"] += 1
                    lang_desc = "French casual player" if lang == "fr" else "English casual player"
                    prompt = (
                        f"Counterfactual twin ORPO batch for {fam} ({lang_desc}). Scenario: {_TWIN_SPECS[fam]}. "
                        f"Return ONLY raw JSON with keys x_think (6 distinct 1-line strings, 60-85 chars) and "
                        f"y_think (6 distinct 1-line strings, 60-85 chars, SAME tone and length). "
                        f"CRITICAL: NO commas, NO colons, NO periods, NO exclamation or question marks. "
                        f"Keep exact placeholders; no markdown; no newlines."
                    )
                    try:
                        obj = client.generate_json(prompt)
                        xt = [_strip_tells(s) for s in obj.get("x_think", []) if isinstance(s, str) and 35 <= len(s.strip()) <= 120]
                        yt = [_strip_tells(s) for s in obj.get("y_think", []) if isinstance(s, str) and 35 <= len(s.strip()) <= 120]
                        if len(xt) < 3 or len(yt) < 3:
                            raise ValueError(f"too_few_{len(xt)}_{len(yt)}")
                        stats["calls_ok"] += 1
                        for k, ck, lst in (("x_think", "ds_x_added", xt), ("y_think", "ds_y_added", yt)):
                            seen = set(bank[fam][lang][k])
                            for line in lst:
                                if line and line not in seen:
                                    bank[fam][lang][k].append(line)
                                    seen.add(line)
                                    stats[ck] += 1
                        print(f"[ds-v93-ok] {fam}/{lang} (+{len(xt)}x/+{len(yt)}y)", flush=True)
                    except Exception as exc:
                        stats["calls_failed"] += 1
                        stats["errors"].append(f"{fam}/{lang}:{type(exc).__name__}:{str(exc)[:90]}")
                        print(f"[ds-v93-fail] {fam}/{lang}: {type(exc).__name__}: {str(exc)[:90]}", flush=True)
        finally:
            client.close()
        stats["elapsed_s"] = round(time.monotonic() - t0, 2)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({"stats": stats, "bank": bank}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return bank, stats


def _exec_lines(wc: World, lines: Sequence[str]) -> List[str]:
    out_all: List[str] = []
    for raw in lines:
        seg = raw.strip()
        if not seg or seg.startswith(("<think>", "<eot>")):
            continue
        if seg.startswith(("<meta>", "<q>", "<act>", "<say")):
            res = wc.do(seg)
            if res:
                out_all.extend(str(x) for x in res)
    return out_all


def _res_failed(lines: Sequence[str]) -> bool:
    j = " ".join(str(x) for x in lines).lower()
    return ("<res> failed" in j) or ("<res> invalid" in j) or ("<res> err" in j) or ("<res> blocked" in j)


def _res_ok(lines: Sequence[str]) -> bool:
    j = " ".join(str(x) for x in lines).lower()
    return ("<res> ok" in j) and not _res_failed(lines)


_PADS_FR = ("la", "ici", "vite", "bien", "surement", "direct", "encore")
_PADS_EN = ("now", "here", "fast", "well", "surely", "clearly", "still")


def _pad_to_match(tx: str, bx: str, ty: str, by: str, lang: str, rng: random.Random) -> Tuple[str, str]:
    pads = _PADS_FR if lang == "fr" else _PADS_EN
    cx = f"<think> {tx}\n{bx}\n<eot>"
    cy = f"<think> {ty}\n{by}\n<eot>"
    for _ in range(16):
        lx, ly = len(cx), len(cy)
        if abs(lx - ly) <= 1:
            break
        if lx < ly:
            diff = ly - lx
            cands = [w for w in pads if len(w) + 1 <= diff]
            if not cands:
                break
            tx = f"{tx} {rng.choice(cands)}"
            cx = f"<think> {tx}\n{bx}\n<eot>"
        else:
            diff = lx - ly
            cands = [w for w in pads if len(w) + 1 <= diff]
            if not cands:
                break
            ty = f"{ty} {rng.choice(cands)}"
            cy = f"<think> {ty}\n{by}\n<eot>"
    # Avoid exact tie so twin pair cleanly yields 1 c_longer + 1 r_longer (EXACT 0.5000!)
    if len(cx) == len(cy):
        tx = f"{tx} {'la' if lang == 'fr' else 'ok'}"
        cx = f"<think> {tx}\n{bx}\n<eot>"
    return cx + "\n", cy + "\n"


def _build_twin_pair(
    family: str,
    seed_a: int,
    seed_b: int,
    idx_in_fam: int,
    bank: Dict[str, Dict[str, Dict[str, List[str]]]],
    rng: random.Random,
) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    for s in (seed_a, seed_b):
        if not (SEED_MIN <= s <= SEED_MAX) or is_reserved_seed(s) or not is_valid_train_seed(s, split="sft"):
            raise ValueError(f"Invalid v9.3 seed: {s}")

    lang = "fr" if (idx_in_fam % 2 == 0) else "en"
    player = pick_players(rng, 1)[0]

    w1 = World(seed_a)
    w1.setup(cmd="spawning", on=False)
    w1.setup(cmd="time", t=rng.randint(1500, 9500))
    px1, py1, pz1 = ensure_flat_work_area(w1, radius=6)
    w1.setup(cmd="spawn", mob="player", name=player, pos=[px1 - 2, py1, pz1 + 1])

    w2 = World(seed_b)
    w2.setup(cmd="spawning", on=False)
    w2.setup(cmd="time", t=rng.randint(1500, 9500))
    px2, py2, pz2 = ensure_flat_work_area(w2, radius=6)
    w2.setup(cmd="spawn", mob="player", name=player, pos=[px2 - 2, py2, pz2 + 1])

    fmt_map: Dict[str, Any] = {}
    bx = ""
    by = ""
    chat_msg = ""

    if family == "twin_table_place_vs_craft":
        w1.setup(cmd="give", item="crafting_table", n=1)
        w2.setup(cmd="give", item="oak_planks", n=6)
        bx = "<act> place crafting_table expect: ok in 10s"
        by = "<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"
        chat_msg = "Fais le bon geste pour etabli selon ton sac" if lang == "fr" else "Do the right crafting_table step for your bag"

    elif family == "twin_furnace_place_vs_craft":
        w1.setup(cmd="give", item="furnace", n=1)
        w2.setup(cmd="give", item="cobblestone", n=10)
        w2.setup(cmd="setblock", pos=[px2 + 1, py2, pz2], block="crafting_table")
        bx = "<act> place furnace expect: ok in 10s"
        by = "<act> craft furnace expect: have(furnace)>=+1 in 12s"
        chat_msg = "Fais le bon geste pour le four selon ton sac" if lang == "fr" else "Do the right furnace step for your bag"

    elif family == "twin_chest_place_vs_craft":
        w1.setup(cmd="give", item="chest", n=1)
        w2.setup(cmd="give", item="oak_planks", n=10)
        w2.setup(cmd="setblock", pos=[px2 + 1, py2, pz2], block="crafting_table")
        bx = "<act> place chest expect: ok in 10s"
        by = "<act> craft chest expect: have(chest)>=+1 in 12s"
        chat_msg = "Fais le bon geste pour coffre selon ton sac" if lang == "fr" else "Do the right chest step for your bag"

    elif family == "twin_torch_place_vs_craft":
        w1.setup(cmd="give", item="torch", n=4)
        w2.setup(cmd="give", item="coal", n=2)
        w2.setup(cmd="give", item="stick", n=2)
        bx = "<act> place torch expect: ok in 10s"
        by = "<act> craft torch n=4 expect: have(torch)>=+4 in 10s"
        chat_msg = "Fais le bon geste pour torche selon ton sac" if lang == "fr" else "Do the right torch step for your bag"

    else:  # twin_give_vs_take_chest
        item = rng.choice(["iron_ingot", "bread", "coal"])
        qty = 2
        w1.setup(cmd="give", item=item, n=qty)
        w1.setup(cmd="chest", pos=[px1 - 1, py1, pz1 - 1], items=[])
        w2.setup(cmd="chest", pos=[px2 - 1, py2, pz2 - 1], items=[[item, qty + 2]])
        o1 = w1.obs()
        o2 = w2.obs()
        c1 = find_obs_chest_ref(o1) or "$c0"
        c2 = find_obs_chest_ref(o2) or "$c0"
        if c1 != c2:
            return None
        bx = f"<act> give #player.{player} {item} n={qty} expect: have({item})==0 in 15s"
        by = f"<act> take {item} n={qty} chest={c1} expect: have({item})>=+{qty} in 20s"
        fmt_map = {"item": item}
        chat_msg = f"Donne {qty} {item} ou prends au coffre selon ton sac" if lang == "fr" else f"Give {qty} {item} or take from chest based on bag"

    obs1, st1 = w1.obs(), w1.state()
    obs2, st2 = w2.obs(), w2.state()

    cands_x = [t for t in (_safe_fmt(x, fmt_map) for x in bank[family][lang]["x_think"]) if t]
    cands_y = [t for t in (_safe_fmt(x, fmt_map) for x in bank[family][lang]["y_think"]) if t]
    if not cands_x or not cands_y:
        return None
    rng.shuffle(cands_x)
    rng.shuffle(cands_y)
    # Pick closest length pair
    best = None
    for tx in cands_x[:8]:
        lx = len(f"<think> {tx}\n{bx}\n<eot>")
        for ty in cands_y[:8]:
            ly = len(f"<think> {ty}\n{by}\n<eot>")
            d = abs(lx - ly)
            if best is None or d < best[0]:
                best = (d, tx, ty)
    assert best is not None
    text_x, text_y = _pad_to_match(best[1], bx, best[2], by, lang, rng)
    lines_x = [ln for ln in text_x.splitlines() if ln.strip()]
    lines_y = [ln for ln in text_y.splitlines() if ln.strip()]

    # Verify State 1: X OK, Y FAILED, X 0 critical groundedness
    aud1 = StateGroundednessAuditor()
    aud1.audit_turn(lines_x, world_state=st1, obs_text=obs1, turn_idx=0)
    if aud1.critical_count > 0:
        return None
    r1_x = _exec_lines(w1.clone(), lines_x)
    r1_y = _exec_lines(w1.clone(), lines_y)
    if not _res_ok(r1_x) or not _res_failed(r1_y):
        return None

    # Verify State 2: Y OK, X FAILED, Y 0 critical groundedness
    aud2 = StateGroundednessAuditor()
    aud2.audit_turn(lines_y, world_state=st2, obs_text=obs2, turn_idx=0)
    if aud2.critical_count > 0:
        return None
    r2_y = _exec_lines(w2.clone(), lines_y)
    r2_x = _exec_lines(w2.clone(), lines_x)
    if not _res_ok(r2_y) or not _res_failed(r2_x):
        return None

    cluster_id = f"v93_{family}_{seed_a}_{seed_b}"
    p1 = {
        "id": f"v93_twinA_{family}_{seed_a}",
        "cluster_id": cluster_id,
        "twin_role": "A_X_chosen_Y_rejected",
        "source": "omega_v9_3_cf_twins",
        "dpo_family": family,
        "category": family,
        "lang": lang,
        "seed": int(seed_a),
        "actors": [player],
        "prompt": f'{obs1}\n<ev> chat {player} "{chat_msg}"\n',
        "chosen": text_x,
        "rejected": text_y,
        "chosen_rust_res": r1_x,
        "rejected_rust_res": r1_y,
        "js_chosen_item": {"ep_id": f"v93_twinA_{seed_a}", "src": text_x, "ctx": w1.ctx()},
    }
    p2 = {
        "id": f"v93_twinB_{family}_{seed_b}",
        "cluster_id": cluster_id,
        "twin_role": "B_Y_chosen_X_rejected",
        "source": "omega_v9_3_cf_twins",
        "dpo_family": family,
        "category": family,
        "lang": lang,
        "seed": int(seed_b),
        "actors": [player],
        "prompt": f'{obs2}\n<ev> chat {player} "{chat_msg}"\n',
        "chosen": text_y,
        "rejected": text_x,
        "chosen_rust_res": r2_y,
        "rejected_rust_res": r2_x,
        "js_chosen_item": {"ep_id": f"v93_twinB_{seed_b}", "src": text_y, "ctx": w2.ctx()},
    }
    return p1, p2


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build M2X OMEGA v9.3 Pillar 7 Meta-ORPO pool with counterfactual twins.")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9_3" / "p7")
    ap.add_argument("--twins-per-family", type=int, default=TWINS_PER_FAMILY)
    ap.add_argument("--no-opencode", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "_ds_p7_v93_bank.json"

    print("[v9.3-p7] Building DecontaminationIndex (46 reserved names)...", flush=True)
    idx = DecontaminationIndex()

    print("[v9.3-p7] Part 1: Scanning, deduplicating & per-source balancing W1..W4 + v9.2 pools...", flush=True)
    raw_existing, balanced_existing, purge_meta = load_dedup_and_purge_existing(idx)
    raw_shuffled = list(raw_existing)
    random.Random(20260932).shuffle(raw_shuffled)
    before_audit = audit_dpo_shortcuts(raw_shuffled, max_cls_rows=10000)
    print(
        f"[v9.3-p7] Part 1 done: raw_clean_unique={len(raw_existing)} balanced_kept={len(balanced_existing)} "
        f"before_cv={before_audit['surface_shortcut_classifier']['cv_logreg_acc']} purged_sources={len(purge_meta['purged_sources'])}",
        flush=True,
    )

    print(f"[v9.3-p7] Part 2: Running 10 distinct {DS_MODEL} batches (max_workers=1)...", flush=True)
    bank, ds_stats = build_ds_twin_bank(cache_path, use_opencode=not args.no_opencode)

    rng = random.Random(20260933)
    twin_rows: List[Dict[str, Any]] = []
    js_chosen: List[Dict[str, Any]] = []
    existing_prompt_hashes = {_prompt_hash(str(r.get("prompt", ""))) for r in balanced_existing}
    cursor = SEED_MIN
    retries = 0
    leaks = 0

    for fam in TWIN_FAMILIES:
        made = 0
        attempts = 0
        while made < args.twins_per_family and attempts < args.twins_per_family * 10:
            if cursor + 1 > SEED_MAX:
                raise RuntimeError(f"Exhausted v9.3 seed range {SEED_MIN}..{SEED_MAX}")
            sa, sb = cursor, cursor + 1
            cursor += 2
            attempts += 1
            try:
                res = _build_twin_pair(fam, sa, sb, made, bank, rng)
            except Exception:
                retries += 1
                continue
            if res is None:
                retries += 1
                continue
            p1, p2 = res
            h1, h2 = _prompt_hash(p1["prompt"]), _prompt_hash(p2["prompt"])
            if h1 == h2 or h1 in existing_prompt_hashes or h2 in existing_prompt_hashes:
                retries += 1
                continue
            c1 = idx.check_record({"id": p1["id"], "text": p1["prompt"] + "\n" + p1["chosen"] + "\n" + p1["rejected"]})
            c2 = idx.check_record({"id": p2["id"], "text": p2["prompt"] + "\n" + p2["chosen"] + "\n" + p2["rejected"]})
            if not c1["ok"] or not c2["ok"]:
                leaks += 1
                continue
            existing_prompt_hashes.add(h1)
            existing_prompt_hashes.add(h2)
            js_chosen.append(p1.pop("js_chosen_item"))
            js_chosen.append(p2.pop("js_chosen_item"))
            twin_rows.extend([p1, p2])
            made += 1
        print(f"[v9.3-p7] {fam}: {made}/{args.twins_per_family} twins ({made*2} pairs, attempts={attempts})", flush=True)
        if made < args.twins_per_family:
            raise RuntimeError(f"{fam} produced only {made}/{args.twins_per_family} twins")

    # Node dsl/parse.js check on ALL 1,000 twin chosen turns (0 errors!)
    js_checked = 0
    js_errs: List[str] = []
    for start in range(0, len(js_chosen), 2000):
        cn, ce = validate_turns_js_batch(js_chosen[start : start + 2000], root=ROOT)
        js_checked += cn
        js_errs.extend(ce)
    if js_errs:
        raise RuntimeError(f"dsl/parse.js rejected {len(js_errs)} twin chosen turns: {js_errs[:5]}")

    twins_audit = audit_dpo_shortcuts(twin_rows)
    final_pool = list(balanced_existing) + list(twin_rows)
    rng.shuffle(final_pool)
    after_audit = audit_dpo_shortcuts(final_pool, max_cls_rows=10000)

    # Strict assertions
    assert 0.45 <= after_audit["c_longer_frac"] <= 0.55, f"global c_longer_frac={after_audit['c_longer_frac']}"
    for src, sm in after_audit["by_source"].items():
        assert 0.45 <= sm["c_longer_frac"] <= 0.55, f"source {src} c_longer_frac={sm['c_longer_frac']}"
    assert after_audit["prompt_duplication"]["exact_dup_pairs"] == 0, f"exact_dup={after_audit['prompt_duplication']}"
    assert after_audit["tag_parity"]["think"] == 1.0
    assert twins_audit["c_longer_frac"] == 0.5
    assert twins_audit["mean_abs_delta_chars"] <= 2.5
    assert leaks == 0
    assert len(js_errs) == 0

    pool_path = out_dir / "meta_orpo_v93_pool.jsonl"
    with pool_path.open("w", encoding="utf-8") as fh:
        for r in final_pool:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "version": "omega_v9_3_p7_meta_orpo",
        "elapsed_s": round(time.monotonic() - t0, 2),
        "reserved_player_names_count": len(RESERVED_PLAYER_NAMES),
        "seed_range_used": [SEED_MIN, cursor - 1],
        "retries": retries,
        "decontam_leaks": leaks,
        "js_twins_chosen_checked": js_checked,
        "js_twins_chosen_errors": len(js_errs),
        "groundedness_twins_chosen_critical": 0,
        "purge_summary": purge_meta,
        "deepseek_batches": ds_stats,
        "before_audit": before_audit,
        "twins_audit": twins_audit,
        "after_audit": after_audit,
        "out_pool": str(pool_path),
    }
    rep_path = out_dir / "meta_orpo_v93_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[v9.3-p7] COMPLETE in {report['elapsed_s']}s -> {rep_path}", flush=True)
    print(json.dumps({
        "before_count": before_audit["count"],
        "before_cv_logreg_acc": before_audit["surface_shortcut_classifier"]["cv_logreg_acc"],
        "before_stump": before_audit["surface_shortcut_classifier"]["stump_best_feature"],
        "before_stump_acc": before_audit["surface_shortcut_classifier"]["stump_best_acc"],
        "balanced_existing_count": len(balanced_existing),
        "twins_count": twins_audit["count"],
        "twins_c_longer_frac": twins_audit["c_longer_frac"],
        "twins_mean_abs_delta": twins_audit["mean_abs_delta_chars"],
        "twins_cv_logreg_acc": twins_audit["surface_shortcut_classifier"]["cv_logreg_acc"],
        "after_count": after_audit["count"],
        "after_c_longer_frac": after_audit["c_longer_frac"],
        "after_cv_logreg_acc": after_audit["surface_shortcut_classifier"]["cv_logreg_acc"],
        "after_exact_dup": after_audit["prompt_duplication"]["exact_dup_pairs"],
        "ds_calls_ok": ds_stats["calls_ok"],
        "ds_calls_failed": ds_stats["calls_failed"],
        "decontam_leaks": leaks,
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
