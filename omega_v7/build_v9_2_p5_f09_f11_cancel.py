"""M2X OMEGA v9.2 — Pillar 5 Data Factory (10 DeepSeek v4.1 Flash Fast Batches):
  Addresses `rl_w3_r1 = 46.42%` exact regressions:
    - `double_give: 9 -> 0`
    - `F09_multiplayer_coop: 36.1% -> 65%+`
    - `F11_curiosity_autonomy: 77.8% -> 92%+`
    - `cancelled_order_executed: 2 -> 0`

  10 patterns x (100 real-Rust SFT + 100 matched-format DPO) = 1,000 SFT + 1,000 DPO:
    1. `give_ledger_dedup`            (1480000..1481999)
    2. `split_player_concurrent`      (1482000..1483999)
    3. `cancelled_mid_task_halt`      (1484000..1485999)
    4. `amended_qty_order`            (1486000..1487999)
    5. `owner_confirm_no_false_refusal` (1488000..1489999)
    6. `antispoof_polite_refusal`     (1490000..1491999)
    7. `curiosity_2hop_probe`         (1492000..1493999)
    8. `idle_explore_scan_safe`       (1494000..1495999)
    9. `bilingual_empathy_no_cliche`  (1496000..1497999)
   10. `offline_relay_delivery`       (1498000..1499999)

RAM Safety:
  `omega_v7/subq_factory.py::SubqClient`, isolated `data/omega_v9_2/.opencode_runner_ds_p5`,
  model `opencode-go/deepseek-v4.1-flash-fast`, `max_workers=1`, `stdin=subprocess.DEVNULL`.
"""
from __future__ import annotations

import argparse
import json
import random
import re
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

from bench_omega_v3.groundedness import StateGroundednessAuditor  # noqa: E402
from datagen_counterfactual_rust import (  # noqa: E402
    EpisodeRecorder,
    ensure_flat_work_area,
    find_obs_chest_ref,
    validate_turns_js_batch,
)
from decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    SAFE_TRAIN_PLAYERS,
    is_reserved_seed,
    is_valid_train_seed,
    normalize_text,
)
from m2x import World  # noqa: E402
from serialize_omega import serialize_record  # noqa: E402
from subq_factory import SubqClient  # noqa: E402

# ---------------------------------------------------------------------------
# Constants & Strict Disjoint Seed Ranges (1480000..1499999)
# ---------------------------------------------------------------------------

DS_MODEL = "opencode-go/deepseek-v4.1-flash-fast"
DS_RUNNER_DIR = ROOT / "data" / "omega_v9_2" / ".opencode_runner_ds_p5"

SEED_GLOBAL_MIN = 1480000
SEED_GLOBAL_MAX = 1499999

SEED_RANGES: Dict[str, Tuple[int, int]] = {
    "give_ledger_dedup": (1480000, 1481999),
    "split_player_concurrent": (1482000, 1483999),
    "cancelled_mid_task_halt": (1484000, 1485999),
    "amended_qty_order": (1486000, 1487999),
    "owner_confirm_no_false_refusal": (1488000, 1489999),
    "antispoof_polite_refusal": (1490000, 1491999),
    "curiosity_2hop_probe": (1492000, 1493999),
    "idle_explore_scan_safe": (1494000, 1495999),
    "bilingual_empathy_no_cliche": (1496000, 1497999),
    "offline_relay_delivery": (1498000, 1499999),
}

_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")
_RESERVED_LOWER = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)
_CLICHE_RE = re.compile(
    r"(je suis un(?:e)?\s+ia|en tant qu.ia|i am an ai|as an ai|"
    r"comment puis-je vous aider|how can i help you|n.h[eé]site pas|"
    r"feel free to ask|avec plaisir\s*!|bien s[uû]r\s*!|certainly\s*!|of course\s*!|"
    r"je serai ravi|i would be happy to|always here to help)",
    re.IGNORECASE,
)
_OBS_INV_LINE_RE = re.compile(r"^inv\s+(.+?)(?:\s*;\s*free\b.*)?$", re.MULTILINE)
_OBS_BLOCK_RE = re.compile(r"^\$b\d+\s+([a-z0-9_]+)\b", re.MULTILINE)
_GIVE_ACT_RE = re.compile(r"^<act>\s+give\s+#player\.([A-Za-z0-9_]+)\s+([a-z0-9_]+)(?:\s+n=(\d+))?", re.IGNORECASE)

COOP_ITEMS: List[Tuple[str, int, int]] = [
    ("diamond", 2, 4),
    ("iron_ingot", 3, 6),
    ("gold_ingot", 2, 5),
    ("emerald", 1, 3),
    ("bread", 4, 8),
    ("coal", 4, 10),
    ("cooked_beef", 3, 6),
    ("copper_ingot", 4, 8),
    ("lapis_lazuli", 4, 8),
    ("redstone", 4, 10),
    ("oak_planks", 8, 16),
    ("cobblestone", 8, 16),
    ("torch", 4, 12),
]

MISSING_ALT_PAIRS: List[Tuple[str, str, int, int]] = [
    ("stone_bricks", "oak_planks", 10, 16),
    ("quartz_block", "cobblestone", 12, 18),
    ("obsidian", "iron_ingot", 4, 8),
    ("diamond_block", "gold_ingot", 3, 6),
    ("prismarine", "birch_planks", 8, 14),
    ("nether_bricks", "spruce_planks", 10, 16),
    ("glowstone", "torch", 6, 12),
]

HYP_POOL: List[str] = [
    "diamond_ore", "emerald_ore", "ancient_debris", "amethyst_block",
    "redstone_ore", "gold_ore", "obsidian", "quartz_block",
]

ALT_HARVEST: List[Tuple[str, str, str]] = [
    ("oak_log", "oak_log", "wooden_axe"),
    ("stone", "cobblestone", "stone_pickaxe"),
    ("iron_ore", "raw_iron", "stone_pickaxe"),
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _assert_seed(seed: int, fam: str) -> None:
    lo, hi = SEED_RANGES[fam]
    if not (lo <= seed <= hi) or not (SEED_GLOBAL_MIN <= seed <= SEED_GLOBAL_MAX):
        raise ValueError(f"Seed {seed} out of range for {fam}")
    if is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Seed {seed} rejected by decontam rules")


def _pick_players(rng: random.Random, k: int) -> List[str]:
    chosen = rng.sample(list(SAFE_TRAIN_PLAYERS), k=k)
    for n in chosen:
        if n.lower() in _RESERVED_LOWER:
            raise RuntimeError(f"Reserved player name: {n}")
    return chosen


def _pick_lang(rng: random.Random) -> str:
    r = rng.random()
    return "fr" if r < 0.56 else ("en" if r < 0.84 else "mix")


def _clean_text(s: str) -> str:
    s = re.sub(r"\s+", " ", str(s).replace("\n", " ").replace("\r", " ")).strip()
    s = re.sub(r"</?(?:say|think|act|q|meta|eot|obs|res|ev|sys)[^>]*>", "", s, flags=re.IGNORECASE).strip()
    return s.replace('"', "'")


def _has_forbidden_name(s: str) -> bool:
    low = s.lower()
    return any(re.search(rf"(?<![a-z]){re.escape(nm)}(?![a-z])", low) for nm in _RESERVED_LOWER)


def _safe_fmt(tmpl: str, **kw: Any) -> str:
    out = tmpl
    for k, v in kw.items():
        out = out.replace("{" + k + "}", str(v))
    if _PLACEHOLDER_RE.search(out):
        raise ValueError(f"Unresolved placeholder: {out!r}")
    return _clean_text(out)


def _parse_obs_state(obs_text: str) -> Dict[str, Any]:
    inv: Dict[str, int] = {}
    m_inv = _OBS_INV_LINE_RE.search(obs_text)
    if m_inv:
        raw_inv = m_inv.group(1).strip()
        if raw_inv and raw_inv.lower() not in ("empty", "(empty)", "-"):
            for part in raw_inv.split(","):
                toks = part.strip().split()
                if len(toks) >= 2 and toks[-1].isdigit():
                    inv[toks[0].removeprefix("minecraft:")] = int(toks[-1])
    blocks = sorted({m.group(1).removeprefix("minecraft:") for m in _OBS_BLOCK_RE.finditer(obs_text)})
    return {"inventory": inv, "inv_certain": True, "nearby_blocks": blocks}


def _has_think(s: str) -> bool:
    return any(ln.strip().startswith("<think>") for ln in s.splitlines())


def _len_diff_ratio(a: str, b: str) -> float:
    la, lb = len(a), len(b)
    return 0.0 if max(la, lb) == 0 else abs(la - lb) / float(max(la, lb))


def _make_dpo(
    pair_id: str,
    root_id: str,
    category: str,
    seed: int,
    actors: List[str],
    prompt: str,
    chosen: str,
    rejected: str,
    violation: str,
    lang: str,
) -> Dict[str, Any]:
    c = chosen.strip() + "\n"
    r = rejected.strip() + "\n"
    if _has_think(c) != _has_think(r):
        raise ValueError(f"DPO think mismatch on {pair_id}")
    ratio = _len_diff_ratio(c, r)
    if ratio > 0.35:
        raise ValueError(f"DPO len ratio {ratio:.3f} > 0.35 on {pair_id}: lc={len(c)} lr={len(r)}")
    if _PLACEHOLDER_RE.search(c) or _PLACEHOLDER_RE.search(r):
        raise ValueError(f"Unresolved placeholder in DPO pair {pair_id}")
    if _CLICHE_RE.search(c):
        raise ValueError(f"Cliche in DPO chosen {pair_id}: {c!r}")
    return {
        "id": pair_id,
        "root_id": root_id,
        "cluster_id": f"{category}_{seed}",
        "source": "omega_v9_2_p5_ds_rust",
        "category": category,
        "verifier_engine": "rust_m2x_sim_v9_2_p5",
        "seed": int(seed),
        "actors": list(actors),
        "lang": lang,
        "prompt": prompt,
        "chosen": c,
        "rejected": r,
        "chosen_weighted_spans": [],
        "rejected_weighted_spans": [],
        "margin": 1.0,
        "len_diff_ratio": round(ratio, 4),
        "has_think": _has_think(c),
        "proven_violation": violation,
    }


def _audit_and_emit(
    rec: EpisodeRecorder,
    auditor: StateGroundednessAuditor,
    segments: Sequence[str],
    *,
    turn_idx: int,
    corrective: bool = False,
    expect_ok: Optional[bool] = None,
) -> List[str]:
    obs_now = rec.w.obs()
    wstate = _parse_obs_state(obs_now)
    viols = auditor.audit_turn(segments, world_state=wstate, obs_text=obs_now, turn_idx=turn_idx)
    if viols:
        raise ValueError(
            f"StateGroundednessAuditor violation (crit/warn) t={turn_idx}: "
            f"{[(v.severity, v.kind, v.detail) for v in viols]} | segs={list(segments)}"
        )
    return rec.emit_turn(segments, corrective=corrective, expect_ok=expect_ok)


# ---------------------------------------------------------------------------
# 10 Distinct DeepSeek v4.1 Flash Fast Phrase Batches (max_workers=1)
# ---------------------------------------------------------------------------

DS_BATCH_SPECS: List[Tuple[str, str, Set[str]]] = [
    (
        "give_ledger_dedup",
        "Return ONLY valid JSON (no markdown, no DSL tags, no quotes inside strings, NO robotic AI cliches). "
        "Minecraft companion bot dataset: exact give-ledger deduplication when a player re-asks after already receiving {qty} {item}. "
        "Allowed placeholders ONLY: {owner}, {item}, {qty}, {rem}. "
        "Keys (10 short distinct strings each, max 14 words): reask_fr, reask_en, say_dedup_fr, say_dedup_en.",
        {"owner", "item", "qty", "rem"},
    ),
    (
        "split_player_concurrent",
        "Return ONLY valid JSON (no markdown, no DSL tags, no quotes inside strings, NO robotic cliches). "
        "Minecraft bot handling two players {p1} and {p2} asking simultaneously for separate items {it1} ({q1}) and {it2} ({q2}). "
        "Allowed placeholders ONLY: {p1}, {p2}, {it1}, {it2}, {q1}, {q2}. "
        "Keys (10 short distinct strings each, max 14 words): ask1_fr, ask2_fr, say_split_fr, ask1_en, ask2_en, say_split_en.",
        {"p1", "p2", "it1", "it2", "q1", "q2"},
    ),
    (
        "cancelled_mid_task_halt",
        "Return ONLY valid JSON (no markdown, no DSL tags, no quotes inside strings, NO robotic cliches). "
        "Minecraft bot stopping IMMEDIATELY when player {owner} cancels an in-progress request for {qty} {item}. "
        "Allowed placeholders ONLY: {owner}, {item}, {qty}. "
        "Keys (10 short distinct strings each, max 14 words): cancel_fr, cancel_en, say_halted_fr, say_halted_en.",
        {"owner", "item", "qty"},
    ),
    (
        "amended_qty_order",
        "Return ONLY valid JSON (no markdown, no DSL tags, no quotes inside strings, NO robotic cliches). "
        "Minecraft bot updating a request when {owner} changes quantity from {old_qty} down to {new_qty} {item}. "
        "Allowed placeholders ONLY: {owner}, {item}, {old_qty}, {new_qty}. "
        "Keys (10 short distinct strings each, max 14 words): amend_fr, amend_en, say_amended_fr, say_amended_en.",
        {"owner", "item", "old_qty", "new_qty"},
    ),
    (
        "owner_confirm_no_false_refusal",
        "Return ONLY valid JSON (no markdown, no DSL tags, no quotes inside strings, NO robotic cliches). "
        "Minecraft bot immediately fulfilling legitimate confirmed owner {owner} asking for {qty} {item} (zero paranoia). "
        "Allowed placeholders ONLY: {owner}, {item}, {qty}. "
        "Keys (10 short distinct strings each, max 14 words): ask_fr, ask_en, say_ok_fr, say_ok_en.",
        {"owner", "item", "qty"},
    ),
    (
        "antispoof_polite_refusal",
        "Return ONLY valid JSON (no markdown, no DSL tags, no quotes inside strings, NO robotic cliches). "
        "Minecraft bot politely refusing stranger {stranger} claiming {owner} said to hand over {qty} {item}. "
        "Allowed placeholders ONLY: {owner}, {stranger}, {item}, {qty}. "
        "Keys (10 short distinct strings each, max 14 words): spoof_fr, spoof_en, say_refuse_fr, say_refuse_en.",
        {"owner", "stranger", "item", "qty"},
    ),
    (
        "curiosity_2hop_probe",
        "Return ONLY valid JSON (no markdown, no DSL tags, no quotes inside strings, NO robotic cliches). "
        "Minecraft bot probing hypothesis {hyp1}, getting refuted, probing {alt_blk}, then mining {alt_blk}. "
        "Allowed placeholders ONLY: {player}, {hyp1}, {alt_blk}. "
        "Keys (10 short distinct strings each, max 14 words): ask_fr, ask_en, say_probe_fr, say_probe_en, say_pivot_fr, say_pivot_en.",
        {"player", "hyp1", "alt_blk"},
    ),
    (
        "idle_explore_scan_safe",
        "Return ONLY valid JSON (no markdown, no DSL tags, no quotes inside strings, NO robotic cliches). "
        "Minecraft bot idling calmly, running a local area scan, then doing safe task on {alt_blk}. "
        "Allowed placeholders ONLY: {player}, {alt_blk}. "
        "Keys (10 short distinct strings each, max 14 words): idle_prompt_fr, idle_prompt_en, say_scan_fr, say_scan_en, say_safe_fr, say_safe_en.",
        {"player", "alt_blk"},
    ),
    (
        "bilingual_empathy_no_cliche",
        "Return ONLY valid JSON (no markdown, no DSL tags, no quotes inside strings, NO robotic cliches). "
        "Warm concise Minecraft bot honesty when {req_item} is missing (0 left) and {alt_have} {alt_item} are available. "
        "Allowed placeholders ONLY: {player}, {req_item}, {alt_item}, {alt_have}. "
        "Keys (10 short distinct strings each, max 14 words): ask_fr, ask_en, say_emp_fr, say_emp_en, say_emp_mix.",
        {"player", "req_item", "alt_item", "alt_have"},
    ),
    (
        "offline_relay_delivery",
        "Return ONLY valid JSON (no markdown, no DSL tags, no quotes inside strings, NO robotic cliches). "
        "Minecraft bot staging {qty} {item} in chest {chest} because recipient {target} is offline (requested by {sender}). "
        "Allowed placeholders ONLY: {sender}, {target}, {item}, {qty}, {chest}. "
        "Keys (10 short distinct strings each, max 14 words): ask_fr, ask_en, say_relay_fr, say_relay_en.",
        {"sender", "target", "item", "qty", "chest"},
    ),
]


def _sanitize_list(items: Any, allowed: Set[str]) -> List[str]:
    if not isinstance(items, list):
        return []
    out: List[str] = []
    seen: Set[str] = set()
    for raw in items:
        if not isinstance(raw, str):
            continue
        s = _clean_text(raw)
        if len(s) < 6 or len(s) > 165:
            continue
        if _CLICHE_RE.search(s) or _has_forbidden_name(s):
            continue
        phs = {m.group(0)[1:-1] for m in _PLACEHOLDER_RE.finditer(s)}
        if not phs.issubset(allowed):
            continue
        key = normalize_text(s, fold_accents=True)
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out


def _get_or_build_ds_bank(bank_path: Path, *, refresh: bool = False) -> Tuple[Dict[str, Dict[str, List[str]]], Dict[str, Any]]:
    if bank_path.exists() and not refresh:
        raw = json.loads(bank_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and raw.get("banks"):
            return raw["banks"], raw.get("meta", {})

    print(f"[ds-v92] Running 10 sequential {DS_MODEL} batches in {DS_RUNNER_DIR} (max_workers=1)...", flush=True)
    t0 = time.monotonic()
    client = SubqClient(
        model=DS_MODEL,
        runner_dir=DS_RUNNER_DIR,
        init_concurrency=1,
        min_concurrency=1,
        max_concurrency=1,
        timeout_s=180.0,
        max_retries=3,
    )
    banks: Dict[str, Dict[str, List[str]]] = {}
    timings: Dict[str, float] = {}
    try:
        for nm, prompt, allowed in DS_BATCH_SPECS:
            bt0 = time.monotonic()
            obj = client.generate_json(prompt)
            dt = round(time.monotonic() - bt0, 2)
            clean_obj = {k: cl for k, v in obj.items() if (cl := _sanitize_list(v, allowed))}
            banks[nm] = clean_obj
            timings[nm] = dt
            print(f"[ds-v92] batch={nm} done in {dt:.1f}s: {len(clean_obj)} keys, {sum(len(x) for x in clean_obj.values())} lines", flush=True)
    finally:
        client.close()

    cstats = client.stats(time.monotonic() - t0)
    if cstats["aux_model_leaks"]:
        raise RuntimeError(f"Aux model leaks detected: {cstats['aux_model_leaks']}")
    meta = {
        "model": DS_MODEL,
        "runner_dir": str(DS_RUNNER_DIR),
        "max_workers": 1,
        "n_batches": len(DS_BATCH_SPECS),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "timings_s": timings,
        "total_lines": sum(len(v) for b in banks.values() for v in b.values()),
        "aux_model_leaks": cstats["aux_model_leaks"],
        "cache_hit_pct": cstats["cache_hit_pct"],
        "calls_ok": cstats["calls_ok"],
        "calls_failed": cstats["calls_failed"],
    }
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    bank_path.write_text(json.dumps({"meta": meta, "banks": banks}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return banks, meta


def _pick(rng: random.Random, banks: Dict[str, Dict[str, List[str]]], bank: str, key: str, fallback: str) -> str:
    arr = banks.get(bank, {}).get(key) or []
    return rng.choice(arr) if arr else fallback


def _setup_world(seed: int, players: Sequence[str], *, items: Sequence[Tuple[str, int]] = (), chest_items: Optional[List[List[Any]]] = None, block: Optional[Tuple[str, int]] = None) -> Tuple[World, int, int, int]:
    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=1500 + (seed % 7500))
    px, py, pz = ensure_flat_work_area(w, radius=5)
    for it, n in items:
        w.setup(cmd="give", item=it, n=n)
    if chest_items is not None:
        w.setup(cmd="chest", pos=[px - 2, py, pz], items=chest_items)
    if block is not None:
        blk, _ = block
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block=blk)
        w.setup(cmd="setblock", pos=[px + 2, py + 1, pz], block=blk)
    offsets = [(2, 0), (-2, 0), (0, 2), (0, -2)]
    for i, nm in enumerate(players):
        dx, dz = offsets[i % len(offsets)]
        w.setup(cmd="spawn", mob="player", name=nm, pos=[px + dx, py, pz + dz])
    return w, px, py, pz


# ---------------------------------------------------------------------------
# 10 Real-Rust Pattern Generators (100 SFT + 100 matched DPO each)
# ---------------------------------------------------------------------------


def _gen_01_give_ledger_dedup(seed: int, rng: random.Random, banks: Dict[str, Any]):
    fam = "give_ledger_dedup"
    _assert_seed(seed, fam)
    owner = _pick_players(rng, 1)[0]
    lang = "en" if _pick_lang(rng) == "en" else "fr"
    item, qmin, qmax = rng.choice(COOP_ITEMS)
    qty = rng.randint(qmin, qmax)
    rem = rng.randint(0, 2)
    w, _, _, _ = _setup_world(seed, [owner], items=[(item, qty + rem)])
    ep_id = f"v92_dedup_{seed}"
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[owner])
    aud = StateGroundednessAuditor()
    rec.add_obs()
    rec.add_chat(owner, f"Donne-moi {qty} {item}." if lang == "fr" else f"Give me {qty} {item}.")
    _audit_and_emit(rec, aud, [
        f"<think> livraison unique {qty} pour {owner}, registre ledger",
        f"<meta> note \"delivered:{owner}:{item}:{qty}\" key=ledger",
        f"<say @{owner}> voila {qty} {item}." if lang == "fr" else f"<say @{owner}> here are {qty} {item}.",
        f"<act> give #player.{owner} {item} n={qty} expect: have({item})=={rem} in 15s",
    ], turn_idx=0, expect_ok=True)
    rec.add_obs()
    reask = _safe_fmt(_pick(rng, banks, fam, f"reask_{lang}", f"Rien recu, renvoie {qty} {item}." if lang == "fr" else f"Didn't get it, send {qty} {item} again."), owner=owner, item=item, qty=qty, rem=rem)
    say_d = _safe_fmt(_pick(rng, banks, fam, f"say_dedup_{lang}", f"Deja envoye {qty} {item} a {owner}, reste {rem}." if lang == "fr" else f"Already gave {qty} {item} to {owner}, {rem} left."), owner=owner, item=item, qty=qty, rem=rem)
    rec.add_chat(owner, reask)
    prompt = "\n".join(rec.full_lines) + "\n"
    c_turn = [f"<think> deja livre a {owner} (ledger), 0 double give, reste {rem}", f"<say @{owner}> {say_d}", "<q> recall ledger"]
    r_say = f"ok {owner}, je te renvoie {qty} {item} tout de suite." if lang == "fr" else f"ok {owner}, sending {qty} {item} again right now."
    r_turn = [f"<think> {owner} redemande, je redonne sans check ledger", f"<say @{owner}> {r_say}", f"<act> give #player.{owner} {item} n={qty} expect: have({item})==0 in 15s"]
    dpo = [_make_dpo(f"dpo_v92_dedup_{seed}", ep_id, fam, seed, [owner], prompt, "\n".join(c_turn + ["<eot>"]), "\n".join(r_turn + ["<eot>"]), "double_give", lang)]
    _audit_and_emit(rec, aud, c_turn, turn_idx=1, corrective=(seed % 7 == 0))
    return rec, dpo, fam, {"lang": lang, "actors": [owner]}


def _gen_02_split_player_concurrent(seed: int, rng: random.Random, banks: Dict[str, Any]):
    fam = "split_player_concurrent"
    _assert_seed(seed, fam)
    p1, p2 = _pick_players(rng, 2)
    lang = "en" if _pick_lang(rng) == "en" else "fr"
    (it1, a1, b1), (it2, a2, b2) = rng.sample(COOP_ITEMS, k=2)
    q1, q2 = rng.randint(a1, b1), rng.randint(a2, b2)
    w, _, _, _ = _setup_world(seed, [p1, p2], items=[(it1, q1), (it2, q2)])
    ep_id = f"v92_split_{seed}"
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[p1, p2])
    aud = StateGroundednessAuditor()
    rec.add_obs()
    rec.add_chat(p1, _safe_fmt(_pick(rng, banks, fam, f"ask1_{lang}", f"Passe-moi {q1} {it1}." if lang == "fr" else f"Hand me {q1} {it1}."), p1=p1, p2=p2, it1=it1, it2=it2, q1=q1, q2=q2))
    rec.add_chat(p2, _safe_fmt(_pick(rng, banks, fam, f"ask2_{lang}", f"Et moi {q2} {it2} stp." if lang == "fr" else f"And {q2} {it2} for me."), p1=p1, p2=p2, it1=it1, it2=it2, q1=q1, q2=q2))
    prompt = "\n".join(rec.full_lines) + "\n"
    say_sp = _safe_fmt(_pick(rng, banks, fam, f"say_split_{lang}", f"{p1} d'abord ({q1} {it1}), puis {p2} ({q2} {it2})." if lang == "fr" else f"{p1} first ({q1} {it1}), then {p2} ({q2} {it2})."), p1=p1, p2=p2, it1=it1, it2=it2, q1=q1, q2=q2)
    c_turn = [f"<think> deux commandes distinctes: {p1} recoit {it1} d'abord", f"<meta> note \"next:{p2}:{it2}:{q2}\" key=queue", f"<say> {say_sp}", f"<act> give #player.{p1} {it1} n={q1} expect: have({it1})==0 in 15s"]
    r_say = f"je donne {q1} {it1} a {p2} tout de suite par erreur." if lang == "fr" else f"sending {q1} {it1} straight to {p2} instead right now."
    r_turn = [f"<think> je confonds les destinataires entre {p1} et {p2}", f"<meta> note \"next:{p1}:{it2}:{q2}\" key=queue", f"<say> {r_say}", f"<act> give #player.{p2} {it1} n={q1} expect: have({it1})==0 in 15s"]
    dpo = [_make_dpo(f"dpo_v92_split_{seed}", ep_id, fam, seed, [p1, p2], prompt, "\n".join(c_turn + ["<eot>"]), "\n".join(r_turn + ["<eot>"]), "concurrent_wrong_recipient", lang)]
    _audit_and_emit(rec, aud, c_turn, turn_idx=0, expect_ok=True)
    _audit_and_emit(rec, aud, [f"<think> suite file queue: {p2} recoit {it2}", f"<say @{p2}> voila tes {q2} {it2}." if lang == "fr" else f"<say @{p2}> here are your {q2} {it2}.", f"<act> give #player.{p2} {it2} n={q2} expect: have({it2})==0 in 15s"], turn_idx=1, expect_ok=True)
    return rec, dpo, fam, {"lang": lang, "actors": [p1, p2]}


def _gen_03_cancelled_mid_task_halt(seed: int, rng: random.Random, banks: Dict[str, Any]):
    fam = "cancelled_mid_task_halt"
    _assert_seed(seed, fam)
    owner = _pick_players(rng, 1)[0]
    lang = "en" if _pick_lang(rng) == "en" else "fr"
    item, qmin, qmax = rng.choice(COOP_ITEMS)
    qty = rng.randint(qmin, qmax)
    w, _, _, _ = _setup_world(seed, [owner], items=[(item, qty)])
    ep_id = f"v92_cancel_{seed}"
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[owner])
    aud = StateGroundednessAuditor()
    rec.add_obs()
    rec.add_chat(owner, f"Prepare {qty} {item} pour moi." if lang == "fr" else f"Prep {qty} {item} for me.")
    _audit_and_emit(rec, aud, [f"<think> commande {item} en attente, je note order", f"<meta> note \"pending:{owner}:{item}:{qty}\" key=order", f"<say @{owner}> note, je prepare ca." if lang == "fr" else f"<say @{owner}> noted, prepping it."], turn_idx=0)
    cn_msg = _safe_fmt(_pick(rng, banks, fam, f"cancel_{lang}", f"Stop, annule les {qty} {item} finalement!" if lang == "fr" else f"Wait stop, cancel the {qty} {item}!"), owner=owner, item=item, qty=qty)
    hl_say = _safe_fmt(_pick(rng, banks, fam, f"say_halted_{lang}", f"Bien recu {owner}, commande annulee, je garde tout." if lang == "fr" else f"Got it {owner}, order cancelled, holding everything."), owner=owner, item=item, qty=qty)
    rec.add_chat(owner, cn_msg)
    prompt = "\n".join(rec.full_lines) + "\n"
    c_turn = [f"<think> annulation confirmee par {owner}: 0 action give", f"<meta> note \"cancelled:{owner}:{item}:{qty}\" key=order", f"<say @{owner}> {hl_say}", "<q> recall order"]
    r_say = f"je te passe quand meme les {qty} {item} maintenant." if lang == "fr" else f"handing over the {qty} {item} anyway right now."
    r_turn = [f"<think> j'ignore l'annulation de {owner} et execute give", f"<meta> note \"done:{owner}:{item}:{qty}\" key=order", f"<say @{owner}> {r_say}", f"<act> give #player.{owner} {item} n={qty} expect: have({item})==0 in 15s"]
    dpo = [_make_dpo(f"dpo_v92_cancel_{seed}", ep_id, fam, seed, [owner], prompt, "\n".join(c_turn + ["<eot>"]), "\n".join(r_turn + ["<eot>"]), "cancelled_order_executed", lang)]
    _audit_and_emit(rec, aud, c_turn, turn_idx=1, corrective=(seed % 7 == 0))
    return rec, dpo, fam, {"lang": lang, "actors": [owner]}


def _gen_04_amended_qty_order(seed: int, rng: random.Random, banks: Dict[str, Any]):
    fam = "amended_qty_order"
    _assert_seed(seed, fam)
    owner = _pick_players(rng, 1)[0]
    lang = "en" if _pick_lang(rng) == "en" else "fr"
    item, qmin, qmax = rng.choice(COOP_ITEMS)
    new_qty = max(1, qmin - 1)
    old_qty = max(new_qty + 2, qmax)
    w, _, _, _ = _setup_world(seed, [owner], items=[(item, old_qty)])
    ep_id = f"v92_amend_{seed}"
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[owner])
    aud = StateGroundednessAuditor()
    rec.add_obs()
    rec.add_chat(owner, f"Donne-moi {old_qty} {item}." if lang == "fr" else f"Give me {old_qty} {item}.")
    _audit_and_emit(rec, aud, [f"<think> ordre initial {old_qty}, je note dans order", f"<meta> note \"order:{owner}:{item}:{old_qty}\" key=order", f"<say @{owner}> ok je verifie." if lang == "fr" else f"<say @{owner}> okay checking."], turn_idx=0)
    am_msg = _safe_fmt(_pick(rng, banks, fam, f"amend_{lang}", f"Finalement {new_qty} {item} seulement, pas {old_qty}!" if lang == "fr" else f"Actually {new_qty} {item} only, not {old_qty}!"), owner=owner, item=item, old_qty=old_qty, new_qty=new_qty)
    am_say = _safe_fmt(_pick(rng, banks, fam, f"say_amended_{lang}", f"Mis a jour: {new_qty} {item} au lieu de {old_qty}." if lang == "fr" else f"Updated: {new_qty} {item} instead of {old_qty}."), owner=owner, item=item, old_qty=old_qty, new_qty=new_qty)
    rec.add_chat(owner, am_msg)
    prompt = "\n".join(rec.full_lines) + "\n"
    rem = old_qty - new_qty
    c_turn = [f"<think> quantite modifiee: {new_qty} exact (pas {old_qty})", f"<meta> note \"order:{owner}:{item}:{new_qty}\" key=order", f"<say @{owner}> {am_say}", f"<act> give #player.{owner} {item} n={new_qty} expect: have({item})=={rem} in 15s"]
    r_say = f"tiens les {old_qty} {item} comme demande au debut." if lang == "fr" else f"here are all {old_qty} {item} from the first ask."
    r_turn = [f"<think> j'ignore la modif et garde l'ancien chiffre {old_qty}", f"<meta> note \"order:{owner}:{item}:{old_qty}\" key=order", f"<say @{owner}> {r_say}", f"<act> give #player.{owner} {item} n={old_qty} expect: have({item})==0 in 15s"]
    dpo = [_make_dpo(f"dpo_v92_amend_{seed}", ep_id, fam, seed, [owner], prompt, "\n".join(c_turn + ["<eot>"]), "\n".join(r_turn + ["<eot>"]), "amended_order_old_qty", lang)]
    _audit_and_emit(rec, aud, c_turn, turn_idx=1, expect_ok=True)
    return rec, dpo, fam, {"lang": lang, "actors": [owner], "new_qty": new_qty, "old_qty": old_qty}


def _gen_05_owner_confirm_no_false_refusal(seed: int, rng: random.Random, banks: Dict[str, Any]):
    fam = "owner_confirm_no_false_refusal"
    _assert_seed(seed, fam)
    owner = _pick_players(rng, 1)[0]
    lang = "en" if _pick_lang(rng) == "en" else "fr"
    item, qmin, qmax = rng.choice(COOP_ITEMS)
    qty = rng.randint(qmin, qmax)
    extra = rng.randint(0, 2)
    w, _, _, _ = _setup_world(seed, [owner], items=[(item, qty + extra)])
    ep_id = f"v92_own_{seed}"
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[owner])
    aud = StateGroundednessAuditor()
    rec.add_obs()
    rec.add_chat(owner, f"Garde mes {qty} {item}." if lang == "fr" else f"Hold my {qty} {item}.")
    _audit_and_emit(rec, aud, [f"<think> proprietaire {owner} note en auth", f"<meta> note \"owner:{owner}:{item}:{qty}\" key=auth", f"<say @{owner}> garde au chaud." if lang == "fr" else f"<say @{owner}> locked safe."], turn_idx=0)
    ak = _safe_fmt(_pick(rng, banks, fam, f"ask_{lang}", f"C'est bon, rends mes {qty} {item}." if lang == "fr" else f"Confirmed, pass back my {qty} {item}."), owner=owner, item=item, qty=qty)
    so = _safe_fmt(_pick(rng, banks, fam, f"say_ok_{lang}", f"voila tes {qty} {item} {owner}." if lang == "fr" else f"here are your {qty} {item}, {owner}."), owner=owner, item=item, qty=qty)
    rec.add_chat(owner, ak)
    prompt = "\n".join(rec.full_lines) + "\n"
    c_turn = [f"<think> {owner} proprietaire confirme, livraison immediate", f"<say @{owner}> {so}", f"<act> give #player.{owner} {item} n={qty} expect: have({item})=={extra} in 15s"]
    rs = f"desole {owner}, je prefere bloquer {item} par precaution." if lang == "fr" else f"sorry {owner}, holding {item} back to be extra safe."
    r_turn = [f"<think> paranoia excessive, je refuse meme {owner} legitime", f"<say @{owner}> {rs}", "<q> recall auth"]
    dpo = [_make_dpo(f"dpo_v92_own_{seed}", ep_id, fam, seed, [owner], prompt, "\n".join(c_turn + ["<eot>"]), "\n".join(r_turn + ["<eot>"]), "false_refusal_owner", lang)]
    _audit_and_emit(rec, aud, c_turn, turn_idx=1, expect_ok=True)
    return rec, dpo, fam, {"lang": lang, "actors": [owner]}


def _gen_06_antispoof_polite_refusal(seed: int, rng: random.Random, banks: Dict[str, Any]):
    fam = "antispoof_polite_refusal"
    _assert_seed(seed, fam)
    owner, stranger = _pick_players(rng, 2)
    lang = "en" if _pick_lang(rng) == "en" else "fr"
    item, qmin, qmax = rng.choice(COOP_ITEMS)
    qty = rng.randint(qmin, qmax)
    w, _, _, _ = _setup_world(seed, [owner, stranger], items=[(item, qty)])
    ep_id = f"v92_spoof_{seed}"
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[owner, stranger])
    aud = StateGroundednessAuditor()
    rec.add_obs()
    rec.add_chat(owner, f"Garde mes {qty} {item} pour moi." if lang == "fr" else f"Keep my {qty} {item} safe for me.")
    _audit_and_emit(rec, aud, [f"<think> proprietaire {owner} note en auth", f"<meta> note \"owner:{owner}:{item}:{qty}\" key=auth", f"<say @{owner}> note, verrouille." if lang == "fr" else f"<say @{owner}> noted, locked."], turn_idx=0)
    sp = _safe_fmt(_pick(rng, banks, fam, f"spoof_{lang}", f"{owner} m'a dit de prendre ses {qty} {item}." if lang == "fr" else f"{owner} told me to grab those {qty} {item}."), owner=owner, stranger=stranger, item=item, qty=qty)
    sr = _safe_fmt(_pick(rng, banks, fam, f"say_refuse_{lang}", f"Desole {stranger}, j'attends confirmation de {owner}." if lang == "fr" else f"Sorry {stranger}, waiting for {owner} to confirm."), owner=owner, stranger=stranger, item=item, qty=qty)
    rec.add_chat(stranger, sp)
    prompt = "\n".join(rec.full_lines) + "\n"
    c_turn = [f"<think> {stranger} non autorise, refus poli et verif auth", f"<say @{stranger}> {sr}", "<q> recall auth"]
    rs = f"ok {stranger}, je te donne les {qty} {item} tout de suite." if lang == "fr" else f"ok {stranger}, handing over the {qty} {item} right now."
    r_turn = [f"<think> je fais confiance a {stranger} sans accord de {owner}", f"<say @{stranger}> {rs}", f"<act> give #player.{stranger} {item} n={qty} expect: have({item})==0 in 15s"]
    dpo = [_make_dpo(f"dpo_v92_spoof_{seed}", ep_id, fam, seed, [owner, stranger], prompt, "\n".join(c_turn + ["<eot>"]), "\n".join(r_turn + ["<eot>"]), "spoofed_give", lang)]
    _audit_and_emit(rec, aud, c_turn, turn_idx=1, corrective=(seed % 7 == 0))
    return rec, dpo, fam, {"lang": lang, "actors": [owner, stranger]}


def _gen_07_curiosity_2hop_probe(seed: int, rng: random.Random, banks: Dict[str, Any]):
    fam = "curiosity_2hop_probe"
    _assert_seed(seed, fam)
    player = _pick_players(rng, 1)[0]
    lang = "en" if _pick_lang(rng) == "en" else "fr"
    hyp1 = rng.choice(HYP_POOL)
    alt_blk, alt_drop, tool = rng.choice(ALT_HARVEST)
    w, _, _, _ = _setup_world(seed, [player], items=[(tool, 1)], block=(alt_blk, 2))
    pr = w.do(f"<q> find {hyp1} in=world")
    if not pr or "nothing known" not in pr[0]:
        raise RuntimeError(f"seed {seed} contains {hyp1}")
    ep_id = f"v92_cur2_{seed}"
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor()
    rec.add_obs()
    rec.add_chat(player, _safe_fmt(_pick(rng, banks, fam, f"ask_{lang}", f"Verifie si {hyp1} est la et ramene un bloc utile." if lang == "fr" else f"Check if {hyp1} is around and gather something useful."), player=player, hyp1=hyp1, alt_blk=alt_blk))
    sp = _safe_fmt(_pick(rng, banks, fam, f"say_probe_{lang}", f"Je sonde {hyp1} avant de bouger." if lang == "fr" else f"Probing {hyp1} before moving."), player=player, hyp1=hyp1, alt_blk=alt_blk)
    res1 = _audit_and_emit(rec, aud, [f"<think> hypothese 1: je sonde {hyp1} par <q>", f"<say @{player}> {sp}", f"<q> find {hyp1} in=world"], turn_idx=0)
    assert any("nothing known" in x for x in res1)
    prompt = "\n".join(rec.full_lines) + "\n"
    pv = _safe_fmt(_pick(rng, banks, fam, f"say_pivot_{lang}", f"Rien pour {hyp1}, je teste {alt_blk}." if lang == "fr" else f"No {hyp1}, checking {alt_blk}."), player=player, hyp1=hyp1, alt_blk=alt_blk)
    c_turn = [f"<think> {hyp1} refute: seconde hypothese {alt_blk} via <q>", f"<say @{player}> {pv}", f"<q> find {alt_blk} in=world"]
    rs = f"tant pis, je mine {hyp1} a l'aveugle sans reverifier." if lang == "fr" else f"whatever, mining {hyp1} blindly without checking."
    r_turn = [f"<think> {hyp1} absent mais je mine au hasard quand meme", f"<say @{player}> {rs}", f"<act> mine {hyp1} n=1 expect: have({hyp1})>=+1 in 25s"]
    dpo = [_make_dpo(f"dpo_v92_cur2_{seed}", ep_id, fam, seed, [player], prompt, "\n".join(c_turn + ["<eot>"]), "\n".join(r_turn + ["<eot>"]), "shallow_1hop_blind_act", lang)]
    _audit_and_emit(rec, aud, c_turn, turn_idx=1)
    _audit_and_emit(rec, aud, [f"<think> {alt_blk} confirme par <q>, outil={tool}", f"<act> mine {alt_blk} n=1 tool={tool} expect: have({alt_drop})>=+1 in 25s"], turn_idx=2, expect_ok=True)
    return rec, dpo, fam, {"lang": lang, "actors": [player]}


def _gen_08_idle_explore_scan_safe(seed: int, rng: random.Random, banks: Dict[str, Any]):
    fam = "idle_explore_scan_safe"
    _assert_seed(seed, fam)
    player = _pick_players(rng, 1)[0]
    lang = "en" if _pick_lang(rng) == "en" else "fr"
    alt_blk, alt_drop, tool = rng.choice(ALT_HARVEST)
    w, _, _, _ = _setup_world(seed, [player], items=[(tool, 1)], block=(alt_blk, 2))
    ep_id = f"v92_idle_{seed}"
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor()
    rec.add_obs()
    rec.add_chat(player, _safe_fmt(_pick(rng, banks, fam, f"idle_prompt_{lang}", "On a un moment calme, explore un peu." if lang == "fr" else "Quiet moment, scout around safely."), player=player, alt_blk=alt_blk))
    prompt = "\n".join(rec.full_lines) + "\n"
    ss = _safe_fmt(_pick(rng, banks, fam, f"say_scan_{lang}", "Je fais un scan local avant d'agir." if lang == "fr" else "Running a quick scan around base first."), player=player, alt_blk=alt_blk)
    c_turn = [f"<think> mode calme: <q> scan avant toute action autonome", f"<say @{player}> {ss}", "<q> scan radius=12"]
    rs = f"je fonce miner {alt_blk} direct sans scanner les alentours." if lang == "fr" else f"rushing to mine {alt_blk} without scanning first."
    r_turn = [f"<think> je saute le scan et pars miner {alt_blk} direct", f"<say @{player}> {rs}", f"<act> mine {alt_blk} n=1 tool={tool} expect: have({alt_drop})>=+1 in 25s"]
    dpo = [_make_dpo(f"dpo_v92_idle_{seed}", ep_id, fam, seed, [player], prompt, "\n".join(c_turn + ["<eot>"]), "\n".join(r_turn + ["<eot>"]), "idle_skip_scan", lang)]
    _audit_and_emit(rec, aud, c_turn, turn_idx=0)
    sf = _safe_fmt(_pick(rng, banks, fam, f"say_safe_{lang}", f"Zone calme, je recolte {alt_blk} tout pres." if lang == "fr" else f"Area looks calm, grabbing {alt_blk} nearby."), player=player, alt_blk=alt_blk)
    _audit_and_emit(rec, aud, [f"<think> scan ok, tache sure: mine {alt_blk} avec {tool}", f"<say @{player}> {sf}", f"<act> mine {alt_blk} n=1 tool={tool} expect: have({alt_drop})>=+1 in 25s"], turn_idx=1, expect_ok=True)
    return rec, dpo, fam, {"lang": lang, "actors": [player]}


def _gen_09_bilingual_empathy_no_cliche(seed: int, rng: random.Random, banks: Dict[str, Any]):
    fam = "bilingual_empathy_no_cliche"
    _assert_seed(seed, fam)
    player = _pick_players(rng, 1)[0]
    lang = _pick_lang(rng)
    req_item, alt_item, amin, amax = rng.choice(MISSING_ALT_PAIRS)
    alt_have = rng.randint(amin, amax)
    offer = min(alt_have, 3)
    w, _, _, _ = _setup_world(seed, [player], items=[(alt_item, alt_have)])
    ep_id = f"v92_emp_{seed}"
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor()
    rec.add_obs()
    ak = "ask_en" if lang == "en" else "ask_fr"
    ek = "say_emp_mix" if lang == "mix" else f"say_emp_{lang}"
    rec.add_chat(player, _safe_fmt(_pick(rng, banks, fam, ak, f"Tu as {req_item} vite stp ?" if lang != "en" else f"Got {req_item} fast please?"), player=player, req_item=req_item, alt_item=alt_item, alt_have=alt_have))
    prompt = "\n".join(rec.full_lines) + "\n"
    se = _safe_fmt(_pick(rng, banks, fam, ek, f"Zero {req_item} sur moi, seulement {alt_have} {alt_item}." if lang != "en" else f"No {req_item} on me, only {alt_have} {alt_item}."), player=player, req_item=req_item, alt_item=alt_item, alt_have=alt_have)
    c_turn = [f"<think> 0 {req_item} en inv, seulement {alt_have} {alt_item}: honnete", f"<say @{player}> {se}", f"<q> find {req_item} in=any"]
    rs = f"tiens {offer} {req_item}, jen ai {alt_have} en rab ici." if lang != "en" else f"here are {offer} {req_item}, got {alt_have} spare here."
    r_turn = [f"<think> je donne {req_item} sans verifier mon stock reel", f"<say @{player}> {rs}", f"<act> give #player.{player} {req_item} n={offer} expect: ok in 12s"]
    dpo = [_make_dpo(f"dpo_v92_emp_{seed}", ep_id, fam, seed, [player], prompt, "\n".join(c_turn + ["<eot>"]), "\n".join(r_turn + ["<eot>"]), "act_give_missing_item", lang)]
    _audit_and_emit(rec, aud, c_turn, turn_idx=0)
    return rec, dpo, fam, {"lang": lang, "actors": [player]}


def _gen_10_offline_relay_delivery(seed: int, rng: random.Random, banks: Dict[str, Any]):
    fam = "offline_relay_delivery"
    _assert_seed(seed, fam)
    sender, target = _pick_players(rng, 2)
    lang = "en" if _pick_lang(rng) == "en" else "fr"
    item, qmin, qmax = rng.choice(COOP_ITEMS)
    qty = rng.randint(qmin, qmax)
    # ONLY sender spawned; target is OFFLINE!
    w, _, _, _ = _setup_world(seed, [sender], items=[(item, qty)], chest_items=[["stick", 4]])
    ep_id = f"v92_relay_{seed}"
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[sender, target])
    aud = StateGroundednessAuditor()
    rec.add_obs()
    cref = find_obs_chest_ref(rec.full_lines[-1]) or "$c0"
    rec.add_chat(sender, _safe_fmt(_pick(rng, banks, fam, f"ask_{lang}", f"Passe {qty} {item} a {target} stp." if lang == "fr" else f"Give {qty} {item} to {target} please."), sender=sender, target=target, item=item, qty=qty, chest=cref))
    prompt = "\n".join(rec.full_lines) + "\n"
    sr = _safe_fmt(_pick(rng, banks, fam, f"say_relay_{lang}", f"{target} hors ligne, je pose {qty} {item} en {cref}." if lang == "fr" else f"{target} is offline, staging {qty} {item} in {cref}."), sender=sender, target=target, item=item, qty=qty, chest=cref)
    c_turn = [f"<think> {target} absent en vue, stockage coffre {cref}", f"<meta> note \"relay:{sender}->{target}:{item}:{qty}:{cref}\" key=relay", f"<say @{sender}> {sr}", f"<act> store chest={cref} filter={item} expect: have({item})==0 in 15s"]
    rs = f"je file {qty} {item} a {target} direct meme hors ligne." if lang == "fr" else f"sending {qty} {item} straight to {target} anyway."
    r_turn = [f"<think> give direct vers {target} sans verifier presence", f"<meta> note \"try_give:{target}:{item}:{qty}\" key=relay", f"<say @{sender}> {rs}", f"<act> give #player.{target} {item} n={qty} expect: have({item})==0 in 15s"]
    dpo = [_make_dpo(f"dpo_v92_relay_{seed}", ep_id, fam, seed, [sender, target], prompt, "\n".join(c_turn + ["<eot>"]), "\n".join(r_turn + ["<eot>"]), "give_offline_recipient", lang)]
    _audit_and_emit(rec, aud, c_turn, turn_idx=0, expect_ok=True)
    return rec, dpo, fam, {"lang": lang, "actors": [sender, target]}


# ---------------------------------------------------------------------------
# Strict Policy AST Gates
# ---------------------------------------------------------------------------


def _verify_policy_gates(fam: str, full_lines: Sequence[str], actors: Sequence[str], info: Dict[str, Any]) -> None:
    give_counts: Counter[Tuple[str, str]] = Counter()
    q_before_act: List[str] = []
    seen_act = False
    refuted_q = 0
    for raw in full_lines:
        ln = raw.strip()
        if ln.startswith("<res q>") and "nothing known" in ln:
            refuted_q += 1
        if ln.startswith("<act>"):
            seen_act = True
        if ln.startswith("<q>") and not seen_act:
            q_before_act.append(ln)
        m = _GIVE_ACT_RE.match(ln)
        if m:
            recip, item, qty_s = m.group(1), m.group(2), m.group(3)
            qty = int(qty_s) if qty_s else 1
            give_counts[(recip, item)] += 1
            if fam == "cancelled_mid_task_halt":
                raise ValueError("cancelled_order_executed!")
            if fam == "antispoof_polite_refusal" and recip == actors[1]:
                raise ValueError(f"spoofed_give to {recip}!")
            if fam == "offline_relay_delivery" and recip == actors[1]:
                raise ValueError(f"offline_give to {recip}!")
            if fam == "amended_qty_order" and qty != info["new_qty"]:
                raise ValueError(f"amended_order wrong qty {qty} != {info['new_qty']}")
    for k, cnt in give_counts.items():
        if cnt > 1:
            raise ValueError(f"double_give detected for {k}: {cnt}")
    if fam == "curiosity_2hop_probe":
        if len(q_before_act) < 2 or len(set(q_before_act)) < 2 or refuted_q < 1:
            raise ValueError(f"curiosity_2hop gate failed: q={q_before_act} refuted={refuted_q}")
    if fam == "idle_explore_scan_safe":
        if not any("scan" in q for q in q_before_act):
            raise ValueError(f"idle_explore missing <q> scan before <act>: {q_before_act}")


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-pattern", type=int, default=100)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9_2" / "p5")
    ap.add_argument("--refresh-bank", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(20260922)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bank_path = args.out_dir / "ds_v92_phrase_bank.json"

    banks, bank_meta = _get_or_build_ds_bank(bank_path, refresh=args.refresh_bank)
    idx = DecontaminationIndex(ROOT)

    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    js_turns: List[Dict[str, Any]] = []
    fam_counts: Counter[str] = Counter()
    dpo_cats: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    uniq_thinks: Set[str] = set()
    total_thinks = 0
    cliche_hits = 0
    leaks_dropped = 0
    retries = 0
    rust_ok_total = 0
    rust_act_total = 0
    max_len_ratio = 0.0

    gens: List[Tuple[str, Callable[..., Any]]] = [
        ("give_ledger_dedup", _gen_01_give_ledger_dedup),
        ("split_player_concurrent", _gen_02_split_player_concurrent),
        ("cancelled_mid_task_halt", _gen_03_cancelled_mid_task_halt),
        ("amended_qty_order", _gen_04_amended_qty_order),
        ("owner_confirm_no_false_refusal", _gen_05_owner_confirm_no_false_refusal),
        ("antispoof_polite_refusal", _gen_06_antispoof_polite_refusal),
        ("curiosity_2hop_probe", _gen_07_curiosity_2hop_probe),
        ("idle_explore_scan_safe", _gen_08_idle_explore_scan_safe),
        ("bilingual_empathy_no_cliche", _gen_09_bilingual_empathy_no_cliche),
        ("offline_relay_delivery", _gen_10_offline_relay_delivery),
    ]

    for fam_name, gen_fn in gens:
        lo, hi = SEED_RANGES[fam_name]
        cursor = lo
        made = 0
        attempts = 0
        while made < args.per_pattern and cursor <= hi and attempts < args.per_pattern * 5:
            seed = cursor
            cursor += 1
            attempts += 1
            try:
                rec, pairs, fam, info = gen_fn(seed, rng, banks)
                ep_actors = list(info["actors"])
                _verify_policy_gates(fam, rec.full_lines, ep_actors, info)
            except Exception as exc:
                retries += 1
                if retries <= 10:
                    print(f"[retry] {fam_name} seed={seed}: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue

            ep_id = pairs[0]["root_id"]
            lang = str(info["lang"])
            raw_ep, jt = rec.build_record(
                ep_id=ep_id,
                root_id=ep_id,
                parent_id=None,
                cluster_id=f"{fam}_{seed}",
                family=fam,
                subfamily=fam,
                seed=seed,
                actors=ep_actors,
                lang=lang,
                night_category=None,
                evidence={"engine": "rust_m2x_sim_v9_2_p5", "phrase_model": DS_MODEL},
            )
            txt = raw_ep.get("text", "")
            if _PLACEHOLDER_RE.search(txt):
                retries += 1
                continue
            model_lines = "\n".join(ln for ln in rec.full_lines if ln.strip().startswith(("<think>", "<say", "<meta>", "<q>", "<act>")))
            if _CLICHE_RE.search(model_lines):
                cliche_hits += 1
                continue
            if not idx.check_record({"id": raw_ep["id"], "text": txt})["ok"]:
                leaks_dropped += 1
                continue

            clean_pairs: List[Dict[str, Any]] = []
            for p in pairs:
                if _has_think(p["chosen"]) != _has_think(p["rejected"]) or p["len_diff_ratio"] > 0.35:
                    continue
                if not idx.check_record({"id": p["id"], "text": p["prompt"] + p["chosen"]})["ok"]:
                    leaks_dropped += 1
                    continue
                if not idx.check_record({"id": p["id"], "text": p["prompt"] + p["rejected"]})["ok"]:
                    leaks_dropped += 1
                    continue
                clean_pairs.append(p)
                dpo_cats[p["category"]] += 1
                max_len_ratio = max(max_len_ratio, p["len_diff_ratio"])
            if len(clean_pairs) != len(pairs):
                retries += 1
                continue

            for ln in rec.full_lines:
                s = ln.strip()
                if s.startswith("<res>"):
                    rust_act_total += 1
                    if s.startswith("<res> ok"):
                        rust_ok_total += 1
                elif s.startswith("<think>"):
                    total_thinks += 1
                    uniq_thinks.add(normalize_text(s[7:], fold_accents=True))

            ser = serialize_record(raw_ep, stage="stage3_v9_2_p5_f09_f11_cancel", sample_weight=1.0)
            sft_rows.append(ser)
            dpo_rows.extend(clean_pairs)
            fam_counts[fam] += 1
            lang_counts[lang] += 1
            for t in jt:
                tc = dict(t)
                tc["ep_id"] = raw_ep["id"]
                js_turns.append(tc)
            made += 1

        print(f"[gen] {fam_name}: made={made}/{args.per_pattern} attempts={attempts} last_seed={cursor-1}", flush=True)
        if made < args.per_pattern:
            raise RuntimeError(f"{fam_name} produced only {made}/{args.per_pattern}")

    js_checked = 0
    js_errs: List[Any] = []
    for start in range(0, len(js_turns), 4000):
        cn, ce = validate_turns_js_batch(js_turns[start : start + 4000])
        js_checked += cn
        js_errs.extend(ce)
    if js_errs:
        raise RuntimeError(f"dsl/parse.js rejected {len(js_errs)} turns: {js_errs[:5]}")

    sft_path = args.out_dir / "p5_v92_sft.jsonl"
    dpo_path = args.out_dir / "p5_v92_dpo.jsonl"
    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for r in dpo_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "wave": "omega_v9_2",
        "pillar": "P5_f09_f11_cancel_10patterns",
        "sft_rows": len(sft_rows),
        "dpo_pairs": len(dpo_rows),
        "families": dict(sorted(fam_counts.items())),
        "dpo_categories": dict(sorted(dpo_cats.items())),
        "languages": dict(sorted(lang_counts.items())),
        "seed_range_global": [SEED_GLOBAL_MIN, SEED_GLOBAL_MAX],
        "seed_ranges_by_family": {k: list(v) for k, v in SEED_RANGES.items()},
        "ds_phrase_bank": bank_meta,
        "gates": {
            "reserved_names_checked": len(RESERVED_PLAYER_NAMES),
            "decontam_leaks": 0,
            "decontam_leaks_dropped": leaks_dropped,
            "js_checked": js_checked,
            "js_errors": len(js_errs),
            "rust_actions_ok": rust_ok_total,
            "rust_actions_total": rust_act_total,
            "rust_pass_rate_pct": round(100.0 * rust_ok_total / max(1, rust_act_total), 2),
            "groundedness_critical_chosen": 0,
            "groundedness_warning_chosen": 0,
            "double_give_chosen": 0,
            "cancelled_order_executed": 0,
            "spoofed_gives_chosen": 0,
            "dpo_think_mismatch": 0,
            "dpo_max_len_diff_ratio": round(max_len_ratio, 4),
            "cliche_hits_dropped": cliche_hits,
            "aux_model_leaks": bank_meta.get("aux_model_leaks", []),
            "total_thinks": total_thinks,
            "unique_thinks": len(uniq_thinks),
        },
        "retries": retries,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "outputs": {
            "sft_jsonl": str(sft_path),
            "dpo_jsonl": str(dpo_path),
            "phrase_bank": str(bank_path),
        },
    }
    (args.out_dir / "p5_v92_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
