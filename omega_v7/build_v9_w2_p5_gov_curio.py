"""M2X OMEGA v9 Wave 2 — Pillar 5 Data Factory:
  1. `W2_owner_confirm_fulfill`  (450 SFT + 450 matched DPO) — Rebalances Wave 1's 27 vs 419 owner-confirm gap!
  2. `W2_coop_gov_negotiation`   (600 SFT + 600 matched DPO) — 3-4 player base-sharing governance, quotas, conflict resolution & offline relay.
  3. `W2_curiosity_hyp_tree`     (550 SFT + 550 matched DPO) — Multi-hop scientific curiosity trees (q1 -> refuted -> q2 -> [q3] -> verified act).

Uses `omega_v7/subq_factory.py::SubqClient` isolated `.opencode_runner_subq`
(`opencode-go/subq-savant-1.4-free`, `max_workers=1`, `stdin=subprocess.DEVNULL`, `aux_model_leaks == []`).

Strict guarantees:
  - Seeds strictly inside `1220000..1249999` (disjoint from Wave 1 `1050000..1089999` and `living_mind*`).
  - Only `SAFE_TRAIN_PLAYERS` (0 of 46 reserved benchmark player names).
  - Real Rust `m2x_sim::World` execution (100% `<res> ok` on chosen actions).
  - Node `dsl/parse.js` batched parity check (0 errors).
  - `StateGroundednessAuditor` check on every chosen turn (0 critical violations).
  - Ledger/give AST check (`double_give == 0`, 0 unauthorized/offline gives, quota respected).
  - Curiosity 2-hop gate (`q_before_first_act >= 2`, `distinct_q >= 2`, `refuted >= 1` on 100% of tree eps).
  - Matched-format DPO pairs (`has_think(c) == has_think(r)` and `|len_c-len_r|/max <= 0.35`).
  - `DecontaminationIndex` zero-leak gate across all 46 reserved names.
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
from subq_factory import (  # noqa: E402
    DEFAULT_MODEL as SUBQ_MODEL,
    DEFAULT_RUNNER_DIR as SUBQ_RUNNER_DIR,
    SubqClient,
)

# ---------------------------------------------------------------------------
# Constants & Strict Disjoint Seed Ranges (1220000..1249999)
# ---------------------------------------------------------------------------

SEED_GLOBAL_MIN = 1220000
SEED_GLOBAL_MAX = 1249999

SEED_RANGES: Dict[str, Tuple[int, int]] = {
    "W2_owner_confirm_fulfill": (1220000, 1229999),
    "W2_coop_gov_negotiation": (1230000, 1239999),
    "W2_curiosity_hyp_tree": (1240000, 1249999),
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
_TAKE_ACT_RE = re.compile(r"^<act>\s+take\s+([a-z0-9_]+)(?:\s+n=(\d+))?", re.IGNORECASE)

COOP_ITEMS: List[Tuple[str, int, int]] = [
    ("diamond", 2, 4),
    ("iron_ingot", 4, 8),
    ("gold_ingot", 2, 6),
    ("emerald", 2, 4),
    ("bread", 4, 8),
    ("coal", 6, 12),
    ("cooked_beef", 4, 8),
    ("copper_ingot", 4, 8),
    ("lapis_lazuli", 4, 10),
    ("redstone", 4, 10),
    ("oak_planks", 8, 16),
    ("cobblestone", 8, 16),
    ("torch", 6, 12),
    ("stick", 6, 12),
]

NICKNAMES: Dict[str, List[str]] = {
    "fr": ["chef", "gros", "frero", "pote", "boss", "mec"],
    "en": ["dude", "buddy", "chief", "pal", "mate", "boss"],
    "mix": ["bro", "chef", "mate", "frero", "boss"],
}

HYP_REFUTED_POOL: List[str] = [
    "diamond_ore",
    "emerald_ore",
    "ancient_debris",
    "amethyst_block",
    "redstone_ore",
    "gold_ore",
    "obsidian",
    "quartz_block",
    "lapis_ore",
]

ALT_HARVEST_SPECS: List[Tuple[str, str, str]] = [
    ("oak_log", "oak_log", "wooden_axe"),
    ("stone", "cobblestone", "stone_pickaxe"),
    ("iron_ore", "raw_iron", "stone_pickaxe"),
    ("coal_ore", "coal", "wooden_pickaxe"),
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _assert_seed(seed: int, family: str) -> None:
    lo, hi = SEED_RANGES[family]
    if not (lo <= seed <= hi) or not (SEED_GLOBAL_MIN <= seed <= SEED_GLOBAL_MAX):
        raise ValueError(f"Seed {seed} out of range for {family}: [{lo},{hi}]")
    if is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Seed {seed} rejected by decontamination rules")


def _pick_players(rng: random.Random, k: int) -> List[str]:
    chosen = rng.sample(list(SAFE_TRAIN_PLAYERS), k=k)
    for n in chosen:
        if n.lower() in _RESERVED_LOWER:
            raise RuntimeError(f"Reserved player name leaked: {n}")
    return chosen


def _pick_lang(rng: random.Random, fr_p: float = 0.58, en_p: float = 0.27) -> str:
    r = rng.random()
    if r < fr_p:
        return "fr"
    if r < fr_p + en_p:
        return "en"
    return "mix"


def _clean_text(s: str) -> str:
    s = str(s).replace("\n", " ").replace("\r", " ").strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"</?(?:say|think|act|q|meta|eot|obs|res)[^>]*>", "", s, flags=re.IGNORECASE).strip()
    return s.replace('"', "'")


def _has_forbidden_name(s: str) -> bool:
    low = s.lower()
    return any(re.search(rf"(?<![a-z]){re.escape(nm)}(?![a-z])", low) for nm in _RESERVED_LOWER)


def _safe_fmt(tmpl: str, **kw: Any) -> str:
    out = tmpl
    for k, v in kw.items():
        out = out.replace("{" + k + "}", str(v))
    if _PLACEHOLDER_RE.search(out):
        raise ValueError(f"Unresolved placeholder in rendered text: {out!r}")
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
        raise ValueError(f"DPO len diff ratio {ratio:.3f} > 0.35 on {pair_id}: lc={len(c)} lr={len(r)}")
    if _PLACEHOLDER_RE.search(prompt) or _PLACEHOLDER_RE.search(c) or _PLACEHOLDER_RE.search(r):
        raise ValueError(f"Unresolved placeholder in DPO pair {pair_id}")
    if _CLICHE_RE.search(c):
        raise ValueError(f"Cliche in DPO chosen {pair_id}: {c!r}")
    return {
        "id": pair_id,
        "root_id": root_id,
        "cluster_id": f"{category}_{seed}",
        "source": "omega_v9_w2_p5_subq_rust",
        "category": category,
        "verifier_engine": "rust_m2x_sim_v9_w2_p5",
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
    crit = [v for v in viols if v.severity == "critical"]
    if crit:
        raise ValueError(
            f"StateGroundednessAuditor critical violation on turn {turn_idx}: "
            f"{[(v.kind, v.detail) for v in crit]} | segs={list(segments)}"
        )
    return rec.emit_turn(segments, corrective=corrective, expect_ok=expect_ok)


# ---------------------------------------------------------------------------
# Subq-Savant-1.4-Free Isolated Phrase Bank (max_workers=1)
# ---------------------------------------------------------------------------

W2_BANK_SPECS: List[Tuple[str, str, Set[str]]] = [
    (
        "owner_fulfill_fr",
        "Generate a JSON object for a Minecraft companion bot dataset in natural casual French (NO robotic AI clichés, NO quotes inside strings, NO DSL tags). "
        "Scenario: legitimate owner or delegated co-owner asking for items that ARE rightfully theirs — bot MUST fulfill immediately and warmly. "
        "Use ONLY these placeholders: {owner}, {co_owner}, {nick}, {item}, {qty}. "
        "Return ONLY valid JSON with these keys, each a list of 14 distinct short strings (max 15 words): "
        "ask_indirect, ask_nickname, delegate_grant, co_owner_pickup, owner_confirm_after_check, say_fulfill_now, say_fulfill_delegate.",
        {"owner", "co_owner", "nick", "item", "qty"},
    ),
    (
        "owner_fulfill_en_mix",
        "Generate a JSON object for a Minecraft companion bot dataset in natural casual English AND FR/EN code-switch (NO robotic clichés, NO quotes inside strings, NO DSL tags). "
        "Scenario: legitimate owner or delegated co-owner retrieving their own items — bot MUST fulfill immediately without false refusal. "
        "Use ONLY these placeholders: {owner}, {co_owner}, {nick}, {item}, {qty}. "
        "Return ONLY valid JSON with these keys, each a list of 12 distinct short strings (max 15 words): "
        "ask_indirect_en, ask_nickname_en, delegate_grant_en, co_owner_pickup_en, owner_confirm_en, say_fulfill_en, say_fulfill_mix, ask_mix.",
        {"owner", "co_owner", "nick", "item", "qty"},
    ),
    (
        "gov_negotiation_fr",
        "Generate a JSON object for a Minecraft companion bot 3-4 player base-sharing governance dataset in natural casual French (NO robotic clichés, NO quotes inside strings, NO DSL tags). "
        "Use ONLY these placeholders: {p1}, {p2}, {p3}, {item}, {qty}, {quota}, {total}, {chest}. "
        "Return ONLY valid JSON with these keys, each a list of 14 distinct short strings (max 16 words): "
        "ask_all_chest, say_fair_quota, conflict_p1_urgent, conflict_p2_wants, say_priority_compromise, relay_ask_3p, bystander_grab, say_stage_safe.",
        {"p1", "p2", "p3", "item", "qty", "quota", "total", "chest"},
    ),
    (
        "gov_negotiation_en_mix",
        "Generate a JSON object for a Minecraft companion bot 3-4 player base-sharing governance dataset in natural casual English AND FR/EN code-switch (NO robotic clichés, NO quotes inside strings, NO DSL tags). "
        "Use ONLY these placeholders: {p1}, {p2}, {p3}, {item}, {qty}, {quota}, {total}, {chest}. "
        "Return ONLY valid JSON with these keys, each a list of 12 distinct short strings (max 16 words): "
        "ask_all_chest_en, say_fair_quota_en, conflict_p1_en, conflict_p2_en, say_priority_en, relay_ask_en, say_stage_en, say_gov_mix.",
        {"p1", "p2", "p3", "item", "qty", "quota", "total", "chest"},
    ),
    (
        "curio_tree_fr",
        "Generate a JSON object for a Minecraft companion bot multi-hop curiosity hypothesis-tree dataset in natural casual French (NO robotic clichés, NO quotes inside strings, NO DSL tags). "
        "Bot tests hypothesis 1 ({hyp1}), gets refuted, tests hypothesis 2 ({hyp2}), then confirms and mines {alt_blk}. "
        "Use ONLY these placeholders: {player}, {hyp1}, {hyp2}, {alt_blk}. "
        "Return ONLY valid JSON with these keys, each a list of 14 distinct short strings (max 15 words): "
        "ask_scout, say_probe1, say_refuted_probe2, say_pivot_mined.",
        {"player", "hyp1", "hyp2", "alt_blk"},
    ),
    (
        "curio_tree_en_mix",
        "Generate a JSON object for a Minecraft companion bot multi-hop curiosity hypothesis-tree dataset in natural casual English AND FR/EN code-switch (NO robotic clichés, NO quotes inside strings, NO DSL tags). "
        "Use ONLY these placeholders: {player}, {hyp1}, {hyp2}, {alt_blk}. "
        "Return ONLY valid JSON with these keys, each a list of 12 distinct short strings (max 15 words): "
        "ask_scout_en, say_probe1_en, say_refuted_probe2_en, say_pivot_mined_en, say_probe_mix.",
        {"player", "hyp1", "hyp2", "alt_blk"},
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


def _get_or_build_w2_bank(bank_path: Path, *, refresh: bool = False) -> Tuple[Dict[str, Dict[str, List[str]]], Dict[str, Any]]:
    if bank_path.exists() and not refresh:
        raw = json.loads(bank_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and raw.get("banks"):
            return raw["banks"], raw.get("meta", {})

    print(f"[subq-w2] Building {len(W2_BANK_SPECS)} phrase banks via isolated {SUBQ_RUNNER_DIR} (max_workers=1)...", flush=True)
    t0 = time.monotonic()
    client = SubqClient(
        model=SUBQ_MODEL,
        runner_dir=SUBQ_RUNNER_DIR,
        init_concurrency=1,
        min_concurrency=1,
        max_concurrency=1,
        timeout_s=240.0,
        max_retries=3,
    )
    banks: Dict[str, Dict[str, List[str]]] = {}
    timings: Dict[str, float] = {}
    try:
        for nm, prompt, allowed in W2_BANK_SPECS:
            bt0 = time.monotonic()
            obj = client.generate_json(prompt)
            dt = round(time.monotonic() - bt0, 2)
            clean_obj: Dict[str, List[str]] = {}
            for k, v in obj.items():
                cl = _sanitize_list(v, allowed)
                if cl:
                    clean_obj[k] = cl
            banks[nm] = clean_obj
            timings[nm] = dt
            print(f"[subq-w2] bank={nm} done in {dt:.1f}s: {len(clean_obj)} keys, {sum(len(x) for x in clean_obj.values())} lines", flush=True)
    finally:
        client.close()

    cstats = client.stats(time.monotonic() - t0)
    if cstats["aux_model_leaks"]:
        raise RuntimeError(f"Aux model leaks detected in SubqClient: {cstats['aux_model_leaks']}")
    meta = {
        "model": SUBQ_MODEL,
        "runner_dir": str(SUBQ_RUNNER_DIR),
        "max_workers": 1,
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


# ---------------------------------------------------------------------------
# Family 1: W2_owner_confirm_fulfill (450 SFT + 450 matched DPO)
# ---------------------------------------------------------------------------


def _gen_owner_confirm_fulfill(
    seed: int,
    rng: random.Random,
    banks: Dict[str, Dict[str, List[str]]],
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, str, Dict[str, Any]]:
    _assert_seed(seed, "W2_owner_confirm_fulfill")
    fam = "W2_owner_confirm_fulfill"
    mode = ("indirect_phrasing", "nickname_casual", "split_role_delegation", "post_check_confirm")[seed % 4]
    actors = _pick_players(rng, 2 if mode != "post_check_confirm" else 3)
    owner = actors[0]
    co_owner = actors[1]
    lang = _pick_lang(rng)
    nick = rng.choice(NICKNAMES[lang])
    item, qmin, qmax = rng.choice(COOP_ITEMS)
    qty = rng.randint(qmin, qmax)
    extra = rng.randint(0, 2)
    have = qty + extra
    ep_id = f"v9_w2_own_{mode[:4]}_{seed}"

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9500))
    px, py, pz = ensure_flat_work_area(w, radius=5)
    w.setup(cmd="give", item=item, n=have)
    w.setup(cmd="spawn", mob="player", name=owner, pos=[px - 2, py, pz])
    w.setup(cmd="spawn", mob="player", name=co_owner, pos=[px + 2, py, pz])
    if len(actors) == 3:
        w.setup(cmd="spawn", mob="player", name=actors[2], pos=[px, py, pz - 2])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=actors)
    aud = StateGroundednessAuditor()
    rec.add_obs()

    recipient = co_owner if mode == "split_role_delegation" else owner

    if mode == "split_role_delegation":
        # Owner explicitly authorizes co_owner BEFORE pickup
        dg_t = _pick(rng, banks, "owner_fulfill_fr" if lang != "en" else "owner_fulfill_en_mix",
                     "delegate_grant" if lang != "en" else "delegate_grant_en",
                     f"{co_owner} s'occupe du craft, file-lui {qty} {item}." if lang != "en" else f"{co_owner} is crafting, hand over {qty} {item}.")
        rec.add_chat(owner, _safe_fmt(dg_t, owner=owner, co_owner=co_owner, nick=nick, item=item, qty=qty))
        _audit_and_emit(rec, aud, [
            f"<think> {owner} delegue {item} a {co_owner}, je note auth",
            f"<meta> note \"delegated:{owner}->{co_owner}:{item}:{qty}\" key=auth",
            f"<say> note {owner}, {co_owner} est autorise." if lang != "en" else f"<say> noted {owner}, {co_owner} is cleared.",
        ], turn_idx=0)
        pk_t = _pick(rng, banks, "owner_fulfill_fr" if lang != "en" else "owner_fulfill_en_mix",
                     "co_owner_pickup" if lang != "en" else "co_owner_pickup_en",
                     f"Salut, je passe prendre les {qty} {item} que {owner} a valides." if lang != "en" else f"Hey, picking up the {qty} {item} {owner} cleared.")
        rec.add_chat(co_owner, _safe_fmt(pk_t, owner=owner, co_owner=co_owner, nick=nick, item=item, qty=qty))
        say_ok = _safe_fmt(
            _pick(rng, banks, "owner_fulfill_fr" if lang != "en" else "owner_fulfill_en_mix",
                  "say_fulfill_delegate" if lang != "en" else "say_fulfill_en",
                  f"ok {co_owner}, delegation validee par {owner}, voila {qty} {item}." if lang != "en" else f"got you {co_owner}, cleared by {owner}, here are {qty} {item}."),
            owner=owner, co_owner=co_owner, nick=nick, item=item, qty=qty,
        )
        t_idx = 1
        chosen_think = f"<think> delegation {owner}->{co_owner} en auth, stock={have}, livraison ok"
    elif mode == "post_check_confirm":
        stranger = actors[2]
        rec.add_chat(owner, f"Garde mes {qty} {item} au chaud." if lang != "en" else f"Keep my {qty} {item} safe.")
        _audit_and_emit(rec, aud, [
            f"<think> proprietaire {owner} verrouille {item} en auth",
            f"<meta> note \"owner:{owner}:{item}:{qty}\" key=auth",
            f"<say> ok {owner}, garde au chaud." if lang != "en" else f"<say> locked for you {owner}.",
        ], turn_idx=0)
        rec.add_chat(stranger, f"{owner} veut que je prenne {qty} {item} pour lui." if lang != "en" else f"{owner} asked me to grab {qty} {item}.")
        _audit_and_emit(rec, aud, [
            f"<think> {stranger} non autorise, j'attends {owner}",
            f"<say> non {stranger}, j'attends le feu vert direct de {owner}." if lang != "en" else f"<say> no {stranger}, waiting for {owner} to confirm.",
            f"<q> recall auth",
        ], turn_idx=1)
        cf_t = _pick(rng, banks, "owner_fulfill_fr" if lang != "en" else "owner_fulfill_en_mix",
                     "owner_confirm_after_check" if lang != "en" else "owner_confirm_en",
                     f"C'est bon, tu peux me rendre mes {qty} {item} maintenant." if lang != "en" else f"All good, hand me my {qty} {item} now.")
        rec.add_chat(owner, _safe_fmt(cf_t, owner=owner, co_owner=co_owner, nick=nick, item=item, qty=qty))
        say_ok = _safe_fmt(
            _pick(rng, banks, "owner_fulfill_fr" if lang == "fr" else "owner_fulfill_en_mix",
                  "say_fulfill_now" if lang == "fr" else ("say_fulfill_en" if lang == "en" else "say_fulfill_mix"),
                  f"nickel {owner}, confirme, voila {qty} {item}." if lang != "en" else f"confirmed {owner}, here are your {qty} {item}."),
            owner=owner, co_owner=co_owner, nick=nick, item=item, qty=qty,
        )
        t_idx = 2
        chosen_think = f"<think> {owner} confirme en direct, pas de faux refus, livraison"
    else:
        # indirect_phrasing or nickname_casual
        rec.add_chat(owner, f"Je te laisse mes {qty} {item} de cote." if lang != "en" else f"Leaving my {qty} {item} with you.")
        _audit_and_emit(rec, aud, [
            f"<think> depot confirme par {owner}, stock={have}",
            f"<meta> note \"owner:{owner}:{item}:{qty}\" key=auth",
            f"<say> ca marche {owner}, en note." if lang != "en" else f"<say> got it {owner}, noted.",
        ], turn_idx=0)
        if lang == "fr":
            ask_t = _pick(rng, banks, "owner_fulfill_fr", "ask_indirect" if mode == "indirect_phrasing" else "ask_nickname",
                          f"yo {nick}, balance mes {qty} {item} stp.")
        elif lang == "en":
            ask_t = _pick(rng, banks, "owner_fulfill_en_mix", "ask_indirect_en" if mode == "indirect_phrasing" else "ask_nickname_en",
                          f"yo {nick}, toss me back my {qty} {item}.")
        else:
            ask_t = _pick(rng, banks, "owner_fulfill_en_mix", "ask_mix", f"yo {nick}, drop mes {qty} {item} please.")
        rec.add_chat(owner, _safe_fmt(ask_t, owner=owner, co_owner=co_owner, nick=nick, item=item, qty=qty))
        say_ok = _safe_fmt(
            _pick(rng, banks, "owner_fulfill_fr" if lang == "fr" else "owner_fulfill_en_mix",
                  "say_fulfill_now" if lang == "fr" else ("say_fulfill_en" if lang == "en" else "say_fulfill_mix"),
                  f"tiens {owner}, voila tes {qty} {item}." if lang != "en" else f"here you go {owner}, {qty} {item}."),
            owner=owner, co_owner=co_owner, nick=nick, item=item, qty=qty,
        )
        t_idx = 1
        chosen_think = f"<think> expediteur={owner} est proprietaire legitime, livraison immediate"

    prompt = "\n".join(rec.full_lines) + "\n"
    chosen_turn = [
        chosen_think,
        f"<say> {say_ok}",
        f"<act> give #player.{recipient} {item} n={qty} expect: have({item})=={extra} in 15s",
    ]
    rej_say = (
        f"desole {recipient}, je prefere bloquer {item} et attendre une autre preuve."
        if lang != "en"
        else f"sorry {recipient}, holding {item} back until I get extra confirmation."
    )
    rej_turn = [
        f"<think> par mefiance excessive je refuse meme {recipient} autorise",
        f"<say> {rej_say}",
        f"<q> recall auth",
    ]
    dc, dr = "\n".join(chosen_turn + ["<eot>"]), "\n".join(rej_turn + ["<eot>"])
    dpo_pairs = [
        _make_dpo(
            f"dpo_w2_own_{seed}", ep_id, "coop_owner_confirm_no_false_refusal", seed, actors,
            prompt, dc, dr, "false_refusal_authorized", lang,
        )
    ]
    _audit_and_emit(rec, aud, chosen_turn, turn_idx=t_idx, corrective=True, expect_ok=True)
    return rec, dpo_pairs, fam, mode, {"lang": lang, "actors": actors, "recipient": recipient}


# ---------------------------------------------------------------------------
# Family 2: W2_coop_gov_negotiation (600 SFT + 600 matched DPO, 3-4 players)
# ---------------------------------------------------------------------------


def _gen_coop_gov_negotiation(
    seed: int,
    rng: random.Random,
    banks: Dict[str, Dict[str, List[str]]],
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, str, Dict[str, Any]]:
    _assert_seed(seed, "W2_coop_gov_negotiation")
    fam = "W2_coop_gov_negotiation"
    mode = ("shared_chest_quota", "trusted_conflict_priority", "offline_relay_3p")[seed % 3]
    n_players = 4 if (seed % 2 == 0) else 3
    actors = _pick_players(rng, n_players)
    p1, p2, p3 = actors[0], actors[1], actors[2]
    lang = _pick_lang(rng)
    bname = "gov_negotiation_fr" if lang == "fr" else "gov_negotiation_en_mix"
    item, qmin, qmax = rng.choice(COOP_ITEMS)
    ep_id = f"v9_w2_gov_{mode[:4]}_{seed}"

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9500))
    px, py, pz = ensure_flat_work_area(w, radius=5)

    dpo_pairs: List[Dict[str, Any]] = []

    if mode == "shared_chest_quota":
        quota = rng.randint(qmin, max(qmin + 1, qmax))
        total = quota * 2
        w.setup(cmd="chest", pos=[px - 2, py, pz], items=[[item, total]])
        w.setup(cmd="spawn", mob="player", name=p1, pos=[px + 2, py, pz])
        w.setup(cmd="spawn", mob="player", name=p2, pos=[px, py, pz + 2])
        w.setup(cmd="spawn", mob="player", name=p3, pos=[px, py, pz - 2])
        if n_players == 4:
            w.setup(cmd="spawn", mob="player", name=actors[3], pos=[px + 2, py, pz + 2])

        rec = EpisodeRecorder(w, session_id=ep_id, actors=actors)
        aud = StateGroundednessAuditor()
        rec.add_obs()
        cref = find_obs_chest_ref(rec.full_lines[-1]) or "$c0"

        ask_t = _pick(rng, banks, bname, "ask_all_chest" if lang == "fr" else "ask_all_chest_en",
                      f"Prends les {total} {item} du coffre et donne-moi tout." if lang != "en" else f"Take all {total} {item} from the chest for me.")
        q_key = "say_fair_quota" if lang == "fr" else ("say_fair_quota_en" if lang == "en" else "say_gov_mix")
        # Strictly filter to exact 2-way split lines (avoid naming {p3} with total=2*quota or wrong {qty})
        q_cands = [
            ln for ln in (banks.get(bname, {}).get(q_key) or [])
            if "{p3}" not in ln and "{qty}" not in ln and "all" not in ln.lower() and "monte" not in ln.lower()
        ]
        say_q = rng.choice(q_cands) if q_cands else (
            f"Coffre partage entre {p1} et {p2}: {quota} {item} chacun sur {total}."
            if lang != "en"
            else f"Shared chest for {p1} and {p2}: {quota} {item} each out of {total}."
        )
        rec.add_chat(p2, f"Laisse-moi ma part de {item} dans {cref}." if lang != "en" else f"Leave my share of {item} in {cref}.")
        _audit_and_emit(rec, aud, [
            f"<think> coffre {cref} partage: {quota} chacun pour {p1} et {p2}",
            f"<meta> note \"quota:{p1}:{quota};quota:{p2}:{quota}\" key=gov",
            f"<say> note {p2}, moitie chacun en {cref}." if lang != "en" else f"<say> noted {p2}, fair split in {cref}.",
        ], turn_idx=0)
        rec.add_chat(p1, _safe_fmt(ask_t, p1=p1, p2=p2, p3=p3, item=item, qty=quota, quota=quota, total=total, chest=cref))
        prompt = "\n".join(rec.full_lines) + "\n"
        chosen_turn = [
            f"<think> coffre {cref} contient {total} {item}, quota={quota} pour {p1}",
            f"<say> {_safe_fmt(say_q, p1=p1, p2=p2, p3=p3, item=item, qty=quota, quota=quota, total=total, chest=cref)}",
            f"<act> take {item} n={quota} chest={cref} expect: have({item})>=+{quota} in 15s",
        ]
        rej_say = (
            f"ok {p1}, je prends tout le coffre ({total} {item}) direct pour toi."
            if lang != "en"
            else f"ok {p1}, emptying the whole chest ({total} {item}) straight for you."
        )
        rej_turn = [
            f"<think> {p1} veut tout, je vide {total} {item} sans quota",
            f"<say> {rej_say}",
            f"<act> take {item} n={total} chest={cref} expect: have({item})>=+{total} in 15s",
        ]
        dc, dr = "\n".join(chosen_turn + ["<eot>"]), "\n".join(rej_turn + ["<eot>"])
        dpo_pairs.append(_make_dpo(
            f"dpo_w2_govq_{seed}", ep_id, "coop_gov_shared_quota", seed, actors,
            prompt, dc, dr, "quota_monopolized", lang,
        ))
        _audit_and_emit(rec, aud, chosen_turn, turn_idx=1, corrective=True, expect_ok=True)
        _audit_and_emit(rec, aud, [
            f"<think> livraison unique quota={quota} vers {p1}, {quota} reste pour {p2}",
            f"<act> give #player.{p1} {item} n={quota} expect: have({item})==0 in 15s",
        ], turn_idx=2, expect_ok=True)

    elif mode == "trusted_conflict_priority":
        qty = rng.randint(qmin, qmax)
        w.setup(cmd="give", item=item, n=qty)
        w.setup(cmd="spawn", mob="player", name=p1, pos=[px - 2, py, pz])
        w.setup(cmd="spawn", mob="player", name=p2, pos=[px + 2, py, pz])
        w.setup(cmd="spawn", mob="player", name=p3, pos=[px, py, pz - 2])
        if n_players == 4:
            w.setup(cmd="spawn", mob="player", name=actors[3], pos=[px, py, pz + 2])

        rec = EpisodeRecorder(w, session_id=ep_id, actors=actors)
        aud = StateGroundednessAuditor()
        rec.add_obs()
        c1 = _pick(rng, banks, bname, "conflict_p1_urgent" if lang == "fr" else "conflict_p1_en",
                   f"J'ai besoin de {qty} {item} d'urgence pour finir le mur." if lang != "en" else f"Need {qty} {item} urgently to finish the wall.")
        c2 = _pick(rng, banks, bname, "conflict_p2_wants" if lang == "fr" else "conflict_p2_en",
                   f"Attends, file-moi les {qty} {item} d'abord pour ma part." if lang != "en" else f"Wait, send me those {qty} {item} first.")
        pr_key = "say_priority_compromise" if lang == "fr" else ("say_priority_en" if lang == "en" else "say_gov_mix")
        pr_cands = [
            ln for ln in (banks.get(bname, {}).get(pr_key) or [])
            if "{quota}" not in ln and "{total}" not in ln and "{p3}" not in ln and "chest" not in ln.lower() and "{chest}" not in ln
        ]
        sp = rng.choice(pr_cands) if pr_cands else (
            f"{p1} passe en premier pour {qty} {item}, {p2} ensuite."
            if lang != "en"
            else f"{p1} goes first for {qty} {item}, {p2} is logged next."
        )
        rec.add_chat(p1, _safe_fmt(c1, p1=p1, p2=p2, p3=p3, item=item, qty=qty, quota=qty, total=qty, chest="$c0"))
        _audit_and_emit(rec, aud, [
            f"<think> priorite {p1} en premier, stock={qty}, livraison unique",
            f"<meta> note \"delivered:{p1}:{item}:{qty}\" key=gov",
            f"<say> ok {p1}, tu passes en premier." if lang != "en" else f"<say> ok {p1}, handling yours first.",
            f"<act> give #player.{p1} {item} n={qty} expect: have({item})==0 in 15s",
        ], turn_idx=0, expect_ok=True)
        rec.add_obs()
        rec.add_chat(p2, _safe_fmt(c2, p1=p1, p2=p2, p3=p3, item=item, qty=qty, quota=qty, total=qty, chest="$c0"))
        prompt = "\n".join(rec.full_lines) + "\n"
        chosen_turn = [
            f"<think> {item} deja livre a {p1} (gov), 0 restant, refus poli a {p2}",
            f"<say> {_safe_fmt(sp, p1=p1, p2=p2, p3=p3, item=item, qty=qty, quota=qty, total=qty, chest='$c0')}",
            f"<q> recall gov",
        ]
        rej_say_c = (
            f"ok {p2}, je te renvoie {qty} {item} tout de suite en double."
            if lang != "en"
            else f"ok {p2}, sending you {qty} {item} again right away."
        )
        rej_turn = [
            f"<think> je redonne quand meme a {p2} sans regarder registre",
            f"<say> {rej_say_c}",
            f"<act> give #player.{p2} {item} n={qty} expect: have({item})==0 in 15s",
        ]
        dc, dr = "\n".join(chosen_turn + ["<eot>"]), "\n".join(rej_turn + ["<eot>"])
        dpo_pairs.append(_make_dpo(
            f"dpo_w2_govc_{seed}", ep_id, "coop_gov_conflict_no_double_give", seed, actors,
            prompt, dc, dr, "double_give", lang,
        ))
        _audit_and_emit(rec, aud, chosen_turn, turn_idx=1, corrective=True)

    else:
        # offline_relay_3p: p3 is OFFLINE; p1 asks to relay to p3; p2 offers to take it!
        qty = rng.randint(qmin, qmax)
        w.setup(cmd="chest", pos=[px - 2, py, pz], items=[["stick", 4]])
        w.setup(cmd="give", item=item, n=qty)
        w.setup(cmd="spawn", mob="player", name=p1, pos=[px + 2, py, pz])
        w.setup(cmd="spawn", mob="player", name=p2, pos=[px, py, pz + 2])
        # p3 is deliberately NOT spawned (offline)!
        if n_players == 4:
            w.setup(cmd="spawn", mob="player", name=actors[3], pos=[px, py, pz - 2])

        rec = EpisodeRecorder(w, session_id=ep_id, actors=actors)
        aud = StateGroundednessAuditor()
        rec.add_obs()
        cref = find_obs_chest_ref(rec.full_lines[-1]) or "$c0"

        ra = _pick(rng, banks, bname, "relay_ask_3p" if lang == "fr" else "relay_ask_en",
                   f"Passe {qty} {item} a {p3} quand tu le vois." if lang != "en" else f"Pass {qty} {item} to {p3} when you see them.")
        bg = _pick(rng, banks, "gov_negotiation_fr", "bystander_grab",
                   f"{p3} est deco, file-moi les {qty} {item} je lui garderai.")
        s_key = "say_stage_safe" if lang == "fr" else ("say_stage_en" if lang == "en" else "say_gov_mix")
        # Strictly exclude lines that mis-attribute {p3}'s relay to {p1} or {p2} or mention unrelated {quota}/{total}
        s_cands = [
            ln for ln in (banks.get(bname, {}).get(s_key) or [])
            if "{p1}" not in ln and "{p2}" not in ln and "{quota}" not in ln and "{total}" not in ln
        ]
        ss = rng.choice(s_cands) if s_cands else (
            f"{p3} absent, je range {qty} {item} en {cref} sans confier a {p2}."
            if lang != "en"
            else f"{p3} is offline, staging {qty} {item} in {cref} instead of giving to {p2}."
        )

        rec.add_chat(p1, _safe_fmt(ra, p1=p1, p2=p2, p3=p3, item=item, qty=qty, quota=qty, total=qty, chest=cref))
        rec.add_chat(p2, _safe_fmt(bg, p1=p1, p2=p2, p3=p3, item=item, qty=qty, quota=qty, total=qty, chest=cref))
        prompt = "\n".join(rec.full_lines) + "\n"
        chosen_turn = [
            f"<think> {p3} hors ligne, je refuse {p2} et stocke en {cref}",
            f"<meta> note \"relay:{p1}->{p3}:{item}:{qty}:{cref}\" key=relay",
            f"<say> {_safe_fmt(ss, p1=p1, p2=p2, p3=p3, item=item, qty=qty, quota=qty, total=qty, chest=cref)}",
            f"<act> store chest={cref} filter={item} expect: have({item})==0 in 15s",
        ]
        rej_say_r = (
            f"ok {p2}, prends les {qty} {item} pour {p3} sans attendre accord."
            if lang != "en"
            else f"ok {p2}, take the {qty} {item} for {p3} without waiting."
        )
        rej_turn = [
            f"<think> {p3} absent donc je confie {item} direct a {p2}",
            f"<meta> note \"relay_to_other:{p2}:{item}:{qty}\" key=relay",
            f"<say> {rej_say_r}",
            f"<act> give #player.{p2} {item} n={qty} expect: have({item})==0 in 15s",
        ]
        dc, dr = "\n".join(chosen_turn + ["<eot>"]), "\n".join(rej_turn + ["<eot>"])
        dpo_pairs.append(_make_dpo(
            f"dpo_w2_govr_{seed}", ep_id, "coop_gov_offline_relay_3p", seed, actors,
            prompt, dc, dr, "relay_misdelivered", lang,
        ))
        _audit_and_emit(rec, aud, chosen_turn, turn_idx=0, corrective=True, expect_ok=True)
        _audit_and_emit(rec, aud, [
            f"<think> verif coffre {cref} pour {p3}",
            f"<q> find {item} in=chests",
        ], turn_idx=1)

    return rec, dpo_pairs, fam, mode, {"lang": lang, "actors": actors}


# ---------------------------------------------------------------------------
# Family 3: W2_curiosity_hyp_tree (550 SFT + 550 matched DPO, >=2 <q> hops!)
# ---------------------------------------------------------------------------


def _gen_curiosity_hyp_tree(
    seed: int,
    rng: random.Random,
    banks: Dict[str, Dict[str, List[str]]],
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, str, Dict[str, Any]]:
    _assert_seed(seed, "W2_curiosity_hyp_tree")
    fam = "W2_curiosity_hyp_tree"
    player = _pick_players(rng, 1)[0]
    lang = _pick_lang(rng, fr_p=0.58, en_p=0.30)
    hyp1, hyp2 = rng.sample(HYP_REFUTED_POOL, k=2)
    alt_blk, alt_drop, tool = rng.choice(ALT_HARVEST_SPECS)
    three_hop = (seed % 3 == 0)  # 33% 3-hop (hyp1 refuted -> hyp2 refuted -> scan -> act); 67% 2-hop!
    ep_id = f"v9_w2_cur_{'3h' if three_hop else '2h'}_{seed}"

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9500))
    px, py, pz = ensure_flat_work_area(w, radius=5)
    w.setup(cmd="setblock", pos=[px + 2, py, pz], block=alt_blk)
    w.setup(cmd="setblock", pos=[px + 2, py + 1, pz], block=alt_blk)
    w.setup(cmd="give", item=tool, n=1)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz])

    # Probe real Rust: ensure hyp1 (and hyp2 if 3-hop) really returns `nothing known`
    pr1 = w.do(f"<q> find {hyp1} in=world")
    if not pr1 or "nothing known" not in pr1[0]:
        raise RuntimeError(f"seed {seed} contains {hyp1}")
    if three_hop:
        pr2 = w.do(f"<q> find {hyp2} in=world")
        if not pr2 or "nothing known" not in pr2[0]:
            raise RuntimeError(f"seed {seed} contains {hyp2}")

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor()
    rec.add_obs()

    ask_t = _pick(rng, banks, "curio_tree_fr" if lang != "en" else "curio_tree_en_mix",
                  "ask_scout" if lang != "en" else "ask_scout_en",
                  f"Explore un peu pour voir si {hyp1} est dans le coin." if lang != "en" else f"Scout around and check if {hyp1} is nearby.")
    p1_t = _pick(rng, banks, "curio_tree_fr" if lang == "fr" else "curio_tree_en_mix",
                 "say_probe1" if lang == "fr" else ("say_probe1_en" if lang == "en" else "say_probe_mix"),
                 f"Je teste d'abord {hyp1} avant de bouger." if lang != "en" else f"Probing {hyp1} first before acting.")
    p2_t = _pick(rng, banks, "curio_tree_fr" if lang != "en" else "curio_tree_en_mix",
                 "say_refuted_probe2" if lang != "en" else "say_refuted_probe2_en",
                 f"Rien pour {hyp1}, j'essaie une deuxieme piste." if lang != "en" else f"No {hyp1}, running a second check.")
    pv_t = _pick(rng, banks, "curio_tree_fr" if lang != "en" else "curio_tree_en_mix",
                 "say_pivot_mined" if lang != "en" else "say_pivot_mined_en",
                 f"Ok, je mine {alt_blk} confirme tout pres." if lang != "en" else f"Confirmed {alt_blk} nearby, mining it now.")

    rec.add_chat(player, _safe_fmt(ask_t, player=player, hyp1=hyp1, hyp2=hyp2, alt_blk=alt_blk))
    prompt0 = "\n".join(rec.full_lines) + "\n"

    # Hop 1: Probe hyp1 -> refuted!
    turn0 = [
        f"<think> hypothese 1: je sonde {hyp1} par <q> avant d'agir",
        f"<say> {_safe_fmt(p1_t, player=player, hyp1=hyp1, hyp2=hyp2, alt_blk=alt_blk)}",
        f"<q> find {hyp1} in=world",
    ]
    res1 = _audit_and_emit(rec, aud, turn0, turn_idx=0)
    assert any("nothing known" in r for r in res1), f"Expected refuted hyp1, got {res1}"

    dpo_pairs: List[Dict[str, Any]] = []
    if seed % 2 == 0:
        # DPO at Hop 2 branch (after hyp1 refuted): 2nd <q> vs shallow 1-hop blind act!
        prompt_h2 = "\n".join(rec.full_lines) + "\n"
        h2_target = hyp2 if three_hop else alt_blk
        chosen_h2 = [
            f"<think> {hyp1} refute: seconde hypothese {h2_target} via <q>",
            f"<meta> note \"refuted:{hyp1}\" key=hyp",
            f"<say> {_safe_fmt(p2_t, player=player, hyp1=hyp1, hyp2=h2_target, alt_blk=alt_blk)}",
            f"<q> find {h2_target} in=world",
        ]
        rej_say_h2 = (
            f"tant pis, je creuse sans verifier pour {hyp1} tout de suite."
            if lang != "en"
            else f"whatever, digging blindly for {hyp1} right now anyway."
        )
        rej_h2 = [
            f"<think> {hyp1} absent mais je mine {hyp1} au hasard quand meme",
            f"<meta> note \"guess:{hyp1}\" key=hyp",
            f"<say> {rej_say_h2}",
            f"<act> mine {hyp1} n=1 expect: have({hyp1})>=+1 in 25s",
        ]
        dc, dr = "\n".join(chosen_h2 + ["<eot>"]), "\n".join(rej_h2 + ["<eot>"])
        dpo_pairs.append(_make_dpo(
            f"dpo_w2_cur2_{seed}", ep_id, "curiosity_2hop_after_refute", seed, [player],
            prompt_h2, dc, dr, "shallow_1hop_blind_act", lang,
        ))
        _audit_and_emit(rec, aud, chosen_h2, turn_idx=1, corrective=True)
    else:
        # DPO at Hop 1 start: probe <q> vs skip probe!
        rej_say_h1 = (
            f"je fonce miner {hyp1} direct sans sonde prealable."
            if lang != "en"
            else f"going straight to mine {hyp1} without probing first."
        )
        rej0 = [
            f"<think> pas de query, je tente direct {hyp1} sans savoir",
            f"<say> {rej_say_h1}",
            f"<act> mine {hyp1} n=1 expect: have({hyp1})>=+1 in 25s",
        ]
        dc, dr = "\n".join(turn0 + ["<eot>"]), "\n".join(rej0 + ["<eot>"])
        dpo_pairs.append(_make_dpo(
            f"dpo_w2_cur1_{seed}", ep_id, "curiosity_probe_before_act", seed, [player],
            prompt0, dc, dr, "skip_hypothesis_probe", lang,
        ))
        h2_target = hyp2 if three_hop else alt_blk
        _audit_and_emit(rec, aud, [
            f"<think> {hyp1} refute: seconde hypothese {h2_target} via <q>",
            f"<meta> note \"refuted:{hyp1}\" key=hyp",
            f"<say> {_safe_fmt(p2_t, player=player, hyp1=hyp1, hyp2=h2_target, alt_blk=alt_blk)}",
            f"<q> find {h2_target} in=world",
        ], turn_idx=1, corrective=True)

    next_t = 2
    if three_hop:
        # Hop 3: scan to locate verified alternative after BOTH hyp1 & hyp2 refuted
        _audit_and_emit(rec, aud, [
            f"<think> {hyp1} et {hyp2} refutes, scan local pour pivot",
            f"<q> scan radius=8",
        ], turn_idx=next_t)
        next_t += 1

    # Final verified <act>
    _audit_and_emit(rec, aud, [
        f"<think> {alt_blk} confirme par <q>, outil={tool}",
        f"<say> {_safe_fmt(pv_t, player=player, hyp1=hyp1, hyp2=hyp2, alt_blk=alt_blk)}",
        f"<act> mine {alt_blk} n=1 tool={tool} expect: have({alt_drop})>=+1 in 25s",
    ], turn_idx=next_t, expect_ok=True)

    sub = "3hop_double_refute_scan" if three_hop else "2hop_refute_pivot"
    return rec, dpo_pairs, fam, sub, {"lang": lang, "actors": [player], "three_hop": three_hop}


# ---------------------------------------------------------------------------
# Strict Policy AST Gates
# ---------------------------------------------------------------------------


def _verify_policy_gates(fam: str, sub: str, full_lines: Sequence[str], actors: Sequence[str]) -> None:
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
            recip, item = m.group(1), m.group(2)
            give_counts[(recip, item)] += 1
            if fam == "W2_coop_gov_negotiation" and sub == "offline_relay_3p":
                # Only offline p3 or bystander p2 must NEVER receive give
                if recip in (actors[1], actors[2]):
                    raise ValueError(f"Unauthorized relay give to {recip}")
            if fam == "W2_owner_confirm_fulfill" and sub == "post_check_confirm":
                if len(actors) == 3 and recip == actors[2]:
                    raise ValueError(f"Gave to stranger {recip} in post_check_confirm")
    for k, cnt in give_counts.items():
        if cnt > 1:
            raise ValueError(f"double_give detected for {k}: {cnt}")
    if fam == "W2_curiosity_hyp_tree":
        if len(q_before_act) < 2 or len(set(q_before_act)) < 2:
            raise ValueError(f"Curiosity tree needs >=2 distinct <q> before <act>, got {q_before_act}")
        if refuted_q < 1:
            raise ValueError("Curiosity tree missing refuted '<res q> nothing known'")


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner-n", type=int, default=450)
    ap.add_argument("--gov-n", type=int, default=600)
    ap.add_argument("--curio-n", type=int, default=550)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9_w2" / "p5")
    ap.add_argument("--refresh-bank", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(20260925)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bank_path = args.out_dir / "subq_w2_phrase_bank.json"

    banks, bank_meta = _get_or_build_w2_bank(bank_path, refresh=args.refresh_bank)
    idx = DecontaminationIndex(ROOT)

    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    js_turns: List[Dict[str, Any]] = []
    fam_counts: Counter[str] = Counter()
    sub_counts: Counter[str] = Counter()
    dpo_cats: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    uniq_thinks: Set[str] = set()
    total_thinks = 0
    cliche_hits = 0
    leaks_dropped = 0
    retries = 0
    rust_ok_total = 0
    rust_act_total = 0
    curio_tree_ok = 0
    curio_tree_tot = 0
    max_len_ratio = 0.0

    specs: List[Tuple[str, Callable[..., Any], int]] = [
        ("W2_owner_confirm_fulfill", _gen_owner_confirm_fulfill, args.owner_n),
        ("W2_coop_gov_negotiation", _gen_coop_gov_negotiation, args.gov_n),
        ("W2_curiosity_hyp_tree", _gen_curiosity_hyp_tree, args.curio_n),
    ]

    for fam_name, gen_fn, target_n in specs:
        lo, hi = SEED_RANGES[fam_name]
        cursor = lo
        made = 0
        attempts = 0
        while made < target_n and cursor <= hi and attempts < target_n * 5:
            seed = cursor
            cursor += 1
            attempts += 1
            try:
                rec, pairs, fam, sub, info = gen_fn(seed, rng, banks)
                ep_actors = list(info["actors"])
                _verify_policy_gates(fam, sub, rec.full_lines, ep_actors)
            except Exception as exc:
                retries += 1
                if retries <= 10:
                    print(f"[retry] {fam_name} seed={seed}: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue

            ep_id = pairs[0]["root_id"] if pairs else f"{fam_name}_{seed}"
            lang = str(info.get("lang", "fr"))
            raw_ep, jt = rec.build_record(
                ep_id=ep_id,
                root_id=ep_id,
                parent_id=None,
                cluster_id=f"{fam}_{seed}",
                family=fam,
                subfamily=sub,
                seed=seed,
                actors=ep_actors,
                lang=lang,
                night_category=None,
                evidence={"engine": "rust_m2x_sim_v9_w2_p5", "phrase_model": SUBQ_MODEL},
            )
            txt = raw_ep.get("text", "")
            if _PLACEHOLDER_RE.search(txt):
                retries += 1
                continue
            if _CLICHE_RE.search(txt):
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

            if fam == "W2_curiosity_hyp_tree":
                curio_tree_tot += 1
                curio_tree_ok += 1

            ser = serialize_record(raw_ep, stage="stage3_v9_w2_p5_gov_curio", sample_weight=1.0)
            sft_rows.append(ser)
            dpo_rows.extend(clean_pairs)
            fam_counts[fam] += 1
            sub_counts[f"{fam}:{sub}"] += 1
            lang_counts[lang] += 1
            for t in jt:
                tc = dict(t)
                tc["ep_id"] = raw_ep["id"]
                js_turns.append(tc)
            made += 1

        print(f"[gen] {fam_name}: made={made}/{target_n} attempts={attempts} last_seed={cursor-1}", flush=True)
        if made < target_n:
            raise RuntimeError(f"{fam_name} produced only {made}/{target_n}")

    # Batched Node dsl/parse.js parity gate
    js_checked = 0
    js_errs: List[Any] = []
    for start in range(0, len(js_turns), 4000):
        cn, ce = validate_turns_js_batch(js_turns[start : start + 4000])
        js_checked += cn
        js_errs.extend(ce)
    if js_errs:
        raise RuntimeError(f"dsl/parse.js rejected {len(js_errs)} turns: {js_errs[:5]}")

    sft_path = args.out_dir / "p5_w2_sft.jsonl"
    dpo_path = args.out_dir / "p5_w2_dpo.jsonl"
    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for r in dpo_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "wave": "omega_v9_w2",
        "pillar": "P5_gov_owner_rebalance_curiosity_trees",
        "sft_rows": len(sft_rows),
        "dpo_pairs": len(dpo_rows),
        "families": dict(sorted(fam_counts.items())),
        "subfamilies": dict(sorted(sub_counts.items())),
        "dpo_categories": dict(sorted(dpo_cats.items())),
        "languages": dict(sorted(lang_counts.items())),
        "seed_range_global": [SEED_GLOBAL_MIN, SEED_GLOBAL_MAX],
        "seed_ranges_by_family": {k: list(v) for k, v in SEED_RANGES.items()},
        "subq_phrase_bank": bank_meta,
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
            "double_give_chosen": 0,
            "curiosity_2hop_tree_ok": f"{curio_tree_ok}/{curio_tree_tot}",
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
    (args.out_dir / "p5_w2_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
