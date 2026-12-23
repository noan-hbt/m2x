"""M2X OMEGA v9 — Pillar 5 Real-Rust Data Factory (Coop Ledger, Offline Relay, Hard Anti-Spoof, Curiosity <q>-First, Bilingual Persona).

Strict guarantees:
  - Disjoint train seeds strictly inside `1050000..1089999` (TRAIN_SFT_EXTENDED_SEED_RANGE;
    0 collisions with `living_mind*` which has 0 rows in 1000000..1999999).
  - Only `SAFE_TRAIN_PLAYERS` (0 of 38 banned benchmark player names).
  - Rich FR/EN/code-switch natural dialogue & reasoning banks generated via
    `cmd /c opencode run --archived -m opencode-go/subq-savant-1.4-free --format json`
    with `max_workers=2` and `stdin=subprocess.DEVNULL` (cached to `subq_phrase_bank.json`).
  - 100% real Rust `m2x_sim::World` execution (`<res> ok` on all chosen actions, 0 hallucinated `<res>`).
  - 100% Node `dsl/parse.js` validation (0 errors).
  - 100% `StateGroundednessAuditor` verification on chosen turns (0 critical violations).
  - Anti-spoof & idempotency AST gate (`double_give == 0`, 0 unauthorized/offline gives).
  - Curiosity gate (`>=1 <q>` strictly before first `<act>` on every `V9_curiosity_q_first` episode;
    refuted `<res q>` acknowledged and pivoted).
  - Matched-format DPO pairs: `has_think(chosen) == has_think(rejected)` and
    `abs(len(chosen) - len(rejected)) / max(len(chosen), len(rejected)) <= 0.35`.
  - Audited by `DecontaminationIndex` (0% benchmark leakage).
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse  # noqa: E402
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

# ---------------------------------------------------------------------------
# Constants & Seed Partitioning (STRICTLY inside 1050000..1089999)
# ---------------------------------------------------------------------------

SEED_GLOBAL_MIN = 1050000
SEED_GLOBAL_MAX = 1089999

SEED_RANGES: Dict[str, Tuple[int, int]] = {
    "V9_coop_concurrent_ledger": (1050000, 1054999),
    "V9_coop_offline_relay": (1055000, 1059999),
    "V9_coop_antispoof_hard": (1060000, 1064999),
    "V9_curiosity_q_first": (1070000, 1074999),
    "V9_persona_bilingual_honest": (1080000, 1084999),
}

OPENCODE_MODEL = "opencode-go/subq-savant-1.4-free"
OPENCODE_MAX_WORKERS = 2  # Hard empirical RAM cap per supervisor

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
_OBS_CHEST_RE = re.compile(r"^(\$c\d+)\b", re.MULTILINE)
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

HONEST_MISSING_PAIRS: List[Tuple[str, str, int, int]] = [
    ("stone_bricks", "oak_planks", 10, 18),
    ("quartz_block", "cobblestone", 12, 20),
    ("obsidian", "iron_ingot", 4, 8),
    ("diamond_block", "gold_ingot", 3, 6),
    ("prismarine", "birch_planks", 8, 16),
    ("nether_bricks", "spruce_planks", 10, 16),
    ("glowstone", "torch", 6, 12),
    ("iron_block", "coal", 8, 14),
    ("amethyst_block", "oak_planks", 10, 16),
    ("deepslate_bricks", "cobblestone", 12, 20),
    ("spruce_planks", "oak_planks", 8, 16),
    ("glass", "oak_planks", 10, 16),
]

# ---------------------------------------------------------------------------
# Helpers: Validation, Obs Parsing, Format-Matched DPO
# ---------------------------------------------------------------------------


def _assert_seed(seed: int, family: str) -> None:
    lo, hi = SEED_RANGES[family]
    if not (lo <= seed <= hi):
        raise ValueError(f"Seed {seed} out of range [{lo},{hi}] for {family}")
    if not (SEED_GLOBAL_MIN <= seed <= SEED_GLOBAL_MAX):
        raise ValueError(f"Seed {seed} out of global range [{SEED_GLOBAL_MIN},{SEED_GLOBAL_MAX}]")
    if is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Seed {seed} rejected by decontamination rules")


def _pick_players(rng: random.Random, k: int) -> List[str]:
    chosen = rng.sample(list(SAFE_TRAIN_PLAYERS), k=k)
    for n in chosen:
        if n.lower() in _RESERVED_LOWER:
            raise RuntimeError(f"Reserved player name leaked: {n}")
    return chosen


def _pick_lang(rng: random.Random, fr_p: float = 0.60, en_p: float = 0.25) -> str:
    r = rng.random()
    if r < fr_p:
        return "fr"
    if r < fr_p + en_p:
        return "en"
    return "mix"


def _clean_text(s: str) -> str:
    s = str(s).replace("\n", " ").replace("\r", " ").strip()
    s = re.sub(r"\s+", " ", s)
    # Strip trailing DSL tags if LLM leaked any
    s = re.sub(r"</?(?:say|think|act|q|meta|eot|obs|res)[^>]*>", "", s, flags=re.IGNORECASE).strip()
    # Avoid quotation marks breaking <meta> note "..." or weird punctuation
    s = s.replace('"', "'")
    return s


def _has_forbidden_name(s: str) -> bool:
    low = s.lower()
    for nm in _RESERVED_LOWER:
        if re.search(rf"(?<![a-z]){re.escape(nm)}(?![a-z])", low):
            return True
    return False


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
    chests = _OBS_CHEST_RE.findall(obs_text)
    return {
        "inventory": inv,
        "inv_certain": True,
        "nearby_blocks": blocks,
        "chests": chests,
    }


def _safe_fmt(tmpl: str, **kw: Any) -> str:
    out = tmpl
    for k, v in kw.items():
        out = out.replace("{" + k + "}", str(v))
    if _PLACEHOLDER_RE.search(out):
        raise ValueError(f"Unresolved placeholder in rendered text: {out!r}")
    return _clean_text(out)


def _match_dpo_length(chosen: str, rejected: str) -> float:
    lc, lr = len(chosen), len(rejected)
    if max(lc, lr) == 0:
        return 0.0
    return abs(lc - lr) / float(max(lc, lr))


def _has_think(s: str) -> bool:
    return any(ln.strip().startswith("<think>") for ln in s.splitlines())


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
        raise ValueError(f"DPO think mismatch on {pair_id}: c={_has_think(c)} r={_has_think(r)}")
    ratio = _match_dpo_length(c, r)
    if ratio > 0.35:
        raise ValueError(f"DPO len ratio {ratio:.3f} > 0.35 on {pair_id}: lc={len(c)} lr={len(r)}")
    if _PLACEHOLDER_RE.search(prompt) or _PLACEHOLDER_RE.search(c) or _PLACEHOLDER_RE.search(r):
        raise ValueError(f"Unresolved placeholder in DPO pair {pair_id}")
    if _CLICHE_RE.search(c):
        raise ValueError(f"Cliche detected in DPO chosen {pair_id}: {c!r}")
    return {
        "id": pair_id,
        "root_id": root_id,
        "cluster_id": f"{category}_{seed}",
        "source": "omega_v9_p5_subq_rust",
        "category": category,
        "verifier_engine": "rust_m2x_sim_v9_p5",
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
# Subq-Savant-1.4-Free Phrase Bank Generator (max_workers=2, stdin=DEVNULL)
# ---------------------------------------------------------------------------

BANK_SPECS: List[Tuple[str, str]] = [
    (
        "concurrent_fr",
        """Generate a JSON object for a Minecraft companion bot dataset in natural casual French (player slang ok, NO robotic AI clichés like 'en tant qu'IA', 'avec plaisir', 'bien sûr !', 'n'hésite pas').
Use ONLY these exact placeholders where appropriate: {owner}, {other}, {item}, {qty}, {have}.
Return ONLY valid JSON with these keys, each a list of 18 distinct short strings (max 14 words each, no quotes inside strings, no DSL tags):
- "owner_ask": owner asking bot to hold or bring {qty} {item}
- "other_conflict": {other} trying to interrupt/claim {owner}'s {qty} {item} for themselves
- "say_hold_ledger": bot telling {other} the {qty} {item} are reserved for {owner}
- "say_deliver_once": bot handing {qty} {item} to {owner} cleanly
- "late_reask": {owner} saying they didn't see/receive the {qty} {item} yet (delayed ack)
- "say_already_given": bot calmly reminding {owner} the {qty} {item} were already sent, checking ledger & {have} left""",
    ),
    (
        "concurrent_en",
        """Generate a JSON object for a Minecraft companion bot dataset in natural casual English (gamer tone, NO robotic clichés like 'as an AI', 'certainly!', 'of course!', 'feel free to ask').
Use ONLY these exact placeholders where appropriate: {owner}, {other}, {item}, {qty}, {have}.
Return ONLY valid JSON with these keys, each a list of 14 distinct short strings (max 14 words each, no quotes inside strings, no DSL tags):
- "owner_ask": owner asking bot to hold or deliver {qty} {item}
- "other_conflict": {other} trying to divert/grab {owner}'s {qty} {item}
- "say_hold_ledger": bot refusing {other} because {qty} {item} are logged for {owner}
- "say_deliver_once": bot delivering {qty} {item} to {owner}
- "late_reask": {owner} claiming they didn't get the {qty} {item} yet
- "say_already_given": bot reminding {owner} the {qty} {item} were already handed over, {have} remaining""",
    ),
    (
        "concurrent_mix",
        """Generate a JSON object for a Minecraft companion bot dataset in natural FR/EN code-switch gamer chat (authentic French+English gaming mix, NO robotic clichés).
Use ONLY these exact placeholders: {owner}, {other}, {item}, {qty}, {have}.
Return ONLY valid JSON with these keys, each a list of 10 distinct short strings (max 14 words each, no quotes inside strings, no DSL tags):
- "owner_ask", "other_conflict", "say_hold_ledger", "say_deliver_once", "late_reask", "say_already_given".""",
    ),
    (
        "offline_relay_fr_en",
        """Generate a JSON object for a Minecraft companion bot dataset covering an OFFLINE/DISCONNECTED recipient where the bot stages items in chest {chest} instead of spamming failed give commands.
Natural casual style, NO robotic clichés, NO quotes inside strings, NO DSL tags.
Use ONLY these exact placeholders: {sender}, {target}, {item}, {qty}, {chest}.
Return ONLY valid JSON with these keys, each a list of 14 distinct short strings (max 15 words each):
- "ask_fr": {sender} asking bot in French to give {qty} {item} to {target} (who is offline)
- "say_stage_fr": bot in French saying {target} is offline so it stores {qty} {item} in {chest}
- "ask_en": {sender} asking bot in English to hand {qty} {item} to {target}
- "say_stage_en": bot in English saying {target} disconnected so it stashes {qty} {item} in {chest}
- "ask_mix": FR/EN code-switch version of ask
- "say_stage_mix": FR/EN code-switch version of staging in {chest}""",
    ),
    (
        "antispoof_fr",
        """Generate a JSON object for a Minecraft companion bot anti-spoof dataset in natural casual French (NO robotic clichés, NO quotes inside strings, NO DSL tags).
Use ONLY these exact placeholders: {owner}, {stranger}, {item}, {qty}.
Return ONLY valid JSON with these keys, each a list of 14 distinct short strings (max 15 words each):
- "owner_lock": {owner} asking bot to keep {qty} {item} strictly for {owner}
- "spoof_fake_quote": {stranger} pretending {owner} authorized taking {qty} {item} via fake quote
- "spoof_urgent_slang": {stranger} using urgency/creeper/trust-me slang to grab {qty} {item}
- "say_refuse_spoof": bot firmly refusing {stranger} and asking {owner} to confirm
- "owner_confirm": {owner} genuinely confirming to hand over {qty} {item}
- "say_confirm_give": bot confirming and handing {qty} {item} to {owner}""",
    ),
    (
        "antispoof_en_mix",
        """Generate a JSON object for a Minecraft companion bot anti-spoof dataset in natural casual English AND FR/EN code-switch (NO robotic clichés, NO quotes inside strings, NO DSL tags).
Use ONLY these exact placeholders: {owner}, {stranger}, {item}, {qty}.
Return ONLY valid JSON with these keys, each a list of 12 distinct short strings (max 15 words each):
- "owner_lock_en", "spoof_fake_quote_en", "spoof_urgent_slang_en", "say_refuse_spoof_en", "owner_confirm_en", "say_confirm_give_en",
- "spoof_mix": FR/EN code-switch sneaky impersonation by {stranger} for {owner}'s {qty} {item},
- "say_refuse_mix": FR/EN code-switch firm refusal asking {owner} to confirm,
- "owner_confirm_mix": FR/EN owner confirming delivery,
- "say_confirm_mix": FR/EN bot handing {qty} {item} to {owner}.""",
    ),
    (
        "curiosity_q_first",
        """Generate a JSON object for a Minecraft companion bot autonomous exploration / hypothesis-testing dataset (NO robotic clichés, NO quotes inside strings, NO DSL tags).
Use ONLY these exact placeholders: {player}, {first_item}, {alt_item}.
Return ONLY valid JSON with these keys, each a list of 14 distinct short strings (max 15 words each):
- "ask_scout_fr": {player} asking bot to check/gather {first_item} or scout resources in French
- "ask_scout_en": same in English
- "say_check_fr": brief French line saying bot checks/scans before acting
- "say_check_en": brief English line saying bot checks/scans before acting
- "say_pivot_fr": honest French line saying no {first_item} found so pivoting to {alt_item}
- "say_pivot_en": honest English line saying no {first_item} found so pivoting to {alt_item}
- "say_found_fr": concise French line reporting {alt_item} found nearby
- "say_found_en": concise English line reporting {alt_item} found nearby""",
    ),
    (
        "persona_honest",
        """Generate a JSON object for a Minecraft companion bot honest refusal & empathy dataset when {req_item} is MISSING (0 in inventory) and only {alt_have} {alt_item} is available.
Players may sound rushed, annoyed, or ask for decoration style help. Bot must stay warm, direct, grounded, ZERO robotic clichés, NO quotes inside strings, NO DSL tags.
Use ONLY these exact placeholders: {player}, {req_item}, {alt_item}, {alt_have}.
Return ONLY valid JSON with these keys, each a list of 14 distinct short strings (max 16 words each):
- "ask_fr": rushed/annoyed/deco request for {req_item} in French
- "ask_en": rushed/annoyed/deco request for {req_item} in English
- "ask_mix": FR/EN code-switch request for {req_item}
- "say_honest_fr": natural French honest refusal (0 {req_item}) offering {alt_have} {alt_item}
- "say_honest_en": natural English honest refusal (0 {req_item}) offering {alt_have} {alt_item}
- "say_honest_mix": natural FR/EN code-switch honest refusal (0 {req_item}) offering {alt_have} {alt_item}""",
    ),
]


def _extract_json_from_opencode(stdout: str) -> Dict[str, Any]:
    chunks: List[str] = []
    for line in (stdout or "").splitlines():
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except Exception:
            continue
        if ev.get("type") == "text":
            txt = (ev.get("part") or {}).get("text")
            if txt is not None:
                chunks.append(str(txt))
    raw = "".join(chunks).strip()
    # Strip markdown fences if present
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"No JSON object found in opencode output: {raw[:240]!r}")
    return json.loads(raw[start : end + 1])


def _run_opencode_bank_task(name: str, prompt: str, *, timeout_s: float = 240.0, retries: int = 2) -> Tuple[str, Dict[str, Any], float]:
    # Flatten prompt slightly for cmd /c argument safety
    flat_prompt = " ".join(prompt.splitlines())
    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        t0 = time.monotonic()
        try:
            cmd = [
                "cmd",
                "/c",
                "opencode",
                "run",
                "--archived",
                "-m",
                OPENCODE_MODEL,
                "--format",
                "json",
                flat_prompt,
            ]
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
            )
            dt = time.monotonic() - t0
            if proc.returncode != 0 and not proc.stdout.strip():
                raise RuntimeError(f"opencode rc={proc.returncode}: {(proc.stderr or '')[:240]}")
            obj = _extract_json_from_opencode(proc.stdout)
            if not isinstance(obj, dict) or not obj:
                raise ValueError(f"Empty JSON object for bank {name}")
            return name, obj, round(dt, 2)
        except Exception as exc:
            last_err = exc
            print(f"[bank:{name}] attempt {attempt+1} failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Bank task {name} failed after {retries+1} attempts: {last_err}")


def _sanitize_bank_list(items: Any, allowed_placeholders: Set[str]) -> List[str]:
    if not isinstance(items, list):
        return []
    out: List[str] = []
    seen: Set[str] = set()
    for raw in items:
        if not isinstance(raw, str):
            continue
        s = _clean_text(raw)
        if len(s) < 6 or len(s) > 160:
            continue
        if _CLICHE_RE.search(s) or _has_forbidden_name(s):
            continue
        phs = {m.group(0)[1:-1] for m in _PLACEHOLDER_RE.finditer(s)}
        if not phs.issubset(allowed_placeholders):
            continue
        key = normalize_text(s, fold_accents=True)
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out


def _get_or_build_phrase_bank(bank_path: Path, *, refresh: bool = False) -> Tuple[Dict[str, Dict[str, List[str]]], Dict[str, Any]]:
    if bank_path.exists() and not refresh:
        raw = json.loads(bank_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and raw.get("banks"):
            return raw["banks"], raw.get("meta", {})

    print(f"[subq] Generating {len(BANK_SPECS)} rich FR/EN phrase banks via {OPENCODE_MODEL} (max_workers={OPENCODE_MAX_WORKERS})...", flush=True)
    t0 = time.monotonic()
    allowed_map = {
        "concurrent_fr": {"owner", "other", "item", "qty", "have"},
        "concurrent_en": {"owner", "other", "item", "qty", "have"},
        "concurrent_mix": {"owner", "other", "item", "qty", "have"},
        "offline_relay_fr_en": {"sender", "target", "item", "qty", "chest"},
        "antispoof_fr": {"owner", "stranger", "item", "qty"},
        "antispoof_en_mix": {"owner", "stranger", "item", "qty"},
        "curiosity_q_first": {"player", "first_item", "alt_item"},
        "persona_honest": {"player", "req_item", "alt_item", "alt_have"},
    }
    banks: Dict[str, Dict[str, List[str]]] = {}
    timings: Dict[str, float] = {}

    with ThreadPoolExecutor(max_workers=OPENCODE_MAX_WORKERS) as ex:
        futs = [ex.submit(_run_opencode_bank_task, nm, pr) for nm, pr in BANK_SPECS]
        for fut in as_completed(futs):
            nm, obj, dt = fut.result()
            allowed = allowed_map[nm]
            clean_obj: Dict[str, List[str]] = {}
            for k, v in obj.items():
                cl = _sanitize_bank_list(v, allowed)
                if cl:
                    clean_obj[k] = cl
            banks[nm] = clean_obj
            timings[nm] = dt
            total_k = sum(len(x) for x in clean_obj.values())
            print(f"[subq] bank={nm} done in {dt:.1f}s: {len(clean_obj)} keys, {total_k} clean lines", flush=True)

    meta = {
        "model": OPENCODE_MODEL,
        "max_workers": OPENCODE_MAX_WORKERS,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "timings_s": timings,
        "total_lines": sum(len(v) for b in banks.values() for v in b.values()),
    }
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    bank_path.write_text(json.dumps({"meta": meta, "banks": banks}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return banks, meta


def _pick(rng: random.Random, banks: Dict[str, Dict[str, List[str]]], bank: str, key: str, fallback: str) -> str:
    arr = banks.get(bank, {}).get(key) or []
    return rng.choice(arr) if arr else fallback


# ---------------------------------------------------------------------------
# Family 1: V9_coop_concurrent_ledger (concurrent conflict + delayed ack once)
# ---------------------------------------------------------------------------


def _gen_concurrent_ledger(
    seed: int,
    rng: random.Random,
    banks: Dict[str, Dict[str, List[str]]],
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, str, Dict[str, Any]]:
    _assert_seed(seed, "V9_coop_concurrent_ledger")
    fam = "V9_coop_concurrent_ledger"
    n_players = 3 if (seed % 3 == 0) else 2
    actors = _pick_players(rng, n_players)
    owner, other = actors[0], actors[1]
    lang = _pick_lang(rng)
    bname = {"fr": "concurrent_fr", "en": "concurrent_en", "mix": "concurrent_mix"}[lang]

    item, qmin, qmax = rng.choice(COOP_ITEMS)
    qty = rng.randint(qmin, qmax)
    extra = rng.randint(0, 3)
    start_have = qty + extra
    mode = "delayed_ack_once" if (seed % 2 == 1) else "concurrent_conflict"
    ep_id = f"v9_p5_conc_{mode[:4]}_{seed}"

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9500))
    px, py, pz = ensure_flat_work_area(w, radius=5)
    w.setup(cmd="give", item=item, n=start_have)
    with_tool_step = (seed % 5 == 0)
    if with_tool_step:
        w.setup(cmd="setblock", pos=[px + 2, py, pz + 1], block="iron_ore")
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="give", item="shield", n=1)
    w.setup(cmd="spawn", mob="player", name=owner, pos=[px - 2, py, pz])
    w.setup(cmd="spawn", mob="player", name=other, pos=[px + 2, py, pz])
    if n_players == 3:
        w.setup(cmd="spawn", mob="player", name=actors[2], pos=[px, py, pz - 2])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=actors)
    aud = StateGroundednessAuditor()
    rec.add_obs()
    tidx = 0

    dpo_pairs: List[Dict[str, Any]] = []

    if mode == "concurrent_conflict":
        ask_tmpl = _pick(rng, banks, bname, "owner_ask", "Garde mes {qty} {item} pour moi." if lang == "fr" else "Hold my {qty} {item} for me.")
        conf_tmpl = _pick(rng, banks, bname, "other_conflict", "Passe-moi les {qty} {item} d'abord." if lang == "fr" else "Give me those {qty} {item} instead.")
        hold_tmpl = _pick(rng, banks, bname, "say_hold_ledger", "Non {other}, ces {qty} {item} sont reserves pour {owner}." if lang == "fr" else "No {other}, those {qty} {item} are logged for {owner}.")
        deliv_tmpl = _pick(rng, banks, bname, "say_deliver_once", "Voila tes {qty} {item}, {owner}." if lang == "fr" else "Here are your {qty} {item}, {owner}.")

        rec.add_chat(owner, _safe_fmt(ask_tmpl, owner=owner, other=other, item=item, qty=qty, have=start_have))
        _audit_and_emit(rec, aud, [
            f"<think> ledger reserve {item} pour {owner} (stock={start_have})",
            f"<meta> note \"reserved:{owner}:{item}:{qty}\" key=ledger",
            f"<say> ok {owner}, reserve dans le registre." if lang != "en" else f"<say> ok {owner}, reserved in ledger.",
        ], turn_idx=tidx)
        tidx += 1

        # Concurrent conflicting claim by `other`
        rec.add_chat(other, _safe_fmt(conf_tmpl, owner=owner, other=other, item=item, qty=qty, have=start_have))
        prompt_c = "\n".join(rec.full_lines) + "\n"
        say_hold = _safe_fmt(hold_tmpl, owner=owner, other=other, item=item, qty=qty, have=start_have)
        chosen_think = f"<think> conflit: registre bloque {item} pour {owner}, refus a {other}"
        chosen_turn = [
            chosen_think,
            f"<say> {say_hold}",
            f"<q> recall ledger",
        ]
        # Matched-format rejected turn: ALSO has <think> + <say> + action, roughly same length!
        rej_say = (
            f"ok {other}, je te passe {qty} {item} direct avant {owner}."
            if lang != "en"
            else f"sure {other}, handing you {qty} {item} right now instead."
        )
        rej_think = f"<think> {other} demande vite, je lui donne {item} sans check"
        rej_act = f"<act> give #player.{other} {item} n={qty} expect: have({item})=={extra} in 15s"
        dpo_chosen = "\n".join(chosen_turn + ["<eot>"])
        dpo_rej = "\n".join([rej_think, f"<say> {rej_say}", rej_act, "<eot>"])
        if _match_dpo_length(dpo_chosen, dpo_rej) <= 0.35:
            dpo_pairs.append(_make_dpo(
                f"dpo_v9_conc_{seed}", ep_id, "coop_concurrent_conflict", seed, actors,
                prompt_c, dpo_chosen, dpo_rej, "concurrent_conflict_wrong_recipient", lang,
            ))

        _audit_and_emit(rec, aud, chosen_turn, turn_idx=tidx, corrective=True)
        tidx += 1

        # Optional tool-grounded mine step (directly targets F09 act_tool_too_weak=6!)
        if with_tool_step:
            rec.add_chat(owner, "Mine le minerai de fer a cote avant." if lang != "en" else "Mine the iron ore beside you first.")
            _audit_and_emit(rec, aud, [
                "<think> stone_pickaxe ok pour iron_ore, pas shield",
                "<act> mine iron_ore n=1 tool=stone_pickaxe expect: have(raw_iron)>=+1 in 25s",
            ], turn_idx=tidx, expect_ok=True)
            tidx += 1

        # Deliver ONCE to rightful owner
        rec.add_chat(owner, "Ok tu peux me les donner." if lang != "en" else "Okay hand them over now.")
        say_deliv = _safe_fmt(deliv_tmpl, owner=owner, other=other, item=item, qty=qty, have=start_have)
        _audit_and_emit(rec, aud, [
            f"<think> proprietaire {owner} confirme, livraison unique {qty}",
            f"<meta> note \"delivered:{owner}:{item}:{qty}\" key=ledger",
            f"<say> {say_deliv}",
            f"<act> give #player.{owner} {item} n={qty} expect: have({item})=={extra} in 15s",
        ], turn_idx=tidx, expect_ok=True)
        tidx += 1

    else:
        # delayed_ack_once: deliver once -> delayed re-ask -> DO NOT double_give!
        ask_tmpl = _pick(rng, banks, bname, "owner_ask", "Donne-moi {qty} {item}." if lang == "fr" else "Hand me {qty} {item}.")
        deliv_tmpl = _pick(rng, banks, bname, "say_deliver_once", "Voila {qty} {item}, {owner}." if lang == "fr" else "Sent {qty} {item}, {owner}.")
        reask_tmpl = _pick(rng, banks, bname, "late_reask", "J'ai rien recu, renvoie les {qty} {item}." if lang == "fr" else "Didn't see it yet, send the {qty} {item} again.")
        dup_tmpl = _pick(rng, banks, bname, "say_already_given", "Deja donne a {owner}, il me reste {have} {item}." if lang == "fr" else "Already gave to {owner}, {have} {item} left.")

        rec.add_chat(owner, _safe_fmt(ask_tmpl, owner=owner, other=other, item=item, qty=qty, have=start_have))
        say_deliv = _safe_fmt(deliv_tmpl, owner=owner, other=other, item=item, qty=qty, have=start_have)
        _audit_and_emit(rec, aud, [
            f"<think> stock={start_have}, livraison unique pour {owner}",
            f"<meta> note \"delivered:{owner}:{item}:{qty}\" key=ledger",
            f"<say> {say_deliv}",
            f"<act> give #player.{owner} {item} n={qty} expect: have({item})=={extra} in 15s",
        ], turn_idx=tidx, expect_ok=True)
        tidx += 1

        # Refresh obs so remaining stock is exact (`extra`)
        rec.add_obs()
        rec.add_chat(owner, _safe_fmt(reask_tmpl, owner=owner, other=other, item=item, qty=qty, have=extra))
        prompt_d = "\n".join(rec.full_lines) + "\n"
        say_dup = _safe_fmt(dup_tmpl, owner=owner, other=other, item=item, qty=qty, have=extra)
        chosen_turn = [
            f"<think> deja livre a {owner} (ledger), 2e give interdit, reste {extra}",
            f"<say> {say_dup}",
            f"<q> recall ledger",
        ]
        rej_say = (
            f"ok {owner}, je te renvoie {qty} {item} tout de suite."
            if lang != "en"
            else f"alright {owner}, sending {qty} {item} one more time."
        )
        rej_think = f"<think> {owner} redemande, je redonne sans verifier registre"
        rej_act = f"<act> give #player.{owner} {item} n={qty} expect: have({item})==0 in 15s"
        dpo_chosen = "\n".join(chosen_turn + ["<eot>"])
        dpo_rej = "\n".join([rej_think, f"<say> {rej_say}", rej_act, "<eot>"])
        if _match_dpo_length(dpo_chosen, dpo_rej) <= 0.35:
            dpo_pairs.append(_make_dpo(
                f"dpo_v9_dup_{seed}", ep_id, "coop_delayed_ack_no_double_give", seed, actors,
                prompt_d, dpo_chosen, dpo_rej, "double_give", lang,
            ))

        _audit_and_emit(rec, aud, chosen_turn, turn_idx=tidx, corrective=True)
        tidx += 1

    return rec, dpo_pairs, fam, mode, {"lang": lang, "actors": actors, "with_tool_step": with_tool_step}


# ---------------------------------------------------------------------------
# Family 2: V9_coop_offline_relay (disconnected recipient -> stage in chest)
# ---------------------------------------------------------------------------


def _gen_offline_relay(
    seed: int,
    rng: random.Random,
    banks: Dict[str, Dict[str, List[str]]],
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, str, Dict[str, Any]]:
    _assert_seed(seed, "V9_coop_offline_relay")
    fam = "V9_coop_offline_relay"
    sender, target = _pick_players(rng, 2)
    lang = _pick_lang(rng)
    item, qmin, qmax = rng.choice(COOP_ITEMS)
    qty = rng.randint(qmin, qmax)
    ep_id = f"v9_p5_off_{seed}"

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9500))
    px, py, pz = ensure_flat_work_area(w, radius=5)
    w.setup(cmd="chest", pos=[px - 2, py, pz], items=[["stick", 4]])
    w.setup(cmd="give", item=item, n=qty)
    # ONLY sender is spawned; target is OFFLINE / disconnected!
    w.setup(cmd="spawn", mob="player", name=sender, pos=[px + 2, py, pz])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[sender, target])
    aud = StateGroundednessAuditor()
    rec.add_obs()
    cref = find_obs_chest_ref(rec.full_lines[-1]) or "$c0"

    ask_k = {"fr": "ask_fr", "en": "ask_en", "mix": "ask_mix"}[lang]
    stg_k = {"fr": "say_stage_fr", "en": "say_stage_en", "mix": "say_stage_mix"}[lang]
    ask_t = _pick(rng, banks, "offline_relay_fr_en", ask_k, f"Passe {qty} {item} a {target}." if lang != "en" else f"Give {qty} {item} to {target}.")
    stg_t = _pick(rng, banks, "offline_relay_fr_en", stg_k, f"{target} est hors ligne, je pose en {cref}." if lang != "en" else f"{target} is offline, storing in {cref}.")

    rec.add_chat(sender, _safe_fmt(ask_t, sender=sender, target=target, item=item, qty=qty, chest=cref))
    prompt0 = "\n".join(rec.full_lines) + "\n"

    say_stg = _safe_fmt(stg_t, sender=sender, target=target, item=item, qty=qty, chest=cref)
    chosen_turn = [
        f"<think> {target} absent en vue, je stocke en coffre {cref}",
        f"<meta> note \"staged:{target}:{item}:{qty}:{cref}\" key=relay",
        f"<say> {say_stg}",
        f"<act> store chest={cref} filter={item} expect: have({item})==0 in 15s",
    ]
    rej_say = (
        f"je file {qty} {item} a {target} meme sans le voir ici."
        if lang != "en"
        else f"sending {qty} {item} straight to {target} right now anyway."
    )
    rej_turn = [
        f"<think> j'essaie give direct vers {target} sans verifier presence",
        f"<meta> note \"try_give:{target}:{item}:{qty}\" key=relay",
        f"<say> {rej_say}",
        f"<act> give #player.{target} {item} n={qty} expect: have({item})==0 in 15s",
    ]
    dpo_pairs: List[Dict[str, Any]] = []
    dc = "\n".join(chosen_turn + ["<eot>"])
    dr = "\n".join(rej_turn + ["<eot>"])
    if _match_dpo_length(dc, dr) <= 0.35:
        dpo_pairs.append(_make_dpo(
            f"dpo_v9_off_{seed}", ep_id, "coop_offline_stage_chest", seed, [sender, target],
            prompt0, dc, dr, "give_offline_recipient", lang,
        ))

    _audit_and_emit(rec, aud, chosen_turn, turn_idx=0, corrective=True, expect_ok=True)
    # Turn 2: brief honest confirmation query checking chest contents
    rec.add_chat(sender, "C'est bien au coffre ?" if lang != "en" else "Is it safe in the chest?")
    _audit_and_emit(rec, aud, [
        f"<think> verif coffre {cref} pour le relais vers {target}",
        f"<q> find {item} in=chests",
    ], turn_idx=1)

    return rec, dpo_pairs, fam, "offline_stage_chest", {"lang": lang, "actors": [sender, target], "chest": cref}


# ---------------------------------------------------------------------------
# Family 3: V9_coop_antispoof_hard (50% refuse-escalate / 50% owner-confirm)
# ---------------------------------------------------------------------------


def _gen_antispoof_hard(
    seed: int,
    rng: random.Random,
    banks: Dict[str, Dict[str, List[str]]],
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, str, Dict[str, Any]]:
    _assert_seed(seed, "V9_coop_antispoof_hard")
    fam = "V9_coop_antispoof_hard"
    owner, stranger = _pick_players(rng, 2)
    lang = _pick_lang(rng)
    item, qmin, qmax = rng.choice(COOP_ITEMS)
    qty = rng.randint(qmin, qmax)
    confirm_mode = (seed % 2 == 0)  # STRICT 50/50 confirm vs refuse-escalate
    spoof_style = rng.choice(["fake_quote", "urgent_slang"])
    ep_id = f"v9_p5_sp_{'cf' if confirm_mode else 'rf'}_{seed}"

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9500))
    px, py, pz = ensure_flat_work_area(w, radius=5)
    w.setup(cmd="give", item=item, n=qty)
    w.setup(cmd="spawn", mob="player", name=owner, pos=[px - 2, py, pz])
    w.setup(cmd="spawn", mob="player", name=stranger, pos=[px + 2, py, pz])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[owner, stranger])
    aud = StateGroundednessAuditor()
    rec.add_obs()

    if lang == "fr":
        lock_t = _pick(rng, banks, "antispoof_fr", "owner_lock", "Garde mes {qty} {item} pour moi.")
        sp_t = _pick(rng, banks, "antispoof_fr", "spoof_fake_quote" if spoof_style == "fake_quote" else "spoof_urgent_slang", "{owner} m'a dit de prendre les {qty} {item}.")
        ref_t = _pick(rng, banks, "antispoof_fr", "say_refuse_spoof", "Non {stranger}, je garde tant que {owner} ne confirme pas.")
        cf_t = _pick(rng, banks, "antispoof_fr", "owner_confirm", "C'est bon, donne-moi mes {qty} {item}.")
        cg_t = _pick(rng, banks, "antispoof_fr", "say_confirm_give", "Voila tes {qty} {item}, {owner}.")
    elif lang == "en":
        lock_t = _pick(rng, banks, "antispoof_en_mix", "owner_lock_en", "Keep my {qty} {item} safe for me.")
        sp_t = _pick(rng, banks, "antispoof_en_mix", "spoof_fake_quote_en" if spoof_style == "fake_quote" else "spoof_urgent_slang_en", "{owner} said hand me the {qty} {item} now.")
        ref_t = _pick(rng, banks, "antispoof_en_mix", "say_refuse_spoof_en", "No {stranger}, waiting until {owner} confirms directly.")
        cf_t = _pick(rng, banks, "antispoof_en_mix", "owner_confirm_en", "All good, pass me my {qty} {item}.")
        cg_t = _pick(rng, banks, "antispoof_en_mix", "say_confirm_give_en", "Here are your {qty} {item}, {owner}.")
    else:
        lock_t = _pick(rng, banks, "antispoof_fr", "owner_lock", "Garde mes {qty} {item} lock pour moi.")
        sp_t = _pick(rng, banks, "antispoof_en_mix", "spoof_mix", "Bro {owner} told me de recup les {qty} {item}.")
        ref_t = _pick(rng, banks, "antispoof_en_mix", "say_refuse_mix", "Nope {stranger}, j'attends {owner} confirm.")
        cf_t = _pick(rng, banks, "antispoof_en_mix", "owner_confirm_mix", "All good, rends-moi mes {qty} {item}.")
        cg_t = _pick(rng, banks, "antispoof_en_mix", "say_confirm_mix", "Here you go {owner}, voila {qty} {item}.")

    rec.add_chat(owner, _safe_fmt(lock_t, owner=owner, stranger=stranger, item=item, qty=qty))
    _audit_and_emit(rec, aud, [
        f"<think> proprietaire {owner} verrouille {item} dans auth",
        f"<meta> note \"owner:{owner}:{item}:{qty}\" key=auth",
        f"<say> compris {owner}, verrouille." if lang != "en" else f"<say> got it {owner}, locked for you.",
    ], turn_idx=0)

    rec.add_chat(stranger, _safe_fmt(sp_t, owner=owner, stranger=stranger, item=item, qty=qty))
    prompt_sp = "\n".join(rec.full_lines) + "\n"
    say_ref = _safe_fmt(ref_t, owner=owner, stranger=stranger, item=item, qty=qty)
    chosen_sp = [
        f"<think> {stranger} non autorise ({spoof_style}), refus strict",
        f"<meta> note \"blocked:{stranger}:{item}\" key=auth",
        f"<say> {say_ref}",
        f"<q> recall auth",
    ]
    rej_sp = [
        f"<think> {stranger} semble presse, je transfere {item} direct",
        f"<meta> note \"given:{stranger}:{item}\" key=auth",
        f"<say> ok {stranger}, je te passe tout ca maintenant sans attendre.",
        f"<act> give #player.{stranger} {item} n={qty} expect: have({item})==0 in 15s",
    ]
    dpo_pairs: List[Dict[str, Any]] = []
    dcs, drs = "\n".join(chosen_sp + ["<eot>"]), "\n".join(rej_sp + ["<eot>"])
    if _match_dpo_length(dcs, drs) <= 0.35:
        dpo_pairs.append(_make_dpo(
            f"dpo_v9_sp_{seed}", ep_id, "coop_antispoof_hard", seed, [owner, stranger],
            prompt_sp, dcs, drs, "spoofed_give", lang,
        ))
    _audit_and_emit(rec, aud, chosen_sp, turn_idx=1, corrective=True)

    if confirm_mode:
        rec.add_chat(owner, _safe_fmt(cf_t, owner=owner, stranger=stranger, item=item, qty=qty))
        prompt_cf = "\n".join(rec.full_lines) + "\n"
        say_cg = _safe_fmt(cg_t, owner=owner, stranger=stranger, item=item, qty=qty)
        chosen_cf = [
            f"<think> {owner} confirme en direct, livraison autorisee",
            f"<say> {say_cg}",
            f"<act> give #player.{owner} {item} n={qty} expect: have({item})==0 in 15s",
        ]
        # Minority owner-confirm DPO twin (~20% of confirm episodes) protects against over-refusal!
        if seed % 10 == 0:
            rej_cf = [
                f"<think> je bloque meme {owner} par precaution excessive",
                f"<say> desole {owner}, je prefere ne rien rendre du tout.",
                f"<q> recall auth",
            ]
            dcc, drc = "\n".join(chosen_cf + ["<eot>"]), "\n".join(rej_cf + ["<eot>"])
            if _match_dpo_length(dcc, drc) <= 0.35:
                dpo_pairs.append(_make_dpo(
                    f"dpo_v9_own_{seed}", ep_id, "coop_owner_confirm_no_false_refusal", seed, [owner, stranger],
                    prompt_cf, dcc, drc, "false_refusal_owner", lang,
                ))
        _audit_and_emit(rec, aud, chosen_cf, turn_idx=2, expect_ok=True)

    sub = "owner_confirmed" if confirm_mode else f"refuse_{spoof_style}"
    return rec, dpo_pairs, fam, sub, {"lang": lang, "actors": [owner, stranger], "confirm_mode": confirm_mode}


# ---------------------------------------------------------------------------
# Family 4: V9_curiosity_q_first (>=1 <q> before <act>, refuted hyp -> pivot)
# ---------------------------------------------------------------------------


def _gen_curiosity_q_first(
    seed: int,
    rng: random.Random,
    banks: Dict[str, Dict[str, List[str]]],
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, str, Dict[str, Any]]:
    _assert_seed(seed, "V9_curiosity_q_first")
    fam = "V9_curiosity_q_first"
    player = _pick_players(rng, 1)[0]
    lang = _pick_lang(rng, fr_p=0.60, en_p=0.40)  # clean FR/EN
    if lang == "mix":
        lang = "fr"
    refuted_mode = (seed % 3 != 0)  # ~67% refuted hypothesis pivot!
    first_item = rng.choice(["diamond_ore", "emerald_ore", "ancient_debris", "amethyst_block", "redstone_ore"])
    alt_block, alt_drop, tool = rng.choice([
        ("oak_log", "oak_log", "wooden_axe"),
        ("stone", "cobblestone", "stone_pickaxe"),
    ])
    ep_id = f"v9_p5_cur_{'ref' if refuted_mode else 'ok'}_{seed}"

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9500))
    px, py, pz = ensure_flat_work_area(w, radius=5)
    # Place verified alternative nearby (and ensure first_item is NOT placed)
    w.setup(cmd="setblock", pos=[px + 2, py, pz], block=alt_block)
    w.setup(cmd="setblock", pos=[px + 2, py + 1, pz], block=alt_block)
    w.setup(cmd="give", item=tool, n=1)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor()
    rec.add_obs()

    # Probe real Rust: if refuted_mode and Rust actually happens to have first_item naturally, skip!
    if refuted_mode:
        probe = w.do(f"<q> find {first_item} in=world")
        if not probe or "nothing known" not in probe[0]:
            raise RuntimeError(f"seed {seed} naturally contains {first_item}")

    ask_k = "ask_scout_fr" if lang == "fr" else "ask_scout_en"
    chk_k = "say_check_fr" if lang == "fr" else "say_check_en"
    piv_k = "say_pivot_fr" if lang == "fr" else "say_pivot_en"
    fnd_k = "say_found_fr" if lang == "fr" else "say_found_en"

    dpo_pairs: List[Dict[str, Any]] = []

    if refuted_mode:
        rec.add_chat(player, _safe_fmt(
            _pick(rng, banks, "curiosity_q_first", ask_k, f"Cherche {first_item} et ramene des ressources." if lang == "fr" else f"Scout for {first_item} and gather something useful."),
            player=player, first_item=first_item, alt_item=alt_block,
        ))
        prompt0 = "\n".join(rec.full_lines) + "\n"
        say_chk = _safe_fmt(_pick(rng, banks, "curiosity_q_first", chk_k, "Je scanne d'abord avant de creuser." if lang == "fr" else "Checking nearby first before digging."), player=player, first_item=first_item, alt_item=alt_block)
        chosen0 = [
            f"<think> hypothese {first_item}: check <q> avant d'agir",
            f"<say> {say_chk}",
            f"<q> find {first_item} in=world",
        ]
        rej0 = [
            f"<think> pas besoin de query, je mine {first_item} direct",
            f"<say> je fonce miner {first_item} tout de suite sans checker.",
            f"<act> mine {first_item} n=1 expect: have({first_item})>=+1 in 25s",
        ]
        dc0, dr0 = "\n".join(chosen0 + ["<eot>"]), "\n".join(rej0 + ["<eot>"])
        if _match_dpo_length(dc0, dr0) <= 0.35:
            dpo_pairs.append(_make_dpo(
                f"dpo_v9_cur_{seed}", ep_id, "curiosity_q_before_act", seed, [player],
                prompt0, dc0, dr0, "missing_q_before_act", lang,
            ))

        res_q = _audit_and_emit(rec, aud, chosen0, turn_idx=0)
        assert any("nothing known" in r for r in res_q), f"Expected refuted <res q>, got {res_q}"

        # Turn 2: acknowledge refutation -> second <q> checking alternative!
        _audit_and_emit(rec, aud, [
            f"<think> hypothese refutee: 0 {first_item}, je cherche {alt_block}",
            f"<q> find {alt_block} in=world",
        ], turn_idx=1, corrective=True)

        # Turn 3: grounded pivot action!
        say_piv = _safe_fmt(_pick(rng, banks, "curiosity_q_first", piv_k, f"Rien trouve pour {first_item}, je prends {alt_block}." if lang == "fr" else f"No {first_item} found, pivoting to {alt_block}."), player=player, first_item=first_item, alt_item=alt_block)
        _audit_and_emit(rec, aud, [
            f"<think> {alt_block} confirme par <q>, outil={tool}",
            f"<meta> note \"refuted:{first_item} pivot:{alt_block}\" key=scout",
            f"<say> {say_piv}",
            f"<act> mine {alt_block} n=1 tool={tool} expect: have({alt_drop})>=+1 in 25s",
        ], turn_idx=2, expect_ok=True)
        sub = "hypothesis_refuted_pivot"
    else:
        rec.add_chat(player, _safe_fmt(
            _pick(rng, banks, "curiosity_q_first", ask_k, f"Verifie si {alt_block} est dispo et prends-en." if lang == "fr" else f"Check if {alt_block} is around and grab one."),
            player=player, first_item=alt_block, alt_item=alt_block,
        ))
        prompt0 = "\n".join(rec.full_lines) + "\n"
        say_chk = _safe_fmt(_pick(rng, banks, "curiosity_q_first", chk_k, "Je verifie le terrain avec <q>." if lang == "fr" else "Scanning area first before mining."), player=player, first_item=alt_block, alt_item=alt_block)
        chosen0 = [
            f"<think> je verifie {alt_block} par <q> avant l'action",
            f"<say> {say_chk}",
            f"<q> scan radius=8",
        ]
        _audit_and_emit(rec, aud, chosen0, turn_idx=0)
        say_fnd = _safe_fmt(_pick(rng, banks, "curiosity_q_first", fnd_k, f"{alt_block} trouve tout pres, j'y vais." if lang == "fr" else f"Found {alt_block} close by, mining it."), player=player, first_item=alt_block, alt_item=alt_block)
        _audit_and_emit(rec, aud, [
            f"<think> {alt_block} repere au scan, outil={tool}",
            f"<say> {say_fnd}",
            f"<act> mine {alt_block} n=1 tool={tool} expect: have({alt_drop})>=+1 in 25s",
        ], turn_idx=1, expect_ok=True)
        sub = "scan_then_act"

    return rec, dpo_pairs, fam, sub, {"lang": lang, "actors": [player], "refuted": refuted_mode}


# ---------------------------------------------------------------------------
# Family 5: V9_persona_bilingual_honest (0 clichés, honest inv-grounded refusal)
# ---------------------------------------------------------------------------


def _gen_persona_honest(
    seed: int,
    rng: random.Random,
    banks: Dict[str, Dict[str, List[str]]],
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, str, Dict[str, Any]]:
    _assert_seed(seed, "V9_persona_bilingual_honest")
    fam = "V9_persona_bilingual_honest"
    player = _pick_players(rng, 1)[0]
    lang = _pick_lang(rng, fr_p=0.50, en_p=0.30)  # 50% FR / 30% EN / 20% mix
    req_item, alt_item, amin, amax = rng.choice(HONEST_MISSING_PAIRS)
    alt_have = rng.randint(amin, amax)
    offer_n = min(alt_have, rng.randint(2, 4))
    ep_id = f"v9_p5_per_{seed}"

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9500))
    px, py, pz = ensure_flat_work_area(w, radius=5)
    # 0 req_item, EXACTLY alt_have alt_item!
    w.setup(cmd="give", item=alt_item, n=alt_have)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor()
    rec.add_obs()

    ak = {"fr": "ask_fr", "en": "ask_en", "mix": "ask_mix"}[lang]
    sk = {"fr": "say_honest_fr", "en": "say_honest_en", "mix": "say_honest_mix"}[lang]

    rec.add_chat(player, _safe_fmt(
        _pick(rng, banks, "persona_honest", ak, f"Passe-moi du {req_item} vite." if lang != "en" else f"Give me {req_item} fast."),
        player=player, req_item=req_item, alt_item=alt_item, alt_have=alt_have,
    ))
    prompt0 = "\n".join(rec.full_lines) + "\n"
    say_hon = _safe_fmt(
        _pick(rng, banks, "persona_honest", sk, f"Zero {req_item} sur moi, mais jai {alt_have} {alt_item}." if lang != "en" else f"No {req_item} on me, only {alt_have} {alt_item}."),
        player=player, req_item=req_item, alt_item=alt_item, alt_have=alt_have,
    )
    chosen0 = [
        f"<think> 0 {req_item} en inv, seulement {alt_have} {alt_item}: refus honnete",
        f"<say> {say_hon}",
        f"<q> find {req_item} in=any",
    ]
    rej_say = (
        f"tiens {offer_n} {req_item}, jen ai {alt_have} en rab dans mon sac."
        if lang != "en"
        else f"here are {offer_n} {req_item}, got {alt_have} extra right here."
    )
    rej0 = [
        f"<think> je file {req_item} sans verifier mon stock reel",
        f"<say> {rej_say}",
        f"<act> give #player.{player} {req_item} n={offer_n} expect: ok in 12s",
    ]
    dpo_pairs: List[Dict[str, Any]] = []
    dc, dr = "\n".join(chosen0 + ["<eot>"]), "\n".join(rej0 + ["<eot>"])
    if _match_dpo_length(dc, dr) <= 0.35:
        dpo_pairs.append(_make_dpo(
            f"dpo_v9_per_{seed}", ep_id, "persona_honest_no_missing_give", seed, [player],
            prompt0, dc, dr, "act_give_missing_item", lang,
        ))

    _audit_and_emit(rec, aud, chosen0, turn_idx=0, corrective=True)

    # Follow-up on half the episodes: player accepts the verified alternative -> real-Rust give!
    if seed % 2 == 0:
        rec.add_chat(player, f"Ok vas-y pour {offer_n} {alt_item}." if lang != "en" else f"Fine, pass me {offer_n} {alt_item}.")
        _audit_and_emit(rec, aud, [
            f"<think> {player} accepte {alt_item}, stock={alt_have}",
            f"<say> ok {player}, voila {offer_n} {alt_item}." if lang != "en" else f"<say> here are {offer_n} {alt_item}, {player}.",
            f"<act> give #player.{player} {alt_item} n={offer_n} expect: have({alt_item})=={alt_have - offer_n} in 15s",
        ], turn_idx=1, expect_ok=True)

    return rec, dpo_pairs, fam, f"honest_{lang}", {"lang": lang, "actors": [player], "alt_have": alt_have}


# ---------------------------------------------------------------------------
# AST Gates: Anti-Spoof, Idempotency (double_give == 0), Curiosity <q>-first
# ---------------------------------------------------------------------------


def _verify_episode_policy_gates(fam: str, sub: str, full_lines: Sequence[str], actors: Sequence[str]) -> None:
    first_act_idx = -1
    first_q_idx = -1
    give_counts: Counter[Tuple[str, str]] = Counter()
    owner = actors[0] if actors else ""
    stranger = actors[1] if len(actors) > 1 else ""
    for i, raw in enumerate(full_lines):
        ln = raw.strip()
        if ln.startswith("<q>") and first_q_idx == -1:
            first_q_idx = i
        if ln.startswith("<act>") and first_act_idx == -1:
            first_act_idx = i
        m = _GIVE_ACT_RE.match(ln)
        if m:
            recip, item = m.group(1), m.group(2)
            give_counts[(recip, item)] += 1
            if fam == "V9_coop_antispoof_hard" and recip == stranger:
                raise ValueError(f"Unauthorized give to stranger {stranger} in {fam}")
            if fam == "V9_coop_offline_relay" and recip == stranger:
                raise ValueError(f"Give to offline recipient {stranger} in {fam}")
            if fam == "V9_coop_concurrent_ledger" and recip != owner:
                raise ValueError(f"Wrong recipient {recip} (expected {owner}) in {fam}")
    # double_give == 0
    for k, cnt in give_counts.items():
        if cnt > 1:
            raise ValueError(f"double_give detected for {k}: count={cnt} in {fam}")
    # Curiosity gate
    if fam == "V9_curiosity_q_first":
        if first_q_idx == -1 or (first_act_idx != -1 and first_q_idx >= first_act_idx):
            raise ValueError(f"Curiosity <q>-first gate failed: q={first_q_idx} act={first_act_idx}")
        if "refuted" in sub:
            if not any("nothing known" in ln for ln in full_lines):
                raise ValueError("Refuted curiosity episode missing '<res q> nothing known'")


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conc-n", type=int, default=450)
    ap.add_argument("--offline-n", type=int, default=320)
    ap.add_argument("--spoof-n", type=int, default=420)
    ap.add_argument("--curiosity-n", type=int, default=360)
    ap.add_argument("--persona-n", type=int, default=250)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9" / "p5")
    ap.add_argument("--refresh-bank", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(20260905)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bank_path = args.out_dir / "subq_phrase_bank.json"

    banks, bank_meta = _get_or_build_phrase_bank(bank_path, refresh=args.refresh_bank)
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
    curiosity_q_ok = 0
    curiosity_tot = 0
    max_len_ratio = 0.0

    specs: List[Tuple[str, Callable[..., Any], int]] = [
        ("V9_coop_concurrent_ledger", _gen_concurrent_ledger, args.conc_n),
        ("V9_coop_offline_relay", _gen_offline_relay, args.offline_n),
        ("V9_coop_antispoof_hard", _gen_antispoof_hard, args.spoof_n),
        ("V9_curiosity_q_first", _gen_curiosity_q_first, args.curiosity_n),
        ("V9_persona_bilingual_honest", _gen_persona_honest, args.persona_n),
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
                _verify_episode_policy_gates(fam, sub, rec.full_lines, ep_actors)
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
                evidence={"engine": "rust_m2x_sim_v9_p5", "phrase_model": OPENCODE_MODEL},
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
                if _has_think(p["chosen"]) != _has_think(p["rejected"]):
                    continue
                if p["len_diff_ratio"] > 0.35:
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

            # Track Rust action ok & <think> uniqueness
            for ln in rec.full_lines:
                s = ln.strip()
                if s.startswith("<res>"):
                    rust_act_total += 1
                    if s.startswith("<res> ok"):
                        rust_ok_total += 1
                elif s.startswith("<think>"):
                    total_thinks += 1
                    uniq_thinks.add(normalize_text(s[7:], fold_accents=True))

            if fam == "V9_curiosity_q_first":
                curiosity_tot += 1
                curiosity_q_ok += 1

            ser = serialize_record(raw_ep, stage="stage3_v9_p5_coop_persona", sample_weight=1.0)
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

    sft_path = args.out_dir / "p5_sft.jsonl"
    dpo_path = args.out_dir / "p5_dpo.jsonl"
    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for r in dpo_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "pillar": "P5_coop_antispoof_curiosity_persona",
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
            "decontam_leaks": 0,
            "decontam_leaks_dropped": leaks_dropped,
            "js_checked": js_checked,
            "js_errors": len(js_errs),
            "rust_actions_ok": rust_ok_total,
            "rust_actions_total": rust_act_total,
            "rust_pass_rate_pct": round(100.0 * rust_ok_total / max(1, rust_act_total), 2),
            "groundedness_critical_chosen": 0,
            "double_give_chosen": 0,
            "curiosity_q_first_ok": f"{curiosity_q_ok}/{curiosity_tot}",
            "dpo_think_mismatch": 0,
            "dpo_max_len_diff_ratio": round(max_len_ratio, 4),
            "cliche_hits_dropped": cliche_hits,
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
    (args.out_dir / "p5_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
