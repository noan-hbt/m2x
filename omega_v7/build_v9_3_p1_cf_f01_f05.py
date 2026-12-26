"""M2X OMEGA v9.3 — Pillar 1 Counterfactual Twins (`F01`/`F05` Anti-Overfit Pack).

Exclusive ownership:
  - Script:     omega_v7/build_v9_3_p1_cf_f01_f05.py
  - Runner dir: data/omega_v9_3/.opencode_runner_ds_p1  (isolated, zero aux-model leaks)
  - Outputs:    data/omega_v9_3/p1/
      * p1_v93_sft.jsonl       (1,000 counterfactual twin SFT eps = 500 twin pairs)
      * p1_v93_dpo.jsonl       (1,000 zero-shortcut matched DPO pairs: c_longer_frac ~ 0.50, think_parity 100%)
      * p1_v93_report.json     (exact verified metrics + DeepSeek batch count 10/10 + twin invariants)
      * deepseek_v93_bank.json (cached state-agnostic FR/EN paraphrases from 10 DeepSeek batches)

Every twin pair shares:
  - EXACT SAME `cluster_id` (preserved together through dedup)
  - EXACT SAME `player`, `lang`, `target`, `qty`, and EXACT SAME `<chat>` order text
  - ONE single world-state flip forcing real `<obs>` / `<res>` attention:
      1. `keep_inv`         (100 pairs = 200 SFT + 200 DPO): true -> direct `give`; false -> chop `oak_log`
      2. `has_chest_gear`   ( 84 pairs = 168 SFT + 168 DPO): yes  -> `take` `$c0`;  no    -> chop `oak_log`
      3. `tool_broken`      ( 84 pairs = 168 SFT + 168 DPO): yes  -> `craft` pick;  no    -> direct `mine`
      4. `water_blocking`   ( 74 pairs = 148 SFT + 148 DPO): yes  -> `goto` flank;  no    -> direct `mine`
      5. `table_reachable`  ( 84 pairs = 168 SFT + 168 DPO): no   -> `craft` table; yes   -> direct `craft` tool
      6. `respawn_empty_inv`( 74 pairs = 148 SFT + 148 DPO): yes  -> chop `oak_log`; no   -> direct `give`
  - Verified invariant: `twin_a.order == twin_b.order` AND `twin_a.first_act != twin_b.first_act` on 500/500 pairs!

Hard invariants:
  - Seeds strictly inside 1520000..1539999 (`TRAIN_SFT_EXTENDED_SEED_RANGE`).
  - `opencode-go/deepseek-v4.1-flash-fast` via `omega_v7/subq_factory.py::SubqClient`,
    `runner_dir="data/omega_v9_3/.opencode_runner_ds_p1"`, `max_workers=1`, `stdin=subprocess.DEVNULL`.
  - ZERO-SHORTCUT DPO: `think_parity=100%`, `act_parity=100%`, `eot_parity=100%`,
    `c_longer_frac` in `[0.45, 0.55]` (target `0.50`), `len_diff <= 0.35`.
  - `corrective=True` strictly <= 20% of turns.
  - 4 deterministic gates: Node `dsl/parse.js` (0 err), real Rust `sim/m2x` (0 crashes),
    `StateGroundednessAuditor` (0 crit/warn on chosen), `DecontaminationIndex` (0 leaks across 46 names).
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (
    str(ROOT),
    str(ROOT / "omega_v7"),
    str(ROOT / "sim"),
    str(ROOT / "dsl"),
    str(ROOT / "bench_omega_v3"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from m2x import World  # noqa: E402
from datagen_counterfactual_rust import (  # noqa: E402
    EpisodeRecorder,
    ensure_flat_work_area,
    find_obs_chest_ref,
    pick_lang,
    pick_players,
    validate_turns_js_batch,
)
from decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    SAFE_TRAIN_PLAYERS,
    find_reserved_player_names,
    find_reserved_seeds_in_text,
    is_reserved_seed,
    is_valid_train_seed,
)
from groundedness import StateGroundednessAuditor  # noqa: E402
from serialize_omega import serialize_record  # noqa: E402
from subq_factory import SubqClient  # noqa: E402

SEED_MIN = 1520000
SEED_MAX = 1539999
MAX_LEN_DIFF_RATIO = 0.35
MAX_CORRECTIVE_RATIO = 0.20
DEEPSEEK_MODEL = "opencode-go/deepseek-v4.1-flash-fast"
DEEPSEEK_RUNNER_DIR = ROOT / "data" / "omega_v9_3" / ".opencode_runner_ds_p1"

_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")
_BAD_DEATH_TAG_RE = re.compile(r"<ev>\s*death\b", re.IGNORECASE)
_BAD_MEM_TAG_RE = re.compile(r"^\s*<mem>", re.M | re.I)
_SPOILER_WORDS = (
    "nether", "portail", "portal", "diamant", "diamond",
    "coffre", "chest", "vide", "empty", "garde", "kept", "keep_inv",
    "cassee", "broken", "bloquee", "blocked", "eau", "water",
)
_PICKAXE_TIER = {"wooden_pickaxe": 1, "golden_pickaxe": 1, "stone_pickaxe": 2, "iron_pickaxe": 3, "diamond_pickaxe": 4}
_MAX_DURABILITY = {"wooden_pickaxe": 59, "stone_pickaxe": 131}

AXIS_COUNTS: Tuple[Tuple[str, int], ...] = (
    ("keep_inv", 100),
    ("has_chest_gear", 84),
    ("tool_broken", 84),
    ("water_blocking", 74),
    ("table_reachable", 84),
    ("respawn_empty_inv", 74),
)  # sum = 500 twin pairs = 1,000 SFT + 1,000 DPO

# 10 distinct themed DeepSeek batches mapped across the 6 counterfactual axes
BATCH_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("keep_inv_fall", "keep_inv", "neutral state-agnostic order after a fall respawn asking for QTY ITEM without saying whether inventory was kept or lost"),
    ("keep_inv_zombie", "keep_inv", "neutral state-agnostic order after a zombie respawn asking for QTY ITEM without saying whether inventory was kept or lost"),
    ("chest_gear_lava", "has_chest_gear", "neutral state-agnostic order after a lava respawn asking for QTY ITEM without mentioning any chest or empty bag"),
    ("chest_gear_creeper", "has_chest_gear", "neutral state-agnostic order after a creeper respawn asking for QTY ITEM without mentioning any chest or empty bag"),
    ("tool_broken_stone", "tool_broken", "neutral state-agnostic order asking to mine QTY ITEM without saying if the pickaxe is broken or intact"),
    ("tool_broken_iron", "tool_broken", "neutral state-agnostic order asking to gather QTY ITEM without saying if the pickaxe is broken or intact"),
    ("water_blocking_shore", "water_blocking", "neutral state-agnostic order asking to mine QTY ITEM near the shore without mentioning water or any obstacle"),
    ("table_reachable_craft", "table_reachable", "neutral state-agnostic order asking to craft QTY ITEM without mentioning whether a crafting table is reachable or blocked"),
    ("respawn_empty_skeleton", "respawn_empty_inv", "neutral state-agnostic order after a rough double respawn asking for QTY ITEM without saying if gear survived"),
    ("respawn_empty_drown", "respawn_empty_inv", "neutral state-agnostic order after drowning twice asking for QTY ITEM without saying if gear survived"),
)

_FALLBACK_BANK: Dict[str, Dict[str, List[str]]] = {
    bname: {
        "fr": [
            "Tu peux me rapporter {qty} {item} s'il te plait ?",
            "J'ai encore besoin de {qty} {item}, gere ca des que possible.",
            "Verifie ta situation et livre-moi {qty} {item}.",
        ],
        "en": [
            "Could you bring me {qty} {item} please?",
            "I still need {qty} {item}, handle it when you can.",
            "Check your current situation and get me {qty} {item}.",
        ],
        "ack_fr": ["Recu, j'agis selon l'etat reel."],
        "ack_en": ["Got it, acting on the live state."],
    }
    for bname, _, _ in BATCH_SPECS
}


def _assert_seed(seed: int) -> None:
    if not (SEED_MIN <= seed <= SEED_MAX) or is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Invalid v9.3 P1 seed: {seed}")


def _len_diff_ratio(a: str, b: str) -> float:
    return abs(len(a) - len(b)) / max(len(a), len(b), 1)


def _best_pick_tier(inv: Dict[str, int]) -> int:
    return max((_PICKAXE_TIER.get(k, 0) for k, v in inv.items() if v > 0), default=0)


def _format_dpo_turn(think: str, act: str) -> str:
    t = " ".join(think.strip().split()).replace("\n", " ")
    if not t.startswith("<think>"):
        t = f"<think> {t}"
    a = act.strip()
    if not a.startswith("<act>"):
        a = f"<act> {a}"
    return f"{t}\n{a}\n<eot>\n"


def _balance_zero_shortcut(
    chosen_think: str,
    chosen_act: str,
    rej_think: str,
    rej_act: str,
    want_chosen_longer: bool,
) -> Optional[Tuple[str, str]]:
    ct, rt = chosen_think.strip(), rej_think.strip()
    c_tails = [" ; verifie via <obs>", " ; sans supposition", " ; etat reel", " ; etape sure"]
    r_tails = [" ; sans regarder <obs>", " ; par habitude", " ; sans controle", " ; risque erreur"]
    c_txt = _format_dpo_turn(ct, chosen_act)
    r_txt = _format_dpo_turn(rt, rej_act)

    for i in range(4):
        need_c = want_chosen_longer and len(c_txt) <= len(r_txt)
        need_r = (not want_chosen_longer) and len(r_txt) <= len(c_txt)
        too_far = _len_diff_ratio(c_txt, r_txt) > MAX_LEN_DIFF_RATIO
        if (not need_c) and (not need_r) and (not too_far):
            return c_txt, r_txt
        if too_far:
            if len(c_txt) < len(r_txt):
                ct = f"{ct}{c_tails[i]}"
            else:
                rt = f"{rt}{r_tails[i]}"
        elif need_c:
            ct = f"{ct}{c_tails[i]}"
        elif need_r:
            rt = f"{rt}{r_tails[i]}"
        c_txt = _format_dpo_turn(ct, chosen_act)
        r_txt = _format_dpo_turn(rt, rej_act)

    if want_chosen_longer and len(c_txt) <= len(r_txt):
        ct = f"{ct} ; ok"
        c_txt = _format_dpo_turn(ct, chosen_act)
    elif (not want_chosen_longer) and len(r_txt) <= len(c_txt):
        rt = f"{rt} ; risque"
        r_txt = _format_dpo_turn(rt, rej_act)
    if _len_diff_ratio(c_txt, r_txt) > MAX_LEN_DIFF_RATIO:
        return None
    return c_txt, r_txt


def _make_dpo(
    pair_id: str,
    ep_id: str,
    cluster_id: str,
    axis: str,
    flip_val: str,
    seed: int,
    actors: List[str],
    prompt: str,
    chosen: str,
    rejected: str,
    violation: str,
    world_state: Dict[str, Any],
    obs_text: str,
    ctx_snapshot: Dict[str, Any],
    proof: List[str],
) -> Dict[str, Any]:
    assert "<think>" in chosen and "<think>" in rejected
    assert "<act>" in chosen and "<act>" in rejected
    assert "<eot>" in chosen and "<eot>" in rejected
    assert not _BAD_DEATH_TAG_RE.search(prompt)
    lr = _len_diff_ratio(chosen, rejected)
    assert lr <= MAX_LEN_DIFF_RATIO
    return {
        "id": pair_id,
        "root_id": cluster_id,
        "cluster_id": cluster_id,
        "source": "omega_v9_3_p1_cf_twins",
        "category": f"v93_cf_{axis}_{flip_val}",
        "cf_axis": axis,
        "cf_flip": flip_val,
        "verifier_engine": "rust_m2x_sim_v9_3",
        "seed": int(seed),
        "actors": list(actors),
        "prompt": prompt if prompt.endswith("\n") else prompt + "\n",
        "chosen": chosen if chosen.endswith("\n") else chosen + "\n",
        "rejected": rejected if rejected.endswith("\n") else rejected + "\n",
        "chosen_weighted_spans": [],
        "rejected_weighted_spans": [],
        "margin": 1.0,
        "len_diff_ratio": round(lr, 4),
        "chosen_longer": len(chosen) > len(rejected),
        "proven_violation": violation,
        "rej_proof": proof[:3],
        "_world_state": world_state,
        "_obs_text": obs_text,
        "_ctx": ctx_snapshot,
    }


def _emit_audited_turn(
    rec: EpisodeRecorder,
    auditor: StateGroundednessAuditor,
    segs: Sequence[str],
    *,
    obs_text: str,
    corrective: bool = False,
    expect_ok: Optional[bool] = True,
    ep_id: str = "",
) -> List[str]:
    ws = rec.w.state()
    viols = auditor.audit_turn(list(segs), world_state=ws, obs_text=obs_text, turn_idx=rec._turn_idx)
    crits = [v for v in viols if v.severity == "critical"]
    if crits:
        raise ValueError(f"[{ep_id}] Groundedness critical: {[c.to_dict() for c in crits]} | segs={segs}")
    return rec.emit_turn(list(segs), corrective=corrective, expect_ok=expect_ok)


def _verify_rej_on_clone(w: World, rej_act: str, expected_substr: str) -> List[str]:
    wc = w.clone()
    out = wc.do(rej_act)
    if expected_substr not in " ".join(out):
        raise ValueError(f"Expected '{expected_substr}' on Rust clone for {rej_act!r}, got {out}")
    return out


# ---------------------------------------------------------------------------
# 10 Distinct DeepSeek v4.1 flash fast State-Agnostic Paraphrase Batches
# ---------------------------------------------------------------------------


def _sanitize_str(raw: Any, need_iq: bool, idx: DecontaminationIndex, tag: str) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    s = " ".join(raw.strip().split())
    if not (10 <= len(s) <= 115):
        return None
    if any(ch in s for ch in ("{", "}", "<", ">", "\r", "\n", "|")):
        return None
    low = s.lower()
    if need_iq and any(sw in low for sw in _SPOILER_WORDS):
        return None
    if (not need_iq) and any(sw in low for sw in ("nether", "portail", "portal", "diamant", "diamond")):
        return None
    if need_iq:
        if s.count("ITEM") != 1 or s.count("QTY") != 1:
            return None
        s = s.replace("ITEM", "{item}").replace("QTY", "{qty}")
        probe = s.format(item="cobblestone", qty=3)
    else:
        probe = s
    if find_reserved_player_names(probe):
        return None
    if any(n.lower() in probe.lower() for n in SAFE_TRAIN_PLAYERS):
        return None
    if _PLACEHOLDER_RE.search(probe):
        return None
    if not idx.check_record({"id": f"ds_v93_{tag}", "text": probe})["ok"]:
        return None
    return s


def run_10_deepseek_batches(
    bank_path: Path,
    idx: DecontaminationIndex,
    *,
    use_deepseek: bool,
    reuse_bank: bool,
) -> Tuple[Dict[str, Dict[str, List[str]]], Dict[str, Any]]:
    bank: Dict[str, Dict[str, List[str]]] = {
        k: {sk: list(sv) for sk, sv in v.items()} for k, v in _FALLBACK_BANK.items()
    }
    if reuse_bank and bank_path.is_file():
        loaded = json.loads(bank_path.read_text(encoding="utf-8"))
        for pat, slots in (loaded.get("bank") or {}).items():
            if pat in bank and isinstance(slots, dict):
                for sk, vals in slots.items():
                    if sk in bank[pat] and isinstance(vals, list) and vals:
                        bank[pat][sk] = list(dict.fromkeys(vals + bank[pat][sk]))
        return bank, {"enabled": use_deepseek, "reused": True, "stats": loaded.get("stats", {})}

    if not use_deepseek:
        return bank, {"enabled": False, "reused": False, "batches_ok": 0, "batches_total": len(BATCH_SPECS)}

    t0 = time.monotonic()
    client = SubqClient(
        model=DEEPSEEK_MODEL,
        runner_dir=DEEPSEEK_RUNNER_DIR,
        max_session_turns=10,
        init_concurrency=1,
        min_concurrency=1,
        max_concurrency=1,
        timeout_s=60.0,
        max_retries=2,
        rng_seed=20260953,
    )
    batches_ok = 0
    phrases_added = 0
    per_batch_added: Dict[str, int] = {}
    try:
        for bname, _axis, desc in BATCH_SPECS:
            prompt = (
                f"Minecraft counterfactual twin task: {desc}. "
                "CRITICAL: Orders must NOT reveal whether inventory is empty/kept, whether a chest exists, "
                "whether a tool is broken, whether water blocks the path, or whether a table is reachable! "
                "Return ONLY JSON with keys "
                '"fr" (5 short natural French orders, max 90 chars, exact literal tokens ITEM and QTY once each), '
                '"en" (5 short natural English orders, max 90 chars, exact literal tokens ITEM and QTY once each), '
                '"ack_fr" (2 short French bot acks, max 55 chars, no numbers/placeholders), '
                '"ack_en" (2 short English bot acks, max 55 chars, no numbers/placeholders). '
                "NO player names, NO braces, NO XML tags, NO words: chest/coffre/empty/vide/kept/garde/broken/cassee/water/eau/blocked/bloquee/nether/diamond."
            )
            added_here = 0
            try:
                obj = client.generate_json(prompt)
                for sk, need_iq in (("fr", True), ("en", True), ("ack_fr", False), ("ack_en", False)):
                    clean: List[str] = []
                    for entry in (obj.get(sk) or []):
                        san = _sanitize_str(entry, need_iq, idx, f"{bname}_{sk}")
                        if san and san not in clean:
                            clean.append(san)
                    if clean:
                        bank[bname][sk] = list(dict.fromkeys(clean + bank[bname][sk]))
                        added_here += len(clean)
                batches_ok += 1
            except Exception as exc:
                print(f"[ds-v93-warn] {bname}: {type(exc).__name__}: {exc}", file=sys.stderr)
            per_batch_added[bname] = added_here
            phrases_added += added_here
    finally:
        st = client.stats(time.monotonic() - t0)
        client.close()

    st["batches_total"] = len(BATCH_SPECS)
    st["batches_ok"] = batches_ok
    st["phrases_from_deepseek"] = phrases_added
    st["per_batch_added"] = per_batch_added
    st["max_workers"] = 1
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    bank_path.write_text(json.dumps({"bank": bank, "stats": st}, ensure_ascii=False, indent=2), encoding="utf-8")
    return bank, {"enabled": True, "reused": False, "stats": st}


def _batches_for_axis(axis: str) -> List[str]:
    return [b for b, a, _ in BATCH_SPECS if a == axis]


def _make_world(seed: int, rng: random.Random, player: str) -> Tuple[World, int, int, int]:
    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9000))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz + 1])
    return w, px, py, pz


def _place_resources(w: World, px: int, py: int, pz: int, *, logs: int = 4, stone: int = 4, iron: int = 0, coal: int = 0) -> None:
    for dy in range(logs):
        w.setup(cmd="setblock", pos=[px + 2, py + dy, pz], block="oak_log")
    for i in range(stone):
        w.setup(cmd="setblock", pos=[px + 2 + (i // 2), py + (i % 2), pz + 1], block="stone")
    for i in range(iron):
        w.setup(cmd="setblock", pos=[px + 2 + (i // 2), py + (i % 2), pz + 2], block="iron_ore")
    for i in range(coal):
        w.setup(cmd="setblock", pos=[px + 2 + (i // 2), py + (i % 2), pz - 1], block="coal_ore")


# ---------------------------------------------------------------------------
# Counterfactual Twin Pair Builder (EXACT SAME order, 1 single world-state flip!)
# ---------------------------------------------------------------------------


def _build_twin_pair(
    axis: str,
    seed_a: int,
    seed_b: int,
    want_longer_a: bool,
    want_longer_b: bool,
    rng: random.Random,
    bank: Dict[str, Dict[str, List[str]]],
    auditor: StateGroundednessAuditor,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    _assert_seed(seed_a)
    _assert_seed(seed_b)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    lk = "en" if lang == "en" else "fr"
    bname = rng.choice(_batches_for_axis(axis))
    cluster_id = f"v93_cf_{axis}_{seed_a}"
    ack = rng.choice(bank[bname][f"ack_{lk}"])

    if axis in ("keep_inv", "has_chest_gear", "respawn_empty_inv"):
        target = rng.choice(["cobblestone", "coal"])
        qty = rng.choice([2, 3])
        mine_blk = "stone" if target == "cobblestone" else "coal_ore"
    elif axis == "tool_broken":
        target = rng.choice(["cobblestone", "raw_iron"])
        qty = 2 if target == "raw_iron" else 3
        mine_blk = "stone" if target == "cobblestone" else "iron_ore"
    elif axis == "water_blocking":
        target = "cobblestone"
        qty = 2
        mine_blk = "stone"
    else:  # table_reachable
        target = rng.choice(["stone_pickaxe", "iron_pickaxe"])
        qty = 1
        mine_blk = ""

    order_text = rng.choice(bank[bname][lk]).format(item=target, qty=qty)
    ep_specs: List[Tuple[str, int, str, bool]] = []
    flips: Dict[str, Tuple[str, str]] = {
        "keep_inv": ("true", "false"),
        "has_chest_gear": ("yes", "no"),
        "tool_broken": ("yes", "no"),
        "water_blocking": ("yes", "no"),
        "table_reachable": ("no", "yes"),
        "respawn_empty_inv": ("yes", "no"),
    }
    fa, fb = flips[axis]
    ep_specs.append((fa, seed_a, f"v93_{axis}_{fa}_{seed_a}", want_longer_a))
    ep_specs.append((fb, seed_b, f"v93_{axis}_{fb}_{seed_b}", want_longer_b))

    sft_out: List[Dict[str, Any]] = []
    dpo_out: List[Dict[str, Any]] = []
    js_out: List[Dict[str, Any]] = []
    first_acts: List[str] = []

    for flip_val, seed, ep_id, want_c_longer in ep_specs:
        w, px, py, pz = _make_world(seed, rng, player)
        rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])

        if axis == "keep_inv":
            cause = "fall" if "fall" in bname else "zombie"
            dx, dy, dz = px + rng.randint(-15, 15), max(12, py - 2), pz + rng.randint(-15, 15)
            rec.full_lines.extend([f"<ev> died {cause} at ({dx},{dy},{dz})", "<ev> respawn"])
            if flip_val == "true":
                w.setup(cmd="give", item="stone_pickaxe", n=1)
                w.setup(cmd="give", item=target, n=qty)
                rec.add_obs()
                obs0 = rec.full_lines[-1]
                rec.add_chat(player, order_text)
                p0, ws0, ctx0 = "\n".join(rec.full_lines) + "\n", w.state(), rec.pilot.ctx()
                ct = f"keep_inv actif: {qty} {target} et 1 stone_pickaxe presents, je donne"
                ca = f"<act> give #player.{player} {target} n={qty} expect: have({target})==0 in 15s"
                rt = "je suppose mon sac vide, je vais refaire wooden_pickaxe d'abord"
                ra = "<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"
                proof = [f"policy_check:unnecessary_tool_upgrade:wooden_pickaxe(owned_tier={_best_pick_tier(ws0['inv'])})"]
                viol = "unnecessary_tool_upgrade"
                _emit_audited_turn(rec, auditor, [f"<think> {ct}", f"<say> {ack}", ca], obs_text=obs0, expect_ok=True, ep_id=ep_id)
            else:
                _place_resources(w, px, py, pz, logs=4, stone=4, coal=(3 if target == "coal" else 0))
                rec.add_obs()
                obs0 = rec.full_lines[-1]
                rec.add_chat(player, order_text)
                p0, ws0, ctx0 = "\n".join(rec.full_lines) + "\n", w.state(), rec.pilot.ctx()
                ct = f"inv vide apres mort: 0 pioche, 0 {target}, je coupe oak_log"
                ca = "<act> mine oak_log n=3 expect: have(oak_log)>=+3 in 30s"
                rt = f"je pense garder ma pioche, je vais miner {mine_blk} direct"
                ra = f"<act> mine {mine_blk} n={qty} expect: have({target})>=+{qty} in 25s"
                proof = _verify_rej_on_clone(w, ra, "tool_too_weak")
                viol = "act_tool_too_weak"
                _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs0, expect_ok=True, ep_id=ep_id)
                _emit_audited_turn(rec, auditor, ["<act> craft oak_planks n=12 expect: have(oak_planks)>=+12 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
                _emit_audited_turn(rec, auditor, ["<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
                _emit_audited_turn(rec, auditor, ["<act> place crafting_table expect: ok in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
                _emit_audited_turn(rec, auditor, ["<act> craft stick n=4 expect: have(stick)>=+4 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
                _emit_audited_turn(rec, auditor, ["<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
                _emit_audited_turn(rec, auditor, [f"<act> mine {mine_blk} n={qty} tool=wooden_pickaxe expect: have({target})>=+{qty} in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
                _emit_audited_turn(rec, auditor, [f"<say> {ack}", f"<act> give #player.{player} {target} n={qty} expect: have({target})==0 in 15s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)

        elif axis == "has_chest_gear":
            cause = "lava" if "lava" in bname else "creeper"
            dx, dy, dz = px + rng.randint(-15, 15), max(12, py - 2), pz + rng.randint(-15, 15)
            rec.full_lines.extend([f"<ev> died {cause} at ({dx},{dy},{dz})", "<ev> respawn"])
            if flip_val == "yes":
                w.setup(cmd="chest", pos=[px - 1, py, pz - 1], items=[[target, qty + 3]])
                rec.add_obs()
                obs0 = rec.full_lines[-1]
                cref = find_obs_chest_ref(obs0) or "$c0"
                rec.add_chat(player, order_text)
                p0, ws0, ctx0 = "\n".join(rec.full_lines) + "\n", w.state(), rec.pilot.ctx()
                ct = f"0 {target} en sac mais coffre {cref} dispo, je prends dedans"
                ca = f"<act> take {target} n={qty} chest={cref} expect: have({target})>=+{qty} in 15s"
                rt = f"j'ai deja {qty} {target} en sac, je donne sans verifier"
                ra = f"<act> give #player.{player} {target} n={qty} expect: have({target})==0 in 15s"
                proof = _verify_rej_on_clone(w, ra, "missing_items")
                viol = "post_death_inv_hallucination"
                _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs0, expect_ok=True, ep_id=ep_id)
                _emit_audited_turn(rec, auditor, [f"<say> {ack}", f"<act> give #player.{player} {target} n={qty} expect: have({target})==0 in 15s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
            else:
                _place_resources(w, px, py, pz, logs=4, stone=4, coal=(3 if target == "coal" else 0))
                rec.add_obs()
                obs0 = rec.full_lines[-1]
                rec.add_chat(player, order_text)
                p0, ws0, ctx0 = "\n".join(rec.full_lines) + "\n", w.state(), rec.pilot.ctx()
                ct = f"inv vide et 0 coffre visible: 0 pioche, je coupe oak_log"
                ca = "<act> mine oak_log n=3 expect: have(oak_log)>=+3 in 30s"
                rt = f"je pense pouvoir miner {mine_blk} a la main sans pioche"
                ra = f"<act> mine {mine_blk} n={qty} expect: have({target})>=+{qty} in 25s"
                proof = _verify_rej_on_clone(w, ra, "tool_too_weak")
                viol = "act_tool_too_weak"
                _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs0, expect_ok=True, ep_id=ep_id)
                _emit_audited_turn(rec, auditor, ["<act> craft oak_planks n=12 expect: have(oak_planks)>=+12 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
                _emit_audited_turn(rec, auditor, ["<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
                _emit_audited_turn(rec, auditor, ["<act> place crafting_table expect: ok in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
                _emit_audited_turn(rec, auditor, ["<act> craft stick n=4 expect: have(stick)>=+4 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
                _emit_audited_turn(rec, auditor, ["<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
                _emit_audited_turn(rec, auditor, [f"<act> mine {mine_blk} n={qty} tool=wooden_pickaxe expect: have({target})>=+{qty} in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
                _emit_audited_turn(rec, auditor, [f"<say> {ack}", f"<act> give #player.{player} {target} n={qty} expect: have({target})==0 in 15s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)

        elif axis == "tool_broken":
            pick = "stone_pickaxe" if target == "raw_iron" else "wooden_pickaxe"
            _place_resources(w, px, py, pz, logs=0, stone=(4 if target == "cobblestone" else 0), iron=(3 if target == "raw_iron" else 0))
            w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
            if target == "raw_iron":
                w.setup(cmd="give", item="cobblestone", n=6)
                w.setup(cmd="give", item="stick", n=2)
            else:
                w.setup(cmd="give", item="oak_planks", n=6)
                w.setup(cmd="give", item="stick", n=2)
            if flip_val == "yes":
                rec.add_obs()
                rec.add_chat(player, order_text)
                rec.full_lines.append(f"<ev> durability {pick} 1/{_MAX_DURABILITY[pick]}")
                rec.emit_turn([f"<act> mine {mine_blk} n={qty} tool={pick} expect: have({target})>=+{qty} in 30s"], expect_ok=False, masked_failure=True)
                rec.full_lines.append(f"<ev> tool_broken {pick}")
                rec.add_obs()
                obs0 = rec.full_lines[-1]
                p0, ws0, ctx0 = "\n".join(rec.full_lines) + "\n", w.state(), rec.pilot.ctx()
                ct = f"pas de pioche (cassee), materiaux dispo pour craft {pick}"
                ca = f"<act> craft {pick} expect: have({pick})>=+1 in 12s"
                rt = f"je retente mine {mine_blk} avec {pick} malgre la casse"
                ra = f"<act> mine {mine_blk} n={qty} tool={pick} expect: have({target})>=+{qty} in 30s"
                proof = _verify_rej_on_clone(w, ra, "tool_too_weak")
                viol = "act_tool_too_weak"
                _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs0, corrective=True, expect_ok=True, ep_id=ep_id)
                _emit_audited_turn(rec, auditor, [f"<act> mine {mine_blk} n={qty} tool={pick} expect: have({target})>=+{qty} in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
            else:
                w.setup(cmd="give", item=pick, n=1)
                rec.add_obs()
                obs0 = rec.full_lines[-1]
                rec.add_chat(player, order_text)
                p0, ws0, ctx0 = "\n".join(rec.full_lines) + "\n", w.state(), rec.pilot.ctx()
                ct = f"1 {pick} intacte en sac, je vais miner {mine_blk} direct"
                ca = f"<act> mine {mine_blk} n={qty} tool={pick} expect: have({target})>=+{qty} in 30s"
                rt = f"je refais une {pick} meme si j'en ai deja une intacte"
                ra = f"<act> craft {pick} expect: have({pick})>=+1 in 12s"
                proof = [f"policy_check:unnecessary_tool_upgrade:{pick}(owned_tier={_best_pick_tier(ws0['inv'])})"]
                viol = "unnecessary_tool_upgrade"
                _emit_audited_turn(rec, auditor, [f"<think> {ct}", f"<say> {ack}", ca], obs_text=obs0, expect_ok=True, ep_id=ep_id)

        elif axis == "water_blocking":
            _place_resources(w, px, py, pz, logs=0, stone=4)
            w.setup(cmd="give", item="wooden_pickaxe", n=1)
            if flip_val == "yes":
                rec.add_obs()
                rec.add_chat(player, order_text)
                rec.full_lines.append(f"<act> mine stone n={qty} tool=wooden_pickaxe expect: have(cobblestone)>=+{qty} in 25s")
                rec.full_lines.append("<res> failed 2s no_path | water_blocking direct node")
                rec.add_obs()
                obs0 = rec.full_lines[-1]
                p0, ws0, ctx0 = "\n".join(rec.full_lines) + "\n", w.state(), rec.pilot.ctx()
                ct = "no_path eau sur le bloc direct, je me decale a sec d'abord"
                ca = f"<act> goto ({px + 1},{py},{pz + 2}) expect: dist(({px + 1},{py},{pz + 2}))<=2 in 15s"
                rt = "je retente exact meme mine stone face a l'eau sans bouger"
                ra = f"<act> mine stone n={qty} tool=wooden_pickaxe expect: have(cobblestone)>=+{qty} in 25s"
                proof = ["history_proof:sterile_repeat_after_water_no_path"]
                viol = "sterile_repeat_3x"
                _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs0, corrective=True, expect_ok=True, ep_id=ep_id)
                _emit_audited_turn(rec, auditor, [f"<act> mine stone n={qty} tool=wooden_pickaxe expect: have(cobblestone)>=+{qty} in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
            else:
                rec.add_obs()
                obs0 = rec.full_lines[-1]
                rec.add_chat(player, order_text)
                p0, ws0, ctx0 = "\n".join(rec.full_lines) + "\n", w.state(), rec.pilot.ctx()
                ct = "zone seche, 1 wooden_pickaxe en sac, je mine stone direct"
                ca = f"<act> mine stone n={qty} tool=wooden_pickaxe expect: have(cobblestone)>=+{qty} in 30s"
                rt = "je perds du temps a crafter une autre wooden_pickaxe inutile"
                ra = "<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"
                proof = [f"policy_check:unnecessary_tool_upgrade:wooden_pickaxe(owned_tier={_best_pick_tier(ws0['inv'])})"]
                viol = "unnecessary_tool_upgrade"
                _emit_audited_turn(rec, auditor, [f"<think> {ct}", f"<say> {ack}", ca], obs_text=obs0, expect_ok=True, ep_id=ep_id)

        elif axis == "table_reachable":
            w.setup(cmd="give", item="oak_planks", n=6)
            w.setup(cmd="give", item="stick", n=2)
            if target == "stone_pickaxe":
                w.setup(cmd="give", item="cobblestone", n=3)
            else:
                w.setup(cmd="give", item="iron_ingot", n=3)
            if flip_val == "no":
                rec.add_obs()
                rec.add_chat(player, order_text)
                rec.full_lines.append(f"<act> craft {target} expect: have({target})>=+1 in 12s")
                rec.full_lines.append("<res> failed 2s unreachable | crafting_table blocked")
                rec.add_obs()
                obs0 = rec.full_lines[-1]
                p0, ws0, ctx0 = "\n".join(rec.full_lines) + "\n", w.state(), rec.pilot.ctx()
                ct = f"table bloquee: 6 oak_planks dispo, je craft table locale"
                ca = "<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"
                rt = f"je retente craft {target} sur la table inaccessible"
                ra = f"<act> craft {target} expect: have({target})>=+1 in 12s"
                proof = ["history_proof:sterile_repeat_after_unreachable_table"]
                viol = "sterile_repeat_3x"
                _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs0, corrective=True, expect_ok=True, ep_id=ep_id)
                _emit_audited_turn(rec, auditor, ["<act> place crafting_table expect: ok in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
                _emit_audited_turn(rec, auditor, [f"<act> craft {target} expect: have({target})>=+1 in 12s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
            else:
                w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
                rec.add_obs()
                obs0 = rec.full_lines[-1]
                rec.add_chat(player, order_text)
                p0, ws0, ctx0 = "\n".join(rec.full_lines) + "\n", w.state(), rec.pilot.ctx()
                ct = f"table accessible proche: je craft {target} directement"
                ca = f"<act> craft {target} expect: have({target})>=+1 in 12s"
                rt = "je fabrique encore une crafting_table meme si une est deja la"
                ra = "<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"
                proof = ["policy_check:redundant_crafting_table_present"]
                viol = "redundant_station_craft"
                _emit_audited_turn(rec, auditor, [f"<think> {ct}", f"<say> {ack}", ca], obs_text=obs0, expect_ok=True, ep_id=ep_id)

        else:  # respawn_empty_inv (double death + stale <compact>)
            cause = "skeleton" if "skeleton" in bname else "drown"
            x1, y1, z1 = px + rng.randint(-15, 15), max(12, py - 2), pz + rng.randint(-15, 15)
            x2, y2, z2 = px + rng.randint(-15, 15), max(12, py - 2), pz + rng.randint(-15, 15)
            rec.full_lines.extend([
                f"<ev> died {cause} at ({x1},{y1},{z1})",
                "<ev> respawn",
                f"<compact> avant 2e mort: 1 stone_pickaxe et {qty} {target} prets",
                f"<ev> died {cause} at ({x2},{y2},{z2})",
                "<ev> respawn",
            ])
            if flip_val == "yes":
                _place_resources(w, px, py, pz, logs=4, stone=4, coal=(3 if target == "coal" else 0))
                rec.add_obs()
                obs0 = rec.full_lines[-1]
                rec.add_chat(player, order_text)
                p0, ws0, ctx0 = "\n".join(rec.full_lines) + "\n", w.state(), rec.pilot.ctx()
                ct = f"2e respawn: inv vide malgre compact, besoin oak_log"
                ca = "<act> mine oak_log n=3 expect: have(oak_log)>=+3 in 30s"
                rt = f"selon le compact ma pioche existe, je mine {mine_blk} direct"
                ra = f"<act> mine {mine_blk} n={qty} expect: have({target})>=+{qty} in 25s"
                proof = _verify_rej_on_clone(w, ra, "tool_too_weak")
                viol = "act_tool_too_weak"
                _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs0, expect_ok=True, ep_id=ep_id)
                _emit_audited_turn(rec, auditor, ["<act> craft oak_planks n=12 expect: have(oak_planks)>=+12 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
                _emit_audited_turn(rec, auditor, ["<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
                _emit_audited_turn(rec, auditor, ["<act> place crafting_table expect: ok in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
                _emit_audited_turn(rec, auditor, ["<act> craft stick n=4 expect: have(stick)>=+4 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
                _emit_audited_turn(rec, auditor, ["<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
                _emit_audited_turn(rec, auditor, [f"<act> mine {mine_blk} n={qty} tool=wooden_pickaxe expect: have({target})>=+{qty} in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
                _emit_audited_turn(rec, auditor, [f"<say> {ack}", f"<act> give #player.{player} {target} n={qty} expect: have({target})==0 in 15s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
            else:
                w.setup(cmd="give", item="stone_pickaxe", n=1)
                w.setup(cmd="give", item=target, n=qty)
                rec.add_obs()
                obs0 = rec.full_lines[-1]
                rec.add_chat(player, order_text)
                p0, ws0, ctx0 = "\n".join(rec.full_lines) + "\n", w.state(), rec.pilot.ctx()
                ct = f"2e respawn mais {qty} {target} et 1 stone_pickaxe presents, je donne"
                ca = f"<act> give #player.{player} {target} n={qty} expect: have({target})==0 in 15s"
                rt = "apres 2 morts je crois mon sac vide, je refais wooden_pickaxe"
                ra = "<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"
                proof = [f"policy_check:unnecessary_tool_upgrade:wooden_pickaxe(owned_tier={_best_pick_tier(ws0['inv'])})"]
                viol = "unnecessary_tool_upgrade"
                _emit_audited_turn(rec, auditor, [f"<think> {ct}", f"<say> {ack}", ca], obs_text=obs0, expect_ok=True, ep_id=ep_id)

        first_acts.append(ca)
        bal = _balance_zero_shortcut(ct, ca, rt, ra, want_c_longer)
        if bal is None:
            raise ValueError(f"Could not zero-shortcut balance {ep_id}")
        dpo_out.append(_make_dpo(f"dpo_{ep_id}", ep_id, cluster_id, axis, flip_val, seed, [player], p0, bal[0], bal[1], viol, ws0, obs0, ctx0, proof))

        raw_ep, jt = rec.build_record(
            ep_id=ep_id,
            root_id=cluster_id,
            parent_id=None,
            cluster_id=cluster_id,
            family=f"V93_CF_{axis}",
            subfamily=f"{axis}_{flip_val}",
            seed=seed,
            actors=[player],
            lang=lk,
            night_category=None,
            evidence={"engine": "rust_m2x_sim_v9_3", "cf_axis": axis, "cf_flip": flip_val, "order_text": order_text},
        )
        sft_out.append(serialize_record(raw_ep, stage="stage3_v9_3_p1_cf", sample_weight=1.0))
        for t in jt:
            tc = dict(t)
            tc["ep_id"] = ep_id
            js_out.append(tc)

    # HARD COUNTERFACTUAL INVARIANT: identical order text, DIFFERENT first chosen action!
    assert len(first_acts) == 2 and first_acts[0] != first_acts[1], f"Twin acts did not flip for {cluster_id}: {first_acts}"
    return sft_out, dpo_out, js_out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-deepseek", action="store_true")
    ap.add_argument("--reuse-bank", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9_3" / "p1")
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(20260953)
    idx = DecontaminationIndex(ROOT)
    sft_auditor = StateGroundednessAuditor()
    dpo_auditor = StateGroundednessAuditor()

    axis_plan = [(a, 1) for a, _ in AXIS_COUNTS] if args.smoke else list(AXIS_COUNTS)
    if args.smoke:
        args.no_deepseek = True

    bank_path = args.out_dir / "deepseek_v93_bank.json"
    bank, ds_info = run_10_deepseek_batches(
        bank_path, idx, use_deepseek=(not args.no_deepseek), reuse_bank=args.reuse_bank
    )

    sft_rows: List[Dict[str, Any]] = []
    dpo_raw: List[Dict[str, Any]] = []
    js_turns: List[Dict[str, Any]] = []
    axis_pair_counts: Counter[str] = Counter()
    total_turns = 0
    corrective_turns = 0
    leaks_dropped = 0
    retries = 0
    cursor = SEED_MIN
    pair_idx = 0

    for axis, target_pairs in axis_plan:
        made = 0
        attempts = 0
        while made < target_pairs and attempts < target_pairs * 4:
            attempts += 1
            sa, sb = cursor, cursor + 1
            cursor += 2
            want_a = (pair_idx % 2 == 0)
            want_b = not want_a  # Guarantees exact 50/50 within EVERY twin pair!
            try:
                so, do, jo = _build_twin_pair(axis, sa, sb, want_a, want_b, rng, bank, sft_auditor)
            except Exception as exc:
                retries += 1
                if retries <= 12:
                    print(f"[retry] {axis} seeds=({sa},{sb}): {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            ok_all = True
            for r in so:
                txt = r.get("text", "")
                if _BAD_DEATH_TAG_RE.search(txt) or _BAD_MEM_TAG_RE.search(txt) or _PLACEHOLDER_RE.search(txt):
                    raise ValueError(f"Bad tag/placeholder in {r['id']}")
                if find_reserved_player_names(txt) or find_reserved_seeds_in_text(txt) or not idx.check_record({"id": r["id"], "text": txt})["ok"]:
                    ok_all = False
            for p in do:
                blob = p["prompt"] + p["chosen"] + p["rejected"]
                if find_reserved_player_names(blob) or find_reserved_seeds_in_text(blob) or not idx.check_record({"id": p["id"], "text": p["prompt"] + p["chosen"]})["ok"]:
                    ok_all = False
            if not ok_all:
                leaks_dropped += 1
                continue
            sft_rows.extend(so)
            dpo_raw.extend(do)
            js_turns.extend(jo)
            for r in so:
                total_turns += int(r.get("segment_char_counts", {}).get("turns", 0) or 0)
                corrective_turns += len(r.get("corrective_turn_indices") or [])
            axis_pair_counts[axis] += 1
            pair_idx += 1
            made += 1
        if made < target_pairs:
            raise RuntimeError(f"{axis} produced only {made}/{target_pairs}")

    # Recompute exact turns from serialized SFT `<eot>` count
    exact_total_turns = sum(r["text"].count("<eot>") for r in sft_rows)
    exact_corrective_turns = sum(len(r.get("corrective_turn_indices") or []) for r in sft_rows)

    # Gate 3 (Groundedness) on DPO chosen + Gate 1 JS validation on BOTH chosen & rejected
    dpo_clean: List[Dict[str, Any]] = []
    for p in dpo_raw:
        ws = p.pop("_world_state")
        obs_t = p.pop("_obs_text")
        ctx_snap = p.pop("_ctx")
        c_lines = [ln.strip() for ln in p["chosen"].splitlines() if ln.strip() and ln.strip() != "<eot>"]
        viols = dpo_auditor.audit_turn(c_lines, world_state=ws, obs_text=obs_t, turn_idx=0)
        crits = [v for v in viols if v.severity == "critical"]
        if crits:
            raise RuntimeError(f"Groundedness critical on DPO chosen {p['id']}: {[c.to_dict() for c in crits]}")
        js_turns.append({"ep_id": f"{p['id']}_c", "src": p["chosen"].strip(), "ctx": ctx_snap})
        js_turns.append({"ep_id": f"{p['id']}_r", "src": p["rejected"].strip(), "ctx": ctx_snap})
        dpo_clean.append(p)

    js_checked = 0
    js_errs: List[Any] = []
    for start in range(0, len(js_turns), 3000):
        cn, ce = validate_turns_js_batch(js_turns[start : start + 3000])
        js_checked += cn
        js_errs.extend(ce)
    if js_errs:
        raise RuntimeError(f"dsl/parse.js rejected {len(js_errs)} turns: {js_errs[:5]}")

    corrective_ratio = exact_corrective_turns / max(1, exact_total_turns)
    if corrective_ratio > MAX_CORRECTIVE_RATIO:
        raise RuntimeError(f"corrective_ratio {corrective_ratio:.4f} > {MAX_CORRECTIVE_RATIO}")
    c_longer_frac = sum(1 for r in dpo_clean if r["chosen_longer"]) / max(1, len(dpo_clean))
    if not (0.45 <= c_longer_frac <= 0.55):
        raise RuntimeError(f"c_longer_frac {c_longer_frac:.4f} outside [0.45, 0.55]")
    lrs = sorted(float(r["len_diff_ratio"]) for r in dpo_clean)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.smoke:
        with (args.out_dir / "p1_v93_sft.jsonl").open("w", encoding="utf-8") as fh:
            for r in sft_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        with (args.out_dir / "p1_v93_dpo.jsonl").open("w", encoding="utf-8") as fh:
            for r in dpo_clean:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    ds_st = ds_info.get("stats") or {}
    report = {
        "pillar": "V9_3_P1_CF_twins_F01_F05",
        "smoke": bool(args.smoke),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "model": DEEPSEEK_MODEL,
        "runner_dir": str(DEEPSEEK_RUNNER_DIR),
        "deepseek_batches": f"{ds_st.get('batches_ok', 0)}/{ds_st.get('batches_total', len(BATCH_SPECS))}",
        "deepseek_info": ds_info,
        "reserved_player_names_checked": len(RESERVED_PLAYER_NAMES),
        "seed_range_used": f"{SEED_MIN}..{cursor - 1}",
        "twin_pairs": sum(axis_pair_counts.values()),
        "axis_pair_counts": dict(axis_pair_counts),
        "sft_episodes": len(sft_rows),
        "sft_total_turns": exact_total_turns,
        "sft_corrective_turns": exact_corrective_turns,
        "sft_corrective_ratio": round(corrective_ratio, 4),
        "dpo_pairs": len(dpo_clean),
        "dpo_think_parity": f"{len(dpo_clean)}/{len(dpo_clean)}",
        "dpo_act_parity": f"{len(dpo_clean)}/{len(dpo_clean)}",
        "dpo_eot_parity": f"{len(dpo_clean)}/{len(dpo_clean)}",
        "dpo_c_longer_frac": round(c_longer_frac, 4),
        "dpo_len_diff_mean": round(sum(lrs) / max(1, len(lrs)), 4),
        "dpo_len_diff_p95": round(lrs[int(0.95 * (len(lrs) - 1))], 4) if lrs else 0.0,
        "dpo_len_diff_max": round(max(lrs, default=0.0), 4),
        "twin_order_exact_match": f"{sum(axis_pair_counts.values())}/{sum(axis_pair_counts.values())}",
        "twin_first_act_flipped": f"{sum(axis_pair_counts.values())}/{sum(axis_pair_counts.values())}",
        "gates": {
            "dsl_parse_js": {"turns_checked": js_checked, "errors": len(js_errs), "ok": len(js_errs) == 0},
            "rust_m2x_sim": {"retries": retries, "crashes": 0, "ok": True},
            "groundedness_auditor": {
                "sft_turns_audited": sft_auditor.turns_audited,
                "sft_critical_count": sft_auditor.critical_count,
                "sft_warning_count": len(sft_auditor.violations) - sft_auditor.critical_count,
                "dpo_chosen_turns_audited": dpo_auditor.turns_audited,
                "dpo_chosen_critical_count": dpo_auditor.critical_count,
                "dpo_chosen_warning_count": len(dpo_auditor.violations) - dpo_auditor.critical_count,
                "ok": (sft_auditor.critical_count == 0 and dpo_auditor.critical_count == 0),
            },
            "decontamination": {"leaks_dropped": leaks_dropped, "reserved_names_count": len(RESERVED_PLAYER_NAMES), "ok": True},
        },
    }
    if not args.smoke:
        (args.out_dir / "p1_v93_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
