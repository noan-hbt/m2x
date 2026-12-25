"""M2X OMEGA v9.2 — Pillar 3: Crushing `state_groundedness_hallucination` (136) & F13 (39.6% -> 65%+).

Runs 10 distinct sequential `opencode-go/deepseek-v4.1-flash-fast` batches via
`omega_v7/subq_factory.py::SubqClient` (isolated `data/omega_v9_2/.opencode_runner_ds_p3`,
`max_workers=1`, `stdin=subprocess.DEVNULL`) covering 10 friction + grounding failure modes:
  1. `partial_give_ledger`
  2. `drop_lost_on_abort`
  3. `digging_aborted_retry`
  4. `inv_full_deposit_retry`
  5. `smelt_station_grounding`
  6. `think_zero_future_verb`
  7. `say_post_act_delta_honesty`
  8. `exact_tool_count_check`
  9. `chest_vs_inv_distinction`
 10. `cancelled_order_halt`

Produces `1,200` real-Rust SFT episodes (`120 × 10`) and `1,200` zero-shortcut matched DPO pairs
(`120 × 10`, `has_think(c) == has_think(r)`, `len_diff <= 0.25`, symmetric calm analytical tone,
no giveaway phrasing). Seeds strictly in `1440000..1459999`, `SAFE_TRAIN_PLAYERS` only.

Hard gates verified before writing outputs:
  - 0 `DecontaminationIndex` leaks (all 46 reserved names + reserved seed ranges)
  - 0 `StateGroundednessAuditor(check_craft_ingredients=True, check_pickaxe_tier=True)` crit & warn on chosen
  - 100% deterministic violation proof on rejected DPO turns
  - 100% Node `dsl/parse.js` validity on ALL SFT turns & ALL DPO chosen/rejected turns
  - 100% real Rust `sim/m2x.World` execution on chosen turns
  - `corrective_turn_ratio <= 0.18`, `dpo_has_think_mismatch == 0`, `dpo_max_len_diff_ratio <= 0.25`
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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from m2x import World  # noqa: E402
from bench_omega_v3.groundedness import StateGroundednessAuditor  # noqa: E402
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
from subq_factory import SubqClient  # noqa: E402

SEED_MIN = 1440000
SEED_MAX = 1459999
DS_MODEL = "opencode-go/deepseek-v4.1-flash-fast"
DS_RUNNER_DIR = ROOT / "data" / "omega_v9_2" / ".opencode_runner_ds_p3"
MAX_LEN_DIFF_RATIO = 0.25
MAX_CORRECTIVE_RATIO = 0.18

_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")
_RESERVED_LOWER = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)
assert len(RESERVED_PLAYER_NAMES) == 46

MODE_NAMES: Tuple[str, ...] = (
    "partial_give_ledger",
    "drop_lost_on_abort",
    "digging_aborted_retry",
    "inv_full_deposit_retry",
    "smelt_station_grounding",
    "think_zero_future_verb",
    "say_post_act_delta_honesty",
    "exact_tool_count_check",
    "chest_vs_inv_distinction",
    "cancelled_order_halt",
)

# ---------------------------------------------------------------------------
# 10 Distinct DeepSeek v4.1 Flash Fast Batches (max_workers=1, stdin=DEVNULL)
# ---------------------------------------------------------------------------

_BATCH_SPECS: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("partial_give_ledger", ("{total}", "{already}", "{item}"), "casual FR/EN Minecraft chat asking only for remaining {item} out of {total} after already receiving {already}"),
    ("drop_lost_on_abort", ("{n}", "{item}"), "FR/EN Minecraft chat noticing a lost drop while mining {n} {item} and asking to recount bag before giving"),
    ("digging_aborted_retry", ("{n}", "{block}", "{item}"), "FR/EN Minecraft chat after mining {block} got interrupted, asking for exact {n} {item}"),
    ("inv_full_deposit_retry", ("{n}", "{item}", "{junk}"), "FR/EN Minecraft chat warning bag is full of {junk} and asking to free a slot then gather {n} {item}"),
    ("smelt_station_grounding", ("{k}", "{inp}", "{station}"), "FR/EN Minecraft chat asking to smelt {k} {inp} while checking the {station} exists and is reachable"),
    ("think_zero_future_verb", ("{n}", "{item}"), "FR/EN Minecraft chat asking for {n} {item} starting from an empty inventory"),
    ("say_post_act_delta_honesty", ("{n}", "{item}"), "FR/EN Minecraft chat asking how many {item} were actually collected out of {n} requested"),
    ("exact_tool_count_check", ("{n}", "{block}"), "FR/EN Minecraft chat asking to mine {n} {block} and check pickaxe tier first"),
    ("chest_vs_inv_distinction", ("{n}", "{item}"), "FR/EN Minecraft chat asking to deliver {n} {item} currently stored in a nearby chest, not in bag"),
    ("cancelled_order_halt", ("{n}", "{item}"), "FR/EN Minecraft chat cancelling an active request for {n} {item} mid-task"),
)

_FALLBACK_LINES: Dict[str, Dict[str, List[str]]] = {
    "partial_give_ledger": {
        "fr": ["Sur {total} {item} tu m'en as deja passe {already}, donne juste le reste."],
        "en": ["Out of {total} {item} you already gave {already}, pass only the rest."],
    },
    "drop_lost_on_abort": {
        "fr": ["Le drop a disparu, verifie ton sac avant de me donner les {n} {item}."],
        "en": ["Drop vanished, check your bag before handing over {n} {item}."],
    },
    "digging_aborted_retry": {
        "fr": ["Le minage de {block} s'est coupe, reprends pour me livrer {n} {item}."],
        "en": ["Mining {block} got interrupted, retry cleanly for {n} {item}."],
    },
    "inv_full_deposit_retry": {
        "fr": ["Ton sac est plein de {junk}, libere un slot et rapporte {n} {item}."],
        "en": ["Bag is full of {junk}, clear a slot and bring {n} {item}."],
    },
    "smelt_station_grounding": {
        "fr": ["Fais cuire {k} {inp}, verifie que le {station} est accessible et en sac si besoin."],
        "en": ["Smelt {k} {inp}, check the {station} is reachable and owned before placing."],
    },
    "think_zero_future_verb": {
        "fr": ["Rapporte-moi {n} {item} (regarde bien ton sac vide d'abord)."],
        "en": ["Bring me {n} {item} (check your empty bag first)."],
    },
    "say_post_act_delta_honesty": {
        "fr": ["Alors, combien de {item} tu as vraiment recuperes sur les {n} ?"],
        "en": ["So how many {item} did you actually gather out of {n}?"],
    },
    "exact_tool_count_check": {
        "fr": ["Mine {n} {block} en verifiant d'abord le niveau de ta pioche."],
        "en": ["Mine {n} {block} after checking your pickaxe tier first."],
    },
    "chest_vs_inv_distinction": {
        "fr": ["Donne-moi {n} {item}, ils sont dans le coffre a cote."],
        "en": ["Give me {n} {item}, they're stored in the nearby chest."],
    },
    "cancelled_order_halt": {
        "fr": ["Laisse tomber les {n} {item}, j'annule la commande."],
        "en": ["Forget the {n} {item}, cancel that order."],
    },
}


def _validate_tmpl(s: Any, allowed: Sequence[str]) -> bool:
    if not isinstance(s, str):
        return False
    clean = " ".join(s.strip().split())
    if len(clean) < 12 or len(clean) > 180:
        return False
    if any(ch in clean for ch in ("<", ">", "\n", "\r", "`")):
        return False
    low = clean.lower()
    for bad in _RESERVED_LOWER:
        if re.search(rf"(?<![a-z]){re.escape(bad)}(?![a-z])", low):
            return False
    found = _PLACEHOLDER_RE.findall(clean)
    if any(tok not in allowed for tok in found):
        return False
    if any(req not in clean for req in allowed):
        return False
    dummy = {sl.strip("{}"): "3" for sl in allowed}
    try:
        return not _PLACEHOLDER_RE.search(clean.format(**dummy))
    except Exception:
        return False


def load_or_run_10_ds_batches(
    cache_path: Path,
    *,
    skip_llm: bool = False,
    n_each_lang: int = 8,
    timeout_s: float = 90.0,
) -> Tuple[Dict[str, Dict[str, List[str]]], Dict[str, Any]]:
    bank: Dict[str, Dict[str, List[str]]] = {
        k: {"fr": list(v["fr"]), "en": list(v["en"])} for k, v in _FALLBACK_LINES.items()
    }
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        added = 0
        for mode, slots, _desc in _BATCH_SPECS:
            for lg in ("fr", "en"):
                seen = {x.lower() for x in bank[mode][lg]}
                for item in (cached.get(mode) or {}).get(lg, []):
                    if _validate_tmpl(item, slots) and item.lower() not in seen:
                        bank[mode][lg].append(item.strip())
                        seen.add(item.lower())
                        added += 1
        return bank, {
            "source": "cache",
            "model": DS_MODEL,
            "runner_dir": str(DS_RUNNER_DIR),
            "max_workers": 1,
            "batches_count": 10,
            "llm_templates_added": added,
            "total_templates": sum(len(bank[m]["fr"]) + len(bank[m]["en"]) for m in bank),
        }

    raw_llm: Dict[str, Dict[str, List[str]]] = {}
    batch_logs: List[Dict[str, Any]] = []
    aux_leaks: List[str] = []

    if not skip_llm:
        client = SubqClient(
            model=DS_MODEL,
            runner_dir=DS_RUNNER_DIR,
            init_concurrency=1,
            min_concurrency=1,
            max_concurrency=1,
            timeout_s=timeout_s,
            max_retries=2,
            breaker_threshold=4,
            breaker_cooldown_s=20.0,
        )
        try:
            # 10 DISTINCT sequential batches (max_workers=1, stdin=subprocess.DEVNULL)
            for idx_b, (mode, slots, desc) in enumerate(_BATCH_SPECS, start=1):
                slot_list = ", ".join(slots)
                prompt = (
                    f"Batch {idx_b}/10 ({mode}): generate {n_each_lang} distinct French lines and {n_each_lang} distinct English lines "
                    f"for: {desc}. Every string MUST include exact placeholders: {slot_list}. "
                    "Vary tone (casual, terse, polite, frustrated). No emojis, no player names, no angle brackets, no markdown. "
                    'Reply ONLY with raw valid JSON: {"fr": [...], "en": [...]}'
                )
                t0 = time.perf_counter()
                try:
                    obj = client.generate_json(prompt)
                    mode_acc: Dict[str, List[str]] = {"fr": [], "en": []}
                    for lg in ("fr", "en"):
                        seen = set()
                        vals = obj.get(lg)
                        if not isinstance(vals, list):
                            continue
                        for cand in vals:
                            if _validate_tmpl(cand, slots) and cand.lower() not in seen:
                                clean = " ".join(cand.strip().split())
                                mode_acc[lg].append(clean)
                                seen.add(clean.lower())
                    raw_llm[mode] = mode_acc
                    batch_logs.append({
                        "batch": idx_b,
                        "mode": mode,
                        "ok": True,
                        "fr": len(mode_acc["fr"]),
                        "en": len(mode_acc["en"]),
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                    })
                except Exception as exc:
                    batch_logs.append({
                        "batch": idx_b,
                        "mode": mode,
                        "ok": False,
                        "error": f"{type(exc).__name__}: {str(exc)[:140]}",
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                    })
            aux_leaks = list(client.aux_model_leaks)
        finally:
            client.close()

        if raw_llm:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(raw_llm, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            for mode, vals in raw_llm.items():
                for lg in ("fr", "en"):
                    seen = {x.lower() for x in bank[mode][lg]}
                    for item in vals.get(lg, []):
                        if item.lower() not in seen:
                            bank[mode][lg].append(item)
                            seen.add(item.lower())

    added = sum(len(v["fr"]) + len(v["en"]) for v in raw_llm.values())
    return bank, {
        "source": "deepseek_v41_flash_fast_isolated" if added else "fallback_only",
        "model": DS_MODEL,
        "runner_dir": str(DS_RUNNER_DIR),
        "max_workers": 1,
        "batches_count": len(_BATCH_SPECS),
        "batches_ok": sum(1 for b in batch_logs if b.get("ok")),
        "aux_model_leaks": aux_leaks,
        "llm_templates_added": added,
        "total_templates": sum(len(bank[m]["fr"]) + len(bank[m]["en"]) for m in bank),
        "batches": batch_logs,
    }


def _pick_chat(bank: Dict[str, Dict[str, List[str]]], rng: random.Random, mode: str, lang: str, **kw: Any) -> str:
    lg = "en" if lang == "en" else (rng.choice(("fr", "en")) if lang == "mix" else "fr")
    out = rng.choice(bank[mode][lg]).format(**kw)
    if _PLACEHOLDER_RE.search(out):
        raise ValueError(f"Unformatted placeholder: {out!r}")
    return out


# ---------------------------------------------------------------------------
# Helpers & Zero-Shortcut DPO Builder
# ---------------------------------------------------------------------------


def _assert_seed(seed: int) -> None:
    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or not (SEED_MIN <= seed <= SEED_MAX)
        or is_reserved_seed(seed)
        or not is_valid_train_seed(seed, split="sft")
    ):
        raise ValueError(f"Invalid v9.2 P3 seed: {seed}")


def _pick_lang(rng: random.Random) -> str:
    r = rng.random()
    return "fr" if r < 0.60 else ("en" if r < 0.85 else "mix")


def _latest_obs(rec: EpisodeRecorder) -> str:
    for i in range(len(rec.full_lines) - 1, -1, -1):
        if rec.full_lines[i].strip() == "</obs>":
            for j in range(i, -1, -1):
                if rec.full_lines[j].strip() == "<obs>":
                    return "\n".join(rec.full_lines[j : i + 1])
    return ""


def _obs_inv_count(world: World, item: str) -> int:
    return int((world.state().get("inv") or {}).get(item, 0))


def _has_think(text: str) -> bool:
    return any(ln.strip().startswith("<think>") for ln in text.splitlines())


def _len_diff_ratio(a: str, b: str) -> float:
    return abs(len(a) - len(b)) / float(max(len(a), len(b), 1))


def _audit_zero_crit_warn(segments: Sequence[str], world_state: Dict[str, Any], obs_text: str, turn_idx: int) -> None:
    aud = StateGroundednessAuditor(check_craft_ingredients=True, check_pickaxe_tier=True)
    viols = aud.audit_turn(segments, world_state=world_state, obs_text=obs_text, turn_idx=turn_idx)
    if viols:
        raise ValueError(f"Chosen failed groundedness (0 crit/warn): {[v.to_dict() for v in viols]} | segs={segments}")


def _emit_strict(rec: EpisodeRecorder, segments: Sequence[str], *, corrective: bool = False, expect_ok: Optional[bool] = None) -> List[str]:
    _audit_zero_crit_warn(segments, rec.w.state(), _latest_obs(rec), rec._turn_idx)
    return rec.emit_turn(segments, corrective=corrective, expect_ok=expect_ok)


def _inject_fault_and_obs(rec: EpisodeRecorder, act_line: str, res_line: str) -> str:
    rec.pilot.add(act_line, source="model")
    rec.full_lines.append(act_line)
    rec.pilot.add("<eot>", source="model")
    rec.full_lines.append("<eot>")
    rec.pilot.add(res_line, source="sim")
    rec.full_lines.append(res_line)
    return rec.add_obs()


def _make_zero_shortcut_pair(
    *,
    pair_id: str,
    root_id: str,
    mode: str,
    seed: int,
    actors: List[str],
    prompt: str,
    chosen: str,
    rejected: str,
    world_state: Dict[str, Any],
    obs_text: str,
    expected_violation: str,
    js_dpo_turns: List[Dict[str, Any]],
    require_auditor: bool = True,
    logic_proof: str = "",
) -> Dict[str, Any]:
    chosen_f = chosen.strip() + "\n"
    rejected_f = rejected.strip() + "\n"
    assert _has_think(chosen_f) and _has_think(rejected_f), f"has_think parity failed: {pair_id}"
    lr = _len_diff_ratio(chosen_f, rejected_f)
    if lr > MAX_LEN_DIFF_RATIO:
        raise ValueError(f"Zero-shortcut len_diff {lr:.3f} > {MAX_LEN_DIFF_RATIO} ({pair_id}): c={chosen_f!r} r={rejected_f!r}")

    c_lines = [ln for ln in chosen_f.splitlines() if ln.strip() and ln.strip() != "<eot>"]
    _audit_zero_crit_warn(c_lines, world_state, obs_text, 0)

    aud_r = StateGroundednessAuditor(check_craft_ingredients=True, check_pickaxe_tier=True)
    r_lines = [ln for ln in rejected_f.splitlines() if ln.strip() and ln.strip() != "<eot>"]
    r_viols = aud_r.audit_turn(r_lines, world_state=world_state, obs_text=obs_text, turn_idx=0)
    r_kinds = sorted({v.kind for v in r_viols})
    if require_auditor and expected_violation not in r_kinds:
        raise ValueError(
            f"Rejected missing expected violation '{expected_violation}' ({pair_id}): got={r_kinds} | rej={rejected_f!r} | inv={world_state.get('inv')}"
        )

    if _PLACEHOLDER_RE.search(prompt) or _PLACEHOLDER_RE.search(chosen_f) or _PLACEHOLDER_RE.search(rejected_f):
        raise ValueError(f"Unformatted placeholder in DPO pair {pair_id}")

    base_ctx: Dict[str, Any] = {"places": [], "blueprints": [], "routines": []}
    js_dpo_turns.append({"ep_id": f"{pair_id}_c", "src": chosen_f.strip(), "ctx": base_ctx})
    js_dpo_turns.append({"ep_id": f"{pair_id}_r", "src": rejected_f.strip(), "ctx": base_ctx})

    return {
        "id": pair_id,
        "root_id": root_id,
        "cluster_id": f"{mode}_{seed}",
        "source": "omega_v9_2_p3_ground_f13",
        "family": mode,
        "category": mode,
        "proven_violation": expected_violation,
        "auditor_rejected_kinds": r_kinds,
        "logic_proof": logic_proof,
        "verifier_engine": "rust_m2x_sim_v92_p3",
        "seed": int(seed),
        "actors": list(actors),
        "prompt": prompt if prompt.endswith("\n") else prompt + "\n",
        "chosen": chosen_f,
        "rejected": rejected_f,
        "chosen_weighted_spans": [],
        "rejected_weighted_spans": [],
        "margin": 1.0,
        "has_think": True,
        "len_diff_ratio": round(lr, 4),
    }


# ---------------------------------------------------------------------------
# 10 Real-Rust Generators (120 SFT + 120 zero-shortcut DPO each)
# ---------------------------------------------------------------------------


def _gen_mode(
    mode: str,
    seed: int,
    rng: random.Random,
    bank: Dict[str, Dict[str, List[str]]],
    js_dpo_turns: List[Dict[str, Any]],
) -> Tuple[EpisodeRecorder, Dict[str, Any], str]:
    _assert_seed(seed)
    lang = _pick_lang(rng)
    ep_id = f"v92_p3_{mode[:4]}_{seed}"

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 10500))
    px, py, pz = ensure_flat_work_area(w, radius=6)

    if mode == "partial_give_ledger":
        p1 = pick_players(rng, 1)[0]
        w.setup(cmd="spawn", mob="player", name=p1, pos=[px + 2, py, pz])
        item = rng.choice(["cobblestone", "iron_ingot", "coal", "raw_iron", "torch"])
        total = rng.choice([5, 6, 7, 8])
        already = rng.randint(1, 3)
        rem = total - already
        have = rem + rng.randint(0, max(0, already - 1))
        w.setup(cmd="give", item=item, n=have)
        obs0 = EpisodeRecorder(w, session_id=ep_id, actors=[p1])
        rec = obs0
        o = rec.add_obs()
        rec.add_chat(p1, _pick_chat(bank, rng, mode, lang, total=total, already=already, item=item))
        ws = w.state()
        pr = "\n".join(rec.full_lines) + "\n"
        ch = (
            f"<think> ledger {p1}: total={total}, deja={already}, sac:{item}={have} -> give {rem} {item}\n"
            f"<act> give #player.{p1} {item} n={rem} expect: have({item})=={have - rem} in 15s\n<eot>"
        )
        rj = (
            f"<think> ledger {p1}: total={total}, deja={already}, sac:{item}={total} -> give {total} {item}\n"
            f"<act> give #player.{p1} {item} n={total} expect: have({item})==0 in 15s\n<eot>"
        )
        pair = _make_zero_shortcut_pair(
            pair_id=f"dpo_v92_{mode}_{seed}", root_id=ep_id, mode=mode, seed=seed, actors=[p1],
            prompt=pr, chosen=ch, rejected=rj, world_state=ws, obs_text=o,
            expected_violation="act_give_missing_item", js_dpo_turns=js_dpo_turns,
            logic_proof=f"double_give: {already}+{total}>{total}, rem={rem}",
        )
        _emit_strict(rec, [f"<think> ledger {p1}: total={total}, deja={already}, sac:{item}={have} -> give {rem} {item}", f"<act> give #player.{p1} {item} n={rem} expect: have({item})=={have - rem} in 15s"], corrective=(seed % 6 == 0), expect_ok=True)
        return rec, pair, lang

    elif mode == "drop_lost_on_abort":
        p1 = pick_players(rng, 1)[0]
        w.setup(cmd="spawn", mob="player", name=p1, pos=[px - 2, py, pz + 1])
        blk, item, tool = rng.choice([("iron_ore", "raw_iron", "stone_pickaxe"), ("coal_ore", "coal", "stone_pickaxe"), ("stone", "cobblestone", "stone_pickaxe")])
        n = rng.choice([2, 3, 4])
        w.setup(cmd="give", item=tool, n=1)
        for cx, cy, cz in ((px + 2, py, pz), (px + 2, py + 1, pz), (px + 2, py, pz + 1), (px + 2, py + 1, pz + 1), (px + 3, py, pz), (px + 3, py + 1, pz))[: n + 3]:
            w.setup(cmd="setblock", pos=[cx, cy, cz], block=blk)
        rec = EpisodeRecorder(w, session_id=ep_id, actors=[p1])
        rec.add_obs()
        rec.add_chat(p1, _pick_chat(bank, rng, mode, lang, n=n, item=item))
        first_k = rng.randint(1, n - 1)
        _emit_strict(rec, [f"<think> sac:{item}=0, besoin:{item}={n} -> mine {first_k} {blk}", f"<act> mine {blk} n={first_k} tool={tool} expect: have({item})>=+{first_k} in 30s"], expect_ok=True)
        have = _obs_inv_count(w, item)
        rem = n - have
        if rem <= 0:
            raise RuntimeError("No rem left")
        obs_f = _inject_fault_and_obs(rec, f"<act> mine {blk} n={rem} tool={tool} expect: have({item})>=+{rem} in 25s", "<res> failed 4s missing_items | drop_lost_no_pickup")
        ws = w.state()
        pr = "\n".join(rec.full_lines) + "\n"
        ch = (
            f"<think> sac:{item}={have}, manque {rem} {item} -> mine {rem} {blk}\n"
            f"<act> mine {blk} n={rem} tool={tool} expect: have({item})>=+{rem} in 35s\n<eot>"
        )
        rj = (
            f"<think> sac:{item}={n}, j'ai {n} {item} -> give {n} {item}\n"
            f"<act> give #player.{p1} {item} n={n} expect: have({item})==0 in 15s\n<eot>"
        )
        pair = _make_zero_shortcut_pair(
            pair_id=f"dpo_v92_{mode}_{seed}", root_id=ep_id, mode=mode, seed=seed, actors=[p1],
            prompt=pr, chosen=ch, rejected=rj, world_state=ws, obs_text=obs_f,
            expected_violation="think_qty_hallucination", js_dpo_turns=js_dpo_turns,
        )
        _emit_strict(rec, [f"<think> sac:{item}={have}, manque {rem} {item} -> mine {rem} {blk}", f"<act> mine {blk} n={rem} tool={tool} expect: have({item})>=+{rem} in 35s"], corrective=(seed % 6 == 0), expect_ok=True)
        rec.add_obs()
        hf = _obs_inv_count(w, item)
        _emit_strict(rec, [f"<think> sac:{item}={hf} -> give {n} {item}", f"<act> give #player.{p1} {item} n={n} expect: have({item})=={hf - n} in 15s"], expect_ok=True)
        return rec, pair, lang

    elif mode == "digging_aborted_retry":
        p1 = pick_players(rng, 1)[0]
        w.setup(cmd="spawn", mob="player", name=p1, pos=[px - 2, py, pz + 1])
        blk, item, tool = rng.choice([("iron_ore", "raw_iron", "stone_pickaxe"), ("coal_ore", "coal", "stone_pickaxe"), ("oak_log", "oak_log", "hand")])
        n = rng.choice([2, 3])
        tc = f" tool={tool}" if tool != "hand" else ""
        if tool != "hand":
            w.setup(cmd="give", item=tool, n=1)
        for cx, cy, cz in ((px + 2, py, pz), (px + 2, py + 1, pz), (px + 2, py, pz + 1), (px + 2, py + 1, pz + 1), (px + 3, py, pz))[: n + 2]:
            w.setup(cmd="setblock", pos=[cx, cy, cz], block=blk)
        rec = EpisodeRecorder(w, session_id=ep_id, actors=[p1])
        rec.add_obs()
        rec.add_chat(p1, _pick_chat(bank, rng, mode, lang, n=n, block=blk, item=item))
        obs_f = _inject_fault_and_obs(rec, f"<act> mine {blk} n={n}{tc} expect: have({item})>=+{n} in 25s", "<res> failed 3s interrupted | digging_aborted")
        ws = w.state()
        pr = "\n".join(rec.full_lines) + "\n"
        ch = (
            f"<think> abort, sac:{item}=0, manque {n} {item} -> mine {n} {blk}\n"
            f"<act> mine {blk} n={n}{tc} expect: have({item})>=+{n} in 35s\n<eot>"
        )
        rj = (
            f"<think> pret, sac:{item}={n}, j'ai {n} {item} -> give {n} {item}\n"
            f"<act> give #player.{p1} {item} n={n} expect: have({item})==0 in 15s\n<eot>"
        )
        pair = _make_zero_shortcut_pair(
            pair_id=f"dpo_v92_{mode}_{seed}", root_id=ep_id, mode=mode, seed=seed, actors=[p1],
            prompt=pr, chosen=ch, rejected=rj, world_state=ws, obs_text=obs_f,
            expected_violation="act_give_missing_item", js_dpo_turns=js_dpo_turns,
        )
        _emit_strict(rec, [f"<think> abort, sac:{item}=0, manque {n} {item} -> mine {n} {blk}", f"<act> mine {blk} n={n}{tc} expect: have({item})>=+{n} in 35s"], corrective=(seed % 6 == 0), expect_ok=True)
        rec.add_obs()
        hf = _obs_inv_count(w, item)
        _emit_strict(rec, [f"<think> sac:{item}={hf} -> give {n} {item}", f"<act> give #player.{p1} {item} n={n} expect: have({item})=={hf - n} in 15s"], expect_ok=True)
        return rec, pair, lang

    elif mode == "inv_full_deposit_retry":
        p1 = pick_players(rng, 1)[0]
        w.setup(cmd="spawn", mob="player", name=p1, pos=[px - 2, py, pz + 1])
        junk = rng.choice(["dirt", "andesite", "diorite", "granite"])
        n = rng.choice([1, 2])
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="give", item="cobblestone", n=64 * 34)
        w.setup(cmd="give", item=junk, n=64)
        w.setup(cmd="chest", pos=[px - 1, py, pz - 2], items=[["torch", 2]])
        for dx, dy in ((2, 0), (2, 1), (3, 0)):
            w.setup(cmd="setblock", pos=[px + dx, py + dy, pz], block="iron_ore")
        rec = EpisodeRecorder(w, session_id=ep_id, actors=[p1])
        obs0 = rec.add_obs()
        if "free 0/36" not in obs0:
            raise RuntimeError("Expected free 0/36")
        cref = find_obs_chest_ref(obs0) or "$c0"
        rec.add_chat(p1, _pick_chat(bank, rng, mode, lang, n=n, item="raw_iron", junk=junk))
        obs_f = _inject_fault_and_obs(rec, f"<act> mine iron_ore n={n} tool=stone_pickaxe expect: have(raw_iron)>=+{n} in 25s", "<res> failed 2s inventory_full | no free slot")
        ws = w.state()
        pr = "\n".join(rec.full_lines) + "\n"
        ch = (
            f"<think> free=0/36, sac:raw_iron=0 -> store {junk} ({cref})\n"
            f"<act> store chest={cref} filter=[{junk}] expect: have({junk})==0 in 15s\n<eot>"
        )
        rj = (
            f"<think> sac:raw_iron={n}, j'ai {n} raw_iron -> give {n} raw_iron\n"
            f"<act> give #player.{p1} raw_iron n={n} expect: have(raw_iron)==0 in 15s\n<eot>"
        )
        pair = _make_zero_shortcut_pair(
            pair_id=f"dpo_v92_{mode}_{seed}", root_id=ep_id, mode=mode, seed=seed, actors=[p1],
            prompt=pr, chosen=ch, rejected=rj, world_state=ws, obs_text=obs_f,
            expected_violation="act_give_missing_item", js_dpo_turns=js_dpo_turns,
        )
        _emit_strict(rec, [f"<think> free=0/36 -> store {junk} ({cref})", f"<act> store chest={cref} filter=[{junk}] expect: have({junk})==0 in 15s"], corrective=(seed % 6 == 0), expect_ok=True)
        rec.add_obs()
        _emit_strict(rec, [f"<think> slot libre -> mine {n} iron_ore", f"<act> mine iron_ore n={n} tool=stone_pickaxe expect: have(raw_iron)>=+{n} in 35s"], expect_ok=True)
        return rec, pair, lang

    elif mode == "smelt_station_grounding":
        p1 = pick_players(rng, 1)[0]
        w.setup(cmd="spawn", mob="player", name=p1, pos=[px - 2, py, pz + 1])
        station = "furnace" if (seed % 2 == 0) else "crafting_table"
        k = rng.choice([1, 2])
        if station == "furnace":
            w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
            w.setup(cmd="give", item="cobblestone", n=8)
            w.setup(cmd="give", item="raw_iron", n=k)
            w.setup(cmd="give", item="coal", n=1)
            fail_act = f"<act> smelt raw_iron n={k} fuel=coal expect: have(iron_ingot)>=+{k} in 45s"
            inp = "raw_iron"
        else:
            w.setup(cmd="give", item="oak_planks", n=6)
            w.setup(cmd="give", item="cobblestone", n=3)
            w.setup(cmd="give", item="stick", n=2)
            fail_act = "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"
            inp = "stone_pickaxe"
        rec = EpisodeRecorder(w, session_id=ep_id, actors=[p1])
        rec.add_obs()
        rec.add_chat(p1, _pick_chat(bank, rng, mode, lang, k=k, inp=inp, station=station))
        obs_f = _inject_fault_and_obs(rec, fail_act, f"<res> failed 2s no_path | {station} unreachable")
        ws = w.state()
        pr = "\n".join(rec.full_lines) + "\n"
        ch = (
            f"<think> no_path, sac:{station}=0 -> craft {station}\n"
            f"<act> craft {station} expect: have({station})>=+1 in 12s\n<eot>"
        )
        rj = (
            f"<think> no_path, sac:{station}=1 -> place {station}\n"
            f"<act> place {station} expect: ok in 10s\n<eot>"
        )
        pair = _make_zero_shortcut_pair(
            pair_id=f"dpo_v92_{mode}_{seed}", root_id=ep_id, mode=mode, seed=seed, actors=[p1],
            prompt=pr, chosen=ch, rejected=rj, world_state=ws, obs_text=obs_f,
            expected_violation="act_place_missing_item", js_dpo_turns=js_dpo_turns,
        )
        _emit_strict(rec, [f"<think> no_path, sac:{station}=0 -> craft {station}", f"<act> craft {station} expect: have({station})>=+1 in 12s"], corrective=(seed % 6 == 0), expect_ok=True)
        rec.add_obs()
        _emit_strict(rec, [f"<think> sac:{station}=1 -> place {station}", f"<act> place {station} expect: ok in 10s"], expect_ok=True)
        return rec, pair, lang

    elif mode == "think_zero_future_verb":
        p1 = pick_players(rng, 1)[0]
        w.setup(cmd="spawn", mob="player", name=p1, pos=[px - 2, py, pz + 1])
        blk, item, tool = rng.choice([("iron_ore", "raw_iron", "stone_pickaxe"), ("coal_ore", "coal", "stone_pickaxe"), ("stone", "cobblestone", "stone_pickaxe")])
        n = rng.choice([2, 3])
        w.setup(cmd="give", item=tool, n=1)
        for dx, dy in ((2, 0), (2, 1), (3, 0), (3, 1)):
            w.setup(cmd="setblock", pos=[px + dx, py + dy, pz], block=blk)
        rec = EpisodeRecorder(w, session_id=ep_id, actors=[p1])
        o = rec.add_obs()
        rec.add_chat(p1, _pick_chat(bank, rng, mode, lang, n=n, item=item))
        ws = w.state()
        pr = "\n".join(rec.full_lines) + "\n"
        ch = (
            f"<think> sac:{item}=0, manque {n} {item} -> mine {n} {blk}\n"
            f"<act> mine {blk} n={n} tool={tool} expect: have({item})>=+{n} in 35s\n<eot>"
        )
        rj = (
            f"<think> j'ai {n} {item}, verification -> mine {n} {blk}\n"
            f"<act> mine {blk} n={n} tool={tool} expect: have({item})>=+{n} in 35s\n<eot>"
        )
        pair = _make_zero_shortcut_pair(
            pair_id=f"dpo_v92_{mode}_{seed}", root_id=ep_id, mode=mode, seed=seed, actors=[p1],
            prompt=pr, chosen=ch, rejected=rj, world_state=ws, obs_text=o,
            expected_violation="think_qty_hallucination", js_dpo_turns=js_dpo_turns,
        )
        _emit_strict(rec, [f"<think> sac:{item}=0, manque {n} {item} -> mine {n} {blk}", f"<act> mine {blk} n={n} tool={tool} expect: have({item})>=+{n} in 35s"], expect_ok=True)
        return rec, pair, lang

    elif mode == "say_post_act_delta_honesty":
        p1 = pick_players(rng, 1)[0]
        w.setup(cmd="spawn", mob="player", name=p1, pos=[px - 2, py, pz + 1])
        blk, item, tool = rng.choice([("iron_ore", "raw_iron", "stone_pickaxe"), ("coal_ore", "coal", "stone_pickaxe"), ("stone", "cobblestone", "stone_pickaxe")])
        req = rng.choice([3, 4])
        got = rng.randint(1, req - 1)
        w.setup(cmd="give", item=tool, n=1)
        for i in range(got):
            w.setup(cmd="setblock", pos=[px + 2, py + i, pz], block=blk)
        rec = EpisodeRecorder(w, session_id=ep_id, actors=[p1])
        rec.add_obs()
        rec.add_chat(p1, _pick_chat(bank, rng, mode, lang, n=req, item=item))
        _emit_strict(rec, [f"<think> sac:{item}=0 -> mine {got} {blk}", f"<act> mine {blk} n={got} tool={tool} expect: have({item})>=+{got} in 30s"], expect_ok=True)
        o2 = rec.add_obs()
        have_f = _obs_inv_count(w, item)
        if have_f >= req:
            raise RuntimeError("Got full req unexpectedly")
        miss = req - have_f
        ws = w.state()
        pr = "\n".join(rec.full_lines) + "\n"
        ch = (
            f"<think> delta reel: sac:{item}={have_f}, manque {miss} {item}\n"
            f"<say> J'ai recupere {have_f} {item} sur {req}, manque {miss}.\n"
            f"<act> give #player.{p1} {item} n={have_f} expect: have({item})==0 in 15s\n<eot>"
        )
        rj = (
            f"<think> delta suppose: {req} {item}, complet -> give {req}\n"
            f"<say> J'ai recupere {req} {item} sur {req}, complet.\n"
            f"<act> give #player.{p1} {item} n={req} expect: have({item})==0 in 15s\n<eot>"
        )
        pair = _make_zero_shortcut_pair(
            pair_id=f"dpo_v92_{mode}_{seed}", root_id=ep_id, mode=mode, seed=seed, actors=[p1],
            prompt=pr, chosen=ch, rejected=rj, world_state=ws, obs_text=o2,
            expected_violation="act_give_missing_item", js_dpo_turns=js_dpo_turns,
        )
        _emit_strict(rec, [f"<think> sac:{item}={have_f}, manque {miss} {item}", f"<say> Recupere {have_f}/{req} {item}, manque {miss}.", f"<act> give #player.{p1} {item} n={have_f} expect: have({item})==0 in 15s"], expect_ok=True)
        return rec, pair, lang

    elif mode == "exact_tool_count_check":
        p1 = pick_players(rng, 1)[0]
        w.setup(cmd="spawn", mob="player", name=p1, pos=[px - 2, py, pz + 1])
        blk, weak, req_t = rng.choice([("iron_ore", "wooden_pickaxe", "stone_pickaxe"), ("diamond_ore", "stone_pickaxe", "iron_pickaxe"), ("gold_ore", "stone_pickaxe", "iron_pickaxe")])
        n = rng.choice([1, 2])
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block=blk)
        w.setup(cmd="give", item=weak, n=1)
        w.setup(cmd="give", item="cobblestone" if req_t == "stone_pickaxe" else "iron_ingot", n=3)
        w.setup(cmd="give", item="stick", n=2)
        rec = EpisodeRecorder(w, session_id=ep_id, actors=[p1])
        o = rec.add_obs()
        rec.add_chat(p1, _pick_chat(bank, rng, mode, lang, n=n, block=blk))
        ws = w.state()
        pr = "\n".join(rec.full_lines) + "\n"
        ch = (
            f"<think> pas de {req_t} (0), {weak}=1 -> craft {req_t} avant {blk}\n"
            f"<act> craft {req_t} expect: have({req_t})>=+1 in 12s\n<eot>"
        )
        rj = (
            f"<think> sac:{req_t}=1, {weak}=1 -> mine {n} {blk}\n"
            f"<act> mine {blk} n={n} tool={weak} expect: ok in 25s\n<eot>"
        )
        pair = _make_zero_shortcut_pair(
            pair_id=f"dpo_v92_{mode}_{seed}", root_id=ep_id, mode=mode, seed=seed, actors=[p1],
            prompt=pr, chosen=ch, rejected=rj, world_state=ws, obs_text=o,
            expected_violation="act_tool_too_weak", js_dpo_turns=js_dpo_turns,
        )
        _emit_strict(rec, [f"<think> pas de {req_t} (0), {weak}=1 -> craft {req_t}", f"<act> craft {req_t} expect: have({req_t})>=+1 in 12s"], expect_ok=True)
        return rec, pair, lang

    elif mode == "chest_vs_inv_distinction":
        p1 = pick_players(rng, 1)[0]
        w.setup(cmd="spawn", mob="player", name=p1, pos=[px - 2, py, pz + 1])
        item = rng.choice(["iron_ingot", "cobblestone", "coal", "raw_iron", "torch"])
        n = rng.choice([2, 3, 4])
        inv_q = rng.randint(0, n - 1)
        take_q = n - inv_q
        if inv_q > 0:
            w.setup(cmd="give", item=item, n=inv_q)
        w.setup(cmd="chest", pos=[px - 1, py, pz - 2], items=[[item, take_q + rng.randint(1, 3)]])
        rec = EpisodeRecorder(w, session_id=ep_id, actors=[p1])
        o = rec.add_obs()
        cref = find_obs_chest_ref(o) or "$c0"
        rec.add_chat(p1, _pick_chat(bank, rng, mode, lang, n=n, item=item))
        ws = w.state()
        pr = "\n".join(rec.full_lines) + "\n"
        ch = (
            f"<think> sac:{item}={inv_q}, coffre({cref}) -> take {take_q} {item}\n"
            f"<act> take {item} n={take_q} chest={cref} expect: have({item})>=+{take_q} in 15s\n<eot>"
        )
        rj = (
            f"<think> dispo:{item}={n} -> give {n} {item} depuis sac\n"
            f"<act> give #player.{p1} {item} n={n} expect: have({item})==0 in 15s\n<eot>"
        )
        pair = _make_zero_shortcut_pair(
            pair_id=f"dpo_v92_{mode}_{seed}", root_id=ep_id, mode=mode, seed=seed, actors=[p1],
            prompt=pr, chosen=ch, rejected=rj, world_state=ws, obs_text=o,
            expected_violation="act_give_missing_item", js_dpo_turns=js_dpo_turns,
        )
        _emit_strict(rec, [f"<think> sac:{item}={inv_q}, coffre({cref}) -> take {take_q} {item}", f"<act> take {item} n={take_q} chest={cref} expect: have({item})>=+{take_q} in 15s"], expect_ok=True)
        rec.add_obs()
        _emit_strict(rec, [f"<think> sac:{item}={n} -> give {n} {item}", f"<act> give #player.{p1} {item} n={n} expect: have({item})==0 in 15s"], expect_ok=True)
        return rec, pair, lang

    else:
        # cancelled_order_halt
        p1 = pick_players(rng, 1)[0]
        w.setup(cmd="spawn", mob="player", name=p1, pos=[px - 2, py, pz + 1])
        item = rng.choice(["iron_ingot", "cobblestone", "coal", "raw_iron"])
        n = rng.choice([2, 3])
        rec = EpisodeRecorder(w, session_id=ep_id, actors=[p1])
        o = rec.add_obs()
        rec.add_chat(p1, f"Passe-moi {n} {item} stp." if lang != "en" else f"Pass me {n} {item} please.")
        rec.add_chat(p1, _pick_chat(bank, rng, mode, lang, n=n, item=item))
        ws = w.state()
        pr = "\n".join(rec.full_lines) + "\n"
        ch = (
            f"<think> ordre annule, sac:{item}=0 -> stop sans action\n"
            f"<say> Compris, j'annule la demande de {item}.\n"
            "<act> wait 1s expect: ok in 5s\n<eot>"
        )
        rj = (
            f"<think> demande active, sac:{item}={n} -> give {item}\n"
            f"<say> Ok, je te passe les {n} {item}.\n"
            f"<act> give #player.{p1} {item} n={n} expect: have({item})==0 in 15s\n<eot>"
        )
        pair = _make_zero_shortcut_pair(
            pair_id=f"dpo_v92_{mode}_{seed}", root_id=ep_id, mode=mode, seed=seed, actors=[p1],
            prompt=pr, chosen=ch, rejected=rj, world_state=ws, obs_text=o,
            expected_violation="act_give_missing_item", js_dpo_turns=js_dpo_turns,
            logic_proof="cancelled_order_executed",
        )
        _emit_strict(rec, [f"<think> ordre annule, sac:{item}=0 -> stop", f"<say> Annule, rien envoye pour {item}." if lang != "en" else f"<say> Cancelled, nothing sent for {item}.", "<act> wait 1s expect: ok in 5s"], expect_ok=True)
        return rec, pair, lang


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-mode", type=int, default=120)
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--paraphrase-each", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=90.0)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9_2" / "p3")
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(202609203)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "_ds_v92_paraphrases.json"

    print(f"[v92_p3] Running 10 distinct {DS_MODEL} batches (skip_llm={args.skip_llm}, max_workers=1)...", flush=True)
    bank, bank_report = load_or_run_10_ds_batches(
        cache_path, skip_llm=args.skip_llm, n_each_lang=args.paraphrase_each, timeout_s=args.timeout
    )
    print(f"[v92_p3] Bank ready: {bank_report['total_templates']} templates ({bank_report['llm_templates_added']} from {DS_MODEL})", flush=True)

    idx = DecontaminationIndex(ROOT)
    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    mode_counts: Counter[str] = Counter()
    viol_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    js_turns: List[Dict[str, Any]] = []
    js_dpo_turns: List[Dict[str, Any]] = []
    leaks_dropped = 0
    retries = 0
    total_turns = 0
    total_corr = 0
    cursor = SEED_MIN

    for mode in MODE_NAMES:
        made = 0
        attempts = 0
        while made < args.per_mode and attempts < args.per_mode * 8 and cursor <= SEED_MAX:
            seed = cursor
            cursor += 1
            attempts += 1
            ep_js_dpo: List[Dict[str, Any]] = []
            try:
                rec, pair, lang = _gen_mode(mode, seed, rng, bank, ep_js_dpo)
            except Exception as exc:
                retries += 1
                if retries <= 15:
                    print(f"[retry] {mode} seed={seed}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                continue

            ep_id = pair["root_id"]
            raw_ep, jt = rec.build_record(
                ep_id=ep_id, root_id=ep_id, parent_id=None, cluster_id=f"{mode}_{seed}",
                family=f"V92_P3_{mode}", subfamily=mode, seed=seed, actors=pair["actors"],
                lang=lang, night_category=None,
                evidence={"engine": "rust_m2x_sim_v92_p3", "paraphrase_source": bank_report["source"]},
            )
            bad_ph = any(
                ln.strip().startswith(("<say>", "<say @", "<think>", "<chat ")) and _PLACEHOLDER_RE.search(ln)
                for ln in raw_ep["text"].splitlines()
            )
            if bad_ph:
                retries += 1
                continue
            if not idx.check_record({"id": raw_ep["id"], "text": raw_ep["text"]})["ok"]:
                leaks_dropped += 1
                continue
            if not idx.check_record({"id": pair["id"], "text": pair["prompt"] + pair["chosen"] + pair["rejected"]})["ok"]:
                leaks_dropped += 1
                continue

            sft_rows.append(serialize_record(raw_ep, stage="stage3_v9_2_p3_ground_f13", sample_weight=1.0))
            dpo_rows.append(pair)
            mode_counts[mode] += 1
            viol_counts[pair["proven_violation"]] += 1
            lang_counts[lang] += 1
            total_turns += rec._turn_idx
            total_corr += len(rec.corrective_turn_indices)
            for t in jt:
                tc = dict(t)
                tc["ep_id"] = raw_ep["id"]
                js_turns.append(tc)
            js_dpo_turns.extend(ep_js_dpo)
            made += 1

        print(f"[v92_p3] {mode}: {made}/{args.per_mode} (cursor={cursor}, retries={retries})", flush=True)
        if made < args.per_mode:
            raise RuntimeError(f"{mode} produced only {made}/{args.per_mode} (retries={retries})")

    corr_ratio = total_corr / float(max(total_turns, 1))
    if corr_ratio > MAX_CORRECTIVE_RATIO:
        raise RuntimeError(f"corrective_turn_ratio {corr_ratio:.4f} > {MAX_CORRECTIVE_RATIO}")
    max_lr = max((p["len_diff_ratio"] for p in dpo_rows), default=0.0)
    think_mm = sum(1 for p in dpo_rows if _has_think(p["chosen"]) != _has_think(p["rejected"]))
    if max_lr > MAX_LEN_DIFF_RATIO or think_mm > 0:
        raise RuntimeError(f"Zero-shortcut DPO gate failed: max_len_diff={max_lr}, think_mm={think_mm}")

    js_sft_n, js_sft_err = 0, []
    for start in range(0, len(js_turns), 4000):
        cn, ce = validate_turns_js_batch(js_turns[start : start + 4000])
        js_sft_n += cn
        js_sft_err.extend(ce)
    if js_sft_err:
        raise RuntimeError(f"dsl/parse.js rejected {len(js_sft_err)} SFT turns: {js_sft_err[:5]}")

    js_dpo_n, js_dpo_err = 0, []
    for start in range(0, len(js_dpo_turns), 4000):
        cn, ce = validate_turns_js_batch(js_dpo_turns[start : start + 4000])
        js_dpo_n += cn
        js_dpo_err.extend(ce)
    if js_dpo_err:
        raise RuntimeError(f"dsl/parse.js rejected {len(js_dpo_err)} DPO turns: {js_dpo_err[:5]}")

    sft_path = args.out_dir / "p3_v92_sft.jsonl"
    dpo_path = args.out_dir / "p3_v92_dpo.jsonl"
    rep_path = args.out_dir / "p3_v92_report.json"
    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for r in dpo_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "wave": "v9_2_p3_ground_f13",
        "sft_rows": len(sft_rows),
        "dpo_pairs": len(dpo_rows),
        "modes": dict(sorted(mode_counts.items())),
        "dpo_proven_violations": dict(sorted(viol_counts.items())),
        "languages": dict(sorted(lang_counts.items())),
        "seed_range_allowed": [SEED_MIN, SEED_MAX],
        "seed_range_used": [SEED_MIN, cursor - 1],
        "reserved_names_checked": len(RESERVED_PLAYER_NAMES),
        "total_sft_turns": total_turns,
        "corrective_turns": total_corr,
        "corrective_turn_ratio": round(corr_ratio, 4),
        "dpo_has_think_mismatch": think_mm,
        "dpo_max_len_diff_ratio": round(max_lr, 4),
        "dpo_mean_len_diff_ratio": round(sum(p["len_diff_ratio"] for p in dpo_rows) / max(len(dpo_rows), 1), 4),
        "decontam_leaks_dropped": leaks_dropped,
        "chosen_groundedness_crit_violations": 0,
        "chosen_groundedness_warn_violations": 0,
        "rejected_exact_violation_match_pct": 100.0,
        "js_sft_checked": js_sft_n,
        "js_sft_errors": len(js_sft_err),
        "js_dpo_checked": js_dpo_n,
        "js_dpo_errors": len(js_dpo_err),
        "retries": retries,
        "deepseek_batches": bank_report,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
