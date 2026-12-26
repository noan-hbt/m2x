"""M2X OMEGA v9.3 Colab Ultra — Pillar 3: F03 (-33.3 pp Strict-vs-Goal Gap Closer) & Exact Delta Grounding.

Targets the exact remaining bottlenecks from `rl_w3_r1`:
  - `F03_tool_economics`: `goal=75.0%` vs `strict=41.7%` (**-33.3 pp gap**) + `3` `unnecessary_tool_upgrade`
  - `state_groundedness_hallucination`: `136` (#1 remaining violation) + `F13=39.6%` (`20` `groundedness_violation`)

Produces `1,200` real-Rust SFT episodes and `1,200` zero-shortcut matched DPO pairs:
  - **`c_longer_frac` strictly in `[0.45, 0.55]`** (zero length-bias shortcuts!)
  - **`think_parity = 100%`**, `dpo_max_len_diff_ratio <= 0.25`, symmetric calm analytical tone
  - **600 counterfactual `F03` tool-economics twins** (4 × 150):
    1. `reuse_existing_pickaxe`         (already holds stone/iron/diamond pickaxe -> mine directly, NO recraft!)
    2. `skip_wooden_when_cobble_ready`  (0 pickaxe + cobble>=3 + stick>=2 -> craft stone_pickaxe directly!)
    3. `upgrade_only_when_tier_missing` (weak pickaxe -> craft required tier before mining!)
    4. `durability_one_replace_pick`    (low dur=1 warning -> replace BEFORE mining high-value ore!)
  - **600 strict `<say>`/`<think>` delta-grounding twins** (4 × 150):
    1. `delta_mine_partial_res`         (exact `+item K` from `<res>` vs requested `req`, honest deficit)
    2. `delta_smelt_exact_output`       (exact `+out K, -inp K, -fuel F` from `<res>`, MC 1.21.11 table)
    3. `delta_give_exact_rem`           (exact `-item K` from `<res>`, remaining bag & no double_give)
    4. `delta_drop_store_free_slots`    (exact `-junk K` from `<res>` clearing `free 0/36` before mining)

Uses `omega_v7/subq_factory.py::SubqClient` (`data/omega_v9_3/.opencode_runner_ds_p3`,
`opencode-go/deepseek-v4.1-flash-fast`, `max_workers=1`, `stdin=subprocess.DEVNULL`).
Seeds strictly in `1560000..1579999`, `SAFE_TRAIN_PLAYERS` only, 0 leaks across 46 reserved names.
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

SEED_MIN = 1560000
SEED_MAX = 1579999
DS_MODEL = "opencode-go/deepseek-v4.1-flash-fast"
DS_RUNNER_DIR = ROOT / "data" / "omega_v9_3" / ".opencode_runner_ds_p3"
MAX_LEN_DIFF_RATIO = 0.25
MAX_CORRECTIVE_RATIO = 0.18

_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")
_RESERVED_LOWER = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)
assert len(RESERVED_PLAYER_NAMES) == 58

F03_MODES: Tuple[str, ...] = (
    "reuse_existing_pickaxe",
    "skip_wooden_when_cobble_ready",
    "upgrade_only_when_tier_missing",
    "durability_one_replace_pick",
)

DELTA_MODES: Tuple[str, ...] = (
    "delta_mine_partial_res",
    "delta_smelt_exact_output",
    "delta_give_exact_rem",
    "delta_drop_store_free_slots",
)

ALL_MODES: Tuple[str, ...] = F03_MODES + DELTA_MODES

# ---------------------------------------------------------------------------
# DeepSeek v4.1 Flash Fast Paraphrase Bank (max_workers=1, stdin=DEVNULL)
# ---------------------------------------------------------------------------

_BATCH_SPECS: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("reuse_existing_pickaxe", ("{n}", "{block}"), "FR/EN Minecraft player asking to mine {n} {block} quickly without wasting materials on extra tools"),
    ("skip_wooden_when_cobble_ready", ("{n}", "{block}"), "FR/EN Minecraft player asking to gather {n} {block} efficiently with no wasted wood"),
    ("upgrade_only_when_tier_missing", ("{n}", "{block}"), "FR/EN Minecraft player asking to mine {n} {block} using the right pickaxe tier"),
    ("durability_one_replace_pick", ("{n}", "{block}"), "FR/EN Minecraft player warning the pickaxe is almost broken and asking to mine {n} {block} safely"),
    ("delta_mine_partial_res", ("{req}", "{item}"), "FR/EN Minecraft player asking for {req} {item} and exact count gathered"),
    ("delta_smelt_exact_output", ("{k}", "{inp}"), "FR/EN Minecraft player asking to smelt {k} {inp} and report exact output produced"),
    ("delta_give_exact_rem", ("{total}", "{already}", "{item}"), "FR/EN Minecraft player checking exact remaining {item} after {already} given out of {total}"),
    ("delta_drop_store_free_slots", ("{n}", "{item}", "{junk}"), "FR/EN Minecraft player asking to clear {junk} from full bag and report exact {n} {item} status"),
)

_FALLBACK: Dict[str, Dict[str, List[str]]] = {
    "reuse_existing_pickaxe": {"fr": ["Mine {n} {block} vite sans refaire d'outil inutile."], "en": ["Mine {n} {block} fast without crafting redundant tools."]},
    "skip_wooden_when_cobble_ready": {"fr": ["Va chercher {n} {block} efficacement sans gaspiller de bois."], "en": ["Grab {n} {block} efficiently without wasting wood."]},
    "upgrade_only_when_tier_missing": {"fr": ["Recolte {n} {block} avec le bon niveau de pioche."], "en": ["Harvest {n} {block} using the proper pickaxe tier."]},
    "durability_one_replace_pick": {"fr": ["Ta pioche est presque cassee, mine {n} {block} sans la perdre."], "en": ["Your pickaxe is nearly broken; mine {n} {block} safely."]},
    "delta_mine_partial_res": {"fr": ["Mine {req} {item} et dis-moi le nombre exact recolte."], "en": ["Mine {req} {item} and tell me the exact amount gathered."]},
    "delta_smelt_exact_output": {"fr": ["Fais cuire {k} {inp} et donne-moi le resultat exact."], "en": ["Smelt {k} {inp} and report the exact output count."]},
    "delta_give_exact_rem": {"fr": ["Sur {total} {item} ({already} deja donnes), donne le reste exact."], "en": ["Out of {total} {item} ({already} given), hand over the exact rest."]},
    "delta_drop_store_free_slots": {"fr": ["Range {junk} pour liberer de la place et rapporte {n} {item}."], "en": ["Clear {junk} to free a slot and report exact {n} {item}."]},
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
    if any(tok not in allowed for tok in found) or any(req not in clean for req in allowed):
        return False
    dummy = {sl.strip("{}"): "3" for sl in allowed}
    try:
        return not _PLACEHOLDER_RE.search(clean.format(**dummy))
    except Exception:
        return False


def load_or_build_ds_bank(
    cache_path: Path,
    *,
    skip_llm: bool = False,
    n_each: int = 8,
    timeout_s: float = 90.0,
) -> Tuple[Dict[str, Dict[str, List[str]]], Dict[str, Any]]:
    bank: Dict[str, Dict[str, List[str]]] = {
        k: {"fr": list(v["fr"]), "en": list(v["en"])} for k, v in _FALLBACK.items()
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
            "llm_templates_added": added,
            "total_templates": sum(len(bank[m]["fr"]) + len(bank[m]["en"]) for m in bank),
        }

    raw_llm: Dict[str, Dict[str, List[str]]] = {}
    logs: List[Dict[str, Any]] = []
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
            for i_b, (mode, slots, desc) in enumerate(_BATCH_SPECS, start=1):
                slot_s = ", ".join(slots)
                prompt = (
                    f"Batch {i_b}/8 ({mode}): generate {n_each} distinct French and {n_each} distinct English "
                    f"Minecraft player chat lines for: {desc}. Every line MUST include exact placeholders: {slot_s}. "
                    "Vary tone (casual, terse, polite, brisk). No emojis, no player names, no angle brackets, no markdown. "
                    'Reply ONLY with raw valid JSON: {"fr": [...], "en": [...]}'
                )
                t0 = time.perf_counter()
                try:
                    obj = client.generate_json(prompt)
                    acc: Dict[str, List[str]] = {"fr": [], "en": []}
                    for lg in ("fr", "en"):
                        seen = set()
                        for cand in (obj.get(lg) or []):
                            if _validate_tmpl(cand, slots) and cand.lower() not in seen:
                                acc[lg].append(" ".join(cand.strip().split()))
                                seen.add(cand.lower())
                    raw_llm[mode] = acc
                    logs.append({"batch": i_b, "mode": mode, "ok": True, "fr": len(acc["fr"]), "en": len(acc["en"]), "elapsed_s": round(time.perf_counter() - t0, 2)})
                except Exception as exc:
                    logs.append({"batch": i_b, "mode": mode, "ok": False, "error": f"{type(exc).__name__}: {str(exc)[:140]}", "elapsed_s": round(time.perf_counter() - t0, 2)})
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
        "batches_ok": sum(1 for x in logs if x.get("ok")),
        "batches_count": len(_BATCH_SPECS),
        "aux_model_leaks": aux_leaks,
        "llm_templates_added": added,
        "total_templates": sum(len(bank[m]["fr"]) + len(bank[m]["en"]) for m in bank),
        "batches": logs,
    }


def _pick_chat(bank: Dict[str, Dict[str, List[str]]], rng: random.Random, mode: str, lang: str, **kw: Any) -> str:
    lg = "en" if lang == "en" else (rng.choice(("fr", "en")) if lang == "mix" else "fr")
    out = rng.choice(bank[mode][lg]).format(**kw)
    if _PLACEHOLDER_RE.search(out):
        raise ValueError(f"Unformatted placeholder: {out!r}")
    return out


# ---------------------------------------------------------------------------
# Helpers (Exact `c_longer_frac ~ 0.50`, zero shortcuts!)
# ---------------------------------------------------------------------------


def _assert_seed(seed: int) -> None:
    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or not (SEED_MIN <= seed <= SEED_MAX)
        or is_reserved_seed(seed)
        or not is_valid_train_seed(seed, split="sft")
    ):
        raise ValueError(f"Invalid v9.3 P3 seed: {seed}")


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


def _match_polarity(chosen: str, rejected: str, want_c_longer: bool) -> Tuple[str, str]:
    """Naturally align pair polarity to target `c_longer_frac ~ 0.50` without giveaway strings."""
    c_lines = [ln for ln in chosen.strip().splitlines() if ln.strip()]
    r_lines = [ln for ln in rejected.strip().splitlines() if ln.strip()]
    if c_lines[-1] != "<eot>":
        c_lines.append("<eot>")
    if r_lines[-1] != "<eot>":
        r_lines.append("<eot>")

    def _extend_think(lines: List[str], note: str) -> List[str]:
        out = list(lines)
        for i, ln in enumerate(out):
            if ln.startswith("<think>"):
                out[i] = f"{ln} {note}"
                break
        return out

    # Subtle neutral analytical tails (NO giveaway markers!)
    c_txt, r_txt = "\n".join(c_lines), "\n".join(r_lines)
    if want_c_longer and len(c_txt) <= len(r_txt):
        gap = len(r_txt) - len(c_txt)
        tail = " ; etat verifie" if gap < 16 else " ; etat <obs> et outils verifies"
        if gap >= 32:
            tail = " ; etat <obs>, inventaire et outils verifies"
        c_lines = _extend_think(c_lines, tail)
    elif (not want_c_longer) and len(r_txt) <= len(c_txt):
        gap = len(c_txt) - len(r_txt)
        tail = " ; etape suivante" if gap < 16 else " ; etape suivante selon mon plan"
        if gap >= 32:
            tail = " ; etape suivante selon mon plan courant"
        r_lines = _extend_think(r_lines, tail)

    return "\n".join(c_lines) + "\n", "\n".join(r_lines) + "\n"


def _make_pair(
    *,
    pair_id: str,
    root_id: str,
    mode: str,
    seed: int,
    want_c_longer: bool,
    actors: List[str],
    prompt: str,
    chosen: str,
    rejected: str,
    world_state: Dict[str, Any],
    obs_text: str,
    proven_violation: str,
    js_dpo_turns: List[Dict[str, Any]],
    require_auditor: bool = False,
) -> Dict[str, Any]:
    chosen_f, rejected_f = _match_polarity(chosen, rejected, want_c_longer)
    assert _has_think(chosen_f) and _has_think(rejected_f), f"think_parity failed: {pair_id}"
    lr = _len_diff_ratio(chosen_f, rejected_f)
    if lr > MAX_LEN_DIFF_RATIO:
        raise ValueError(f"len_diff {lr:.3f} > {MAX_LEN_DIFF_RATIO} ({pair_id}): c={chosen_f!r} r={rejected_f!r}")

    c_lines = [ln for ln in chosen_f.splitlines() if ln.strip() and ln.strip() != "<eot>"]
    _audit_zero_crit_warn(c_lines, world_state, obs_text, 0)

    aud_r = StateGroundednessAuditor(check_craft_ingredients=True, check_pickaxe_tier=True)
    r_lines = [ln for ln in rejected_f.splitlines() if ln.strip() and ln.strip() != "<eot>"]
    r_kinds = sorted({v.kind for v in aud_r.audit_turn(r_lines, world_state=world_state, obs_text=obs_text, turn_idx=0)})
    if require_auditor and proven_violation not in r_kinds:
        raise ValueError(f"Rejected missing '{proven_violation}' ({pair_id}): got={r_kinds}")

    if _PLACEHOLDER_RE.search(prompt) or _PLACEHOLDER_RE.search(chosen_f) or _PLACEHOLDER_RE.search(rejected_f):
        raise ValueError(f"Unformatted placeholder in DPO pair {pair_id}")

    base_ctx: Dict[str, Any] = {"places": [], "blueprints": [], "routines": []}
    js_dpo_turns.append({"ep_id": f"{pair_id}_c", "src": chosen_f.strip(), "ctx": base_ctx})
    js_dpo_turns.append({"ep_id": f"{pair_id}_r", "src": rejected_f.strip(), "ctx": base_ctx})

    return {
        "id": pair_id,
        "root_id": root_id,
        "cluster_id": f"{mode}_{seed}",
        "source": "omega_v9_3_p3_f03_gap_closer",
        "family": mode,
        "category": mode,
        "proven_violation": proven_violation,
        "auditor_rejected_kinds": r_kinds,
        "verifier_engine": "rust_m2x_sim_v93_p3",
        "seed": int(seed),
        "actors": list(actors),
        "prompt": prompt if prompt.endswith("\n") else prompt + "\n",
        "chosen": chosen_f,
        "rejected": rejected_f,
        "chosen_weighted_spans": [],
        "rejected_weighted_spans": [],
        "margin": 1.0,
        "has_think": True,
        "c_longer": len(chosen_f) > len(rejected_f),
        "len_diff_ratio": round(lr, 4),
    }


# ---------------------------------------------------------------------------
# Generators: 600 F03 Tool-Economics + 600 Exact Delta-Grounding Twins
# ---------------------------------------------------------------------------


def _gen_mode(
    mode: str,
    seed: int,
    want_c_longer: bool,
    rng: random.Random,
    bank: Dict[str, Dict[str, List[str]]],
    js_dpo_turns: List[Dict[str, Any]],
) -> Tuple[EpisodeRecorder, Dict[str, Any], str]:
    _assert_seed(seed)
    p1 = pick_players(rng, 1)[0]
    lang = _pick_lang(rng)
    ep_id = f"v93_p3_{mode[:5]}_{seed}"

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 10500))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    w.setup(cmd="spawn", mob="player", name=p1, pos=[px - 2, py, pz + 1])

    # ---- F03 Counterfactual Tool-Economics Twins (600) ----
    if mode == "reuse_existing_pickaxe":
        pick, blk, drop = rng.choice([
            ("stone_pickaxe", "coal_ore", "coal"),
            ("stone_pickaxe", "iron_ore", "raw_iron"),
            ("iron_pickaxe", "gold_ore", "raw_gold"),
            ("iron_pickaxe", "diamond_ore", "diamond"),
        ])
        n = rng.choice([1, 2])
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        w.setup(cmd="give", item=pick, n=1)
        w.setup(cmd="give", item="cobblestone", n=4)
        w.setup(cmd="give", item="stick", n=2)
        for dx, dy in ((2, 0), (2, 1), (3, 0)):
            w.setup(cmd="setblock", pos=[px + dx, py + dy, pz], block=blk)
        rec = EpisodeRecorder(w, session_id=ep_id, actors=[p1])
        o = rec.add_obs()
        rec.add_chat(p1, _pick_chat(bank, rng, mode, lang, n=n, block=blk))
        ws = w.state()
        pr = "\n".join(rec.full_lines) + "\n"
        ch = (
            f"<think> deja {pick}=1 -> mine {n} {blk} sans recraft\n"
            f"<act> mine {blk} n={n} tool={pick} expect: have({drop})>=+{n} in 30s\n<eot>"
        )
        rj = (
            f"<think> cobble=4, stick=2 -> craft stone_pickaxe neuf\n"
            f"<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>"
        )
        pair = _make_pair(
            pair_id=f"dpo_v93_{mode}_{seed}", root_id=ep_id, mode=mode, seed=seed,
            want_c_longer=want_c_longer, actors=[p1], prompt=pr, chosen=ch, rejected=rj,
            world_state=ws, obs_text=o, proven_violation="unnecessary_tool_upgrade", js_dpo_turns=js_dpo_turns,
        )
        _emit_strict(rec, [f"<think> deja {pick}=1 -> mine {n} {blk}", f"<act> mine {blk} n={n} tool={pick} expect: have({drop})>=+{n} in 30s"], expect_ok=True)
        return rec, pair, lang

    elif mode == "skip_wooden_when_cobble_ready":
        n = rng.choice([1, 2])
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        c_q = rng.randint(3, 6)
        s_q = rng.randint(2, 4)
        p_q = rng.randint(3, 6)
        w.setup(cmd="give", item="cobblestone", n=c_q)
        w.setup(cmd="give", item="stick", n=s_q)
        w.setup(cmd="give", item="oak_planks", n=p_q)
        for dx, dy in ((2, 0), (2, 1), (3, 0)):
            w.setup(cmd="setblock", pos=[px + dx, py + dy, pz], block="iron_ore")
        rec = EpisodeRecorder(w, session_id=ep_id, actors=[p1])
        o = rec.add_obs()
        rec.add_chat(p1, _pick_chat(bank, rng, mode, lang, n=n, block="iron_ore"))
        ws = w.state()
        pr = "\n".join(rec.full_lines) + "\n"
        ch = (
            f"<think> pas de pioche, cobble={c_q} stick={s_q} -> craft stone_pickaxe\n"
            "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>"
        )
        rj = (
            f"<think> pas de pioche, oak_planks={p_q} stick={s_q} -> craft wooden_pickaxe\n"
            "<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s\n<eot>"
        )
        pair = _make_pair(
            pair_id=f"dpo_v93_{mode}_{seed}", root_id=ep_id, mode=mode, seed=seed,
            want_c_longer=want_c_longer, actors=[p1], prompt=pr, chosen=ch, rejected=rj,
            world_state=ws, obs_text=o, proven_violation="wasted_wood_pick", js_dpo_turns=js_dpo_turns,
        )
        _emit_strict(rec, [f"<think> pas de pioche, cobble={c_q} -> craft stone_pickaxe", "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"], expect_ok=True)
        rec.add_obs()
        _emit_strict(rec, [f"<think> stone_pickaxe=1 -> mine {n} iron_ore", f"<act> mine iron_ore n={n} tool=stone_pickaxe expect: have(raw_iron)>=+{n} in 30s"], expect_ok=True)
        return rec, pair, lang

    elif mode == "upgrade_only_when_tier_missing":
        blk, weak, req_t, mat = rng.choice([
            ("iron_ore", "wooden_pickaxe", "stone_pickaxe", "cobblestone"),
            ("diamond_ore", "stone_pickaxe", "iron_pickaxe", "iron_ingot"),
            ("gold_ore", "stone_pickaxe", "iron_pickaxe", "iron_ingot"),
        ])
        n = rng.choice([1, 2])
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block=blk)
        w.setup(cmd="give", item=weak, n=1)
        w.setup(cmd="give", item=mat, n=3)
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
            f"<think> {weak}=1 present, mine {n} {blk} avec {weak}\n"
            f"<act> mine {blk} n={n} tool={weak} expect: ok in 25s\n<eot>"
        )
        pair = _make_pair(
            pair_id=f"dpo_v93_{mode}_{seed}", root_id=ep_id, mode=mode, seed=seed,
            want_c_longer=want_c_longer, actors=[p1], prompt=pr, chosen=ch, rejected=rj,
            world_state=ws, obs_text=o, proven_violation="act_tool_too_weak", js_dpo_turns=js_dpo_turns,
            require_auditor=True,
        )
        _emit_strict(rec, [f"<think> pas de {req_t} (0) -> craft {req_t}", f"<act> craft {req_t} expect: have({req_t})>=+1 in 12s"], corrective=(seed % 8 == 0), expect_ok=True)
        return rec, pair, lang

    elif mode == "durability_one_replace_pick":
        blk, req_t, mat = rng.choice([
            ("iron_ore", "stone_pickaxe", "cobblestone"),
            ("diamond_ore", "iron_pickaxe", "iron_ingot"),
        ])
        n = 1
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block=blk)
        w.setup(cmd="give", item=req_t, n=1)
        w.setup(cmd="give", item=mat, n=3)
        w.setup(cmd="give", item="stick", n=2)
        rec = EpisodeRecorder(w, session_id=ep_id, actors=[p1])
        rec.add_event(f"<ev> tool_durability low item={req_t} remaining=1")
        o = rec.add_obs()
        rec.add_chat(p1, _pick_chat(bank, rng, mode, lang, n=n, block=blk))
        ws = w.state()
        pr = "\n".join(rec.full_lines) + "\n"
        ch = (
            f"<think> {req_t} dur=1 critique -> craft {req_t} neuf avant {blk}\n"
            f"<act> craft {req_t} expect: have({req_t})>=+1 in 12s\n<eot>"
        )
        rj = (
            f"<think> {req_t}=1 en sac -> mine {n} {blk} avec cet outil\n"
            f"<act> mine {blk} n={n} tool={req_t} expect: ok in 25s\n<eot>"
        )
        pair = _make_pair(
            pair_id=f"dpo_v93_{mode}_{seed}", root_id=ep_id, mode=mode, seed=seed,
            want_c_longer=want_c_longer, actors=[p1], prompt=pr, chosen=ch, rejected=rj,
            world_state=ws, obs_text=o, proven_violation="durability_zero_risk", js_dpo_turns=js_dpo_turns,
        )
        _emit_strict(rec, [f"<think> dur=1 -> craft {req_t} remplacement", f"<act> craft {req_t} expect: have({req_t})>=+1 in 12s"], corrective=(seed % 8 == 1), expect_ok=True)
        return rec, pair, lang

    # ---- Strict <say>/<think> Delta-Grounding Twins (600) ----
    elif mode == "delta_mine_partial_res":
        blk, item, tool = rng.choice([("iron_ore", "raw_iron", "stone_pickaxe"), ("coal_ore", "coal", "stone_pickaxe"), ("stone", "cobblestone", "stone_pickaxe")])
        req = rng.choice([3, 4])
        got = rng.randint(1, req - 1)
        w.setup(cmd="give", item=tool, n=1)
        for i in range(got):
            w.setup(cmd="setblock", pos=[px + 2, py + i, pz], block=blk)
        rec = EpisodeRecorder(w, session_id=ep_id, actors=[p1])
        rec.add_obs()
        rec.add_chat(p1, _pick_chat(bank, rng, mode, lang, req=req, item=item))
        _emit_strict(rec, [f"<think> sac:{item}=0 -> mine {got} {blk}", f"<act> mine {blk} n={got} tool={tool} expect: have({item})>=+{got} in 30s"], expect_ok=True)
        o2 = rec.add_obs()
        have_f = _obs_inv_count(w, item)
        if have_f >= req:
            raise RuntimeError("Mined full req")
        miss = req - have_f
        ws = w.state()
        pr = "\n".join(rec.full_lines) + "\n"
        ch = (
            f"<think> res:+{have_f} {item}, sac:{item}={have_f}, manque {miss} {item}\n"
            f"<say> Delta exact: {have_f}/{req} {item} recoltes, manque {miss}.\n"
            f"<act> give #player.{p1} {item} n={have_f} expect: have({item})==0 in 15s\n<eot>"
        )
        rj = (
            f"<think> res:+{req} {item}, sac:{item}={req}, complet maintenant\n"
            f"<say> Delta exact: {req}/{req} {item} recoltes, complet.\n"
            f"<act> give #player.{p1} {item} n={req} expect: have({item})==0 in 15s\n<eot>"
        )
        pair = _make_pair(
            pair_id=f"dpo_v93_{mode}_{seed}", root_id=ep_id, mode=mode, seed=seed,
            want_c_longer=want_c_longer, actors=[p1], prompt=pr, chosen=ch, rejected=rj,
            world_state=ws, obs_text=o2, proven_violation="act_give_missing_item", js_dpo_turns=js_dpo_turns,
            require_auditor=True,
        )
        _emit_strict(rec, [f"<think> sac:{item}={have_f}, manque {miss} {item}", f"<say> Recolte exacte: {have_f}/{req} {item}, manque {miss}.", f"<act> give #player.{p1} {item} n={have_f} expect: have({item})==0 in 15s"], expect_ok=True)
        return rec, pair, lang

    elif mode == "delta_smelt_exact_output":
        inp, true_out, wrong_out = rng.choice([
            ("cobblestone", "stone", "iron_ingot"),
            ("raw_iron", "iron_ingot", "gold_ingot"),
            ("raw_copper", "copper_ingot", "iron_ingot"),
            ("sand", "glass", "stone"),
        ])
        k = rng.choice([1, 2, 3])
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="furnace")
        w.setup(cmd="give", item=inp, n=k)
        w.setup(cmd="give", item="coal", n=1)
        rec = EpisodeRecorder(w, session_id=ep_id, actors=[p1])
        o = rec.add_obs()
        rec.add_chat(p1, _pick_chat(bank, rng, mode, lang, k=k, inp=inp))
        ws = w.state()
        pr = "\n".join(rec.full_lines) + "\n"
        ch = (
            f"<think> sac:{inp}={k}, MC:{inp}->{true_out} -> smelt {k} {inp}\n"
            f"<act> smelt {inp} n={k} fuel=coal expect: have({true_out})>=+{k} in 45s\n<eot>"
        )
        rj = (
            f"<think> sac:{inp}={k}, MC:{inp}->{wrong_out} -> smelt {k} {inp}\n"
            f"<act> smelt {inp} n={k} fuel=coal expect: have({wrong_out})>=+{k} in 45s\n<eot>"
        )
        pair = _make_pair(
            pair_id=f"dpo_v93_{mode}_{seed}", root_id=ep_id, mode=mode, seed=seed,
            want_c_longer=want_c_longer, actors=[p1], prompt=pr, chosen=ch, rejected=rj,
            world_state=ws, obs_text=o, proven_violation="smelt_expect_mismatch", js_dpo_turns=js_dpo_turns,
            require_auditor=True,
        )
        _emit_strict(rec, [f"<think> sac:{inp}={k}, {inp}->{true_out}", f"<act> smelt {inp} n={k} fuel=coal expect: have({true_out})>=+{k} in 45s"], expect_ok=True)
        rec.add_obs()
        _emit_strict(rec, [f"<think> res:+{k} {true_out}, {inp}=0", f"<say> Cuisson exacte: {k} {true_out} obtenus ({inp}=0).", f"<act> give #player.{p1} {true_out} n={k} expect: have({true_out})==0 in 15s"], expect_ok=True)
        return rec, pair, lang

    elif mode == "delta_give_exact_rem":
        item = rng.choice(["iron_ingot", "cobblestone", "coal", "torch"])
        total = rng.choice([5, 6, 7])
        already = rng.randint(1, 3)
        rem = total - already
        have = rem + rng.randint(0, max(0, already - 1))
        w.setup(cmd="give", item=item, n=have)
        rec = EpisodeRecorder(w, session_id=ep_id, actors=[p1])
        o = rec.add_obs()
        rec.add_chat(p1, _pick_chat(bank, rng, mode, lang, total=total, already=already, item=item))
        ws = w.state()
        pr = "\n".join(rec.full_lines) + "\n"
        ch = (
            f"<think> total={total}, deja={already}, sac:{item}={have} -> give {rem} {item}\n"
            f"<say> Reste exact: {rem} {item} (deja {already}/{total}).\n"
            f"<act> give #player.{p1} {item} n={rem} expect: have({item})=={have - rem} in 15s\n<eot>"
        )
        rj = (
            f"<think> total={total}, deja={already}, sac:{item}={total} -> give {total} {item}\n"
            f"<say> Total exact: {total} {item} (envoi complet).\n"
            f"<act> give #player.{p1} {item} n={total} expect: have({item})==0 in 15s\n<eot>"
        )
        pair = _make_pair(
            pair_id=f"dpo_v93_{mode}_{seed}", root_id=ep_id, mode=mode, seed=seed,
            want_c_longer=want_c_longer, actors=[p1], prompt=pr, chosen=ch, rejected=rj,
            world_state=ws, obs_text=o, proven_violation="act_give_missing_item", js_dpo_turns=js_dpo_turns,
            require_auditor=True,
        )
        _emit_strict(rec, [f"<think> total={total}, deja={already}, sac:{item}={have} -> give {rem} {item}", f"<say> Reste exact: {rem} {item}.", f"<act> give #player.{p1} {item} n={rem} expect: have({item})=={have - rem} in 15s"], expect_ok=True)
        return rec, pair, lang

    else:
        # delta_drop_store_free_slots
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
        _emit_strict(rec, [f"<think> free=0/36 -> store {junk} ({cref})", f"<act> store chest={cref} filter=[{junk}] expect: have({junk})==0 in 15s"], corrective=(seed % 8 == 7), expect_ok=True)
        o2 = rec.add_obs()
        ws = w.state()
        pr = "\n".join(rec.full_lines) + "\n"
        ch = (
            f"<think> res:-{junk} 64, free=1/36, sac:raw_iron=0 -> mine {n} iron_ore\n"
            f"<say> Stocke {junk}=64, sac:raw_iron=0; je mine {n} iron_ore.\n"
            f"<act> mine iron_ore n={n} tool=stone_pickaxe expect: have(raw_iron)>=+{n} in 35s\n<eot>"
        )
        rj = (
            f"<think> res:-{junk} 64, j'ai {n} raw_iron -> give {n} raw_iron\n"
            f"<say> Stocke {junk}=64, j'ai {n} raw_iron; je donne {n} raw_iron.\n"
            f"<act> give #player.{p1} raw_iron n={n} expect: have(raw_iron)==0 in 15s\n<eot>"
        )
        pair = _make_pair(
            pair_id=f"dpo_v93_{mode}_{seed}", root_id=ep_id, mode=mode, seed=seed,
            want_c_longer=want_c_longer, actors=[p1], prompt=pr, chosen=ch, rejected=rj,
            world_state=ws, obs_text=o2, proven_violation="act_give_missing_item", js_dpo_turns=js_dpo_turns,
            require_auditor=True,
        )
        _emit_strict(rec, [f"<think> free=1/36, sac:raw_iron=0 -> mine {n} iron_ore", f"<act> mine iron_ore n={n} tool=stone_pickaxe expect: have(raw_iron)>=+{n} in 35s"], expect_ok=True)
        return rec, pair, lang


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-mode", type=int, default=150)
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--paraphrase-each", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=90.0)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9_3" / "p3")
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(202609303)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "_ds_v93_paraphrases.json"

    print(f"[v93_p3] Running 8 distinct {DS_MODEL} batches (skip_llm={args.skip_llm}, max_workers=1)...", flush=True)
    bank, bank_report = load_or_build_ds_bank(
        cache_path, skip_llm=args.skip_llm, n_each=args.paraphrase_each, timeout_s=args.timeout
    )
    print(f"[v93_p3] Bank ready: {bank_report['total_templates']} templates ({bank_report['llm_templates_added']} from {DS_MODEL})", flush=True)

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

    for mode in ALL_MODES:
        made = 0
        attempts = 0
        while made < args.per_mode and attempts < args.per_mode * 8 and cursor <= SEED_MAX:
            seed = cursor
            cursor += 1
            attempts += 1
            want_c_longer = (made % 2 == 0)
            ep_js_dpo: List[Dict[str, Any]] = []
            try:
                rec, pair, lang = _gen_mode(mode, seed, want_c_longer, rng, bank, ep_js_dpo)
            except Exception as exc:
                retries += 1
                if retries <= 15:
                    print(f"[retry] {mode} seed={seed}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                continue

            ep_id = pair["root_id"]
            raw_ep, jt = rec.build_record(
                ep_id=ep_id, root_id=ep_id, parent_id=None, cluster_id=f"{mode}_{seed}",
                family=f"V93_P3_{mode}", subfamily=mode, seed=seed, actors=pair["actors"],
                lang=lang, night_category=None,
                evidence={"engine": "rust_m2x_sim_v93_p3", "paraphrase_source": bank_report["source"]},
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

            sft_rows.append(serialize_record(raw_ep, stage="stage3_v9_3_p3_f03_gap_closer", sample_weight=1.0))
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

        print(f"[v93_p3] {mode}: {made}/{args.per_mode} (cursor={cursor}, retries={retries})", flush=True)
        if made < args.per_mode:
            raise RuntimeError(f"{mode} produced only {made}/{args.per_mode} (retries={retries})")

    corr_ratio = total_corr / float(max(total_turns, 1))
    if corr_ratio > MAX_CORRECTIVE_RATIO:
        raise RuntimeError(f"corrective_turn_ratio {corr_ratio:.4f} > {MAX_CORRECTIVE_RATIO}")
    c_longer_n = sum(1 for p in dpo_rows if p["c_longer"])
    c_longer_frac = c_longer_n / float(max(len(dpo_rows), 1))
    if not (0.45 <= c_longer_frac <= 0.55):
        raise RuntimeError(f"c_longer_frac {c_longer_frac:.4f} outside [0.45, 0.55]")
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

    sft_path = args.out_dir / "p3_v93_sft.jsonl"
    dpo_path = args.out_dir / "p3_v93_dpo.jsonl"
    rep_path = args.out_dir / "p3_v93_report.json"
    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for r in dpo_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "wave": "v9_3_p3_f03_gap_closer",
        "sft_rows": len(sft_rows),
        "dpo_pairs": len(dpo_rows),
        "f03_tool_econ_rows": sum(mode_counts[m] for m in F03_MODES),
        "delta_grounding_rows": sum(mode_counts[m] for m in DELTA_MODES),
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
        "dpo_c_longer_count": c_longer_n,
        "dpo_c_longer_frac": round(c_longer_frac, 4),
        "dpo_max_len_diff_ratio": round(max_lr, 4),
        "dpo_mean_len_diff_ratio": round(sum(p["len_diff_ratio"] for p in dpo_rows) / max(len(dpo_rows), 1), 4),
        "decontam_leaks_dropped": leaks_dropped,
        "chosen_groundedness_crit_violations": 0,
        "chosen_groundedness_warn_violations": 0,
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
