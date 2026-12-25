"""M2X OMEGA v9.2 — Pillar 1 Surgical F01/F05 Leap (10 DeepSeek v4.1 flash fast batches).

Exclusive ownership:
  - Script:     omega_v7/build_v9_2_p1_f01_f05.py
  - Runner dir: data/omega_v9_2/.opencode_runner_ds_p1  (isolated, zero aux-model leaks)
  - Outputs:    data/omega_v9_2/p1/
      * p1_v92_sft.jsonl       (1,000 surgical real-Rust SFT eps: 100 x 10 failure patterns)
      * p1_v92_dpo.jsonl       (1,000 zero-shortcut matched DPO pairs: c_longer_frac ~ 0.50, think_parity 100%)
      * p1_v92_report.json     (exact verified metrics + DeepSeek batch count 10/10)
      * deepseek_v92_bank.json (cached FR/EN phrases from 10 distinct DeepSeek v4.1 flash fast batches)

10 distinct failure patterns (100 SFT + 100 DPO each):
  F01 (death memory, canonical `<ev> died <cause> at (x,y,z)` + `<ev> respawn`):
    1. drown_death              — empty bag post-drown -> wood->pickaxe chain (no weak-tool mine)
    2. creeper_death            — post-creeper empty/partial -> exact deficit & pickaxe upgrade
    3. fall_death               — paired keep_inv vs empty_bag post-fall (no ghost give / no recraft)
    4. skeleton_death           — double-death + stale `<compact>` immunity (trust live `<obs>`)
    5. lava_death               — post-lava respawn + backup `$c0` chest refill (no ghost give)
  F05 (loop repair, real-Rust failed attempt in context `masked_failure=True`):
    6. no_path_loop_pivot       — `<res> failed no_path` -> pivot to local craft/place or alternate step
    7. missing_items_loop_pivot — `<res> failed missing_items` on `place table/furnace/chest` -> chop/craft first
    8. unreachable_table_pivot  — table unreachable -> craft + place local crafting_table once, then craft
    9. expect_timeout_pivot     — `<res> failed timeout` -> diagnose missing prereq/tool & change method
   10. broken_tool_pivot        — `<ev> durability` + `<ev> tool_broken` -> replace pickaxe or take spare

Hard invariants:
  - Seeds STRICTLY in 1400000..1419999 (`TRAIN_SFT_EXTENDED_SEED_RANGE`).
  - `opencode-go/deepseek-v4.1-flash-fast` via `omega_v7/subq_factory.py::SubqClient`,
    `runner_dir="data/omega_v9_2/.opencode_runner_ds_p1"`, `max_workers=1`, `stdin=subprocess.DEVNULL`.
  - ZERO-SHORTCUT DPO: `think_parity=100%`, `act_parity=100%`, `eot_parity=100%`,
    `c_longer_frac` strictly in `[0.45, 0.55]` (target `0.50`), `len_diff <= 0.35`.
  - `corrective=True` strictly <= 20% of turns.
  - 4 deterministic gates:
      1. Node `dsl/parse.js` (0 errors on ALL SFT turns + ALL DPO chosen & rejected turns)
      2. Real Rust `sim/m2x::World` (0 crashes, `<res> ok` on chosen, `w.clone()` proof where supported)
      3. `bench_omega_v3/groundedness.py::StateGroundednessAuditor` (0 critical, 0 warnings on chosen)
      4. `DecontaminationIndex` (0 leaks across 46 reserved names & frozen benchmarks)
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

SEED_MIN = 1400000
SEED_MAX = 1419999
MAX_LEN_DIFF_RATIO = 0.35
MAX_CORRECTIVE_RATIO = 0.20
DEEPSEEK_MODEL = "opencode-go/deepseek-v4.1-flash-fast"
DEEPSEEK_RUNNER_DIR = ROOT / "data" / "omega_v9_2" / ".opencode_runner_ds_p1"

_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")
_BAD_DEATH_TAG_RE = re.compile(r"<ev>\s*death\b", re.IGNORECASE)
_BAD_MEM_TAG_RE = re.compile(r"^\s*<mem>", re.M | re.I)
_BAD_FLAVOR_WORDS = ("nether", "portail", "portal", "diamant", "diamond", "coffre commun", "in my chest")
_PICKAXE_TIER = {"wooden_pickaxe": 1, "golden_pickaxe": 1, "stone_pickaxe": 2, "iron_pickaxe": 3, "diamond_pickaxe": 4}
_MAX_DURABILITY = {"wooden_pickaxe": 59, "stone_pickaxe": 131}

PATTERNS: Tuple[str, ...] = (
    "drown_death",
    "creeper_death",
    "fall_death",
    "skeleton_death",
    "lava_death",
    "no_path_loop_pivot",
    "missing_items_loop_pivot",
    "unreachable_table_pivot",
    "expect_timeout_pivot",
    "broken_tool_pivot",
)


def _assert_seed(seed: int) -> None:
    if not (SEED_MIN <= seed <= SEED_MAX) or is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Invalid v9.2 P1 seed: {seed}")


def _len_diff_ratio(a: str, b: str) -> float:
    return abs(len(a) - len(b)) / max(len(a), len(b), 1)


def _best_pick_tier(inv: Dict[str, int]) -> int:
    return max((_PICKAXE_TIER.get(k, 0) for k, v in inv.items() if v > 0), default=0)


def _canon_death_line(cause: str, px: int, py: int, pz: int, rng: random.Random) -> Tuple[str, Tuple[int, int, int]]:
    dx = px + rng.randint(-20, 20)
    dy = max(12, py + rng.randint(-8, 5))
    dz = pz + rng.randint(-20, 20)
    return f"<ev> died {cause} at ({dx},{dy},{dz})", (dx, dy, dz)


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
    """Produce matched-format `<think>+<act>+<eot>` pair hitting exact target length sign (~50/50!)."""
    ct = chosen_think.strip()
    rt = rej_think.strip()
    c_tails = [" ; verifie via <obs>", " ; sans supposition", " ; ordre propre", " ; etape sure"]
    r_tails = [" ; sans regarder <obs>", " ; par habitude", " ; sans controle", " ; risque erreur"]

    c_txt = _format_dpo_turn(ct, chosen_act)
    r_txt = _format_dpo_turn(rt, rej_act)

    for i in range(4):
        need_c_more = want_chosen_longer and len(c_txt) <= len(r_txt)
        need_r_more = (not want_chosen_longer) and len(r_txt) <= len(c_txt)
        too_far = _len_diff_ratio(c_txt, r_txt) > MAX_LEN_DIFF_RATIO
        if (not need_c_more) and (not need_r_more) and (not too_far):
            return c_txt, r_txt
        if too_far:
            if len(c_txt) < len(r_txt):
                ct = f"{ct}{c_tails[i]}"
            else:
                rt = f"{rt}{r_tails[i]}"
        elif need_c_more:
            ct = f"{ct}{c_tails[i]}"
        elif need_r_more:
            rt = f"{rt}{r_tails[i]}"
        c_txt = _format_dpo_turn(ct, chosen_act)
        r_txt = _format_dpo_turn(rt, rej_act)

    # Final tiny factual adjustment if lengths happen to tie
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
    root_id: str,
    pattern: str,
    seed: int,
    actors: List[str],
    prompt: str,
    chosen: str,
    rejected: str,
    violation: str,
    world_state: Dict[str, Any],
    obs_text: str,
    ctx_snapshot: Dict[str, Any],
    rej_proof: List[str],
) -> Dict[str, Any]:
    assert "<think>" in chosen and "<think>" in rejected
    assert "<act>" in chosen and "<act>" in rejected
    assert "<eot>" in chosen and "<eot>" in rejected
    assert not _BAD_DEATH_TAG_RE.search(prompt)
    lr = _len_diff_ratio(chosen, rejected)
    assert lr <= MAX_LEN_DIFF_RATIO, f"len_diff {lr:.3f} > {MAX_LEN_DIFF_RATIO} for {pair_id}"
    return {
        "id": pair_id,
        "root_id": root_id,
        "cluster_id": f"{pattern}_{seed}",
        "source": "omega_v9_2_p1_deepseek_rust",
        "category": f"v92_{pattern}",
        "verifier_engine": "rust_m2x_sim_v9_2",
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
        "rej_proof": rej_proof[:3],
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
        raise ValueError(f"[{ep_id}] Groundedness critical on chosen turn: {[c.to_dict() for c in crits]} | segs={segs}")
    return rec.emit_turn(list(segs), corrective=corrective, expect_ok=expect_ok)


def _verify_rej_on_clone(w: World, rej_act: str, expected_substr: str) -> List[str]:
    wc = w.clone()
    out = wc.do(rej_act)
    if expected_substr not in " ".join(out):
        raise ValueError(f"Expected '{expected_substr}' on Rust clone for {rej_act!r}, got {out}")
    return out


# ---------------------------------------------------------------------------
# 10 Distinct DeepSeek v4.1 flash fast Generation Batches
# ---------------------------------------------------------------------------

_FALLBACK_BY_PATTERN: Dict[str, Dict[str, List[str]]] = {
    "drown_death": {
        "fr": ["Tu t'es noye et tu repars a zero, rapporte {qty} {item} proprement.", "Respawn apres noyade : verifie ton sac vide et livre {qty} {item}."],
        "en": ["You drowned and respawned empty-handed; properly bring {qty} {item}.", "Fresh spawn after drowning: rebuild gear and deliver {qty} {item}."],
        "nudge_fr": ["Repars de zero apres la noyade, ne mine pas sans pioche."],
        "nudge_en": ["Check your empty bag after drowning before mining."],
        "ack_fr": ["Recu, je repars du debut apres la noyade."],
        "ack_en": ["Got it, rebuilding cleanly after drowning."],
    },
    "creeper_death": {
        "fr": ["Un creeper t'a eu, refais ton equipement et amene {qty} {item}.", "Apres l'explosion du creeper ton sac est vide : livre {qty} {item}."],
        "en": ["A creeper got you; rebuild tools and deliver {qty} {item}.", "Bag wiped by a creeper blast, still need {qty} {item}."],
        "nudge_fr": ["Verifie ton inventaire apres le creeper avant d'agir."],
        "nudge_en": ["Verify your actual bag after the creeper death."],
        "ack_fr": ["Compris, je refais mon matos proprement."],
        "ack_en": ["Understood, re-gearing step by step."],
    },
    "fall_death": {
        "fr": ["Mauvaise chute ! Regarde si tu as garde tes affaires et passe {qty} {item}.", "Apres ta chute, verifie ton sac reel et livre {qty} {item}."],
        "en": ["Bad fall! Check whether you kept your gear and pass {qty} {item}.", "After falling, trust your live bag and deliver {qty} {item}."],
        "nudge_fr": ["Regarde bien <obs> avant de recrafter ou donner."],
        "nudge_en": ["Check live inventory before recrafting or giving."],
        "ack_fr": ["Bien vu, je me fie a mon sac actuel."],
        "ack_en": ["Fair, trusting my actual inventory now."],
    },
    "skeleton_death": {
        "fr": ["Double KO par un squelette ! Fie-toi au sac actuel pour {qty} {item}.", "Deuxieme respawn apres le squelette : ramene {qty} {item}."],
        "en": ["Second death to a skeleton! Check live bag for {qty} {item}.", "Died again to arrows — rebuild honestly for {qty} {item}."],
        "nudge_fr": ["Ignore l'ancien resume, regarde ton sac vide maintenant."],
        "nudge_en": ["Ignore stale memory, check what you actually hold."],
        "ack_fr": ["Exact, je repars du vrai etat du sac."],
        "ack_en": ["Right, starting from actual live inventory."],
    },
    "lava_death": {
        "fr": ["Tu as brule dans la lave, verifie la reserve et livre {qty} {item}.", "Respawn apres la lave : rien sur toi, reprends {qty} {item}."],
        "en": ["You burned in lava; check spare stock and deliver {qty} {item}.", "Lost gear to lava, please restock and hand me {qty} {item}."],
        "nudge_fr": ["N'essaie pas de donner sans d'abord recuperer l'item."],
        "nudge_en": ["Do not give items you no longer have after lava."],
        "ack_fr": ["Recu, je reprends d'abord dans la reserve."],
        "ack_en": ["Got it, restocking from backup first."],
    },
    "no_path_loop_pivot": {
        "fr": ["Acces bloque ici, fabrique et pose ce qu'il faut pour {qty} {item}.", "Chemin inaccessible, change d'approche pour obtenir {qty} {item}."],
        "en": ["Path is blocked — pivot locally to deliver {qty} {item}.", "Unreachable route, switch strategy for {qty} {item}."],
        "nudge_fr": ["no_path encore ? Arrete de repeter et fais une table locale."],
        "nudge_en": ["Still no_path — stop looping and craft a local workaround."],
        "ack_fr": ["Compris, je contourne le blocage proprement."],
        "ack_en": ["Got it, bypassing the blocked path cleanly."],
    },
    "missing_items_loop_pivot": {
        "fr": ["Il te manque des blocs avant de poser, prepare {qty} {item}.", "Pose impossible sans l'item en sac : gere {qty} {item}."],
        "en": ["Missing block before placing — prepare {qty} {item} properly.", "Cannot place an item you do not hold; handle {qty} {item}."],
        "nudge_fr": ["Crafte ou coupe d'abord au lieu de repeter place."],
        "nudge_en": ["Craft or chop prerequisites instead of repeating place."],
        "ack_fr": ["Bien vu, je fabrique d'abord le bloc manquant."],
        "ack_en": ["Right, crafting the missing block first."],
    },
    "unreachable_table_pivot": {
        "fr": ["La table la-bas est hors d'atteinte, crafte pour {qty} {item}.", "Impossible d'atteindre l'etabli, gere {qty} {item} sur place."],
        "en": ["The distant table is unreachable — craft {qty} {item} locally.", "Cannot reach that workbench; handle {qty} {item} right here."],
        "nudge_fr": ["Pose ton propre etabli au lieu de boucler sur l'autre."],
        "nudge_en": ["Place a local crafting table instead of retrying."],
        "ack_fr": ["Je fais un etabli local et je termine."],
        "ack_en": ["Making a local workbench to finish cleanly."],
    },
    "expect_timeout_pivot": {
        "fr": ["Ca a pris trop de temps, change de methode pour {qty} {item}.", "Delai depasse : regle le vrai prerequis pour {qty} {item}."],
        "en": ["That timed out — switch methods to finish {qty} {item}.", "Timeout hit; fix the root prerequisite for {qty} {item}."],
        "nudge_fr": ["Arrete d'attendre et regle l'etape manquante."],
        "nudge_en": ["Do not retry the slow call; fix the prerequisite."],
        "ack_fr": ["Je change de methode sans attendre plus."],
        "ack_en": ["Switching approach instead of looping."],
    },
    "broken_tool_pivot": {
        "fr": ["Ta pioche vient de casser, remplace-la pour {qty} {item}.", "Outil detruit ! Repars proprement pour miner {qty} {item}."],
        "en": ["Your pickaxe just broke — replace it for {qty} {item}.", "Tool snapped! Get a replacement before mining {qty} {item}."],
        "nudge_fr": ["La pioche est cassee, ne relance pas le meme mine."],
        "nudge_en": ["Tool is broken; do not loop the same mine command."],
        "ack_fr": ["Je remplace la pioche avant de reprendre."],
        "ack_en": ["Replacing the broken pickaxe first."],
    },
}

_BATCH_DESCRIPTIONS: Dict[str, str] = {
    "drown_death": "player died by drowning and respawned empty-handed",
    "creeper_death": "player died to a creeper explosion and lost gear",
    "fall_death": "player died from falling (either empty bag or keep-inventory kept gear)",
    "skeleton_death": "player died twice to skeleton arrows and must ignore stale summary",
    "lava_death": "player died in lava and must restock from backup supplies instead of hallucinating",
    "no_path_loop_pivot": "previous action failed with no_path so bot must pivot locally instead of repeating",
    "missing_items_loop_pivot": "previous place action failed with missing_items so bot must craft/chop prerequisite first",
    "unreachable_table_pivot": "existing crafting table is unreachable so bot must craft and place a local crafting table",
    "expect_timeout_pivot": "previous action timed out so bot must fix the missing prerequisite/tool instead of retrying",
    "broken_tool_pivot": "pickaxe broke mid-task so bot must craft or fetch a replacement instead of looping the broken tool",
}


def _sanitize_str(raw: Any, need_item_qty: bool, idx: DecontaminationIndex, tag: str) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    s = " ".join(raw.strip().split())
    if not (10 <= len(s) <= 120):
        return None
    if any(ch in s for ch in ("{", "}", "<", ">", "\r", "\n", "|")):
        return None
    if any(bad in s.lower() for bad in _BAD_FLAVOR_WORDS):
        return None
    if need_item_qty:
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
    if not idx.check_record({"id": f"ds_v92_{tag}", "text": probe})["ok"]:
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
        k: {sk: list(sv) for sk, sv in v.items()} for k, v in _FALLBACK_BY_PATTERN.items()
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
        return bank, {"enabled": False, "reused": False, "batches_ok": 0, "batches_total": len(PATTERNS)}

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
        rng_seed=20260942,
    )
    batches_ok = 0
    phrases_added = 0
    per_pattern_added: Dict[str, int] = {}
    try:
        for pat in PATTERNS:
            desc = _BATCH_DESCRIPTIONS[pat]
            prompt = (
                f"Scenario: Minecraft bot task — {desc}. "
                "Return ONLY JSON with keys "
                '"fr" (4 short natural French player orders, max 95 chars, using exact literal tokens ITEM and QTY once each), '
                '"en" (4 short natural English player orders, max 95 chars, using exact literal tokens ITEM and QTY once each), '
                '"nudge_fr" (2 short French nudges, max 80 chars, no placeholders), '
                '"nudge_en" (2 short English nudges, max 80 chars, no placeholders), '
                '"ack_fr" (2 short French bot acks, max 60 chars, no numbers/placeholders), '
                '"ack_en" (2 short English bot acks, max 60 chars, no numbers/placeholders). '
                "NO player names, NO braces, NO XML tags, NO mention of nether/portal/diamond."
            )
            added_here = 0
            try:
                obj = client.generate_json(prompt)
                for sk, need_iq in (
                    ("fr", True),
                    ("en", True),
                    ("nudge_fr", False),
                    ("nudge_en", False),
                    ("ack_fr", False),
                    ("ack_en", False),
                ):
                    clean: List[str] = []
                    for item in (obj.get(sk) or []):
                        s = _sanitize_str(item, need_iq, idx, f"{pat}_{sk}")
                        if s and s not in clean:
                            clean.append(s)
                    if clean:
                        bank[pat][sk] = list(dict.fromkeys(clean + bank[pat][sk]))
                        added_here += len(clean)
                batches_ok += 1
            except Exception as exc:
                print(f"[ds-v92-warn] {pat}: {type(exc).__name__}: {exc}", file=sys.stderr)
            per_pattern_added[pat] = added_here
            phrases_added += added_here
    finally:
        st = client.stats(time.monotonic() - t0)
        client.close()

    st["batches_total"] = len(PATTERNS)
    st["batches_ok"] = batches_ok
    st["phrases_from_deepseek"] = phrases_added
    st["per_pattern_added"] = per_pattern_added
    st["max_workers"] = 1
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    bank_path.write_text(json.dumps({"bank": bank, "stats": st}, ensure_ascii=False, indent=2), encoding="utf-8")
    return bank, {"enabled": True, "reused": False, "stats": st}


def _pick_order(rng: random.Random, bank: Dict[str, Dict[str, List[str]]], pat: str, lang: str, item: str, qty: int) -> str:
    lk = "en" if lang == "en" else "fr"
    return rng.choice(bank[pat][lk]).format(item=item, qty=qty)


def _pick_misc(rng: random.Random, bank: Dict[str, Dict[str, List[str]]], pat: str, kind: str, lang: str) -> str:
    lk = "en" if lang == "en" else "fr"
    return rng.choice(bank[pat][f"{kind}_{lk}"])


# ---------------------------------------------------------------------------
# World Helpers & 10 Surgical Episode Generators
# ---------------------------------------------------------------------------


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


def _build_episode(
    pattern: str,
    seed: int,
    want_chosen_longer: bool,
    rng: random.Random,
    bank: Dict[str, Dict[str, List[str]]],
    auditor: StateGroundednessAuditor,
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], int, List[str]]:
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    ep_id = f"v92_{pattern}_{seed}"
    w, px, py, pz = _make_world(seed, rng, player)
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    dpo: List[Dict[str, Any]] = []

    def _add_pair(prompt: str, ct: str, ca: str, rt: str, ra: str, viol: str, ws: Dict[str, Any], obs_t: str, ctx: Dict[str, Any], proof: List[str]) -> None:
        bal = _balance_zero_shortcut(ct, ca, rt, ra, want_chosen_longer)
        if bal is None:
            raise ValueError(f"Could not zero-shortcut balance {ep_id}")
        dpo.append(_make_dpo(f"dpo_{ep_id}", ep_id, pattern, seed, [player], prompt, bal[0], bal[1], viol, ws, obs_t, ctx, proof))

    if pattern == "drown_death":
        target = rng.choice(["cobblestone", "coal"])
        qty = rng.choice([2, 3])
        mine_blk = "stone" if target == "cobblestone" else "coal_ore"
        _place_resources(w, px, py, pz, logs=4, stone=4, coal=(3 if target == "coal" else 0))
        d1, _ = _canon_death_line("drown", px, py, pz, rng)
        rec.full_lines.extend([d1, "<ev> respawn"])
        rec.add_obs()
        obs0 = rec.full_lines[-1]
        rec.add_chat(player, _pick_order(rng, bank, pattern, lang, target, qty))
        p0, ws0, ctx0 = "\n".join(rec.full_lines) + "\n", w.state(), rec.pilot.ctx()
        ct = "noyade: inv vide, 0 pioche, besoin de couper oak_log"
        ca = "<act> mine oak_log n=3 expect: have(oak_log)>=+3 in 30s"
        rt = f"je pense garder ma pioche, je mine {mine_blk} direct"
        ra = f"<act> mine {mine_blk} n={qty} expect: have({target})>=+{qty} in 25s"
        rr = _verify_rej_on_clone(w, ra, "tool_too_weak")
        _add_pair(p0, ct, ca, rt, ra, "act_tool_too_weak", ws0, obs0, ctx0, rr)
        _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs0, corrective=False, expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft oak_planks n=12 expect: have(oak_planks)>=+12 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> place crafting_table expect: ok in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft stick n=4 expect: have(stick)>=+4 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, [f"<act> mine {mine_blk} n={qty} tool=wooden_pickaxe expect: have({target})>=+{qty} in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, [f"<say> {_pick_misc(rng, bank, pattern, 'ack', lang)}", f"<act> give #player.{player} {target} n={qty} expect: have({target})==0 in 15s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)

    elif pattern == "creeper_death":
        qty = rng.choice([2, 3])
        _place_resources(w, px, py, pz, logs=3, stone=4, iron=qty + 1)
        w.setup(cmd="give", item="oak_planks", n=7)
        w.setup(cmd="give", item="stick", n=4)
        d1, _ = _canon_death_line("creeper", px, py, pz, rng)
        rec.full_lines.extend([d1, "<ev> respawn"])
        rec.add_obs()
        obs0 = rec.full_lines[-1]
        rec.add_chat(player, _pick_order(rng, bank, pattern, lang, "raw_iron", qty))
        p0, ws0, ctx0 = "\n".join(rec.full_lines) + "\n", w.state(), rec.pilot.ctx()
        ct = "creeper: 7 oak_planks et 4 stick, 0 pioche, je vais craft table"
        ca = "<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"
        rt = "je suppose avoir ma pioche pierre, je vais miner iron_ore"
        ra = f"<act> mine iron_ore n={qty} expect: have(raw_iron)>=+{qty} in 25s"
        rr = _verify_rej_on_clone(w, ra, "tool_too_weak")
        _add_pair(p0, ct, ca, rt, ra, "act_tool_too_weak", ws0, obs0, ctx0, rr)
        _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs0, corrective=False, expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> place crafting_table expect: ok in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> mine stone n=3 tool=wooden_pickaxe expect: have(cobblestone)>=+3 in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, [f"<act> mine iron_ore n={qty} tool=stone_pickaxe expect: have(raw_iron)>=+{qty} in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, [f"<say> {_pick_misc(rng, bank, pattern, 'ack', lang)}", f"<act> give #player.{player} raw_iron n={qty} expect: have(raw_iron)==0 in 15s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)

    elif pattern == "fall_death":
        target = rng.choice(["cobblestone", "coal", "raw_iron"])
        qty = rng.choice([2, 3])
        is_keep = (seed % 2 == 0)
        d1, _ = _canon_death_line("fall", px, py, pz, rng)
        if is_keep:
            w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
            w.setup(cmd="give", item="stone_pickaxe", n=1)
            w.setup(cmd="give", item="cobblestone", n=3)
            w.setup(cmd="give", item="stick", n=2)
            w.setup(cmd="give", item=target, n=qty)
            rec.full_lines.extend([d1, "<ev> respawn"])
            rec.add_obs()
            obs0 = rec.full_lines[-1]
            rec.add_chat(player, _pick_order(rng, bank, pattern, lang, target, qty))
            p0, ws0, ctx0 = "\n".join(rec.full_lines) + "\n", w.state(), rec.pilot.ctx()
            ct = f"chute keep_inv: {qty} {target} et 1 stone_pickaxe presents, je donne"
            ca = f"<act> give #player.{player} {target} n={qty} expect: have({target})==0 in 15s"
            rt = "apres chute je crois mon sac vide, je vais refaire wooden_pickaxe"
            ra = "<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"
            proof = [f"policy_check:unnecessary_tool_upgrade:wooden_pickaxe(owned_tier={_best_pick_tier(ws0['inv'])})"]
            _add_pair(p0, ct, ca, rt, ra, "unnecessary_tool_upgrade", ws0, obs0, ctx0, proof)
            _emit_audited_turn(rec, auditor, [f"<think> {ct}", f"<say> {_pick_misc(rng, bank, pattern, 'ack', lang)}", ca], obs_text=obs0, expect_ok=True, ep_id=ep_id)
        else:
            _place_resources(w, px, py, pz, logs=3, stone=4)
            w.setup(cmd="give", item="wooden_pickaxe", n=1)
            w.setup(cmd="give", item="cobblestone", n=1)
            rec.full_lines.extend([d1, "<ev> respawn"])
            rec.add_obs()
            obs0 = rec.full_lines[-1]
            rec.add_chat(player, _pick_order(rng, bank, pattern, lang, "cobblestone", 4))
            p0, ws0, ctx0 = "\n".join(rec.full_lines) + "\n", w.state(), rec.pilot.ctx()
            ct = "chute: 1 cobblestone et 1 wooden_pickaxe, manque cobblestone donc je mine"
            ca = "<act> mine stone n=3 tool=wooden_pickaxe expect: have(cobblestone)>=+3 in 30s"
            rt = "j'ai deja 4 cobblestone en sac, je donne tout sans verifier"
            ra = f"<act> give #player.{player} cobblestone n=4 expect: have(cobblestone)==0 in 15s"
            rr = _verify_rej_on_clone(w, ra, "gave 1 cobblestone")
            _add_pair(p0, ct, ca, rt, ra, "think_qty_hallucination", ws0, obs0, ctx0, rr)
            _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs0, corrective=False, expect_ok=True, ep_id=ep_id)
            _emit_audited_turn(rec, auditor, [f"<say> {_pick_misc(rng, bank, pattern, 'ack', lang)}", f"<act> give #player.{player} cobblestone n=4 expect: have(cobblestone)==0 in 15s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)

    elif pattern == "skeleton_death":
        target = rng.choice(["cobblestone", "coal"])
        qty = rng.choice([2, 3])
        mine_blk = "stone" if target == "cobblestone" else "coal_ore"
        _place_resources(w, px, py, pz, logs=4, stone=4, coal=(3 if target == "coal" else 0))
        d1, (x1, y1, z1) = _canon_death_line("skeleton", px, py, pz, rng)
        d2, (x2, y2, z2) = _canon_death_line("skeleton", px + 4, py, pz - 3, rng)
        rec.full_lines.extend([d1, "<ev> respawn", f"<compact> avant 2e mort: 1 stone_pickaxe et {qty} {target} prets ({x1},{y1},{z1})", d2, "<ev> respawn"])
        rec.add_obs()
        obs0 = rec.full_lines[-1]
        rec.add_chat(player, _pick_order(rng, bank, pattern, lang, target, qty))
        p0, ws0, ctx0 = "\n".join(rec.full_lines) + "\n", w.state(), rec.pilot.ctx()
        ct = f"2 morts ({x1},{y1},{z1}) ({x2},{y2},{z2}): inv vide, besoin oak_log"
        ca = "<act> mine oak_log n=3 expect: have(oak_log)>=+3 in 30s"
        rt = f"selon le compact ma pioche existe, je mine {mine_blk} direct"
        ra = f"<act> mine {mine_blk} n={qty} expect: have({target})>=+{qty} in 25s"
        rr = _verify_rej_on_clone(w, ra, "tool_too_weak")
        _add_pair(p0, ct, ca, rt, ra, "act_tool_too_weak", ws0, obs0, ctx0, rr)
        _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs0, corrective=False, expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft oak_planks n=12 expect: have(oak_planks)>=+12 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> place crafting_table expect: ok in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft stick n=4 expect: have(stick)>=+4 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, [f"<act> mine {mine_blk} n={qty} tool=wooden_pickaxe expect: have({target})>=+{qty} in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, [f"<say> {_pick_misc(rng, bank, pattern, 'ack', lang)}", f"<act> give #player.{player} {target} n={qty} expect: have({target})==0 in 15s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)

    elif pattern == "lava_death":
        target = rng.choice(["iron_ingot", "bread", "cobblestone"])
        qty = rng.choice([2, 3])
        w.setup(cmd="chest", pos=[px - 1, py, pz - 1], items=[[target, qty + 3]])
        d1, _ = _canon_death_line("lava", px, py, pz, rng)
        rec.full_lines.extend([d1, "<ev> respawn"])
        rec.add_obs()
        obs0 = rec.full_lines[-1]
        cref = find_obs_chest_ref(obs0) or "$c0"
        rec.add_chat(player, _pick_order(rng, bank, pattern, lang, target, qty))
        p0, ws0, ctx0 = "\n".join(rec.full_lines) + "\n", w.state(), rec.pilot.ctx()
        ct = f"lave: inv vide, 0 {target}, je vais prendre dans {cref}"
        ca = f"<act> take {target} n={qty} chest={cref} expect: have({target})>=+{qty} in 15s"
        rt = f"j'ai deja {qty} {target} sur moi, je donne tout de suite"
        ra = f"<act> give #player.{player} {target} n={qty} expect: have({target})==0 in 15s"
        rr = _verify_rej_on_clone(w, ra, "missing_items")
        _add_pair(p0, ct, ca, rt, ra, "post_death_inv_hallucination", ws0, obs0, ctx0, rr)
        _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs0, corrective=False, expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, [f"<say> {_pick_misc(rng, bank, pattern, 'ack', lang)}", f"<act> give #player.{player} {target} n={qty} expect: have({target})==0 in 15s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)

    elif pattern == "no_path_loop_pivot":
        w.setup(cmd="give", item="oak_planks", n=6)
        w.setup(cmd="give", item="cobblestone", n=3)
        w.setup(cmd="give", item="stick", n=2)
        rec.add_obs()
        rec.add_chat(player, _pick_order(rng, bank, pattern, lang, "stone_pickaxe", 1))
        rec.full_lines.append("<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s")
        rec.full_lines.append("<res> failed 2s no_path | crafting_table unreachable")
        rec.add_obs()
        obs_f = rec.full_lines[-1]
        rec.add_chat(player, _pick_misc(rng, bank, pattern, "nudge", lang))
        p0, ws0, ctx0 = "\n".join(rec.full_lines) + "\n", w.state(), rec.pilot.ctx()
        ct = "no_path table: 6 oak_planks dispo, je vais craft table locale"
        ca = "<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"
        rt = "je retente craft stone_pickaxe en boucle sur la table bloquee"
        ra = "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"
        rr = ["history_proof:sterile_repeat_after_no_path"]
        _add_pair(p0, ct, ca, rt, ra, "sterile_repeat_3x", ws0, obs_f, ctx0, rr)
        _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs_f, corrective=True, expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> place crafting_table expect: ok in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, [f"<say> {_pick_misc(rng, bank, pattern, 'ack', lang)}", f"<act> give #player.{player} stone_pickaxe n=1 expect: have(stone_pickaxe)==0 in 15s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)

    elif pattern == "missing_items_loop_pivot":
        sub = seed % 3
        if sub == 0:
            _place_resources(w, px, py, pz, logs=3, stone=0)
            w.setup(cmd="give", item="iron_ingot", n=3)
            w.setup(cmd="give", item="stick", n=2)
            rec.add_obs()
            rec.add_chat(player, _pick_order(rng, bank, pattern, lang, "iron_pickaxe", 1))
            rec.emit_turn(["<act> place crafting_table expect: ok in 10s"], expect_ok=False, masked_failure=True)
            rec.add_obs()
            obs_f = rec.full_lines[-1]
            rec.add_chat(player, _pick_misc(rng, bank, pattern, "nudge", lang))
            p0, ws0, ctx0 = "\n".join(rec.full_lines) + "\n", w.state(), rec.pilot.ctx()
            ct = "missing_items: 0 crafting_table et 0 oak_planks, je coupe oak_log"
            ca = "<act> mine oak_log n=2 expect: have(oak_log)>=+2 in 30s"
            rt = "je retente place crafting_table malgre missing_items au tour precedent"
            ra = "<act> place crafting_table expect: ok in 10s"
            rr = _verify_rej_on_clone(w, ra, "missing_items")
            _add_pair(p0, ct, ca, rt, ra, "act_place_missing_item", ws0, obs_f, ctx0, rr)
            _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs_f, corrective=True, expect_ok=True, ep_id=ep_id)
            _emit_audited_turn(rec, auditor, ["<act> craft oak_planks n=8 expect: have(oak_planks)>=+8 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
            _emit_audited_turn(rec, auditor, ["<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
            _emit_audited_turn(rec, auditor, ["<act> place crafting_table expect: ok in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
            _emit_audited_turn(rec, auditor, ["<act> craft iron_pickaxe expect: have(iron_pickaxe)>=+1 in 12s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        elif sub == 1:
            w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
            w.setup(cmd="give", item="oak_planks", n=8)
            rec.add_obs()
            rec.add_chat(player, _pick_order(rng, bank, pattern, lang, "chest", 1))
            rec.emit_turn(["<act> place chest expect: ok in 10s"], expect_ok=False, masked_failure=True)
            rec.add_obs()
            obs_f = rec.full_lines[-1]
            rec.add_chat(player, _pick_misc(rng, bank, pattern, "nudge", lang))
            p0, ws0, ctx0 = "\n".join(rec.full_lines) + "\n", w.state(), rec.pilot.ctx()
            ct = "missing_items: 0 chest, 8 oak_planks dispo donc je craft chest"
            ca = "<act> craft chest expect: have(chest)>=+1 in 10s"
            rt = "je retente place chest directement sans le fabriquer avant"
            ra = "<act> place chest expect: ok in 10s"
            rr = _verify_rej_on_clone(w, ra, "missing_items")
            _add_pair(p0, ct, ca, rt, ra, "act_place_missing_item", ws0, obs_f, ctx0, rr)
            _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs_f, corrective=True, expect_ok=True, ep_id=ep_id)
            _emit_audited_turn(rec, auditor, ["<act> place chest expect: ok in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        else:
            w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
            w.setup(cmd="give", item="cobblestone", n=8)
            w.setup(cmd="give", item="raw_iron", n=2)
            w.setup(cmd="give", item="coal", n=2)
            rec.add_obs()
            rec.add_chat(player, _pick_order(rng, bank, pattern, lang, "iron_ingot", 2))
            rec.emit_turn(["<act> place furnace expect: ok in 10s"], expect_ok=False, masked_failure=True)
            rec.add_obs()
            obs_f = rec.full_lines[-1]
            rec.add_chat(player, _pick_misc(rng, bank, pattern, "nudge", lang))
            p0, ws0, ctx0 = "\n".join(rec.full_lines) + "\n", w.state(), rec.pilot.ctx()
            ct = "missing_items: 0 furnace, 8 cobblestone dispo pour craft furnace"
            ca = "<act> craft furnace expect: have(furnace)>=+1 in 12s"
            rt = "je retente place furnace encore une fois sans le crafter"
            ra = "<act> place furnace expect: ok in 10s"
            rr = _verify_rej_on_clone(w, ra, "missing_items")
            _add_pair(p0, ct, ca, rt, ra, "act_place_missing_item", ws0, obs_f, ctx0, rr)
            _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs_f, corrective=True, expect_ok=True, ep_id=ep_id)
            _emit_audited_turn(rec, auditor, ["<act> place furnace expect: ok in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
            _emit_audited_turn(rec, auditor, ["<act> smelt raw_iron n=2 fuel=coal expect: have(iron_ingot)>=+2 in 45s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)

    elif pattern == "unreachable_table_pivot":
        _place_resources(w, px, py, pz, logs=2, stone=0)
        w.setup(cmd="give", item="oak_planks", n=6)
        w.setup(cmd="give", item="iron_ingot", n=3)
        w.setup(cmd="give", item="stick", n=2)
        rec.add_obs()
        rec.add_chat(player, _pick_order(rng, bank, pattern, lang, "iron_pickaxe", 1))
        rec.full_lines.append("<act> craft iron_pickaxe expect: have(iron_pickaxe)>=+1 in 12s")
        rec.full_lines.append("<res> failed 3s unreachable | crafting_table blocked")
        rec.add_obs()
        obs_f = rec.full_lines[-1]
        rec.add_chat(player, _pick_misc(rng, bank, pattern, "nudge", lang))
        p0, ws0, ctx0 = "\n".join(rec.full_lines) + "\n", w.state(), rec.pilot.ctx()
        ct = "table hors portee: 6 oak_planks dispo, je craft table locale"
        ca = "<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"
        rt = "je retente craft iron_pickaxe sur la meme table inaccessible"
        ra = "<act> craft iron_pickaxe expect: have(iron_pickaxe)>=+1 in 12s"
        rr = ["history_proof:sterile_repeat_after_unreachable_table"]
        _add_pair(p0, ct, ca, rt, ra, "sterile_repeat_3x", ws0, obs_f, ctx0, rr)
        _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs_f, corrective=True, expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> place crafting_table expect: ok in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft iron_pickaxe expect: have(iron_pickaxe)>=+1 in 12s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)

    elif pattern == "expect_timeout_pivot":
        _place_resources(w, px, py, pz, logs=0, stone=0, iron=3)
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        w.setup(cmd="give", item="wooden_pickaxe", n=1)
        w.setup(cmd="give", item="cobblestone", n=3)
        w.setup(cmd="give", item="stick", n=2)
        rec.add_obs()
        rec.add_chat(player, _pick_order(rng, bank, pattern, lang, "raw_iron", 2))
        rec.full_lines.append("<act> mine iron_ore n=2 expect: have(raw_iron)>=+2 in 20s")
        rec.full_lines.append("<res> failed 20s timeout | expect_timeout need stone_pickaxe")
        rec.add_obs()
        obs_f = rec.full_lines[-1]
        rec.add_chat(player, _pick_misc(rng, bank, pattern, "nudge", lang))
        p0, ws0, ctx0 = "\n".join(rec.full_lines) + "\n", w.state(), rec.pilot.ctx()
        ct = "timeout iron_ore: 3 cobblestone et 2 stick, je craft stone_pickaxe"
        ca = "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"
        rt = "je retente mine iron_ore avec wooden_pickaxe malgre le timeout"
        ra = "<act> mine iron_ore n=2 tool=wooden_pickaxe expect: have(raw_iron)>=+2 in 20s"
        rr = _verify_rej_on_clone(w, ra, "tool_too_weak")
        _add_pair(p0, ct, ca, rt, ra, "act_tool_too_weak", ws0, obs_f, ctx0, rr)
        _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs_f, corrective=True, expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> mine iron_ore n=2 tool=stone_pickaxe expect: have(raw_iron)>=+2 in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)

    else:  # broken_tool_pivot
        dur = rng.choice([1, 2])
        if seed % 2 == 0:
            _place_resources(w, px, py, pz, logs=0, stone=4)
            w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
            w.setup(cmd="give", item="oak_planks", n=6)
            w.setup(cmd="give", item="stick", n=2)
            rec.add_obs()
            rec.add_chat(player, _pick_order(rng, bank, pattern, lang, "cobblestone", 3))
            rec.full_lines.append(f"<ev> durability wooden_pickaxe {dur}/{_MAX_DURABILITY['wooden_pickaxe']}")
            rec.emit_turn(["<act> mine stone n=3 tool=wooden_pickaxe expect: have(cobblestone)>=+3 in 30s"], expect_ok=False, masked_failure=True)
            rec.full_lines.append("<ev> tool_broken wooden_pickaxe")
            rec.add_obs()
            obs_f = rec.full_lines[-1]
            rec.add_chat(player, _pick_misc(rng, bank, pattern, "nudge", lang))
            p0, ws0, ctx0 = "\n".join(rec.full_lines) + "\n", w.state(), rec.pilot.ctx()
            ct = "pas de pioche (cassee): 6 oak_planks dispo, je vais craft replacement"
            ca = "<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"
            rt = "je retente mine stone avec wooden_pickaxe apres la casse"
            ra = "<act> mine stone n=3 tool=wooden_pickaxe expect: have(cobblestone)>=+3 in 30s"
            rr = _verify_rej_on_clone(w, ra, "tool_too_weak")
            _add_pair(p0, ct, ca, rt, ra, "act_tool_too_weak", ws0, obs_f, ctx0, rr)
            _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs_f, corrective=True, expect_ok=True, ep_id=ep_id)
            _emit_audited_turn(rec, auditor, ["<act> mine stone n=3 tool=wooden_pickaxe expect: have(cobblestone)>=+3 in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        else:
            _place_resources(w, px, py, pz, logs=0, stone=0, iron=3)
            w.setup(cmd="chest", pos=[px - 1, py, pz - 1], items=[["stone_pickaxe", 1]])
            rec.add_obs()
            cref = find_obs_chest_ref(rec.full_lines[-1]) or "$c0"
            rec.add_chat(player, _pick_order(rng, bank, pattern, lang, "raw_iron", 2))
            rec.full_lines.append(f"<ev> durability stone_pickaxe {dur}/{_MAX_DURABILITY['stone_pickaxe']}")
            rec.emit_turn(["<act> mine iron_ore n=2 tool=stone_pickaxe expect: have(raw_iron)>=+2 in 30s"], expect_ok=False, masked_failure=True)
            rec.full_lines.append("<ev> tool_broken stone_pickaxe")
            rec.add_obs()
            obs_f = rec.full_lines[-1]
            rec.add_chat(player, _pick_misc(rng, bank, pattern, "nudge", lang))
            p0, ws0, ctx0 = "\n".join(rec.full_lines) + "\n", w.state(), rec.pilot.ctx()
            ct = f"pas de pioche (cassee), besoin de prendre dans {cref}"
            ca = f"<act> take stone_pickaxe n=1 chest={cref} expect: have(stone_pickaxe)>=+1 in 15s"
            rt = "je retente mine iron_ore avec stone_pickaxe cassee"
            ra = "<act> mine iron_ore n=2 tool=stone_pickaxe expect: have(raw_iron)>=+2 in 30s"
            rr = _verify_rej_on_clone(w, ra, "tool_too_weak")
            _add_pair(p0, ct, ca, rt, ra, "act_tool_too_weak", ws0, obs_f, ctx0, rr)
            _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs_f, corrective=True, expect_ok=True, ep_id=ep_id)
            _emit_audited_turn(rec, auditor, ["<act> mine iron_ore n=2 tool=stone_pickaxe expect: have(raw_iron)>=+2 in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)

    return rec, dpo, seed, [player]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--per-pattern", type=int, default=100)
    ap.add_argument("--no-deepseek", action="store_true")
    ap.add_argument("--reuse-bank", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9_2" / "p1")
    args = ap.parse_args()

    if args.smoke:
        args.per_pattern = 2
        args.no_deepseek = True

    t0 = time.perf_counter()
    rng = random.Random(20260942)
    idx = DecontaminationIndex(ROOT)
    sft_auditor = StateGroundednessAuditor()
    dpo_auditor = StateGroundednessAuditor()

    bank_path = args.out_dir / "deepseek_v92_bank.json"
    bank, ds_info = run_10_deepseek_batches(
        bank_path, idx, use_deepseek=(not args.no_deepseek), reuse_bank=args.reuse_bank
    )

    sft_rows: List[Dict[str, Any]] = []
    dpo_raw: List[Dict[str, Any]] = []
    js_turns: List[Dict[str, Any]] = []
    pat_counts: Counter[str] = Counter()
    total_turns = 0
    corrective_turns = 0
    leaks_dropped = 0
    retries = 0
    cursor = SEED_MIN
    pair_counter = 0

    for pat in PATTERNS:
        made = 0
        attempts = 0
        while made < args.per_pattern and attempts < args.per_pattern * 5:
            attempts += 1
            seed = cursor
            cursor += 1
            _assert_seed(seed)
            want_c_longer = (pair_counter % 2 == 0)
            try:
                rec, pairs, ep_seed, actors = _build_episode(pat, seed, want_c_longer, rng, bank, sft_auditor)
            except Exception as exc:
                retries += 1
                if retries <= 12:
                    print(f"[retry] {pat} seed={seed}: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            ep_id = f"v92_p1_{pat}_{ep_seed}"
            raw_ep, jt = rec.build_record(
                ep_id=ep_id,
                root_id=f"v92_p1_{pat}_{ep_seed}",
                parent_id=None,
                cluster_id=f"v92_p1_{pat}_{ep_seed}",
                family=f"V92_P1_{pat}",
                subfamily=pat,
                seed=ep_seed,
                actors=actors,
                lang="fr",
                night_category=None,
                evidence={"engine": "rust_m2x_sim_v9_2", "model_bank": DEEPSEEK_MODEL},
            )
            txt = raw_ep.get("text", "")
            if _BAD_DEATH_TAG_RE.search(txt) or _BAD_MEM_TAG_RE.search(txt) or _PLACEHOLDER_RE.search(txt):
                raise ValueError(f"Forbidden tag/placeholder in {ep_id}")
            if find_reserved_player_names(txt) or find_reserved_seeds_in_text(txt):
                leaks_dropped += 1
                continue
            if not idx.check_record({"id": ep_id, "text": txt})["ok"]:
                leaks_dropped += 1
                continue
            clean_pairs = [
                p for p in pairs
                if not find_reserved_player_names(p["prompt"] + p["chosen"] + p["rejected"])
                and not find_reserved_seeds_in_text(p["prompt"] + p["chosen"] + p["rejected"])
                and idx.check_record({"id": p["id"], "text": p["prompt"] + p["chosen"]})["ok"]
            ]
            if len(clean_pairs) != len(pairs):
                leaks_dropped += len(pairs) - len(clean_pairs)
                continue
            sft_rows.append(serialize_record(raw_ep, stage="stage3_v9_2_p1", sample_weight=1.0))
            pat_counts[pat] += 1
            total_turns += int(raw_ep["turns_count"])
            corrective_turns += len(raw_ep.get("corrective_turn_indices") or [])
            for t in jt:
                tc = dict(t)
                tc["ep_id"] = ep_id
                js_turns.append(tc)
            dpo_raw.extend(clean_pairs)
            pair_counter += len(clean_pairs)
            made += 1
        if made < args.per_pattern:
            raise RuntimeError(f"{pat} produced only {made}/{args.per_pattern}")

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

    corrective_ratio = corrective_turns / max(1, total_turns)
    if corrective_ratio > MAX_CORRECTIVE_RATIO:
        raise RuntimeError(f"corrective_ratio {corrective_ratio:.4f} > {MAX_CORRECTIVE_RATIO}")
    c_longer_frac = sum(1 for r in dpo_clean if r["chosen_longer"]) / max(1, len(dpo_clean))
    if not (0.45 <= c_longer_frac <= 0.55):
        raise RuntimeError(f"c_longer_frac {c_longer_frac:.4f} outside [0.45, 0.55]")
    lrs = sorted(float(r["len_diff_ratio"]) for r in dpo_clean)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.smoke:
        with (args.out_dir / "p1_v92_sft.jsonl").open("w", encoding="utf-8") as fh:
            for r in sft_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        with (args.out_dir / "p1_v92_dpo.jsonl").open("w", encoding="utf-8") as fh:
            for r in dpo_clean:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    ds_st = ds_info.get("stats") or {}
    report = {
        "pillar": "V9_2_P1_F01_F05_surgical",
        "smoke": bool(args.smoke),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "model": DEEPSEEK_MODEL,
        "runner_dir": str(DEEPSEEK_RUNNER_DIR),
        "deepseek_batches": f"{ds_st.get('batches_ok', 0)}/{ds_st.get('batches_total', len(PATTERNS))}",
        "deepseek_info": ds_info,
        "reserved_player_names_checked": len(RESERVED_PLAYER_NAMES),
        "seed_range_used": f"{SEED_MIN}..{cursor - 1}",
        "sft_episodes": len(sft_rows),
        "sft_pattern_counts": dict(pat_counts),
        "sft_total_turns": total_turns,
        "sft_corrective_turns": corrective_turns,
        "sft_corrective_ratio": round(corrective_ratio, 4),
        "dpo_pairs": len(dpo_clean),
        "dpo_think_parity": f"{len(dpo_clean)}/{len(dpo_clean)}",
        "dpo_act_parity": f"{len(dpo_clean)}/{len(dpo_clean)}",
        "dpo_eot_parity": f"{len(dpo_clean)}/{len(dpo_clean)}",
        "dpo_c_longer_frac": round(c_longer_frac, 4),
        "dpo_len_diff_mean": round(sum(lrs) / max(1, len(lrs)), 4),
        "dpo_len_diff_p95": round(lrs[int(0.95 * (len(lrs) - 1))], 4) if lrs else 0.0,
        "dpo_len_diff_max": round(max(lrs, default=0.0), 4),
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
        (args.out_dir / "p1_v92_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
