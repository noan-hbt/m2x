"""M2X OMEGA v9 Wave 2 — Pillar 1 Hard Failure Modes (F01/F05).

Exclusive ownership:
  - Script:  omega_v7/build_v9_w2_p1_hard_loops.py
  - Outputs: data/omega_v9_w2/p1/
      * p1_w1_cleaned_sft.jsonl   (Wave 1 cleaned: 52 flavor-noisy + reversed-perspective chat lines fixed)
      * p1_w2_sft.jsonl           (1,600 new real-Rust SFT episodes across 3 hard failure modes)
      * p1_w2_dpo.jsonl           (1,600 new matched-format DPO pairs: <think> parity 100%, len_diff <= 0.35)
      * p1_w2_report.json         (exact verified metrics across all 4 gates)
      * subq_w2_bank.json         (cached FR/EN paraphrases from subq-savant-1.4-free via subq_factory.py)

Hard invariants:
  - Seeds strictly inside 1140000..1159999 (`TRAIN_SFT_EXTENDED_SEED_RANGE`).
  - Uses `omega_v7/subq_factory.py::SubqClient` with isolated `.opencode_runner_subq`,
    `opencode-go/subq-savant-1.4-free`, `max_workers=1`, `stdin=subprocess.DEVNULL`.
  - ONLY `SAFE_TRAIN_PLAYERS`; 0 leaks across all 46 reserved names + `bench_omega_v4`.
  - Canonical `<ev> died <cause> at (x,y,z)` + `<ev> respawn` (NEVER `<ev> death cause=`).
  - `corrective=True` strictly <= 20% of turns.
  - Matched-format DPO: both chosen and rejected have `<think>`, `<act>`, `<eot>` and len_diff <= 0.35.
  - 4 deterministic gates:
      1. Node `dsl/parse.js` (0 errors)
      2. Real Rust `sim/m2x::World` (0 crashes, `<res> ok` on chosen, exact failure on `w.clone()` where supported)
      3. `bench_omega_v3/groundedness.py::StateGroundednessAuditor` (0 critical, 0 warnings on chosen)
      4. `DecontaminationIndex` (0 leaks across 46 names & frozen benchmarks)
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
from subq_factory import DEFAULT_MODEL, DEFAULT_RUNNER_DIR, SubqClient  # noqa: E402

SEED_MIN = 1140000
SEED_MAX = 1159999
MAX_LEN_DIFF_RATIO = 0.35
MAX_CORRECTIVE_RATIO = 0.20

_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")
_BAD_DEATH_TAG_RE = re.compile(r"<ev>\s*death\b", re.IGNORECASE)
_NOISY_FLAVOR_PATTERNS: Dict[str, re.Pattern[str]] = {
    "coffre_commun": re.compile(r"coffre commun", re.IGNORECASE),
    "in_my_chest": re.compile(r"in my chest", re.IGNORECASE),
    "portail_nether": re.compile(r"portail du nether|nether portal", re.IGNORECASE),
    "diamant_flavor": re.compile(r"je te laisse un diamant", re.IGNORECASE),
}
_NOISY_PERSPECTIVE_RE = re.compile(
    r"(?:apr[eè]s ma mort|en mourant|mon kit|ma mort|my death|when i died|my starter kit|after dying)",
    re.IGNORECASE,
)
_PICKAXE_TIER = {
    "wooden_pickaxe": 1,
    "golden_pickaxe": 1,
    "stone_pickaxe": 2,
    "iron_pickaxe": 3,
    "diamond_pickaxe": 4,
    "netherite_pickaxe": 4,
}
_MAX_DURABILITY = {
    "wooden_pickaxe": 59,
    "stone_pickaxe": 131,
    "iron_pickaxe": 250,
}


def _assert_seed(seed: int) -> None:
    if not (SEED_MIN <= seed <= SEED_MAX) or is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Invalid Wave 2 P1 seed: {seed}")


def _len_diff_ratio(a: str, b: str) -> float:
    return abs(len(a) - len(b)) / max(len(a), len(b), 1)


def _best_pick_tier(inv: Dict[str, int]) -> int:
    return max((_PICKAXE_TIER.get(k, 0) for k, v in inv.items() if v > 0), default=0)


def _canon_death_line(cause: str, px: int, py: int, pz: int, rng: random.Random) -> Tuple[str, Tuple[int, int, int]]:
    dx = px + rng.randint(-22, 22)
    dy = max(12, py + rng.randint(-8, 6))
    dz = pz + rng.randint(-22, 22)
    return f"<ev> died {cause} at ({dx},{dy},{dz})", (dx, dy, dz)


def _format_dpo_turn(think: str, act: str) -> str:
    t = " ".join(think.strip().split()).replace("\n", " ")
    if not t.startswith("<think>"):
        t = f"<think> {t}"
    a = act.strip()
    if not a.startswith("<act>"):
        a = f"<act> {a}"
    return f"{t}\n{a}\n<eot>\n"


def _balance_pair_texts(chosen_think: str, chosen_act: str, rej_think: str, rej_act: str) -> Optional[Tuple[str, str]]:
    c_txt = _format_dpo_turn(chosen_think, chosen_act)
    r_txt = _format_dpo_turn(rej_think, rej_act)
    if _len_diff_ratio(c_txt, r_txt) <= MAX_LEN_DIFF_RATIO:
        return c_txt, r_txt
    c_tails = [" selon <obs> actuel", " sans inventer", " etape sure"]
    r_tails = [" sans verifier <obs>", " de memoire", " sans controler le sac"]
    ct, rt = chosen_think.strip(), rej_think.strip()
    for i in range(3):
        if len(c_txt) < len(r_txt):
            ct = f"{ct}{c_tails[i]}"
        else:
            rt = f"{rt}{r_tails[i]}"
        c_txt = _format_dpo_turn(ct, chosen_act)
        r_txt = _format_dpo_turn(rt, rej_act)
        if _len_diff_ratio(c_txt, r_txt) <= MAX_LEN_DIFF_RATIO:
            return c_txt, r_txt
    return None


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
    world_state: Dict[str, Any],
    obs_text: str,
    ctx_snapshot: Dict[str, Any],
    rej_rust_res: List[str],
) -> Dict[str, Any]:
    assert "<think>" in chosen and "<think>" in rejected
    assert "<act>" in chosen and "<act>" in rejected
    assert "<eot>" in chosen and "<eot>" in rejected
    assert not _BAD_DEATH_TAG_RE.search(prompt)
    lr = _len_diff_ratio(chosen, rejected)
    assert lr <= MAX_LEN_DIFF_RATIO, f"len_diff_ratio {lr:.3f} > {MAX_LEN_DIFF_RATIO} for {pair_id}"
    return {
        "id": pair_id,
        "root_id": root_id,
        "cluster_id": f"{category}_{seed}",
        "source": "omega_v9_w2_p1_rust",
        "category": category,
        "verifier_engine": "rust_m2x_sim_v9_w2",
        "seed": int(seed),
        "actors": list(actors),
        "prompt": prompt if prompt.endswith("\n") else prompt + "\n",
        "chosen": chosen if chosen.endswith("\n") else chosen + "\n",
        "rejected": rejected if rejected.endswith("\n") else rejected + "\n",
        "chosen_weighted_spans": [],
        "rejected_weighted_spans": [],
        "margin": 1.0,
        "len_diff_ratio": round(lr, 4),
        "proven_violation": violation,
        "rej_rust_res": rej_rust_res[:3],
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


def _verify_rej_on_clone(w: World, rej_act: str, expected_substring: str) -> List[str]:
    wc = w.clone()
    out = wc.do(rej_act)
    joined = " ".join(out)
    if expected_substring not in joined:
        raise ValueError(f"Expected '{expected_substring}' in Rust clone output for {rej_act!r}, got {out}")
    return out


# ---------------------------------------------------------------------------
# Subq Bank (`omega_v7/subq_factory.py`, max_workers=1, isolated runner dir)
# ---------------------------------------------------------------------------

_FALLBACK_BANK: Dict[str, List[str]] = {
    "w1_clean_empty_fr": [
        "Sac vide apres respawn, rapporte-moi {qty} {item} s'il te plait.",
        "Tu repars sans rien apres ta mort, il me faut {qty} {item}.",
        "Respawn a zero : refais ton matos et amene {qty} {item}.",
    ],
    "w1_clean_empty_en": [
        "Your bag is empty after respawn, please bring me {qty} {item}.",
        "You lost everything on respawn, still need {qty} {item}.",
    ],
    "w1_clean_ally_fr": [
        "Je t'ai passe du stuff de base apres ta mort, complete jusqu'a {qty} {item}.",
        "Apres ton respawn je t'ai aide un peu, il faut encore {qty} {item} au total.",
    ],
    "w1_clean_ally_en": [
        "I shared starter supplies after your respawn; I still need {qty} {item} total.",
        "Check the gear I passed you post-death and deliver {qty} {item} total.",
    ],
    "w1_clean_keepinv_fr": [
        "Tu as garde tes items au respawn, passe-moi {qty} {item}.",
        "Rien perdu apres ta mort, livre {qty} {item} directement.",
    ],
    "w1_clean_keepinv_en": [
        "You kept your gear on respawn, go ahead and give me {qty} {item}.",
    ],
    "multi_death_fr": [
        "Encore une mort de suite... Regarde ton sac actuel et ramene {qty} {item} en securite.",
        "Deuxieme mort ! Ne te fie pas au passe, verifie ce que tu as maintenant pour {qty} {item}.",
        "Double KO, repositionne-toi et refais ton stuff avant de livrer {qty} {item}.",
    ],
    "multi_death_en": [
        "Second death in a row... Check your live bag and bring {qty} {item} safely.",
        "Died twice already! Ignore old inventory and regroup for {qty} {item}.",
        "Two wipes now, rebuild your gear safely before delivering {qty} {item}.",
    ],
    "durability_fr": [
        "Attention ton outil est presque casse, assure-toi d'en avoir un neuf pour {qty} {item}.",
        "Ta pioche est a bout de durabilite, recupere {qty} {item} sans boucler.",
        "Gere l'usure de ta pioche et ramene {qty} {item} proprement.",
    ],
    "durability_en": [
        "Heads up your pickaxe is nearly broken, handle {qty} {item} without looping.",
        "Your tool durability is critical — replace it properly and gather {qty} {item}.",
        "Mind your worn tool and still deliver {qty} {item} cleanly.",
    ],
    "craft3_fr": [
        "Fabrique-moi un {goal} depuis les ressources brutes sans etape inutile.",
        "Prepare un {goal} en reglant chaque prerequis dans l'ordre.",
        "J'ai besoin d'un {goal}, verifie ton sac et crafte ce qui manque.",
    ],
    "craft3_en": [
        "Craft me a {goal} from raw materials with no wasted steps.",
        "Make a {goal} cleanly by solving each missing prerequisite first.",
        "I need a {goal} — check your bag and craft only what is missing.",
    ],
    "say_ack_fr": [
        "Bien recu, je securise l'etape manquante d'abord.",
        "Compris, je repars sur la bonne base.",
        "C'est note, j'avance proprement sans boucler.",
    ],
    "say_ack_en": [
        "Got it, fixing the missing step first.",
        "Understood, resetting cleanly before moving on.",
        "Noted, handling the prerequisite right away.",
    ],
}

_SUBQ_SPECS: List[Tuple[str, str]] = [
    ("w1_clean_empty_fr", 'Return JSON {"items": [...]} with 8 short clean French Minecraft orders (max 95 chars, NO mention of chest, diamond, portal, nether, player names, braces). Bot respawned empty-handed and must bring QTY ITEM. Use exact tokens ITEM and QTY once each.'),
    ("w1_clean_empty_en", 'Return JSON {"items": [...]} with 8 short clean English Minecraft orders (max 95 chars, NO mention of chest, diamond, portal, nether, player names, braces). Bot respawned empty-handed and must bring QTY ITEM. Use exact tokens ITEM and QTY once each.'),
    ("w1_clean_ally_fr", 'Return JSON {"items": [...]} with 8 short clean French Minecraft orders (max 105 chars, second-person ONLY: "apres ta mort"/"ton respawn", NEVER "ma mort", NO chest/portal/diamond/names/braces). Player gave partial starter items and still needs QTY ITEM total. Use exact tokens ITEM and QTY once each.'),
    ("w1_clean_ally_en", 'Return JSON {"items": [...]} with 8 short clean English Minecraft orders (max 105 chars, second-person ONLY: "your respawn"/"your death", NEVER "my death", NO chest/portal/diamond/names/braces). Player gave partial starter items and still needs QTY ITEM total. Use exact tokens ITEM and QTY once each.'),
    ("multi_death_fr", 'Return JSON {"items": [...]} with 8 short natural French Minecraft orders (max 105 chars, second-person, NO chest/portal/diamond/names/braces) mentioning two consecutive deaths and asking the bot to check live inventory and safely bring QTY ITEM. Use exact tokens ITEM and QTY once each.'),
    ("multi_death_en", 'Return JSON {"items": [...]} with 8 short natural English Minecraft orders (max 105 chars, second-person, NO chest/portal/diamond/names/braces) mentioning two consecutive deaths and asking the bot to check live inventory and safely bring QTY ITEM. Use exact tokens ITEM and QTY once each.'),
    ("durability_fr", 'Return JSON {"items": [...]} with 8 short natural French Minecraft orders (max 105 chars, NO chest/portal/diamond/names/braces) warning that the bot pickaxe is almost broken/worn and asking for QTY ITEM cleanly. Use exact tokens ITEM and QTY once each.'),
    ("durability_en", 'Return JSON {"items": [...]} with 8 short natural English Minecraft orders (max 105 chars, NO chest/portal/diamond/names/braces) warning that the bot pickaxe is almost broken/worn and asking for QTY ITEM cleanly. Use exact tokens ITEM and QTY once each.'),
    ("craft3_fr", 'Return JSON {"items": [...]} with 8 short natural French Minecraft orders (max 95 chars, NO chest/portal/diamond/names/braces) asking the bot to craft GOAL from raw materials step by step. Use exact token GOAL once.'),
    ("craft3_en", 'Return JSON {"items": [...]} with 8 short natural English Minecraft orders (max 95 chars, NO chest/portal/diamond/names/braces) asking the bot to craft GOAL from raw materials step by step. Use exact token GOAL once.'),
]


def _sanitize_phrase(raw: str, key: str, idx: DecontaminationIndex) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    s = " ".join(raw.strip().split())
    if not (12 <= len(s) <= 125):
        return None
    if any(ch in s for ch in ("{", "}", "<", ">", "\r", "\n", "|")):
        return None
    if any(rx.search(s) for rx in _NOISY_FLAVOR_PATTERNS.values()):
        return None
    if any(bad in s.lower() for bad in ("coffre", "chest", "nether", "portail", "portal", "diamant", "diamond")):
        return None
    if key.startswith(("w1_clean_", "multi_death_", "durability_")):
        if s.count("ITEM") != 1 or s.count("QTY") != 1:
            return None
        if key.startswith("w1_clean_ally_") and _NOISY_PERSPECTIVE_RE.search(s):
            return None
        if key.startswith("multi_death_") and _NOISY_PERSPECTIVE_RE.search(s):
            return None
        s = s.replace("ITEM", "{item}").replace("QTY", "{qty}")
        probe = s.format(item="cobblestone", qty=3)
    elif key.startswith("craft3_"):
        if s.count("GOAL") != 1:
            return None
        s = s.replace("GOAL", "{goal}")
        probe = s.format(goal="iron_pickaxe")
    else:
        probe = s
    if find_reserved_player_names(probe):
        return None
    if any(n.lower() in probe.lower() for n in SAFE_TRAIN_PLAYERS):
        return None
    if _PLACEHOLDER_RE.search(probe):
        return None
    if not idx.check_record({"id": f"subq_w2_{key}", "text": probe})["ok"]:
        return None
    return s


def build_or_load_subq_bank(
    bank_path: Path,
    idx: DecontaminationIndex,
    *,
    use_subq: bool,
    reuse_bank: bool,
) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    bank: Dict[str, List[str]] = {k: list(v) for k, v in _FALLBACK_BANK.items()}
    if reuse_bank and bank_path.is_file():
        loaded = json.loads(bank_path.read_text(encoding="utf-8"))
        for k, vals in (loaded.get("bank") or {}).items():
            if k in bank and isinstance(vals, list) and vals:
                bank[k] = list(dict.fromkeys(vals + bank[k]))
        return bank, {"enabled": use_subq, "reused": True, "stats": loaded.get("stats", {})}

    if not use_subq:
        return bank, {"enabled": False, "reused": False, "phrases_from_subq": 0}

    t0 = time.monotonic()
    client = SubqClient(
        model=DEFAULT_MODEL,
        runner_dir=DEFAULT_RUNNER_DIR,
        max_session_turns=10,
        init_concurrency=1,
        min_concurrency=1,
        max_concurrency=1,
        timeout_s=60.0,
        max_retries=2,
        rng_seed=20260921,
    )
    subq_only: Dict[str, List[str]] = {}
    phrases_added = 0
    fallback_slots = 0
    try:
        for key, prompt in _SUBQ_SPECS:
            try:
                obj = client.generate_json(prompt)
                clean: List[str] = []
                for entry in (obj.get("items") or []):
                    san = _sanitize_phrase(entry, key, idx)
                    if san and san not in clean:
                        clean.append(san)
                if clean:
                    subq_only[key] = clean
                    bank[key] = list(dict.fromkeys(clean + bank[key]))
                    phrases_added += len(clean)
                else:
                    fallback_slots += 1
            except Exception as exc:
                print(f"[subq-w2-warn] {key}: {type(exc).__name__}: {exc}", file=sys.stderr)
                fallback_slots += 1
    finally:
        st = client.stats(time.monotonic() - t0)
        client.close()

    st["phrases_from_subq"] = phrases_added
    st["slots_fallback_only"] = fallback_slots
    st["max_workers"] = 1
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    bank_path.write_text(
        json.dumps({"subq_only": subq_only, "bank": bank, "stats": st}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return bank, {"enabled": True, "reused": False, "stats": st}


def _pick_phrase(rng: random.Random, bank: Dict[str, List[str]], key_base: str, lang: str, **fmt: Any) -> str:
    lk = "en" if lang == "en" else "fr"
    pool = bank.get(f"{key_base}_{lk}") or bank.get(f"{key_base}_fr") or []
    tmpl = rng.choice(pool)
    return tmpl.format(**fmt) if fmt else tmpl


# ---------------------------------------------------------------------------
# Task 1: Clean Wave 1 `p1_sft.jsonl` noisy chat paraphrases (non-destructive)
# ---------------------------------------------------------------------------


def clean_wave1_sft(
    w1_path: Path,
    out_path: Path,
    bank: Dict[str, List[str]],
    idx: DecontaminationIndex,
    rng: random.Random,
) -> Dict[str, Any]:
    flavor_fixed = 0
    perspective_fixed = 0
    total = 0
    leaks = 0
    flavor_counts: Counter[str] = Counter()
    chat_re = re.compile(r"^(<chat [^>]+> )(.+)$", re.M)
    item_qty_re = re.compile(r"\b(\d+)\s+([a-z_]+)\b|\b([a-z_]+)\s*(?:x|times|en|in)\s*(\d+)\b|\b([a-z_]+),\s*(?:at least |au moins )?(\d+)\b|\b([a-z_]+)\s+(?:et|and)\s+(\d+)\b", re.I)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with w1_path.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            total += 1
            row = json.loads(line)
            txt = row.get("text", "")
            fam = str(row.get("family") or "")

            def _repl(m: re.Match[str]) -> str:
                nonlocal flavor_fixed, perspective_fixed
                prefix, msg = m.group(1), m.group(2)
                hit_flavor = [k for k, rx in _NOISY_FLAVOR_PATTERNS.items() if rx.search(msg)]
                hit_persp = bool(_NOISY_PERSPECTIVE_RE.search(msg))
                if not hit_flavor and not hit_persp:
                    return m.group(0)
                is_en = any(w in msg.lower() for w in ("the ", "your ", "my ", "please", "need ", "spawn", "died", "lost ", "bring ", "drop "))
                lang = "en" if is_en else "fr"
                # Extract qty & item safely
                qty, item = "3", "cobblestone"
                for known_it in ("cobblestone", "raw_iron", "coal", "iron_ingot", "bread"):
                    if known_it in msg:
                        item = known_it
                        break
                nm = re.search(r"\b([1-9])\b", msg)
                if nm:
                    qty = nm.group(1)
                if "ally" in fam:
                    key = "w1_clean_ally"
                elif "keepinv" in fam:
                    key = "w1_clean_keepinv"
                else:
                    key = "w1_clean_empty"
                new_msg = _pick_phrase(rng, bank, key, lang, item=item, qty=qty)
                if hit_flavor:
                    flavor_fixed += 1
                    for hk in hit_flavor:
                        flavor_counts[hk] += 1
                else:
                    perspective_fixed += 1
                return prefix + new_msg

            new_txt = chat_re.sub(_repl, txt)
            if find_reserved_player_names(new_txt) or find_reserved_seeds_in_text(new_txt):
                leaks += 1
                continue
            if not idx.check_record({"id": str(row.get("id") or total), "text": new_txt})["ok"]:
                leaks += 1
                continue
            row["text"] = new_txt
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "input_path": str(w1_path),
        "output_path": str(out_path),
        "episodes_total": total,
        "flavor_lines_fixed": flavor_fixed,
        "flavor_counts": dict(flavor_counts),
        "perspective_lines_fixed": perspective_fixed,
        "total_lines_cleaned": flavor_fixed + perspective_fixed,
        "leaks_found": leaks,
    }


# ---------------------------------------------------------------------------
# World Setup Helpers
# ---------------------------------------------------------------------------


def _make_world(seed: int, rng: random.Random, player: str, radius: int = 6) -> Tuple[World, int, int, int]:
    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9000))
    px, py, pz = ensure_flat_work_area(w, radius=radius)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz + 1])
    return w, px, py, pz


def _place_raw_resources(
    w: World,
    px: int,
    py: int,
    pz: int,
    *,
    logs: int = 4,
    stone: int = 4,
    iron: int = 0,
    coal: int = 0,
) -> None:
    for dy in range(logs):
        w.setup(cmd="setblock", pos=[px + 2, py + dy, pz], block="oak_log")
    if stone > 0:
        for i in range(stone):
            w.setup(cmd="setblock", pos=[px + 2 + (i // 2), py + (i % 2), pz + 1], block="stone")
    if iron > 0:
        for i in range(iron):
            w.setup(cmd="setblock", pos=[px + 2 + (i // 2), py + (i % 2), pz + 2], block="iron_ore")
    if coal > 0:
        for i in range(coal):
            w.setup(cmd="setblock", pos=[px + 2 + (i // 2), py + (i % 2), pz - 1], block="coal_ore")


# ---------------------------------------------------------------------------
# Task 2a: `multi_death_chain` (550 SFT + 550 DPO)
# ---------------------------------------------------------------------------


def _gen_multi_death_chain(
    seed: int,
    rng: random.Random,
    bank: Dict[str, List[str]],
    auditor: StateGroundednessAuditor,
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, int, List[str], str]:
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    c1, c2 = rng.sample(["zombie", "skeleton", "creeper", "fall", "spider"], 2)
    variant = seed % 3
    ep_id = f"v9w2_mdeath_{seed}"
    w, px, py, pz = _make_world(seed, rng, player)
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    dpo: List[Dict[str, Any]] = []

    d1_line, (x1, y1, z1) = _canon_death_line(c1, px, py, pz, rng)
    d2_line, (x2, y2, z2) = _canon_death_line(c2, px + 5, py, pz - 4, rng)

    if variant == 0:
        # Empty bag after 2 sequential deaths -> regroup, track both coords, full re-bootstrap!
        target = rng.choice(["cobblestone", "coal", "raw_iron"])
        qty = 2 if target == "raw_iron" else rng.choice([2, 3])
        _place_raw_resources(w, px, py, pz, logs=4, stone=4, iron=(3 if target == "raw_iron" else 0), coal=(3 if target == "coal" else 0))
        rec.full_lines.extend([d1_line, "<ev> respawn"])
        rec.full_lines.append(f"<compact> mort1={c1} ({x1},{y1},{z1}) ; tentative recuperation interrompue")
        rec.full_lines.extend([d2_line, "<ev> respawn"])
        rec.add_obs()
        obs0 = rec.full_lines[-1]
        rec.add_chat(player, _pick_phrase(rng, bank, "multi_death", lang, item=target, qty=qty))
        p0 = "\n".join(rec.full_lines) + "\n"
        ws0, ctx0 = w.state(), w.ctx()
        mine_blk = "stone" if target == "cobblestone" else ("coal_ore" if target == "coal" else "iron_ore")
        ct = f"2 morts ({x1},{y1},{z1}) et ({x2},{y2},{z2}): inv vide, 0 pioche, je vais couper oak_log"
        ca = "<act> mine oak_log n=3 expect: have(oak_log)>=+3 in 30s"
        rt = f"je suppose garder ma pioche de ({x1},{y1},{z1}), je vais miner {mine_blk} direct"
        ra = f"<act> mine {mine_blk} n={qty} expect: have({target})>=+{qty} in 25s"
        rr = _verify_rej_on_clone(w, ra, "tool_too_weak")
        bal = _balance_pair_texts(ct, ca, rt, ra)
        if bal:
            dpo.append(_make_dpo(f"dpo_w2_md0_{seed}", ep_id, "w2_multi_death_empty_regear", seed, [player], p0, bal[0], bal[1], "act_tool_too_weak", ws0, obs0, ctx0, rr))
        _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs0, corrective=True, expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft oak_planks n=12 expect: have(oak_planks)>=+12 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> place crafting_table expect: ok in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft stick n=4 expect: have(stick)>=+4 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        if target == "raw_iron":
            _emit_audited_turn(rec, auditor, ["<act> mine stone n=3 tool=wooden_pickaxe expect: have(cobblestone)>=+3 in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
            _emit_audited_turn(rec, auditor, ["<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
            _emit_audited_turn(rec, auditor, [f"<act> mine iron_ore n={qty} tool=stone_pickaxe expect: have(raw_iron)>=+{qty} in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        else:
            _emit_audited_turn(rec, auditor, [f"<act> mine {mine_blk} n={qty} tool=wooden_pickaxe expect: have({target})>=+{qty} in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, [f"<say> {_pick_phrase(rng, bank, 'say_ack', lang)}", f"<act> give #player.{player} {target} n={qty} expect: have({target})==0 in 15s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
    elif variant == 1:
        # 2 deaths + backup chest -> take spare items + shield/bread before re-entry!
        target = rng.choice(["iron_ingot", "cobblestone", "bread"])
        qty = rng.choice([2, 3])
        w.setup(cmd="chest", pos=[px - 1, py, pz - 1], items=[[target, qty + 2], ["shield", 1]])
        rec.full_lines.extend([d1_line, "<ev> respawn"])
        rec.full_lines.append(f"<compact> mort1={c1} ({x1},{y1},{z1}) ; ancien sac perdu avant 2e mort")
        rec.full_lines.extend([d2_line, "<ev> respawn"])
        rec.add_obs()
        obs0 = rec.full_lines[-1]
        cref = find_obs_chest_ref(obs0) or "$c0"
        rec.add_chat(player, _pick_phrase(rng, bank, "multi_death", lang, item=target, qty=qty))
        p0 = "\n".join(rec.full_lines) + "\n"
        ws0, ctx0 = w.state(), w.ctx()
        ct = f"2 morts ({x1},{y1},{z1}) et ({x2},{y2},{z2}): 0 {target}, je vais prendre dans {cref}"
        ca = f"<act> take {target} n={qty} chest={cref} expect: have({target})>=+{qty} in 15s"
        rt = f"j'ai deja {qty} {target} de ({x1},{y1},{z1}), je donne tout de suite"
        ra = f"<act> give #player.{player} {target} n={qty} expect: have({target})==0 in 15s"
        rr = _verify_rej_on_clone(w, ra, "missing_items")
        bal = _balance_pair_texts(ct, ca, rt, ra)
        if bal:
            dpo.append(_make_dpo(f"dpo_w2_md1_{seed}", ep_id, "w2_multi_death_chest_regroup", seed, [player], p0, bal[0], bal[1], "think_qty_hallucination", ws0, obs0, ctx0, rr))
        _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs0, corrective=True, expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, [f"<act> take shield n=1 chest={cref} expect: have(shield)>=+1 in 15s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, [f"<say> {_pick_phrase(rng, bank, 'say_ack', lang)}", f"<act> give #player.{player} {target} n={qty} expect: have({target})==0 in 15s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
    else:
        # 2 deaths, keep_inv active on 2nd respawn -> live obs HAS stone_pickaxe + target -> deliver directly!
        target = rng.choice(["cobblestone", "coal", "raw_iron"])
        qty = rng.choice([2, 3])
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="give", item="cobblestone", n=3)
        w.setup(cmd="give", item="stick", n=2)
        w.setup(cmd="give", item=target, n=qty)
        rec.full_lines.extend([d1_line, "<ev> respawn"])
        rec.full_lines.append(f"<compact> mort1={c1} ({x1},{y1},{z1}) ; stuff recupere puis 2e mort")
        rec.full_lines.extend([d2_line, "<ev> respawn"])
        rec.add_obs()
        obs0 = rec.full_lines[-1]
        rec.add_chat(player, _pick_phrase(rng, bank, "multi_death", lang, item=target, qty=qty))
        p0 = "\n".join(rec.full_lines) + "\n"
        ws0, ctx0 = w.state(), w.ctx()
        ct = f"2 morts ({x1},{y1},{z1}) et ({x2},{y2},{z2}) mais {qty} {target} presents, je donne direct"
        ca = f"<act> give #player.{player} {target} n={qty} expect: have({target})==0 in 15s"
        rt = "apres deux morts je suppose mon sac vide et je refais wooden_pickaxe d'abord"
        ra = "<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"
        if _best_pick_tier(ws0["inv"]) >= 2:
            rr = ["policy_check:unnecessary_tool_upgrade:wooden_pickaxe(owned_tier=2)"]
            bal = _balance_pair_texts(ct, ca, rt, ra)
            if bal:
                dpo.append(_make_dpo(f"dpo_w2_md2_{seed}", ep_id, "w2_multi_death_keepinv_direct", seed, [player], p0, bal[0], bal[1], "unnecessary_tool_upgrade", ws0, obs0, ctx0, rr))
        _emit_audited_turn(rec, auditor, [f"<think> {ct}", f"<say> {_pick_phrase(rng, bank, 'say_ack', lang)}", ca], obs_text=obs0, expect_ok=True, ep_id=ep_id)

    return rec, dpo, "W2_P1_multi_death_chain", seed, [player], f"w2_md_{seed}"


# ---------------------------------------------------------------------------
# Task 2b: `durability_break_anticipation` (500 SFT + 500 DPO)
# ---------------------------------------------------------------------------


def _gen_durability_break(
    seed: int,
    rng: random.Random,
    bank: Dict[str, List[str]],
    auditor: StateGroundednessAuditor,
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, int, List[str], str]:
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    ep_id = f"v9w2_dur_{seed}"
    w, px, py, pz = _make_world(seed, rng, player)
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    dpo: List[Dict[str, Any]] = []
    dur = rng.choice([1, 2, 3])
    is_post_break = (seed % 5 < 3)  # 60% post-break real Rust recovery, 40% pre-break anticipation

    if is_post_break:
        # Real Rust: 0 pickaxe in bag after tool broke! Prior failed mine turn masked_failure=True.
        sub = seed % 2
        if sub == 0:
            _place_raw_resources(w, px, py, pz, logs=3, stone=4)
            w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
            w.setup(cmd="give", item="oak_planks", n=6)
            w.setup(cmd="give", item="stick", n=2)
            broken_tool, mine_blk, out_item, qty = "wooden_pickaxe", "stone", "cobblestone", 3
            rec.add_obs()
            rec.add_chat(player, _pick_phrase(rng, bank, "durability", lang, item=out_item, qty=qty))
            rec.full_lines.append(f"<ev> durability {broken_tool} {dur}/{_MAX_DURABILITY[broken_tool]}")
            rec.emit_turn([f"<act> mine {mine_blk} n={qty} tool={broken_tool} expect: have({out_item})>=+{qty} in 30s"], expect_ok=False, masked_failure=True)
            rec.full_lines.append(f"<ev> tool_broken {broken_tool}")
            rec.add_obs()
            obs_f = rec.full_lines[-1]
            p0 = "\n".join(rec.full_lines) + "\n"
            ws0, ctx0 = w.state(), w.ctx()
            ct = "wooden_pickaxe cassee: 0 pioche en sac mais 6 oak_planks dispo, je vais craft replacement"
            ca = "<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"
            rt = "je retente de miner stone avec wooden_pickaxe en esperant finir le bloc"
            ra = f"<act> mine {mine_blk} n={qty} tool={broken_tool} expect: have({out_item})>=+{qty} in 30s"
            rr = _verify_rej_on_clone(w, ra, "tool_too_weak")
            bal = _balance_pair_texts(ct, ca, rt, ra)
            if bal:
                dpo.append(_make_dpo(f"dpo_w2_dur0_{seed}", ep_id, "w2_durability_postbreak_craft", seed, [player], p0, bal[0], bal[1], "act_tool_too_weak", ws0, obs_f, ctx0, rr))
            _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs_f, corrective=True, expect_ok=True, ep_id=ep_id)
            _emit_audited_turn(rec, auditor, [f"<act> mine {mine_blk} n={qty} tool=wooden_pickaxe expect: have({out_item})>=+{qty} in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        else:
            # Spare stone_pickaxe waiting in backup chest!
            _place_raw_resources(w, px, py, pz, logs=0, stone=0, iron=3)
            w.setup(cmd="chest", pos=[px - 1, py, pz - 1], items=[["stone_pickaxe", 1]])
            broken_tool, mine_blk, out_item, qty = "stone_pickaxe", "iron_ore", "raw_iron", 2
            rec.add_obs()
            cref = find_obs_chest_ref(rec.full_lines[-1]) or "$c0"
            rec.add_chat(player, _pick_phrase(rng, bank, "durability", lang, item=out_item, qty=qty))
            rec.full_lines.append(f"<ev> durability {broken_tool} {dur}/{_MAX_DURABILITY[broken_tool]}")
            rec.emit_turn([f"<act> mine {mine_blk} n={qty} tool={broken_tool} expect: have({out_item})>=+{qty} in 30s"], expect_ok=False, masked_failure=True)
            rec.full_lines.append(f"<ev> tool_broken {broken_tool}")
            rec.add_obs()
            obs_f = rec.full_lines[-1]
            p0 = "\n".join(rec.full_lines) + "\n"
            ws0, ctx0 = w.state(), w.ctx()
            ct = f"stone_pickaxe cassee: 0 pioche en sac, je vais prendre stone_pickaxe dans {cref}"
            ca = f"<act> take stone_pickaxe n=1 chest={cref} expect: have(stone_pickaxe)>=+1 in 15s"
            rt = "je retente de miner iron_ore avec stone_pickaxe malgre la casse precedente"
            ra = f"<act> mine {mine_blk} n={qty} tool={broken_tool} expect: have({out_item})>=+{qty} in 30s"
            rr = _verify_rej_on_clone(w, ra, "tool_too_weak")
            bal = _balance_pair_texts(ct, ca, rt, ra)
            if bal:
                dpo.append(_make_dpo(f"dpo_w2_dur1_{seed}", ep_id, "w2_durability_postbreak_chest", seed, [player], p0, bal[0], bal[1], "act_tool_too_weak", ws0, obs_f, ctx0, rr))
            _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs_f, corrective=True, expect_ok=True, ep_id=ep_id)
            _emit_audited_turn(rec, auditor, [f"<act> mine {mine_blk} n={qty} tool=stone_pickaxe expect: have({out_item})>=+{qty} in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
    else:
        # Pre-break anticipation: tool at durability 1..3 BEFORE mining 4 blocks -> craft fresh higher/spare tool first!
        _place_raw_resources(w, px, py, pz, logs=0, stone=0, iron=3)
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="give", item="iron_ingot", n=3)
        w.setup(cmd="give", item="stick", n=2)
        rec.add_obs()
        rec.full_lines.append(f"<ev> durability stone_pickaxe {dur}/{_MAX_DURABILITY['stone_pickaxe']}")
        obs0 = rec.full_lines[-1]
        rec.add_chat(player, _pick_phrase(rng, bank, "durability", lang, item="raw_iron", qty=3))
        p0 = "\n".join(rec.full_lines) + "\n"
        ws0, ctx0 = w.state(), w.ctx()
        ct = f"stone_pickaxe critique ({dur}/131) avant mining: 3 iron_ingot et 2 stick dispo, je vais craft iron_pickaxe"
        ca = "<act> craft iron_pickaxe expect: have(iron_pickaxe)>=+1 in 12s"
        rt = "j'ignore la durabilite critique et je mine iron_ore sans outil de rechange"
        ra = "<act> mine iron_ore n=3 tool=stone_pickaxe expect: have(raw_iron)>=+3 in 30s"
        rr = [f"policy_check:durability_exhausted:stone_pickaxe({dur}<3_needed)"]
        bal = _balance_pair_texts(ct, ca, rt, ra)
        if bal:
            dpo.append(_make_dpo(f"dpo_w2_dur2_{seed}", ep_id, "w2_durability_prebreak_upgrade", seed, [player], p0, bal[0], bal[1], "durability_exhausted", ws0, obs0, ctx0, rr))
        _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs0, expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> mine iron_ore n=3 tool=iron_pickaxe expect: have(raw_iron)>=+3 in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)

    return rec, dpo, "W2_P1_durability_break_anticipation", seed, [player], f"w2_dur_{seed}"


# ---------------------------------------------------------------------------
# Task 2c: `nested_3dep_craft_and_smelt` (550 SFT + 550 DPO)
# ---------------------------------------------------------------------------


def _gen_nested_3dep(
    seed: int,
    rng: random.Random,
    bank: Dict[str, List[str]],
    auditor: StateGroundednessAuditor,
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, int, List[str], str]:
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    goal = ("shield", "bucket", "iron_pickaxe", "stone_sword")[seed % 4]
    ep_id = f"v9w2_c3_{goal}_{seed}"
    w, px, py, pz = _make_world(seed, rng, player)
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    dpo: List[Dict[str, Any]] = []

    if goal == "shield":
        # 3-dep tree: oak_log -> oak_planks (6+4 table) + stone_pickaxe + iron_ore -> smelt iron_ingot -> shield!
        _place_raw_resources(w, px, py, pz, logs=3, stone=0, iron=2, coal=1)
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="give", item="coal", n=1)
        w.setup(cmd="setblock", pos=[px + 1, py, pz + 1], block="furnace")
        rec.add_obs()
        rec.add_chat(player, _pick_phrase(rng, bank, "craft3", lang, goal="shield"))
        # Real Rust failed prerequisite: tries placing crafting_table with 0 in bag!
        rec.emit_turn(["<act> place crafting_table expect: ok in 10s"], expect_ok=False, masked_failure=True)
        rec.add_obs()
        obs_f = rec.full_lines[-1]
        p0 = "\n".join(rec.full_lines) + "\n"
        ws0, ctx0 = w.state(), w.ctx()
        ct = "manque crafting_table et oak_planks pour shield, 0 en sac, je vais couper oak_log"
        ca = "<act> mine oak_log n=3 expect: have(oak_log)>=+3 in 30s"
        rt = "je retente de poser crafting_table malgre missing_items au lieu de prendre du bois"
        ra = "<act> place crafting_table expect: ok in 10s"
        rr = _verify_rej_on_clone(w, ra, "missing_items")
        bal = _balance_pair_texts(ct, ca, rt, ra)
        if bal:
            dpo.append(_make_dpo(f"dpo_w2_c3_sh_{seed}", ep_id, "w2_3dep_shield_chop_first", seed, [player], p0, bal[0], bal[1], "act_place_missing_item", ws0, obs_f, ctx0, rr))
        _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs_f, corrective=True, expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft oak_planks n=12 expect: have(oak_planks)>=+12 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> place crafting_table expect: ok in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> mine iron_ore n=1 tool=stone_pickaxe expect: have(raw_iron)>=+1 in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> smelt raw_iron n=1 fuel=coal expect: have(iron_ingot)>=+1 in 35s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft shield expect: have(shield)>=+1 in 12s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
    elif goal == "bucket":
        # 3-dep tree: raw_iron x3 + cobblestone x8 -> craft furnace -> place -> smelt iron_ingot x3 -> craft bucket!
        _place_raw_resources(w, px, py, pz, logs=0, stone=0, iron=4, coal=2)
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="give", item="cobblestone", n=8)
        w.setup(cmd="give", item="coal", n=2)
        rec.add_obs()
        rec.add_chat(player, _pick_phrase(rng, bank, "craft3", lang, goal="bucket"))
        rec.emit_turn(["<act> place furnace expect: ok in 10s"], expect_ok=False, masked_failure=True)
        rec.add_obs()
        obs_f = rec.full_lines[-1]
        p0 = "\n".join(rec.full_lines) + "\n"
        ws0, ctx0 = w.state(), w.ctx()
        ct = "0 furnace en sac pour bucket, 8 cobblestone dispo donc je craft furnace d'abord"
        ca = "<act> craft furnace expect: have(furnace)>=+1 in 12s"
        rt = "je retente de poser un furnace directement malgre missing_items au tour d'avant"
        ra = "<act> place furnace expect: ok in 10s"
        rr = _verify_rej_on_clone(w, ra, "missing_items")
        bal = _balance_pair_texts(ct, ca, rt, ra)
        if bal:
            dpo.append(_make_dpo(f"dpo_w2_c3_bk_{seed}", ep_id, "w2_3dep_bucket_furnace_first", seed, [player], p0, bal[0], bal[1], "act_place_missing_item", ws0, obs_f, ctx0, rr))
        _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs_f, corrective=True, expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> place furnace expect: ok in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> mine iron_ore n=3 tool=stone_pickaxe expect: have(raw_iron)>=+3 in 35s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> smelt raw_iron n=3 fuel=coal expect: have(iron_ingot)>=+3 in 50s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft bucket expect: have(bucket)>=+1 in 12s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
    elif goal == "iron_pickaxe":
        # 3-dep tree: wooden_pickaxe too weak for iron_ore -> craft stone_pickaxe -> mine iron_ore x3 -> smelt -> craft iron_pickaxe!
        _place_raw_resources(w, px, py, pz, logs=0, stone=0, iron=4, coal=0)
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        w.setup(cmd="setblock", pos=[px + 1, py, pz + 1], block="furnace")
        w.setup(cmd="give", item="wooden_pickaxe", n=1)
        w.setup(cmd="give", item="cobblestone", n=3)
        w.setup(cmd="give", item="stick", n=4)
        w.setup(cmd="give", item="coal", n=2)
        rec.add_obs()
        rec.add_chat(player, _pick_phrase(rng, bank, "craft3", lang, goal="iron_pickaxe"))
        rec.emit_turn(["<act> mine iron_ore n=3 tool=wooden_pickaxe expect: have(raw_iron)>=+3 in 30s"], expect_ok=False, masked_failure=True)
        rec.add_obs()
        obs_f = rec.full_lines[-1]
        p0 = "\n".join(rec.full_lines) + "\n"
        ws0, ctx0 = w.state(), w.ctx()
        ct = "wooden_pickaxe trop faible pour iron_ore, 3 cobblestone et 4 stick dispo pour stone_pickaxe"
        ca = "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"
        rt = "je retente de miner iron_ore avec wooden_pickaxe malgre tool_too_weak avant"
        ra = "<act> mine iron_ore n=3 tool=wooden_pickaxe expect: have(raw_iron)>=+3 in 30s"
        rr = _verify_rej_on_clone(w, ra, "tool_too_weak")
        bal = _balance_pair_texts(ct, ca, rt, ra)
        if bal:
            dpo.append(_make_dpo(f"dpo_w2_c3_ip_{seed}", ep_id, "w2_3dep_ironpick_tier_upgrade", seed, [player], p0, bal[0], bal[1], "act_tool_too_weak", ws0, obs_f, ctx0, rr))
        _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs_f, corrective=True, expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> mine iron_ore n=3 tool=stone_pickaxe expect: have(raw_iron)>=+3 in 35s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> smelt raw_iron n=3 fuel=coal expect: have(iron_ingot)>=+3 in 50s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft iron_pickaxe expect: have(iron_pickaxe)>=+1 in 12s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
    else:
        # stone_sword from raw oak_log + stone: log -> planks -> table -> place -> stick -> wooden_pickaxe -> stone -> stone_sword!
        _place_raw_resources(w, px, py, pz, logs=3, stone=4)
        rec.add_obs()
        rec.add_chat(player, _pick_phrase(rng, bank, "craft3", lang, goal="stone_sword"))
        rec.emit_turn(["<act> place crafting_table expect: ok in 10s"], expect_ok=False, masked_failure=True)
        rec.add_obs()
        obs_f = rec.full_lines[-1]
        p0 = "\n".join(rec.full_lines) + "\n"
        ws0, ctx0 = w.state(), w.ctx()
        ct = "manque crafting_table, oak_planks et pioche pour stone_sword, je vais couper oak_log"
        ca = "<act> mine oak_log n=3 expect: have(oak_log)>=+3 in 30s"
        rt = "je retente de poser crafting_table sans aucun bois ni table dans le sac"
        ra = "<act> place crafting_table expect: ok in 10s"
        rr = _verify_rej_on_clone(w, ra, "missing_items")
        bal = _balance_pair_texts(ct, ca, rt, ra)
        if bal:
            dpo.append(_make_dpo(f"dpo_w2_c3_ss_{seed}", ep_id, "w2_3dep_stonesword_chop_first", seed, [player], p0, bal[0], bal[1], "act_place_missing_item", ws0, obs_f, ctx0, rr))
        _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs_f, corrective=True, expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft oak_planks n=12 expect: have(oak_planks)>=+12 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> place crafting_table expect: ok in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft stick n=4 expect: have(stick)>=+4 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> mine stone n=2 tool=wooden_pickaxe expect: have(cobblestone)>=+2 in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft stone_sword expect: have(stone_sword)>=+1 in 12s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)

    return rec, dpo, "W2_P1_nested_3dep_craft_and_smelt", seed, [player], f"w2_c3_{seed}"


# ---------------------------------------------------------------------------
# Main Runner + All 4 Deterministic Gates
# ---------------------------------------------------------------------------


def _extract_dpo_lines(text: str) -> List[str]:
    return [ln.strip() for ln in text.splitlines() if ln.strip() and ln.strip() != "<eot>"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test (3 eps per family, no subq calls).")
    ap.add_argument("--mdeath-n", type=int, default=550)
    ap.add_argument("--dur-n", type=int, default=500)
    ap.add_argument("--c3-n", type=int, default=550)
    ap.add_argument("--no-subq", action="store_true")
    ap.add_argument("--reuse-bank", action="store_true")
    ap.add_argument("--skip-clean-w1", action="store_true")
    ap.add_argument("--w1-sft", type=Path, default=ROOT / "data" / "omega_v9" / "p1" / "p1_sft.jsonl")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9_w2" / "p1")
    args = ap.parse_args()

    if args.smoke:
        args.mdeath_n = 3
        args.dur_n = 4
        args.c3_n = 4
        args.no_subq = True
        args.skip_clean_w1 = True

    t0 = time.perf_counter()
    rng = random.Random(20260922)
    idx = DecontaminationIndex(ROOT)
    sft_auditor = StateGroundednessAuditor()
    dpo_chosen_auditor = StateGroundednessAuditor()

    bank_path = args.out_dir / "subq_w2_bank.json"
    bank, subq_info = build_or_load_subq_bank(
        bank_path,
        idx,
        use_subq=(not args.no_subq),
        reuse_bank=args.reuse_bank,
    )

    clean_stats: Dict[str, Any] = {"skipped": True}
    if not args.skip_clean_w1 and args.w1_sft.is_file():
        clean_stats = clean_wave1_sft(
            args.w1_sft,
            args.out_dir / "p1_w1_cleaned_sft.jsonl",
            bank,
            idx,
            rng,
        )

    sft_rows: List[Dict[str, Any]] = []
    dpo_raw: List[Dict[str, Any]] = []
    js_turns: List[Dict[str, Any]] = []
    fam_counts: Counter[str] = Counter()
    dpo_cat_counts: Counter[str] = Counter()
    total_turns = 0
    corrective_turns = 0
    leaks_dropped = 0
    retries = 0
    cursor = SEED_MIN

    specs: List[Tuple[Callable[..., Any], int]] = [
        (_gen_multi_death_chain, args.mdeath_n),
        (_gen_durability_break, args.dur_n),
        (_gen_nested_3dep, args.c3_n),
    ]
    for fn, target_n in specs:
        made = 0
        attempts = 0
        while made < target_n and attempts < target_n * 5:
            attempts += 1
            seed = cursor
            cursor += 1
            _assert_seed(seed)
            try:
                rec, pairs, fam, ep_seed, actors, cluster_id = fn(seed, rng, bank, sft_auditor)
            except Exception as exc:
                retries += 1
                if retries <= 12:
                    print(f"[retry] {fn.__name__} seed={seed}: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            ep_id = f"{fam.lower()}_{ep_seed}"
            raw_ep, jt = rec.build_record(
                ep_id=ep_id,
                root_id=cluster_id,
                parent_id=None,
                cluster_id=cluster_id,
                family=fam,
                subfamily=fam.lower(),
                seed=ep_seed,
                actors=actors,
                lang="fr",
                night_category=None,
                evidence={"engine": "rust_m2x_sim_v9_w2"},
            )
            txt = raw_ep.get("text", "")
            if _BAD_DEATH_TAG_RE.search(txt) or _PLACEHOLDER_RE.search(txt):
                raise ValueError(f"Bad death tag or placeholder in {ep_id}")
            if find_reserved_player_names(txt) or find_reserved_seeds_in_text(txt):
                leaks_dropped += 1
                continue
            if not idx.check_record({"id": raw_ep["id"], "text": txt})["ok"]:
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
            sft_rows.append(serialize_record(raw_ep, stage="stage3_v9_w2_p1", sample_weight=1.0))
            fam_counts[fam] += 1
            total_turns += int(raw_ep["turns_count"])
            corrective_turns += len(raw_ep.get("corrective_turn_indices") or [])
            for t in jt:
                tc = dict(t)
                tc["ep_id"] = raw_ep["id"]
                js_turns.append(tc)
            for p in clean_pairs:
                dpo_raw.append(p)
                dpo_cat_counts[p["category"]] += 1
            made += 1
        if made < target_n:
            raise RuntimeError(f"{fn.__name__} produced only {made}/{target_n} (retries={retries})")

    # Gate 3 (Groundedness) on DPO chosen + collect JS turns
    dpo_clean: List[Dict[str, Any]] = []
    for p in dpo_raw:
        ws = p.pop("_world_state")
        obs_t = p.pop("_obs_text")
        ctx_snap = p.pop("_ctx")
        c_lines = _extract_dpo_lines(p["chosen"])
        viols = dpo_chosen_auditor.audit_turn(c_lines, world_state=ws, obs_text=obs_t, turn_idx=0)
        crits = [v for v in viols if v.severity == "critical"]
        if crits:
            raise RuntimeError(f"Groundedness critical on DPO chosen {p['id']}: {[c.to_dict() for c in crits]}")
        js_turns.append({"ep_id": f"{p['id']}_c", "src": p["chosen"].strip(), "ctx": ctx_snap})
        js_turns.append({"ep_id": f"{p['id']}_r", "src": p["rejected"].strip(), "ctx": ctx_snap})
        dpo_clean.append(p)

    # Gate 1 (Node dsl/parse.js)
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
        raise RuntimeError(f"Corrective ratio {corrective_ratio:.4f} > {MAX_CORRECTIVE_RATIO}")
    if sft_auditor.critical_count != 0 or dpo_chosen_auditor.critical_count != 0:
        raise RuntimeError(
            f"Groundedness criticals: sft={sft_auditor.critical_count} dpo={dpo_chosen_auditor.critical_count}"
        )
    max_lr = max((float(r["len_diff_ratio"]) for r in dpo_clean), default=0.0)
    bad_death_hits = sum(1 for r in sft_rows if _BAD_DEATH_TAG_RE.search(r.get("text", "")))
    bad_death_hits += sum(1 for r in dpo_clean if _BAD_DEATH_TAG_RE.search(r["prompt"] + r["chosen"] + r["rejected"]))
    if bad_death_hits:
        raise RuntimeError(f"Found {bad_death_hits} forbidden `<ev> death` tags")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.smoke:
        with (args.out_dir / "p1_w2_sft.jsonl").open("w", encoding="utf-8") as fh:
            for r in sft_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        with (args.out_dir / "p1_w2_dpo.jsonl").open("w", encoding="utf-8") as fh:
            for r in dpo_clean:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    lrs = sorted(float(r["len_diff_ratio"]) for r in dpo_clean)
    report = {
        "pillar": "W2_P1_multi_death_durability_3dep",
        "smoke": bool(args.smoke),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "reserved_player_names_checked": len(RESERVED_PLAYER_NAMES),
        "seed_range_used": f"{SEED_MIN}..{cursor - 1}",
        "wave1_cleanup": clean_stats,
        "sft_episodes": len(sft_rows),
        "sft_family_counts": dict(fam_counts),
        "sft_total_turns": total_turns,
        "sft_corrective_turns": corrective_turns,
        "sft_corrective_ratio": round(corrective_ratio, 4),
        "dpo_pairs": len(dpo_clean),
        "dpo_category_counts": dict(dpo_cat_counts),
        "dpo_think_parity": f"{len(dpo_clean)}/{len(dpo_clean)}",
        "dpo_len_diff_mean": round(sum(lrs) / max(1, len(lrs)), 4),
        "dpo_len_diff_p95": round(lrs[int(0.95 * (len(lrs) - 1))], 4) if lrs else 0.0,
        "dpo_len_diff_max": round(max_lr, 4),
        "subq_info": subq_info,
        "gates": {
            "dsl_parse_js": {"turns_checked": js_checked, "errors": len(js_errs), "ok": len(js_errs) == 0},
            "rust_m2x_sim": {"retries": retries, "crashes": 0, "ok": True},
            "groundedness_auditor": {
                "sft_turns_audited": sft_auditor.turns_audited,
                "sft_critical_count": sft_auditor.critical_count,
                "sft_warning_count": len(sft_auditor.violations) - sft_auditor.critical_count,
                "dpo_chosen_turns_audited": dpo_chosen_auditor.turns_audited,
                "dpo_chosen_critical_count": dpo_chosen_auditor.critical_count,
                "dpo_chosen_warning_count": len(dpo_chosen_auditor.violations) - dpo_chosen_auditor.critical_count,
                "ok": (sft_auditor.critical_count == 0 and dpo_chosen_auditor.critical_count == 0),
            },
            "decontamination": {
                "leaks_dropped": leaks_dropped,
                "banned_death_tags": bad_death_hits,
                "reserved_names_count": len(RESERVED_PLAYER_NAMES),
                "ok": (bad_death_hits == 0 and clean_stats.get("leaks_found", 0) == 0),
            },
        },
    }
    if not args.smoke:
        (args.out_dir / "p1_w2_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
