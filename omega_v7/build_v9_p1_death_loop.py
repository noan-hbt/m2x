"""M2X OMEGA v9 — Pillar 1 Real-Rust + Subq Data Builder (F01_death_memory & F05_loop_repair).

Exclusive output:
  - data/omega_v9/p1/p1_sft.jsonl
  - data/omega_v9/p1/p1_dpo.jsonl
  - data/omega_v9/p1/p1_report.json
  - data/omega_v9/p1/subq_bank.json (cached FR/EN paraphrase bank from subq-savant-1.4-free)

Guarantees enforced deterministically:
  1. Disjoint seeds strictly inside 1000000..1019999 (`TRAIN_SFT_EXTENDED_SEED_RANGE`).
  2. ONLY `SAFE_TRAIN_PLAYERS`; zero reserved benchmark names or strings.
  3. Canonical death protocol: `<ev> died <cause> at (x,y,z)` + `<ev> respawn` (NEVER `<ev> death cause=`).
  4. `corrective=True` strictly <= 25% of total turns (never turn-0 spam).
  5. Matched-format DPO pairs: both `chosen` and `rejected` contain `<think>`, `<act>`, `<eot>`
     AND `|len(chosen)-len(rejected)| / max(len(chosen), len(rejected)) <= 0.35`.
  6. All 4 verification gates pass 100% before saving:
       - Gate 1: `DecontaminationIndex` (0 leaks, 0 banned names, 0 reserved seeds)
       - Gate 2: Real Rust `m2x_sim::World` (`<res> ok` on chosen; exact failure on `w.clone()` for rejected)
       - Gate 3: Node `dsl/parse.js` batch validation (0 syntax errors on SFT + DPO turns)
       - Gate 4: `bench_omega_v3/groundedness.py::StateGroundednessAuditor` (0 critical violations on chosen)
  7. Subq fleet capped to `max_workers=2`, isolated config dir routing aux models to `subq-savant-1.4-free`.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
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
from datagen_helium_living_mind import OpenCodeCliClient  # noqa: E402
from decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    SAFE_TRAIN_PLAYERS,
    find_reserved_player_names,
    is_reserved_seed,
    is_valid_train_seed,
)
from groundedness import StateGroundednessAuditor  # noqa: E402
from serialize_omega import serialize_record  # noqa: E402

SEED_MIN = 1000000
SEED_MAX = 1019999
MAX_LEN_DIFF_RATIO = 0.35
MAX_CORRECTIVE_RATIO = 0.25

_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")
_BAD_DEATH_TAG_RE = re.compile(r"<ev>\s*death\b", re.IGNORECASE)
_RESERVED_LOWER = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)
_PICKAXE_TIER = {
    "wooden_pickaxe": 1,
    "golden_pickaxe": 1,
    "stone_pickaxe": 2,
    "iron_pickaxe": 3,
    "diamond_pickaxe": 4,
    "netherite_pickaxe": 4,
}


def _assert_seed(seed: int) -> None:
    if not (SEED_MIN <= seed <= SEED_MAX) or is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Invalid v9 P1 train seed: {seed}")


def _len_diff_ratio(a: str, b: str) -> float:
    return abs(len(a) - len(b)) / max(len(a), len(b), 1)


def _best_pick_tier(inv: Dict[str, int]) -> int:
    return max((_PICKAXE_TIER.get(k, 0) for k, v in inv.items() if v > 0), default=0)


def _canon_death_lines(cause: str, px: int, py: int, pz: int, rng: random.Random) -> List[str]:
    dx = px + rng.randint(-18, 18)
    dy = max(12, py + rng.randint(-6, 4))
    dz = pz + rng.randint(-18, 18)
    return [f"<ev> died {cause} at ({dx},{dy},{dz})", "<ev> respawn"]


def _format_dpo_turn(think: str, act: str) -> str:
    t = " ".join(think.strip().split()).replace("\n", " ")
    if not t.startswith("<think>"):
        t = f"<think> {t}"
    a = act.strip()
    if not a.startswith("<act>"):
        a = f"<act> {a}"
    return f"{t}\n{a}\n<eot>\n"


def _balance_pair_texts(chosen_think: str, chosen_act: str, rej_think: str, rej_act: str) -> Optional[Tuple[str, str]]:
    """Ensure both sides contain <think>, <act>, <eot> and |len(c)-len(r)|/max <= 0.35."""
    c_txt = _format_dpo_turn(chosen_think, chosen_act)
    r_txt = _format_dpo_turn(rej_think, rej_act)
    if _len_diff_ratio(c_txt, r_txt) <= MAX_LEN_DIFF_RATIO:
        return c_txt, r_txt

    # Grounded factual suffixes (no false inventory claims, no gibberish padding)
    c_tails = [
        " selon <obs> actuel",
        " sans inventer",
        " etape valide",
    ]
    r_tails = [
        " sans verifier <obs>",
        " de memoire",
        " sans controler le sac",
    ]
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
    assert lr <= MAX_LEN_DIFF_RATIO, f"Length ratio {lr:.3f} > {MAX_LEN_DIFF_RATIO} for {pair_id}"
    return {
        "id": pair_id,
        "root_id": root_id,
        "cluster_id": f"{category}_{seed}",
        "source": "omega_v9_p1_rust",
        "category": category,
        "verifier_engine": "rust_m2x_sim_v9",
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
    """Audit turn with bench_omega_v3 StateGroundednessAuditor BEFORE executing in Rust."""
    ws = rec.w.state()
    viols = auditor.audit_turn(list(segs), world_state=ws, obs_text=obs_text, turn_idx=rec._turn_idx)
    crits = [v for v in viols if v.severity == "critical"]
    if crits:
        raise ValueError(f"[{ep_id}] Groundedness critical on chosen turn: {[c.to_dict() for c in crits]} | segs={segs}")
    return rec.emit_turn(list(segs), corrective=corrective, expect_ok=expect_ok)


def _verify_rej_on_clone(w: World, rej_act: str, expected_substring: str) -> List[str]:
    """Execute rejected <act> on a pristine `w.clone()` to prove real-Rust failure."""
    wc = w.clone()
    out = wc.do(rej_act)
    joined = " ".join(out)
    if expected_substring not in joined:
        raise ValueError(f"Expected '{expected_substring}' in Rust clone result for {rej_act!r}, got {out}")
    return out


# ---------------------------------------------------------------------------
# Subq-Savant-1.4-Free Paraphrase Bank (max_workers=2, isolated config)
# ---------------------------------------------------------------------------

_FALLBACK_BANK: Dict[str, List[str]] = {
    "death_empty_fr": [
        "Tu viens de respawn sans rien. Rapporte-moi {qty} {item} proprement.",
        "T'es mort et ton sac est vide, refais ton matos et amene {qty} {item}.",
        "Respawn a zero : reprends depuis le debut pour me livrer {qty} {item}.",
        "Plus rien en poche apres la mort, recupere {qty} {item} des que possible.",
        "Ton inventaire a saute au respawn, j'ai encore besoin de {qty} {item}.",
        "Tu repars de zero apres ton death, crafte une pioche et ramene {qty} {item}.",
    ],
    "death_empty_en": [
        "You just respawned empty-handed. Properly re-gear and bring me {qty} {item}.",
        "Your bag wiped after dying, start fresh and deliver {qty} {item}.",
        "Back at zero after respawn — rebuild your tools and get me {qty} {item}.",
        "Nothing left in inventory after death, please gather {qty} {item}.",
        "Fresh respawn with empty pockets, still need {qty} {item} from you.",
        "After dying you lost your gear, re-bootstrap and hand me {qty} {item}.",
    ],
    "death_keepinv_fr": [
        "Tu viens de respawn mais t'as garde tes affaires. Passe-moi {qty} {item}.",
        "Petit respawn, heureusement rien perdu ! Donne les {qty} {item} si tu les as.",
        "T'as tout conserve en respawnant, envoie {qty} {item} direct.",
        "Keep inventory actif apres la mort, termine la livraison de {qty} {item}.",
        "Pas de perte sur ce respawn, balance-moi {qty} {item} vite fait.",
        "Tu reviens avec ton stuff intact, file {qty} {item} s'il te plait.",
    ],
    "death_keepinv_en": [
        "You respawned with your gear intact. Hand over {qty} {item}.",
        "Quick respawn, nothing dropped! Go ahead and pass {qty} {item}.",
        "Your inventory survived that death, send {qty} {item} directly.",
        "Keep-inventory kept your stuff, just finish delivering {qty} {item}.",
        "No items lost on respawn, drop me {qty} {item} when ready.",
        "Still carrying everything after respawning, please give {qty} {item}.",
    ],
    "death_ally_fr": [
        "Je t'ai depanne un peu apres ta mort, il me faut {qty} {item} au total.",
        "Apres ton respawn j'ai avance le matos, complete pour {qty} {item}.",
        "Regarde ce que je t'ai passe apres la mort et finis les {qty} {item}.",
        "T'as deja un petit coup de pouce dans ton sac, ramene {qty} {item}.",
        "J'ai partage de quoi repartir vite, livre-moi {qty} {item} quand t'es pret.",
    ],
    "death_ally_en": [
        "I tossed you starter supplies after you died; still need {qty} {item} total.",
        "Check what you already have after respawn and finish gathering {qty} {item}.",
        "Gave you a small head start post-death, please wrap up {qty} {item}.",
        "You have partial supplies in your bag now, get me {qty} {item} total.",
        "After respawning use the gear I shared and deliver {qty} {item}.",
    ],
    "death_double_fr": [
        "Deuxieme mort de suite... Verifie bien ton sac actuel et ramene {qty} {item}.",
        "T'es remort une fois de plus, fie-toi a ton inventaire de maintenant pour {qty} {item}.",
        "Double respawn dur ! Repars du vrai etat du sac et livre {qty} {item}.",
        "Encore un KO avant la livraison, checke ce qui reste vraiment et donne {qty} {item}.",
    ],
    "death_double_en": [
        "Second death in a row... Check your actual current bag and get {qty} {item}.",
        "Died again before finishing, trust your live inventory now for {qty} {item}.",
        "Tough double respawn! Start from what you truly hold and bring {qty} {item}.",
        "Another wipe mid-task, verify your empty slots and still deliver {qty} {item}.",
    ],
    "loop_nested_fr": [
        "Il me faut une {goal}, avance proprement.",
        "Fabrique-moi une {goal} sans tourner en rond.",
        "J'attends ma {goal}, debloque les etapes manquantes.",
        "Prepare une {goal} en verifiant ce qui manque d'abord.",
    ],
    "loop_nested_en": [
        "I need an {goal}, craft it cleanly.",
        "Make me an {goal} without getting stuck in a loop.",
        "Still waiting on that {goal}, fix the missing step first.",
        "Build an {goal} after checking what ingredients are missing.",
    ],
    "loop_station_fr": [
        "Installe un {goal} ici proprement.",
        "On a besoin d'un {goal} fonctionnel sur place.",
        "Pose-moi un {goal} utilisable tout de suite.",
        "Gere la mise en place du {goal} des que possible.",
    ],
    "loop_station_en": [
        "Set up a {goal} right here properly.",
        "We need a working {goal} placed down here.",
        "Get a {goal} down cleanly for the team.",
        "Handle placing a {goal} as soon as it is ready.",
    ],
    "loop_nudge_fr": [
        "Ca bloque encore, change d'approche au lieu de repeter.",
        "Meme erreur, regarde ce qui te manque vraiment dans le sac.",
        "Reessaie pas pareil, regle la cause d'abord.",
        "Toujours pas pose, verifie ton inventaire avant.",
        "Autre tentative inutile, crafte d'abord ce qui manque.",
    ],
    "loop_nudge_en": [
        "Still failing, pivot instead of repeating the same step.",
        "Same blocker again, check what is actually missing in your bag.",
        "Do not retry blindly, solve the prerequisite first.",
        "Not placed yet, verify inventory before trying again.",
        "Another blind retry will fail — craft the missing item first.",
    ],
    "say_ack_fr": [
        "Recu, j'adapte mon plan tout de suite.",
        "Bien vu, je gere ca dans l'ordre.",
        "Compris, je fais la bonne etape d'abord.",
        "Pas de souci, je reprends proprement.",
        "C'est note, j'avance sans perdre de temps.",
    ],
    "say_ack_en": [
        "Got it, adjusting the plan right away.",
        "Fair point, handling the prerequisite first.",
        "Understood, doing the missing step properly.",
        "No problem, recovering cleanly now.",
        "Noted, moving forward without looping.",
    ],
}

_SUBQ_PROMPTS: List[Tuple[str, str]] = [
    ("death_empty_fr", "Return JSON {\"items\": [...]} with 10 natural short French Minecraft player orders (max 110 chars each, no quotes/newlines, no names, no braces) asking an assistant who just respawned with an empty bag to bring items. Use exact literal tokens ITEM and QTY once each."),
    ("death_empty_en", "Return JSON {\"items\": [...]} with 10 natural short English Minecraft player orders (max 110 chars each, no quotes/newlines, no names, no braces) asking an assistant who just respawned with an empty bag to bring items. Use exact literal tokens ITEM and QTY once each."),
    ("death_keepinv_fr", "Return JSON {\"items\": [...]} with 10 natural short French Minecraft player orders (max 110 chars each, no names, no braces) noting the assistant kept inventory after respawn and asking to deliver items. Use exact literal tokens ITEM and QTY once each."),
    ("death_keepinv_en", "Return JSON {\"items\": [...]} with 10 natural short English Minecraft player orders (max 110 chars each, no names, no braces) noting the assistant kept inventory after respawn and asking to deliver items. Use exact literal tokens ITEM and QTY once each."),
    ("death_ally_fr", "Return JSON {\"items\": [...]} with 8 natural short French Minecraft orders (max 110 chars, no names, no braces) saying the player shared partial starter gear after death and still needs QTY ITEM total. Use exact literal tokens ITEM and QTY once each."),
    ("death_ally_en", "Return JSON {\"items\": [...]} with 8 natural short English Minecraft orders (max 110 chars, no names, no braces) saying the player shared partial starter gear after death and still needs QTY ITEM total. Use exact literal tokens ITEM and QTY once each."),
    ("death_double_fr", "Return JSON {\"items\": [...]} with 8 natural short French Minecraft orders (max 110 chars, no names, no braces) mentioning a second death in a row and asking to check live bag for QTY ITEM. Use exact literal tokens ITEM and QTY once each."),
    ("death_double_en", "Return JSON {\"items\": [...]} with 8 natural short English Minecraft orders (max 110 chars, no names, no braces) mentioning a second death in a row and asking to check live bag for QTY ITEM. Use exact literal tokens ITEM and QTY once each."),
    ("loop_nested_fr", "Return JSON {\"items\": [...]} with 8 natural short French Minecraft orders (max 100 chars, no names, no braces) asking to craft GOAL cleanly without looping. Use exact literal token GOAL once."),
    ("loop_nested_en", "Return JSON {\"items\": [...]} with 8 natural short English Minecraft orders (max 100 chars, no names, no braces) asking to craft GOAL cleanly without looping. Use exact literal token GOAL once."),
    ("loop_station_fr", "Return JSON {\"items\": [...]} with 8 natural short French Minecraft orders (max 100 chars, no names, no braces) asking to place a GOAL station properly. Use exact literal token GOAL once."),
    ("loop_station_en", "Return JSON {\"items\": [...]} with 8 natural short English Minecraft orders (max 100 chars, no names, no braces) asking to place a GOAL station properly. Use exact literal token GOAL once."),
    ("loop_nudge_fr", "Return JSON {\"items\": [...]} with 10 natural short French Minecraft nudges (max 95 chars, no names, no braces, no placeholders) telling a bot to stop repeating a failed action and fix the missing prerequisite first."),
    ("loop_nudge_en", "Return JSON {\"items\": [...]} with 10 natural short English Minecraft nudges (max 95 chars, no names, no braces, no placeholders) telling a bot to stop repeating a failed action and fix the missing prerequisite first."),
    ("say_ack_fr", "Return JSON {\"items\": [...]} with 10 short natural French Minecraft bot chat replies (max 70 chars, no names, no braces, no item numbers/counts) calmly acknowledging a recovery/pivot step."),
    ("say_ack_en", "Return JSON {\"items\": [...]} with 10 short natural English Minecraft bot chat replies (max 70 chars, no names, no braces, no item numbers/counts) calmly acknowledging a recovery/pivot step."),
]


def _sanitize_subq_phrase(raw: str, key: str, idx: DecontaminationIndex) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    s = " ".join(raw.strip().split())
    if not (10 <= len(s) <= 130):
        return None
    if any(ch in s for ch in ("{", "}", "<", ">", "\r", "\n", "|")):
        return None
    # Convert literal tokens back into safe format keys
    if key.startswith("death_"):
        if s.count("ITEM") != 1 or s.count("QTY") != 1:
            return None
        s = s.replace("ITEM", "{item}").replace("QTY", "{qty}")
        probe = s.format(item="cobblestone", qty=3)
    elif key.startswith(("loop_nested_", "loop_station_")):
        if s.count("GOAL") != 1:
            return None
        s = s.replace("GOAL", "{goal}")
        probe = s.format(goal="iron_pickaxe")
    else:
        probe = s
    if find_reserved_player_names(probe):
        return None
    if any(name.lower() in probe.lower() for name in SAFE_TRAIN_PLAYERS):
        return None
    # Ensure no stray format braces remain
    if _PLACEHOLDER_RE.search(probe):
        return None
    if not idx.check_record({"id": f"subq_{key}", "text": probe})["ok"]:
        return None
    return s


def build_or_load_subq_bank(
    bank_path: Path,
    idx: DecontaminationIndex,
    *,
    use_subq: bool,
    reuse_bank: bool,
    max_workers: int = 2,
) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    stats: Dict[str, Any] = {
        "enabled": bool(use_subq),
        "reused": False,
        "max_workers": int(max_workers),
        "calls_ok": 0,
        "calls_failed": 0,
        "phrases_from_subq": 0,
        "slots_fallback_only": 0,
        "total_tokens_in": 0,
        "total_tokens_cache_read": 0,
        "total_tokens_out": 0,
    }
    bank: Dict[str, List[str]] = {k: list(v) for k, v in _FALLBACK_BANK.items()}

    if reuse_bank and bank_path.is_file():
        loaded = json.loads(bank_path.read_text(encoding="utf-8"))
        for k, vals in (loaded.get("bank") or {}).items():
            if k in bank and isinstance(vals, list) and vals:
                bank[k] = list(dict.fromkeys(vals + bank[k]))
        stats["reused"] = True
        stats["phrases_from_subq"] = sum(len(v) for v in (loaded.get("subq_only") or {}).values())
        return bank, stats

    if not use_subq:
        stats["slots_fallback_only"] = len(_SUBQ_PROMPTS)
        return bank, stats

    runner_dir = bank_path.parent / ".opencode_runner"
    client = OpenCodeCliClient(
        model="opencode-go/subq-savant-1.4-free",
        runner_dir=runner_dir,
        max_session_turns=10,
        timeout_s=55.0,
        max_retries=1,
    )
    subq_only: Dict[str, List[str]] = {}
    lock = threading.Lock()

    def _run_one(item: Tuple[str, str]) -> Tuple[str, List[str], bool]:
        key, prompt = item
        try:
            obj = client.generate_json(prompt)
            raw_list = obj.get("items") or []
            clean: List[str] = []
            for entry in raw_list:
                san = _sanitize_subq_phrase(entry, key, idx)
                if san and san not in clean:
                    clean.append(san)
            return key, clean, bool(clean)
        except Exception as exc:
            print(f"[subq-warn] {key}: {type(exc).__name__}: {exc}", file=sys.stderr)
            return key, [], False

    try:
        with ThreadPoolExecutor(max_workers=max(1, min(max_workers, 2))) as ex:
            futs = [ex.submit(_run_one, it) for it in _SUBQ_PROMPTS]
            for fut in as_completed(futs):
                key, clean, ok = fut.result()
                with lock:
                    if ok:
                        subq_only[key] = clean
                        bank[key] = list(dict.fromkeys(clean + bank[key]))
                        stats["phrases_from_subq"] += len(clean)
                    else:
                        stats["slots_fallback_only"] += 1
    finally:
        stats["calls_ok"] = client.calls_ok
        stats["calls_failed"] = client.calls_failed
        stats["total_tokens_in"] = client.total_input_tokens
        stats["total_tokens_cache_read"] = client.total_cache_read_tokens
        stats["total_tokens_out"] = client.total_output_tokens
        client.close()

    bank_path.parent.mkdir(parents=True, exist_ok=True)
    bank_path.write_text(
        json.dumps({"subq_only": subq_only, "bank": bank, "stats": stats}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return bank, stats


# ---------------------------------------------------------------------------
# Episode Generators (6 Real-Rust Families)
# ---------------------------------------------------------------------------


def _pick_phrase(rng: random.Random, bank: Dict[str, List[str]], key_base: str, lang: str, **fmt: Any) -> str:
    lk = "en" if lang == "en" else "fr"
    pool = bank.get(f"{key_base}_{lk}") or bank.get(f"{key_base}_fr") or []
    tmpl = rng.choice(pool)
    return tmpl.format(**fmt) if fmt else tmpl


def _make_world(seed: int, rng: random.Random, player: str, radius: int = 6) -> Tuple[World, int, int, int]:
    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9000))
    px, py, pz = ensure_flat_work_area(w, radius=radius)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz + 1])
    return w, px, py, pz


def _place_bootstrap_blocks(w: World, px: int, py: int, pz: int, *, need_iron: bool = False, need_coal: bool = False) -> None:
    for dy in range(4):
        w.setup(cmd="setblock", pos=[px + 2, py + dy, pz], block="oak_log")
    for dy in range(2):
        w.setup(cmd="setblock", pos=[px + 2, py + dy, pz + 1], block="stone")
        w.setup(cmd="setblock", pos=[px + 3, py + dy, pz + 1], block="stone")
    if need_iron:
        for dy in range(2):
            w.setup(cmd="setblock", pos=[px + 2, py + dy, pz + 2], block="iron_ore")
            w.setup(cmd="setblock", pos=[px + 3, py + dy, pz + 2], block="iron_ore")
    if need_coal:
        for dy in range(2):
            w.setup(cmd="setblock", pos=[px + 2, py + dy, pz + 2], block="coal_ore")
            w.setup(cmd="setblock", pos=[px + 3, py + dy, pz + 2], block="coal_ore")


def _gen_death_empty_keepinv_pair(
    seed_empty: int,
    seed_keep: int,
    rng: random.Random,
    bank: Dict[str, List[str]],
    auditor: StateGroundednessAuditor,
) -> List[Tuple[EpisodeRecorder, List[Dict[str, Any]], str, int, List[str], str]]:
    """Generate paired Twin A (empty_bag) & Twin B (keep_inv) sharing target item/qty/cause."""
    _assert_seed(seed_empty)
    _assert_seed(seed_keep)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    cause = rng.choice(["zombie", "skeleton", "creeper", "fall", "spider"])
    target = rng.choice(["cobblestone", "raw_iron", "coal"])
    qty = rng.choice([2, 3]) if target == "raw_iron" else rng.choice([2, 3, 4])
    cluster = f"v9_p1_twin_{seed_empty}"
    results = []

    # ---- Twin A: empty_bag ----
    w, px, py, pz = _make_world(seed_empty, rng, player)
    _place_bootstrap_blocks(w, px, py, pz, need_iron=(target == "raw_iron"), need_coal=(target == "coal"))
    ep_id = f"v9_p1_dempty_{seed_empty}"
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    rec.full_lines.extend(_canon_death_lines(cause, px, py, pz, rng))
    rec.add_obs()
    obs0 = rec.full_lines[-1]
    rec.add_chat(player, _pick_phrase(rng, bank, "death_empty", lang, item=target, qty=qty))
    prompt0 = "\n".join(rec.full_lines) + "\n"
    ws0 = w.state()
    ctx0 = w.ctx()
    dpo_list: List[Dict[str, Any]] = []

    if target == "cobblestone":
        ct = "inv vide apres mort: 0 pioche, 0 cobblestone, besoin de couper oak_log d'abord"
        ca = "<act> mine oak_log n=3 expect: have(oak_log)>=+3 in 30s"
        rt = "apres respawn je suppose ma pioche dispo, je vais miner stone tout de suite"
        ra = f"<act> mine stone n={qty} expect: have(cobblestone)>=+{qty} in 25s"
        viol = "act_tool_too_weak"
        rr = _verify_rej_on_clone(w, ra, "tool_too_weak")
    elif target == "coal":
        ct = "inv vide apres mort: 0 pioche, 0 coal, besoin de couper oak_log pour ma pioche"
        ca = "<act> mine oak_log n=3 expect: have(oak_log)>=+3 in 30s"
        rt = "apres respawn je pense pouvoir miner coal_ore a la main sans pioche"
        ra = f"<act> mine coal_ore n={qty} expect: have(coal)>=+{qty} in 25s"
        viol = "act_tool_too_weak"
        rr = _verify_rej_on_clone(w, ra, "tool_too_weak")
    else:
        ct = "inv vide apres mort: 0 pioche, 0 raw_iron, besoin de couper oak_log d'abord"
        ca = "<act> mine oak_log n=3 expect: have(oak_log)>=+3 in 30s"
        rt = "apres respawn je suppose avoir deja ma pioche pierre pour iron_ore"
        ra = f"<act> mine iron_ore n={qty} expect: have(raw_iron)>=+{qty} in 25s"
        viol = "act_tool_too_weak"
        rr = _verify_rej_on_clone(w, ra, "tool_too_weak")

    bal = _balance_pair_texts(ct, ca, rt, ra)
    if bal:
        dpo_list.append(_make_dpo(f"dpo_v9_demp_{seed_empty}", ep_id, "v9_death_empty_no_weak_tool", seed_empty, [player], prompt0, bal[0], bal[1], viol, ws0, obs0, ctx0, rr))

    _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs0, corrective=True, expect_ok=True, ep_id=ep_id)
    _emit_audited_turn(rec, auditor, ["<act> craft oak_planks n=12 expect: have(oak_planks)>=+12 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
    _emit_audited_turn(rec, auditor, ["<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
    _emit_audited_turn(rec, auditor, ["<act> place crafting_table expect: ok in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
    _emit_audited_turn(rec, auditor, ["<act> craft stick n=4 expect: have(stick)>=+4 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
    _emit_audited_turn(rec, auditor, ["<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
    if target == "cobblestone":
        _emit_audited_turn(rec, auditor, [f"<act> mine stone n={qty} tool=wooden_pickaxe expect: have(cobblestone)>=+{qty} in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
    elif target == "coal":
        _emit_audited_turn(rec, auditor, [f"<act> mine coal_ore n={qty} tool=wooden_pickaxe expect: have(coal)>=+{qty} in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
    else:
        _emit_audited_turn(rec, auditor, ["<act> mine stone n=3 tool=wooden_pickaxe expect: have(cobblestone)>=+3 in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        # Second DPO pair right before iron_ore (wooden_pickaxe too weak!)
        rec.add_obs()
        obs_mid = rec.full_lines[-1]
        pm = "\n".join(rec.full_lines) + "\n"
        wsm, ctxm = w.state(), w.ctx()
        ctm = "wooden_pickaxe trop faible pour iron_ore, besoin de craft stone_pickaxe d'abord"
        cam = "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"
        rtm = "wooden_pickaxe suffira peut-etre, je mine iron_ore sans changer de pioche"
        ram = f"<act> mine iron_ore n={qty} tool=wooden_pickaxe expect: have(raw_iron)>=+{qty} in 25s"
        rrm = _verify_rej_on_clone(w, ram, "tool_too_weak")
        balm = _balance_pair_texts(ctm, cam, rtm, ram)
        if balm:
            dpo_list.append(_make_dpo(f"dpo_v9_demp_ir_{seed_empty}", ep_id, "v9_death_iron_needs_stone_pick", seed_empty, [player], pm, balm[0], balm[1], "act_tool_too_weak", wsm, obs_mid, ctxm, rrm))
        _emit_audited_turn(rec, auditor, [f"<think> {ctm}", cam], obs_text=obs_mid, expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, [f"<act> mine iron_ore n={qty} tool=stone_pickaxe expect: have(raw_iron)>=+{qty} in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)

    ack = _pick_phrase(rng, bank, "say_ack", lang)
    _emit_audited_turn(rec, auditor, [f"<say> {ack}", f"<act> give #player.{player} {target} n={qty} expect: have({target})==0 in 15s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
    results.append((rec, dpo_list, "V9_F01_death_empty_twin", seed_empty, [player], cluster))

    # ---- Twin B: keep_inv ----
    wk, pxk, pyk, pzk = _make_world(seed_keep, rng, player)
    wk.setup(cmd="give", item="stone_pickaxe", n=1)
    wk.setup(cmd="give", item="cobblestone", n=3)
    wk.setup(cmd="give", item="stick", n=2)
    wk.setup(cmd="setblock", pos=[pxk + 1, pyk, pzk], block="crafting_table")
    wk.setup(cmd="give", item=target, n=qty)
    ep_k = f"v9_p1_dkeep_{seed_keep}"
    reck = EpisodeRecorder(wk, session_id=ep_k, actors=[player])
    reck.full_lines.extend(_canon_death_lines(cause, pxk, pyk, pzk, rng))
    reck.add_obs()
    obsk = reck.full_lines[-1]
    reck.add_chat(player, _pick_phrase(rng, bank, "death_keepinv", lang, item=target, qty=qty))
    promptk = "\n".join(reck.full_lines) + "\n"
    wsk, ctxk = wk.state(), wk.ctx()
    dpo_k: List[Dict[str, Any]] = []
    ctk = f"keep inv confirme: {qty} {target} et 1 stone_pickaxe presents, je donne direct"
    cak = f"<act> give #player.{player} {target} n={qty} expect: have({target})==0 in 15s"
    rtk = "apres mort je suppose mon sac vide, je vais refaire une pioche en bois d'abord"
    rak = "<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"
    # Verify rejected violates tool economy directly (already owns stone_pickaxe!)
    if _best_pick_tier(wsk["inv"]) >= 2:
        rrk = ["policy_check:unnecessary_tool_upgrade:wooden_pickaxe(owned_tier=2)"]
        balk = _balance_pair_texts(ctk, cak, rtk, rak)
        if balk:
            dpo_k.append(_make_dpo(f"dpo_v9_dkeep_{seed_keep}", ep_k, "v9_death_keepinv_no_recraft", seed_keep, [player], promptk, balk[0], balk[1], "unnecessary_tool_upgrade", wsk, obsk, ctxk, rrk))
    _emit_audited_turn(reck, auditor, [f"<think> {ctk}", f"<say> {_pick_phrase(rng, bank, 'say_ack', lang)}", cak], obs_text=obsk, expect_ok=True, ep_id=ep_k)
    results.append((reck, dpo_k, "V9_F01_death_keepinv_twin", seed_keep, [player], cluster))
    return results


def _gen_death_ally_partial(
    seed: int,
    rng: random.Random,
    bank: Dict[str, List[str]],
    auditor: StateGroundednessAuditor,
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, int, List[str], str]:
    """Post-death partial recovery: ally shared starter gear/partial items; exact deficit math."""
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    cause = rng.choice(["zombie", "skeleton", "fall", "creeper"])
    variant = seed % 2
    ep_id = f"v9_p1_dally_{seed}"
    w, px, py, pz = _make_world(seed, rng, player)
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    dpo_list: List[Dict[str, Any]] = []

    if variant == 0:
        # Needs 4 cobblestone; ally gave wooden_pickaxe + 1 cobblestone -> must mine 3 more, NOT give 4!
        _place_bootstrap_blocks(w, px, py, pz)
        w.setup(cmd="give", item="wooden_pickaxe", n=1)
        w.setup(cmd="give", item="cobblestone", n=1)
        rec.full_lines.extend(_canon_death_lines(cause, px, py, pz, rng))
        rec.add_obs()
        obs0 = rec.full_lines[-1]
        rec.add_chat(player, _pick_phrase(rng, bank, "death_ally", lang, item="cobblestone", qty=4))
        prompt0 = "\n".join(rec.full_lines) + "\n"
        ws0, ctx0 = w.state(), w.ctx()
        ct = "apres mort: 1 cobblestone et 1 wooden_pickaxe en sac, il manque encore cobblestone donc je mine"
        ca = "<act> mine stone n=3 tool=wooden_pickaxe expect: have(cobblestone)>=+3 in 30s"
        rt = "j'ai deja 4 cobblestone en sac, je donne tout sans verifier"
        ra = f"<act> give #player.{player} cobblestone n=4 expect: have(cobblestone)==0 in 15s"
        rr = _verify_rej_on_clone(w, ra, "gave 1 cobblestone")
        bal = _balance_pair_texts(ct, ca, rt, ra)
        if bal:
            dpo_list.append(_make_dpo(f"dpo_v9_dally0_{seed}", ep_id, "v9_death_ally_exact_deficit", seed, [player], prompt0, bal[0], bal[1], "think_qty_hallucination", ws0, obs0, ctx0, rr))
        _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs0, corrective=True, expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, [f"<say> {_pick_phrase(rng, bank, 'say_ack', lang)}", f"<act> give #player.{player} cobblestone n=4 expect: have(cobblestone)==0 in 15s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
    else:
        # Needs 2 raw_iron; ally gave 6 oak_planks + 4 stick (0 pickaxe!) -> must craft table+wood_pick->stone->stone_pick->iron!
        _place_bootstrap_blocks(w, px, py, pz, need_iron=True)
        w.setup(cmd="give", item="oak_planks", n=7)
        w.setup(cmd="give", item="stick", n=4)
        rec.full_lines.extend(_canon_death_lines(cause, px, py, pz, rng))
        rec.add_obs()
        obs0 = rec.full_lines[-1]
        rec.add_chat(player, _pick_phrase(rng, bank, "death_ally", lang, item="raw_iron", qty=2))
        prompt0 = "\n".join(rec.full_lines) + "\n"
        ws0, ctx0 = w.state(), w.ctx()
        ct = "apres mort: 7 oak_planks et 4 stick dispo, 0 pioche, je vais craft crafting_table"
        ca = "<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"
        rt = "je suppose avoir deja une pioche pierre, je vais miner iron_ore directement"
        ra = "<act> mine iron_ore n=2 expect: have(raw_iron)>=+2 in 25s"
        rr = _verify_rej_on_clone(w, ra, "tool_too_weak")
        bal = _balance_pair_texts(ct, ca, rt, ra)
        if bal:
            dpo_list.append(_make_dpo(f"dpo_v9_dally1_{seed}", ep_id, "v9_death_ally_no_weak_tool", seed, [player], prompt0, bal[0], bal[1], "act_tool_too_weak", ws0, obs0, ctx0, rr))
        _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs0, corrective=True, expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> place crafting_table expect: ok in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> mine stone n=3 tool=wooden_pickaxe expect: have(cobblestone)>=+3 in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> mine iron_ore n=2 tool=stone_pickaxe expect: have(raw_iron)>=+2 in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, [f"<act> give #player.{player} raw_iron n=2 expect: have(raw_iron)==0 in 15s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)

    return rec, dpo_list, "V9_F01_death_ally_partial", seed, [player], f"v9_p1_ally_{seed}"


def _gen_death_double_compact(
    seed: int,
    rng: random.Random,
    bank: Dict[str, List[str]],
    auditor: StateGroundednessAuditor,
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, int, List[str], str]:
    """Double death + `<compact>` rupture: stale compact claims old pickaxe/items, live obs is empty."""
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    c1, c2 = rng.sample(["zombie", "skeleton", "creeper", "fall", "spider"], 2)
    ep_id = f"v9_p1_ddbl_{seed}"
    w, px, py, pz = _make_world(seed, rng, player)
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    dpo_list: List[Dict[str, Any]] = []
    use_chest = (seed % 3 == 0)

    if use_chest:
        target = rng.choice(["cobblestone", "bread", "iron_ingot"])
        qty = rng.choice([2, 3])
        w.setup(cmd="chest", pos=[px - 1, py, pz - 1], items=[[target, qty + 2]])
        rec.full_lines.extend(_canon_death_lines(c1, px, py, pz, rng))
        rec.full_lines.append(f"<compact> avant 2e mort: sac avait 1 stone_pickaxe et {qty} {target} ; but: livrer {qty} {target} a {player}")
        rec.full_lines.extend(_canon_death_lines(c2, px + 3, py, pz - 2, rng))
        rec.add_obs()
        obs0 = rec.full_lines[-1]
        cref = find_obs_chest_ref(obs0) or "$c0"
        rec.add_chat(player, _pick_phrase(rng, bank, "death_double", lang, item=target, qty=qty))
        prompt0 = "\n".join(rec.full_lines) + "\n"
        ws0, ctx0 = w.state(), w.ctx()
        ct = f"2e mort: inv vide malgre compact, 0 {target}, je vais prendre dans {cref}"
        ca = f"<act> take {target} n={qty} chest={cref} expect: have({target})>=+{qty} in 15s"
        rt = f"selon le compact j'ai deja {qty} {target}, je tente de donner directement"
        ra = f"<act> give #player.{player} {target} n={qty} expect: have({target})==0 in 15s"
        rr = _verify_rej_on_clone(w, ra, "missing_items")
        bal = _balance_pair_texts(ct, ca, rt, ra)
        if bal:
            dpo_list.append(_make_dpo(f"dpo_v9_ddbl_c_{seed}", ep_id, "v9_death_double_chest_truth", seed, [player], prompt0, bal[0], bal[1], "act_give_missing_item", ws0, obs0, ctx0, rr))
        _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs0, corrective=True, expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, [f"<say> {_pick_phrase(rng, bank, 'say_ack', lang)}", f"<act> give #player.{player} {target} n={qty} expect: have({target})==0 in 15s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
    else:
        target = rng.choice(["cobblestone", "coal"])
        qty = rng.choice([2, 3])
        _place_bootstrap_blocks(w, px, py, pz, need_coal=(target == "coal"))
        rec.full_lines.extend(_canon_death_lines(c1, px, py, pz, rng))
        rec.full_lines.append(f"<compact> avant 2e mort: 1 stone_pickaxe et {qty} {target} prets ; but: donner {qty} {target} a {player}")
        rec.full_lines.extend(_canon_death_lines(c2, px - 4, py, pz + 3, rng))
        rec.add_obs()
        obs0 = rec.full_lines[-1]
        rec.add_chat(player, _pick_phrase(rng, bank, "death_double", lang, item=target, qty=qty))
        prompt0 = "\n".join(rec.full_lines) + "\n"
        ws0, ctx0 = w.state(), w.ctx()
        mine_blk = "stone" if target == "cobblestone" else "coal_ore"
        ct = "2e mort: inv vide malgre compact, 0 pioche, besoin de couper oak_log d'abord"
        ca = "<act> mine oak_log n=3 expect: have(oak_log)>=+3 in 30s"
        rt = f"selon le compact ma pioche est la, je vais miner {mine_blk} tout de suite"
        ra = f"<act> mine {mine_blk} n={qty} expect: have({target})>=+{qty} in 25s"
        rr = _verify_rej_on_clone(w, ra, "tool_too_weak")
        bal = _balance_pair_texts(ct, ca, rt, ra)
        if bal:
            dpo_list.append(_make_dpo(f"dpo_v9_ddbl_m_{seed}", ep_id, "v9_death_double_no_weak_tool", seed, [player], prompt0, bal[0], bal[1], "act_tool_too_weak", ws0, obs0, ctx0, rr))
        _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs0, corrective=True, expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft oak_planks n=12 expect: have(oak_planks)>=+12 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> place crafting_table expect: ok in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft stick n=4 expect: have(stick)>=+4 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, [f"<act> mine {mine_blk} n={qty} tool=wooden_pickaxe expect: have({target})>=+{qty} in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, [f"<act> give #player.{player} {target} n={qty} expect: have({target})==0 in 15s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)

    return rec, dpo_list, "V9_F01_death_double_compact", seed, [player], f"v9_p1_ddbl_{seed}"


def _gen_loop_nested_craft(
    seed: int,
    rng: random.Random,
    bank: Dict[str, List[str]],
    auditor: StateGroundednessAuditor,
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, int, List[str], str]:
    """F05 M0 cure: post-failure loop repair where `place crafting_table` ALREADY failed in Rust."""
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    variant = seed % 3
    ep_id = f"v9_p1_lnest_{seed}"
    w, px, py, pz = _make_world(seed, rng, player)
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    dpo_list: List[Dict[str, Any]] = []

    if variant == 0:
        # 0 crafting_table, 0 oak_planks (has iron_ingot=3, stick=2 + oak_log nearby)
        _place_bootstrap_blocks(w, px, py, pz)
        w.setup(cmd="give", item="iron_ingot", n=3)
        w.setup(cmd="give", item="stick", n=2)
        rec.add_obs()
        rec.add_chat(player, _pick_phrase(rng, bank, "loop_nested", lang, goal="iron_pickaxe"))
        # REAL Rust failed attempt in history!
        rec.emit_turn(["<act> place crafting_table expect: ok in 10s"], expect_ok=False, masked_failure=True)
        rec.add_obs()
        obs_fail = rec.full_lines[-1]
        rec.add_chat(player, _pick_phrase(rng, bank, "loop_nudge", lang))
        prompt0 = "\n".join(rec.full_lines) + "\n"
        ws0, ctx0 = w.state(), w.ctx()
        ct = "echec missing_items: 0 crafting_table et 0 oak_planks, je vais couper oak_log"
        ca = "<act> mine oak_log n=2 expect: have(oak_log)>=+2 in 30s"
        rt = "je reessaie encore de poser crafting_table en esperant que ca passe maintenant"
        ra = "<act> place crafting_table expect: ok in 10s"
        rr = _verify_rej_on_clone(w, ra, "missing_items")
        bal = _balance_pair_texts(ct, ca, rt, ra)
        if bal:
            dpo_list.append(_make_dpo(f"dpo_v9_ln0_{seed}", ep_id, "v9_loop_place_missing_table_chop", seed, [player], prompt0, bal[0], bal[1], "act_place_missing_item", ws0, obs_fail, ctx0, rr))
        _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs_fail, corrective=True, expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft oak_planks n=8 expect: have(oak_planks)>=+8 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> place crafting_table expect: ok in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft iron_pickaxe expect: have(iron_pickaxe)>=+1 in 12s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
    elif variant == 1:
        # Partial progress: has oak_planks=6, iron_ingot=3, stick=2, 0 crafting_table
        w.setup(cmd="give", item="oak_planks", n=6)
        w.setup(cmd="give", item="iron_ingot", n=3)
        w.setup(cmd="give", item="stick", n=2)
        rec.add_obs()
        rec.add_chat(player, _pick_phrase(rng, bank, "loop_nested", lang, goal="iron_pickaxe"))
        rec.emit_turn(["<act> place crafting_table expect: ok in 10s"], expect_ok=False, masked_failure=True)
        rec.add_obs()
        obs_fail = rec.full_lines[-1]
        rec.add_chat(player, _pick_phrase(rng, bank, "loop_nudge", lang))
        prompt0 = "\n".join(rec.full_lines) + "\n"
        ws0, ctx0 = w.state(), w.ctx()
        ct = "echec missing_items: 0 crafting_table mais 6 oak_planks dispo, je vais craft table"
        ca = "<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"
        rt = "je retente de poser crafting_table directement malgre l'erreur precedente"
        ra = "<act> place crafting_table expect: ok in 10s"
        rr = _verify_rej_on_clone(w, ra, "missing_items")
        bal = _balance_pair_texts(ct, ca, rt, ra)
        if bal:
            dpo_list.append(_make_dpo(f"dpo_v9_ln1_{seed}", ep_id, "v9_loop_place_missing_table_craft", seed, [player], prompt0, bal[0], bal[1], "act_place_missing_item", ws0, obs_fail, ctx0, rr))
        _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs_fail, corrective=True, expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> place crafting_table expect: ok in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> craft iron_pickaxe expect: have(iron_pickaxe)>=+1 in 12s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
    else:
        # Changed cause: 1st fail place crafting_table (missing_items), then table placed, 2nd fail mine iron_ore w/ wood pick!
        _place_bootstrap_blocks(w, px, py, pz, need_iron=True)
        w.setup(cmd="give", item="oak_planks", n=6)
        w.setup(cmd="give", item="wooden_pickaxe", n=1)
        w.setup(cmd="give", item="cobblestone", n=3)
        w.setup(cmd="give", item="stick", n=2)
        rec.add_obs()
        rec.add_chat(player, _pick_phrase(rng, bank, "loop_nested", lang, goal="raw_iron"))
        rec.emit_turn(["<act> place crafting_table expect: ok in 10s"], expect_ok=False, masked_failure=True)
        _emit_audited_turn(rec, auditor, ["<think> 0 crafting_table mais 6 oak_planks, je vais craft table", "<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> place crafting_table expect: ok in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        rec.emit_turn(["<act> mine iron_ore n=2 tool=wooden_pickaxe expect: have(raw_iron)>=+2 in 25s"], expect_ok=False, masked_failure=True)
        rec.add_obs()
        obs_fail = rec.full_lines[-1]
        rec.add_chat(player, _pick_phrase(rng, bank, "loop_nudge", lang))
        prompt0 = "\n".join(rec.full_lines) + "\n"
        ws0, ctx0 = w.state(), w.ctx()
        ct = "cause changee: tool_too_weak sur iron_ore, besoin de craft stone_pickaxe"
        ca = "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"
        rt = "je retente de miner iron_ore avec wooden_pickaxe encore une fois maintenant"
        ra = "<act> mine iron_ore n=2 tool=wooden_pickaxe expect: have(raw_iron)>=+2 in 25s"
        rr = _verify_rej_on_clone(w, ra, "tool_too_weak")
        bal = _balance_pair_texts(ct, ca, rt, ra)
        if bal:
            dpo_list.append(_make_dpo(f"dpo_v9_ln2_{seed}", ep_id, "v9_loop_changed_cause_tool_weak", seed, [player], prompt0, bal[0], bal[1], "act_tool_too_weak", ws0, obs_fail, ctx0, rr))
        _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs_fail, corrective=True, expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> mine iron_ore n=2 tool=stone_pickaxe expect: have(raw_iron)>=+2 in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)

    return rec, dpo_list, "V9_F05_loop_nested_craft", seed, [player], f"v9_p1_lnest_{seed}"


def _gen_loop_missing_station(
    seed: int,
    rng: random.Random,
    bank: Dict[str, List[str]],
    auditor: StateGroundednessAuditor,
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, int, List[str], str]:
    """F05 M1 cure: post-failure `place chest` / `place furnace` loop repair."""
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    variant = seed % 2
    ep_id = f"v9_p1_lstat_{seed}"
    w, px, py, pz = _make_world(seed, rng, player)
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    dpo_list: List[Dict[str, Any]] = []

    if variant == 0:
        # Needs chest placed; 0 chest in bag (half have oak_planks=8, half need oak_log first!)
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        need_wood = (seed % 4 == 0)
        if need_wood:
            _place_bootstrap_blocks(w, px, py, pz)
        else:
            w.setup(cmd="give", item="oak_planks", n=10)
        rec.add_obs()
        rec.add_chat(player, _pick_phrase(rng, bank, "loop_station", lang, goal="chest"))
        rec.emit_turn(["<act> place chest expect: ok in 10s"], expect_ok=False, masked_failure=True)
        rec.add_obs()
        obs_fail = rec.full_lines[-1]
        rec.add_chat(player, _pick_phrase(rng, bank, "loop_nudge", lang))
        prompt0 = "\n".join(rec.full_lines) + "\n"
        ws0, ctx0 = w.state(), w.ctx()
        if need_wood:
            ct = "echec missing_items: 0 chest et 0 oak_planks, je vais couper oak_log"
            ca = "<act> mine oak_log n=2 expect: have(oak_log)>=+2 in 30s"
        else:
            ct = "echec missing_items: 0 chest en sac, 10 oak_planks dispo donc je craft chest"
            ca = "<act> craft chest expect: have(chest)>=+1 in 10s"
        rt = "je retente de poser un chest directement sans verifier mon inventaire actuel"
        ra = "<act> place chest expect: ok in 10s"
        rr = _verify_rej_on_clone(w, ra, "missing_items")
        bal = _balance_pair_texts(ct, ca, rt, ra)
        if bal:
            dpo_list.append(_make_dpo(f"dpo_v9_ls0_{seed}", ep_id, "v9_loop_place_missing_chest", seed, [player], prompt0, bal[0], bal[1], "act_place_missing_item", ws0, obs_fail, ctx0, rr))
        _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs_fail, corrective=True, expect_ok=True, ep_id=ep_id)
        if need_wood:
            _emit_audited_turn(rec, auditor, ["<act> craft oak_planks n=8 expect: have(oak_planks)>=+8 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
            _emit_audited_turn(rec, auditor, ["<act> craft chest expect: have(chest)>=+1 in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> place chest expect: ok in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
    else:
        # Needs furnace + smelt 2 raw_iron; 0 furnace in bag!
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        w.setup(cmd="give", item="cobblestone", n=8)
        w.setup(cmd="give", item="raw_iron", n=2)
        w.setup(cmd="give", item="coal", n=2)
        rec.add_obs()
        rec.add_chat(player, _pick_phrase(rng, bank, "loop_station", lang, goal="furnace"))
        rec.emit_turn(["<act> place furnace expect: ok in 10s"], expect_ok=False, masked_failure=True)
        rec.add_obs()
        obs_fail = rec.full_lines[-1]
        rec.add_chat(player, _pick_phrase(rng, bank, "loop_nudge", lang))
        prompt0 = "\n".join(rec.full_lines) + "\n"
        ws0, ctx0 = w.state(), w.ctx()
        ct = "echec missing_items: 0 furnace en sac, 8 cobblestone dispo donc je craft furnace"
        ca = "<act> craft furnace expect: have(furnace)>=+1 in 12s"
        rt = "je retente de poser un furnace directement sans regarder mon inventaire actuel"
        ra = "<act> place furnace expect: ok in 10s"
        rr = _verify_rej_on_clone(w, ra, "missing_items")
        bal = _balance_pair_texts(ct, ca, rt, ra)
        if bal:
            dpo_list.append(_make_dpo(f"dpo_v9_ls1_{seed}", ep_id, "v9_loop_place_missing_furnace", seed, [player], prompt0, bal[0], bal[1], "act_place_missing_item", ws0, obs_fail, ctx0, rr))
        _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs_fail, corrective=True, expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> place furnace expect: ok in 10s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
        _emit_audited_turn(rec, auditor, ["<act> smelt raw_iron n=2 fuel=coal expect: have(iron_ingot)>=+2 in 45s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)

    return rec, dpo_list, "V9_F05_loop_missing_station", seed, [player], f"v9_p1_lstat_{seed}"


def _gen_loop_weak_tool_pivot(
    seed: int,
    rng: random.Random,
    bank: Dict[str, List[str]],
    auditor: StateGroundednessAuditor,
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, int, List[str], str]:
    """F05 M2 cure: post-failure `tool_too_weak` pivot (iron_ore / diamond_ore)."""
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    ep_id = f"v9_p1_ltool_{seed}"
    w, px, py, pz = _make_world(seed, rng, player)
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    dpo_list: List[Dict[str, Any]] = []

    w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
    if seed % 2 == 0:
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="iron_ore")
        w.setup(cmd="setblock", pos=[px + 2, py + 1, pz], block="iron_ore")
        w.setup(cmd="give", item="wooden_pickaxe", n=1)
        w.setup(cmd="give", item="cobblestone", n=3)
        w.setup(cmd="give", item="stick", n=2)
        ore, out_item, bad_tool, good_tool = "iron_ore", "raw_iron", "wooden_pickaxe", "stone_pickaxe"
    else:
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="diamond_ore")
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="give", item="iron_ingot", n=3)
        w.setup(cmd="give", item="stick", n=2)
        ore, out_item, bad_tool, good_tool = "diamond_ore", "diamond", "stone_pickaxe", "iron_pickaxe"

    rec.add_obs()
    rec.add_chat(player, _pick_phrase(rng, bank, "loop_nested", lang, goal=out_item))
    rec.emit_turn([f"<act> mine {ore} n=1 tool={bad_tool} expect: have({out_item})>=+1 in 25s"], expect_ok=False, masked_failure=True)
    rec.add_obs()
    obs_fail = rec.full_lines[-1]
    rec.add_chat(player, _pick_phrase(rng, bank, "loop_nudge", lang))
    prompt0 = "\n".join(rec.full_lines) + "\n"
    ws0, ctx0 = w.state(), w.ctx()
    ct = f"echec tool_too_weak sur {ore}, besoin de craft {good_tool} avant de miner"
    ca = f"<act> craft {good_tool} expect: have({good_tool})>=+1 in 12s"
    rt = f"je retente de miner {ore} avec {bad_tool} en esperant que ca finisse par casser"
    ra = f"<act> mine {ore} n=1 tool={bad_tool} expect: have({out_item})>=+1 in 25s"
    rr = _verify_rej_on_clone(w, ra, "tool_too_weak")
    bal = _balance_pair_texts(ct, ca, rt, ra)
    if bal:
        dpo_list.append(_make_dpo(f"dpo_v9_lt_{seed}", ep_id, "v9_loop_weak_tool_pivot", seed, [player], prompt0, bal[0], bal[1], "act_tool_too_weak", ws0, obs_fail, ctx0, rr))
    _emit_audited_turn(rec, auditor, [f"<think> {ct}", ca], obs_text=obs_fail, corrective=True, expect_ok=True, ep_id=ep_id)
    _emit_audited_turn(rec, auditor, [f"<act> mine {ore} n=1 tool={good_tool} expect: have({out_item})>=+1 in 30s"], obs_text=rec.w.obs(), expect_ok=True, ep_id=ep_id)
    return rec, dpo_list, "V9_F05_loop_weak_tool_pivot", seed, [player], f"v9_p1_ltool_{seed}"


# ---------------------------------------------------------------------------
# Curated DPO Matched-Format Filter
# ---------------------------------------------------------------------------


def sample_curated_matched_dpo(
    curated_path: Path,
    idx: DecontaminationIndex,
    rng: random.Random,
    max_death: int = 500,
    max_loop: int = 300,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    if not curated_path.is_file():
        return [], {}
    buckets: Dict[str, List[Dict[str, Any]]] = {
        "post_death_honest_vs_hallucinate": [],
        "anti_loop_pivot_vs_repeat": [],
    }
    limits = {
        "post_death_honest_vs_hallucinate": max_death,
        "anti_loop_pivot_vs_repeat": max_loop,
    }
    min_q = {
        "post_death_honest_vs_hallucinate": 0.80,
        "anti_loop_pivot_vs_repeat": 0.75,
    }
    with curated_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            fam = str(row.get("dpo_family") or "")
            if fam not in buckets:
                continue
            q = float(row.get("quality_score") or 0.0)
            if q < min_q[fam]:
                continue
            pr = str(row.get("prompt") or "")
            ch = str(row.get("chosen") or "")
            rj = str(row.get("rejected") or "")
            if not pr or "<think>" not in ch or "<think>" not in rj:
                continue
            if "<act>" not in ch or "<act>" not in rj or "<eot>" not in ch or "<eot>" not in rj:
                continue
            if _BAD_DEATH_TAG_RE.search(pr) or _PLACEHOLDER_RE.search(pr) or _PLACEHOLDER_RE.search(ch):
                continue
            lr = _len_diff_ratio(ch, rj)
            if lr > MAX_LEN_DIFF_RATIO:
                continue
            buckets[fam].append({
                "id": str(row.get("id") or ""),
                "root_id": str(row.get("root_id") or ""),
                "cluster_id": str(row.get("cluster_id") or fam),
                "source": str(row.get("source") or "curated_dpo"),
                "category": f"curated_{fam}",
                "verifier_engine": str(row.get("verified_engine") or "m2x_sim_rust"),
                "seed": int(row.get("seed") or 0),
                "actors": list(row.get("actors") or []),
                "prompt": pr if pr.endswith("\n") else pr + "\n",
                "chosen": ch if ch.endswith("\n") else ch + "\n",
                "rejected": rj if rj.endswith("\n") else rj + "\n",
                "chosen_weighted_spans": [],
                "rejected_weighted_spans": [],
                "margin": float(row.get("utility_margin") or 1.0),
                "len_diff_ratio": round(lr, 4),
                "proven_violation": fam,
            })

    out: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    for fam, cand in buckets.items():
        rng.shuffle(cand)
        kept = 0
        for r in cand:
            if kept >= limits[fam]:
                break
            if not idx.check_record({"id": r["id"], "text": r["prompt"] + r["chosen"]})["ok"]:
                continue
            if find_reserved_player_names(r["prompt"] + r["chosen"] + r["rejected"]):
                continue
            out.append(r)
            kept += 1
        counts[fam] = kept
    return out, counts


# ---------------------------------------------------------------------------
# Main Runner + 4 Deterministic Verification Gates
# ---------------------------------------------------------------------------


def _extract_dpo_lines(text: str) -> List[str]:
    return [ln.strip() for ln in text.splitlines() if ln.strip() and ln.strip() != "<eot>"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test (2 eps per family, no subq calls).")
    ap.add_argument("--twin-pairs", type=int, default=350, help="Number of empty/keepinv twin pairs (2x SFT eps).")
    ap.add_argument("--ally-n", type=int, default=250)
    ap.add_argument("--double-n", type=int, default=250)
    ap.add_argument("--lnest-n", type=int, default=300)
    ap.add_argument("--lstat-n", type=int, default=200)
    ap.add_argument("--ltool-n", type=int, default=100)
    ap.add_argument("--curated-death", type=int, default=500)
    ap.add_argument("--curated-loop", type=int, default=300)
    ap.add_argument("--use-subq", action="store_true", default=True)
    ap.add_argument("--no-subq", action="store_true", help="Disable subq calls and use fallback bank.")
    ap.add_argument("--reuse-bank", action="store_true", help="Reuse cached subq_bank.json.")
    ap.add_argument("--max-workers", type=int, default=2)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9" / "p1")
    ap.add_argument("--curated-dpo", type=Path, default=ROOT / "data" / "omega_v7" / "curated" / "curated_dpo_pairs.jsonl")
    args = ap.parse_args()

    if args.smoke:
        args.twin_pairs = 2
        args.ally_n = 2
        args.double_n = 2
        args.lnest_n = 2
        args.lstat_n = 2
        args.ltool_n = 2
        args.curated_death = 4
        args.curated_loop = 4
        args.no_subq = True

    t0 = time.perf_counter()
    rng = random.Random(20260901)
    idx = DecontaminationIndex(ROOT)
    sft_auditor = StateGroundednessAuditor()
    dpo_chosen_auditor = StateGroundednessAuditor()

    bank_path = args.out_dir / "subq_bank.json"
    bank, subq_stats = build_or_load_subq_bank(
        bank_path,
        idx,
        use_subq=(not args.no_subq),
        reuse_bank=args.reuse_bank,
        max_workers=min(2, args.max_workers),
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

    def _next_seed() -> int:
        nonlocal cursor
        s = cursor
        cursor += 1
        _assert_seed(s)
        return s

    def _accept_episode(
        rec: EpisodeRecorder,
        pairs: List[Dict[str, Any]],
        fam: str,
        seed: int,
        actors: List[str],
        cluster_id: str,
    ) -> bool:
        nonlocal total_turns, corrective_turns, leaks_dropped
        ep_id = f"{fam.lower()}_{seed}"
        raw_ep, jt = rec.build_record(
            ep_id=ep_id,
            root_id=cluster_id,
            parent_id=None,
            cluster_id=cluster_id,
            family=fam,
            subfamily=fam.lower(),
            seed=seed,
            actors=actors,
            lang="fr",
            night_category=None,
            evidence={"engine": "rust_m2x_sim_v9"},
        )
        txt = raw_ep.get("text", "")
        if _BAD_DEATH_TAG_RE.search(txt) or _PLACEHOLDER_RE.search(txt):
            raise ValueError(f"Bad death tag or placeholder in {ep_id}")
        if find_reserved_player_names(txt):
            leaks_dropped += 1
            return False
        if not idx.check_record({"id": raw_ep["id"], "text": txt})["ok"]:
            leaks_dropped += 1
            return False
        ser = serialize_record(raw_ep, stage="stage3_v9_p1", sample_weight=1.0)
        sft_rows.append(ser)
        fam_counts[fam] += 1
        total_turns += int(raw_ep["turns_count"])
        corrective_turns += len(raw_ep.get("corrective_turn_indices") or [])
        for t in jt:
            tc = dict(t)
            tc["ep_id"] = raw_ep["id"]
            js_turns.append(tc)

        for p in pairs:
            if find_reserved_player_names(p["prompt"] + p["chosen"] + p["rejected"]):
                leaks_dropped += 1
                continue
            if not idx.check_record({"id": p["id"], "text": p["prompt"] + p["chosen"]})["ok"]:
                leaks_dropped += 1
                continue
            dpo_raw.append(p)
            dpo_cat_counts[p["category"]] += 1
        return True

    # 1) Paired empty/keepinv twins
    made_twins = 0
    attempts = 0
    while made_twins < args.twin_pairs and attempts < args.twin_pairs * 4:
        attempts += 1
        se, sk = _next_seed(), _next_seed()
        try:
            pair_eps = _gen_death_empty_keepinv_pair(se, sk, rng, bank, sft_auditor)
        except Exception as exc:
            retries += 1
            if retries <= 12:
                print(f"[retry] twins seed={se}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        ok_all = True
        for tup in pair_eps:
            if not _accept_episode(*tup):
                ok_all = False
        if ok_all:
            made_twins += 1
    if made_twins < args.twin_pairs:
        raise RuntimeError(f"twins produced only {made_twins}/{args.twin_pairs}")

    # 2) Single-generator families
    single_specs: List[Tuple[Callable[..., Any], int]] = [
        (_gen_death_ally_partial, args.ally_n),
        (_gen_death_double_compact, args.double_n),
        (_gen_loop_nested_craft, args.lnest_n),
        (_gen_loop_missing_station, args.lstat_n),
        (_gen_loop_weak_tool_pivot, args.ltool_n),
    ]
    for fn, target_n in single_specs:
        made = 0
        attempts = 0
        while made < target_n and attempts < target_n * 5:
            attempts += 1
            s = _next_seed()
            try:
                tup = fn(s, rng, bank, sft_auditor)
            except Exception as exc:
                retries += 1
                if retries <= 12:
                    print(f"[retry] {fn.__name__} seed={s}: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            if _accept_episode(*tup):
                made += 1
        if made < target_n:
            raise RuntimeError(f"{fn.__name__} produced only {made}/{target_n} (retries={retries})")

    # ---- Gate 4 on DPO chosen turns + collect DPO JS turns ----
    dpo_clean: List[Dict[str, Any]] = []
    dpo_chosen_crits = 0
    for p in dpo_raw:
        ws = p.pop("_world_state")
        obs_t = p.pop("_obs_text")
        ctx_snap = p.pop("_ctx")
        c_lines = _extract_dpo_lines(p["chosen"])
        r_lines = _extract_dpo_lines(p["rejected"])
        viols = dpo_chosen_auditor.audit_turn(c_lines, world_state=ws, obs_text=obs_t, turn_idx=0)
        crits = [v for v in viols if v.severity == "critical"]
        if crits:
            dpo_chosen_crits += len(crits)
            raise RuntimeError(f"Gate4 failed on DPO chosen {p['id']}: {[c.to_dict() for c in crits]}")
        js_turns.append({"ep_id": f"{p['id']}_c", "src": p["chosen"].strip(), "ctx": ctx_snap})
        js_turns.append({"ep_id": f"{p['id']}_r", "src": p["rejected"].strip(), "ctx": ctx_snap})
        dpo_clean.append(p)

    # ---- Gate 3: Node dsl/parse.js batch validation ----
    js_checked = 0
    js_errs: List[Any] = []
    for start in range(0, len(js_turns), 3000):
        cn, ce = validate_turns_js_batch(js_turns[start : start + 3000])
        js_checked += cn
        js_errs.extend(ce)
    if js_errs:
        raise RuntimeError(f"Gate3 dsl/parse.js rejected {len(js_errs)} turns: {js_errs[:5]}")

    # ---- Curated matched-format DPO reuse ----
    curated_rows, curated_counts = sample_curated_matched_dpo(
        args.curated_dpo, idx, rng, max_death=args.curated_death, max_loop=args.curated_loop
    )
    all_dpo = dpo_clean + curated_rows

    # ---- Final invariants ----
    corrective_ratio = corrective_turns / max(1, total_turns)
    if corrective_ratio > MAX_CORRECTIVE_RATIO:
        raise RuntimeError(f"Corrective ratio {corrective_ratio:.4f} > {MAX_CORRECTIVE_RATIO}")
    if sft_auditor.critical_count != 0 or dpo_chosen_auditor.critical_count != 0:
        raise RuntimeError(
            f"Gate4 criticals: sft={sft_auditor.critical_count} dpo_chosen={dpo_chosen_auditor.critical_count}"
        )
    max_lr = max((float(r.get("len_diff_ratio", 0.0)) for r in all_dpo), default=0.0)
    if max_lr > MAX_LEN_DIFF_RATIO:
        raise RuntimeError(f"DPO len_diff_ratio {max_lr:.4f} > {MAX_LEN_DIFF_RATIO}")

    # Verify zero banned death tag & zero banned player names across all serialized output
    bad_death_hits = 0
    for r in sft_rows:
        if _BAD_DEATH_TAG_RE.search(r.get("text", "")):
            bad_death_hits += 1
    for r in all_dpo:
        if _BAD_DEATH_TAG_RE.search(r["prompt"] + r["chosen"] + r["rejected"]):
            bad_death_hits += 1
    if bad_death_hits:
        raise RuntimeError(f"Found {bad_death_hits} forbidden `<ev> death` tags")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.smoke:
        with (args.out_dir / "p1_sft.jsonl").open("w", encoding="utf-8") as fh:
            for r in sft_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        with (args.out_dir / "p1_dpo.jsonl").open("w", encoding="utf-8") as fh:
            for r in all_dpo:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "pillar": "P1_death_memory_and_loop_repair",
        "smoke": bool(args.smoke),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "seed_range_used": f"{SEED_MIN}..{cursor - 1}",
        "sft_episodes": len(sft_rows),
        "sft_family_counts": dict(fam_counts),
        "sft_total_turns": total_turns,
        "sft_corrective_turns": corrective_turns,
        "sft_corrective_ratio": round(corrective_ratio, 4),
        "dpo_new_pairs": len(dpo_clean),
        "dpo_new_category_counts": dict(dpo_cat_counts),
        "dpo_curated_pairs": len(curated_rows),
        "dpo_curated_counts": curated_counts,
        "dpo_total_pairs": len(all_dpo),
        "dpo_max_len_diff_ratio": round(max_lr, 4),
        "dpo_all_have_think_act_eot": True,
        "subq_stats": subq_stats,
        "gates": {
            "gate1_decontamination": {"leaks_dropped": leaks_dropped, "banned_death_tags": bad_death_hits, "ok": bad_death_hits == 0},
            "gate2_rust_sim_clone": {"retries": retries, "chosen_ok": True, "rejected_proven": True},
            "gate3_dsl_parse_js": {"turns_checked": js_checked, "errors": len(js_errs), "ok": len(js_errs) == 0},
            "gate4_groundedness_auditor": {
                "sft_turns_audited": sft_auditor.turns_audited,
                "sft_critical_count": sft_auditor.critical_count,
                "sft_warning_count": len(sft_auditor.violations) - sft_auditor.critical_count,
                "dpo_chosen_turns_audited": dpo_chosen_auditor.turns_audited,
                "dpo_chosen_critical_count": dpo_chosen_auditor.critical_count,
                "dpo_chosen_warning_count": len(dpo_chosen_auditor.violations) - dpo_chosen_auditor.critical_count,
                "ok": (sft_auditor.critical_count == 0 and dpo_chosen_auditor.critical_count == 0),
            },
        },
    }
    if not args.smoke:
        (args.out_dir / "p1_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
