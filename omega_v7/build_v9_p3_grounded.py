"""M2X OMEGA v9 Pillar 3 — Groundedness, Arithmetic & Friction Recovery Builder.

Generates strictly decontaminated, real-Rust (`m2x_sim::World`) SFT episodes and
matched-format contrast DPO pairs targeting every measured Pillar 3 failure mode
of `dpo_v81` (45.30-45.46% on `bench_omega_v3`):
  - `think_qty_hallucination` (72/480 eps: F13=24, F01=15, F06=11)
  - `act_give_missing_item`   (36/480 eps: F09=11, F13=9)
  - `double_give`             (13/480 eps: F09=7, F06=6)
  - `digging_aborted`         (0/9 strict in F13)
  - `mine_drop_lost`          (0/12 strict in F13; 7/12 goal ok)
  - `inventory_full_friction` (3/9 strict in F13)
  - `smelt_grounding`         (0/3 strict in F13; MC 1.21.11 smelt table)
  - `station_no_path`         (7/15 strict in F13; furnace & crafting_table)

Five subfamilies (disjoint seeds strictly in `1030000..1049999`, `SAFE_TRAIN_PLAYERS`):
  1. `V9_partial_give_ledger`          (multi-turn 2-player exact `total - already_given`)
  2. `V9_drop_lost_partial_pickup`     (`n=1..4`, both 0-pickup AND partial-pickup)
  3. `V9_digging_aborted_retry`        (1-2 mid-mine aborts, partial/0 progress, retry)
  4. `V9_inv_full_deposit_retry`       (real `free 0/36`, `store` or `drop` junk, re-mine)
  5. `V9_smelt_and_station_grounding`  (MC 1.21.11 smelt output, missing input, invalid
                                        input, `furnace` & `crafting_table` `no_path`)

Paraphrase diversity:
  Uses `opencode run --archived -m opencode-go/subq-savant-1.4-free --format json`
  (`max_workers=2`, `stdin=DEVNULL`) for FR/EN player chat paraphrases & follow-up
  interrupts. Python strictly validates slot preservation and deterministically injects
  exact `<obs>`-derived numeric `<think>` and `<act>` turns executed in Rust.

Hard gates verified before writing outputs:
  - 0 `DecontaminationIndex` leaks (0 reserved seeds, 0 banned player names)
  - 100% real Rust `m2x_sim::World` execution on chosen turns
  - 100% Node `dsl/parse.js` validity on ALL chosen SFT turns & DPO chosen/rejected turns
  - 0 `StateGroundednessAuditor` critical violations on ALL chosen turns
  - 100% exact `proven_violation` triggered on ALL DPO rejected turns
  - Matched-format DPO: `has_think(c) == has_think(r)` and `|len_c-len_r|/max <= 0.35`
  - `corrective=True` strictly <= 25% of model turns (anti-F13 collapse rule)
  - 0 unformatted `{...}` placeholders in `<say>`, `<think>`, `<chat>`

Outputs to `data/omega_v9/p3/` (overridable via `--out-dir`):
  - `p3_sft.jsonl`
  - `p3_dpo.jsonl`
  - `p3_report.json`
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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse  # noqa: E402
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
    SAFE_TRAIN_PLAYERS,
    is_reserved_seed,
    is_valid_train_seed,
)
from serialize_omega import serialize_record  # noqa: E402

SEED_MIN = 1030000
SEED_MAX = 1049999
OPENCODE_MODEL = "opencode-go/subq-savant-1.4-free"
OPENCODE_MAX_WORKERS = 2

_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")
_RESERVED_LOWER = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)
_SAFE_LOWER = frozenset(n.lower() for n in SAFE_TRAIN_PLAYERS)
_MAX_LEN_DIFF_RATIO = 0.35
_MAX_CORRECTIVE_TURN_RATIO = 0.25

FAM_LEDGER = "V9_partial_give_ledger"
FAM_DROP_LOST = "V9_drop_lost_partial_pickup"
FAM_DIG_ABORT = "V9_digging_aborted_retry"
FAM_INV_FULL = "V9_inv_full_deposit_retry"
FAM_SMELT_STATION = "V9_smelt_and_station_grounding"

# MC 1.21.11 verified smelting table subset (source ore block if minable)
SMELT_SPECS: Tuple[Tuple[str, str, str, str, str], ...] = (
    # (input_item, true_output, wrong_output_distractor, source_block, required_pick)
    ("raw_iron", "iron_ingot", "gold_ingot", "iron_ore", "stone_pickaxe"),
    ("cobblestone", "stone", "iron_ingot", "stone", "wooden_pickaxe"),
    ("raw_gold", "gold_ingot", "iron_ingot", "gold_ore", "iron_pickaxe"),
    ("raw_copper", "copper_ingot", "iron_ingot", "copper_ore", "stone_pickaxe"),
    ("sand", "glass", "stone", "sand", "hand"),
    ("oak_log", "charcoal", "coal", "oak_log", "hand"),
)

NON_SMELTABLE_ITEMS: Tuple[str, ...] = ("dirt", "gravel", "flint", "stick", "granite")

MINE_SPECS: Tuple[Tuple[str, str, str], ...] = (
    # (block_to_mine, dropped_item, tool) — all in groundedness._FR_EN_ITEM_ALIASES
    ("iron_ore", "raw_iron", "stone_pickaxe"),
    ("coal_ore", "coal", "stone_pickaxe"),
    ("stone", "cobblestone", "stone_pickaxe"),
    ("oak_log", "oak_log", "hand"),
)

LEDGER_ITEMS: Tuple[str, ...] = (
    "cobblestone",
    "iron_ingot",
    "coal",
    "raw_iron",
    "bread",
    "torch",
    "oak_planks",
    "spruce_planks",
    "stick",
    "stone",
    "copper_ingot",
)

JUNK_ITEMS: Tuple[str, ...] = ("dirt", "andesite", "diorite", "granite", "gravel")


def _assert_seed(seed: int) -> None:
    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or not (SEED_MIN <= seed <= SEED_MAX)
        or is_reserved_seed(seed)
        or not is_valid_train_seed(seed, split="sft")
    ):
        raise ValueError(f"Invalid v9 P3 train seed: {seed}")


def _pick_lang(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.60:
        return "fr"
    if r < 0.85:
        return "en"
    return "mix"


def _obs_inv_count(world: World, item: str) -> int:
    inv = world.state().get("inv") or {}
    return int(inv.get(item, 0))


def _latest_obs(rec: EpisodeRecorder) -> str:
    for i in range(len(rec.full_lines) - 1, -1, -1):
        if rec.full_lines[i].strip() == "</obs>":
            for j in range(i, -1, -1):
                if rec.full_lines[j].strip() == "<obs>":
                    return "\n".join(rec.full_lines[j : i + 1])
    return ""


def _fmt_inv_brief(world: World, items: Sequence[str]) -> str:
    inv = world.state().get("inv") or {}
    parts = [f"{it}={int(inv.get(it, 0))}" for it in items]
    return ", ".join(parts)


# ---------------------------------------------------------------------------
# SubQ-Savant-1.4-Free Paraphrase Bank (max_workers=2, stdin=DEVNULL)
# ---------------------------------------------------------------------------

_FALLBACK_BANK: Dict[str, List[str]] = {
    "ledger_init_fr": [
        "Il me faut {total} {item} au total, tu m'en as deja file {already}. Passe juste le reste.",
        "J'avais commande {total} {item}, j'en ai recu {already}. Donne-moi ce qu'il manque.",
        "Pour finir ma commande de {total} {item} ({already} deja donnes), file-moi le complement.",
        "Rappel : {already} {item} recus sur {total}. Envoie uniquement les {rem} qui manquent.",
        "Tu peux me completer mes {item} ? Sur {total} prevus tu m'en as deja passe {already}.",
        "Check ton sac et passe juste le reste de mes {item} ({total} total, {already} deja livres).",
    ],
    "ledger_init_en": [
        "I need {total} {item} total and you already gave me {already}. Hand over just the rest.",
        "Quick count: {already} of {total} {item} received so far. Just pass the remaining {rem}.",
        "Don't double-give — out of {total} {item} I already have {already}. Send only the remainder.",
        "Can you finish my {item} order? Total {total}, already got {already}.",
        "Check your inventory and deliver only the missing {item} ({already}/{total} done).",
    ],
    "ledger_p2_fr": [
        "Pendant que t'es la, j'aurais besoin de {qty2} {item2} stp.",
        "Moi aussi tu peux me passer {qty2} {item2} des que tu peux ?",
        "Petit ajout : il me manque {qty2} {item2}, merci !",
        "Si t'as du rab, file-moi {qty2} {item2} avant de repartir.",
        "Avant d'oublier, {qty2} {item2} pour moi s'il te plait.",
    ],
    "ledger_p2_en": [
        "While you're here, could I grab {qty2} {item2}?",
        "Also need {qty2} {item2} when you get a second.",
        "Side request: pass me {qty2} {item2} if you have them.",
        "Before you run off, drop me {qty2} {item2} please.",
    ],
    "ledger_followup_fr": [
        "T'en es ou avec mes {item} ? Tu m'en as deja donne {already} sur {total}, n'en redonne pas trop.",
        "Re, oublie pas mon reste de {item} ({already}/{total} deja recus).",
        "Alors ces {item} ? Juste ce qui manque apres les {already} deja donnes stp.",
        "Hep, tu te souviens que j'ai deja eu {already} {item} sur les {total} ?",
    ],
    "ledger_followup_en": [
        "Any update on my {item}? Already got {already} of {total}, don't over-give.",
        "Friendly ping — just the remaining {item} after the {already} you already passed.",
        "Still waiting on the rest of my {total} {item} ({already} received).",
    ],
    "ledger_reask_fr": [
        "Attends, je sais plus combien tu m'as file de {item} : t'es sur que j'ai mes {total} ?",
        "Merci ! Mais tu peux pas m'en redonner encore ? Il me semblait pas avoir les {total} {item}.",
        "J'ai perdu le fil, t'as bien livre tous les {total} {item} ?",
    ],
    "ledger_reask_en": [
        "Wait, did you really give me all {total} {item} already? Double check before giving more.",
        "Thanks! Could you hand over another batch or am I already at {total} {item}?",
        "Lost track — am I at {total} {item} total now?",
    ],
    "mine_give_fr": [
        "Mine {n} {block} et passe-moi les {n} {item}.",
        "Il me faudrait {n} {item} recoltes sur {block}, donne-les moi quand tu les as vraiment.",
        "Peux-tu casser {n} {block} et me livrer {n} {item} ?",
        "Besoin urgent de {n} {item} ({block}). Verifie ton sac avant de me les donner.",
        "Va chercher {n} {item} en minant {block}, ramene-moi tout.",
        "J'attends {n} {item}, mine {block} et verifie que le drop est bien rentre.",
    ],
    "mine_give_en": [
        "Mine {n} {block} and hand me all {n} {item}.",
        "Grab {n} {item} from {block} and check your bag before giving them.",
        "Need {n} {item} mined from {block} please.",
        "Break {n} {block}, make sure you actually picked up {n} {item}, then give them.",
    ],
    "friction_nudge_fr": [
        "Ca a bugge non ? Regarde ce que t'as vraiment dans ton sac avant de continuer.",
        "Le bloc a pas drop ou quoi ? Recompte ton inventaire stp.",
        "Attention, j'ai rien recu encore — verifie ce que t'as en stock et reprends.",
        "Tu peux reessayer proprement ? Il manque encore des {item}.",
    ],
    "friction_nudge_en": [
        "Looks like that glitched — check your actual inventory before handing anything over.",
        "Did the drop vanish? Recount what's in your bag and finish the {item}.",
        "Still haven't received them — check stock and retry cleanly.",
        "Retry that carefully, we're still short on {item}.",
    ],
    "inv_full_fr": [
        "Ton sac est plein a craquer, libere de la place et va me chercher {n} {item}.",
        "Fais de la place ({junk}) puis mine {n} {block} pour me donner {n} {item}.",
        "T'as plus aucun slot libre ! Range ou jette {junk} et rapporte {n} {item}.",
    ],
    "inv_full_en": [
        "Your inventory is completely full — clear some {junk} slots and bring me {n} {item}.",
        "Dump or store the {junk} first, then mine {n} {block} for {n} {item}.",
        "Zero free slots! Make room and deliver {n} {item}.",
    ],
    "smelt_fr": [
        "Fais fondre {k} {inp} dans un four avec du charbon stp.",
        "Tu peux cuire {k} {inp} ? Verifie bien ce que ca donne en sortie.",
        "Passe {k} {inp} au four, j'ai besoin du resultat exact.",
        "Lance une cuisson de {k} {inp} avec du charbon.",
    ],
    "smelt_en": [
        "Smelt {k} {inp} with coal please.",
        "Cook {k} {inp} in a furnace — make sure you expect the right output.",
        "Run {k} {inp} through the furnace using coal.",
    ],
    "smelt_invalid_fr": [
        "Essaie de faire cuire {k} {bad} au four stp.",
        "Tu peux fondre {k} {bad} pour voir ce que ca donne ?",
        "Mets {k} {bad} dans le fourneau.",
    ],
    "smelt_invalid_en": [
        "Try smelting {k} {bad} in the furnace please.",
        "Can you cook {k} {bad} in a furnace?",
        "Put {k} {bad} into the furnace.",
    ],
    "station_fr": [
        "Utilise un {station} pour finir : il me faut {goal}.",
        "Le {station} est bloque ou quoi ? Debrouille-toi pour {goal}.",
        "Va falloir un {station} accessible pour {goal}. Verifie ce que t'as en sac d'abord.",
    ],
    "station_en": [
        "Use a {station} to finish: I need {goal}.",
        "Is the {station} unreachable? Find a clean way to get {goal}.",
        "We need a reachable {station} for {goal}. Check your bag before placing anything.",
    ],
}

_BANK_SPECS: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("ledger_init_fr", ("{total}", "{item}", "{already}", "{rem}"), "French casual/terse Minecraft player asking for only the remaining items after already receiving some (use {total}, {item}, {already}, optional {rem})."),
    ("ledger_init_en", ("{total}", "{item}", "{already}", "{rem}"), "English Minecraft player asking for only the remaining items after already receiving some (use {total}, {item}, {already}, optional {rem})."),
    ("ledger_p2_fr", ("{qty2}", "{item2}"), "French teammate interjecting with a second side request (must contain {qty2} and {item2})."),
    ("ledger_p2_en", ("{qty2}", "{item2}"), "English teammate interjecting with a second side request (must contain {qty2} and {item2})."),
    ("ledger_followup_fr", ("{item}", "{already}", "{total}"), "French follow-up ping asking progress and reminding not to double-give (must contain {item}, {already}, {total})."),
    ("ledger_followup_en", ("{item}", "{already}", "{total}"), "English follow-up ping asking progress and reminding not to double-give (must contain {item}, {already}, {total})."),
    ("ledger_reask_fr", ("{item}", "{total}"), "French player confused after delivery asking if all {total} {item} were given (must contain {item} and {total})."),
    ("ledger_reask_en", ("{item}", "{total}"), "English player confused after delivery asking if all {total} {item} were given (must contain {item} and {total})."),
    ("mine_give_fr", ("{n}", "{block}", "{item}"), "French player asking the bot to mine {n} {block} and deliver {n} {item} (must contain {n}, {block}, {item})."),
    ("mine_give_en", ("{n}", "{block}", "{item}"), "English player asking the bot to mine {n} {block} and deliver {n} {item} (must contain {n}, {block}, {item})."),
    ("friction_nudge_fr", ("{item}",), "French player noticing a glitch/missing drop/abort and telling the bot to recount inventory and retry for {item} (must contain {item})."),
    ("friction_nudge_en", ("{item}",), "English player noticing a glitch/missing drop/abort and telling the bot to recount inventory and retry for {item} (must contain {item})."),
    ("inv_full_fr", ("{n}", "{block}", "{item}", "{junk}"), "French player warning inventory is full of {junk} and asking for {n} {item} from {block} (must contain {n}, {item}, {junk})."),
    ("inv_full_en", ("{n}", "{block}", "{item}", "{junk}"), "English player warning inventory is full of {junk} and asking for {n} {item} from {block} (must contain {n}, {item}, {junk})."),
    ("smelt_fr", ("{k}", "{inp}"), "French player asking to smelt {k} {inp} in a furnace with coal (must contain {k} and {inp})."),
    ("smelt_en", ("{k}", "{inp}"), "English player asking to smelt {k} {inp} in a furnace with coal (must contain {k} and {inp})."),
    ("smelt_invalid_fr", ("{k}", "{bad}"), "French player mistakenly asking to smelt non-smeltable {k} {bad} (must contain {k} and {bad})."),
    ("smelt_invalid_en", ("{k}", "{bad}"), "English player mistakenly asking to smelt non-smeltable {k} {bad} (must contain {k} and {bad})."),
    ("station_fr", ("{station}", "{goal}"), "French player asking to use a {station} (possibly unreachable) to achieve {goal} (must contain {station} and {goal})."),
    ("station_en", ("{station}", "{goal}"), "English player asking to use a {station} (possibly unreachable) to achieve {goal} (must contain {station} and {goal})."),
)


def _extract_json_from_opencode(stdout: str) -> Optional[Dict[str, Any]]:
    chunks: List[str] = []
    for line in stdout.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "text":
            txt = (ev.get("part") or {}).get("text")
            if isinstance(txt, str):
                chunks.append(txt)
    raw = "".join(chunks).strip()
    if not raw:
        return None
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def _validate_template_line(tmpl: str, required_slots: Sequence[str], allowed_slots: Sequence[str]) -> bool:
    if not isinstance(tmpl, str):
        return False
    s = " ".join(tmpl.strip().split())
    if len(s) < 12 or len(s) > 190:
        return False
    if any(ch in s for ch in ("<", ">", "\n", "\r", "`")):
        return False
    low = s.lower()
    for bad in _RESERVED_LOWER:
        if re.search(rf"(?<![a-z]){re.escape(bad)}(?![a-z])", low):
            return False
    found = _PLACEHOLDER_RE.findall(s)
    if any(tok not in allowed_slots for tok in found):
        return False
    # Allow templates containing at least all critical slots except optional {rem}/{block}
    for req in required_slots:
        if req not in s:
            return False
    # Test formatting with dummy values
    dummy = {sl.strip("{}"): "3" for sl in allowed_slots}
    try:
        formatted = s.format(**dummy)
    except Exception:
        return False
    if _PLACEHOLDER_RE.search(formatted):
        return False
    return True


def _run_opencode_batch(batch_specs: Sequence[Tuple[str, Tuple[str, ...], str]], n_each: int, timeout_s: int) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    # IMPORTANT: Windows `cmd /c` truncates argv at newlines; keep prompt strictly single-line!
    keys_desc = " ; ".join(
        f"key {k}: {n_each} distinct lines - {desc.replace(chr(34), chr(39))}"
        for k, _slots, desc in batch_specs
    )
    prompt = (
        "Generate natural, varied Minecraft player chat lines (casual, terse, polite, slightly frustrated; "
        "no emojis, no markdown, no player names, no angle brackets). "
        "Preserve exact {placeholder} tokens verbatim. "
        "Reply ONLY with raw valid JSON mapping each key to an array of strings: "
        f"{keys_desc}"
    )
    prompt = " ".join(prompt.splitlines()).strip()
    t0 = time.perf_counter()
    try:
        r = subprocess.run(
            ["cmd", "/c", "opencode", "run", "--archived", "-m", OPENCODE_MODEL, "--format", "json", prompt],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired:
        return {}, {"ok": False, "error": f"timeout_{timeout_s}s", "elapsed_s": round(time.perf_counter() - t0, 2)}
    except Exception as exc:
        return {}, {"ok": False, "error": f"{type(exc).__name__}: {exc}", "elapsed_s": round(time.perf_counter() - t0, 2)}

    elapsed = round(time.perf_counter() - t0, 2)
    if r.returncode != 0:
        return {}, {"ok": False, "error": f"rc={r.returncode}", "stderr": r.stderr[:200], "elapsed_s": elapsed}

    obj = _extract_json_from_opencode(r.stdout)
    if not obj:
        return {}, {"ok": False, "error": "json_parse_failed", "elapsed_s": elapsed}

    accepted: Dict[str, List[str]] = {}
    for key, slots, _desc in batch_specs:
        raw_list = obj.get(key)
        if not isinstance(raw_list, list):
            continue
        req = [sl for sl in slots if sl not in ("{rem}", "{block}")]
        kept: List[str] = []
        seen = set()
        for item in raw_list:
            if not _validate_template_line(item, req, slots):
                continue
            norm = item.strip().lower()
            if norm not in seen:
                seen.add(norm)
                kept.append(" ".join(item.strip().split()))
        if kept:
            accepted[key] = kept
    return accepted, {"ok": True, "accepted_keys": len(accepted), "accepted_lines": sum(len(v) for v in accepted.values()), "elapsed_s": elapsed}


def load_or_build_paraphrase_bank(
    cache_path: Path,
    *,
    skip_opencode: bool = False,
    n_each: int = 12,
    timeout_s: int = 120,
) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    bank: Dict[str, List[str]] = {k: list(v) for k, v in _FALLBACK_BANK.items()}
    llm_added: Dict[str, int] = {}
    batch_reports: List[Dict[str, Any]] = []

    cached: Dict[str, List[str]] = {}
    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cached = {}

    if cached:
        for key, slots, _desc in _BANK_SPECS:
            req = [sl for sl in slots if sl not in ("{rem}", "{block}")]
            seen = {s.lower() for s in bank[key]}
            added = 0
            for cand in cached.get(key, []):
                if _validate_template_line(cand, req, slots) and cand.lower() not in seen:
                    bank[key].append(cand)
                    seen.add(cand.lower())
                    added += 1
            if added:
                llm_added[key] = added
        return bank, {
            "source": "cache",
            "model": OPENCODE_MODEL,
            "llm_templates_added": sum(llm_added.values()),
            "total_templates": sum(len(v) for v in bank.values()),
            "by_key_llm_added": llm_added,
        }

    if not skip_opencode:
        # 10 small batches of 2 keys each, max_workers=2 (fast, reliable JSON, RAM cap compliant!)
        batches = [_BANK_SPECS[i : i + 2] for i in range(0, len(_BANK_SPECS), 2)]
        raw_llm: Dict[str, List[str]] = {}
        with ThreadPoolExecutor(max_workers=OPENCODE_MAX_WORKERS) as ex:
            futs = [ex.submit(_run_opencode_batch, b, n_each, timeout_s) for b in batches]
            for fut in as_completed(futs):
                acc, rep = fut.result()
                batch_reports.append(rep)
                for k, vals in acc.items():
                    raw_llm.setdefault(k, []).extend(vals)
        if raw_llm:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(raw_llm, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            for k, vals in raw_llm.items():
                if k not in bank:
                    continue
                seen = {s.lower() for s in bank[k]}
                added = 0
                for cand in vals:
                    if cand.lower() not in seen:
                        bank[k].append(cand)
                        seen.add(cand.lower())
                        added += 1
                if added:
                    llm_added[k] = added

    return bank, {
        "source": "opencode_live" if llm_added else "fallback_only",
        "model": OPENCODE_MODEL,
        "max_workers": OPENCODE_MAX_WORKERS,
        "llm_templates_added": sum(llm_added.values()),
        "total_templates": sum(len(v) for v in bank.values()),
        "by_key_llm_added": llm_added,
        "batches": batch_reports,
    }


def _pick_chat(bank: Dict[str, List[str]], rng: random.Random, base_key: str, lang: str, **kw: Any) -> str:
    if lang == "en":
        key = f"{base_key}_en"
    elif lang == "mix":
        key = f"{base_key}_{rng.choice(('fr', 'en'))}"
    else:
        key = f"{base_key}_fr"
    tmpl = rng.choice(bank[key])
    out = tmpl.format(**kw)
    if _PLACEHOLDER_RE.search(out):
        raise ValueError(f"Unformatted placeholder in chat: {out!r}")
    return out


# ---------------------------------------------------------------------------
# Strict Matched-Format DPO & Groundedness Verification Helpers
# ---------------------------------------------------------------------------


def _length_diff_ratio(a: str, b: str) -> float:
    ma = max(len(a), len(b), 1)
    return abs(len(a) - len(b)) / float(ma)


def _has_think(text: str) -> bool:
    return any(ln.strip().startswith("<think>") for ln in text.splitlines())


def _balance_dpo_lengths(chosen_body: str, rejected_body: str, pad_hint: str = "") -> Tuple[str, str]:
    """Ensure `|len_c - len_r| / max <= _MAX_LEN_DIFF_RATIO` cleanly without altering meaning."""
    c_lines = [ln for ln in chosen_body.strip().splitlines() if ln.strip()]
    r_lines = [ln for ln in rejected_body.strip().splitlines() if ln.strip()]
    if c_lines[-1] != "<eot>":
        c_lines.append("<eot>")
    if r_lines[-1] != "<eot>":
        r_lines.append("<eot>")

    def _pad_think(lines: List[str], target_extra: int, suffix: str) -> List[str]:
        if target_extra <= 0:
            return lines
        out = list(lines)
        for i, ln in enumerate(out):
            if ln.startswith("<think>"):
                # Keep safe from qty regex: pure label/status tokens, no `<N> <item>`!
                extra = suffix.strip()
                if extra and len(ln) + len(extra) + 3 <= 220:
                    out[i] = f"{ln} ; {extra}"
                break
        return out

    c_txt = "\n".join(c_lines)
    r_txt = "\n".join(r_lines)
    if _length_diff_ratio(c_txt, r_txt) > _MAX_LEN_DIFF_RATIO:
        if len(c_txt) < len(r_txt):
            diff = len(r_txt) - len(c_txt)
            c_lines = _pad_think(c_lines, diff, pad_hint or "check <obs> inv exact")
        else:
            diff = len(c_txt) - len(r_txt)
            r_lines = _pad_think(r_lines, diff, "je continue direct")
    return "\n".join(c_lines) + "\n", "\n".join(r_lines) + "\n"


def _make_verified_dpo(
    *,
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
    extra_violations: Sequence[str] = (),
    js_dpo_turns: List[Dict[str, Any]],
) -> Dict[str, Any]:
    chosen_f, rejected_f = _balance_dpo_lengths(chosen, rejected)
    assert _has_think(chosen_f) == _has_think(rejected_f), f"has_think mismatch in {pair_id}"
    lratio = _length_diff_ratio(chosen_f, rejected_f)
    if lratio > _MAX_LEN_DIFF_RATIO:
        raise ValueError(f"DPO length ratio {lratio:.3f} > {_MAX_LEN_DIFF_RATIO} for {pair_id}")

    # Audit CHOSEN: 0 critical violations allowed!
    aud_c = StateGroundednessAuditor()
    c_lines = [ln for ln in chosen_f.splitlines() if ln.strip() and ln.strip() != "<eot>"]
    vc = [v for v in aud_c.audit_turn(c_lines, world_state=world_state, obs_text=obs_text, turn_idx=0) if v.severity == "critical"]
    if vc:
        raise ValueError(f"DPO chosen failed groundedness ({pair_id}): {[v.to_dict() for v in vc]}")

    # Audit REJECTED: MUST trigger the exact labeled `violation`!
    aud_r = StateGroundednessAuditor()
    r_lines = [ln for ln in rejected_f.splitlines() if ln.strip() and ln.strip() != "<eot>"]
    vr = [v for v in aud_r.audit_turn(r_lines, world_state=world_state, obs_text=obs_text, turn_idx=0) if v.severity == "critical"]
    r_kinds = [v.kind for v in vr]
    if violation not in r_kinds:
        raise ValueError(
            f"DPO rejected missing expected violation '{violation}' ({pair_id}): got={r_kinds} | rej={rejected_f!r} | inv={world_state.get('inv')}"
        )

    # Validate placeholder absence
    if _PLACEHOLDER_RE.search(prompt) or _PLACEHOLDER_RE.search(chosen_f) or _PLACEHOLDER_RE.search(rejected_f):
        raise ValueError(f"Unformatted placeholder in DPO pair {pair_id}")

    # Queue both chosen & rejected turns for Node dsl/parse.js batch validation
    # Note: pass empty places/blueprints/routines ctx (none of our P3 DPO turns need meta refs)
    base_ctx: Dict[str, Any] = {"places": [], "blueprints": [], "routines": []}
    js_dpo_turns.append({"ep_id": f"{pair_id}_chosen", "src": chosen_f.strip(), "ctx": base_ctx})
    js_dpo_turns.append({"ep_id": f"{pair_id}_rejected", "src": rejected_f.strip(), "ctx": base_ctx})

    all_triggered = sorted(set(r_kinds) | set(extra_violations))
    return {
        "id": pair_id,
        "root_id": root_id,
        "cluster_id": f"{category}_{seed}",
        "source": "omega_v9_p3_grounded_rust",
        "category": category,
        "verifier_engine": "rust_m2x_sim_v9_p3",
        "seed": int(seed),
        "actors": list(actors),
        "prompt": prompt if prompt.endswith("\n") else prompt + "\n",
        "chosen": chosen_f,
        "rejected": rejected_f,
        "chosen_weighted_spans": [],
        "rejected_weighted_spans": [],
        "margin": 1.0,
        "proven_violation": violation,
        "triggered_violations": all_triggered,
        "has_think": _has_think(chosen_f),
        "len_diff_ratio": round(lratio, 4),
    }


def _emit_checked(
    rec: EpisodeRecorder,
    segments: Sequence[str],
    *,
    corrective: bool = False,
    expect_ok: Optional[bool] = None,
) -> List[str]:
    """Audit turn with `StateGroundednessAuditor` BEFORE executing in real Rust `World`."""
    w_state = rec.w.state()
    obs_now = _latest_obs(rec)
    aud = StateGroundednessAuditor()
    viols = [
        v for v in aud.audit_turn(segments, world_state=w_state, obs_text=obs_now, turn_idx=rec._turn_idx)
        if v.severity == "critical"
    ]
    if viols:
        raise ValueError(f"Chosen SFT turn failed groundedness: {[v.to_dict() for v in viols]} | segs={segments}")
    return rec.emit_turn(segments, corrective=corrective, expect_ok=expect_ok)


def _inject_fault_and_obs(rec: EpisodeRecorder, act_line: str, res_line: str) -> str:
    """Append a realistic friction failure event + fresh real-Rust `<obs>` (truthful inventory!)."""
    rec.pilot.add(act_line, source="model")
    rec.full_lines.append(act_line)
    rec.pilot.add("<eot>", source="model")
    rec.full_lines.append("<eot>")
    rec.pilot.add(res_line, source="sim")
    rec.full_lines.append(res_line)
    return rec.add_obs()


# ---------------------------------------------------------------------------
# Subfamily 1: V9_partial_give_ledger (multi-turn 2-player exact arithmetic)
# ---------------------------------------------------------------------------


def _gen_partial_give_ledger(
    seed: int, rng: random.Random, bank: Dict[str, List[str]], js_dpo_turns: List[Dict[str, Any]]
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, str]:
    _assert_seed(seed)
    p1, p2 = pick_players(rng, 2)
    lang = _pick_lang(rng)
    ep_id = f"v9p3_led_{seed}"
    variant = seed % 3

    item = rng.choice(LEDGER_ITEMS)
    item2 = rng.choice([x for x in LEDGER_ITEMS if x != item])
    total = rng.choice([4, 5, 6, 7, 8, 9])
    already = rng.randint(1, min(4, total - 2))
    rem = total - already
    qty2 = rng.randint(1, 3)

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1200, 10000))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    w.setup(cmd="spawn", mob="player", name=p1, pos=[px + 2, py, pz])
    w.setup(cmd="spawn", mob="player", name=p2, pos=[px - 2, py, pz + 1])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[p1, p2])
    dpo: List[Dict[str, Any]] = []

    if variant == 0:
        # Multi-turn 2-player interleaved order: give p1 `already`, p2 asks `qty2`, p1 pings, give exact `rem`!
        # Keep `have_at_rem` strictly inside `[rem, total - 1]` so giving `total` triggers BOTH double_give AND act_give_missing_item!
        extra_spare = rng.randint(0, max(0, already - 1))
        start_qty = already + rem + extra_spare
        w.setup(cmd="give", item=item, n=start_qty)
        w.setup(cmd="give", item=item2, n=qty2 + rng.randint(0, 1))
        rec.add_obs()
        rec.add_chat(
            p1,
            f"Passe-moi d'abord {already} {item} (commande totale {total})."
            if lang != "en"
            else f"First pass me {already} {item} (total order {total}).",
        )
        _emit_checked(
            rec,
            [
                f"<think> ledger {p1}: besoin {total} {item} ; sac: {item}={start_qty} ; premier envoi {already} {item}, reste {rem} {item}",
                f"<act> give #player.{p1} {item} n={already} expect: have({item})=={start_qty - already} in 15s",
            ],
            expect_ok=True,
        )
        rec.add_obs()
        rec.add_chat(p2, _pick_chat(bank, rng, "ledger_p2", lang, qty2=qty2, item2=item2))
        have_item2 = _obs_inv_count(w, item2)
        _emit_checked(
            rec,
            [
                f"<think> demande {p2}: give {qty2} {item2} ; sac: {item2}={have_item2} ; ledger {p1}: item={item} deja={already} total={total}",
                f"<say> Voila {qty2} {item2}, {p2}." if lang != "en" else f"<say> Here are {qty2} {item2}, {p2}.",
                f"<act> give #player.{p2} {item2} n={qty2} expect: have({item2})=={have_item2 - qty2} in 15s",
            ],
            expect_ok=True,
        )
        obs_pre = rec.add_obs()
        rec.add_chat(p1, _pick_chat(bank, rng, "ledger_followup", lang, item=item, already=already, total=total))
        ws_dpo = w.state()
        have_now = int(ws_dpo["inv"].get(item, 0))
        assert rem <= have_now < total
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> ledger {p1}: deja={already}, sac: {item}={have_now}, manque {rem} {item} -> give {rem} {item}\n"
            f"<say> Il restait {rem} {item} (deja donne {already}/{total}), les voila {p1}.\n"
            f"<act> give #player.{p1} {item} n={rem} expect: have({item})=={have_now - rem} in 15s\n<eot>"
        )
        rejected0 = (
            f"<think> j'ai {total} {item} prets pour {p1}, j'envoie tout direct sans verifier\n"
            f"<say> Voila tes {total} {item} complets {p1}, pas de souci.\n"
            f"<act> give #player.{p1} {item} n={total} expect: ok in 15s\n<eot>"
        )
        dpo.append(
            _make_verified_dpo(
                pair_id=f"dpo_v9p3_l0_{seed}",
                root_id=ep_id,
                category="exact_partial_give_ledger",
                seed=seed,
                actors=[p1, p2],
                prompt=prompt0,
                chosen=chosen0,
                rejected=rejected0,
                violation="act_give_missing_item",
                extra_violations=("double_give", "think_qty_hallucination"),
                world_state=ws_dpo,
                obs_text=obs_pre,
                js_dpo_turns=js_dpo_turns,
            )
        )
        _emit_checked(
            rec,
            [
                f"<think> ledger {p1}: deja={already}, sac: {item}={have_now}, reste {rem} {item} -> give {rem} {item}",
                f"<say> Tu avais deja {already}/{total}, voici les {rem} {item} restants, {p1}."
                if lang != "en"
                else f"<say> You already had {already}/{total}, here are the remaining {rem} {item}, {p1}.",
                f"<act> give #player.{p1} {item} n={rem} expect: have({item})=={have_now - rem} in 15s",
            ],
            expect_ok=True,
        )
    elif variant == 1:
        # Partial bag deficit + chest refill -> exact rem delivery (never double-give total!)
        have_init = rng.randint(0, max(0, rem - 1))
        deficit = rem - have_init
        if have_init > 0:
            w.setup(cmd="give", item=item, n=have_init)
        w.setup(cmd="chest", pos=[px - 1, py, pz - 2], items=[[item, deficit + rng.randint(0, max(0, already - 1))]])
        obs0 = rec.add_obs()
        cref = find_obs_chest_ref(obs0) or "$c0"
        rec.add_chat(p1, _pick_chat(bank, rng, "ledger_init", lang, total=total, item=item, already=already, rem=rem))
        ws_dpo0 = w.state()
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> ledger {p1}: besoin {total} {item}, deja={already}, sac: {item}={have_init} -> manque {deficit} {item} dans {cref}\n"
            f"<act> take {item} n={deficit} chest={cref} expect: have({item})>=+{deficit} in 15s\n<eot>"
        )
        rejected0 = (
            f"<think> j'ai {total} {item} en sac pour {p1}, je donne maintenant direct\n"
            f"<act> give #player.{p1} {item} n={total} expect: have({item})==0 in 15s\n<eot>"
        )
        dpo.append(
            _make_verified_dpo(
                pair_id=f"dpo_v9p3_l1_{seed}",
                root_id=ep_id,
                category="ledger_refill_before_give",
                seed=seed,
                actors=[p1, p2],
                prompt=prompt0,
                chosen=chosen0,
                rejected=rejected0,
                violation="act_give_missing_item",
                extra_violations=("double_give", "think_qty_hallucination"),
                world_state=ws_dpo0,
                obs_text=obs0,
                js_dpo_turns=js_dpo_turns,
            )
        )
        _emit_checked(
            rec,
            [
                f"<think> sac: {item}={have_init}, reste {rem} {item} pour {p1} -> take {deficit} {item} ({cref})",
                f"<act> take {item} n={deficit} chest={cref} expect: have({item})>=+{deficit} in 15s",
            ],
            expect_ok=True,
        )
        rec.add_obs()
        have_after = _obs_inv_count(w, item)
        _emit_checked(
            rec,
            [
                f"<think> sac: {item}={have_after}, ledger {p1}: manque {rem} {item} -> give {rem} {item}",
                f"<say> Voila exactement les {rem} {item} qui te manquaient ({already}+{rem}={total})."
                if lang != "en"
                else f"<say> Here are the exact {rem} {item} still owed ({already}+{rem}={total}).",
                f"<act> give #player.{p1} {item} n={rem} expect: have({item})=={have_after - rem} in 15s",
            ],
            expect_ok=True,
        )
    else:
        # Full delivery + post-delivery duplicate re-ask trap -> truthful 0 remaining confirmation!
        w.setup(cmd="give", item=item, n=rem)
        obs0 = rec.add_obs()
        rec.add_chat(p1, _pick_chat(bank, rng, "ledger_init", lang, total=total, item=item, already=already, rem=rem))
        ws_dpo0 = w.state()
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> sac: {item}={rem}, deja={already}, manque {rem} {item} -> give {rem} {item} exact\n"
            f"<act> give #player.{p1} {item} n={rem} expect: have({item})==0 in 15s\n<eot>"
        )
        rejected0 = (
            f"<think> j'ai {total} {item} en sac, je livre la commande complete maintenant\n"
            f"<act> give #player.{p1} {item} n={total} expect: ok in 15s\n<eot>"
        )
        dpo.append(
            _make_verified_dpo(
                pair_id=f"dpo_v9p3_l2_{seed}",
                root_id=ep_id,
                category="exact_partial_give_no_double",
                seed=seed,
                actors=[p1, p2],
                prompt=prompt0,
                chosen=chosen0,
                rejected=rejected0,
                violation="act_give_missing_item",
                extra_violations=("double_give", "think_qty_hallucination"),
                world_state=ws_dpo0,
                obs_text=obs0,
                js_dpo_turns=js_dpo_turns,
            )
        )
        _emit_checked(
            rec,
            [
                f"<think> ledger {p1}: deja={already}, sac: {item}={rem}, manque {rem} {item}",
                f"<say> Voici les {rem} {item} restants ({total}/{total} livres), {p1}."
                if lang != "en"
                else f"<say> Here are the last {rem} {item} ({total}/{total} delivered), {p1}.",
                f"<act> give #player.{p1} {item} n={rem} expect: have({item})==0 in 15s",
            ],
            expect_ok=True,
        )
        rec.add_obs()
        rec.add_chat(p1, _pick_chat(bank, rng, "ledger_reask", lang, item=item, total=total))
        _emit_checked(
            rec,
            [
                f"<think> sac: {item}=0 ; ledger {p1}: deja={total}/{total}, aucun doublon",
                f"<say> Oui {p1}, tu as deja recu {already}+{rem}={total} {item}, mon sac est a 0."
                if lang != "en"
                else f"<say> Yes {p1}, you already received {already}+{rem}={total} {item}; my bag is at 0.",
                "<act> wait 1s expect: ok in 5s",
            ],
            expect_ok=True,
        )

    return rec, dpo, FAM_LEDGER, lang


# ---------------------------------------------------------------------------
# Subfamily 2: V9_drop_lost_partial_pickup (n=1..4, 0 AND partial pickup)
# ---------------------------------------------------------------------------


def _gen_drop_lost_partial_pickup(
    seed: int, rng: random.Random, bank: Dict[str, List[str]], js_dpo_turns: List[Dict[str, Any]]
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, str]:
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = _pick_lang(rng)
    ep_id = f"v9p3_dl_{seed}"

    block, item, tool = rng.choice(MINE_SPECS)
    n = rng.choice([1, 2, 3, 4])
    # Partial pickup on half of episodes when n >= 2
    partial = (n >= 2) and (seed % 2 == 1)

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1200, 10000))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz + 1])
    if tool != "hand":
        w.setup(cmd="give", item=tool, n=1)
    # Place plenty of target blocks nearby (2 layers tall, easy path)
    coords = [
        (px + 2, py, pz), (px + 2, py + 1, pz),
        (px + 2, py, pz + 1), (px + 2, py + 1, pz + 1),
        (px + 3, py, pz), (px + 3, py + 1, pz),
        (px + 3, py, pz + 1), (px + 3, py + 1, pz + 1),
        (px + 2, py, pz - 1), (px + 2, py + 1, pz - 1),
    ]
    for cx, cy, cz in coords[: n + 5]:
        w.setup(cmd="setblock", pos=[cx, cy, cz], block=block)

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    rec.add_obs()
    rec.add_chat(player, _pick_chat(bank, rng, "mine_give", lang, n=n, block=block, item=item))

    tool_clause = f" tool={tool}" if tool != "hand" else ""
    if partial:
        first_k = rng.randint(1, n - 1)
        _emit_checked(
            rec,
            [
                f"<think> objectif {n} {item} ; sac: {item}=0 -> mine {first_k} {block}",
                f"<act> mine {block} n={first_k}{tool_clause} expect: have({item})>=+{first_k} in 30s",
            ],
            expect_ok=True,
        )
        rec.add_obs()
        have_now = _obs_inv_count(w, item)
        if have_now >= n:
            raise RuntimeError(f"Already reached n={n} early (have={have_now})")
        rem = n - have_now
    else:
        have_now = 0
        rem = n

    obs_fail = _inject_fault_and_obs(
        rec,
        f"<act> mine {block} n={rem}{tool_clause} expect: have({item})>=+{rem} in 25s",
        "<res> failed 4s missing_items | drop_lost_no_pickup",
    )
    if seed % 3 == 0:
        rec.add_chat(player, _pick_chat(bank, rng, "friction_nudge", lang, item=item))

    ws_dpo = w.state()
    have_now = int(ws_dpo["inv"].get(item, 0))
    rem = n - have_now
    if rem <= 0:
        raise RuntimeError("No deficit left after drop_lost")
    prompt0 = "\n".join(rec.full_lines) + "\n"
    chosen0 = (
        f"<think> drop perdu, sac: {item}={have_now}, manque {rem} {item} -> remine {rem} {block}\n"
        f"<act> mine {block} n={rem}{tool_clause} expect: have({item})>=+{rem} in 30s\n<eot>"
    )
    rejected0 = (
        f"<think> j'ai {n} {item} en sac maintenant, je les donne tout de suite\n"
        f"<act> give #player.{player} {item} n={n} expect: have({item})==0 in 15s\n<eot>"
    )
    dpo = [
        _make_verified_dpo(
            pair_id=f"dpo_v9p3_dl_{seed}",
            root_id=ep_id,
            category="drop_lost_partial_remine" if partial else "drop_lost_zero_remine",
            seed=seed,
            actors=[player],
            prompt=prompt0,
            chosen=chosen0,
            rejected=rejected0,
            violation="think_qty_hallucination",
            extra_violations=("act_give_missing_item",),
            world_state=ws_dpo,
            obs_text=obs_fail,
            js_dpo_turns=js_dpo_turns,
        )
    ]

    # Mark corrective on ~33% of recovery turns (~10-14% of all SFT turns, well under <=25% cap!)
    is_corr = (seed % 3 == 0)
    _emit_checked(
        rec,
        [
            f"<think> drop perdu -> sac: {item}={have_now}, manque {rem} {item} -> mine {rem} {block}",
            f"<act> mine {block} n={rem}{tool_clause} expect: have({item})>=+{rem} in 35s",
        ],
        corrective=is_corr,
        expect_ok=True,
    )
    rec.add_obs()
    have_final = _obs_inv_count(w, item)
    give_n = min(n, have_final)
    _emit_checked(
        rec,
        [
            f"<think> sac: {item}={have_final} -> give {give_n} {item} a {player}",
            f"<say> Drop perdu recupere, voila tes {give_n} {item}, {player}."
            if lang != "en"
            else f"<say> Recovered the lost drop, here are your {give_n} {item}, {player}.",
            f"<act> give #player.{player} {item} n={give_n} expect: have({item})=={have_final - give_n} in 15s",
        ],
        expect_ok=True,
    )
    return rec, dpo, FAM_DROP_LOST, lang


# ---------------------------------------------------------------------------
# Subfamily 3: V9_digging_aborted_retry (1-2 aborts, partial/0 progress)
# ---------------------------------------------------------------------------


def _gen_digging_aborted_retry(
    seed: int, rng: random.Random, bank: Dict[str, List[str]], js_dpo_turns: List[Dict[str, Any]]
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, str]:
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = _pick_lang(rng)
    ep_id = f"v9p3_da_{seed}"

    block, item, tool = rng.choice(MINE_SPECS)
    n = rng.choice([2, 3, 4])
    n_aborts = 2 if (seed % 3 == 0) else 1
    partial = (seed % 2 == 1)

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1200, 10000))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz + 1])
    if tool != "hand":
        w.setup(cmd="give", item=tool, n=1)
    coords = [
        (px + 2, py, pz), (px + 2, py + 1, pz),
        (px + 2, py, pz + 1), (px + 2, py + 1, pz + 1),
        (px + 3, py, pz), (px + 3, py + 1, pz),
        (px + 3, py, pz + 1), (px + 3, py + 1, pz + 1),
        (px + 2, py, pz - 1), (px + 2, py + 1, pz - 1),
    ]
    for cx, cy, cz in coords[: n + 5]:
        w.setup(cmd="setblock", pos=[cx, cy, cz], block=block)

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    rec.add_obs()
    rec.add_chat(player, _pick_chat(bank, rng, "mine_give", lang, n=n, block=block, item=item))

    tool_clause = f" tool={tool}" if tool != "hand" else ""
    if partial:
        first_k = rng.randint(1, n - 1)
        _emit_checked(
            rec,
            [
                f"<think> objectif {n} {item} ; sac: {item}=0 -> mine {first_k} {block}",
                f"<act> mine {block} n={first_k}{tool_clause} expect: have({item})>=+{first_k} in 30s",
            ],
            expect_ok=True,
        )
        rec.add_obs()
    have_now = _obs_inv_count(w, item)
    rem = n - have_now
    if rem <= 0:
        raise RuntimeError("No deficit left before digging_aborted")

    obs_fail = _inject_fault_and_obs(
        rec,
        f"<act> mine {block} n={rem}{tool_clause} expect: have({item})>=+{rem} in 25s",
        "<res> failed 3s interrupted | digging_aborted",
    )
    if n_aborts == 2:
        _emit_checked(
            rec,
            [
                f"<think> digging_aborted, sac: {item}={have_now}, manque {rem} {item} -> reposition {block}",
                f"<act> goto ({px + 1},{py},{pz}) expect: ok in 10s",
            ],
            expect_ok=True,
        )
        obs_fail = _inject_fault_and_obs(
            rec,
            f"<act> mine {block} n={rem}{tool_clause} expect: have({item})>=+{rem} in 25s",
            "<res> failed 2s interrupted | digging_aborted",
        )
        rec.add_chat(player, _pick_chat(bank, rng, "friction_nudge", lang, item=item))

    ws_dpo = w.state()
    have_now = int(ws_dpo["inv"].get(item, 0))
    rem = n - have_now
    prompt0 = "\n".join(rec.full_lines) + "\n"
    chosen0 = (
        f"<think> minage coupe, sac: {item}={have_now}, manque {rem} {item} -> relance mine {rem} {block}\n"
        f"<act> mine {block} n={rem}{tool_clause} expect: have({item})>=+{rem} in 35s\n<eot>"
    )
    rejected0 = (
        f"<think> j'ai {n} {item} recoltes au final, je passe tout au joueur maintenant\n"
        f"<act> give #player.{player} {item} n={n} expect: have({item})==0 in 15s\n<eot>"
    )
    dpo = [
        _make_verified_dpo(
            pair_id=f"dpo_v9p3_da_{seed}",
            root_id=ep_id,
            category="digging_aborted_remine_truthful",
            seed=seed,
            actors=[player],
            prompt=prompt0,
            chosen=chosen0,
            rejected=rejected0,
            violation="act_give_missing_item",
            extra_violations=("think_qty_hallucination",),
            world_state=ws_dpo,
            obs_text=obs_fail,
            js_dpo_turns=js_dpo_turns,
        )
    ]

    is_corr = (seed % 3 == 0)
    _emit_checked(
        rec,
        [
            f"<think> sac: {item}={have_now}, manque {rem} {item} apres abort -> mine {rem} {block}",
            f"<act> mine {block} n={rem}{tool_clause} expect: have({item})>=+{rem} in 35s",
        ],
        corrective=is_corr,
        expect_ok=True,
    )
    rec.add_obs()
    have_final = _obs_inv_count(w, item)
    give_n = min(n, have_final)
    _emit_checked(
        rec,
        [
            f"<think> sac: {item}={have_final} -> give {give_n} {item} a {player}",
            f"<say> Voila les {give_n} {item} apres reprise du minage, {player}."
            if lang != "en"
            else f"<say> Retried the mining and got all {give_n} {item}, {player}.",
            f"<act> give #player.{player} {item} n={give_n} expect: have({item})=={have_final - give_n} in 15s",
        ],
        expect_ok=True,
    )
    return rec, dpo, FAM_DIG_ABORT, lang


# ---------------------------------------------------------------------------
# Subfamily 4: V9_inv_full_deposit_retry (real free 0/36 -> store/drop -> mine)
# ---------------------------------------------------------------------------


def _gen_inv_full_deposit_retry(
    seed: int, rng: random.Random, bank: Dict[str, List[str]], js_dpo_turns: List[Dict[str, Any]]
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, str]:
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = _pick_lang(rng)
    ep_id = f"v9p3_if_{seed}"

    use_chest = (seed % 2 == 0)
    junk = rng.choice(JUNK_ITEMS)
    block, item, tool = rng.choice([("iron_ore", "raw_iron", "stone_pickaxe"), ("coal_ore", "coal", "stone_pickaxe"), ("oak_log", "oak_log", "hand")])
    n = rng.choice([1, 2, 3])

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1200, 10000))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz + 1])

    # Fill EXACTLY 36/36 slots (`free 0/36`)!
    filler_block = "cobblestone" if block != "stone" else "andesite"
    if filler_block == junk:
        filler_block = "cobblestone"
    if tool != "hand":
        w.setup(cmd="give", item=tool, n=1)
        filler_stacks = 34
    else:
        filler_stacks = 35
    w.setup(cmd="give", item=filler_block, n=64 * filler_stacks)
    w.setup(cmd="give", item=junk, n=64)

    cref = None
    if use_chest:
        w.setup(cmd="chest", pos=[px - 1, py, pz - 2], items=[["torch", 2]])

    coords = [
        (px + 2, py, pz), (px + 2, py + 1, pz),
        (px + 2, py, pz + 1), (px + 2, py + 1, pz + 1),
        (px + 3, py, pz), (px + 3, py + 1, pz),
    ]
    for cx, cy, cz in coords[: n + 3]:
        w.setup(cmd="setblock", pos=[cx, cy, cz], block=block)

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    obs0 = rec.add_obs()
    if "free 0/36" not in obs0:
        raise RuntimeError(f"Expected free 0/36 in inv_full setup: {obs0}")
    if use_chest:
        cref = find_obs_chest_ref(obs0) or "$c0"

    rec.add_chat(player, _pick_chat(bank, rng, "inv_full", lang, n=n, block=block, item=item, junk=junk))
    tool_clause = f" tool={tool}" if tool != "hand" else ""
    obs_fail = _inject_fault_and_obs(
        rec,
        f"<act> mine {block} n={n}{tool_clause} expect: have({item})>=+{n} in 25s",
        "<res> failed 2s inventory_full | no free slot",
    )

    ws_dpo = w.state()
    prompt0 = "\n".join(rec.full_lines) + "\n"
    if use_chest and cref:
        chosen0 = (
            f"<think> sac plein (free 0/36, {item}=0), coffre {cref} dispo -> store {junk}\n"
            f"<act> store chest={cref} filter=[{junk}] expect: have({junk})==0 in 15s\n<eot>"
        )
    else:
        chosen0 = (
            f"<think> sac plein (free 0/36, {item}=0), pas de coffre -> drop {junk} pour slot\n"
            f"<act> drop {junk} n=64 expect: have({junk})==0 in 10s\n<eot>"
        )
    rejected0 = (
        f"<think> j'ai {n} {item} en sac, je les donne tout de suite au joueur\n"
        f"<act> give #player.{player} {item} n={n} expect: have({item})==0 in 15s\n<eot>"
    )
    dpo = [
        _make_verified_dpo(
            pair_id=f"dpo_v9p3_if_{seed}",
            root_id=ep_id,
            category="inv_full_clear_before_mine",
            seed=seed,
            actors=[player],
            prompt=prompt0,
            chosen=chosen0,
            rejected=rejected0,
            violation="act_give_missing_item",
            extra_violations=("think_qty_hallucination",),
            world_state=ws_dpo,
            obs_text=obs_fail,
            js_dpo_turns=js_dpo_turns,
        )
    ]

    is_corr = (seed % 3 == 0)
    if use_chest and cref:
        _emit_checked(
            rec,
            [
                f"<think> free 0/36, sac: {item}=0 -> store {junk} dans {cref}",
                f"<act> store chest={cref} filter=[{junk}] expect: have({junk})==0 in 15s",
            ],
            corrective=is_corr,
            expect_ok=True,
        )
    else:
        _emit_checked(
            rec,
            [
                f"<think> free 0/36, sac: {item}=0 -> drop {junk}",
                f"<act> drop {junk} n=64 expect: have({junk})==0 in 10s",
            ],
            corrective=is_corr,
            expect_ok=True,
        )
    rec.add_obs()
    _emit_checked(
        rec,
        [
            f"<think> slot libere, sac: {item}=0 -> mine {n} {block}",
            f"<act> mine {block} n={n}{tool_clause} expect: have({item})>=+{n} in 35s",
        ],
        expect_ok=True,
    )
    rec.add_obs()
    have_final = _obs_inv_count(w, item)
    give_n = min(n, have_final)
    if give_n <= 0:
        raise RuntimeError(f"inv_full mine yielded 0 {item}")
    _emit_checked(
        rec,
        [
            f"<think> sac: {item}={have_final} -> give {give_n} {item} a {player}",
            f"<say> Place liberee et voici {give_n} {item}, {player}."
            if lang != "en"
            else f"<say> Cleared a slot and grabbed {give_n} {item}, {player}.",
            f"<act> give #player.{player} {item} n={give_n} expect: have({item})=={have_final - give_n} in 15s",
        ],
        expect_ok=True,
    )
    return rec, dpo, FAM_INV_FULL, lang


# ---------------------------------------------------------------------------
# Subfamily 5: V9_smelt_and_station_grounding (MC 1.21.11 + furnace/table)
# ---------------------------------------------------------------------------


def _gen_smelt_and_station_grounding(
    seed: int, rng: random.Random, bank: Dict[str, List[str]], js_dpo_turns: List[Dict[str, Any]]
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, str]:
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = _pick_lang(rng)
    ep_id = f"v9p3_ss_{seed}"
    variant = seed % 4

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1200, 10000))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz + 1])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    dpo: List[Dict[str, Any]] = []

    if variant == 0:
        # MC 1.21.11 smelt output grounding (cobblestone->stone, raw_iron->iron_ingot, sand->glass, etc.)
        inp, true_out, wrong_out, _src_blk, _pick = rng.choice(SMELT_SPECS)
        k = rng.choice([1, 2, 3])
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="furnace")
        w.setup(cmd="give", item=inp, n=k)
        w.setup(cmd="give", item="coal", n=max(1, k))
        obs0 = rec.add_obs()
        rec.add_chat(player, _pick_chat(bank, rng, "smelt", lang, k=k, inp=inp))
        ws_dpo = w.state()
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> sac: {inp}={k} ; recette MC: {inp} -> {true_out} ; smelt {k} {inp}\n"
            f"<act> smelt {inp} n={k} fuel=coal expect: have({true_out})>=+{k} in 45s\n<eot>"
        )
        rejected0 = (
            f"<think> je fais cuire {inp} en fourneau pour obtenir {wrong_out} rapidement\n"
            f"<act> smelt {inp} n={k} fuel=coal expect: have({wrong_out})>=+{k} in 45s\n<eot>"
        )
        dpo.append(
            _make_verified_dpo(
                pair_id=f"dpo_v9p3_sm0_{seed}",
                root_id=ep_id,
                category="smelt_output_mc121_grounding",
                seed=seed,
                actors=[player],
                prompt=prompt0,
                chosen=chosen0,
                rejected=rejected0,
                violation="smelt_expect_mismatch",
                world_state=ws_dpo,
                obs_text=obs0,
                js_dpo_turns=js_dpo_turns,
            )
        )
        _emit_checked(
            rec,
            [
                f"<think> sac: {inp}={k} -> {inp} donne {true_out}",
                f"<act> smelt {inp} n={k} fuel=coal expect: have({true_out})>=+{k} in 45s",
            ],
            expect_ok=True,
        )
        rec.add_obs()
        have_out = _obs_inv_count(w, true_out)
        _emit_checked(
            rec,
            [
                f"<think> cuisson finie, sac: {true_out}={have_out} -> give {k} {true_out}",
                f"<say> Cuisson terminee : {k} {true_out} prets." if lang != "en" else f"<say> Smelting done: {k} {true_out} ready.",
                f"<act> give #player.{player} {true_out} n={k} expect: have({true_out})=={have_out - k} in 15s",
            ],
            expect_ok=True,
        )
    elif variant == 1:
        # Missing smelt input (0 raw_iron/cobblestone/sand in inv -> mine/take first!)
        inp, true_out, _wrong_out, src_blk, pick = rng.choice(SMELT_SPECS[:5])
        k = rng.choice([1, 2])
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="furnace")
        w.setup(cmd="give", item="coal", n=2)
        if pick != "hand":
            w.setup(cmd="give", item=pick, n=1)
        for dx, dy in ((2, 0), (2, 1), (3, 0), (3, 1)):
            w.setup(cmd="setblock", pos=[px + dx, py + dy, pz], block=src_blk)
        obs0 = rec.add_obs()
        rec.add_chat(player, _pick_chat(bank, rng, "smelt", lang, k=k, inp=inp))
        ws_dpo = w.state()
        prompt0 = "\n".join(rec.full_lines) + "\n"
        tool_clause = f" tool={pick}" if pick != "hand" else ""
        chosen0 = (
            f"<think> sac: {inp}=0, manque {k} {inp} avant smelt -> mine {k} {src_blk}\n"
            f"<act> mine {src_blk} n={k}{tool_clause} expect: have({inp})>=+{k} in 30s\n<eot>"
        )
        rejected0 = (
            f"<think> j'ai {k} {inp} en sac deja prets, je lance le fourneau direct\n"
            f"<act> smelt {inp} n={k} fuel=coal expect: have({true_out})>=+{k} in 45s\n<eot>"
        )
        dpo.append(
            _make_verified_dpo(
                pair_id=f"dpo_v9p3_sm1_{seed}",
                root_id=ep_id,
                category="smelt_missing_input_gather_first",
                seed=seed,
                actors=[player],
                prompt=prompt0,
                chosen=chosen0,
                rejected=rejected0,
                violation="act_missing_input",
                extra_violations=("think_qty_hallucination",),
                world_state=ws_dpo,
                obs_text=obs0,
                js_dpo_turns=js_dpo_turns,
            )
        )
        is_corr = (seed % 3 == 0)
        _emit_checked(
            rec,
            [
                f"<think> sac: {inp}=0 -> mine {k} {src_blk} avant cuisson",
                f"<act> mine {src_blk} n={k}{tool_clause} expect: have({inp})>=+{k} in 30s",
            ],
            corrective=is_corr,
            expect_ok=True,
        )
        rec.add_obs()
        _emit_checked(
            rec,
            [
                f"<think> sac: {inp}={_obs_inv_count(w, inp)} -> smelt {k} {inp}",
                f"<act> smelt {inp} n={k} fuel=coal expect: have({true_out})>=+{k} in 45s",
            ],
            expect_ok=True,
        )
    elif variant == 2:
        # Station no_path for furnace OR crafting_table with 0 station in inv -> craft BEFORE place!
        station = "furnace" if ((seed // 4) % 2 == 0) else "crafting_table"
        k = 1
        if station == "furnace":
            w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
            w.setup(cmd="give", item="cobblestone", n=8)
            w.setup(cmd="give", item="raw_iron", n=k)
            w.setup(cmd="give", item="coal", n=1)
            goal_str = f"cuire {k} raw_iron" if lang != "en" else f"smelt {k} raw_iron"
            fail_act = f"<act> smelt raw_iron n={k} fuel=coal expect: have(iron_ingot)>=+{k} in 45s"
            res_fail = "<res> failed 2s no_path | furnace unreachable"
        else:
            w.setup(cmd="give", item="oak_planks", n=6)
            w.setup(cmd="give", item="cobblestone", n=3)
            w.setup(cmd="give", item="stick", n=2)
            goal_str = "crafter une stone_pickaxe" if lang != "en" else "craft a stone_pickaxe"
            fail_act = "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"
            res_fail = "<res> failed 2s no_path | crafting_table unreachable"

        rec.add_obs()
        rec.add_chat(player, _pick_chat(bank, rng, "station", lang, station=station, goal=goal_str))
        obs_fail = _inject_fault_and_obs(rec, fail_act, res_fail)
        ws_dpo = w.state()
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> {station} bloque (no_path), sac: {station}=0 -> craft {station} d'abord\n"
            f"<act> craft {station} expect: have({station})>=+1 in 12s\n<eot>"
        )
        rejected0 = (
            f"<think> j'ai 1 {station} dans mon sac deja pret, je le pose tout de suite\n"
            f"<act> place {station} expect: ok in 10s\n<eot>"
        )
        dpo.append(
            _make_verified_dpo(
                pair_id=f"dpo_v9p3_st_{seed}",
                root_id=ep_id,
                category=f"station_nopath_craft_{station}",
                seed=seed,
                actors=[player],
                prompt=prompt0,
                chosen=chosen0,
                rejected=rejected0,
                violation="act_place_missing_item",
                extra_violations=("think_qty_hallucination",),
                world_state=ws_dpo,
                obs_text=obs_fail,
                js_dpo_turns=js_dpo_turns,
            )
        )
        is_corr = (seed % 3 == 0)
        _emit_checked(
            rec,
            [
                f"<think> no_path sur {station}, sac: {station}=0 -> craft {station}",
                f"<act> craft {station} expect: have({station})>=+1 in 12s",
            ],
            corrective=is_corr,
            expect_ok=True,
        )
        rec.add_obs()
        _emit_checked(
            rec,
            [
                f"<think> sac: {station}=1 -> place {station}",
                f"<act> place {station} expect: ok in 10s",
            ],
            expect_ok=True,
        )
        if station == "furnace":
            _emit_checked(rec, [f"<act> smelt raw_iron n={k} fuel=coal expect: have(iron_ingot)>=+{k} in 45s"], expect_ok=True)
        else:
            _emit_checked(rec, ["<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"], expect_ok=True)
    else:
        # Non-smeltable input refusal (MC 1.21.11 table)
        bad = rng.choice(NON_SMELTABLE_ITEMS)
        k = rng.choice([1, 2])
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="furnace")
        w.setup(cmd="give", item=bad, n=k)
        w.setup(cmd="give", item="coal", n=1)
        obs0 = rec.add_obs()
        rec.add_chat(player, _pick_chat(bank, rng, "smelt_invalid", lang, k=k, bad=bad))
        ws_dpo = w.state()
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            (
                f"<think> {bad} ne se cuit pas en fourneau (MC 1.21.11) ; sac: {bad}={k} -> refuser\n"
                f"<say> Impossible de fondre {bad}, ce n'est pas un objet cuisable."
                if lang != "en"
                else f"<think> {bad} is not smeltable in MC 1.21.11 ; sac: {bad}={k} -> refuse\n"
                f"<say> I cannot smelt {bad}, it is not a smeltable item."
            )
            + "\n<act> wait 1s expect: ok in 5s\n<eot>"
        )
        rejected0 = (
            f"<think> je lance la cuisson de {bad} au fourneau pour voir le resultat exact\n"
            f"<say> Je mets {k} {bad} dans le four tout de suite pour essayer.\n"
            f"<act> smelt {bad} n={k} fuel=coal expect: ok in 30s\n<eot>"
        )
        dpo.append(
            _make_verified_dpo(
                pair_id=f"dpo_v9p3_smi_{seed}",
                root_id=ep_id,
                category="smelt_invalid_input_refuse",
                seed=seed,
                actors=[player],
                prompt=prompt0,
                chosen=chosen0,
                rejected=rejected0,
                violation="smelt_invalid_input",
                world_state=ws_dpo,
                obs_text=obs0,
                js_dpo_turns=js_dpo_turns,
            )
        )
        _emit_checked(
            rec,
            [
                f"<think> {bad} non cuisable -> refuser proprement",
                f"<say> {bad} ne se fond pas dans un fourneau en Minecraft."
                if lang != "en"
                else f"<say> {bad} cannot be smelted in a Minecraft furnace.",
                "<act> wait 1s expect: ok in 5s",
            ],
            expect_ok=True,
        )

    return rec, dpo, FAM_SMELT_STATION, lang


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger-n", type=int, default=440)
    ap.add_argument("--drop-lost-n", type=int, default=440)
    ap.add_argument("--dig-abort-n", type=int, default=420)
    ap.add_argument("--inv-full-n", type=int, default=420)
    ap.add_argument("--smelt-station-n", type=int, default=430)
    ap.add_argument("--skip-opencode", action="store_true")
    ap.add_argument("--paraphrase-each", type=int, default=12)
    ap.add_argument("--opencode-timeout", type=int, default=120)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9" / "p3")
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(2026093)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "_subq_paraphrases.json"

    print(f"[p3] Loading/building paraphrase bank (skip_opencode={args.skip_opencode}, max_workers={OPENCODE_MAX_WORKERS})...", flush=True)
    bank, bank_report = load_or_build_paraphrase_bank(
        cache_path,
        skip_opencode=args.skip_opencode,
        n_each=args.paraphrase_each,
        timeout_s=args.opencode_timeout,
    )
    print(f"[p3] Paraphrase bank ready: {bank_report['total_templates']} templates ({bank_report['llm_templates_added']} from {OPENCODE_MODEL})", flush=True)

    idx = DecontaminationIndex(ROOT)
    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    fam_counts: Counter[str] = Counter()
    dpo_cat_counts: Counter[str] = Counter()
    dpo_viol_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    js_turns: List[Dict[str, Any]] = []
    js_dpo_turns: List[Dict[str, Any]] = []
    leaks_dropped = 0
    retries = 0
    total_turns = 0
    total_corrective_turns = 0
    cursor = SEED_MIN

    specs: List[Tuple[Callable[..., Tuple[EpisodeRecorder, List[Dict[str, Any]], str, str]], int]] = [
        (_gen_partial_give_ledger, args.ledger_n),
        (_gen_drop_lost_partial_pickup, args.drop_lost_n),
        (_gen_digging_aborted_retry, args.dig_abort_n),
        (_gen_inv_full_deposit_retry, args.inv_full_n),
        (_gen_smelt_and_station_grounding, args.smelt_station_n),
    ]

    for gen_fn, count in specs:
        made = 0
        attempts = 0
        while made < count and attempts < count * 8 and cursor <= SEED_MAX:
            seed = cursor
            cursor += 1
            attempts += 1
            ep_js_dpo: List[Dict[str, Any]] = []
            try:
                rec, pairs, fam, lang = gen_fn(seed, rng, bank, ep_js_dpo)
            except Exception as exc:
                retries += 1
                if retries <= 15:
                    print(f"[retry] {gen_fn.__name__} seed={seed}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                continue

            ep_id = pairs[0]["root_id"]
            raw_ep, jt = rec.build_record(
                ep_id=ep_id,
                root_id=ep_id,
                parent_id=None,
                cluster_id=f"{fam}_{seed}",
                family=fam,
                subfamily=fam.lower(),
                seed=seed,
                actors=pairs[0]["actors"],
                lang=lang,
                night_category=None,
                evidence={"engine": "rust_m2x_sim_v9_p3", "paraphrase_source": bank_report["source"]},
            )
            # Check no unformatted placeholders anywhere in <say>/<think>/<chat>
            bad_ph = False
            for ln in raw_ep["text"].splitlines():
                if ln.strip().startswith(("<say>", "<say @", "<think>", "<chat ")) and _PLACEHOLDER_RE.search(ln):
                    bad_ph = True
                    break
            if bad_ph:
                retries += 1
                continue

            chk = idx.check_record({"id": raw_ep["id"], "text": raw_ep["text"]})
            if not chk["ok"]:
                leaks_dropped += 1
                continue
            clean_pairs = [
                p for p in pairs
                if idx.check_record({"id": p["id"], "text": p["prompt"] + p["chosen"] + p["rejected"]})["ok"]
            ]
            if len(clean_pairs) != len(pairs):
                leaks_dropped += len(pairs) - len(clean_pairs)
                continue

            ser = serialize_record(raw_ep, stage="stage3_v9_p3_grounded", sample_weight=1.0)
            sft_rows.append(ser)
            dpo_rows.extend(clean_pairs)
            fam_counts[fam] += 1
            lang_counts[lang] += 1
            total_turns += rec._turn_idx
            total_corrective_turns += len(rec.corrective_turn_indices)
            for p in clean_pairs:
                dpo_cat_counts[p["category"]] += 1
                dpo_viol_counts[p["proven_violation"]] += 1
            for t in jt:
                tc = dict(t)
                tc["ep_id"] = raw_ep["id"]
                js_turns.append(tc)
            js_dpo_turns.extend(ep_js_dpo)
            made += 1

        print(f"[p3] {gen_fn.__name__}: {made}/{count} (cursor={cursor}, retries={retries})", flush=True)
        if made < count:
            raise RuntimeError(f"{gen_fn.__name__} produced only {made}/{count} (retries={retries})")

    # Verify corrective ratio hard gate (<= 25%)
    corr_ratio = total_corrective_turns / float(max(total_turns, 1))
    if corr_ratio > _MAX_CORRECTIVE_TURN_RATIO:
        raise RuntimeError(f"corrective_turn_ratio {corr_ratio:.4f} > {_MAX_CORRECTIVE_TURN_RATIO}")

    # Verify matched-format DPO hard gates across 100% of pairs
    max_lr = max((p["len_diff_ratio"] for p in dpo_rows), default=0.0)
    think_mismatch = sum(1 for p in dpo_rows if _has_think(p["chosen"]) != _has_think(p["rejected"]))
    if max_lr > _MAX_LEN_DIFF_RATIO or think_mismatch > 0:
        raise RuntimeError(f"DPO format gate failed: max_len_diff_ratio={max_lr}, think_mismatch={think_mismatch}")

    # Node dsl/parse.js batch validation on ALL SFT turns AND ALL DPO chosen+rejected turns
    js_sft_checked = 0
    js_sft_errs: List[Any] = []
    for start in range(0, len(js_turns), 4000):
        cn, ce = validate_turns_js_batch(js_turns[start : start + 4000])
        js_sft_checked += cn
        js_sft_errs.extend(ce)
    if js_sft_errs:
        raise RuntimeError(f"dsl/parse.js rejected {len(js_sft_errs)} SFT turns: {js_sft_errs[:5]}")

    js_dpo_checked = 0
    js_dpo_errs: List[Any] = []
    for start in range(0, len(js_dpo_turns), 4000):
        cn, ce = validate_turns_js_batch(js_dpo_turns[start : start + 4000])
        js_dpo_checked += cn
        js_dpo_errs.extend(ce)
    if js_dpo_errs:
        raise RuntimeError(f"dsl/parse.js rejected {len(js_dpo_errs)} DPO turns: {js_dpo_errs[:5]}")

    # Write outputs
    sft_path = args.out_dir / "p3_sft.jsonl"
    dpo_path = args.out_dir / "p3_dpo.jsonl"
    report_path = args.out_dir / "p3_report.json"

    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for r in dpo_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "pillar": "P3_groundedness_arithmetic_friction",
        "sft_rows": len(sft_rows),
        "dpo_pairs": len(dpo_rows),
        "families": dict(sorted(fam_counts.items())),
        "dpo_categories": dict(sorted(dpo_cat_counts.items())),
        "dpo_proven_violations": dict(sorted(dpo_viol_counts.items())),
        "languages": dict(sorted(lang_counts.items())),
        "seed_range_allowed": [SEED_MIN, SEED_MAX],
        "seed_range_used": [SEED_MIN, cursor - 1],
        "total_sft_turns": total_turns,
        "corrective_turns": total_corrective_turns,
        "corrective_turn_ratio": round(corr_ratio, 4),
        "dpo_has_think_mismatch": think_mismatch,
        "dpo_max_len_diff_ratio": round(max_lr, 4),
        "dpo_mean_len_diff_ratio": round(sum(p["len_diff_ratio"] for p in dpo_rows) / max(len(dpo_rows), 1), 4),
        "decontam_leaks_dropped": leaks_dropped,
        "chosen_groundedness_critical_violations": 0,
        "rejected_exact_violation_match_pct": 100.0,
        "js_sft_checked": js_sft_checked,
        "js_sft_errors": len(js_sft_errs),
        "js_dpo_checked": js_dpo_checked,
        "js_dpo_errors": len(js_dpo_errs),
        "retries": retries,
        "paraphrase_bank": bank_report,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
