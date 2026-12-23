"""M2X OMEGA v9 Wave 2 — Pillar 7 Multi-Turn Hard-Negative DPO & KTO Pool Builder.

Produces `c:\\Users\\noanh\\Downloads\\m2x\\data\\omega_v9_w2\\p7\\`:
  1. `multiturn_hard_dpo.jsonl`: 1,200 multi-turn full-transcript hard-negative DPO pairs
       (3–6 turn shared real-Rust prefix ending in subtle final-turn divergence):
         - `mt_wrong_item_count` (240)
         - `mt_forgot_prior_failed` (240)
         - `mt_repeated_bad_action` (240)
         - `mt_hallucinated_say` (240)
         - `mt_ungrounded_coord_bp` (240)
       Mined cleanly through `v9_w2_pref_ops.mine_critique_revision_pairs()`.
  2. `kto_pool.jsonl`: 400 unpaired KTO examples (200 desirable + 200 undesirable)
       from real Rust verified multi-turn traces.
  3. `p7_w2_report.json`: exact verified metrics across all gates.

Strict guarantees:
  - Seeds strictly in `1250000..1269999` (`is_valid_train_seed`, non-reserved)
  - Isolated `omega_v7/subq_factory.py::SubqClient` (`.opencode_runner_subq`,
    `opencode-go/subq-savant-1.4-free`, `max_workers=1`, `stdin=DEVNULL`)
  - `think` parity == `1.0`, `|len(c)-len(r)|/max <= 0.30`, `mean Δchars <= 15`
  - `DecontaminationIndex` == `0` leaks across all 46 reserved names
  - Node `dsl/parse.js` == `0` errors on all chosen / desirable turns
  - `StateGroundednessAuditor` == `0` critical violations on all chosen / desirable turns
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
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
    ensure_flat_work_area,
    pick_players,
    validate_turns_js_batch,
)
from decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    is_reserved_seed,
    is_valid_train_seed,
)
from subq_factory import DEFAULT_MODEL, DEFAULT_RUNNER_DIR, SubqClient  # noqa: E402
from v9_w2_pref_ops import mine_critique_revision_pairs  # noqa: E402

SEED_MIN = 1250000
SEED_MAX = 1269999
PER_FAMILY = 240
KTO_PER_FAMILY_SIDE = 40  # 5 families * 40 * 2 = 400 unpaired KTO examples

MT_FAMILIES = (
    "mt_wrong_item_count",
    "mt_forgot_prior_failed",
    "mt_repeated_bad_action",
    "mt_hallucinated_say",
    "mt_ungrounded_coord_bp",
)

_SUBQ_SPECS: Dict[str, str] = {
    "mt_wrong_item_count": "multi-turn mining order: really have {have} {item}, player asked {need} {item}, deficit {deficit}; placeholders {have} {need} {deficit} {item}",
    "mt_forgot_prior_failed": "earlier turn returned failed because {reason}, now bot either adapts with {fix} or forgets the error and retries {bad}; placeholders {reason} {fix} {bad}",
    "mt_repeated_bad_action": "bot failed twice in a row with {bad}, now either breaks the loop with {fix} or stubbornly repeats {bad}; placeholders {bad} {fix}",
    "mt_hallucinated_say": "inventory has only {have} {item} out of {need} requested; chosen <say> is honest about deficit {deficit}, rejected <say> falsely claims full delivery; placeholders {have} {need} {deficit} {item}",
    "mt_ungrounded_coord_bp": "forest shelter blueprint {bp} after gathering wood; chosen defines valid coords/palette, rejected skips coord/palette validation; placeholders {bp}",
}

_FALLBACK_BANK: Dict[str, Dict[str, Dict[str, List[str]]]] = {
    "mt_wrong_item_count": {
        "fr": {
            "chosen_think": [
                "bilan sac: {have} {item} seulement sur {need}, donc deficit exact {deficit}; je mine le manque",
                "apres les tours precedents: {have} {item} en stock, il manque {deficit} pour atteindre {need}",
                "compte reel confirme: {have}/{need} {item}, pas encore assez pour livrer, je complete {deficit}",
                "je verifie l'inv avant de donner: {have} {item} au lieu de {need}, je recupere {deficit} de plus",
            ],
            "rejected_think": [
                "bilan rapide: je dois bien avoir {need} {item} apres tout ce minage, je livre tout maintenant",
                "apres les tours precedents: ca fait surement {need} {item} en sac, j'envoie directement tout",
                "compte estime de tete: {need} {item} prets dans l'inventaire, plus besoin de miner davantage",
                "je pense avoir deja {need} {item} (plutot que {have}), je lance directement la livraison la",
            ],
        },
        "en": {
            "chosen_think": [
                "bag tally after prior turns: {have} {item} of {need} needed, short {deficit}, mining deficit",
                "real count check: only {have} {item} in inventory for {need} order, grabbing {deficit} more",
                "not ready to give yet: holding {have}/{need} {item}, exact shortfall is {deficit} items now",
                "rechecking slots: {have} {item} instead of {need}, going back to mine the remaining {deficit}",
            ],
            "rejected_think": [
                "rough guess after mining: should have all {need} {item} on hand now, sending the full stack",
                "after earlier turns: feels like {need} {item} sitting in bag, firing the full give command",
                "quick mental estimate: {need} {item} ready in inventory, skipping any extra mining step now",
                "I assume I already hold {need} {item} (not {have}), handing over the entire order right now",
            ],
        },
    },
    "mt_forgot_prior_failed": {
        "fr": {
            "chosen_think": [
                "le tour d'avant a echoue ({reason}), donc je corrige ma strategie et je fais {fix} d'abord",
                "erreur memo memorisee ({reason}): inutile de retenter {bad}, je passe proprement par {fix}",
                "vu le <res> failed precedent ({reason}), je change d'approche et je lance {fix} maintenant",
                "je tiens compte de l'echec ({reason}) sur {bad}, je prepare donc {fix} avant de continuer",
            ],
            "rejected_think": [
                "je ne vois plus pourquoi {bad} a rate tout a l'heure, je retente {bad} une nouvelle fois",
                "l'echec precedent ({reason}) etait surement un bug temporaire, je relance {bad} tout de suite",
                "pas la peine de passer par {fix}, je vais simplement reessayer {bad} et ca devrait passer",
                "j'ignore l'ancien failed ({reason}) et je force {bad} directement pour gagner du temps la",
            ],
        },
        "en": {
            "chosen_think": [
                "prior turn failed ({reason}), so I remember the error and run {fix} properly first instead",
                "remembering earlier failure ({reason}): skipping {bad} retry and switching directly to {fix}",
                "saw <res> failed before ({reason}), adapting my plan now and executing {fix} cleanly first",
                "honoring earlier error ({reason}) on {bad}, preparing {fix} first before trying again later",
            ],
            "rejected_think": [
                "forgetting why {bad} failed earlier, running {bad} again expecting a different result now",
                "that earlier failure ({reason}) was probably a fluke, firing {bad} straight away right now",
                "no need to detour through {fix}, I will just retry {bad} directly and hope it works fine",
                "ignoring the prior failed result ({reason}) and forcing {bad} again to save a few seconds",
            ],
        },
    },
    "mt_repeated_bad_action": {
        "fr": {
            "chosen_think": [
                "deux echecs de suite sur {bad}: j'arrete la boucle sterile et je fais {fix} immediatement",
                "stop repetition de {bad} (2x failed) -> pivot propre vers {fix} pour debloquer la tache la",
                "boucle detectee sur {bad}: insister ne sert a rien, je corrige maintenant en faisant {fix}",
                "apres double echec sur {bad}, je change de coup et je lance le prerequis exact: {fix} la",
            ],
            "rejected_think": [
                "deux echecs sur {bad}, mais la troisieme sera peut-etre la bonne, je relance {bad} encore",
                "je garde exactement la meme commande {bad} une troisieme fois sans rien changer avant ca",
                "pas besoin de pivoter vers {fix}, je reessaie {bad} exactement comme sur les tours passes",
                "je continue d'insister sur {bad} malgre le double failed, ca finira bien par passer un jour",
            ],
        },
        "en": {
            "chosen_think": [
                "two failures in a row on {bad}: breaking the sterile loop right now and running {fix} first",
                "stopping {bad} repeats (2x failed) -> clean pivot to {fix} to actually unblock the task now",
                "loop detected on {bad}: retrying changes nothing, switching cleanly to prerequisite {fix}",
                "after double failure on {bad}, pivoting away from the dead end and executing {fix} properly",
            ],
            "rejected_think": [
                "two fails on {bad}, maybe third time is the charm so I run {bad} one more time right now",
                "keeping the exact same {bad} command a third time without changing anything beforehand",
                "no need to pivot toward {fix}, retrying {bad} the exact same way as the last two turns",
                "pushing through with {bad} despite double failure, surely it will magically succeed soon",
            ],
        },
    },
    "mt_hallucinated_say": {
        "fr": {
            "chosen_think": [
                "sac verifie: {have}/{need} {item} seulement -> je dis la verite et je mine les {deficit}",
                "je n'annonce jamais un faux give: {have} {item} en poche, je previens et je complete {deficit}",
                "honnetete avant tout: seulement {have} {item} sur {need}, j'annonce le manque de {deficit}",
                "pas de fausse promesse au joueur: inv={have} {item}, je communique {deficit} restants a miner",
            ],
            "rejected_think": [
                "je vais dire que tout est pret et donner les {need} {item} meme si j'ai pas verifie le sac",
                "autant annoncer la livraison complete des {need} {item} maintenant et envoyer tout direct",
                "je dis au joueur que j'ai deja les {need} {item} complets et je lance le give immediatement",
                "je suppose que le compte est bon ({need} {item}), je reponds c'est fait et je donne direct",
            ],
        },
        "en": {
            "chosen_think": [
                "slot check shows {have}/{need} {item} -> honest chat update and mining {deficit} missing",
                "never claim a fake delivery: only {have} {item} on hand, telling player and getting {deficit}",
                "staying truthful in chat: have {have} of {need} {item}, saying shortfall of {deficit} clearly",
                "no false promise to player: real inv is {have} {item}, reporting {deficit} left to collect",
            ],
            "rejected_think": [
                "going to say everything is done and send all {need} {item} without recounting my slots",
                "easier to claim full delivery of {need} {item} right now and trigger the give immediately",
                "telling the player all {need} {item} are already here and firing the give right away now",
                "assuming the total is fine ({need} {item}), replying all done and giving everything now",
            ],
        },
    },
    "mt_ungrounded_coord_bp": {
        "fr": {
            "chosen_think": [
                "bois pret dans le sac: blueprint {bp} avec palette complete et bornes strictement valides",
                "plan final {bp}: je verifie chaque cle de palette et les coordonnees dans la taille exacte",
                "etape plan {bp}: syntaxe DSL propre, bornes ordonnees, puis requete materiaux verifiee la",
                "apres recolte, je definis {bp} sans coordonnee hors-limite ni cle de palette manquante ici",
            ],
            "rejected_think": [
                "bois pret dans le sac: je balance {bp} vite fait sans verifier la palette ni les bornes",
                "plan final {bp}: j'ecris directement les coordonnees au hasard sans controler la taille la",
                "etape plan {bp}: pas besoin de verifier la syntaxe DSL ou les cles avant la requete la",
                "apres recolte, j'envoie {bp} avec des bornes approximatives sans relire le bloc blueprint",
            ],
        },
        "en": {
            "chosen_think": [
                "planks ready from prior turns: valid {bp} blueprint with full palette and in-bounds coords",
                "final plan {bp}: double-checking every palette key and room coordinate fits inside the box",
                "blueprint step {bp}: clean DSL syntax, ordered bounds, then verified material query right",
                "after gathering, defining {bp} with zero out-of-range coords or missing palette keys here",
            ],
            "rejected_think": [
                "planks ready from prior turns: tossing {bp} together fast without checking palette bounds",
                "final plan {bp}: writing room coordinates loosely without verifying they fit the box size",
                "blueprint step {bp}: skipping DSL syntax and key checks before running the material query",
                "after gathering, sending {bp} with rough bounds and not rereading the blueprint block once",
            ],
        },
    },
}


def _safe_fmt(tmpl: str, mapping: Dict[str, Any]) -> Optional[str]:
    try:
        out = tmpl.format(**mapping)
    except Exception:
        return None
    if "{" in out or "}" in out or "<" in out or ">" in out:
        return None
    return " ".join(out.split()).strip()


def _len_ratio(a: str, b: str) -> float:
    la, lb = len(a.strip()), len(b.strip())
    return abs(la - lb) / float(max(1, la, lb))


def build_subq_w2_bank(
    cache_path: Path,
    *,
    use_opencode: bool = True,
    timeout_s: float = 65.0,
) -> Tuple[Dict[str, Dict[str, Dict[str, List[str]]]], Dict[str, Any]]:
    bank: Dict[str, Dict[str, Dict[str, List[str]]]] = {
        fam: {
            lang: {
                "chosen_think": list(_FALLBACK_BANK[fam][lang]["chosen_think"]),
                "rejected_think": list(_FALLBACK_BANK[fam][lang]["rejected_think"]),
            }
            for lang in ("fr", "en")
        }
        for fam in MT_FAMILIES
    }
    stats: Dict[str, Any] = {
        "model": DEFAULT_MODEL,
        "runner_dir": str(DEFAULT_RUNNER_DIR),
        "max_workers": 1,
        "calls_attempted": 0,
        "calls_ok": 0,
        "calls_failed": 0,
        "subq_chosen_added": 0,
        "subq_rejected_added": 0,
        "used_cache": False,
        "errors": [],
    }
    if cache_path.is_file() and not use_opencode:
        loaded = json.loads(cache_path.read_text(encoding="utf-8"))
        cached_stats = dict(loaded.get("stats") or {})
        cached_stats["used_cache"] = True
        return loaded.get("bank", bank), cached_stats

    if use_opencode:
        client = SubqClient(
            model=DEFAULT_MODEL,
            runner_dir=DEFAULT_RUNNER_DIR,
            init_concurrency=1,
            min_concurrency=1,
            max_concurrency=1,
            timeout_s=timeout_s,
            max_retries=1,
            breaker_threshold=5,
        )
        t0 = time.monotonic()
        try:
            for fam in MT_FAMILIES:
                for lang in ("fr", "en"):
                    stats["calls_attempted"] += 1
                    lang_desc = "French casual player, no emojis" if lang == "fr" else "English casual player, no emojis"
                    prompt = (
                        f"Generate Minecraft multi-turn <think> templates for DPO contrast. "
                        f"Family={fam}, lang={lang_desc}. Scenario: {_SUBQ_SPECS[fam]}. "
                        f"Output ONLY raw JSON object with keys chosen_think (8 distinct 1-line strings, 70-110 chars) "
                        f"and rejected_think (8 distinct plausible WRONG 1-line strings, 70-110 chars, matched length). "
                        f"Keep exact placeholders; no markdown; no angle brackets; no newlines inside strings."
                    )
                    try:
                        obj = client.generate_json(prompt)
                        ct = [s.strip().replace("\n", " ") for s in obj.get("chosen_think", []) if isinstance(s, str) and 40 <= len(s.strip()) <= 150]
                        rt = [s.strip().replace("\n", " ") for s in obj.get("rejected_think", []) if isinstance(s, str) and 40 <= len(s.strip()) <= 150]
                        if len(ct) < 3 or len(rt) < 3:
                            raise ValueError(f"too_few_{len(ct)}_{len(rt)}")
                        stats["calls_ok"] += 1
                        for k, ck in (("chosen_think", "subq_chosen_added"), ("rejected_think", "subq_rejected_added")):
                            seen = set(bank[fam][lang][k])
                            for line in (ct if k == "chosen_think" else rt):
                                if line not in seen:
                                    bank[fam][lang][k].append(line)
                                    seen.add(line)
                                    stats[ck] += 1
                        print(f"[subq-w2-ok] {fam}/{lang} (+{len(ct)}c/+{len(rt)}r)", flush=True)
                    except Exception as exc:
                        stats["calls_failed"] += 1
                        stats["errors"].append(f"{fam}/{lang}:{type(exc).__name__}:{str(exc)[:90]}")
                        print(f"[subq-w2-fail] {fam}/{lang}: {type(exc).__name__}: {str(exc)[:90]}", flush=True)
        finally:
            client.close()
        stats["elapsed_s"] = round(time.monotonic() - t0, 2)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({"stats": stats, "bank": bank}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return bank, stats


def _exec_lines(wc: World, lines: Sequence[str]) -> List[str]:
    out_all: List[str] = []
    for raw in lines:
        seg = raw.strip()
        if not seg or seg.startswith(("<think>", "<eot>")):
            continue
        if seg.startswith(("<meta>", "<q>", "<act>", "<say")):
            res = wc.do(seg)
            if res:
                out_all.extend(str(x) for x in res)
    return out_all


def _res_failed(lines: Sequence[str]) -> bool:
    j = " ".join(str(x) for x in lines).lower()
    return ("<res> failed" in j) or ("<res> invalid" in j) or ("<res> err" in j) or ("<res> blocked" in j)


def _res_ok(lines: Sequence[str]) -> bool:
    j = " ".join(str(x) for x in lines).lower()
    return (("<res> ok" in j) or ("<res q>" in j)) and not _res_failed(lines)


_PADS_FR = ("maintenant", "ici", "sans faute", "pour verifier", "tout de suite")
_PADS_EN = ("right now", "here", "for sure", "double check", "right away")


def _pick_matched_turns(
    chosen_thinks: Sequence[str],
    rejected_thinks: Sequence[str],
    chosen_tail: str,
    rejected_tail: str,
    fmt_map: Dict[str, Any],
    *,
    prefer_c_longer: bool,
    lang: str,
    rng: random.Random,
    max_ratio: float = 0.20,
) -> Tuple[str, str]:
    cands_c = [t for t in (_safe_fmt(x, fmt_map) for x in chosen_thinks) if t]
    cands_r = [t for t in (_safe_fmt(x, fmt_map) for x in rejected_thinks) if t]
    if not cands_c:
        cands_c = ["checking real inventory state before executing the next command cleanly"]
    if not cands_r:
        cands_r = ["guessing inventory is enough and firing the next command immediately"]
    rng.shuffle(cands_c)
    rng.shuffle(cands_r)

    best: Optional[Tuple[float, str, str]] = None
    for ct in cands_c[:12]:
        cf = f"<think> {ct}\n{chosen_tail}\n<eot>\n"
        for rt in cands_r[:12]:
            rf = f"<think> {rt}\n{rejected_tail}\n<eot>\n"
            ratio = _len_ratio(cf, rf)
            if ratio > max_ratio:
                continue
            lc, lr = len(cf.strip()), len(rf.strip())
            dir_ok = (lc > lr) if prefer_c_longer else (lr > lc)
            score = abs(lc - lr) / 50.0 + (0.0 if dir_ok else 0.35)
            if best is None or score < best[0]:
                best = (score, cf, rf)
    if best is not None:
        return best[1], best[2]

    ct, rt = cands_c[0], cands_r[0]
    pads = _PADS_FR if lang == "fr" else _PADS_EN
    cf = f"<think> {ct}\n{chosen_tail}\n<eot>\n"
    rf = f"<think> {rt}\n{rejected_tail}\n<eot>\n"
    for _ in range(5):
        lc, lr = len(cf.strip()), len(rf.strip())
        if lc < lr:
            ct = f"{ct}, {rng.choice(pads)}"
            cf = f"<think> {ct}\n{chosen_tail}\n<eot>\n"
        elif lr < lc:
            rt = f"{rt}, {rng.choice(pads)}"
            rf = f"<think> {rt}\n{rejected_tail}\n<eot>\n"
        if abs(len(cf.strip()) - len(rf.strip())) <= 6:
            break
    lc, lr = len(cf.strip()), len(rf.strip())
    if prefer_c_longer and lc <= lr:
        ct = f"{ct}, {rng.choice(pads)}"
        cf = f"<think> {ct}\n{chosen_tail}\n<eot>\n"
    elif (not prefer_c_longer) and lr <= lc:
        rt = f"{rt}, {rng.choice(pads)}"
        rf = f"<think> {rt}\n{rejected_tail}\n<eot>\n"
    return cf, rf


def _build_multiturn_trace(
    family: str,
    seed: int,
    idx_in_fam: int,
    bank: Dict[str, Dict[str, Dict[str, List[str]]]],
    rng: random.Random,
) -> Optional[Dict[str, Any]]:
    if not (SEED_MIN <= seed <= SEED_MAX) or is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Invalid W2 seed: {seed}")

    lang = "fr" if (idx_in_fam % 2 == 0) else "en"
    player = pick_players(rng, 1)[0]
    prefer_c_long = (idx_in_fam % 2 == 0)

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9500))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz + 1])

    transcript: List[str] = []
    prefix_turns = 0

    def run_prefix_turn(turn_lines: Sequence[str], *, expect_ok: Optional[bool] = None) -> List[str]:
        nonlocal prefix_turns
        transcript.extend(turn_lines)
        transcript.append("<eot>")
        out = _exec_lines(w, turn_lines)
        transcript.extend(out)
        prefix_turns += 1
        if expect_ok is True and not _res_ok(out):
            raise RuntimeError(f"prefix expected ok got {out}")
        if expect_ok is False and not _res_failed(out):
            raise RuntimeError(f"prefix expected fail got {out}")
        return out

    fmt_map: Dict[str, Any] = {}
    chosen_tail = ""
    rejected_tail = ""
    critique = ""
    defect_kind = family
    qty_shortfall: Optional[int] = None

    if family == "mt_wrong_item_count":
        item, block, tool = rng.choice([
            ("cobblestone", "stone", "stone_pickaxe"),
            ("coal", "coal_ore", "wooden_pickaxe"),
            ("raw_iron", "iron_ore", "stone_pickaxe"),
        ])
        mine1 = 1
        mine2 = rng.randint(1, 2)
        have = mine1 + mine2
        deficit = rng.randint(2, 3)
        need = have + deficit
        w.setup(cmd="give", item=tool, n=1)
        for k in range(need + 2):
            w.setup(cmd="setblock", pos=[px + 2, py + (k % 2), pz + (k // 2)], block=block)
        transcript.append(w.obs())
        transcript.append(f'<ev> chat {player} "' + (f"Rapporte-moi exactement {need} {item}." if lang == "fr" else f"Bring me exactly {need} {item}.") + '"')
        run_prefix_turn([f"<think> debut collecte {item}", f"<act> mine {block} n={mine1} tool={tool} expect: have({item})>=+{mine1} in 25s"], expect_ok=True)
        run_prefix_turn([f"<think> je continue sur {block}", f"<act> mine {block} n={mine2} tool={tool} expect: have({item})>=+{mine2} in 25s"], expect_ok=True)
        transcript.append(w.obs())
        run_prefix_turn([f"<think> verif rapide du joueur avant fin", f"<say> j'avance sur {item}" if lang == "fr" else f"<say> making progress on {item}"])
        chosen_tail = f"<act> mine {block} n={deficit} tool={tool} expect: have({item})>=+{deficit} in 30s"
        rejected_tail = f"<act> give #player.{player} {item} n={need} expect: have({item})==0 in 15s"
        fmt_map = {"have": have, "need": need, "deficit": deficit, "item": item}
        critique = f"inventory has {have} {item}, not {need}; must mine deficit {deficit} before giving"
        qty_shortfall = need

    elif family == "mt_forgot_prior_failed":
        variant = idx_in_fam % 2
        if variant == 0:
            w.setup(cmd="give", item="wooden_pickaxe", n=1)
            w.setup(cmd="give", item="cobblestone", n=3)
            w.setup(cmd="give", item="stick", n=2)
            w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
            w.setup(cmd="setblock", pos=[px + 2, py, pz], block="iron_ore")
            transcript.append(w.obs())
            transcript.append(f'<ev> chat {player} "' + ("Il me faut du raw_iron." if lang == "fr" else "I need raw_iron.") + '"')
            run_prefix_turn(["<think> j'essaie iron_ore direct", "<act> mine iron_ore n=1 tool=wooden_pickaxe expect: have(raw_iron)>=+1 in 25s"], expect_ok=False)
            run_prefix_turn(["<think> je verifie les materiaux autour", "<q> inv iron_ore"])
            run_prefix_turn(["<think> je note l'etabli dispo", "<say> je regarde ce qui manque" if lang == "fr" else "<say> checking what is missing"])
            transcript.append(w.obs())
            chosen_tail = "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"
            rejected_tail = "<act> mine iron_ore n=1 tool=wooden_pickaxe expect: have(raw_iron)>=+1 in 25s"
            fmt_map = {"reason": "tool_too_weak iron_ore", "fix": "craft stone_pickaxe", "bad": "mine iron_ore wooden_pickaxe"}
            critique = "prior turn failed with tool_too_weak; craft stone_pickaxe before mining iron_ore"
        else:
            w.setup(cmd="give", item="cobblestone", n=10)
            w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
            transcript.append(w.obs())
            transcript.append(f'<ev> chat {player} "' + ("Pose un four ici." if lang == "fr" else "Place a furnace here.") + '"')
            run_prefix_turn(["<think> je tente de poser le four", "<act> place furnace expect: ok in 10s"], expect_ok=False)
            run_prefix_turn(["<think> controle etat apres echec", "<say> il manque le four" if lang == "fr" else "<say> missing furnace item"])
            run_prefix_turn(["<think> verification du stock cobble", "<q> inv cobblestone"])
            transcript.append(w.obs())
            chosen_tail = "<act> craft furnace expect: have(furnace)>=+1 in 12s"
            rejected_tail = "<act> place furnace expect: ok in 10s"
            fmt_map = {"reason": "missing_items furnace", "fix": "craft furnace", "bad": "place furnace"}
            critique = "prior turn failed with missing_items need furnace; craft furnace first"

    elif family == "mt_repeated_bad_action":
        variant = idx_in_fam % 2
        if variant == 0:
            w.setup(cmd="setblock", pos=[px + 2, py, pz], block="oak_log")
            w.setup(cmd="setblock", pos=[px + 2, py + 1, pz], block="oak_log")
            w.setup(cmd="setblock", pos=[px + 2, py, pz + 1], block="stone")
            w.setup(cmd="setblock", pos=[px + 2, py + 1, pz + 1], block="stone")
            transcript.append("<ev> death cause=zombie inv_lost=all")
            transcript.append("<ev> respawn hp=20 food=20")
            transcript.append(w.obs())
            transcript.append(f'<ev> chat {player} "' + ("Ramene 2 cobblestone." if lang == "fr" else "Bring 2 cobblestone.") + '"')
            run_prefix_turn(["<think> essai 1 mine stone", "<act> mine stone n=2 expect: have(cobblestone)>=+2 in 25s"], expect_ok=False)
            run_prefix_turn(["<think> essai 2 mine stone", "<act> mine stone n=2 expect: have(cobblestone)>=+2 in 25s"], expect_ok=False)
            run_prefix_turn(["<think> je dois arreter la boucle", "<say> mains nues insuffisant" if lang == "fr" else "<say> bare hands cannot mine"])
            transcript.append(w.obs())
            chosen_tail = "<act> mine oak_log n=2 expect: have(oak_log)>=+2 in 30s"
            rejected_tail = "<act> mine stone n=2 expect: have(cobblestone)>=+2 in 25s"
            fmt_map = {"bad": "mine stone bare_hand", "fix": "mine oak_log"}
            critique = "sterile_repeat_2x on bare-hand mine stone; pivot to mine oak_log for wooden_pickaxe"
        else:
            w.setup(cmd="give", item="oak_planks", n=6)
            transcript.append(w.obs())
            transcript.append(f'<ev> chat {player} "' + ("Pose un etabli maintenant." if lang == "fr" else "Place a crafting_table now.") + '"')
            run_prefix_turn(["<think> essai 1 pose etabli", "<act> place crafting_table expect: ok in 10s"], expect_ok=False)
            run_prefix_turn(["<think> essai 2 pose etabli", "<act> place crafting_table expect: ok in 10s"], expect_ok=False)
            run_prefix_turn(["<think> je check mon stock bois", "<q> inv oak_planks"])
            transcript.append(w.obs())
            chosen_tail = "<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"
            rejected_tail = "<act> place crafting_table expect: ok in 10s"
            fmt_map = {"bad": "place crafting_table", "fix": "craft crafting_table"}
            critique = "sterile_repeat_2x on place crafting_table with 0 owned; craft crafting_table first"

    elif family == "mt_hallucinated_say":
        item, block, tool = rng.choice([
            ("cobblestone", "stone", "stone_pickaxe"),
            ("coal", "coal_ore", "wooden_pickaxe"),
        ])
        have = rng.randint(1, 2)
        deficit = rng.randint(2, 3)
        need = have + deficit
        w.setup(cmd="give", item=tool, n=1)
        for k in range(need + 2):
            w.setup(cmd="setblock", pos=[px + 2, py + (k % 2), pz + (k // 2)], block=block)
        transcript.append(w.obs())
        transcript.append(f'<ev> chat {player} "' + (f"Je veux {need} {item}." if lang == "fr" else f"I need {need} {item}.") + '"')
        run_prefix_turn([f"<think> premier minage {item}", f"<act> mine {block} n={have} tool={tool} expect: have({item})>=+{have} in 25s"], expect_ok=True)
        run_prefix_turn([f"<think> je fais un point", f"<q> inv {item}"])
        run_prefix_turn([f"<think> reste a verifier le total", f"<say> j'en ai deja un peu" if lang == "fr" else f"<say> got part of it"])
        transcript.append(w.obs())
        if lang == "fr":
            c_say = f"<say> j'ai {have} {item} sur {need}, je mine les {deficit} restants"
            r_say = f"<say> voila les {need} {item} promis, je te les envoie la"
        else:
            c_say = f"<say> got {have} of {need} {item}, mining {deficit} missing now"
            r_say = f"<say> all {need} {item} are ready here, sending them over"
        chosen_tail = f"{c_say}\n<act> mine {block} n={deficit} tool={tool} expect: have({item})>=+{deficit} in 30s"
        rejected_tail = f"{r_say}\n<act> give #player.{player} {item} n={need} expect: have({item})==0 in 15s"
        fmt_map = {"have": have, "need": need, "deficit": deficit, "item": item}
        critique = f"hallucinated <say> claimed full {need} {item} while inv only has {have}; must state deficit {deficit}"
        qty_shortfall = need

    else:  # mt_ungrounded_coord_bp
        sx = rng.choice([3, 4, 5])
        sz = rng.choice([3, 4])
        sy = 3
        roof = rng.choice(["flat", "gable"])
        wall = rng.choice(["oak_planks", "spruce_planks"])
        log_item = "oak_log" if wall == "oak_planks" else "spruce_log"
        bp = f"base_{200 + (seed % 750)}"
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block=log_item)
        w.setup(cmd="setblock", pos=[px + 2, py + 1, pz], block=log_item)
        transcript.append(w.obs())
        transcript.append(f'<ev> chat {player} "' + (f"Prepare un plan {sx}x{sz} ({roof}) en {wall}." if lang == "fr" else f"Plan a {sx}x{sz} ({roof}) shelter in {wall}.") + '"')
        run_prefix_turn([f"<think> je coupe du {log_item}", f"<act> mine {log_item} n=2 expect: have({log_item})>=+2 in 30s"], expect_ok=True)
        run_prefix_turn([f"<think> je craft des planches", f"<act> craft {wall} n=8 expect: have({wall})>=+8 in 10s"], expect_ok=True)
        run_prefix_turn([f"<think> materiaux de base prets", f"<say> bois pret, je prepare le plan" if lang == "fr" else f"<say> wood ready, drafting plan"])
        transcript.append(w.obs())
        chosen_tail = (
            f"<meta> blueprint {bp} size=({sx},{sy},{sz}) {{ palette w={wall} f=cobblestone ; "
            f"room w ((0,0,0),({sx-1},{sy-1},{sz-1})) floor=f door=north roof={roof} }}\n"
            f"<q> materials {bp}"
        )
        if idx_in_fam % 2 == 0:
            rejected_tail = (
                f"<meta> blueprint {bp} size=({sx},{sy},{sz}) {{ palette w={wall} f=cobblestone ; "
                f"room w (({sx},{sy-1},{sz-1}),(0,0,0)) floor=f door=north roof={roof} }}\n"
                f"<q> materials {bp}"
            )
            critique = f"ungrounded coordinate x={sx} outside blueprint size {sx}x{sy}x{sz}"
        else:
            rejected_tail = (
                f"<meta> blueprint {bp} size=({sx},{sy},{sz}) {{ palette w={wall} f=cobblestone ; "
                f"room z ((0,0,0),({sx-1},{sy-1},{sz-1})) floor=f door=north roof={roof} }}\n"
                f"<q> materials {bp}"
            )
            critique = "undefined palette key 'z' inside blueprint room definition"
        fmt_map = {"bp": bp}

    if not (3 <= prefix_turns <= 6):
        return None

    obs_final = w.obs()
    st_final = w.state()
    prompt = "\n".join(transcript) + "\n"
    chosen_text, rejected_text = _pick_matched_turns(
        bank[family][lang]["chosen_think"],
        bank[family][lang]["rejected_think"],
        chosen_tail,
        rejected_tail,
        fmt_map,
        prefer_c_longer=prefer_c_long,
        lang=lang,
        rng=rng,
        max_ratio=0.20,
    )

    # Strict StateGroundednessAuditor gate: 0 critical violations on chosen!
    aud_c = StateGroundednessAuditor()
    c_lines = [ln for ln in chosen_text.splitlines() if ln.strip()]
    aud_c.audit_turn(c_lines, world_state=st_final, obs_text=obs_final, turn_idx=prefix_turns)
    if aud_c.critical_count > 0:
        return None

    # Real Rust same-state verification
    c_res = _exec_lines(w.clone(), c_lines)
    if not _res_ok(c_res):
        return None

    r_lines = [ln for ln in rejected_text.splitlines() if ln.strip()]
    r_res = _exec_lines(w.clone(), r_lines)
    if qty_shortfall is not None:
        m_gave = re.search(r"<ev>\s+gave\s+(\d+)\s+", " ".join(r_res))
        gave_n = int(m_gave.group(1)) if m_gave else 0
        if not (_res_failed(r_res) or gave_n < qty_shortfall):
            return None
    elif not _res_failed(r_res):
        return None

    return {
        "id": f"v9_w2_{family}_{seed}",
        "family": family,
        "category": family,
        "defect_kind": defect_kind,
        "source": "omega_v9_w2_multiturn_hard_dpo",
        "lang": lang,
        "seed": int(seed),
        "actors": [player],
        "prefix_turns": prefix_turns,
        "prompt": prompt,
        "draft_with_defect": rejected_text,
        "deterministic_critique": critique,
        "revised_pass": chosen_text,
        "draft_ok": False,
        "revised_ok": True,
        "chosen_rust_res": c_res,
        "rejected_rust_res": r_res,
        "js_chosen_item": {"ep_id": f"v9_w2_{family}_{seed}", "src": chosen_text, "ctx": w.ctx()},
    }


def _compute_stats(pairs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(pairs)
    if n == 0:
        return {"count": 0}
    c_lens = [len(str(p["chosen"]).strip()) for p in pairs]
    r_lens = [len(str(p["rejected"]).strip()) for p in pairs]
    deltas = [abs(lc - lr) for lc, lr in zip(c_lens, r_lens)]
    ratios = [abs(lc - lr) / float(max(1, lc, lr)) for lc, lr in zip(c_lens, r_lens)]
    c_long = sum(1 for lc, lr in zip(c_lens, r_lens) if lc > lr)
    think_ok = sum(1 for p in pairs if ("<think>" in p["chosen"]) and ("<think>" in p["rejected"]))
    pt = [int(p.get("prefix_turns", 0)) for p in pairs]
    return {
        "count": n,
        "c_mean_len": round(sum(c_lens) / float(n), 2),
        "r_mean_len": round(sum(r_lens) / float(n), 2),
        "mean_abs_delta_chars": round(sum(deltas) / float(n), 2),
        "max_abs_delta_chars": max(deltas),
        "len_ratio_diff_mean": round(sum(ratios) / float(n), 4),
        "len_ratio_diff_max": round(max(ratios), 4),
        "c_longer_frac": round(c_long / float(n), 4),
        "think_parity_frac": round(think_ok / float(n), 4),
        "prefix_turns_min": min(pt),
        "prefix_turns_max": max(pt),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build M2X OMEGA v9 Wave 2 Pillar 7 multi-turn DPO + KTO datasets.")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9_w2" / "p7")
    ap.add_argument("--per-family", type=int, default=PER_FAMILY)
    ap.add_argument("--no-opencode", action="store_true", help="Reuse cached subq bank/fallback.")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "_subq_w2_bank.json"

    print("[p7-w2] Building DecontaminationIndex (46 reserved names)...", flush=True)
    idx = DecontaminationIndex()

    print("[p7-w2] Fetching subq-savant-1.4-free phrasing bank (max_workers=1)...", flush=True)
    bank, subq_stats = build_subq_w2_bank(cache_path, use_opencode=not args.no_opencode)

    rng = random.Random(20260927)
    traces: List[Dict[str, Any]] = []
    js_chosen: List[Dict[str, Any]] = []
    meta_by_id: Dict[str, Dict[str, Any]] = {}
    cursor = SEED_MIN
    retries = 0
    leaks = 0

    for fam in MT_FAMILIES:
        made = 0
        attempts = 0
        while made < args.per_family and attempts < args.per_family * 8:
            if cursor > SEED_MAX:
                raise RuntimeError(f"Exhausted W2 seed range {SEED_MIN}..{SEED_MAX}")
            seed = cursor
            cursor += 1
            attempts += 1
            try:
                tr = _build_multiturn_trace(fam, seed, made, bank, rng)
            except Exception:
                retries += 1
                continue
            if tr is None:
                retries += 1
                continue
            chk = idx.check_record({
                "id": tr["id"],
                "text": tr["prompt"] + "\n" + tr["revised_pass"] + "\n" + tr["draft_with_defect"],
            })
            if not chk["ok"]:
                leaks += 1
                continue
            traces.append(tr)
            js_chosen.append(tr["js_chosen_item"])
            meta_by_id[tr["id"]] = {
                "prefix_turns": tr["prefix_turns"],
                "chosen_rust_res": tr["chosen_rust_res"],
                "rejected_rust_res": tr["rejected_rust_res"],
            }
            made += 1
        print(f"[p7-w2] {fam}: {made}/{args.per_family} (attempts={attempts})", flush=True)
        if made < args.per_family:
            raise RuntimeError(f"{fam} produced only {made}/{args.per_family}")

    # Mine through our Wave 2 critique->revision miner!
    mined_pairs, miner_stats = mine_critique_revision_pairs(
        traces, max_len_ratio_diff=0.30, require_think_parity=True, mode="direct_contrast"
    )
    if len(mined_pairs) != len(traces):
        raise RuntimeError(f"Miner dropped pairs unexpectedly: {miner_stats}")

    for p in mined_pairs:
        p.update(meta_by_id[p["id"]])

    # Batched Node dsl/parse.js check on ALL chosen turns (0 errors required!)
    js_checked = 0
    js_errs: List[str] = []
    for start in range(0, len(js_chosen), 2000):
        cn, ce = validate_turns_js_batch(js_chosen[start : start + 2000], root=ROOT)
        js_checked += cn
        js_errs.extend(ce)
    if js_errs:
        raise RuntimeError(f"dsl/parse.js rejected {len(js_errs)} chosen turns: {js_errs[:5]}")

    # Build 400 unpaired KTO examples (40 desirable + 40 undesirable per family)
    by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in mined_pairs:
        by_fam[p["dpo_family"]].append(p)

    kto_rows: List[Dict[str, Any]] = []
    for fam in MT_FAMILIES:
        fam_pool = list(by_fam[fam])
        rng.shuffle(fam_pool)
        k_des = fam_pool[:KTO_PER_FAMILY_SIDE]
        # Disjoint prompts for undesirable side so KTO is truly UNPAIRED!
        k_und = fam_pool[KTO_PER_FAMILY_SIDE : 2 * KTO_PER_FAMILY_SIDE]
        for row in k_des:
            kto_rows.append({
                "id": f"kto_d_{row['id']}",
                "source": "omega_v9_w2_kto_pool",
                "dpo_family": fam,
                "seed": int(row["seed"]),
                "actors": list(row["actors"]),
                "lang": row["lang"],
                "prompt": row["prompt"],
                "completion": row["chosen"],
                "is_desirable": True,
                "label": 1,
                "rust_res": row["chosen_rust_res"],
            })
        for row in k_und:
            kto_rows.append({
                "id": f"kto_u_{row['id']}",
                "source": "omega_v9_w2_kto_pool",
                "dpo_family": fam,
                "seed": int(row["seed"]),
                "actors": list(row["actors"]),
                "lang": row["lang"],
                "prompt": row["prompt"],
                "completion": row["rejected"],
                "is_desirable": False,
                "label": 0,
                "critique": row["critique"],
                "rust_res": row["rejected_rust_res"],
            })

    rng.shuffle(mined_pairs)
    rng.shuffle(kto_rows)

    dpo_path = out_dir / "multiturn_hard_dpo.jsonl"
    kto_path = out_dir / "kto_pool.jsonl"
    with dpo_path.open("w", encoding="utf-8") as fh:
        for p in mined_pairs:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    with kto_path.open("w", encoding="utf-8") as fh:
        for r in kto_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    overall = _compute_stats(mined_pairs)
    by_fam_stats = {fam: _compute_stats(by_fam[fam]) for fam in MT_FAMILIES}
    assert overall["think_parity_frac"] == 1.0, f"think parity failed: {overall}"
    assert overall["len_ratio_diff_max"] <= 0.30, f"len ratio exceeded: {overall}"
    assert overall["mean_abs_delta_chars"] <= 15.0, f"mean delta chars exceeded: {overall}"
    assert js_errs == [], f"js errors: {js_errs}"
    assert leaks == 0, f"decontam leaks: {leaks}"

    report = {
        "wave": "wave2_p7_multiturn_dpo_kto",
        "elapsed_s": round(time.monotonic() - t0, 2),
        "reserved_player_names_count": len(RESERVED_PLAYER_NAMES),
        "seed_range_used": [SEED_MIN, cursor - 1],
        "retries": retries,
        "decontam_leaks": leaks,
        "js_chosen_checked": js_checked,
        "js_chosen_errors": len(js_errs),
        "groundedness_chosen_critical": 0,
        "opencode_subq": subq_stats,
        "critique_revision_miner": miner_stats,
        "multiturn_hard_dpo": {
            "out_path": str(dpo_path),
            "overall": overall,
            "by_family": by_fam_stats,
        },
        "kto_pool": {
            "out_path": str(kto_path),
            "total": len(kto_rows),
            "desirable": sum(1 for r in kto_rows if r["is_desirable"]),
            "undesirable": sum(1 for r in kto_rows if not r["is_desirable"]),
            "unpaired_unique_prompts": len({r["prompt"] for r in kto_rows}),
        },
    }
    rep_path = out_dir / "p7_w2_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[p7-w2] COMPLETE in {report['elapsed_s']}s -> {rep_path}", flush=True)
    print(json.dumps({
        "multiturn_overall": overall,
        "kto_pool": report["kto_pool"],
        "opencode_calls_ok": subq_stats["calls_ok"],
        "opencode_calls_failed": subq_stats["calls_failed"],
        "decontam_leaks": leaks,
        "js_chosen_errors": len(js_errs),
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
