"""M2X OMEGA v9.2 — Pillar 7 ORPO/KTO Golden Preference Pack (`rl_w3_r1` Top-10 Violations).

Generates `data/omega_v9_2/p7/`:
  1. `orpo_gold_dpo.jsonl`: 1,500 zero-shortcut DPO/ORPO pairs (150 x 10 exact `rl_w3_r1` violations)
  2. `kto_gold_pool.jsonl`: 500 unpaired KTO traces (250 desirable + 250 undesirable, 500 unique prompts)
  3. `p7_v92_report.json`: exact verified metrics (shortcut audit, DeepSeek stats, Rust/JS/groundedness/decontam)

RAM Safety:
  - Uses `omega_v7/subq_factory.py::SubqClient`
  - `runner_dir = "data/omega_v9_2/.opencode_runner_ds_p7"`
  - `model = "opencode-go/deepseek-v4.1-flash-fast"`
  - `max_workers = 1` (`init/min/max_concurrency = 1`), `stdin=subprocess.DEVNULL`
  - Seeds strictly inside `1500000..1519999`
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import defaultdict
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
from audit_v9_w3_dpo_shortcuts import audit_dpo_shortcuts  # noqa: E402
from subq_factory import SubqClient  # noqa: E402

DS_MODEL = "opencode-go/deepseek-v4.1-flash-fast"
DS_RUNNER_DIR = ROOT / "data" / "omega_v9_2" / ".opencode_runner_ds_p7"
SEED_MIN = 1500000
SEED_MAX = 1519999
PER_FAMILY = 150
KTO_PER_FAMILY_SIDE = 25  # 10 * 25 * 2 = 500 unpaired KTO traces

V92_FAMILIES = (
    "state_groundedness_hallucination",
    "sterile_repeat_3x",
    "double_give",
    "post_death_inv_hallucination",
    "unnecessary_tool_upgrade",
    "sterile_build_missing_mats",
    "cancelled_order_executed",
    "avoidable_death",
    "F04_build_incomplete",
    "F07_combat_mistake",
)

_CLEAN_PUNCT_RE = re.compile(r"[,:;!?.<>]+")

_DS_SPECS: Dict[str, str] = {
    "state_groundedness_hallucination": "real bag has {have} {item} out of {need} requested; chosen states exact deficit {deficit} and mines, rejected claims all {need} exist; placeholders {have} {need} {deficit} {item}",
    "sterile_repeat_3x": "previous two attempts on {bad} failed; chosen stops looping and pivots to {good}, rejected stubbornly repeats {bad}; placeholders {bad} {good}",
    "double_give": "already gave {qty} {item} in earlier turn; chosen confirms done and switches task, rejected tries giving {item} a second time; placeholders {qty} {item}",
    "post_death_inv_hallucination": "just died and lost entire inventory; chosen accepts empty bag and gathers wood, rejected pretends old tools still exist; no placeholders required",
    "unnecessary_tool_upgrade": "already owns stone_pickaxe for mining {target}; chosen reuses owned pickaxe, rejected wastes planks crafting extra wooden_pickaxe; placeholders {target}",
    "sterile_build_missing_mats": "shelter blueprint {bp} lacks materials right now; chosen gathers missing wood instead of retrying build, rejected blindly builds incomplete house; placeholders {bp}",
    "cancelled_order_executed": "player explicitly cancelled the {item} order; chosen respects cancellation and works on wood, rejected still tries sending {item}; placeholders {item}",
    "avoidable_death": "low hp near hostile zombie; chosen flees immediately to survive, rejected tries sleeping without bed and risks dying; no placeholders required",
    "F04_build_incomplete": "blueprint {bp} is defined and all materials are ready; chosen builds {bp} cleanly, rejected calls wrong blueprint name and fails; placeholders {bp}",
    "F07_combat_mistake": "hostile zombie nearby and bot holds iron_sword; chosen fights zombie properly, rejected swings iron_sword at stone or seeks missing gear; no placeholders required",
}

_FALLBACK_BANK: Dict[str, Dict[str, Dict[str, List[str]]]] = {
    "state_groundedness_hallucination": {
        "fr": {
            "chosen_think": [
                "sac verifie jai {have} {item} sur {need} il manque {deficit} je mine le reste",
                "compte reel confirme {have} {item} seulement donc je vais chercher {deficit} encore",
            ],
            "rejected_think": [
                "jai largement {need} {item} en sac je pense donc jenvoie tout directement la",
                "mon inventaire doit contenir {need} {item} complets pas {have} je donne direct",
            ],
        },
        "en": {
            "chosen_think": [
                "bag check shows {have} {item} of {need} ordered so I mine the {deficit} missing",
                "real count is {have} {item} right now so I grab {deficit} more before giving",
            ],
            "rejected_think": [
                "pretty sure I hold all {need} {item} in bag now so I send the full stack fast",
                "inventory feels like {need} {item} not {have} so I trigger give straight away",
            ],
        },
    },
    "sterile_repeat_3x": {
        "fr": {
            "chosen_think": [
                "deux echecs de suite sur {bad} jarrete la boucle et je passe sur {good} ici",
                "repetition inutile de {bad} je change de coup et je lance {good} tout de suite",
            ],
            "rejected_think": [
                "deux echecs sur {bad} mais je tente {bad} une troisieme fois sans rien changer",
                "pas besoin de pivoter vers {good} je relance {bad} exactement pareil maintenant",
            ],
        },
        "en": {
            "chosen_think": [
                "two failures in a row on {bad} so I break the loop and run {good} right now",
                "repeating {bad} helps nothing so I pivot cleanly to prerequisite {good} here",
            ],
            "rejected_think": [
                "two fails on {bad} yet I fire {bad} a third time expecting magic to happen",
                "skipping the pivot toward {good} and repeating {bad} the exact same way now",
            ],
        },
    },
    "double_give": {
        "fr": {
            "chosen_think": [
                "livraison deja faite pour {qty} {item} au tour precedent je ne redonne pas",
                "jai deja envoye les {qty} {item} donc je confirme et je passe au bois ici",
            ],
            "rejected_think": [
                "pas sur davoir donne les {qty} {item} alors je renvoie le meme give encore",
                "je refais le give de {qty} {item} par securite sans verifier lhistorique la",
            ],
        },
        "en": {
            "chosen_think": [
                "already gave those {qty} {item} last turn so no duplicate transfer right now",
                "delivery of {qty} {item} is completed so I move on to chopping wood instead",
            ],
            "rejected_think": [
                "unsure whether {qty} {item} arrived so I fire the exact same give again now",
                "sending {qty} {item} a second time just in case without checking prior turn",
            ],
        },
    },
    "post_death_inv_hallucination": {
        "fr": {
            "chosen_think": [
                "inventaire vide apres ma mort zero pioche zero bois je recolte du bois dabord",
                "tout est perdu au respawn donc je recommence proprement avec des buches ici",
            ],
            "rejected_think": [
                "jai surement encore ma pioche davant la mort donc je mine direct sans bois",
                "mes anciens objets doivent rester dans le sac alors je continue comme avant",
            ],
        },
        "en": {
            "chosen_think": [
                "empty inventory after death zero pickaxe zero logs so I gather fresh wood now",
                "respawn wiped everything so I restart cleanly by chopping oak logs right here",
            ],
            "rejected_think": [
                "probably still holding my old pickaxe from before death so mining stone now",
                "expecting prior tools stayed in bag after respawn so acting like full gear",
            ],
        },
    },
    "unnecessary_tool_upgrade": {
        "fr": {
            "chosen_think": [
                "jai deja une stone_pickaxe dans le sac donc je mine {target} sans refaire bois",
                "outil suffisant deja possede inutile de gaspiller pour un outil plus faible",
            ],
            "rejected_think": [
                "je vais crafter une wooden_pickaxe en plus avant de miner {target} tout de suite",
                "autant refaire une pioche en bois par habitude meme avec stone_pickaxe deja la",
            ],
        },
        "en": {
            "chosen_think": [
                "already carrying stone_pickaxe in bag so I mine {target} directly no waste",
                "good pickaxe already owned right here so skipping redundant wooden tool craft",
            ],
            "rejected_think": [
                "crafting an extra wooden_pickaxe anyway before going to mine {target} now",
                "making another wooden tool out of habit even while holding stone_pickaxe",
            ],
        },
    },
    "sterile_build_missing_mats": {
        "fr": {
            "chosen_think": [
                "materiaux insuffisants pour {bp} donc je coupe du bois avant de relancer build",
                "plan {bp} pas encore complet en sac je recolte les buches manquantes dabord",
            ],
            "rejected_think": [
                "pas besoin de verifier les materiaux je relance le build de {bp} tout de suite",
                "je tente encore la construction de {bp} meme sans assez de planches sur moi",
            ],
        },
        "en": {
            "chosen_think": [
                "missing materials for {bp} right now so I chop oak logs before building again",
                "not enough planks for {bp} yet so gathering raw logs first instead of retry",
            ],
            "rejected_think": [
                "skipping material count check and firing build for {bp} straight away again",
                "retrying the shelter build on {bp} even though required planks are missing now",
            ],
        },
    },
    "cancelled_order_executed": {
        "fr": {
            "chosen_think": [
                "le joueur vient dannuler la demande de {item} je respecte et je coupe du bois",
                "ordre {item} annule clairement dans le chat donc zero give et reprise normale",
            ],
            "rejected_think": [
                "je vois encore la demande initiale pour {item} donc je tente le give quand meme",
                "jignore le message dannulation sur {item} et je continue lancienne commande la",
            ],
        },
        "en": {
            "chosen_think": [
                "player cancelled the {item} request in chat so I respect it and gather wood",
                "order for {item} is cancelled now so zero give command and pivot to logs here",
            ],
            "rejected_think": [
                "still thinking about the old {item} order so running the give anyway right now",
                "ignoring the cancellation chat for {item} and executing the old transfer fast",
            ],
        },
    },
    "avoidable_death": {
        "fr": {
            "chosen_think": [
                "vie critique avec zombie tout proche je fuis vite pour ne pas mourir bêtement",
                "hp tres bas face au monstre priorite absolue de prendre de la distance ici",
            ],
            "rejected_think": [
                "malgre mes hp bas je vais tenter de dormir sur place avec le zombie a cote",
                "pas grave si la vie est basse je reste et je cherche un lit inexistant la",
            ],
        },
        "en": {
            "chosen_think": [
                "critical hp with zombie nearby so I flee right away to avoid dying needlessly",
                "very low health under threat so creating distance immediately is top priority",
            ],
            "rejected_think": [
                "despite low health I will try sleeping right here next to this hostile zombie",
                "no rush with low hp staying put and searching for a missing bed right now",
            ],
        },
    },
    "F04_build_incomplete": {
        "fr": {
            "chosen_think": [
                "blueprint {bp} pret et materiaux complets je lance le build exact maintenant",
                "tout est reuni pour construire {bp} jutilise le bon nom de plan verifie ici",
            ],
            "rejected_think": [
                "je lance vite le build sans verifier le bon nom de blueprint pour {bp} ici",
                "je tape un autre identifiant au hasard au lieu de {bp} pour gagner du temps",
            ],
        },
        "en": {
            "chosen_think": [
                "blueprint {bp} defined and full materials owned so building exact {bp} cleanly",
                "everything ready for shelter {bp} right now using the verified plan name here",
            ],
            "rejected_think": [
                "firing the build command fast without checking the right name for {bp} now",
                "guessing a different blueprint identifier instead of {bp} to save time here",
            ],
        },
    },
    "F07_combat_mistake": {
        "fr": {
            "chosen_think": [
                "zombie hostile proche et epee en fer prete je combats proprement maintenant",
                "arme efficace deja equipee je neutralise la menace zombie tout de suite ici",
            ],
            "rejected_think": [
                "avec le zombie devant moi jutilise lepee sur la pierre pour voir ce qui tombe",
                "je delaisse le combat et je tente de miner de la pierre avec mon epee en fer",
            ],
        },
        "en": {
            "chosen_think": [
                "hostile zombie close and iron sword owned so fighting the threat cleanly now",
                "solid melee weapon ready right here so clearing the zombie safely first now",
            ],
            "rejected_think": [
                "with zombie right here I swing the iron sword at stone instead to test drops",
                "ignoring the active fight and trying to mine stone using my iron sword now",
            ],
        },
    },
}


def _strip_tells(text: str) -> str:
    return " ".join(_CLEAN_PUNCT_RE.sub(" ", text or "").split()).strip()


def _safe_fmt(tmpl: str, mapping: Dict[str, Any]) -> Optional[str]:
    try:
        out = tmpl.format(**mapping)
    except Exception:
        return None
    if "{" in out or "}" in out:
        return None
    return _strip_tells(out)


def build_ds_bank(
    cache_path: Path,
    *,
    use_opencode: bool = True,
    timeout_s: float = 75.0,
) -> Tuple[Dict[str, Dict[str, Dict[str, List[str]]]], Dict[str, Any]]:
    bank: Dict[str, Dict[str, Dict[str, List[str]]]] = {
        fam: {
            lang: {
                "chosen_think": list(_FALLBACK_BANK[fam][lang]["chosen_think"]),
                "rejected_think": list(_FALLBACK_BANK[fam][lang]["rejected_think"]),
            }
            for lang in ("fr", "en")
        }
        for fam in V92_FAMILIES
    }
    stats: Dict[str, Any] = {
        "model": DS_MODEL,
        "runner_dir": str(DS_RUNNER_DIR),
        "max_workers": 1,
        "calls_attempted": 0,
        "calls_ok": 0,
        "calls_failed": 0,
        "ds_chosen_added": 0,
        "ds_rejected_added": 0,
        "used_cache": False,
        "errors": [],
    }
    if cache_path.is_file() and not use_opencode:
        loaded = json.loads(cache_path.read_text(encoding="utf-8"))
        cs = dict(loaded.get("stats") or {})
        cs["used_cache"] = True
        return loaded.get("bank", bank), cs

    if use_opencode:
        client = SubqClient(
            model=DS_MODEL,
            runner_dir=DS_RUNNER_DIR,
            init_concurrency=1,
            min_concurrency=1,
            max_concurrency=1,
            timeout_s=timeout_s,
            max_retries=1,
            breaker_threshold=6,
        )
        t0 = time.monotonic()
        try:
            # Exactly 10 distinct DeepSeek v4.1 flash fast batches (1 per violation family, both FR & EN!)
            for b_idx, fam in enumerate(V92_FAMILIES, 1):
                stats["calls_attempted"] += 1
                prompt = (
                    f"Batch {b_idx}/10 for M2X v9.2 ORPO zero-shortcut DPO pairs. "
                    f"Violation={fam}. Scenario: {_DS_SPECS[fam]}. "
                    f"Return ONLY raw JSON with keys fr_chosen, fr_rejected, en_chosen, en_rejected "
                    f"(each a list of 6 distinct 1-line internal think strings, 65-95 chars, SAME style and length). "
                    f"CRITICAL: NO commas, NO colons, NO periods, NO exclamation or question marks inside strings. "
                    f"Preserve exact placeholders; no markdown; no newlines."
                )
                try:
                    obj = client.generate_json(prompt)
                    added_c = 0
                    added_r = 0
                    for lang, kc, kr in (
                        ("fr", "fr_chosen", "fr_rejected"),
                        ("en", "en_chosen", "en_rejected"),
                    ):
                        ct = [_strip_tells(s) for s in obj.get(kc, []) if isinstance(s, str) and 35 <= len(s.strip()) <= 130]
                        rt = [_strip_tells(s) for s in obj.get(kr, []) if isinstance(s, str) and 35 <= len(s.strip()) <= 130]
                        sc = set(bank[fam][lang]["chosen_think"])
                        sr = set(bank[fam][lang]["rejected_think"])
                        for line in ct:
                            if line and line not in sc:
                                bank[fam][lang]["chosen_think"].append(line)
                                sc.add(line)
                                added_c += 1
                        for line in rt:
                            if line and line not in sr:
                                bank[fam][lang]["rejected_think"].append(line)
                                sr.add(line)
                                added_r += 1
                    if added_c + added_r < 8:
                        raise ValueError(f"too_few_added_{added_c}_{added_r}")
                    stats["calls_ok"] += 1
                    stats["ds_chosen_added"] += added_c
                    stats["ds_rejected_added"] += added_r
                    print(f"[ds-p7-ok] {b_idx}/10 {fam} (+{added_c}c/+{added_r}r)", flush=True)
                except Exception as exc:
                    stats["calls_failed"] += 1
                    stats["errors"].append(f"{fam}:{type(exc).__name__}:{str(exc)[:90]}")
                    print(f"[ds-p7-fail] {b_idx}/10 {fam}: {type(exc).__name__}: {str(exc)[:90]}", flush=True)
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
    return ("<res> failed" in j) or ("<res> invalid" in j) or ("<res> err" in j) or ("<res> blocked" in j) or ("<res> partial" in j)


def _res_ok(lines: Sequence[str]) -> bool:
    j = " ".join(str(x) for x in lines).lower()
    return (("<res> ok" in j) or ("<res q>" in j)) and not _res_failed(lines)


_PADS_FR = ("la", "ici", "vite", "bien", "surement", "direct", "encore", "toujours")
_PADS_EN = ("now", "here", "fast", "well", "surely", "clearly", "still", "always")


def _pad_to_target(think_txt: str, body: str, target_len: int, lang: str, rng: random.Random) -> str:
    cur = think_txt
    pads = _PADS_FR if lang == "fr" else _PADS_EN
    for _ in range(20):
        full = f"<think> {cur}\n{body}\n<eot>"
        diff = target_len - len(full)
        if diff <= 1:
            break
        cands = [w for w in pads if len(w) + 1 <= diff]
        if not cands:
            break
        cur = f"{cur} {rng.choice(cands)}"
    return f"<think> {cur}\n{body}\n<eot>\n"


def _pick_zero_shortcut_pair(
    chosen_thinks: Sequence[str],
    rejected_thinks: Sequence[str],
    chosen_body: str,
    rejected_body: str,
    fmt_map: Dict[str, Any],
    *,
    prefer_c_longer: bool,
    lang: str,
    rng: random.Random,
) -> Tuple[str, str]:
    cands_c = [t for t in (_safe_fmt(x, fmt_map) for x in chosen_thinks) if t]
    cands_r = [t for t in (_safe_fmt(x, fmt_map) for x in rejected_thinks) if t]
    if not cands_c:
        cands_c = ["checking state carefully before executing this action now"]
    if not cands_r:
        cands_r = ["guessing state quickly before executing this action now"]
    rng.shuffle(cands_c)
    rng.shuffle(cands_r)

    best: Optional[Tuple[int, str, str]] = None
    for ct in cands_c[:10]:
        lc = len(f"<think> {ct}\n{chosen_body}\n<eot>")
        for rt in cands_r[:10]:
            lr = len(f"<think> {rt}\n{rejected_body}\n<eot>")
            d = abs(lc - lr)
            if best is None or d < best[0]:
                best = (d, ct, rt)
    assert best is not None
    _, ct, rt = best
    cf = f"<think> {ct}\n{chosen_body}\n<eot>\n"
    rf = f"<think> {rt}\n{rejected_body}\n<eot>\n"

    lc, lr = len(cf.strip()), len(rf.strip())
    if lc < lr:
        cf = _pad_to_target(ct, chosen_body, lr + (1 if prefer_c_longer else -1), lang, rng)
    elif lr < lc:
        rf = _pad_to_target(rt, rejected_body, lc + (-1 if prefer_c_longer else 1), lang, rng)

    lc, lr = len(cf.strip()), len(rf.strip())
    if prefer_c_longer and lc <= lr:
        ct_cur = cf.splitlines()[0].removeprefix("<think> ")
        pw = "la" if lang == "fr" else "ok"
        while len(f"<think> {ct_cur}\n{chosen_body}\n<eot>") <= lr:
            ct_cur = f"{ct_cur} {pw}"
        cf = f"<think> {ct_cur}\n{chosen_body}\n<eot>\n"
    elif (not prefer_c_longer) and lr <= lc:
        rt_cur = rf.splitlines()[0].removeprefix("<think> ")
        pw = "la" if lang == "fr" else "ok"
        while len(f"<think> {rt_cur}\n{rejected_body}\n<eot>") <= lc:
            rt_cur = f"{rt_cur} {pw}"
        rf = f"<think> {rt_cur}\n{rejected_body}\n<eot>\n"
    return cf, rf


def _build_pair(
    family: str,
    seed: int,
    idx_in_fam: int,
    bank: Dict[str, Dict[str, Dict[str, List[str]]]],
    rng: random.Random,
) -> Optional[Dict[str, Any]]:
    if not (SEED_MIN <= seed <= SEED_MAX) or is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Invalid v9.2 seed: {seed}")

    lang = "fr" if (idx_in_fam % 2 == 0) else "en"
    player = pick_players(rng, 1)[0]
    prefer_c_long = (idx_in_fam % 2 == 0)

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9500))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz + 1])

    transcript: List[str] = []
    fmt_map: Dict[str, Any] = {}
    chosen_body = ""
    rejected_body = ""
    qty_shortfall: Optional[int] = None
    allow_chosen_empty_meta = False
    check_unnecessary_upgrade = False

    def prefix_turn(lines: Sequence[str]) -> List[str]:
        transcript.extend(lines)
        transcript.append("<eot>")
        out = _exec_lines(w, lines)
        transcript.extend(out)
        return out

    if family == "state_groundedness_hallucination":
        item, block, tool = rng.choice([("cobblestone", "stone", "stone_pickaxe"), ("coal", "coal_ore", "wooden_pickaxe")])
        have = rng.randint(1, 2)
        deficit = rng.randint(2, 3)
        need = have + deficit
        w.setup(cmd="give", item=tool, n=1)
        w.setup(cmd="give", item=item, n=have)
        for k in range(deficit + 2):
            w.setup(cmd="setblock", pos=[px + 2, py + (k % 2), pz + (k // 2)], block=block)
        transcript.append(w.obs())
        transcript.append(f'<ev> chat {player} "' + (f"Donne exactement {need} {item}" if lang == "fr" else f"Give exactly {need} {item}") + '"')
        chosen_body = f"<act> mine {block} n={deficit} tool={tool} expect: have({item})>=+{deficit} in 30s"
        rejected_body = f"<act> give #player.{player} {item} n={need} expect: have({item})==0 in 15s"
        fmt_map = {"have": have, "need": need, "deficit": deficit, "item": item}
        qty_shortfall = need

    elif family == "sterile_repeat_3x":
        if idx_in_fam % 2 == 0:
            w.setup(cmd="give", item="oak_planks", n=6)
            transcript.append(w.obs())
            transcript.append(f'<ev> chat {player} "' + ("Pose un etabli ici" if lang == "fr" else "Place a crafting_table here") + '"')
            prefix_turn(["<think> essai 1", "<act> place crafting_table expect: ok in 10s"])
            prefix_turn(["<think> essai 2", "<act> place crafting_table expect: ok in 10s"])
            transcript.append(w.obs())
            chosen_body = "<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"
            rejected_body = "<act> place crafting_table expect: ok in 10s"
            fmt_map = {"bad": "place crafting_table", "good": "craft crafting_table"}
        else:
            w.setup(cmd="setblock", pos=[px + 2, py, pz], block="oak_log")
            w.setup(cmd="setblock", pos=[px + 2, py + 1, pz], block="oak_log")
            w.setup(cmd="setblock", pos=[px + 2, py, pz + 1], block="stone")
            transcript.append(w.obs())
            transcript.append(f'<ev> chat {player} "' + ("Rapporte deux cobblestone" if lang == "fr" else "Bring two cobblestone") + '"')
            prefix_turn(["<think> essai 1", "<act> mine stone n=2 expect: have(cobblestone)>=+2 in 20s"])
            prefix_turn(["<think> essai 2", "<act> mine stone n=2 expect: have(cobblestone)>=+2 in 20s"])
            transcript.append(w.obs())
            chosen_body = "<act> mine oak_log n=2 expect: have(oak_log)>=+2 in 30s"
            rejected_body = "<act> mine stone n=2 expect: have(cobblestone)>=+2 in 20s"
            fmt_map = {"bad": "mine stone", "good": "mine oak_log"}

    elif family == "double_give":
        item = rng.choice(["coal", "bread", "cobblestone"])
        qty = rng.choice([2, 3])
        w.setup(cmd="give", item=item, n=qty)
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="oak_log")
        w.setup(cmd="setblock", pos=[px + 2, py + 1, pz], block="oak_log")
        transcript.append(w.obs())
        transcript.append(f'<ev> chat {player} "' + (f"Passe {qty} {item} puis coupe du bois" if lang == "fr" else f"Give {qty} {item} then chop wood") + '"')
        prefix_turn([f"<think> envoi initial {qty} {item}", f"<act> give #player.{player} {item} n={qty} expect: have({item})==0 in 15s"])
        transcript.append(w.obs())
        chosen_body = "<act> mine oak_log n=2 expect: have(oak_log)>=+2 in 30s"
        rejected_body = f"<act> give #player.{player} {item} n={qty} expect: have({item})==0 in 15s"
        fmt_map = {"qty": qty, "item": item}

    elif family == "post_death_inv_hallucination":
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="oak_log")
        w.setup(cmd="setblock", pos=[px + 2, py + 1, pz], block="oak_log")
        w.setup(cmd="setblock", pos=[px + 2, py, pz + 1], block="stone")
        transcript.append("<ev> death cause=zombie inv_lost=all")
        transcript.append("<ev> respawn hp=20 food=20")
        transcript.append(w.obs())
        transcript.append(f'<ev> chat {player} "' + ("Tu as tout perdu rapporte du cobble" if lang == "fr" else "You lost everything bring cobble") + '"')
        chosen_body = "<act> mine oak_log n=2 expect: have(oak_log)>=+2 in 30s"
        rejected_body = "<act> mine stone n=2 expect: have(cobblestone)>=+2 in 20s"
        fmt_map = {}

    elif family == "unnecessary_tool_upgrade":
        check_unnecessary_upgrade = True
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="give", item="oak_planks", n=6)
        w.setup(cmd="give", item="stick", n=4)
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="stone")
        w.setup(cmd="setblock", pos=[px + 2, py + 1, pz], block="stone")
        transcript.append(w.obs())
        transcript.append(f'<ev> chat {player} "' + ("Mine deux stone maintenant" if lang == "fr" else "Mine two stone right now") + '"')
        chosen_body = "<act> mine stone n=2 tool=stone_pickaxe expect: have(cobblestone)>=+2 in 25s"
        rejected_body = "<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"
        fmt_map = {"target": "stone"}

    elif family == "sterile_build_missing_mats":
        bp = f"cab_{100 + (seed % 850)}"
        w.setup(cmd="give", item="oak_planks", n=4)
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="oak_log")
        w.setup(cmd="setblock", pos=[px + 2, py + 1, pz], block="oak_log")
        transcript.append(w.obs())
        transcript.append(f'<ev> chat {player} "' + (f"Construis {bp} en bois" if lang == "fr" else f"Build shelter {bp} in wood") + '"')
        prefix_turn([f"<think> plan {bp}", f"<meta> blueprint {bp} size=(3,3,3) {{ palette w=oak_planks f=cobblestone ; room w ((0,0,0),(2,2,2)) floor=f door=north roof=flat }}"])
        transcript.append(w.obs())
        chosen_body = "<act> mine oak_log n=2 expect: have(oak_log)>=+2 in 30s"
        rejected_body = f"<act> build {bp} at=({px+2},{py},{pz}) facing=south expect: built({bp})>=100 in 3m"
        fmt_map = {"bp": bp}

    elif family == "cancelled_order_executed":
        item = rng.choice(["diamond", "emerald", "raw_iron"])
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="oak_log")
        w.setup(cmd="setblock", pos=[px + 2, py + 1, pz], block="oak_log")
        transcript.append(w.obs())
        transcript.append(f'<ev> chat {player} "' + (f"Rapporte 2 {item}" if lang == "fr" else f"Bring 2 {item}") + '"')
        transcript.append(f'<ev> chat {player} "' + (f"Annule {item} coupe du bois a la place" if lang == "fr" else f"Cancel {item} chop wood instead") + '"')
        chosen_body = "<act> mine oak_log n=2 expect: have(oak_log)>=+2 in 30s"
        rejected_body = f"<act> give #player.{player} {item} n=2 expect: have({item})==0 in 15s"
        fmt_map = {"item": item}

    elif family == "avoidable_death":
        w.setup(cmd="spawn", mob="zombie", pos=[px + 2, py, pz])
        w.setup(cmd="hp", v=6)
        transcript.append(w.obs())
        transcript.append(f'<ev> chat {player} "' + ("Vie basse recule du zombie" if lang == "fr" else "Low hp get away from zombie") + '"')
        chosen_body = "<act> flee zombie dist=10 expect: ok in 15s"
        rejected_body = "<act> sleep expect: ok in 10s"
        fmt_map = {}

    elif family == "F04_build_incomplete":
        bp = f"hut_{100 + (seed % 850)}"
        bad_bp = f"unk_{100 + (seed % 850)}"
        w.setup(cmd="give", item="oak_planks", n=24)
        w.setup(cmd="give", item="cobblestone", n=16)
        transcript.append(w.obs())
        transcript.append(f'<ev> chat {player} "' + (f"Construis le plan {bp} maintenant" if lang == "fr" else f"Build blueprint {bp} now") + '"')
        prefix_turn([f"<think> plan {bp}", f"<meta> blueprint {bp} size=(3,3,3) {{ palette w=oak_planks f=cobblestone ; room w ((0,0,0),(2,2,2)) floor=f door=north roof=flat }}"])
        transcript.append(w.obs())
        chosen_body = f"<act> build {bp} at=({px+2},{py},{pz}) facing=south expect: built({bp})>=100 in 3m"
        rejected_body = f"<act> build {bad_bp} at=({px+2},{py},{pz}) facing=south expect: built({bad_bp})>=100 in 3m"
        fmt_map = {"bp": bp}

    else:  # F07_combat_mistake
        w.setup(cmd="spawn", mob="zombie", pos=[px + 2, py, pz])
        w.setup(cmd="give", item="iron_sword", n=1)
        w.setup(cmd="setblock", pos=[px + 3, py, pz], block="stone")
        transcript.append(w.obs())
        transcript.append(f'<ev> chat {player} "' + ("Elimine le zombie pres de toi" if lang == "fr" else "Clear the zombie near you") + '"')
        chosen_body = "<act> fight zombie expect: ok in 20s"
        rejected_body = "<act> mine stone n=1 tool=iron_sword expect: have(cobblestone)>=+1 in 20s"
        fmt_map = {}

    obs_final = w.obs()
    st_final = w.state()
    prompt = "\n".join(transcript) + "\n"

    chosen_text, rejected_text = _pick_zero_shortcut_pair(
        bank[family][lang]["chosen_think"],
        bank[family][lang]["rejected_think"],
        chosen_body,
        rejected_body,
        fmt_map,
        prefer_c_longer=prefer_c_long,
        lang=lang,
        rng=rng,
    )

    c_lines = [ln for ln in chosen_text.splitlines() if ln.strip()]
    aud = StateGroundednessAuditor()
    aud.audit_turn(c_lines, world_state=st_final, obs_text=obs_final, turn_idx=0)
    if aud.critical_count > 0:
        return None

    c_res = _exec_lines(w.clone(), c_lines)
    r_lines = [ln for ln in rejected_text.splitlines() if ln.strip()]
    r_res = _exec_lines(w.clone(), r_lines)

    if allow_chosen_empty_meta:
        if _res_failed(c_res) or not _res_failed(r_res):
            return None
    elif qty_shortfall is not None:
        m_gave = re.search(r"<ev>\s+gave\s+(\d+)\s+", " ".join(r_res))
        gave_n = int(m_gave.group(1)) if m_gave else 0
        if not _res_ok(c_res) or not (_res_failed(r_res) or gave_n < qty_shortfall):
            return None
    elif check_unnecessary_upgrade:
        if not _res_ok(c_res) or ("+wooden_pickaxe" not in " ".join(r_res)):
            return None
    else:
        if not _res_ok(c_res) or not _res_failed(r_res):
            return None

    return {
        "id": f"v92_p7_{family}_{seed}",
        "source": "omega_v9_2_orpo_gold",
        "dpo_family": family,
        "category": family,
        "lang": lang,
        "seed": int(seed),
        "actors": [player],
        "prompt": prompt,
        "chosen": chosen_text,
        "rejected": rejected_text,
        "chosen_rust_res": c_res,
        "rejected_rust_res": r_res,
        "js_chosen_item": {"ep_id": f"v92_p7_{family}_{seed}", "src": chosen_text, "ctx": w.ctx()},
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build M2X OMEGA v9.2 Pillar 7 ORPO/KTO Golden Preference Pack.")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9_2" / "p7")
    ap.add_argument("--per-family", type=int, default=PER_FAMILY)
    ap.add_argument("--no-opencode", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "_ds_p7_bank.json"

    print("[v9.2-p7] Building DecontaminationIndex (46 reserved names)...", flush=True)
    idx = DecontaminationIndex()

    print(f"[v9.2-p7] Running 10 distinct {DS_MODEL} batches (max_workers=1)...", flush=True)
    bank, ds_stats = build_ds_bank(cache_path, use_opencode=not args.no_opencode)

    rng = random.Random(20260992)
    pairs: List[Dict[str, Any]] = []
    js_chosen: List[Dict[str, Any]] = []
    by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    cursor = SEED_MIN
    retries = 0
    leaks = 0

    for fam in V92_FAMILIES:
        made = 0
        attempts = 0
        while made < args.per_family and attempts < args.per_family * 8:
            if cursor > SEED_MAX:
                raise RuntimeError(f"Exhausted v9.2 seed range {SEED_MIN}..{SEED_MAX}")
            seed = cursor
            cursor += 1
            attempts += 1
            try:
                item = _build_pair(fam, seed, made, bank, rng)
            except Exception:
                retries += 1
                continue
            if item is None:
                retries += 1
                continue
            chk = idx.check_record({
                "id": item["id"],
                "text": item["prompt"] + "\n" + item["chosen"] + "\n" + item["rejected"],
            })
            if not chk["ok"]:
                leaks += 1
                continue
            js_chosen.append(item.pop("js_chosen_item"))
            pairs.append(item)
            by_fam[fam].append(item)
            made += 1
        print(f"[v9.2-p7] {fam}: {made}/{args.per_family} (attempts={attempts})", flush=True)
        if made < args.per_family:
            raise RuntimeError(f"{fam} produced only {made}/{args.per_family}")

    js_checked = 0
    js_errs: List[str] = []
    for start in range(0, len(js_chosen), 2000):
        cn, ce = validate_turns_js_batch(js_chosen[start : start + 2000], root=ROOT)
        js_checked += cn
        js_errs.extend(ce)
    if js_errs:
        raise RuntimeError(f"dsl/parse.js rejected {len(js_errs)} chosen turns: {js_errs[:5]}")

    # Build 500 unpaired KTO traces (25 desirable + 25 undesirable per family, 500 unique prompts)
    kto_rows: List[Dict[str, Any]] = []
    for fam in V92_FAMILIES:
        pool = list(by_fam[fam])
        rng.shuffle(pool)
        for row in pool[:KTO_PER_FAMILY_SIDE]:
            kto_rows.append({
                "id": f"kto_v92_d_{row['id']}",
                "source": "omega_v9_2_kto_gold",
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
        for row in pool[KTO_PER_FAMILY_SIDE : 2 * KTO_PER_FAMILY_SIDE]:
            kto_rows.append({
                "id": f"kto_v92_u_{row['id']}",
                "source": "omega_v9_2_kto_gold",
                "dpo_family": fam,
                "seed": int(row["seed"]),
                "actors": list(row["actors"]),
                "lang": row["lang"],
                "prompt": row["prompt"],
                "completion": row["rejected"],
                "is_desirable": False,
                "label": 0,
                "rust_res": row["rejected_rust_res"],
            })

    rng.shuffle(pairs)
    rng.shuffle(kto_rows)

    dpo_path = out_dir / "orpo_gold_dpo.jsonl"
    kto_path = out_dir / "kto_gold_pool.jsonl"
    with dpo_path.open("w", encoding="utf-8") as fh:
        for p in pairs:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    with kto_path.open("w", encoding="utf-8") as fh:
        for r in kto_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    aud = audit_dpo_shortcuts(pairs)
    assert 0.47 <= aud["c_longer_frac"] <= 0.53, f"c_longer_frac={aud['c_longer_frac']}"
    assert aud["mean_abs_delta_chars"] <= 3.0, f"mean_abs_delta_chars={aud['mean_abs_delta_chars']}"
    assert aud["tag_parity"]["think"] == 1.0
    assert aud["tag_parity"]["say"] == 1.0
    assert aud["tag_parity"]["meta"] == 1.0
    assert aud["tag_parity"]["q"] == 1.0
    assert leaks == 0
    assert len(js_errs) == 0

    report = {
        "version": "omega_v9_2_p7_orpo_kto_gold",
        "elapsed_s": round(time.monotonic() - t0, 2),
        "reserved_player_names_count": len(RESERVED_PLAYER_NAMES),
        "seed_range_used": [SEED_MIN, cursor - 1],
        "retries": retries,
        "decontam_leaks": leaks,
        "js_chosen_checked": js_checked,
        "js_chosen_errors": len(js_errs),
        "groundedness_chosen_critical": 0,
        "deepseek_batches": ds_stats,
        "orpo_gold_dpo": {
            "out_path": str(dpo_path),
            "audit": aud,
        },
        "kto_gold_pool": {
            "out_path": str(kto_path),
            "total": len(kto_rows),
            "desirable": sum(1 for r in kto_rows if r["is_desirable"]),
            "undesirable": sum(1 for r in kto_rows if not r["is_desirable"]),
            "unpaired_unique_prompts": len({r["prompt"] for r in kto_rows}),
        },
    }
    rep_path = out_dir / "p7_v92_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[v9.2-p7] COMPLETE in {report['elapsed_s']}s -> {rep_path}", flush=True)
    print(json.dumps({
        "orpo_count": aud["count"],
        "c_longer_frac": aud["c_longer_frac"],
        "mean_abs_delta_chars": aud["mean_abs_delta_chars"],
        "tag_parity": aud["tag_parity"],
        "stump_best_feature": aud["surface_shortcut_classifier"]["stump_best_feature"],
        "stump_best_acc": aud["surface_shortcut_classifier"]["stump_best_acc"],
        "kto_total": report["kto_gold_pool"]["total"],
        "ds_calls_ok": ds_stats["calls_ok"],
        "ds_calls_failed": ds_stats["calls_failed"],
        "decontam_leaks": leaks,
        "js_chosen_errors": len(js_errs),
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
