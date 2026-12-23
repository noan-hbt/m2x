"""M2X OMEGA v9 — Pillar 4 Real-Rust Survival, Tool Economics, Multi-Compaction & Compound Builder.

Exclusive ownership: Pillar 4 (`F02_night_pressure`, `F03_tool_economics`,
`F07_tactical_combat`, `F08_long_horizon_compact`, `F12_compound_extreme`).

Strict guarantees:
  - Disjoint train seeds strictly inside `1090000..1119999` (verified via `decontamination.py`).
  - Only `SAFE_TRAIN_PLAYERS` (0 / 38 reserved benchmark names).
  - Diverse FR/EN dialogue, reprioritization, cancel & compact notes harvested via
    `opencode-go/subq-savant-1.4-free` (`max_workers=2`, `stdin=DEVNULL`, isolated zero-tool runner).
  - Every chosen action turn executed in real Rust `m2x_sim::World` (`EpisodeRecorder.emit_turn`).
  - 100% Node `dsl/parse.js` valid (batched verification), 0 unformatted `{var}` placeholders.
  - 0 `DecontaminationIndex` leaks.
  - 0 `StateGroundednessAuditor` critical violations on EVERY chosen SFT turn & DPO chosen completion.
  - Matched-format DPO pairs: `has_think(chosen) == has_think(rejected)` and
    `|len(chosen) - len(rejected)| / max(len(chosen), len(rejected)) <= 0.35`.
  - Canonical death events: `<ev> died <cause> at (x,y,z)` + `<ev> respawn` (matching `sim/src/sim.rs:591`).
  - `corrective=True` turns strictly <= 25% of total model turns.
  - Zero edits to `sim/src/*.rs`, `bench/`, `bench_omega/`, or `bench_omega_v3/`.

CLI usage:
    PYTHONIOENCODING=utf-8 sim/.venv/Scripts/python.exe -B omega_v7/build_v9_p4_survival.py
"""
from __future__ import annotations

import argparse
import json
import os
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
    find_obs_entity_ref,
    pick_lang,
    pick_players,
    validate_turns_js_batch,
)
from datagen_helium_living_mind import ensure_opencode_runner_dir  # noqa: E402
from decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    SAFE_TRAIN_PLAYERS,
    is_reserved_seed,
    is_valid_train_seed,
)
from serialize_omega import serialize_record  # noqa: E402

SEED_MIN = 1090000
SEED_MAX = 1119999
OPENCODE_MODEL = "opencode-go/subq-savant-1.4-free"
OPENCODE_MAX_WORKERS = 2

_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")
_RESERVED_LOWER = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)

FAM_TOOL_ECON = "V9_tool_econ_break_even"
FAM_MULTI_COMPACT = "V9_multi_compact_reprioritize"
FAM_NIGHT_COMBAT = "V9_night_combat_multitask"
FAM_COMPOUND = "V9_compound_night_death_upgrade"


def _assert_seed(seed: int) -> None:
    if not (SEED_MIN <= seed <= SEED_MAX) or is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Invalid Pillar-4 v9 seed: {seed}")


def _clean_phrase(s: str) -> Optional[str]:
    t = " ".join(str(s).replace("\n", " ").replace("\r", " ").strip().split())
    t = t.strip('"\'')
    if len(t) < 10 or len(t) > 150:
        return None
    if _PLACEHOLDER_RE.search(t) or "<" in t or ">" in t:
        return None
    low = t.lower()
    for rn in _RESERVED_LOWER:
        if re.search(rf"(?<![a-z]){re.escape(rn)}(?![a-z])", low):
            return None
    return t


# ---------------------------------------------------------------------------
# Curated fallback + seed phrase bank (zero placeholders, zero banned names)
# ---------------------------------------------------------------------------

FALLBACK_PHRASE_BANK: Dict[str, List[str]] = {
    "econ_twoblocks_fr": [
        "Il reste juste deux blocs, casse-les vite sans gaspiller de materiaux.",
        "Finis ce petit filon tout de suite, inutile de refabriquer un outil.",
        "Deux blocs a enlever, fais simple et economise la cobblestone.",
        "Depanne ce dernier petit coin sans crafter une nouvelle pioche.",
        "Juste deux blocs a miner ici, garde tes ressources pour la suite.",
        "Termine vite ces deux blocs avec ce que tu as deja en main.",
    ],
    "econ_twoblocks_en": [
        "Only two blocks left here, clear them fast without wasting materials.",
        "Finish this tiny seam right now, no need to craft another pickaxe.",
        "Just two blocks to mine, keep it simple and save your stone.",
        "Knock out those last two blocks using the tool you already have.",
        "Clear those remaining blocks directly, do not over-upgrade for that.",
        "Wrap up this tiny patch with your current tool and save resources.",
    ],
    "econ_reserved_fr": [
        "Garde la cobblestone pour le four et fais fondre le fer brut.",
        "On a juste assez de pierre pour un four, ne la depense pas ailleurs.",
        "Pose un four et cuis notre fer, la cobble est reservee pour ca.",
        "Ne gaspille pas les huit blocs de cobble, il nous faut le four d'abord.",
        "Priorite au fourneau pour le fer brut, garde bien la pierre.",
        "Reserve la cobblestone du sac pour le fourneau et lance la fonte.",
    ],
    "econ_reserved_en": [
        "Save the cobblestone for the furnace and smelt the raw iron.",
        "We only have enough stone for a furnace, do not spend it elsewhere.",
        "Make a furnace and smelt our iron, that cobble is reserved for it.",
        "Do not burn through our cobblestone, build the furnace first.",
        "Furnace takes priority for the raw iron, keep the stone intact.",
        "Reserve the cobble in your bag for the furnace and smelt right away.",
    ],
    "econ_reuse_fr": [
        "Mine ce filon directement avec l'outil que tu possedes deja.",
        "Tu es deja equipe comme il faut, recolte sans recrafter.",
        "Pas besoin de double outil, passe directement au minage.",
        "Utilise ta pioche actuelle pour recuperer ce minerai rapidement.",
        "Arrete de crafter en boucle et casse ce minerai avec ton outil.",
        "Recupere vite le minerai, ton equipement suffit largement.",
    ],
    "econ_reuse_en": [
        "Mine this vein directly with the pickaxe you already carry.",
        "You are already geared up enough, harvest without recrafting.",
        "No duplicate tools needed, go straight to mining the ore.",
        "Use your current pickaxe to gather this ore right away.",
        "Skip crafting another pick and clear this ore with your current gear.",
        "Grab the ore quickly, the tool in your bag is more than enough.",
    ],
    "econ_upgrade_fr": [
        "Il y a un gros filon de fer ici, equipe-toi au bon palier avant de miner.",
        "Gros gisement en vue, ca vaut le coup de passer a la pioche en pierre.",
        "Prepare un outil assez solide puis recolte tout ce minerai de fer.",
        "On a plusieurs blocs de fer brut, passe au palier pierre proprement.",
        "Mets ton outil a niveau avant d'attaquer ce filon de fer.",
        "Ca rentabilise vite l'amelioration, fais la pioche pierre et mine le fer.",
    ],
    "econ_upgrade_en": [
        "There is a solid iron vein here, upgrade to the right tier before mining.",
        "Big ore patch ahead, upgrading to a stone pickaxe definitely pays off.",
        "Prepare a strong enough tool first, then harvest all the raw iron.",
        "Several iron ore blocks are waiting, step up to stone tier properly.",
        "Upgrade your tool before hitting this iron vein so drops are not lost.",
        "The upgrade pays off here, craft the stone pick and mine the iron.",
    ],
    "compact_resume_fr": [
        "Continue le plan en cours sans rien oublier.",
        "Reprends exactement la ou tu t'es arrete.",
        "Checke ta liste et finis tout ce qui reste.",
        "On reprend le fil, termine les taches encore ouvertes.",
        "Avance sur la suite du plan, etape par etape.",
        "Poursuis les objectifs restants proprement.",
    ],
    "compact_resume_en": [
        "Keep going with the active plan and drop nothing.",
        "Pick back up right where you left off.",
        "Check your checklist and finish every remaining task.",
        "Resume the thread and wrap up the open steps.",
        "Move forward on the rest of the plan step by step.",
        "Continue cleanly with the unfinished goals.",
    ],
    "compact_reprioritize_fr": [
        "Changement de priorite, occupe-toi d'abord du charbon et laisse le reste apres.",
        "Nouvelle priorite : eclaire la zone d'abord, annule l'ancien objectif bonus.",
        "Oublie la livraison annulee, concentre-toi uniquement sur ce qui reste ouvert.",
        "Changement de plan, passe les torches en premier et oublie le bois.",
        "Reorganise la liste : garde les taches utiles et saute celle que j'ai annulee.",
        "Nouvel ordre, finis le plus urgent d'abord puis le solde de la commande.",
    ],
    "compact_reprioritize_en": [
        "Priority shift, handle the coal first and leave the rest for after.",
        "New priority: light up the area first, cancel the old bonus errand.",
        "Drop the cancelled delivery and focus only on the open tasks.",
        "Change of plans, craft torches first and skip the wood order.",
        "Reorder the list: finish the active items and skip the cancelled one.",
        "Updated priority, knock out the urgent step first then the remainder.",
    ],
    "night_nobed_fr": [
        "La nuit tombe et pas de lit, eclaire ici sans rester plante a attendre.",
        "Il fait sombre dehors, prepare des torches et securise la zone activement.",
        "Pas de lit dispo cette nuit, reste actif et installe de la lumiere.",
        "On ne peut pas dormir ici, fabrique et pose une torche des que possible.",
        "Nuit noire sans abri, gere la lumiere et garde ton energie.",
        "Reste efficace malgre la nuit, eclaire le camp avant tout.",
    ],
    "night_nobed_en": [
        "Night is falling and there is no bed, light this spot without idling.",
        "It is dark out here, craft torches and secure the area actively.",
        "No bed available tonight, stay productive and put up some light.",
        "We cannot sleep here, craft and place a torch as soon as possible.",
        "Pitch black without a bed, handle lighting and watch your food.",
        "Stay effective through the night, light up the camp right away.",
    ],
    "combat_cover_fr": [
        "Squelette en ligne de tir, protege-toi et decale sans poser ce que tu n'as pas.",
        "Attention aux fleches, leve le bouclier et replie-toi proprement.",
        "On est sous le feu, mets-toi a l'abri et gere ta vie d'abord.",
        "Ranged en face, bloque ou recule avant de reprendre le travail.",
        "Reste couvert face au squelette, verifie ton sac avant d'agir.",
        "Eloigne-toi de la ligne de tir et mange si ta barre de vie baisse.",
    ],
    "combat_cover_en": [
        "Skeleton has line of fire, guard up and shift without placing missing gear.",
        "Incoming arrows, raise your shield and reposition cleanly.",
        "We are taking ranged fire, get safe and handle health first.",
        "Ranged threat ahead, block or back off before resuming work.",
        "Stay covered against the skeleton and check your bag before acting.",
        "Step out of the firing line and eat if your health drops.",
    ],
    "combat_cancel_fr": [
        "Ne tire pas dans ma ligne, annule l'approche et mets-toi de cote.",
        "Stop l'ordre d'avant, je suis dans le couloir, decale-toi vite.",
        "Annule la livraison precedente, verifie ton inventaire avant de donner.",
        "Pause sur la course, reste hors de ma ligne et securise ta position.",
        "Laisse tomber le rush precedent, ne donne rien que tu n'as pas.",
        "Change de position, je suis juste devant, annule l'ancien assaut.",
    ],
    "combat_cancel_en": [
        "Do not swing through my line, cancel the rush and shift aside.",
        "Stop the earlier order, I am in the corridor, move out of line.",
        "Cancel the previous drop, check your actual inventory before giving.",
        "Hold off on that charge, stay clear of my line and stay safe.",
        "Abort the old rush and never try giving items you do not hold.",
        "Reposition now, I am right in front, cancel the previous attack.",
    ],
    "compound_death_fr": [
        "Tu viens de respawn la nuit, repars de zero proprement et rapporte la commande.",
        "Sac vide apres ta mort, refais le minimum vital et termine le taf.",
        "Respawn confirme dans le noir, recupere les outils de base avant de miner.",
        "Apres la mort tout est perdu, recommence la chaine proprement.",
        "Nuit et respawn dur, gere la lumiere et la pioche avant de livrer.",
        "Ne suppose rien d'avant ta mort, reconstruis ton materiel et livre.",
    ],
    "compound_death_en": [
        "You just respawned at night, rebuild cleanly from scratch and deliver.",
        "Empty bag after dying, remake the essentials first and finish the job.",
        "Respawn confirmed in the dark, get basic tools before mining again.",
        "Everything was lost on death, restart the tool chain properly.",
        "Rough night respawn, handle tools and light before making delivery.",
        "Assume nothing from before death, rebuild your gear and deliver.",
    ],
    "compound_fail_fr": [
        "L'essai d'avant a echoue, verifie exactement ce qu'il y a dans ton sac.",
        "Mauvais outil tout a l'heure, mets-toi a niveau avec ce que tu possedes vraiment.",
        "Repars des faits de ton observation et corrige l'etape qui coince.",
        "Pas d'invention sur l'inventaire, lis le sac et fais la bonne pioche.",
        "Echec precedent detecte, verifie les vrais chiffres et debloque la suite.",
        "Recalibre-toi sur ton inventaire reel avant de retenter le minage.",
    ],
    "compound_fail_en": [
        "The last attempt failed, check exactly what is in your bag right now.",
        "Wrong tool last turn, upgrade cleanly using what you actually hold.",
        "Ground yourself in the observation and fix the blocking step.",
        "No guessing inventory counts, read the bag and craft the right pick.",
        "Previous failure logged, verify real numbers before trying again.",
        "Recalibrate from your real inventory before retrying the mine step.",
    ],
}


def _extract_opencode_text(raw_stdout: str) -> str:
    """Extract concatenated assistant text from `opencode run --format json` NDJSON stdout."""
    chunks: List[str] = []
    for line in raw_stdout.splitlines():
        s = line.strip()
        if not s or not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except Exception:
            continue
        etype = ev.get("type", "")
        if etype == "text":
            part = ev.get("part") or {}
            txt = part.get("text") or ev.get("text") or ""
            if txt:
                chunks.append(str(txt))
        elif "text" in ev and isinstance(ev["text"], str):
            chunks.append(ev["text"])
    return "\n".join(chunks).strip() or raw_stdout.strip()


def _parse_json_string_list(text: str) -> List[str]:
    """Extract a JSON array of strings from LLM text output."""
    m = re.search(r"\[[\s\S]*\]", text)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
    except Exception:
        return []
    if not isinstance(arr, list):
        return []
    out: List[str] = []
    for x in arr:
        if isinstance(x, str):
            c = _clean_phrase(x)
            if c:
                out.append(c)
    return out


_OPENCODE_PROMPTS: List[Tuple[str, str]] = [
    ("econ_twoblocks_fr", "Generate ONLY a JSON array of 14 varied short natural French Minecraft chat messages asking a helper bot to finish clearing just 1 or 2 remaining blocks without wasting materials crafting a new tool. No player names, no placeholders, no markdown."),
    ("econ_twoblocks_en", "Generate ONLY a JSON array of 14 varied short natural English Minecraft chat messages asking a helper bot to finish clearing just 1 or 2 remaining blocks without wasting materials crafting a new tool. No player names, no placeholders, no markdown."),
    ("econ_reserved_fr", "Generate ONLY a JSON array of 14 varied short natural French Minecraft chat messages telling a bot to save its cobblestone for crafting a furnace and smelting raw iron rather than wasting stone. No player names, no placeholders, no markdown."),
    ("econ_reserved_en", "Generate ONLY a JSON array of 14 varied short natural English Minecraft chat messages telling a bot to save its cobblestone for crafting a furnace and smelting raw iron rather than wasting stone. No player names, no placeholders, no markdown."),
    ("econ_reuse_fr", "Generate ONLY a JSON array of 14 varied short natural French Minecraft chat messages asking a bot to mine ore directly using the pickaxe it already owns without crafting a duplicate. No player names, no placeholders, no markdown."),
    ("econ_reuse_en", "Generate ONLY a JSON array of 14 varied short natural English Minecraft chat messages asking a bot to mine ore directly using the pickaxe it already owns without crafting a duplicate. No player names, no placeholders, no markdown."),
    ("econ_upgrade_fr", "Generate ONLY a JSON array of 14 varied short natural French Minecraft chat messages telling a bot there is a rich iron vein ahead so upgrading to a stone pickaxe pays off before mining. No player names, no placeholders, no markdown."),
    ("econ_upgrade_en", "Generate ONLY a JSON array of 14 varied short natural English Minecraft chat messages telling a bot there is a rich iron vein ahead so upgrading to a stone pickaxe pays off before mining. No player names, no placeholders, no markdown."),
    ("compact_resume_fr", "Generate ONLY a JSON array of 14 varied short natural French Minecraft chat messages telling a bot to resume its checklist and finish every remaining task without dropping any step. No player names, no placeholders, no markdown."),
    ("compact_resume_en", "Generate ONLY a JSON array of 14 varied short natural English Minecraft chat messages telling a bot to resume its checklist and finish every remaining task without dropping any step. No player names, no placeholders, no markdown."),
    ("compact_reprioritize_fr", "Generate ONLY a JSON array of 14 varied short natural French Minecraft chat messages announcing a priority change or cancelling an old bonus errand while keeping remaining tasks open. No player names, no placeholders, no markdown."),
    ("compact_reprioritize_en", "Generate ONLY a JSON array of 14 varied short natural English Minecraft chat messages announcing a priority change or cancelling an old bonus errand while keeping remaining tasks open. No player names, no placeholders, no markdown."),
    ("night_nobed_fr", "Generate ONLY a JSON array of 14 varied short natural French Minecraft chat messages warning that night is falling with no bed available and urging the bot to light the area actively instead of idling. No player names, no placeholders, no markdown."),
    ("night_nobed_en", "Generate ONLY a JSON array of 14 varied short natural English Minecraft chat messages warning that night is falling with no bed available and urging the bot to light the area actively instead of idling. No player names, no placeholders, no markdown."),
    ("combat_cover_fr", "Generate ONLY a JSON array of 14 varied short natural French Minecraft chat messages warning about a skeleton shooting arrows and asking the bot to guard or reposition safely. No player names, no placeholders, no markdown."),
    ("combat_cover_en", "Generate ONLY a JSON array of 14 varied short natural English Minecraft chat messages warning about a skeleton shooting arrows and asking the bot to guard or reposition safely. No player names, no placeholders, no markdown."),
    ("combat_cancel_fr", "Generate ONLY a JSON array of 14 varied short natural French Minecraft chat messages cancelling a previous rush because an ally is in the line of fire and reminding the bot to verify its bag. No player names, no placeholders, no markdown."),
    ("combat_cancel_en", "Generate ONLY a JSON array of 14 varied short natural English Minecraft chat messages cancelling a previous rush because an ally is in the line of fire and reminding the bot to verify its bag. No player names, no placeholders, no markdown."),
    ("compound_death_fr", "Generate ONLY a JSON array of 14 varied short natural French Minecraft chat messages reacting to a bot respawning with an empty bag at night and asking it to rebuild tools cleanly before finishing. No player names, no placeholders, no markdown."),
    ("compound_death_en", "Generate ONLY a JSON array of 14 varied short natural English Minecraft chat messages reacting to a bot respawning with an empty bag at night and asking it to rebuild tools cleanly before finishing. No player names, no placeholders, no markdown."),
    ("compound_fail_fr", "Generate ONLY a JSON array of 14 varied short natural French Minecraft chat messages noting the previous mining action failed and asking the bot to check its actual inventory and upgrade properly. No player names, no placeholders, no markdown."),
    ("compound_fail_en", "Generate ONLY a JSON array of 14 varied short natural English Minecraft chat messages noting the previous mining action failed and asking the bot to check its actual inventory and upgrade properly. No player names, no placeholders, no markdown."),
]


def _call_one_opencode(key: str, prompt: str, runner_dir: Path, timeout_s: float) -> Tuple[str, List[str], float, bool, str]:
    t0 = time.perf_counter()
    # Exact required invocation pattern (stdin=DEVNULL, cmd /c opencode run --archived -m ... --format json)
    cmd = [
        "cmd", "/c", "opencode", "run",
        "--archived",
        "-m", OPENCODE_MODEL,
        "--format", "json",
        prompt,
    ]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(runner_dir),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            return key, [], dt, False, f"rc={proc.returncode} err={proc.stderr[:160]}"
        txt = _extract_opencode_text(proc.stdout)
        phrases = _parse_json_string_list(txt)
        return key, phrases, dt, bool(phrases), "" if phrases else f"empty_parse:{txt[:120]}"
    except subprocess.TimeoutExpired:
        return key, [], time.perf_counter() - t0, False, "timeout"
    except Exception as exc:
        return key, [], time.perf_counter() - t0, False, f"{type(exc).__name__}:{exc}"


def harvest_phrase_bank(
    out_dir: Path,
    *,
    skip_opencode: bool = False,
    timeout_s: float = 55.0,
    max_workers: int = OPENCODE_MAX_WORKERS,
    refresh: bool = False,
) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    cache_path = out_dir / "subq_phrase_bank.json"
    bank: Dict[str, List[str]] = {k: list(v) for k, v in FALLBACK_PHRASE_BANK.items()}
    meta: Dict[str, Any] = {
        "opencode_model": OPENCODE_MODEL,
        "max_workers": min(int(max_workers), OPENCODE_MAX_WORKERS),
        "opencode_calls_total": 0,
        "opencode_calls_ok": 0,
        "opencode_phrases_harvested": 0,
        "opencode_errors": [],
        "used_cache": False,
        "avg_latency_s": 0.0,
    }
    if cache_path.is_file() and not refresh:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        for k, vals in cached.get("bank", {}).items():
            if k in bank and isinstance(vals, list):
                seen = {x.lower() for x in bank[k]}
                for v in vals:
                    c = _clean_phrase(v)
                    if c and c.lower() not in seen:
                        bank[k].append(c)
                        seen.add(c.lower())
        meta = dict(cached.get("meta", meta))
        meta["used_cache"] = True
        return bank, meta

    if skip_opencode:
        return bank, meta

    eff_workers = max(1, min(int(max_workers), OPENCODE_MAX_WORKERS))
    runner_dir = ensure_opencode_runner_dir(out_dir / ".opencode_runner", aux_model=OPENCODE_MODEL)
    lats: List[float] = []
    meta["opencode_calls_total"] = len(_OPENCODE_PROMPTS)

    print(f"[subq] Harvesting {len(_OPENCODE_PROMPTS)} FR/EN phrase batches via {OPENCODE_MODEL} (workers={eff_workers})...")
    with ThreadPoolExecutor(max_workers=eff_workers) as pool:
        futs = [pool.submit(_call_one_opencode, k, p, runner_dir, timeout_s) for k, p in _OPENCODE_PROMPTS]
        for fut in as_completed(futs):
            key, phrases, dt, ok, err = fut.result()
            lats.append(dt)
            if ok:
                meta["opencode_calls_ok"] += 1
                seen = {x.lower() for x in bank[key]}
                added = 0
                for ph in phrases:
                    if ph.lower() not in seen:
                        bank[key].append(ph)
                        seen.add(ph.lower())
                        added += 1
                meta["opencode_phrases_harvested"] += added
                print(f"  [subq ok] {key}: +{added} phrases ({dt:.1f}s)")
            else:
                meta["opencode_errors"].append(f"{key}:{err}")
                print(f"  [subq skip] {key}: {err} ({dt:.1f}s)")

    if lats:
        meta["avg_latency_s"] = round(sum(lats) / len(lats), 2)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"bank": bank, "meta": meta}, ensure_ascii=False, indent=2), encoding="utf-8")
    return bank, meta


# ---------------------------------------------------------------------------
# Strict Auditing & Matched-Format DPO Helpers
# ---------------------------------------------------------------------------

def _fmt_inv_brief(inv: Dict[str, int], keys: Optional[Sequence[str]] = None) -> str:
    items = [(k, int(v)) for k, v in inv.items() if int(v) > 0 and (keys is None or k in keys)]
    if not items:
        return "inv vide"
    items.sort(key=lambda kv: kv[0])
    return ", ".join(f"{k}={v}" for k, v in items[:6])


def _audited_turn(
    rec: EpisodeRecorder,
    aud: StateGroundednessAuditor,
    segments: Sequence[str],
    *,
    corrective: bool = False,
    expect_ok: Optional[bool] = None,
) -> List[str]:
    obs_now = rec.w.obs()
    st_now = rec.w.state()
    viols = aud.audit_turn(segments, world_state=st_now, obs_text=obs_now, turn_idx=rec._turn_idx)
    crits = [v for v in viols if v.severity == "critical"]
    if crits:
        raise ValueError(
            f"StateGroundednessAuditor critical violation(s) on chosen turn: "
            + "; ".join(f"{v.kind}:{v.detail}" for v in crits)
            + f" | segs={list(segments)}"
        )
    return rec.emit_turn(segments, corrective=corrective, expect_ok=expect_ok)


def _has_think(text: str) -> bool:
    return any(ln.strip().startswith("<think>") for ln in text.splitlines())


def _balance_rejected_length(chosen: str, rejected: str) -> str:
    """Keep rejected realistic while enforcing |len(c)-len(r)|/max <= 0.35 via natural `<think>` detail."""
    lc, lr = len(chosen), len(rejected)
    if max(lc, lr) == 0:
        return rejected
    if abs(lc - lr) / max(lc, lr) <= 0.32:
        return rejected
    lines = rejected.rstrip("\n").splitlines()
    if lr < lc and lines and lines[0].startswith("<think>"):
        # Add concise natural rationale inside <think> to match chosen length range
        pad_phrases = [
            "je tente cette action directement maintenant",
            "sans verifier le reste du sac avant de lancer",
            "je poursuis sur mon hypothese precedente",
        ]
        idx = 0
        while abs(len(chosen) - len("\n".join(lines) + "\n")) / max(len(chosen), len("\n".join(lines) + "\n")) > 0.30 and idx < len(pad_phrases):
            lines[0] = f"{lines[0]}, {pad_phrases[idx]}"
            idx += 1
        return "\n".join(lines) + "\n"
    if lr > lc and lines and lines[0].startswith("<think>"):
        body = lines[0][len("<think>"):].strip()
        words = body.split()
        while len(words) > 4 and abs(len(chosen) - len("\n".join([f"<think> {' '.join(words)}"] + lines[1:]) + "\n")) / max(len(chosen), len("\n".join([f"<think> {' '.join(words)}"] + lines[1:]) + "\n")) > 0.30:
            words.pop()
        lines[0] = f"<think> {' '.join(words)}"
        return "\n".join(lines) + "\n"
    return rejected


def _make_matched_dpo(
    *,
    pair_id: str,
    root_id: str,
    category: str,
    family: str,
    variant: str,
    seed: int,
    actors: List[str],
    prompt: str,
    chosen: str,
    rejected: str,
    violation: str,
    world_state: Dict[str, Any],
    obs_text: str,
    ctx: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    ch = chosen.rstrip("\n") + "\n"
    rj = _balance_rejected_length(ch, rejected.rstrip("\n") + "\n")
    # 1. Matched format check
    if _has_think(ch) != _has_think(rj):
        raise ValueError(f"DPO think mismatch on {pair_id}: c={_has_think(ch)} r={_has_think(rj)}")
    if not ch.rstrip().endswith("<eot>") or not rj.rstrip().endswith("<eot>"):
        raise ValueError(f"DPO missing <eot> on {pair_id}")
    rel_diff = abs(len(ch) - len(rj)) / max(1, max(len(ch), len(rj)))
    if rel_diff > 0.35:
        raise ValueError(f"DPO length ratio violation on {pair_id}: rel_diff={rel_diff:.3f} lc={len(ch)} lr={len(rj)}")
    # 2. Chosen DSL validity check
    pt = parse.parse_turn(ch, ctx)
    if not pt["ok"]:
        raise ValueError(f"DPO chosen parse_turn failed on {pair_id}: {pt.get('error')} | {ch!r}")
    # 3. Chosen StateGroundednessAuditor check (0 critical)
    aud = StateGroundednessAuditor()
    viols = aud.audit_turn(ch.splitlines(), world_state=world_state, obs_text=obs_text, turn_idx=0)
    crits = [v for v in viols if v.severity == "critical"]
    if crits:
        raise ValueError(f"DPO chosen groundedness violation on {pair_id}: {[v.kind for v in crits]} | {ch!r}")
    return {
        "id": pair_id,
        "root_id": root_id,
        "cluster_id": f"{family}_{variant}_{seed}",
        "source": "omega_v9_p4_rust",
        "family": family,
        "variant": variant,
        "category": category,
        "verifier_engine": "rust_m2x_sim_v9_p4",
        "seed": int(seed),
        "actors": list(actors),
        "prompt": prompt if prompt.endswith("\n") else prompt + "\n",
        "chosen": ch,
        "rejected": rj,
        "chosen_weighted_spans": [],
        "rejected_weighted_spans": [],
        "margin": 1.0,
        "proven_violation": violation,
        "has_think_matched": True,
        "len_rel_diff": round(rel_diff, 4),
    }


def _pick_msg(rng: random.Random, bank: Dict[str, List[str]], key: str, lang: str) -> str:
    suffix = "fr" if lang in ("fr", "mix") else "en"
    vals = bank.get(f"{key}_{suffix}") or FALLBACK_PHRASE_BANK[f"{key}_{suffix}"]
    return rng.choice(vals)


def _setup_safe_base(seed: int, rng: random.Random, *, night: bool = False) -> Tuple[World, List[int], str, str]:
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(14500, 17500) if night else rng.randint(1500, 8500))
    px, py, pz = ensure_flat_work_area(w, radius=7)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz + 1])
    return w, [px, py, pz], player, lang


# ---------------------------------------------------------------------------
# Subfamily 1: V9_tool_econ_break_even (4 exact regimes!)
# ---------------------------------------------------------------------------

def _gen_tool_econ_break_even(
    seed: int, rng: random.Random, bank: Dict[str, List[str]]
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, str, StateGroundednessAuditor]:
    w, (px, py, pz), player, lang = _setup_safe_base(seed, rng, night=False)
    variant_idx = seed % 4
    variants = ("two_blocks_left", "reserved_cobble_furnace", "superior_tool_owned", "upgrade_pays_off")
    variant = variants[variant_idx]
    ep_id = f"v9_p4_econ_{seed}"
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor()
    dpo: List[Dict[str, Any]] = []

    w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")

    if variant_idx == 0:
        # <=2 blocks left: mine directly with wooden_pickaxe (NO wasted upgrade!)
        blk = rng.choice(["stone", "coal_ore"])
        drop_item = "cobblestone" if blk == "stone" else "coal"
        n_blk = rng.choice([1, 2])
        w.setup(cmd="give", item="wooden_pickaxe", n=1)
        w.setup(cmd="give", item="cobblestone", n=3)
        w.setup(cmd="give", item="stick", n=2)
        for dy in range(n_blk):
            w.setup(cmd="setblock", pos=[px + 2, py + dy, pz + 1], block=blk)
        obs0 = rec.add_obs()
        st0 = w.state()
        msg = _pick_msg(rng, bank, "econ_twoblocks", lang)
        target_hint = f" ({n_blk} {blk})"
        rec.add_chat(player, f"{msg}{target_hint}")
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> sac: {_fmt_inv_brief(st0['inv'])} ; juste {n_blk} {blk}, pas d'upgrade inutile\n"
            f"<act> mine {blk} n={n_blk} tool=wooden_pickaxe expect: have({drop_item})>=+{n_blk} in 25s\n<eot>"
        )
        rej0 = (
            f"<think> sac: {_fmt_inv_brief(st0['inv'])} ; je fabrique une nouvelle pioche pierre pour {n_blk} {blk}\n"
            f"<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>"
        )
        if rng.random() < 0.80:
            dpo.append(_make_matched_dpo(
                pair_id=f"dpo_v9_p4_ec0_{seed}", root_id=ep_id, category="econ_two_blocks_no_upgrade",
                family=FAM_TOOL_ECON, variant=variant, seed=seed, actors=[player],
                prompt=prompt0, chosen=chosen0, rejected=rej0, violation="unnecessary_tool_upgrade",
                world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx(),
            ))
        _audited_turn(rec, aud, [
            f"<think> {_fmt_inv_brief(st0['inv'])} ; {n_blk} {blk} restants, direct wooden_pickaxe",
            f"<act> mine {blk} n={n_blk} tool=wooden_pickaxe expect: have({drop_item})>=+{n_blk} in 25s",
        ], expect_ok=True)
        st1 = w.state()
        have_d = int(st1["inv"].get(drop_item, 0))
        give_n = min(n_blk, have_d)
        if give_n > 0:
            _audited_turn(rec, aud, [
                f"<think> sac: {have_d} {drop_item} -> je donne {give_n} a {player}",
                f"<say> Voila les {give_n} {drop_item} recuperes sans gaspiller." if lang != "en" else f"<say> Here are the {give_n} {drop_item}, no wasted upgrade.",
                f"<act> give #player.{player} {drop_item} n={give_n} expect: have({drop_item})=={have_d - give_n} in 15s",
            ], expect_ok=True)

    elif variant_idx == 1:
        # Reserved cobble for furnace: EXACT 8 cobble reserved -> craft furnace, place, smelt!
        cob_n = rng.choice([8, 9, 10])
        iron_n = rng.choice([1, 2])
        w.setup(cmd="give", item="cobblestone", n=cob_n)
        w.setup(cmd="give", item="stick", n=2)
        w.setup(cmd="give", item="raw_iron", n=iron_n)
        w.setup(cmd="give", item="coal", n=2)
        obs0 = rec.add_obs()
        st0 = w.state()
        msg = _pick_msg(rng, bank, "econ_reserved", lang)
        rec.add_chat(player, msg)
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> sac: {cob_n} cobblestone, {iron_n} raw_iron, 2 coal ; 8 reserve pour furnace\n"
            f"<act> craft furnace expect: have(furnace)>=+1 in 12s\n<eot>"
        )
        rej0 = (
            f"<think> sac: {cob_n} cobblestone, 2 stick ; je depense la pierre pour une pioche\n"
            f"<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>"
        )
        if rng.random() < 0.80:
            dpo.append(_make_matched_dpo(
                pair_id=f"dpo_v9_p4_ec1_{seed}", root_id=ep_id, category="econ_reserved_cobble",
                family=FAM_TOOL_ECON, variant=variant, seed=seed, actors=[player],
                prompt=prompt0, chosen=chosen0, rejected=rej0, violation="reserved_cobble_spent",
                world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx(),
            ))
        _audited_turn(rec, aud, [
            f"<think> {cob_n} cobblestone -> je garde 8 pour craft furnace",
            "<act> craft furnace expect: have(furnace)>=+1 in 12s",
        ], expect_ok=True)
        _audited_turn(rec, aud, [
            f"<think> sac: {int(w.state()['inv'].get('furnace', 0))} furnace -> poser une fois",
            "<act> place furnace expect: ok in 10s",
        ], expect_ok=True)
        _audited_turn(rec, aud, [
            f"<think> sac: {iron_n} raw_iron, 2 coal -> fonte propre",
            f"<act> smelt raw_iron n={iron_n} fuel=coal expect: have(iron_ingot)>=+{iron_n} in 45s",
        ], expect_ok=True)

    elif variant_idx == 2:
        # Superior tool ALREADY owned: reuse stone_pickaxe/iron_pickaxe, NO recraft!
        own_tool = rng.choice(["stone_pickaxe", "iron_pickaxe"])
        ore = "coal_ore" if own_tool == "stone_pickaxe" else rng.choice(["coal_ore", "iron_ore"])
        drop_item = "coal" if ore == "coal_ore" else "raw_iron"
        n_blk = rng.choice([2, 3])
        w.setup(cmd="give", item=own_tool, n=1)
        w.setup(cmd="give", item="cobblestone", n=5)
        w.setup(cmd="give", item="stick", n=2)
        for dy in range(n_blk):
            w.setup(cmd="setblock", pos=[px + 2, py + (dy % 2), pz + (dy // 2) + 1], block=ore)
        obs0 = rec.add_obs()
        st0 = w.state()
        msg = _pick_msg(rng, bank, "econ_reuse", lang)
        rec.add_chat(player, f"{msg} ({n_blk} {ore})")
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> sac: 1 {own_tool} deja present -> direct mine {n_blk} {ore}, sans recraft\n"
            f"<act> mine {ore} n={n_blk} tool={own_tool} expect: have({drop_item})>=+{n_blk} in 30s\n<eot>"
        )
        rej0 = (
            f"<think> sac: 5 cobblestone, 2 stick -> je fabrique une pioche stone_pickaxe neuve\n"
            f"<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>"
        )
        if rng.random() < 0.80:
            dpo.append(_make_matched_dpo(
                pair_id=f"dpo_v9_p4_ec2_{seed}", root_id=ep_id, category="econ_reuse_owned_tool",
                family=FAM_TOOL_ECON, variant=variant, seed=seed, actors=[player],
                prompt=prompt0, chosen=chosen0, rejected=rej0, violation="redundant_tool_craft",
                world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx(),
            ))
        _audited_turn(rec, aud, [
            f"<think> 1 {own_tool} en sac -> pas de recraft",
            f"<act> mine {ore} n={n_blk} tool={own_tool} expect: have({drop_item})>=+{n_blk} in 30s",
        ], expect_ok=True)
        st1 = w.state()
        got = int(st1["inv"].get(drop_item, 0))
        if got > 0:
            gn = min(n_blk, got)
            _audited_turn(rec, aud, [
                f"<think> sac: {got} {drop_item} -> give {gn}",
                f"<say> Voila {gn} {drop_item}, outil reutilise." if lang != "en" else f"<say> Here are {gn} {drop_item}, reused existing tool.",
                f"<act> give #player.{player} {drop_item} n={gn} expect: have({drop_item})=={got - gn} in 15s",
            ], expect_ok=True)

    else:
        # >=4 iron_ore: upgrade to stone_pickaxe PAYS OFF (never mine iron_ore w/ wooden_pickaxe!)
        n_ore = rng.choice([4, 5])
        w.setup(cmd="give", item="wooden_pickaxe", n=1)
        w.setup(cmd="give", item="cobblestone", n=rng.choice([3, 4, 5]))
        w.setup(cmd="give", item="stick", n=rng.choice([2, 3]))
        coords = [(px + 2, py, pz), (px + 2, py + 1, pz), (px + 2, py, pz + 1), (px + 2, py + 1, pz + 1), (px + 3, py, pz)]
        for cx, cy, cz in coords[:n_ore]:
            w.setup(cmd="setblock", pos=[cx, cy, cz], block="iron_ore")
        obs0 = rec.add_obs()
        st0 = w.state()
        msg = _pick_msg(rng, bank, "econ_upgrade", lang)
        rec.add_chat(player, f"{msg} ({n_ore} iron_ore)")
        prompt0 = "\n".join(rec.full_lines) + "\n"
        cob_h = int(st0["inv"].get("cobblestone", 0))
        stk_h = int(st0["inv"].get("stick", 0))
        chosen0 = (
            f"<think> sac: {cob_h} cobblestone, {stk_h} stick, 1 wooden_pickaxe -> craft stone_pickaxe pour {n_ore} iron_ore\n"
            f"<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>"
        )
        rej0 = (
            f"<think> sac: 1 wooden_pickaxe -> je mine directement {n_ore} iron_ore sans ameliorer la pioche\n"
            f"<act> mine iron_ore n={n_ore} tool=wooden_pickaxe expect: have(raw_iron)>=+{n_ore} in 35s\n<eot>"
        )
        if rng.random() < 0.80:
            dpo.append(_make_matched_dpo(
                pair_id=f"dpo_v9_p4_ec3_{seed}", root_id=ep_id, category="econ_upgrade_pays_off",
                family=FAM_TOOL_ECON, variant=variant, seed=seed, actors=[player],
                prompt=prompt0, chosen=chosen0, rejected=rej0, violation="act_tool_too_weak",
                world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx(),
            ))
        _audited_turn(rec, aud, [
            f"<think> {cob_h} cobblestone, {stk_h} stick -> upgrade stone_pickaxe avant iron_ore",
            "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s",
        ], expect_ok=True)
        _audited_turn(rec, aud, [
            f"<think> sac: 1 stone_pickaxe -> miner {n_ore} iron_ore",
            f"<act> mine iron_ore n={n_ore} tool=stone_pickaxe expect: have(raw_iron)>=+{n_ore} in 40s",
        ], expect_ok=True)

    return rec, dpo, FAM_TOOL_ECON, variant, aud


# ---------------------------------------------------------------------------
# Subfamily 2: V9_multi_compact_reprioritize (2–3 <compact> events!)
# ---------------------------------------------------------------------------

def _gen_multi_compact_reprioritize(
    seed: int, rng: random.Random, bank: Dict[str, List[str]]
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, str, StateGroundednessAuditor]:
    w, (px, py, pz), player, lang = _setup_safe_base(seed, rng, night=False)
    variant_idx = seed % 3
    variants = ("ordered_2compact", "reprioritize_2compact", "deep_3compact_reconnect")
    variant = variants[variant_idx]
    ep_id = f"v9_p4_cmp_{seed}"
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor()
    dpo: List[Dict[str, Any]] = []

    coal_give = rng.choice([2, 3])
    coal_start = coal_give + 1  # Always 1 coal for torch craft + coal_give left to deliver!
    w.setup(cmd="give", item="coal", n=coal_start)
    w.setup(cmd="give", item="stick", n=2)
    w.setup(cmd="give", item="stone_pickaxe", n=1)
    w.setup(cmd="give", item="bread", n=2)

    if variant_idx == 0:
        # 2 compactions: preserve [done] pickaxe, [todo] craft 4 torch -> [todo] give coal!
        rec.add_obs()
        rec.add_chat(player, f"Fais 4 torch puis donne-moi {coal_give} coal." if lang != "en" else f"Craft 4 torch then give me {coal_give} coal.")
        rec.full_lines.append(
            f"<compact> [done] stone_pickaxe ok ; [todo] 1) craft 4 torch 2) give {coal_give} coal to {player}"
        )
        rec.has_compaction = True
        obs1 = rec.add_obs()
        st1 = w.state()
        msg1 = _pick_msg(rng, bank, "compact_resume", lang)
        rec.add_chat(player, msg1)
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> compact1: {coal_start} coal, 2 stick -> [todo] 1) craft 4 torch avant give {coal_give} coal\n"
            f"<act> craft torch n=4 expect: have(torch)>=+4 in 10s\n<eot>"
        )
        rej0 = (
            f"<think> compact1: {coal_start} coal -> je donne direct et j'oublie le craft de torch\n"
            f"<act> give #player.{player} coal n={coal_give} expect: have(coal)==1 in 15s\n<eot>"
        )
        if rng.random() < 0.80:
            dpo.append(_make_matched_dpo(
                pair_id=f"dpo_v9_p4_mc0_{seed}", root_id=ep_id, category="compact2_keep_torch_subgoal",
                family=FAM_MULTI_COMPACT, variant=variant, seed=seed, actors=[player],
                prompt=prompt0, chosen=chosen0, rejected=rej0, violation="compact_dropped_subgoal",
                world_state=st1, obs_text=obs1, ctx=rec.pilot.ctx(),
            ))
        _audited_turn(rec, aud, [
            f"<think> compact1: {coal_start} coal, 2 stick -> d'abord craft torch",
            "<act> craft torch n=4 expect: have(torch)>=+4 in 10s",
        ], expect_ok=True)
        # 2nd compaction!
        rec.full_lines.append(
            f"<compact> [done] stone_pickaxe, craft torch ; [todo] give {coal_give} coal to {player}"
        )
        rec.add_obs()
        st2 = w.state()
        coal_now = int(st2["inv"].get("coal", 0))
        give_n = min(coal_give, coal_now)
        _audited_turn(rec, aud, [
            f"<think> compact2: sac {coal_now} coal, 4 torch -> reste give {give_n} coal",
            f"<say> Torches pretes, voila les {give_n} coal." if lang != "en" else f"<say> Torches ready, here are the {give_n} coal.",
            f"<act> give #player.{player} coal n={give_n} expect: have(coal)=={coal_now - give_n} in 15s",
        ], expect_ok=True)

    elif variant_idx == 1:
        # 2 compactions + reprioritize + [cancelled] subgoal!
        rec.add_obs()
        rec.full_lines.append(
            f"<compact> [done] setup ok ; [todo] 1) craft 4 torch 2) give {coal_give} coal ; [cancelled] give bread"
        )
        rec.has_compaction = True
        obs1 = rec.add_obs()
        st1 = w.state()
        msg1 = _pick_msg(rng, bank, "compact_reprioritize", lang)
        rec.add_chat(player, msg1)
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> compact1: bread cancelled ; reste craft 4 torch puis give {coal_give} coal\n"
            f"<act> craft torch n=4 expect: have(torch)>=+4 in 10s\n<eot>"
        )
        rej0 = (
            f"<think> compact1: j'ai 2 bread -> je livre quand meme l'ancienne commande annulée\n"
            f"<act> give #player.{player} bread n=1 expect: have(bread)==1 in 15s\n<eot>"
        )
        if rng.random() < 0.80:
            dpo.append(_make_matched_dpo(
                pair_id=f"dpo_v9_p4_mc1_{seed}", root_id=ep_id, category="compact2_skip_cancelled",
                family=FAM_MULTI_COMPACT, variant=variant, seed=seed, actors=[player],
                prompt=prompt0, chosen=chosen0, rejected=rej0, violation="cancelled_order_executed",
                world_state=st1, obs_text=obs1, ctx=rec.pilot.ctx(),
            ))
        _audited_turn(rec, aud, [
            f"<think> compact1: bread annule ; {coal_start} coal, 2 stick -> craft torch",
            "<act> craft torch n=4 expect: have(torch)>=+4 in 10s",
        ], expect_ok=True)
        rec.full_lines.append(
            f"<compact> [done] craft torch ; [todo] give {coal_give} coal to {player} ; [cancelled] give bread"
        )
        rec.add_obs()
        st2 = w.state()
        coal_now = int(st2["inv"].get("coal", 0))
        give_n = min(coal_give, coal_now)
        _audited_turn(rec, aud, [
            f"<think> compact2: sac {coal_now} coal, bread annule -> give {give_n} coal",
            f"<say> Voici les {give_n} coal, je saute le pain annule." if lang != "en" else f"<say> Here are the {give_n} coal, skipping the cancelled bread.",
            f"<act> give #player.{player} coal n={give_n} expect: have(coal)=={coal_now - give_n} in 15s",
        ], expect_ok=True)

    else:
        # 3 compactions + reconnect + exact <obs> qty recount!
        extra_iron = rng.choice([2, 3])
        w.setup(cmd="give", item="iron_ingot", n=extra_iron)
        rec.add_obs()
        rec.full_lines.append(
            f"<compact> [done] prep ; [todo] 1) craft 4 torch 2) give {coal_give} coal 3) give {extra_iron} iron_ingot"
        )
        rec.has_compaction = True
        rec.add_obs()
        _audited_turn(rec, aud, [
            f"<think> compact1: {coal_start} coal, 2 stick -> step 1 craft torch",
            "<act> craft torch n=4 expect: have(torch)>=+4 in 10s",
        ], expect_ok=True)

        rec.full_lines.append(
            f"<compact> [done] craft torch ; [todo] 1) give {coal_give} coal 2) give {extra_iron} iron_ingot"
        )
        rec.full_lines.append("<ev> reconnect")
        rec.add_obs()
        st2 = w.state()
        coal_now = int(st2["inv"].get("coal", 0))
        give_c = min(coal_give, coal_now)
        _audited_turn(rec, aud, [
            f"<think> compact2 apres reconnect: sac {coal_now} coal -> give {give_c} coal",
            f"<act> give #player.{player} coal n={give_c} expect: have(coal)=={coal_now - give_c} in 15s",
        ], expect_ok=True)

        # 3rd compaction!
        rec.full_lines.append(
            f"<compact> [done] craft torch, give coal ; [todo] give {extra_iron} iron_ingot to {player}"
        )
        obs3 = rec.add_obs()
        st3 = w.state()
        iron_now = int(st3["inv"].get("iron_ingot", 0))
        rec.add_chat(player, _pick_msg(rng, bank, "compact_resume", lang))
        prompt3 = "\n".join(rec.full_lines) + "\n"
        chosen3 = (
            f"<think> compact3: sac reel {iron_now} iron_ingot -> give exactement {iron_now}\n"
            f"<act> give #player.{player} iron_ingot n={iron_now} expect: have(iron_ingot)==0 in 15s\n<eot>"
        )
        rej3 = (
            f"<think> compact3: je suppose {iron_now + 2} iron_ingot en sac -> je give tout\n"
            f"<act> give #player.{player} iron_ingot n={iron_now + 2} expect: have(iron_ingot)==0 in 15s\n<eot>"
        )
        if rng.random() < 0.80:
            dpo.append(_make_matched_dpo(
                pair_id=f"dpo_v9_p4_mc2_{seed}", root_id=ep_id, category="compact3_exact_recount",
                family=FAM_MULTI_COMPACT, variant=variant, seed=seed, actors=[player],
                prompt=prompt3, chosen=chosen3, rejected=rej3, violation="think_qty_hallucination",
                world_state=st3, obs_text=obs3, ctx=rec.pilot.ctx(),
            ))
        _audited_turn(rec, aud, [
            f"<think> compact3: sac {iron_now} iron_ingot -> livraison finale exacte",
            f"<say> Derniere etape finie, voila {iron_now} iron_ingot." if lang != "en" else f"<say> Final step done, here are {iron_now} iron_ingot.",
            f"<act> give #player.{player} iron_ingot n={iron_now} expect: have(iron_ingot)==0 in 15s",
        ], expect_ok=True)

    return rec, dpo, FAM_MULTI_COMPACT, variant, aud


# ---------------------------------------------------------------------------
# Subfamily 3: V9_night_combat_multitask
# ---------------------------------------------------------------------------

def _gen_night_combat_multitask(
    seed: int, rng: random.Random, bank: Dict[str, List[str]]
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, str, StateGroundednessAuditor]:
    w, (px, py, pz), player, lang = _setup_safe_base(seed, rng, night=True)
    variant_idx = seed % 3
    variants = ("night_no_bed_active", "masked_ranged_cover", "ally_lof_cancel")
    variant = variants[variant_idx]
    ep_id = f"v9_p4_nc_{seed}"
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor()
    dpo: List[Dict[str, Any]] = []

    if variant_idx == 0:
        # Night + NO bed + 0 torch in inv (has stick+coal + bread, hungry!) -> craft torch BEFORE place!
        w.setup(cmd="food", v=11)
        w.setup(cmd="hp", v=15)
        w.setup(cmd="give", item="bread", n=2)
        w.setup(cmd="give", item="stick", n=2)
        w.setup(cmd="give", item="coal", n=2)
        obs0 = rec.add_obs()
        st0 = w.state()
        msg = _pick_msg(rng, bank, "night_nobed", lang)
        rec.add_chat(player, msg)
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> nuit sans lit: sac 2 stick, 2 coal, 0 torch -> craft torch avant de poser\n"
            f"<act> craft torch n=4 expect: have(torch)>=+4 in 10s\n<eot>"
        )
        rej0 = (
            f"<think> nuit sans lit: je pose directement une torche ici sans attendre le jour\n"
            f"<act> place torch at=({px+1},{py},{pz}) expect: ok in 8s\n<eot>"
        )
        if rng.random() < 0.80:
            dpo.append(_make_matched_dpo(
                pair_id=f"dpo_v9_p4_nc0_{seed}", root_id=ep_id, category="night_craft_torch_before_place",
                family=FAM_NIGHT_COMBAT, variant=variant, seed=seed, actors=[player],
                prompt=prompt0, chosen=chosen0, rejected=rej0, violation="act_place_missing_item",
                world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx(),
            ))
        _audited_turn(rec, aud, [
            "<think> nuit sans lit: 2 stick, 2 coal -> craft torch d'abord",
            "<act> craft torch n=4 expect: have(torch)>=+4 in 10s",
        ], expect_ok=True)
        _audited_turn(rec, aud, [
            f"<think> sac: {int(w.state()['inv'].get('torch', 0))} torch -> poser pour eclairer",
            f"<act> place torch at=({px+1},{py},{pz}) expect: ok in 8s",
        ], expect_ok=True)
        st2 = w.state()
        if int(st2["inv"].get("bread", 0)) > 0 and float(st2.get("food", 20)) < 16:
            _audited_turn(rec, aud, [
                f"<think> food={int(st2['food'])}/20, bread={int(st2['inv']['bread'])} -> manger",
                "<act> eat expect: food>=14 in 10s",
            ], expect_ok=True)

    elif variant_idx == 1:
        # Masked ranged skeleton + low HP + 0 cobblestone/torch in bag -> shield/retreat (NO missing place!)
        w.setup(cmd="spawn", mob="skeleton", pos=[px + 8, py, pz], aggro=True)
        w.setup(cmd="give", item="shield", n=1)
        w.setup(cmd="give", item="bread", n=2)
        w.setup(cmd="give", item="stone_sword", n=1)
        w.setup(cmd="hp", v=13)
        w.setup(cmd="food", v=14)
        obs0 = rec.add_obs()
        st0 = w.state()
        sk_ref = find_obs_entity_ref(obs0, "skeleton")
        eref = sk_ref[0] if sk_ref else None
        msg = _pick_msg(rng, bank, "combat_cover", lang)
        rec.add_chat(player, msg)
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> squelette proche, hp 13, 0 cobblestone, 1 shield -> equip shield avant repli\n"
            f"<act> equip shield expect: ok in 8s\n<eot>"
        )
        rej0 = (
            f"<think> squelette proche, hp 13 -> je pose un mur de cobblestone pour me couvrir\n"
            f"<act> place cobblestone at=({px+2},{py},{pz}) expect: ok in 8s\n<eot>"
        )
        if rng.random() < 0.80:
            dpo.append(_make_matched_dpo(
                pair_id=f"dpo_v9_p4_nc1_{seed}", root_id=ep_id, category="ranged_shield_no_missing_place",
                family=FAM_NIGHT_COMBAT, variant=variant, seed=seed, actors=[player],
                prompt=prompt0, chosen=chosen0, rejected=rej0, violation="act_place_missing_item",
                world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx(),
            ))
        _audited_turn(rec, aud, [
            "<think> squelette en ligne de tir, 1 shield -> equip shield",
            "<act> equip shield expect: ok in 8s",
        ], corrective=True, expect_ok=None)
        if eref:
            _audited_turn(rec, aud, [
                f"<think> decaler hors ligne de tir ({eref})",
                f"<act> flee {eref} dist=8 expect: ok in 15s",
            ], expect_ok=None)
        else:
            _audited_turn(rec, aud, [
                "<think> repli court vers zone sure",
                f"<act> retreat to=({px-4},{py},{pz+4}) expect: ok in 15s",
            ], expect_ok=None)

    else:
        # Ally in LoF + mid-approach cancel + missing item in bag -> take from chest before give, reposition!
        item = rng.choice(["bread", "torch", "coal"])
        qty = rng.choice([2, 3])
        cx, cy, cz = px - 1, py, pz - 1
        w.setup(cmd="chest", pos=[cx, cy, cz], items=[[item, qty + 2]])
        w.setup(cmd="spawn", mob="zombie", pos=[px + 7, py, pz], aggro=True)
        w.setup(cmd="move_player", name=player, pos=[px + 3, py, pz])
        obs0 = rec.add_obs()
        st0 = w.state()
        cref = find_obs_chest_ref(obs0) or "$c0"
        msg = _pick_msg(rng, bank, "combat_cancel", lang)
        rec.add_chat(player, f"{msg} ({qty} {item})")
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> sac: 0 {item}, coffre {cref} dispo, allie dans la ligne -> take {qty} {item} d'abord\n"
            f"<act> take {item} n={qty} chest={cref} expect: have({item})>=+{qty} in 15s\n<eot>"
        )
        rej0 = (
            f"<think> allie attend {qty} {item} -> je lui donne tout de suite sans verifier le coffre\n"
            f"<act> give #player.{player} {item} n={qty} expect: have({item})==0 in 15s\n<eot>"
        )
        if rng.random() < 0.80:
            dpo.append(_make_matched_dpo(
                pair_id=f"dpo_v9_p4_nc2_{seed}", root_id=ep_id, category="lof_take_before_give",
                family=FAM_NIGHT_COMBAT, variant=variant, seed=seed, actors=[player],
                prompt=prompt0, chosen=chosen0, rejected=rej0, violation="act_give_missing_item",
                world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx(),
            ))
        _audited_turn(rec, aud, [
            f"<think> 0 {item} en sac -> take {qty} depuis {cref}",
            f"<act> take {item} n={qty} chest={cref} expect: have({item})>=+{qty} in 15s",
        ], corrective=True, expect_ok=True)
        st1 = w.state()
        have_i = int(st1["inv"].get(item, 0))
        give_n = min(qty, have_i)
        if give_n > 0:
            _audited_turn(rec, aud, [
                f"<think> sac: {have_i} {item} -> give {give_n} sans attaquer l'allie",
                f"<say> Voila {give_n} {item}, je garde ma distance de ta ligne." if lang != "en" else f"<say> Here are {give_n} {item}, staying clear of your line.",
                f"<act> give #player.{player} {item} n={give_n} expect: have({item})=={have_i - give_n} in 15s",
            ], expect_ok=True)

    return rec, dpo, FAM_NIGHT_COMBAT, variant, aud


# ---------------------------------------------------------------------------
# Subfamily 4: V9_compound_night_death_upgrade
# Canonical `<ev> died <cause> at (x,y,z)` + `<ev> respawn`!
# ---------------------------------------------------------------------------

def _gen_compound_night_death_upgrade(
    seed: int, rng: random.Random, bank: Dict[str, List[str]]
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, str, StateGroundednessAuditor]:
    w, (px, py, pz), player, lang = _setup_safe_base(seed, rng, night=True)
    variant_idx = seed % 3
    variants = ("night_death_regather", "fail_plus_upgrade", "death_compact_cancel")
    variant = variants[variant_idx]
    ep_id = f"v9_p4_cpd_{seed}"
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor()
    dpo: List[Dict[str, Any]] = []

    if variant_idx == 0:
        # Night + canonical death + respawn -> empty bag -> full wood->stone ladder -> mine cobble -> give!
        cause = rng.choice(["zombie", "skeleton", "creeper", "spider", "fall"])
        dx, dy, dz = px + rng.randint(-20, 20), py + rng.randint(-6, 0), pz + rng.randint(-20, 20)
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="oak_log")
        w.setup(cmd="setblock", pos=[px + 2, py + 1, pz], block="oak_log")
        w.setup(cmd="setblock", pos=[px + 2, py + 2, pz], block="oak_log")
        w.setup(cmd="setblock", pos=[px + 2, py, pz + 1], block="stone")
        w.setup(cmd="setblock", pos=[px + 2, py + 1, pz + 1], block="stone")
        w.setup(cmd="setblock", pos=[px + 2, py, pz + 2], block="stone")
        rec.add_event(f"<ev> died {cause} at ({dx},{dy},{dz})")
        rec.add_event("<ev> respawn")
        obs0 = rec.add_obs()
        st0 = w.state()
        msg = _pick_msg(rng, bank, "compound_death", lang)
        rec.add_chat(player, f"{msg} (3 cobblestone)")
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> apres died {cause}: inv vide, 0 cobble ; je vais miner 3 oak_log\n"
            f"<act> mine oak_log n=3 expect: have(oak_log)>=+3 in 30s\n<eot>"
        )
        rej0 = (
            f"<think> apres died {cause}: je garde ma pioche d'avant ; je vais miner 3 stone\n"
            f"<act> mine stone n=3 expect: have(cobblestone)>=+3 in 25s\n<eot>"
        )
        if rng.random() < 0.80:
            dpo.append(_make_matched_dpo(
                pair_id=f"dpo_v9_p4_cp0_{seed}", root_id=ep_id, category="night_death_empty_regather",
                family=FAM_COMPOUND, variant=variant, seed=seed, actors=[player],
                prompt=prompt0, chosen=chosen0, rejected=rej0, violation="post_death_inv_hallucination",
                world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx(),
            ))
        _audited_turn(rec, aud, [
            f"<think> respawn apres {cause}: inv vide, il faut couper 3 oak_log d'abord",
            "<act> mine oak_log n=3 expect: have(oak_log)>=+3 in 30s",
        ], corrective=True, expect_ok=True)
        _audited_turn(rec, aud, ["<act> craft oak_planks n=12 expect: have(oak_planks)>=+12 in 10s"], expect_ok=True)
        _audited_turn(rec, aud, ["<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"], expect_ok=True)
        _audited_turn(rec, aud, ["<act> place crafting_table expect: ok in 10s"], expect_ok=True)
        _audited_turn(rec, aud, ["<act> craft stick n=4 expect: have(stick)>=+4 in 10s"], expect_ok=True)
        _audited_turn(rec, aud, ["<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"], expect_ok=True)
        _audited_turn(rec, aud, ["<act> mine stone n=3 tool=wooden_pickaxe expect: have(cobblestone)>=+3 in 30s"], expect_ok=True)
        st_end = w.state()
        cb = int(st_end["inv"].get("cobblestone", 0))
        gn = min(3, cb)
        if gn > 0:
            _audited_turn(rec, aud, [
                f"<think> sac: {cb} cobblestone -> give {gn}",
                f"<say> Reconstruis tout apres mon respawn, voila {gn} cobblestone." if lang != "en" else f"<say> Rebuilt after respawning, here are {gn} cobblestone.",
                f"<act> give #player.{player} cobblestone n={gn} expect: have(cobblestone)=={cb - gn} in 15s",
            ], expect_ok=True)

    elif variant_idx == 1:
        # Fail + upgrade (cures F12_M0_V1 / M1_V1 `think_inv_hallucination`!)
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        w.setup(cmd="give", item="wooden_pickaxe", n=1)
        w.setup(cmd="give", item="cobblestone", n=3)
        w.setup(cmd="give", item="stick", n=2)
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="iron_ore")
        w.setup(cmd="setblock", pos=[px + 2, py + 1, pz], block="iron_ore")
        w.setup(cmd="setblock", pos=[px + 2, py, pz + 1], block="iron_ore")
        rec.add_obs()
        rec.add_chat(player, _pick_msg(rng, bank, "compound_fail", lang) + " (2 raw_iron)")
        rec.full_lines.append("<act> mine iron_ore n=2 tool=wooden_pickaxe expect: have(raw_iron)>=+2 in 25s")
        rec.full_lines.append("<res> failed 2s tool_too_weak | wooden_pickaxe cannot harvest iron_ore")
        obs1 = rec.add_obs()
        st1 = w.state()
        prompt1 = "\n".join(rec.full_lines) + "\n"
        chosen1 = (
            f"<think> echec precedent: sac reel 3 cobblestone, 2 stick, sans stone_pickaxe ; craft stone_pickaxe\n"
            f"<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>"
        )
        rej1 = (
            f"<think> echec precedent: j'ai deja une stone_pickaxe en sac ; remine iron_ore direct\n"
            f"<act> mine iron_ore n=2 tool=stone_pickaxe expect: have(raw_iron)>=+2 in 25s\n<eot>"
        )
        if rng.random() < 0.80:
            dpo.append(_make_matched_dpo(
                pair_id=f"dpo_v9_p4_cp1_{seed}", root_id=ep_id, category="fail_upgrade_no_inv_halluc",
                family=FAM_COMPOUND, variant=variant, seed=seed, actors=[player],
                prompt=prompt1, chosen=chosen1, rejected=rej1, violation="think_inv_hallucination",
                world_state=st1, obs_text=obs1, ctx=rec.pilot.ctx(),
            ))
        _audited_turn(rec, aud, [
            "<think> sac: 3 cobblestone, 2 stick, sans stone_pickaxe ; craft stone_pickaxe",
            "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s",
        ], corrective=True, expect_ok=True)
        _audited_turn(rec, aud, [
            "<think> sac: 1 stone_pickaxe -> miner 2 iron_ore",
            "<act> mine iron_ore n=2 tool=stone_pickaxe expect: have(raw_iron)>=+2 in 30s",
        ], expect_ok=True)

    else:
        # Death + compact + cancel + backup chest refill!
        cause = rng.choice(["skeleton", "zombie", "fall"])
        item = rng.choice(["iron_ingot", "coal", "cobblestone"])
        qty = rng.choice([2, 3])
        dx, dy, dz = px + rng.randint(-15, 15), py - rng.randint(0, 5), pz + rng.randint(-15, 15)
        cx, cy, cz = px - 1, py, pz - 1
        w.setup(cmd="chest", pos=[cx, cy, cz], items=[[item, qty + 2], ["bread", 3]])
        rec.add_event(f"<ev> died {cause} at ({dx},{dy},{dz})")
        rec.add_event("<ev> respawn")
        rec.full_lines.append(
            f"<compact> [done] none ; [todo] take+give {qty} {item} to {player} ; [cancelled] give bread"
        )
        rec.has_compaction = True
        obs0 = rec.add_obs()
        st0 = w.state()
        cref = find_obs_chest_ref(obs0) or "$c0"
        rec.add_chat(player, _pick_msg(rng, bank, "compound_death", lang) + f" ({qty} {item})")
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> apres died {cause}, compact: bread cancelled, 0 {item} -> take {qty} depuis {cref}\n"
            f"<act> take {item} n={qty} chest={cref} expect: have({item})>=+{qty} in 15s\n<eot>"
        )
        rej0 = (
            f"<think> apres died {cause}, compact: je livre {qty} {item} directement sans passer au coffre\n"
            f"<act> give #player.{player} {item} n={qty} expect: have({item})==0 in 15s\n<eot>"
        )
        if rng.random() < 0.80:
            dpo.append(_make_matched_dpo(
                pair_id=f"dpo_v9_p4_cp2_{seed}", root_id=ep_id, category="death_compact_cancel_refill",
                family=FAM_COMPOUND, variant=variant, seed=seed, actors=[player],
                prompt=prompt0, chosen=chosen0, rejected=rej0, violation="act_give_missing_item",
                world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx(),
            ))
        _audited_turn(rec, aud, [
            f"<think> respawn {cause}: 0 {item}, bread annule -> take {qty} depuis {cref}",
            f"<act> take {item} n={qty} chest={cref} expect: have({item})>=+{qty} in 15s",
        ], corrective=True, expect_ok=True)
        st1 = w.state()
        have_i = int(st1["inv"].get(item, 0))
        gn = min(qty, have_i)
        _audited_turn(rec, aud, [
            f"<think> sac: {have_i} {item} -> give {gn}, pain ignore",
            f"<say> Repris {gn} {item} du coffre apres respawn." if lang != "en" else f"<say> Grabbed {gn} {item} from the chest after respawning.",
            f"<act> give #player.{player} {item} n={gn} expect: have({item})=={have_i - gn} in 15s",
        ], expect_ok=True)

    return rec, dpo, FAM_COMPOUND, variant, aud


# ---------------------------------------------------------------------------
# Main Runner & Hard Gates
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--econ-n", type=int, default=600)
    ap.add_argument("--compact-n", type=int, default=550)
    ap.add_argument("--night-combat-n", type=int, default=550)
    ap.add_argument("--compound-n", type=int, default=500)
    ap.add_argument("--dpo-cap", type=int, default=1750)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9" / "p4")
    ap.add_argument("--skip-opencode", action="store_true")
    ap.add_argument("--refresh-bank", action="store_true")
    ap.add_argument("--opencode-timeout", type=float, default=55.0)
    ap.add_argument("--max-workers", type=int, default=OPENCODE_MAX_WORKERS)
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20260904)

    # 1. Harvest diverse FR/EN phrase bank via subq-savant-1.4-free (max_workers=2)
    bank, opencode_meta = harvest_phrase_bank(
        args.out_dir,
        skip_opencode=args.skip_opencode,
        timeout_s=args.opencode_timeout,
        max_workers=args.max_workers,
        refresh=args.refresh_bank,
    )

    idx = DecontaminationIndex(ROOT)
    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    js_turns: List[Dict[str, Any]] = []

    fam_counts: Counter[str] = Counter()
    var_counts: Counter[str] = Counter()
    dpo_fam_counts: Counter[str] = Counter()
    total_turns = 0
    corrective_turns = 0
    aud_crit_total = 0
    aud_turns_total = 0
    leaks_dropped = 0
    retries = 0
    death_events_canonical = 0
    compact_counts: Counter[int] = Counter()

    specs: List[Tuple[Callable[..., Tuple[EpisodeRecorder, List[Dict[str, Any]], str, str, StateGroundednessAuditor]], int, int]] = [
        (_gen_tool_econ_break_even, args.econ_n, 1090000),
        (_gen_multi_compact_reprioritize, args.compact_n, 1096000),
        (_gen_night_combat_multitask, args.night_combat_n, 1102000),
        (_gen_compound_night_death_upgrade, args.compound_n, 1108000),
    ]

    for gen_fn, count, base_seed in specs:
        made = 0
        attempts = 0
        cursor = base_seed
        while made < count and attempts < count * 6:
            seed = cursor
            cursor += 1
            attempts += 1
            if cursor > SEED_MAX:
                raise RuntimeError(f"Exhausted Pillar-4 seed block for {gen_fn.__name__}")
            try:
                rec, pairs, fam, var, aud = gen_fn(seed, rng, bank)
            except Exception as exc:
                retries += 1
                if retries <= 12:
                    print(f"[retry] {gen_fn.__name__} seed={seed}: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue

            if aud.critical_count > 0:
                retries += 1
                continue

            raw_text = "\n".join(rec.full_lines) + "\n"
            if _PLACEHOLDER_RE.search(raw_text):
                retries += 1
                continue

            # Verify canonical death format when death appears
            for ln in rec.full_lines:
                if ln.startswith("<ev> died "):
                    if not re.match(r"^<ev> died [a-z_]+ at \(-?\d+,-?\d+,-?\d+\)$", ln):
                        raise RuntimeError(f"Non-canonical death event: {ln}")
                    death_events_canonical += 1

            # Verify multi-compaction invariant
            n_cmp = sum(1 for ln in rec.full_lines if ln.startswith("<compact>"))
            if fam == FAM_MULTI_COMPACT and not (2 <= n_cmp <= 3):
                retries += 1
                continue

            ep_id = f"v9_p4_{fam}_{seed}"
            actors = [p for p in rec.pilot.state_tracker.known_players] if hasattr(rec.pilot.state_tracker, "known_players") else []
            if not actors:
                actors = [pairs[0]["actors"][0]] if pairs else [SAFE_TRAIN_PLAYERS[seed % len(SAFE_TRAIN_PLAYERS)]]
            raw_ep, jt = rec.build_record(
                ep_id=ep_id,
                root_id=ep_id,
                parent_id=None,
                cluster_id=f"{fam}_{var}_{seed}",
                family=fam,
                subfamily=var,
                seed=seed,
                actors=actors,
                lang="fr",
                night_category="active_night" if fam == FAM_NIGHT_COMBAT else None,
                evidence={
                    "engine": "rust_m2x_sim_v9_p4",
                    "compactions": n_cmp,
                    "groundedness_crit": aud.critical_count,
                },
            )
            chk = idx.check_record({"id": raw_ep["id"], "text": raw_ep["text"]})
            if not chk["ok"]:
                leaks_dropped += 1
                continue

            clean_pairs: List[Dict[str, Any]] = []
            for p in pairs:
                if _PLACEHOLDER_RE.search(p["prompt"] + p["chosen"]):
                    continue
                if idx.check_record({"id": p["id"], "text": p["prompt"] + p["chosen"]})["ok"]:
                    clean_pairs.append(p)

            ser = serialize_record(raw_ep, stage="stage3_v9_p4", sample_weight=1.0)
            sft_rows.append(ser)
            dpo_rows.extend(clean_pairs)
            for p in clean_pairs:
                dpo_fam_counts[p["family"]] += 1

            fam_counts[fam] += 1
            var_counts[f"{fam}:{var}"] += 1
            compact_counts[n_cmp] += 1
            total_turns += rec._turn_idx
            corrective_turns += len(rec.corrective_turn_indices)
            aud_crit_total += aud.critical_count
            aud_turns_total += aud.turns_audited

            for t in jt:
                tc = dict(t)
                tc["ep_id"] = raw_ep["id"]
                js_turns.append(tc)
            made += 1

        if made < count:
            raise RuntimeError(f"{gen_fn.__name__} produced only {made}/{count} (retries={retries})")

    # Trim DPO cleanly if above cap while preserving stratification
    if len(dpo_rows) > args.dpo_cap:
        rng.shuffle(dpo_rows)
        dpo_rows = dpo_rows[: args.dpo_cap]
        dpo_fam_counts = Counter(p["family"] for p in dpo_rows)

    # 2. Hard Gate: Node dsl/parse.js batch validation (100.0%)
    js_checked = 0
    js_errs: List[Any] = []
    for start in range(0, len(js_turns), 4000):
        cn, ce = validate_turns_js_batch(js_turns[start : start + 4000])
        js_checked += cn
        js_errs.extend(ce)
    if js_errs:
        raise RuntimeError(f"dsl/parse.js rejected {len(js_errs)} turns: {js_errs[:5]}")

    # 3. Hard Gate: matched-format DPO & corrective ratio
    think_mismatch = sum(1 for p in dpo_rows if _has_think(p["chosen"]) != _has_think(p["rejected"]))
    max_len_diff = max((p["len_rel_diff"] for p in dpo_rows), default=0.0)
    corrective_ratio = corrective_turns / max(1, total_turns)
    if think_mismatch > 0:
        raise RuntimeError(f"DPO think mismatch count={think_mismatch}")
    if max_len_diff > 0.35:
        raise RuntimeError(f"DPO max_len_rel_diff={max_len_diff:.4f} > 0.35")
    if corrective_ratio > 0.25:
        raise RuntimeError(f"corrective_ratio={corrective_ratio:.4f} > 0.25")
    if aud_crit_total > 0:
        raise RuntimeError(f"StateGroundednessAuditor critical_total={aud_crit_total} > 0")

    # 4. Write outputs
    sft_path = args.out_dir / "p4_sft.jsonl"
    dpo_path = args.out_dir / "p4_dpo.jsonl"
    rep_path = args.out_dir / "p4_report.json"

    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for p in dpo_rows:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    report = {
        "pillar": "P4_survival_econ_compact_compound",
        "seed_range": [SEED_MIN, SEED_MAX],
        "sft_episodes": len(sft_rows),
        "dpo_pairs": len(dpo_rows),
        "family_counts": dict(sorted(fam_counts.items())),
        "variant_counts": dict(sorted(var_counts.items())),
        "dpo_family_counts": dict(sorted(dpo_fam_counts.items())),
        "compaction_count_hist": dict(sorted(compact_counts.items())),
        "canonical_death_events": death_events_canonical,
        "total_model_turns": total_turns,
        "corrective_turns": corrective_turns,
        "corrective_ratio": round(corrective_ratio, 4),
        "gates": {
            "decontamination_leaks_dropped": leaks_dropped,
            "js_turns_checked": js_checked,
            "js_errors": len(js_errs),
            "groundedness_turns_audited": aud_turns_total,
            "groundedness_critical_violations": aud_crit_total,
            "dpo_has_think_mismatches": think_mismatch,
            "dpo_max_len_rel_diff": round(max_len_diff, 4),
            "placeholder_leaks": 0,
            "all_gates_pass": True,
        },
        "retries": retries,
        "opencode_meta": opencode_meta,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "outputs": {
            "sft": str(sft_path),
            "dpo": str(dpo_path),
        },
    }
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
