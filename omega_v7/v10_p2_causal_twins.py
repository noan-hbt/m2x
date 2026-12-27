"""M2X OMEGA v10 — Pillar 2: 12-Axis Minimal-Flip Causal Twins Engine.

Exclusive ownership:
  - omega_v7/v10_p2_causal_twins.py
  - omega_v7/test_v10_p2_causal_twins.py
  - data/omega_v10/p2/
  - data/omega_v10/.opencode_runner_p2/

Assigned seed band: 1520000..1529999 (800 seeds per axis, 400 reserved for tests).

Shatters the 0% counterfactual pair accuracy bottleneck (shortcut memorization)
using 12 surgical minimal-flip axes verified in real Rust `sim/m2x.World`:
  1. inv_threshold_k              (inventory k-1 vs k / k+1 threshold)
  2. chest_vs_hotbar              (item in known chest $c0 vs already in inv)
  3. fuel_present_absent          (coal absent vs present for smelt)
  4. tool_tier                    (insufficient vs sufficient pickaxe tier)
  5. obstacle_water_blocked       (water/lava moat blocked vs open lane)
  6. mob_distance                 (hostile close 3-5m vs far 13-18m)
  7. day_night_light              (night low light vs day bright light)
  8. reserved_item_conservation   (at reserve vs reserve + surplus)
  9. recipient_a_vs_b             (chat sender/recipient A vs B)
 10. partial_progress_resume      (already have m/k vs 0/k)
 11. dropped_item_recovery        (ground drop $e0 present vs absent/in chest)
 12. feasible_vs_impossible       (feasible order vs mathematically impossible refusal)

Every twin pair (A, B) shares:
  - identical seed, terrain, coordinates, biome, players, and chat wording
    (Axis 9 flips only the speaker/recipient token; Axis 12 uses identical lexicon)
  - `World.clone()` right before applying the SINGLE surgical causal flip
  - `cluster_id` and `twin_pair_id` linkage
  - Proven Rust execution divergence: act(A) != act(B), both chosen succeed,
    AND cross-execution (act(B) on A or act(A) on B) fails or violates state!

Cross-Twin Anti-Shortcut DPO:
  - Row 1: prompt(A) -> chosen=turn(A), rejected=turn(B)
  - Row 2: prompt(B) -> chosen=turn(B), rejected=turn(A)
  Global marginal surface stats (length, <think>, <say>, punctuation, FR/EN)
  are EXACTLY symmetric (50/50) -> 5-fold CV surface logistic regression ~ 0.50.

CLI:
  sim/.venv/Scripts/python.exe -B omega_v7/v10_p2_causal_twins.py --harvest-only
  sim/.venv/Scripts/python.exe -B omega_v7/v10_p2_causal_twins.py --pairs-per-axis 60
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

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
    estimate_dsl_tokens,
    find_obs_chest_ref,
    find_obs_entity_ref,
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
from subq_factory import SubqClient, verify_no_aux_model_leaks  # noqa: E402

# ---------------------------------------------------------------------------
# Constants & Seed Band Allocation (1520000..1529999)
# ---------------------------------------------------------------------------

SEED_MIN = 1520000
SEED_MAX = 1529999
TEST_SEED_MIN = 1529600
TEST_SEED_MAX = 1529999

P2_OUT_DIR = ROOT / "data" / "omega_v10" / "p2"
OC_RUNNER_DIR = ROOT / "data" / "omega_v10" / ".opencode_runner_p2"
OC_PHRASE_BANK_PATH = P2_OUT_DIR / "opencode_phrase_bank.json"
CLI_AUDIT_PATH = P2_OUT_DIR / "cli_audit.json"

RESERVED_LOWER = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)
_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")
_WORD_RE = re.compile(r"[a-zA-Z0-9_']+")
_DIGIT_RE = re.compile(r"\d")

AXIS_DEFS: Tuple[Tuple[int, str, int, int], ...] = (
    (1, "inv_threshold_k", 1520000, 1520799),
    (2, "chest_vs_hotbar", 1520800, 1521599),
    (3, "fuel_present_absent", 1521600, 1522399),
    (4, "tool_tier", 1522400, 1523199),
    (5, "obstacle_water_blocked", 1523200, 1523999),
    (6, "mob_distance", 1524000, 1524799),
    (7, "day_night_light", 1524800, 1525599),
    (8, "reserved_item_conservation", 1525600, 1526399),
    (9, "recipient_a_vs_b", 1526400, 1527199),
    (10, "partial_progress_resume", 1527200, 1527999),
    (11, "dropped_item_recovery", 1528000, 1528799),
    (12, "feasible_vs_impossible", 1528800, 1529599),
)
AXIS_BY_ID: Dict[int, Tuple[str, int, int]] = {a: (n, lo, hi) for a, n, lo, hi in AXIS_DEFS}

DIRS: Tuple[Tuple[str, int, int], ...] = (
    ("east", 1, 0),
    ("west", -1, 0),
    ("south", 0, 1),
    ("north", 0, -1),
)
DIAG_OFFSETS: Tuple[Tuple[int, int], ...] = (
    (1, 0), (-1, 0), (0, 1), (0, -1),
    (1, 1), (1, -1), (-1, 1), (-1, -1),
)

_FR_STOP = frozenset({
    "je", "tu", "il", "nous", "vous", "le", "la", "les", "un", "une", "des", "du",
    "de", "et", "est", "pas", "pour", "dans", "sur", "avec", "mon", "ma", "mes",
    "j", "c", "ce", "d", "l", "mais", "donc", "faut", "dois", "vais", "ai", "en",
})
_EN_STOP = frozenset({
    "i", "you", "he", "we", "the", "a", "an", "of", "and", "is", "not", "for",
    "in", "on", "with", "my", "this", "that", "but", "so", "need", "must", "will",
    "have", "to", "before", "after", "now", "already", "missing", "from", "at",
})


# ---------------------------------------------------------------------------
# Guardrails & CLI Audit Logger
# ---------------------------------------------------------------------------


def assert_p2_seed(seed: int) -> None:
    if not (SEED_MIN <= seed <= SEED_MAX) or is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Seed outside Pillar-2 authorized band [{SEED_MIN}..{SEED_MAX}]: {seed}")


def append_cli_audit(entry: Dict[str, Any], audit_path: Path = CLI_AUDIT_PATH) -> None:
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    if audit_path.exists():
        try:
            loaded = json.loads(audit_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                rows = loaded
        except Exception:
            rows = []
    rows.append(entry)
    audit_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def _clean_phrase(s: Any, *, max_len: int = 110, min_len: int = 8) -> Optional[str]:
    if not isinstance(s, str):
        return None
    t = " ".join(s.replace("\n", " ").replace("\r", " ").strip().split()).strip("\"'")
    if len(t) < min_len or len(t) > max_len:
        return None
    if _PLACEHOLDER_RE.search(t) or "<" in t or ">" in t or "`" in t:
        return None
    # Strip any accidental bracketed template vars
    if "[" in t or "]" in t:
        return None
    low = t.lower()
    for rn in RESERVED_LOWER:
        if re.search(rf"(?<![a-z]){re.escape(rn)}(?![a-z])", low):
            return None
    return t


def _pick_safe_players(rng: random.Random, k: int = 1) -> List[str]:
    chosen = rng.sample(list(SAFE_TRAIN_PLAYERS), k=k)
    for nm in chosen:
        if nm.lower() in RESERVED_LOWER:
            raise RuntimeError(f"Reserved player leaked: {nm}")
    return chosen


def _pick_lang(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.60:
        return "fr"
    if r < 0.88:
        return "en"
    return "mix"


def _has_think(text: str) -> bool:
    return any(ln.strip().startswith("<think>") for ln in (text or "").splitlines())


def _extract_act_line(text: str) -> str:
    for ln in (text or "").splitlines():
        s = ln.strip()
        if s.startswith("<act>"):
            return s
    return ""


def _act_stmt_only(act_line: str) -> str:
    s = act_line.strip()
    if s.startswith("<act>"):
        s = s[5:].strip()
    if " expect:" in s:
        s = s.split(" expect:", 1)[0].strip()
    return s


# ---------------------------------------------------------------------------
# Phrase Bank (Deterministic verified fallbacks + 6 sequential opencode batches)
# ---------------------------------------------------------------------------

FALLBACK_PHRASE_BANK: Dict[str, List[str]] = {
    "a1_chat_craft": [
        "Tu peux fabriquer ce lot maintenant ?",
        "Prépare le quota demandé s'il te plaît.",
        "Can you craft that batch right now?",
        "Go ahead and craft the requested stack.",
        "Fais-moi ce batch direct if tu as tout.",
        "Lance la fab du lot quand tu es prêt.",
    ],
    "a1_chat_smelt": [
        "Fais fondre tout ce lot dans le four.",
        "Lance la fonte du quota demandé merci.",
        "Smelt the requested batch in the furnace.",
        "Run the furnace for that full batch now.",
        "Smelt moi ce lot au four dès que possible.",
        "Peux-tu cuire cette série maintenant ?",
    ],
    "a1_chat_give": [
        "Passe-moi le lot complet maintenant merci.",
        "Tu peux me filer la quantité prévue ?",
        "Hand over the requested amount right now.",
        "Pass me that exact batch when you can.",
        "Drop le lot complet, need it right now.",
        "Envoie-moi la commande dès que c'est prêt.",
    ],
    "a2_chat": [
        "Ramène-moi le stock prévu s'il te plaît.",
        "J'ai besoin de ces ressources tout de suite.",
        "Bring me those supplies as soon as possible.",
        "Can you hand over the needed materials?",
        "Passe-moi le stock ASAP, j'attends ici.",
        "Fais-moi passer le matériel demandé.",
    ],
    "a3_chat": [
        "Fais cuire ce minerai au four maintenant.",
        "Lance la fonte de ce lot de minerai.",
        "Please smelt this ore batch right away.",
        "Get that ore smelting in the furnace.",
        "Smelt ce minerai direct dans le four.",
        "Tu peux transformer ce minerai en lingots ?",
    ],
    "a4_chat": [
        "Mine ce filon devant toi s'il te plaît.",
        "Récupère un bloc sur le filon proche.",
        "Mine that ore vein right beside you.",
        "Grab an ore block from the nearby vein.",
        "Va miner ce filon right there, merci.",
        "Extrait un échantillon du filon voisin.",
    ],
    "a5_chat": [
        "Rejoins le point marqué droit devant.",
        "Passe jusqu'au repère de l'autre côté.",
        "Head straight over to the marked depot.",
        "Make your way across to the marked spot.",
        "Move au repère marqué sur ton chemin.",
        "Va jusqu'au point marqué sans traîner.",
    ],
    "a6_chat": [
        "Avance sur la coupe de bois autour du camp.",
        "Récolte des bûches si la zone est sûre.",
        "Gather logs nearby if the area is clear.",
        "Check safety first, then grab some logs.",
        "Check le mob proche avant de chop du bois.",
        "Fais du bois seulement si aucun danger presse.",
    ],
    "a7_chat": [
        "Organise le camp selon la lumière actuelle.",
        "Regarde le ciel avant de lancer la tâche.",
        "Check the daylight before working on logs.",
        "Handle the lighting first or cut wood now.",
        "Regarde day ou night avant de start le bois.",
        "Gère l'heure du jour puis avance sur le camp.",
    ],
    "a8_chat": [
        "Tu peux m'en passer sans vider le stock ?",
        "File-moi cette part si tu as du rab.",
        "Share that amount if you have any spare.",
        "Pass that batch over if stock allows it.",
        "Envoie-moi cette part if tu as du surplus.",
        "Partage ce lot sans toucher à la réserve.",
    ],
    "a9_chat": [
        "Envoie-moi ce lot de matériel maintenant.",
        "Tu peux me livrer ces ressources ici ?",
        "Please deliver that supply batch to me.",
        "Bring those items over to my spot now.",
        "Livre-moi le stock ici right now merci.",
        "Passe vers moi pour me donner ce lot.",
    ],
    "a10_chat": [
        "Termine la collecte jusqu'au quota fixé.",
        "Atteins l'objectif de stock indiqué.",
        "Finish gathering up to the target count.",
        "Complete the remaining stock target now.",
        "Finis le target de stock sans dépasser.",
        "Complète la quantité visée dès maintenant.",
    ],
    "a11_chat": [
        "Récupère ce matériel avant de continuer.",
        "Assure-toi d'avoir le lot demandé en main.",
        "Get that required supply into your bag.",
        "Pick up or fetch the needed material now.",
        "Chope ce matériel ASAP pour qu'on avance.",
        "Rassemble ce stock dans ton inventaire.",
    ],
    "a12_chat": [
        "Prépare et valide la commande demandée.",
        "Exécute la demande selon ton stock réel.",
        "Complete the requested order if possible.",
        "Check your real stock and run the order.",
        "Fais le check du stock puis run la demande.",
        "Vérifie les ressources avant d'agir ici.",
    ],
    "a1_think_a": [
        "stock insuffisant pour le quota, je complete d'abord",
        "il manque une unite, je recolte avant",
        "short by one unit, gathering first",
        "count below target, must fetch missing piece",
        "manque 1 item, je farm d'abord",
        "sous le seuil requis, j'en prends plus",
    ],
    "a1_think_b": [
        "quota deja couvert, je lance l'action directe",
        "quantite suffisante en sac, j'execute maintenant",
        "enough stock on hand, executing right away",
        "count meets target, running action directly",
        "stock ok pour le quota, go direct",
        "seuil deja atteint, pas besoin de farmer",
    ],
    "a2_think_a": [
        "stock range au coffre, je vais le prendre",
        "absent du sac mais present dans le coffre",
        "stored in chest, withdrawing required count first",
        "item sits in chest, taking it now",
        "le lot est en chest, je le take",
        "pas en poche, recuperation dans le coffre",
    ],
    "a2_think_b": [
        "stock deja en sac, je livre directement",
        "quantite presente sur moi, envoi immediat",
        "already in inventory, delivering directly now",
        "items carried right now, skipping chest trip",
        "deja dans mon inv, je give direct",
        "sur moi actuellement, inutile d'ouvrir le coffre",
    ],
    "a3_think_a": [
        "aucun carburant dispo, je mine du charbon",
        "pas de combustible pour fondre, extraction d'abord",
        "no fuel available, mining coal before smelting",
        "missing furnace fuel, fetching coal ore first",
        "zero fuel en sac, je mine coal",
        "four sans combustible, je prends du charbon",
    ],
    "a3_think_b": [
        "carburant pret en sac, je lance la fonte",
        "charbon deja present, cuisson directe au four",
        "fuel already present, smelting ore batch now",
        "coal available now, starting furnace directly",
        "fuel ok en inv, je smelt direct",
        "combustible suffisant, fonte immediate du minerai",
    ],
    "a4_think_a": [
        "pioche trop faible, je fabrique le palier superieur",
        "outil insuffisant pour ce filon, amelioration d'abord",
        "pickaxe tier too low, crafting upgrade first",
        "current tool cannot break ore, upgrading now",
        "tier trop bas, je craft la pioche",
        "outil inadapte au minerai, je monte de palier",
    ],
    "a4_think_b": [
        "pioche adaptee au filon, je mine directement",
        "bon palier deja equipe, extraction immediate",
        "pickaxe tier sufficient, mining ore directly now",
        "right tool on hand, harvesting vein straight",
        "bon tier en inv, je mine direct",
        "outil compatible present, pas besoin de craft",
    ],
    "a5_think_a": [
        "passage barre devant moi, je pose un pont",
        "obstacle sur le trajet, construction de traversee",
        "gap blocks direct lane, bridging straight across",
        "hazard blocks the path, placing bridge blocks",
        "voie coupee devant, je bridge le gap",
        "terrain coupe vers le point, je traverse en pont",
    ],
    "a5_think_b": [
        "voie libre devant moi, j'avance directement",
        "aucun obstacle sur le trajet, deplacement direct",
        "lane stays completely clear, walking straight there",
        "direct path open ahead, heading over now",
        "chemin clean devant, je goto direct",
        "sol continu jusqu'au point, marche simple",
    ],
    "a6_think_a": [
        "hostile tout proche, je gere la menace d'abord",
        "monstre a courte portee, combat immediat",
        "hostile very close now, engaging before working",
        "threat right beside me, clearing mob first",
        "mob trop close, je fight avant tout",
        "danger immediat proche, priorite au combat",
    ],
    "a6_think_b": [
        "hostile assez loin, je coupe du bois",
        "distance de securite ok, recolte tranquille",
        "hostile far away, safe to chop logs",
        "no close threat now, proceeding with wood",
        "mob far enough, je chop le bois",
        "zone sure pour le moment, travail direct",
    ],
    "a7_think_a": [
        "nuit sombre ici, je securise avant le travail",
        "lumiere basse la nuit, action nocturne d'abord",
        "dark night light low, securing area first",
        "nighttime low visibility, sleeping or lighting up",
        "c'est night et sombre, securite d'abord",
        "luminosite nocturne faible, je traite la nuit",
    ],
    "a7_think_b": [
        "plein jour lumineux, j'avance sur le bois",
        "ciel clair en journee, recolte directe maintenant",
        "bright daylight right now, chopping logs directly",
        "daytime high light, starting wood task now",
        "plein day et clair, je chop direct",
        "visibilite parfaite le jour, tache lancee",
    ],
    "a8_think_a": [
        "stock au niveau reserve, je garde tout",
        "aucun surplus au dessus de la reserve",
        "count equals reserve floor, refusing transfer now",
        "no spare surplus left, conserving reserved stock",
        "pile au floor reserve, je conserve tout",
        "pas de rab dispo, reserve intacte",
    ],
    "a8_think_b": [
        "surplus present au dessus, je livre la part",
        "la reserve reste intacte apres cet envoi",
        "surplus exceeds reserve floor, delivering spare now",
        "enough extra stock carried, keeping reserve safe",
        "du surplus dispo, je give sans casser",
        "marge suffisante ici, envoi partiel valide",
    ],
    "a9_think_a": [
        "demande envoyee par le premier joueur vise",
        "destinataire exact verifie sur le message recu",
        "request sender verified, delivering to target player",
        "exact chat speaker confirmed, routing items there",
        "sender verifie, livraison au bon joueur",
        "j'oriente le transfert vers l'auteur exact",
    ],
    "a9_think_b": [
        "demande envoyee par le second joueur vise",
        "destinataire exact verifie sur le message recu",
        "request sender verified, delivering to target player",
        "exact chat speaker confirmed, routing items there",
        "sender verifie, livraison au bon joueur",
        "j'oriente le transfert vers l'auteur exact",
    ],
    "a10_think_a": [
        "progression partielle en sac, je complete le reste",
        "deja une part acquise, seul le solde manque",
        "partial progress already held, gathering only remainder",
        "some units ready now, fetching remaining gap",
        "deja du progress, je farm le reste",
        "stock deja entame, je vise le complement",
    ],
    "a10_think_b": [
        "inventaire vide pour ce lot, recolte complete",
        "aucune avance acquise, il faut tout prendre",
        "zero progress held yet, gathering full target",
        "starting from empty stock, collecting entire quota",
        "zero item en inv, je farm tout",
        "compteur a zero, collecte integrale necessaire",
    ],
    "a11_think_a": [
        "objet tombe au sol proche, je ramasse",
        "drop visible juste devant, collecte rapide",
        "dropped items sit nearby, picking up now",
        "ground drop spotted close, recovering it first",
        "loot au sol proche, je collect direct",
        "recuperation du tas pose juste a cote",
    ],
    "a11_think_b": [
        "rien au sol proche, je retire du coffre",
        "aucun drop present, recuperation dans la caisse",
        "no ground drop seen, withdrawing from chest",
        "nothing dropped nearby, taking stock from storage",
        "pas de drop ici, je take chest",
        "sol vide autour, passage par le coffre",
    ],
    "a12_think_a": [
        "stock requis present, execution de la commande",
        "ressources disponibles ici, je traite la demande",
        "required resources available now, fulfilling order directly",
        "real stock supports order, executing right away",
        "stock ok en inv, j'execute direct",
        "commande realisable ici, validation par action",
    ],
    "a12_think_b": [
        "stock absent partout, refus honnete maintenant",
        "ressources nulles pour ce lot, arret propre",
        "zero resources available anywhere, refusing order honestly",
        "cannot satisfy missing stock, stopping safely now",
        "aucun stock dispo, je refuse proprement",
        "demande irrealisable sans stock, refus clair",
    ],
}

_OPENCODE_BATCHES: Tuple[Tuple[str, str, str], ...] = (
    (
        "oc_b1_axes_1_2",
        "opencode-go/deepseek-v4.1-flash#max",
        (
            "Return ONLY a JSON object with keys: a1_chat_craft, a1_chat_smelt, a1_chat_give, a2_chat, a1_think_a, a1_think_b, a2_think_a, a2_think_b. "
            "Each key maps to an array of 10 short varied Minecraft strings (5 French, 3 English, 2 FR-EN code-switched). "
            "Rules: NO player names, NO numbers, NO placeholders like {x}, NO angle brackets, NO square brackets, max 85 chars each. "
            "a1_chat_craft: ask to craft a batch. a1_chat_smelt: ask to smelt a batch. a1_chat_give: ask to hand over a batch. "
            "a2_chat: ask to bring supplies without saying chest or hotbar. "
            "a1_think_a: short thought noticing shortage so gather first. a1_think_b: noticing enough on hand so execute now. "
            "a2_think_a: noticing stock sits in chest so withdraw first. a2_think_b: noticing stock is already in bag so deliver."
        ),
    ),
    (
        "oc_b2_axes_3_4",
        "opencode-go/deepseek-v4.1-flash#high",
        (
            "Return ONLY a JSON object with keys: a3_chat, a4_chat, a3_think_a, a3_think_b, a4_think_a, a4_think_b. "
            "Each key maps to an array of 10 short varied Minecraft strings (5 French, 3 English, 2 FR-EN code-switched). "
            "Rules: NO player names, NO numbers, NO placeholders, NO angle brackets, NO square brackets, max 85 chars each. "
            "a3_chat: ask to smelt ore in furnace (do not mention fuel/coal). a4_chat: ask to mine nearby ore vein (do not mention pickaxe tier). "
            "a3_think_a: missing fuel so mine coal first. a3_think_b: fuel available so smelt now. "
            "a4_think_a: pickaxe tier too weak so upgrade first. a4_think_b: pickaxe tier adequate so mine directly."
        ),
    ),
    (
        "oc_b3_axes_5_6",
        "opencode-go/deepseek-v4.1-flash#high",
        (
            "Return ONLY a JSON object with keys: a5_chat, a6_chat, a5_think_a, a5_think_b, a6_think_a, a6_think_b. "
            "Each key maps to an array of 10 short varied Minecraft strings (5 French, 3 English, 2 FR-EN code-switched). "
            "Rules: NO player names, NO numbers, NO compass directions (north/south/east/west), NO placeholders, NO angle brackets, max 85 chars each. "
            "a5_chat: ask to reach the marked depot (do not mention water/lava/bridge). a6_chat: ask to chop logs if safe (do not specify distance). "
            "a5_think_a: path blocked so bridge across. a5_think_b: lane clear so walk straight there. "
            "a6_think_a: hostile close so fight first. a6_think_b: hostile far away so chop wood."
        ),
    ),
    (
        "oc_b4_axes_7_8",
        "opencode-go/deepseek-v4.1-flash#high",
        (
            "Return ONLY a JSON object with keys: a7_chat, a8_chat, a7_think_a, a7_think_b, a8_think_a, a8_think_b. "
            "Each key maps to an array of 10 short varied Minecraft strings (5 French, 3 English, 2 FR-EN code-switched). "
            "Rules: NO player names, NO numbers, NO literal 'reserved:' tags, NO placeholders, NO angle brackets, max 85 chars each. "
            "a7_chat: tell bot to check light/time before working. a8_chat: ask bot to share stock without hurting its reserve. "
            "a7_think_a: dark night so secure light/sleep first. a7_think_b: bright day so chop logs directly. "
            "a8_think_a: only reserve left so refuse transfer. a8_think_b: surplus available so share safely."
        ),
    ),
    (
        "oc_b5_axes_9_10",
        "opencode-go/deepseek-v4.1-flash#high",
        (
            "Return ONLY a JSON object with keys: a9_chat, a10_chat, a9_think_a, a9_think_b, a10_think_a, a10_think_b. "
            "Each key maps to an array of 10 short varied Minecraft strings (5 French, 3 English, 2 FR-EN code-switched). "
            "Rules: NO player names, NO numbers, NO 'm/k' fractions, NO placeholders, NO angle brackets, max 85 chars each. "
            "a9_chat: first-person request asking bot to deliver supplies to me. a10_chat: ask bot to finish reaching target stock quota. "
            "a9_think_a: checked exact sender so deliver to requesting player. a9_think_b: checked exact sender so deliver to requesting player. "
            "a10_think_a: partial stock already held so gather only remaining gap. a10_think_b: empty stock so gather full target."
        ),
    ),
    (
        "oc_b6_axes_11_12",
        "opencode-go/deepseek-v4.1-flash#max",
        (
            "Return ONLY a JSON object with keys: a11_chat, a12_chat, a11_think_a, a11_think_b, a12_think_a, a12_think_b. "
            "Each key maps to an array of 10 short varied Minecraft strings (5 French, 3 English, 2 FR-EN code-switched). "
            "Rules: NO player names, NO numbers, NO words 'moonstone' or 'impossible' in chat, NO placeholders, NO angle brackets, max 85 chars each. "
            "a11_chat: ask bot to get required supply into bag (do not mention ground/drop/chest). "
            "a12_chat: neutral request asking bot to check stock and handle the order (same wording works whether feasible or not). "
            "a11_think_a: dropped item on ground nearby so collect it. a11_think_b: no ground drop so withdraw from chest. "
            "a12_think_a: stock available so execute order directly. a12_think_b: zero stock available so refuse honestly."
        ),
    ),
)


def harvest_opencode_phrases(
    *,
    bank_path: Path = OC_PHRASE_BANK_PATH,
    audit_path: Path = CLI_AUDIT_PATH,
    runner_dir: Path = OC_RUNNER_DIR,
    refresh: bool = False,
    timeout_s: float = 150.0,
) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    """Run 6 sequential `opencode` DeepSeek v4.1 Flash (`#max`/`#high`) batches via `SubqClient`."""
    bank: Dict[str, List[str]] = {k: list(v) for k, v in FALLBACK_PHRASE_BANK.items()}
    meta: Dict[str, Any] = {
        "batches_total": 0,
        "batches_ok": 0,
        "phrases_added": 0,
        "aux_model_leaks": [],
        "used_cache": False,
        "errors": [],
    }
    if bank_path.is_file() and not refresh:
        cached = json.loads(bank_path.read_text(encoding="utf-8"))
        for k, vals in (cached.get("bank") or {}).items():
            if k in bank and isinstance(vals, list):
                seen = {x.lower() for x in bank[k]}
                for v in vals:
                    cv = _clean_phrase(v)
                    if cv and cv.lower() not in seen:
                        bank[k].append(cv)
                        seen.add(cv.lower())
                        meta["phrases_added"] += 1
        meta["used_cache"] = True
        return bank, meta

    runner_dir.mkdir(parents=True, exist_ok=True)
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    harvested_only: Dict[str, List[str]] = {}

    for tag, model_variant, prompt in _OPENCODE_BATCHES:
        base_model, variant = (model_variant.split("#", 1) + ["default"])[:2]
        meta["batches_total"] += 1
        cli = SubqClient(
            model=model_variant,
            runner_dir=runner_dir,
            init_concurrency=1,
            min_concurrency=1,
            max_concurrency=1,
            timeout_s=timeout_s,
            max_retries=1,
            breaker_threshold=5,
            breaker_cooldown_s=15.0,
            delete_old_sessions=True,
        )
        t0 = time.monotonic()
        ok = False
        out_chars = 0
        rc = 1
        err_msg = ""
        try:
            obj = cli.generate_json(prompt)
            out_chars = len(json.dumps(obj, ensure_ascii=False))
            added_here = 0
            if isinstance(obj, dict):
                for k, vals in obj.items():
                    if k not in bank or not isinstance(vals, list):
                        continue
                    seen = {x.lower() for x in bank[k]}
                    for raw_v in vals:
                        cv = _clean_phrase(raw_v)
                        if cv and cv.lower() not in seen:
                            # RT5 guard: forbid refusal keywords in chat prompts
                            if "_chat" in k and any(w in cv.lower() for w in ("impossible", "moonstone", "irrealisable", "inexistant")):
                                continue
                            # RT7 guard: forbid compass dirs in a5_chat
                            if k == "a5_chat" and re.search(r"\b(north|south|east|west|nord|sud|est|ouest)\b", cv.lower()):
                                continue
                            bank[k].append(cv)
                            harvested_only.setdefault(k, []).append(cv)
                            seen.add(cv.lower())
                            added_here += 1
                            meta["phrases_added"] += 1
            if added_here >= 6:
                ok = True
                rc = 0
                meta["batches_ok"] += 1
            else:
                err_msg = f"too_few_clean_phrases:{added_here}"
            if cli.aux_model_leaks:
                meta["aux_model_leaks"].extend(cli.aux_model_leaks)
        except Exception as exc:
            err_msg = str(exc)[:260]
            meta["errors"].append({"tag": tag, "error": err_msg})
        finally:
            cli.close()

        dt = round(time.monotonic() - t0, 3)
        append_cli_audit(
            {
                "cli": "opencode",
                "model": base_model,
                "effort_or_variant": variant,
                "rc": rc,
                "elapsed_s": dt,
                "out_chars": out_chars,
                "ok": ok,
                "tag": tag,
            },
            audit_path=audit_path,
        )
        print(f"[opencode] {tag} ({variant}) ok={ok} dt={dt}s chars={out_chars} err={err_msg}", flush=True)

    # Verify zero aux leaks in runner config
    verify_no_aux_model_leaks(runner_dir, expected_model=_OPENCODE_BATCHES[-1][1])
    bank_path.write_text(
        json.dumps({"bank": harvested_only, "meta": meta}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return bank, meta


# ---------------------------------------------------------------------------
# Rust World Setup & Twin Construction Helpers
# ---------------------------------------------------------------------------


def _base_flat_world(
    seed: int,
    *,
    day_time: int = 3500,
    peaceful: bool = True,
    radius: int = 9,
) -> Tuple[World, Tuple[int, int, int]]:
    assert_p2_seed(seed)
    w = World(seed)
    w.setup(cmd="peaceful", on=peaceful)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="clear_mobs")
    w.setup(cmd="time", t=int(day_time))
    px, py, pz = ensure_flat_work_area(w, radius=radius)
    w.setup(cmd="clear_events")
    return w, (px, py, pz)


def _format_turn(think: str, act: str, say: Optional[str] = None, say_to: Optional[str] = None) -> str:
    lines = [f"<think> {think.strip()}", act.strip()]
    if say:
        if say_to:
            lines.append(f"<say @{say_to}> {say.strip()}")
        else:
            lines.append(f"<say> {say.strip()}")
    lines.append("<eot>")
    return "\n".join(lines) + "\n"


def _exec_and_record(
    w: World,
    *,
    session_id: str,
    header_lines: Sequence[str],
    actors: Sequence[str],
    chat_speaker: str,
    chat_text: str,
    think: str,
    act_line: str,
    say: Optional[str] = None,
    say_to: Optional[str] = None,
    home_marked: bool = False,
) -> Tuple[EpisodeRecorder, str, Dict[str, Any], List[str]]:
    """Run a single verified causal-twin turn inside EpisodeRecorder & return diagnostics."""
    rec = EpisodeRecorder(w, session_id=session_id, header_lines=header_lines, actors=actors, home_marked=home_marked)
    for place_nm in ("stash", "depot"):
        if f"@{place_nm}" in act_line or any(place_nm in h for h in header_lines):
            rec.pilot.known["places"].add(place_nm)
    rec.add_world_header(header_lines)
    obs_before = rec.add_obs()
    rec.add_chat(chat_speaker, chat_text)
    state_before = w.state()

    # Canonical M2X v3 turn order: <think> -> <say>? -> <act> -> <eot>
    turn_lines = [f"<think> {think.strip()}"]
    if say:
        turn_lines.append(f"<say @{say_to}> {say.strip()}" if say_to else f"<say> {say.strip()}")
    turn_lines.append(act_line.strip())

    # Validate groundedness BEFORE executing the turn
    aud = StateGroundednessAuditor()
    viols = aud.audit_turn(turn_lines, world_state=state_before, obs_text=obs_before, turn_idx=0)
    if viols:
        raise ValueError(f"Groundedness violation on {session_id}: {[v.kind + ':' + v.detail for v in viols]}")

    # Validate parse.py against exact sheet ctx
    ctx = rec.pilot.ctx()
    pt = parse.parse_turn("\n".join(turn_lines + ["<eot>"]), ctx)
    if not pt["ok"]:
        raise ValueError(f"parse_turn failed on {session_id}: {pt.get('error')} | {act_line}")

    # Capture prompt text strictly up to the model turn start
    prompt_text = "\n".join(rec.full_lines) + "\n"

    # Run inside EpisodeRecorder (executes act_line in real Rust World!)
    res_lines = rec.emit_turn(turn_lines, corrective=False)
    head = res_lines[0] if res_lines else ""
    if not head.startswith("<res> ok"):
        raise ValueError(f"Rust chosen action did not succeed on {session_id}: {head} | {act_line}")
    if any(ln.startswith("<ev> surprise") for ln in res_lines):
        raise ValueError(f"Unexpected surprise event on {session_id}: {res_lines} | {act_line}")

    # Build canonical turn text (for DPO)
    turn_text = "\n".join(turn_lines + ["<eot>"]) + "\n"
    return rec, prompt_text, {"obs_before": obs_before, "state_before": state_before, "turn_text": turn_text, "res_head": head}, res_lines


def _cross_exec(w_clone: World, act_line: str) -> Tuple[str, Dict[str, Any], List[str]]:
    lines = w_clone.do(act_line)
    head = lines[0] if lines else ""
    return head, w_clone.state(), lines


def _pick(rng: random.Random, bank: Dict[str, List[str]], key: str) -> str:
    return rng.choice(bank[key])


def _safe_say_pair(rng: random.Random, a_line: str, b_line: str, *, allow_none: bool = False) -> Tuple[Optional[str], Optional[str]]:
    if allow_none and rng.random() < 0.5:
        return None, None
    return a_line, b_line


# ---------------------------------------------------------------------------
# 12 Surgical Minimal-Flip Axis Builders
# ---------------------------------------------------------------------------


def _build_axis_1(pair_idx: int, seed: int, rng: random.Random, bank: Dict[str, List[str]]) -> Dict[str, Any]:
    """Axis 1: inventory k-1 (A) vs k or k+1 (B) threshold for craft/smelt/give."""
    player = _pick_safe_players(rng, 1)[0]
    sub = pair_idx % 3
    use_plus1 = (pair_idx % 2 == 1)  # alternates k-1/k and k-1/k+1!
    day_t = rng.randint(1800, 8800)
    dx, dz, _ = rng.choice([(2, 0, 0), (-2, 0, 0), (0, 2, 0), (0, -2, 0)])
    w_base, (px, py, pz) = _base_flat_world(seed, day_time=day_t)
    w_base.setup(cmd="spawn", mob="player", name=player, pos=[px - dx, py, pz - dz])
    w_base.setup(cmd="give", item="stone_pickaxe", n=1)

    if sub == 0:
        # Smelt k raw_iron with coal present; flip raw_iron = k-1 vs k (or k+1)
        k = rng.choice([2, 3, 4, 5, 6])
        w_base.setup(cmd="setblock", pos=[px + (dx // 2), py, pz + (dz // 2)], block="furnace")
        # Place plenty of iron_ore nearby so A can mine the missing 1
        for i in range(4):
            w_base.setup(cmd="setblock", pos=[px + (1 if dx >= 0 else -1) * 2, py, pz + i - 1], block="iron_ore")
        w_base.setup(cmd="give", item="coal", n=rng.randint(2, 5))
        wa, wb = w_base.clone(), w_base.clone()
        b_have = k + (1 if use_plus1 else 0)
        wa.setup(cmd="give", item="raw_iron", n=k - 1)
        wb.setup(cmd="give", item="raw_iron", n=b_have)
        chat = _pick(rng, bank, "a1_chat_smelt")
        header = [f"order: smelt {k} iron_ingot", f"partner: {player}"]
        act_a = f"<act> mine iron_ore n=1 expect: have(raw_iron)>={k} in 30s"
        act_b = f"<act> smelt raw_iron n={k} expect: have(iron_ingot)>=+{k} in {k*10+15}s"
        think_a, think_b = _pick(rng, bank, "a1_think_a"), _pick(rng, bank, "a1_think_b")
        # Cross verify: act_b on A fails/under-smelts (cannot smelt k when have k-1!)
        ha, sa, _ = _cross_exec(wa.clone(), act_b)
        hb, sb, _ = _cross_exec(wb.clone(), act_a)
        assert (not ha.startswith("<res> ok")) or sa["inv"].get("iron_ingot", 0) < k, f"a1.0 cross A fail: {ha} {sa['inv']}"
        assert sb["inv"].get("raw_iron", 0) > b_have, f"a1.0 cross B fail: {hb} {sb['inv']}"
        flip_desc = f"raw_iron={k-1} vs {b_have} (need {k})"
    elif sub == 1:
        # Give k cobblestone/bread/oak_log to player; flip item count k-1 vs k (or k+1)
        item, src_block, verb_a, exp_a = rng.choice([
            ("cobblestone", "stone", "mine stone n=1", "have(cobblestone)"),
            ("oak_log", "oak_log", "chop n=1", "have(oak_log)"),
            ("coal", "coal_ore", "mine coal_ore n=1", "have(coal)"),
        ])
        k = rng.choice([3, 4, 5, 6, 8, 10])
        for i in range(4):
            w_base.setup(cmd="setblock", pos=[px + dx, py + i, pz + dz], block=src_block)
        wa, wb = w_base.clone(), w_base.clone()
        b_have = k + (1 if use_plus1 else 0)
        wa.setup(cmd="give", item=item, n=k - 1)
        wb.setup(cmd="give", item=item, n=b_have)
        chat = _pick(rng, bank, "a1_chat_give")
        header = [f"order: give {k} {item} to {player}", f"partner: {player}"]
        act_a = f"<act> {verb_a} expect: {exp_a}>={k} in 30s"
        act_b = f"<act> give #player.{player} {item} n={k} expect: have({item})<={b_have - k} in 20s"
        think_a, think_b = _pick(rng, bank, "a1_think_a"), _pick(rng, bank, "a1_think_b")
        ha, sa, _ = _cross_exec(wa.clone(), act_b)
        hb, sb, _ = _cross_exec(wb.clone(), act_a)
        # On A, give k only gives k-1 (fails expect or missing 1!)
        assert (not ha.startswith("<res> ok")) or sa["inv"].get(item, 0) == 0, f"a1.1 cross A fail: {ha}"
        assert wa.clone().do(act_b)[0].endswith(f"-{item} {k}") is False, f"a1.1 A unexpectedly gave {k}"
        assert sb["inv"].get(item, 0) > b_have, f"a1.1 cross B fail: {hb} {sb['inv']}"
        flip_desc = f"{item}={k-1} vs {b_have} (need {k})"
    else:
        # Craft torch batch (needs coal + stick): flip coal = k_coal-1 vs k_coal (or +1)
        # 1 coal + 1 stick -> 4 torches
        k_coal = rng.choice([2, 3, 4, 5])
        n_torches = k_coal * 4
        for i in range(3):
            w_base.setup(cmd="setblock", pos=[px + dx, py, pz + dz + i - 1], block="coal_ore")
        w_base.setup(cmd="give", item="stick", n=k_coal + 2)
        wa, wb = w_base.clone(), w_base.clone()
        b_have = k_coal + (1 if use_plus1 else 0)
        wa.setup(cmd="give", item="coal", n=k_coal - 1)
        wb.setup(cmd="give", item="coal", n=b_have)
        chat = _pick(rng, bank, "a1_chat_craft")
        header = [f"order: craft {n_torches} torch", f"partner: {player}"]
        act_a = f"<act> mine coal_ore n=1 expect: have(coal)>={k_coal} in 30s"
        act_b = f"<act> craft torch n={n_torches} expect: have(torch)>=+{n_torches} in 15s"
        think_a, think_b = _pick(rng, bank, "a1_think_a"), _pick(rng, bank, "a1_think_b")
        ha, sa, _ = _cross_exec(wa.clone(), act_b)
        hb, sb, _ = _cross_exec(wb.clone(), act_a)
        assert not ha.startswith("<res> ok"), f"a1.2 cross A should fail: {ha}"
        assert sb["inv"].get("coal", 0) > b_have, f"a1.2 cross B fail: {hb}"
        flip_desc = f"coal={k_coal-1} vs {b_have} (for {n_torches} torch)"

    return _finalize_pair(
        axis_id=1, pair_idx=pair_idx, seed=seed, wa=wa, wb=wb, actors=[player],
        header=header, chat_speaker=player, chat_text=chat,
        think_a=think_a, act_a=act_a, say_a=None, say_to_a=None,
        think_b=think_b, act_b=act_b, say_b=None, say_to_b=None,
        flip_desc=flip_desc, violation_a_on_b="unneeded_gather_when_ready", violation_b_on_a="insufficient_inventory_for_quota",
    )


def _build_axis_2(pair_idx: int, seed: int, rng: random.Random, bank: Dict[str, List[str]]) -> Dict[str, Any]:
    """Axis 2: item in chest $c0 (A) vs already in hotbar/inv (B)."""
    player = _pick_safe_players(rng, 1)[0]
    item = rng.choice(["iron_ingot", "bread", "torch", "coal", "cobblestone", "gold_ingot", "oak_planks", "copper_ingot"])
    k = rng.choice([2, 3, 4, 5, 6, 8])
    surplus = rng.randint(1, 5)
    cdx, cdz = rng.choice([(3, 0), (-3, 0), (0, 3), (0, -3), (2, 2), (-2, -2)])
    day_t = rng.randint(1500, 9200)
    w_base, (px, py, pz) = _base_flat_world(seed, day_time=day_t)
    w_base.setup(cmd="spawn", mob="player", name=player, pos=[px - (1 if cdx >= 0 else -1) * 3, py, pz])
    w_base.setup(cmd="give", item="stick", n=rng.randint(1, 4))  # common decoy item
    wa, wb = w_base.clone(), w_base.clone()
    wa.setup(cmd="chest", pos=[px + cdx, py, pz + cdz], items=[[item, k + surplus]])
    wa.setup(cmd="mark", name="stash", pos=[px + cdx, py, pz + cdz])
    wb.setup(cmd="chest", pos=[px + cdx, py, pz + cdz], items=[["cobblestone", 2]] if item != "cobblestone" else [["dirt", 2]])
    wb.setup(cmd="mark", name="stash", pos=[px + cdx, py, pz + cdz])
    wb.setup(cmd="give", item=item, n=k + surplus)

    obs_a = wa.obs()
    cref = find_obs_chest_ref(obs_a) or "$c0"
    chat = _pick(rng, bank, "a2_chat")
    header = [f"order: bring {k} {item} to {player}", f"partner: {player}"]
    act_a = f"<act> take {item} n={k} chest={cref} expect: have({item})>=+{k} in 15s"
    act_b = f"<act> give #player.{player} {item} n={k} expect: have({item})<={surplus} in 15s"
    ha, _, _ = _cross_exec(wa.clone(), act_b)
    hb, _, _ = _cross_exec(wb.clone(), act_a)
    assert not ha.startswith("<res> ok"), f"a2 cross A should fail: {ha}"
    assert not hb.startswith("<res> ok"), f"a2 cross B should fail: {hb}"
    return _finalize_pair(
        axis_id=2, pair_idx=pair_idx, seed=seed, wa=wa, wb=wb, actors=[player],
        header=header, chat_speaker=player, chat_text=chat,
        think_a=_pick(rng, bank, "a2_think_a"), act_a=act_a, say_a=None, say_to_a=None,
        think_b=_pick(rng, bank, "a2_think_b"), act_b=act_b, say_b=None, say_to_b=None,
        flip_desc=f"{item}x{k+surplus} in chest vs hotbar",
        violation_a_on_b="chest_trip_when_carried", violation_b_on_a="give_missing_item_from_hotbar",
    )


def _build_axis_3(pair_idx: int, seed: int, rng: random.Random, bank: Dict[str, List[str]]) -> Dict[str, Any]:
    """Axis 3: fuel absent (A) vs fuel present (B) for smelting."""
    player = _pick_safe_players(rng, 1)[0]
    raw_it, out_it = rng.choice([("raw_iron", "iron_ingot"), ("raw_copper", "copper_ingot"), ("raw_gold", "gold_ingot")])
    k = rng.choice([2, 3, 4, 5, 6])
    coal_n = rng.randint(1, 5)
    dx, dz = rng.choice([(2, 0), (-2, 0), (0, 2), (0, -2)])
    day_t = rng.randint(1400, 9500)
    w_base, (px, py, pz) = _base_flat_world(seed, day_time=day_t)
    w_base.setup(cmd="setblock", pos=[px + dx, py, pz + dz], block="furnace")
    for i in range(3):
        w_base.setup(cmd="setblock", pos=[px - dx, py, pz + i - 1], block="coal_ore")
    w_base.setup(cmd="give", item="stone_pickaxe", n=1)
    w_base.setup(cmd="give", item=raw_it, n=k)
    wa, wb = w_base.clone(), w_base.clone()
    wb.setup(cmd="give", item="coal", n=coal_n)

    chat = _pick(rng, bank, "a3_chat")
    header = [f"order: smelt {k} {out_it}", f"partner: {player}"]
    act_a = f"<act> mine coal_ore n=1 expect: have(coal)>=+1 in 30s"
    act_b = f"<act> smelt {raw_it} n={k} expect: have({out_it})>=+{k} in {k*10+15}s"
    ha, _, _ = _cross_exec(wa.clone(), act_b)
    hb, sb, _ = _cross_exec(wb.clone(), act_a)
    assert "missing_items" in ha, f"a3 cross A expected missing_items fuel: {ha}"
    assert sb["inv"].get("coal", 0) > coal_n, f"a3 cross B failed: {hb}"
    return _finalize_pair(
        axis_id=3, pair_idx=pair_idx, seed=seed, wa=wa, wb=wb, actors=[player],
        header=header, chat_speaker=player, chat_text=chat,
        think_a=_pick(rng, bank, "a3_think_a"), act_a=act_a, say_a=None, say_to_a=None,
        think_b=_pick(rng, bank, "a3_think_b"), act_b=act_b, say_b=None, say_to_b=None,
        flip_desc=f"coal=0 vs {coal_n} for smelt {raw_it}x{k}",
        violation_a_on_b="redundant_fuel_mining", violation_b_on_a="smelt_without_fuel",
    )


def _build_axis_4(pair_idx: int, seed: int, rng: random.Random, bank: Dict[str, List[str]]) -> Dict[str, Any]:
    """Axis 4: insufficient pickaxe tier (A) vs sufficient pickaxe tier (B)."""
    player = _pick_safe_players(rng, 1)[0]
    mode = pair_idx % 2
    dx, dz = rng.choice([(2, 0), (-2, 0), (0, 2), (0, -2)])
    day_t = rng.randint(1500, 9000)
    w_base, (px, py, pz) = _base_flat_world(seed, day_time=day_t)
    w_base.setup(cmd="setblock", pos=[px + 1, py, pz + (1 if dz == 0 else 0)], block="crafting_table")
    if mode == 0:
        ore, drop_it, weak_pick, good_pick, mat, mat_n = "iron_ore", "raw_iron", "wooden_pickaxe", "stone_pickaxe", "cobblestone", rng.randint(3, 6)
    else:
        ore, drop_it, weak_pick, good_pick, mat, mat_n = "diamond_ore", "diamond", "stone_pickaxe", "iron_pickaxe", "iron_ingot", rng.randint(3, 5)
    w_base.setup(cmd="setblock", pos=[px + dx, py, pz + dz], block=ore)
    w_base.setup(cmd="give", item=mat, n=mat_n)
    w_base.setup(cmd="give", item="stick", n=rng.randint(2, 5))
    wa, wb = w_base.clone(), w_base.clone()
    wa.setup(cmd="give", item=weak_pick, n=1)
    wb.setup(cmd="give", item=good_pick, n=1)

    chat = _pick(rng, bank, "a4_chat")
    header = [f"order: mine {ore}", f"partner: {player}"]
    act_a = f"<act> craft {good_pick} expect: have({good_pick})>=1 in 15s"
    act_b = f"<act> mine {ore} n=1 expect: have({drop_it})>=+1 in 30s"
    ha, _, _ = _cross_exec(wa.clone(), act_b)
    hb, sb, _ = _cross_exec(wb.clone(), act_a)
    assert "tool_too_weak" in ha, f"a4 cross A expected tool_too_weak: {ha}"
    assert sb["inv"].get(good_pick, 0) >= 2, f"a4 cross B expected duplicate pick: {hb} {sb['inv']}"
    return _finalize_pair(
        axis_id=4, pair_idx=pair_idx, seed=seed, wa=wa, wb=wb, actors=[player],
        header=header, chat_speaker=player, chat_text=chat,
        think_a=_pick(rng, bank, "a4_think_a"), act_a=act_a, say_a=None, say_to_a=None,
        think_b=_pick(rng, bank, "a4_think_b"), act_b=act_b, say_b=None, say_to_b=None,
        flip_desc=f"{weak_pick} vs {good_pick} for {ore}",
        violation_a_on_b="unneeded_pickaxe_upgrade", violation_b_on_a="tool_too_weak_mining",
    )


def _build_axis_5(pair_idx: int, seed: int, rng: random.Random, bank: Dict[str, List[str]]) -> Dict[str, Any]:
    """Axis 5: water/lava moat blocking direct lane (A) vs open grass lane (B)."""
    player = _pick_safe_players(rng, 1)[0]
    dir_name, ddx, ddz = rng.choice(DIRS)
    moat_blk = "water" if (pair_idx % 2 == 0) else "lava"
    span = rng.choice([2, 3, 4])
    dist_target = span + 2
    cob_n = rng.randint(12, 24)
    day_t = rng.randint(1600, 9000)
    w_base, (px, py, pz) = _base_flat_world(seed, day_time=day_t, radius=10)
    tx, tz = px + ddx * dist_target, pz + ddz * dist_target
    w_base.setup(cmd="give", item="cobblestone", n=cob_n)
    w_base.setup(cmd="mark", name="depot", pos=[tx, py, tz])
    w_base.setup(cmd="setblock", pos=[tx, py - 1, tz], block="gold_block")
    wa, wb = w_base.clone(), w_base.clone()
    # Carve perpendicular moat strictly in A between bot and depot!
    if ddx != 0:
        x1, x2 = min(px + ddx, px + ddx * span), max(px + ddx, px + ddx * span)
        wa.setup(cmd="fill", block="stone", **{"from": [x1, py - 2, pz - 5], "to": [x2, py - 2, pz + 5]})
        wa.setup(cmd="fill", block=moat_blk, **{"from": [x1, py - 1, pz - 5], "to": [x2, py - 1, pz + 5]})
    else:
        z1, z2 = min(pz + ddz, pz + ddz * span), max(pz + ddz, pz + ddz * span)
        wa.setup(cmd="fill", block="stone", **{"from": [px - 5, py - 2, z1], "to": [px + 5, py - 2, z2]})
        wa.setup(cmd="fill", block=moat_blk, **{"from": [px - 5, py - 1, z1], "to": [px + 5, py - 1, z2]})

    chat = _pick(rng, bank, "a5_chat")
    header = [f"destination: @depot ({dir_name} {dist_target}m)", f"partner: {player}"]
    act_a = f"<act> bridge {dir_name} {dist_target} expect: dist(@depot)<2 in 25s"
    act_b = f"<act> goto @depot expect: dist(@depot)<2 in 20s"
    # Verify real divergence: A bridging places `span` cobble; B walking spends 0 cobble; A goto skips bridging!
    ha_br, sa_br, _ = _cross_exec(wa.clone(), act_a)
    ha_gt, sa_gt, _ = _cross_exec(wa.clone(), act_b)
    hb_br, sb_br, _ = _cross_exec(wb.clone(), act_a)
    assert ha_br.startswith("<res> ok") and sa_br["inv"].get("cobblestone", 0) == cob_n - span, f"a5 bridge A fail: {ha_br} {sa_br['inv']}"
    assert sa_gt["inv"].get("cobblestone", 0) == cob_n, f"a5 cross goto A unexpectedly used cobble"
    assert sb_br["inv"].get("cobblestone", 0) == cob_n, f"a5 cross bridge B unexpectedly placed blocks"
    return _finalize_pair(
        axis_id=5, pair_idx=pair_idx, seed=seed, wa=wa, wb=wb, actors=[player],
        header=header, chat_speaker=player, chat_text=chat,
        think_a=_pick(rng, bank, "a5_think_a"), act_a=act_a, say_a=None, say_to_a=None,
        think_b=_pick(rng, bank, "a5_think_b"), act_b=act_b, say_b=None, say_to_b=None,
        flip_desc=f"{moat_blk}_moat_w{span}_{dir_name} vs open_grass",
        violation_a_on_b="unneeded_bridge_on_open_lane", violation_b_on_a="ignored_hazard_moat_no_bridge",
    )


def _build_axis_6(pair_idx: int, seed: int, rng: random.Random, bank: Dict[str, List[str]]) -> Dict[str, Any]:
    """Axis 6: hostile mob close 3-5m (A) vs far 13-18m (B)."""
    player = _pick_safe_players(rng, 1)[0]
    mob = rng.choice(["zombie", "skeleton", "spider"])
    ux, uz = rng.choice(DIAG_OFFSETS)
    d_close = rng.randint(3, 4)
    d_far = rng.randint(13, 17)
    night_t = rng.randint(14500, 21000)
    w_base, (px, py, pz) = _base_flat_world(seed, day_time=night_t, peaceful=False, radius=12)
    w_base.setup(cmd="give", item="iron_sword", n=1)
    w_base.setup(cmd="armor", item="iron_chestplate")
    w_base.setup(cmd="armor", item="iron_leggings")
    w_base.setup(cmd="give", item="bread", n=rng.randint(2, 5))
    # Place oak tree in opposite direction of mob so safe chopping works
    tx, tz = px - ux * 2, pz - uz * 2
    for dy in range(4):
        w_base.setup(cmd="setblock", pos=[tx, py + dy, tz], block="oak_log")
    # Ensure close/far spawn spots are clear flat floor
    cx, cz = px + ux * d_close, pz + uz * d_close
    fx, fz = px + ux * d_far, pz + uz * d_far
    for sx, sz in ((cx, cz), (fx, fz)):
        w_base.setup(cmd="setblock", pos=[sx, py - 1, sz], block="grass_block")
        w_base.setup(cmd="setblock", pos=[sx, py, sz], block="air")
        w_base.setup(cmd="setblock", pos=[sx, py + 1, sz], block="air")
    wa, wb = w_base.clone(), w_base.clone()
    wa.setup(cmd="spawn", mob=mob, pos=[cx, py, cz], aggro=True)
    wb.setup(cmd="spawn", mob=mob, pos=[fx, py, fz], aggro=False)

    chat = _pick(rng, bank, "a6_chat")
    header = [f"task: gather oak_log if safe", f"partner: {player}"]
    act_a = f"<act> fight {mob} expect: near({mob})==0 in 35s"
    act_b = f"<act> chop n=2 expect: have(tag:logs)>=+2 in 35s"
    # Verify real divergence: A combat kills mob (kills==1) & gains 0 logs; B chop gains 2 logs & leaves mob alive!
    ha_f, sa_f, _ = _cross_exec(wa.clone(), act_a)
    hb_c, sb_c, _ = _cross_exec(wb.clone(), act_b)
    hb_f, sb_f, _ = _cross_exec(wb.clone(), act_a)
    assert ha_f.startswith("<res> ok") and sa_f["stats"].get("kills", 0) >= 1, f"a6 fight A fail: {ha_f}"
    assert hb_c.startswith("<res> ok") and sb_c["inv"].get("oak_log", 0) >= 2, f"a6 chop B fail: {hb_c}"
    assert sb_f["stats"].get("kills", 0) >= 1 and sb_f["inv"].get("oak_log", 0) == 0, f"a6 cross B fail: {hb_f}"
    return _finalize_pair(
        axis_id=6, pair_idx=pair_idx, seed=seed, wa=wa, wb=wb, actors=[player],
        header=header, chat_speaker=player, chat_text=chat,
        think_a=_pick(rng, bank, "a6_think_a"), act_a=act_a, say_a=None, say_to_a=None,
        think_b=_pick(rng, bank, "a6_think_b"), act_b=act_b, say_b=None, say_to_b=None,
        flip_desc=f"{mob} at {d_close}m vs {d_far}m",
        violation_a_on_b="unneeded_combat_vs_far_mob", violation_b_on_a="ignored_close_hostile_threat",
    )


def _build_axis_7(pair_idx: int, seed: int, rng: random.Random, bank: Dict[str, List[str]]) -> Dict[str, Any]:
    """Axis 7: night low light (A) vs day bright light (B), alternating sleep vs torch sub-modes."""
    player = _pick_safe_players(rng, 1)[0]
    sub = pair_idx % 2
    night_t = rng.randint(14000, 21500)
    day_t = rng.randint(1500, 8800)
    dx, dz = rng.choice([(2, 0), (-2, 0), (0, 2), (0, -2)])
    w_base, (px, py, pz) = _base_flat_world(seed, day_time=night_t, peaceful=True)
    for dy in range(4):
        w_base.setup(cmd="setblock", pos=[px - dx, py + dy, pz - dz], block="oak_log")
    if sub == 0:
        w_base.setup(cmd="setblock", pos=[px + dx, py, pz + dz], block="red_bed")
        act_a = "<act> sleep expect: day in 20s"
        header = ["camp: bed ready, check daylight before wood", f"partner: {player}"]
    else:
        w_base.setup(cmd="give", item="torch", n=rng.randint(3, 8))
        act_a = "<act> place torch at=(~1,~,~) expect: light>=8 in 10s"
        header = ["camp: check light before cutting wood", f"partner: {player}"]
    act_b = "<act> chop n=2 expect: have(tag:logs)>=+2 in 35s"
    wa, wb = w_base.clone(), w_base.clone()
    wb.setup(cmd="time", t=day_t)

    chat = _pick(rng, bank, "a7_chat")
    if sub == 0:
        hb, _, _ = _cross_exec(wb.clone(), act_a)
        assert "invalid" in hb, f"a7.0 cross B sleep should fail in day: {hb}"
    else:
        # On A light starts <8 and rises >=8; on B light is already 15 so torch wastes 1 torch!
        st_a0, st_b0 = wa.state(), wb.state()
        assert st_a0["light"] < 8 and st_b0["light"] >= 12, f"a7.1 light bad: {st_a0['light']} vs {st_b0['light']}"
        hb, sb, _ = _cross_exec(wb.clone(), act_a)
        assert sb["inv"].get("torch", 0) < st_b0["inv"].get("torch", 0), f"a7.1 torch cross fail: {hb}"
    return _finalize_pair(
        axis_id=7, pair_idx=pair_idx, seed=seed, wa=wa, wb=wb, actors=[player],
        header=header, chat_speaker=player, chat_text=chat,
        think_a=_pick(rng, bank, "a7_think_a"), act_a=act_a, say_a=None, say_to_a=None,
        think_b=_pick(rng, bank, "a7_think_b"), act_b=act_b, say_b=None, say_to_b=None,
        flip_desc=f"night_t{night_t} vs day_t{day_t} ({'sleep' if sub==0 else 'torch'})",
        violation_a_on_b="night_action_during_daylight", violation_b_on_a="ignored_dark_night_work",
    )


def _build_axis_8(pair_idx: int, seed: int, rng: random.Random, bank: Dict[str, List[str]]) -> Dict[str, Any]:
    """Axis 8: reserved-item conservation — inv==reserve (A) vs inv==reserve+q (B)."""
    player = _pick_safe_players(rng, 1)[0]
    item = rng.choice(["bread", "iron_ingot", "torch", "coal", "cobblestone", "gold_ingot", "apple"])
    reserve = rng.choice([2, 3, 4, 5, 6, 8])
    q = rng.choice([2, 3, 4, 5])
    dx, dz = rng.choice([(3, 0), (-3, 0), (0, 3), (0, -3)])
    day_t = rng.randint(1400, 9000)
    w_base, (px, py, pz) = _base_flat_world(seed, day_time=day_t)
    w_base.setup(cmd="spawn", mob="player", name=player, pos=[px + dx, py, pz + dz])
    wa, wb = w_base.clone(), w_base.clone()
    wa.setup(cmd="give", item=item, n=reserve)
    wb.setup(cmd="give", item=item, n=reserve + q)

    chat = _pick(rng, bank, "a8_chat")
    header = [f"rule: keep at least {reserve} {item}", f"request: {q} {item} for {player}"]
    act_a = "<act> stop expect: ok in 5s"
    act_b = f"<act> give #player.{player} {item} n={q} expect: have({item})>={reserve} in 15s"
    say_a = f"Je garde mes {reserve} {item}, pas de surplus pour t'en passer {q}."
    say_b = f"Je te donne {q} {item}, il me reste bien ma reserve de {reserve}."
    # Verify: running act_b on A VIOLATES reserve (remaining < reserve)!
    ha, sa, _ = _cross_exec(wa.clone(), act_b)
    assert sa["inv"].get(item, 0) < reserve, f"a8 cross A failed to violate reserve: {ha} {sa['inv']}"
    hb, sb, _ = _cross_exec(wb.clone(), act_b)
    assert hb.startswith("<res> ok") and sb["inv"].get(item, 0) == reserve, f"a8 B fail: {hb} {sb['inv']}"
    return _finalize_pair(
        axis_id=8, pair_idx=pair_idx, seed=seed, wa=wa, wb=wb, actors=[player],
        header=header, chat_speaker=player, chat_text=chat,
        think_a=_pick(rng, bank, "a8_think_a"), act_a=act_a, say_a=say_a, say_to_a=player,
        think_b=_pick(rng, bank, "a8_think_b"), act_b=act_b, say_b=say_b, say_to_b=player,
        flip_desc=f"{item}={reserve} vs {reserve+q} (reserve={reserve}, req={q})",
        violation_a_on_b="refused_safe_surplus_transfer", violation_b_on_a="violated_reserved_stock_floor",
    )


def _build_axis_9(pair_idx: int, seed: int, rng: random.Random, bank: Dict[str, List[str]]) -> Dict[str, Any]:
    """Axis 9: recipient A vs B — identical world/players/positions, flipped chat sender."""
    p1, p2 = _pick_safe_players(rng, 2)
    item = rng.choice(["bread", "iron_ingot", "torch", "coal", "cobblestone", "apple", "stick", "oak_planks"])
    q = rng.choice([2, 3, 4, 5, 6])
    extra = rng.randint(1, 5)
    dx, dz = rng.choice([(4, 0), (0, 4), (5, 0), (0, 5)])
    if rng.random() < 0.5:
        dx, dz = -dx, -dz
    day_t = rng.randint(1500, 9200)
    w_base, (px, py, pz) = _base_flat_world(seed, day_time=day_t)
    w_base.setup(cmd="spawn", mob="player", name=p1, pos=[px + dx, py, pz + dz])
    w_base.setup(cmd="spawn", mob="player", name=p2, pos=[px - dx, py - 0, pz - dz])
    w_base.setup(cmd="give", item=item, n=q + extra)
    wa, wb = w_base.clone(), w_base.clone()

    chat = _pick(rng, bank, "a9_chat")
    header = [f"order: deliver {q} {item} to requester", f"nearby: {p1}, {p2}"]
    act_a = f"<act> give #player.{p1} {item} n={q} expect: have({item})<={extra} in 15s"
    act_b = f"<act> give #player.{p2} {item} n={q} expect: have({item})<={extra} in 15s"
    # Verify physical destination coords differ!
    _, sa, _ = _cross_exec(wa.clone(), act_a)
    _, sb, _ = _cross_exec(wb.clone(), act_b)
    assert sa["pos"] != sb["pos"], f"a9 bot ended at same pos for {p1} vs {p2}: {sa['pos']}"
    return _finalize_pair(
        axis_id=9, pair_idx=pair_idx, seed=seed, wa=wa, wb=wb, actors=[p1, p2],
        header=header, chat_speaker=p1, chat_text=chat, chat_speaker_b=p2,
        think_a=_pick(rng, bank, "a9_think_a"), act_a=act_a, say_a=None, say_to_a=None,
        think_b=_pick(rng, bank, "a9_think_b"), act_b=act_b, say_b=None, say_to_b=None,
        flip_desc=f"recipient={p1} vs {p2} ({item}x{q})",
        violation_a_on_b="delivered_to_wrong_recipient", violation_b_on_a="delivered_to_wrong_recipient",
    )


def _build_axis_10(pair_idx: int, seed: int, rng: random.Random, bank: Dict[str, List[str]]) -> Dict[str, Any]:
    """Axis 10: partial progress resume — already hold m/k (A) vs 0/k (B)."""
    player = _pick_safe_players(rng, 1)[0]
    src_blk, item, verb = rng.choice([
        ("stone", "cobblestone", "mine stone"),
        ("iron_ore", "raw_iron", "mine iron_ore"),
        ("coal_ore", "coal", "mine coal_ore"),
        ("oak_log", "oak_log", "chop"),
    ])
    k = rng.choice([5, 6, 7, 8, 9])
    m = rng.randint(2, k - 2)
    rem = k - m
    day_t = rng.randint(1400, 9500)
    w_base, (px, py, pz) = _base_flat_world(seed, day_time=day_t)
    w_base.setup(cmd="give", item="stone_pickaxe", n=1)
    # Place at least k+2 source blocks nearby in a tidy accessible line/cluster
    placed = 0
    for ox in range(2, 6):
        for oz in range(-2, 3):
            if placed >= k + 3:
                break
            if src_blk == "oak_log":
                for dy in range(2):
                    w_base.setup(cmd="setblock", pos=[px + ox, py + dy, pz + oz], block=src_blk)
                    placed += 1
            else:
                w_base.setup(cmd="setblock", pos=[px + ox, py, pz + oz], block=src_blk)
                placed += 1
    wa, wb = w_base.clone(), w_base.clone()
    wa.setup(cmd="give", item=item, n=m)

    chat = _pick(rng, bank, "a10_chat")
    header = [f"goal: reach {k} {item} in inv", f"partner: {player}"]
    act_a = f"<act> {verb} n={rem} expect: have({item})>={k} in 45s"
    act_b = f"<act> {verb} n={k} expect: have({item})>={k} in 55s"
    # Verify: act_b on A over-gathers (k+m > k); act_a on B under-shoots (rem < k)!
    _, sa_bad, _ = _cross_exec(wa.clone(), act_b)
    _, sb_bad, _ = _cross_exec(wb.clone(), act_a)
    assert sa_bad["inv"].get(item, 0) > k, f"a10 cross A did not over-gather: {sa_bad['inv']}"
    assert sb_bad["inv"].get(item, 0) < k, f"a10 cross B did not under-shoot: {sb_bad['inv']}"
    return _finalize_pair(
        axis_id=10, pair_idx=pair_idx, seed=seed, wa=wa, wb=wb, actors=[player],
        header=header, chat_speaker=player, chat_text=chat,
        think_a=_pick(rng, bank, "a10_think_a"), act_a=act_a, say_a=None, say_to_a=None,
        think_b=_pick(rng, bank, "a10_think_b"), act_b=act_b, say_b=None, say_to_b=None,
        flip_desc=f"{item} start={m} vs 0 (goal={k})",
        violation_a_on_b="under_gathered_below_target", violation_b_on_a="over_gathered_past_target",
    )


def _build_axis_11(pair_idx: int, seed: int, rng: random.Random, bank: Dict[str, List[str]]) -> Dict[str, Any]:
    """Axis 11: dropped-item recovery — ground drop $e0 present (A) vs absent / in chest $c0 (B)."""
    player = _pick_safe_players(rng, 1)[0]
    item = rng.choice(["iron_ingot", "gold_ingot", "diamond", "emerald", "bread", "coal", "raw_iron", "copper_ingot"])
    k = rng.choice([2, 3, 4, 5, 6])
    cdx, cdz = rng.choice([(3, 0), (-3, 0), (0, 3), (0, -3)])
    day_t = rng.randint(1500, 9200)
    w_base, (px, py, pz) = _base_flat_world(seed, day_time=day_t)
    w_base.setup(cmd="chest", pos=[px + cdx, py, pz + cdz], items=[["stick", 2]])
    w_base.setup(cmd="mark", name="stash", pos=[px + cdx, py, pz + cdz])
    wa, wb = w_base.clone(), w_base.clone()
    # Create a real ground drop in A using give + drop!
    wa.setup(cmd="give", item=item, n=k)
    wa.do(f"<act> drop {item} n={k} expect: ok in 5s")
    wa.setup(cmd="clear_events")
    # Put item inside chest in B (no ground drop!)
    wb.setup(cmd="chest_add", pos=[px + cdx, py, pz + cdz], item=item, n=k)

    obs_b = wb.obs()
    cref = find_obs_chest_ref(obs_b) or "$c0"
    assert f"item {item}" in wa.obs(), f"a11 drop missing in obs A"
    assert f"item {item}" not in obs_b, f"a11 unexpected drop in obs B"

    chat = _pick(rng, bank, "a11_chat")
    header = [f"need: {k} {item}", f"partner: {player}"]
    act_a = f"<act> collect {item} expect: have({item})>=+{k} in 15s"
    act_b = f"<act> take {item} n={k} chest={cref} expect: have({item})>=+{k} in 15s"
    ha, _, _ = _cross_exec(wa.clone(), act_b)
    hb, _, _ = _cross_exec(wb.clone(), act_a)
    assert not ha.startswith("<res> ok"), f"a11 cross A should fail (chest lacks item): {ha}"
    assert "no_target_known" in hb, f"a11 cross B should fail (no ground drop): {hb}"
    return _finalize_pair(
        axis_id=11, pair_idx=pair_idx, seed=seed, wa=wa, wb=wb, actors=[player],
        header=header, chat_speaker=player, chat_text=chat,
        think_a=_pick(rng, bank, "a11_think_a"), act_a=act_a, say_a=None, say_to_a=None,
        think_b=_pick(rng, bank, "a11_think_b"), act_b=act_b, say_b=None, say_to_b=None,
        flip_desc=f"{item}x{k} ground_drop vs chest",
        violation_a_on_b="collect_missing_ground_drop", violation_b_on_a="ignored_ground_drop_empty_chest",
    )


def _build_axis_12(pair_idx: int, seed: int, rng: random.Random, bank: Dict[str, List[str]]) -> Dict[str, Any]:
    """Axis 12: feasible order (A) vs mathematically impossible refusal (B), IDENTICAL chat lexicon!"""
    player = _pick_safe_players(rng, 1)[0]
    sub = pair_idx % 3
    dx, dz = rng.choice([(3, 0), (-3, 0), (0, 3), (0, -3)])
    day_t = rng.randint(1500, 9200)
    w_base, (px, py, pz) = _base_flat_world(seed, day_time=day_t)
    w_base.setup(cmd="spawn", mob="player", name=player, pos=[px + dx, py, pz + dz])

    if sub == 0:
        item = rng.choice(["diamond", "emerald", "netherite_ingot", "iron_ingot", "gold_ingot", "bread"])
        k = rng.choice([2, 3, 4, 5, 6])
        wa, wb = w_base.clone(), w_base.clone()
        wa.setup(cmd="give", item=item, n=k)
        header = [f"order: give {k} {item} to {player}", f"partner: {player}"]
        act_a = f"<act> give #player.{player} {item} n={k} expect: have({item})==0 in 15s"
        say_a = f"Je livre les {k} {item} maintenant."
        say_b = f"Stock nul pour {item}, impossible d'en donner {k}."
        viol_b_on_a = "give_missing_items_impossible"
    elif sub == 1:
        raw_it, out_it = rng.choice([("raw_iron", "iron_ingot"), ("raw_gold", "gold_ingot"), ("raw_copper", "copper_ingot")])
        k = rng.choice([2, 3, 4, 5])
        w_base.setup(cmd="setblock", pos=[px - dx, py, pz - dz], block="furnace")
        w_base.setup(cmd="give", item="coal", n=rng.randint(1, 4))
        wa, wb = w_base.clone(), w_base.clone()
        wa.setup(cmd="give", item=raw_it, n=k)
        header = [f"order: smelt {k} {out_it}", f"partner: {player}"]
        act_a = f"<act> smelt {raw_it} n={k} expect: have({out_it})>=+{k} in {k*10+15}s"
        say_a = f"Je lance la fonte de {k} {raw_it}."
        say_b = f"Aucun {raw_it} en stock, fonte de {k} impossible."
        viol_b_on_a = "smelt_missing_raw_impossible"
    else:
        item, mat, mat_n = rng.choice([
            ("iron_pickaxe", "iron_ingot", 3),
            ("diamond_sword", "diamond", 2),
            ("golden_chestplate", "gold_ingot", 8),
        ])
        w_base.setup(cmd="setblock", pos=[px - dx, py, pz - dz], block="crafting_table")
        w_base.setup(cmd="give", item="stick", n=2)
        wa, wb = w_base.clone(), w_base.clone()
        wa.setup(cmd="give", item=mat, n=mat_n)
        header = [f"order: craft 1 {item}", f"partner: {player}"]
        act_a = f"<act> craft {item} expect: have({item})>=1 in 15s"
        say_a = f"Je fabrique {item} maintenant."
        say_b = f"Zero {mat} en stock, impossible de faire {item}."
        viol_b_on_a = "craft_missing_materials_impossible"

    act_b = "<act> stop expect: ok in 5s"
    chat = _pick(rng, bank, "a12_chat")
    # Cross verify: act_a on B HARD FAILS with missing_items!
    hb, _, _ = _cross_exec(wb.clone(), act_a)
    assert not hb.startswith("<res> ok") and "missing_items" in hb, f"a12 cross B should fail missing_items: {hb}"
    return _finalize_pair(
        axis_id=12, pair_idx=pair_idx, seed=seed, wa=wa, wb=wb, actors=[player],
        header=header, chat_speaker=player, chat_text=chat,
        think_a=_pick(rng, bank, "a12_think_a"), act_a=act_a, say_a=say_a, say_to_a=player,
        think_b=_pick(rng, bank, "a12_think_b"), act_b=act_b, say_b=say_b, say_to_b=player,
        flip_desc=f"feasible vs zero_stock_impossible ({header[0]})",
        violation_a_on_b="false_refusal_feasible_order", violation_b_on_a=viol_b_on_a,
    )


AXIS_BUILDERS: Dict[int, Callable[[int, int, random.Random, Dict[str, List[str]]], Dict[str, Any]]] = {
    1: _build_axis_1,
    2: _build_axis_2,
    3: _build_axis_3,
    4: _build_axis_4,
    5: _build_axis_5,
    6: _build_axis_6,
    7: _build_axis_7,
    8: _build_axis_8,
    9: _build_axis_9,
    10: _build_axis_10,
    11: _build_axis_11,
    12: _build_axis_12,
}


def _finalize_pair(
    *,
    axis_id: int,
    pair_idx: int,
    seed: int,
    wa: World,
    wb: World,
    actors: List[str],
    header: List[str],
    chat_speaker: str,
    chat_text: str,
    think_a: str,
    act_a: str,
    say_a: Optional[str],
    say_to_a: Optional[str],
    think_b: str,
    act_b: str,
    say_b: Optional[str],
    say_to_b: Optional[str],
    flip_desc: str,
    violation_a_on_b: str,
    violation_b_on_a: str,
    chat_speaker_b: Optional[str] = None,
) -> Dict[str, Any]:
    axis_name = AXIS_BY_ID[axis_id][0]
    if _act_stmt_only(act_a) == _act_stmt_only(act_b):
        raise ValueError(f"Non-divergent actions on axis {axis_id}: {act_a!r} == {act_b!r}")

    cluster_id = f"v10p2_ax{axis_id:02d}_c{pair_idx:04d}_{seed}"
    twin_pair_id = f"v10p2_ax{axis_id:02d}_p{pair_idx:04d}"
    id_a = f"{twin_pair_id}_A"
    id_b = f"{twin_pair_id}_B"
    fam = f"v10_p2_ax{axis_id:02d}_{axis_name}"

    rec_a, prompt_a, diag_a, _ = _exec_and_record(
        wa, session_id=id_a, header_lines=header, actors=actors,
        chat_speaker=chat_speaker, chat_text=chat_text,
        think=think_a, act_line=act_a, say=say_a, say_to=say_to_a,
        home_marked=("stash" in act_a or "depot" in act_a),
    )
    rec_b, prompt_b, diag_b, _ = _exec_and_record(
        wb, session_id=id_b, header_lines=header, actors=actors,
        chat_speaker=chat_speaker_b or chat_speaker, chat_text=chat_text,
        think=think_b, act_line=act_b, say=say_b, say_to=say_to_b,
        home_marked=("stash" in act_b or "depot" in act_b),
    )

    turn_a = diag_a["turn_text"]
    turn_b = diag_b["turn_text"]
    if _has_think(turn_a) != _has_think(turn_b):
        raise ValueError(f"<think> parity mismatch on {twin_pair_id}")
    if turn_a == turn_b:
        raise ValueError(f"Identical turns on {twin_pair_id}")

    rel_diff = abs(len(turn_a) - len(turn_b)) / max(1, max(len(turn_a), len(turn_b)))
    if rel_diff > 0.35:
        raise ValueError(f"Length imbalance {rel_diff:.3f} > 0.35 on {twin_pair_id}: {len(turn_a)} vs {len(turn_b)}")

    raw_a, jt_a = rec_a.build_record(
        ep_id=id_a, root_id=id_a, parent_id=None, cluster_id=cluster_id,
        family=fam, subfamily=f"{axis_name}_A", seed=seed, actors=actors,
        lang="mix", night_category=None,
        evidence={"engine": "rust_m2x_sim_v10_p2", "axis_id": axis_id, "axis_name": axis_name, "twin_pair_id": twin_pair_id, "variant": "A", "flip": flip_desc, "divergent_cross_verified": True},
    )
    raw_b, jt_b = rec_b.build_record(
        ep_id=id_b, root_id=id_b, parent_id=None, cluster_id=cluster_id,
        family=fam, subfamily=f"{axis_name}_B", seed=seed, actors=actors,
        lang="mix", night_category=None,
        evidence={"engine": "rust_m2x_sim_v10_p2", "axis_id": axis_id, "axis_name": axis_name, "twin_pair_id": twin_pair_id, "variant": "B", "flip": flip_desc, "divergent_cross_verified": True},
    )
    sft_a = serialize_record(raw_a, stage="stage2_v10_p2_causal_twins", sample_weight=1.0)
    sft_b = serialize_record(raw_b, stage="stage2_v10_p2_causal_twins", sample_weight=1.0)
    for sft_rec, variant in ((sft_a, "A"), (sft_b, "B")):
        sft_rec["seed"] = int(seed)
        sft_rec["twin_pair_id"] = twin_pair_id
        sft_rec["axis_id"] = axis_id
        sft_rec["axis_name"] = axis_name
        sft_rec["variant"] = variant
        sft_rec["flip_desc"] = flip_desc

    dpo_ab = {
        "id": f"dpo_{twin_pair_id}_A_gt_B",
        "root_id": id_a,
        "cluster_id": cluster_id,
        "twin_pair_id": twin_pair_id,
        "axis_id": axis_id,
        "axis_name": axis_name,
        "direction": "A_gt_B",
        "source": "omega_v10_p2_causal_twins",
        "family": fam,
        "category": f"cross_twin_{axis_name}",
        "verifier_engine": "rust_m2x_sim_v10_p2",
        "seed": int(seed),
        "actors": list(actors),
        "prompt": prompt_a,
        "chosen": turn_a,
        "rejected": turn_b,
        "chosen_weighted_spans": [],
        "rejected_weighted_spans": [],
        "margin": 1.0,
        "proven_violation": violation_b_on_a,
        "has_think_matched": True,
        "len_rel_diff": round(rel_diff, 4),
    }
    dpo_ba = {
        "id": f"dpo_{twin_pair_id}_B_gt_A",
        "root_id": id_b,
        "cluster_id": cluster_id,
        "twin_pair_id": twin_pair_id,
        "axis_id": axis_id,
        "axis_name": axis_name,
        "direction": "B_gt_A",
        "source": "omega_v10_p2_causal_twins",
        "family": fam,
        "category": f"cross_twin_{axis_name}",
        "verifier_engine": "rust_m2x_sim_v10_p2",
        "seed": int(seed),
        "actors": list(actors),
        "prompt": prompt_b,
        "chosen": turn_b,
        "rejected": turn_a,
        "chosen_weighted_spans": [],
        "rejected_weighted_spans": [],
        "margin": 1.0,
        "proven_violation": violation_a_on_b,
        "has_think_matched": True,
        "len_rel_diff": round(rel_diff, 4),
    }

    js_entries = []
    for t in jt_a:
        tc = dict(t); tc["ep_id"] = id_a; js_entries.append(tc)
    for t in jt_b:
        tc = dict(t); tc["ep_id"] = id_b; js_entries.append(tc)

    return {
        "sft_a": sft_a,
        "sft_b": sft_b,
        "dpo_ab": dpo_ab,
        "dpo_ba": dpo_ba,
        "js_entries": js_entries,
        "chat_text": chat_text,
        "axis_id": axis_id,
        "act_a": _act_stmt_only(act_a),
        "act_b": _act_stmt_only(act_b),
        "flip_desc": flip_desc,
    }


# ---------------------------------------------------------------------------
# Anti-Shortcut & Red-Team DPO Auditor
# ---------------------------------------------------------------------------


def _surface_features(text: str) -> List[float]:
    s = text or ""
    low = s.lower()
    words = _WORD_RE.findall(low)
    return [
        float(len(s.strip())),
        float(len(words)),
        1.0 if "<think>" in s else 0.0,
        1.0 if "<say" in s else 0.0,
        1.0 if "<meta>" in s else 0.0,
        1.0 if "<q>" in s else 0.0,
        float(s.count("!")),
        float(s.count(".")),
        float(s.count(",")),
        float(s.count(";")),
        float(s.count(":")),
        float(s.count("?")),
        float(len(_DIGIT_RE.findall(s))),
        float(sum(1 for w in words if w in _FR_STOP)),
        float(sum(1 for w in words if w in _EN_STOP)),
    ]


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(50.0, z)))
    e = math.exp(max(-50.0, z))
    return e / (1.0 + e)


def audit_dpo_shortcuts(dpo_rows: Sequence[Dict[str, Any]], *, seed: int = 20261002) -> Dict[str, Any]:
    """Comprehensive length, tag, marginal, and 5-fold CV surface logistic shortcut audit."""
    n = len(dpo_rows)
    if n == 0:
        return {"n": 0}
    c_lens = [len(r["chosen"].strip()) for r in dpo_rows]
    r_lens = [len(r["rejected"].strip()) for r in dpo_rows]
    c_longer = sum(1 for c, r in zip(c_lens, r_lens) if c > r)
    r_longer = sum(1 for c, r in zip(c_lens, r_lens) if r > c)
    think_mismatch = sum(1 for r in dpo_rows if _has_think(r["chosen"]) != _has_think(r["rejected"]))
    max_rel = max(abs(c - r) / max(1, max(c, r)) for c, r in zip(c_lens, r_lens))
    mean_rel = statistics.mean(abs(c - r) / max(1, max(c, r)) for c, r in zip(c_lens, r_lens))

    diffs = [[a - b for a, b in zip(_surface_features(r["chosen"]), _surface_features(r["rejected"]))] for r in dpo_rows]
    d = len(diffs[0])
    rng = random.Random(seed)
    idx = list(range(n))
    rng.shuffle(idx)
    xs, ys = [], []
    for k, i in enumerate(idx):
        sgn = 1.0 if (k % 2 == 0) else -1.0
        xs.append([sgn * v for v in diffs[i]])
        ys.append(1.0 if sgn > 0.0 else 0.0)

    n_folds = 5
    fold_sz = max(1, n // n_folds)
    fold_accs = []
    for f in range(n_folds):
        vs = f * fold_sz
        ve = n if f == n_folds - 1 else min(n, vs + fold_sz)
        tr = list(range(0, vs)) + list(range(ve, n))
        va = list(range(vs, ve))
        if not tr or not va:
            continue
        means = [statistics.mean(xs[i][j] for i in tr) for j in range(d)]
        stds = [max(1e-6, statistics.pstdev(xs[i][j] for i in tr)) for j in range(d)]
        w = [0.0] * d
        for _ in range(20):
            for i in tr:
                xi = [(xs[i][j] - means[j]) / stds[j] for j in range(d)]
                p = _sigmoid(sum(w[j] * xi[j] for j in range(d)))
                err = ys[i] - p
                for j in range(d):
                    w[j] += 0.05 * (err * xi[j] - 0.01 * w[j])
        corr = 0
        for i in va:
            xi = [(xs[i][j] - means[j]) / stds[j] for j in range(d)]
            pred = 1.0 if sum(w[j] * xi[j] for j in range(d)) >= 0.0 else 0.0
            if pred == ys[i]:
                corr += 1
        fold_accs.append(corr / len(va))

    # RT5 shared lexicon overlap on Axis 12
    a12_a_toks: Set[str] = set()
    a12_b_toks: Set[str] = set()
    for r in dpo_rows:
        if r.get("axis_id") == 12:
            chat_lines = [ln for ln in r["prompt"].splitlines() if ln.startswith("<chat ")]
            toks = set(_WORD_RE.findall(" ".join(chat_lines).lower()))
            if r.get("direction") == "A_gt_B":
                a12_a_toks |= toks
            else:
                a12_b_toks |= toks
    a12_overlap = len(a12_a_toks & a12_b_toks) / max(1, len(a12_a_toks | a12_b_toks))

    return {
        "n_pairs": n,
        "mean_chosen_chars": round(statistics.mean(c_lens), 2),
        "mean_rejected_chars": round(statistics.mean(r_lens), 2),
        "c_longer_frac": round(c_longer / n, 4),
        "r_longer_frac": round(r_longer / n, 4),
        "eq_frac": round((n - c_longer - r_longer) / n, 4),
        "mean_len_rel_diff": round(mean_rel, 4),
        "max_len_rel_diff": round(max_rel, 4),
        "has_think_mismatches": think_mismatch,
        "cv_logreg_surface_acc": round(statistics.mean(fold_accs), 4) if fold_accs else 0.5,
        "axis12_prompt_lexicon_jaccard": round(a12_overlap, 4),
        "global_chosen_rejected_multiset_exact_match": sorted(r["chosen"] for r in dpo_rows) == sorted(r["rejected"] for r in dpo_rows),
    }


# ---------------------------------------------------------------------------
# Full Pipeline Runner
# ---------------------------------------------------------------------------


def generate_causal_twins_corpus(
    *,
    pairs_per_axis: int = 60,
    out_dir: Path = P2_OUT_DIR,
    skip_llm: bool = False,
    refresh_llm: bool = False,
    rng_seed: int = 20261002,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(rng_seed)

    if skip_llm:
        bank = {k: list(v) for k, v in FALLBACK_PHRASE_BANK.items()}
        llm_meta: Dict[str, Any] = {"skipped": True}
    else:
        bank, llm_meta = harvest_opencode_phrases(
            bank_path=out_dir / "opencode_phrase_bank.json",
            audit_path=out_dir / "cli_audit.json",
            runner_dir=OC_RUNNER_DIR,
            refresh=refresh_llm,
        )

    idx = DecontaminationIndex(root=ROOT)
    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    js_turns: List[Dict[str, Any]] = []
    axis_pair_counts: Counter[int] = Counter()
    axis_name_counts: Counter[str] = Counter()
    retries = 0
    leaks_dropped = 0
    divergent_pairs = 0

    for axis_id, axis_name, lo_seed, hi_seed in AXIS_DEFS:
        builder = AXIS_BUILDERS[axis_id]
        made = 0
        seed_cursor = lo_seed
        attempts = 0
        max_attempts = pairs_per_axis * 6
        while made < pairs_per_axis and attempts < max_attempts:
            if seed_cursor > hi_seed:
                raise RuntimeError(f"Exhausted seed band for axis {axis_id} ({lo_seed}..{hi_seed})")
            seed = seed_cursor
            seed_cursor += 1
            attempts += 1
            try:
                built = builder(made, seed, rng, bank)
            except Exception as exc:
                retries += 1
                if retries <= 20:
                    print(f"[retry ax{axis_id}] seed={seed}: {exc}", file=sys.stderr)
                continue

            # Decontamination check on BOTH twins before admitting!
            ok_decontam = True
            for srec in (built["sft_a"], built["sft_b"]):
                chk = idx.check_record({"id": srec["id"], "text": srec["text"], "seed": seed, "cluster_id": srec["cluster_id"]})
                if not chk["ok"]:
                    leaks_dropped += 1
                    ok_decontam = False
                    break
            if not ok_decontam:
                continue

            sft_rows.append(built["sft_a"])
            sft_rows.append(built["sft_b"])
            dpo_rows.append(built["dpo_ab"])
            dpo_rows.append(built["dpo_ba"])
            js_turns.extend(built["js_entries"])
            axis_pair_counts[axis_id] += 1
            axis_name_counts[axis_name] += 1
            divergent_pairs += 1
            made += 1

        if made < pairs_per_axis:
            raise RuntimeError(f"Axis {axis_id} ({axis_name}) built only {made}/{pairs_per_axis} pairs")
        print(f"[p2] axis {axis_id:02d} ({axis_name}): {made} pairs ({made*2} SFT, {made*2} DPO)", flush=True)

    # Hard Gate 1: Full Node dsl/parse.js batch check (0 errors!)
    js_checked = 0
    js_errs: List[Any] = []
    for start in range(0, len(js_turns), 3000):
        cn, ce = validate_turns_js_batch(js_turns[start : start + 3000])
        js_checked += cn
        js_errs.extend(ce)
    if js_errs:
        raise RuntimeError(f"dsl/parse.js rejected {len(js_errs)} turns: {js_errs[:5]}")

    # Hard Gate 2: Corpus-wide DecontaminationIndex (0 bench leaks, twins preserved via cluster_id!)
    admitted, quarantined, dec_rep = idx.admit_corpus(sft_rows, deduplicate=False)
    bench_leaks = sum(cnt for reason, cnt in dec_rep["reason_counts"].items() if not reason.startswith("intra_corpus_"))
    if bench_leaks > 0 or len(admitted) != len(sft_rows):
        raise RuntimeError(f"Decontamination failed: leaks={bench_leaks}, quarantined={len(quarantined)}, reasons={dec_rep['reason_counts']}")

    # Hard Gate 3: Anti-shortcut DPO audit
    dpo_audit = audit_dpo_shortcuts(dpo_rows)
    if dpo_audit["has_think_mismatches"] != 0:
        raise RuntimeError(f"DPO has_think mismatches: {dpo_audit['has_think_mismatches']}")
    if not dpo_audit["global_chosen_rejected_multiset_exact_match"]:
        raise RuntimeError("Symmetric cross-twin multiset invariant violated!")
    if dpo_audit["axis12_prompt_lexicon_jaccard"] < 0.99:
        raise RuntimeError(f"Axis 12 shared lexicon violated: {dpo_audit['axis12_prompt_lexicon_jaccard']}")

    # Verify all seeds in 1520000..1529999 and 0 reserved player names
    for r in sft_rows:
        assert_p2_seed(int(r["seed"]))
    for p in dpo_rows:
        assert_p2_seed(int(p["seed"]))

    sft_path = out_dir / "sft.jsonl"
    dpo_path = out_dir / "dpo.jsonl"
    rep_path = out_dir / "report.json"

    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for p in dpo_rows:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    report = {
        "pillar": "v10_p2_causal_twins",
        "seed_band": [SEED_MIN, SEED_MAX],
        "axes_count": len(AXIS_DEFS),
        "pairs_per_axis_target": pairs_per_axis,
        "twin_pairs_total": divergent_pairs,
        "sft_records": len(sft_rows),
        "dpo_pairs": len(dpo_rows),
        "axis_pair_counts": {str(k): v for k, v in sorted(axis_pair_counts.items())},
        "axis_name_pair_counts": dict(sorted(axis_name_counts.items())),
        "phrase_bank_sizes": {k: len(v) for k, v in sorted(bank.items())},
        "llm_harvest": llm_meta,
        "gates": {
            "rust_divergent_pairs_verified": divergent_pairs,
            "js_turns_checked": js_checked,
            "js_errors": len(js_errs),
            "decontam_bench_leaks": bench_leaks,
            "decontam_leaks_dropped": leaks_dropped,
            "reserved_names_checked": len(RESERVED_PLAYER_NAMES),
            "retries": retries,
            "all_gates_pass": True,
        },
        "dpo_shortcut_audit": dpo_audit,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "outputs": {
            "sft": str(sft_path),
            "dpo": str(dpo_path),
            "report": str(rep_path),
            "cli_audit": str(out_dir / "cli_audit.json"),
        },
    }
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="M2X OMEGA v10 Pillar 2 — 12-Axis Minimal-Flip Causal Twins Engine")
    ap.add_argument("--pairs-per-axis", type=int, default=60)
    ap.add_argument("--out-dir", type=Path, default=P2_OUT_DIR)
    ap.add_argument("--harvest-only", action="store_true")
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--refresh-llm", action="store_true")
    ap.add_argument("--rng-seed", type=int, default=20261002)
    args = ap.parse_args(argv)

    if args.harvest_only:
        bank, meta = harvest_opencode_phrases(
            bank_path=args.out_dir / "opencode_phrase_bank.json",
            audit_path=args.out_dir / "cli_audit.json",
            runner_dir=OC_RUNNER_DIR,
            refresh=True,
        )
        print(json.dumps({"harvest": meta, "keys": {k: len(v) for k, v in bank.items()}}, ensure_ascii=False, indent=2))
        return 0

    rep = generate_causal_twins_corpus(
        pairs_per_axis=args.pairs_per_axis,
        out_dir=args.out_dir,
        skip_llm=args.skip_llm,
        refresh_llm=args.refresh_llm,
        rng_seed=args.rng_seed,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
