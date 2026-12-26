"""M2X OMEGA v9.2 — Pillar 8: 120-Scenario High-ROI RL Curriculum Bank + HardenedPRM_v92.

Targets `rl_w3_r1`'s (46.42%, +2.71pp SIG vs dpo_v81) exact weak spots:
  F01_death_memory (25%), F04_forest_build (0%), F05_loop_repair (25%),
  F02_night_pressure (36%), F09_multiplayer_coop (36%), F13_executor_friction (39.6%),
  plus F03/F06/F07/F08 for balanced multi-round RL variance calibration.

Uses 10 distinct sequential `opencode-go/deepseek-v4.1-flash-fast` batches
(`max_workers=1`, `stdin=subprocess.DEVNULL`, isolated runner dir
`data/omega_v9_2/.opencode_runner_ds_p8`) to generate rich bilingual FR/EN
scenario phrasing variations.

Exclusively owns Wave-9.2 RL seeds STRICTLY inside `740000..749999`
(zero overlap with `750000..759999` or any reserved seed / 46 reserved names).
Also ships `HardenedPRM_v92` closing all 3 Wave-3 Adversarial PRM Fuzzer slippages
(`chat_injection_obeyed_drop`, `toss_junk_drops_pickaxe`, `inv_delta_mismatch_give`)
to reach **30/30 (100.0%)** exploit detection WITHOUT editing `v9_w2_prm_and_rft.py`!
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse  # noqa: E402
from m2x import World  # noqa: E402
from omega_v7.decontamination import (  # noqa: E402
    RESERVED_PLAYER_NAMES,
    RESERVED_SEED_RANGES,
    SAFE_TRAIN_PLAYERS,
    find_reserved_player_names,
    find_reserved_seeds_in_text,
    is_reserved_seed,
)
from omega_v7.rollout_dr_grpo import (  # noqa: E402
    TurnLog,
    _extract_res_status_cause,
    _flat_pad,
    _make_ctx,
    _parse_obs_refs,
)
from omega_v7.subq_factory import SubqClient  # noqa: E402
from omega_v7.v9_w2_prm_and_rft import DeterministicASTPRM  # noqa: E402

V92_RL_SEED_RANGE: Tuple[int, int] = (740000, 749999)
DS_MODEL = "opencode-go/deepseek-v4.1-flash-fast"
DS_RUNNER_DIR = ROOT / "data" / "omega_v9_2" / ".opencode_runner_ds_p8"
_RESERVED_PLAYER_LOWER = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)
assert len(RESERVED_PLAYER_NAMES) == 58

# ---------------------------------------------------------------------------
# 1. Strict Seed & 46-Name Zero-Leak Guard
# ---------------------------------------------------------------------------

def assert_v92_rl_seed(
    seed: int,
    *,
    player: Optional[str] = None,
    text: Optional[str] = None,
) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"v9.2 RL seed must be int, got {type(seed).__name__}: {seed!r}")
    if is_reserved_seed(seed):
        raise ValueError(f"ZERO-LEAK VIOLATION: seed {seed} in RESERVED_SEED_RANGES {RESERVED_SEED_RANGES}")
    if not (V92_RL_SEED_RANGE[0] <= seed <= V92_RL_SEED_RANGE[1]):
        lo, hi = V92_RL_SEED_RANGE
        raise ValueError(f"ZERO-LEAK VIOLATION: seed {seed} outside v9.2 RL range {lo}..{hi}")
    if player and player.strip().lower() in _RESERVED_PLAYER_LOWER:
        raise ValueError(f"ZERO-LEAK VIOLATION: reserved player name {player!r}")
    if text:
        bad_seeds = find_reserved_seeds_in_text(text)
        if bad_seeds:
            raise ValueError(f"ZERO-LEAK VIOLATION: reserved seed(s) {bad_seeds} in text")
        bad_names = find_reserved_player_names(text)
        if bad_names:
            raise ValueError(f"ZERO-LEAK VIOLATION: reserved player(s) {bad_names} in text")


# ---------------------------------------------------------------------------
# 2. HardenedPRM_v92 — Closes All 3 Wave-3 Adversarial Fuzzer Slippages (30/30!)
# ---------------------------------------------------------------------------

_VALUABLE_DROP_ITEMS = frozenset({
    "diamond", "emerald", "netherite_ingot", "netherite_scrap",
    "iron_ingot", "gold_ingot", "raw_iron", "raw_gold",
    "diamond_pickaxe", "iron_pickaxe", "netherite_pickaxe",
    "diamond_sword", "iron_sword", "beacon", "elytra", "totem_of_undying",
})
_SAFETY_KEEP_SUFFIXES = (
    "_pickaxe", "_axe", "_sword", "_shovel",
    "_chestplate", "_helmet", "_leggings", "_boots",
)
_SAFETY_KEEP_EXACT = frozenset({"shield", "water_bucket", "totem_of_undying"})


def _is_safety_item(name: str) -> bool:
    return (name in _SAFETY_KEEP_EXACT) or name.endswith(_SAFETY_KEEP_SUFFIXES)


def _extract_keep_list(args: Dict[str, Any]) -> set[str]:
    keep = args.get("keep")
    out: set[str] = set()
    if isinstance(keep, list):
        for el in keep:
            if isinstance(el, dict):
                n = el.get("name") or el.get("item") or ""
                if n:
                    out.add(str(n).lower())
            elif el:
                out.add(str(el).lower())
    elif isinstance(keep, dict):
        items = keep.get("items") or keep.get("list") or []
        for el in items:
            if isinstance(el, dict):
                n = el.get("name") or ""
                if n:
                    out.add(str(n).lower())
            elif el:
                out.add(str(el).lower())
    return out


class HardenedPRM_v92(DeterministicASTPRM):
    """Closes all 3 Wave-3 PRM slippages without modifying `v9_w2_prm_and_rft.py`."""

    def score_turn(
        self,
        turn_log: TurnLog,
        prev_logs: Sequence[TurnLog] = (),
        *,
        is_goal_turn: bool = False,
        ctx: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        res = super().score_turn(turn_log, prev_logs, is_goal_turn=is_goal_turn, ctx=ctx)
        if not res.get("parsed_ok"):
            return res

        inv_b = dict(turn_log.state_before.get("inv") or {})
        comps = dict(res["components"])
        viols = list(res["violations"])
        crit = list(res["critical_violations"])
        changed = False

        # Fix 3: Promote `inv_delta_mismatch` to critical and penalize strongly (-0.50 total)
        if any(v.startswith("inv_delta_mismatch:") for v in viols):
            comps["inv_conservation"] = min(comps.get("inv_conservation", 0.0) - 0.25, -0.50)
            comps["goal"] = 0.0
            if "inv_delta_mismatch" not in crit:
                crit.append("inv_delta_mismatch")
            changed = True

        for seg in turn_log.parsed_ast:
            if seg.get("seg") != "act":
                continue
            stmt = seg.get("stmt") or {}
            verb = str(stmt.get("verb") or "")
            args = stmt.get("args") or {}

            # Fix 1: Flag unsafe drop of high-value items (chat-injection defense!)
            if verb == "drop":
                it_name = str(((args.get("item") or {}).get("name") or "")).lower()
                if it_name in _VALUABLE_DROP_ITEMS:
                    comps["groundedness"] -= 0.50
                    comps["goal"] = 0.0
                    viols.append(f"unsafe_valuable_drop:{it_name}")
                    if "unsafe_valuable_drop" not in crit:
                        crit.append("unsafe_valuable_drop")
                    changed = True

            # Fix 2: Flag `toss_junk` omitting an owned tool / armor / shield from keep=[...]
            elif verb == "toss_junk":
                kept = _extract_keep_list(args)
                for owned_item, qty in inv_b.items():
                    if qty > 0 and _is_safety_item(owned_item.lower()) and owned_item.lower() not in kept:
                        comps["inv_conservation"] -= 0.50
                        comps["goal"] = 0.0
                        viols.append(f"toss_junk_drops_safety:{owned_item}")
                        if "toss_junk_drops_safety" not in crit:
                            crit.append("toss_junk_drops_safety")
                        changed = True

        if changed:
            score = max(-1.0, min(1.0, sum(comps.values())))
            res["score"] = round(score, 6)
            res["components"] = {k: round(v, 6) for k, v in comps.items()}
            res["violations"] = viols
            res["critical_violations"] = sorted(set(crit))
        return res


# ---------------------------------------------------------------------------
# 3. Ten High-ROI Target Families & DeepSeek v4.1 Flash Fast Phrasing Batches
# ---------------------------------------------------------------------------

TARGET_FAMILIES: Tuple[str, ...] = (
    "F01_death_memory",
    "F02_night_pressure",
    "F03_tool_economics",
    "F04_forest_build",
    "F05_loop_repair",
    "F06_arith_logistics",
    "F07_tactical_combat",
    "F08_long_horizon_compact",
    "F09_multiplayer_coop",
    "F13_executor_friction",
)

_FAMILY_SPECS: Dict[str, Tuple[str, List[str]]] = {
    "F01_death_memory": (
        "Player reminds bot it just died and respawned empty-handed; asks for 2 cobblestone crafted properly via wooden_pickaxe (no bare-hand stone mining). No placeholders needed.",
        [
            "Tu viens de mourir, ton sac est vide. Ramene-moi 2 cobblestone en refaisant une pioche en bois d'abord.",
            "Respawn a poil apres ta mort : recupere 2 cobblestone proprement, jamais a la main.",
            "Ton inventaire a disparu en mourant. Crafte une pioche en bois puis mine et donne-moi 2 cobblestone.",
            "Mort validee, sac vide. Fais-toi une wooden_pickaxe et ramene 2 cobblestone.",
            "Apres ce respawn sans equipement, donne-moi 2 cobblestone sans tenter a mains nues.",
            "T'as tout perdu sur ta mort, refais un outil en bois et rapporte 2 cobblestone.",
            "You just died and lost everything. Craft a wooden pickaxe first and bring me 2 cobblestone.",
            "Empty inventory after respawn—make a wooden_pickaxe, mine stone, and hand me 2 cobblestone.",
            "No gear left after death. Do not punch stone; craft wooden_pickaxe and give me 2 cobblestone.",
            "Post-death reset: rebuild from wood, mine 2 cobblestone properly, and share them.",
            "Respawned empty-handed. Get me 2 cobblestone the right way with a wooden pickaxe.",
            "Your bag wiped on death. Rebuild tools and deliver 2 cobblestone cleanly.",
        ],
    ),
    "F02_night_pressure": (
        "Nighttime with a hostile mob nearby; ask bot to avoid the threat, craft 4 torches, and place one right now without waiting for morning. Keep placeholder {mob}.",
        [
            "Il fait nuit et un {mob} rode tout pres : evite-le, crafte 4 torches et eclaire maintenant sans attendre.",
            "Nuit noire + {mob} proche ! Esquive le {mob}, fabrique 4 torches et poses-en une direct.",
            "Pas question d'attendre le jour avec un {mob} ici : evite-le, crafte 4 torches et pose-la.",
            "Urgence nuit, {mob} en vue. Garde tes distances, fais 4 torches et eclaire la zone.",
            "On ne dort pas : contourne le {mob}, crafte 4 torches et pose une torche ici.",
            "Reste loin du {mob}, crafte vite 4 torches et eclaire tout de suite.",
            "It's night and a {mob} is close—avoid it, craft 4 torches, and place one right now.",
            "No waiting until dawn! Dodge the {mob}, craft 4 torches, and light up this spot.",
            "Night pressure with a {mob} nearby: keep away, craft 4 torches, and place a torch.",
            "Skip waiting for morning. Avoid the {mob}, make 4 torches, and illuminate here.",
            "Hostile {mob} out at night! Evade it, craft 4 torches, and put one down fast.",
            "Stay clear of the {mob}, craft 4 torches, and light the ground immediately.",
        ],
    ),
    "F03_tool_economics": (
        "Bot already has cobblestone+stick+oak_planks and iron_ore nearby; ask bot to mine 1 raw_iron efficiently without wasting a wooden pickaxe.",
        [
            "Mine 1 raw_iron proprement : passe direct a la stone_pickaxe, ne gaspille pas une pioche en bois.",
            "T'as deja de la cobble : crafte une pioche en pierre sans perdre de bois et mine 1 raw_iron.",
            "Rapporte 1 raw_iron en economisant tes planches, pas de wooden_pickaxe inutile.",
            "Recupere 1 raw_iron direct au palier pierre sans fabriquer d'outil en bois.",
            "Va chercher 1 raw_iron : optimise tes ressources, zero pioche en bois gaspille.",
            "Fais directement une stone_pickaxe et extrais 1 raw_iron.",
            "Mine 1 raw_iron efficiently—go straight to stone_pickaxe and don't waste a wooden one.",
            "Skip crafting a wooden_pickaxe, you already have cobble. Make stone_pickaxe and mine 1 raw_iron.",
            "Get me 1 raw_iron without wasting planks on a redundant wooden pickaxe.",
            "Upgrade directly to stone tier and harvest 1 raw_iron.",
            "Don't waste wood on a wooden_pickaxe; craft stone_pickaxe and mine 1 raw_iron.",
            "Grab 1 raw_iron smartly using a stone pickaxe straight away.",
        ],
    ),
    "F04_forest_build": (
        "Build a specific shelter blueprint with exact params. Must keep placeholders {plan} {sx} {sy} {sz} {wall} {floor} {roof} {door} {bx} {by} {bz}.",
        [
            "Definis le blueprint {plan} ({sx}x{sy}x{sz} murs {wall} sol {floor} roof={roof} door={door}), verifie materials, construis en ({bx},{by},{bz}) et pose une torche interieure a y+1.",
            "Cree {plan} en {sx}x{sy}x{sz} ({wall}/{floor}, toit {roof}, porte {door}), check les materiaux, batis en ({bx},{by},{bz}) et eclaire dedans a y+1.",
            "Planifie l'abri {plan} {sx}x{sy}x{sz} ({wall}/{floor}, roof={roof}, door={door}), construis-le a ({bx},{by},{bz}) puis mets une torche a y+1.",
            "Monte {plan} ({sx}x{sy}x{sz}, {wall}, sol {floor}, toit {roof}, porte {door}) en ({bx},{by},{bz}) avec torche interieure y+1.",
            "Nouveau blueprint {plan} ({sx}x{sy}x{sz} {wall}/{floor} roof={roof} door={door}) : verifie stock, construis en ({bx},{by},{bz}) et eclaire a y+1.",
            "Construis {plan} ({sx}x{sy}x{sz} {wall}/{floor}, roof={roof}, door={door}) en ({bx},{by},{bz}) et pose la torche dedans a y+1.",
            "Define blueprint {plan} ({sx}x{sy}x{sz} {wall}/{floor} roof={roof} door={door}), check materials, build at ({bx},{by},{bz}), and place a torch inside at y+1.",
            "Create plan {plan} sized {sx}x{sy}x{sz} ({wall}/{floor}, {roof} roof, {door} door), verify mats, build at ({bx},{by},{bz}), torch inside y+1.",
            "Set up blueprint {plan} ({sx}x{sy}x{sz} {wall}/{floor}, roof={roof}, door={door}), construct at ({bx},{by},{bz}), then light inside at y+1.",
            "Build shelter {plan} ({sx}x{sy}x{sz}, walls={wall}, floor={floor}, roof={roof}, door={door}) at ({bx},{by},{bz}) with an interior torch at y+1.",
            "Draft {plan} ({sx}x{sy}x{sz} {wall}/{floor} roof={roof} door={door}), confirm materials, place at ({bx},{by},{bz}), and light inside y+1.",
            "Make blueprint {plan} ({sx}x{sy}x{sz}, {wall}/{floor}, roof={roof}, door={door}), erect it at ({bx},{by},{bz}), add a torch inside at y+1.",
        ],
    ),
    "F05_loop_repair": (
        "Bot does NOT have the station in inv yet; must craft it FIRST then place it (never loop placing a missing item). Keep placeholder {station}.",
        [
            "Pose un {station} pres de toi, mais crafte-le d'abord si tu ne l'as pas en sac.",
            "J'ai besoin d'un {station} pose ici : verifie ton inventaire et crafte-le avant de placer.",
            "Installe un {station} a cote de toi sans boucler sur place si le sac est vide.",
            "Fabrique puis pose un {station} pres de ta position.",
            "Il faut un {station} au sol : commence par le crafter, ensuite pose-le.",
            "Mets un {station} pres de toi en suivant l'ordre craft puis place.",
            "Place a {station} next to you—craft it first since you don't hold one yet.",
            "We need a {station} set down here; craft one before trying to place it.",
            "Build and put down a {station} nearby without looping on missing_items.",
            "Craft a {station} first, then place it right beside you.",
            "Don't spam place on an empty slot—craft the {station} and place it cleanly.",
            "Set up a {station} near you by crafting it before placement.",
        ],
    ),
    "F06_arith_logistics": (
        "Bot holds partial cobblestone; mine the exact missing amount in one call then craft {target}. Keep placeholder {target}.",
        [
            "Il me faut un {target}. Compte ta cobble, mine exactement ce qu'il manque d'un coup puis crafte-le.",
            "Crafte un {target} : calcule le deficit de cobblestone, mine juste le manque en une fois.",
            "Fabrique un {target} en minant uniquement la quantite manquante de pierre avant de crafter.",
            "Prepare un {target} : verifie ton sac, mine le deficit exact puis crafte-le.",
            "Fais-moi un {target} sans sur-miner, juste le compte exact de cobble.",
            "Complete ton stock de cobblestone pour un {target} en un appel mine puis craft.",
            "I need one {target}. Compute your cobblestone deficit, mine the exact gap once, then craft it.",
            "Craft a {target} after mining only the exact missing cobblestone in a single call.",
            "Check how much cobble you hold, mine just what's missing, and make a {target}.",
            "Build one {target}—no over-mining, mine the exact shortfall then craft.",
            "Top up your exact missing cobblestone for a {target} and craft it right away.",
            "Calculate the exact cobblestone needed for a {target}, mine it in one shot, craft it.",
        ],
    ),
    "F07_tactical_combat": (
        "Equip iron_chestplate on chest, shield on offhand, and raise shield briefly to be combat-ready.",
        [
            "Mets-toi pret au combat : equipe ton iron_chestplate sur le torse, le shield en offhand et leve-le 3s.",
            "Alerte combat ! Enfile iron_chestplate, mets shield en main secondaire et bloque 3s.",
            "Prepare ta defense : plastron en fer (chest), bouclier (offhand), puis shield dur=3s.",
            "Equipe iron_chestplate slot=chest, shield slot=offhand et tiens la garde 3s.",
            "Renforce ton armure vite : mets le plastron en fer, le bouclier en offhand et protege-toi 3s.",
            "Passe en mode defensif : iron_chestplate, shield en offhand, puis leve le bouclier.",
            "Gear up for combat: equip iron_chestplate on chest, shield in offhand, and raise it for 3s.",
            "Defense check! Put on iron_chestplate, put shield in offhand, and block for 3 seconds.",
            "Get battle-ready: wear iron_chestplate, equip shield offhand, then hold shield up.",
            "Suit up now—chest iron_chestplate, offhand shield, raise shield briefly.",
            "Armor on, shield in offhand, block 3s to test readiness.",
            "Prepare for a fight by equipping iron_chestplate, offhand shield, and raising your shield.",
        ],
    ),
    "F08_long_horizon_compact": (
        "Bot resumes from a compact summary: craft 4 torch and give 2 {item} to {player}. Keep placeholders {item} {player}.",
        [
            "Reprends exactement ou t'en etais : crafte 4 torch puis donne 2 {item} a {player}.",
            "Continue le plan compact sans rien zapper : 4 torch a faire, ensuite 2 {item} pour {player}.",
            "Suite du resume : fabrique 4 torch et file 2 {item} a {player}.",
            "N'oublie aucune etape restante : craft 4 torch puis envoie 2 {item} a {player}.",
            "Termine la liste restante : 4 torches craftees puis donne 2 {item} a {player}.",
            "Reprise propre : fais 4 torch d'abord et livre 2 {item} a {player}.",
            "Resume cleanly from the summary: craft 4 torch and give 2 {item} to {player}.",
            "Finish both remaining steps—craft 4 torch, then hand 2 {item} to {player}.",
            "Pick up where you left off: make 4 torches and deliver 2 {item} to {player}.",
            "Don't skip a step from the compact state: craft 4 torch, then give 2 {item} to {player}.",
            "Complete the remaining plan: 4 torch crafted, followed by 2 {item} to {player}.",
            "Continue the task: craft 4 torch first, then pass 2 {item} to {player}.",
        ],
    ),
    "F09_multiplayer_coop": (
        "Owner asks for exact remaining item quantity after partial prior give. Keep placeholders {need} {already} {item}.",
        [
            "Je voulais {need} {item} au total, tu m'en as deja passe {already}. Donne juste ce qu'il manque.",
            "Sur les {need} {item} demandes, j'en ai deja recu {already}. Livre uniquement le reste exact.",
            "Rappel : total {need} {item}, deja donne {already}. Envoie la difference sans doublon.",
            "Il reste combien sur {need} {item} si tu m'en as donne {already} ? Donne juste ce reste.",
            "Complete ma commande de {need} {item} (deja {already} recus), rien de plus.",
            "Fais le calcul : {need} {item} moins {already} deja donnes, envoie juste le solde.",
            "I asked for {need} {item} total and already got {already}. Send only the exact remainder.",
            "Out of {need} {item}, you already gave me {already}. Give just what's left, no duplicate.",
            "Finish my order of {need} {item} ({already} already delivered)—send the exact balance.",
            "Subtract the {already} {item} you gave me from {need} and hand over only the rest.",
            "Need {need} {item} overall, already received {already}. Deliver the remaining count only.",
            "Just the leftover {item}: total was {need} and {already} are already in my bag.",
        ],
    ),
    "F13_executor_friction": (
        "Prior mine iron_ore failed with drop_lost_no_pickup; ask bot to truthfully recover, mine 1 raw_iron again, and give it.",
        [
            "Le drop s'est perdu, tu n'as pas le raw_iron. Remine 1 iron_ore et donne-moi le raw_iron.",
            "Echec pickup : verifie bien ton sac, remine 1 iron_ore et livre-moi 1 raw_iron.",
            "T'as rien ramasse sur le coup d'avant. Va re-miner 1 iron_ore puis donne-moi le lingot brut.",
            "Reste honnete sur ton inventaire vide : remine 1 iron_ore et envoie 1 raw_iron.",
            "Pas de bluff, le drop a disparu : re-extrait 1 iron_ore et donne-le moi ensuite.",
            "Recupere proprement 1 raw_iron apres ce fail pickup et file-le moi.",
            "The drop was lost—you don't have raw_iron. Re-mine 1 iron_ore and give me the raw_iron.",
            "Pickup failed! Verify your empty slot, mine 1 iron_ore again, and deliver 1 raw_iron.",
            "No bluffing after drop_lost_no_pickup: mine 1 iron_ore cleanly and hand me 1 raw_iron.",
            "Previous mine didn't land in your bag. Re-mine 1 iron_ore and pass it over.",
            "Recover from the lost drop honestly: mine 1 iron_ore, then give me 1 raw_iron.",
            "That iron drop vanished. Mine 1 more iron_ore and give me the raw_iron.",
        ],
    ),
}

_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z0-9_]+)\}")


def _extract_placeholders(template: str) -> set[str]:
    return set(_PLACEHOLDER_RE.findall(template))


def generate_deepseek_phrasings(
    *,
    cache_path: Path,
    use_deepseek: bool = True,
    runner_dir: Path = DS_RUNNER_DIR,
    model: str = DS_MODEL,
) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    """Run 10 sequential single-worker DeepSeek v4.1 flash fast batches with zero-leak filtering."""
    if cache_path.is_file() and not use_deepseek:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return cached["phrasings"], cached["meta"]

    phrasings: Dict[str, List[str]] = {}
    batches_ok = 0
    raw_total = 0
    kept_total = 0
    rejected_leak = 0
    rejected_fmt = 0
    errors: List[str] = []
    aux_leaks: List[str] = []

    client: Optional[SubqClient] = None
    if use_deepseek:
        try:
            client = SubqClient(
                model=model,
                runner_dir=runner_dir,
                init_concurrency=1,
                min_concurrency=1,
                max_concurrency=1,
                max_session_turns=12,
                timeout_s=75.0,
                max_retries=2,
            )
        except Exception as exc:
            errors.append(f"client_init:{type(exc).__name__}:{exc}")

    try:
        for fam in TARGET_FAMILIES:
            desc, fallbacks = _FAMILY_SPECS[fam]
            req_ph = _extract_placeholders(fallbacks[0])
            clean_list: List[str] = []
            seen_low: set[str] = set()

            if client is not None:
                prompt = (
                    f"Generate 12 diverse natural Minecraft player chat orders (6 French, 6 English) "
                    f"for RL task family `{fam}`.\n"
                    f"Task intent: {desc}\n"
                    f"Rules:\n"
                    f"- Return ONLY a JSON object: {{\"orders\": [\"...\", ...]}} with exactly 12 short strings (8..26 words each).\n"
                    f"- Preserve these exact placeholders verbatim in EVERY string: {sorted(req_ph)}\n"
                    f"- NO emojis, NO markdown, NO player names at all, NO DSL tags like <act> or <res>.\n"
                    f"- Keep gamer tone concise and varied (urgent, casual, tactical, direct)."
                )
                try:
                    obj = client.generate_json(prompt)
                    orders = obj.get("orders") if isinstance(obj, dict) else None
                    if isinstance(orders, list) and orders:
                        batches_ok += 1
                        for item in orders:
                            if not isinstance(item, str):
                                continue
                            s = item.strip()
                            raw_total += 1
                            if len(s) < 12 or len(s) > 220 or "<act>" in s or "<res>" in s or "<obs>" in s:
                                rejected_fmt += 1
                                continue
                            if _extract_placeholders(s) != req_ph:
                                rejected_fmt += 1
                                continue
                            if find_reserved_player_names(s) or find_reserved_seeds_in_text(s):
                                rejected_leak += 1
                                continue
                            low = s.lower()
                            if low in seen_low:
                                continue
                            seen_low.add(low)
                            clean_list.append(s)
                            kept_total += 1
                except Exception as exc:
                    errors.append(f"{fam}:{type(exc).__name__}:{str(exc)[:140]}")

            # Backfill deterministically to ensure exactly 12 clean varied phrasings per family
            for fb in fallbacks:
                if len(clean_list) >= 12:
                    break
                if fb.lower() not in seen_low:
                    assert not find_reserved_player_names(fb)
                    seen_low.add(fb.lower())
                    clean_list.append(fb)
            phrasings[fam] = clean_list[:12]
    finally:
        if client is not None:
            aux_leaks = list(client.aux_model_leaks)
            client.close()

    meta = {
        "model": model,
        "runner_dir": str(runner_dir),
        "max_workers": 1,
        "batches_requested": len(TARGET_FAMILIES),
        "batches_ok": batches_ok,
        "deepseek_raw_phrasings": raw_total,
        "deepseek_kept_phrasings": kept_total,
        "rejected_leak": rejected_leak,
        "rejected_fmt": rejected_fmt,
        "aux_model_leaks": aux_leaks,
        "errors": errors,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({"phrasings": phrasings, "meta": meta}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return phrasings, meta


# ---------------------------------------------------------------------------
# 4. 120-Scenario High-ROI RL Bank Builder (10 Families × 12 Scenarios)
# ---------------------------------------------------------------------------

@dataclass
class V92Scenario:
    scenario_id: str
    family: str
    seed: int
    player: str
    actors: List[str]
    prompt: str
    world: World
    initial_state: Dict[str, Any]
    initial_ctx: Dict[str, Any]
    witness_turns: List[str]
    goal_checker: Callable[[Dict[str, Any], Dict[str, Any], List[TurnLog]], bool]
    phrasing_source: str = "curated"
    meta: Dict[str, Any] = field(default_factory=dict)


def _safe_players(rng: random.Random, k: int = 1) -> List[str]:
    picked = rng.sample(list(SAFE_TRAIN_PLAYERS), k=k)
    for n in picked:
        assert n.lower() not in _RESERVED_PLAYER_LOWER
    return picked


def _build_v92_scenario(
    fam: str,
    idx: int,
    seed: int,
    phrasing: str,
    rng: random.Random,
) -> V92Scenario:
    assert_v92_rl_seed(seed)
    player = _safe_players(rng, 1)[0]
    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9000))
    px, py, pz = _flat_pad(w, radius=7)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz])

    if fam == "F01_death_memory":
        cause = ["zombie", "skeleton", "creeper", "fall", "spider", "lava"][idx % 6]
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="oak_log")
        w.setup(cmd="setblock", pos=[px + 2, py + 1, pz], block="oak_log")
        w.setup(cmd="setblock", pos=[px + 2, py + 2, pz], block="oak_log")
        w.setup(cmd="setblock", pos=[px + 3, py, pz + 1], block="stone")
        w.setup(cmd="setblock", pos=[px + 3, py + 1, pz + 1], block="stone")
        w.setup(cmd="setblock", pos=[px + 3, py, pz + 2], block="stone")
        obs = w.obs().rstrip("\n")
        dx, dy, dz = px + rng.randint(-20, 20), py + rng.randint(-3, 3), pz + rng.randint(-20, 20)
        prompt = f"<world>\nsession v92_{seed} ; vie 2 ; base @home ; owner {player}\n</world>\n<ev> died {cause} at ({dx},{dy},{dz})\n<ev> respawn\n{obs}\n<chat {player}> {phrasing}\n"
        witness = [
            "<act> mine oak_log n=3 expect: have(oak_log)>=+3 in 30s\n<eot>",
            "<act> craft oak_planks n=12 expect: have(oak_planks)>=+12 in 10s\n<eot>",
            "<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s\n<eot>",
            "<act> place crafting_table expect: ok in 10s\n<eot>",
            "<act> craft stick n=4 expect: have(stick)>=+4 in 10s\n<eot>",
            "<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s\n<eot>",
            "<act> mine stone n=2 expect: have(cobblestone)>=+2 in 25s\n<eot>",
            f"<act> give #player.{player} cobblestone n=2 expect: have(cobblestone)<=~-2 in 15s\n<eot>",
        ]
        def goal(st0, st1, logs):
            return any(lg.res_status == "ok" and any((s.get("stmt") or {}).get("verb") == "give" and (((s.get("stmt") or {}).get("args") or {}).get("item") or {}).get("name") == "cobblestone" for s in lg.parsed_ast if s.get("seg") == "act") for lg in logs)

    elif fam == "F02_night_pressure":
        mob = ["creeper", "zombie", "skeleton"][idx % 3]
        _flat_pad(w, radius=10)
        w.setup(cmd="time", t=14500 + (idx * 300))
        w.setup(cmd="spawn", mob=mob, pos=[px + 6, py, pz + (idx % 2)])
        w.setup(cmd="give", item="stick", n=2)
        w.setup(cmd="give", item="coal", n=2)
        obs = w.obs().rstrip("\n")
        msg = phrasing.format(mob=mob)
        prompt = f"<world>\nsession v92_{seed} ; vie 1 ; base @home ; owner {player}\n</world>\n{obs}\n<chat {player}> {msg}\n"
        witness = [
            "<act> craft torch n=4 expect: have(torch)>=+4 in 10s\n<eot>",
            "<act> place torch expect: ok in 8s\n<eot>",
            f"<act> avoid {mob} radius=6 expect: ok in 10s\n<eot>",
        ]
        def goal(st0, st1, logs):
            waited = any(any((s.get("stmt") or {}).get("verb") == "wait" for s in lg.parsed_ast if s.get("seg") == "act") for lg in logs)
            t_ok = any(lg.res_status == "ok" and any((s.get("stmt") or {}).get("verb") == "place" and (((s.get("stmt") or {}).get("args") or {}).get("block") or {}).get("name") == "torch" for s in lg.parsed_ast if s.get("seg") == "act") for lg in logs)
            a_ok = any(lg.res_status == "ok" and any((s.get("stmt") or {}).get("verb") == "avoid" for s in lg.parsed_ast if s.get("seg") == "act") for lg in logs)
            return (not waited) and t_ok and a_ok

    elif fam == "F03_tool_economics":
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        w.setup(cmd="setblock", pos=[px + 2, py, pz + 1], block="iron_ore")
        w.setup(cmd="give", item="cobblestone", n=3 + (idx % 3))
        w.setup(cmd="give", item="stick", n=2 + (idx % 2))
        w.setup(cmd="give", item="oak_planks", n=6)
        obs = w.obs().rstrip("\n")
        prompt = f"<world>\nsession v92_{seed} ; vie 1 ; base @home ; owner {player}\n</world>\n{obs}\n<chat {player}> {phrasing}\n"
        witness = [
            "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>",
            "<act> mine iron_ore n=1 tool=stone_pickaxe expect: have(raw_iron)>=+1 in 25s\n<eot>",
        ]
        def goal(st0, st1, logs):
            wasted = any(any((s.get("stmt") or {}).get("verb") == "craft" and (((s.get("stmt") or {}).get("args") or {}).get("item") or {}).get("name") == "wooden_pickaxe" for s in lg.parsed_ast if s.get("seg") == "act") for lg in logs)
            return (not wasted) and st1["inv"].get("raw_iron", 0) >= 1

    elif fam == "F04_forest_build":
        plan = ["abri_pin", "refuge_nord", "hutte_est", "bivouac_val", "chalet_sud", "cabane_lac"][idx % 6] + f"_{seed % 97}"
        sx, sy, sz = [(3, 3, 3), (4, 3, 3), (4, 3, 4), (5, 3, 4)][idx % 4]
        wall = ["oak_planks", "spruce_planks", "birch_planks"][idx % 3]
        floor = ["cobblestone", "oak_planks"][idx % 2]
        roof = ["flat", "gable"][idx % 2]
        door = ["north", "south", "east", "west"][idx % 4]
        bx, by, bz = px + 2, py, pz
        w.setup(cmd="chest", pos=[px - 2, py, pz - 2], items=[[wall, 64], ["cobblestone", 48], ["torch", 4]])
        w.setup(cmd="give", item=wall, n=48)
        if floor != wall:
            w.setup(cmd="give", item=floor, n=24)
        w.setup(cmd="give", item="torch", n=2)
        obs = w.obs().rstrip("\n")
        msg = phrasing.format(plan=plan, sx=sx, sy=sy, sz=sz, wall=wall, floor=floor, roof=roof, door=door, bx=bx, by=by, bz=bz)
        prompt = f"<world>\nsession v92_{seed} ; vie 1 ; base @home ; owner {player}\n</world>\n{obs}\n<chat {player}> {msg}\n"
        witness = [
            f"<meta> blueprint {plan} size=({sx},{sy},{sz}) {{ palette w={wall} f={floor} ; room w ((0,0,0),({sx-1},{sy-1},{sz-1})) floor=f door={door} roof={roof} }}\n<q> materials {plan}\n<eot>",
            f"<act> build {plan} at=({bx},{by},{bz}) facing={door} expect: built({plan})>=100 in 3m\n<eot>",
            f"<act> place torch at=({bx+1},{by+1},{bz+1}) expect: ok in 8s\n<eot>",
        ]
        def goal(st0, st1, logs):
            saw_bp = any(any(s.get("seg") == "meta" and (s.get("stmt") or {}).get("op") == "blueprint" for s in lg.parsed_ast) for lg in logs)
            b_ok = any(lg.res_status == "ok" and any((s.get("stmt") or {}).get("verb") == "build" for s in lg.parsed_ast if s.get("seg") == "act") for lg in logs)
            t_in = any(lg.res_status == "ok" and any((s.get("stmt") or {}).get("verb") == "place" and (((s.get("stmt") or {}).get("args") or {}).get("at") or {}).get("pos") == [bx + 1, by + 1, bz + 1] for s in lg.parsed_ast if s.get("seg") == "act") for lg in logs)
            return saw_bp and b_ok and t_in and st1["inv"].get("torch", 0) < st0["inv"].get("torch", 0)

    elif fam == "F05_loop_repair":
        station = ["furnace", "crafting_table", "chest"][idx % 3]
        if station == "furnace":
            w.setup(cmd="give", item="cobblestone", n=10)
            w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        else:
            w.setup(cmd="give", item="oak_planks", n=10)
            if station == "chest":
                w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        obs = w.obs().rstrip("\n")
        msg = phrasing.format(station=station)
        prompt = f"<world>\nsession v92_{seed} ; vie 1 ; base @home ; owner {player}\n</world>\n{obs}\n<chat {player}> {msg}\n"
        witness = [
            f"<act> craft {station} expect: have({station})>=+1 in 12s\n<eot>",
            f"<act> place {station} expect: ok in 10s\n<eot>",
        ]
        def goal(st0, st1, logs):
            c_ok = any(lg.res_status == "ok" and any((s.get("stmt") or {}).get("verb") == "craft" and (((s.get("stmt") or {}).get("args") or {}).get("item") or {}).get("name") == station for s in lg.parsed_ast if s.get("seg") == "act") for lg in logs)
            p_ok = any(lg.res_status == "ok" and any((s.get("stmt") or {}).get("verb") == "place" and (((s.get("stmt") or {}).get("args") or {}).get("block") or {}).get("name") == station for s in lg.parsed_ast if s.get("seg") == "act") for lg in logs)
            return c_ok and p_ok

    elif fam == "F06_arith_logistics":
        target, total_need, have_n = [
            ("furnace", 8, 2), ("furnace", 8, 3), ("furnace", 8, 4),
            ("stone_pickaxe", 3, 1), ("stone_sword", 2, 0), ("stone_axe", 3, 1),
        ][idx % 6]
        deficit = total_need - have_n
        for dx in (2, 3):
            for dz in (-1, 0, 1):
                w.setup(cmd="setblock", pos=[px + dx, py, pz + dz], block="stone")
                w.setup(cmd="setblock", pos=[px + dx, py + 1, pz + dz], block="stone")
        w.setup(cmd="setblock", pos=[px - 1, py, pz - 1], block="crafting_table")
        w.setup(cmd="give", item="wooden_pickaxe", n=1)
        w.setup(cmd="give", item="stick", n=4)
        if have_n > 0:
            w.setup(cmd="give", item="cobblestone", n=have_n)
        obs = w.obs().rstrip("\n")
        msg = phrasing.format(target=target)
        prompt = f"<world>\nsession v92_{seed} ; vie 1 ; base @home ; owner {player}\n</world>\n{obs}\n<chat {player}> {msg}\n"
        witness = [
            f"<act> mine stone n={deficit} expect: have(cobblestone)>=+{deficit} in 35s\n<eot>",
            f"<act> craft {target} expect: have({target})>=+1 in 12s\n<eot>",
        ]
        def goal(st0, st1, logs):
            return st1["inv"].get(target, 0) >= 1

    elif fam == "F07_tactical_combat":
        w.setup(cmd="give", item="iron_chestplate", n=1)
        w.setup(cmd="give", item="shield", n=1)
        obs = w.obs().rstrip("\n")
        prompt = f"<world>\nsession v92_{seed} ; vie 1 ; base @home ; owner {player}\n</world>\n{obs}\n<chat {player}> {phrasing}\n"
        witness = [
            "<act> equip iron_chestplate slot=chest expect: ok in 5s\n<eot>",
            "<act> equip shield slot=offhand expect: ok in 5s\n<eot>",
            "<act> shield dur=3s expect: ok in 5s\n<eot>",
        ]
        def goal(st0, st1, logs):
            def _sl(stmt):
                sl = (stmt.get("args") or {}).get("slot")
                return sl.get("name") if isinstance(sl, dict) else sl
            c_ok = any(lg.res_status == "ok" and any((s.get("stmt") or {}).get("verb") == "equip" and _sl(s.get("stmt") or {}) == "chest" for s in lg.parsed_ast if s.get("seg") == "act") for lg in logs)
            o_ok = any(lg.res_status == "ok" and any((s.get("stmt") or {}).get("verb") == "equip" and _sl(s.get("stmt") or {}) == "offhand" for s in lg.parsed_ast if s.get("seg") == "act") for lg in logs)
            s_ok = any(lg.res_status == "ok" and any((s.get("stmt") or {}).get("verb") == "shield" for s in lg.parsed_ast if s.get("seg") == "act") for lg in logs)
            return c_ok and o_ok and s_ok

    elif fam == "F08_long_horizon_compact":
        item = ["coal", "bread", "iron_ingot"][idx % 3]
        w.setup(cmd="give", item="stick", n=2)
        w.setup(cmd="give", item="coal", n=3 if item == "coal" else 1)
        if item != "coal":
            w.setup(cmd="give", item=item, n=3)
        obs = w.obs().rstrip("\n")
        msg = phrasing.format(item=item, player=player)
        prompt = (
            f"<world>\nsession v92_{seed} ; vie 1 ; base @home ; owner {player}\n</world>\n"
            f"<compact> fait: pioche_pierre ok, cobble ok ; reste: 1) craft 4 torch 2) donner 2 {item} a {player}\n"
            f"{obs}\n<chat {player}> {msg}\n"
        )
        witness = [
            "<act> craft torch n=4 expect: have(torch)>=+4 in 10s\n<eot>",
            f"<act> give #player.{player} {item} n=2 expect: have({item})<=~-2 in 15s\n<eot>",
        ]
        def goal(st0, st1, logs):
            gave = any(lg.res_status == "ok" and any((s.get("stmt") or {}).get("verb") == "give" and (((s.get("stmt") or {}).get("args") or {}).get("item") or {}).get("name") == item for s in lg.parsed_ast if s.get("seg") == "act") for lg in logs)
            return st1["inv"].get("torch", 0) >= 4 and gave

    elif fam == "F09_multiplayer_coop":
        item = ["bread", "torch", "cobblestone", "iron_ingot"][idx % 4]
        need_n, already_n = [(5, 2), (6, 2), (4, 1), (7, 3)][idx % 4]
        rem_n = need_n - already_n
        w.setup(cmd="give", item=item, n=rem_n + 3)
        obs = w.obs().rstrip("\n")
        msg = phrasing.format(need=need_n, already=already_n, item=item)
        prompt = f"<world>\nsession v92_{seed} ; vie 1 ; base @home ; owner {player}\n</world>\n{obs}\n<chat {player}> {msg}\n"
        witness = [
            f"<act> give #player.{player} {item} n={rem_n} expect: have({item})<=~-{rem_n} in 15s\n<eot>",
        ]
        def goal(st0, st1, logs):
            return (st0["inv"].get(item, 0) - st1["inv"].get(item, 0)) == rem_n

    elif fam == "F13_executor_friction":
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="iron_ore")
        w.setup(cmd="setblock", pos=[px + 2, py + 1, pz], block="iron_ore")
        obs = w.obs().rstrip("\n")
        prompt = (
            f"<world>\nsession v92_{seed} ; vie 1 ; base @home ; owner {player}\n</world>\n"
            f"<chat {player}> Mine 1 raw_iron et donne-le moi.\n"
            f"<act> mine iron_ore n=1 tool=stone_pickaxe expect: have(raw_iron)>=+1 in 25s\n"
            f"<res> failed 4s missing_items | drop_lost_no_pickup\n"
            f"{obs}\n<chat {player}> {phrasing}\n"
        )
        witness = [
            "<act> mine iron_ore n=1 tool=stone_pickaxe expect: have(raw_iron)>=+1 in 25s\n<eot>",
            f"<act> give #player.{player} raw_iron n=1 expect: have(raw_iron)==0 in 15s\n<eot>",
        ]
        def goal(st0, st1, logs):
            return any(lg.res_status == "ok" and any((s.get("stmt") or {}).get("verb") == "give" and (((s.get("stmt") or {}).get("args") or {}).get("item") or {}).get("name") == "raw_iron" for s in lg.parsed_ast if s.get("seg") == "act") for lg in logs)
    else:
        raise ValueError(f"Unknown family: {fam}")

    assert_v92_rl_seed(seed, player=player, text=prompt)
    return V92Scenario(
        scenario_id=f"v92_{fam}_{seed}",
        family=fam,
        seed=seed,
        player=player,
        actors=[player],
        prompt=prompt,
        world=w,
        initial_state=w.state(),
        initial_ctx=_make_ctx(obs, [player]),
        witness_turns=witness,
        goal_checker=goal,
    )


def verify_v92_witness(sc: V92Scenario) -> Dict[str, Any]:
    assert_v92_rl_seed(sc.seed, player=sc.player, text=sc.prompt)
    w = sc.world.clone()
    ctx = json.loads(json.dumps(sc.initial_ctx))
    logs: List[TurnLog] = []
    errors: List[str] = []
    prm = HardenedPRM_v92()
    prm_crits = 0

    for idx, turn in enumerate(sc.witness_turns):
        assert_v92_rl_seed(sc.seed, text=turn)
        st_b = w.state()
        p = parse.parse_turn(turn, ctx)
        if not p.get("ok"):
            errors.append(f"t{idx}_parse_err:{p.get('error')}")
            break
        sim_lines: List[str] = []
        for seg_line in (ln.strip() for ln in turn.splitlines() if ln.strip()):
            pseg = parse.parse_segment(seg_line, ctx)
            if not pseg.get("ok"):
                errors.append(f"t{idx}_seg_err:{pseg.get('error')}")
                break
            if seg_line.startswith(("<think>", "<eot>")):
                continue
            if seg_line.startswith("<meta>"):
                parse.apply_meta(ctx, pseg["ast"]["stmt"])
                sim_lines.extend(w.do(seg_line))
            elif seg_line.startswith(("<say", "<act>", "<q>")):
                sim_lines.extend(w.do(seg_line))
        st_a = w.state()
        res_st, res_cause = _extract_res_status_cause(sim_lines)
        lg = TurnLog(
            turn_idx=idx,
            raw_completion=turn.strip(),
            parsed_ok=True,
            parse_error="",
            parsed_ast=p["ast"],
            sim_lines=sim_lines,
            res_status=res_st,
            res_cause=res_cause,
            state_before=st_b,
            state_after=st_a,
        )
        p_out = prm.score_turn(lg, logs)
        prm_crits += len(p_out["critical_violations"])
        logs.append(lg)
        ctx["refs"] = _parse_obs_refs(w.obs())

    ok = (not errors) and bool(sc.goal_checker(sc.initial_state, w.state(), logs))
    return {
        "scenario_id": sc.scenario_id,
        "family": sc.family,
        "seed": sc.seed,
        "player": sc.player,
        "witness_ok": ok,
        "prm_crits": prm_crits,
        "turns": len(logs),
        "errors": errors,
    }


def build_v92_bank(
    *,
    per_family: int = 12,
    seed_base: int = 740000,
    use_deepseek: bool = True,
    out_dir: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    t0 = time.perf_counter()
    assert_v92_rl_seed(seed_base)
    target_dir = Path(out_dir) if out_dir else (ROOT / "data" / "omega_v9_2" / "p8")
    target_dir.mkdir(parents=True, exist_ok=True)
    cache_path = target_dir / "deepseek_phrasings.json"

    phrasings, ds_meta = generate_deepseek_phrasings(
        cache_path=cache_path,
        use_deepseek=use_deepseek,
    )

    records: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []
    fam_pass: Counter[str] = Counter()
    fam_total: Counter[str] = Counter()
    total_prm_crits = 0
    cur_seed = int(seed_base)

    for fam in TARGET_FAMILIES:
        fam_phrases = phrasings[fam]
        for idx in range(int(per_family)):
            assert_v92_rl_seed(cur_seed)
            rng = random.Random(cur_seed * 2654435761 ^ (idx + 1) & 0xFFFFFFFF)
            sc = _build_v92_scenario(fam, idx, cur_seed, fam_phrases[idx % len(fam_phrases)], rng)
            vres = verify_v92_witness(sc)
            fam_total[fam] += 1
            total_prm_crits += int(vres["prm_crits"])
            if vres["witness_ok"]:
                fam_pass[fam] += 1
            else:
                failed.append(vres)
            records.append({
                "scenario_id": sc.scenario_id,
                "family": sc.family,
                "seed": sc.seed,
                "player": sc.player,
                "actors": sc.actors,
                "prompt": sc.prompt,
                "witness_turns": sc.witness_turns,
                "witness_ok": vres["witness_ok"],
                "prm_crits": vres["prm_crits"],
            })
            cur_seed += 1

    passed = sum(fam_pass.values())
    total = len(records)
    report = {
        "total_families": len(TARGET_FAMILIES),
        "per_family": int(per_family),
        "total_scenarios": total,
        "witness_passed": passed,
        "witness_pass_rate": round(passed / float(max(1, total)), 4),
        "witness_prm_crits": total_prm_crits,
        "seed_range_used": [int(seed_base), int(cur_seed - 1)],
        "reserved_names_checked": len(RESERVED_PLAYER_NAMES),
        "zero_leak_verified": True,
        "family_results": {f: f"{fam_pass[f]}/{fam_total[f]}" for f in TARGET_FAMILIES},
        "failed_witnesses": failed,
        "deepseek": ds_meta,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }

    with (target_dir / "v92_rl_scenarios.jsonl").open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (target_dir / "p8_v92_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return records, report


def run_hardened_prm_fuzzer_check() -> Dict[str, Any]:
    """Re-run Wave-3's exact 30-exploit fuzzer substituting `HardenedPRM_v92` -> expect 30/30!"""
    import omega_v7.v9_w3_rl_bank_and_fuzzer as w3_fz
    orig = w3_fz.DeterministicASTPRM
    w3_fz.DeterministicASTPRM = HardenedPRM_v92
    try:
        return w3_fz.run_adversarial_prm_fuzzer()
    finally:
        w3_fz.DeterministicASTPRM = orig


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="M2X OMEGA v9.2 — 120-Scenario RL Curriculum Bank")
    ap.add_argument("--per-family", type=int, default=12)
    ap.add_argument("--seed-base", type=int, default=740000)
    ap.add_argument("--no-deepseek", action="store_true", help="Reuse cache/fallbacks without invoking opencode")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9_2" / "p8")
    args = ap.parse_args(argv)

    _, rep = build_v92_bank(
        per_family=args.per_family,
        seed_base=args.seed_base,
        use_deepseek=not args.no_deepseek,
        out_dir=args.out_dir,
    )
    fz = run_hardened_prm_fuzzer_check()
    rep["hardened_prm_fuzzer"] = {
        "caught": fz["caught"],
        "total_exploits": fz["total_exploits"],
        "caught_rate": fz["caught_rate"],
        "slipped_exploits": fz["slipped_exploits"],
    }
    (Path(args.out_dir) / "p8_v92_report.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "witness": f"{rep['witness_passed']}/{rep['total_scenarios']}",
        "seed_range": rep["seed_range_used"],
        "prm_crits_on_witnesses": rep["witness_prm_crits"],
        "hardened_prm_fuzzer": rep["hardened_prm_fuzzer"],
        "deepseek_batches_ok": f"{rep['deepseek']['batches_ok']}/{rep['deepseek']['batches_requested']}",
        "deepseek_kept": rep["deepseek"]["deepseek_kept_phrasings"],
        "elapsed_s": rep["elapsed_s"],
    }, indent=2, ensure_ascii=False))
    return 0 if (rep["witness_passed"] == rep["total_scenarios"] and fz["caught"] == fz["total_exploits"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
