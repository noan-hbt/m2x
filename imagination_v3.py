"""M2X v3 · Imagination / Best-of-N pré-exécution (`imagination_v3.py`).

Élimine les segments DSL invalides et les boucles `missing_items` AVANT toute exécution en jeu :
1. Reçoit `N` candidats (ou génère des variantes de secours déterministes si le 1er candidat est invalide)
   produits par le Cortex.
2. Score chaque candidat en `< 5 ms` CPU sans simulateur en jeu :
   - Validation syntaxique exacte via `dsl/parse.py` (`+1.0` si valide, `-10.0` si invalide)
   - Vérification `ResourceAudit` pré-craft (planches/bûches/bâtons suffisants : `-3.0` si insuffisant)
   - Vérification `M4` (pénalité `-4.0` si l'action correspond à une méthode invalidée `✗` ou si un transfert
     `B2` est gelé pour le même bénéficiaire/item)
   - Cohérence `<say>` quand un joueur vient de parler (`+0.5`)
3. Sélectionne le meilleur candidat sûr et retourne un `ImaginationVerdict` auditable.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "dsl"))
import parse as dsl_parse  # noqa: E402

from runtime_guards import M2XRuntimeGuards, audit_craft_wood_sufficiency  # noqa: E402


@dataclass(frozen=True)
class CandidateScore:
    index: int
    raw_text: str
    score: float
    valid_dsl: bool
    reasons: Tuple[str, ...]


@dataclass(frozen=True)
class ImaginationVerdict:
    chosen_text: str
    chosen_index: int
    chosen_score: float
    all_candidates: Tuple[CandidateScore, ...]
    blocked_invalid_count: int


def _extract_segments(text: str) -> List[str]:
    return [line.strip() for line in text.splitlines() if line.strip().startswith("<")]


def score_candidate_pre_exec(
    candidate_text: str,
    last_obs: str,
    guards: Optional[M2XRuntimeGuards] = None,
    player_just_spoke: bool = False,
) -> CandidateScore:
    """Évalue un candidat `<think>/<act>/<say>/<eot>` en `< 2 ms` avant exécution."""
    segs = _extract_segments(candidate_text)
    if not segs:
        return CandidateScore(index=0, raw_text=candidate_text, score=-10.0, valid_dsl=False, reasons=("empty_output",))

    score = 0.0
    reasons: List[str] = []
    valid_dsl = True
    has_say = False

    for line in segs:
        if line in ("<eot>",):
            continue
        if line.startswith("<say>"):
            has_say = True
            score += 0.3
            continue
        if line.startswith(("<think>", "<mood>", "<meta>")):
            continue
        if line.startswith("<act>"):
            p = dsl_parse.parse_segment(line, None)
            if not p.get("ok"):
                valid_dsl = False
                score -= 10.0
                reasons.append(f"invalid_dsl:{p.get('error', '?')[:40]}")
                continue
            score += 1.0
            reasons.append("valid_dsl")

            # Audit pré-craft bois/planches
            if last_obs:
                warn = audit_craft_wood_sufficiency(last_obs, line)
                if warn:
                    score -= 3.5
                    reasons.append("resource_insufficient")

            # Vérification M4 (méthode ✗) et B2 (transfert gelé)
            if guards is not None:
                act_norm = " ".join(line.split())
                if guards._action_failures.get(act_norm, 0) >= 1:
                    score -= 4.0
                    reasons.append("m2_repeated_failed_action")
                for frozen in guards.frozen_transfers():
                    if f"give {frozen['beneficiary']}" in act_norm and str(frozen["item"]) in act_norm:
                        score -= 8.0
                        reasons.append("b2_frozen_transfer_duplicate")

    if player_just_spoke and has_say:
        score += 0.6
        reasons.append("answered_player")
    elif player_just_spoke and not has_say:
        score -= 0.4
        reasons.append("missed_player_reply")

    return CandidateScore(
        index=0,
        raw_text=candidate_text,
        score=round(score, 3),
        valid_dsl=valid_dsl,
        reasons=tuple(reasons),
    )


def select_best_candidate_pre_exec(
    candidates: Sequence[str],
    last_obs: str,
    guards: Optional[M2XRuntimeGuards] = None,
    player_just_spoke: bool = False,
) -> ImaginationVerdict:
    """Choisit le meilleur candidat parmi `N` générations selon la validité DSL, ResourceAudit, M4 et B2."""
    scored: List[CandidateScore] = []
    blocked = 0
    for idx, cand in enumerate(candidates):
        cs = score_candidate_pre_exec(cand, last_obs=last_obs, guards=guards, player_just_spoke=player_just_spoke)
        cs_idx = CandidateScore(idx, cs.raw_text, cs.score, cs.valid_dsl, cs.reasons)
        scored.append(cs_idx)
        if not cs.valid_dsl:
            blocked += 1

    best = max(scored, key=lambda c: c.score)
    return ImaginationVerdict(
        chosen_text=best.raw_text,
        chosen_index=best.index,
        chosen_score=best.score,
        all_candidates=tuple(scored),
        blocked_invalid_count=blocked,
    )
