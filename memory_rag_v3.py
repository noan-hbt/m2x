"""M2X v3 · Mémoire hybride 3-niveaux avec injection automatique `<mem>` (`memory_rag_v3.py`).

Remplace la compaction brute du contexte long :
- Maintient un **contexte vivant court** (ex. 2k–4k tokens pour la vitesse sur petits GPU / CPU).
- Indexe automatiquement les fiches `M4` (coffres, engagements, méthodes `✗`, repères `@place`).
- Avant chaque tour, sélectionne en **`< 2 ms`** les `top_k` (défaut 4) fiches les plus pertinentes
  pour le contexte courant (recoupement lexical pondéré + priorité absolue aux engagements actifs et
  aux transferts `B2` gelés) et génère un bloc compact `<mem> ... </mem>`.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Sequence, Set, Tuple

from runtime_guards import M2XRuntimeGuards, M4LiveCard


_WORD_RE = re.compile(r"[a-zA-Z0-9_@]+")


def _tokenize(text: str) -> Set[str]:
    return {w.lower() for w in _WORD_RE.findall(text) if len(w) >= 2}


def retrieve_top_m4_cards(
    guards: M2XRuntimeGuards,
    query_text: str,
    top_k: int = 4,
) -> List[M4LiveCard]:
    """Sélectionne les `top_k` fiches M4 les plus pertinentes pour `query_text` en < 2 ms."""
    q_toks = _tokenize(query_text)
    scored: List[Tuple[float, M4LiveCard]] = []

    for card in guards.cards.values():
        c_toks = _tokenize(card.text + " " + card.card_id)
        overlap = len(q_toks & c_toks)
        # Priorité structurelle aux engagements actifs non soldés et aux méthodes invalidées ✗ pertinentes
        bonus = 0.0
        if card.kind == "COMMITMENT" and not card.settled:
            bonus += 3.0
        elif card.validity == "✗" and overlap > 0:
            bonus += 2.0
        elif card.validity == "?":
            bonus += 0.3

        total = float(overlap) + bonus
        if total > 0.0:
            scored.append((total, card))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_k]]


def build_mem_block(
    guards: M2XRuntimeGuards,
    recent_context: str,
    top_k: int = 4,
) -> str:
    """Construit un bloc `<mem>...</mem>` ultra-compact à injecter avant un réveil Cortex."""
    lines: List[str] = []
    for row in guards.frozen_transfers()[:2]:
        lines.append(
            f"[B2 GELE] {row['qty']} {row['item']} -> {row['beneficiary']} (ne pas renvoyer sans preuve)"
        )
    for card in retrieve_top_m4_cards(guards, recent_context, top_k=top_k):
        lines.append(f"[M4 {card.kind} {card.validity}] {card.text}")
    if not lines:
        return ""
    return "<mem>\n" + "\n".join(lines) + "\n</mem>"
