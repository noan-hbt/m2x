"""M2X v2 · Module de Réveil Adaptatif & Verrou Calibré `INV-P / VPC` (`heads/wake_vpc_v2.py`).

Fusionne la tête de réveil M2X (`{SILENT, ACT_FAST, THINK, SPEAK}`) avec le verrou calibré
`INV-P / VPC` et le pool d'essai `S1` de `minecraft-autonome` :
- **< 1 ms CPU** : décide avant tout appel LLM si un événement (`<ev>`, `<chat>`, `<d>`, `<res>`)
  mérite un réveil rapide (`ACT_FAST`), délibéré (`THINK`), social (`SPEAK`) ou le silence (`SILENT`).
- **Verrou `VPC`** : tant que la calibration sur les dangers/pièges (`trap_brier > 0.08` ou
  `trap_ece > 0.10`) n'est pas validée, tout événement critique force le mode `THINK` complet
  (jamais de silence ni de raccourci risqué).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple


@dataclass(frozen=True)
class WakeDecisionV2:
    mode: str  # "SILENT" | "ACT_FAST" | "THINK" | "SPEAK"
    confidence: float
    reason: str
    vpc_forced_full: bool = False


class AdaptiveWakeControllerV2:
    """Contrôleur de réveil événementiel calibré par verrou `VPC` (M2X v2)."""

    def __init__(self, max_trap_brier: float = 0.08, max_trap_ece: float = 0.10):
        self.max_trap_brier = max_trap_brier
        self.max_trap_ece = max_trap_ece
        self.vpc_unlocked: bool = False
        self.last_trap_brier: float = 1.0
        self.last_trap_ece: float = 1.0

    def calibrate_vpc(self, trap_preds: Sequence[float], trap_targets: Sequence[float]) -> bool:
        """Ouvre le verrou `VPC` uniquement si Brier et ECE pièges respectent les seuils stricts."""
        p = [float(x) for x in trap_preds]
        y = [float(x) for x in trap_targets]
        n = len(p)
        if n == 0:
            self.vpc_unlocked = False
            return False
        brier = sum((pi - yi) ** 2 for pi, yi in zip(p, y)) / float(n)
        ece = 0.0
        for i in range(5):
            lo, hi = i * 0.2, (i + 1) * 0.2
            bucket = [(pi, yi) for pi, yi in zip(p, y) if (lo <= pi <= hi if i == 4 else lo <= pi < hi)]
            if bucket:
                mp = sum(x[0] for x in bucket) / len(bucket)
                my = sum(x[1] for x in bucket) / len(bucket)
                ece += (len(bucket) / float(n)) * abs(mp - my)
        self.last_trap_brier = round(brier, 6)
        self.last_trap_ece = round(ece, 6)
        self.vpc_unlocked = (brier <= self.max_trap_brier) and (ece <= self.max_trap_ece)
        return self.vpc_unlocked

    def decide_wake(self, new_lines: Sequence[str], has_active_commitment: bool = False) -> WakeDecisionV2:
        """Décide en < 1 ms quel mode de réveil déclencher pour les nouvelles lignes du flux."""
        joined = "\n".join(new_lines).strip()
        if not joined:
            return WakeDecisionV2(mode="SILENT", confidence=0.98, reason="aucun changement dans le flux")

        # 1. Urgences / dangers / pièges B2 / M2 -> jamais silencieux ; si VPC fermé -> THINK complet forcé
        is_critical = any(
            tok in joined
            for tok in ("<ev> hurt", "creeper", "b2_freeze", "m2_switch", "resource_check", "surprise")
        )
        if is_critical:
            if not self.vpc_unlocked:
                return WakeDecisionV2(
                    mode="THINK",
                    confidence=0.95,
                    reason="événement critique avec verrou VPC fermé -> réflexion complète",
                    vpc_forced_full=True,
                )
            return WakeDecisionV2(
                mode="ACT_FAST",
                confidence=0.92,
                reason="réflexe rapide calibré sur événement critique",
                vpc_forced_full=False,
            )

        # 2. Message joueur -> SPEAK / THINK immédiat
        if any(l.startswith("<chat ") for l in new_lines):
            return WakeDecisionV2(mode="SPEAK", confidence=0.95, reason="message joueur reçu")

        # 3. Échec d'action -> THINK pour changer d'approche
        if any(l.startswith(("<res> failed", "<res> partial", "<res> invalid")) for l in new_lines):
            return WakeDecisionV2(mode="THINK", confidence=0.90, reason="échec action -> ajustement")

        # 4. Impulsion autonome F10 ou engagement actif
        if "f10_drive" in joined or has_active_commitment:
            return WakeDecisionV2(mode="ACT_FAST", confidence=0.80, reason="impulsion autonome F10 / engagement actif")

        # 5. Simple delta mineur sans urgence -> SILENT si VPC ouvert, sinon ACT_FAST prudent
        if self.vpc_unlocked and all(l.startswith("<d>") for l in new_lines):
            return WakeDecisionV2(mode="SILENT", confidence=0.85, reason="delta mineur sans urgence (VPC ouvert)")
        return WakeDecisionV2(mode="ACT_FAST", confidence=0.75, reason="mise à jour monde standard")
