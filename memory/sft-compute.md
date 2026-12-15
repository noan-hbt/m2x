---
name: sft-compute
description: Où faire tourner le SFT de M2X : pilote QLoRA sur le PC, vrai essai sur vast.ai, Colab réservé chirurgie + SFT final
metadata:
  type: project
---

Décision de l'utilisateur (2026-11-19) : SFT « pour voir » avec le mélange v0 de `sft/mix.json`.
Ordre : 1) pilote QLoRA sur le PC (RTX 4070 Laptop 8 Go, `sft/.venv`, `sft/train.py`) pour valider le circuit ;
2) vrai essai sur vast.ai (A100/H100 80 Go) pour mesurer l'effet sur le banc ; 3) Colab seulement pour la
chirurgie et le SFT final après chirurgie.

**Why:** budget Colab 200 u/mois réservé aux étapes finales ; le PC ne coûte rien mais 8 Go imposent 4 bits,
séquences ≤ 4k et perte calculée seulement sur les positions cibles (vocab 250k).
**How to apply:** (remplacé le 2026-12-15 par [[colab-unlimited]] : Colab sans redemander) ; garder le pilote local court ; sur vast, louer à
l'heure et couper l'instance après. Voir [[m2x-plan]], [[compute-nights]], [[environments]].
