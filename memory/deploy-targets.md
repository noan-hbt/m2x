---
name: deploy-targets
description: Matériel cible : M2X Large sur RTX 4070 Laptop 8 Go ; M2X small/nano sur petits GPU intégrés (Iris Xe…) (2026-11-20)
metadata:
  type: project
---

Décision de l'utilisateur (2026-11-20) : **M2X Large tourne sur sa 4070 Laptop 8 Go** ; **M2X small et nano sur
petits GPU** (Intel Iris Xe et équivalents intégrés).

**Why:** la latence est prioritaire ([[user-preferences]]) ; un MoE qui ne tient pas en VRAM (experts sur CPU) est
plus lent que K2 (73 tok/s Q4 sur la 4070).
**How to apply:** candidats MoE pour Large = ≤ ~7,5 Go en Q4 avec contexte (ou très peu d'experts sur CPU) ;
Colab sert à mesurer la QUALITÉ (banc M2X), la vitesse se mesure sur la 4070. Voir [[baseline-k2-bench]], [[m2x-plan]].
