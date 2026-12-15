---
name: colab-unlimited
description: Depuis le 2026-12-15, Colab sans limite pour l'entraînement de M2X (plus besoin de demander avant chaque run Colab)
metadata:
  type: feedback
---

L'utilisateur (2026-12-15), en relançant l'entraînement après des résultats jugés « très peu prometteurs » :
« cette fois je te laisse utiliser autant de crédits Google Colab que tu veux ». Solde à ce moment : ~389 unités
(A100 ≈ 6,7 u/h, L4 ≈ 1,9 u/h).

**Why:** il veut que le modèle avance vraiment ; le budget Colab n'est plus le frein.
**How to apply:** lancer les runs Colab (A100 ou L4, UNE session GPU à la fois : [[colab-one-gpu]]) sans redemander ; remplace la règle
« Colab réservé / demander avant » de [[sft-compute]] et [[adaptation-methods]]. Rester efficace quand même (couper
les sessions finies, `colab stop`), surveiller `colab usage`, et toujours demander avant vast.ai ou des API payantes.
Ne pas toucher aux sessions Colab qui ne sont pas à nous (ex. un T4 ouvert dans le navigateur).
