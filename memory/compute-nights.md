---
name: compute-nights
description: Où lancer les simulations de nuits / gros lots de génération : pod vast.ai ou notebook Google Colab
metadata:
  type: project
---

Décision de l'utilisateur (2026-11-19) : pour simuler les nuits (et les gros lots du moteur de données), on peut
utiliser un pod vast.ai ou un notebook Google Colab.

**Why:** le conteneur de session Claude n'a que 4 cœurs ; la génération est CPU (simulateur Rust, `--jobs`).
**How to apply:** prototyper petit ici, puis lancer les gros lots sur vast (`setup_vast.sh`, tmux) ou Colab ;
sur Colab préférer un runtime CPU (les nuits simulées n'ont pas besoin de GPU) pour ménager les 200 unités/mois
([[m2x-plan]]). Garder les commandes reproductibles dans `datagen/README.md`.

Constat 2026-11-19 (session 3) : le PC de l'utilisateur (i9-13900HX, 32 threads) joue 48 nuits de 8 h en ~80 s
(`director.py --jobs 24`, sim compilé localement) → les mesures et petits lots se font sur le PC ; vast/Colab
seulement pour les très gros lots.
