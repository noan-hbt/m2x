---
name: rl-fun-video
description: Projet annexe « pour le fun » (vidéo YouTube) : agent PPO sans LLM qui apprend Minecraft dans le sim, puis jouer comme un pro (2026-11-22)
metadata:
  type: project
---

L'utilisateur veut, juste pour le fun et une vidéo YouTube, laisser tourner un agent **sans LLM** qui apprend à jouer
à Minecraft depuis zéro dans notre simulateur (plus rapide), puis éventuellement à jouer « comme un pro ».
Choix (2026-11-22) : actions = macro-actions du DSL (pas de clavier/souris bas niveau, trop dur), PPO, récompenses
par succès de l'arbre technologique ; filmer ensuite dans le vrai Minecraft via l'exécuteur (bot `Maax`).
Pas de Nether/End dans le sim → « pro » = Overworld (diamants vite, armure complète, survivre, combat).
Code : `rl/` (voir `rl/README.md`).

**Why:** projet plaisir, séparé du chemin principal (base MoE / SFT) ; ne doit rien coûter (PC, CPU).
**How to apply:** ne pas lui sacrifier le travail principal ; garder le sim tel quel ([[feedback-sim-good-enough]]) ;
le goulot est le CPU, Colab GPU n'aide guère — demander avant toute location payante ([[user-preferences]]).
