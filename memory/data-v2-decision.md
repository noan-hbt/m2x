---
name: data-v2-decision
description: Données d'entraînement refaites de zéro (spec datagen/DATA_V2.md) — beaucoup de données pertinentes, très peu d'inutiles
metadata:
  type: project
---

Décision de l'utilisateur (2026-11-19 soir, après l'audit `results/coverage.md` et le live « singe obsédé par le bois ») :
refaire les données de zéro selon `datagen/DATA_V2.md`. Moins de doublons, plus de variance et de diversité, tout ce
qui manque (toutes les recettes, verbes agriculture/élevage/enchant/villageois…), tâches longues et concrètes au lieu
des petites tâches < 5 actions (« même une action simple demande beaucoup de tours »), texte général, connaissances
Minecraft **au-delà des recettes** (Odyssey et MineDojo jugés pertinents). Condition : « énormément de données
pertinentes, et très peu de données inutiles ». Entraîner aussi sur les erreurs de M2X en jeu, via correction (jamais
en imitant l'erreur).

**Why:** SFT v1 = 17,5 M tokens dont 28 % de sessions/nuits ratées et bouclées ; 22 objets fabriqués sur 886 ;
20 verbes non implémentés ; le modèle imitait ces boucles.
**How to apply:** passer chaque lot par les barrières de qualité et `audit_coverage.py` avant de l'ajouter au mélange ;
filtrer strictement les sources externes ; ajouter des verbes au sim/exécuteur est justifié ici (exception à
[[feedback-sim-good-enough]]). Voir [[data-focus]], [[m2x-plan]].
