---
name: bench-frozen
description: Banc M2X v0 figé (bench/) — graines 900000-999999 et pseudos Lina/Tomy/Sam/Kev réservés, interdits dans les données
metadata:
  type: project
---
Le banc M2X v0 (`bench/`, étape 5, 2026-11-18) est figé avant tout entraînement : empreinte affichée par
`bench/run.py` (`gel …`). Réservé au banc : graines du simulateur **900000-999999**, pseudos **Lina, Tomy, Sam, Kev**,
formulations des ordres (`bench/scenarios.py`) et situations de parole (`bench/data/speech_cases.jsonl`), items
de `bench/data/general.jsonl`.
**Why:** sinon le banc mesure la mémorisation et plus la capacité ; la référence K2 n'est comparable que sur un banc identique.
**How to apply:** le moteur de données (phase 2) filtre ces graines/pseudos/formulations ; toute modification du banc
= nouvelle version (v1) + relancer la référence K2 et les solutions `--brain ref` (doivent rester à 100 %).
Version actuelle : **v1** (budget 1024 tokens/tour au lieu de 256, demandé par l'utilisateur le 2026-11-18).
Voir [[m2x-plan]], [[baseline-k2-bench]].
