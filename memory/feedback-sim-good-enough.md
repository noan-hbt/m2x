---
name: feedback-sim-good-enough
description: Ne plus peaufiner simulateur/banc miroir — gain final faible ; avancer vers données/professeurs/entraînement
metadata:
  type: feedback
---

L'utilisateur (2026-11-18, après run5 du banc miroir à 45/46) : « On passe trop de temps sur le simulateur, le gain
final aura peu de différence. » Étape 3 close à 45/46 ; calibrage des durées par verbe et scénarios manquants
(`follow`/`give`/`explore`) abandonnés pour l'instant.

**Why:** la fidélité sim/réel est déjà suffisante ; chaque point de plus coûte beaucoup de temps pour peu d'effet sur M2X.

**How to apply:** ne toucher à `sim/` et `executor/` que si un vrai blocage apparaît pour les données ou l'entraînement
(bug qui fausse les données, verbe manquant). Pas de relances du banc « pour mesurer l'instabilité ». Prioriser
l'étape suivante du plan ([[m2x-plan]]).
