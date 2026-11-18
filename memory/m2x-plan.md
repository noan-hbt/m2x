---
name: m2x-plan
description: M2X = notre modèle ré-entraîné depuis K2-Horizon-3.7B pour Minecraft ; décisions utilisateur (architecture, données, professeurs, budget), état des phases
metadata:
  type: project
---

M2X (« M2X Large » = le plus gros ; minis distillés plus tard) = `IFM/K2-Horizon-3.7B` (Apache-2.0, archi k2_horizon, 36 couches d2560, GQA 32/8, vocab 250k non lié, données/code ouverts) ré-entraîné pour nous.

Décisions de l'utilisateur (2026-11-18) :
- OK chirurgie vocabulaire + élagage : exceller chez NOUS même si inutile ailleurs, garder le raisonnement général.
- Agent en flux continu avec mémoire 3 niveaux ; fenêtres glissantes sur ~3/4 des couches VALIDÉ. Déclencheurs écrits par le modèle ABANDONNÉS (tête de réveil à la place).
- Multi-têtes : adore l'idée, veut mieux que danger/done/value (réveil, imagination, critique, goût, mémoire, pointeur, MTP, humeur).
- DSL : inspiré de localai/spec/dsl.md mais nettement amélioré ; données localai jugées mauvaises → nouveau moteur de données (vérifié par le simulateur, ré-étiquetage a posteriori, procédural, professeur seulement pour le langage et les cas durs, auto-amélioration).
- Professeur : client maison rapide (pas un harnais de code) ; jeton abonnement ChatGPT (quota, conforme selon l'utilisateur) + clé OpenRouter, en variables d'environnement.
- Construire notre propre simulateur ultra-rapide.
- Colab : 200 unités PAR MOIS ; H100 ~10 u/h, G4 9, L4 4, T4 2.
- Objectifs : français naturel familier (style Twitter), excellente autonomie longue (une nuit : grosse base + salle des coffres pleine), personnalité/goût sans bizarrerie, niveau pro.
- Persona : pseudo **Maax**, ton pote avec tout le monde, aucun style de construction imposé, émotions (tête Humeur + état d'humeur décroissant injecté dans le flux, design §2.3). Corpus `data/persona/chat_corpus_fr.txt` (863 messages, minuscules, sans apostrophes, zéro emoji, ~11 mots) = exemples seulement.
- Kev-0.8B abandonné (2026-11-18), archivé hors dépôt.
- Distillation des minis (depuis Large ou un modèle frontier) : décidé plus tard.

État : phase 1 étapes 0 (persona), 1 (`dsl/`), 2 (`sim/` v0) FAITES le 2026-11-18. Suivante = étape 3 (exécuteur mineflayer, même interface DSL). Détails : `HANDOFF.md`.

**How to apply:** budget de calcul serré, prototyper petit d'abord ; préférer le comportement appris aux règles codées ([[user-preferences]]). Voir [[baseline-k2-bench]], [[environments]].
