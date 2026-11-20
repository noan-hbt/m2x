---
name: adaptation-methods
description: Plan d'adaptation VALIDÉ par l'utilisateur : toutes les méthodes testées en petit (LoRA delta depuis un socle mini-SFT), en parallèle sur A100 Colab + vast ; liste de ce qu'on distille dans les poids (2026-11-20)
metadata:
  type: project
---

Décision de l'utilisateur (2026-11-20) : « on va faire tout ce que tu as proposé », puis « je les valide, mais on
prendra un A100 pour aller + vite et éventuellement vast aussi ».

**Méthodes** : CPT court → SFT + têtes → RFT (rejet vérifié sim) → DPO/KTO (paires sim) → GRPO dans le simulateur ;
déploiement : imatrix sur notre flux, tête MTP / spéculatif, élagage d'experts (stats d'usage), distillation du prompt
système et du contexte ; aussi steering (humeur), fusion, distillation de logits (small/nano), mémoire externe.

**Plan de test rapide (validé)** :
- Étape A : mini-SFT comparatif K2 vs Granite-4.0-H-Tiny vs Ling-3.0-tiny (~8k épisodes de clean_v3, val bits/char,
  merge → GGUF → banc). Le gagnant = socle commun. (Banc prompté L4 : K2 9/26, Granite 7/26, Ling-3 7/26 ;
  LFM2.5 8B/24B éliminés ; Granite 148 tok/s sur la 4070 vs K2 73.)
- Étape B (sans entraînement, sur le PC en parallèle) : imatrix, stats experts/élagage, steering, fusion, spéculatif.
- Étape C : chaque méthode = petit LoRA delta depuis le socle, runs parallèles (CPT ~1h, RFT ~1h, DPO ~45 min,
  GRPO court ~100 pas pour vérifier que la récompense monte — d'abord sur petit modèle, distillation de contexte).
- Banc rapide (tasks/reflex/pro ~4 min + val loss) ; nuits complètes seulement pour les finalistes ; empiler les gagnants.
- Estimation : ~3-4 jours pour un verdict sur tout.

**Distiller dans les poids** : historique long (contexte court + résumé), pensées longues → décision directe,
grammaire GBNF (zéro invalide), exemples de persona, best-of-N/vote (corrige le biais d'ordre de K2), heuristiques
codées du directeur/expert/exécuteur, le simulateur (modèle du monde → tête Imagination, valeur → tête Valeur),
préférences du juge → tête Critique/Goût, connaissances fréquentes (recettes, IDs), logits d'un plus gros modèle
(Large prof de small/nano). NE PAS distiller : faits qui changent en partie (mémoire externe), observation courante.

**Matériel** : A100 sur Colab pour aller plus vite (plutôt que L4), vast en renfort pour paralléliser.

**Why:** l'utilisateur veut tout essayer mais sans le délai de tout faire en grand.
**How to apply:** scripts d'entraînement prévus pour A100 (bf16, batch plus gros) et portables vast (setup_vast.sh) ;
demander quand même avant de lancer chaque run payant. Voir [[deploy-targets]], [[design-v2-decisions]].
