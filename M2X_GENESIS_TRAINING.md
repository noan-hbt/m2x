# M2X GENESIS — Protocole d'Entraînement & Optimisation GPU (Archive + Plan d'Action)

> Synthèse des recommandations M2X Genesis (Astra) et des correctifs concrets appliqués immédiatement au pipeline `m2x/sft/`.

## 1. Audit critique validé (constats exacts sur nos v2 datasets)
- **`data/rft_dpo_v2.jsonl`** : 1 000 observations distinctes, mais seulement **15 réponses préférées uniques** / **22 couples uniques**, et les 60 exemples de validation partagent des couples de réponses avec le train.
- **`data/grpo_rollouts_v2.jsonl`** : candidats prédéfinis hors ligne, avec une action fixe gagnante dans **66/80 groupes** (risque d'ignorer l'observation).
- **`sft/train_dpo_v2.py`** :
  1. Recalculait les log-probabilités de référence à chaque paire (4 passes forward/paire).
  2. Matérialisait les logits FP32 sur **toute la séquence** (observation + complétion) au lieu des seules positions supervisées de complétion.
- **`sft/train_grpo_online_v3.py`** : doit distinguer explicitement les **3 politiques** (politique entraînable, `old_logprobs` enregistrés par la politique génératrice, et `ref_logprobs` figés).

## 2. Correctifs appliqués immédiatement
1. **DPO/RPO accéléré (`sft/train_dpo_v2.py`)** :
   - **Cache des logprobs de référence** (`--cache-ref`, activé par défaut) : 1 seule passe sans gradient avant l'entraînement → divise presque par 2 les passes forward.
   - **Logits uniquement sur les tokens de complétion** : découpage des `hidden_states` avant `lm_head` (plus de matérialisation `[B, T_prompt, 131072]` en FP32) → gros gain VRAM + vitesse.
   - **Split train/val sans fuite de couples** : regroupement par couple `(chosen, rejected)` ou famille afin d'éviter la mémorisation triviale.
   - **Audit automatique de diversité** imprimé au démarrage (`unique_chosen`, `unique_pairs`, avertissement si `< 50` réponses uniques).
2. **GRPO véritablement en ligne (`sft/train_grpo_online_v3.py`)** :
   - Séparation explicite des 3 politiques (`policy_lp`, `old_lp` enregistré lors du rollout, `ref_lp` figé) + formule de récompense multi-termes normalisée Genesis.

## 3. Les 7 méthodes Genesis à intégrer dès réception du protocole datasets d'Astra
1. **Counterfactual Training** (99 % du contexte identique, 1 variable critique change → ex. 8 vs 9 planches).
2. **Decision Boundary Mining** (ciblage automatique de la zone de compétence 40–70 %).
3. **On-Policy Dataset Generation (DADAgger)** : faire jouer M2X lui-même et corriger ses états réels d'échec.
4. **Branching Rollouts** (sauvegarde d'état du simulateur Rust + 4–8 continuations arborescentes).
5. **Self-Distillation avec feedback privilégié (SDPO)** : même M2X étudiant (observation seule) vs professeur (observation + diagnostic exact du simulateur Rust).
6. **Hindsight Learning** : réétiquetage des sous-objectifs réellement atteints dans les trajectoires échouées.
7. **Adversarial Curriculum** : générateur évolutionnaire de situations piégeuses filtrées par le simulateur.

## 4. Pipeline 5 Phases (Genesis)
- **Phase 1 — Foundation SFT** (6–10 M tokens supervisés, `bf16`, LoRA `r=16`, `lr=1.5e-4`)
- **Phase 2 — Corrective SFT** (2–5 M tokens : 50 % erreurs on-policy, 25 % contrefactuels, 15 % fondamentaux, 10 % inédits, `lr=5e-5`)
- **Phase 3 — Preference Optimization** (2 000–10 000 paires réellement diversifiées issues de rollouts M2X, `dpo_plus_nll`, `lr=2e-5`, `--cache-ref`)
- **Phase 4 — Self-Distillation (SDPO)** (réponses puis distributions KL avec feedback simulateur vérifié)
- **Phase 5 — True Online GRPO** (4–8 trajectoires on-policy, 3 politiques distinctes, récompense vérifiable)


---

## 5. M2X GENESIS DATA — Protocole Dataset Initial (2M → 6M → 20M tokens)

### Principes & Architecture Data retenus
- **Génération procédurale de problèmes** sur 6 dimensions (Environnement × Inventaire × Objectif × Contraintes × Historique × Social) avant génération des solutions.
- **Familles contrefactuelles** : 99 % du contexte identique, 1 variable critique modifiée → mesure directe de **Causal Sensitivity** (la décision change quand il faut) et **Decision Invariance** (la décision reste stable quand seule une variable inutile change).
- **8–12 % de décisions « ne rien faire / attendre / s'arrêter / annuler »** pour éliminer l'hyperactivité.
- **4 professeurs combinés** : Algorithmique (solveur exact) + **LLM Frontier via abonnements Noan (Claude, ChatGPT, DeepSeek)** + Humain (sessions 1.21.11) + **Simulateur Rust** (vérificateur).
- **Best-of-N multi-sorties** : chaque problème génère à la fois SFT (avec 4 niveaux de raisonnement L0 40 % / L1 35 % / L2 20 % / L3 5 %), paires DPO diversifiées, et labels auxiliaires pour `multi_head_v3` & `action_pointer_r1`.
- **Backward Generation** (état final → graphe de dépendances → retraits graduels → vérification avant) + **Teaching Through Failure** (**actions ratées dans l'historique masquées dans la loss SFT**).
- **Quality Engine + Déduplication multi-signatures** (textuelle, structurelle, décisionnelle, causale) avec plafonds de répétition.
- **Validation stricte** : examen de généralisation (1 250 situations, partitionné par famille racine avant augmentations) + progression **2M → 6M → 20M tokens** avant toute chirurgie lourde du backbone.
