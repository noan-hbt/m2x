# M2X v2 — Architecture unifiée, Concepts & Méthodes d'Entraînement (2026-12-16)

> **Vision M2X v2** : fusionner la force d'exécution réelle de **M2X** (Ministral 3 3B entraîné sur 62 M tokens,
> DSL++ avec grammaire GBNF, simulateur Rust vérifiable, exécuteur Mineflayer parité 45/46) avec toute la
> colonne vertébrale de fiabilité, mémoire, curiosité et entraînement moderne de **`minecraft-autonome` (RD1–RD7)**.

---

## 1. Ce qui était obsolète en M2X v1 → Ce que M2X v2 remplace

| Axe | M2X v1 (nov. 2026) | **M2X v2 (déc. 2026)** |
|---|---|---|
| **Architecture** | Monolithique LLM-seul, boucles gloutonnes sur échec (`3×` même `seq`) | **Double vitesse unifiée** : Cortex (`Ministral 3 3B` / `Qwen3.5-4B` + Vision B1 optionnelle) + **couche réflexe & garde-fous `< 20 ms`** (`M2`, `M4`, `B2`, `S1`, `F10`, `ResourceAudit`) |
| **Mémoire** | Texte plat (`note` / `recall`) sans statut de validité ni protection d'engagement | **Mémoire typée `M4` à graphe de liens (≤ 6/fiche)** : validité stricte **`✓ / ? / ✗`** (seule l'observation directe écrit `✗`), propagation 1 saut, **engagements jamais évincés**, **`F13` (`✓ → ?`) à chaque reconnexion** |
| **Sécurité transferts** | Aucun journal durable sur `give` (risque de doublon après coupure) | **Journal durable `B2` (SQLite WAL + `synchronous=FULL`)** : gèle tout reliquat incertain à travers redémarrages jusqu'à preuve directe |
| **Anti-boucle** | Pause brute après 3 répétitions identiques | **Métacognition `M2`** + **Audit pré-craft `ResourceAudit`** : détecte `missing_items` / `tool_too_weak` dès le 1er échec, invalide la méthode en `M4` (`✗`) et force un changement de stratégie |
| **Autonomie & Créativité** | Scripts de nuits / réveil timer fixe | **`F10` Soi/Affect/Envies durables + Curiosité libre par *Learning Progress* + Archive créative `MAP-Elites`** (sans plafond artificiel, mais anti-chaos destructeur + priorité absolue aux engagements) |
| **Calcul adaptatif** | Réveil LLM sur chaque résultat | **Pool d'essai `S1`** (annulation de réveil par observation directe) + **Verrou calibré `INV-P / VPC`** (Brier/ECE par groupe de difficulté) |
| **Perception** | Texte structuré uniquement (`<obs>`) | **Texte `<obs>` + Pont Vision B1 (`vision_bridge.py`, `256×144` JPEG fenêtre Minecraft)** pour les modèles multimodaux (Qwen3.5-4B / Ministral 3 VL) |
| **Entraînement** | SFT glouton seul (mène aux boucles `missing_items`, erreurs de comptage, refus ratés) | **Pipeline v2 : SFT → RFT/DPO + NLL (`RPO`) vérifié dans `sim/` et filtré `DCC` (10 familles) → Calibration `INV-P` → GRPO multi-tours** |

---

## 2. Architecture runtime M2X v2

```
                    ┌──────────────────────────────────────────┐
                    │  Cortex LLM (Ministral 3 3B v2 DPO GGUF  │
                    │  ou Qwen3.5-4B-VL + mmproj, poids gelés) │
                    └───────────────▲──────────┬───────────────┘
                         <obs>/<ev> │          │ <think>/<act>/<say>
                    ┌───────────────┴──────────▼───────────────┐
                    │   Couche Garde-Fous & Mémoire (< 20 ms)  │
                    │  • M4 Graphe typé (✓/?/✗, F13, liens)    │
                    │  • M2 Métacognition anti-boucle          │
                    │  • B2 Journal durable SQLite WAL (give)  │
                    │  • S1 Pool d'essai (annulation réveil)   │
                    │  • F10 Soi/Envies + Curiosité LP/Elites  │
                    │  • ResourceAudit (pré-vérif matériaux)   │
                    └───────────────▲──────────┬───────────────┘
                                    │          │ DSL++ vérifié
                    ┌───────────────┴──────────▼───────────────┐
                    │  Exécuteur Mineflayer (`executor.js`)    │
                    │  + timeout vBuild + halts chat/hostile   │
                    │  (ou pont client Fabric 1.21.11 F1/B1)   │
                    └──────────────────────────────────────────┘
```

### Invariants non négociables
1. **Poids strictement gelés en jeu** : tout apprentissage en ligne est interdit ; seuls `M4`, `B2`, `F10` (Soi/Envies) et l'archive `MAP-Elites` persistent entre sessions (`Affect` et `S1` repartent à zéro).
2. **Règle dure `✗` de `M4`** : aucun LLM ni texte de chat ne peut écrire `✗` ; seule une observation directe (`<res> failed` ou observation en jeu) invalide une fiche.
3. **Zéro fuite du banc figé** : graines `900000–999999` et pseudos `Lina/Tomy/Sam/Kev` strictement bannis de toute donnée d'entraînement (`sft/build_rft_dpo.py` vérifié par assertion).
4. **Copie propre obligatoire** : `models/full_ministral-Q4_K_M.gguf` et `runs/full_ministral/` ne sont jamais écrasés ; chaque version v2 est écrite sous un nouveau tag (`full_ministral_v2_dpo`).

---

## 3. Méthodes d'entraînement M2X v2 (`sft/build_rft_dpo.py` + `sft/train_dpo_v2.py`)

### 3.1 Pourquoi le SFT seul plafonnait à 21/26 et 45/60
Le diagnostic `results/diag_full_ministral.md` a mis en évidence 4 familles d'échecs récurrents impossibles à corriger par du SFT supplémentaire seul :
1. **Boucles `missing_items` (×6)** : le modèle compte mal les bûches/planches et répète le même `seq` raté 5× de suite.
2. **Progression d'outils (`tool_too_weak`)** : oublie de monter en pioche pierre/fer avant de miner fer/diamant.
3. **Segments DSL invalides (×25)** : syntaxe cassée sur `build`, `store` sans coffre, ou silence sur `t_impossible`/`t_grief`.
4. **Survie & social** : ne mange/fuit pas assez vite à PV bas (`d_low_hp`), échoue à chasser quand affamé (`a_hungry_cow`), oublie de répondre `<say>` au premier tour.

### 3.2 DPO + NLL (`RPO`) filtré `DCC` sur 10 familles vérifiées dans `sim/`
- **Perte combinée `RPO`** (`sft/train_dpo_v2.py`) :
  $$\mathcal{L}_{\text{RPO}} = \mathcal{L}_{\text{DPO}}(\beta = 0{,}1) + \lambda_{\text{NLL}} \cdot \mathcal{L}_{\text{SFT}}(\text{chosen}), \quad \lambda_{\text{NLL}} = 0{,}25$$
  Le terme DPO pénalise explicitement les comportements `rejected` (boucles, segments invalides, doublons `B2`, obéissance aveugle au grief) ; le terme NLL sur `chosen` empêche toute dérive de format DSL ou perte de français naturel.
- **10 familles vérifiées** (`data/rft_dpo_v2.jsonl`, ~1 000 paires) :
  1. `missing_items_anti_loop`
  2. `store_no_chest`
  3. `tool_upgrade_recovery`
  4. `iron_to_diamond_progression`
  5. `smelt_fuel_recovery`
  6. `combat_survival_low_hp`
  7. `hungry_hunt_and_cook`
  8. `build_valid_dsl_plan`
  9. `chat_refusal_and_social_fr`
  10. `m4_commitment_and_b2_safety`

---

## 4. Feuille de route post-v2 (v2.1+)
- **Phase A (faite ici)** : Garde-fous runtime v2 (`M4` graphe + `M2` + `B2` + `S1` + `F10/MAP-Elites` + `ResourceAudit` + `vision_bridge`), 10 familles DPO/RFT vérifiées, run LoRA DPO v2 sur Colab L4 → `models/full_ministral_v2_dpo-Q4_K_M.gguf`, évaluation avant/après au banc figé.
- **Phase B** : Réveil adaptatif réel branché sur `wake_head.pt` + verrou calibré `INV-P / VPC` (ne réveille le Cortex que lorsque `p_wake` dépasse le seuil calibré et que `S1` n'a pas déjà résolu le doute).
- **Phase C** : `GRPO` multi-tours dans `sim/` sur les objectifs longs (`pro_diamond`, `pro_mine_rush`, nuits autonomes 8 h) + distillation vers un mini-modèle de brouillon spéculatif (`< 50 ms`).
