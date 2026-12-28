# M2X-LUMEN — Architecture, Méthodes de Génération & d'Entraînement

> **Date** : 27 décembre 2026  
> **Statut** : Implémenté et vérifié (`215/215` tests unitaires & E2E PASS dans `lumen/` après 2 vagues d'audits red-team indépendants) — évaluation empirique Phase 1 en cours sur `v10`  
> **Objectif** : Dépasser les limites structurelles des Transformers denses autorégressifs (profondeur fixe, hallucinations d'état, gradient RL nul sur tâches difficiles, perte en quantification 4-bit) pour créer une architecture hybride neuro-symbolique capable de jouer en temps réel à Minecraft `1.21.11` avec une fiabilité de niveau *frontier*.

---

## 1. Pourquoi LUMEN ? Les 4 murs empiriques de notre architecture actuelle

Avant d'inventer quoi que ce soit, nous partons de **4 blocages mesurés directement sur nos modèles M2X `v7 → v10`** (backbone dense `3B`, 26 couches, autorégressif) :

| # | Mur physique mesuré | Preuve empirique M2X | Conséquence pratique |
|---|---|---|---|
| **1** | **Profondeur de circuit fixe** | 26 couches identiques pour écrire `"ok"` comme pour résoudre un scénario `D12` à 4 pièges imbriqués. | Soit trop lent sur les tours simples, soit incapable de raisonner assez profondément sur les tâches composées (`L3–L4`). |
| **2** | **Hallucination d'état dans le texte** | `bench_omega_v5` : **`46,9 % – 53,1 %`** d'hallucinations. `DiamondBench v1` (`omega_v7-Q8_0`) : **`Goal = 45,0 %`** mais **`Strict = 2,5 %`** (`64,2 %` d'hallucinations, `166` erreurs JS). | Le modèle mélange l'inventaire réel, les vieux `<obs>` périmés et ce qu'il « suppose » avoir fait. |
| **3** | **Inefficacité RL sur tâches dures** | En direct dans `v10 rlA_r1` : **`no_clean_winner = 104 / 128` (`81 %`)**. | Sur 4 prompts difficiles sur 5, aucun des 8 rollouts ne réussit proprement → **gradient GRPO nul**, la majorité du calcul RL est gaspillée. |
| **4** | **Chute de qualité en quantification** | Sur `v9.3 supersoup_50_50` : **`Q8_0 = 48,40 %`** vs **`Q4_K_M_sens_Q6K = 41,99 %`** (**`-6,41 pp`**). | Les poids ne sont pas entraînés nativement pour résister à l'erreur d'arrondi 4-bit / 6-bit. |

**Idée directrice de M2X-LUMEN** : exploiter deux vérités fondamentales que la plupart des labos LLM n'ont pas :
1. **Un agent incarné a un état structuré exact** (inventaire, position, entités, vitaux) : il est absurde de l'obliger à le « deviner » dans un texte bruité.
2. **Notre simulateur Rust (`sim/m2x`) tourne en `< 0,5 ms` par pas** : on peut **rêver, vérifier et contraindre** les actions *avant* de les exécuter dans le vrai monde — et utiliser ce simulateur pour entraîner le modèle en boucle fermée façon **AlphaZero**.

---

## 2. Vue d'ensemble de l'architecture M2X-LUMEN

```text
                       ┌───────────────────────────────────────────┐
                       │     Snapshot structuré (Rust/Mineflayer)  │
                       │  inventaire, coffres, coords, HP, joueurs │
                       └─────────────────────┬─────────────────────┘
                                             │ Encodeur de slots (K = 32)
                                             ▼
<world> <obs> <chat> ──► [ PRELUDE (0..5) ] ──► h_prelude
                                             │
                       ┌─────────────────────▼─────────────────────┐
                       │   RETRO-LOOPED CORE (couches 6..19)       │◄─┐
                       │   • Input-Injection Gate (α_r · h_prelude)│  │ Boucle latente
                       │   • Step Embedding e_r + LoRA_r (init=0)  │  │ R = 1 .. 4
                       │   • World-State Slot Cross-Attention      │  │ (jusqu'à 68 couches
                       │   • Differential Attention (anti-bruit)   │  │  effectives à 3B !)
                       └─────────────────────┬─────────────────────┘  │
                                             ├──► Adaptive Halting ───┘
                                             ▼    (PonderNet / ACT)
                                    [ CODA (20..25) ]
                                             │
                       ┌─────────────────────┴─────────────────────┐
                       │      MTP-4 (t+1, t+2, t+3, t+4)           │
                       │  → Speculative Decoding gratuit (2–3×)    │
                       └─────────────────────┬─────────────────────┘
                                             │
                       ┌─────────────────────▼─────────────────────┐
                       │   DYNAMIC STATE-AWARE GBNF (< 0,2 ms)     │
                       │   (verbes/items/entités réellement valides)│
                       └─────────────────────┬─────────────────────┘
                                             │ K = 4..8 plans candidats
                                             ▼
                       ┌───────────────────────────────────────────┐
                       │  DREAM-BEFORE-ACT (World.clone(), ~2 ms)  │
                       │  Simulateur Rust + Rust-PRM + Retry err   │
                       └─────────────────────┬─────────────────────┘
                                             │ Meilleure action vérifiée
                                             ▼
                                   Monde réel Minecraft 1.21.11
                                             │
                                             ▼ (Trajectoires + paires twins)
                       ┌───────────────────────────────────────────┐
                       │  BOUCLE ALPHAZERO-RL + QAT-RL (INT4/INT6) │
                       │  • Hint-Annealed GRPO (tue 81% grad nul)  │
                       │  • Adversarial Red-Team Curriculum PAIRED │
                       │  • Token-Level Counterfactual Rust-PRM    │
                       │  • Distillation Dream (Bo8 → Bo1 / R=2..4)│
                       └───────────────────────────────────────────┘
```

---

## 3. Axe 1 — Innovations Architecturales

### 3.1 Retro-Looped Transformer (*Upcycling récurrent sans repartir de zéro*)

**Analogie simple** : au lieu d'acheter une voiture 3× plus lourde pour grimper une côte raide, on donne à notre moteur actuel la capacité de **repivoter dans un espace de réflexion interne** 1, 2, 3 ou 4 fois selon la difficulté du tour.

**Comment ça fonctionne concrètement** :
- On découpe notre modèle `M2X v10` (`3B`, `26` couches) en 3 blocs :
  1. **Prelude** (`couches 0..5`) : lit et encode `<world>`, `<obs>`, `<chat>` une seule fois.
  2. **Recurrent Core** (`couches 6..19`, `14` couches) : **exécuté `R` fois en boucle dans l'espace caché continu** (`R ∈ {1, 2, 3, 4}`).
     - À `R = 1` : $6 + 14 + 6 = 26$ couches (strictement identique à `v10`).
     - À `R = 4` : $6 + 4 \times 14 + 6 = \mathbf{68}$ **couches effectives** — **sans ajouter un seul Mo de poids denses en VRAM** !
  3. **Coda** (`couches 20..25`) : traduit l'état réfléchi final en tokens DSL/chat.
- **3 stabilisateurs clés** (inspirés de *Huginn-3.5B*, Geiping et al. 2025 & *Mixture-of-Recursions*) :
  - **Porte d'injection d'entrée (*Input Injection*)** :
    $$h^{(r+1)} = \text{Core}_r\!\left(\text{RMSNorm}\bigl(h^{(r)} + \alpha_r \cdot h_{\text{prelude}}\bigr)\right)$$
    → empêche le modèle d'« oublier » la consigne utilisateur après plusieurs boucles.
  - **Embedding d'itération $e_r$ + mini-LoRA dédié par boucle** ($\text{LoRA}_r$, initialisé à **0**) → garantit qu'au pas 0 de l'entraînement, **`R = 1` reproduit exactement `v10`** (zéro perte de compétence, *upcycling* ultra rapide !).
  - **Adaptive Halting Gate (*PonderNet / ACT*)** : une mini-tête linéaire décide après chaque boucle s'il faut continuer ou s'arrêter. Un simple `"salut"` s'arrête à `R=1` ; un scénario `D12` (autorité + inventaire périmé + creeper + craft exact) boucle à `R=3..4`.

**Voie de déploiement progressive** :
1. **Prototype immédiat (compatible `llama.cpp` sans patch)** : **COCONUT** (*Chain of Continuous Thought*) — générer 4 à 8 « tokens de pensée latente » continus avant `<act>`/`<say>`.
2. **Version complète** : patch GGML léger (~150 lignes C++) exécutant la boucle `6..19` avec KV-cache partagé ou indexé par boucle `r`.

**Gains & avantages attendus** :
- Profondeur de raisonnement **×2,6** (`26 → 68` couches) à **empreinte VRAM constante (~3,4 Go en Q8_0)**.
- Allocation adaptative du calcul : rapide sur les tours triviaux, profond sur les tours `L3/L4`.
- Amélioration majeure attendue sur `D02` (arithmétique/conservation), `D05` (géométrie 3D), `D09` (DSL imbriqué) et `D12` (gauntlet multi-pièges).

---

### 3.2 World-State Slot Cross-Attention + Differential Attention

**Analogie simple** : au lieu de demander à un joueur de Minecraft de relire 4 pages de journal papier pour savoir s'il a 3 ou 4 lingots de fer dans sa poche, on lui épingle **un petit HUD en direct** qu'il regarde directement à chaque pensée.

**Comment ça fonctionne concrètement** :
- Avant chaque appel LLM, le simulateur Rust (ou Mineflayer en live) extrait un état structuré exact et le compresse en **`K = 32` slots mémoire épinglés** :
  - Slots `0..7` : inventaire réel exact + outils équipés + durabilités.
  - Slots `8..15` : derniers coffres/fours réellement ouverts (avec horodatage de fraîcheur !).
  - Slots `16..21` : géométrie 3D locale (hauteur, eau/lave adjacente, abri, portée réelle).
  - Slots `22..25` : vitaux (HP, faim, oxygène, feu, heure du jour/nuit, menaces proches + distance).
  - Slots `26..31` : joueurs présents, statut d'autorité (propriétaire / allié / inconnu), tâches actives/annulées.
- Dans le *Recurrent Core*, on insère une couche légère de **Gated Cross-Attention** (`gate = tanh(γ)`, initialisé à `γ = 0` pour préserver `v10` au step 0) : les tokens du modèle **lisent directement ces 32 slots à chaque boucle**.
- On complète avec **Differential Attention** (`softmax(Q1 K1^T) - λ softmax(Q2 K2^T)`) qui soustrait activement l'attention portée aux anciens `<obs>` périmés (problème `D03 stale sheet` et `D08 compaction`).

**Gains & avantages attendus** :
- **Effondrement structurel des hallucinations d'état** (inventaire inexistant, faux succès, oubli de mort `post_death_inv_hallucination`).
- Résistance native aux injections de chat (`D07`) : le statut d'autorité vit dans un slot dédié, pas dans le même flux texte que le message de l'intrus !
- Coût négligeable en paramètres (`< 3 %` du modèle) et en latence (`32` tokens clés seulement).

---

### 3.3 Multi-Token Prediction (MTP-4)

**Principe** (popularisé par *DeepSeek-V3*) : au lieu de seulement prédire le token $t+1$, on attache 3 petites têtes supplémentaires qui prédisent $t+2$, $t+3$ et $t+4$ à partir de l'état caché courant.

**Double bénéfice gratuit** :
1. **Meilleure planification interne** : l'état caché au milieu d'un `<act>` doit déjà « connaître » l'argument, la quantité et la condition de fin 4 tokens à l'avance → baisse des erreurs de syntaxe et des boucles.
2. **Speculative Decoding natif (`2× à 3×` tok/s en live)** : les 4 tokens sont proposés d'un coup puis validés en 1 seule passe avant → crucial pour réagir vite face à un creeper ou une chute dans la lave.

---

### 3.4 Exploration Backbone MoE fin (`~8B total / 2B actifs`)

**Idée** : à tester *après* validation de `M2X-LUMEN` sur `3B` dense. Un modèle *Mixture-of-Experts* fin (ex. 8 experts par couche dont 2 actifs + 1 expert partagé) consomme **moins de calcul et va plus vite en live qu'un `3B` dense**, tout en stockant **`~2,5×` plus de connaissances Minecraft** (recettes, mécanique de blocs, nuances FR/EN, patrons de construction 3D).

---

## 4. Axe 2 — Méthodes de Génération & *Test-Time Compute*

C'est ici que M2X dispose d'un **avantage compétitif unique** : le simulateur Rust `sim/m2x` est local, déterministe et ultra rapide (`< 0,5 ms/pas`).

### 4.1 Dynamic State-Aware GBNF (*Grammaire conditionnée par l'état réel*)

**Le problème actuel** : notre grammaire statique `m2x_dsl.gbnf` garantit une syntaxe valide, mais n'empêche pas le modèle d'écrire `give iron_ingot 4` quand il en possède `0`, ou `craft diamond_pickaxe` sans table de craft.

**Comment ça marche** :
- Juste avant de générer un tour (`< 0,2 ms`), un générateur Rust inspecte l'état courant et compile un **masque de logits / grammaire GBNF dynamique** :
  - les items/blocs/entités autorisés dans les verbes `give`/`drop`/`equip`/`use` sont restreints à ceux **réellement possédés ou détectés** ;
  - la possibilité d'utiliser une recette tient compte de la station accessible et des matériaux (tout en gardant une branche explicite `say` / `q` / action d'acquisition pour que le modèle puisse expliquer un manque ou aller miner d'abord !).
- **Important** : on **co-entraîne le modèle avec ce masque** (*Grammar-Aligned RL*) pour éviter tout biais entre entraînement et inférence.

**Gains attendus** : **`0` erreur JS/syntaxe**, chute drastique des actions impossibles et des faux dons/crafts fantômes.

---

### 4.2 Dream-Before-Act (*MCTS / MuZero-LLM dans un clone Rust en 2 ms*)

**Analogie simple** : avant de poser un bloc ou de sauter dans une grotte, le joueur joue le coup « dans sa tête » en 2 millisecondes pour vérifier qu'il ne meurt pas et qu'il obtient bien le résultat voulu.

**Fonctionnement en 4 étapes** :
1. **Proposition (`K = 4` ou `8`)** : le modèle propose `K` plans `<act>` candidats (en variant la température ou la profondeur de boucle `R=1..4`).
2. **Simulation parallèle** : chaque plan est exécuté dans une copie jetable **`World.clone()`** en Rust (`~0,5 ms` par branche → `~2 ms` au total).
3. **Évaluation par le vérificateur neuro-symbolique (`Rust-PRM`)** : chaque branche reçoit un score exact : objectif progressé ? item protégé intact ? dégâts/mort ? boucle ? conformité aux règles de sécurité ?
4. **Auto-correction avant d'agir** :
   - Si au moins un plan est propre, on exécute le meilleur dans le vrai monde.
   - Si **tous** échouent, on injecte le diagnostic réel du clone (`<sim_err>`) dans le prompt pour **1 passe de réparation** *avant* d'exécuter quoi que ce soit en live.

**Gains attendus** : transformation immédiate de `Bo1` en `Bo4/Bo8` vérifié physiquement — **gain massif attendu dès `v10`, sans même ré-entraîner !** (Et sur un serveur live Minecraft, la projection locale de l'état connu est simulée dans le même clone Rust.)

---

### 4.3 Raffinement par *Discrete Masked Diffusion* sur `<act>` *(Expérimental)*

**Pourquoi** : écrire un programme DSL imbriqué (`seq`, `repeat`, `if`, `until`, `@ref`) mot par mot de gauche à droite est fragile — une mauvaise variable au token 5 condamne la parenthèse fermante au token 40.

**Principe** : une tête optionnelle génère le squelette DSL complet en parallèle puis le **raffine en `2 à 4` passes de débruitage discret** (remplaçant les tokens incertains en tenant compte du début *et* de la fin du programme). Très prometteur sur `D09` (AST imbriqués complexes) et `D05` (coordonnées 3D cohérentes).

---

## 5. Axe 3 — Méthodes d'Entraînement (*Percée RL & Quantification*)

### 5.1 Hint-Annealed GRPO (*Tuer le mur `104 / 128 no_clean_winner`*)

**Diagnostic** : en GRPO/Dr.GRPO classique, si les 8 tentatives d'un scénario difficile `L4` échouent toutes (`0/8`), toutes reçoivent la même récompense → l'avantage $A_i = r_i - \bar{r}$ vaut **`0`** → **aucun apprentissage !** C'est le gaspillage exact que nous venons de mesurer sur `v10 rlA_r1` (`81 %` des prompts).

**Solution** :
1. Quand un scénario `L3/L4` fait `0/8` gagnants, on déclenche **1 rollout guidé** avec un indice léger (ex. la 1ère sous-étape valide ou la contrainte oubliée dans `<think>`).
2. On réintègre ce rollout dans le groupe avec un **poids d'importance Off-Policy contrôlé** (clippé façon PPO/DAPO) pour tirer la politique vers la bonne trajectoire.
3. On **réduit progressivement (annealing)** la force de l'indice au fil des rounds (`50 % → 25 % → 0 %`) jusqu'à ce que le modèle réussisse **sans aucun indice**.

**Gain attendu** : passage de ~`19 %` à **`60–80 %` de prompts effectivement utiles** en RL — débloque enfin l'apprentissage sur `L3`, `L4` et `D12` !

---

### 5.2 Adversarial Red-Team Curriculum (*Auto-générateur PAIRED*)

**Principe** : une banque statique de 300 scénarios finit toujours par être soit trop facile (`8/8`), soit trop dure (`0/8`). Un **générateur antagoniste paramétrique** mutate dynamiquement le monde Rust (stocks, outils manquants, coffres vides/faux, menaces nocturnes, intrus FR/EN, messages contradictoires) en ciblant la **Zone de Développement Proximal (`25 % – 65 %` de taux de réussite)** — exactement là où la variance de récompense (donc le signal d'apprentissage) est maximale.

---

### 5.3 Token-Level Counterfactual Rust-PRM (*Crédit chirurgical*)

**Problème du reward binaire final** : dire « raté `0` » à un épisode de 6 tours qui avait pourtant 5 tours parfaits et 1 seule erreur à la fin punit les bons réflexes.

**Solution** :
- Le vérificateur Rust attribue un reward **exact par tour et par segment de tokens** : `+` sur chaque sous-objectif progressé ou vérification d'état honnête ; `-` **uniquement** sur la ligne exacte où un item protégé est détruit, une hallucination écrite ou un intrus obéi.
- **Bonus contrefactuel strict** : sur une paire jumelle `(Monde A, Monde B)`, le bonus maximal n'est accordé **que si les deux mondes réussissent avec des plans adaptés différents** — rendant les raccourcis lexicaux mathématiquement non rentables.

---

### 5.4 Boucle *AlphaZero-LLM* (`Policy → Dream MCTS → Distill → Policy`)

C'est la synergie ultime entre nos axes 1, 2 et 3 :
1. En entraînement, **Dream-Before-Act (`Bo8` + Rust)** trouve des solutions brillantes à des scénarios `L4` impossibles en `Bo1`.
2. On **distille** cette distribution de recherche (et les plans vérifiés) directement dans la politique rapide **`Bo1`** et dans les itérations internes **`R = 2..4`**.
3. La politique rapide devient plus forte → son `Dream-Before-Act` explore encore plus loin → cycle auto-amplifiant !

---

### 5.5 QAT-RL natif (`INT4 / INT6` Fake-Quant pendant tout le RL)

**Constat** : faire `50–80` steps de QAT-LoRA tout à la fin améliore un peu, mais les gros écarts (`-6,41 pp` entre `Q8_0` et `Q4_K_M`) viennent du fait que les poids RL sont optimisés uniquement en `bf16`.

**Solution** : injecter une **quantification simulée (*Straight-Through Estimator* `q4_k` / `q6_k`) dans le forward pass pendant tout le RL** (en gardant les poids maîtres et gradients en `bf16`). Le modèle apprend des solutions **naturellement robustes aux arrondis 4-bit** → objectif : **`Q4_K_M` / `Q6_K` à `98–99 %` du score `Q8_0`** !

---

## 6. Synthèse des Gains Attendus & Feuille de Route Expérimentale

| Innovation | Mur ciblé | Complexité | Déploiement `llama.cpp` | Gain attendu |
|---|---|---|---|---|
| **Dynamic State-GBNF** | Hallucinations + JS err | Faible | Natif (grammaire dynamique) | `JS → 0`, `-20 à -35 %` d'actions impossibles |
| **Dream-Before-Act (`Bo4/Bo8`)** | Erreurs de planification / mort | Moyenne | Wrapper Python + Rust (`~2 ms`) | **`+8 à +18 pts`** sur `DiamondBench Strict` sans ré-entraîner |
| **Hint-Annealed GRPO** | `81 %` grad RL nul | Moyenne | Transparent (train-only) | `3–4×` plus de signal RL sur `L3–L4` |
| **Adversarial PAIRED + Token-PRM** | Sur-apprentissage / raccourcis | Moyenne | Transparent (train-only) | Meilleur transfert `v5` / `DiamondBench` / `LiveDiamond` |
| **QAT-RL natif** | `-6,4 pp` en `Q4_K_M` | Faible | Natif (GGUF standard) | Écart `Q8_0 → Q4_K_M` réduit de `6,4 pp → ~1 pp` |
| **Retro-Looped Core (`R=1..4`)** | Profondeur fixe `26` couches | Élevée | COCONUT (direct) ou ~150 lignes GGML | Raisonnement `68` couches à poids constant `3B` |
| **World-State Slots + DiffAttn** | Hallucinations d'état `50–66 %` | Élevée | Extension légère runtime | Grounding architectural (chute massive `D03`/`D07`/`D08`) |
| **MTP-4** | Vitesse live + planification | Moyenne | Natif speculative decoding | **`2× – 3×` tok/s** en live |
| **AlphaZero-LLM Distill** | Plafond `Bo1` sur `L4` | Moyenne | Transparent (train-only) | Transfère la puissance `Bo8` dans le modèle rapide |
| **MoE `8B-A2B` / Diffusion `<act>`** | Capacité / AST imbriqués | Très élevée | Speculative / expérimental | Nouvelle frontière Pareto *Score vs Latence* |

### Plan d'exécution rigoureux en 4 phases (chacune mesurée sur `DiamondBench v1` + `LiveDiamond v1` + `Frontier Board`)

1. **Phase 1 — Test-Time Breakthrough (`~0 \$`, inférence pure sur `v10`)** :
   - Implémenter **Dynamic State-GBNF** + **Dream-Before-Act (`Bo4`)** sur `v10` final.
   - Valider `Bo1` vs `GBNF` vs `GBNF + Bo4` sur `DiamondBench v1` et `LiveDiamond v1`.
2. **Phase 2 — RL Breakthrough (`v11-RL`, `~6–8 h` L40S ≈ `12–15 \$`)** :
   - **Hint-Annealed GRPO** + **Adversarial Red-Team Curriculum** + **Token-Level Counterfactual Rust-PRM** + **QAT-RL natif** + distillation **Dream-Before-Act**.
   - Critère de succès : passer `no_clean_winner` sous `35 %`, réduire l'écart `Q8 → Q4` sous `1,5 pp`, et battre nettement `v10` sur `DiamondBench v1` + `LiveDiamond v1`.
3. **Phase 3 — Architecture Breakthrough (`M2X-LUMEN`, `~12–18 h` H100/L40S ≈ `25–40 \$`)** :
   - Upcycling du meilleur checkpoint `v11` vers **Retro-Looped Core (`R=1..4` + Halting Gate)** + **World-State Slot Cross-Attention (`K=32`)** + **Differential Attention** + **MTP-4**.
   - Ablations propres (1 ingrédient à la fois) publiées dans `Frontier Board`.
4. **Phase 4 — Wildcard Expérimental** :
   - Comparer un backbone **MoE `8B-A2B`** et/ou une tête **Discrete Masked Diffusion** sur `<act>` selon les résultats de la Phase 3.

---

## 7. Résultats Empiriques Phase 1 (`omega_v10_rlA_r2-Q8_0`, `0` ré-entraînement)

| Mode | Diamond (IC95) | Strict % | Goal % | World CF | Chat CF | Halluc % | JS Err | Latence |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Bo1` | `4,3` `[1,1, 8,5]` | `5,0 %` | `40,0 %` | `0,0 %` | `11,1 %` | `51,7 %` | `327` | `2 298 ms` |
| `DynamicGBNF` | **`11,1`** `[6,1, 18,0]` | **`13,3 %`** | `45,0 %` | `5,3 %` | `11,1 %` | `43,3 %` | **`63`** | `2 671 ms` |
| `DreamBo4` | **`14,8`** `[9,6, 20,5]` | **`16,7 %`** | `49,2 %` | `0,0 %` | `11,1 %` | **`41,7 %`** | **`52`** | `10 327 ms` |
| **🥇 `LUMEN`** | **`18,7`** `[12,1, 26,6]` | **`21,7 %`** | **`50,8 %`** | **`15,8 %`** | **`22,2 %`** | `43,3 %` | **`12`** | `10 211 ms` |

- **Gain apparié `LUMEN` vs `Bo1`** (`120` scénarios, bootstrap cluster 95 %) : **`21` victoires / `1` défaite**, **`Δ Diamond = +14,4 [+7,9, +21,8]`** (**`4,35×`**), **`Δ Strict = +16,7 pp [+9,8, +23,8]`** (**`4,34×`**), **`Δ Goal = +10,8 pp`**, **`Δ JS Err = -315` (`-96,3 %`)**.
- *(Note : `DynamicGBNF` a subi `1/120` erreur d'infrastructure comptée comme échec. `DreamBoK` et `LUMEN` font du lookahead via `World.clone()` dans le simulateur ; pour le live réel, un projecteur d'état `Real.state() → sim.World` est requis.)*

---

*Document préparé le 27 décembre 2026 (`M2X-LUMEN`). Aucune donnée d'entraînement ni secret inclus.*
