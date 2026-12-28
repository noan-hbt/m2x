# M2X — Chronique Complète du Projet, Avancées, Benchmarks & Post-Mortems

> **Date du snapshot** : 27 décembre 2026 (23h59 CET)  
> **Dépôt** : https://github.com/noan-hbt/m2x  
> **Objectif** : Modèle maison `3B` qui joue à Minecraft `1.21.11` en temps réel, vérifiable dans son simulateur Rust déterministe et mesuré par des benchmarks anti-overfit.

---

## 1. Vue d'ensemble & Architecture Technique de M2X

M2X n'est pas un simple chatbot branché sur Mineflayer : c'est une **pile agentique complète** conçue pour la vitesse temps réel, la vérifiabilité formelle et la résistance aux pièges.

| Composant | Rôle exact | Points clés |
|---|---|---|
| **Langage DSL (`dsl/`)** | Langage d'actions typé et compact (`93` symboles) | Double validation stricte **`dsl/parse.py`** + **Node `dsl/parse.js`** ; stream structuré `<world>`, `<obs>`, `<chat>`, `<think>`, `<say>`, `<meta>`, `<act>`, `<q>`, `<eot>`. Grammaire **`m2x_dsl.gbnf`** (`67,8 Ko`, `-38,3 %` vs legacy, `93/93` symboles). |
| **Simulateur Rust (`sim/m2x`)** | Jumeau numérique déterministe de Minecraft `1.21.11` | `sim/data/mc.json`, physique/craft/cuisson/combat/blocs réels, exécution `< 0,5 ms/pas` + `World.clone()` instantané. Permet le RL massif, la vérification `witness` et le futur *Dream-Before-Act*. |
| **Exécuteur Live (`executor/`)** | Pont Mineflayer vers un vrai serveur Minecraft | `serve.js` (+ `livediamond_v1/bridge_serve.js` pour télémétrie poussée toutes les 2 s sans bloquer les actions longues), correction pathfinding eau (`liquidCost` + récupération *stuck-in-water*), anti-deadlock `LoopDetector`. |
| **Visualiseur Web 3D** | Observation live dans le navigateur depuis n'importe où | `prismarine-viewer` embarqué (remapping blockStates `1.21.11 → 1.21.4`, sans `node-canvas`), streaming temps réel **SSE / WebSocket**, surbrillance + suivi caméra de **Maax**, panel de commandes local, URL courte via `sslip.io`. |
| **Moteur Zéro-Fuite (`omega_v7/decontamination.py`)** | Garde-fou anti-contamination train/bench | `8` plages de seeds réservées + `58` prénoms réservés (`v1..v5` + démo), indexation `DecontaminationIndex`, MinHash 128 permutations, protection des noms vanilla Minecraft. *(Vérifié aussi manuellement à `0` hit sur les `11` nouveaux prénoms et seeds `89xxxx` de `DiamondBench v1` dans le mix `v10`.)* |
| **Poids d'initialisation** | `mistralai/Ministral-3-3B-Base-2512` (extraction text-only) | `bf16` ≈ `6,8 Go`, `Q8_0` ≈ `3,40 Go`, `Q6_K` ≈ `2,63 Go`, `Q5_K_M` ≈ `2,30 Go`, `Q4_K_M` ≈ `2,00 Go`. |

---

## 2. Chronologie Complète des Générations de Modèles

### 2.1 Ère Genesis (`v1..v4`, `v5`, `v5_pro`, `v6_ultra_rl`)
- Premiers prototypes de données synthétiques, SFT et RL sur `Ministral-3-3B` (text-only) avec construction de la première boucle DSL + simulateur Rust + benchmarks initiaux (`bench/`, `bench_hard/`).
- Exports archivés : **`genesis_v5_pro`** (`Q4_K_M`, `Q5_K_M`, `Q8_0`) et **`genesis_v6_ultra_rl`** (`Q5_K_M_imatrix`, `2,30 Go`).

### 2.2 Ère OMEGA `v7` & `v7.2` (H100 — 22 décembre 2026)
- Création de l'infrastructure zéro-fuite (`omega_v7/decontamination.py`), du pilote cognitif (`cognitive_pilot.py`) et de la **Zero-Quota Boost Factory** (`12k` paires DPO same-state Rust + `8k` scénarios simulés perturbés).
- `v7.2` ajoute : DPO batché, corrections `io6`, remédiation ciblée `F04/F03/F09/F01`.
- **Scores `bench_omega` (`v2`, `144` scénarios, `reps=1`)** :
  - **`omega_v7-Q8_0`** : `S_sim = 38,89 %` (`Mirror36 = 44,4 %`, `Goal = 40,3 %`, `DSL = 99,1 %`, `30` DSL invalides).
  - **`omega_v7_2-Q8_0`** : **`S_sim = 39,58 %`** (`Goal = 45,8 %`, **`DSL = 99,9 %`**, `3` DSL invalides seulement) ; **`Q4_K_M_io6 = 39,58 %`**.
  - Sur `bench_omega_v3` sous-ensemble `F13_executor_friction` (`16×3`) : **`v7.2 Q8_0 = 6,25 %`** (`grd = 0,710`) → révèle le besoin critique d'entraîner sur la friction d'exécution réelle !

### 2.3 Ère OMEGA `v8` → `v8.1` → `v8.2` → `v8.3` (22–23 décembre 2026)
- Introduction de **`bench_omega_v3`** (`160×3 = 480` épisodes, `F01..F13` incluant `F13_executor_friction` et `state_groundedness`).
- Innovations `train_omega_v7.py` : packing, schedule WSD, bucket-loss, completion-only DPO/Dr.GRPO, déploiement du modèle live `v8.1 DPO Q8_0` sur le visualiseur 3D.
- **Progression `v3` mesurée** (`160×3`) :
  - `sft_v8_base` : `32,75 %` (`CI95 [25,21, 39,37]`, `F13 = 14,6 %`, `grd = 0,8619`, **`210`** hallucinations).
  - `sft_v81` : `40,92 %` (`+8,17 pp`, `grd = 0,9005`, `145` hallucinations).
  - **`dpo_v81`** : **`45,30 %`** (`CI95 [37,50, 52,50]`, **`F13 = 33,3 %`**, `grd = 0,9161`, `139` hallucinations).
  - `rl_v81` : `43,80 %` | `soup_v81` : `44,66 %`.
  - `dpo_v82` : `42,41 %` | `soup_3way` : `40,49 %` (`-5,21 pp` significatif vs `dpo_v81`).
  - **Leçon majeure** : trop empiler de SFT/soup non calibré autour de `v8.2` dilue `F13` (`33,3 % → 12,5 %`) ; la référence de départ doit rester le meilleur checkpoint aligné !

### 2.4 Ère OMEGA `v9` → `v9.1 Turbo` → `v9.2` (23–26 décembre 2026)
- **Wave 1–3 (`10` agents `m2x-v9-helium` + flottes parallèles `opencode` / `commandcode`)** :
  - Innovations intégrées : `NEFTune`, curriculum, `ORPO` / `RPO-v2` / `IPO` / `KTO`, `HardenedPRM (30/30 exploits patchés)`, `AdaptiveKLPID`, `QAT-LoRA`, couverture DSL **`93/93`**, **`bench_omega_v4` (`80/80` witness)**.
  - **Bench ablation `v9.1` (4× H200 / turbo `--rl-snap-every 25`, `10×` plus rapide en RL)** :
    - `sft_v9_w3` : `37,07 %` | `ipo_w3` : `35,47 %` (`F13 = 0,0 %`) | `rpo_v2_w3` : `38,46 %` | `orpo_w3` : `38,94 %`
    - **`rl_w3_r1` (H200)** : **`46,42 %`** (`CI95 [38,96, 53,75]`, **`F13 = 39,6 %`**, **`grd = 0,9225`**, `136` hallucinations).
- **`v9.2`** : flotte **`10×10` DeepSeek v4.1 Flash Fast** — données ciblées `F04`, `F07/F02/F08/F09/F11/F13`, `v9_2_replay_balancer.py`, `guardrail v9.2`, profils `ngram-mod`.

### 2.5 Ère OMEGA `v9.3` Dual-Track Dr.GRPO + Super-Soups (26–27 déc. 2026, OVH2 L40S)
- Passage au **2e compte OVH (`GRA11`, `l40s-90`, `$1.80/h`)** suite à l'épuisement d'OVH1 et aux `HTTP 503` temporaires de Colab (`H100`/`A100`).
- Nouveautés : **`bench_omega_v5`** (`96×1`, contrefactuel anti-raccourci), **`imatrix 512` chunks** (`4×` plus rapide que 2048, `93/93` DSL), **2 pistes Dr.GRPO parallèles (`rlA` + `rlB`, 6 rounds complets)** + **Super-Soups**.
- **SOTA historique établi (VM supprimée proprement après `DONE`, `0,00 \$/h`)** :
  - **🥇 `supersoup_50_50` (`50% rlA_r2 + 50% rlB_r3`, `Q8_0`)** : **`v3 = 48,40 %`** (`CI95 [41,04, 55,62]`, `+2,71 pp` apparié vs `rl_w3_r1` `45,73 %`, `+1,98 pp` vs H200 `46,42 %`), **`F13 = 45,8 %`**, **`DSL = 100,0 %`**, `F11 = 94,4 %`, `F12 = 75,0 %`, `F04 = 19,4 %` | `v5` : `Goal = 24,0 %`, `Strict = 5,2 %`, `Halluc = 50,0 %`, `JS err = 7`.
  - **🥈 `traj_soup_A` (`Q8_0`)** : **`v3 = 47,92 %`**, **`F04 = 100,0 %`**, **`DSL = 100,0 %`** | `v5` : `Goal = 28,1 %`, `Strict = 3,1 %`, `JS err = 9`.
  - Records notables : `rlA_r2` (`v5 Halluc = 46,9 %`), `rlB_r2` (**`v5 Goal = 32,3 %`, `Strict = 7,3 %`**), `supersoup_35_65` (**`JS err = 1`**).
  - **Choc quantification mesuré** : `supersoup_50_50_Q4KM_sens_Q6K` = **`41,99 %`** (**`-6,41 pp`** vs `Q8_0`) → motive directement QAT-LoRA (`v10`) puis QAT-RL natif (`v11`).

### 2.6 Ère OMEGA `v10` (27 déc. 2026 — **TERMINÉ**, VM OVH2 supprimée)
- **Conçu et codé par 10 superviseurs (`m2x-v10-supervisor`, flottes `commandcode` + `opencode` DeepSeek v4.1 Flash `high`/`max`)** :
  - **10 piliers `P1..P10`** : **`117 / 117` tests unitaires PASS**, **`10 726` SFT + `8 377` DPO + `300` scénarios RL** (`v10_rl_bank_300`, `150` paires A/B × `15` familles incluant `F14–F16`).
  - Mix unifié `data/omega_v10/mix/` : **`gate_ok = true`**, **`52 855` lignes auditées**, **`0` leak**, **`93/93` DSL**, `19 810` SFT train / `2 190` val, `19 888` DPO train / `2 213` val, `0` twin orphelin, `think_gap = 0,0`, `len_bias_abs = 0,0174`.
  - Piliers clés : World-State Ledger (`P1`), Causal Twins `World.clone()` (`P2`), World-Model Dynamics (`P3`), Loop-Breaker & Syntax Fuzz (`P4`), Constrained Logistics (`P5`), Spatial/Water/Triage (`P6`), Social/Adversarial Chat Twins (`P7`), CTCL/RHO-1/DAPO/GSPO/TIES-DARE-SLERP (`P8`), `m2x_dsl.gbnf` `67,8 Ko` + `PreExecVerifier Bo4` + `MicroNav` (`P9`), Orchestrateur Union-Find + `v10_rl_bank_300` (`P10`).
  - Outils prod : `v10_spectral_merge.py` (fusion streaming faible RAM).
- **Résultats finaux vérifiés (`v3` `160×3`, `v5` `96×1`, sans GBNF)** :
  - **Warm-start** depuis `v9.3 supersoup_50_50` (re-évalué : `v3 = 47,12 %`, `v5 Goal = 28,12 %`, `Strict = 5,21 %`, `Halluc = 50,0 %`).
  - **Stage 1 (`sft_v10`)** : `val_ce` `0,5378 → 0,3132` | **`F04 = 63,9 %` (`+44,5 pp`)**, **`F01 = 38,9 %` (`+11,1 pp`)**, **`F03 = 22,2 %`**, **`F10 = 94,4 %`**, **`v5 Strict = 6,2 %`**, **`False refusals` divisé par 2 (`13,3 % → 6,7 %`)** (`v3` global temporairement `43,11 %` avant ORPO/RL).
  - **Stage 2 (`orpo_v10`)** : **`v3 = 46,42 %`**, **`DSL = 99,9 %`**, **`F04 = 97,2 %` (`grd = 100,0 %`)**, **`F01 = 44,4 %` (`+16,6 pp` vs baseline)**, **`F03 = 25,0 %` (`+8,3 pp`)** | `v5` : `Goal = 24,0 %`, `Strict = 5,2 %`, `Halluc = 53,1 %`.
  - **Stage 3 (`rlA` + `rlB`, 6 rounds Dr.GRPO, `18,7 / 46,1 Gio` VRAM)** :
    - 🥇 **`rlA_r2` (vainqueur)** : **`v3 = 49,36 %`** *(record historique)*, `v5 Strict = 7,29 %`, `Goal = 25,0 %`, `Halluc = 53,12 %`, `comp = 28,32`.
    - 🥈 `rlA_r1` : `v3 = 45,67 %`, `v5 Strict = 9,38 %`, `Goal = 27,08 %`, `Halluc = 44,79 %`, `comp = 27,53`.
    - 🥉 `traj_soup_A` : `v3 = 47,22 %`, `v5 Strict = 7,29 %`, `Goal = 19,79 %`, **`Halluc = 42,71 %`** *(plus bas historique)*.
    - `rlB_r2` : `v3 = 41,13 %`, **`v5 Strict = 10,42 %`** *(record historique)*, **`Goal = 32,29 %`** (`JS = 5`).
    - `rlB_r3` : `v3 = 40,17 %` (**`DSL = 100,0 %`**), `v5 Strict = 9,38 %`, `Goal = 31,25 %`, **`JS = 2`** *(record historique)*.
  - **Stage 5 (export pre-QAT `rlA_r2` + `imatrix 512`, 5 quants GGUF)** :
    - *Note post-mortem* : le legacy `omega_v7/v9_w2_qat_lora.py` effectuait un aller-retour GPU→CPU→NumPy sur les 364 couches par passe (bloqué 43 min à 2 % GPU) ; bascule propre sur le fallback pre-QAT `rlA_r2` + `imatrix 512`. Le nouveau `lumen/train_hint_grpo_qat.py` implémente le STE 100 % PyTorch GPU sans ce défaut.
    - **`Q6_K` (`2,82 Go`)** : **`v3 = 49,31 %`** `CI95 [41,25, 56,04]`, `DSL = 99,9 %`, `v5 Strict = 5,2 %`, `Goal = 20,8 %`, `Halluc = 51,0 %`, `JS = 21`.
    - **`Q4_K_M_sens_Q6K` (`2,33 Go`)** : `v3 = 44,18 %` `CI95 [36,25, 50,42]`, `DSL = 99,8 %`, `v5 Strict = 4,2 %`, `Goal = 21,9 %`, **`Halluc = 44,8 %`**, `JS = 25`.
  - **Persistance & arrêt propre** : `161` objets (`21,25 Gio`) archivés sur S3 **et** copiés sur Google Drive (`M2X/omega_v10/`), VM OVH2 supprimée (`0,00 \$/h` vérifié).

### 2.7 Ère `M2X-LUMEN` (`lumen/` — **IMPLÉMENTÉ & VÉRIFIÉ `215/215 PASS`**)
- Suite complète des 3 phases codée, auditée en **2 vagues red-team indépendantes** (`R1` : `14 P0 + 16 P1` ; `R2` : `9 P0 + 15 P1`) et corrigée intégralement :
  - **`215 / 215` tests `unittest` PASS** (PyTorch CPU + Rust `sim.m2x` + Node `dsl/parse.js`).
  - `DiamondBench v1` witness probe : **`189 / 189` tours acceptés** par `DynamicGBNF` / `check_turn_against_state` (`0` rejet).
  - `adversarial_fuzz_bank.py` : **`60 / 60` OK**, `0` leak `decontam_69`.
  - Vitesse mesurée : `DynamicGBNF` **`0,0158 ms`** médiane (`0,0051 ms` en cache) ; `DreamBeforeAct` **`0,852 ms`** (`5` candidats) / `3,171 ms` (`8` candidats).
  - **Phase 1 (`eval_lumen_ablation.py`)** sur `omega_v10_rlA_r2-Q8_0.gguf` (**TERMINÉ, `0` ré-entraînement, `120` scénarios**):
    - `Bo1` : `Diamond = 4,3`, `Strict = 5,0 %`, `Goal = 40,0 %`, `Halluc = 51,7 %`, `JS err = 327`, `2 298 ms/tour`.
    - `DynamicGBNF` : **`11,1` (`+6,8`, `11W/1L`)**, **`Strict = 13,3 %` (`+8,3 pp`)**, `Goal = 45,0 %`, `World CF = 5,3 %`, `Halluc = 43,3 %`, `JS err = 63` (`-264`), `2 671 ms/tour` *(1/120 erreur infra)*.
    - `DreamBo4` : **`14,8` (`+10,4`, `14W/0L`)**, **`Strict = 16,7 %` (`+11,7 pp`)**, **`Goal = 49,2 %`**, `Halluc = 41,7 %`, `JS err = 52` (`-275`), `10 327 ms/tour`.
    - **🥇 `LUMEN` (`DynamicGBNF + DreamBo4`)** : **`18,7` (`+14,4 [+7,9, +21,8]`, `4,35×`, `21W/1L`)**, **`Strict = 21,7 %` (`4,34×`)**, **`Goal = 50,8 %`**, **`World CF = 15,8 %`**, **`Chat CF = 22,2 %`**, **`JS err = 12` (`-96,3 %`)**, `10 211 ms/tour`.
  - **Quants `OMEGA v10` sans GBNF sur `DiamondBench v1`** : `Q4_K_M = 6,5 (Strict 8,3 %, Halluc 38,3 %, Chat CF 11,1 %)`, `Q4_K_M_sens_Q6K = 4,9`, `Q8_0 = 4,6`, `Q6_K = 3,9`.
  - **Frontier Board `20` modèles (`2 400` épisodes)** : **`+15,9 pts`** depuis `omega_v7-Q8_0` (`2,8 → 18,7`), publié sur GitHub Pages (`https://noan-hbt.github.io/m2x/`).

---

## 3. Écosystème Complet de Benchmarks & Visualisation

| Suite | Cible / Mécanisme | Taille & Pureté | Statut / Résultat clé |
|---|---|---|---|
| `bench/` & `bench_hard/` | Suites historiques initiales (Genesis) | `900000..`, `750000..` | Gelées |
| `bench_omega` (`v2`) | Sim macro + Mirror36 + Live MC | `144` scén., `850000..` | `v7 = 38,89 %`, `v7.2 = 39,58 %` |
| `bench_omega_v3` | `F01..F13` + friction d'exécution + groundedness | `160×3`, `860000..` | **`v9.3 supersoup = 48,40 %`** |
| `bench_omega_v4` | Holdout disjoint `v9` | `80`, `870000..` | Witness `80/80` OK |
| `bench_omega_v5` | Holdout contrefactuel anti-raccourci (`F24..F35`) | `96×1`, `880000..` | `rlB_r2 Goal = 32,3 %, Strict = 7,3 %` |
| **`DiamondBench v1`** *(claude3 Opus max)* | **Gauntlet 12 axes `D01..D12`, `L1..L4`, `28` paires jumelles** (19 monde, 9 chat), anti-raccourci vérifié (`ok`/faux succès = `0/120`, refus = `1/120`) | `120` scén., `890000..`, 11 nouveaux noms (`Capucine` exclu) | **`33/33` tests OK, `120/120` witness, `0` JS err.** Premiers scores réels : `v7 D=3,1 (Goal 45%, Strict 2,5%)`, `v7.2 D=0,9`. Run Colab `m2x_dbench2` en cours (`12` modèles `v7 → v9.3`). |
| **`LiveDiamond v1`** *(claude3 Opus max)* | **Quêtes live sur monde aléatoire isolé** (`diamond_pickaxe_60m` paliers `2/5/10/15/20/45/60m` + 3 quêtes), score composite `0–1000`, grades `S..F`, `bridge_serve.js` push 2s | Monde temporaire isolé (`server/world` intact) | **`87/87` tests OK**, `--sim-dry-run` OK (`965 S / 521 C / 133 F`). Prêt pour 1er run live. |
| **`M2X Frontier Board`** *(claude3 Opus max)* | **Dashboard HTML autonome façon Artificial Analysis** : courbe Frontier IC95, Pareto Intelligence/Efficacité, Leaderboard illimité, Radar 12 axes, Heatmap, `L1→L4`, taxonomie, diff A/B, arène LiveDiamond, export CSV/MD | `0` dépendance externe / `0` CDN | **`37/37` tests OK**, Edge headless vérifié (`0` err JS), `demo_board.html` (`186 Ko`). |

---

## 4. Tableau Récapitulatif de l'Évolution des Modèles

| Modèle / Checkpoint | Quant | `v2` (`144`) | `v3` (`160×3`) | `F13` | `F04` | Groundedness | `v5` Goal / Strict | `DiamondBench v1` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `omega_v7` | `Q8_0` | `38,89 %` | — | — | `0,0 %` (v2) | — | — | `3,1` (`Goal 45%`, `Strict 2,5%`) |
| `omega_v7.2` | `Q8_0` | `39,58 %` | `6,25 %` *(F13 seul)* | `6,2 %` | `0,0 %` (v2) | `0,710` *(F13)* | — | `0,9` (`Goal 45%`, `Strict 0,8%`) |
| `sft_v8_base` | `Q8_0` | — | `32,75 %` | `14,6 %` | `0,0 %` | `0,8619` | — | *(en cours `m2x_dbench2`)* |
| `sft_v81` | `Q8_0` | — | `40,92 %` | `12,5 %` | `8,3 %` | `0,9005` | — | *(en cours)* |
| `dpo_v81` | `Q8_0` | — | `45,30 %` | `33,3 %` | `0,0 %` | `0,9161` | — | *(en cours)* |
| `dpo_v82` / `soup_3way` | `Q8_0` | — | `42,41 %` / `40,49 %` | `12,5 %` / `20,8 %` | — | `0,911` / `0,899` | — | *(en cours)* |
| `rl_w3_r1` (`v9.1` H200) | `Q8_0` | — | `46,42 %` | `39,6 %` | `0,0 %` | `0,9225` | — | *(en cours)* |
| `v9.3 traj_soup_A` | `Q8_0` | — | `47,92 %` | — | **`100,0 %`** | — | `28,1 % / 3,1 %` | *(en cours)* |
| **`v9.3 supersoup_50_50`** | **`Q8_0`** | — | **`48,40 %`** | **`45,8 %`** | `19,4 %` | `0,907` *(re-éval)* | `24,0 % / 5,2 %` | *(en cours)* |
| `v9.3 supersoup_50_50` | `Q4KM_sens_Q6K` | — | `41,99 %` (`-6,41 pp`) | — | — | — | — | *(en cours)* |
| `v10 sft_v10` *(interm.)* | `Q8_0` | — | `43,11 %` | `18,8 %` | `63,9 %` | `0,904` | `21,9 % / 6,2 %` | *(après `v10`)* |
| **`v10 orpo_v10`** *(interm.)* | `Q8_0` | — | **`46,42 %`** | `6,2 %` | **`97,2 %`** | `0,884` | `24,0 % / 5,2 %` | *(après `v10`)* |

---

## 5. Catalogue des Pain Points, Incidents & Post-Mortems

### 5.1 Live Minecraft & Visualiseur 3D
- **Maax bloqué systématiquement dans l'eau** → *Cause* : pathfinding Mineflayer sous-estimant le coût liquide + blocage `LoopDetector`. *Fix* : hausse de `liquidCost`, routine de récupération *stuck-in-water*, rupture du deadlock `LoopDetector`.
- **Tables bizarres / pas d'animation joueur / latence** → *Cause* : décalage blockState IDs `1.21.11` vs `prismarine-viewer 1.21.4` + polling périodique. *Fix* : table de remapping `1.21.11 → 1.21.4`, bascule vers push partagé SSE/WebSocket, import direct `WorldView` (zéro `node-canvas`), surbrillance & caméra verrouillée sur Maax.

### 5.2 Infrastructure GPU, OVH1/OVH2 & Colab
- **Épuisement du 1er compte OVH (`~/.ovh.conf`)** → *Fix* : gel strict de tout compute sur OVH1 (lecture seule S3 uniquement pour archivage), migration vers **OVH2 (`GRA11`, quota `34 vCPU / 92 Go RAM`)**. `h100-380` dépassant le quota RAM, **`l40s-90` (`15c / 90 Go`, `1,80 \$/h`)** est le meilleur GPU disponible.
- **Colab `HTTP 503` sur `H100/A100/L4/G4`** → pénurie temporaire ; seul `T4` s'alloue de façon fiable (`976,30 CU` restantes).
- **Colab `drivemount` bloqué (timeout 180 s)** → demande OAuth interactive. *Fix* : contournement propre par **URLs S3 présignées** (GET lecture seule + PUT immédiat des rapports, zéro secret envoyé sur Colab).
- **Perte de la session Colab `m2x_dbench` (~25 min / `2,06 CU`)** → *Cause* : kernel Jupyter inactif pendant que `tmux` travaillait. *Fix définitif* : exécution **au premier plan du kernel Jupyter** (`colab exec --timeout 0` en streaming) + **upload S3 présigné instantané après chaque modèle** (`m2x_dbench2`).
- **Compilation `llama-server` CUDA sur Colab T4 (2 vCPUs) trop lente (`12/153` templates en 28 min ≈ 5h)** → *Fix* : téléchargement du **binaire officiel précompilé `b13729` CUDA 12.8** en **6 secondes** !
- **`colab upload` silencieux sur fichiers >2 Go** (`genesis_v5_pro`/`v6`) + **`ensurepip` absent sur Colab** + **bug bash `IFS=$'\t'`** → *Fixes* : Python système + `maturin`, parsing Python champ par champ, `cmake` sans Ninja.

### 5.3 PyTorch, VRAM & OOM L40S
- **Double OOM `rlA_r1` sur L40S 46 Go (`44,33` et `42,61 / 44,39 Gio`)** → *Cause* : `detect_gpu_strategy` mappait la L40S (`44,39 Gio`) sur `a100_40` avec `gc_skip_layers=10` (10/26 couches non checkpointées). *Fix permanent* : **`full_gc_enforced layers=27`** + tri des tours par longueur + `no_grad_bs=12` + `RL_BS=6` → **pic VRAM divisé par 2,4 (`43,49 Gio → 18,10 Gio`!)**, 0 OOM sur `v9.3` et `v10`.
- **Timeout `6h` sur `v9.3` Stage 4** → reprise transparente en 1 s grâce aux sentinelles (`stage*.done`). `v10` passé à `timeout 12h`.
- **Schéma JSON `bench_omega_v5`** (`{"reports": [report]}` imbriqué) → corrigé dans `run_ovh2_omega_v10.sh`.

### 5.4 Algorithmes RL, DPO, Quantification & Décontamination
- **SFT excessif / dilution de `F13`** (`v8.2 soup_3way = 40,49 %`) → toujours conserver une ancre KL (`sft_kl_beta = 0,05`) et `>= 30–33 %` de replay.
- **Écart de quantification massif (`-6,41 pp` entre `Q8_0` et `Q4_K_M_sens_Q6K`)** → motivation de `QAT-LoRA` (`v10`) puis `QAT-RL` natif (`M2X-LUMEN`).
- **`no_clean_winner = 104 / 128` (`81 %`) en RL sur tâches dures** → motivation directe de **Hint-Annealed GRPO** + **PAIRED** (`M2X-LUMEN`).
- **24 assertions `len(RESERVED_PLAYER_NAMES) == 58`** (scripts historiques `v9.2/v9.3/v10`) → conservé intact pendant le run `v10` ; à passer en `>= 69` (ajout de `DiamondBench v1`, `890000..899999` + 11 noms) avant `v11`.
- **`v10` Stage 5 legacy `v9_w2_qat_lora.py`** → aller-retour GPU→CPU→NumPy (`ste_fake_quant_np`) sur les 364 couches par passe (bloqué 43 min à 2 % GPU). *Fix* : bascule propre sur pre-QAT `rlA_r2` + `imatrix 512`, et réécriture STE 100 % GPU PyTorch dans `lumen/train_hint_grpo_qat.py`.
- **Rate-limit Google Drive (`403 Queries/min`)** → *Fix* : jamais de `tree` récursif, archives `.tar`/`.tar.gz`, backoff exponentiel automatique.

---

## 6. Archives, Stockage & Sécurité (État au `27 décembre 2026`)

| Stockage | Contenu | Volume / État |
|---|---|---|
| **Google Drive `M2X/` (`20 To`, privé)** | `genesis_v5`, `genesis_v6`, `omega_v7` → `omega_v9_3`, **`omega_v10`** (10 fichiers : 5 GGUFs, 6 LoRAs, HF `bf16`, benchs & packs), `datasets_and_results/`, `docs/` | **Archive `omega_v10` 100 % terminée (`0` erreur, `157` entrées manifeste).** |
| **Stockage S3 cloud (privé)** | Backups historiques `v7 → v9.3`, `omega_v10_ovh2/` (`161` objets, `21,25 Gio`), rapports `diamondbench_v1_history/` | Synchronisé ; **VM GPU supprimées (`0,00 \$/h` vérifié)**. |
| **Colab** | Run `DiamondBench v1` (`12` modèles historiques terminés + `4` quants `v10` & `M2X-LUMEN Phase 1` en cours) | Auto-arrêt garanti après persist S3. |

### Règles de sécurité permanentes
- Zéro compute sur OVH1 (`~/.ovh.conf`).
- Zéro secret/clé (`ovh*.conf`, `ovh*_s3_creds.json`, clés SSH) sur VM distante, git ou Drive.
- Zéro lancement de Minecraft ou LLM en local sur le PC portable (`15,8 Go` RAM).
- Zéro modification des benchmarks gelés (`bench/`, `bench_omega/`, `bench_omega_v3..v5/`, `diamondbench_v1/`, `livediamond_v1/`).
- Utilisation de `claude3` strictement réservée à l'ingénierie des benchmarks et de l'évaluation.

---

## 7. Prochaines Étapes Immédiates

1. **Finir l'archivage Drive (Lot 5/5)** : `omega_v9_3` complet (`HF bf16`, LoRAs, quants secondaires, rollouts & benchs) + `v10` dès sa fin.
2. **Récupérer la courbe historique `DiamondBench v1` (`m2x_dbench2`)** : générer le vrai **`M2X Frontier Board`** (`v7 → v9.3`, puis ajouter `v5/v6` et `v10`).
3. **Finaliser `M2X OMEGA v10` sur OVH2 L40S** : analyser Stage 3/4/5, archiver `v10` sur Drive, supprimer automatiquement la VM (`0,00 \$/h`), enregistrer `DiamondBench v1` dans `decontamination.py`.
4. **Démarrer la feuille de route `M2X-LUMEN` (`v11+`)** (voir document compagnon `M2X_LUMEN_Architecture_et_Methodes_2026-12-27.md`) : Phase 1 *Dynamic State-GBNF + Dream-Before-Act* → Phase 2 *Hint-Annealed GRPO + PAIRED + Token-PRM + QAT-RL* → Phase 3 *Retro-Looped Core + World-State Slots + MTP-4*.
