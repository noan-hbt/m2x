<img src=".github/risoprint.webp" width="100%" alt="M2X Modèle de 3 milliards de paramètres entraîné à jouer à Minecraft en temps réel. Python · Rust · PyTorch · llama.cpp">

# M2X

M2X combine un modèle de 3 milliards de paramètres, un simulateur Rust et PyTorch pour entraîner et évaluer un agent Minecraft en temps réel.

<p align="center">
  <a href="#architecture">[architecture]</a>&nbsp;&nbsp;
  <a href="#résultats--frontier-board">[résultats]</a>&nbsp;&nbsp;
  <a href="#m2x-lumen">[lumen]</a>&nbsp;&nbsp;
  <a href="#démarrage-rapide">[démarrage]</a>&nbsp;&nbsp;
  <a href="#structure-du-dépôt">[structure]</a>&nbsp;&nbsp;
  <a href="#documentation">[documentation]</a>
</p>

<p align="center">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-efe9da?labelColor=000000&logo=python&logoColor=efe9da">
  <img alt="Rust m2x_sim" src="https://img.shields.io/badge/rust-m2x__sim%20%3C0.5ms-efe9da?labelColor=000000&logo=rust&logoColor=efe9da">
  <img alt="Minecraft 1.21.11" src="https://img.shields.io/badge/minecraft-1.21.11-efe9da?labelColor=000000">
  <img alt="M2X 3B" src="https://img.shields.io/badge/mod%C3%A8le-M2X%203B-efe9da?labelColor=000000">
  <img alt="M2X-LUMEN" src="https://img.shields.io/badge/M2X--LUMEN-215%2F215%20tests-efe9da?labelColor=000000">
  <a href="https://noan-hbt.github.io/m2x/"><img alt="Frontier Board" src="https://img.shields.io/badge/Frontier%20Board-live-e24a2b?labelColor=000000"></a>
  <a href="LICENSE"><img alt="Licence MIT" src="https://img.shields.io/badge/licence-MIT-efe9da?labelColor=000000"></a>
</p>

**M2X** (pseudo en jeu : **Maax**) est un **modèle de langage maison de 3B paramètres** entraîné pour jouer à Minecraft Java `1.21.11` en temps réel (initialisé à partir des poids pré-entraînés `Ministral-3-3B-Base`, puis spécialisé via un pipeline complet **SFT → ORPO/DPO → Dr.GRPO → Soups**), couplé à son simulateur **Rust** déterministe (`< 0,5 ms/pas`), sa grammaire **GBNF dynamique** sensible à l'état et son architecture **M2X-LUMEN**.

Il ne s'agit pas d'un simple wrapper prompt + Mineflayer : tout l'écosystème est conçu pour la **vitesse temps réel**, la **vérifiabilité formelle**, l'**absence de fuite train/bench** et le dépassement des limites classiques des Transformers denses (`M2X-LUMEN`).

| Pilier | Rôle | Points forts |
|---|---|---|
| **DSL typé (`dsl/`)** | Langage d'action compact (`93` symboles) | Double validation Python + Node, grammaire `m2x_dsl.gbnf` (`67,8 Ko`), flux structuré `<world> <obs> <chat> <think> <say> <meta> <act> <q> <eot>` |
| **Simulateur Rust (`sim/`)** | Jumeau numérique Minecraft `1.21.11` | `< 0,5 ms/pas` + `World.clone()` instantané pour RL massif, témoins `witness` et recherche *Dream-Before-Act* |
| **Pipeline `OMEGA v7 → v10`** | Entraînement anti-overfit vérifié | Décontamination stricte (`8` plages de seeds, `58+` prénoms réservés), `v10` en 10 piliers (`P1..P10`, `52 855` lignes auditées, `0` fuite) |
| **Architecture `M2X-LUMEN`** | Neuro-symbolique & boucle latente (`v11+`) | Phase 1 TTC (*Dynamic State-GBNF* + *Dream-Before-Act*), Phase 2 (*Hint-Annealed GRPO* + *PAIRED* + *QAT-RL*), Phase 3 (*Retro-Looped Core R=1..4* + *World-State Slots* + *MTP-4*) — **`215/215` tests PASS** |
| **Benchmarks & Frontier Board** | Évaluation anti-raccourci façon *Artificial Analysis* | `DiamondBench v1` (`120` scénarios, `12` axes, `28` paires jumelles), `LiveDiamond v1` (quêtes live sur monde aléatoire), dashboard HTML autonome |

> **Poids des modèles.** Ce dépôt open-source contient le code, le simulateur, les pipelines d'entraînement, les benchmarks gelés, les rapports agrégés et le Frontier Board interactif. Les poids `.gguf` / `.safetensors` et datasets bruts générés ne sont pas versionnés dans Git.

---

## Architecture

```mermaid
flowchart LR
    W["Monde Minecraft 1.21.11<br/>(Mineflayer / sim Rust)"] --> O["État structuré &lt;world&gt; &lt;obs&gt; &lt;chat&gt;<br/>+ World-State Slots (K=32)"]
    O --> M["Modèle M2X (3B)<br/>+ Retro-Looped Core / MTP-4"]
    O --> G["Dynamic State-GBNF<br/>(0,016 ms · items/entités réels)"]
    G --> M
    M -->|"K = 4..8 plans candidats"| D["Dream-Before-Act<br/>World.clone() Rust (~0,85–3,2 ms)"]
    D -->|"Meilleur plan vérifié"| E["Exécuteur Mineflayer<br/>+ Anti-deadlock &amp; LoopDetector"]
    E --> W
```

---

## Résultats & Frontier Board

Consultez la courbe d'évolution interactive (**IC95, Pareto Score/Taille, Radar 12 axes, Heatmap, taxonomie d'échecs, diff A/B**) sur le **[M2X Frontier Board](https://noan-hbt.github.io/m2x/)** (hébergé via GitHub Pages, `0` dépendance externe).

### Progression `OMEGA v7 → v10` (`bench_omega_v3` `160×3` & `bench_omega_v5` `96×1`, sans GBNF)

| Modèle / Checkpoint | Quant | `v3` (`160×3`) | `DSL` | `F04` | `F13` | `v5` Goal / Strict | `v5` Halluc |
|---|---|---:|---:|---:|---:|---:|---:|
| `sft_v8_base` | `Q8_0` | `32,75 %` | — | `0,0 %` | `14,6 %` | — | — |
| `dpo_v81` | `Q8_0` | `45,30 %` | — | `0,0 %` | `33,3 %` | — | — |
| `rl_w3_r1` (`v9.1` H200) | `Q8_0` | `46,42 %` | — | `0,0 %` | `39,6 %` | `28,12 % / 5,21 %` *(re-éval)* | `50,0 %` |
| `v9.3 traj_soup_A` | `Q8_0` | `47,92 %` | **`100,0 %`** | **`100,0 %`** | — | `28,1 % / 3,1 %` | — |
| `v9.3 supersoup_50_50` | `Q8_0` | `48,40 %` | **`100,0 %`** | `19,4 %` | **`45,8 %`** | `24,0 % / 5,2 %` | `50,0 %` |
| `v10 orpo_v10` *(Stage 2)* | `Q8_0` | `46,42 %` | `99,9 %` | `97,2 %` | `6,2 %` | `24,0 % / 5,2 %` | `53,1 %` |
| **`v10 rlA_r2`** *(vainqueur)* | `Q8_0` | **`49,36 %`** | — | — | — | `25,0 % / 7,29 %` | `53,12 %` |
| `v10 traj_soup_A` | `Q8_0` | `47,22 %` | — | — | — | `19,79 % / 7,29 %` | **`42,71 %`** |
| `v10 rlB_r2` | `Q8_0` | `41,13 %` | — | — | — | **`32,29 % / 10,42 %`** | — |
| `v10 rlB_r3` | `Q8_0` | `40,17 %` | **`100,0 %`** | — | — | `31,25 % / 9,38 %` (`JS = 2`) | — |
| `v10 rlA_r2` *(pre-QAT + imatrix 512)* | `Q6_K` | **`49,31 %`** | `99,9 %` | — | — | `20,8 % / 5,2 %` | `51,0 %` |
| `v10 rlA_r2` *(pre-QAT + imatrix 512)* | `Q4_K_M_sens_Q6K` | `44,18 %` | `99,8 %` | — | — | `21,9 % / 4,2 %` | `44,8 %` |

### `DiamondBench v1` (20 modèles `v7 → v10` + `M2X-LUMEN Phase 1`)

<!-- DIAMOND_V1_RESULTS_START -->
**`20` modèles · `2 400` épisodes · progression `+15,9 pts` depuis `omega_v7-Q8_0` (`2,8 → 18,7`)**

| Rang | Modèle | Quant | Diamond (IC95) | Strict | Goal | World CF | Chat CF | Halluc | DSL | Latence |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **🥇 `LUMEN` (`DynGBNF + DreamBo4`)** | `Q8_0` | **`18,7`** `(12,1–26,6)` | **`21,7 %`** | **`50,8 %`** | **`15,8 %`** | **`22,2 %`** | `43,3 %` | **`96,7 %`** | `10 211 ms` |
| **2** | **`DreamBo4`** | `Q8_0` | `14,8` `(9,6–20,5)` | `16,7 %` | `49,2 %` | `0,0 %` | `11,1 %` | `41,7 %` | `80,8 %` | `10 327 ms` |
| **3** | **`DynamicGBNF`** | `Q8_0` | `11,1` `(6,1–18,0)` | `13,3 %` | `45,0 %` | `5,3 %` | `11,1 %` | `43,3 %` | `88,3 %` | `2 671 ms` |
| **4** | `omega_v10_rlA_r2-Q4_K_M` *(sans GBNF)* | `Q4_K_M` | `6,5` `(2,6–11,8)` | `8,3 %` | `37,5 %` | `5,3 %` | `11,1 %` | **`38,3 %`** | `52,5 %` | `2 594 ms` |
| 5 | `omega_v9_3_supersoup_50_50-Q4_K_M_sens_Q6K` | `Q4_K_M_sens_Q6K` | `5,5` `(1,9–9,9)` | `6,7 %` | **`53,3 %`** | `5,3 %` | `0,0 %` | `45,8 %` | `50,0 %` | `1 796 ms` |
| 6 | `omega_v9_3_traj_soup_A-Q8_0` | `Q8_0` | `5,3` `(2,0–8,8)` | `5,8 %` | `42,5 %` | `0,0 %` | `0,0 %` | `50,8 %` | `55,8 %` | `1 942 ms` |
| 7 | `omega_v10_rlA_r2-Q4_K_M_sens_Q6K` | `Q4_K_M_sens_Q6K` | `4,9` `(1,8–8,6)` | `5,0 %` | `44,2 %` | `0,0 %` | `0,0 %` | `40,8 %` | `40,0 %` | `2 457 ms` |
| 8 | `omega_v10_rlA_r2-Q8_0` | `Q8_0` | `4,6` `(1,5–9,0)` | `5,0 %` | `43,3 %` | `0,0 %` | `0,0 %` | `45,8 %` | `45,0 %` | `2 493 ms` |
| 9 | `Bo1` *(baseline ablation `v10 Q8_0`)* | `Q8_0` | `4,3` `(1,1–8,5)` | `5,0 %` | `40,0 %` | `0,0 %` | `11,1 %` | `51,7 %` | `46,7 %` | `2 298 ms` |
| 10 | `omega_v9_3_supersoup_50_50-Q4_K_M` | `Q4_K_M` | `4,1` `(1,1–7,2)` | `4,2 %` | `47,5 %` | `0,0 %` | `0,0 %` | `57,5 %` | `47,5 %` | `1 846 ms` |
| 11 | `omega_v10_rlA_r2-Q6_K` | `Q6_K` | `3,9` `(0,7–7,9)` | `4,2 %` | `37,5 %` | `0,0 %` | `11,1 %` | `40,8 %` | `45,8 %` | `2 629 ms` |
| 12 | `omega_v9_3_supersoup_50_50-Q6_K` | `Q6_K` | `3,4` `(0,7–6,2)` | `3,3 %` | `50,0 %` | `0,0 %` | `0,0 %` | `61,7 %` | `47,5 %` | `2 175 ms` |
| 13 | `omega_v7-Q8_0` | `Q8_0` | `2,8` `(0,0–6,3)` | `2,5 %` | `43,3 %` | `0,0 %` | `0,0 %` | `68,3 %` | `60,8 %` | `2 008 ms` |
| 14 | `omega_v8-Q8_0` | `Q8_0` | `2,5` `(0,0–5,1)` | `2,5 %` | `44,2 %` | `0,0 %` | `0,0 %` | `64,2 %` | `66,7 %` | `1 912 ms` |
| 15 | `omega_v9_1_rl_w3_r1-Q8_0` | `Q8_0` | `2,3` `(0,0–5,1)` | `2,5 %` | `45,0 %` | `0,0 %` | `0,0 %` | `61,7 %` | `40,0 %` | `1 644 ms` |
| 16 | `omega_v9_3_supersoup_50_50-Q8_0` | `Q8_0` | `1,9` `(0,3–4,6)` | `3,3 %` | `48,3 %` | `0,0 %` | `0,0 %` | `63,3 %` | `54,2 %` | `2 049 ms` |
| 17 | `omega_v9_3_orpo-Q8_0` | `Q8_0` | `0,6` `(0,0–2,4)` | `0,8 %` | `48,3 %` | `0,0 %` | `0,0 %` | `59,2 %` | `38,3 %` | `1 691 ms` |
| 18–20 | `omega_v7_2` / `v8_1` / `v8_2` | `Q8_0` | `0,0` `(0,0–0,0)` | `0,0 %` | `45,8–51,7 %` | `0,0 %` | `0,0 %` | `60,0–65,0 %` | `35,0–63,3 %` | `1 575–1 854 ms` |

#### Ablation appariée `M2X-LUMEN Phase 1` (`omega_v10_rlA_r2-Q8_0`, `0` ré-entraînement, `120` scénarios)

| Mode vs `Bo1` | Victoires / Défaites | `Δ Diamond` (IC95) | `Δ Strict` (IC95) | `Δ Goal` (IC95) | `Δ JS Err` (IC95) | `Δ Latence` |
|---|---:|---:|---:|---:|---:|---:|
| **`DynamicGBNF`** | `11 / 1` | **`+6,8`** `[+2,4, +12,5]` | **`+8,3 pp`** `[+3,4, +13,3]` | `+5,0 pp` | **`-264,0`** `(327 → 63)` | `+373 ms` |
| **`DreamBo4`** | `14 / 0` | **`+10,4`** `[+5,6, +15,8]` | **`+11,7 pp`** `[+6,8, +16,8]` | **`+9,2 pp`** | **`-275,0`** `(327 → 52)` | `+8 029 ms` |
| **🥇 `LUMEN`** | **`21 / 1`** | **`+14,4`** `[+7,9, +21,8]` (**`4,35×`**) | **`+16,7 pp`** `[+9,8, +23,8]` (**`4,34×`**) | **`+10,8 pp`** | **`-315,0`** `(327 → 12, -96,3 %)` | `+7 913 ms` |

> *En gras : intervalles bootstrap cluster 95 % (`2 000` tirages, paires jumelles groupées) excluant `0`. Voir le [M2X Frontier Board interactif](https://noan-hbt.github.io/m2x/) et le rapport complet [`lumen_p1_v10_ablation.md`](results/diamondbench_v1_history/lumen_p1_v10_ablation.md). Note : `DynamicGBNF` a subi `1/120` erreur d'infrastructure comptée comme échec.*
<!-- DIAMOND_V1_RESULTS_END -->

---

## M2X-LUMEN

Conçu pour dépasser les **4 murs empiriques** mesurés sur **M2X `v7 → v10`** (backbone dense `3B`, profondeur fixe `26` couches, hallucinations d'état `43–68 %`, `no_clean_winner = 104/128` en RL dur, écart de quantification `Q8_0 → Q4_K_M` de `-6,41 pp`) :

1. **Phase 1 — Test-Time Compute (`0` ré-entraînement, sans PyTorch)** :
   - `lumen/dynamic_gbnf.py` : compile une grammaire GBNF ancrée dans l'état réel (`0,0158 ms` médiane, `189/189` tours témoins `DiamondBench v1` acceptés).
   - `lumen/dream_before_act.py` : simule `K = 4..8` plans candidats via `World.clone()` Rust (`0,852 ms` pour 5 candidats) avant exécution.
   - `lumen/eval_lumen_ablation.py` : harnais d'ablation appariée `Bo1` vs `DynamicGBNF` vs `DreamBo4` vs `LUMEN`.
2. **Phase 2 — RL & Quantification (`lumen/train_hint_grpo_qat.py`, `lumen/lumen_rollout.py`)** :
   - *Hint-Annealed GRPO* (débloque le gradient sur `L3/L4`) + curriculum antagoniste *PAIRED* + *Token-Level Counterfactual Rust-PRM* + *QAT-RL natif* (`INT4/INT6` STE 100 % GPU PyTorch).
3. **Phase 3 — Architecture (`lumen/lumen_arch.py`)** :
   - *Retro-Looped Core* (`R = 1..4` jusqu'à `68` couches effectives à poids constant `3B`) + *Adaptive Halting Gate* strictement causal + *World-State Slot Cross-Attention* (`K = 32`) + *Differential Attention* + *MTP-4* (speculative decoding).
4. **Phase 4 — Wildcard expérimental** *(feuille de route)* :
   - Exploration d'un backbone **MoE `8B-A2B`** et/ou d'une tête de diffusion masquée discrète sur `<act>`.

---

## Démarrage rapide

### Prérequis
- **Python `3.11+`** (PyTorch requis uniquement pour les Phases 2–3 de `lumen/`)
- **Rust (`cargo` / `maturin`)** pour compiler le simulateur `sim/m2x`
- **Node.js `20+`** pour `dsl/parse.js` et l'exécuteur Mineflayer (`executor/`)
- **`llama-server` (`llama.cpp`)** pour l'inférence GGUF et les benchmarks

### Installation & tests

```powershell
# 1. Dépendances Node (DSL + Mineflayer)
npm install

# 2. Simulateur Rust m2x_sim (bindings Python)
cd sim
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install maturin
.\.venv\Scripts\maturin.exe develop --release
cd ..

# 3. Suites de tests principales
.\sim\.venv\Scripts\python.exe -m unittest discover -s diamondbench_v1 -p "test_*.py" -v
.\sim\.venv\Scripts\python.exe -m unittest discover -s livediamond_v1 -p "test_*.py" -v
.\sim\.venv\Scripts\python.exe -m unittest discover -s frontier_board -p "test_*.py" -v
.\sim\.venv\Scripts\python.exe -m unittest discover -s dsl -p "test_*.py" -v
.\sim\.venv\Scripts\python.exe -m unittest discover -s lumen -p "test_lumen_*.py" -v
```

### Lancer un benchmark & générer le Frontier Board

```powershell
# Évaluer un modèle GGUF sur DiamondBench v1 (sans GBNF)
.\sim\.venv\Scripts\python.exe -B diamondbench_v1\run_diamondbench.py `
  --gguf models\mon_modele.gguf --tag mon_modele --reps 1 --workers 4

# Ablation M2X-LUMEN Phase 1 (Bo1 vs DynamicGBNF vs DreamBo4 vs LUMEN)
.\sim\.venv\Scripts\python.exe -B lumen\eval_lumen_ablation.py `
  --gguf models\mon_modele.gguf --modes bo1,dynamic_gbnf,dream_bo4,lumen --k 4 --temp 0.45

# Régénérer le Frontier Board HTML autonome
.\sim\.venv\Scripts\python.exe -B frontier_board\build_frontier_board.py `
  --diamond-dir results\diamondbench_v1_history `
  --meta results\diamondbench_v1_history\meta_all_20.json `
  --out-html docs\index.html
```

---

## Structure du dépôt

| Dossier | Rôle |
|---|---|
| `lumen/` | Architecture & pipeline **M2X-LUMEN** (Phases 1–3, tests unitaires & E2E, `215/215 PASS`) |
| `omega_v7/` | Pipeline d'entraînement `OMEGA v7 → v10` (piliers `P1..P10`, décontamination, fusion spectrale, pilote cognitif) |
| `dsl/` | DSL v3 (`93` symboles) : spec, parseurs Python/JS, grammaire GBNF, `192` tests golden |
| `sim/` | Simulateur Rust `m2x_sim` (`< 0,5 ms/pas`) + bindings Python `maturin` |
| `executor/` | Pont Mineflayer `1.21.11`, exécuteur live & visualiseur web 3D |
| `diamondbench_v1/` | Benchmark **DiamondBench v1** gelé (`120` scénarios, `12` axes, `28` paires jumelles) |
| `livediamond_v1/` | Benchmark **LiveDiamond v1** gelé (quêtes live sur monde aléatoire, score `0–1000`) |
| `frontier_board/` | Générateur de dashboard HTML autonome (0 CDN, style *Artificial Analysis*) |
| `bench/` · `bench_hard/` · `bench_omega*` | Suites historiques gelées (`v1 → v5`) |
| `sft/` · `datagen/` · `heads/` | Moteurs SFT/DPO/RL, générateurs MC `1.21.11`, têtes auxiliaires |
| `colab/` | Scripts d'orchestration cloud (Colab / GPU cloud) et sync S3 vérifiée |
| `docs/` | Documentation technique, chronique complète, présentation LUMEN & Frontier Board GitHub Pages |
| `results/` | Résumés Markdown et données agrégées du Frontier Board |

---

## Documentation

- **[Chronique complète du projet (`v1 → v10` & post-mortems)](docs/M2X_Chronique_Complete_Projet_2026-12-27.md)**
- **[M2X-LUMEN — Architecture, méthodes de génération & d'entraînement](docs/M2X_LUMEN_Architecture_et_Methodes_2026-12-27.md)**
- **[Présentation M2X-LUMEN (PDF)](docs/M2X_LUMEN_Presentation_2026-12-27.pdf)**
- **[Blueprint de recherche `OMEGA v10`](omega_v7/v10_research_blueprint.md)**
- **[Guide de contribution](CONTRIBUTING.md)**
- *Notes historiques antérieures* : [`M2X_OMEGA_V7_PLAN.md`](M2X_OMEGA_V7_PLAN.md), [`M2X_DESIGN.md`](M2X_DESIGN.md), [`PERSONA.md`](PERSONA.md), [`HANDOFF.md`](HANDOFF.md)

## Licence

Distribué sous licence **[MIT](LICENSE)** — Copyright (c) 2026 Noan Herbeth.
