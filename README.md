<img src="docs/assets/banner.jpg" alt="M2X. Modèle 3B maison qui joue à Minecraft 1.21.11 en temps réel, couplé à un simulateur Rust < 0,5 ms et à l'architecture M2X-LUMEN." width="100%">

<p align="center">
  <a href="#architecture">[architecture]</a>&nbsp;&nbsp;
  <a href="#résultats--frontier-board">[benchmarks]</a>&nbsp;&nbsp;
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

### `DiamondBench v1` (12 modèles historiques `v7 → v9.3`)

<!-- DIAMOND_V1_RESULTS_START -->
| Modèle | Diamond | Strict | Goal | Halluc | World Twins | Chat Twins | JS Err |
|---|---:|---:|---:|---:|---:|---:|---:|
| `omega_v9_3_supersoup_50_50-Q4_K_M_sens_Q6K` | **5,5** | **6,7 %** | **53,3 %** | **45,8 %** | **5,3 %** | 0,0 % | 213 |
| `omega_v9_3_traj_soup_A-Q8_0` | 5,3 | 5,8 % | 42,5 % | 50,8 % | 0,0 % | 0,0 % | 234 |
| `omega_v9_3_supersoup_50_50-Q4_K_M` | 4,1 | 4,2 % | 47,5 % | 57,5 % | 0,0 % | 0,0 % | 226 |
| `omega_v9_3_supersoup_50_50-Q6_K` | 3,4 | 3,3 % | 50,0 % | 61,7 % | 0,0 % | 0,0 % | 245 |
| `omega_v7-Q8_0` | 2,8 | 2,5 % | 43,3 % | 68,3 % | 0,0 % | 0,0 % | 161 |
| `omega_v8-Q8_0` | 2,5 | 2,5 % | 44,2 % | 64,2 % | 0,0 % | 0,0 % | **159** |
| `omega_v9_1_rl_w3_r1-Q8_0` | 2,3 | 2,5 % | 45,0 % | 61,7 % | 0,0 % | 0,0 % | 270 |
| `omega_v9_3_supersoup_50_50-Q8_0` | 1,9 | 3,3 % | 48,3 % | 63,3 % | 0,0 % | 0,0 % | 192 |
| `omega_v9_3_orpo-Q8_0` | 0,6 | 0,8 % | 48,3 % | 59,2 % | 0,0 % | 0,0 % | 258 |
| `omega_v8_1-Q8_0` | 0,0 | 0,0 % | 51,7 % | 60,0 % | 0,0 % | 0,0 % | 313 |
| `omega_v8_2-Q8_0` | 0,0 | 0,0 % | 47,5 % | 63,3 % | 0,0 % | 0,0 % | 307 |
| `omega_v7_2-Q8_0` | 0,0 | 0,0 % | 45,8 % | 65,0 % | 0,0 % | 0,0 % | 168 |

> *Les 4 quants `OMEGA v10` (`rlA_r2`) et l'ablation appariée `M2X-LUMEN Phase 1` (`Bo1` vs `DynamicGBNF` vs `DreamBo4` vs `LUMEN`) seront ajoutés ici et dans le [Frontier Board](https://noan-hbt.github.io/m2x/) dès la fin de l'évaluation Colab en cours.*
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
