# M2X (`Maax`)

Modèle maison qui joue à Minecraft Java 1.21.11 en temps réel (pseudo en jeu : **Maax**).
Point d'entrée principal : **[`M2X_OMEGA_V7_PLAN.md`](M2X_OMEGA_V7_PLAN.md)** (architecture cognitive, données spectre complet, sérialisation, entraînement adaptatif H0–H168 et benchmark Sim+Live OMEGA v2), complété par [`M2X_DESIGN.md`](M2X_DESIGN.md) et [`PERSONA.md`](PERSONA.md).

| Dossier | Contenu |
|---|---|
| `omega_v7/` | Architecture cognitive OMEGA v7, pilote live reconstruit, collecte, curation, sérialisation et entraînement |
| `bench_omega/` | M2X OMEGA BENCH v2 (144 scénarios Sim + 48 scénarios Live Minecraft 1.21.11) |
| `bench_hard/` | M2X Hard Bench v1 (80 scénarios multi-tours sans fuite) |
| `bench/` | Benchmark historique gelé (**intouchable**) + pilote live |
| `dsl/` | DSL v3 : spec, analyseurs Python/JS, formatage, grammaire GBNF, 192 tests golden |
| `sim/` | Simulateur Rust `m2x_sim` ultra-rapide + bindings Python |
| `executor/` | Exécuteur réel Mineflayer 1.21.11 + bridge client Python |
| `sft/` | Moteurs SFT & RL autonome (DDP, Dr.GRPO, DPO, fusion LoRA) |
| `colab/` | Scripts cloud OVH / Colab et synchronisation S3 vérifiée |
| `datagen/` | Connaissances MC 1.21.11, générateurs et contrôles qualité |
| `data/persona/` | Corpus de ton naturel FR de Maax |
