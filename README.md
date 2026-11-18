# M2X

Modèle maison qui joue à Minecraft Java 1.21.11 en temps réel (pseudo en jeu : Maax).
Point d'entrée : **`HANDOFF.md`** (état, décisions, commandes), puis `M2X_DESIGN.md`, `memory/`.

| Dossier | Contenu |
|---|---|
| `dsl/` | DSL v3 : spec, analyseurs Python/JS, formatage, grammaire GBNF, tests |
| `sim/` | Simulateur Rust + module Python |
| `agent.js`, `llm_bench.py`, `bench_cases.py` | Référence K2 (bot mineflayer, banc LLM) |
| `data/persona/` | Corpus de ton |
| `results/` | Résultats des bancs |
| `memory/` | Mémoire du projet (versionnée) |
| `setup_vast.sh` | Installation sur une machine Linux louée |
