# Contribuer à M2X

Merci de votre intérêt pour **M2X** ! Ce dépôt rassemble **M2X**, le modèle `3B` maison entraîné pour jouer à Minecraft `1.21.11` en temps réel, son simulateur Rust déterministe (`sim/`), l'architecture `M2X-LUMEN` (`lumen/`) et une suite complète de benchmarks anti-overfit.

## Règle d'or : intégrité des benchmarks gelés

Les dossiers suivants sont **gelés** pour garantir des comparaisons reproductibles et sans contamination entre générations de modèles :

- `bench/`
- `bench_hard/`
- `bench_omega/`
- `bench_omega_v3/`
- `bench_omega_v4/`
- `bench_omega_v5/`
- `diamondbench_v1/`
- `livediamond_v1/`

Toute nouvelle tâche d'évaluation ou correction de harness doit être ajoutée dans une nouvelle suite versionnée plutôt qu'en modifiant les scénarios, graines (`seeds`) ou pseudos réservés existants.

## Environnement & suites de tests

Avant d'ouvrir une *pull request*, vérifiez que les suites pertinentes passent :

```powershell
# 1. Tests M2X-LUMEN (architecture, Dynamic GBNF, Dream-Before-Act, RL, QAT, E2E)
python -m unittest discover -s lumen -p "test_lumen_*.py" -v

# 2. Tests DiamondBench v1 (scénarios, témoins 120/120, anti-raccourci)
python -m unittest discover -s diamondbench_v1 -p "test_*.py" -v

# 3. Tests LiveDiamond v1 (scoring, paliers, pont Mineflayer)
python -m unittest discover -s livediamond_v1 -p "test_*.py" -v

# 4. Tests Frontier Board (dashboard autonome)
python -m unittest discover -s frontier_board -p "test_*.py" -v

# 5. Tests DSL v3 (parseurs Python/JS et exemples golden)
python -m unittest discover -s dsl -p "test_*.py" -v
```

*(Les tests PyTorch complets de `lumen/` nécessitent `torch` installé ; les modules d'inférence Phase 1 `DynamicGBNF`, `DreamBeforeAct` et `eval_lumen_ablation.py` fonctionnent sans PyTorch.)*

## Sécurité & hygiène du dépôt

- Ne commitez **aucun** secret, token, identifiant cloud, adresse IP de VM ou chemin machine personnel.
- Ne commitez **aucun** poids de modèle (`*.gguf`, `*.safetensors`), archive volumineuse ou dataset généré (`data/omega_v*/`, `runs/`).
- Gardez les messages de commit concis et explicites (convention `feat(...)`, `fix(...)`, `docs(...)`).

## Licence

En soumettant une contribution, vous acceptez qu'elle soit distribuée sous la licence [MIT](LICENSE) du dépôt.
