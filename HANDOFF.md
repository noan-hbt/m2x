# Handoff — M2X (mis à jour 2026-11-18, soir)

> Source de vérité du projet avec `memory/`. À lire en entier avant de travailler, et **à tenir à jour dans le dépôt**
> (pas ailleurs) à chaque étape terminée. Dépôt GitHub privé `noan-hbt/m2x` ; sur le PC : `Desktop/realtimeai/m2x/`.

## Objectif
**M2X** : notre propre modèle qui joue à Minecraft Java 1.21.11 en temps réel et en autonomie (une nuit entière :
grosse base, salle des coffres remplie), parle français naturel et familier (pseudo **Maax**), a de la personnalité
et du goût sans être bizarre, niveau pro. Base : `IFM/K2-Horizon-3.7B` ré-entraînée (chirurgie vocabulaire/couches,
fenêtres glissantes, têtes réveil/imagination/critique/goût/mémoire/pointeur/MTP/humeur), DSL++ maison, simulateur
Rust, données vérifiées par le simulateur, professeurs LLM, RL long terme. Tailles multiples plus tard (Large → minis distillés).

À lire ensuite : `M2X_DESIGN.md` (conception complète validée), `PERSONA.md` (validé), `dsl/SPEC.md`, `sim/README.md`, `memory/`.

## Décisions déjà prises (ne pas rediscuter)
- Kev-0.8B est **abandonné** (archivé hors dépôt dans `Desktop/archive_preM2X/`). Référence de départ = K2-Horizon-4B GGUF via llama-server.
- Pas de déclencheurs écrits par le modèle : tête de réveil + mode réflexe. Le code ne garde que la sécurité vitale.
- Le savoir-faire doit être appris : pas de planificateur exact ni de `achieve` dans le DSL (le planificateur sert seulement à produire des données).
- Ne pas reprendre le fonctionnement de `Desktop/Dev/localai` (MineGPT) : on emprunte seulement ses fichiers de modèles.
- Budget Colab : 200 unités/mois (H100 ≈ 10 u/h). Tout prototyper en local / sur la machine louée avant.
- Professeurs : ChatGPT (jeton d'abonnement) + OpenRouter, clés en variables d'environnement, **jamais dans le dépôt**.

## État — phase 1 (fondations)
| # | Étape | État |
|---|---|---|
| 0 | `PERSONA.md` | FAIT (Maax, pote avec tout le monde, émotions ; corpus `data/persona/chat_corpus_fr.txt` = exemples seulement) |
| 1 | `dsl/` | FAIT : `SPEC.md` v3, `parse.py`/`parse.js` (parité), `fmt.py`, `gbnf.py` (grammaire typée), tests |
| 2 | `sim/` | FAIT v0 : Rust + PyO3, voir plus bas |
| 3 | Exécuteur mineflayer, même interface DSL | **À FAIRE — REPRENDRE ICI** |
| 4 | `teacher/` (client async, cache disque, ChatGPT + OpenRouter) | à faire ; demander à l'utilisateur comment fournir les clés |
| 5 | Banc M2X v0 (`M2X_DESIGN.md` §8) | à faire |

### Étape 3 — ce qu'il faut faire
- `executor/` (Node, mineflayer) qui reçoit les mêmes segments que `sim/` (AST de `dsl/parse.js`), exécute sur le
  serveur 25570 et renvoie le même `Outcome` (`status dur cause items hp events failed_expect res`) + `<obs>`/`<d>`.
- Reprendre ce qui marche dans `agent.js` : `goTo` limité à 8 s, pas d'échafaudage, cassage du bloc le plus proche
  des pieds, `findBlocks` rayon 10, ramassage.
- Scénarios en miroir sim ↔ serveur pour calibrer les approximations listées dans `sim/README.md` (durées de
  cassage/marche, objets lâchés, mobs en ligne droite, pas de physique sable/gravier/liquides, `front` = nord).

### `dsl/` (étape 1)
Tests : `python golden/make_golden.py` (192 cas), `python test_golden.py`, `node test_golden.js`,
`python fuzz_parity.py 20000` (0 écart JS/Python), `python test_gbnf.py` (139/139). `try_llama.py` : grammaire
chargée dans llama-server avec K2, surcoût ≈ +1 ms/token.

### `sim/` (étape 2) — détails dans `sim/README.md`
- Crate Rust `m2x_sim` + module Python (maturin) + `sim/m2x.py` (texte DSL → `parse.py` → Rust → lignes `<res>/<ev>/<d>`).
- Monde en colonnes paresseuses, sections palettisées copie-sur-écriture (`clone()` ≈ gratuit pour le rejeu par action) ;
  7 biomes, arbres, minerais, grottes ; A* qui creuse ; faim/PV/chute/lave/noyade ; zombie, squelette, araignée,
  creeper, animaux ; mort/réapparition ; coffres, fours, lit ; `blueprint` → `build`/`built()`.
- 43 verbes simulés ; non simulés (`invalid`) : ferme, élevage, enchantement, alchimie, échanges, `use`, arc, bouclier.
- `cd sim && .venv/bin/python test_sim.py` → 27/27. Débit ~600 actions/s (1 monde), ~2 600/s (`VecSim` ×64) :
  **loin des 100k/s visés** (génération de colonnes 0,74 ms, A* qui échouent). Pistes dans le README.

## Référence de départ (à battre par M2X)
- `llm_bench.py` (suites `decide` 20 cas + `yesno` 12, cas dans `bench_cases.py`) ; résultats `results/llm_bench_*.jsonl`.
  K2-Horizon-4B Q4 : 27/32, ~540 ms (raisonnement coupé) ; meilleur des petits modèles testés (Spark-X2.6 25, ≤2B éliminés).
  Raisonnement raccourci par consigne/GBNF = précision qui chute (16/20 → 8-11/20) : à régler par l'entraînement.
- `agent.js --brain k2` : 17/17 ordres en jeu, DONE 17/17, médiane ~930 ms (résultat `results/agent_k2_one.json`).
- Biais d'ordre des options fort même à 4B → mélanger à l'entraînement ; listes longues = baisse → filtrage côté code.

## Lancer (Linux / machine louée : voir `setup_vast.sh`)
- Serveur Minecraft vanilla 1.21.11, port **25570**, hors ligne : `cd server && java -Xmx2G -jar server.jar nogui`.
  Le bot s'appelle `KevBot` (nom historique, op) ; le joueur de l'utilisateur **ZeiK_0** est op.
- llama-server K2 (port 8090) :
  `llama-server -m K2-Horizon-4B-Q4_K_M.gguf --host 127.0.0.1 --port 8090 -ngl 99 -fa on -c 8192 -np 1 --jinja --reasoning-format deepseek --reasoning off`
- Bot : `node agent.js --free --tpto ZeiK_0` ; chat `!do <ordre>`, `!tp`.
- Bench : `python llm_bench.py --models k2_4b [--suites extra] --tag X` (stdlib seulement ; chemins des modèles en tête du fichier, à adapter).
- Sous Windows (PC de l'utilisateur) : Java 21 du launcher Microsoft Store, `llama-server.exe` et GGUF dans
  `C:\Users\noanh\Desktop\Dev\localai` ; ports 25600/25700 = instances MineSim de localai, ne pas y toucher.

## Phases suivantes (rappel, `M2X_DESIGN.md` §9)
2. Moteur de données (connaissances, scénarios procéduraux vérifiés, planificateur exact pour les données, HER, professeurs, auto-amélioration, nuits simulées).
3. Chirurgie (analyse locale puis H100). 4. SFT multi-tâche. 5. RL + DPO. 6. Mini de brouillon + serveur, vraie nuit.

## Pistes notées
- Accélérer K2 en attendant M2X : QLoRA réponses courtes, réflexes en code + appel sur événement, `--cache-reuse`, décodage spéculatif.
- MC-LLM (TargetedEntropy) : idées seulement — scénarios par niveau de danger, sortie structurée, fréquence de décision adaptative, garde-fou destructif.
