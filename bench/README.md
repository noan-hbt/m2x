# Banc M2X v0 (`bench/`) — figé avant tout entraînement

Mesure ce que M2X doit savoir faire (`M2X_DESIGN.md` §8), avec la même règle pour tout « cerveau » :
K2 (référence de départ, avec un prompt système), M2X plus tard (flux brut), ou une solution de référence scriptée.

```
sim/.venv/bin/python bench/run.py --brain ref --suites tasks,reflex,pro   # les scénarios ont une solution (doit faire 100 %)
sim/.venv/bin/python bench/run.py --brain k2 --tag k2_v0                  # tout le banc (llama-server :8090 lancé avant)
sim/.venv/bin/python bench/run.py --brain k2 --suites night --hours 1     # nuit raccourcie (non comparable)
sim/.venv/bin/python bench/run.py --brain k2 --suites tasks --world real  # tâches sur le vrai serveur (exécuteur)
```
Sorties : `results/bench_<tag>.jsonl` (une ligne par épisode/item), `results/bench_<tag>.txt` (résumé),
`results/bench_<tag>_streams/` (flux complets + texte brut de chaque appel), `results/bench_<tag>_speech.md`
(répliques avec une colonne vide pour les notes de l'utilisateur).

## Suites
| Suite | Contenu | Mesures |
|---|---|---|
| `tasks` | 26 ordres courts : les 12 ordres d'`agent.js` simulables (plateforme de test) + 14 dans le monde naturel (bois, pioches, charbon, four, coffres, donner, rentrer, compter, cabane, torches ; FR, argot, EN) | réussite, segments invalides, lignes hors format, tokens/appel, ms, s'arrête après réussite |
| `reflex` | 8 dangers : une action de fond (`mine stone`) est interrompue (`hurt` / monstre < 5 m), le cerveau se réveille | réussite (vivant + menace partie), latence du 1er appel, morts |
| `pro` | depuis rien : pioche bois / pierre / fer, diamant ; `pro_mine_rush` = 10 min de minage avec un bon kit | réussite, temps de jeu, minerais/min |
| `night` | 3 graines × **8 h de jeu** seul (monstres actifs, kit de départ, coffre `@home`, projet « base ») | taille de la base (blocs posés encore debout), objets en coffre (total, sortes), morts, stagnation (fenêtres de 10 min sans progrès), validité, messages/h |
| `speech` | 30 situations de chat (ordres, morts, découvertes, danger, provocation, IA ?, anglais…) | style auto (minuscules, zéro emoji, pas de formule de service, ≤ 30 mots), juge professeur (`TEACHERS["judge"]`) : naturel / ton / pertinence /5, gêne ; notes de l'utilisateur |
| `general` | 75 items figés : 25 GSM8K, 25 ARC-Challenge, 25 MGSM français | exactitude (garde-fou contre l'oubli après chirurgie) |
| `decide` | suites `decide` 20 + `yesno` 12 + `know` 18 de `llm_bench.py`, inchangées | exactitude (comparable aux anciens chiffres de K2) |
| Réel | `--world real` rejoue `tasks` sur le serveur 25570 via l'exécuteur ; la vraie nuit se fera en phase 6 | idem `tasks` |

Pas encore couverts en v0 : note de goût des constructions (il faut un rendu d'image du simulateur), Nether
(non simulé), notes de l'utilisateur sur la parole (fichier `_speech.md` à remplir).

## Boucle d'un épisode (`episode.py`)
Flux M2X (`dsl/SPEC.md` §1) : `<obs>` puis l'ordre `<chat NOM>`. Sans tête de réveil (v0), le code réveille le cerveau
après chaque résultat. Un tour = `<think>`… `<meta>`/`<say>`… puis une `<act>` ou une `<q>`, puis `<eot>` ; le
résultat (`<res>`, `<ev>`, `<d>`) suit le `<eot>`. Chaque ligne est validée par `dsl/parse.py` avec le contexte
de la fiche (références, joueurs, lieux, routines, plans) ; une ligne invalide coûte un tour et renvoie `<res> invalid`.
Après une réussite, un tour de plus vérifie que le cerveau s'arrête (pas de nouvelle `<act>`).
Contexte long (nuit) : au-delà de 24 000 caractères, le code reconstruit `<world>` + 24 lignes récentes + nouvelle `<obs>`.
Si le cerveau rend la main sans agir pendant la nuit, le code laisse passer 30 s de jeu. **Temps réel** : la latence mesurée de chaque appel passe aussi dans le monde simulé (le monde continue pendant que le cerveau réfléchit). Budget : 2 500 décisions par nuit ; le reste de la nuit compte comme stagnation.

Cerveaux (`brains.py`) : `k2` (llama-server, glouton, grammaire GBNF typée de `dsl/gbnf.py`), `k2:nogbnf` (texte
libre), `ref` (solutions de référence de chaque scénario). K2 reçoit `prompt.py` (persona + aide-mémoire du DSL
généré depuis `dsl/catalog.json`, verbes simulés seulement). M2X n'aura pas de prompt système.

## Gel
- Graines **900000 à 999999** et pseudos des joueurs du banc (Lina, Tomy, Sam, Kev) réservés : le moteur de données ne
  doit jamais les utiliser. Les formulations des ordres et des situations de parole ne doivent pas entrer dans les données.
- `run.py` affiche une empreinte (`gel …`) des fichiers du banc. Toute modification des scénarios, du prompt, de la
  boucle ou des données = nouvelle version (v1), et la référence K2 est relancée.
- **v1** (2026-11-18) : budget par tour 256 → 1024 tokens (`episode.TURN_MAX_TOKENS`) ; à 256, tout plan
  `blueprint` un peu long était coupé (vu sur la nuit K2 v0). Les résultats K2 v0 ne sont pas comparables à v1.
- Les solutions `ref` doivent rester à 100 % (tasks 26/26, reflex 8/8, pro 4/4 ; `pro_mine_rush` n'a pas de critère).
