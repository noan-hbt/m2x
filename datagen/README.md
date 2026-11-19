# Moteur de données (phase 2) — `datagen/`

## v0 : expert planificateur, tâches « obtenir N objets » (2026-11-18)
- `expert.py` : planificateur exact (arbre des recettes de `sim/data/mc.json`, essences de bois et variantes de
  pierre regroupées) + `Expert`, un cerveau en boucle fermée qui lit l'état du simulateur (privilège de l'expert),
  replanifie à chaque tour et écrit `<think>` + `<act>` (récolte, ou `seq[...]` de crafts/poses/cuissons).
  Après un échec, il descend une échelle de solutions de repli (explorer, remonter à l'air libre, descendre,
  tunnels, branch mine, creuser de la place pour poser un four) : ça donne aussi des exemples de récupération.
- `gen.py` : tâches procédurales (19 objets pondérés, quantités, kits de départ, 30 pseudos, ordres en français
  familier), jouées avec la boucle du banc (`bench/episode.py`), donc **au format exact du flux**. Ne garde que les
  réussites vérifiées (`--keep-fail` pour tout garder). Graines 900000-999999 et pseudos du banc interdits (assert).
- Lancer : `sim/.venv/bin/python datagen/gen.py --n 20000 --start 0 --jobs 24 --out data/gen/expert_v0.jsonl`
  (≈ 2 min sur 24 cœurs, déterministe ; `data/gen/` n'est pas versionné).

Résultat v0 (graines 0-19999) : **18 441 / 20 000 épisodes réussis**, 79 954 lignes écrites par l'expert, 0 illisible,
0 `invalid`, 0 mort, médiane 3 tours / 34 s de jeu. Réussite par objet ≥ 93 % sauf `glass` 75 % (sable introuvable)
et **`diamond` 36 %** (l'expert creuse au hasard à y=-54 ; grottes, lave, « no floor ahead »).

Limites connues (prochaines étapes) :
- `<think>`, ordres et `<say>` viennent de gabarits : à varier avec les professeurs (Luna) — **demander à
  l'utilisateur avant les gros lots** (quota ChatGPT).
- Pas encore : ré-étiquetage a posteriori (HER) des échecs, tâches de survie/combat/construction/stockage,
  mélange de plusieurs ordres, dangers (monstres activés), nuits longues.
- Diamants : stratégie de minage à améliorer (ou HER sur les épisodes ratés, qui ramassent quand même du minerai).

## HER : ré-étiquetage a posteriori des échecs (2026-11-19) — `her.py`
- Pour chaque tâche (même tirage que `gen.py`, mêmes graines), l'expert joue l'ordre d'origine. S'il échoue, on
  regarde ce qu'il a vraiment obtenu en route (inventaire après chaque tour) et on choisit un objectif atteint
  « obtenir N' de X » (objets de `GOALS` + matières premières : bûches, fer/cuivre/or brut, sable, redstone, lapis),
  de préférence le plus tardif. On réécrit l'ordre et le nom de l'objectif dans les `<think>`, puis on **rejoue**
  les tours de l'expert dans un monde neuf (même graine) jusqu'à X ≥ N' : le flux gardé est celui du rejeu, donc
  vérifié par le simulateur, avec un `<say>` final. Refusé si le préfixe trahit l'ancien but (« diams », « en bas »…).
- Lancer : `sim/.venv/bin/python datagen/her.py --n 20000 --start 0 --jobs 24 --out data/gen/her_v0.jsonl`
  (champ `her: true`, `task.her_from` = but d'origine). Ne garde que les épisodes ré-étiquetés (les réussites
  d'origine sont déjà dans `expert_v0.jsonl`).
- Test (300 tâches difficiles) : 79 échecs → 56 ré-étiquetés, 0 rejeu divergent (le simulateur est déterministe).
- **Run v0 (graines 0-19999)** : 18 441 réussites d'origine (identique à `gen.py`), **1 325 / 1 559 échecs
  ré-étiquetés**, 234 sans objectif utilisable, 0 divergence ; 276 s sur 4 cœurs. Répartition déséquilibrée :
  `diamond → iron_pickaxe` 699, `→ stick` ~160 (peu utile), `chest → oak_log` 68, `→ raw_iron`/`sand`/`cobblestone`…
  À plafonner par paire (but d'origine → nouveau but) lors du mélange final.

## Diversité des données v0 (mesurée le 2026-11-19 sur 1 878 épisodes)
Insuffisante pour entraîner M2X tel quel :
- 1 seule famille de tâches (obtenir N objets), 1 seul ordre par épisode, en plein jour, paisible, sans monstres.
- 12 verbes sur 43 utilisés (`craft`, `seq`, `mine`, `place`, `chop`, `smelt`, `strip_mine`, `descend`,
  `branch_mine`, `explore`, `wander`, `ascend`) ; aucun combat, coffre, construction, `<q>`/`<meta>`, sommeil, nourriture.
- Texte gabarit : 8 324 `<think>` mais ~200 distincts (3 formules = 30 %) ; 1 957 `<say>` pour 89 distincts
  (« tiens cest fait » / « ok cest fait » = 40 %) ; 520 ordres distincts ; aucune vraie conversation.
- Suite : professeurs (Luna) pour pensées/ordres/répliques, nouvelles familles (survie, combat, stockage,
  construction, plusieurs ordres, interruptions de joueurs, discussions), dangers activés, nuits longues.
