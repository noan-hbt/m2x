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
