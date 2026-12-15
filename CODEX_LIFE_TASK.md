# Mission Codex : enrichir la famille `life` (un module par agent)

Tu travailles sur **M2X**, un agent Minecraft (LLM) qui joue via un DSL d'actions. Les données d'entraînement sont des
épisodes générés dans un simulateur Rust (`sim/`, module Python `m2x`) par des « familles » de scénarios
(`datagen/families.py`). La famille `datagen/life.py` couvre les verbes de vie (agriculture, élevage, villageois,
stations, arc, seau, follow…) mais avec **trop peu de gabarits** (2-4 ordres, 2-3 pensées par sorte) et trop peu de
situations. Objectif : **énormément** plus de gabarits, de données et de situations, sans jamais produire un épisode faux.

Plusieurs agents travaillent **en parallèle dans le même dossier**, chacun sur **un seul module**. Ton module et ton
périmètre sont donnés à la fin de ta consigne.

## 0. À lire d'abord
- `datagen/life.py` en entier : c'est ton modèle (tirage `*_sample`, scénario `*_scenario` avec `setup`/`post_setup`/
  `check`, cerveau `Script` qui écrit les tours `<think>`/`<act>`/`<say>`). Reprends ses sortes de ton périmètre, puis
  enrichis-les.
- `datagen/families.py` (classe `Script`, `NAMES`, `pick`, `ground`, `rand_time`, autres familles pour le style),
  `datagen/gen.py` (comment un épisode est joué/vérifié), `datagen/quality.py` (filtre qualité).
- `dsl/SPEC.md` (DSL, `<res>`, fiche `<obs>`, `<say @nom>`, `<mood>`…), `dsl/catalog.json` (verbes et arguments).
- `sim/README.md` (commandes `setup`), `sim/src/interactions.rs`, `sim/src/actions.rs` (ce que fait vraiment chaque
  verbe dans le sim, ses échecs et causes), `sim/data/mc.json` (recettes, items, mobs).

## 1. Règles (strictes)
- **Tu ne crées/modifies qu'UN fichier : ton module `datagen/life_<x>.py`.** Tu peux écrire librement dans
  `runs/life_<x>/` (sorties de test, rapport). Ne touche à **rien d'autre** (ni `life.py`, ni `families.py`, ni `sim/`,
  ni `dsl/`, ni les modules des autres agents). Si le sim ou le DSL te manque, **note-le** dans ton rapport au lieu de
  le changer.
- Ton module importe ce qu'il veut de `families` / `life` (lecture seule) et exporte
  `FAMILIES = {"life_<x>": (poids, sample, scenario, brain)}` (même forme que `LIFE_FAMILIES`). Il est déjà enregistré
  par `families.py` (`LIFE_GROUPS`) dès que le fichier existe.
- Pas de `git commit`, pas de `git` qui écrit. Pas de réseau. Ne tue aucun processus. Ne recompile pas le sim.
- Graines 900000-999999 et pseudos Lina/Tomy/Sam/Kev réservés au banc : interdits.
- Python : `sim/.venv/Scripts/python` (déjà prêt, ne rien installer). `--jobs 4` maximum (6 agents tournent).

## 2. Ce qu'on attend
1. **Gabarits massifs** pour chaque sorte : au moins **12 ordres** joueur (registres variés : poli, sec, argot, SMS,
   fautes de frappe, sans accents comme le reste du jeu de données, avec quantités/lieux/raisons, ordres indirects
   « on a plus de bouffe », « j'ai besoin de laine pour un lit »), au moins **10 pensées** (`<think>`) concrètes et
   ancrées sur ce que voit la fiche (quantités, niveaux, distance, outil), au moins **6 répliques** de fin (`<say>`)
   naturelles, dans le ton d'un pote qui joue (voir `PERSONA.md`). Un peu d'anglais (~10 %) est bienvenu.
2. **Beaucoup de situations en plus** (vise **au moins 10 nouvelles sortes** dans ton périmètre) : variantes
   autonomes (aucun ordre, M2X agit sur ce qu'il voit et ce dont il a besoin), chaînes de rattrapage (il manque un
   outil/ingrédient → le crafter/récolter d'abord ; pas possible → le dire et proposer autre chose), échecs réels du
   sim (`<res> fail …`) suivis d'une adaptation correcte, ordres refusés à bon escient (dangereux / impossible / tuer
   un animal apprivoisé…), ordres à plusieurs étapes, questions du joueur pendant la tâche, quantités et cibles variées.
   Tout doit être **vrai dans le sim** : n'émets que des actions que le sim exécute vraiment, avec des `expect:`
   cohérents et des coordonnées **absolues** lues dans l'obs (voir `life.py`).
3. **Équilibre** : poids par sorte réfléchis (rien ne domine), 15-25 % autonome, réponse `<say>` finale dans un tour
   à part après `<res>` (un `<act>` termine le tour, tout `<say>` écrit après dans le même tour est perdu — voir
   `LifeBrain.say_end` / `step`).

## 3. Validation (obligatoire avant de finir)
```
rm -f runs/life_<x>/test.jsonl
sim/.venv/Scripts/python datagen/gen.py --family life_<x> --n 800 --start <S> --jobs 4 --out runs/life_<x>/test.jsonl
sim/.venv/Scripts/python datagen/quality.py runs/life_<x>/test.jsonl --out runs/life_<x>/clean
```
(`gen.py` **ajoute** au fichier : d'où le `rm -f`.) Exigé : **≥ 95 % ok, 0 `<res> invalid`**, chaque sorte présente et
≥ 90 % ok, la plupart des lignes gardées par `quality.py`. Lis une vingtaine d'épisodes en entier pour vérifier que
pensées, actions, résultats et répliques sont cohérents. Corrige et relance jusqu'à y arriver.

## 4. Rapport final
Écris `runs/life_<x>/REPORT.md` : liste des sortes (anciennes enrichies + nouvelles) avec poids et taux ok, nombre de
gabarits par sorte, chiffres de `gen.py` et `quality.py`, 3 épisodes exemples, et ce qui manque au sim/DSL pour aller
plus loin. Ton dernier message = résumé court de ce rapport.
