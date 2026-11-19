# Brief pour Gemini — superviser le moteur de données de M2X

Tu prends en charge **le moteur de données (`datagen/`)** de M2X pendant que Claude avance sur le reste
(étiquettes de la tête de réveil, constructeur du jeu de données SFT, intuition). Ce fichier est ton point d'entrée.

## 0. À lire avant de commencer (dans cet ordre)
1. `HANDOFF.md` en entier (état du projet, décisions déjà prises : **ne pas les rediscuter**).
2. `M2X_DESIGN.md` §5 (moteur de données) et §8 (banc), `PERSONA.md` (Maax), `dsl/SPEC.md` (format du flux et DSL).
3. `datagen/README.md` (v0 expert, HER, v1 familles, v2 directeur des nuits), `sim/README.md`.
4. `memory/MEMORY.md` et les souvenirs utiles (notamment `bench-frozen.md`, `feedback-sim-good-enough.md`,
   `user-preferences.md`, `data-focus.md`).

## 1. La mission (décidée par l'utilisateur le 2026-11-19)
Le but de M2X n'est **pas** de jouer des nuits seul : les nuits ne sont qu'un élément. Ce qui compte, et ce que les
données doivent apprendre :
- **Autonomie** : choisir ses objectifs, enchaîner, se remettre d'un échec, ne pas stagner.
- **Proactivité** : prendre l'initiative (proposer, prévenir, aider sans qu'on demande, ranger, sécuriser la base),
  sans être envahissant ni bizarre (voir `PERSONA.md`).
- **Tâches très longues** : des ordres qui prennent des heures de jeu (« construis une vraie maison et remplis la
  salle des coffres », « prépare-nous de quoi aller dans le Nether »), avec projets, jalons, reprise après coupure.
- **Jouer avec les autres** : plusieurs joueurs connectés, ordres qui se croisent ou se contredisent, discussions
  pendant le travail, coopération (construire ensemble, partager, suivre), interruptions, joueurs qui arrivent et
  partent, ton de pote avec tout le monde.
- Tout le reste reste nécessaire (ordres courts, survie, combat, stockage, construction, social), dans un **mélange
  équilibré** : un modèle entraîné surtout sur des nuits autonomes ne saurait rien faire d'autre.

Piste principale : généraliser `datagen/director.py` en **sessions de jeu longues** (jour + nuit, durée variable),
avec des joueurs simulés qui vont et viennent, donnent des ordres (courts ou longs), discutent, aident ou gênent ;
le directeur garde son autonomie entre deux demandes et sait reprendre son projet après. Les nuits seul ne
deviennent qu'un cas particulier (personne en ligne).

Autres chantiers à ta main, par ordre de priorité indicatif (à toi de juger et de proposer) :
1. Sessions longues multi-joueurs (ci-dessus), avec étiquettes de stagnation/récupération comme les nuits.
2. Proactivité : moments où Maax parle ou agit de lui-même (danger pour un joueur, coffre plein, nuit qui tombe,
   joueur qui galère, proposition de projet) — et aussi les moments où il **se tait** (exemples « rien à faire »).
3. Tâches très longues données par un joueur (projets d'heures), avec compte rendu, questions de clarification
   quand l'ordre est flou, refus poli quand c'est impossible.
4. Finir le directeur des nuits : morts (méd. 8/nuit), stagnation (~47 %), budget de 2 500 décisions épuisé
   sur 6/48 nuits (mesure de départ dans `HANDOFF.md`, « Session 3 »).
5. Diversité : verbes peu couverts, biomes, kits, situations rares ; toujours vérifié par le simulateur.

## 2. Règles (non négociables)
- **Données vérifiées par le simulateur** : jamais d'épisode inventé par un LLM. Les épisodes sont joués dans
  `sim/` par des experts scriptés, au **format exact du flux** (boucle `bench/episode.py`, comme `gen.py`,
  `families.py`, `director.py`). Un LLM ne sert qu'au langage (ordres, pensées, répliques), via `teacher/`.
- **Pas de professeurs ni de gros lots sans demander à l'utilisateur** (quotas). Pas de clés dans le dépôt.
- **Banc figé** : graines 900000-999999 et pseudos Lina/Tomy/Sam/Kev interdits dans les données (asserts existants).
  Ne pas modifier `bench/` (sauf crochets « données seulement » comme `post_setup`/`inject`, sans changer les scores).
- **Pas de règles codées en dur dans le modèle** ; le savoir-faire doit être appris (pas d'`achieve` dans le DSL).
- **Simulateur et exécuteur** (`sim/`, `executor/`) : communs avec Claude. Le simulateur est jugé « assez bon »
  (`memory/feedback-sim-good-enough.md`) : n'y toucher que pour un vrai blocage des données. Toute règle changée
  dans `sim/src/*.rs` est **portée à l'identique** dans `executor/executor.js` et signalée dans ton journal.
  Si tu dois ajouter des joueurs simulés qui bougent/agissent, propose d'abord le changement (journal) avant de
  l'implémenter.
- **Format de sortie** (lu par Claude pour la tête de réveil et le jeu SFT) : une ligne JSON par épisode avec au
  moins `family`, `task`, `ok`, et soit `stream` (épisode court, comme `gen.py`) soit `windows` + `turns` +
  `labels` (épisode long, comme `director.py`). Tu peux **ajouter** des champs ; pour en changer ou en retirer,
  écris-le dans ton journal et préviens l'utilisateur.
- Langue : français pour les docs et le journal ; code et messages de commit en anglais.

## 3. Organisation
- Travaille sur la branche **`gemini/datagen`** (jamais directement sur `main`) ; commits petits et clairs, poussés
  souvent. L'utilisateur fusionne après relecture par Claude.
- Fichiers à toi : `datagen/**` (y compris `director.py`, `families.py`, nouveaux générateurs), `data/` (non versionné).
- Journal : **`datagen/GEMINI_LOG.md`** (pas `HANDOFF.md`, que Claude tient à jour à la fusion) — à chaque étape :
  ce que tu as fait, commandes exactes, mesures avant/après, problèmes ouverts, questions pour l'utilisateur.
- Avant chaque commit, vérifier (doit rester vert / identique) :
  - `cd sim && .venv/Scripts/python test_sim.py` → `all passed`
  - `sim/.venv/Scripts/python datagen/test_families.py` → `OK`
  - `sim/.venv/Scripts/python -u bench/run.py --brain ref --suites tasks,reflex,pro --tag ref_check`
    → tasks 26/26, reflex 8/8, pro 4/5 (`pro_mine_rush` est une mesure, « -- » normal) ; supprimer ensuite
    `results/bench_ref_check*`.
  - sur ce que tu as modifié : 0 ligne invalide, 0 nuit/session « cassée ».

## 4. Commandes (PC Windows de l'utilisateur, Git Bash)
- Préfixer par `PYTHONIOENCODING=utf-8` ; Python du projet : `sim/.venv/Scripts/python`.
- Rust : `export PATH="$HOME/.cargo/bin:$PATH"` puis `cd sim && .venv/Scripts/maturin develop --release` après
  toute modification de `sim/src/`.
- Mesure des nuits (référence) : `sim/.venv/Scripts/python -u datagen/director.py --n 48 --start 40000 --hours 8 --bench-like --jobs 24`
  (~80 s ; 32 threads disponibles).
- Familles courtes : `sim/.venv/Scripts/python datagen/gen.py --family all --n 3000 --start 30000 --jobs 24 --out data/gen/x.jsonl`.
- Diagnostic d'un épisode : `run_night(task, log=fichier)` puis compter les `<act>` par verbe et les paires
  (action, cause d'échec) ; pour trouver le tour où un compteur chute, envelopper `NightEpisode.turn` et
  comparer `w.state()` avant/après (méthode utilisée pour les coffres vidés, voir `HANDOFF.md`).

## 5. Ce que l'utilisateur attend de toi
Avancer seul et longtemps, mesurer avant/après, ne pas casser le banc, documenter dans le journal, et poser les
questions de fond à l'utilisateur (il ne peut pas taper de commandes lui-même : propose, il valide).
