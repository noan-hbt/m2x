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

## v1 : nouvelles familles de tâches (2026-11-19) — `families.py`
Chaque famille = un tirage procédural (`sample`), un scénario au format du banc (`scenario` : setup, `pre_do`,
ordre, vérification) et un expert scripté en boucle fermée qui lit l'état privilégié du simulateur (`brain`).
Jouées par `gen.py` avec la même boucle que le banc, donc au format exact du flux ; seules les réussites vérifiées
sont gardées.
- **combat** : monstres (zombie, squelette, araignée, creeper ; 1 ou 2) qui interrompent une action de fond la nuit ;
  PV, armes et armure tirés au hasard. L'expert se bat, ou fuit (PV bas, creeper sans bonne arme), mange, puis
  reprend l'action interrompue. Réussite = vivant et plus de monstre à 16 blocs.
- **survival** : faim (manger, prendre à manger dans un coffre avec `<q> find`, chasser puis cuire), soins (manger,
  attendre la régénération), nuit (poser le lit et dormir, fabriquer un lit avec de la laine), remonter à la surface
  depuis une grotte, rentrer à `@home`.
- **storage** : tout ranger, ranger un objet (`filter=`), ranger sauf l'essentiel (`keep=`), prendre N objets dans
  le bon coffre (`<q> find`, et « y en avait que 4 » s'il n'y en a pas assez), fabriquer et poser un coffre puis
  ranger, jeter la junk (`<meta> keep` + `toss_junk`). Sémantique du simulateur : `store` sans filtre garde armes,
  armures, nourriture, torches, outils et l'objet en main ; `toss_junk` ne jette que sa liste `JUNK`.
- **build** : plans procéduraux (cabane `room` avec toit plat/2 pans/4 pans et fenêtres, tour `hollow`+piliers,
  mur, plateforme), essence de bois = celle des arbres proches. L'expert écrit `<meta> blueprint`, demande
  `<q> materials` (toujours si les matériaux manquent), récolte ce qui manque (planches depuis les bûches,
  `chop species=`, `mine stone`), puis `build` ; il relance `build` au même endroit si `built() < 100`.
  Tours limitées à 6 blocs de haut (pas d'échafaudage dans le simulateur : la construction s'arrête vers y+6).
- **social** : donner un objet qu'on a, ou l'obtenir d'abord (expert v0) puis le donner ; rejoindre un joueur ;
  répondre à « t'as combien de X / ça va ta vie / t'es où » avec l'état réel ; retenir un lieu (`<meta> mark`) ;
  aller à un lieu retenu.
- **multi** : deux objectifs dans le même message (« X puis Y »), ou un 2e ordre qui arrive en cours de route
  (`inject`, ex. « ah et aussi 8 bûches ») ; les objets du 1er objectif sont réservés (`Expert(reserve=...)`).
- **get_danger** : les tâches v0 avec monstres et apparition naturelle, de nuit le plus souvent, sous la couche
  réflexe `Guard` (combat/fuite/manger puis retour à l'expert).

`Guard` remplace la tête de réveil : interruptions (`hurt`, monstre < 5 m) actives pendant le travail normal,
coupées pendant la réponse à la menace. Changements hors `datagen/` (aucun effet sur le banc, `--brain ref` toujours
26/26, 8/8, 4/4) : `bench/episode.py` `run_task` accepte `post_setup(world)` et `inject(ep, world)` (utilisés
seulement par le moteur de données).

Garde-fous : graines et pseudos du banc interdits (assert), **ordres identiques à une formulation du banc écartés**
(`BENCH_ORDERS`, comparaison sans accents ni ponctuation ; la v0 pouvait produire « fais des torches » = ordre du
banc → à refiltrer quand on régénère la v0), épisodes où le bot meurt au tour d'après la réussite écartés (`died_after`).

Lancer : `sim/.venv/bin/python datagen/gen.py --family all --n 20000 --start 30000 --jobs 24 --out data/gen/families_v1.jsonl`
(`--family combat,build` pour en choisir ; `get` = v0 par défaut). Test : `sim/.venv/bin/python datagen/test_families.py`
(40 tâches par famille, 0 ligne invalide, seuils de réussite ; ~3 s).

**Mesure (graines 30000-32999, 4 cœurs, 22 s)** : 2 841 / 3 000 réussis (95 %), 0 ligne invalide, 0 mort.
combat 87 %, build 93 % (tours 84 %), multi 96 %, social 98 %, storage 99 %, survival 98 %, get_danger ~92 %.
Diversité sur les réussites : 23 verbes (contre 12 en v0 : en plus `eat fight build store take flee give wait goto
toss_junk equip sleep come_to`), requêtes `materials`/`find`, méta `blueprint`/`mark`/`keep`.
Texte toujours en gabarits : 6 933 `<think>` pour 481 distincts, 1 337 `<say>` pour 241 distincts → professeurs.

Pas encore : discussions libres (sans action ; à faire avec les professeurs), `follow` (le simulateur fait durer
l'action jusqu'à l'échéance), interruption « stop / laisse tomber » d'une action longue (les actions du simulateur
sont atomiques), élevage/ferme (non simulés), nuits longues mêlant toutes les familles.

## v2 (en cours) : nuits autonomes jouées par un directeur — `director.py` (2026-11-19)
But (HANDOFF, étape 1 « autonomie ») : des épisodes longs sans ordre, où le bot choisit ses objectifs.
- `Director` (cerveau) + jobs : `Get` (expert v0), `Collect` (matériaux exacts d'un plan ; reprend d'abord dans les
  coffres avec `take` ; bois récolté en dernier), `Build` (plan procédural de `families.blueprint` posé sur un site
  libre de `Layout`, palette = essence d'arbre la plus présente, pierre s'il n'y a pas d'arbres), `Store` (un coffre
  par catégorie, `store chest=@coffre_X filter=[...]`, le reste dans `@home`), `Chests` (fabrique, `mark` puis
  `place chest at=`), `Sleep`, `Mine` (descente, branch mine, remontée, retour), `Shelter`, `Food`, `Gear`.
- Plan initial : `abri` (built), `salle_coffres` (chests>=N), `pioche_fer`, `armure` (armor>=6), `stock`
  (stored(...)) ; puis expansions : nouveaux projets de construction, plus de coffres, stocks variés.
- Le tout sous `Normalize(Guard(Director))` (grammaire du tour : ≤ 2 `<think>`, ≤ 4 méta/say, 1 act/q ; métas en
  trop reportées au tour suivant).
- Sortie `--out` : une ligne par nuit `{task, metrics, windows: [flux par fenêtre de compaction], turns: [[t,
  progrès, job, progrès dans les 10 min]], labels: [[t, événement, job]]}`.
- Diagnostic utilisé pendant la mise au point : `run_night(task, log=fichier)` puis compter les `<act>` par verbe
  et les paires (action, cause d'échec) les plus fréquentes → révèle les boucles.
- Mesures et reste à faire : voir HANDOFF (section phase 2).
- Session 3 (PC) : protections de la base dans le simulateur/l'exécuteur (tunnels, escaliers, `chop`), essence de bois
  locale, mémoire « introuvable » (`Director.scarce`, `SCARCE_GIVES`, `unglass`). Mesure 48 graines dans HANDOFF.
- Sous Windows : `sim/.venv/Scripts/python` au lieu de `sim/.venv/bin/python`, et `PYTHONIOENCODING=utf-8`.
