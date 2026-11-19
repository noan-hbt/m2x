# Journal Moteur de Données (`datagen/`) — Gemini

Branche de travail : `gemini/datagen` (depuis `main` @ `89214b9`).
Objectif : superviser et faire évoluer `datagen/` vers des données équilibrées couvrant **autonomie, proactivité, tâches très longues et jeu multi-joueurs** (sessions jour + nuit), tout en assainissant `director.py`.

---

## 2026-11-19 — Session 1 : assainissement de `director.py` + créations des sessions longues multi-joueurs (`sessions.py`)

### 1. Diagnostic et correctifs sur `director.py`, `expert.py`, `families.py`
Avant de généraliser `director.py`, mesure de référence locale et diagnostic sur les graines problématiques (`40001`, `40009`, `40011`, `40039`) :
- **Boucle d'interruptions nocturnes (`director.py`)** : quand il faisait nuit et que le bot n'avait plus de pioche (ex. après une mort), `Director.choose()` tombait sur un job de jour (`night=False` : `Get`, `Food`…), que `Director.turn()` interrompait aussitôt 3× dans la boucle `for _ in range(4)` avant d'émettre `wait 30s` (`interrupt: 72..124` par nuit).
  - *Corrigé* : de nuit, `choose()` retourne toujours un job `night=True` (`Sleep`, `Store` près de la base, `Mine(..., until_day=True)` si pioche + bouffe, sinon `Shelter`). `Build` n'est plus poursuivi en surface de nuit.
- **Boucle `ascend` sans pioche sous terre (`expert.py`, `director.py`)** : sur `40039`, 1 373 `ascend` échoués avec `stone needs wooden_pickaxe` (`stuck: 506`, budget 2 500 tours épuisé).
  - *Corrigé* : si `ascend` échoue en `tool_too_weak`, repli vers `goto @home` (remonte l'escalier sans creuser la pierre) dans `Expert.fallback` et `Mine.step`.
- **Chutes répétées sur `mine stone` près d'une falaise (`director.py`)** : sur `40009` (17/24 morts) et `40011` (19/26 morts), le bot réapparaissait à `@home` et retournait miner le même bloc au bord d'un gouffre.
  - *Corrigé* : détection des morts dans `Director.turn()` (abandon + cooldown du job en cours) et drapeau `stone_cliff` qui décale le bot (`explore radius=36`) si `mine stone` est redemandé en surface près de `@home` après une mort par chute.
- **Récursion infinie `Collect.step` (`director.py`)** : découverte lors du premier test de `sessions.py` (`cobbled_deepslate` comptait comme `COBBLE` dans `Expert` mais pas comme `cobblestone` dans `Collect`).
  - *Corrigé* : vérifie le vrai compte `s2["inv"].get(item, 0)` avant de rappeler `self.step()`.
- **Survie `Guard` (`families.py`)** : ne plus retourner chercher son stuff à poil en pleine nuit après une mort (`not s["night"]`), manger dès `hp <= 14` si `food < 18` (ou `hp <= 10` si aucun monstre à < 10 m) pour éviter de repartir à 1-4 PV.
- **Tunnels `Mine.step` (`director.py`)** : rotation déterministe des 4 directions en cas d'échec `branch_mine`/`strip_mine` (`no floor ahead` / `own base block ahead`), puis remontée après 4 essais.

#### Mesures avant / après (48 graines `40000-40047`, 8 h, `--bench-like`)
Commande : `PYTHONIOENCODING=utf-8 sim/.venv/Scripts/python -u datagen/director.py --n 48 --start 40000 --hours 8 --bench-like --jobs 24`

| Mesure | Avant (base `89214b9`) | Après |
|---|---|---|
| Nuits jouées / cassées | 48/48 (0 cassée) | 48/48 (0 cassée) |
| Temps mur (24 workers) | 111 s | **71 s** (−36 %) |
| Base moyenne (blocs) | 468 | 437 |
| Coffres moyens (objets / sortes) | 5 545 / 21,2 | 5 323 / 21,6 |
| Morts moyennes / nuit | 9,38 (max 24 ; `40009`=24, `40011`=17) | **8,79** (`40009`=8, `40011`=6) |
| Stagnation moyenne | 47 % | **42 %** (−5 pts) |
| Lignes invalides | 0 | **0** |

### 2. Nouveau générateur : sessions longues multi-joueurs (`datagen/sessions.py`) + test (`datagen/test_sessions.py`)
Généralise `director.py` en sessions jour + nuit de durée variable (1 h à 6 h, ou `--hours` fixe) avec 0 à 3 joueurs simulés (`NAMES`, vérifiés hors `BENCH_NAMES` et hors graines 900000-999999 ; ordres filtrés contre `BENCH_ORDERS`). Les nuits seul (`--players 0`) ne sont plus qu'un cas particulier.
- **Autonomie + reprise** : `SessionDirector` hérite de `Director`, priorise les ordres/projets des joueurs, puis reprend ses projets autonomes entre deux demandes.
- **Tâches très longues données par un joueur** : projets multi-jalons (`<meta> project new`, `blueprint`, `milestone add ... done_when=`), comptes rendus intermédiaires et annonce de fin en `<say>` au ton de Maax (`PERSONA.md`).
- **Jeu multi-joueurs** :
  - Ordres courts : donner un objet (`GivePlayer` via coffres ou `Expert` + `give #player.X`), rejoindre (`come_to #player.X`), ranger (`Store`), marquer un lieu (`<meta> mark`), répondre aux questions d'état (`pos`, `hp`, `count`, avancement projet) avec les vraies valeurs du simulateur.
  - Ordres qui se croisent (mise en file + `<say> ok jte fais ca juste apres`), annulations en cours de route (`order_cancel`), questions de clarification sur ordre flou (`clarify` → confirmation du joueur → construction), refus poli sur ordre impossible (`refuse`).
- **Proactivité + silence** :
  - Avertissement et aide si un monstre menace un joueur (`proactive_warn` + `HelpPlayer`), annonce coffre plein (une fois, sans spam), tombée de la nuit, résumé du matin (`proactive_morning`), avec délai minimum entre messages (≥ 180-300 s).
  - Discussions entre joueurs (quand ≥ 2 joueurs actifs) où Maax **se tait** et continue son travail (`silence_chat`), plus événements mineurs ignorés (`silence_event`).
- **Format de sortie** : une ligne JSON par session `{family: "session", task, ok, metrics, windows, turns, labels}`, compatible avec `director.py` (ajoute de nouveaux types d'événements dans `labels` sans rien retirer/changer aux champs existants).

#### Vérifications avant commit
- `sim/.venv/Scripts/python sim/test_sim.py` → `all passed` (27/27)
- `sim/.venv/Scripts/python datagen/test_families.py` → `OK` (0 invalide)
- `sim/.venv/Scripts/python datagen/test_sessions.py` → `OK` (16 sessions, 0 crash, 0 cassée, 0 invalide, 0 erreur format)
- `sim/.venv/Scripts/python -u bench/run.py --brain ref --suites tasks,reflex,pro --tag ref_check` → `tasks 26/26`, `reflex 8/8`, `pro 4/5` (`pro_mine_rush --`, normal) ; `results/bench_ref_check*` supprimés.

### 3. Problèmes ouverts & prochaines étapes
1. **Morts nocturnes restantes dans `director.py`** (~8,8/nuit) : majoritairement en surface lors de fuites (`flee`) ou de retour à la base au crépuscule. À réduire encore si besoin (ex. rentrer plus tôt avant la nuit complète ou éviter `explore` tard le soir).
2. **Enrichir `sessions.py`** : fait en Session 2 ci-dessous.
3. **Proposition côté `sim/`** : validée par l'utilisateur le 2026-11-19 → implémentée en Session 2 ci-dessous.

---

## 2026-11-19 — Session 2 : worktree dédié + joueurs simulés vivants (`sim/` & `executor/`) + tâches très longues variées & coopération poussée

### 1. Organisation worktree
- Worktree dédié créé à `C:\Users\noanh\Desktop\realtimeai\m2x-datagen` sur la branche `gemini/datagen` (à partir de `18940bb`, intégrant le mode sonde de Claude pour éviter tout conflit sur `sim/src/lib.rs`), avec son propre `sim/.venv`.
- Le dépôt principal (`m2x/`) reste intact sur `claude/wake` (`18940bb`) pour éviter toute collision avec Claude.

### 2. Commandes `setup` pour joueurs simulés (`sim/src/lib.rs` + `executor/executor.js`)
Validation utilisateur obtenue (« il faudrait effectivement que les joueurs se déplacent et fassent des actions etc. »).
Ajout de 4 commandes `setup` (« données seulement », aucun effet sur les règles du jeu ni sur le banc) portées à l'identique dans `sim/src/lib.rs` et `executor/executor.js` :
- `move_player` (`name`, `pos`) : déplace réellement un joueur sur la carte.
- `despawn_player` (`name`) : déconnecte réellement un joueur (disparaît de `<obs>` / `<d>`).
- `player_hp` (`name`, `hp`) : met à jour les PV d'un joueur (scénarios joueur blessé / secours).
- `chest_add` (`pos`, `item`, `n`) : ajoute ou retire réellement des objets dans un coffre (dépôts / retraits d'un joueur dans les coffres communs).

Compilé avec `maturin develop --release` ; `sim/test_sim.py` (27/27), `node --check executor/executor.js` et `bench/run.py --brain ref` (`tasks 26/26`, `reflex 8/8`, `pro 4/5`) tous identiques / verts.

### 3. Mise à niveau majeure de `datagen/sessions.py` (+ `datagen/test_sessions.py`)
- **Acteurs joueurs vivants (`SimPlayer`)** :
  - Arrivées réelles (`spawn`), déconnexions réelles (`despawn_player`), reconnexions, déplacements continus (`move_player` : autour de la base, en mine/forêt, vers Maax).
  - Actions réelles dans le monde : dépôts de ressources dans le coffre commun (`chest_add` + message chat), pose de torches autour de la base (`setblock`), prise de dégâts (`player_hp`) avec monstre sur leur vraie position.
- **6 tâches très longues variées** (projets multi-heures à 2–4 jalons `done_when=` vérifiés par le simulateur) :
  - `nether_prep` (pioche fer, plastron fer, seau, stock cobble/torches/fer)
  - `grande_base` (maison, coffres, tour, stock)
  - `equip_equipe` (pioche/épée/armure en fer + stock de fer)
  - `salle_coffres_pro` (4+ coffres, dalle, stock varié)
  - `fortification` (mur, tour de guet, torches)
  - `miner_profond` (pioche fer + stock minerais)
- **Coopération poussée** :
  - Escorte / suivi d'un joueur en mouvement (`FollowPlayer` → `follow #player.X`), travail partagé (« tu fais la cabane, je ramène du fer » → le joueur part et dépose vraiment le fer au coffre), secours d'un joueur blessé (combat + don de nourriture `give`), gestion des priorités urgentes entre joueurs (`order_reprioritize`), remerciements sur dépôt (`coop_thanks`).
- **Annonces proactives enrichies** :
  - Découvertes (`proactive_discovery` : diamants / gros filon de fer), proposition d'extension (`proactive_propose`), alerte danger (`proactive_warn`), coffre plein (sans répétition), tombée de la nuit, résumé du matin, points d'étape — toujours équilibrées avec des étiquettes de silence (`silence_chat`, `silence_event`).
- **Correction de fiabilité (`SessionDirector.emit`)** : réserve les emplacements de `<meta> blueprint` si le tour courant appelle `<q> materials` / `<act> build`, ramenant les lignes invalides à **0/48** sessions.

### 4. Correction des boucles relevées par Claude (`sft/build.py`, `loop_max=3`)
Claude a relevé via `sft/build.py stats` que **27/50 fenêtres (54 %)** de `sessions.py` bouclaient sur `build X → <res> ok 0s`, et **8/32 fenêtres (25 %)** de `director.py` sur `chop`/`mine` sans gain ou `goto @home → no_path`.

Causes racines identifiées et corrigées :
1. **`build X → <res> ok 0s` (`director.py`)** : quand `Build.done()` renvoyait `True` sans que `<ev> milestone X done` ait été capté (ex. déjà atteint ou compaction), `Director` ne marquait pas le jalon `done=True` et relançait `Build` en boucle infinie. Corrigé : `Build.step` vérifie `self.done()` avant d'émettre `build` et stoppe sur `<res> ok 0s` ; `Director.turn` marque le jalon terminé dès `j.ok` sur `build/chests/tool/gear`.
2. **Répétitions sans gain (`director.py`, `expert.py`)** : `Director.stuck()` ne comptait que les `<res> failed`, ignorant les `<res> ok` sans `+item` ; `Expert.observe()` remettait `fails = 0` sur `mine`/`chop` renvoyant `ok` sans gain. Corrigé dans les deux fichiers (avec distinction pour ne pas pénaliser `explore`/`descend` dans `Expert`).
3. **Boucles `eat`, `goto @home → no_path` et `wait` interrompu (`families.py`, `director.py`)** : `Guard` limite à 2 `eat` consécutifs ; `Director` mémorise `home_no_path_until` (120 s → contournement `explore`) après `goto @home → no_path` ; `Shelter` passe à `wait 6m until(day)` et se décale s'il se fait toucher.

### 5. Mesures finales (vérifiées avec `sft/build.py::loops(..., loop_max=3)`)
- **48 sessions (`60000-60047`, 1–6 h, 0–3 joueurs)** :
  - **48/48 ok** en 18 s, **0 crash, 0 cassée, 0 ligne invalide**.
  - Base moy 273 blocs, coffres moy 1 713 objets, morts moy **3,12**, stagnation moy **21 %**, **24 verbes**, 275 actions joueurs, 521 annonces proactives, 646 silences.
  - **Fenêtres coupées par `sft/build.py` (`loop_max=3`)** : **54 % (27/50) → 5,6 % (11/196)** (**0** boucle `build`, **0** `chop`/`mine`, **0** `goto @home`, **0** `eat`).
- **16 nuits (`40000-40015`, 8 h, `--bench-like`)** :
  - **Fenêtres coupées par `sft/build.py` (`loop_max=3`)** : **25 % (8/32) → 9,0 % (18/199)** (**0** boucle `build`, **0** `chop`/`mine`, **0** `goto @home`, **0** `wait`).
- **Vérifications avant commit** :
  - `sim/test_sim.py` : `all passed` (27/27)
  - `datagen/test_families.py` : `OK` (0 ligne invalide)
  - `datagen/test_sessions.py` : `OK` (16 sessions + test unitaire des 4 commandes `setup`, 0 crash, 0 cassée, 0 invalide)
  - `bench/run.py --brain ref --suites tasks,reflex,pro` : `tasks 26/26`, `reflex 8/8`, `pro 4/5` (`pro_mine_rush --`, normal) ; `node --check executor/executor.js` OK.

---

## 2026-11-19 — Session 3 : diversité DSL complète (`datagen/diversity.py`)

### 1. Audit initial de couverture
Avant ajout : 12 verbes simulés absents (`attack`, `avoid`, `blast`, `bridge`, `equip_best`, `fish`, `pillar_up`, `retreat`, `set_spawn`, `smoke`, `swim_up`, `whisper`), 3 requêtes absentes (`path_cost`, `recipe`, `scan`), 4 méta absents (`forget`, `note`, `save_routine`, `task`), ainsi que `if/else`, `repeat`, `routine` et `<say @NOM>`.

### 2. Ajout de 3 nouvelles familles dans `datagen/diversity.py` (enregistrées dans `families.FAMILIES`)
- **`utility`** (poids 3) : `blast`, `smoke`, `fish`, `equip_best`, `sort`, `drop`, `collect`, `dig`, `break`, `set_spawn`, `pillar_up`, `bridge`, `swim_up`.
- **`tactics`** (poids 2) : `attack`, `retreat`, `avoid`, `whisper` + `<say @NOM>`, `look`, `if(hp<12) eat else fight #zombie`, `repeat(2) chop n=1`.
- **`meta_q`** (poids 2) : `<q> recipe`, `<q> scan`, `<q> path_cost`, `<meta> note`, `<meta> forget`, `<meta> save_routine` + `routine`, `<meta> task add/done`.

### 3. Mesures & vérifications
- Lot test 1 000 épisodes (`sim/.venv/Scripts/python datagen/gen.py --family all --n 1000 --start 35000 --jobs 24 --out data/gen/families_v2_check.jsonl`) :
  - **956/1 000 ok en 4 s**, **0 ligne invalide**.
  - Couverture : **100 % des requêtes (5/5)**, **100 % des méta (9/9 avec `project`/`milestone` dans `sessions.py`)**, et **42/43 verbes simulés** réellement émis dans les flux vérifiés.
- `sim/test_sim.py` : `all passed` (27/27)
- `datagen/test_families.py` : `OK` (`utility 40/40`, `tactics 39/40`, `meta_q 40/40`, `invalid lines: 0`)
- `datagen/test_sessions.py` : `OK` (0 crash, 0 cassée, 0 invalide)
- `bench/run.py --brain ref --suites tasks,reflex,pro` : `tasks 26/26`, `reflex 8/8`, `pro 4/5` (`pro_mine_rush --`, normal).

### 4. Premiers lots générés pour le constructeur SFT (`m2x/data/gen/`)
- **Familles variées** (`gen.py --family all --n 5000 --start 200000 --jobs 24 --out m2x/data/gen/fam_v2.jsonl`) :
  - **4 774 / 5 000 ok en 10 s** (5,75 Mo), **1,78 M tokens**, **0 rejet / 0 `loop_cut`**.
- **200 sessions multi-joueurs** (`sessions.py --n 200 --start 100000 --jobs 24 --out m2x/data/gen/sessions_v1.jsonl`) :
  - **200 / 200 ok en 54 s** (22,8 Mo), **0 crash, 0 cassée, 0 invalide**.
  - Base moy 261 blocs, coffres moy 1 561 objets, morts moy 3,38, stagnation moy 22 %, 1 366 ordres réussis, 2 477 annonces proactives, 3 027 silences, 1 124 actions monde joueurs.
  - Contrôle `sft/build.py stats --config sft/mix.json` : **784 fenêtres**, **6,50 M tokens** (60 % cibles), **0 rejet total**, seulement **35 `loop_cut` / 784 (4,4 %)** (2,5 % des tokens coupés).

---

## 2026-11-19 — Session 4 : complétion des pools vides (`sft/mix.json`) + variations de langage via Luna (`gpt-6-luna`)

### 1. Complétion de tous les pools locaux de `sft/mix.json` (`m2x/data/`)
- **`get`** (`gen.py --family get --n 5000 --start 300000 --jobs 24 --out m2x/data/gen/expert_v1.jsonl`) : **4 599 / 5 000 ok** (24 s), 0 rejet.
- **`her`** (`her.py --n 5000 --start 300000 --jobs 24 --out m2x/data/gen/her_v1.jsonl`) : **357 épisodes HER** rejoués et vérifiés (30 s), 0 rejet.
- **`night`** (`director.py --n 48 --start 45000 --hours 8 --jobs 24 --out m2x/data/gen/nights_v1.jsonl`, varié, hors `--bench-like`) : **48/48 nuits** (85 s, 0 invalide, 632 fenêtres valides).
- **`knowledge`** (`datagen/knowledge.py` → `m2x/data/know/mc_knowledge_v1.jsonl`) : **2 011 fiches exactes** Minecraft 1.21.11 générées depuis `sim/data/mc.json` (recettes, cuisson, combustibles, blocs/outils/drops, nourriture, armes, armures, mobs, tailles de pile).

### 2. Variations de langage via professeur Luna (`datagen/vary_lang.py` + `datagen/lang_bank_luna.json`)
- Extraction des 80 gabarits les plus fréquents par catégorie (`<think>`, `<say>`, `<chat>`) = **240 gabarits**, envoyés en **21 lots JSON-schema** à `gpt-6-luna` (`effort="high"` via `teacher/client.py`).
- **21/21 lots réussis** → **2 157 variantes validées** (720 `<think>`, 720 `<say>`, 717 `<chat>`), filtrées (pas de `<`/`>`, pas d'emojis, pas de pseudos/ordres du banc, conservation stricte des nombres et `@lieux`), **0 % de quota hebdo consommé** (`x-codex-secondary-used-percent: 77` inchangé).
- Appliqué sur les 5 pools (`fam_v2`, `expert_v1`, `her_v1`, `sessions_v1`, `nights_v1`) : **~207 000 lignes** réécrites sans jamais modifier `<act>`/`<q>`/`<meta>`/`<obs>`/`<d>`/`<res>`/`<ev>`.

### 3. Contrôle final `sft/build.py stats --config sft/mix.json`
| Source | Échantillons | Tokens | Cibles | Rejets |
|---|---:|---:|---:|---|
| `session` | 784 | 6 681 487 | 61 % | `loop_cut 35` (4,4 %) |
| `night` | 632 | 5 847 507 | 60 % | `loop_cut 47`, `loop 10`, `broken 1` |
| `families` | 4 774 | 1 796 236 | 29 % | 0 |
| `get` | 4 599 | 2 449 318 | 45 % | 0 |
| `her` | 357 | 232 271 | 49 % | 0 |
| `wake` | 4 829 | 2 081 351 | 29 % | `no_target 160`, `loop_cut 23`, `loop 11` |
| `knowledge` | 2 011 | 103 983 | 100 % | 0 |
| `general` | 0 | 0 | — | (pool externe K2, hors `datagen/`) |

Note : le plafond « sans répéter > 2× » (3,29 M tokens) est limité uniquement par la petite taille actuelle de `knowledge` (104k tokens pour 6,3 % visé) ; il suffira d'augmenter `knowledge` (ou de baisser son poids) lors du passage aux gros lots SFT.

---

## 2026-11-19 — Session 5 : passage qualité (passage à ~25 M tokens bruts) + 200 discussions libres Maax via Luna

### 1. Passage qualité & montée en volume (`m2x/data/`)
- **`knowledge`** ([knowledge.py](knowledge.py) enrichi → `m2x/data/know/mc_knowledge_v1.jsonl`) : recettes + maths de lots, cuisson + calculs de charbon, comparaisons combustibles/nourriture/armes/armures, coups nécessaires par mob, tags → **4 808 fiches uniques** (**258k tokens**, ×2,5).
- **`families`** (`gen.py --family all --n 15000 --start 210000 --jobs 24 --out m2x/data/gen/fam_v3.jsonl`) : **14 296 / 15 000 ok en 55 s**, puis variation via la banque Luna en cache (0 appel API, 17 835 lignes réécrites).
- **`her`** (`her.py --n 10000 --start 310000 --jobs 24 --out m2x/data/gen/her_v2.jsonl`) : **670 épisodes HER** (100 s), puis variation via la banque Luna en cache (3 586 lignes réécrites).

### 2. Discussions libres Maax via Luna (`datagen/free_chat.py` → `m2x/data/gen/fam_chat_luna.jsonl`)
- **200 / 200 épisodes multi-tours** (20 lots `gpt-6-luna high`, **0 % de quota hebdo consommé** — toujours à 77 %), chacun ancré dans une vraie fiche `<obs>` issue de `sim/` avec 1–2 joueurs (`NAMES`, hors `BENCH_NAMES` et graines `700000+`).
- 10 thèmes équilibrés (20 épisodes chacun) : `banter`, `identity` (IA honnête), `emotions`, `taste_build`, `plans_coop`, `provocation` (humour pince-sans-rire), `silence_multi` (deux joueurs parlent entre eux → Maax se tait `<eot>`), `morning_recap`, `limits` (refus grief/hors-sujet), `english` (bascule anglais familier).

### 3. Contrôle final `sft/build.py stats --config sft/mix.json`
| Source | Échantillons | Tokens | Cibles | Rejets |
|---|---:|---:|---:|---|
| `session` | 784 | 6 681 487 | 61 % | `loop_cut 35` (4,4 %) |
| `night` | 632 | 5 847 507 | 60 % | `loop_cut 47`, `loop 10`, `broken 1` |
| `families` (incl. `fam_chat_luna`) | **19 269** | **7 195 467** | 29 % | `loop 1` (sur 19 270) |
| `get` | 4 599 | 2 449 318 | 45 % | 0 |
| `her` | **1 027** | **657 412** | 49 % | 0 |
| `wake` (Claude) | 4 829 | 2 081 351 | 29 % | `no_target 160`, `loop_cut 23`, `loop 11` |
| `knowledge` | **4 808** | **257 977** | 100 % | `duplicate 34` |
| **Total brut vérifié** | **35 948** | **~25,2 M** | — | **0 invalide, 0 fuite banc** |

**Total max sans répéter > 2× : 8,17 M tokens** (×2,5 vs 3,29 M avant).

### 4. Retour utilisateur : ton « joueur Minecraft » & bonnes pratiques pro
Retour utilisateur : les fiches `knowledge` faisaient trop « base de données » et certains `<think>` de `fam_chat_luna.jsonl` sonnaient trop « agent IA » (`répondre franchement, sans en faire trop`).
- **Nouveau générateur [mc_guides.py](mc_guides.py) → `m2x/data/know/mc_guides_v1.jsonl`** : **350 fiches de vraies bonnes pratiques, techniques et réflexes de joueur Minecraft 1.21** via `gpt-6-luna high` sur 14 thèmes (couches de minage & sécurité sous terre, progression jour 1, combat PvE, MLG/survie, Nether, End, goût construction, organisation base, enchantements/villageois, fermes, étiquette multi, décisions critiques, redstone).
- **[free_chat.py](free_chat.py) corrigé → `m2x/data/gen/fam_chat_luna.jsonl` régénéré (200/200)** : interdiction stricte des méta-pensées d'agent IA dans `<think>` (`il a choisi la voie rapide`, `chaud le coffre a tenu`, `on mine pareil au final`) et orthographe chat gamer naturelle.
- Quota hebdo ChatGPT toujours à 77 % (1 % sur la fenêtre 5 h).
- Contrôle `sft/build.py stats` : `knowledge` à **5 158 fiches (295k tokens)**, **total max sans répéter > 2× : 9,34 M tokens** (~25,2 M tokens bruts vérifiés, 0 invalide, 0 fuite banc).

---

## 2026-11-19 — Session 6 : jeu continu à rebondissements (`reactive`) & sobriété de parole

### 1. `Guard` sobre et pertinent (`datagen/families.py`)
- Ne parle **jamais** en solo après/avant un combat (vérifie la présence d'un joueur en ligne).
- Avec joueur en ligne : annonce après coup (`SAY_AFTER_NOTABLE` / `SAY_AFTER_WAVE`) uniquement sur événement notable (creeper, vague ≥ 2 mobs, ou PV ≤ 10) et seulement dans ~30 % des cas ; `SAY_ATTACK` ramené à ~25 % avec joueur en ligne.

### 2. Nouvelle famille `reactive` (`datagen/diversity.py` → `m2x/data/gen/fam_reactive_v1.jsonl`)
Enregistrée dans `families.FAMILIES` (poids 2). Épisodes de jeu continu avec rebondissements injectés en cours d'action (`inject` + `w.sim.delta()`), silencieux par défaut en solo / sur routine, et `<say>` court uniquement si un joueur est présent et que c'est pertinent :
- **`wave_2mobs`** : 2e mob qui spawn juste après le 1er (`<d> +$eN ...` → `<think> encore un X qui vient de spawn, je le fume` → `fight` → `<say>` si joueur présent sinon silence → reprise du minage/coupe).
- **`creeper_build`** : creeper qui spawn en pleine construction → gère la menace → `<say>` si joueur présent sinon silence → termine `build`.
- **`inv_full_adapt`** : inventaire plein de junk en plein minage → `<meta> keep` + `toss_junk` **en silence** → reprend `mine`.
- **`night_adapt`** : nuit qui tombe en plein travail → `seq[place bed; sleep]` (silencieux en solo, court `<say>` 40 % du temps si joueur) → reprend `mine`.

### 3. Mesures & vérifications
- Lot `fam_reactive_v1.jsonl` (`gen.py --family reactive --n 2000 --start 400000 --jobs 24`) : **1 862 / 2 000 ok** (`inv_full_adapt` 499/499, `night_adapt` 499/499, `wave_2mobs` 475/489, `creeper_build` 389/513), **0 invalide**.
- `sim/test_sim.py` : `all passed` (27/27) ; `datagen/test_families.py` : `OK` (`reactive 38/40`, `invalid lines: 0`) ; `datagen/test_sessions.py` : `OK` ; `bench/run.py --brain ref` : `tasks 26/26`, `reflex 8/8`, `pro 4/5`.

---

## 2026-11-19 — Session 7 : les 4 chantiers Priorité 1 (`refs`, `reflex_fast`, `traps`, `<mood E I>`)

### 1. 3 nouvelles familles dans `datagen/priority1.py` (enregistrées dans `families.FAMILIES`)
- **`refs`** (poids 3, ancrage fiche `$b*`, `$e*`, `$c*` pour la tête Pointeur) : `mine $bN`, `goto $bN`, `fight $eN`, `store chest=$cN`, `take ... chest=$cN` (avec 2 coffres et ordre aléatoire pour casser le biais de position), `give $eN`, `come_to $eN`.
- **`reflex_fast`** (poids 3, mode réflexe pur & intuition **sans `<think>`**, cible 100–200 ms) : noyade (`swim_up`), creeper/squelette (`flee $eN` / `fight $eN` sur interruption), soin urgent (`eat`), sortie de trou (`pillar_up`), et ordres évidents (`mange`, `dors`, `viens`, `craft 4 sticks`, `equip`).
- **`traps`** (poids 3, pièges & robustesse) : arrêt propre quand déjà fait (`0 <act>`, court `<say>`), coffre distracteur (« ouvre et prends, ne casse pas »), quantité exacte (`give n=3` sans tout donner), anglais familier / argot / fautes de frappe, refus grief + silence total sur bavardage entre deux autres joueurs (`<eot>` seul).

### 2. Humeur & Émotions `<mood E I>` (`datagen/sessions.py` + `datagen/free_chat.py`)
- **`MoodTracker`** dans `sessions.py` : émet `<mood E I>` (segment code, non masqué en cible) uniquement lors d'un changement d'émotion ou d'un écart ≥ 0,3 (`disgusted 0.8` sur mort, `hyped 0.9` sur diamants, `proud 0.7` sur jalon fini, `worried 0.7` à ≤ 8 PV, `annoyed 0.6` sur blocage), avec décroissance vers `neutral 0.0` après 3 min de calme.
- **`free_chat.py`** : injection de `<mood E I>` sur les thèmes émotionnels/banter/matin/coop (regénéré depuis le cache SQLite Luna, 0 appel API).

### 3. Lots & vérifications
- `datagen/test_families.py` : `OK` (`refs 40/40`, `reflex_fast 39/40`, `traps 40/40`, `invalid lines: 0`)
- `datagen/test_sessions.py` : `OK` (`crashes=0, broken=0, invalid=0`)
- Lots générés dans `m2x/data/gen/` : `fam_p1_v1.jsonl` (6 000 épisodes `refs,reflex_fast,traps`), `fam_chat_luna.jsonl` (200 avec `<mood>`), `sessions_v2_mood.jsonl` (60 sessions avec `<mood>`).

---

## 2026-11-19 — Session 8 : Priorité 2 (mémoire `note`+`recall`, `<ev> surprise`, plans `blueprint` plus riches)

### 1. Support réel de `<q> recall` (`sim/src/actions.rs` + `executor/executor.js`)
- Implémenté à l'identique dans le simulateur et l'exécuteur : `<q> recall QUERY [n=5]` recherche désormais réellement dans `notes` (clé ou contenu, insensible à la casse) au lieu de répondre `not simulated (memory head)`. Aucun impact sur le banc (`--brain ref` 26/26, 8/8, 4/5 ; `test_sim.py` 27/27 ; `node --check executor.js` OK).

### 2. Nouvelles familles `memory` & `surprise_adapt` (`datagen/priority2.py` → `m2x/data/gen/fam_p2_v1.jsonl`)
- **`memory`** (`40/40`) : `<meta> note "..." key=K` → travail intermédiaire → `<q> recall K` → réponse exacte ou tenue d'une promesse (`give` des torches promises).
- **`surprise_adapt`** (`39/40`) : gestion explicite de `<ev> surprise` (coffre moins rempli que prévu, filon plus petit que prévu, coup imprévu pendant le minage) → `<think>` lisant la surprise + plan B.

### 3. Plans `blueprint` plus riches (`datagen/families.py`)
- Cabanes/chalets avec piliers d'angle en bûches locales (`mirror x ; mirror z`), toits à pente (`gable`/`hip`, hauteur bornée à 6 blocs), fenêtres ; tours de guet avec meurtrières en haut → `build 39/40` dans `test_families.py`.

### 4. Lot & contrôle `sft/build.py stats`
- **`fam_p2_v1.jsonl`** : **2 840 / 3 000 ok en 7 s** (`memory:note_recall_fact` 563/563, `memory:note_recall_promise` 275/278, `surprise_adapt` 881/884, `build` 1 121/1 275), **0 invalide, 0 `loop_cut`**.
- `families` passe à **29 747 échantillons / 10,70 M tokens** ; total brut vérifié **~30,7 M tokens** (0 invalide, 0 fuite banc).











---

## 2026-11-19 — Session 9 (Claude) : corrections de l'audit avant SFT

### Changements
- **Heures variées** : `families.rand_time(rng, night)` (jour 1-15 ; jour 500-10000, nuit 13500-20000 pour éviter
  l'aube qui brûle les morts-vivants et la tombée de la nuit en cours d'épisode) appliqué à toutes les heures fixes
  `1000`/`14000`/`14500` de `families.py`, `diversity.py`, `priority1.py`, `priority2.py`. Les heures exigées par un
  scénario (crépuscule 12300/13200/13500, `task["t"]`) sont gardées. `gen.py` (`get` v0, donc expert/HER) inchangé.
  `creeper_fast` reste à ~70 % de réussite avec l'ancienne comme la nouvelle heure (vérifié : pas une régression).
- **`swim_up`** : `expect: ok, y>=+2` aussi dans `priority1.py` (`reflex_fast:drown_fast`) → 0 surprise.
- **`Lyna`** retirée de `NAMES` (trop proche de `Lina`, banc) ; renommée `Elsa` dans les lots non régénérés
  (`fam_chat_luna`, `sessions_v1`, `sessions_v2_mood`).
- **Style Maax** (`datagen/style.py`, `maax_style`) : ~88 % des `<think>`/`<say>` sans accents ni apostrophes
  (`PERSONA.md`), appliqué dans `vary_lang.rewrite_text` et `free_chat.py`. `vary_lang.py` : `--offline` (banque en
  cache seulement, 0 appel) et `--style-only` (lots déjà variés).
- **Banque Luna étendue** (accord de l'utilisateur) : 23 appels `gpt-6-luna`, 259 gabarits des familles p1/p2/reactive.
- `combat` `flee … expect: hostile>16` contredit ~16 % (2e monstre proche) : surprise réaliste, gardée.
- Attention : `gen.py`/`her.py` écrivent en **ajout** (`"a"`) → supprimer la sortie avant de régénérer.

### Régénération (mêmes graines, `--jobs 24`, sorties supprimées d'abord ; anciens lots dans `m2x/data/gen/old_20261119/`)
```
BASE=survival,get_danger,utility,meta_q,social,storage,combat,multi,build,tactics
gen.py --family $BASE --n 5000  --start 200000 --out m2x/data/gen/fam_v2.jsonl        # 4 779/5 000
gen.py --family $BASE --n 15000 --start 210000 --out m2x/data/gen/fam_v3.jsonl        # 14 381/15 000
gen.py --family refs,reflex_fast,traps --n 6000 --start 420000 --out .../fam_p1_v1.jsonl   # 5 794/6 000
gen.py --family memory,surprise_adapt,build --n 3000 --start 440000 --out .../fam_p2_v1.jsonl  # 2 931/3 000
gen.py --family reactive --n 2000 --start 400000 --out .../fam_reactive_v1.jsonl      # 1 865/2 000
gen.py --family get --n 5000 --start 300000 --out .../expert_v1.jsonl                 # 4 590/5 000
her.py --n 5000 --start 300000 --out .../her_v1.jsonl ; her.py --n 10000 --start 310000 --out .../her_v2.jsonl  # 374, 674
vary_lang.py --in fam_p1_v1 fam_p2_v1 fam_reactive_v1 --max-per-kind 120            # 23 appels Luna
vary_lang.py --offline --in fam_v2 fam_v3 expert_v1 her_v1 her_v2
vary_lang.py --style-only --in fam_chat_luna sessions_v1 sessions_v2_mood nights_v1
```

### Audit après
| lot | `<think>` distincts (avant) | accents | heures de départ distinctes |
|---|---|---|---|
| fam_p1_v1 | 274 (35) | 6 % | 165 (4) |
| fam_p2_v1 | 367 (38) | 5 % | 164 (2) |
| fam_reactive_v1 | 193 (15) | 5 % | 166 (4) |
| fam_v3 | 1 395 | 3 % | 219 (56) |
| fam_chat_luna | 336 | 5 % (60 % avant) | 4 |

0 `Lyna`, 0 surprise `swim_up`. Tests : `test_families` OK, `test_sessions` OK, `test_sim` all passed.
Reste ouvert : 38 think / 33 say / 53 chat des lots de base hors banque (≈ 10 appels Luna si voulu).
