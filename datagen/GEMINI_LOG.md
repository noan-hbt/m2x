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
2. **Enrichir `sessions.py`** :
   - Ajouter des tâches très longues orientées « préparation Nether / équipement complet / grande base multi-ailes ».
   - Ajouter des situations de coopération (ex. suivre un joueur `follow`, construire à côté de lui, partager des ressources des coffres) et de proactivité supplémentaire (proposer un projet quand le bot finit le sien, prévenir d'une découverte de diamants/fer).
   - Vérifier la diversité des verbes sur un lot de 48 sessions et inspecter plusieurs flux complets.
3. **Proposition côté `sim/` (pour avis utilisateur avant toute implémentation)** :
   - Aujourd'hui, `sim` permet de faire apparaître des joueurs (`setup spawn mob=player`), mais pas de les faire **partir** (déconnexion réelle de la fiche `<obs>`) ni **bouger** entre les tours.
   - Proposition minimale : ajouter deux commandes `setup` (« données seulement », aucun effet sur le banc ni sur la physique) dans `sim/src/lib.rs` (et `executor/executor.js`) : `despawn_player` (retire le joueur de `mobs`) et `move_player` (déplace le joueur à une position au sol). Est-ce que tu valides cet ajout pour rendre les allées et venues de joueurs encore plus réalistes ?
