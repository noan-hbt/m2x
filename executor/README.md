# `executor/` — exécuteur DSL sur le vrai serveur (mineflayer)

Même interface que le simulateur `sim/` : une ligne DSL (`<act>`, `<q>`, `<meta>`) → AST (`dsl/parse.js`) → exécution
par le bot → même `Outcome` (`status dur cause note items hp events failed_expect res`), même fiche `<obs>` et mêmes
deltas `<d>`. Les connaissances du jeu (outils, nourriture, recettes, blocs) viennent de `sim/data/mc.json`, pour faire
les mêmes choix que le simulateur. Sert à : vérifier que le simulateur ressemble au vrai jeu (banc miroir), et plus
tard à faire jouer M2X sur un vrai serveur.

## Fichiers
| Fichier | Rôle |
|---|---|
| `executor.js` | classe `Executor` : verbes du DSL, requêtes `<q>`, méta `<meta>`, halts (`until`, `timeout=`, échéance 20 min, mort, interruptions `hurt`/`danger`), `setup` (commandes serveur) |
| `activities.js` | Agriculture, élevage, tir, bouclier et seaux |
| `stations.js` | Menus de métier et échanges avec les villageois |
| `data.js` | lecture de `sim/data/mc.json` + `names.json` (mêmes tables que `sim/src/data.rs`) |
| `build.js` | plans `blueprint` → blocs (port de `sim/src/build.rs`) |
| `fmt.js` | conditions → texte (`<ev> surprise …`) comme `sim/src/fmt` |
| `serve.js` | JSON-lines sur stdin/stdout (`do`, `run`, `obs`, `delta`, `state`, `setup`, `blocks`, `quit`) |
| `client.py` | classe `Real` = même interface que `sim/m2x.py` `World` (`obs()`, `do(line)`, `setup(**cmd)`, `state()`) ; REPL si lancé seul |
| `mirror.py` | banc miroir : mêmes scénarios dans le simulateur et sur le serveur, comparaison statut/cause/inventaire/durée |

## Lancer
Serveur vanilla 1.21.11 sur le port 25570, hors ligne (voir `HANDOFF.md`), bot `Maax` op.
```bash
sim/.venv/bin/python executor/client.py                  # REPL : lignes "<act> …", ":obs", ":state", ":setup {json}"
sim/.venv/bin/python -u executor/mirror.py --tag runN    # tous les scénarios → results/mirror_runN.{json,txt,log}
sim/.venv/bin/python executor/mirror.py sleep ascend     # quelques scénarios
sim/.venv/bin/python executor/mirror.py --sim-only       # simulateur seul (sans serveur)
M2X_TRACE=1 …                                            # journalise chaque changement de bloc près du bot (stderr → .log)
```
Les scénarios sont joués sur une plateforme identique dans les deux mondes (sol `smooth_stone` 21×21 en y=149 autour
de (3000, 3000), barrières autour, pas d'apparition naturelle de monstres, heure figée). Les commandes `setup` de type
`command` (commande serveur brute) sont ignorées par le simulateur.

## Commandes `setup` (mêmes que le simulateur)
`give clear_inv armor time tp spawn_point hp food sat rain peaceful spawning interrupts spawn clear_mobs fill setblock
chest mark clear_events` ; exécuteur seulement : `command` (commande serveur brute), `reset_memory` (oublie lieux,
coffres, routines…). `spawning on=false` = pas d'apparition naturelle de monstres (`gamerule spawn_monsters` sur le
serveur, `natural_spawn` dans le simulateur).

Pour les scénarios agricoles, `setblock` accepte `age` pour le blé, les carottes, les pommes de terre et les betteraves. `xp` règle `level`. `spawn` accepte `baby=true` et les professions `farmer`, `librarian` et `fletcher` pour les villageois.

## Différences connues avec le simulateur
- `sat` (saturation) n'est pas réglable par commande : ignoré sur le serveur. `food` y donne la saturation maximale
  (effet `saturation`), donc régénération rapide (≈ 2 PV/s, +1 PV/s en paisible).
- `spawn player` impossible sur le serveur (il faut un vrai joueur, ex. ZeiK_0) : `follow`/`give`/`come_to` vers un
  joueur ne sont pas dans le banc miroir.
- Drops aléatoires réels (silex, pommes, plumes, viande…) : les scénarios `random=True` ne comparent pas l'inventaire.
- `front` = nord, comme le simulateur (le vrai bot ne tourne pas la tête pour décider de la direction).
- `tool_too_weak` : la note nomme l'outil minimal trié par tier ; le vrai 1.21.11 a le tier cuivre
  (`iron_ore needs copper_pickaxe`) — la cause est la même.
- Dormir : le serveur ne saute la nuit que si `advance_time` est vrai (les scénarios le figent par défaut).
- Combat : les dégâts réels des zombies varient (3 à 6 par coup en `easy`) ; le simulateur en fait 3.
- Objets jetés par le bot (`drop`) : ramassables seulement après 2 s dans le vrai jeu ; `collect` attend dessus.
- Après un minage, l'exécuteur attend l'atterrissage (`settle`) pour que la chute et sa mort appartiennent à l'action,
  comme `settle()` dans le simulateur. À la mort, les objets s'éparpillent (scénario `death_fall` en `random`).
- `explore`/`wander` ne sont pas comparés (terrain naturel différent entre les deux mondes).

## Résultats du banc miroir
Voir `HANDOFF.md` (étape 3) pour l'historique (`results/mirror_run*.txt`).
