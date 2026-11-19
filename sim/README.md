# `sim/` — simulateur M2X v0 (Rust + Python)

Simulateur Minecraft **par événements** pour les macro-actions du DSL (`dsl/SPEC.md`). Il exécute un segment
(`<act>`, `<q>`, `<meta>`, `<say>`), fait avancer le monde (temps, faim, mobs) pendant l'action et renvoie la
ligne `<res>`, les `<ev>` et les conditions `expect` non tenues. Il produit aussi la fiche `<obs>` (§6) et les deltas `<d>`.

## Construire
```
python sim/gen_data.py                 # data/mc.json depuis minecraft-data 1.21.11 (embarqué dans le binaire)
cd sim
uv venv .venv -p 3.13 && uv pip install -p .venv maturin     # une fois
.venv/Scripts/maturin develop --release                      # module Python m2x_sim
.venv/Scripts/python test_sim.py                             # tests de comportement
.venv/Scripts/python bench.py                                # débit
cargo run --release --bin prof                               # temps par composant (Rust seul)
```
Rust : `rustup` (stable, MSVC) installé le 2026-11-18. `cargo` est dans `~/.cargo/bin` (rouvrir le terminal).

## Utilisation
```python
from m2x import World                     # sim/m2x.py : texte DSL -> parse.py -> Rust -> lignes du flux
w = World(seed=1)
print(w.obs())
w.do("<act> chop n=2 expect: have(tag:logs)>=+4 in 60s")
# ['<res> ok 42s | +oak_log 10, +dirt 1', '<d> +$e5 sheep 22m SE']
snap = w.clone()                          # instantané copie-sur-écriture (quasi gratuit)
w.setup(cmd="give", item="iron_sword")    # mise en place de scénarios (voir lib.rs::setup)
```
API brute (`import m2x_sim`) :
- `Sim(seed)` : `obs()`, `delta()`, `run(ast_json) -> outcome_json`, `setup(cmd_json)`, `state()`, `block(x,y,z)`,
  `clone()`, `restore(snap)`, `take_events()`, `take_chat()`.
- `VecSim(seeds)` : `run([ast_json|None, ...])` en parallèle (rayon, GIL relâché), `obs()`, `get(i)`, `set(i, sim)`, `setup(i, cmd)`.
- `run` accepte l'AST de `parse.py` (`{"seg":...}`) ou son résultat (`{"ok":true,"ast":...}`).
- Résultat : `status`, `dur`, `cause`, `note`, `items` (delta d'inventaire), `hp`, `events`, `failed_expect`
  (indices), `res`. `m2x.World.do` écrit les `<ev> surprise COND` avec `dsl/fmt.py`.

Commandes `setup` : `give clear_inv armor time tp spawn_point hp food sat rain peaceful spawning interrupts spawn
clear_mobs fill setblock chest mark clear_events xp fire` (`spawning on=false` : pas d'apparition naturelle de monstres). `interrupts` (`hurt`, `hostile=distance`) simule la tête de réveil :
l'action s'arrête en `interrupted` (`danger`/`interrupted`).
`probe` (`on`, `halt=k`, `at=tick`, `after=tick`, désactivé par défaut) : mode sonde pour étiqueter la tête de
réveil — chaque nouvelle ligne `<d>`/`<ev>` pendant une action est un point candidat (`Sim.probe_log()`), arrêt au
k-ième point ou à l'heure `at`, règle `interrupts` coupée avant `after`. Voir `heads/wake/README.md`.

## Modèle du monde
| Partie | v0 |
|---|---|
| Monde | colonnes 16×256×16 (y −64..191) générées à la demande, sections palettisées en `Arc` (copie-sur-écriture) |
| Terrain | bruit de valeur : plaines, forêt, désert, taïga, collines, plage, océan ; arbres chêne/bouleau/sapin, cactus, herbes, fleurs, baies, champignons, canne à sucre, citrouilles, pastèques, argile et végétation marine ; minerais par couche (charbon…diamant, deepslate < 0) ; grottes « nouilles » + salles ; lave y ≤ −55 |
| Données | `minecraft-data` 1.21.11 : 1166 blocs (dureté, outils, objets lâchés), 1679 recettes, 44 aliments, tags ; cuisson et combustibles écrits à la main (`gen_data.py`) |
| Temps | horloge en ticks ; le monde avance par pas de 1 s pendant chaque action |
| Déplacement | A* pondéré (marche, diagonales, monter 1, descendre ≤ 3, nage, **creuser** avec le meilleur outil) ; pas d'échafaudage (comme `agent.js`) |
| Cassage | formule vanilla (vitesse outil / dureté, /30 ou /100) + 0,3 s ; objets lâchés si l'outil convient |
| Survie | faim/saturation/épuisement, régénération (+1 PV/s en paisible), famine, noyade, lave, feu, chute (aussi quand le bloc sous les pieds est miné : `settle`) |
| Mobs | zombie, squelette (tir), araignée (neutre le jour), creeper (mèche 1,5 s, explosion qui casse les blocs), vache/cochon/mouton/poulet/lapin/loup/calmar ; élevage et apprivoisement ; apparition dans le noir (nuit en surface, grottes), poursuite si ligne de vue < 16, brûlent au soleil |
| Mort | inventaire lâché sur place, réapparition au point de spawn (lit) |
| Plans | `blueprint` compilé (palette, fill, hollow, clear, floor, wall, room, roof flat/gable/hip, pillar, stairs, window, door, layer, mirror), `build`, `built()` |

Verbes simulés : `goto come_to follow flee avoid retreat explore wander mine chop dig break collect strip_mine
branch_mine descend ascend pillar_up bridge swim_up craft smelt blast smoke place build attack fight eat sleep
set_spawn equip equip_best drop toss_junk store take sort give say whisper wait stop look fish`.
Requêtes : `recipe find scan path_cost materials` (`recall` = côté Python, tête mémoire). Méta : `mark forget note
keep save_routine project milestone (done_when vérifié) task blueprint`.

Interactions supplémentaires

- Agriculture avec `use`, `plant`, `harvest` et `bonemeal`. La position de `plant … at=` désigne le bloc de sol. L’irrigation réduit le délai de croissance.
- Élevage avec `breed`, `feed`, `shear`, `milk`, `lead` et `tame`. `breed n=` compte les paires et `lead` attache ou détache une laisse.
- Combat et survie avec `shoot`, `shield`, `water_bucket_save` et `extinguish`. Le bouclier protège vers le nord dans le simulateur.
- Stations avec `stonecut`, `smith`, `enchant`, `repair` et `brew`. `stonecut n=` compte les entrées consommées. `enchant level=` choisit un emplacement de la table de 1 à 3.
- Échanges avec `trade #villager 0`. Les indices d’offre commencent à zéro. Pour les scénarios, `setup spawn` accepte `profession=farmer|fletcher|librarian` et `baby=true`. `setup setblock` accepte un `age` de culture, `setup xp` un `level` et `setup fire` un nombre de `seconds`.

La variable `M2X_MINECRAFT_DATA` peut désigner le répertoire `minecraft-data/data` d’une copie locale de la version 1.21.11.

### Approximations connues (à calibrer contre le vrai serveur, étape 3)
- Pas de physique du sable/gravier, pas d'écoulement des liquides, pas de chute des feuilles.
- Les mobs se déplacent en ligne droite (pas d'A*) ; les animaux relâchés restent à proximité de leur position.
- Le bot n'a pas d'orientation : `front` = nord. `place` sans `at=` choisit une case libre adjacente.
- `craft` ne fait pas les sous-recettes (voulu : le savoir-faire doit être appris) et refuse les recettes 3×3 sans établi à 24 blocs.
- Les objets ramassés le sont automatiquement après chaque cassage/déplacement.
- `time` (métrique) = heure du jour 0–24. `air` = 0–20.
- `sleep` : 5 s puis saut au matin ; la nuit sautée n'est pas comptée dans `dur` (`skipped`), comme sur le serveur (~6 s).
- Calibrage contre le vrai serveur : banc miroir `executor/mirror.py` (résultats dans `HANDOFF.md`, étape 3).

## Performances (RTX-less, 1 cœur, release)
| Mesure | Valeur |
|---|---|
| Génération d'une colonne | ~0,74 ms ; nouveau monde ~16 ms |
| `<obs>` | ~0,2–0,5 ms |
| Action sans nouveau terrain (craft, wait, mine proche) | 0,01–0,5 ms |
| `explore` (génère ~10 colonnes) | ~8 ms |
| Mélange réaliste (`bench.py`) | ~600 actions/s sur 1 monde, ~2 600/s avec `VecSim` ×64 |

L'objectif du design (100 000 macro-actions/s) n'est **pas** atteint. Pistes : génération de colonnes moins
chère (grottes), A* bidirectionnel ou par segments, cache de colonne dans `World::get`, budgets de nœuds adaptatifs,
pré-générer les mondes et les cloner. Une nuit simulée (~10 000 décisions) prend ~5–15 s.
