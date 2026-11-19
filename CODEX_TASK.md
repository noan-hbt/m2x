# Mission Codex — enrichir le monde du simulateur et ajouter les verbes manquants

Tu travailles sur **M2X**, un agent Minecraft (LLM) qui joue via un DSL d'actions. Les données d'entraînement sont
générées dans un simulateur Rust (`sim/`) puis rejouées sur un vrai serveur via un exécuteur Mineflayer
(`executor/`). Un audit a montré que le monde simulé est trop pauvre et que 20 verbes du DSL ne sont implémentés
nulle part : M2X ne peut donc pas apprendre l'agriculture, l'élevage, l'arc, etc. Ta mission : combler ça.

## 0. À lire d'abord
- `sim/README.md` (construction, API, commandes `setup`), `dsl/SPEC.md` (DSL, format `<res>`, fiche `<obs>`),
  `dsl/make_catalog.py` (catalogue des verbes : arguments et types), `datagen/DATA_V2.md` §6 (le contexte).
- Code : `sim/src/gen.rs` (génération du monde), `sim/src/actions.rs` (verbes), `sim/src/sim.rs` (tick, mobs, faim),
  `sim/src/obs.rs` (fiche), `sim/src/data.rs` (`sim/data/mc.json` = minecraft-data 1.21.11 : blocs + drops, items,
  recettes, fontes, nourriture, mobs), `sim/src/lib.rs` (`setup`), `executor/executor.js` (`call()` ~ligne 600).

## 1. Règles
- Tu travailles dans le worktree `C:/Users/noanh/Desktop/realtimeai/m2x-codex`, branche `codex/world-verbs` (déjà
  créée). Ne touche pas au dossier principal `.../realtimeai/m2x` (Claude y travaille en parallèle). Commits petits et
  fréquents, messages en anglais. **Ne pousse pas** (`git push` interdit) : Claude relit et fusionne.
- Environnement Python **propre au worktree** : `cd sim && uv venv .venv -p 3.13 && uv pip install -p .venv maturin`
  (n'installe rien dans le venv du dossier principal). `sim/data/mc.json` : s'il manque (non versionné), lance
  `python sim/gen_data.py` ou copie-le depuis `../m2x/sim/data/mc.json`.
- Ne touche **pas** à `datagen/`, `bench/`, `sft/`, `data/`, `HANDOFF.md`, `memory/`. Seulement `sim/`, `executor/`,
  `dsl/` (si un verbe a besoin d'un argument en plus : `make_catalog.py` puis régénérer `catalog.json`), et un compte
  rendu `sim/CODEX_REPORT.md`.
- Ne lance **aucun** processus réseau ni serveur ; **ne tue aucun processus** (un serveur Minecraft sur le port 25570 et
  `llama-server` sur 8090 tournent : n'y touche pas). Côté exécuteur : `node --check executor/*.js` seulement.
- Les graines 900000-999999 et les pseudos Lina/Tomy/Sam/Kev sont réservés au banc : ne les utilise pas dans tes tests.
- Garde le simulateur rapide (c'est son intérêt) : pas de simulation bloc par bloc coûteuse ; mesure avec
  `sim/.venv/Scripts/python sim/bench.py` avant/après, pas plus de ~15 % de perte de débit.
- Construire (dans le worktree) : `cd sim && .venv/Scripts/maturin develop --release` ; tests : `.venv/Scripts/python test_sim.py`
  (27 tests existants doivent rester verts ; ajoute les tiens dans ce fichier).

## 2. Monde (`gen.rs`), à générer de façon déterministe par graine, densités proches de Minecraft
1. **Végétation de surface** : `short_grass` / `tall_grass` sur l'herbe (plaines, forêt), **fleurs** par biome
   (dandelion, poppy, cornflower, oxeye_daisy, azure_bluet, allium, tulipes, lily_of_the_valley, blue_orchid en
   marais si existe), `sweet_berry_bush` en taïga, `cactus` et `dead_bush` en désert, `brown_mushroom`/`red_mushroom`
   à l'ombre et en grotte, `pumpkin` (rare, herbe), `melon` (rare, jungle si existe sinon plaines), `sugar_cane`
   au bord de l'eau (sur sable/herbe/terre adjacent à l'eau, 1-3 de haut), `clay` en plaques sous l'eau peu profonde,
   `kelp`/`seagrass` en océan si peu coûteux.
2. Les **drops** viennent déjà de `mc.json` (herbe → graines 12,5 %, feuilles → pommes/pousses/bâtons, gravier → silex) :
   vérifie que casser/couper les récupère (`chop` doit pouvoir donner des pommes en cassant quelques feuilles ? pas
   obligatoire ; un verbe `break`/`mine` sur `oak_leaves` doit marcher).
3. **Mobs passifs** : la liste `mobs` de `mc.json` n'a que 9 mobs. Ajoute au minimum `rabbit`, `wolf` (taïga/forêt,
   apprivoisable), `horse` (plaines, optionnel), `squid` (océan, `ink_sac`), avec PV/drops réalistes, dans
   `sim/gen_data.py` si c'est là que la liste est construite. Corrige au passage `rng.range(0, 3)` dans le spawn des
   passifs si la borne exclut `chicken`.
4. **Villages** : optionnel et seulement si simple (quelques maisons + villageois avec métier et poste de travail) ;
   sinon une commande `setup spawn villager profession=X` suffit pour `trade`.
5. La fiche `<obs>` (`obs.rs`) doit montrer les nouveaux blocs/entités utiles (cultures avec leur âge, ex.
   `wheat age 7/7`, animaux bébés/adultes, mouton tondu ou non, loup apprivoisé).

## 3. Verbes à implémenter dans le simulateur ET l'exécuteur (même sémantique, mêmes codes d'échec)
Signatures dans `dsl/catalog.json`. Codes d'échec existants : `no_target_known`, `missing_items`, `missing_tool`,
`tool_too_weak`, `no_path`, `unreachable`, `invalid`, `danger`… (voir `dsl/SPEC.md`). Durées réalistes (secondes de jeu).
Priorité dans cet ordre :
1. **Agriculture** : `use` (au moins : houe sur terre/herbe → `farmland` ; seau vide sur eau/lave → seau plein ; seau
   d'eau → pose de l'eau ; briquet → feu/portail ; os→ voir bonemeal), `plant` (graines/patates/carottes/betteraves
   sur farmland, pousses d'arbre sur terre/herbe, canne à sucre au bord de l'eau), croissance des cultures avec le
   temps (simplifiée : âge 0-7, ~ 1 étape par 1-3 min de jeu si lumière et farmland, plus vite si irrigué),
   `harvest crop n= replant=` (récolte les cultures mûres, replante si demandé), `bonemeal` (fait pousser).
2. **Élevage** : `breed target n=` (nourriture correcte par espèce : blé vache/mouton, carottes/patates/betteraves
   cochon, graines poulet ; bébé qui grandit en ~20 min ; délai de 5 min entre deux reproductions), `feed`,
   `shear` (cisailles, mouton → 1-3 laine, repousse après avoir mangé de l'herbe), `milk` (seau + vache → `milk_bucket`),
   `lead` (laisse : l'animal suit ; utile pour ramener des animaux dans un enclos), `tame` (loup + os).
3. **Combat** : `shoot target n=` (arc/arbalète + flèches, dégâts à distance, consomme les flèches, portée ~ 24),
   `shield` (lever le bouclier : réduit les dégâts frontaux pendant l'action, bloque les flèches),
   `water_bucket_save` (chute : seau d'eau, annule les dégâts de chute), `extinguish` (en feu : eau/seau).
4. **Stations** : `stonecut` (tailleur de pierre, recettes 1→n), `smith` (table de forgeron : amélioration netherite
   avec modèle), `enchant item level=` (table d'enchantement + lapis + niveaux d'XP ; résultat tiré au hasard
   parmi les enchantements valides ; nécessite que l'XP existe : l'ajouter au joueur si absent — les mobs/minerais
   donnent de l'XP), `repair` (enclume : deux objets ou objet + matériau, coût en XP), `brew` (alambic + poudre de
   blaze ; peut rester simplifié).
5. **Villageois** : `trade with offer n=` (liste d'échanges selon métier, émeraudes).
6. `follow` existe déjà : vérifie qu'il marche dans le sim (jamais vu dans les données).

Pour chaque verbe : `<res>` cohérent (`ok`/`failed`/`partial` + cause + delta d'inventaire), échec propre si l'outil,
l'objet ou la cible manque, et au moins un test dans `test_sim.py` (succès + un échec typique).

## 4. Données
Si un fait manque à `mc.json` (ex. aliments des animaux, échanges, enchantements valides par objet), ajoute-le dans
`sim/gen_data.py` (depuis minecraft-data si disponible localement, sinon table écrite à la main et commentée), puis
régénère `mc.json`.

## 5. Fin de mission
- `sim/CODEX_REPORT.md` (en français) : ce qui est fait, ce qui ne l'est pas, écarts sim/exécuteur connus, débit
  avant/après, liste des nouveaux blocs/mobs/verbes, commandes `setup` ajoutées, points à vérifier sur vrai serveur.
- Tous les tests verts, `node --check` OK, commits sur `codex/world-verbs`.
