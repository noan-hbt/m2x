# Monde du simulateur et verbes DSL

Les 20 verbes de la mission sont implémentés dans le simulateur Rust et l’exécuteur Mineflayer. Les signatures existantes du DSL suffisent. Chaque verbe a un scénario de succès et un échec représentatif dans `test_sim.py`. Un scénario distinct vérifie que `follow` se rapproche d’un joueur simulé et s’arrête lorsque sa condition `until` devient vraie.

## Terrain et données

- Surface par biome avec `short_grass`, `tall_grass`, `dandelion`, `poppy`, `cornflower`, `oxeye_daisy`, `azure_bluet`, `allium`, les quatre tulipes et `lily_of_the_valley`. Le désert conserve ses `cactus` et reçoit `dead_bush`. La taïga reçoit `sweet_berry_bush`. Les champignons `brown_mushroom` et `red_mushroom` apparaissent sous couvert et au sol des grottes. Les `pumpkin` et `melon` restent rares.
- Berges et océan avec `sugar_cane` de un à trois blocs, plaques peu profondes de `clay`, `kelp`, `kelp_plant` et `seagrass`. La même graine reproduit les positions. Les tests exercent les butins d’herbe, de feuilles de chêne, de gravier et d’argile.
- Mobs supplémentaires avec `rabbit` et son butin, `wolf` dans les forêts et taïgas, `squid` et son `ink_sac` dans l’eau, ainsi que `villager` pour les scénarios. L’index aléatoire des quatre animaux d’origine utilise une borne inclusive. Les tests vérifient l’apparition naturelle du poulet.
- La fiche expose les ressources et stations proches, l’âge des cultures, les animaux adultes et bébés, la laine des moutons, les loups apprivoisés et les animaux en laisse.
- `mc.json` a été régénéré avec la copie locale de `minecraft-data` 1.21.11. Les catégories d’enchantement, niveaux maximaux, durabilités et matériaux de réparation en proviennent. Les règles d’élevage, de brassage, de taille de pierre et les offres de scénario sont déclarées dans `gen_data.py`.

Les villages naturels et les chevaux restent optionnels et hors de cette livraison. La carte conserve ses sept biomes. Les pastèques apparaissent en plaine. La jungle, le marais et l’orchidée bleue ne sont pas générés.

## Verbes

| Domaine | Verbes | Comportement |
| --- | --- | --- |
| Agriculture | `use`, `plant`, `harvest`, `bonemeal` | Houes, seaux, feu et portails, plantation de quatre cultures, pousses et canne. Croissance selon la lumière et l’irrigation, récolte mûre et replantation facultative. |
| Élevage | `breed`, `feed`, `shear`, `milk`, `lead`, `tame` | Aliments par espèce, paires adultes, maturation en environ 20 minutes et délai de 5 minutes entre reproductions. La laine repousse après broutage. Une seconde action `lead` détache l’animal. |
| Combat et survie | `shoot`, `shield`, `water_bucket_save`, `extinguish` | Arc et arbalète à portée de 24 blocs, protection frontale, rattrapage d’une chute à l’eau et extinction. Le simulateur dépose les objets et l’XP d’un tir lointain près de la cible. |
| Stations | `stonecut`, `smith`, `enchant`, `repair`, `brew` | Consommation des entrées, modèle d’amélioration netherite, coût en lapis et niveaux, réparation et brassage par lots de trois fioles au plus. `stonecut n=` compte les entrées et `enchant level=` choisit l’emplacement 1 à 3. |
| Commerce | `trade` | Offres indexées à partir de zéro, avec prix et produits selon le métier. Les échanges des scénarios couvrent fermier, bibliothécaire et fléchier. |

### Mise en place des scénarios

- `setup spawn mob=villager profession=farmer|fletcher|librarian` ajoute les offres correspondantes. Sans métier explicite, le scénario crée un fermier.
- `setup spawn mob=pig baby=true` initialise un bébé.
- `setup setblock block=wheat pos=[x,y,z] age=7` initialise une culture à l’âge voulu. Les quatre cultures acceptées sont le blé, les carottes, les pommes de terre et les betteraves.
- `setup xp level=8` règle le niveau. `setup fire seconds=8` règle la durée du feu dans le simulateur.
- `setup give item=potion` fournit une fiole d’eau de départ pour les scénarios de brassage.

## Écarts connus et vérifications sur serveur

- Le simulateur avance par événements. La croissance, la lumière des cultures, le broutage et les déplacements des animaux suivent des règles simplifiées. La pose d’eau modifie la case source. Les liquides ne s’écoulent pas dans le simulateur. Le briquet reconnaît un cadre de portail standard et le simulateur reste dans le monde courant.
- Le simulateur résout immédiatement le tir à la fin de la mise en joue. Le serveur calcule la trajectoire, le mouvement de la cible et les dégâts. À vérifier sur un serveur autorisé avec une arbalète chargée, le bouclier face à des tirs de squelette et le seau à la fin d’une chute.
- Les durées et coûts des stations sont approximés dans le simulateur. La table d’enchantement tire un résultat admissible et l’enclume facture un niveau. Le serveur détermine les niveaux requis, les effets des enchantements et le coût de l’enclume. Le catalogue simulé du tailleur de pierre et du brassage couvre un sous-ensemble de recettes. Le simulateur enregistre le type des potions obtenues.
- À vérifier côté serveur avec les mises à jour de menus de la version 1.21.11, notamment l’association des recettes synchronisées du tailleur de pierre à leurs boutons, les quatre emplacements du forgeron, le remplissage des fioles, et les offres ajoutées par `setup spawn`. Les villageois naturels utilisent les prix, stocks et offres du serveur.
- Les validations de l’exécuteur se limitent à `node --check` sur tous ses fichiers JavaScript. Les tests de jeu de cette mission tournent dans le simulateur.

## Débit et livraison

Les mesures sont prises avec `sim/.venv/Scripts/python sim/bench.py` en version release dans le worktree. Le mélange comporte les actions historiques du banc et peut suivre des trajectoires différentes après enrichissement du monde.

| Mesure | Avant | Après, médiane de trois passages | Variation |
| --- | ---: | ---: | ---: |
| Monde unique | 318 actions/s | 304 actions/s | −4,4 % |
| `VecSim ×64` | 1 659 actions/s | 1 857 actions/s | +11,9 % |
| Création d’un monde | 14,3 ms | 13,8 ms | −3,5 % |
| Fiche `<obs>` | 0,50 ms | 0,48 ms | −4,0 % |

Les trois passages donnent 272, 329 et 304 actions/s sur un monde, puis 1 857, 1 852 et 1 873 actions/s en parallèle. Le passage le plus lent sur un monde reste dans la limite de 15 % de perte. Les 158 vérifications du simulateur passent, avec les cas historiques de déplacement, fabrication, survie et mémoire. L’ancienne assertion qui attendait le rejet de `brew` vérifie désormais le rejet d’une recette inconnue.

Le dépôt Git partagé refuse la création de `index.lock` depuis le bac à sable. Les commits en anglais reposent sur le HEAD initial de `codex/world-verbs` et sont conservés dans un dépôt isolé sous `sim/.venv/commit-history`. Le bundle `sim/.venv/codex-world-verbs.bundle` contient ces commits et la référence de branche pour la fusion locale.
