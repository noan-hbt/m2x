# Données v2 — spécification (validée par l'utilisateur le 2026-11-19)

Décision : on refait les données d'entraînement de zéro. Exigence de l'utilisateur : **énormément de données pertinentes,
très peu de données inutiles**. Point de départ : l'audit `results/coverage.md` (`datagen/audit_coverage.py`).

On garde : le simulateur, l'Expert (corrigé), le format du flux DSL, la tête de réveil, et les familles saines
(`fail_fix`, `chat_mid`, `danger_seen`, `hunger_solo`, `traps`, `memory` une fois réparée).
On jette : sessions et nuits v1 (30 % de tours ratés, `chop` sans besoin, pensées 1-2 % distinctes), épisodes de
moins de 5 actions comme cœur des données, gabarits répétés des centaines de fois.

## 1. Pistes et parts visées (en tokens)

| piste | part | contenu | vérification |
|---|---|---|---|
| A. Tâches longues | 45 % | un ordre (ou une envie autonome) → 10 à 80 actions jusqu'au but | simulateur |
| B. Journées / sessions | 15 % | plusieurs objectifs enchaînés, joueurs qui vont et viennent, nuit, base | simulateur |
| C. Réflexes et imprévus | 10 % | danger, faim, nuit, inventaire plein, chute, noyade, interruptions | simulateur |
| D. Dialogue | 10 % | questions, contre-ordres, demandes floues, impossibles, discussions entre joueurs, humeur | sim + professeur |
| E. Connaissances | 8 % | faits Minecraft (pas seulement les recettes), voir §4 | `mc.json` / filtre |
| F. Texte général | 7 % | conversation et raisonnement ordinaires (garder les capacités de K2) | jeu public filtré |
| G. Auto-correction | 5 % puis ↑ | erreurs de M2X dans le sim ou en live, tour corrigé par l'Expert ou un professeur | simulateur |

Les épisodes courts (< 5 actions) restent seulement là où c'est la bonne réponse (réflexe, refus, réponse à une
question, « stop ») : au plus ~15 % des épisodes.

## 2. Catalogue de tâches (piste A)

Chaque tâche part d'un état de départ tiré au hasard (biome, heure, météo, inventaire de 0 à « bien équipé »,
coffres à la base, progression déjà entamée, blessé, affamé) et va jusqu'au bout, échecs et récupérations compris.

- **Objets** : tout objet atteignable en survie dans l'arbre des recettes (cible ≥ 400 objets distincts), pondéré par
  l'utilité réelle (outils, armures, nourriture, blocs de construction, stations, transport, éclairage, stockage).
  Quantités variées (« une pioche », « 3 stacks de planches », « de quoi faire une armure complète »).
- **Activités** : ferme (blé, carottes, patates, canne à sucre), élevage et reproduction, pêche, chasse, tonte,
  mine organisée (escalier, branches, niveau des diamants), exploration (grotte, village, biome précis), construction
  (abri, maison, mur, tour, pont, enclos, chemin éclairé), stockage (trier, ranger, coffre plein), préparation de nuit,
  enchantement, commerce avec villageois, Nether (portail, forteresse) plus tard.
- **Ordres multi-étapes et flous** : « équipe-toi », « prépare une expédition », « fais une base », « on a faim ».

## 3. Imprévus et dialogue (pistes C et D)

Chaque épisode de A ou B reçoit 0 à 3 imprévus tirés au hasard : monstre, chute de faim, nuit qui tombe, message
de joueur (question sur l'inventaire ou la progression, contre-ordre, demande additionnelle, salut, discussion entre
deux autres joueurs, demande floue → question, impossible → explication), échec d'action. Réponses factuelles
(vrais nombres), pas d'annonce « c'est fait » sans `<res> ok`.

## 4. Connaissances (piste E) — au-delà des recettes

Domaines : recettes et fonte ; outils (niveaux, durabilité, minage) ; mobs (comportement, apparition, butin,
dangers, comment les combattre) ; combat (coups critiques, bouclier, armures, recharge) ; survie (faim, saturation,
aliments, lumière et apparition des monstres, chutes, lave, noyade, sommeil, point de réapparition) ; monde (biomes,
structures, couches de minerais, grottes) ; agriculture ; animaux (reproduction, apprivoisement) ; villageois
(métiers, postes de travail, échanges) ; enchantement et enclume ; potions ; Nether et End ; redstone de base ;
construction et stockage.

Sources :
1. **`mc.json` (minecraft-data 1.21)** : faits exacts générés (recettes, outils requis, butin, nourriture, piles…).
   Prioritaire en cas de conflit.
2. **Odyssey** (`Aiwensile2/Minecraft_QA-pairs_Instruction_Dataset`, CC BY-NC-SA 3.0, 390 k Q/R tirées du wiki,
   `data/ext/odyssey/`, non versionné). Bruit mesuré : ~23 % historique de versions / Bedrock / snapshots, ~2 %
   technique (NBT, JSON, commandes), contenus de mods. **Filtre** : règles (versions, éditions, ids, NBT, mods) puis
   juge local (K2 sur la 4070) « utile pour un joueur Java 1.21 en survie ? » ; recoupement avec `mc.json` quand le fait
   est vérifiable. Garder en anglais ou reformuler en français (à décider selon le quota).
3. **MineDojo** (wiki 2022, CC BY-NC-SA) : seulement pour combler ce qu'Odyssey ne couvre pas.
4. Guides de joueur (`data/know/mc_guides_v1.jsonl`, 350) : conservés.
Usage non commercial (licences NC).

## 5. Barrières de qualité (appliquées à chaque lot, rapport automatique)

Un épisode est **rejeté** si :
- un ordre reste sans action ni parole, ou « réussi » sans que le but soit atteint ;
- plus de 30 % de tours ratés (sauf familles de récupération, où l'échec est voulu et suivi d'une correction) ;
- la même action est répétée 3 fois de suite après le même code d'échec ;
- `chop` alors que le bois tenu suffit au but ; action sans rapport avec le but ou la situation ;
- une boucle A/B/A/B de plus de 2 cycles.

Diversité :
- doublons exacts retirés (flux sans graine/coordonnées) ;
- plafond par signature (tâche × état de départ × suite d'actions) ;
- plafond par pensée/réplique identique (≤ 20 occurrences pour 100 k épisodes après passe de langage) ;
- couverture suivie par `audit_coverage.py` : objets fabriqués, verbes, situations, longueur, messages.

## 6. Pré-requis techniques (dans l'ordre)

1. **Expert** : sources manquantes (butin des mobs : ficelle, plumes, cuir, laine, os, poudre ; plantes : canne à
   sucre, blé, graines, champignons, pommes ; gravier → silex ; sable → verre ; argile), cycles cassés
   (bloc ↔ lingot, laine ↔ ficelle), recettes à variantes (couleurs, bois). Cible : ≥ 400 objets planifiables.
2. **Verbes manquants** dans le sim et l'exécuteur : `plant`, `harvest`, `bonemeal`, `breed`, `feed`, `shear`,
   `milk`, `tame`, `lead`, `trade`, `enchant`, `repair`, `brew`, `smith`, `stonecut`, `use`, `shoot`, `shield`,
   `extinguish`, `water_bucket_save` ; `follow` jamais vu en données.
3. Générateur de tâches longues + couche d'imprévus + barrières de qualité.
4. Passe de langage (professeur, avec accord avant les gros lots) + texte général + connaissances.
5. Volume : 100-150 k épisodes, puis SFT v2, diagnostic (`bench/diag.py`), banc, boucle d'auto-correction (piste G).
