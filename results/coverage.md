# Audit de couverture des données M2X

Fichiers : 20 — épisodes : **79,323** — tours : **513,010**

| fichier | épisodes |
|---|---|
| expert_v3.jsonl | 10,320 |
| fam_life_animals_v1.jsonl | 5,172 |
| fam_life_farm_v1.jsonl | 3,064 |
| fam_life_social_v1.jsonl | 6,313 |
| fam_life_stations_v1.jsonl | 1,708 |
| fam_life_tools_v1.jsonl | 4,642 |
| fam_life_v1.jsonl | 2,399 |
| fam_life_village_v1.jsonl | 5,428 |
| fam_p1_v3.jsonl | 1,448 |
| fam_p2_v3.jsonl | 510 |
| fam_p3_v3.jsonl | 3,850 |
| fam_reactive_v3.jsonl | 690 |
| fam_v5.jsonl | 10,592 |
| her_v4.jsonl | 2,344 |
| long_v1.jsonl | 20,756 |
| mc_knowledge_v1.jsonl | 0 |
| mc_knowledge_v2.jsonl | 0 |
| nights_v4.jsonl | 12 |
| sessions_v4.jsonl | 75 |
| txt360_v1.jsonl | 0 |

## Recettes

- Objets fabricables dans mc.json : **886**
- Planifiables par l'Expert depuis un inventaire vide : **370** (42%)
- Fabriqués au moins une fois dans les données : **286** (286 distincts parmi les recettes)
- Fondus dans les données : {'raw_iron': 46977, 'raw_copper': 3681, 'cobblestone': 2361, 'sand': 2250, 'beef': 1271, 'raw_gold': 579, 'stone': 452, 'porkchop': 381, 'chicken': 235, 'mutton': 67, 'oak_log': 57, 'spruce_log': 24, 'rabbit': 19, 'birch_log': 10}
- Planifiables mais jamais vus : **92**

Ressources de base qui bloquent le plus de recettes (aucune source dans `expert.SOURCES`/`SMELT`) :

| ressource manquante | recettes bloquées |
|---|---|
| recursion | 93 |
| clay_ball | 28 |
| quartz | 27 |
| honeycomb | 26 |
| tuff | 13 |
| prismarine_shard | 12 |
| exposed_copper | 12 |
| oxidized_copper | 12 |
| red_tulip | 12 |
| weathered_copper | 12 |
| string | 11 |
| lily_of_the_valley | 11 |
| sugar_cane | 10 |
| vine | 10 |
| red_sand | 9 |
| netherrack | 8 |
| cocoa_beans | 6 |
| pitcher_plant | 6 |
| closed_eyeblossom | 6 |
| blue_orchid | 6 |
| white_tulip | 6 |
| lilac | 6 |
| mud | 6 |
| torchflower | 6 |
| pink_tulip | 6 |
| wildflowers | 6 |
| resin_brick | 5 |
| end_stone | 5 |
| cactus | 5 |
| nether_wart | 5 |

Recettes importantes en survie :

| objet | planifiable | vu dans les données | bloqué par |
|---|---|---|---|
| bucket | oui | oui |  |
| shield | oui | oui |  |
| bed | (pas dans mc.json) | | |
| white_bed | oui | oui |  |
| iron_pickaxe | oui | oui |  |
| iron_sword | oui | oui |  |
| iron_axe | oui | oui |  |
| iron_helmet | oui | oui |  |
| iron_chestplate | oui | oui |  |
| iron_leggings | oui | oui |  |
| iron_boots | oui | oui |  |
| diamond_pickaxe | oui | oui |  |
| diamond_sword | oui | oui |  |
| bow | non | oui | string |
| arrow | oui | oui |  |
| fishing_rod | non | **non** | string |
| shears | oui | oui |  |
| flint_and_steel | oui | oui |  |
| compass | oui | oui |  |
| clock | oui | oui |  |
| map | non | **non** | sugar_cane |
| furnace | oui | oui |  |
| blast_furnace | oui | oui |  |
| smoker | oui | oui |  |
| chest | oui | oui |  |
| barrel | oui | oui |  |
| ladder | oui | oui |  |
| oak_door | oui | oui |  |
| oak_fence | oui | oui |  |
| oak_stairs | oui | oui |  |
| oak_slab | oui | oui |  |
| torch | oui | oui |  |
| lantern | oui | oui |  |
| bread | non | oui | recursion |
| cake | non | **non** | recursion |
| golden_apple | non | **non** | apple |
| glass | non | **non** |  |
| glass_pane | oui | oui |  |
| bookshelf | non | **non** | sugar_cane |
| enchanting_table | non | oui | obsidian |
| anvil | oui | oui |  |
| hopper | oui | oui |  |
| rail | oui | oui |  |
| minecart | oui | oui |  |
| boat | (pas dans mc.json) | | |
| oak_boat | oui | oui |  |
| stone_bricks | oui | oui |  |
| campfire | oui | oui |  |
| composter | oui | oui |  |
| crafting_table | oui | oui |  |
| paper | non | oui | sugar_cane |
| book | non | **non** | sugar_cane |
| bowl | oui | oui |  |
| mushroom_stew | non | **non** | brown_mushroom |
| lead | non | oui | string |
| painting | oui | oui |  |
| item_frame | oui | oui |  |
| armor_stand | oui | oui |  |
| brewing_stand | non | oui | blaze_rod |
| cauldron | oui | oui |  |
| iron_bars | oui | oui |  |
| iron_door | oui | oui |  |
| redstone_torch | oui | oui |  |
| lever | oui | oui |  |
| piston | oui | oui |  |
| tnt | non | **non** | red_sand |
| leather_chestplate | oui | oui |  |
| white_wool | oui | **non** |  |
| chain | (pas dans mc.json) | | |

## Verbes

Catalogue DSL : 79 verbes. Implémentés sim : 79, exécuteur : 79.

| verbe | sim | exécuteur | occurrences | part |
|---|---|---|---|---|
| craft | ✓ | ✓ | 214,913 | 28.3% |
| mine | ✓ | ✓ | 148,908 | 19.6% |
| place | ✓ | ✓ | 104,021 | 13.7% |
| smelt | ✓ | ✓ | 52,882 | 7.0% |
| explore | ✓ | ✓ | 16,744 | 2.2% |
| strip_mine | ✓ | ✓ | 13,017 | 1.7% |
| fight | ✓ | ✓ | 12,459 | 1.6% |
| use | ✓ | ✓ | 8,184 | 1.1% |
| descend | ✓ | ✓ | 7,765 | 1.0% |
| trade | ✓ | ✓ | 5,208 | 0.7% |
| eat | ✓ | ✓ | 4,294 | 0.6% |
| ascend | ✓ | ✓ | 3,947 | 0.5% |
| plant | ✓ | ✓ | 3,572 | 0.5% |
| flee | ✓ | ✓ | 3,336 | 0.4% |
| branch_mine | ✓ | ✓ | 3,143 | 0.4% |
| goto | ✓ | ✓ | 3,117 | 0.4% |
| store | ✓ | ✓ | 2,360 | 0.3% |
| give | ✓ | ✓ | 2,288 | 0.3% |
| breed | ✓ | ✓ | 2,189 | 0.3% |
| shoot | ✓ | ✓ | 2,122 | 0.3% |
| build | ✓ | ✓ | 2,041 | 0.3% |
| wait | ✓ | ✓ | 1,619 | 0.2% |
| harvest | ✓ | ✓ | 1,383 | 0.2% |
| follow | ✓ | ✓ | 1,361 | 0.2% |
| look | ✓ | ✓ | 1,020 | 0.1% |
| brew | ✓ | ✓ | 956 | 0.1% |
| enchant | ✓ | ✓ | 920 | 0.1% |
| tame | ✓ | ✓ | 781 | 0.1% |
| shear | ✓ | ✓ | 760 | 0.1% |
| take | ✓ | ✓ | 753 | 0.1% |
| attack | ✓ | ✓ | 709 | 0.1% |
| whisper | ✓ | ✓ | 682 | 0.1% |
| feed | ✓ | ✓ | 638 | 0.1% |
| come_to | ✓ | ✓ | 617 | 0.1% |
| lead | ✓ | ✓ | 612 | 0.1% |
| avoid | ✓ | ✓ | 593 | 0.1% |
| wander | ✓ | ✓ | 564 | 0.1% |
| extinguish | ✓ | ✓ | 540 | 0.1% |
| milk | ✓ | ✓ | 500 | 0.1% |
| retreat | ✓ | ✓ | 425 | 0.1% |
| stonecut | ✓ | ✓ | 420 | 0.1% |
| sleep | ✓ | ✓ | 328 | 0.0% |
| shield | ✓ | ✓ | 260 | 0.0% |
| water_bucket_save | ✓ | ✓ | 260 | 0.0% |
| smith | ✓ | ✓ | 240 | 0.0% |
| bonemeal | ✓ | ✓ | 240 | 0.0% |
| repair | ✓ | ✓ | 180 | 0.0% |
| drop | ✓ | ✓ | 160 | 0.0% |
| bridge | ✓ | ✓ | 80 | 0.0% |
| smoke | ✓ | ✓ | 80 | 0.0% |
| equip_best | ✓ | ✓ | 80 | 0.0% |
| collect | ✓ | ✓ | 60 | 0.0% |
| blast | ✓ | ✓ | 60 | 0.0% |
| set_spawn | ✓ | ✓ | 60 | 0.0% |
| pillar_up | ✓ | ✓ | 40 | 0.0% |
| swim_up | ✓ | ✓ | 40 | 0.0% |
| toss_junk | ✓ | ✓ | 40 | 0.0% |
| equip | ✓ | ✓ | 30 | 0.0% |
| dig | ✓ | ✓ | 20 | 0.0% |
| break | ✓ | ✓ | 20 | 0.0% |
| fish | ✓ | ✓ | 20 | 0.0% |
| sort | ✓ | ✓ | 20 | 0.0% |
| chop | ✓ | ✓ | 0 | 0.0% |
| say | ✓ | ✓ | 0 | 0.0% |
| stop | ✓ | ✓ | 0 | 0.0% |
| recall | ✓ | ✓ | 0 | 0.0% |
| find | ✓ | ✓ | 0 | 0.0% |
| recipe | ✓ | ✓ | 0 | 0.0% |
| scan | ✓ | ✓ | 0 | 0.0% |
| materials | ✓ | ✓ | 0 | 0.0% |
| path_cost | ✓ | ✓ | 0 | 0.0% |
| note | ✓ | ✓ | 0 | 0.0% |
| mark | ✓ | ✓ | 0 | 0.0% |
| forget | ✓ | ✓ | 0 | 0.0% |
| keep | ✓ | ✓ | 0 | 0.0% |
| save_routine | ✓ | ✓ | 0 | 0.0% |
| project | ✓ | ✓ | 0 | 0.0% |
| milestone | ✓ | ✓ | 0 | 0.0% |
| task | ✓ | ✓ | 0 | 0.0% |

## Première action des épisodes

| verbe | épisodes | part |
|---|---|---|
| seq | 23,398 | 30.4% |
| mine | 19,274 | 25.1% |
| trade | 3,815 | 5.0% |
| craft | 3,479 | 4.5% |
| fight | 2,015 | 2.6% |
| give | 1,805 | 2.3% |
| explore | 1,738 | 2.3% |
| use | 1,495 | 1.9% |
| breed | 1,447 | 1.9% |
| store | 1,350 | 1.8% |
| harvest | 1,123 | 1.5% |
| shoot | 1,110 | 1.4% |
| follow | 1,039 | 1.4% |
| look | 1,020 | 1.3% |
| eat | 949 | 1.2% |

## Obsession du bois

- `chop` = 0.0% des verbes, 0.0% des premières actions
- `chop` alors qu'il a déjà ≥4 bûches/planches : **0 / 0** (0%)
- Actions juste après un échec : 41,457 — même action répétée : 0 (0%) — bascule vers `chop` : 0 (0%)

## Dialogue

- Tours qui suivent un message joueur : 81,152 — avec réponse (`<say>`) : 33,425 (41%)
- Messages joueur distincts : 15,783 / 81,166
- `<say>` distincts : 10,823 / 95,653
- Épisodes avec message mais **aucune action ni parole** : 545
  - fam_life_social_v1.jsonl life_social/say_named : « <chat Chloe> reponds moi direct stp: attends moi »
  - fam_life_social_v1.jsonl life_social/say_named : « <chat Yanis> reponds a mon message avec le coffre est pret »
  - fam_life_social_v1.jsonl life_social/say_named : « <chat xX_Dark_Xx> ecris moi viens voir »
  - fam_life_social_v1.jsonl life_social/say_named : « <chat Matteo> ping moi avec je suis a la base »
  - fam_life_social_v1.jsonl life_social/say_named : « <chat xX_Dark_Xx> att j'ai pas vu, renvoie moi merci pour le coup de main »
  - fam_life_social_v1.jsonl life_social/say_named : « <chat Zoe> ecris moi a tout de suite »
  - fam_life_social_v1.jsonl life_social/say_named : « <chat Bubu> tu m'ecris ca vite fait: c'est bon pour moi »
  - fam_life_social_v1.jsonl life_social/say_named : « <chat xX_Dark_Xx> ecris moi le coffre est pret »

Messages joueur les plus fréquents :

- 1,603 × « ca avance ? »
- 1,585 × « tu as fait quoi pour l instant ? »
- 1,535 × « t as fini ? »
- 1,533 × « t en es ou ? »
- 1,522 × « ca donne quoi ? »
- 1,512 × « il te reste quoi ? »
- 1,502 × « t es a quelle etape ? »
- 805 × « fais toi du stuff en fer »
- 765 × « monte en fer stp »
- 762 × « passe au fer »
- 662 × « prepare une expedition »
- 646 × « on part en exploration, prepare le stuff »
- 638 × « prepare toi pour une grosse mine »
- 564 × « prepare tes outils en pierre »
- 537 × « fais une session de minage »

## Pensées

- `<think>` : 541,139, distinctes : 68,046 (13%)

Les plus fréquentes :

- 12,080 × « bon je fabrique »
- 12,050 × « go craft »
- 11,847 × « jai tout ce quil faut, je craft »
- 3,583 × « bloqué, je fais autrement »
- 3,534 × « pas de chemin, je tente autrement »
- 3,502 × « ca passe pas, autre plan »
- 3,117 × « trouve rien ici, je vais voir ailleurs »
- 3,091 × « rien par ici, je bouge »
- 3,018 × « y en a pas autour, je cherche plus loin »
- 2,905 × « pas de place pour poser, je creuse un peu »
- 2,764 × « trop serré ici, je fais de la place »
- 2,709 × « 1 buches et je pourrai continuer »
- 2,627 × « pas assez de buches (0/1) »
- 2,596 × « jai 0 buches, il en faut 1, je vais en chercher »
- 2,345 × « je vais chercher du fer »
- 2,294 × « il me manque du fer »
- 2,287 × « jai pas assez, faut du fer »
- 2,214 × « bon ca marche pas comme ca »
- 2,208 × « rate, je fais autrement »
- 2,183 × « dabord du fer »

## Résultats d'actions

| résultat | n |
|---|---|
| ok | 363,276 |
| failed/no_path | 10,993 |
| failed/no_target_known | 9,130 |
| failed/invalid | 5,736 |
| partial/unreachable | 3,433 |
| partial/tool_too_weak | 2,948 |
| failed/unreachable | 2,864 |
| interrupted/interrupted | 2,832 |
| interrupted/danger | 2,680 |
| partial/no_path | 1,947 |
| failed/tool_too_weak | 1,882 |
| partial/missing_items | 1,589 |
| failed/missing_items | 1,150 |
| partial/no_target_known | 754 |
| failed/died | 100 |
| failed/danger | 87 |
| failed/missing_tool | 43 |
| partial/danger | 20 |
| partial/missing_tool | 4 |
| partial/timeout | 1 |

## Situations (part des épisodes)

| situation | épisodes | part |
|---|---|---|
| nuit/crépuscule | 11,538 | 14.5% |
| hostile visible | 5,284 | 6.7% |
| faim (food<=8) | 3,786 | 4.8% |
| avec chat joueur | 68,128 | 85.9% |
| sans aucun chat | 11,195 | 14.1% |
| au moins un échec | 15,441 | 19.5% |
| interrompu | 3,708 | 4.7% |
| mort | 17 | 0.0% |

## Longueur (nombre d'actions par épisode)

| actions | épisodes |
|---|---|
| 0-4 | 54,200 |
| 5-9 | 12,119 |
| 10-14 | 5,995 |
| 15-19 | 3,139 |
| 20-24 | 1,806 |
| 25-29 | 952 |
| 30-34 | 456 |
| 35-39 | 237 |
| 40-44 | 140 |
| 45-49 | 78 |
| 50+ | 201 |

## Familles / sous-types

| famille/type | épisodes |
|---|---|
| long/order | 11,533 |
| get/- | 10,320 |
| long/auto | 7,068 |
| ?/- | 2,344 |
| long/list | 2,155 |
| combat/- | 1,365 |
| fail_fix/tool_weak | 1,359 |
| get_danger/- | 1,253 |
| multi/- | 1,157 |
| life_social/give_player | 1,134 |
| life_farm/till_plant | 830 |
| storage/store_filter | 717 |
| fail_fix/missing_mats | 657 |
| life_village/trade | 625 |
| life_animals/breed | 614 |
| life_village/trade_auto | 606 |
| life/till_plant | 600 |
| life_village/trade_specific | 599 |
| life_village/trade_buy | 583 |
| life_farm/expand_field | 582 |
| life_social/conflict | 581 |
| life_social/look_player | 566 |
| danger_seen/order | 544 |
| life_social/follow | 540 |
| life_tools/target_flees | 537 |
| life_social/whisper_player | 536 |
| life_social/avoid_mob | 533 |
| life_social/attack_order | 524 |
| life_tools/shoot_craft_bow | 509 |
| life_tools/shoot_craft_arrows | 503 |
| life/follow | 499 |
| life_social/say_named | 497 |
| life_tools/shoot | 493 |
| life_farm/plant_no_hoe | 489 |
| life_village/trade_sell | 485 |
| life_village/trade_search | 484 |
| life_village/trade_gather | 460 |
| storage/take | 433 |
| social/goto_mark | 428 |
| life_village/trade_english | 417 |
| build/hut | 410 |
| life_social/retreat_mob | 405 |
| reactive/creeper_build | 381 |
| life_social/mine_stop | 380 |
| social/give_have | 374 |
| social/come | 360 |
| build/tower | 359 |
| life_social/wait_player | 337 |
| social/give_get | 330 |
| life_stations/brew_multi | 328 |
| tactics/look | 326 |
| fail_fix/no_chest | 318 |
| survival/hunt | 315 |
| life_animals/herd | 291 |
| life_animals/dog_follow | 290 |
| life_animals/feed_wait | 286 |
| life_farm/no_water | 280 |
| life_social/mood_event | 280 |
| life_animals/lead_no_ingredients | 274 |
| life_animals/feed_baby | 272 |
| life_animals/lead_craft | 271 |
| life_animals/lead | 261 |
| life_tools/bucket_fill | 260 |
| life_tools/bucket_pour | 260 |
| life_tools/lava_detour | 260 |
| life_tools/water_bucket_save | 260 |
| life_tools/lava_scoop | 260 |
| life_tools/extinguish_water | 260 |
| life_tools/extinguish_bucket | 260 |
| life_tools/shield | 260 |
| life_tools/ignite_fire | 260 |
| life_tools/bucket_cycle | 260 |
| survival/hungry_chest | 246 |
| life_animals/breed_harvest | 243 |
| survival/heal | 241 |
| life_animals/wool_bed | 240 |
| life_animals/shear | 240 |
| life_animals/rabbit_breed | 240 |
| life_animals/tame | 240 |
| life_animals/shear_craft | 240 |
| life_animals/milk | 240 |
| life_animals/milk_craft | 240 |
| life_village/trade_refuse | 240 |
| life_village/trade_price | 240 |
| life_village/trade_emeralds | 240 |
| life_village/trade_chain | 240 |
| life_animals/food_recover | 237 |
| life_animals/protect_tamed | 231 |
| reactive/wave_2mobs | 229 |
| life_animals/mixed_pen | 222 |
| build/wall | 212 |
| life_village/trade_mine | 209 |
| refs/goto_ref | 201 |
| build/platform | 197 |
| storage/store_keep | 194 |
| life_farm/seedless | 190 |
| refs/give_ref | 186 |
| tactics/whisper | 166 |
| chat_mid/counter | 164 |
| refs/chest_ref | 160 |
| memory/note_recall_promise | 160 |
| refs/mine_ref | 154 |
| life_stations/enchant | 140 |
| life_stations/enchant_choose | 140 |
| life_stations/enchant_low | 140 |
| traps/exact_give | 137 |
| survival/hungry | 130 |
| reflex_fast/intuitive_short | 125 |
| life_stations/stonecut | 120 |
| life_stations/enchant_no_table | 120 |
| life_stations/stonecut_no_cutter | 120 |
| life/enchant_low | 120 |
| life/enchant | 120 |
| life/stonecut | 120 |
| hunger_solo/hunt | 119 |
| traps/en_slang | 112 |
| life_stations/brew | 100 |
| life_stations/brew_no_stand | 100 |
| life/brew | 100 |
| hunger_solo/has_food | 100 |
| meta_q/recipe | 100 |
| life_farm/immature_crop | 80 |
| life_farm/harvest | 80 |
| life_farm/replant_only | 80 |
| life_farm/bonemeal | 80 |
| life_farm/partial_harvest | 80 |
| life_stations/smith_no_table | 80 |
| life_stations/smith | 80 |
| life/feed_baby | 80 |
| life/harvest | 80 |
| life/shoot | 80 |
| life/lead | 80 |
| life/bonemeal | 80 |
| life/smith | 80 |
| life/breed | 80 |
| reflex_fast/hurt_eat_fast | 80 |
| surprise_adapt/chest_short_surprise | 80 |
| surprise_adapt/mine_short_surprise | 80 |
| survival/night_wool | 80 |
| survival/night_bed | 80 |
| utility/drop | 80 |
| survival/home | 80 |
| utility/smoke | 80 |
| utility/bridge | 80 |
| session/- | 75 |
| life_farm/berries | 66 |
| life_farm/mushrooms | 64 |
| danger_seen/solo | 64 |
| life_farm/pumpkin_melon | 63 |
| life_stations/stonecut_chain | 60 |
| life/repair | 60 |
| traps/distractor_chest | 60 |
| surprise_adapt/hurt_surprise | 60 |
| chat_mid/impossible | 60 |
| chat_mid/vague | 60 |
| chat_mid/self_q | 60 |
| chat_mid/count | 60 |
| chat_mid/stop | 60 |
| reactive/night_adapt | 60 |
| utility/set_spawn | 60 |
| utility/collect | 60 |
| tactics/attack | 60 |
| meta_q/path_cost | 60 |
| utility/blast | 60 |
| tactics/avoid | 60 |
| utility/equip_best | 60 |
| reflex_fast/creeper_fast | 59 |
| chat_mid/between | 59 |
| chat_mid/greet_other | 56 |
| chat_mid/what_doing | 55 |
| chat_mid/inv_list | 55 |
| refs/fight_ref | 51 |
| reflex_fast/skeleton_fast | 43 |
| life_farm/hungry_bread | 40 |
| life_farm/harvest_bread | 40 |
| life_stations/repair_no_anvil | 40 |
| life_stations/repair_self | 40 |
| life_stations/repair | 40 |
| life/breed_harvest | 40 |
| storage/make_chest | 40 |
| storage/store_all | 40 |
| survival/surface | 29 |
| life_farm/cane | 20 |
| life_stations/brew_missing | 20 |
| life_stations/enchant_no_lapis | 20 |
| life_stations/smith_missing | 20 |
| life/tame | 20 |
| life/bucket | 20 |
| life/extinguish | 20 |
| life/milk | 20 |
| life/trade | 20 |
| life/harvest_bread | 20 |
| life/shear_craft | 20 |
| life/shear | 20 |
| life/cane | 20 |
| reflex_fast/drown_fast | 20 |
| traps/noop_refuse | 20 |
| reflex_fast/pit_fast | 20 |
| traps/clean_stop | 20 |
| memory/note_recall_fact | 20 |
| reactive/inv_full_adapt | 20 |
| utility/swim_up | 20 |
| utility/break | 20 |
| social/mark | 20 |
| storage/junk | 20 |
| tactics/retreat | 20 |
| meta_q/note | 20 |
| meta_q/scan | 20 |
| utility/dig | 20 |
| meta_q/forget | 20 |
| meta_q/task | 20 |
| meta_q/routine | 20 |
| tactics/repeat_chop | 20 |
| utility/fish | 20 |
| social/ask_count | 20 |
| social/ask_state | 20 |
| tactics/if_combat | 20 |
| social/ask_pos | 20 |
| utility/sort | 20 |
| utility/pillar_up | 20 |
| night/- | 12 |
