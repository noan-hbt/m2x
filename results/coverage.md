# Audit de couverture des données M2X

Fichiers : 14 — épisodes : **42,750** — tours : **355,567**

| fichier | épisodes |
|---|---|
| expert_v1.jsonl | 4,590 |
| fam_chat_luna.jsonl | 200 |
| fam_p1_v1.jsonl | 5,794 |
| fam_p2_v1.jsonl | 2,931 |
| fam_p3_v1.jsonl | 6,567 |
| fam_reactive_v1.jsonl | 1,865 |
| fam_v2.jsonl | 4,779 |
| fam_v3.jsonl | 14,381 |
| her_v1.jsonl | 374 |
| her_v2.jsonl | 674 |
| nights_v1.jsonl | 48 |
| sample_v1.jsonl | 287 |
| sessions_v1.jsonl | 200 |
| sessions_v2_mood.jsonl | 60 |

## Recettes

- Objets fabricables dans mc.json : **886**
- Planifiables par l'Expert depuis un inventaire vide : **326** (37%)
- Fabriqués au moins une fois dans les données : **22** (22 distincts parmi les recettes)
- Fondus dans les données : {'raw_iron': 4112, 'cobblestone': 457, 'sand': 275, 'porkchop': 61, 'raw_copper': 52, 'mutton': 51, 'beef': 48, 'raw_gold': 48, 'chicken': 41, 'oak_log': 6, 'birch_log': 3, 'spruce_log': 1}
- Planifiables mais jamais vus : **307**

Ressources de base qui bloquent le plus de recettes (aucune source dans `expert.SOURCES`/`SMELT`) :

| ressource manquante | recettes bloquées |
|---|---|
| recursion | 176 |
| quartz | 28 |
| honeycomb | 27 |
| terracotta | 20 |
| gravel | 16 |
| tuff | 13 |
| exposed_copper | 12 |
| oxidized_copper | 12 |
| weathered_copper | 12 |
| rabbit_hide | 11 |
| moss_block | 10 |
| prismarine_shard | 9 |
| string | 8 |
| dandelion | 8 |
| ink_sac | 7 |
| brick | 7 |
| nether_brick | 6 |
| mud | 6 |
| beetroot | 5 |
| sugar_cane | 5 |
| resin_brick | 5 |
| red_sand | 5 |
| end_stone | 5 |
| nether_wart | 5 |
| feather | 4 |
| cocoa_beans | 4 |
| pitcher_plant | 4 |
| soul_sand | 4 |
| gunpowder | 4 |
| stripped_acacia_log | 3 |

Recettes importantes en survie :

| objet | planifiable | vu dans les données | bloqué par |
|---|---|---|---|
| bucket | oui | oui |  |
| shield | oui | oui |  |
| bed | (pas dans mc.json) | | |
| white_bed | non | oui | recursion |
| iron_pickaxe | oui | oui |  |
| iron_sword | oui | oui |  |
| iron_axe | oui | **non** |  |
| iron_helmet | oui | **non** |  |
| iron_chestplate | oui | oui |  |
| iron_leggings | oui | **non** |  |
| iron_boots | oui | **non** |  |
| diamond_pickaxe | oui | **non** |  |
| diamond_sword | oui | **non** |  |
| bow | non | **non** | string |
| arrow | non | **non** | feather |
| fishing_rod | non | **non** | string |
| shears | oui | **non** |  |
| flint_and_steel | non | **non** | flint |
| compass | non | **non** | recursion |
| clock | non | **non** | recursion |
| map | non | **non** | sugar_cane |
| furnace | oui | oui |  |
| blast_furnace | oui | **non** |  |
| smoker | oui | **non** |  |
| chest | oui | oui |  |
| barrel | oui | **non** |  |
| ladder | oui | **non** |  |
| oak_door | oui | **non** |  |
| oak_fence | oui | **non** |  |
| oak_stairs | oui | **non** |  |
| oak_slab | oui | **non** |  |
| torch | oui | oui |  |
| lantern | oui | **non** |  |
| bread | non | **non** | recursion |
| cake | non | **non** | recursion |
| golden_apple | non | **non** | apple |
| glass | non | **non** |  |
| glass_pane | oui | **non** |  |
| bookshelf | non | **non** | rabbit_hide |
| enchanting_table | non | **non** | obsidian |
| anvil | oui | **non** |  |
| hopper | oui | **non** |  |
| rail | oui | **non** |  |
| minecart | oui | **non** |  |
| boat | (pas dans mc.json) | | |
| oak_boat | oui | **non** |  |
| stone_bricks | oui | oui |  |
| campfire | oui | **non** |  |
| composter | oui | **non** |  |
| crafting_table | oui | oui |  |
| paper | non | **non** | sugar_cane |
| book | non | **non** | rabbit_hide |
| bowl | oui | **non** |  |
| mushroom_stew | non | **non** | brown_mushroom |
| lead | non | **non** | string |
| painting | non | **non** | recursion |
| item_frame | non | **non** | rabbit_hide |
| armor_stand | oui | **non** |  |
| brewing_stand | non | **non** | blaze_rod |
| cauldron | oui | **non** |  |
| iron_bars | oui | **non** |  |
| iron_door | oui | **non** |  |
| redstone_torch | non | **non** | recursion |
| lever | oui | **non** |  |
| piston | non | **non** | recursion |
| tnt | non | **non** | gunpowder |
| leather_chestplate | non | **non** | rabbit_hide |
| white_wool | non | **non** | recursion |
| chain | (pas dans mc.json) | | |

## Verbes

Catalogue DSL : 79 verbes. Implémentés sim : 59, exécuteur : 59.

| verbe | sim | exécuteur | occurrences | part |
|---|---|---|---|---|
| mine | ✓ | ✓ | 57,023 | 14.6% |
| craft | ✓ | ✓ | 55,667 | 14.3% |
| explore | ✓ | ✓ | 51,496 | 13.2% |
| chop | ✓ | ✓ | 34,658 | 8.9% |
| place | ✓ | ✓ | 21,383 | 5.5% |
| goto | ✓ | ✓ | 18,090 | 4.6% |
| flee | ✓ | ✓ | 14,087 | 3.6% |
| wander | ✓ | ✓ | 12,799 | 3.3% |
| fight | ✓ | ✓ | 11,855 | 3.0% |
| ascend | ✓ | ✓ | 11,198 | 2.9% |
| eat | ✓ | ✓ | 9,815 | 2.5% |
| store | ✓ | ✓ | 9,381 | 2.4% |
| strip_mine | ✓ | ✓ | 9,274 | 2.4% |
| descend | ✓ | ✓ | 9,087 | 2.3% |
| wait | ✓ | ✓ | 5,477 | 1.4% |
| branch_mine | ✓ | ✓ | 4,863 | 1.2% |
| build | ✓ | ✓ | 4,620 | 1.2% |
| smelt | ✓ | ✓ | 4,542 | 1.2% |
| sleep | ✓ | ✓ | 2,430 | 0.6% |
| take | ✓ | ✓ | 2,300 | 0.6% |
| give | ✓ | ✓ | 1,884 | 0.5% |
| come_to | ✓ | ✓ | 846 | 0.2% |
| toss_junk | ✓ | ✓ | 819 | 0.2% |
| swim_up | ✓ | ✓ | 506 | 0.1% |
| follow | ✓ | ✓ | 436 | 0.1% |
| drop | ✓ | ✓ | 422 | 0.1% |
| pillar_up | ✓ | ✓ | 364 | 0.1% |
| equip | ✓ | ✓ | 282 | 0.1% |
| equip_best | ✓ | ✓ | 271 | 0.1% |
| avoid | ✓ | ✓ | 233 | 0.1% |
| retreat | ✓ | ✓ | 225 | 0.1% |
| break | ✓ | ✓ | 211 | 0.1% |
| look | ✓ | ✓ | 208 | 0.1% |
| attack | ✓ | ✓ | 207 | 0.1% |
| smoke | ✓ | ✓ | 193 | 0.0% |
| sort | ✓ | ✓ | 191 | 0.0% |
| fish | ✓ | ✓ | 184 | 0.0% |
| set_spawn | ✓ | ✓ | 178 | 0.0% |
| dig | ✓ | ✓ | 176 | 0.0% |
| collect | ✓ | ✓ | 168 | 0.0% |
| blast | ✓ | ✓ | 162 | 0.0% |
| bridge | ✓ | ✓ | 116 | 0.0% |
| whisper | ✓ | ✓ | 100 | 0.0% |
| harvest | ✗ | ✗ | 0 | 0.0% |
| shear | ✗ | ✗ | 0 | 0.0% |
| milk | ✗ | ✗ | 0 | 0.0% |
| enchant | ✗ | ✗ | 0 | 0.0% |
| repair | ✗ | ✗ | 0 | 0.0% |
| brew | ✗ | ✗ | 0 | 0.0% |
| stonecut | ✗ | ✗ | 0 | 0.0% |
| smith | ✗ | ✗ | 0 | 0.0% |
| trade | ✗ | ✗ | 0 | 0.0% |
| use | ✗ | ✗ | 0 | 0.0% |
| shoot | ✗ | ✗ | 0 | 0.0% |
| shield | ✗ | ✗ | 0 | 0.0% |
| water_bucket_save | ✗ | ✗ | 0 | 0.0% |
| extinguish | ✗ | ✗ | 0 | 0.0% |
| plant | ✗ | ✗ | 0 | 0.0% |
| bonemeal | ✗ | ✗ | 0 | 0.0% |
| breed | ✗ | ✗ | 0 | 0.0% |
| lead | ✗ | ✗ | 0 | 0.0% |
| tame | ✗ | ✗ | 0 | 0.0% |
| feed | ✗ | ✗ | 0 | 0.0% |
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
| mine | 7,999 | 20.3% |
| chop | 5,514 | 14.0% |
| seq | 4,791 | 12.2% |
| fight | 2,692 | 6.8% |
| craft | 2,247 | 5.7% |
| store | 1,866 | 4.7% |
| build | 1,802 | 4.6% |
| eat | 1,743 | 4.4% |
| take | 1,290 | 3.3% |
| give | 973 | 2.5% |
| explore | 970 | 2.5% |
| toss_junk | 819 | 2.1% |
| come_to | 661 | 1.7% |
| goto | 584 | 1.5% |
| swim_up | 506 | 1.3% |

## Obsession du bois

- `chop` = 8.9% des verbes, 14.0% des premières actions
- `chop` alors qu'il a déjà ≥4 bûches/planches : **9,486 / 34,658** (27%)
- Actions juste après un échec : 76,503 — même action répétée : 2,522 (3%) — bascule vers `chop` : 1,254 (2%)

## Dialogue

- Tours qui suivent un message joueur : 46,228 — avec réponse (`<say>`) : 13,383 (29%)
- Messages joueur distincts : 6,716 / 46,444
- `<say>` distincts : 5,640 / 31,536
- Épisodes avec message mais **aucune action ni parole** : 488
  - fam_chat_luna.jsonl free_chat/silence_multi : « <chat Ambre> t as vu la base de Lou, le toit est trop beau »
  - fam_chat_luna.jsonl free_chat/silence_multi : « <chat Hugo> t as fini de creuser le tunnel ? »
  - fam_chat_luna.jsonl free_chat/silence_multi : « <chat Raph> Mila tu viens explorer la jungle avec moi »
  - fam_chat_luna.jsonl free_chat/silence_multi : « <chat Bubu> hugo tu viens miner avec moi ? »
  - fam_chat_luna.jsonl free_chat/silence_multi : « <chat Jade> emma tu viens voir ma nouvelle ferme ? »
  - fam_chat_luna.jsonl free_chat/silence_multi : « <chat Lou> raph tu viens miner avec moi »
  - fam_chat_luna.jsonl free_chat/silence_multi : « <chat pepito> yanis on va miner après ? »
  - fam_chat_luna.jsonl free_chat/silence_multi : « <chat Sacha> jade, tu viens explorer la grotte ? »

Messages joueur les plus fréquents :

- 668 × « coupe du bois »
- 496 × « fais de la cobble »
- 487 × « ramene des buches »
- 478 × « mine de la pierre »
- 474 × « cherche du charbon »
- 234 × « mine de la cobble »
- 226 × « ramene de la pierre »
- 196 × « ramene des buches stp »
- 176 × « degage le petit tas de terre devant toi stp »
- 164 × « mets la cobble dans le coffre de la base »
- 161 × « depose ta cobble dans le coffre stp »
- 157 × « va ranger ta pierre au coffre »
- 142 × « attention derriere toi »
- 140 × « fais 4 sticks et oublie pas de me filer 4 torches apres »
- 138 × « craft un coffre et range tes trucs »

## Pensées

- `<think>` : 349,473, distinctes : 6,278 (2%)

Les plus fréquentes :

- 2,809 × « jarrive pas a rentrer tout droit, je contourne »
- 1,775 × « pas de chemin, je tente autrement »
- 1,722 × « ca passe pas, autre plan »
- 1,523 × « le passage bloque, je vais faire le tour »
- 1,519 × « je peux pas rentrer tout droit, je passe ailleurs »
- 1,457 × « bloque, je fais autrement »
- 1,440 × « y en a pas autour, je cherche plus loin »
- 1,413 × « jarrive pas a passer tout droit, je fais le tour »
- 1,406 × « trouve rien ici, je vais voir ailleurs »
- 1,396 × « rien par ici, je bouge »
- 1,393 × « go craft »
- 1,375 × « ca rentre pas en ligne droite, je contourne »
- 1,375 × « jpeux pas rentrer direct, je passe par le cote »
- 1,356 × « direct ca passe pas, je cherche un autre chemin »
- 1,355 × « ca passe pas tout droit, je prends un detour »
- 1,343 × « jarrive pas a rentrer comme ca, je contourne »
- 1,221 × « bon je fabrique »
- 1,202 × « jai tout ce quil faut, je craft »
- 1,183 × « bon cest regle, je reprends »
- 1,180 × « je rentre a la base »

## Résultats d'actions

| résultat | n |
|---|---|
| ok | 215,972 |
| failed/no_path | 36,199 |
| failed/no_target_known | 18,205 |
| interrupted/interrupted | 9,538 |
| failed/unreachable | 8,989 |
| interrupted/danger | 6,884 |
| partial/unreachable | 6,874 |
| failed/died | 1,518 |
| failed/tool_too_weak | 1,155 |
| failed/invalid | 1,095 |
| partial/no_path | 832 |
| failed/missing_items | 760 |
| partial/missing_items | 605 |
| partial/no_target_known | 478 |
| failed/danger | 206 |
| partial/tool_too_weak | 180 |
| partial/danger | 64 |
| failed/missing_tool | 28 |
| partial/timeout | 19 |
| partial/missing_tool | 4 |

## Situations (part des épisodes)

| situation | épisodes | part |
|---|---|---|
| nuit/crépuscule | 8,053 | 18.8% |
| hostile visible | 7,145 | 16.7% |
| faim (food<=8) | 2,584 | 6.0% |
| avec chat joueur | 35,941 | 84.1% |
| sans aucun chat | 6,809 | 15.9% |
| au moins un échec | 4,331 | 10.1% |
| interrompu | 5,359 | 12.5% |
| mort | 0 | 0.0% |

## Longueur (nombre d'actions par épisode)

| actions | épisodes |
|---|---|
| 0-4 | 37,966 |
| 5-9 | 4,121 |
| 10-14 | 200 |
| 15-19 | 71 |
| 20-24 | 18 |
| 25-29 | 20 |
| 30-34 | 13 |
| 35-39 | 9 |
| 40-44 | 4 |
| 45-49 | 6 |
| 50+ | 322 |

## Familles / sous-types

| famille/type | épisodes |
|---|---|
| get/- | 4,590 |
| combat/- | 2,100 |
| build/hut | 1,498 |
| multi/- | 1,464 |
| get_danger/- | 1,407 |
| ?/- | 1,048 |
| fail_fix/tool_weak | 985 |
| danger_seen/order | 857 |
| hunger_solo/has_food | 707 |
| build/tower | 646 |
| build/wall | 606 |
| build/platform | 605 |
| memory/note_recall_fact | 542 |
| reactive/night_adapt | 512 |
| storage/store_filter | 507 |
| storage/take | 503 |
| reactive/inv_full_adapt | 492 |
| fail_fix/no_chest | 482 |
| reactive/wave_2mobs | 465 |
| fail_fix/missing_mats | 460 |
| danger_seen/solo | 443 |
| refs/fight_ref | 424 |
| chat_mid/stop | 419 |
| refs/mine_ref | 414 |
| traps/en_slang | 411 |
| survival/night_bed | 408 |
| traps/clean_stop | 406 |
| survival/hungry | 405 |
| storage/make_chest | 403 |
| social/give_have | 399 |
| reactive/creeper_build | 396 |
| refs/give_ref | 395 |
| traps/noop_refuse | 386 |
| traps/distractor_chest | 386 |
| refs/chest_ref | 382 |
| social/give_get | 377 |
| refs/goto_ref | 374 |
| traps/exact_give | 361 |
| reflex_fast/intuitive_short | 358 |
| reflex_fast/hurt_eat_fast | 349 |
| storage/store_keep | 336 |
| storage/store_all | 335 |
| reflex_fast/drown_fast | 328 |
| storage/junk | 327 |
| reflex_fast/skeleton_fast | 326 |
| social/goto_mark | 319 |
| surprise_adapt/hurt_surprise | 314 |
| surprise_adapt/chest_short_surprise | 308 |
| social/ask_count | 307 |
| social/come | 284 |
| survival/home | 281 |
| survival/hungry_chest | 279 |
| surprise_adapt/mine_short_surprise | 274 |
| survival/heal | 270 |
| memory/note_recall_promise | 269 |
| survival/surface | 268 |
| social/mark | 265 |
| session/- | 260 |
| reflex_fast/pit_fast | 258 |
| survival/hunt | 252 |
| tactics/if_combat | 241 |
| social/ask_state | 238 |
| reflex_fast/creeper_fast | 236 |
| chat_mid/self_q | 234 |
| chat_mid/impossible | 233 |
| tactics/avoid | 233 |
| hunger_solo/hunt | 231 |
| chat_mid/vague | 229 |
| chat_mid/between | 228 |
| chat_mid/what_doing | 227 |
| chat_mid/count | 226 |
| tactics/retreat | 225 |
| meta_q/forget | 221 |
| meta_q/task | 219 |
| meta_q/recipe | 218 |
| meta_q/routine | 216 |
| chat_mid/inv_list | 213 |
| meta_q/note | 212 |
| tactics/whisper | 211 |
| utility/break | 211 |
| meta_q/path_cost | 210 |
| tactics/repeat_chop | 208 |
| tactics/look | 208 |
| tactics/attack | 207 |
| meta_q/scan | 206 |
| chat_mid/greet_other | 202 |
| utility/smoke | 193 |
| chat_mid/counter | 191 |
| utility/sort | 191 |
| utility/drop | 188 |
| utility/equip_best | 185 |
| utility/fish | 184 |
| utility/set_spawn | 178 |
| utility/swim_up | 178 |
| utility/dig | 176 |
| utility/collect | 168 |
| utility/blast | 162 |
| social/ask_pos | 158 |
| survival/night_wool | 153 |
| utility/bridge | 116 |
| utility/pillar_up | 106 |
| night/- | 48 |
| free_chat/banter | 20 |
| free_chat/identity | 20 |
| free_chat/emotions | 20 |
| free_chat/taste_build | 20 |
| free_chat/plans_coop | 20 |
| free_chat/provocation | 20 |
| free_chat/silence_multi | 20 |
| free_chat/morning_recap | 20 |
| free_chat/limits | 20 |
| free_chat/english | 20 |
