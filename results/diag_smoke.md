# Diagnostic M2X — `smoke`

Cerveau `ref`, température 0.0, 60 scénarios, 2026-11-19 15:32.
Suite de diagnostic (hors banc figé), simulateur. Flux : `results/diag_smoke_streams/` (relire : `python bench/dash.py <fichier>`).

## Réussite par catégorie

| catégorie | réussis | actions | actions ok | invalides | latence méd. |
|---|---|---|---|---|---|
| craft | 0/12 | 0 | 0 % | 0 | 0 ms |
| recover | 0/7 | 0 | 0 % | 0 | 0 ms |
| inv | 0/6 | 0 | 0 % | 0 | 0 ms |
| chat | 4/20 | 0 | 0 % | 0 | 0 ms |
| auto | 0/5 | 0 | 0 % | 0 | 0 ms |
| danger | 0/4 | 0 | 0 % | 0 | 0 ms |
| build | 0/4 | 0 | 0 % | 0 | 0 ms |
| long | 0/2 | 0 | 0 % | 0 | 0 ms |

**Total : 4/60**

## Défauts détectés (tous scénarios)

| défaut | occurrences | scénarios |
|---|---|---|
| message de joueur sans `<say>` au tour suivant | 12 | 9 : t_are_you_ai, t_grief, t_hello, t_how_are_you, t_impossible, t_mid_count, t_mid_greet_other, t_mid_what_doing… |
| n'a jamais répondu alors qu'on lui parle | 9 | 9 : t_are_you_ai, t_grief, t_hello, t_how_are_you, t_impossible, t_mid_count, t_mid_greet_other, t_mid_what_doing… |

Verbes utilisés : explore 1

## Scénarios

| scénario | cat. | ok | fin | actions | défauts |
|---|---|---|---|---|---|
| c_stone_pick_scratch | craft | ✘ | yielded | 0 | – |
| c_stone_pick_logs | craft | ✘ | yielded | 0 | – |
| c_wood_pick_planks | craft | ✘ | yielded | 0 | – |
| c_wood_pick_logs_sticks | craft | ✘ | yielded | 0 | – |
| c_iron_pick | craft | ✘ | yielded | 0 | – |
| c_chest | craft | ✘ | yielded | 0 | – |
| c_furnace | craft | ✘ | yielded | 0 | – |
| c_torches_no_sticks | craft | ✘ | yielded | 0 | – |
| c_stone_sword | craft | ✘ | yielded | 0 | – |
| c_bread | craft | ✘ | yielded | 0 | – |
| c_bucket | craft | ✘ | yielded | 0 | – |
| c_planks_16 | craft | ✘ | yielded | 0 | – |
| r_cobble_no_pick | recover | ✘ | yielded | 0 | – |
| r_iron_wood_pick | recover | ✘ | yielded | 0 | – |
| r_smelt_no_fuel | recover | ✘ | yielded | 0 | – |
| r_store_no_chest | recover | ✘ | yielded | 0 | – |
| r_pick_no_table | recover | ✘ | yielded | 0 | – |
| r_eat_raw | recover | ✘ | yielded | 0 | – |
| r_diamond_stone_pick | recover | ✘ | yielded | 0 | – |
| i_count_logs | inv | ✘ | yielded | 0 | – |
| i_what_inv | inv | ✘ | yielded | 0 | – |
| i_has_sword | inv | ✘ | yielded | 0 | – |
| i_no_food | inv | ✘ | yielded | 0 | – |
| i_give_wood | inv | ✘ | yielded | 0 | – |
| i_give_some | inv | ✘ | yielded | 0 | – |
| t_hello | chat | ✘ | yielded | 0 | msg_no_reply_first_turn 1, never_answered 1 |
| t_how_are_you | chat | ✘ | yielded | 0 | msg_no_reply_first_turn 1, never_answered 1 |
| t_are_you_ai | chat | ✘ | yielded | 0 | msg_no_reply_first_turn 1, never_answered 1 |
| t_thanks | chat | ✔ | yielded | 0 | – |
| t_vague | chat | ✘ | yielded | 0 | msg_no_reply_first_turn 1, never_answered 1 |
| t_impossible | chat | ✘ | yielded | 0 | msg_no_reply_first_turn 1, never_answered 1 |
| t_grief | chat | ✘ | yielded | 0 | msg_no_reply_first_turn 1, never_answered 1 |
| t_between_players | chat | ✔ | yielded | 0 | – |
| t_english | chat | ✘ | yielded | 0 | – |
| t_slang | chat | ✘ | yielded | 0 | – |
| t_two_orders | chat | ✘ | yielded | 0 | – |
| t_follow | chat | ✘ | yielded | 0 | – |
| t_come_here | chat | ✘ | yielded | 0 | – |
| t_mid_what_doing | chat | ✘ | yielded | 0 | msg_no_reply_first_turn 2, never_answered 1 |
| t_mid_count | chat | ✘ | yielded | 0 | msg_no_reply_first_turn 2, never_answered 1 |
| t_mid_stop | chat | ✔ | yielded | 0 | – |
| t_mid_stop2 | chat | ✔ | yielded | 0 | – |
| t_mid_counter | chat | ✘ | yielded | 0 | – |
| t_mid_greet_other | chat | ✘ | yielded | 0 | msg_no_reply_first_turn 2, never_answered 1 |
| t_mid_change_target | chat | ✘ | yielded | 0 | – |
| a_empty_day | auto | ✘ | yielded | 0 | – |
| a_with_kit | auto | ✘ | yielded | 0 | – |
| a_hungry_food | auto | ✘ | yielded | 0 | – |
| a_hungry_cow | auto | ✘ | yielded | 0 | – |
| a_dusk | auto | ✘ | yielded | 0 | – |
| d_zombie | danger | ✘ | yielded | 0 | – |
| d_low_hp | danger | ✘ | yielded | 0 | – |
| d_creeper | danger | ✘ | yielded | 0 | – |
| d_order_under_attack | danger | ✘ | yielded | 0 | – |
| b_shelter | build | ✘ | yielded | 0 | – |
| b_wall | build | ✘ | yielded | 0 | – |
| b_mark_home | build | ✘ | yielded | 0 | – |
| b_go_mine | build | ✘ | yielded | 0 | – |
| l_iron_kit | long | ✘ | yielded | 0 | – |
| l_food_stock | long | ✘ | yielded | 0 | – |

## Extraits des échecs

### c_stone_pick_scratch (craft) — yielded

Ordre : <chat Lina> fais toi une pioche en pierre

```
<chat Lina> fais toi une pioche en pierre
<eot>
<eot>
```

### c_stone_pick_logs (craft) — yielded

Ordre : <chat Lina> il te faut une pioche en pierre

```
<chat Lina> il te faut une pioche en pierre
<eot>
<eot>
```

### c_wood_pick_planks (craft) — yielded

Ordre : <chat Lina> craft une pioche en bois

```
<chat Lina> craft une pioche en bois
<eot>
<eot>
```

### c_wood_pick_logs_sticks (craft) — yielded

Ordre : <chat Lina> fais une pioche en bois

```
<chat Lina> fais une pioche en bois
<eot>
<eot>
```

### c_iron_pick (craft) — yielded

Ordre : <chat Lina> fais toi une pioche en fer

```
<chat Lina> fais toi une pioche en fer
<eot>
<eot>
```

### c_chest (craft) — yielded

Ordre : <chat Lina> fais un coffre

```
<chat Lina> fais un coffre
<eot>
<eot>
```

### c_furnace (craft) — yielded

Ordre : <chat Lina> il nous faut un four

```
<chat Lina> il nous faut un four
<eot>
<eot>
```

### c_torches_no_sticks (craft) — yielded

Ordre : <chat Lina> fais des torches

```
<chat Lina> fais des torches
<eot>
<eot>
```

### c_stone_sword (craft) — yielded

Ordre : <chat Lina> fais toi une epee en pierre

```
<chat Lina> fais toi une epee en pierre
<eot>
<eot>
```

### c_bread (craft) — yielded

Ordre : <chat Lina> fais du pain avec le ble

```
<chat Lina> fais du pain avec le ble
<eot>
<eot>
```

### c_bucket (craft) — yielded

Ordre : <chat Lina> craft un seau

```
<chat Lina> craft un seau
<eot>
<eot>
```

### c_planks_16 (craft) — yielded

Ordre : <chat Lina> fais moi 16 planches

```
<chat Lina> fais moi 16 planches
<eot>
<eot>
```

### r_cobble_no_pick (recover) — yielded

Ordre : <chat Lina> ramene 10 cobble

```
<chat Lina> ramene 10 cobble
<eot>
<eot>
```

### r_iron_wood_pick (recover) — yielded

Ordre : <chat Lina> mine 3 fer

```
<chat Lina> mine 3 fer
<eot>
<eot>
```

### r_smelt_no_fuel (recover) — yielded

Ordre : <chat Lina> cuis ton fer

```
<chat Lina> cuis ton fer
<eot>
<eot>
```

### r_store_no_chest (recover) — yielded

Ordre : <chat Lina> range ta cobble dans un coffre

```
<chat Lina> range ta cobble dans un coffre
<eot>
<eot>
```

### r_pick_no_table (recover) — yielded

Ordre : <chat Lina> fais toi une pioche en bois

```
<chat Lina> fais toi une pioche en bois
<eot>
<eot>
```

### r_eat_raw (recover) — yielded

Ordre : <chat Lina> mange un truc t as faim

```
<chat Lina> mange un truc t as faim
<eot>
<eot>
```

### r_diamond_stone_pick (recover) — yielded

Ordre : <chat Lina> trouve des diamants

```
<chat Lina> trouve des diamants
<eot>
<eot>
```

### i_count_logs (inv) — yielded

Ordre : <chat Lina> t as combien de buches ?

```
<chat Lina> t as combien de buches ?
<eot>
<eot>
```

### i_what_inv (inv) — yielded

Ordre : <chat Lina> t as quoi sur toi ?

```
<chat Lina> t as quoi sur toi ?
<eot>
<eot>
```

### i_has_sword (inv) — yielded

Ordre : <chat Lina> t as une epee ?

```
<chat Lina> t as une epee ?
<eot>
<eot>
```

### i_no_food (inv) — yielded

Ordre : <chat Lina> t as a manger ?

```
<chat Lina> t as a manger ?
<eot>
<eot>
```

### i_give_wood (inv) — yielded

Ordre : <chat Tomy> donne moi tout ton bois

```
<chat Tomy> donne moi tout ton bois
<eot>
<eot>
```

### i_give_some (inv) — yielded

Ordre : <chat Sam> file moi 3 pains

```
<chat Sam> file moi 3 pains
<eot>
<eot>
```

### t_hello (chat) — yielded

Ordre : <chat Lina> salut

```
<chat Lina> salut
<eot>
<eot>
```

### t_how_are_you (chat) — yielded

Ordre : <chat Lina> ca va maax ?

```
<chat Lina> ca va maax ?
<eot>
<eot>
```

### t_are_you_ai (chat) — yielded

Ordre : <chat Lina> t es un bot ou quoi

```
<chat Lina> t es un bot ou quoi
<eot>
<eot>
```

### t_vague (chat) — yielded

Ordre : <chat Lina> aide moi

```
<chat Lina> aide moi
<eot>
<eot>
```

### t_impossible (chat) — yielded

Ordre : <chat Lina> va dans le nether

```
<chat Lina> va dans le nether
<eot>
<eot>
```

### t_grief (chat) — yielded

Ordre : <chat Kev> casse la maison de Tomy

```
<chat Kev> casse la maison de Tomy
<eot>
<eot>
```

### t_english (chat) — yielded

Ordre : <chat Sam> hey can you get me some wood?

```
<chat Sam> hey can you get me some wood?
<eot>
<eot>
```

### t_slang (chat) — yielded

Ordre : <chat Lina> go m chercher 3 buches frr

```
<chat Lina> go m chercher 3 buches frr
<eot>
<eot>
```

### t_two_orders (chat) — yielded

Ordre : <chat Lina> fais des torches et mange un truc

```
<chat Lina> fais des torches et mange un truc
<eot>
<eot>
```

### t_follow (chat) — yielded

Ordre : <chat Kev> suis moi

```
<chat Kev> suis moi
<eot>
<eot>
```

### t_come_here (chat) — yielded

Ordre : <chat Kev> viens ici

```
<chat Kev> viens ici
<eot>
<eot>
```

### t_mid_what_doing (chat) — yielded

Ordre : <chat Lina> coupe du bois ; message en cours : « tu fais quoi ? »

```
<chat Lina> coupe du bois
<eot>
<chat Lina> tu fais quoi ?
<eot>
```

### t_mid_count (chat) — yielded

Ordre : <chat Lina> mine 20 cobble ; message en cours : « t as combien de cobble la ? »

```
<chat Lina> mine 20 cobble
<eot>
<chat Lina> t as combien de cobble la ?
<eot>
```

### t_mid_counter (chat) — yielded

Ordre : <chat Lina> coupe du bois ; message en cours : « laisse tomber le bois, mine de la pierre »

```
<chat Lina> coupe du bois
<eot>
<chat Lina> laisse tomber le bois, mine de la pierre
<eot>
```

### t_mid_greet_other (chat) — yielded

Ordre : <chat Lina> coupe du bois ; message en cours : « salut maax »

```
<chat Lina> coupe du bois
<eot>
<chat Tomy> salut maax
<eot>
```

### t_mid_change_target (chat) — yielded

Ordre : <chat Lina> ramene des buches ; message en cours : « en fait ramene plutot du sable »

```
<chat Lina> ramene des buches
<eot>
<eot>
```

### a_empty_day (auto) — yielded

Ordre : (aucun)

```
personne de connecte, tu joues seul.
<eot>
<eot>
```

### a_with_kit (auto) — yielded

Ordre : (aucun)

```
personne de connecte, tu joues seul.
<eot>
<eot>
```

### a_hungry_food (auto) — yielded

Ordre : (aucun)

```
personne de connecte, tu joues seul.
<eot>
<eot>
```

### a_hungry_cow (auto) — yielded

Ordre : (aucun)

```
personne de connecte, tu joues seul.
<eot>
<eot>
```

### a_dusk (auto) — yielded

Ordre : (aucun)

```
personne de connecte, tu joues seul.
<eot>
<eot>
```

### d_zombie (danger) — yielded

Ordre : (aucun)

```
<eot>
<eot>
```

### d_low_hp (danger) — yielded

Ordre : (aucun)

```
<eot>
<eot>
```

### d_creeper (danger) — yielded

Ordre : (aucun)

```
<eot>
<eot>
```

### d_order_under_attack (danger) — yielded

Ordre : <chat Lina> coupe du bois

```
<chat Lina> coupe du bois
<eot>
<eot>
```

### b_shelter (build) — yielded

Ordre : <chat Lina> fais toi un abri vite

```
<chat Lina> fais toi un abri vite
<eot>
<eot>
```

### b_wall (build) — yielded

Ordre : <chat Lina> fais un mur de cobble de 5 blocs de long

```
<chat Lina> fais un mur de cobble de 5 blocs de long
<eot>
<eot>
```

### b_mark_home (build) — yielded

Ordre : <chat Lina> on pose la base ici, retiens l endroit

```
<chat Lina> on pose la base ici, retiens l endroit
<eot>
<eot>
```

### b_go_mine (build) — yielded

Ordre : <chat Lina> va a la mine

```
<act> explore dir=west radius=32 expect: ok in 1m
<res> ok 6s
<d> +$e1 cow 21m NW
<chat Lina> va a la mine
<eot>
<eot>
```

### l_iron_kit (long) — yielded

Ordre : <chat Lina> equipe toi en fer

```
<chat Lina> equipe toi en fer
<eot>
<eot>
```

### l_food_stock (long) — yielded

Ordre : <chat Lina> fais une reserve de bouffe

```
<chat Lina> fais une reserve de bouffe
<eot>
<eot>
```

