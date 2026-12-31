# DSL M2X v3 — fiche de référence

Source unique avec `catalog.json` (verbes, types, métriques, segments) et `names.json` (identifiants valides de
`minecraft-data` 1.21.11 + tags du serveur vanilla, copié de `localai/spec/names.json`, version 7).

Implémentations :
- `parse.py` (référence, utilisée par le moteur de données, l'entraînement et le service) ;
- `parse.js` (utilisée par l'exécuteur mineflayer) ;
- `fmt.py` : AST → texte canonique (le moteur de données génère des AST et les écrit avec `fmt`) ;
- `gbnf.py` : grammaire llama.cpp générée depuis le catalogue **et la fiche courante** ;
- `golden/*.jsonl` : tests de référence, passés par les deux analyseurs (`test_golden.py`, `test_golden.js`).

Inspiré du DSL v2 de localai (`spec/dsl.md`). Différences principales :
1. références à la fiche `$b3`, `$e1`, `$c2` ;
2. un `expect` obligatoire sur chaque `<act>` ;
3. projets, jalons et tâches persistants ;
4. plans de construction (`blueprint`) composés de primitives ;
5. mémoire (`recall`, `find`, `mark`) ;
6. le flux continu (segments) remplace les tours question/réponse ;
7. **aucun déclencheur écrit par le modèle**. La réactivité vient de la tête de réveil ; `until(...)` reste une
   condition d'arrêt de l'action en cours, pas une règle permanente ;
8. supprimés : `achieve`, l'outil `plan` (planificateur exact) et `uses`. Le savoir-faire doit être appris, pas
   délégué. Le planificateur exact sert seulement à produire des données.

---

## 1. Le flux

Un seul contexte vivant, découpé en **segments**. Chaque balise de segment sera un token spécial unique.

### 1.1 Segments écrits par le code
| Segment | Forme | Rôle |
|---|---|---|
| `<sys>` … `</sys>` | plusieurs lignes | persona + rappel du format |
| `<world>` … `</world>` | plusieurs lignes | résumé du monde, projets, notes (reconstruit à chaque compaction) |
| `<obs>` … `</obs>` | plusieurs lignes | fiche complète (§6). Renumérote les références |
| `<d>` | une ligne | changement du monde : `<d> +$e4 zombie 9m NW ; night ; hp 14` |
| `<res>` | une ligne | résultat d'une action ou d'une requête (§7) |
| `<chat NOM>` | une ligne | message d'un joueur : `<chat ZeiK_0> tu peux me filer du fer` |
| `<ev>` | une ligne | événement : `<ev> hurt 3 by #skeleton`, `<ev> surprise have(raw_iron)>=+3`, `<ev> died lava` |
| `<mood E I>` | une ligne | humeur courante : `<mood disgusted 0.8>` (§1.4) |

### 1.2 Segments écrits par le modèle
| Segment | Forme | Bloque ? | Rôle |
|---|---|---|---|
| `<think>` | texte libre, une ligne, court | non | réflexion courte |
| `<act>` | `STMT expect: COND, … in DUR` | **remplace l'action en cours** | action dans le monde |
| `<q>` | un appel de requête (§2.6) | non, le résultat revient en `<res q>` | chercher une information |
| `<meta>` | un énoncé méta (§2.7) | non | projets, notes, lieux, routines, plans |
| `<say>` | texte libre | non | chat public |
| `<say @NOM>` | texte libre | non | message privé (`/msg`) |
| `<eot>` | — | — | fin du tour : le modèle rend la main |

Un tour (déclenché par la tête de réveil) :
```
turn := think{0,2} (meta | say){0,4} (act | q)? eot
```
Après un `<q>`, le code ajoute `<res q> …` et relance le modèle sans attendre la tête de réveil.

Exemple :
```
<d> +$e4 zombie 9m NW ; night
<think> zombie proche et jai que 6 pv, je rentre
<act> goto @home until(dist(@home)<2) expect: hp>=~-2, dist(@home)<3 in 25s
<say> bon jrentre il fait nuit
<eot>
<res> ok 18s
```

### 1.3 Ce que le code s'interdit
Le code ne garde que la sécurité vitale (noyade, lave, chute dans le vide), et l'annonce par un `<ev> reflex …`.
Aucune autre règle de comportement : ni fuite automatique, ni repas automatique.

### 1.4 Humeur
`<mood E I>` avec `E` parmi `neutral surprised happy hyped proud annoyed frustrated disgusted worried bored amused`
et `I` dans [0, 1] avec 1 décimale. Écrit seulement quand l'émotion change ou que l'intensité varie de 0,3 ou plus.

---

## 2. Énoncés

### 2.1 Lexique
| Token | Motif | Exemples |
|---|---|---|
| NAME | `[a-z_][a-z0-9_]*` | `iron_ore`, `north` |
| TAG | `tag:[a-z0-9_/]+` | `tag:logs`, `tag:planks` |
| REF | `$[bec][0-9]+` | `$b3` (bloc), `$e1` (entité), `$c2` (coffre connu) |
| PLACE | `@[a-z0-9_]+` | `@home`, `@mine_1` |
| ENTITY | `#[a-z_][a-z0-9_]*` ou `#player.NOM` | `#zombie` (le plus proche), `#player.ZeiK_0` |
| INT / FLOAT | `-?\d+` / `-?\d+\.\d+` | `3`, `-40`, `2.5` |
| DUR | `\d+(s\|m\|h)` | `30s`, `2m` |
| REL | `~` ou `~-?\d+` (dans une position seulement) | `~`, `~-1` |
| STRING | `"..."` avec `\"` et `\\` | `"salle des coffres"` |
| ponctuation | `( ) [ ] { } , ; = & \| ! < <= > >= == != +` | |

Les noms sont les identifiants du jeu en minuscules, sans `minecraft:`. `tag:X` = n'importe quel membre du tag
vanilla X. Les espaces séparent les tokens et sont ignorés sinon.

### 2.2 Grammaire
```
stmt     := call [until]
          | "seq[" stmt (";" stmt)* "]" [until]
          | "if(" cond ")" stmt ["else" stmt]
          | "repeat(" INT ")" stmt
          | "routine" NAME
call     := VERB arg*                         # positionnels d'abord, puis clé=valeur
arg      := value | NAME "=" value
until    := "until(" cond ")"                 # arrête l'énoncé (résultat ok) dès que cond devient vraie
value    := NAME | TAG | REF | PLACE | ENTITY | INT | FLOAT | DUR | STRING | pos | box | list
pos      := "(" coord "," coord "," coord ")" # coord = INT ou REL (relatif au bloc des pieds)
box      := "(" pos "," pos ")"               # pavé inclusif
list     := "[" value ("," value)* "]"
```
- Mots-clés valables sur tout verbe d'action : `timeout=DUR`, `max=INT`.
- `else` se rattache au `if` le plus proche.
- `if`, `repeat`, `routine` et `seq` ne s'écrivent que dans un `<act>` ou dans le corps d'une routine.

### 2.3 Références à la fiche
- `$bN` = N-ième bloc listé dans la dernière fiche `<obs>` (section BLOCS), `$eN` = N-ième entité (ENTITÉS),
  `$cN` = N-ième coffre connu (COFFRES). Numérotation à partir de 0.
- Une fiche `<obs>` renumérote tout. Entre deux fiches, les `<d>` ajoutent de nouveaux numéros à la suite
  (`+$e4`) et retirent ceux qui disparaissent (`-$e2`) : les autres restent stables.
- L'analyseur reçoit le contexte (nombre de références valides) et refuse `$b70` si la fiche n'en a que 12.
  La grammaire GBNF ne propose que les références qui existent.
- Plafonds : `$b0..$b63`, `$e0..$e31`, `$c0..$c63`.

### 2.4 Types d'arguments
| Type | Accepte |
|---|---|
| `item` | identifiant d'objet, `tag:` d'objet |
| `block` | identifiant de bloc, `tag:` de bloc |
| `blockref` | `block` ou `$b` |
| `mob` | type de créature (`zombie`), ou `entity` |
| `entity` | `#type`, `#player.NOM`, `$e` |
| `chest` | `$c`, `$b` (coffre visible), `@lieu`, position |
| `target` | position, `@lieu`, `#entité`, référence, `front`/`below`/`above`, identifiant ou tag de bloc/objet/créature (le plus proche connu) |
| `pos` / `box` / `posset` | position ; pavé ; position, liste de positions, pavé, `front`, `below` ou `above` |
| `dir` | `north south east west up down` |
| `int`, `num`, `duration`, `text` | entier ; nombre ; durée ; chaîne |
| `query` | chaîne ou nom simple |
| `name` | nouvel identifiant `[a-z0-9_]` |
| `item_list` | `item` ou `[item, …]` |
| `cond` | condition (§3) |
| `stmt` | énoncé (prend le reste de la ligne) |
| `enum` | une des valeurs listées dans le catalogue |

### 2.5 Verbes d'action (`<act>`)
Liste complète, arguments et documentation : `catalog.json`. Familles :
- **déplacement** : `goto follow flee explore descend ascend pillar_up bridge swim_up look wander enter_portal` ;
- **récolte** : `mine chop strip_mine branch_mine dig break collect harvest fish shear milk` ;
- **fabrication** : `craft smelt blast smoke enchant repair brew stonecut smith trade barter` ;
- **monde** : `place use throw build` ;
- **combat et survie** : `attack fight shoot shield retreat avoid eat sleep equip_best set_spawn water_bucket_save extinguish` ;
- **inventaire** : `equip drop store take sort toss_junk keep` ;
- **ferme** : `plant bonemeal breed lead tame feed` ;
- **social** : `say whisper give come_to` ;
- **méta** : `wait stop`.

`pillar` (sauter en posant un bloc) du v2 s'appelle maintenant `pillar_up`, pour libérer `pillar` pour les plans.
`say` et `whisper` existent aussi comme verbes pour être utilisés dans une séquence
(`seq[craft iron_pickaxe; say "fini"]`). Hors séquence, on préfère le segment `<say>`.

### 2.6 Requêtes (`<q>`)
Instantanées, sans effet sur le monde. Le résultat revient en `<res q>`.
| Requête | Résultat |
|---|---|
| `recall QUERY [n=]` | souvenirs pertinents (tête mémoire + base long terme) |
| `find ITEM [in=chests\|world\|any] [n=]` | coffres ou endroits connus qui contiennent / ont cet objet |
| `recipe ITEM` | recettes (comme le livre de recettes du jeu) |
| `scan [radius=] [filter=]` | blocs et entités visibles autour |
| `materials NAME` | matériaux d'un plan de construction, ce qui manque |
| `path_cost TARGET` | distance, temps estimé, obstacles |

### 2.7 Énoncés méta (`<meta>`)
| Énoncé | Effet |
|---|---|
| `note TEXT [key=NAME]` | ligne de mémoire long terme |
| `mark NAME [at=TARGET]` | retient un lieu `@NAME` (ici par défaut) |
| `forget NAME` | efface une note, un lieu, une routine ou un plan |
| `project new NAME goal=TEXT` / `project focus NAME` / `project done NAME` / `project drop NAME reason=TEXT` | pile de projets persistante |
| `milestone add NAME TEXT [project=NAME] [done_when=COND]` / `milestone done NAME` | jalons d'un projet (`done_when` vérifié par le code) |
| `task add TEXT [project=NAME]` / `task done INT` | petites tâches libres |
| `save_routine NAME STMT` | routine, lancée avec `routine NAME` |
| `blueprint NAME size=(X,Y,Z) { PRIM ; … }` | plan de construction (§4), lancé avec `build NAME at=… facing=…` |
| `keep ITEM_LIST` | liste des objets à garder (`toss_junk`) |

`done_when` accepte aussi les métriques du monde `stored(item)`, `built(NAME)` et `chests` (§3).

---

## 3. Conditions (`until`, `if`, `expect`, `done_when`)
```
cond   := and ("|" and)*
and    := unary ("&" unary)*
unary  := "!" unary | "(" cond ")" | FLAG | metric CMP number
metric := hp | food | sat | xp | armor | air | y | light | time | free_slots
        | hostile                 # distance au monstre le plus proche (999 si aucun)
        | chests                  # nombre de coffres connus
        | dragon_hp               # PV restants de l'Ender Dragon (0 si absent/vaincu)
        | end_crystals            # nombre de cristaux de l'End encore actifs
        | have "(" item ")"       # nombre dans l'inventaire (tag:X additionne les membres)
        | dist "(" target ")"     # distance en blocs
        | near "(" mob ")"        # nombre de créatures de ce type à 16 blocs ou moins
        | stored "(" item ")"     # nombre dans les coffres connus
        | built "(" NAME ")"      # avancement d'un plan, en % (0 à 100)
CMP    := < | <= | > | >= | == | !=
number := ["+" | "~"] (INT | FLOAT)   # "+N" / "~N" = relatif à la valeur au début de l'énoncé
FLAG   := night | day | rain | thunder | inv_full | idle | in_water | in_lava | on_fire | sky | ok
        | in_overworld | in_nether | in_end | dragon_alive
```
- `have(oak_log)>=+4` : au moins 4 de gagnés. `hp>=~-4` : au plus 4 PV perdus.
- `ok` : l'action s'est terminée avec le résultat `ok` (utile dans `expect`, par exemple pour `say`).
- `sky` : le bot voit le ciel.

## 4. Plans de construction
```
blueprint NAME size=(X,Y,Z) { prim ; prim ; … }
```
- Coordonnées **locales** : origine = coin bas nord-ouest, x vers l'est, y vers le haut, z vers le sud, de `0` à `size-1`.
- `build NAME at=POS [facing=DIR]` pose l'origine en `POS`. `facing` = direction vers laquelle donne la façade
  (le côté z=0 du plan) ; `north` par défaut, les autres directions tournent le plan.
- Les primitives s'appliquent dans l'ordre ; une primitive plus tardive remplace les précédentes.
- Un argument `block` accepte une clé de la palette.

| Primitive | Effet |
|---|---|
| `palette KEY=BLOCK …` | clés d'une lettre `[a-z]` pour la suite (`w=oak_planks g=glass_pane`) |
| `fill BLOCK BOX` | pavé plein |
| `hollow BLOCK BOX` | coque : sol, murs et plafond |
| `clear BOX` | vide (air) |
| `floor BLOCK BOX` | comme `fill`, la boîte doit avoir une seule hauteur |
| `wall BLOCK POS POS h=INT` | mur vertical entre deux points de même hauteur, sur `h` blocs |
| `room BLOCK BOX [floor=BLOCK] [door=DIR] [roof=flat\|gable\|hip\|none]` | pièce : murs, sol, toit et ouverture de porte au milieu du côté `door` |
| `roof STYLE BLOCK BOX [axis=x\|z] [overhang=INT]` | toit `flat`, `gable` ou `hip` posé sur la boîte |
| `pillar BLOCK POS h=INT` | colonne |
| `stairs BLOCK POS POS` | escalier d'un point à l'autre (monte d'un bloc par pas) |
| `window BLOCK BOX` | remplace par le bloc de fenêtre |
| `door BLOCK POS [facing=DIR]` | porte (2 blocs de haut) |
| `layer y=INT [ROW, …]` | grille vue de dessus : une chaîne par rangée z (nord → sud), un caractère par x (ouest → est). Lettre = clé de palette, `.` = air, `_` = ne pas toucher |
| `mirror x\|z` | recopie en miroir tout ce qui précède, autour du milieu du plan sur cet axe |

Exemple :
```
<meta> blueprint cabane size=(7,6,9) { palette w=oak_planks l=oak_log g=glass_pane c=cobblestone s=spruce_stairs ; floor c ((0,0,0),(6,0,8)) ; hollow w ((0,1,0),(6,4,8)) ; pillar l (0,1,0) h=4 ; mirror x ; mirror z ; window g ((2,2,0),(4,3,0)) ; door oak_door (3,1,0) facing=north ; roof gable s ((0,5,0),(6,5,8)) axis=z overhang=1 }
<act> build cabane at=(12,70,-8) facing=south expect: built(cabane)>=100 in 6m
```

## 5. Attente (`expect`) — obligatoire sur chaque `<act>`
```
expect := cond ("," cond)* "in" DUR
```
`expect: have(tag:logs)>=+4, hp>=~-2 in 40s`. Les deltas partent du début de l'action. Le code vérifie à la fin
de l'action ou à l'échéance, puis écrit un `<ev> surprise COND` par condition non tenue. L'écart sert à
entraîner la tête d'imagination et réveille le modèle.

## 6. La fiche `<obs>`
Sections fixes, toujours dans cet ordre (le préfixe stable passe en premier pour le cache) :
```
<obs>
t 1d 14:20 night ; pos (12,70,-8) plains sky ; light 4
body hp 14/20 food 17/20 sat 3 armor 4 air ok ; held stone_pickaxe ; worn -/iron_chestplate/-/-
inv oak_log 6, cobblestone 52, coal 9, raw_iron 4, bread 6, torch 7 ; free 25/36
blocks
$b0 crafting_table 2m E (13,70,-8)
$b1 iron_ore 6m below-N (12,64,-11) x3
$b2 oak_log 9m W (3,71,-6) tree
entities
$e0 zombie 11m NW hp 20
$e1 player ZeiK_0 4m S
chests
$c0 @home 3m "outils, bouffe" 14/27
goal 1 base : salle des coffres ; next milestone coffres_pleins
</obs>
```
- Distances arrondies, direction sur 8 points (`N NE E SE S SW W NW`), plus `below`/`above` si l'écart vertical
  dépasse 3 blocs.
- `xN` = autres blocs identiques collés (filon) ; `tree` = tronc entier.
- Les blocs sont triés par intérêt puis distance, les entités par distance.

## 7. Résultats `<res>`
```
<res> STATUS DURÉE [CAUSE] [| +oak_log 4, -wooden_axe 1] [| hp -3] [| note]
```
- `STATUS` : `ok partial failed interrupted`.
- `CAUSE` (si pas `ok`) : `no_target_known no_path unreachable timeout missing_items missing_tool tool_too_weak
  inventory_full until interrupted danger died invalid server_refused`.
- Requêtes : `<res q> …` (texte libre court produit par le code).
- Énoncé invalide : `<res> invalid 0s | unknown item 'oak_plank' (did you mean oak_planks?)`.

## 8. AST normalisé (JSON)
Énoncés :
```
{"op":"call","verb":"mine","args":{"block":{"name":"iron_ore"},"n":3},"until":COND?}
{"op":"seq","body":[STMT,...],"until":COND?}
{"op":"if","cond":COND,"then":STMT,"else":STMT?}
{"op":"repeat","n":3,"body":STMT}
{"op":"routine","name":"wood"}
{"op":"blueprint","name":"cabane","size":[7,6,9],"body":[PRIM,...]}
```
- `args` est indexé par les noms du catalogue (positionnels et mots-clés fusionnés).
- Une primitive est `{"op":"prim","verb":"wall","args":{...}}`, une palette `{"op":"prim","verb":"palette","args":{"w":{"name":"oak_planks"}}}`.
- Les verbes à sous-commande (`project`, `milestone`, `task`) mettent la sous-commande dans `args.cmd`.

Valeurs :
| Source | JSON |
|---|---|
| NAME | `{"name":"iron_ore"}` |
| TAG | `{"tag":"logs"}` |
| REF | `{"ref":"b","i":3}` |
| PLACE | `{"place":"home"}` |
| ENTITY | `{"entity":"zombie"}`, `{"entity":"player","ref":"ZeiK_0"}` |
| INT / FLOAT | nombre |
| DUR | `{"dur":30}` (secondes) |
| STRING | `{"text":"..."}` |
| pos | `{"pos":[-40,12,88]}`, coordonnées relatives en chaînes : `{"pos":["~","~-1","~2"]}` |
| box | `{"box":[POS,POS]}` |
| list | `{"list":[VALUE,...]}` |

Conditions : `{"or":[..]}`, `{"and":[..]}`, `{"not":C}`, `{"flag":"night"}`,
`{"metric":"have","arg":VALUE,"cmp":">=","value":4,"rel":true}` (`arg` seulement pour les métriques à argument,
`rel` seulement si `+` ou `~`). Attente : `{"conds":[C,...],"within":40}`.

Segments (`parse_segment`) :
```
{"seg":"act","stmt":STMT,"expect":EXPECT}
{"seg":"q","stmt":CALL}            {"seg":"meta","stmt":STMT}
{"seg":"say","text":"...","to":"ZeiK_0"?}   {"seg":"think","text":"..."}   {"seg":"eot"}
```

## 9. Erreurs
`{"ok":false,"error":"<message>","at":<colonne>}`. Les messages sont écrits pour le modèle (ils reviennent en
`<res> invalid`) : ils nomment le token fautif et, pour un identifiant inconnu, proposent les plus proches.

## 10. Contexte de validation
Les deux analyseurs prennent un contexte facultatif :
```
{"refs":{"b":12,"e":3,"c":1}, "places":["home"], "routines":["wood"], "blueprints":["cabane"], "players":["ZeiK_0"]}
```
- Sans contexte, toute référence dans les plafonds est acceptée, et lieux, routines et plans ne sont pas vérifiés.
- Avec contexte, une référence, un lieu, une routine ou un plan inconnu est une erreur. Un plan défini dans le même
  `<meta>` est connu pour la suite.
