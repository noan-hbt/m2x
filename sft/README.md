# Constructeur du jeu SFT (v0, 2026-11-19, Claude)

`sft/build.py` transforme les lots du moteur de données en **un jeu d'entraînement mélangé en tokens**, masqué
(perte seulement sur ce que le modèle écrit), avec les étiquettes de la tête de réveil, découpé train/val.
Stdlib seulement (aucune dépendance), rapide (~0,5 s pour 6 000 échantillons).

## Lancer
```
sim/.venv/Scripts/python sft/build.py stats                         # lots trouvés, rejets, parts visées
sim/.venv/Scripts/python sft/build.py build --out data/sft/v0       # [--tokens 50e6] [--config sft/mix.json]
sim/.venv/Scripts/python sft/build.py show data/sft/v0/train.jsonl 3 # cibles entre [[ ]], réveil entre { }
sim/.venv/Scripts/python sft/build.py calibrate                     # caractères/token par source (tokenizer K2)
sim/.venv/Scripts/python sft/test_build.py                          # 8 tests
```
Sortie (`data/sft/`, non versionné) : `train.jsonl`, `val.jsonl`, `manifest.json` (plan du mélange, parts par
famille, comptes et poids de classe du réveil), `report.md`.

## Entrées (`sft/mix.json`)
| source | `kind` | chemin | produit par |
|---|---|---|---|
| `session` | long | `data/gen/sessions_*.jsonl` | `datagen/sessions.py` (Gemini) |
| `night` | long | `data/gen/nights_*.jsonl` | `datagen/director.py` |
| `families` | short | `data/gen/fam_*.jsonl` | `datagen/gen.py --family all` |
| `get` | short | `data/gen/expert_*.jsonl` | `datagen/gen.py` (v0) |
| `her` | short | `data/gen/her_*.jsonl` | `datagen/her.py` |
| `wake` | wake | `data/wake/wake_*.jsonl` | `heads/wake/label.py` |
| `knowledge`, `general` | text | `data/know/`, `data/general/` (`{"text": …}`) | à faire (connaissances, rejeu K2) |

`kind` : `short` = `stream` ; `long` = `windows` (une fenêtre = un échantillon) ; `wake` = `lines` + `labels` ;
`text` = texte brut, perte partout. Une source sans fichier est ignorée et les parts sont renormalisées.

## Échantillon
`{id, src, family, seed, key, text, targets: [[début, fin]…], wake: [[pos, y]…], tok, tok_tgt[, part, cut]}`
- **Cibles** = lignes `<think>`/`<act>`/`<q>`/`<meta>`/`<say…>`/`<eot>` des tours, avec leur saut de ligne.
  Pas cibles : lignes du code (`<obs>`, `<res>`, `<d>`, `<ev>`, `<chat>`, `<world>`), `<act>` de fond imposés par le
  scénario (`pre_do`, jamais suivis de `<eot>`), et dans une fenêtre compactée les lignes rejouées avant la
  nouvelle `<obs>` (déjà apprises dans la fenêtre précédente).
- **Réveil** : position (caractère) de la fin de la ligne du code étiquetée, `y` ∈ {none, think, act, say}.
  À l'entraînement : état interne du dernier token de cette ligne → tête de réveil, perte pondérée par
  `manifest.wake_class_weights` (inverse de la fréquence, plafonné à 10).
- **Tokens** = caractères / ratio de la source (`sft/token_ratio.json`, mesuré avec le tokenizer K2 via
  `llama-tokenize.exe` : 2,28-2,61 car./token). Le vrai vocabulaire n'existe qu'après la chirurgie (actions
  ~3-8 tokens) : seules les **parts** comptent ; recalibrer après la chirurgie.

## Filtres (dans l'ordre)
1. `ok` faux, nuit/session `broken` → écartés ; JSON illisible compté.
2. **Banc figé** : graine 900000-999999, pseudo Lina/Tomy/Sam/Kev, ordre identique (normalisé) à un ordre du banc.
3. `<res> invalid` dans le texte → écarté (les données doivent être à 0 invalide).
4. **Boucles** : même `<act>` qui reçoit le même `<res>` sans gain d'objet plus de 3 fois de suite (`loop_max`) →
   l'échantillon est **coupé** au début du 2e tour de la série (l'état bloqué est vu une fois, les répétitions ne
   sont pas apprises) ; écarté s'il reste < 200 caractères de cibles. Les répétitions qui rapportent
   (`mine stone n=16` → `+cobblestone 16`) ne comptent pas.
5. Doublons exacts (texte identique) ; trop long (> `max_seq_tokens`, 16 384).
6. Val = 2 % **par (source, graine)** : toutes les fenêtres d'une même nuit du même côté.
7. `key_cap` : aucune tâche (ex. HER `diamond -> iron_pickaxe`) au-delà de cette part des tokens de sa source.

## Mélange v0 (proposé, à valider par l'utilisateur)
Parts des tokens : session 20, night 8 (**groupe long plafonné à 28 %**), families 30, get 10, her 3, wake 9,
knowledge 5, general 15. Une source trop petite est répétée au plus `max_repeat` (2) fois ; sans `--tokens`, le
total est le plus grand atteignable dans cette limite (sinon le rapport donne le manque par source = ce qu'il faut
générer en plus).

## Mesure sur petits lots (2026-11-19, graines 70000-74005)
`data/sftsrc/` (get 400, familles 600, HER 600, 6 nuits de 4 h, 6 sessions) + `data/wake/wake_v0.jsonl` :
train 1 175 échantillons / 711k tokens, val 128 / 55k. Cibles : 30 % (familles) à 59 % (longs).
**Boucles** : sessions 27/50 fenêtres écartées + 5 coupées (`build maison`/`build sol` → `ok 0s` sans rien poser,
des dizaines de fois) ; nuits 1/32 écartée + 7 coupées ; familles et get 0. → signalé à Gemini.

## Limites / suite
- Pas de `<sys>` en tête des échantillons (les flux n'en ont pas) : décider le `<sys>` court du modèle entraîné et
  l'ajouter partout (masqué) avant la vraie construction.
- Les étiquettes de la tête critique (`turns` des nuits/sessions : progrès sur 10 min) ne sont pas encore
  attachées aux positions des fenêtres.
- Pensées/répliques encore gabarits (peu de diversité) → professeurs plus tard.
- Sources `knowledge` et `general` à produire.
