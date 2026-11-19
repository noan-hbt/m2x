# Tête de réveil — étiquettes (v0, 2026-11-19)

Étiquettes {`none`, `think`, `act`, `say`} posées sur le **dernier token des lignes écrites par le code**
(`<d>`, `<ev>`, `<res>`, `<chat>`), tirées du simulateur par **contrefactuel**. Remplace la règle codée
`setup interrupts hurt=true hostile=5`, qui n'est plus utilisée sur la trajectoire principale.

## Fichiers
- `label.py` : générateur (épisodes des familles `datagen/` lues sans les modifier + `wake_chat`).
- `chat.py` : famille `wake_chat` — un message arrive pendant une action de fond : ordre/question pour Maax
  (experts sociaux de `datagen/families.py`) ou bavardage entre deux autres joueurs.
- `stats.py FICHIER` : équilibre des étiquettes, par source et par déclencheur.
- `show.py FICHIER [N] [--family F] [--cf]` : flux lisibles avec l'étiquette entre crochets.

## Lancer
```
sim/.venv/Scripts/python heads/wake/label.py --n 5000 --start 60000 --jobs 24 --out data/wake/wake_v0.jsonl
sim/.venv/Scripts/python heads/wake/stats.py data/wake/wake_v0.jsonl
```
(`--family` défaut `get_danger,combat,survival,wake_chat`.) Sortie JSONL non versionnée (`data/wake/`) :
`{task, result, lines, labels}`, `labels[i]` aligné sur `lines[i]` (`null` = pas d'étiquette), avec pour les
points contrefactuels les mesures brutes `A`/`B` (refaire les seuils sans rejouer).

## Méthode
1. **Mode sonde du simulateur** (`setup probe on halt=k at=TICK after=TICK`, désactivé par défaut → banc
   inchangé ; même règle dans `executor/executor.js`, op `probe_log` dans `serve.js`/`client.py`, non testé sur
   serveur). Pendant une action, chaque pas (≤ 1 s) où apparaît une nouvelle ligne est un **point candidat** :
   `<d>` (monstre qui apparaît/disparaît, **monstre observé qui se rapproche sous 16/8/4 m** = `$e3 zombie 6m NW hp 20`,
   PV en baisse seulement, nuit/jour) ou `<ev>` (`hurt`…). Lignes journalisées (`probe_log()`), l'action s'arrête
   (`interrupted`, sans note) au k-ième point ou à l'heure `at`. `after` = la règle hurt/hostile ne joue qu'à partir
   de ce tick (trajectoire principale : jamais).
2. **Rejeu déterministe** : clone du monde avant l'action ; pour le point k on rejoue avec `halt=k` (le RNG est
   dans l'état, même trajectoire).
3. **Contrefactuel** à chaque point, sur H = 45 s de jeu :
   A « rien » = l'action continue (la vieille règle ne peut réagir que 5 s plus tard), puis l'expert continue ;
   B « réveil » = l'expert joue un tour tout de suite (cerveau copié avec `deepcopy`).
   Score = −100·morts + 20·tâche réussie + PV + 0,25·objets (+0,2/s vécue de plus avant la 1re mort si mêmes
   morts) ; réveil si B ≥ A + 4. Type = celui du tour de B ; réactions de danger de `Guard` (fight/flee) = `act`
   **réflexe** : le `<think>` est retiré du tour dans le flux.
4. **Chat pendant une action** : A = l'expert répond après l'action (délai mesuré, 45 s s'il ne répond pas) ;
   réveil si délai > 5 s et l'expert a quelque chose à faire/dire.
5. Lignes de fin d'action (`<res>` et la suite) : type du tour suivant de l'expert (`none` s'il rend la main,
   tour retiré du flux). Lignes `<act>` imposées par le code (`pre_do`) : pas un tour du modèle.

## Mesure (graines 60000-64999, 56 s sur 24 processus)
25 240 étiquettes : none 49 %, think 42 %, act 7 %, say 1 % (14 064 contrefactuelles, 11 176 de fin d'action).
Réveil par déclencheur : chat 56 %, monstre qui se rapproche 29 %, à ≤ 4 m 21 %, `hurt` 11 % (la plupart pendant
un combat déjà en cours), apparition 6 %, disparition 6 %, `gave` 0 %.

## Limites connues
- Les étiquettes valent ce que vaut l'expert : quand la réaction de `Guard` aggrave (ex. combattre une araignée à
  10 PV), « rien » gagne. Améliorer `Guard` (travail de Gemini) améliorera les étiquettes.
- `think` domine via les fins d'action ; « rien » dominera dans de vrais flux longs → rééquilibrer au mélange SFT.
- Pas encore de nuits du directeur (domaine de Gemini : il suffit d'activer `setup probe` et d'utiliser
  `WakeEpisode`), ni de « parler » spontané (exclamations) : à venir avec les professeurs.
- La latence de réaction visée (~200 ms) se mesurera sur le modèle entraîné ; ici le temps est celui du jeu.
