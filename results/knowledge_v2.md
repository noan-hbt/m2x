# Connaissances v2 (piste E, `datagen/DATA_V2.md` §4) — rapport

Date : 2026-11-19 soir. Auteur : Claude. Fichiers de données non versionnés (`data/know/`, `data/ext/`).

## Résumé

| fichier | lignes | langue | source | contenu |
|---|---|---|---|---|
| `data/know/odyssey_v1.jsonl` | __ODY_N__ | anglais | Odyssey filtré (règles + juge K2) | Q/R du wiki utiles en survie Java 1.21 |
| `data/know/mc_knowledge_v2.jsonl` | __V2_N__ | français | `mc.json` + minecraft-data 1.21.11 + faits vérifiés (`datagen/mc_facts.py`) | mobs, animaux, villageois, minerais, outils, lumière, nourriture, enchantements, potions, biomes, mécaniques |
| `data/know/mc_knowledge_v1.jsonl` | 4 842 | français | `mc.json` | recettes, blocs, piles (inchangé) |
| `data/know/mc_guides_v1.jsonl` | 350 | français | Luna | guides de joueur (inchangé) |

__TOKENS__

## 1. Odyssey (`datagen/ext_filter.py`)

Source : `Aiwensile2/Minecraft_QA-pairs_Instruction_Dataset` (CC BY-NC-SA 3.0), `data/ext/odyssey/qa.json`, 390 317 Q/R.

### Étape 1 — règles (`ext_filter.py rules`, ~4 min)

__RULES__

Règles (regex sur question + réponse) : éditions (Bedrock, consoles, Education, Dungeons/Legends/Earth, preview,
beta/alpha…), versions et historique (numéros 1.x, snapshots, « was added/removed », années, bugs), technique (NBT,
JSON, ids, `minecraft:`, commandes, blocs de commande, packs, textures, sons, modèles, F3, tags, poids d'apparition,
créatif/spectateur), méta (développeurs, Mojang, livres/films, succès/trophées, capes, musique, wiki), hors sujet
(mini-jeux, PvP, hébergement, lanceur, OS, progrès « advancements », titres entre guillemets, personnes), mods,
contenus inexistants en Java 1.21 (Education : chimie, bâtons lumineux… ; poissons d'avril), anciens noms de biomes
(avant 1.18), réponses vides/vagues (« as described in the table »), doublons exacts et quasi-doublons (sac de mots
de la question), réponses répétées. Les réponses « TRUE/FALSE » sont normalisées (« Yes./No. », et les affirmations
deviennent « True or false: … »). Domaine attribué par mots-clés (question puis réponse).

Relu : 45 gardés + ~50 jetés par catégorie de règle ; règles trop larges corrigées en cours de route (« used to »,
« elements », « gear », « fletching », « windows », « settings », « RAM », « tags » → « name tag », etc.).

### Étape 2 — juge local (`ext_filter.py judge`)

- K2 de base (`runs/gguf/k2-base-Q4_K_M.gguf` sur le llama-server :8090) avec **LoRA forcées à 0 par requête**
  (champ `lora` de `/v1/chat/completions`, vérifié : probabilités différentes avec/sans) — l'échelle globale des LoRA
  n'a jamais été modifiée (reste `[{"id":0,"scale":1},{"id":1,"scale":0}]`), donc aucune gêne pour un live en cours.
- Sortie contrainte par grammaire (`A` utile / `B` faux ou douteux / `C` inutile), 1 token, `top_logprobs` → score
  P(A) renormalisé sur A/B/C. Consigne système + 8 exemples fixes (préfixe en cache).
- Banc de calibrage à la main (51 paires, `$TMP/jtest.py`) : précision brute 28/51 ; en seuil P(A) ≥ 0,6 : 20/23 « A »
  gardés, 8/28 « non-A » gardés. Le juge (3,7 B) repère bien l'inutile/le vague/l'inventé, **mal le faux** (« creepers
  drop diamonds » passe) : la vérité repose donc surtout sur la source (wiki) et les règles.
  Une 2e question O/N en plus (moyenne) n'apporte presque rien pour 2× le temps → abandonnée.
- Recoupement automatique avec `mc.json` (piles, lumière, durabilité, PV) essayé : seulement ~470 faits repérables et
  ~220 faux conflits (contexte : coffres, pourcentages, fêtes) → abandonné ; les faits exacts viennent de
  `mc_knowledge_v1/v2`.
- Débit mesuré sur 500 (réparties dans le fichier) : **21,9 paires/s** ; lot complet : __RATE__.

__JUDGE__

### Exemples (lus à la main)

__EXAMPLES__

## 2. `mc_knowledge_v2.jsonl` (`datagen/knowledge.py --v2`, français, exact)

__V2KINDS__

Sources des valeurs : `sim/data/mc.json` (outils requis, vitesses, dégâts, armures, nourriture, lumière), minecraft-data
1.21.11 de `node_modules/` (durabilités, enchantements : niveau max, incompatibilités, trésor, malédiction ; biomes :
dimension, température, pluie), et `datagen/mc_facts.py` (faits vanilla Java relus un par un : PV et butin des mobs,
apparition, combat, reproduction/apprivoisement, métiers et postes des villageois, couches de minerais 1.18+ (mêmes
plages que `sim/src/gen.rs`), potions, mécaniques de survie, Nether/End, agriculture, redstone, construction, objets).
L'outil minimum par minerai est vérifié contre `mc.json` (assertion). Pas de nouvelles recettes (déjà dans v1).
Pas encore d'agriculture/élevage « simulés » : à ajouter quand `codex/world-verbs` sera fusionné.

## 3. MineDojo

__MINEDOJO__

## 4. Suite

- `sft/mix.json` : la source `knowledge` (glob `data/know/*.jsonl`) prend automatiquement les nouveaux fichiers ;
  poids actuel 2,5 % contre 8 % visés par `DATA_V2.md` → à régler au prochain `sft/build.py` (Odyssey étant bien plus
  gros que le reste, plafonner sa part dans la source, p. ex. ≤ 60 % des tokens `knowledge`).
- Reformuler une partie d'Odyssey en français (professeur) seulement avec l'accord de l'utilisateur (quota).
