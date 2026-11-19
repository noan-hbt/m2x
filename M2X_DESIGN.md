# M2X — document de conception (v2, 2026-11-19)

M2X est notre propre modèle, ré-entraîné à partir de K2-Horizon-3.7B pour jouer à Minecraft :
- comme un pro ;
- **en autonomie** : choisir ses objectifs, enchaîner, se remettre d'un échec, ne pas stagner ;
- **avec initiative (proactivité)** : proposer, prévenir, aider sans qu'on demande, sans être envahissant ;
- sur des **tâches très longues** (des heures de jeu : projets, jalons, reprise après coupure) ;
- **avec les autres joueurs** : plusieurs joueurs connectés, ordres qui se croisent, coopération, discussion pendant le travail ;
- en parlant aux joueurs dans un français naturel, voire familier ;
- avec une personnalité et du goût.

Les nuits seul ne sont qu'un cas particulier (personne en ligne). Les ordres courts, la survie, le combat, le stockage,
la construction et le social restent nécessaires, dans un mélange équilibré (décision du 2026-11-19).

On l'optimise pour NOUS, même s'il devient inutilisable ailleurs. Il doit garder les notions générales utiles au raisonnement ; tout le reste peut être élagué.

Les noms des modèles seront décidés plus tard. « M2X Large » désigne le plus gros, les « minis » les modèles distillés.

Toutes les décisions de ce document ont été validées par l'utilisateur (v1 le 2026-11-18, v2 le 2026-11-19).

### Ce qui change en v2 (2026-11-19)
- Objectif recentré (ci-dessus).
- **Ordre des phases** : SFT de test sur K2 non modifié → chirurgie → SFT complet (§9). On ne lance la chirurgie
  qu'une fois qu'un SFT de test bat K2 au banc.
- **Humeur** : segment `<mood émotion intensité>` écrit dans le flux, pas de tête séparée pour l'instant (§2.3).
- **Calcul** : pas de H100 sur Colab (A100 seulement). A100 par défaut (vast.ai ou Colab), H100 vast seulement si le
  RL devient trop long (§6).
- Format du flux réel = `dsl/SPEC.md` v3 (§2.4). Moteur de données réalisé (§5). Banc v1 mesuré (§8).
- L'état d'avancement détaillé reste dans `HANDOFF.md`.

---

## 1. Point de départ : K2-Horizon-3.7B

| | |
|---|---|
| Hub | `IFM/K2-Horizon-3.7B` (safetensors, `trust_remote_code`, modèle `k2_horizon`), GGUF : `IFM/K2-Horizon-3.7B-GGUF` |
| Licence | **Apache-2.0** : on peut le modifier et redistribuer M2X |
| Ouvert | Code d'entraînement `github.com/ifm-ai/xllm`, évaluation `ifm-ai/Eval360`, données `IFM/K2-Horizon-Pretrain-Data`, `IFM/K2-Horizon-Midtrain-Data`, checkpoints intermédiaires |
| Architecture | Dense, 36 couches, d=2560, FFN 10240 (SiLU), GQA 32 têtes / 8 KV, head_dim 128, RoPE θ=1e7, contexte 512K, `layernorm_num_groups`=2, pas de QK-norm |
| Vocabulaire | **250 624** tokens, embeddings **non liés** (entrée + sortie ≈ 1,28 milliard de paramètres sur 5,1 au total) |
| Mesuré ici (Q4_K_M, RTX 4070 Laptop) | ~73 tok/s en génération, ~4 500 tok/s en lecture du prompt. Banc décisions 16/20 en réflexion libre. `agent.js` 17/17, médiane ~930 ms |
| Cache par token de contexte | 36 × 2 × 8 × 128 × 2 octets ≈ **144 Ko** en bf16 (16k tokens = 2,4 Go, ou 1,2 Go en q8) |

Leçons du banc (`results/llm_bench_k2_styles*.jsonl`) :
- Raccourcir la réflexion par la consigne fait chuter la précision : 16/20 en réflexion libre contre 8/20 en réponse directe. **Seul l'entraînement** peut rendre le modèle à la fois court et précis.
- La latence vient de deux postes : la lecture du prompt (~1 100 tokens, ~240 ms) et ~16 ms par token généré.

---

## 2. Architecture de M2X

### 2.1 Chirurgie
1. **Vocabulaire : de 250k à environ 48k tokens.**
   - On garde le français (argot et emojis compris), l'anglais, le code et le texte du DSL.
   - On choisit les tokens selon leur fréquence sur notre corpus, plus un échantillon du mélange d'origine de K2.
   - On ajoute environ 2 000 **tokens du jeu** : verbes du DSL, identifiants de blocs et d'objets (`names.json`), marqueurs du flux et de la fiche, références `$b0..$b63` et `$e0..$e31`.
   - Les nouveaux embeddings démarrent à la moyenne de leurs sous-tokens d'origine.
   - Gain attendu : la couche de sortie passe de 640M à environ 125M paramètres, et une action fait 3 à 8 tokens.
2. **Élagage de couches : de 36 à environ 28.**
   - On mesure l'importance de chaque bloc sur nos données (méthode ShortGPT / Block Influence : similarité cosinus entre l'entrée et la sortie du bloc).
   - On retire les blocs les plus redondants, puis on cicatrise.
3. **Attention à fenêtre glissante (validée).**
   - On convertit environ 3 couches sur 4 en fenêtre glissante (≈4k tokens). Les autres restent globales, par exemple 1 globale pour 3 à fenêtre.
   - La conversion se fait pendant la cicatrisation.
   - Effet : le cache des couches à fenêtre reste borné, donc on peut viser une mémoire de travail de plus de 32k tokens au même coût.
   - À vérifier : le support dans llama.cpp de l'attention à fenêtre par couche pour une architecture personnalisée. Plan B : notre propre service (voir 2.4).
4. **Cicatrisation** : continuer le pré-entraînement sur environ 100 à 200 millions de tokens.
   - Mélange : environ 50 % de rejeu des données d'origine de K2 (filtrées anglais/français, raisonnement, code), 30 % de texte Minecraft (wiki, guides), 20 % du format flux et DSL.
5. **Estimation** : environ 3,2 milliards de paramètres, ~1,9 Go en Q4, soit **~+50 % de vitesse de génération** avant le décodage spéculatif.

### 2.2 Les têtes
Toutes lisent l'état interne du dernier token, sans rien générer. Ce sont de petites couches (MLP de 1 ou 2 couches), entraînées en même temps que le modèle.

| Tête | Sortie | Entraînée sur | Usage |
|---|---|---|---|
| **Réveil** | {rien, réfléchir, agir vite, parler} | Moments où le professeur ou un expert a agi ou parlé, et ré-étiquetage a posteriori (« l'événement X a rendu l'action Y nécessaire ») | Décider quand générer : calcul guidé par les événements, réflexes en ~200 ms au total |
| **Imagination** (modèle du monde) | Réussite, durée, Δ inventaire, ΔPV pour (état, action candidate) | Chaque action exécutée, dans le simulateur ou en vrai : étiquettes gratuites | Planifier en imaginant : on génère N candidats et on garde le meilleur, sans simulateur en direct |
| **Critique** | Valeur : progrès attendu vers l'objectif courant | Retours mesurés dans le simulateur | Valeur de référence pour le RL long terme, détection de stagnation la nuit, classement des candidats |
| **Goût** | Note de préférence | Paires de préférences (juge GPT avec vision pour les constructions, juge et utilisateur pour les messages) | Choisir le meilleur parmi N constructions, messages ou choix de style |
| **Mémoire** | Embedding | Paires (situation, souvenir utile) tirées des longs épisodes | Recherche dans la mémoire long terme |
| **Pointeur** | Distribution sur les références de la fiche (`$b*`, `$e*`) | Les cibles des actions du DSL | Ancrage exact des cibles |
| **MTP** | +2 ou 3 tokens | Prédiction décalée sur nos sorties | Décodage spéculatif sans second modèle |
| **Humeur** | Valence, intensité, et une émotion parmi {neutre, surpris, content, hype, fier, énervé, frustré, dégoûté, inquiet, blasé, amusé} | Épisodes étiquetés par le professeur (« ce qui vient de se passer fait ressentir quoi à un joueur ? »), corpus de chat étiqueté par émotion, et surprise mesurée (écart prédiction/résultat de la tête d'imagination) | Donner des émotions à Maax (voir 2.3) |

**État v2 (2026-11-19)** : seule la tête **Réveil** existe (étiquettes `heads/wake/`, entraînée avec SFT v1). L'humeur
passe par le segment `<mood>` du flux (§2.3), pas par une tête. Les autres têtes viennent avec le SFT complet (§9, phase 5).

### 2.3 Émotions (validé par l'utilisateur, 2026-11-18)
Maax peut être surpris, content, hype, énervé, dégoûté, etc. Le fonctionnement :
1. **Évaluation** : à chaque événement, la tête Humeur lit l'état interne et sort (valence, intensité, émotion). La surprise est en partie *mesurée* : un grand écart entre ce que la tête d'imagination prévoyait et ce qui s'est passé (diamants inattendus, creeper surprise, pioche perdue) donne de la surprise.
2. **Persistance** : le code garde un petit état d'humeur qui décroît avec le temps (une colère retombe en ~1 min, un dégoût de pioche perdue dure quelques minutes, une fierté de projet fini dure longtemps). C'est un lissage, pas une règle de comportement : le contenu vient de la tête.
3. **Injection** : l'humeur courante est écrite dans le flux comme un événement court (`<humeur dégoûté 0.8>`). Le modèle apprend à écrire avec ce ton : « non frr elle a disparu sous mes yeux jsuis degoute... ».
4. **Effet sur la parole** : une forte intensité pousse la tête de réveil vers « parler » (exclamation spontanée, MAJUSCULES quand c'est vraiment hype).
5. **Effet sur le jeu, limité** : l'humeur peut colorer les choix (inquiet → plus prudent, hype → propose un défi), mais **ne dégrade jamais l'exécution d'un ordre** ni la sécurité.
6. **Calibrage** : les émotions fortes restent rares et proportionnées. Une pierre minée ne rend pas hype. Pas de colère contre un joueur : énervé contre le jeu (squelette, lag, gravier), jamais contre quelqu'un. Le juge de ton pénalise le sur-jeu.

Coût : ~5 tokens par changement d'humeur, donc négligeable.

**Réalisation (v2, décision du 2026-11-19)** : pas de tête Humeur pour l'instant. Le modèle **écrit lui-même**
`<mood E I>` dans le flux (segment code, ex. `<mood hyped 0.9>`) seulement quand l'émotion change nettement
(écart ≥ 0,3) ; les données le portent déjà (`datagen/sessions.py` `MoodTracker`, `free_chat.py`). L'émotion est
ainsi dans le contexte et colore naturellement la suite. Les points 1-2 ci-dessus deviennent des règles de
génération des données (décroissance vers `neutral` après ~3 min de calme). Une tête pourra s'ajouter plus tard
pour détecter l'émotion sans générer.

**Service** : llama.cpp (`--embeddings`, ou un patch pour renvoyer l'état interne final) plus les têtes en PyTorch ou numpy. Si nécessaire, un serveur maison avec CUDA graphs, comme `kev/serve_fast.py`.

### 2.4 Flux continu et mémoire à 3 niveaux
> v2 : le format exact est celui de `dsl/SPEC.md` v3 (`<obs>` fiche, `<d>` changements, `<ev>` événements dont
> `surprise`, `<res>` résultats, `<chat>`, `<think>`, `<say>`, `<act>`, `<q>`, `<meta>` (`note`, `task`), `<mood>`,
> `<eot>`). Le schéma ci-dessous est l'intention d'origine. `note`/`recall` sont implémentés (simulateur + exécuteur).

Un seul contexte vivant :

```
<sys> persona + règles du format </sys>
<world> résumé du monde + projets + notes </world>
<obs> fiche initiale </obs>
<act> seq[...] expect: ... </act>
<res> ok 12s +4 oak_log </res>
<obs Δ> zombie $e2 apparu à 9 blocs, nuit </obs>
<say> ...
```
- **Travail** : le contexte vivant (cache q8, couches à fenêtre). Seuls les changements du monde entrent, donc chaque décision lit environ 20 à 100 nouveaux tokens.
- **Épisodique** : au-delà d'un seuil, M2X écrit un `note:` (résumé, état des projets, leçons apprises). On reconstruit alors : sys + world + notes + 2k tokens récents. La qualité du résumé est apprise via le RL : récompensée si la suite réussit.
- **Long terme** : base externe tenue par le code, qui ne contient que des faits, pas des règles. Carte explorée, plan de la base, **index des coffres et de leur contenu**, routines, projets, historique. Consultée en DSL (`recall`, `find`) avec la tête mémoire.

### 2.5 Inférence cible (RTX 4070, 8 Go)
- M2X ~1,9 Go + cache q8 de 32k tokens (~1,5 à 2 Go une fois les fenêtres prises en compte) : tient en mémoire avec de la marge.
- Mode réflexe : réveil (~25 ms) + DSL court (~5 tokens × ~10 ms) + MTP, soit **~100 à 200 ms**.
- Mode délibéré : réflexion courte apprise (10 à 40 tokens), soit ~0,3 à 0,6 s.
- Décodage spéculatif : têtes MTP, ou mini de brouillon distillé depuis Large (même vocabulaire).

---

## 3. DSL++ (inspiré de `localai/spec/dsl.md` v2)

On reprend du DSL v2 : `seq[...]`, `if/else`, `repeat`, `until(cond)`, conditions (`have()`, `dist()`, `hp`, `hostile`, flags), `expect: cond in DUR`, routines (`save_routine`, `routine NAME`), positions relatives `~`. Leur analyseur, leur grammaire GBNF et leurs tests de référence sont une bonne source d'inspiration ; on réécrit dans ce dossier.

Ajouts :
1. **Références à la fiche** : `$b3` (3ᵉ bloc listé), `$e1` (1ʳᵉ entité), `$c2` (2ᵉ coffre connu). Chacune est un seul token, et la grammaire n'accepte que celles qui existent.
2. **`expect` obligatoire** sur chaque `act`. L'écart entre prédiction et résultat nourrit la tête d'imagination et produit un événement `surprise`, qui sert de signal de réveil.
3. **Projets** : `project new "base" goal="..."`, `milestone add "salle des coffres" done_when(...)`, `task ...`. C'est la pile d'objectifs persistante pour les nuits seul.
4. **Plans de construction** composés à partir de primitives (pas de bâtiments tout faits) : `palette{...}`, `wall`, `floor`, `roof gable|flat|hip`, `room`, `stairs`, `pillar`, `window`, `mirror x|z`, `layer y=...`, `fill`, `hollow`. Un plan nommé peut être sauvegardé comme routine. L'exécuteur le convertit en actions de pose.
5. **Mémoire** : `recall <question>`, `note <texte>`, `find chest with <item>`, `mark @place`.
6. **Parole** : `say "..."` (public) et `whisper player "..."`. Le moment de parler est choisi par la tête de réveil.
7. **Pas de déclencheurs écrits par le modèle** (décision du 2026-11-18). La réactivité vient de la tête de réveil et du mode réflexe. Le code ne garde que la sécurité vitale minimale (noyade, lave, vide), sans règles de comportement.

À livrer en phase 1 : `dsl/SPEC.md`, un analyseur en JS et en Python (ou un analyseur JS appelé en JSONL), la génération de la grammaire GBNF depuis la fiche courante, et les tests de référence.

---

## 4. Simulateur ultra-rapide (`sim/`, Rust)
- **Par événements, pas par ticks** : les actions du DSL sont de haut niveau. `goto` = A* sur la grille + coût en temps ; `mine` = temps de cassage d'après l'outil et le bloc ; `craft` et `smelt` = recettes de `minecraft-data` 1.21.11.
- Contenu v0 : génération de terrain (biomes simples, arbres, minerais par couche, grottes), objets lâchés et outils requis, faim, PV, chute, jour et nuit, mobs simplifiés (zombie, squelette, creeper, araignée, animaux), coffres, fours, lit, pose de blocs, plans de construction.
- **N mondes vectorisés**, interface Python (PyO3/maturin), avec sauvegarde et restauration de l'état pour le rejeu par action (étape 4 de l'ancien plan).
- **Même interface DSL** que l'exécuteur mineflayer, pour comparer avec le vrai serveur (durées, objets lâchés, résultats) sur des scénarios en miroir.
- Rendu d'image (voxels → image isométrique, ou petit rendu en lancer de rayons) pour le juge de goût avec vision.
- Objectif : plus de 100 000 macro-actions par seconde sur processeur. Une nuit (environ 10 000 décisions) doit se simuler en quelques secondes.

---

## 5. Moteur de données
Principe : **ne jamais payer pour une étiquette que le simulateur peut vérifier.** Les données de localai sont jugées insuffisantes : on repart de zéro.

1. **Connaissances** (`minecraft-data`) : recettes, outils, objets lâchés, nourriture, mobs, tailles de piles. Exact et en quantité illimitée, mais en faible proportion dans le mélange.
2. **Scénarios procéduraux** vérifiés dans le simulateur, classés par difficulté et par danger.
3. **Planificateur exact** (recherche dans l'arbre des recettes et des ressources), qui sert d'expert pour le craft et la récolte.
4. **Ré-étiquetage a posteriori** (HER) : toute trajectoire, même aléatoire ou ratée, devient un exemple pour ce qu'elle a réellement accompli.
5. **Professeurs LLM** (client maison, voir 7), utilisés seulement pour le langage et le jugement :
   - consignes variées en français et en anglais (flou, argot, plusieurs étapes) ;
   - courtes justifications ;
   - cas difficiles ;
   - dialogues dans le ton du persona ;
   - jugement de goût.
6. **Auto-amélioration** (ReST / expert iteration) : M2X joue dans le simulateur, on garde les épisodes réussis, on ré-entraîne.
7. **Long terme** : épisodes de nuits simulées (8 h de jeu) avec des projets ; la stagnation et la récupération après échec sont étiquetées.
8. **Pièges** : varier formulations et dispositions, mélanger l'ordre des options et des entités, ajouter des distracteurs proches (ouvrir ≠ casser), des cas « aucune action », et un jeu de test séparé (mondes, graines, formulations et professeur différents).

**Réalisé au 2026-11-19** (détails : `datagen/README.md`, `datagen/GEMINI_LOG.md`) :
- expert + planificateur (`gen.py`), HER rejoué et vérifié (`her.py`) ;
- 17 familles d'épisodes courts (`families.py`, `diversity.py`, `priority1.py`, `priority2.py`) : combat, survie,
  stockage, construction par plans, social, ordres multiples, outils, tactique, questions, réactif, références `$b/$e/$c`,
  réflexes sans `<think>`, pièges, mémoire `note`/`recall`, surprises ;
- sessions longues multi-joueurs jour + nuit avec proactivité et silences (`sessions.py`), directeur des nuits (`director.py`) ;
- langage : discussion libre et variation des gabarits par le professeur Luna (banque en cache), style Maax
  (`datagen/style.py` : surtout sans accents ni apostrophes), heures de départ variées ;
- connaissances : `minecraft-data` + 350 guides de joueur ;
- étiquettes de la tête de réveil par sonde du simulateur et contrefactuels (`heads/wake/`).
- **Pas encore faits** : auto-amélioration (point 6), corpus général / rejeu des données de K2 (source `general` vide),
  données en anglais.

---

## 6. Entraînement (v2 : A100 par défaut — vast.ai ~0,47 $/h ou Colab ; pas de H100 sur Colab)
Mesuré le 2026-11-19 (SFT v1, LoRA r16 bf16, A100 40 Go) : ~3,2 k tok/s, pic 18 Go, 17,5 M tokens ≈ 2 h ≈ 1 $.
Comparatif vast (vitesse / prix) : A100 = meilleur rapport ; H100 SXM ×2-2,5 plus rapide mais ~2× plus cher par run ;
RTX 5090 / L40S plus lents (bf16 bridé ou bande passante) ; RTX PRO 6000 ×1,3-1,5 pour 2,4× le prix.

| # | Étape | GPU | Durée estimée (A100) |
|---|---|---|---|
| 0 | Analyses en local : fréquence des tokens, importance des couches, petits essais LoRA 4 bits | 4070 | — |
| 1 | **SFT de test** sur K2 non modifié (LoRA + tête de réveil) : valide données et chaîne, référence pour la suite | A100 | ~1,5-2 h par run (**v1 fait le 2026-11-19**) |
| 2 | Chirurgie (vocabulaire + couches + fenêtres) + cicatrisation 100 à 200M tokens | A100 | ~7 h |
| 3 | Entraînement supervisé multi-tâche : flux, DSL++, toutes les têtes, réflexion courte et adaptative | A100 | ~9 h |
| 4 | RL long terme (GRPO + critique) dans le simulateur. Récompense : objectifs, jalons, temps, PV, prédictions justes, moins une pénalité de longueur | A100 (H100 vast si trop long) | ~14 h |
| 5 | Préférences (DPO) : persona, ton, goût en construction | A100 | ~3 h |
| 6 | Mini de brouillon distillé depuis Large (même vocabulaire) | A100 | ~3 h |

Budget estimé du reste : ~15-20 $ tout en A100 (~20-25 $ si le RL passe en H100).

Règles de travail :
- **reprise depuis une sauvegarde** obligatoire pour tout run long (sauvegardes périodiques `--save-every` ; la
  reprise elle-même est à ajouter au trainer) ;
- perte seulement sur les sorties ; lots triés par longueur dans de grands paquets (`--bucket-pool 4096` :
  remplissage 18 % → 2 %) ; noyaux fusionnés Liger (`--liger`, à valider par `sft/liger_check.py`) ;
- recalcul des activations obligatoire (mesuré : ~10 Mo/token sans, impossible au-delà de ~2,5 k tokens sur 40 Go) ;
- tester quelques pas (`--log-mb`) avant chaque run ; superviser et couper si la perte diverge ;
- les données sont générées en local avant chaque session.

La distillation des minis (350M à 2B) se fera depuis M2X Large ou depuis un modèle frontier : **à décider plus tard**.

---

## 7. Client professeur (`teacher/`)
- Python asynchrone, **pas un harnais de code**. Concurrence réglable, nouvelles tentatives, **cache disque** (clé = hachage de la requête), suivi des coûts et du quota, sortie JSONL.
- Deux sources :
  - **ChatGPT via le jeton de l'abonnement** (passe par le quota ; d'après l'utilisateur, c'est conforme aux conditions d'OpenAI depuis une décision récente) ;
  - **OpenRouter** (clé en variable d'environnement, jamais écrite dans le dépôt).
- Ne jamais envoyer d'informations personnelles de l'utilisateur dans les requêtes.

---

## 8. Évaluation (banc M2X, figé avant tout entraînement)
| Suite | Mesure |
|---|---|
| Décisions courtes | `llm_bench.py` + 17 ordres d'`agent.js` + scénarios du simulateur mis de côté : réussite, validité du DSL, tokens par décision, ms |
| Réflexes | Danger soudain → temps de réaction (réveil + action), survie |
| Nuit simulée | 8 h de jeu, projet « améliore la base + ressources » : taille de la base, coffres remplis (objets et diversité), morts, stagnation, note de goût |
| Parole | Dialogues jugés : naturel, ton du persona, pertinence, zéro gêne. Plus tes notes de temps en temps |
| Pro | Tâches chronométrées (fer, diamant, Nether), ressources par minute |
| Général | Petit sous-ensemble Eval360 / raisonnement, pour vérifier que l'élagage n'a pas tué l'intelligence |
| Réel | Une vraie nuit sur le serveur 25570 |

**Référence K2 mesurée (banc v1, 2026-11-19, `results/bench_k2_v1.txt`, K2 Q4 + GBNF + spéculatif n-gram)** :
tâches 9/26, réflexes 6/8 (618 ms), pro 0/5, nuits 0 bloc (stagnation ~100 %), parole naturelle 2,3/5 (gêne 23/30),
ARC-C 19/25, GSM8K 24/25, MGSM-fr 15/25. C'est ce que chaque SFT de test doit battre.

---

## 9. Phases
1. **Fondations, en local** — FAIT : `dsl/`, `sim/` Rust + Python, exécuteur mineflayer, `teacher/`, banc M2X v1
   (référence K2 mesurée), persona validée.
2. **Moteur de données** (sections 5 et 7) — FAIT en grande partie, enrichi au fil des SFT de test.
3. **SFT de test sur K2** (v2) — v1 lancé le 2026-11-19. Boucle : SFT de test → banc → corriger les données → recommencer,
   jusqu'à battre K2 au banc.
4. **Chirurgie** : analyse en local, puis A100 (cicatrisation).
5. **Entraînement supervisé complet** (toutes les têtes) sur le modèle opéré.
6. **RL et préférences.**
7. **Mini de brouillon et serveur**, puis test d'une vraie nuit sur le serveur.

## 10. Risques
- Fidélité du simulateur : il faut de la calibration et des scénarios en miroir avec le vrai serveur.
- Support de l'architecture personnalisée dans llama.cpp (attention à fenêtre par couche, têtes, vocabulaire modifié). Plan B : serveur maison.
- Budget de calcul : tout prototyper en local d'abord et ne lancer que des entraînements déjà validés en petit ;
  crédit vast à surveiller pendant les runs (une instance sans crédit s'arrête).
- Coupures de session (Colab, vast) : sauvegardes périodiques et reprise.
- Oubli des capacités générales : rejeu du mélange d'origine et suivi d'un petit banc général.
- Persona « bizarre » : DPO, juge et notes de l'utilisateur.
