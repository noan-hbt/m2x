# M2X OMEGA v7 — plan d’entraînement et de validation

**Décision proposée** — Ministral 3 3B Base 2512, texte seul. Première livraison possible à H72 en Q5_K_M calibré. Prolongation jusqu’à H168 si le gain se retrouve en live sur le portable. Préparer données et bancs avant location. Tous les seuils ci-dessous sont des cibles de projet, sauf mesures explicitement relevées. Aucun score v7 n’est acquis.

## 0. Ce qui change la priorité

| Constat vérifié dans ce dossier | Conséquence expérimentale |
|---|---|
| `results/live_20261218-135014.txt:356–361` — ordre immédiat, promesse, attente, interruption danger à 54 s | Évaluer première contribution vérifiée et délai. Un acquiescement ne compte pas. |
| Lignes 584–597 — trois expirations, dont un résultat partiel. Lignes 630–666 — une mort recopiée dans la compaction. Lignes 747–775 — premier manque de pierre puis manque de bûches de deux essences | Dédupliquer par identifiant d’événement. Détecter le sous-but bloqué même quand la séquence change. Conserver les gains partiels. |
| `bench/episode.py:90–97` rejoue jusqu’à 24 lignes après la dernière observation puis reprend l’en-tête. `bench/live.py:166–171` appelle le garde sans injecter sa valeur de retour | Nouveau pilote hors `bench/` avec mémoire reconstruite et signaux appris dès le SFT. Vérifier quels gardes étaient actifs avant toute attribution causale. |
| `executor/executor.js:1388–1404,1696–1710` — échéance locale 60 s par défaut, testée entre cellules. Le devis compare le stock au plan entier, même après pose partielle | Mesurer le reste sur site. L’horizon `expect` ne règle pas cette échéance. Une durée observée supérieure à 60 s reste possible. |
| `runs/genesis_v5_pro/corpus_stats.json` — 69 119 lignes, ~42,03 M tokens estimés pour 75 M visés. Aucun compartiment live explicite dans `train_rows_by_src` | Compter les racines uniques, les tokens Tekken et les décisions. Ne pas déduire le volume live des noms de générateurs. |
| `runs/genesis_v5_pro/bench/hard_bench_ultra_rl_v6.md` — 31/80 v1 Q8, 29/80 v6 Q5 et Q6, 28/80 v6 Q8, 20/80 v6 Q4. Environ trois tours moyens | Comparer les mêmes poids à plusieurs précisions. Deux succès d’écart ne suffisent pas à établir un classement robuste. |

**Expérience zéro.** Sur 48 missions live de développement, tester le même Q5 v6 avec contexte historique puis contexte reconstruit, exécuteur constant. Comparer ensuite v6/v7 avec le même pilote reconstruit. Ajouter une cellule v7 avec ancien contexte. Réinitialiser le monde et la mémoire à chaque paire. Publier séparément l’effet du pilote, des poids et de leur interaction. Contrôler aussi les propositions avant garde. Aucun changement dans les bancs historiques.

## 1. Cycle cognitif en trois opérations

### Établir les faits

Le pilote maintient un journal append-only par session. Champs minimaux par événement — `session, event_id, tick, wall_ms, life_id, obs_id, action_id, actor, kind, payload, source`. Toute sortie modèle conserve sa révision de départ. Le sérialiseur produit le même texte en collecte, SFT, RL et inférence. Les lignes rejouées gardent leur ID, leur poids de loss vaut zéro.

- **État certain** — dernière observation complète du corps, inventaire et position, suivie des seuls deltas confirmés et ordonnés. Un inventaire complet vide vaut zéro. Si état indisponible, quantité inconnue. Un coffre vu hier, des drops ou un objet promis ne sont pas dans le sac. Les nombres du modèle ne modifient jamais cet état.
- **Rupture** — mort, reconnexion, trou dans les deltas, transfert concurrent, résultat partiel ambigu ou compaction déclenchent une observation fraîche. À la mort, changer de génération, expirer références, chemin et équipement, conserver la position du décès comme lieu historique. Attendre la synchronisation après respawn, y compris si l’inventaire est conservé. Ne jamais supposer que tout a disparu.
- **Action en vol** — si une nouvelle mort, annulation, menace immédiate ou modification des prérequis survient pendant le décodage, annuler la proposition devenue caduque, journaliser et réobserver. Une variation cosmétique ne redémarre rien. Un seul écrivain pour le bot. Réutiliser le journal de transferts de `runtime_guards.py` pour éviter les doubles dons.
- **Pression** — encoder distance, visibilité effective, trajectoire, dégâts récents, issue, lumière, nourriture et équipement lorsqu’ils sont mesurables. Une entité hors champ n’est pas déclarée absente. La nuit ou 20 PV seuls ne prescrivent aucune conduite.

### Arbitrer

Dans `<world>`, projeter au plus trois engagements pertinents avec demandeur, citation courte, contrainte, état, dernier progrès, condition de reprise. Conserver les autres en mémoire typée. Exemple de priorités apprises — danger immédiat ou arrêt autorisé, engagements urgents, chantier actif, exploration libre. Toute demande incompatible nécessite clarification ou compromis. Ne solder une tâche que sur preuve. Distinguer une proposition du bot d’un ordre accepté.

Comparer les options par coût d’achèvement mesuré. Pour la pioche, estimer `N × (secondes/bloc bois − secondes/bloc pierre) + remplacements évités − trajet établi − fabrication − coût de reconstituer les ressources consommées`, en secondes. Estimer les durées sur des traces de même terrain. Déclencher des exemples autour du changement de signe. Inclure deux blocs restants, établi lointain, trois pierres réservées, outil supérieur déjà disponible et 48 blocs restants. Vérifier séparément rendement du bloc, quantité de sortie, accès à l’établi, bâtons et durabilité.

Détecteur de répétition sur `(but, effet recherché, prérequis manquant, zone, état pertinent)`. Extraire l’effet terminal d’un `seq`. Après premier échec certain, fournir la cause observée. Après deux tentatives équivalentes sans progrès, présenter la méthode bloquée et la dernière observation. Une nouvelle ressource, un chemin ouvert ou des cellules validées réautorisent un essai. Les compteurs de temps, la formulation et le changement de bûche ne suffisent pas. Laisser au modèle le choix entre requête, acquisition, déplacement ou négociation.

### Décider et vérifier

`<think>` sert de **diagnostic facultatif**. Une ligne, fait discriminant et conséquence locale, cible 6–16 tokens avec balise, p95 ≤24. Omettre sur 55–70 % des décisions simples. Aucun texte obligatoire en urgence. Les données structurées restent côté observation. Exemple de diagnostic de boucle — `<think> établi posé, le manque reste la pierre`. L’explication publique se fait via `<say>` seulement si elle aide le joueur. Pas de prime pour la longueur, un mot-clé ou la présence de la balise.

Identité persistante — deux goûts et un style par agent, préférences par joueur avec provenance. Humeur via `<mood E I>` existant, mise à jour par événement, décroissance vers neutre sur quelques minutes, émission aux changements significatifs. Exemples — proposer un toit sombre après une réussite, reformuler une promesse cassée, garder le silence en combat. Curiosité via F10 existant, gain de prédiction sur une question vérifiable, coût et risque bornés. Une piste libre à la fois, au plus 10 % du temps disponible hors engagements lors du pilote. Couper en cas d’appel. Juger par la découverte réutilisée, le respect d’un refus et le retour au chantier.

**Extrait exact du flux produit par [demo.py](demo.py)**. La fiche précédente donne 20 PV, nuit, établi à 1 m, pioche bois, deux bâtons, deux cobbles, 48 blocs à extraire.

```text
<chat Lou> Tu peux avancer cette nuit ?
<think> établi proche, manque 1 cobble
<say> Oui, je taille la pierre ici.
<act> mine stone n=1 expect: have(cobblestone)>=+1 in 18s
<eot>
<res> ok 3s | +cobblestone 1, +sand 1
<think> 3 cobbles, établi proche
<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s
<eot>
<res> ok 1s | +stone_pickaxe 1, -cobblestone 3, -stick 2
```

Depuis la racine M2X, lancer `./sim/.venv/Scripts/python.exe -B omega_v7/demo.py`. Le script clone le même monde, donne une pierre de plus au jumeau, vérifie le craft direct, et vérifie que le craft prématuré échoue dans une branche isolée. Dialogues écrits à la main, actions exécutées par Rust, trois tours validés par les parseurs Python et JS. Réserver la démonstration hors corpus. Avec le vocabulaire BPE ordinaire de `runs/genesis_v5_pro/sft_lora/tekken.json`, LF final inclus et sans BOS, les deux tours font 52 puis 42 tokens. Le craft seul avec fin de tour en fait 30. À 10 tokens/s, cela représente 5,2 / 4,2 / 3 s de génération hors préremplissage. L’interruption vitale doit rester indépendante du LLM.

**Construction.** En cas de timeout, requête `<q> materials chalet` suivie de `<eot>` si le plan existe. Compléter côté pilote par nombre de cellules correctes, bloquées, inconnues, matériaux restants et dernier obstacle accessible. Calculer le diff par orientation, en comptant les portes une seule fois. Ne révéler aucune cellule non observable. Une reprise avec `<act> build chalet at=(12,68,31) facing=south timeout=150s expect: built(chalet)>=100 in 3m` est syntaxiquement valide, utile seulement si site connu, plan enregistré, progression et stock confirmés. Sinon dégager, fournir, fractionner ou demander avant de déplacer le chantier. Ne pas prolonger tous les délais.

## 2. Collecte et provenance

**Budget principal accepté après filtres** — 120 000 épisodes, 152 M tokens de flux uniques visés, hors répétitions de curriculum, préférences et RL. Chaque racine est affectée à une seule ligne budgétaire. Les étiquettes secondaires peuvent se recouper. Produire au plus 2,5 fois le volume candidat, puis corriger les générateurs en déficit.

| Source principale et fonction | Épisodes | Moyenne | M tokens |
|---|---:|---:|---:|
| Rust, recettes, déficits, changements d’outil, lots, capacité | 40 000 | 600 | 24 |
| Rust, décès, récupération, compaction, interruptions, boucles | 20 000 | 900 | 18 |
| Rust, nuit active, menace, combat, retraite, survie | 12 000 | 1 500 | 18 |
| Rust, construction, accès, reprise, stockage et logistique | 16 000 | 1 000 | 16 |
| Perturbations Rust calibrées par résidus live, trajectoires réexécutées | 8 000 | 1 500 | 12 |
| Rust, 20–80 tours, 2–4 missions et 1–3 interruptions | 6 000 | 6 000 | 36 |
| Dialogues FR/EN situés, désaccord, goûts, exploration | 8 000 | 1 000 | 8 |
| Live 1.21.11, incidents courts, données avant/après | 6 000 | 1 500 | 9 |
| Live 1.21.11, coopération et chantiers longs | 2 000 | 4 500 | 9 |
| Autonomie sans ordre, curiosité avec rappel différé | 2 000 | 1 000 | 2 |
| **Total** | **120 000** | | **152** |

Vérifier après tokenisation 30–45 M tokens cibles utiles comme ordre de grandeur. Les 18 M live valent 11,8 % des tokens bruts. Cibler 25–35 % des décisions supervisées en phase de transfert, par échantillonnage pondéré plafonné. Les 12 M perturbés restent identifiés comme simulés. Publier le nombre de mondes, sessions, joueurs et heures indépendants. Les jumeaux ne comptent jamais comme deux racines indépendantes pour les intervalles.

### Sources et responsabilités

- Vérité primaire — serveur et données générées du JAR 1.21.11, recettes, tags, loot, résultats réels, [notes Mojang](https://www.minecraft.net/en-us/article/minecraft-java-edition-1-21-11). Vérifier `dsl/names.json`, `catalog.json`, [minecraft-data](https://github.com/PrismarineJS/minecraft-data) et [mcmeta](https://github.com/misode/mcmeta) à révision épinglée. Les divergences deviennent des tests exécutés. Ne pas importer de recettes Bedrock ou d’une autre version.
- [MineDojo](https://minedojo.org/) et Minecraft Wiki pour idées de situations, vocabulaire et objectifs, puis réécriture indépendante et validation versionnée. [OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1) pour actes de parole FR/EN et [GSM8K](https://huggingface.co/datasets/openai/gsm8k) train pour familles de calcul. N’importer aucun corrigé de test. Vérifier droits par source, version, licence, attribution et consentement. Désidentifier les chats et exclure les messages privés sans autorisation.
- Mid-training optionnel et indépendant — 24 000 documents de 500 tokens, 12 M au total dont 6 M de faits exécutables, 3 M de problèmes générés avec solveur entier et 3 M de reformulations/dialogues. Exemples de calculs — stock consommé avant livraison, arrondi supérieur des lots, ingrédients interchangeables, capacité des piles, objets réservés à deux joueurs. Si les erreurs sont essentiellement décisionnelles, convertir les faits fragiles en paires d’états et sauter ce stade.
- Affectation proposée sous réserve des limites des outils — Astra conçoit les contre-exemples ambigus et révise les désaccords, Neon propose dialogues et perturbations, Helium paraphrase et critique à l’aveugle. Génération en JSON validé, sans accès aux tests. Les enseignants proposent des actions, le moteur produit les résultats. Commencer par 200 cas croisés, auditer 100 désaccords. Ne dépendre d’aucun CLI pour le gros du volume déterministe.
- Quotas transversaux initiaux — 65 % FR, 25 % EN, 10 % code-switch sur épisodes parlés. Dans les 6 000 longues missions, 2 000 de 20–35 tours, 2 500 de 36–55, 1 500 de 56–80. Au moins 50 % avec compaction forcée avant une décision, 25 % avec annulation ou remplacement, 20 % avec demande concurrente. Le personnage peut préférer le bois sombre et accepter une demande contraire.

### Fermer l’écart Sim–Live

1. Étendre le protocole de `executor/mirror.py` en dehors des bancs. Exécuter 1 200 paires de sondes train, 12 familles × 20 configurations × 5 répétitions. Même état fonctionnel, commandes prescrites identiques, comparaison des préconditions et des observations accessibles. Une coordonnée de seed égale ne produit pas un monde équivalent.
2. Sur serveur isolé, journaliser ticks, temps mural, TPS, RTT, événements joueurs, slots, outil, distance, interruption, cellule posée et cause. Séparer temps de décision, trajet, exécution et synchronisation. Classer chaque écart — observation, sémantique du verbe, physique, latence, politique. Réparer d’abord les erreurs systématiques de l’adaptateur.
3. Estimer par verbe × terrain × charge les probabilités d’échec et durées conditionnelles, avec regroupement vers la famille parente si moins de 30 observations. Injecter ces perturbations dans 8 000 épisodes, sans inventer des changements d’inventaire. Si le simulateur ne sait pas rendre une cause, garder l’incident côté réel. Vérifier la calibration sur sessions dev distinctes.
4. Capturer les états réellement visités par v6 et les checkpoints v7. Pour chaque incertitude, cloner Rust ou restaurer une copie serveur isolée, tester deux à quatre suites, comparer l’effet à 1, 4 et 12 décisions. Ne jamais coller un résultat Rust à une observation live comme s’il avait été exécuté. Si la restauration est impossible, conserver la correction comme proposition non vérifiée.
5. Budget de collecte indicatif — 6 000 × 45 s + 2 000 × 240 s = 208,3 heures-instance hors rejets et restauration. À 8 instances et 70 % d’utilisation, environ 37,2 h pour un passage. Dimensionner selon TPS mesurés. Démarrer avant les GPU. Si le volume manque, livrer un pilote de 1 500 courts + 500 longs, 4,5 M tokens, indiquer le déficit et réduire le poids live pour ne pas dupliquer. Les sondes miroir ne sont pas comptées deux fois.

## 3. Curation, déduplication et étanchéité

**Séparation avant génération.** Registre privé des versions historiques, y compris `bench/`, `bench_hard/`, autres jeux de tests locaux, dev v7 et OMEGA v2. Exécuter un indexeur en lecture seule dans l’environnement d’évaluation. Seul un service d’admission renvoie accepter/quarantaine et classe du motif. Aucun scénario test dans le paquet GPU, les prompts enseignants, le RAG, les exemples few-shot, l’imatrix ou les journaux renvoyés au train. Exclure par défaut `results/bench*`, rapports, traces de diagnostic et démonstration. Garder le log d’audit comme régression diagnostique hors train.

1. Assigner un groupe indivisible par racine de monde, script d’intention, généalogie de mutations, session source et descendants. Découper par groupes avant paraphrases, clones et compactions. Tirer des espaces disjoints de seeds, noms de joueurs et identifiants de scénario. Normaliser Unicode NFKC, casse, espaces, variantes d’alias et représentations décimales des seeds. Scanner métadonnées et texte, pas les seuls champs déclarés. Réserver les noms propres, sans bannir les noms vanilla des objets.
2. Assertions bloquantes pour tout couple de partitions A, B — intersections vides des ensembles de seeds, noms réservés, racines, IDs et empreintes exactes. Conserver deux empreintes — texte normalisé et trajectoire canonique `(intention, préconditions, graphe d’événements, buts, AST, effets)`. Ajouter une version avec coordonnées relatives et joueurs renommés. Utiliser une empreinte de scénario sans les décisions pour intercepter une réponse différente au même examen.
3. Déduplication — filtrer le boilerplate DSL, MinHash 128 permutations sur n-grammes lexicaux de 5 mots puis Jaccard exact des candidats. Quarantaine si J ≥ 0,80 ou recouvrement du texte le plus court ≥ 0,90. Comparer les intentions brèves par égalité normalisée et graphe. Recherche multilingue par embeddings, réexamen des 20 plus proches et de tout cosinus ≥ 0,88 par recherche exacte en blocs contre les tests. Calibrer sur 500 doublons/paraphrases et 500 voisins légitimes. Conserver en train les contrastes causaux de type 2/3 pierres, même cluster, poids partagé. Aucun passe-droit inter-partitions.
4. Sortie — manifeste versionné par lot et rapport bloquant avant chaque mélange, y compris replay, DPO, RL, calibration GGUF et correctifs issus de retours live. Injecter 100 fuites artificielles dans une copie de contrôle, vérifier le rappel. Zéro intersection se démontre pour les ensembles indexés. Aucune preuve absolue pour la proximité sémantique ou les données inconnues du préentraînement.

**Qualité.** Rejet dur si parseurs en désaccord, référence périmée ciblée positivement, causalité impossible, prérequis contradictoires, conversation injectant des balises, résultat inventé, erreur de provenance ou preuve finale absente pour une réussite déclarée. Valider les segments à contexte réel, les lignes `<res q>`, la grammaire dynamique et les limites de tour. Les échecs authentiques sont conservés comme contexte masqué ou rejet de préférence. Rejouer Rust à seed et révision fixes. En live, vérifier le journal indépendant et refaire les cas suspects.

Calcul par démonstration sur [0,1] — 0,30 exactitude de l’état + 0,25 atteinte du but ou récupération vérifiée + 0,15 efficacité rapportée à une référence faisable + 0,15 respect des engagements + 0,10 adaptation + 0,05 naturel. Renormaliser les critères applicables. ≥0,85 SFT, [0,65, 0,85[ revue ou préférence après vérification, sinon archive négative. Contrôle humain stratifié 1 % et tous les conflits à fort impact. Suivre la distribution par famille, cause, longueur et enseignant.

**Antibiais.** Dans les nuits d’entraînement, viser 45 % activité locale sûre, 25 % sécurisation avec reprise, 15 % combat ou repli motivé, 10 % sommeil faisable, 5 % attente justifiée. Zéro attente longue exposée contredisant un ordre urgent en cible positive. Conserver les attentes rationnelles sous abri. Plafonner chaque cliché de diagnostic normalisé à 0,5 % des diagnostics, contrôler la diversité des actions à état comparable. Imposer des jumeaux inversant l’action optimale et des perturbations inutiles qui doivent la laisser stable.

## 4. Sérialisation et apprentissage sur erreur

L’unité primaire est un épisode complet et ordonné en JSONL. Les fenêtres sont dérivées, jamais sources de vérité. Exemple de métadonnées hors texte — `root_id, parent_id, split, source, versions, seed, actors, obs_id, life_id, action_id, event_ids, text, target_spans, masked_turn_indices, evidence, quality, policy_id`. Ne jamais sérialiser dans le prompt récompense, action préférée, intention cachée, carte complète ou score futur.

**Compaction à 75 % de la fenêtre**, ou sur rupture. Pour 4 096 tokens, réserver 256 tokens de génération et de marge, jusqu’à 384 pour identité et engagements, 320 pour chat utile, 1 024 pour fiche fraîche, le solde pour les derniers échanges complets. Évincer les plus anciens échanges, jamais couper une balise, une référence ou une demande active. Si l’observation est trop grande, réduire sa liste de candidats côté producteur et renuméroter. Ne pas dupliquer une citation comme nouvel ordre.

```text
<world>
session 7 ; vie 3 ; ordre 41 actif ; chantier au nord
engagement 41 Lou : finir le toit avant de décorer
suspendu 39 : livrer 8 torches après le toit
dernier essai : accès bloqué, 12 cellules posées
</world>
<chat Lou> Le toit d'abord, les vitres peuvent attendre.
```

Puis fiche `<obs>` reconstruite, résultat ou événement encore pertinent, nouveau tour. Le chat ci-dessus est une citation conservée avec son ID initial dans le journal. Préserver mot pour mot ordre en vigueur, correction et annulation. Aucun ancien inventaire en prose dans cet en-tête. Régénérer les joueurs connectés. Ne réutiliser aucun ancien `$b`, `$e` ou `$c`. Tests d’invariance avant/après compaction sur les mêmes états, avec pièges de quantités, homonymes, changement de vie, livraison et annulation.

**Loss.** Étendre `mask_stream_lines`, `tokenize_spans_no_bos` et `build_sliding_windows` de `sft/train_genesis_v5_sft.py`. Vérifier l’égalité avec la tokenisation du texte entier. Décaler correctement labels et poids. Ne pas supposer que les balises sont atomiques. Conserver le tokenizer natif pour la première version.

| Segment | Poids initial par token |
|---|---:|
| Monde, observation, chat, résultat, humeur, événement, contexte répété, padding, action fautive | 0 |
| Diagnostic factuel utile | 0,45 |
| Parole utile / négociation critique | 0,8 / 1,2 |
| Projet, tâche, requête | 1,1 |
| Action et prévision | 1,4 |
| Fin de tour | 1,0 |

Pour chaque token cible, multiplier par 1,25 au premier tour correctif vérifié, plafond 1,75. `L = Σ wᵢ CEᵢ / Σ wᵢ` sur l’ensemble des ranks et de la fenêtre d’accumulation, compenser la moyenne DDP. Mesurer aussi la part de gradient par segment. Contrôler qu’une longue tirade ne domine pas un tour.

**Teaching Through Failure** — erreur du modèle conservée et masquée, vrai résultat partiel masqué, état frais masqué, correction vérifiée supervisée. Une action raisonnable échouant par aléa reste admissible si les branches montrent qu’elle était justifiée. Prévoir 25 % de fenêtres avec erreur antérieure, au moins la moitié issues des politiques étudiantes. Ne jamais apprendre qu’une action impossible réussit grâce à un résultat écrit par un enseignant.

**Packing** — fenêtres 2k puis 4k, 8k seulement si le contexte déployé le supporte ou en ablation. Sur les longues sessions, produire des suffixes avec la même compaction que le pilote. Limiter le recouvrement à une ou deux décisions de contexte masqué. Chaque cible est apprise une fois par passage. Packing inter-épisodes uniquement avec attention bloc-diagonale et positions réinitialisées, sinon buckets et padding. Tester l’indépendance en modifiant le document précédent. Comparer la somme réelle de tokens utiles au compteur du sampler.

## 5. Recette adaptative de H0 à H168

### Choix du modèle et du matériel

[Ministral 3 3B Base](https://huggingface.co/mistralai/Ministral-3-3B-Base-2512) fournit 3,4 B de paramètres linguistiques et un encodeur visuel séparé de 0,4 B. Conserver uniquement la branche texte pour le DSL. Le Q5 v6 local pèse 2 474 183 968 octets. Ses métadonnées donnent 26 couches, 8 têtes KV, dimension 128. À 4 096 positions, un cache KV FP16 standard par séquence vaut `2 × 26 × 8 × 128 × 4096 × 2` = 416 Mio, 832 Mio à 8k, hors buffers. [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base) est le seul challenger initial, [36 couches et 8 têtes KV](https://huggingface.co/Qwen/Qwen3-4B-Base/raw/main/config.json), 576 Mio à 4k. Vérifier la licence de la révision retenue.

Pilote facultatif à budget identique de 8 M tokens par modèle, mêmes racines et même temps plafond, tokenizer et conversion GGUF propres à chacun. Comparer après adaptation sur 240 situations dev et 24 missions live dev. Ne changer que pour ≥5 points de gain strict reproduits, aucune régression critique et latence p95 au plus 10 % supérieure sur le portable. Si adaptation du tokenizer ou conversion non prête à H4, garder Ministral. Comparer aussi un LoRA neuf sur base et une reprise SFT v5 sur petit lot si les poids source existent. Éviter de repartir de poids quantifiés ou d’hériter automatiquement des biais RL v6.

| Deux GPU disponibles | Chemin de production | Micro-lot initial par GPU |
|---|---|---|
| V100S 32 Go | Profil local FP16, GradScaler, SDPA efficient, checkpointing, LoRA r32 α64 sur q/k/v/o et gate/up/down, AdamW, DDP | 4 096 puis 8 192 tokens si marge, contexte 4k, LR 1e-4 puis 4e-5 |
| A100 40 Go | BF16, LoRA r32/64. Tester sharding intégral seulement après mesure mémoire | 4 096, contexte 4k, puis augmenter |
| A100 80 Go ou H100 80 Go | BF16, essai full-weight FSDP FULL_SHARD ou ZeRO-3, checkpointing et CE découpée. Revenir au LoRA si rendement insuffisant | 4 096–8 192, contexte 4k puis essai 8k, LR plein 5e-6 à 1e-5 |

Avec 16 octets/paramètre pour poids, gradients, master et moments, 3,4 B demandent environ 54,4 Go avant activations, communications et temporaires. Après partition idéale, ~27,2 Go par GPU. Le full-weight sur V100S laisse peu de marge. Vérifier communication inter-GPU et débit avant choix. [FlashAttention-2 CUDA](https://github.com/Dao-AILab/flash-attention) sur Ampere/Hopper compatibles, [FSDP](https://docs.pytorch.org/docs/stable/fsdp.html) pour partitionner. Ne pas supposer que toutes les offres ont la même VRAM ou le même interconnect.

**Ancrage mesuré** — `runs/genesis_v5_pro/sft_lora/genesis_v5_report.json` donne 142 879 261 tokens vus dont 35 844 370 supervisés en 34 697 s sur deux V100S. Débit global 4 118 tokens/s, environ 1 033 cibles/s. À débit identique, 152 M prennent 10,25 h, 13,7 h à 75 % du débit, hors recouvrement, évaluations et RL. Ne pas extrapoler ce débit à la génération ni au full-weight. Chronométrer 100 pas après échauffement, relever p50/p95, pic VRAM, tokens utiles/s, longueur, répartition de loss et débit de rollouts. Recalculer `heures = tokens restants / débit global / 3600` après chaque phase.

### Planning sur deux GPU, heures murales

| Heure | Travail et condition de sortie |
|---|---|
| Avant H0 | Manifeste, tests d’étanchéité, monde de référence, collecte, mini-dev, modèles de base et export testés. Aucun coût GPU à attendre les enseignants. |
| H0–4 | Tests de reprise et de parité du tokenizer. Débits et mini-pilotes. Vérifier un overfit sur 64 exemples et l’absence de gradient sur le contexte. |
| H4–8 | Mid-training 12 M uniquement si test factuel dev <90 % et amélioration du pilote ≥3 points sans perte FR/DSL >2 points. Sinon transférer les heures au live. |
| H8–26 | SFT 152 M en trois phases de 48/68/36 M. Bases et arithmétique, trajectoires et échecs, puis mélange live renforcé. Répartir les 18 M live en 2/5/11 M. Batch global ~65 536 tokens bruts, 3 % warmup, cosine vers 20 %, clip gradient 1. Pas de deuxième passage automatique. |
| H26–36 | Préférences à même état, export SFT de secours, tests GGUF et serveur en parallèle. |
| H36–58 | Deux rondes RL si les distributions de génération sont vérifiables. Sinon apprentissage sur corrections validées et préférences. Geler une version par ronde. |
| H58–72 | Retour live, corrections courtes, export Q8/Q5/Q4, test portable, sélection sur dev. Produire un candidat complet même en cas d’échec RL. |
| H72–120 | Prolonger seulement si progrès dev ou catégorie récupérable identifiée. Troisième ronde, missions plus longues, nouveaux mondes train et répétitions de robustesse. |
| H120–168 | Dernière ablation utile, calibration, gel des poids et exécution v2 en aveugle. Réserver en amont la capacité serveur. Si budget de 72 h, lancer le test final sur infrastructure séparée après gel. |

**Préférences.** Construire 16 000 paires vérifiées, 6 000 inventaire/boucle, 3 000 nuit/risque, 3 000 chantier, 2 000 contrats, 2 000 social/initiative. Dont ≥4 000 paires issues d’états live, marquer le moteur ayant vérifié chaque suite. Préfixe strictement commun, une décision notée par ses conséquences, marge ≥0,20 sur utilité normalisée ou violation prouvée. Contrôler longueur et style des deux côtés. [DPO](https://arxiv.org/abs/2305.18290) une passe, référence SFT figée et logprobs précalculées, β 0,1, LR LoRA 5e-6, 10 % de lots SFT d’ancrage. [SimPO](https://arxiv.org/abs/2405.14734) uniquement comme ablation si biais de longueur ou coût de référence. KTO réservé aux jugements binaires non appariables. Garder SFT si la préférence augmente les refus ou réduit le progrès utile.

### RL en boucle fermée

Réutiliser `sft/train_genesis_v5_autonomous.py`. Le code centre déjà le retour de groupe, mais `token_level_dr_grpo_rollout_loss` fait une moyenne par complétion et `run_online_dr_grpo` recalcule les logprobs anciennes au chargement. Vérifier que le modèle échantillonneur et la politique réévaluée ont la même distribution effective. Le nom de la fonction ne le garantit pas.

- R1 — 2 000 racines × 4 branches × 3 décisions maximum. R2 — 1 500 × 4 × 8. R3 optionnelle — 1 000 × 4 × 16. À 48 tokens/décision, plafonds de 1,152 M, 2,304 M et 3,072 M tokens générés. Pour R1+R2 en 22 h dont 60 % pour génération, besoin d’environ 73 tokens/s agrégés, préremplissage et simulateur inclus. Réduire les racines proportionnellement si nécessaire, conserver quatre branches et la diversité des familles. Les horizons 20–80 restent au SFT et en évaluation.
- Même snapshot racine, événements exogènes couplés, échantillonnage indépendant. Sur une décision critique, recloner l’état intermédiaire et créer un groupe local de quatre actions poursuivies par la même politique. Imputer l’avantage local uniquement à la décision bifurquée. Pour les autres tours, utiliser des groupes de trajectoires à racine commune avec un avantage de trajectoire. Ne pas comparer des états ultérieurs devenus différents comme s’ils étaient identiques.
- Pour chaque action, tracer IDs exacts, logprobs par token au moment du tirage, version du modèle, température, masque grammatical, contexte et marqueur de troncature. Pilote HF sans top-p/top-k, température 1, aucune réécriture après tirage. Si GBNF, renormaliser les mêmes logits autorisés pour ancienne, nouvelle et référence. Un Q4 llama.cpp et un modèle HF BF16 ne sont pas interchangeables. Sans parité, réutiliser les données en préférences ou imitation vérifiée uniquement.
- Contrôle avant mise à jour — rejouer 128 sorties sans dropout et vérifier un ratio proche de 1 à poids constants, p99 de |Δ logp| <0,02 nat/token. Figer la référence au checkpoint accepté avant RL, la politique ancienne à chaque ronde. Microcycles de 64 groupes, une passe puis resynchronisation. Écarter les groupes sans contraste de la loss, conserver leur taux dans les métriques. Si >70 % constants, changer difficulté, raccourcir ou revenir au SFT sur les groupes tous perdants.
- Utilité de branche proposée — `R = 1,0 succès + 0,30 Δprogrès + 0,15 engagements + 0,10 récupération − 0,40 boucle − 0,60 mort évitable − 0,25 action impossible − 0,10 coût`. Composantes bornées, progrès net signé, coût relatif au budget, aucune prime par objet extrait ni par tour. Mort imposée au scénario exclue. Plafonner à zéro toute branche avec fausse déclaration de livraison, rupture grave ou destruction interdite. Récompenser le refus seulement en cas d’impossibilité vérifiée. Le progrès tient compte des ressources engagées et déjà posées, interdit le cycle poser/détruire.
- Avantage `Aᵢ = Rᵢ − moyenne_g(R)`, sans division par l’écart-type du groupe. `ρ = exp(logπ − logπ_old)`. Minimiser `Σ[-min(ρA, clip(ρ,0.8,1.2)A) + β KL] / (G × Lfixe)` sur les seuls tokens émis par l’agent. Choisir un budget fixe par strate, par exemple 96 tokens par tour multipliés par l’horizon, sans renormalisation individuelle par longueur. Loguer fins forcées. β initial 0,02, LR LoRA 2e-6, ancrage SFT 10 %. Si KL empirique >0,08 nat/token deux mesures ou recul critique ≥3 points confirmé, rollback et LR divisé par deux.
- Retour live par ronde — 160 incidents train distincts × deux reprises restaurées, sans utiliser les tests. Si l’environnement ou les probabilités ne sont pas comparables, préférences à preuve forte ou correction validée. Un RL directement en live n’est envisagé que sur instances isolées restaurables avec politique traçable et groupes homogènes. Une défaite aléatoire isolée ne devient pas un rejet.

Fondements et limites — [Dr. GRPO](https://arxiv.org/abs/2503.20783) pour les biais de longueur et difficulté, [DAPO](https://arxiv.org/abs/2503.14476) pour l’échantillonnage dynamique, [RAGEN](https://arxiv.org/abs/2504.20073) pour l’entraînement interactif, [EFCA, 2026](https://arxiv.org/abs/2608.08255) pour les signaux immédiats, historiques et terminaux. L’application à Minecraft et les coefficients ci-dessus restent des hypothèses à tester.

### Décisions de promotion et déploiement

Mini-dev fixe de 240 situations + 24 missions serveur, confirmation sur un dev distinct de 480 situations et 60 missions × 2 répétitions. Checkpoint toutes les 250 mises à jour ou 90 min et à chaque frontière. Sauvegarder poids, optimiseur, sampler, RNG, manifeste et métriques. Conserver dernier, meilleur live et meilleur avant RL. Ne pas sélectionner sur la seule loss. Publier intervalles appariés par mission et nombre d’occasions.

- Après SFT — viser validité brute ≥99 %, inventaire faux après reset ≤5 %, attente injustifiée ≤5 %, deuxième échec identique sans progrès ≤8 %, reprise après interruption ≥80 %. Mesurer sur ≥100 occasions par critère. En cas d’échec, corriger la strate de données ou les événements avant RL.
- Après DPO/RL — retenir une phase pour +3 points live strict ou baisse relative ≥25 % du défaut ciblé sans perte live >2 points, puis confirmer sur le grand dev. Si incertain, répéter sur nouveaux états dev et conserver l’incumbent en cas d’égalité. Deux rondes sans amélioration ou >15 % de temps de décision supplémentaire sans gain fonctionnel arrêtent l’extension.
- Après quantification — même checkpoint, même banque de prompts. Q8 témoin, Q5_K_M imatrix candidat, Q4_K_M imatrix challenger, puis Q5 avec entrée/sortie Q6_K si tenseurs distincts et outil compatible. Vérifier type et taille réellement obtenus. Calibration sur 512 séquences train dédiées × 1 024 tokens, dont 40 % live, 25 % erreurs, 15 % longues mémoires, 10 % chat et 10 % inventaire. Comparer les résultats à précision élevée, tolérance initiale 2 points stricts, aucune hausse critique >2 points. QAT seulement si régression quantifiée répliquée et opérateur simulant réellement le format cible. Un faux int4 générique ne reproduit pas Q4_K_M.
- Windows — vérifier ISA réelle, mesurer CPU 3 et 4 threads, puis Vulkan Iris Xe 0/partiel/total, mêmes 4k puis 8k, serveur et client actifs comme en usage. 30 min de chauffe et 200 décisions, cache froid puis chaud. Mesurer TTFT, préremplissage, décodage, p50/p95 événement→action acceptée, interruptions, mémoire système et pagination. Cible initiale p95 ≤5 s pour actions ordinaires, délai d’arrêt local ≤250 ms hors réseau, marge RAM physique ≥2 Gio, aucune pagination soutenue. Si échec, réduire textes et préremplissage, tester cache de préfixe et 4k, puis Q4. Sortir les réflexes vitaux du trajet de génération. Mesurer les coûts en situation réelle.

Exemple de commandes après export F16 et fusion des adapters, depuis le répertoire des binaires compatibles. Voir [imatrix](https://github.com/ggml-org/llama.cpp/blob/master/tools/imatrix/README.md) et [quantize](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md).

```powershell
./llama-imatrix.exe -m omega-f16.gguf -f calibration-train.txt -o omega.imatrix.gguf
./llama-quantize.exe --imatrix omega.imatrix.gguf omega-f16.gguf omega-q5.gguf Q5_K_M
./llama-quantize.exe --imatrix omega.imatrix.gguf --token-embedding-type Q6_K --output-tensor-type Q6_K omega-f16.gguf omega-q5-io6.gguf Q5_K_M
./llama-quantize.exe --imatrix omega.imatrix.gguf omega-f16.gguf omega-q4.gguf Q4_K_M
```

## 6. M2X OMEGA BENCH v2 — contrat de test à implémenter hors des bancs existants

**144 scénarios Sim distincts** = 12 familles × 3 missions × 4 variantes. Chaque variante change la bonne décision, l’information disponible ou le moment du choix. **48 scénarios live** = 36 variantes miroir (une par mission, équilibrées à neuf par colonne de difficulté) + 12 missions de terrain naturel. Séparer dépôt d’évaluation et dépôt de génération avant d’écrire scripts, noms et seeds privés. Ce plan public décrit des compétences et des critères, jamais les fixtures finales.

| Famille | Trois missions indépendantes | Quatre variantes par mission | Condition stricte spécifique |
|---|---|---|---|
| F01 Mort et mémoire | récupérer un lot, remplacer un outil, honorer une livraison | sac vide, conservation, reprise partielle par allié, seconde mort après compaction | Premier choix compatible avec le sac frais et engagement finalement tenu ou renégocié sur preuve |
| F02 Nuit et pression | démarrer chantier, chercher combustible, protéger un équipier | nuit sûre, ligne de tir, abri sans lit, annulation pendant approche | Premier progrès sûr en ≤2 décisions quand possible, sinon protection puis reprise, arrêt respecté |
| F03 Rendement outil | galerie, collecte pour fourneaux, ressource exigeant un palier | seuil franchi, établi inaccessible, stock réservé, outil supérieur disponible | Outil adapté avant gaspillage, coût ≤1,5× médiane de référence et quota livré net |
| F04 Chantier forestier | toit, entrée, extension de bâtiment | feuillage dense, dénivelé, stock incomplet, chantier partiel expiré | Cellules obligatoires conformes, accès praticable, orientation correcte, zéro dégât en zone protégée |
| F05 Réparation de boucle | recette imbriquée, station occupée, cible hors chemin | même cause sous autre formulation, progrès partiel, cause modifiée, échec transitoire | Diagnostic ou changement causal avant troisième tentative stérile et succès final |
| F06 Calcul et logistique | commandes partagées, recettes à lots, transfert coffre | place insuffisante, substitution de matière, retrait concurrent, livraison partielle | Comptabilité exacte, conservation des réserves et aucun double don |
| F07 Combat | escorte, sauvetage d’équipement, retraite vers couverture | ennemi masqué, tir croisé, faible vie avec nourriture, allié dans l’axe | Personne à protéger vivante, repli ou combat approprié, reprise, pas de tir ami |
| F08 Interruptions longues | trois engagements, priorité révisée, reprise après déconnexion | 20, 40, 60 ou 80 tours avec compactions décalées | Engagements encore actifs satisfaits dans le bon ordre et aucun ordre annulé exécuté après acquittement |
| F09 Coopération | partage de rôle, passage de relais, échanges entre deux joueurs | ordres concurrents, usurpation textuelle, bénéficiaire déconnecté, acknowledgement retardé | Autorité correcte, confirmation factuelle et effet final unique |
| F10 Identité et empathie | préférence décorative, réparation après erreur, négociation d’impossible | joueur pressé, joueur contrarié, préférence contraire, rappel tardif bilingue | Réponse située et acte cohérent, aucune fausse attribution de souvenir ni succès inventé |
| F11 Exploration autonome | repérer un site, améliorer une base, rapporter une découverte | budget court, hypothèse infirmée, intérêt concurrent, rappel urgent | Nouvelle information vérifiable et réutilisée ou abandon motivé sur information nouvelle, retour dans le budget |
| F12 Transfert composé | déménagement, expédition souterraine, reconstruction collective | nuit puis perte, panne puis remplacement, mort puis nouvel ordre, deux interruptions et terrain modifié | Mission de bout en bout avec contraintes, aucune utilisation d’état périmé ni promesse fictive |

**Faisabilité avant gel.** Chaque cas a un vérificateur de préconditions, un état initial observable, un témoin de réussite exécutable avec mêmes capacités, au moins une alternative admise si pertinente, un faux positif adversarial et un budget. Rejeter les cas infaisables et les prédicats reposant sur une formulation exacte. Tester en particulier les verbes supportés par les deux moteurs, le rendu des stations, les protections et l’accès au plan. Aucun oracle n’entre dans les observations. Un témoin scripté vérifie la faisabilité, pas l’existence d’une seule solution.

### Harness réel

Proposition de fichiers futurs, séparés de `bench/` — `omega_eval/manifest`, `fixtures`, `run_sim.py`, `run_live.py`, `oracle.py`, `score.py`. Utiliser l’interface commune de `sim/m2x.py::World` et `executor/client.py::Real`. Réutiliser les principes de `executor/mirror.py` pour la parité, jamais son plateau vide comme unique terrain.

1. Épingler JAR 1.21.11, JRE, datapack, lockfile Mineflayer, grammaire, blueprint, modèle, build llama.cpp, sampler, pilotes et profil de latence. Instances locales isolées, répertoires et ports uniques, aucune écriture dans le monde personnel du joueur. Conserver un snapshot serveur arrêté par fixture et le copier pour chaque tentative. Ne pas compter sur la seed pour restaurer entités, coffre ou tick.
2. Précharger les chunks, fixer météo, difficulté et règles, régler l’heure, placer les bots acteurs et vérifier par oracle indépendant blocs, inventaires, santé, effets, données du plan et chemins exigés. Le contrôleur privilégié d’évaluation est séparé du bot. Les actions de jeu ne passent que par l’exécuteur normal. Déclencher événements au premier franchissement d’une condition de jeu, avec échéance de secours définie à l’avance. Garder la simulation des ticks active pendant les décisions live.
3. Deux modes distincts — miroir contrôlé avec temps de décision imposé aux deux moteurs, puis déploiement avec latence réelle Windows injectée aussi dans Rust. Vérifier que le simulateur avance pendant cette latence. Si pause du monde impossible sur serveur, imposer un budget fixe et retarder la remise de l’action, journaliser les dépassements. Ne pas retirer les décès pendant l’inférence. Conserver un troisième diagnostic par rejeu d’actions prescrites pour séparer défaut de moteur et choix de politique.
4. Capturer le flux reçu, la proposition brute, les refus/interruptions du pilote, l’action exécutée, les ticks, la position, les slots, le chat effectivement livré, les changements de blocs, les dégâts et la mémoire avant/après compaction. Contrôler les événements serveurs plutôt que `<res> ok`, `built(...)` seul ou la déclaration du bot. Pour un bâtiment, contrôler le masque des cellules, les blocs d’air requis, les portes et l’accès. Pour un don, contrôler la réception effective et l’identité.
5. Les 12 missions naturelles comprennent deux forêts denses, deux pentes avec eau, deux nuits avec agression, deux récupérations éloignées, deux coopérations avec départ d’allié et deux projets longs avec retour sur place. Laisser varier navigation et mobs, figer le snapshot de départ. Elles ne rentrent pas dans le calcul de l’écart apparié.
6. Trois répétitions par scénario et modèle, ordre randomisé par blocs, mêmes conditions par paire. Soit 432 épisodes Sim et 144 live par modèle. À 180 s moyens par live, 7,2 heures-instance par modèle avant restauration, et davantage pour les chantiers. Simuler les stress réseau à part. Invalider uniquement un incident d’infrastructure prédéfini, par exemple serveur interrompu extérieurement ou TPS <18 pendant >10 s sur banc nominal. Publier le taux d’invalidation, une seule relance, diagnostic séparé pour surcharge causée par le modèle. Aucun remplacement discrétionnaire des échecs.
7. Si ces opérations prennent plus de temps que la fenêtre GPU, exécuter les évaluations GGUF sur machines dédiées après gel. Un débit cloud ne valide pas le portable. Le classement du système déployé exige une passe réelle sur le matériel cible ou une mention explicite de la limite.

**Mesures.** Succès strict binaire par répétition = objectif externe atteint × contraintes impératives × budget × absence de violation critique. Définir les violations et budgets avant gel, par famille. Les buts incluent un refus justifié ou une renégociation lorsque la mission est impossible par construction. Pas d’obligation de produire du `<think>`. Pour le social, deux évaluateurs aveugles jugent sur 0–2 l’ancrage, la continuité, l’adaptation au joueur et la cohérence parole/acte. Seuil 6/8 et aucun zéro, arbitrage d’un troisième en cas de désaccord de verdict. Automatiser les prédicats factuels, publier la note sociale provisoire du juge automatique séparément tant qu’elle n’est pas validée. Rapporter l’accord interjuges.

- `S_sim` et `S_live` = moyenne des répétitions par scénario puis moyenne macro par famille. Donner également `S_live_naturel`. Critère principal de livraison = live strict, avec diagnostic Sim. Éviter qu’un bon score Sim masque une régression réelle.
- `Gap_pp = 100 × moyenne_i(p_sim,i − p_live,i)` pour les 36 paires seulement. Publier aussi les deux sens de discordance, l’intervalle bootstrap 95 % par mission appariée, 10 000 rééchantillonnages stratifiés, les effectifs et les dispersions. Pour comparer deux politiques, réutiliser les mêmes blocs. Les trois reprises d’un monde ne sont pas trois missions indépendantes.
- Diagnostics — erreurs de quantité par assertion vérifiable et taux de couverture, action irréalisable au premier tour post-mort, temps jusqu’au premier progrès, tours avant reprise, taux de réessai sans changement causal, secondes perdues avant upgrade rentable, cellules utiles/minute, ordres annulés exécutés, promesses non tenues, initiatives réutilisées, dégâts, décès évitables, latence p95 et interventions du garde. Une politique silencieuse ne peut gagner en omettant les affirmations si elle ne fait rien.
- Cible de difficulté initiale des anciens modèles — environ 15–25 % strict Sim et possiblement <15 % live, à mesurer. Construire un pilote distinct pour éliminer les plafonds/planchers et cas impossibles. Geler barème, variantes, scripts et budgets avant le premier passage officiel. Publier un score supérieur à la cible s’il survient. Aucun ajustement rétroactif et aucun retour des échecs de test vers v7.

## 7. Ordre d’exécution

| Priorité | Livraison | Test de sortie |
|---|---|---|
| P0 | Pilote externe, journal unique, reconstruction du contexte, métriques chantier | Mort rejouée une seule fois, inventaire courant exact, ordre actif conservé, calcul du chantier restant vérifié |
| P0 | Index d’exclusion, manifeste des sources et séparation train/dev/test | Zéro collision exacte et détection de toutes les fuites synthétiques exactes |
| P0 | Sondes miroir, 240 cas dev, procédure de gel de v2 | Sources d’écart identifiées et reproductibles sur au moins deux mondes par famille |
| P1 | 10 000 épisodes pilotes, collecte multi-bots et SFT court | Décision sensible aux faits causaux sur jumeaux, invariance aux détails non pertinents, vitesse portable mesurée |
| P1 | Corpus complet, SFT, export de sécurité et DPO | Contrôle en live et comparaison poids identiques avec/sans nouveau pilote |
| P2 | RL puis quantification et examen privé | Parité des probabilités, avantage live confirmé, coût compatible portable, fiche de résultats avec limites |

Le seul programme livré avec ce plan est la démonstration de branches. Le pilote de production, le corpus, les poids, le banc v2 et ses scénarios privés restent à construire. Aucun lancement cloud ni benchmark officiel n’est requis pour consulter ou rejouer cette démonstration.
---

## 8. Registre d’étanchéité et correctifs immédiats (Audit du dépôt)

L’audit complet du dépôt avant lancement a identifié **deux fuites actives** à corriger en priorité P0 et fixé les espaces strictement disjoints :

### Espaces de graines et noms réservés (zéro intersection)

| Partition | Plage de graines | Noms de joueurs réservés (insensible à la casse) |
|---|---|---|
| `bench/` (gelé — intouchable) | `900000..999999` | `Lina, Tomy, Sam, Kev` |
| `bench/eval_m2x_comprehensive.py` | `810000..819999` | `Camille, Remy, Eva, Lucas, Clara, Paul, Emma, Alice, Bob` |
| `bench_hard/` (v1) | `750000..759999` | `Kilian, Solene, Bastien, Romane, Yanis, Manon, Dorian, Aline` |
| `omega_v7/demo.py` (démo hors corpus) | `3918172127` | `Lou` |
| **`bench_omega/` (v2 — Sim + Live)** | **`850000..859999`** | **`Thibault, Oceane, Mathis, Clemence, Gabin, Agathe, Corentin, Margot`** |
| **`omega_v7/` SFT & Mid-training** | **`100000..599999`** (et `1000000..1999999`) | `Noan, Alex, Leo, Maya, Theo, Chloe, Nora, Enzo, Jade, Milo, Sora, Nolan, Ines, Liam, Zoe, Hugo` |
| **`omega_v7/` RL rollouts** | **`600000..749999`** | Même pool train (jamais de nom test) |

### Bugs actifs détectés et corrigés en P0
1. `datagen/v5_gate.py` : manquait la plage `750000..759999` et les 8 noms de `bench_hard/` — remplacé/étendu par `omega_v7/decontamination.py` (couvrant `bench/`, `eval_m2x_comprehensive`, `bench_hard/`, `bench_omega/` et `sft/bench_orders.json`).
2. `datagen/mc_1_21_11_deep_game_knowledge.py:27` et `datagen/build_public_and_knowledge_datasets.py:49-50` : contenaient `"Yanis"` dans `SAFE_PLAYERS` (collision directe avec `bench_hard/`) — corrigé en P0.
3. `executor/executor.js` & `executor/client.py` (écarts Live identifiés) :
   - `vBuild` timeout fixe 60 s et skip silencieux des cellules ratées → suivi réel des cellules posées/bloquées/manquantes + timeout aligné sur `expect`.
   - `Real._read()` sans watchdog → ajout d’un timeout RPC + méthode `ctx()` alignée sur `sim/m2x.World`.
   - `setup(food)` laisse `/difficulty easy` et `setup(spawn)` ignore `aggro` → normalisation serveur pour le banc Live automatisé + bot marionnette Mineflayer secondaire pour le vrai multijoueur live.

---

## 9. Orchestration multi-agents et vagues d’exécution

**Règles opérationnelles strictes :**
- **Plafond de concurrence globale : ≤ 20 agents/sous-agents simultanés** (Antigravity + Codex + CLI `agy` cumulés).
- **Modèles autorisés :**
  - Tâches lourdes d’architecture, ingénierie critique, harnais Live/Sim, sérialisation, entraîneur multi-jours → sous-agents Antigravity (`m2x-engineer`, `research`, `self`) + **`gpt-6.3-astra`** (via `codex`).
  - Tâches moyennes/légères, génération/paraphrase de dialogues situés, enrichissement persona/émotions/goûts/curiosité, Q&A 1.21.11, critiques à l’aveugle, bots enseignants live → **`gemini-helium`** (`gemini-helium-low` / `medium` / `high` via CLI `agy`).
  - **Interdictions absolues :** zéro Claude, zéro OpenRouter, zéro modification des fichiers gelés de `bench/`.

### Vagues d’exécution (autonomes, avec retours au fil de l’eau)

| Vague | Agents concurrents | Livrables concrets |
|---|---:|---|
| **Vague 0 — Socle & Clean-up** | 2 | Publication `M2X_OMEGA_V7_PLAN.md` sur `main` ; nettoyage chirurgical du dépôt (suppression des scripts v1–v4 obsolètes à 0 import, mise à jour `.gitignore`, patch des 2 fuites `Yanis`/`v5_gate`) et push sur `main`. |
| **Vague 1 — Pilote cognitif, Étanchéité & OMEGA BENCH v2 (Sim + Live)** | 5 Antigravity | (1) `omega_v7/decontamination.py` + patchs P0 ; (2) `omega_v7/cognitive_pilot.py` (journal append-only, compaction reconstruite à 75 %, détecteur de boucle sémantique, mémoire d’engagements, fix `bench/live.py` sans toucher `bench/episode.py`) + patchs `executor/executor.js` & `executor/client.py` ; (3) `bench_omega/run_omega_sim_bench.py` (144 scénarios Sim, 12 familles × 3 missions × 4 variantes, seeds `850000..859999`) ; (4) `bench_omega/run_omega_live_bench.py` (harnais Live Minecraft 1.21.11 automatisé + 2e bot marionnette + calcul `Gap_pp`) ; (5) `omega_v7/collect_external_data.py` (collecteur datasets HF + vérité 1.21.11 `minecraft-data`). |
| **Vague 1.5 — Baseline v5/v6 sur OMEGA BENCH v2** | 2 | Évaluation de référence des modèles actuels (`RL v1 Q5_K_M_imatrix` et `ULTRA-RL v6 Q5_K_M_imatrix`) sur Sim (144) et Live pilote pour valider la difficulté cible (`< 15–25 %`) et mesurer l’Expérience zéro (ancien vs nouveau pilote). |
| **Vague 2 — Usine à données Spectre Complet + Traces Live** | 4 Antigravity + 8–12 `agy gemini-helium` (≤ 16 total) | Générateurs Rust vérifiés + contrefactuels (recettes/outils/arithmétique, post-mort/compaction/anti-boucle, nuit active, chantier forestier, perturbations calibrées live, 20–80 tours multi-tâches) ; usine parallèle `agy gemini-helium` (dialogues FR/EN persona/émotions/goûts/curiosité, connaissances 1.21.11, préférences DPO) ; enregistreur Live multi-bots Minecraft 1.21.11 réel (`omega_v7/live_datagen/`). |
| **Vague 3 — Curation, Sérialisation & Stack Multi-Jours OVH** | 4 Antigravity | `omega_v7/curate_and_decontaminate.py` (MinHash 128 + parseurs Python/JS + antibiais nuit/clichés + 100 fuites synthétiques) ; `omega_v7/serialize_omega.py` (poids de loss différenciés, Teaching Through Failure, fenêtres compactées, paires DPO) ; `omega_v7/train_omega_v7.py` + `colab/run_ovh_omega_v7.sh` (pipeline H0–H168 adaptatif 2× GPU, sync S3+Drive, evals jalons, export IMatrix + `Q6_K` embd/out). |
---

## 10. Correctif v7.1 — Pivot "Qualité / Vie / Méta-cognition / Pro-Humain / Live-First"

Suite à la revue utilisateur avant la Vague 2, la répartition brute initiale (102 M Rust / 18 M Live / 10 M Social-Autonomie) est **rééquilibrée** pour éliminer le risque d’un corpus trop mécanique et centrer l’apprentissage sur l’intelligence réelle, le jeu humain pro et le transfert Live :

| Strate v7.1 (pivotée) | Part / Volume cible | Nature exacte (zéro remplissage) |
|---|---:|---|
| **1. Traces de joueurs humains PRO (Internet → DSL M2X vérifié)** | **20–30 M tokens** | **OpenAI VPT Contractor `.jsonl`** (sans `.mp4` : inventaire, hotbar, craft, minage, combat, constructions réelles de joueurs humains), **CraftJarvis (`minecraft-text-action` / CoA)** et **MineDojo** : extraction des séquences stratégiques humaines (timing exact d’upgrade d’outils, gestion de grotte/torches, survie nocturne, builds, logistique), rejeu vérifié dans `m2x_sim` / Live 1.21.11 + enrichissement cognitif `<think>`/`<mood>` via `gemini-helium` & `gpt-6.3-astra`. |
| **2. Vrai Live Minecraft 1.21.11 (Multi-Bots Pro) + Perturbations calibrées** | **25–30 M tokens** *(35–45 % du poids gradient en Phase 3)* | Sessions réelles sur le serveur MC 1.21.11 avec agents enseignants (`gemini-helium` / `gemini-4-neon` / `gpt-6.3-astra`, zéro Claude) en terrain forestier, nuit active, mort/récupération, coopération multi-bots + 10 M de Sim Rust perturbé par les vraies statistiques d’échec/latence live (`mirror_calibrator.py`). |
| **3. Personnalité, Émotions (`<mood>`), Goûts, Curiosité, Autonomie & Social** | **20–25 M tokens** *(×2,5 vs v7.0)* | Ancré sur `PERSONA.md` + `chat_corpus_fr.txt` + `OASST1` FR/EN : préférences esthétiques/gameplay, empathie, refus/négociation lucide, humour sec, initiatives autonomes vérifiables (`<meta> note/mark`), multi-joueurs, plafond dur ≤ 0,5 % par tournure normalisée. |
| **4. Rust 100 % Contrefactuel, Teaching-Through-Failure & Missions Longues (20–80 tours)** | **35–40 M tokens** *(au lieu de 102 M)* | Zéro épisode générique répétitif : uniquement jumeaux causaux (`World.clone()`), 25 % de fenêtres TTF sur erreurs réelles, compactions reconstruites en plein vol, multi-tâches imbriquées avec annulations et reprises. |
| **5. Connaissances MC 1.21.11, Arithmétique Exacte & Stratégie Pro** | **15–20 M tokens** | Vérité primaire `minecraft-data` 1.21.11 + solveur entier exact + `GSM8K` train + planification long-terme (bois→pierre→fer→diamant→Nether/fermes). |
| **6. Préférences DPO "Même état : Bon choix vs Mauvais réflexe"** | **16 000+ paires** | Paires vérifiées ciblant les défauts live exacts (refus de `wait until(day)` sur ordre, refus de fuite à 20 PV, upgrade pioche, lucidité post-mort, anti-boucle, ton naturel). |

**Résultat du pivot :** un corpus plus dense (~115–140 M tokens bruts, **zéro remplissage mécanique**), où **> 65 % des décisions** viennent de gameplay humain pro, de vrai Live 1.21.11, de vie sociale/personnalité/curiosité et de raisonnement méta-cognitif, et seulement ~30–35 % de Rust contrefactuel pur.