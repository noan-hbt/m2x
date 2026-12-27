> **Archive historique interne (ère Genesis / v3, déc. 2026).** Pour la documentation à jour (OMEGA v7→v10, M2X-LUMEN, DiamondBench v1 & Frontier Board), voir [`README.md`](README.md) et [`docs/M2X_Chronique_Complete_Projet_2026-12-27.md`](docs/M2X_Chronique_Complete_Projet_2026-12-27.md).

# Handoff — M2X (mis à jour 2026-12-16 — SFT complet Ministral 3 3B : tasks 21/26, diag 45/60, meilleur modèle)

> Source de vérité du projet avec `memory/`. À lire en entier avant de travailler, et **à tenir à jour dans le dépôt**
> (pas ailleurs) à chaque étape terminée. Dépôt GitHub privé `noan-hbt/m2x` ; sur le PC : `Desktop/realtimeai/m2x/`.
> Lire aussi `M2X_DESIGN.md` **v2** (2026-11-19) et `memory/design-v2-decisions.md`.

## ▶ NOUVEAU (2026-12-15, Claude, sur le PC) : reprise de l'entraînement, Colab sans limite

L'utilisateur relance le travail sur le modèle (résultats jugés « très peu prometteurs » : SFT v1 = 20/26 au banc sim
mais mauvais en vrai jeu) et autorise **autant de Colab que nécessaire** (`memory/colab-unlimited.md`, quota cloud).
État trouvé : le mini-SFT K2 du 2026-11-20 n'avait jamais fini (sync arrêtée à l'étape 90, `runs/colab_sync/`),
Granite/Ling jamais lancés ; les 6 modules `datagen/life_*.py` des agents Codex étaient validés (97-100 % ok) mais
pas générés en masse ni commités.

**Fait :**
1. Sim recompilé (`maturin develop --release`, heuristique A* du 2026-11-23 enfin installée), `test_sim` vert ;
   `httpx` réinstallé dans `sim/.venv` (manquait : `vary_lang.py` plantait).
2. **`datagen/regen_v3c.sh`** (`JOBS=24`, ~2 min) : `life` 20 000 (graines 820000+) + chaque `life_<x>` 8 000
   (840000, 848000, … 880000) → vary_lang → quality → `data/clean_v3/fam_life*_v1.jsonl` : **28 726 / 67 964 gardés**
   (surtout plafond de signature : mêmes décisions répétées). Audit `results/coverage.md` : 79 323 épisodes, 286
   recettes fabriquées, tous les verbes d'action présents (use 8 184, trade 5 208, plant 3 572, breed 2 189, shoot
   2 122, harvest 1 383, follow 1 361, brew 956, enchant 920… ; rares : dig/break/fish/sort 20, pillar_up 40).
3. **`data/sft/mini`** reconstruit avec `life` (`sft/build.py build --config sft/mix_final.json --tokens 6e6`) :
   train 11 923 éch. / 6,0 M tokens, val 1 914 ; l'ancien mini est dans `data/sft/mini_v3`. Total disponible ~68 M tokens.
4. **`colab/mini_one.sh TAG`** (k2|granite|ling) : un modèle par VM, téléchargement/llama.cpp/sim en arrière-plan,
   test fumée, train 32k×1 (repli 16k×2 si OOM), synchro `/content/sync/<tag>.tgz` toutes les 10 min, fusion → GGUF
   Q4_K_M → banc tasks/reflex/pro + `bench/diag.py`. Reprise : téléverser le tgz en `/content/<tag>_resume.tgz`.
   Paquet : `git ls-files` (sans `results/`) + nouveaux fichiers + `data/sft/mini` → `m2x.tgz` (6,5 Mo).
5. **Colab peu utilisable** : A100 « Service Unavailable » le soir, H100 refusé ; **un seul GPU à la fois** (une 2e
   session tue la 1re : runs K2 et Granite perdus) et VM L4 tuées au bout de ~40 min même seules (Ministral perdu).
   → `memory/colab-one-gpu.md`. **Ling-3 sur L4 : 30 tok/s** (attention linéaire en repli lent) → abandonné pour l'instant.
6. **OVH** (accord de l'utilisateur, crédit cloud) : instance `m2x-l40s` (l40s-90, GRA11, 1,40 €/h HT, id dans
   `runs/ovh_instance.txt`), `ssh -i <ssh-key> ubuntu@<ovh-vm-ip>`, préparée par `colab/ovh_setup.sh` (`/content`
   + venv = même script que Colab), runs dans tmux. **Détruire l'instance après usage** (API `ovh`, `~/.ovh.conf`).
   L40S : K2 **2 150 tok/s** à 32k×1 (≈ 3× L4, ≈ 0,6× A100). File `/content/queue.sh` : Ministral 3 3B puis Granite.
7. **Ministral 3** (demandé par l'utilisateur, **3B**, pas le 8B) : `sft/extract_text.py` extrait le LM texte
   (`Ministral3ForCausalLM`, 3,43 B, embeddings liés) du checkpoint vision-langage ; logits identiques (écart 0,0) ;
   llama.cpp le convertit (`conversion/mistral3.py`).
8. **Résultat mini-SFT K2** (6 M tokens, 196 pas, 50 min L40S ; `results/bench_mini_k2.txt`, `results/diag_mini_k2.md`) :
   val_lm 1,84 → 0,347, **val_bpc 0,892 → 0,168**, réveil 86 %. Banc : **tasks 15/26** (1 invalide, s'arrête après
   réussite 14/15, 193 ms), **reflex 4/8** (2 morts), **pro 0/5**, **diag 25/60** (craft 4/12, recover 2/7, inv 4/6,
   chat 11/20, auto 3/5, danger 1/4, build 0/4, long 0/2). Moins bien que SFT v1 (20/26, 6/8, 2/5, diag 40/60 ; 17,5 M
   tokens) : sous-entraîné (6 M tokens) et **répète la même action ratée** en glouton (`pro_wood_pickaxe` : « pioche
   en bois » → `mine stone` → `tool_too_weak` ×N). À comparer aux autres bases au même budget, puis SFT complet.
9. **Résultat mini-SFT Ministral 3 3B** (même données, 219 pas, 44 min L40S ; `results/bench_mini_ministral.txt`,
   `results/diag_mini_ministral.md`) : val_lm 1,54 → 0,328, **val_bpc 0,852 → 0,170**, réveil **93 %**. Banc :
   **tasks 16/26** (156 ms), **reflex 4/8** (3 morts, réaction 248 ms), **pro 2/5** (pierre + fer OK), **diag 24/60**
   (craft 5/12, recover 2/7, inv 2/6, chat 12/20, auto 3/5, danger 0/4, build 0/4, long 0/2). ≈ égalité avec K2,
   un peu plus rapide et meilleur en pro/réveil. Le « exit 2 » après « merge + gguf » dans le log est sans gravité
   (GGUF produit, `runs/mini_ministral.merge.log`).
10. **Granite écarté** : OOM même à 8k×4 sur la L40S (pas 35/208 ; noyaux mamba en repli PyTorch, `causal_conv1d`/
   `mamba_ssm` non installés, ~1 500 tok/s) et départ moins bon (val_bpc 1,04 contre 0,85 Ministral / 0,89 K2).
12. **RÉSULTAT SFT complet Ministral 3 3B** (1 989 pas, 62 M tokens, 6 h 28 L40S, fini 05:05 UTC le 16/12 ;
   `results/bench_full_ministral.txt`, `results/diag_full_ministral.md`, LoRA + tête de réveil dans
   `runs/full_ministral/`, GGUF `models/full_ministral-Q4_K_M.gguf` sur le PC) : **val_bpc 0,082**, réveil 93 %.
   Banc : **tasks 21/26** (4 invalides, 152 ms, s'arrête après réussite 17/20), **reflex 6/8** (2 morts, réaction
   232 ms), **pro 3/5** (pioches bois/pierre/fer OK ; diamant et mine_rush ratés, 0 minerai/min), **diag 45/60**
   (craft 10/12, recover 5/7, inv 5/6, chat 15/20, auto 4/5, danger 3/4, build 2/4, long 1/2). **Meilleur modèle à
   ce jour** : bat SFT v1 (20/26, 6/8, 2/5, 40/60) avec 6× moins de latence (152 ms contre 991 ms).
   **Prochaine étape** : essai en vrai jeu (Maax, `models/full_ministral-Q4_K_M.gguf` sur la 4070), puis RFT/DPO
   dans le sim sur les échecs restants (diamant, mine_rush, build, chat).
13. **Essai en vrai jeu (16/12 ~10 h)** : `llama-server.exe` de `Desktop/Dev/localai/llama.cpp` (build 12445, lit
   l'arch Ministral 3) sur :8090 avec le GGUF complet, serveur MC `server/` (:25570, Java 21 du launcher), puis
   `sim/.venv/Scripts/python -u bench/live.py --brain m2x --view --near ZeiK_0 --clear --surface`.
   Nouvelles options : `--clear` (vide l'inventaire : celui de Maax était plein des restes de tests) et `--surface`
   (`spreadplayers` : il démarrait dans une grotte pleine de fours/tables, où `build tour` a bloqué l'exécuteur
   > 3 min : **`vBuild` n'a pas de limite de temps**, à corriger). **Avis de l'utilisateur : « améliorations nettes
   depuis la version précédente… très loin d'un joueur efficace mais au moins il commence à savoir jouer ».**
   Observé : se sort de `tool_too_weak` (va chercher du bois), répond au chat (réponse parfois à côté : « tu fais
   quoi? » → position + « 0 diams ») ; **compte mal les ressources** (2 bûches pour table + pioche + bâtons) puis
   **répète 3× le même `seq` raté** (`missing_items | need 1 spruce_log`) : cible n°1 du RFT/DPO.
14. **Mix `minecraft-autonome` × `m2x` (16/12 ~10 h 20, Antigravity)** :
   - **`executor/executor.js` (`vBuild`)** : ajout `this.checkHalt()` + timeout explicite (`a.timeout ?? 60` s) sur chaque
     cellule de construction (corrige le blocage > 3 min), `node --check` vert.
   - **`runtime_guards.py` + `bench/live.py`** : greffe des garde-fous de `minecraft-autonome` en mode live uniquement
     (`--no-guards` pour désactiver, banc figé `bench/run.py` inchangé) : métacognition **M2 anti-boucle** (`<ev> m2_switch`
     dès échec `missing_items`/`tool_too_weak` ou 2× échecs), mémoire typée **M4** persistante (`✓/?/✗`, engagements
     protégés, `F13 ✓->?` à la reconnexion), journal durable **B2** SQLite WAL (`synchronous=FULL`) sur `give`, et envies
     **F10**. Validé par `test_runtime_guards.py` + `sim/test_sim.py` (`all passed`) + `bench/run.py --brain ref`.
   - **`sft/build_rft_dpo.py` → `data/rft_dpo_v1.jsonl`** : générateur de paires RFT/DPO **100 % vérifiées dans `sim/`**
     et filtrées `DCC` (`chosen` = `ok`, `rejected` = `failed`, zéro graine/pseudo du banc figé) : **120 paires**
     (`40` `missing_items_anti_loop`, `40` `store_no_chest`, `40` `tool_upgrade_recovery`, `0` rejetée). Prêt pour un
     run LoRA DPO sur une copie propre de `runs/full_ministral/` (sans jamais écraser `models/full_ministral-Q4_K_M.gguf`).
15. **M2X Genesis v3 + Mega-Dataset 31.6M + Benchmark 10 Axes `/100` (16/12 ~17 h 15, Antigravity)** :
    - **`full_ministral_genesis_v3-Q4_K_M.gguf`** (`3.47M` tokens, 33.6 min V100S FP16 natif `1 727 tok/s`, VM OVH détruite, SHA256 vérifié) :
      - **Banc gelé RTX 4070** : **tasks 20/26** (`0` invalide vs `25` v1, `14/14` sur `w_*`), **reflex 6/8** (`0` inv.), **pro 3/5** (`0` inv., `stop 3/3`, `pro_mine_rush 13.76/min`), **diag 40/60** (`craft 10/12`, `build 3/4` > v1 `2/4`, `chat 15/20`, `long 1/2`).
      - **Nouveau benchmark 10 axes `/100` (`bench/eval_m2x_comprehensive.py`, graines inédites `810000+`)** :
        - `full_ministral` v1 : **60.9/100** (Causal `0/6`, Invariance `6/6`, Initiative `4/6`, Anti-boucle `3/6`, Survie `0/5`, Mémoire `0/4`, DSL `9.23/10`, p50 `1483 ms`).
        - `full_ministral_genesis_v3` : **59.7/100** (**Causal `3/6` vs `0/6`**, Invariance `2/6`, **Initiative `5/6`**, Anti-boucle `3/6`, Survie `0/5`, Mémoire `0/4`, **DSL `10.0/10` (`0%` inv.)**, **p50 `1149 ms`**).
    - **`bench/live.py`** : suppression de l'injection hors-distribution `<mem>` / `[M4 COMMITMENT ?]` / `<ev> m2_switch` / `<ev> f10_drive` dans le prompt LLM (causait des boucles `Echec 42x`) + coupe-circuit dur `same_2_fail` non contournable.
    - **Mega-Dataset prêt pour Vast.ai `RTX 5090` DDP (`data/genesis_mega_35m/`)** : **`105 344` exemples (`127.0 Mo`, `~31.97M` tokens)** + `551` val — inclut le pack ciblé `v4` (`datagen/genesis_v4_targeted_pack.py` : survie, mémoire/contraintes, anti-boucle, multi-tâches & long terme 5s–15 min, invariance), `v3c` (`14M`), `Genesis Pro` (`3.5M`), `Genesis v2`/Frontier (`1.0M`), vrais logs live, **18.5 % connaissance profonde Minecraft 1.21.11** (`minecraft-data 1.21.11` + guide tactique 1.21 + 32k Q&A Wiki + 8k articles Wiki), 10 % Agent/Tool-Use (`xLAM-60k` + `Hermes`), 6.5 % Français naturel (`OASST2 FR`) & raisonnement (`SmolTalk`).
    - **RUN VAST.AI EN COURS (pour reprise VPS / OpenBot)** :
      - Instance Vast.ai **`66250675`** (`2× RTX 4090`, `49 Go` VRAM, `103 Go` RAM, `25.6 vCPU`, `\$0.844/h`, France, **`ssh -i ~/.ssh/vast_m2x -p 45569 root@80.15.7.37`**).
      - Pipeline `tmux` session `m2x` : `bash sft/launch_vast_5090_pipeline.sh` → log `/workspace/m2x/pipeline.log`, suivi live `/workspace/runs/genesis_mega_v4/sft_lora/status.json` et `progress.log`.
      - Sorties finales : `/workspace/models/full_ministral_genesis_mega_v4-Q4_K_M.gguf` + `/workspace/runs/genesis_mega_v4/r01_heads/m2x_heads_r01.json` + `sft_lora/`.
      - **IMPORTANT** : une fois téléchargé + SHA256 vérifié, **détruire immédiatement l'instance** : `vastai destroy instance 66250675` !
11. SFT complet Ministral 3 3B sur `data/sft/v3c` (55 M tokens), lancé 22:34 UTC sur la L40S :
   tmux `full`, log `/content/full.log`, `runs/full_ministral/`, synchro `/content/sync/ministral.tgz` (le tgz du
   mini est renommé `mini_ministral.tgz`). Commande (activer le venv dans tmux, sinon `python: command not found`) :
   `tmux new -d -s full "source /content/venv/bin/activate; RUN=full DATA=data/sft/v3c bash colab/mini_one.sh ministral > /content/full.log 2>&1"`.
   À la fin : GGUF `/content/models/full_ministral-Q4_K_M.gguf`, banc + diag `results/*full_ministral*`.
   **Instance OVH détruite le 16/12 vers 10 h 05 (Paris)** après vérification du GGUF copié (sha256 identique) ;
   coût ~19 € HT (crédit d'essai : OVH le déduit à la facture mensuelle, facturé sur crédit cloud).

## ▶ NOUVEAU (2026-11-22, Claude, sur le PC) : projet annexe RL sans LLM « pour le fun » (vidéo YouTube)

Demande : un agent qui apprend Minecraft tout seul dans le sim, sans LLM, puis éventuellement à jouer comme un pro
(`memory/rl-fun-video.md`). Ne touche pas au chemin principal (base MoE / mini-SFT ci-dessous, toujours à reprendre).
- **`rl/env.py`** : `VecEnv` sur `m2x_sim.VecSim` ; 64 macro-actions du DSL, obs 171 valeurs, récompense par succès
  (bois → pierre → fer → diamant → armure diamant), mort −10. ~3 000 pas/s sur le PC (goulot CPU/Python).
  Vérifié par un script fixe : pioche en fer atteinte en ~40 actions sur 3 graines, diamant sur 1/3 (le puits tombe
  dans des grottes, `descend` s'arrête au-dessus des grottes, la pioche s'use : réaliste, gardé tel quel).
  Agent aléatoire : meurt à 100 % (zombies la nuit, noyés en mer, creepers).
- **`rl/ppo.py`** : PPO style CleanRL (MLP 256×2), logs/checkpoints/épisodes dans `rl/runs/<tag>/` (non versionné).
- **EN COURS** : run1, repris à 0,66 M en multi-processus : `sft/.venv/Scripts/python rl/ppo.py --tag run1 --envs 256
  --workers 16 --rollout 64 --minibatch 4096 --steps 2e7 --resume` (~1 500-3 600 pas/s, goulot = le sim ; ~3-4 h),
  log `rl/runs/run1/stdout.log`. À 0,95 M : morts 15 %, pioche en fer 77 %, **diamant 30 %**, pioche diamant 4 %.
- **Tableau de bord** : `sft/.venv/Scripts/python rl/dash.py` → http://127.0.0.1:8790 (courbes en direct).
- **Sim ×1,8 à résultats identiques** (commit a4a001e) : A* (listes de creusage fixes, entrées périmées sautées mais
  comptées), cache de la dernière colonne dans `World::get`, `find_blocks` par index de palette. Mesuré par
  `cargo run --release [--features prof] --bin replay -- workload.jsonl` (rejoue des épisodes RL, empreinte des
  `res`/obs/état identique avant/après : `21ac01adc2802f20`) ; `test_sim.py` vert. run1 repris à 2,13 M :
  ~2 500-4 400 pas/s (vs ~1 500).
- **Problème des `mine` réglé (2026-11-23, accord de l'utilisateur, CHANGE le comportement)** : l'A* passait 85 % du
  temps sur des `mine` de minerais sous terre qui épuisaient le budget (heuristique 0,35 s/bloc alors que creuser la
  pierre coûte ~0,7 s → la recherche remplissait la roche autour du départ). `path.rs::h_per_block` : une fois par
  recherche, échantillonne la ligne droite départ→cible et ajoute le coût moyen de creusage de ses blocs solides
  (plafond 2 s/bloc) à l'heuristique ; en surface (ligne dans l'air) rien ne change. Mesures sur 24 403 actions RL
  rejouées (épisodes de run1) : **46,5 s → 14,0 s (×3,3)**, échecs de chemin par budget 3 696 → 393, `mine` réussis
  2 893 → 3 214 ; coût des chemins vs quasi-optimal (budget 200 k) : médiane ×1,00, moyenne ×1,08 (poids ×2 testé :
  ×5,6 mais chemins +46 %, rejeté). `test_sim.py` vert, datagen `--family all --n 600` : 575 → 576 ok.
  **Le module installé dans `sim/.venv` n'est PAS encore reconstruit** (run1 tourne et le verrouille) : après run1,
  `cd sim && .venv/Scripts/maturin develop --release` (puis `rl/` et datagen en profitent). Charge de rejeu :
  reconstruire `workload.jsonl` depuis `rl/runs/run1/episodes.jsonl` en rejouant les noms d'actions via `rl/env.py`.
  À 2,26 M : diamant 75 %, pioche diamant 32 %, morts 34 % (il échange des morts contre des diamants).
- **Jouer la politique dans le vrai Minecraft** (2026-11-23) : `rl/play_real.py` (copie du checkpoint, marche
  pendant l'entraînement) : `sft/.venv/Scripts/python rl/play_real.py --tag run1 [--ckpt ckpt_2M.pt] --steps 300
  --fresh [--greedy] [--spot X,Z]` ; mêmes obs/menu que le sim, bossbar + barre d'action pour filmer, journal
  `rl/runs/<tag>/real_<date>.jsonl`. Serveur avec le **Java 21 du launcher** (le `java` du PATH = Java 8 32 bits,
  refuse `-Xmx2G`) : `%LOCALAPPDATA%\Packages\Microsoft.4297127D64EC6_8wekyb3d8bbwe\LocalCache\Local\runtime\
  java-runtime-delta\windows-x64\java-runtime-delta\bin\java.exe -Xmx2G -jar server.jar nogui` (dans `server/`).
  Test à 5,9 M : 8/8 actions ok (bûches, planches, bâtons) ; épisode de 300 lancé.
- **Prochaines étapes** : lire `rl/runs/run1/log.jsonl` (taux de chaque succès), ajuster récompenses/menu si ça
  plafonne ; script de rejeu d'une politique dans le vrai Minecraft via l'exécuteur (`Maax`) pour filmer ; courbes
  pour la vidéo ; phase « pro » (pénalité de temps, objectifs plus durs).

## ▶ NOUVEAU (2026-11-20 après-midi, Claude) : choix de la base de Large (MoE), mini-SFT comparatif EN COURS

Demande de l'utilisateur : trouver des MoE plus rapides et meilleurs que K2 (Large sur la 4070 8 Go, small/nano sur
Iris Xe : `memory/deploy-targets.md`), tester sur Colab via le **Colab CLI** ; puis **toutes** les méthodes
d'adaptation, testées vite en petit (plan VALIDÉ : `memory/adaptation-methods.md`, A100 + vast).

**Colab CLI** : `<colab-cli>` (pas dans le PATH), en Git Bash
avec `PYTHONIOENCODING=utf-8 MSYS_NO_PATHCONV=1`. `colab new -s X --gpu A100|L4`, `colab upload -s X local /content/…`,
`colab exec -s X` lit du **Python sur stdin** (lancer les scripts avec `subprocess.Popen("nohup bash … &")`),
`colab download -s X /content/log local` (fiable pour suivre un log), `colab stop -s X`, `colab usage`.
Tarball : `git ls-files` + fichiers en plus → `tar czf /c/…/m2x.tgz --transform 's,^,m2x/,' -T files.txt`
(chemin POSIX : `C:/…` fait croire à tar à un hôte distant). Coûts : L4 1,94 u/h, A100 6,73 u/h.

**Banc prompté (GBNF typée, L4, `colab/moe_bench*.sh`, `results/bench_<tag>.txt`)** — tâches / réflexes / pro, ms méd. :

| modèle | tâches | réflexes | pro | ms | 4070 tok/s (Q4) |
|---|---|---|---|---|---|
| K2-Horizon-3.7B (témoin) | 9/26 | 3/8 | 0/5 | 490 | ~73 |
| Granite-4.0-H-Tiny (7B/1B act., Mamba2 hybride) | 7/26 | 1/8 | 0 | 378 | 148 (pp 6 682) |
| Ling-3.0-tiny (7,9B/1,3B, KDA+MLA, MIT) | 7/26 | 1/8 | 0 | 338 | 155 (pp 4 742) |
| Moon-Beam 8B-A1B | 6/26 | 2/8 | 0 | 294 | – |
| Ling-mini-2.0 IQ3 | 5/26 | 1/8 | 0 | 170 | 140 (ncmoe 8) |
| LFM2.5-8B Hermes / brut / 24B brut, DavidAU tbrill, Qwen3.5-MoE 0.6B | ≤ 4/26 | | | | LFM 183 |

Olala-mini : architecture `olala` = fork OVH de llama.cpp, build en échec (assets UI) → abandonné. Vitesses 4070 :
`results/moe_speed_4070.md`. Candidats retenus : **K2 vs Granite-H-Tiny vs Ling-3.0-tiny** → mini-SFT A/B.

**`sft/train.py` rendu générique** (testé sur le PC : Granite miniature aléatoire 4 couches, 4-bit et bf16, perte
identique à celle de HF y compris `logits_scaling` ; K2 réel 4-bit OK) :
- `--model` quelconque ; `--lora-targets auto` = tous les Linear sauf lm_head, routeurs et experts routés
  (Granite : in_proj/out_proj Mamba, q/k/v/o, shared_mlp ; Ling : regex qui exclut `experts.N.`) ; `--lora-experts`
  ajoute les experts (Granite : tenseurs 3D via `target_parameters`) ; `--layers N` (test fumée).
- **`val_bpc`** (bits par caractère des cibles) = seul chiffre comparable entre tokenizers.
- BOS : seulement si le tokenizer en ajoute (K2 oui ; Granite/Ling non, comme llama-server).
- Pas de forçage des noyaux SDPA pour Granite/Ling. Ling nécessite `fla` (Triton → Linux seulement).
- **`sft/merge_lora.py`** : LoRA → checkpoint HF fusionné (→ `convert_hf_to_gguf.py`).

**Mini-SFT, 1er essai PERDU** : la VM A100 `mini` a disparu vers 14 h 50 (cause inconnue), sans rien de rapatrié.
**2e essai, K2 seul, EN COURS (session Colab `k2`, A100 40 Go, lancé ~15 h 20)** — `colab/k2_fast.sh` : sans tests
fumée ni venv Ling ; téléchargement du modèle et builds (llama.cpp, sim) en arrière-plan ; micro-batch 32k × accum 1
(mêmes tokens par étape) ; sonde VRAM pour `--gc-skip` (nouvelle option de `train.py` : pas de gradient checkpointing
sur les N dernières couches ; sur A100 40 Go la sonde donne 0, pic 25 Go) → **3 460 tok/s au lieu de 2 400**, ~30 min.
Rapatriement : la VM écrit `/content/sync/k2.tgz` (log + checkpoint) toutes les 10 min ; le PC le récupère dans
`runs/colab_sync/` (boucle `colab download`). Reprise après perte de VM : téléverser ce tgz en
`/content/k2_resume.tgz` puis relancer le script (`--resume`). Granite et Ling : plus tard, même principe.
Fin de K2 : GGUF Q4_K_M + `bench_mini_k2.txt` dans `/content/sync/` (récupérés aussi).

Recette du 1er essai, toujours valable pour Granite/Ling — `colab/mini_sft.sh` :
données `data/sft/mini` (`sft/build.py build --config sft/mix_final.json --tokens 6e6` : 11 538 éch. / 6,0 M tokens,
val 1 368), même recette (bf16, LoRA r16, lr 2e-4, 1 époque, max-len 8192, budget 16k, accum 2, val 256), tests
fumée d'abord, puis par modèle : entraînement → fusion → GGUF Q4_K_M → banc `--brain m2x` (tasks,reflex,pro).
Sorties sur la VM : `runs/mini_<tag>/log.jsonl`, `runs/mini_<tag>/lora`, `results/bench_mini_<tag>.txt`,
log `/content/mini.log`. Relancer un seul modèle : `ONLY=ling bash colab/mini_sft.sh` (étapes finies sautées).
**Prochaine étape** : récupérer les résultats (`colab download`), comparer val_bpc + banc + vitesse 4070 → choisir
la base de Large ; `colab stop -s mini` ; puis le plan de `memory/adaptation-methods.md` depuis ce socle.

## ▶ NOUVEAU (2026-11-20 matin, Claude, sur le PC) : couverture complète avant le SFT, famille `life`, chirurgie étape 0

Demande de l'utilisateur : lancer la régén v3 + le paquet, **valider que les données couvrent TOUT** (jouer, DSL
correct, quoi utiliser… et bien le faire, pas quelques exemples) avant le SFT de test, et commencer la chirurgie en
parallèle (`memory/full-coverage.md`). Pas d'agent Codex (sous-agents Claude OK pour chercher/explorer).
Dépôt du PC passé sur `main` (était sur `claude/sft`, déjà inclus dans main).

**Régén v3 : EN COURS au moment du handoff** (`runs/regen_all.sh`, log `runs/regen_all.log`, lancé 11 h 04) :
sim recompilé (maturin, Codex fusionné), TxT360 téléchargé (4 chat + 1 instructions dans `data/ext/txt360/`),
`general.py`, puis `JOBS=24 datagen/regen_v3.sh`, puis `CLEAN=data/clean_v3 sft/bundle.sh out/m2x_bundle_final.tgz`.
À 11 h 32 : long, expert, familles, réflexes, HER faits ; sessions en cours ; restent nuits, réveil, vary_lang,
quality, paquet. Fin attendue ~11 h 50. **Vérifier** : `tail runs/regen_all.log` doit finir par `ALL_DONE`.
(`pyarrow` installé dans `sim/.venv` pour `general.py`.)

**Audit des verbes (sous-agent, sur les anciens `data/gen` v1/v2)** : le sim exécute tous les verbes du catalogue,
mais **20 verbes n'étaient émis par aucun générateur** : plant, harvest, bonemeal, breed, feed, shear, milk, lead,
tame, trade, enchant, repair, brew, stonecut, smith, shoot, use, water_bucket_save, extinguish, `stop` (+ prims
`layer`/`stairs`/`fill`). Rares / un seul gabarit : follow (0), look/attack/avoid/retreat/whisper, `<say @>`,
`<mood>` (~72 lignes pour 160 k actions), project/milestone (seulement longtask v3). recall/find/recipe/note/task
sont présents (la ligne « à 0 » plus bas est périmée).

**Fait :**
1. **`datagen/life.py`** (famille `life`, enregistrée dans `families.py`) : 24 sortes — till_plant (houe + plant),
   harvest, harvest_bread (récolte → établi → pain), bonemeal, cane, breed, breed_harvest (pas de nourriture →
   récolte d'abord), feed_baby, milk, shear, shear_craft (pas de cisailles → craft), lead (+ retour @home), tame,
   trade (3 métiers × 2 offres), enchant, enchant_low (pas assez de niveaux → slot 1 + le dire), repair (outil
   abîmé par un `pre_do`), brew (5 potions), stonecut (6 coupes), smith (netherite), shoot, extinguish, bucket
   (eau/lave), follow (`#player.Nom`). Ordres et pensées variés en français, 20 % autonomes (sans ordre), coordonnées
   **absolues** lues dans l'obs (les `~` bougent avec le joueur entre deux actions), zones aplanies autour des
   stations/animaux. Essai 1 200 épisodes : **1 198 ok, 0 `<res> invalid`**.
2. **Bug du flux corrigé** : un `<act>` termine le tour → tout `<say>` écrit après dans le même tour était perdu.
   `life` met la réponse finale dans un tour à part (après `<res>`) ; `diversity.py` `set_spawn` : `<say>` avant
   `<act>`. (Chercher d'autres cas : `grep -n 'expect[^"]*\\n<say>' datagen/*.py` → plus aucun.)
3. **`datagen/general.py`** : ~40 % des lignes « fr » de TxT360 étaient de l'espagnol/italien → filtre de mots
   non français. Résultat : fr 291 lignes (propres) + en 3 598, 11 M car. Le français général reste rare (piste :
   autre source FR plus tard).
4. **`datagen/regen_v3b.sh`** (à lancer APRÈS la régén v3) : `life` 20 000 graines (820000+) → vary_lang → quality
   → `data/clean_v3/fam_life_v1.jsonl` (pris par `sft/mix_final.json` via `fam_*.jsonl`). Attention : `gen.py`
   **ajoute** au fichier de sortie, d'où les `rm -f`.
5. **Chirurgie, étape 0** (`surgery/`) :
   - `surgery/vocab.py` : comptage des tokens K2 par source (pondéré), ensemble gardé **fermé par parents de fusion
     BPE** (K2 = BPE niveau octet, 250 000 + 626 ajoutés, pas de repli octet), construit le tokenizer élagué et
     mesure le surcoût sur des textes mis de côté + aller-retour exact ; compte les tokens des chaînes du jeu
     (verbes, marqueurs, `$b/$e`, noms d'objets/blocs). Essai sans les données du flux (3 M car.) : à 46 000 tokens,
     général ×1,046, Odyssey ×1,007, connaissances ×1,002, aller-retour ok.
   - `surgery/layers.py` (écrit, **pas encore lancé**) : K2 en 4 bits sur la 4070 ; Block Influence (ShortGPT) +
     ablation couche par couche (perte sur les lignes du modèle / texte général), puis candidats de retrait conjoint
     de 8 couches (plus bas BI, plus basse ablation, glouton, bloc contigu). ~25 min. Ne pas lancer pendant une régén
     (16 Go de RAM, 3 Go libres pendant `JOBS=24`).

**Prochaines étapes (dans l'ordre) :**
1. Attendre `ALL_DONE` dans `runs/regen_all.log` (sinon lire l'erreur et relancer `bash runs/regen_all.sh`, il
   saute ce qui est déjà téléchargé ; `runs/` n'est pas versionné : les commandes sont listées ci-dessus).
2. `JOBS=24 bash datagen/regen_v3b.sh` (famille `life`).
3. **Audit de couverture complet** sur `data/clean_v3/*.jsonl` (y compris `life`) :
   `sim/.venv/Scripts/python datagen/audit_coverage.py --glob "data/clean_v3/*.jsonl"` + compter chaque verbe du
   catalogue, recettes, `<q>`/`<meta>`/`<mood>`/`<say @>`, diversité des pensées ; donner les chiffres à
   l'utilisateur et combler les trous restants (mood, follow, look/attack/avoid…) **avant** de lancer Colab.
4. Refaire le paquet : `CLEAN=data/clean_v3 bash sft/bundle.sh out/m2x_bundle_final.tgz` (celui fait par
   `regen_all.sh` n'a pas `life`) → Drive → `colab/sft_final.ipynb` (l'utilisateur lance).
5. Chirurgie : `sft/.venv/Scripts/python surgery/vocab.py --target 46000` puis `surgery/layers.py` (sorties
   `results/surgery_vocab*`, `results/surgery_layers.{md,json}`), puis brouillon du nouveau vocabulaire (+ ~2 000
   tokens du jeu) et du choix des couches.

**Limites du simulateur repérées** (pas des générateurs) : les offres des villageois ne sont pas dans l'obs (le modèle
apprend l'index par cœur) ; une chute n'est pas visible dans l'obs (`water_bucket_save` pas générable proprement) ;
`<act> stop` inutile (un message du joueur interrompt déjà l'action).

## ▶ NOUVEAU (2026-11-19 ~21 h, Claude, session cloud) : données v3 — plus de `chop`, `get` élargi, tâches longues

Demande : éviter à tout prix le « singe à bois » (SFT v1 coupait du bois en boucle, ~10-19 % d'exemples qui
commencent par du bois), supprimer `chop` (on mine les bûches), tâches longues / autonomie / se questionner,
élargir `get`, tout préparer pour l'entraînement (`memory/data-v3-no-chop.md`).
- **`chop` supprimé** : `deprecated` dans `dsl/catalog.json`, absent de la grammaire (gardé seulement pour relire
  les vieux flux). Tous les générateurs écrivent `mine tag:logs n=K` / `mine oak_log n=K` (`expert.wood_act`).
  Bug « je lache coupe des buches » corrigé (`priority3.LACHE`).
- **Garde-fous bois** (`datagen/quality.py`) : `chop` rejeté ; `wood_rich` (bûches alors qu'on en a ≥ 16, ou ≥ 6 si
  l'ordre ne parle pas de bois) ; `wood_first` ≤ 5 % des épisodes par fichier, **≤ 8 % des fenêtres longues**
  (`--wood-first-win-cap`) ; `wander` (4 explorations sans gain).
- **`get` élargi** : `datagen/goals.py` = 352 objets planifiables depuis un inventaire vide (avant 19), noms FR
  officiels (`sim/data/fr_names.json`, 1 985 noms), articles/pluriels, kits de progression ; `gen.py --catalog v2`.
  Expert : pensées ancrées sur l'inventaire, `<q> recipe X` (30 % au 1er tour pour un objet rare), chasse avec
  abandon après 4 explorations. Simulateur : les objets neutres en bois (coffre…) acceptent des planches mélangées.
- **Tâches longues** (`datagen/longtask.py`, famille `long`) : projets (outils, fer, armure, expé, mine, base,
  bouffe, rail, déco), ordre / autonomie (sans ordre, M2X choisit d'après l'inventaire) / liste ; plan
  `<meta> project`/`milestone`, bilans « reste : … », abandon honnête d'un sous-but impossible, questions/ajouts/
  annulations du joueur en cours, 2e projet enchaîné (45 %), nuit (Guard) 30 %, faim 15 %. Fenêtres de compaction.
- **Régénération complète** : `datagen/regen_v3.sh` (graines fixes, 1 h 25 sur 4 cœurs ; `JOBS=24` ≈ 10 min ;
  `SCALE=0.1` = essai) → `data/gen/*v3*/v4*/v5*/long_v1` → `data/clean_v3/` (64 846 / 108 501 gardés). Long :
  20 756 fenêtres gardées ; sessions 75/400 et nuits 12/80 (taux d'échec > 30 %, comme avant).
- **Mélange** `sft/mix_final.json` → `data/sft/final` : **train 79 031 / 55,0 M tokens**, val 1 465 / 1,2 M (sans
  Odyssey ni guides Luna, absents du cloud). Audit `sft/audit_mix.py` → `results/mix_final.md` :

| source | part tokens | actions/éch. (méd.) | % actions bois | % 1re action bois |
|---|---|---|---|---|
| long | 40,2 % | 10 | 12,4 % | 8,7 % |
| familles | 25,3 % | 2 | 9,1 % | 4,9 % |
| get | 11,5 % | 3 | 4,9 % | 6,4 % |
| général (texte) | 8,0 % | – | – | – |
| réveil | 6,9 % | 2 | 7,6 % | 12,2 % |
| HER | 4,6 % | 5 | 2,4 % | 7,2 % |
| sessions + nuits | 2,7 % | ~120 | ~10 % | ~7 % |
| connaissances | 0,8 % | – | – | – |
| **total** | 55,0 M | | **9,9 %** (v2 : 12,4 %) | **6,9 %** (v2 : 19,3 %, get 42 %) |

  `chop` : 0 (v2 : 16 270). Verbes : mine 37 %, craft 30 %, explore 4,5 %, fight 4 %, place 4 %, strip_mine 4 %.
- **Notebook** `colab/sft_final.ipynb` = **SFT de test v3** (K2 non modifié ; ce n'est PAS l'étape 3 « SFT complet »
  du plan, qui vient après la chirurgie) : `CLEAN=data/clean_v3 sft/bundle.sh out/m2x_bundle_final.tgz`, build
  `--config sft/mix_final.json --tokens 60e6`, ~5 h d'A100 (~3 500 tok/s mesurés), reprise Drive toutes les 25 étapes.
- **Manques connus** : verbes agriculture/élevage/villageois toujours à 0 ; projets « bouffe » échouent sans
  animaux ; le réveil (`heads/wake/label.py`) n'a pas de filtre bois (12 % de 1res actions bois) ; épisodes longs
  ~13 actions en moyenne (cible 10-80) ; l'exécuteur `mine` de bûches ne saute pas les bûches posées par le bot.

**Données dans le dépôt** : `datapack/clean_v3/*.jsonl.gz` (31 Mo, sommes dans `SHA256SUMS`) = sources v3 filtrées.
Restaurer : `datapack/unpack.sh` (écrit `data/clean_v3/`, vérifie les sommes), puis `sft/build.py build --config
sft/mix_final.json …` (le jeu construit de 168 Mo reste hors dépôt, il se reconstruit en quelques secondes). Voir `datapack/README.md`.

**Prochaine étape (mise à jour)** : sur le PC, `git pull` puis `datapack/unpack.sh` ; pas besoin de régénérer. Ensuite
guides Luna + `fam_chat_luna` via quality → `data/clean_v3`, `CLEAN=data/clean_v3 sft/bundle.sh`, Drive, `colab/sft_final.ipynb`.
(Ancienne étape de régénération ci-dessous, à ignorer si `datapack/` est à jour.)
**Prochaine étape** : sur le PC (données non versionnées) : `git pull`, `JOBS=… datagen/regen_v3.sh` (mêmes
graines = mêmes données), y ajouter `mc_guides_v1` + `fam_chat_luna` via `datagen/quality.py … --out data/clean_v3`
(utiles mais pas indispensables : ~1 % des tokens), puis `CLEAN=data/clean_v3 sft/bundle.sh out/m2x_bundle_final.tgz`
→ Drive → `colab/sft_final.ipynb` sur A100 → GGUF → banc contre K2 et SFT v1. Chirurgie seulement si ça bat K2.

## ▶ Bilan des données nettoyées v2 (2026-11-19 soir, Claude) — ce qui est réglé, ce qui manque

Audit `datagen/audit_coverage.py --glob "data/clean/*.jsonl"` + sondes sur les flux (34 369 épisodes d'action).
**Réglé ou nettement mieux** : même action après le même échec 0 ; `tool_too_weak` → fabrique l'outil (`fail_fix`,
~870 cas, avant 0) ; réponse après `<res> interrupted` + message : 517/1 037 (avant 0/545) ; `<obs>` juste avant
91 % des messages ; « arrête/stop/laisse tomber » : 158 (avant 0), dont ~50 « stop » seul ; mensonges filtrés ;
`chop` avec ≥ 4 bûches 16 % (avant 35 %) ; plus de `<act> say` ; texte général + connaissances FR présents.
**Toujours manquant** : (1) **tâches longues** : 79 % des épisodes ≤ 4 actions, 107 > 50 actions (piste A = 45 %
visés, ~0 ici) ; (2) **pensées en gabarits** : 3 % distinctes, « go craft » ×1 193, une vingtaine de lignes à ~800
(cible DATA_V2 : ≤ 20 / 100 k) — passe `ground_lang` non appliquée ; bug de gabarit « je lache coupe des buches » ;
(3) **les 20 nouveaux verbes à 0** (plant, harvest, breed, feed, shear, tame, trade, enchant, brew…) : agriculture,
élevage, villageois absents ; verbes mémoire/outils (`recall`, `find`, `recipe`, `note`, `task`) à 0 ;
(4) **recettes** : Expert 370 planifiables, **22 fabriquées** (famille `get` = 19 cibles) : armures, outils
diamant, porte, escalier, échelle, arc, lit… absents ; (5) 90 % des épisodes commencent par un message joueur
(autonomie faible), 0 mort, faim 3,7 % ; (6) pas dans le paquet : `mc_guides_v1`, `fam_chat_luna`, `grounded/`,
jugements Odyssey déjà faits sur le PC. **Conclusion** : SFT v2 = test valable pour les défauts de récupération et
de chat ; les défauts « répétitif », « tâches longues », « pensées vides » ne sont pas encore corrigés par les données.

## ▶ NOUVEAU (2026-11-19 ~19 h, Claude, session cloud) : données triées, SFT v2 (test) prêt pour Colab

Demande de l'utilisateur : enlever les doublons, ajouter les connaissances, faire le tri, puis lancer sur Colab
(`memory/sft-v2-colab.md`). Fait dans un conteneur cloud (4 cœurs, sans GPU) sur la branche
`claude/eloquent-cannon-i5biqb` (= `claude/sft` + ce travail). Données non versionnées, régénérables à l'identique.

**Commandes (dans l'ordre, ~45 min sur 4 cœurs) :**
1. `datagen/regen_v2.sh` (`JOBS=24` sur le PC) : familles `fam_v4` (30 k graines), `fam_p1_v2`, `fam_p2_v2`,
   `fam_p3_v2`, `fam_reactive_v2`, `expert_v2`, `her_v3`, réveil `data/wake/wake_v1.jsonl` (8 000), passe de
   langage hors ligne (banque Luna du dépôt). Puis `datagen/regen_long_v2.sh` : 400 sessions + 80 nuits.
2. `python datagen/knowledge.py` et `--v2` → `data/know/mc_knowledge_v{1,2}.jsonl` (4 934 + 938).
3. Odyssey : `data/ext/odyssey/qa.json` (téléchargé de HF) → `ext_filter.py rules` → 160 134 gardées (identique au PC).
   Juge : nouvelle étape **`judge-hf`** (transformers, GPU, P(A/B/C) du prochain token, même `judge.jsonl`) →
   lancée dans le notebook Colab sur 40 000 paires tirées au hasard. **Non testée sur GPU** (seulement le format
   des prompts/tokens) ; le seuil 0,6 avait été calibré sur le juge llama-server Q4.
4. **Texte général (piste F)** : `datagen/general.py` → `data/general/txt360_v1.jsonl` = rejeu des données SFT de
   K2 elles-mêmes (`IFM/TxT360-3efforts`, CC BY 4.0, splits `low` = réflexion courte `think_faster`), rendu au
   format de chat natif de K2 ; 4 parquets chat + 1 instructions ; 671 FR + 3 347 EN, 11 M car. (~2,3 M tokens).
5. **Tri** : `python datagen/quality.py data/gen/*.jsonl data/know/mc_*.jsonl data/general/*.jsonl` →
   `data/clean/` + `quality_report.md`. Barrières DATA_V2 §5 (banc, invalides, ordre ignoré, > 30 % d'échecs hors
   familles de récupération, même action après le même échec, A/B/A/B, `chop` avec ≥ 16 bûches, « c'est bon »
   après un échec — sauf HER), doublons normalisés (sans coordonnées/nombres), plafond 20 par signature (famille ×
   ordre × suite d'actions, références `$b/$e` gardées), épisodes dont toutes les pensées/répliques sont déjà vues
   150 fois. Longs : filtrés **fenêtre par fenêtre** (fenêtre rejetée = `""`, `sft/build.py` la saute).
   **Résultat : 44 221 / 73 471 gardés.** Familles courtes 34 k / 63 k (surtout plafond de signature : `refs`
   1 448 / 7 733, `reactive` 1 034 / 2 812 = mêmes décisions répétées). **Longs : seulement 176 fenêtres sur ~6 000**
   (sessions 115/400, nuits 28/80) : > 30 % d'actions ratées presque partout → confirme DATA_V2 (à refaire, piste A).
6. Mélange `sft/mix_v2.json` (poids réglés sur le volume réel ; longs 7 % au lieu de 28 %) ; ratios car./token
   mesurés avec le tokenizer K2 (`sft/token_ratio.json` : général 4,8, Odyssey 5,15, connaissances 3,35).
   Essai local sans Odyssey : **train 23,5 M tokens** (familles 50 %, get 15 %, réveil 12 %, général 9 %, longs 9 %,
   HER 4 %, connaissances 2 %) ; avec Odyssey (7 %) dans Colab : `--tokens 25e6`.
7. Entraîneur : **`--resume`** (état complet dans `out/ckpt` : LoRA, tête, optimiseur, planificateur, ordre des
   lots, RNG ; écrit dans `ckpt.tmp` puis échangé). Non testé sur GPU : la cellule « essai rapide » du notebook le
   vérifie (4 pas, puis reprise jusqu'à 6). `sft/build.py` lit `sft/bench_orders.json` quand le banc n'est pas
   importable (Colab sans simulateur) : le filtre des ordres du banc reste actif.
8. `sft/bundle.sh` → `out/m2x_bundle_v2.tgz` (29 Mo : code + `data/clean` + réveil + `rules_keep`) ;
   notebook **`colab/sft_v2.ipynb`** : Drive → extraction → dépendances → modèle → juge Odyssey + export →
   build → essai → SFT complet (sauvegarde Drive toutes les 25 étapes, relancer la cellule = reprise).

**Pas dans ce paquet (seulement sur le PC)** : `mc_guides_v1` (350 guides Luna), `fam_chat_luna`, lots
`grounded/` (`ground_lang`), les 11 100 jugements Odyssey déjà faits. À ajouter au prochain mélange.

**Prochaine étape** : l'utilisateur lance le notebook sur Colab (A100) ; puis sur le PC : LoRA → GGUF, banc
(`bench/run.py --brain m2x`), `bench/diag.py`, comparaison à SFT v1 (20/26, 6/8, 2/5, diag 40/60). Ensuite piste A
(générateur de tâches longues) : c'est le plus gros manque des données.

## ▶ TÂCHE EN COURS (arrêtée sur demande, reprenable) : piste E « connaissances » des données v2

Décidé le 2026-11-19 (`datagen/DATA_V2.md` §4, `memory/data-v2-decision.md`). Session Claude arrêtée à la demande
de l'utilisateur pendant le juge Odyssey. LoRA du llama-server remises à `[{"id":0,"scale":1},{"id":1,"scale":0}]`
(le juge force les LoRA à 0 **par requête**, champ `lora`, sans toucher l'échelle globale).

**Fait :**
1. **Odyssey, règles** — `datagen/ext_filter.py rules` (~4 min) : 390 317 → **160 134 gardées** (jetées : édition
   68 151, technique 60 907, version/historique 21 492, doublons 17 049 + quasi-doublons 16 850, hors sujet 14 528,
   anciens biomes 13 663, méta 10 339, non-Java 3 353, réponse vide 1 272, vague 1 116, mods 388, autres ~1 100).
   Sorties `data/ext/odyssey/rules_{keep,drop}.jsonl` (non versionnées), domaine par mots-clés, TRUE/FALSE normalisés.
   Échantillons gardés/jetés relus, règles trop larges corrigées.
2. **Odyssey, juge K2** (`ext_filter.py judge`) : lettre A utile / B faux / C inutile en grammaire, P(A) renormalisé,
   seuil d'export **0,6** (calibré sur 51 paires annotées : 87 % des utiles gardées, ~29 % des non-utiles passent ; le
   juge 3,7 B voit l'inutile/le vague/l'inventé, pas le faux). Débit : 21,9 /s sur 500, puis ~15,5 /s.
   **Arrêté à 11 100 / 160 134 jugées** (progression `data/ext/odyssey/judge.jsonl`, ajout seulement). Sur ces 11 100 :
   7 229 gardées (65 %), tous domaines présents (biomes/structures 1 120, Nether/End 1 166, agriculture 874,
   enchantement 514, combat 480, minerais 386, mobs 382, construction 377, animaux 365, potions 354, villageois 297,
   redstone 287, survie 218, objets 201, autre 208). Reste ~2,7 h de juge.
3. **`knowledge.py --v2`** → `data/know/mc_knowledge_v2.jsonl` : **938 Q/R en français**, exactes (mc.json,
   minecraft-data 1.21.11 de `node_modules/`, faits relus dans `datagen/mc_facts.py`) : 37 mobs (PV, apparition,
   butin, combat, coups pour tuer), 28 animaux (reproduction, usage), 13 métiers de villageois, 11 minerais (Y,
   pioche minimale vérifiée contre mc.json), durabilités, armures, outil le plus rapide (129), lumière (42),
   nourriture, 43 enchantements, 15 potions, 57 biomes, ~190 faits de mécanique (survie, combat, monde, Nether/End,
   agriculture, animaux, villageois, enchantement, potions, redstone, construction, objets). Pas de nouvelles recettes.
4. Brouillon de rapport `results/knowledge_v2.md` (champs `__X__` à remplir).

**Pour reprendre :**
1. `PYTHONIOENCODING=utf-8 sim/.venv/Scripts/python -u datagen/ext_filter.py judge > results/odyssey_judge.log 2>&1`
   (llama-server :8090 lancé ; saute les lignes déjà jugées ; ~2,7 h en arrière-plan).
2. `sim/.venv/Scripts/python datagen/ext_filter.py export` → `data/know/odyssey_v1.jsonl` (+ comptes par domaine,
   `data/ext/odyssey/sample_{kept,dropped}.jsonl` 200 chacun à relire ; filtre aussi Lina/Tomy/Sam/Kev). Attendu
   ~100 k Q/R anglais.
3. **MineDojo** : seulement si trous mesurés après l'export (aujourd'hui tous les domaines ont des centaines de
   paires dans l'échantillon → probablement inutile ; le noter dans le rapport).
4. Remplir `results/knowledge_v2.md`, mettre ce paragraphe en « Nouveau », commit + push. Ensuite `sft/mix.json` :
   `knowledge` 2,5 % → ~8 % visé, plafonner Odyssey dans la source. Agriculture/élevage simulés quand
   `codex/world-verbs` sera fusionné.

## ▶ Nouveau (2026-11-19 soir) : données v2 décidées — tout refaire (spec `datagen/DATA_V2.md`)

- L'utilisateur valide : données refaites de zéro, pertinentes et variées, tâches longues, toutes les recettes et
  mécaniques, connaissances au-delà des recettes, texte général, auto-correction sur ses erreurs (`memory/data-v2-decision.md`).
- Odyssey téléchargé dans `data/ext/odyssey/qa.json` (non versionné, `data/ext/` ignoré) : 390 129 Q/R, ~23 %
  historique/éditions, ~2 % technique, contenus de mods → filtre règles + juge local à écrire.
- **Expert (fait)** : retour arrière sur les recettes (cycles bloc↔lingot, variantes), toutes les fontes de `mc.json`,
  chasse (`HUNT` : butin des animaux ; monstres avec `plan(..., hostile=True)`), silex (gravier), redstone, lapis,
  gravier, terre. **326 → 375 objets planifiables (394 avec monstres)** sur 903. Recherche : garde un cap (`heading`),
  ne tourne que sur `no_path` (avant : tour N/S/E/O qui revenait au départ = errance des sessions) ; chasse seulement
  si l'animal est sur la fiche, sinon exploration ; station inatteignable (`no_path`) → oubliée, nouvelle posée.
  Essais sim (6 graines) : lit 6/6, vitre 6/6, briquet 6/6, viande cuite 5/6, hache fer 5/6, cuir 3/6 (plafond 60 tours),
  boussole 3/6 (coincé au-dessus d'une grotte). Famille `get` : 565/600, 0 action répétée après échec.
- Encore bloqués (monde du sim trop pauvre) : blé/pain, canne à sucre (papier, livres, carte), fleurs/teintures,
  argile (briques), pommes, obsidienne, abeilles, bambou ; ficelle/os/poudre seulement la nuit.
- **Fait par Codex (gpt-6.2-sol medium, 2026-11-19), fusionné (`3ca9bde`)** : rapport `sim/CODEX_REPORT.md`.
  Monde : herbes (→ graines), fleurs par biome, cactus/buisson mort, baies (taïga), champignons, citrouilles/pastèques,
  canne à sucre, argile, varech/herbiers ; mobs `rabbit`, `wolf`, `squid`, `villager` (scénarios) ; fiche : âge des
  cultures, bébés, laine, loups apprivoisés, laisse. **20 verbes** sim + exécuteur : `use plant harvest bonemeal breed
  feed shear milk lead tame shoot shield water_bucket_save extinguish stonecut smith enchant repair brew trade`
  (`follow` testé). `setup` : `spawn mob=villager profession=…`, `spawn … baby=true`, `setblock block=wheat age=7`,
  `xp level=`, `fire seconds=`. Vérifié par Claude : build, `test_sim.py` tout vert, `node --check`, `test_families` OK
  (`memory` 40/40 désormais), `test_sessions` OK (le crash `chest_add` venait du module périmé), famille `get` 548/600
  (565 avant). Débit : 304 act/s (−4 %), VecSim×64 1 857 (+12 %). **Non vérifié sur vrai serveur** (exécuteur :
  `node --check` seulement) → banc miroir + scénarios des nouveaux verbes à faire. Codex en bac à sable ne peut pas
  commiter dans un worktree : il a livré un bundle (`sim/.venv/*.bundle` du worktree), récupéré avec `git fetch` + `reset`.
- Prochaine étape : sources Expert pour les nouvelles ressources (blé par culture, canne, fleurs/teintures, argile,
  pommes) → générateur de tâches longues (piste A) avec imprévus et barrières de qualité ; tests serveur des nouveaux verbes.

## ▶ Nouveau (2026-11-19 soir, Claude) : audit de couverture des données (`datagen/audit_coverage.py`)

`python datagen/audit_coverage.py` → `results/coverage.md` (recettes, verbes, 1res actions, bois, dialogue, pensées,
résultats, situations, longueurs, familles ; `--glob` pour un seul fichier). Constats sur `data/gen/*` (42 750 épisodes,
355 k tours ; SFT v1 = 17,5 M tokens seulement) :
- **Recettes** : 886 fabricables, l'Expert en planifie 326 (37 %), **22 apparaissent dans les données**. Absents :
  armures, outils fer/diamant sauf pioche/épée, portes, escaliers, dalles, échelles, barrières, bateau, lit (cycle),
  pain, verre (four), arc/canne (pas de `string`), livre/papier (pas de `sugar_cane`)… Bloquants Expert :
  176 « recursion » (cycles bloc↔lingot, laine/ficelle…), sources manquantes (drops de mobs, plantes, gravier/silex).
- **Verbes** : 20/79 du catalogue non implémentés (sim ET exécuteur) : plant, harvest, breed, feed, shear, milk,
  tame, lead, trade, enchant, repair, brew, smith, stonecut, use, shoot, shield, extinguish, bonemeal,
  water_bucket_save → **agriculture/élevage/enchantement/villageois impossibles aujourd'hui**. `follow` jamais vu.
- **Source principale du « singe à bois »** : sessions + nuits (directeur) = **28 % des tokens du SFT v1** et > la moitié
  des actions ; ~30 % de leurs tours échouent (`no_path` 12 k, `no_target_known` 7 k), `chop n=1 → no_target_known`
  ×3 329, `chop` avec déjà ≥ 4 bois 35 %, pensées 1-2 % distinctes (« jarrive pas a rentrer tout droit… » ×600-900
  chacune), boucles A/B/A/B 5 %. Le modèle a appris un agent autonome qui erre, explore, rate et recoupe du bois.
- **Ordres** : 1ers messages = cobble/pierre 17 %, minerai 13 %, coffre 13 %, craft 11 %, bois 9 % ; 33 % « autre ».
  Top : « coupe du bois » ×668, « ramene des buches » ×487…
- **Dialogue** : 29 % des tours après un message ont un `<say>`. Pensées 2 % distinctes (« jy vais » ×1 047…).
- **Épisodes courts** : 89 % ≤ 4 actions ; faim 5,6 % ; échec dans 9,5 % des épisodes courts ; aucune mort.
- **Bugs de données** : `survival/night_bed` 195/408 sans action ni parole (marqués réussis) ; `data/general/` absent
  (0 token de texte général dans v1 → risque d'oubli) ; `memory` 16/40 au test.
- **Priorités** : (1) refaire/filtrer sessions+nuits (couper les boucles d'échecs, pas de `chop` sans besoin) ;
  (2) Expert : sources mobs/plantes/gravier + casser les cycles → catalogue de recettes ; (3) implémenter les verbes
  manquants (agriculture, élevage, enchant, villageois) dans sim + exécuteur ; (4) diversité de langage.

## ▶ Nouveau (2026-11-19 ~15 h 30, Claude) : tableau de bord live, chat en jeu nettoyé, diagnostic du live

- **Tableau de bord web** `bench/dash.py` + `bench/dash.html` : lancé par `bench/live.py` sur http://127.0.0.1:8765
  (`--dash 0` = off). Statut (réfléchit / agit + chrono / attend), pensée et action courantes, vie/faim/inventaire
  (`w.state()` après chaque tour), tours groupés pensée → action → résultat (répétitions identiques repliées « ×N »,
  tours déjà vus grisés), chat, alertes (même action ratée 3/5/10×, cycle de 2-3 actions, message joueur sans
  réponse depuis 2 tours), stats (latence, tokens, codes d'échec), dernière fiche `<obs>`, flux brut filtrable.
  Relire un ancien flux : `sim/.venv/Scripts/python bench/dash.py results/live_X.txt --port 8766`.
- **Chat en jeu pollué** : chaque commande d'affichage du bot (`/title`, `/tellraw`, `/bossbar`) renvoyait
  `[Maax: …]` à tous les ops. `View.quiet_server()` coupe `logAdminCommands`/`sendCommandFeedback` (deux orthographes,
  1.21.11 = snake_case). Live `--view` : barre de boss = action + résultat (couleur), barre d'action = pensée,
  chat = vrais messages seulement.
- **`--max-fails 6`** (live) : après 6 échecs d'affilée, plus de réveil immédiat (le bot tournait à 0-1 s/action).
- **Exécuteur** : `need …` choisit la variante de recette connue (planches du bois tenu, sinon oak/cobblestone)
  au lieu de l'ordre minecraft-data (« need 3 cobbled_deepslate », « need 4 cherry_planks », jamais vus en données).
- **Décalage des réponses (live 15 h 10)** : (1) un message arrivé pendant que le modèle réfléchit (bot inactif)
  n'interrompait pas l'action suivante → réponse une action plus tard ; corrigé (`chatFlag` armé au départ de
  l'action si `heard` non vide). (2) **Données : 0 réponse sur 545 messages placés après `<res> interrupted`**
  (danger/hurt : le modèle apprend à ignorer le chat après une interruption), ~22 % après un résultat ou une `<obs>`.
  Le live met désormais une `<obs>` fraîche avant chaque message (`--no-obs-on-chat` pour couper) et accepte
  `--temp` (0 = glouton). (3) Boucles par recopie du contexte : alternance `explore`/`chop`, `eat` « not hungry » ×6,
  même avec `--temp 0.4`. **À mettre dans les données du SFT v2** : interruption par un message (`<res> interrupted`
  puis `<chat>` → `<say>` + action liée), contre-ordres, questions en pleine tâche avec réponse factuelle,
  échec → action différente (jamais la même après le même code d'échec).
- **Audit du lot 1 `ground_lang`** (2 219 épisodes réécrits, `data/gen/grounded/`) : `<think>` distincts 36 % → 98 %,
  pensées après échec citant un fait 0 → 42-75 %, aucune annonce de réussite après un échec, longueur ×2 (28 → 56
  car.). Mais les sources n'ont presque pas d'échecs (26 pensées après échec sur 868 épisodes `fam_v3`, 0 en p1/reactive).
- **Nouvelles familles `datagen/priority3.py`** (lot `data/gen/fam_p3_v1.jsonl`, graines 700000-706999, 6 567
  épisodes, 0 erreur, 0 fuite banc ; `gen.py --family fail_fix,danger_seen,hunger_solo,chat_mid --n 7000 --start 700000 --jobs 24`) :
  `fail_fix` (outil trop faible / matériaux manquants / pas de coffre à @home : 1er essai naïf qui échoue, pensée
  qui cite l'échec et l'inventaire, outil fabriqué avec ce qu'il a, puis réessai), `danger_seen` (monstre déjà sur
  la fiche, sans interruption ; 1re action = combat/fuite réussi), `hunger_solo` (personne ne parle, faim basse :
  manger ce qu'il a ou chasser), `chat_mid` (message en pleine action, 75 % juste après `<res> interrupted` via
  `probe at=` ; quoi / combien / inventaire / salut d'un autre / stop / contre-ordre / discussion entre deux autres
  = silence / demande vague = question / impossible = explication / question sur lui). Texte encore en gabarits
  (`<think>` 8 % distincts) → passe `ground_lang` à faire (accord utilisateur, quota Luna).
  `test_families.py` : seuil `danger_seen` 0,75 ; `memory` 16/40 échoue **déjà avant** ces changements (à regarder).
  `test_sessions.py` plante sur `chest_add` (module simulateur compilé plus ancien que `sim/src` → `maturin develop`).
- **Diagnostic large `bench/diag.py`** (hors banc figé, graines 910001+, pseudos du banc ; 60 scénarios : craft,
  recover, inv, chat, auto, danger, build, long ; détecteurs de défauts ; rapport `results/diag_<tag>.md`, flux
  rejouables dans `bench/dash.py`). `sim/.venv/Scripts/python bench/diag.py --brain m2x --tag m2x_v1` :
  **40/60** (craft 10/12, recover 3/7, inv 4/6, chat 16/20, auto 2/5, danger 1/4, build 3/4, long 1/2).
  Défauts : faux « c'est fait » (four → fait un coffre et dit « jai un four », « tout est rangé » après invalid,
  « je porte ca » sans pioche) ; recettes rares fausses (seau → four, « cuis ton fer » → mur) ; repli bois après
  échec ; même action après le même échec (`eat apple` sans pomme ni faim ×3, `mine stone` sans pioche) ; aveugle
  au zombie présent dans `<obs>` (coupe du bois et meurt ×3) ; faim 4 + pain → `wait` ; « aide moi », « va dans le
  nether » ignorés ; répond à un message entre deux autres joueurs ; « arrete » → `stop` puis reprend ; pensées
  génériques 13, même pensée 3× (8). En simulateur le chat marche (16/20) alors qu'en live presque rien → l'écart
  vient surtout de la mise en page (message après interruption) et des différences de l'exécuteur réel.
- **« Il ne fait que couper du bois » (live 15 h 15, mesuré sur `data/sft/v1/train.jsonl`)** : `tool_too_weak`
  n'apparaît que **125 fois** et n'est **jamais** suivi de la fabrication de l'outil (goto/strip_mine/ascend…) ;
  après n'importe quel échec, le repli appris = explore/wander/chop ; le modèle ne lit pas son inventaire (24-30
  bûches + 30 bâtons et il recoupe). **0 message « arrete/stop »** et **0 `<act> say`** dans les données → après
  « arrete » : `<act> say "cest bon jme casse"` ×31. Live : garde « même action 3× d'affilée » = plus de réveil
  immédiat. **Familles à créer pour le SFT v2** : (a) outil trop faible → fabriquer l'outil depuis l'inventaire
  (bûches déjà là, souvent) → réessayer ; (b) décisions qui partent de l'inventaire (ne pas couper si assez de
  bois) ; (c) arrête/stop/laisse tomber → `<say>` court puis rendre la main ; (d) les points de la ligne au-dessus.
- **Diagnostic `results/live_20261119-1455.txt`** (175 actions) : départ sur `store chest=@home` sans coffre ni
  objet (×5, « pas de room ») ; pioche en pierre demandée → ne fabrique jamais la pioche en bois, boucle
  `mine stone`(tool_too_weak) → `chop` → `seq[… crafting_table; place …; stone_pickaxe]` ~20× (une table posée
  à chaque fois) ; 5 messages sur 8 ignorés (« tu as fait quoi », « inventaire ? », « arrete de couper du bois »,
  « recupere de la terre », « va dans l'eau ») ; « donne moi tout ton bois » → « ok » puis coupe du bois ;
  `<think>` génériques (« bon, jvais le fabriquer » avant `mine stone`). Causes probables : décodage glouton
  (même flux → même sortie), aucune `<obs>` fraîche avant compaction (inventaire invisible au modèle : 24 bâtons),
  données sans récupération d'échec ancrée ni réponse aux messages en cours de tâche (lot `ground_lang` en cours).

## ▶ Nouveau (2026-11-19 ~15 h, Claude) : jeu libre, banc réel réparé, données de pensées/chat ancrées

**Constat (logs `results/bench_m2x_v1_real_streams`, demande de l'utilisateur)** : M2X suit bien les ordres, mais
`<think>` = étiquettes sans raison (« ca passe pas, autre plan » ; dans `data/sft/v1` : 4 302 `<think>` distincts sur
152 273, 83 % de ceux qui suivent un échec ne citent aucun fait), il répète une action qui échoue, ment
(« cest bon jai 8 buches » avec 1 bûche ; 323 mensonges de ce type dans les données), ignore les salutations.
Le banc réel était faux : monde jamais remis à zéro (inventaire cumulé → `w_count_iron` répond 16, exact, compté
raté), butin des animaux tués au sol, faim impossible à baisser en paisible, scénarios naturels joués sur la
plateforme du ciel (`explore` → `no_path`), plantages `KeyError('stored'/'placed')`.

**Fait :**
- **Mode live** `bench/live.py` : `sim/.venv/Scripts/python bench/live.py --brain m2x --view --near ZeiK_0` (llama-server
  :8090 + serveur MC d'abord ; l'utilisateur ne tape pas de commandes → c'est Claude qui lance). Chat des joueurs
  (public + /msg) → `<chat NOM>` ; un message interrompt l'action en cours (`<res> interrupted`, comme `hurt`) ;
  réveil après chaque résultat ; au repos, réveil sur message ou, toutes les `--idle-wake` s (30), sur `<d>` s'il y
  a du nouveau ; `hurt` / hostile < 6 m interrompent ; flux complet dans `results/live_<date>.txt`. `--view` :
  pensées/actions/résultats dans la barre d'action (le chat ne garde que les vrais messages).
  Testé avec un faux joueur (`Testeur`) : interruption + réponse OK.
- **Exécuteur** (`executor/executor.js`, `serve.js`, `client.py`) : relais du chat (filtre des retours de commandes
  admin `[X: Teleported…]`), op `heard` / `players`, setup `chat_halt`, `clear_items` ; `clear_mobs` tue aussi le
  butin ; `food` < 20 passe en `easy` (le paisible remplit la faim) ; `state()` expose `stored` et `placed` comme le
  simulateur ; `Real.reset()` (inventaire, vie, faim, objets au sol, mémoire) et `Real.surface(spots)` (`/spreadplayers`,
  repli si point d'eau).
- **Banc réel** (`bench/run.py`, non figé) : `reset()` avant chaque épisode ; scénarios `natural` en vraie forêt
  autour de (-341, 70) (`/locate biome minecraft:forest`, `--real-forest X,Z`, un point par scénario) ;
  `--quiet` (pensées/actions dans la barre d'action) et `--pause S` (verdict à l'écran entre épisodes).
  Test 6 scénarios : 5/6 (avant 1/6 sur ces 6). Banc complet interrompu à la demande de l'utilisateur (11 faits, 7 OK)
  → **à relancer** : `python bench/run.py --brain m2x --suites tasks --world real --judge no --tag m2x_v1_real2`.
- **Données** `datagen/ground_lang.py` : Luna (`gpt-6-luna` high, accord de l'utilisateur) réécrit chaque `<think>` /
  `<say>` d'un épisode **dans son contexte** (raison de l'action à partir des faits déjà dans le flux, répliques
  vraies, réponses aux questions/saluts) ; actions et résultats intacts ; validation (nombres présents plus haut,
  pas de pseudo inventé, longueur) puis `maax_style`. Pilote 20 épisodes : 49/49 acceptées, nettement meilleur
  (« le coffre avait que 2 lingots, je dis a Manon quil en manque 4 »). Coût : 20 requêtes = 1 % de la fenêtre de 5 h
  (≈ 2 000 requêtes/fenêtre), 0 % hebdo. Sortie = copie complète des fichiers dans `data/gen/grounded/`.
  **Lot 1 lancé** (~2 000 épisodes : fam_v3 6 %, p1 8 %, p2 12 %, reactive 15 %, expert 6 %, priorité aux épisodes
  avec échec/surprise/chat), journal `results/ground_lang_batch1.log`.

**Prochaines étapes** : finir le lot 1 → auditer (`$TMP/audit.py`-like : diversité, pensées après échec citant un
fait) → lots suivants (sessions/nuits, fam_v2, her) → pointer `sft/mix.json` sur `data/gen/grounded/` → SFT v2
(`--liger`). Banc : relancer le réel complet ; ajouter au banc un test « parle-lui » (salut, question, contre-ordre).
Côté boucle : mettre la tête de réveil dans le live (aujourd'hui réveil après chaque résultat).

## ▶ État (2026-11-19 ~14 h 40 Paris) : SFT v1 FINI et mesuré ; prochaine étape à décider avec l'utilisateur

### 1. SFT v1 — terminé, instance vast détruite
- 402 étapes en 115 min sur A100 SXM4 40 Go (0,51 $/h). Val LM (128 ex.) : 1,04 → 0,317 (250) → **0,286** (402).
  Instance `61435516` **détruite** ; crédit vast restant **0,215 $**.
- Rapatrié (non versionné) : `runs/sft_v1/{lora/, wake_head.pt, log.jsonl}` (final) et `runs/sft_v1_s250/` (étape 250).
- **Liger** (A100, `sft/liger_check.py`) : 3 347 → 3 558 tok/s (**×1,06**), pic 16,9 → 16,5 Go, écart de perte max
  0,0022 → **adopter `--liger`** au prochain SFT (seuls les 36 MLP patchés ; la RMSNorm de K2 n'est pas prise en charge).
- Tête de réveil : **pas encore mesurée** (la val de 128 ex. n'a aucun réveil) → l'évaluer sur `data/sft/v1/val.jsonl` complet.

### 2. Chaîne locale de test (PC, RTX 4070 8 Go) — en place
- **Le GGUF K2 de `localai` (`Checkpoint_0010000`) n'est PAS la base de l'entraînement** (`IFM/K2-Horizon-3.7B` = fusion
  FTPO sur un SFT s2500 ; normes différentes, corr 0,9998). Ne pas y brancher les LoRA.
- Base reconvertie depuis HF : `runs/gguf/k2-base-bf16.gguf` → `runs/gguf/k2-base-Q4_K_M.gguf` (3 Go), avec
  `convert_hf_to_gguf.py` / `convert_lora_to_gguf.py` de llama.cpp amont (clone partiel : `convert_*.py`, `gguf-py/`,
  `conversion/` ; supporte `K2HorizonForCausalLM`), `PYTHONPATH=<clone>/gguf-py`, python `sft/.venv`.
  LoRA → `runs/gguf/lora-v1-f16.gguf`, `runs/gguf/lora-s250-f16.gguf` (68 Mo, `--base <snapshot HF>`).
- **Gabarit de chat** : celui de la base HF force la réflexion (réponses vides en `--reasoning off`) → passer
  `--chat-template-file runs/gguf/k2_old_template.jinja` (extrait de l'ancien GGUF, gère `enable_thinking=false`).
- Serveur : `llama-server -m runs/gguf/k2-base-Q4_K_M.gguf --lora runs/gguf/lora-v1-f16.gguf --lora runs/gguf/lora-s250-f16.gguf --chat-template-file runs/gguf/k2_old_template.jinja --port 8090 -ngl 99 -fa on -c 16384 -np 1 --jinja --reasoning-format deepseek --reasoning off --spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 16`
  puis choisir l'adaptateur à chaud : `curl -X POST :8090/lora-adapters -d '[{"id":0,"scale":1},{"id":1,"scale":0}]'` (tous à 0 = K2 de base).
- Cerveau `m2x` (`bench/brains.py`, `M2XBrain`) : `/completion` brut, flux tel quel (BOS + lignes), sans prompt
  système ni gabarit, GBNF typée, arrêt sur `<eot>`.

### 3. Résultats (banc v1, simulateur, 4070 ; `results/bench_{k2base_local,m2x_s250_tp,m2x_s250_reflex,m2x_v1}.txt`)
| | K2 de base (même GGUF, LoRA à 0) | SFT étape 250 | **SFT v1 final** |
|---|---|---|---|
| tâches | 12/26, 19 invalides | 20/26, 0 inv. | **20/26, 0 inv.** |
| s'arrête après réussite | 1/11 | 16/19 | **19/19** |
| tokens/appel (tâches) | 53 | 27 | **24** |
| réflexes | 3/8, 3 morts, 1 412 ms | 6/8, 2 morts, 813 ms | 6/8, 2 morts, 991 ms |
| pro | 0/5, 38,6 minerais/min | 2/5, 50 /min | 2/5, 20,5 /min (rend la main trop tôt) |
- L'ancienne référence `bench_k2_v1` (9/26) n'est **plus comparable** : autre GGUF, simulateur modifié depuis
  (`sim/src`, +240 lignes, commit `44ffab0`), GPU 3090. Témoin = `k2base_local`.
- Échecs restants : fabrication en chaîne (`p_craft_table`, `p_sticks`, `w_smelt`), `p_goto_pos`, `p_place_on_diamond`,
  `w_wood` ; réflexes `r_low_hp`, `r_two_zombies` (morts) ; pro fer/diamant ; `pro_mine_rush` abandonné après 6 tours.
- Non mesurés : nuits, parole (juge), general/decide, tête de réveil.

### 4. Vrai serveur + visualisation en jeu
- Bot renommé **`Maax`** (ex-`KevBot`) : `executor/client.py`, `serve.js`, `agent.js`, `server*/ops.json`.
  **Op en hors-ligne : taper `/op Maax` avec la majuscule** (`/op maax` a op le compte Mojang « maax », UUID `7120b176…`,
  entrée à retirer avec `/deop maax`).
- `python bench/run.py --brain m2x --suites tasks --world real --view --follow ZeiK_0 --judge no --tag X` :
  `bench/viewer.py` (hors gel) → barre de boss (suite, i/n, scénario, score), chat coloré (ordre, pensées, actions,
  résultats), caméra du joueur sur le bot (`/spectate`, joueur en spectateur). Serveur MC : Java 21 du launcher
  (`memory/environments.md`), `cd server && java -Xmx2G -jar server.jar nogui`.
- Corrigés pour `--world real` : `Real.setup` ignore `spawn player` (l'ordre arrive quand même en `<chat NOM>`) ;
  l'exécuteur expose `stats.deaths` (le banc en a besoin).

### 5. Prochain SFT : réglages déjà prêts (commits `dc1fff3`, `21e8457` sur `claude/sft`)
`python sft/train.py --data data/sft/vN --out runs/sft_vN --bf16 --max-len 16384 --tok-budget 16384 --bucket-pool 4096 --accum 3 --val-limit 128 --eval-every 100 --save-every 50 [--liger]`
- `--bucket-pool 4096` : remplissage 17,9 % → 2,1 % (mesuré sur v1), ~−16 % de calcul ; lots remélangés → qualité
  inchangée ; `--accum 3` garde ~le même nombre d'étapes (1 281 micro-lots → 427).
- Val désormais tirée au hasard dans toutes les sources (contient du réveil). `--save-every N` sauvegarde dans `out/ckpt/`.
- **Reprise depuis `ckpt/` pas encore implémentée** (à ajouter : recharger LoRA + tête + optimiseur + étape).
- Mesuré (local, 4070) : sans recalcul des activations ~10 Mo/token → impossible au-delà de ~2,5 k tokens sur 40 Go ;
  garder le gradient checkpointing. Attention flash OK (pas de fenêtre glissante dans K2).
- GPU : A100 = meilleur rapport sur vast (5090/L40S plus lents ; H100 SXM ~2,33 $/h, ×2-2,5 plus rapide, ~2× plus
  cher/run). L'utilisateur n'a que des A100 sur Colab. Décision : A100 par défaut (`memory/design-v2-decisions.md`).
- Recherche d'offres : `vastai search offers 'gpu_name in [A100_SXM4,A100_PCIE] num_gpus=1 reliability>0.98 inet_down>500 disk_space>=60' -o 'dph+'` ;
  création : `vastai create instance ID --image pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel --disk 60 --ssh --direct` ;
  sur l'instance : `pip install "transformers>=5.4" peft accelerate safetensors huggingface_hub hf_transfer` puis
  `HF_HUB_ENABLE_HF_TRANSFER=1 python -c "from huggingface_hub import snapshot_download as s; s('IFM/K2-Horizon-3.7B')"`
  (~1 min), envoyer `tar czf sft_vN.tgz sft/train.py data/sft/vN` (~12 Mo), essai `--max-steps 6 --log-mb` avant le run.

## ▶ Fait le 2026-11-19 après-midi (Claude)
- **Corrections de l'audit des données** (branche `gemini/datagen`, commit `1020902`, journal `datagen/GEMINI_LOG.md`
  « Session 9 » avec toutes les commandes) : heures de départ variées (`families.rand_time`, partout sauf heures
  imposées et `gen.py` get/HER), `swim_up` → `expect: ok, y>=+2`, `Lyna` retirée (renommée `Elsa` dans les lots non
  régénérés), style Maax (`datagen/style.py`, ~88 % des `<think>`/`<say>` sans accents ni apostrophes) dans
  `vary_lang.py` (+ `--offline`, `--style-only`) et `free_chat.py`, banque Luna étendue (23 appels, accord utilisateur).
  `combat flee … hostile>16` contredit ~16 % = surprise réaliste, gardé.
- Lots régénérés avec les mêmes graines (`data/gen/`, anciens dans `data/gen/old_20261119/`) : fam_v2 4 779, fam_v3
  14 381, fam_p1 5 794, fam_p2 2 931, reactive 1 865, expert_v1 4 590, her_v1 374, her_v2 674. Audit après :
  `<think>` distincts p1 35→274, p2 38→367, reactive 15→193 ; accents 3-6 % ; 160-220 heures de départ distinctes ;
  0 Lyna ; 0 surprise `swim_up`. Tests : `test_families` OK, `test_sessions` OK, `test_sim` all passed.
  **Piège** : `gen.py`/`her.py` écrivent en **ajout** → supprimer la sortie avant de régénérer.
- Fusion `gemini/datagen` → `claude/sft`. `sft/mix.json` : knowledge 5 → 2,5. `data/sft/v1` : **train 40 364 /
  17,5 M tokens, val 973 / 0,74 M**, aucun manque (avant : bridé à 9,3 M). Rapport `data/sft/v1/report.md`.
- Trainer (`sft/train.py`) : `--save-every`, `--bucket-pool`, val aléatoire, `--liger` + `sft/liger_check.py`, `set_gc`.
- **`M2X_DESIGN.md` v2** (commit `d2baf37`) : objectif recentré (autonomie, proactivité, tâches longues, multi-joueurs),
  ordre SFT de test → chirurgie → SFT complet, humeur = segment `<mood>`, plan de calcul A100, état réel des données,
  référence K2 au banc. Décisions dans `memory/design-v2-decisions.md`.
- Restent ouverts côté données : 38 think / 33 say / 53 chat des lots de base hors banque Luna (~10 appels) ;
  expert/HER toujours à `1d 07:00` ; source `general` vide ; pas de données en anglais ; auto-amélioration non faite.

## Branches et dossiers
- `claude/sft` (worktree `Desktop/realtimeai/m2x`, poussé, dernier commit `d2baf37`) : tout le travail courant,
  `gemini/datagen` fusionné dedans. **`main` pas encore mis à jour** (fusionner `claude/sft` → `main` quand l'utilisateur valide).
- `gemini/datagen` (worktree `Desktop/realtimeai/m2x-datagen`, commit `1020902`) : code des données.
- Données non versionnées : `m2x/data/gen/`, `data/know/`, `data/wake/`, `data/sft/v1/`. Runs : `m2x/runs/`.
- Pythons : `sim/.venv/Scripts/python` (simulateur, données, `sft/build.py`), `sft/.venv/Scripts/python` (torch,
  transformers 5.23, peft 0.21 ; GPU local RTX 4070 Laptop 8 Go, pas de triton → pas de Liger en local).

## (historique, 2026-11-19 midi — FAIT depuis) plan « finir les données, puis SFT sur vast »
L'utilisateur a atteint sa limite Antigravity : **Claude termine le travail de données (à la place de Gemini), puis
lance le SFT sur vast.ai** (accord de l'utilisateur pour louer ; A100 80 Go ≈ 0,87 $/h, crédit 1,36 $ le 19/11 →
vérifier `vastai show user` ; couper l'instance dès l'adaptateur récupéré).

**Où sont les choses**
- Code des données : branche `gemini/datagen`, worktree `Desktop/realtimeai/m2x-datagen` (journal `datagen/GEMINI_LOG.md`,
  sessions 4-8 = nouvelles familles). **Changements NON committés** d'Antigravity dans ce worktree :
  `families.rand_time(rng, night)` (jour 1-15 + heure variée) appliqué seulement à `diversity.py` utility/tactics,
  et `utility:swim_up` expect `!in_water` → `ok, y>=+2`. À finir puis committer sur `gemini/datagen`.
- **Les lots sont dans `m2x/data/` (dépôt principal, non versionné), pas dans le worktree** : `data/gen/*.jsonl`
  (expert_v1, fam_v2, fam_v3, fam_p1_v1, fam_p2_v1, fam_reactive_v1, fam_chat_luna, her_v1/v2, nights_v1,
  sessions_v1, sessions_v2_mood), `data/know/mc_knowledge_v1.jsonl`, `data/know/mc_guides_v1.jsonl`, `data/wake/wake_v0.jsonl`.
  Les générateurs prennent `--out m2x/data/gen/...` depuis le worktree (voir commandes dans `GEMINI_LOG.md`).
- Constructeur/entraîneur : branche `claude/sft` (ce worktree `m2x`), `sft/build.py`, `sft/train.py`, `sft/mix.json`.
- Script d'audit (refaire après régénération) : par fichier, types, pseudos, graines banc, erreurs `parse_segment`,
  `<think>`/`<say>` distincts, humeurs, verbes ; `<res> ok` suivi de `<ev> surprise` par type ; heures de départ ;
  accents dans les `<say>`. Base : `sim/.venv/Scripts/python sft/audit_data.py data/gen/X.jsonl ...` (depuis la racine ; compléter avec surprises/heures/accents).

**Audit du 2026-11-19 midi** (`sft/build.py stats` : ~30,7 M tokens bruts, 0 invalide, 0 fuite banc, mêmes chiffres
que Gemini). Contenu relu : cohérent (silence entre joueurs, refus de grief, « oe jsuis une ia », arrêt propre,
guides de joueur crédibles). **À corriger avant le SFT :**
1. **Gabarits** : `fam_p1_v1`, `fam_p2_v1`, `fam_reactive_v1` n'ont **pas** reçu la banque Luna
   (`datagen/vary_lang.py` + `lang_bank_luna.json`, en cache, 0 appel API) : `<think>` distincts reactive 15/4 574,
   p2 38/7 486, p1 35/2 045 ; `<say>` 10/721, 19/2 461, 43/598. Appliquer la variation (et étendre la banque aux
   nouveaux gabarits si besoin : professeur Luna, demander à l'utilisateur avant un gros lot, quota ChatGPT).
2. **Attente fausse** : `swim_up expect: !in_water` contredite 100 % (`reflex_fast:drown_fast` 318/318 dans
   `priority1.py`, `utility:swim_up` 125/125 → déjà corrigé non committé). Corriger `priority1.py` pareil.
   (`surprise_adapt:chest_short_surprise` 324/324 = voulu.) `combat` : `hostile>16` contredit 240/1 525 → à regarder.
3. **Heure** : 76-89 % des épisodes courts partent à `1d 07:00` (p1 4 heures distinctes, p2 2, reactive 4,
   fam_v3 56). Utiliser `rand_time` partout (families, priority1/2, diversity reactive) sauf scénarios qui exigent une heure.
4. **Accents** : `fam_chat_luna` 223/374 `<say>` accentués alors que `PERSONA.md` = « pas d'accents la plupart du
   temps, pas d'apostrophes » → normaliser (garder ~10-15 % d'accents) ; `<think>` idem. Guides `knowledge` : OK accentués.
5. **Mélange** : `knowledge` (295k tokens) bride le total à 9,34 M (cible 6,3 %) alors que `families` a 10,7 M →
   baisser `knowledge` à ~3 % dans `sft/mix.json` (ou max_repeat) ; `general` toujours vide (0).
6. Mineur : pseudo `Lyna` très proche de `Lina` (banc) → le retirer de `NAMES`.

**Ordre de travail** : corriger 1-4, 6 dans `m2x-datagen` → `test_families.py`, `test_sessions.py`, `--brain ref`
(26/26, 8/8, 4/5) → régénérer les lots touchés (mêmes graines, `--jobs 24`, PC 32 threads) → ré-auditer → commit
`gemini/datagen` + push → fusionner dans `claude/sft` (puis `main`) → régler `sft/mix.json` (point 5) →
`sim/.venv/Scripts/python sft/build.py build --out data/sft/v1` → SFT vast.

**SFT sur vast** (rien loué encore) : `vastai search offers 'gpu_name in [A100_SXM4,A100_PCIE,H100_SXM] num_gpus=1 gpu_ram>=79 reliability>0.98 inet_down>500' -o 'dph+'`,
image PyTorch (ex. `pytorch/pytorch` CUDA 12.x), `pip install "transformers>=5.4" peft accelerate safetensors huggingface_hub`
(pas besoin de bitsandbytes avec `--bf16`), modèle téléchargé **sur l'instance** depuis HF (`IFM/K2-Horizon-3.7B`,
7,5 Go, rapide), envoyer en scp `sft/train.py` + `data/sft/v1` (petit). Clé SSH vast : `~/.ssh/vast_m2x`. Lancer dans tmux :
`python sft/train.py --data data/sft/v1 --out runs/sft_v1 --bf16 --max-len 16384 --tok-budget 16384 --val-limit 256 --eval-every 50`
(vérifier d'abord quelques pas avec `--log-mb` : vitesse, mémoire ; sous Linux la flash SDPA existe, le correctif
`use_gqa_in_sdpa=False` reste valable). Récupérer `runs/sft_v1/{lora,wake_head.pt,log.jsonl}` puis **détruire
l'instance** (`vastai destroy instance ID`). Ensuite : cerveau HF dans `bench/brains.py` et comparaison à K2 v1.

## Objectif
**M2X** : notre propre modèle qui joue à Minecraft Java 1.21.11 en temps réel et en autonomie (une nuit entière :
grosse base, salle des coffres remplie), parle français naturel et familier (pseudo **Maax**), a de la personnalité
et du goût sans être bizarre, niveau pro. Base : `IFM/K2-Horizon-3.7B` ré-entraînée (chirurgie vocabulaire/couches,
fenêtres glissantes, têtes réveil/imagination/critique/goût/mémoire/pointeur/MTP/humeur), DSL++ maison, simulateur
Rust, données vérifiées par le simulateur, professeurs LLM, RL long terme. Tailles multiples plus tard (Large → minis distillés).

À lire ensuite : `M2X_DESIGN.md` (conception complète validée), `PERSONA.md` (validé), `dsl/SPEC.md`, `sim/README.md`, `memory/`.

## Décisions déjà prises (ne pas rediscuter)
- Kev-0.8B est **abandonné** (archivé hors dépôt dans `Desktop/archive_preM2X/`). Référence de départ = K2-Horizon-4B GGUF via llama-server.
- Pas de déclencheurs écrits par le modèle : tête de réveil + mode réflexe. Le code ne garde que la sécurité vitale.
- Le savoir-faire doit être appris : pas de planificateur exact ni de `achieve` dans le DSL (le planificateur sert seulement à produire des données).
- Ne pas reprendre le fonctionnement de `Desktop/Dev/localai` (MineGPT) : on emprunte seulement ses fichiers de modèles.
- Budget Colab : 200 unités/mois (H100 ≈ 10 u/h). Tout prototyper en local / sur la machine louée avant.
- Professeurs : ChatGPT (jeton d'abonnement) + OpenRouter, clés en variables d'environnement, **jamais dans le dépôt**.

## État — phase 1 (fondations)
| # | Étape | État |
|---|---|---|
| 0 | `PERSONA.md` | FAIT (Maax, pote avec tout le monde, émotions ; corpus `data/persona/chat_corpus_fr.txt` = exemples seulement) |
| 1 | `dsl/` | FAIT : `SPEC.md` v3, `parse.py`/`parse.js` (parité), `fmt.py`, `gbnf.py` (grammaire typée), tests |
| 2 | `sim/` | FAIT v0 : Rust + PyO3, voir plus bas |
| 3 | Exécuteur mineflayer, même interface DSL | FAIT (banc miroir 26 scénarios, run5 45/46 ; clos sur décision de l'utilisateur, voir `memory/feedback-sim-good-enough.md`) |
| 4 | `teacher/` (client async, cache disque, ChatGPT + OpenRouter) | FAIT : client, tests, connexion ChatGPT, banc Luna/Sol (Luna = langage, Sol low = jugement) |
| 5 | Banc M2X (`M2X_DESIGN.md` §8) | FAIT : v1 (`bench/`, solutions de référence 100 %) + **référence K2 v1 mesurée** (`results/bench_k2_v1.txt`) |
| — | Phase 2 : moteur de données | **EN COURS** : v0 expert + HER + v1 familles faits ; **directeur des nuits (autonomie) en cours** (`datagen/director.py`, voir plus bas) |
| — | Tête de réveil : étiquettes | **FAIT v0** (Claude) : sonde du simulateur + contrefactuels, `heads/wake/` (voir plus bas) |
| — | Constructeur du jeu SFT | **FAIT v0** (Claude, branche `claude/sft`) : `sft/build.py`, mélange en tokens, masques, réveil, filtre des boucles (voir plus bas) |

### Phase 2 — moteur de données (commencée 2026-11-18 soir) — détails dans `datagen/README.md`
- `datagen/expert.py` (planificateur exact + cerveau expert en boucle fermée avec solutions de repli) et
  `datagen/gen.py` (tâches procédurales « obtenir N objets », jouées avec la boucle du banc → format exact du flux).
- `sim/.venv/bin/python datagen/gen.py --n 20000 --start 0 --jobs 24 --out data/gen/expert_v0.jsonl` (≈ 2 min) :
  18 441 / 20 000 réussis, 0 ligne invalide ; diamants 36 %, verre 75 %, le reste ≥ 93 %. `data/gen/` non versionné.
- **HER** (2026-11-19) : `datagen/her.py` ré-étiquette les échecs de l'expert avec un objectif réellement atteint,
  puis **rejoue** les tours dans un monde neuf (vérifié, 0 rejeu divergent). `--n 20000 --start 0` → `data/gen/her_v0.jsonl`
  : **1 325 épisodes ré-étiquetés sur 1 559 échecs** (85 %, 234 sans
  objectif utilisable, 0 rejeu divergent ; 4,6 min sur 4 cœurs). Déséquilibré : `diamond → iron_pickaxe` = 699 (53 %) ;
  des ré-étiquetages peu utiles (`→ stick` ~160) : à rééquilibrer/plafonner au moment de mélanger les données.
- **Diversité v0 insuffisante** (mesures dans `datagen/README.md`) : 1 famille de tâches, 12/43 verbes, paisible
  de jour, pensées/répliques gabarits (~200 `<think>` et 89 `<say>` distincts).
- **v1 familles de tâches** (2026-11-19, `datagen/families.py`, détails dans `datagen/README.md`) : combat, survie
  (faim, soins, nuit/lit, remonter, rentrer), stockage (ranger, filtrer, garder, prendre, fabriquer un coffre, junk),
  construction (plans procéduraux + `materials` + récolte + `build`), social (donner, rejoindre, répondre avec l'état
  réel, marquer/aller à un lieu), plusieurs ordres (même message ou 2e ordre en cours de route), et `get_danger`
  (v0 avec monstres, couche réflexe `Guard`). `gen.py --family all|liste` (défaut `get` = v0).
  Mesure graines 30000-32999 : **2 841 / 3 000 réussis, 0 ligne invalide, 0 mort, 23 verbes** (12 en v0), 22 s sur 4 cœurs.
  Test : `sim/.venv/bin/python datagen/test_families.py`. `bench/episode.py` : crochets `post_setup`/`inject` (données
  seulement ; `--brain ref` toujours 26/26, 8/8, 4/4). Ordres identiques au banc désormais écartés (la v0 pouvait
  en produire, ex. « fais des torches » : refiltrer à la régénération).
- **Organisation décidée le 2026-11-19 soir (`memory/data-focus.md`)** : le moteur de données (`datagen/`) passe à
  **Gemini** (brief `GEMINI.md`, branche `gemini/datagen`, journal `datagen/GEMINI_LOG.md`), recentré sur
  autonomie, proactivité, tâches très longues et jeu multi-joueurs (sessions jour + nuit ; les nuits seul ne sont
  qu'un cas). **Claude** fait le reste en parallèle : étiquettes de la tête de réveil (point 3 ci-dessous),
  constructeur du jeu SFT avec mélange en tokens (longs épisodes plafonnés ~25-30 %), plan de l'intuition (point 4),
  puis réflexes (point 2) après fusion du travail de Gemini sur `Guard`. Claude relit et fusionne, tient ce fichier.
- **Tête de réveil — étiquettes v0 FAITES (2026-11-19 nuit, Claude, branche `main`)** — détails `heads/wake/README.md` :
  - **Sonde** (sim + exécuteur, désactivée par défaut → banc inchangé) : `setup probe on halt=k at=TICK after=TICK`.
    Pendant une action, chaque nouvelle ligne `<d>`/`<ev>` = point de réveil candidat (journal `probe_log()`) ; en
    mode sonde `<d>` signale aussi un monstre observé qui passe sous 16/8/4 m (`$e3 zombie 6m NW hp 20`) et seulement
    les baisses de PV ; arrêt `interrupted` au k-ième point ou à l'heure `at` ; `after` = règle hurt/hostile coupée
    avant ce tick. Exécuteur : même règle + op `probe_log` (`node --check` seulement, **non testé sur serveur**).
  - `heads/wake/label.py` : rejeu déterministe depuis le clone d'avant l'action ; à chaque point, A « rien » (action
    continue, vieille règle au plus tôt 5 s après) vs B « réveil » (l'expert joue maintenant) sur 45 s ; score
    −100·morts + 20·tâche + PV + 0,25·objets (+ temps de survie) ; réveil si B ≥ A + 4 ; type tiré du tour de B
    (fight/flee de `Guard` = `act` réflexe, `<think>` retiré). `chat.py` : message pendant une action (ordre/question
    → réveil si l'attente dépasserait 5 s ; bavardage entre autres joueurs → rien). Fin d'action : type du tour suivant.
  - Lot `data/wake/wake_v0.jsonl` (non versionné) : 5 000 épisodes (graines 60000-64999) en 56 s ; 25 240 étiquettes :
    none 49 %, think 42 %, act 7 %, say 1 %. Réveil : chat 56 %, monstre qui approche 29 %, ≤ 4 m 21 %, hurt 11 %.
  - Vérifié : `test_sim` vert, `--brain ref` 26/26, 8/8, 4/5 (inchangé), `test_families` OK.
  - Limites : étiquettes aussi bonnes que l'expert (`Guard` qui combat une araignée à 10 PV → « rien » gagne) ;
    nuits du directeur pas encore étiquetées (Gemini : activer `setup probe` + `WakeEpisode`) ; pas de « parler »
    spontané (professeurs plus tard). **Suite Claude** : constructeur du jeu SFT avec mélange en tokens (étiquettes de
    réveil incluses), plan de l'intuition (à proposer avant d'implémenter), puis réflexes après fusion de `Guard`.
- **Constructeur du jeu SFT v0 FAIT (2026-11-19, Claude, branche `claude/sft`)** — détails `sft/README.md` :
  - `sft/build.py build --out data/sft/v0` lit les lots (`data/gen/{sessions,nights,fam,expert,her}_*.jsonl`,
    `data/wake/wake_*.jsonl`, texte brut), produit `train/val.jsonl` + `manifest.json` + `report.md`. Échantillon =
    texte + `targets` (spans des lignes écrites par le modèle ; pas les `<act>` de fond `pre_do` ni les lignes
    rejouées avant la nouvelle `<obs>` d'une fenêtre compactée) + `wake` (position, étiquette).
  - Mélange en **tokens** (`sft/mix.json`, à valider) : session 20, night 8 (groupe long ≤ 28 %), families 30, get 10,
    her 3, wake 9, knowledge 5, general 15 ; renormalisé sur les sources présentes ; `key_cap` par tâche
    (HER `diamond -> iron_pickaxe`) ; val 2 % par (source, graine). Ratios car./token mesurés avec le tokenizer K2
    (`calibrate`, `sft/token_ratio.json` : 2,28-2,61).
  - Filtres : banc figé (graines, pseudos, ordres), `<res> invalid`, doublons, > 16k tokens, **boucles** (même
    `<act>` → même `<res>` sans gain > 3 fois : échantillon coupé avant la 2e répétition).
  - `sft/test_build.py` : 8/8. Mesure sur petits lots (`data/sftsrc/`, graines 70000-74005) : 711k tokens train.
  - **Trouvé** : les sessions de Gemini bouclent (27/50 fenêtres écartées : `build maison`/`build sol` → `ok 0s`
    sans rien poser, des dizaines de fois) ; nuits 1/32 + 7 coupées. À corriger dans `datagen/` (Gemini).
  - Reste : `<sys>` court à décider et ajouter ; étiquettes critiques (`turns`) pas encore attachées ; sources
    `knowledge`/`general` à produire ; puis plan de l'intuition (à proposer avant d'implémenter), puis réflexes.
- **Essai SFT (décidé 2026-11-19 avec l'utilisateur, `memory/sft-compute.md`)** : 1) pilote QLoRA sur le PC
  (RTX 4070 Laptop 8 Go) pour valider le circuit (données, masques, tête de réveil, perte qui baisse) ; 2) vrai
  essai sur vast.ai (A100/H100 80 Go, fenêtres 16k entières) pour voir si le banc bouge ; 3) Colab réservé à la
  chirurgie + SFT final (budget). Cet essai se fait sur K2 **non modifié** (avant chirurgie) : il valide données et
  format, pas le modèle final.
  - **`sft/train.py`** (pilote fait, voir plus bas) : base 4 bits NF4 (bitsandbytes) + LoRA r16 sur q/k/v/o/gate/up/down,
    checkpointing ; tête 250k appliquée **seulement aux positions cibles**, par morceaux de 1 024 ; lots groupés par
    longueur avec padding (pas de packing) ; échantillons > `--max-len` (4 096) coupés en morceaux ; tête de réveil
    MLP(2560→256→4) sur l'état final en fin de ligne étiquetée, CE pondérée (`manifest.wake_class_weights`),
    perte = LM + 0,5·réveil ; éval (perte val, précision/rappel du réveil) tous les 50 pas ; sauvegarde
    `runs/<tag>/lora`, `wake_head.pt`, `log.jsonl`.
  - Modèle HF `IFM/K2-Horizon-3.7B` (dense, 36 couches, d2560, vocab 250 624, `trust_remote_code`, transformers ≥ 5.4)
    téléchargé dans le cache HF (`~/.cache/huggingface/hub/models--IFM--K2-Horizon-3.7B`, ~7,5 Go ; vérifier que les
    36 `model-*.safetensors` sont là, sinon relancer
    `uv run --no-project --with huggingface_hub python -c "from huggingface_hub import snapshot_download as s; s('IFM/K2-Horizon-3.7B')"`).
  - Venv d'entraînement **`sft/.venv`** (Python 3.13, séparé de `sim/.venv`), installation lancée (vérifier
    `sft/.venv/Scripts/python -c "import torch;print(torch.cuda.is_available())"`, sinon refaire) :
    `uv venv sft/.venv --python 3.13 && uv pip install --python sft/.venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu128 && uv pip install --python sft/.venv/Scripts/python.exe "transformers>=5.4" peft bitsandbytes accelerate safetensors huggingface_hub`
  - **Pilote local FAIT (2026-11-19, `runs/sft_pilot`, non versionné)** sur `data/sft/test` (711k tokens, 48 pas,
    ~25 min, ~500 tok/s, pic 7,0 Go) : perte val LM **2,55 → 0,41** ; réveil précision 0,32 → 0,73 (rappel none 0,66,
    think 0,89, act 0,60, say 0,30 sur 10 exemples). Circuit validé (masques, tête de réveil, sauvegarde).
    Corrections de `train.py` pour tenir dans 8 Go : (1) perte LM par morceaux de 512 **avec checkpoint** (avant :
    logits 250k de tous les morceaux gardés pour le backward → débordement en mémoire partagée Windows, > 10 min/pas) ;
    (2) plus de masque de padding (padding à droite + causal suffit) et `use_gqa_in_sdpa` forcé à False : sous
    Windows pas de flash SDPA et le noyau mem-efficient refuse `enable_gqa` → noyau « math » (scores L×L fp32 = 2 Go
    à 4k → OOM). `--log-mb` = journal par micro-lot ; `--bf16` = base non quantifiée (grosse carte, sans bitsandbytes).
  - **Jeu complet `data/sft/v0` construit** (`sim/.venv/Scripts/python sft/build.py build --out data/sft/v0`) :
    train 24 888 éch. / 9,15 M tokens, val 763 / 653k ; 12,4k étiquettes de réveil ; `general` absent (0).
  - L'utilisateur juge bien que la tête de réveil choisisse moins souvent « rien » (rappel none 0,89 → 0,66 au profit de act/say).
  - **Prochaine étape : voir la section « SESSION SUIVANTE » en tête de ce fichier**, puis vrai essai sur vast (A100 80 Go, `--bf16 --max-len 16384 --tok-budget 16384`, ~45 min
    estimées, ~0,65 $ ; crédit vast 1,36 $ le 19/11) : instance avec image PyTorch, modèle téléchargé depuis HF sur
    l'instance, `sft/train.py` + `data/sft/v0` envoyés en scp. Puis brancher l'adaptateur sur le banc (cerveau HF)
    et comparer à K2 v1 sur un sous-ensemble.
  - **Message transmis à Gemini (via l'utilisateur)** : boucles dans `sessions.py` (27/50 fenêtres) et nuits (8/32), voir plus haut.
- **Décidé avec l'utilisateur (2026-11-19, fin de session) — à faire dans cet ordre, tout en local, sans professeurs :**
  1. **Autonomie** (priorité : K2 = base 0, stagnation ~100 % la nuit ; nos données ne sont que des épisodes courts
     déclenchés par un ordre) : nuits jouées par un **expert « directeur »** qui choisit seul ses objectifs
     (`<meta> project`/`milestone done_when=`/`task`) et enchaîne les experts existants (récolter, fabriquer,
     construire, ranger, dormir, se défendre) ; moments de choix (« base trop petite → agrandir », « coffres pauvres →
     miner », « nuit → dormir ou miner sous terre ») ; épisodes longs avec compactions et reprise depuis `<world>` ;
     stagnation étiquetée + récupération (changer de plan, `project drop`) ; découpage en fenêtres pour l'entraînement
     (et cible de la tête critique). Mesure = métriques de la suite nuit du banc, sur graines hors banc.
  2. **Réflexes** : dangers variés (lave, chute, noyade, nuit qui tombe en minant, inventaire plein, faim pendant
     une longue tâche, creeper pendant une construction) ; format réflexe court (action immédiate sans `<think>`,
     cible 100-200 ms).
  3. **Tête de réveil** : étiquettes {rien, réfléchir, agir vite, parler} sur chaque événement — **v0 faite** (`heads/wake/`).
  4. **Intuition** (demandé par l'utilisateur, à concevoir) : M2X doit « sentir » la bonne action sans tout
     raisonner. Pistes : réponses directes sans `<think>` quand la situation est claire (le `<think>` réservé aux cas
     durs), tête critique/valeur et tête d'imagination (prédire `<res>` avant d'agir, entraînées sur les `expect` et
     `surprise`), classement de candidats par la valeur, distillation des choix de l'expert/du directeur. Proposer un
     plan à l'utilisateur avant d'implémenter.
- **Étape 1 « Autonomie » EN COURS (2026-11-19, session 2) — `datagen/director.py`** (détails `datagen/README.md`) :
  directeur scripté qui joue une nuit seul : écrit `project`/`milestone done_when=`/`blueprint`/`keep`/`mark`,
  enchaîne des jobs (Get = expert v0, Collect = matériaux exacts + `take` depuis les coffres, Build, Store = un coffre
  par catégorie `@coffre_pierre/bois/minerais/mobs`, Chests, Sleep, Mine, Shelter, Food, Gear = plastron équipé) sous
  `Guard` ; choix écrits en `<think>` (abri d'abord, base trop petite → agrandir, coffres pauvres → miner, nuit →
  dormir/miner sous terre/s'abriter) ; stagnation détectée (budget de tours, temps sans progrès, même action ratée 3×)
  → abandon + délai, `project drop` après 2 échecs. `NightEpisode` : `<world>` reconstruit (projets, jalons, plans,
  lieux) à chaque compaction, fenêtres d'entraînement = flux avant chaque compaction, étiquette par tour = progrès
  dans les 10 min suivantes, événements du directeur (`start/done/failed/stuck/drop/interrupt`). Nuit coupée et
  `broken` au-delà de 25 morts.
  - Lancer : `sim/.venv/bin/python datagen/director.py --n 8 --start 40000 --hours 8 --bench-like --jobs 4` (mesure,
    réglage du banc, autres graines) ; données : `--out data/gen/nights_v1.jsonl` (sans `--bench-like` = kits,
    heures, en-têtes variés). ~5-20 s par nuit de 8 h.
  - **Dernière mesure** (graines 40000-40007, bench-like, 8 h, avant le correctif A* ci-dessous) : 7/8 nuits vont au
    bout ; base moy 351 blocs (méd 272), coffres moy 3 635 objets (méd 4 533, ~16-19 sortes), stagnation méd 49 %,
    morts ~10/nuit, 0 ligne invalide (K2 : base 0, stagnation ~100 %).
  - Corrigés hors `datagen/` : **simulateur** `lib.rs` émet enfin `<ev> milestone X done` (perdu avant) ;
    **`path.rs` : l'A* ne creuse plus les blocs posés par le bot ni coffres/fours/tables/lits** (il cassait les
    coffres de la base en passant → stock à 0 sur 40001). `test_sim` vert, `--brain ref` toujours 26/26, 8/8, 4/4
    (`pro_mine_rush` = mesure, « -- » avant comme après), `test_families` OK. **Mesure après correctif A*** (mêmes
    graines) : 7/8 nuits complètes, base moy 256 (méd 230), coffres moy 3 329 (méd 3 432, ~16 sortes), stagnation méd
    49 %, morts 8/nuit, 0 invalide.
  - **Session 3 (2026-11-19, PC Windows 32 threads : 48 nuits en ~80 s avec `--jobs 24`)** — corrigé :
    - **coffres vidés (40001, 40019)** : `branch_mine y=72` lancé en surface à la base traversait le coffre `@home`
      (le coffre et son contenu étaient ramassés). Simulateur **et** exécuteur : les tunnels (`strip_mine`,
      `branch_mine`) ne creusent plus les blocs posés par le bot ni coffres/fours/tables/lits (`unreachable` « own
      base block ahead ») ; les escaliers (`descend`/`ascend`) épargnent seulement les **coffres** (`descend` choisit
      une autre direction si la 1re marche touche un coffre) — protéger aussi les stations cassait `pro_diamond`
      (le script de réf. descend à côté de son four). L'exécuteur suit les blocs posés (`this.placed`).
    - **`chop`** (sim + exécuteur) : ignore les bûches posées par le bot (piliers des tours, pris pour des arbres
      enfermés → 250 `could not reach the trunk` sur 40019) et essaie l'arbre suivant (4 ratés max) au lieu d'échouer.
    - **directeur** : essence de bois = arbres visibles d'abord (le kit de chêne faisait choisir le chêne en taïga) ;
      `oak_planks` des plans remplacé par l'essence locale ; mémoire « introuvable » (`mine X` → `no_target_known` :
      X et ce qu'il donne, ex. sable → verre, marqués 2 h ; le remplissage et les jalons de stock les évitent,
      `Collect` abandonne tout de suite, `Build` re-planifie sans vitres) — avant : ~330 `mine sand` ratés sur 40017.
    - Vérifié : `test_sim` vert, `--brain ref` 26/26, 8/8, 4/5 (identique à avant : `pro_mine_rush` = mesure),
      `test_families` OK, `node --check` exécuteur (banc miroir **non relancé**).
    - **Mesure 48 graines (40000-40047, bench-like, 8 h)** : 42/48 complètes (6 coupées par le budget de 2 500
      décisions), base moy 468 / méd 382 / min 20 (1 seule < 100), coffres méd 5 957 / min 1 219 (~21 sortes, 0 nuit
      vide), morts méd 8 (max 24, 0 nuit cassée), stagnation méd 47 %, 0 invalide.
  - `families.Guard` : acculé (`nowhere to run`/fuite à 0 s) → se bat ; 2 réactions à 0 s ou monstre inaccessible
    → ignore la menace 3 tours ; sans arme → fuit (sauf araignée seule, PV ≥ 16).
  - **Reste à faire** : trop de morts (méd 8/nuit, surtout la nuit en surface pendant des fuites/combats) ;
    stagnation encore ~47 % ; budget 2 500 décisions épuisé sur 6/48 nuits ; puis générer un lot (`--out`), vérifier
    quelques flux à la main, et seulement ensuite étape 2 (réflexes). Diagnostic rapide : compter verbes/échecs par
    flux (voir `datagen/README.md`) ; pour trouver le tour où un compteur chute, envelopper `NightEpisode.turn`
    et comparer `w.state()` avant/après.
- Ensuite : professeurs pour varier ordres/pensées/répliques (demander avant les gros lots, quota ChatGPT),
  discussions libres, gros lot v1 (`--n 20000+` sur vast/Colab). — gros lots sur un pod vast.ai ou Colab en runtime CPU (`memory/compute-nights.md` ;
  la session Claude n'a que 4 cœurs).

### Étape 5 — banc M2X v0 → v1 (2026-11-18, machine vast.ai) — détails dans `bench/README.md`
`bench/` : `run.py` (lanceur), `episode.py` (boucle du flux : validation `parse.py`, `<eot>` avant les résultats,
temps de réflexion mesuré passé dans le simulateur), `brains.py` (`k2` = llama-server + GBNF typée, `k2:nogbnf`,
`ref` = solutions scriptées), `prompt.py` (persona + aide-mémoire DSL pour les modèles non entraînés),
`scenarios.py` (26 tâches, 8 réflexes, 5 pro), `night.py` (3 graines × 8 h, 2 500 décisions max), `speech.py`
(30 situations + juge Sol low + fichier de notes pour l'utilisateur), `general.py` (75 items GSM8K/ARC/MGSM-fr +
suites `llm_bench.py`), `data/`.
- Lancer : llama-server K2 sur :8090 (tmux `llm`, commande plus bas, avec le spéculatif n-gram), puis `sim/.venv/bin/python -u bench/run.py --brain k2 --tag X`
  (tout le banc ≈ 1,5-2 h, tmux `bench`). Vérifier les scénarios : `--brain ref --suites tasks,reflex,pro` → 26/26, 8/8, 4/4.
- **Figé** : graines 900000-999999 + pseudos Lina/Tomy/Sam/Kev réservés (`memory/bench-frozen.md`).
- Changements faits pour que le banc soit juste (tests `sim` et `dsl` verts) :
  - simulateur : état `placed` (blocs posés encore debout) et `stored` (contenu des coffres) ; `place` sans `at=`
    pose aussi contre une paroi (avant : « no free spot » dans un trou 1×2) ; `descend` s'arrête au bord d'une grotte
    (`partial`/`unreachable`, avant : « ok » au-dessus du vide puis chute mortelle) ; la fiche montre les blocs
    notables posés (`gold_block`, `diamond_block`, `glass`…), **même liste dans `executor/executor.js`**.
    L'exécuteur ne gère pas encore le cas « grotte sous `descend` » comme le simulateur (non vérifié, banc miroir non relancé).
  - `dsl/gbnf.py` : une ligne de texte (`<think>`, `<say>`) ne peut plus contenir `<` (K2 y glissait `</ifm|think>`).
- Constaté : `mine iron_ore` échoue en `no_path` sur ~20 % des graines (A* du simulateur) → à surveiller pour les données.

- **v1** (demandé par l'utilisateur) : budget par tour 256 → 1024 tokens (`bench/episode.py` `TURN_MAX_TOKENS`).
  En v0, K2 tournait en boucle sur un `blueprint` coupé à 256 tokens (nuit 900302 : 842 tours `invalid` sur 889).
  `--brain ref` v1 : 26/26, 8/8, 4/4. Run K2 v0 arrêté en cours (partiel gardé dans `results/bench_k2_v0_partial*` :
  tasks 12/26, reflex 3/8, pro 0/5, nuit 900301 = 2 494 tours en boucle sur `retreat`, 0,43 h de jeu, base 0).
- **Accélération K2 mesurée** (31 tours réels du banc, GBNF, RTX 3090) : décodage spéculatif n-gram de llama-server
  (`--spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 16`) **550 → 260 ms/tour**
  (125 → 255 tok/s) ; sorties pas strictement identiques (2 069 vs 2 124 tokens). `-np 4` en parallèle : ×1,4 seulement.
  Contexte long (~16k) : 86 tok/s au lieu de 125. La référence K2 v1 est mesurée **avec** le spéculatif.
- **Référence K2 v1 (fin 2026-11-19, RTX 3090, spéculatif n-gram)** — `results/bench_k2_v1.{txt,jsonl}`, flux dans `results/bench_k2_v1_streams/` :
  tasks **9/26** (s'arrête après réussite 1/8, 21 tours invalides/269) ; reflex **6/8** (1re réaction méd. 618 ms, 0 mort) ;
  pro **0/5** ; nuits **base 0 bloc sur les 3 graines**, stagnation 98-100 % (900302 : 4 685 invalides/9 629, 52 objets en coffre) ;
  parole naturel 2,27 / ton 2,30 / pertinence 2,40 sur 5, gêne 23/30, style auto 18/30 (boucles de répétition fréquentes) ;
  général ARC-C 19/25, GSM8K 24/25, MGSM-fr 15/25 ; decide 14/20, yesno 12/12, know 14/18.
  `results/bench_k2_v1_speech.md` : colonne « ta note /5 » à remplir par l'utilisateur (facultatif).

### Étape 4 — état (2026-11-18, machine vast.ai)
`teacher/` (Python, `httpx` installé dans `sim/.venv`) :
- `client.py` : `Teacher().ask(Req(...))` asynchrone. Fournisseurs `chatgpt` (abonnement via le backend Codex
  `chatgpt.com/backend-api/codex/responses`, flux SSE, jeton de `~/.codex/auth.json` renouvelé automatiquement et réécrit)
  et `openrouter` (`OPENROUTER_API_KEY`, coût exact via `usage.include`). Concurrence par fournisseur, nouvelles
  tentatives (429/5xx, `retry-after`), cache SQLite (`~/.cache/m2x/teacher.sqlite`, clé = hachage de la requête,
  `variant` pour plusieurs tirages), sortie JSON par schéma (revalidée), plafond `budget_usd`, en-têtes de quota
  `x-codex-*` gardés, **filtre vie privée** (e-mail, pseudo, chemins ; `M2X_PRIVACY_BLOCK` pour en ajouter).
- `run.py` : lots JSONL → JSONL, reprise automatique. `test_teacher.py` : 11/11 (faux serveur, sans réseau).
- Codex CLI 0.170.0 installé (`npm i -g @openai/codex`). Connexion faite le 18/11 (`codex login --device-auth` lancé
  par Claude, l'utilisateur valide le code sur auth.openai.com/codex/device ; il ne peut pas taper de commandes).
  Sur une machine vierge : refaire cette connexion. Abonnement **Plus** ; quota hebdo à 77 % le 18/11 au soir
  (en-têtes `x-codex-secondary-used-percent`, remise à zéro ~19/11 11h UTC) → **surveiller le quota avant les gros lots**.
- `eval_teachers.py` (32 requêtes/modèle : répliques Maax, ordres variés, meilleure action, émotion) → `results/teacher_eval_v1.jsonl` :
  | modèle | erreurs | style auto | jugement | émotion | latence méd. | tokens sortie méd. |
  |---|---|---|---|---|---|---|
  | `gpt-6-luna` high | 0/32 | 78/78 | 6/8 | 8/8 | 3,7 s | 82 |
  | `gpt-6.2-sol` low | 0/32 | 78/78 | 8/8 | 7/8 | 3,3 s | 46 |
  À la lecture : les deux sont naturels et dans le ton de Maax. Luna colle mieux au goût du persona (idées
  « fais un truc stylé » sobres ; Sol propose des trucs bizarres), mais met parfois des accents et a une faute
  de frappe (« bches »). Luna a raté 1 jugement clair (donner 1 lingot au lieu de 12) ; son erreur sur le creeper
  est discutable. Le quota n'a pas bougé (77 %) pour 64 requêtes.
  **Choix (règle de l'utilisateur « Luna si suffisant, sinon Sol low »)** : `TEACHERS` dans `client.py` =
  langage → `gpt-6-luna` high, jugement/cas durs → `gpt-6.2-sol` low. Échantillon petit : à revoir si les données déçoivent.
- Étape suivante faite : banc M2X v0 (étape 5, plus haut).

### Étape 3 — état (2026-11-18, machine vast.ai)
`executor/` (Node, mineflayer) : même interface que `sim/` (AST de `dsl/parse.js` → même `Outcome`
`status dur cause note items hp events failed_expect res`, même fiche `<obs>` et mêmes `<d>`).
- `executor.js` : les 43 verbes simulés + requêtes + méta, halts (`until`, `timeout=`, échéance 20 min, mort,
  interruptions `hurt`/`hostile`), `setup` = mêmes commandes que le simulateur via commandes serveur (+ `fill`,
  `command`, `reset_memory`). Connaissances du jeu lues dans `sim/data/mc.json` (mêmes choix d'outil/nourriture/recettes).
- `data.js` (mc.json + names.json), `build.js` (port de `sim/src/build.rs`), `fmt.js` (conditions → texte).
- `serve.js` : JSON-lines sur stdin/stdout ; `client.py` : classe `Real` = même interface que `sim/m2x.py` `World`.
- `mirror.py` : 19 scénarios joués dans le simulateur et sur le serveur (plateforme identique en (3000,150,3000)),
  compare statut/cause/inventaire/durée. `python executor/mirror.py [noms] [--sim-only] [--tag X]` →
  `results/mirror_<tag>.{json,txt,log}`. Lancer avec `sim/.venv/bin/python` (`-u` pour voir la sortie en direct).
- Simulateur : ajout de la commande `setup fill` (`sim/src/lib.rs`), reconstruit, `test_sim.py` vert.

Résultats : run1 (avant corrections) 18/37 identiques ; run2 36/37 ; **run3 37/37 identiques (statut+cause+inventaire)**,
durée réel/sim médiane 1,25 (min 0,62, max 2,08). Corrections du 18/11 soir :
- simulateur : `goto`/`approach` visent les pieds (`goto_ex(.., feet_only)`), plus « la tête à 1 bloc » — sinon il
  « arrivait » sous une cible enfermée en creusant dessous (`no_path`) ; `test_sim.py` vert.
- exécuteur : **mineflayer-pathfinder lit `scafoldingBlocks` (sic)** — notre `scaffoldingBlocks = []` était ignoré et le
  bot posait terre/cobblestone en marchant (corrigé aussi dans `agent.js`) ; ramassage sans creuser (`pickupNear`) ;
  pas de déplacement pour miner un bloc déjà à portée (œil ≤ 4,5) ; outil minimal trié par tier comme le simulateur.
- `dig_place` 8/9 dans run2 = objet raté au hasard (9/9 sur 2 rejeux). Débogage : `M2X_TRACE=1` journalise chaque
  changement de bloc près du bot ; op `blocks` dans `serve.js` (noms de blocs à des positions).

Session du 18/11 vers 18h — 7 scénarios ajoutés au banc miroir (26 au total, 46 lignes d'action) :
`fight_zombie`, `danger_interrupt` (interruption `hostile=5`), `until_hostile`, `death_fall` (mort par chute puis
réapparition), `sleep`, `ascend`, `branch_mine`. Utilitaires : `NIGHT_EASY` ; les `setup` `command` (commande serveur
brute) sont ignorés par le simulateur. **run4 : 41/46 identiques (43/46 même statut)**, durée réel/sim médiane 1,22.
Écarts trouvés et corrigés (chacun revérifié seul sur le serveur, tous `==`) :
- simulateur : **chute quand le bloc sous les pieds disparaît** (`Sim::settle()`, appelée à chaque pas et après
  `mine_at`) ; régénération **+1 PV/s en paisible** (mesurée) ; setup **`spawning on=false`** (champ `natural_spawn`,
  mis dans `BASE` du banc ; sur le serveur = `gamerule spawn_monsters`) ; `sleep` ne compte plus la nuit sautée dans
  `dur` (champ `skipped` : 5 s au lieu de 5 min). `test_sim.py` vert.
- exécuteur : `settle()` après chaque bloc miné (attendre l'atterrissage, sinon la chute mortelle tombait dans
  l'action suivante) ; message de mort « was doomed to fall » → `fall` ; le coup fatal émet aussi `hurt` (comme le
  sim) ; `now()` interpolé à l'horloge murale (l'heure serveur n'arrive qu'une fois par seconde → durées arrondies à 1 s
  avant) ; `sleep` attend l'heure après le réveil (« slept until morning ») ; `collect` attend le délai de ramassage de
  2 s des objets jetés ; `branch_mine` revient **exactement** sur la case du tunnel (`goto(back, 0, {exact})`, sinon
  tout le tunnel suivant était décalé d'un bloc) ; `M2X_TRACE=1` journalise aussi chaque changement de santé.
- `executor/README.md` écrit (fichiers, lancement, commandes setup, différences connues). `sim/README.md` à jour.
- Instable vu une fois dans run4, non reproduit : `until_hostile` (le zombie ne semblait pas vu par `hostileDist`,
  coups étiquetés `fall`, bot mort) et un « hurt 5 by fall » sur terrain plat dans `branch_mine`. À surveiller avec
  `M2X_TRACE=1` (lignes `health` dans le `.log`).
- **run5 (banc complet après corrections) : 45/46 identiques, 46/46 même statut**, durée réel/sim médiane 1,23
  (min 0,60, max 2,75). Seul écart : `strip_mine` sans `raw_iron` côté réel — aléatoire (4/4 en rejeu seul) :
  l'objet tombe dans la niche latérale du minerai, rebondit, et le bot est déjà 2 blocs plus loin. Corrigé :
  `tunnel()` ramasse (`pickupNear(2)`) juste après les minerais de chaque pas ; `strip_mine`+`branch_mine` 2/2.
  `M2X_TRACE=1` journalise aussi les objets au sol vus par `pickupNear` (lignes `pickup`).
- À noter (n'affecte pas le banc, scénarios `random`) : `death_fall` dégâts de chute sim `hurt 6` vs réel `hurt 12`
  (les deux meurent) ; `fight_zombie` réel sans `rotten_flesh` ramassé.

Étape close (2026-11-18) : l'utilisateur juge que peaufiner le simulateur rapporte peu. Laissé de côté :
calibrage des durées par verbe (`dig` réel ≈ 2× plus lent, `descend` 1,5×, `ascend` 1,4×, `branch_mine` 0,77×),
scénarios `follow`/`give`/`explore`. N'y revenir que si un vrai blocage apparaît pour les données.

### `dsl/` (étape 1)
Tests : `python golden/make_golden.py` (192 cas), `python test_golden.py`, `node test_golden.js`,
`python fuzz_parity.py 20000` (0 écart JS/Python), `python test_gbnf.py` (139/139). `try_llama.py` : grammaire
chargée dans llama-server avec K2, surcoût ≈ +1 ms/token.

### `sim/` (étape 2) — détails dans `sim/README.md`
- Crate Rust `m2x_sim` + module Python (maturin) + `sim/m2x.py` (texte DSL → `parse.py` → Rust → lignes `<res>/<ev>/<d>`).
- Monde en colonnes paresseuses, sections palettisées copie-sur-écriture (`clone()` ≈ gratuit pour le rejeu par action) ;
  7 biomes, arbres, minerais, grottes ; A* qui creuse ; faim/PV/chute/lave/noyade ; zombie, squelette, araignée,
  creeper, animaux ; mort/réapparition ; coffres, fours, lit ; `blueprint` → `build`/`built()`.
- 43 verbes simulés ; non simulés (`invalid`) : ferme, élevage, enchantement, alchimie, échanges, `use`, arc, bouclier.
- `cd sim && .venv/bin/python test_sim.py` → 27/27. Débit ~600 actions/s (1 monde), ~2 600/s (`VecSim` ×64) :
  **loin des 100k/s visés** (génération de colonnes 0,74 ms, A* qui échouent). Pistes dans le README.

## Référence de départ (à battre par M2X)
- `llm_bench.py` (suites `decide` 20 cas + `yesno` 12, cas dans `bench_cases.py`) ; résultats `results/llm_bench_*.jsonl`.
  K2-Horizon-4B Q4 : 27/32, ~540 ms (raisonnement coupé) ; meilleur des petits modèles testés (Spark-X2.6 25, ≤2B éliminés).
  Raisonnement raccourci par consigne/GBNF = précision qui chute (16/20 → 8-11/20) : à régler par l'entraînement.
- `agent.js --brain k2` : 17/17 ordres en jeu, DONE 17/17, médiane ~930 ms (résultat `results/agent_k2_one.json`).
- Biais d'ordre des options fort même à 4B → mélanger à l'entraînement ; listes longues = baisse → filtrage côté code.

## Lancer (Linux / machine louée : voir `setup_vast.sh`)
- Serveur Minecraft vanilla 1.21.11, port **25570**, hors ligne : `cd server && java -Xmx2G -jar server.jar nogui`.
  Le bot s'appelle `Maax` (op ; ex-`KevBot`, renommé le 19/11) ; le joueur de l'utilisateur **ZeiK_0** est op.
- llama-server K2 (port 8090) :
  `llama-server -m K2-Horizon-4B-Q4_K_M.gguf --host 127.0.0.1 --port 8090 -ngl 99 -fa on -c 16384 -np 1 --jinja --reasoning-format deepseek --reasoning off --spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 16`
  (sur vast : `/root/llama.cpp/build/bin/llama-server`, modèle `/root/models/compare/`)
- Bot : `node agent.js --free --tpto ZeiK_0` ; chat `!do <ordre>`, `!tp`.
- Exécuteur DSL : `python executor/client.py` (REPL : lignes `<act> …`, `:obs`, `:state`, `:setup {json}`) ; banc miroir `executor/mirror.py`.
- Sur vast.ai : serveur dans tmux `mc` (`tmux attach -t mc`), bancs dans tmux `exec`.
- Bench : `python llm_bench.py --models k2_4b [--suites extra] --tag X` (stdlib seulement ; chemins des modèles en tête du fichier, à adapter).
- Sous Windows (PC de l'utilisateur) : Java 21 du launcher Microsoft Store, `llama-server.exe` et GGUF dans
  `<localai-dir>` ; ports 25600/25700 = instances MineSim de localai, ne pas y toucher.

## Phases suivantes (rappel, `M2X_DESIGN.md` §9)
2. Moteur de données (connaissances, scénarios procéduraux vérifiés, planificateur exact pour les données, HER, professeurs, auto-amélioration, nuits simulées).
3. Chirurgie (analyse locale puis H100). 4. SFT multi-tâche. 5. RL + DPO. 6. Mini de brouillon + serveur, vraie nuit.

## Pistes notées
- Accélérer K2 en attendant M2X : QLoRA réponses courtes, réflexes en code + appel sur événement, `--cache-reuse`, décodage spéculatif.
- MC-LLM (TargetedEntropy) : idées seulement — scénarios par niveau de danger, sortie structurée, fréquence de décision adaptative, garde-fou destructif.


---

## #15 · 2026-12-16 — M2X v3 / R1 Architecture + Genesis Data + Benchmarks v1 vs Colab DPO v2 vs OVH Genesis SFT v1

### Nouveaux modules livrés & vérifiés (`test_m2x_v2_suite.py` & `test_m2x_r1_modules.py` PASS)
- **Architecture v3/R1** : `heads/multi_head_v3.py` (5 têtes orthogonales + `surprise_head` + Kendall weighting + export CPU), `heads/action_pointer_r1.py` (Action Decoder + Pointer Network + Action Chunking), `heads/early_exit_r1.py` (`[8, 18, 26]`), `sft/mole_r1.py` (Mixture of LoRA Experts 8×r32), `imagination_v3.py`, `memory_rag_v3.py`, `profiles_low_hw.py`, `surgery/vocab_dsl_v3.py`.
- **Pipeline Genesis** : `datagen/genesis_v2_factory.py` (`2 239` exemples vérifiés Rust, `0` fuite famille racine, `mine:oak_log = 5.9%`), `datagen/orchestrate_frontier_teachers.py` (Codex GPT 6.2 Sol + Claude Sonnet 5.5 + CommandCode DeepSeek V4.1 Flash → `168` exemples vérifiés Rust via `frontier_teacher_bridge.py`), `sft/train_genesis_sft_l40s.py`, `sft/train_dpo_v2.py` (`cache_ref=True` + `logits_to_keep`), `sft/train_grpo_online_v3.py` (3 politiques), `bench/eval_causal_invariance.py`.

### Benchmarks gelés RTX 4070 (`full_ministral` v1 reste la baseline de référence)
| Banc | `full_ministral` (v1) | Colab `v2_dpo` | OVH `genesis_sft_v1` |
|---|---:|---:|---:|
| `tasks` | **21/26** | 12/26 | 13/26 (`s'arrête après réussite 12/12`) |
| `reflex` | 6/8 | 6/8 | **7/8** *(record !)* |
| `pro` | **3/5** | 3/5 | 1/5 |
| `diag` | **45/60** | 35/60 | 28/60 (`danger 4/4` = **100 %**, record !) |
| `invalid (run.py)` | 25 | **0** | **1** |

### Diagnostic précis pour le prochain run (A100/H100 Google AI Ultra)
1. **Ne jamais fine-tuner sur `full_ministral_sft` sans 60–70 % de replay du corpus SFT v1** (sinon oubli des trajectoires multi-tours & primitives `goto/break/store/take/give`).
2. **Baisser le LR correctif à `2e-5` (pas `1e-4`)** sur un checkpoint déjà SFT 62M tokens.
3. **Limiter les tours sans `<act>` (social/wait) à ≤ 5 %** (ils représentaient ~30 % dans `genesis_v2` → trop de `yielded` prématurés).
4. **0 VM cloud active** (Colab T4 stoppée `0.00 CU/hr`, OVH V100S détruite `0 €/h`).


---

## #16 · 2026-12-16 16:17 — Passation vers Antigravity Ultra (`C:\Users\Public\m2x`)

### Run EN COURS sur OVH V100S 32 Go (`tmux genesis_v3`, continue en autonomie)
- **VM OVH active** : `m2x-gen3-v100s` · IP **`<ovh-vm-ip>`** · ID **`<ovh-vm-id>`** · `t2-le-45` (`GRA11`, V100S 32 Go HBM2).
- **Clé SSH** : `<ssh-key>` (user `ubuntu`).
- **Dataset** : `data/genesis_v3/train.jsonl` (**5 668 ex.** = **70 % Replay v3c multi-tours** + **30 % Genesis v2 & Frontier**, format natif `<obs>`, `4,75 %` sans `<act>`), `val.jsonl` (`305` ex.).
- **Trainer** : `sft/train_genesis_v3_fast.py` en **`float16` Tensor Cores natifs** (`1 747 tok/s`, `593 sup_tok/s`, `lr=2.5e-5`, `bs=4×8`, `lora_r=16`, `max_seq_len=1536`).
- **Avancement à 16:15** : **`36,5 %`** (`step 65/178`, `loss=0.1121`, **ETA ~21 min**, fin estimée **~16:37**).
- **Actions à faire dès la fin (~16:37–16:40)** :
  1. Vérifier fin : `ssh -i <ssh-key> ubuntu@<ovh-vm-ip> "cat /content/runs/genesis_v3/lora/status.json; ls -lh /content/models/full_ministral_genesis_v3-Q4_K_M.gguf"`
  2. Rapatrier : `scp -i <ssh-key> ubuntu@<ovh-vm-ip>:/content/models/full_ministral_genesis_v3-Q4_K_M.gguf models/` (+ `/content/runs/genesis_v3/lora/genesis_v3_report.json`)
  3. **DÉTRUIRE LA VM OVH IMMÉDIATEMENT** : `sim\.venv\Scripts\python.exe colab/ovh_genesis_runner.py destroy` (vérifier 0 VM active !)
  4. **Benchmarker sur RTX 4070** : `sim\.venv\Scripts\python.exe -u sft/eval_dpo_v2_local.py --gguf models/full_ministral_genesis_v3-Q4_K_M.gguf --tag full_ministral_genesis_v3` (cible à battre : v1 `tasks 21/26`, `reflex 6/8`, `pro 3/5`, `diag 45/60`).

### État Clouds & Comptes
- **Colab Ultra (`google-colab-cli`)** : connecté, **`quota Colab`**, **`0.00/hr`**, `0` VM active (sniper `colab/sniper_colab_ultra.py` prêt pour `H100 > A100 > G4`).
- **OVH Quotas** : augmentés à **34 vCPU / 430 Go RAM** par région (débloque `l40s-180`, `a100-180`, `h100-380` dès retour en stock).
- **Vast.ai** : CLI installé (`<compte-cloud>`), solde `\$0.18`.
- **Modèles locaux préservés** : `models/full_ministral-Q4_K_M.gguf` (baseline v1 intacte `21/26`, `45/60`), `models/full_ministral_v2_dpo-Q4_K_M.gguf`, `models/full_ministral_genesis_sft_v1-Q4_K_M.gguf`.
