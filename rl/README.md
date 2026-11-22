# `rl/` — apprendre Minecraft sans LLM (projet « pour le fun », vidéo YouTube)

Agent PPO qui apprend à jouer depuis zéro dans le simulateur M2X (`sim/`), sans aucun LLM ni donnée humaine.

- **Actions** : menu fixe de ~64 macro-actions du DSL (`rl/env.py`, `ACTIONS`) : miner (bûches, pierre, minerais),
  explorer, descendre (escalier ou puits risqué), branch/strip mining, crafter (outils bois → diamant, armures,
  four, torches, lit…), poser table/four/lit, cuire, manger, dormir, combattre/fuir, chasser, attendre.
  L'agent ne connaît pas les recettes : une action impossible échoue (`failed`) et coûte un peu.
- **Obs** (171 valeurs) : inventaire (log), blocs vus dans la fiche (présence + distance), mobs proches, PV/faim/
  heure/nuit/profondeur/lumière/armure, statut et action précédents.
- **Récompense** : succès débloqués une seule fois par épisode, plus gros en montant l'arbre technologique
  (bûche 1 … pioche en fer 8, diamant 15, pioche en diamant 20, armure diamant complète 40) ; mort −10 (fin d'épisode).
- **Épisode** : 300 actions ou 3 jours de jeu. Graines à partir de 10 000 000 (loin du banc figé 900000-999999).

## Commandes
```
sft/.venv/Scripts/python rl/ppo.py --tag run1 --envs 128 --rollout 64 --steps 2e7     # ~3 000 pas/s sur le PC
sft/.venv/Scripts/python rl/ppo.py --tag run1 --resume ...                             # reprise
sft/.venv/Scripts/python rl/ppo.py ... --envs 256 --workers 16 --minibatch 4096         # 16 processus (rl/vec.py)
sft/.venv/Scripts/python rl/dash.py                                                   # tableau de bord http://127.0.0.1:8790
```
Utilise le venv `sft/.venv` (torch) et charge `m2x_sim` depuis `sim/.venv` (même Python 3.13).
Sorties `rl/runs/<tag>/` (non versionné) : `log.jsonl` (par mise à jour : retour moyen, taux de mort, taux de chaque
succès, actions favorites), `ckpt.pt` + `ckpt_<N>M.pt` (étapes, pour montrer la progression), `episodes.jsonl`
(meilleurs épisodes + échantillon : graine + historique action/résultat → rejouables pour la vidéo).

Vitesse : 1 processus ~1 000-3 000 pas/s ; 16 processus (`--workers 16`) ~1 500-3 600 pas/s une fois que l'agent
joue bien : le goulot devient le sim lui-même (`explore` ~90 ms, `mine` lointain jusqu'à 200 ms ; 32 threads pleins).
Pour aller nettement plus vite : plus de cœurs (vast.ai CPU 64-128 cœurs, payant). Colab CPU (2-8 cœurs) : inutile.

Tableau de bord (`rl/dash.py` + `rl/dash.html`, lecture seule) : tuiles (pas, vitesse, retour, morts, diamant,
meilleur), courbes de l'arbre technologique / retour / morts, barres de tous les succès et des actions favorites,
meilleur épisode action par action. Rafraîchi toutes les 5 s.
