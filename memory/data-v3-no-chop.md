---
name: data-v3-no-chop
description: Données v3 (2026-11-19 nuit) — `chop` supprimé (bûches minées comme tout bloc), bois plafonné, get sur toutes les recettes, tâches longues autonomes
metadata:
  type: project
---

Décisions de l'utilisateur (2026-11-19 nuit) : « éviter absolument » le M2X qui coupe du bois en boucle (SFT v1/v2 :
12 % des actions et 19 % des premières actions = récolte de bois) ; **`chop` n'a pas lieu d'être** puisque `mine`
sait miner n'importe quel bloc ; ajouter tâches longues, autonomie, questionnement ; élargir `get` ; préparer le
training complet.

Fait : `chop` marqué `deprecated` dans `dsl/catalog.json` (toujours lu par le parseur pour le banc figé et l'ancien
historique, **absent de la grammaire GBNF** du modèle) ; tous les générateurs écrivent `mine <espèce>_log n=K` ou
`mine tag:logs n=K` avec K = les bûches nécessaires (`expert.wood_act`) ; `quality.py` rejette tout `chop`, le bois
récolté quand il en a déjà assez (`wood_rich`) et plafonne à 5 % les épisodes qui commencent par du bois
(`wood_first`) ; `sft/audit_mix.py` mesure la part du bois d'un jeu construit. `get` : 352 cibles
(`datagen/goals.py`, noms FR officiels `sim/data/fr_names.json`), kits par stade de progression. Tâches longues :
`datagen/longtask.py`. Simulateur : planches d'essences mélangées acceptées pour les objets neutres (coffre…).

**Why:** le modèle imite les distributions : 19 % d'épisodes qui démarrent par du bois = réflexe « je coupe du bois ».
**How to apply:** ne jamais réintroduire `chop` dans un générateur ; tout lot passe par `quality.py` (plafonds bois)
puis `sft/audit_mix.py` (cible : bois ≤ 5 % des premières actions). Voir [[data-v2-decision]], [[sft-v2-colab]].
