---
name: design-v2-decisions
description: Décisions du 2026-11-19 (design v2) — ordre SFT test→chirurgie, humeur en segment <mood>, A100 par défaut
metadata:
  type: project
---

Décisions validées par l'utilisateur le 2026-11-19 (écrites dans `M2X_DESIGN.md` v2) :
1. **Ordre des phases** : SFT de test sur K2 non modifié → banc → corriger les données → recommencer ; la chirurgie
   (vocabulaire, couches, fenêtres, cicatrisation) seulement quand un SFT de test bat K2 au banc ; puis SFT complet.
2. **Humeur** : segment `<mood E I>` écrit dans le flux (déjà dans les données), pas de tête séparée pour l'instant.
3. **Calcul** : pas de H100 sur Colab (A100 seulement). A100 par défaut (vast.ai ~0,47 $/h ou Colab), H100 vast
   seulement si le RL devient trop long. Reprise depuis sauvegarde obligatoire pour les runs longs.

**Why:** les SFT de test coûtent peu (~0,75 $) et détectent les problèmes de données avant la cicatrisation, chère ;
le segment `<mood>` marche déjà et coûte quelques tokens ; l'A100 a le meilleur rapport vitesse/prix mesuré.
**How to apply:** ne pas proposer la chirurgie avant un SFT de test qui bat K2 ; chiffrer les runs en heures d'A100.
Voir [[data-focus]], [[sft-compute]].
