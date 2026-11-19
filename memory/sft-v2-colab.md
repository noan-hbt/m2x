---
name: sft-v2-colab
description: SFT v2 (test) lancé sur Colab A100 avec données nettoyées (datagen/quality.py) ; tri strict, doublons retirés (2026-11-19)
metadata:
  type: project
---

Demande de l'utilisateur (2026-11-19 soir) : « enlever les doublons, ajouter toutes les connaissances nécessaires,
faire le tri, puis lancer sur Colab ». Fait dans une session cloud (4 cœurs) : lots régénérés avec graines fixes
(`datagen/regen_v2.sh`, `regen_long_v2.sh`), barrières + dédoublonnage `datagen/quality.py` → `data/clean/`,
texte général `datagen/general.py` (TxT360-3efforts, données SFT de K2), juge Odyssey GPU (`ext_filter.py judge-hf`,
dans le notebook), reprise de l'entraîneur (`--resume`), notebook `colab/sft_v2.ipynb`, paquet `sft/bundle.sh`.

**Why:** les données v1 apprenaient des boucles et des gabarits ; ce SFT reste un **SFT de test** (règle
[[design-v2-decisions]] : pas de chirurgie avant qu'un SFT de test batte K2 au banc). La piste A (tâches longues,
45 % visés dans `datagen/DATA_V2.md`) n'existe pas encore.
**How to apply:** tout nouveau lot passe par `quality.py` avant `sft/build.py --config sft/mix_v2.json` ;
les runs Colab sauvegardent sur Drive et se relancent avec `--resume`. Voir [[data-v2-decision]], [[sft-compute]].
