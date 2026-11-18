---
name: feedback-repo-memory
description: HANDOFF.md et memory/ doivent être à jour et dans le dépôt GitHub, nulle part ailleurs
metadata:
  type: feedback
---

La mémoire (`memory/`) et le handoff (`HANDOFF.md`) doivent impérativement être à jour **et dans le dépôt**, pas dans le dossier de mémoire local de Claude ni ailleurs.

**Why:** l'utilisateur change de machine (PC Windows → vast.ai) et pilote à distance ; seul le dépôt suit.
**How to apply:** écrire tout nouveau souvenir dans `memory/` + une ligne dans `memory/MEMORY.md` ; mettre à jour `HANDOFF.md` à chaque étape terminée ; committer et pousser ces changements avec le travail. Ne rien laisser d'important dans `~/.claude*/projects/*/memory/`. Voir [[user-preferences]].
