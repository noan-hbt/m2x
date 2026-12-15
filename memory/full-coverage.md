---
name: full-coverage
description: Avant tout SFT, les données doivent couvrir tout ce que le modèle doit savoir faire, en volume et bien fait (2026-11-20)
metadata:
  type: feedback
---

L'utilisateur (2026-11-20) : avant de lancer l'entraînement, valider que les données incluent **tout ce qu'il faut et
pas juste quelques exemples** — le modèle doit savoir tout faire (jouer à Minecraft, parler le DSL correctement,
savoir quoi utiliser…) et le faire bien. Il préfère « tout faire » plutôt que des tests, mais a accepté de garder le
SFT de test v3 si la chirurgie avance en parallèle. Agents Codex autorisés depuis le 2026-11-20 midi (gpt-6-luna high, 6 en parallèle pour `life_*`) ; petits sous-agents Claude OK pour
chercher/explorer.

**Why:** un SFT sur des données à trous apprend des trous (ex. 20 verbes jamais émis avant la famille `life`).
**How to apply:** avant chaque paquet SFT, audit chiffré par verbe/segment/recette sur les données nettoyées
(`datagen/audit_coverage.py` + comptage des verbes du catalogue) ; combler les trous dans les générateurs ; montrer
les chiffres à l'utilisateur. Voir [[data-v3-no-chop]], [[data-v2-decision]], [[m2x-plan]].
