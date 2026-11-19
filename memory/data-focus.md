---
name: data-focus
description: Priorité des données M2X (autonomie, proactivité, tâches longues, multi-joueurs ; nuits secondaires) et répartition Gemini/Claude
metadata:
  type: project
---

Décision de l'utilisateur (2026-11-19) : les nuits autonomes sont un élément secondaire. Les données doivent surtout
apprendre à M2X à être **autonome, proactif, faire des tâches très longues et jouer avec les autres joueurs** ;
les nuits peuvent être généralisées (sessions jour + nuit, joueurs qui vont et viennent).

Répartition : **Gemini supervise le moteur de données** (`datagen/`, branche `gemini/datagen`, brief `GEMINI.md`,
journal `datagen/GEMINI_LOG.md`) ; **Claude avance sur le reste** (étiquettes de la tête de réveil, constructeur du
jeu SFT avec mélange, intuition), relit et fusionne, et tient `HANDOFF.md`.

**Mise à jour 2026-11-19 midi** : l'utilisateur a atteint sa limite Antigravity → **Claude reprend `datagen/`**
(corrections de l'audit dans `HANDOFF.md`, régénération, fusion) puis lance le SFT sur vast (location approuvée).

**Why:** un modèle entraîné surtout sur des nuits serait surentraîné sur ce mode et mauvais ailleurs ; le
parallélisme fait avancer plus vite.
**How to apply:** au mélange SFT, compter en tokens et plafonner les longs épisodes (~25-30 % du flux), garder
ordres courts, social, réflexes, connaissances et rejeu K2 ; ne pas modifier `datagen/` côté Claude sans
coordination (sauf relecture/fusion). Voir [[m2x-plan]], [[compute-nights]].
