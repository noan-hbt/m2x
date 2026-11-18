---
name: teacher-setup
description: Professeurs — identifiants sur la machine vast, modèle gpt-6-luna à évaluer sinon gpt-6.2-sol effort low ; l'utilisateur ne peut pas taper de commandes
metadata:
  type: project
---

Décision de l'utilisateur (2026-11-18) : les identifiants des professeurs vont **sur la machine vast** (jeton ChatGPT
via `codex login --device-auth` → `~/.codex/auth.json` ; clé OpenRouter éventuelle dans `~/.m2x_secrets`, chmod 600,
hors dépôt). Professeur principal : **`gpt-6-luna`** s'il suffit pour nos tâches, sinon **`gpt-6.2-sol` effort `low`**
(slugs Codex vérifiés le 2026-11-18 ; Luna commence à l'effort `high`, pas d'Ultra).

L'utilisateur pilote en remote control et **ne peut pas exécuter de commandes** (`! cmd` impossible) : c'est Claude
qui lance `codex login --device-auth` (en arrière-plan) et lui donne le lien + code (expire en 15 min, ne relancer que
quand il est disponible).

**Why:** pas d'accès terminal côté utilisateur ; quota de l'abonnement plutôt que dépense API.

Résultat du banc (2026-11-18, `results/teacher_eval_v1.jsonl`) : Luna suffit pour le langage (style, persona),
pas tout à fait pour le jugement (6/8 contre 8/8) → `TEACHERS` = langage `gpt-6-luna` high, jugement `gpt-6.2-sol` low.
Connexion ChatGPT faite le 18/11 (abonnement Plus, quota hebdo déjà à 77 % ce soir-là).

**How to apply:** client `teacher/client.py` provider `chatgpt` par défaut ; évaluer Luna vs Sol low sur nos tâches
(répliques Maax, consignes, jugement) avant de lancer des lots. Voir [[m2x-plan]], [[environments]].
