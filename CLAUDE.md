# M2X — consignes pour Claude

1. **Au début de chaque session** : lire `HANDOFF.md` en entier, puis `memory/MEMORY.md` et les souvenirs utiles de `memory/`.
2. **La mémoire du projet vit dans `memory/` (dans ce dépôt), pas ailleurs.** Tout nouveau souvenir (décision de
   l'utilisateur, préférence, leçon, référence) va dans un fichier `memory/<nom>.md` (même format : frontmatter
   `name`/`description`/`metadata.type`, puis le fait ; `**Why:**`/`**How to apply:**` pour feedback/project) avec une
   ligne dans `memory/MEMORY.md`. Ne pas utiliser le dossier de mémoire automatique de Claude (`~/.claude*/projects/...`).
3. **`HANDOFF.md` est mis à jour à chaque étape terminée** (état, commandes, résultats, prochaine étape), puis
   commit + push avec le travail. Il doit toujours permettre de reprendre depuis une machine vierge.
4. Langue : français pour les échanges et les docs ; code et messages de commit en anglais.
5. Secrets (clés OpenAI/OpenRouter, jetons) : variables d'environnement uniquement, jamais dans le dépôt.
6. Machine louée (vast.ai) : installation avec `setup_vast.sh` ; longs calculs dans `tmux`.
