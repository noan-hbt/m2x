# Mémoire du projet M2X (index)

Une ligne par souvenir. Les fichiers sont dans ce dossier, versionnés avec le dépôt. Voir `../CLAUDE.md` pour les règles.

- [Plan M2X](m2x-plan.md) — décisions de l'utilisateur : architecture, données, professeurs, budget Colab, objectifs
- [Préférences utilisateur](user-preferences.md) — priorités (comportement/précision/latence), français, pas de règles codées en dur
- [Mémoire et handoff dans le dépôt](feedback-repo-memory.md) — HANDOFF.md + memory/ toujours à jour, dans le dépôt, nulle part ailleurs
- [Référence K2 / banc LLM](baseline-k2-bench.md) — résultats llm_bench et agent.js --brain k2 à battre
- [Environnements](environments.md) — PC Windows (RTX 4070 8 Go), Rust/maturin, machine vast.ai, ports à ne pas toucher
- [Simulateur assez bon](feedback-sim-good-enough.md) — ne plus peaufiner sim/banc miroir, avancer vers données et entraînement
- [Professeurs : identifiants et modèle](teacher-setup.md) — clés sur vast, gpt-6-luna sinon gpt-6.2-sol low ; l'utilisateur ne peut pas taper de commandes
- [Banc figé](bench-frozen.md) — banc M2X v0 : graines 900000-999999 et pseudos Lina/Tomy/Sam/Kev réservés, jamais dans les données
- [Calcul des nuits](compute-nights.md) — nuits simulées / gros lots : pod vast.ai ou notebook Colab (runtime CPU de préférence)
- [Priorité des données](data-focus.md) — autonomie/proactivité/tâches longues/multi-joueurs ; nuits secondaires ; Gemini = datagen, Claude = le reste
- [Calcul du SFT](sft-compute.md) — pilote QLoRA sur le PC, vrai essai vast.ai, Colab réservé chirurgie + SFT final
- [Décisions design v2](design-v2-decisions.md) — SFT test avant chirurgie, humeur = segment <mood>, A100 par défaut (2026-11-19)
- [Données v2 : refaire de zéro](data-v2-decision.md) — spec datagen/DATA_V2.md ; pertinent et varié, pas de données inutiles (2026-11-19)
- [SFT v2 sur Colab](sft-v2-colab.md) — données nettoyées (quality.py), texte général TxT360, notebook Colab avec reprise (2026-11-19)
- [Données v3 sans chop](data-v3-no-chop.md) — chop supprimé, bois plafonné à 5 %, get 352 recettes, tâches longues (2026-11-19 nuit)
- [Couverture complète avant SFT](full-coverage.md) — données qui couvrent TOUT (verbes, DSL, quoi utiliser), chiffres à l'appui ; agents Codex OK depuis 2026-11-20 midi (Luna high)
- [Matériel cible](deploy-targets.md) — Large sur 4070 8 Go, small/nano sur Iris Xe ; MoE doit tenir en VRAM (2026-11-20)
- [Méthodes d'adaptation](adaptation-methods.md) — plan VALIDÉ : tout tester en petit (LoRA delta depuis socle mini-SFT), A100 Colab + vast en parallèle ; quoi distiller dans les poids (2026-11-20)
- [RL pour le fun (vidéo)](rl-fun-video.md) — agent PPO sans LLM qui apprend Minecraft dans le sim, `rl/` ; CPU, pas Colab (2026-11-22)
- [Colab sans limite](colab-unlimited.md) — depuis 2026-12-15 : runs Colab sans redemander (mais 1 GPU à la fois), vast/API toujours sur accord
- [Colab = 1 GPU à la fois](colab-one-gpu.md) — une 2e session GPU tue la 1re ; paralléliser via OVH (200 € d essai) ; rapatrier les sync en boucle
