---
name: environments
description: Machines et outils du projet M2X (PC Windows, machine vast.ai), pièges connus
metadata:
  type: reference
---

PC de l'utilisateur (Windows 11) : RTX 4070 Laptop 8 Go, i9-13900HX, 16 Go RAM, Python 3.13, uv.
- Rust : rustup stable MSVC (cargo 1.100) dans `~/.cargo/bin`, **pas dans le PATH de l'outil Bash** → `export PATH="$HOME/.cargo/bin:$PATH"`.
- `sim/.venv` (maturin) : `.venv/Scripts/maturin develop --release`.
- Java 21 = runtime du launcher Microsoft Store (`%LOCALAPPDATA%\Packages\Microsoft.4297127D64EC6_8wekyb3d8bbwe\LocalCache\Local\runtime\java-runtime-delta\...`), Java 8 système trop vieux.
- llama-server.exe et GGUF (K2-Horizon-4B-Q4_K_M dans `models/compare/`) empruntés à `C:\Users\noanh\Desktop\Dev\localai` ; ports 25600/25700 = instances MineSim de localai, ne pas toucher.
- Pré-M2X archivé dans `C:\Users\noanh\Desktop\archive_preM2X\` : `minecraft/` (Kev, bot.js, anciens résultats, ancien handoff complet) et `realtimeai_desktop/` (ancien projet de pilotage du PC à la voix avec Kev, hors M2X).
- Dépôt cloné dans `Desktop/realtimeai/m2x/` (dossier renommé depuis `minecraft/` le 2026-11-18).
- Serveur Minecraft de test : lancé depuis `<dépôt>/server/` (hors git) ; l'arrêter (taper `stop` dans sa console) avant de renommer/déplacer le dossier.

Machine louée vast.ai (Linux + GPU, à partir de 2026-11-18) : installer avec `setup_vast.sh` ; tout lancer dans tmux ; ne pas y mettre de clés personnelles ; se déconnecter de Claude en partant ; facturée à l'heure même à l'arrêt du travail. Le simulateur est limité par le CPU → beaucoup de cœurs utiles.

Voir [[m2x-plan]].
