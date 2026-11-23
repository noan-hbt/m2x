# Données d'entraînement v3 (sources, compressées)

`clean_v3/` contient les lots filtrés (`data/clean_v3` en clair, 172 Mo) compressés en gzip (31 Mo).

Restaurer et reconstruire le jeu SFT final :

    datapack/unpack.sh
    sim/.venv/bin/python sft/build.py build --config sft/mix_final.json --out data/sft/final --tokens 60e6
    python3 sft/audit_mix.py data/sft/final/train.jsonl --out results/mix_final.md

Le jeu construit (`data/sft/final`, 168 Mo) n'est pas versionné : il se reconstruit en quelques secondes.
Pour régénérer les sources depuis le simulateur : `JOBS=… datagen/regen_v3.sh` (graines fixes).
