#!/bin/bash
# Data v3b (2026-11-20): adds the `life` family (datagen/life.py: farming, animals, villagers, stations, bow, bucket,
# follow -- the verbs no generator emitted) on top of data v3. Run after datagen/regen_v3.sh. Fixed seeds.
#   JOBS=24 datagen/regen_v3b.sh
set -e
cd "$(dirname "$0")/.."
PY=sim/.venv/bin/python; [ -x "$PY" ] || PY=sim/.venv/Scripts/python
J=${JOBS:-4}
S=${SCALE:-1}
G=data/gen
n() { python3 -c "print(max(1, int($1 * $S)))"; }
rm -f $G/fam_life_v1.jsonl
echo "== life $(date +%T)"
$PY datagen/gen.py --family life --n $(n 20000) --start 820000 --jobs $J --out $G/fam_life_v1.jsonl | tail -3
$PY datagen/vary_lang.py --offline --in $G/fam_life_v1.jsonl | tail -2
rm -rf data/clean_life
$PY datagen/quality.py $G/fam_life_v1.jsonl --out data/clean_life | tail -3
cp data/clean_life/fam_life_v1.jsonl data/clean_v3/
echo REGEN_V3B_DONE $(date +%T)
