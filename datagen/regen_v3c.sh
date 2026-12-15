#!/bin/bash
# Data v3c (2026-12-15): `life` (v3b) + the six themed life modules written by Codex agents (datagen/life_*.py:
# farm, animals, village, stations, tools, social). Fixed seeds, all < 900000 (bench range). Run after regen_v3.sh.
#   JOBS=24 bash datagen/regen_v3c.sh      (SCALE=0.05 for a smoke run)
set -eo pipefail
cd "$(dirname "$0")/.."
PY=sim/.venv/bin/python; [ -x "$PY" ] || PY=sim/.venv/Scripts/python
J=${JOBS:-4}
S=${SCALE:-1}
N=${N_EACH:-8000}
G=data/gen
n() { python3 -c "print(max(1, int($1 * $S)))"; }
mkdir -p $G data/clean_v3
gen() {  # family seed_start n out
  rm -f $G/$4.jsonl
  echo "== $1 $(date +%T)"
  $PY datagen/gen.py --family $1 --n $(n $3) --start $2 --jobs $J --out $G/$4.jsonl | tail -2
  $PY datagen/vary_lang.py --offline --in $G/$4.jsonl | tail -1
}
gen life 820000 20000 fam_life_v1
start=840000
for m in farm animals village stations tools social; do
  gen life_$m $start $N fam_life_${m}_v1
  start=$((start + 8000))
done
rm -rf data/clean_life
$PY datagen/quality.py $G/fam_life_v1.jsonl $G/fam_life_*_v1.jsonl --out data/clean_life | tail -8
cp data/clean_life/fam_life*_v1.jsonl data/clean_v3/
echo REGEN_V3C_DONE $(date +%T)
