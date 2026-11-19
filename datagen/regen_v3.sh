#!/bin/bash
# Data v3 (2026-11-19 night): every simulator batch regenerated without `chop` (logs are mined like any block),
# `get` on every plannable recipe (datagen/goals.py), long tasks / autonomy / self-questioning (datagen/longtask.py),
# then the quality gates (datagen/quality.py, wood caps) into data/clean_v3/. Seeds are fixed: same command = same
# data. ~1 h on 4 cores, ~10 min with JOBS=24.
#   JOBS=24 datagen/regen_v3.sh            # everything
#   SCALE=0.1 datagen/regen_v3.sh          # quick smoke run (10 % of every batch)
set -e
cd "$(dirname "$0")/.."
PY=sim/.venv/bin/python; [ -x "$PY" ] || PY=sim/.venv/Scripts/python
J=${JOBS:-4}
S=${SCALE:-1}
G=data/gen
n() { python3 -c "print(max(1, int($1 * $S)))"; }
BASE=survival,get_danger,utility,meta_q,social,storage,combat,multi,build,tactics
run() { out=$1; shift; rm -f "$out"; echo "== $out $(date +%T)"; $PY datagen/"$@" --jobs $J --out "$out" | tail -3; }
run $G/long_v1.jsonl         longtask.py --n $(n 40000) --start 600000
run $G/expert_v3.jsonl       gen.py --family get --catalog v2 --n $(n 20000) --start 300000
run $G/fam_v5.jsonl          gen.py --family $BASE --n $(n 30000) --start 200000
run $G/fam_p1_v3.jsonl       gen.py --family refs,reflex_fast,traps --n $(n 8000) --start 420000
run $G/fam_p2_v3.jsonl       gen.py --family memory,surprise_adapt,build --n $(n 4000) --start 440000
run $G/fam_p3_v3.jsonl       gen.py --family fail_fix,danger_seen,hunger_solo,chat_mid --n $(n 10000) --start 700000
run $G/fam_reactive_v3.jsonl gen.py --family reactive --n $(n 3000) --start 400000
run $G/her_v4.jsonl          her.py --n $(n 20000) --start 320000
rm -f $G/sessions_v4.jsonl $G/nights_v4.jsonl
echo "== sessions / nights $(date +%T)"
$PY datagen/sessions.py --n $(n 400) --start 100000 --jobs $J --out $G/sessions_v4.jsonl | tail -2
$PY datagen/director.py --n $(n 80) --start 40000 --hours 8 --jobs $J --out $G/nights_v4.jsonl | tail -2
mkdir -p data/wake
rm -f data/wake/wake_v2.jsonl
echo "== wake $(date +%T)"
$PY heads/wake/label.py --n $(n 8000) --start 60000 --jobs $J --out data/wake/wake_v2.jsonl | tail -2
$PY datagen/vary_lang.py --offline --in $G/fam_v5.jsonl $G/fam_p1_v3.jsonl $G/fam_p2_v3.jsonl $G/fam_p3_v3.jsonl \
    $G/fam_reactive_v3.jsonl $G/expert_v3.jsonl $G/her_v4.jsonl | tail -2
$PY datagen/vary_lang.py --style-only --in $G/sessions_v4.jsonl $G/nights_v4.jsonl | tail -2
echo "== quality $(date +%T)"
rm -rf data/clean_v3
$PY datagen/quality.py $G/long_v1.jsonl $G/expert_v3.jsonl $G/fam_v5.jsonl $G/fam_p1_v3.jsonl $G/fam_p2_v3.jsonl \
    $G/fam_p3_v3.jsonl $G/fam_reactive_v3.jsonl $G/her_v4.jsonl $G/sessions_v4.jsonl $G/nights_v4.jsonl \
    data/know/mc_knowledge_v1.jsonl data/know/mc_knowledge_v2.jsonl data/general/txt360_v1.jsonl --out data/clean_v3 | tail -3
echo REGEN_V3_DONE $(date +%T)
