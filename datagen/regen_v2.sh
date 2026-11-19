#!/bin/bash
# Regenerate every simulator-verified batch kept by DATA_V2 (sessions/nights v1 are dropped), then the offline
# language pass. Seeds are fixed: same command = same data. Outputs are appended, so stale files are removed first.
set -e
cd "$(dirname "$0")/.."
PY=sim/.venv/bin/python; [ -x "$PY" ] || PY=sim/.venv/Scripts/python
J=${JOBS:-4}
G=data/gen
BASE=survival,get_danger,utility,meta_q,social,storage,combat,multi,build,tactics
run() { out=$1; shift; rm -f "$out"; echo "== $out"; $PY datagen/"$@" --jobs $J --out "$out" | tail -2; }
run $G/fam_v4.jsonl        gen.py --family $BASE --n 30000 --start 200000
run $G/fam_p1_v2.jsonl     gen.py --family refs,reflex_fast,traps --n 8000 --start 420000
run $G/fam_p2_v2.jsonl     gen.py --family memory,surprise_adapt,build --n 4000 --start 440000
run $G/fam_p3_v2.jsonl     gen.py --family fail_fix,danger_seen,hunger_solo,chat_mid --n 10000 --start 700000
run $G/fam_reactive_v2.jsonl gen.py --family reactive --n 3000 --start 400000
run $G/expert_v2.jsonl     gen.py --family get --n 10000 --start 300000
run $G/her_v3.jsonl        her.py --n 20000 --start 310000
rm -f data/wake/wake_v1.jsonl
$PY heads/wake/label.py --n 8000 --start 60000 --jobs $J --out data/wake/wake_v1.jsonl | tail -2
$PY datagen/vary_lang.py --offline --in $G/fam_v4.jsonl $G/fam_p1_v2.jsonl $G/fam_p2_v2.jsonl $G/fam_p3_v2.jsonl \
    $G/fam_reactive_v2.jsonl $G/expert_v2.jsonl $G/her_v3.jsonl | tail -3
echo REGEN_DONE
