#!/bin/bash
# Long episodes for the v2 test mix: multi-player sessions and autonomous nights, later gated window by window by
# datagen/quality.py (DATA_V2 drops the v1 batches as they were; these are regenerated with the fixed generators).
set -e
cd "$(dirname "$0")/.."
PY=sim/.venv/bin/python; [ -x "$PY" ] || PY=sim/.venv/Scripts/python
J=${JOBS:-4}
rm -f data/gen/sessions_v3.jsonl data/gen/nights_v3.jsonl
$PY datagen/sessions.py --n ${NS:-400} --start 100000 --jobs $J --out data/gen/sessions_v3.jsonl | tail -4
$PY datagen/director.py --n ${NN:-80} --start 40000 --hours 8 --jobs $J --out data/gen/nights_v3.jsonl | tail -4
$PY datagen/vary_lang.py --style-only --in data/gen/sessions_v3.jsonl data/gen/nights_v3.jsonl | tail -2
echo LONG_DONE
