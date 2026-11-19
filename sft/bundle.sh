#!/bin/bash
# CLEAN=data/clean_v3 sft/bundle.sh out/m2x_bundle_final.tgz   -> final mix
# Pack code (committed HEAD + uncommitted tracked changes) and the cleaned SFT sources for Colab
# (colab/sft_v2.ipynb): put the output in "Mon Drive/M2X/". Data stays out of git.
set -e
cd "$(dirname "$0")/.."
OUT=${1:-out/m2x_bundle_v2.tgz}
CLEAN=${CLEAN:-data/clean}          # CLEAN=data/clean_v3 for the final mix (sft/mix_final.json)
mkdir -p "$(dirname "$OUT")"
T=$(mktemp -d)
git ls-files -z | tar --null -T - -cf "$T/code.tar"           # working-tree versions of tracked files
tar -xf "$T/code.tar" -C "$T" && rm "$T/code.tar"
mkdir -p "$T/data/ext/odyssey"
cp -r "$CLEAN" data/wake data/know "$T/data/"
rm -f "$T"/data/know/mc_knowledge_v*.jsonl                       # already cleaned copies in data/clean
cp data/ext/odyssey/rules_keep.jsonl "$T/data/ext/odyssey/"
tar czf "$OUT" -C "$T" .
rm -rf "$T"
ls -la "$OUT"
