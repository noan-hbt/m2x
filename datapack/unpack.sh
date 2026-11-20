#!/bin/bash
# Décompresse datapack/clean_v3/*.gz dans data/clean_v3/ (ignoré par git). Usage : datapack/unpack.sh
set -e
cd "$(dirname "$0")/.."
mkdir -p data/clean_v3
for f in datapack/clean_v3/*.gz; do
  gunzip -c "$f" > "data/clean_v3/$(basename "$f" .gz)"
done
(cd datapack/clean_v3 && sha256sum -c --quiet SHA256SUMS) && echo "clean_v3 unpacked, checksums OK"
