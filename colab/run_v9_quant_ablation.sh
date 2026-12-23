#!/usr/bin/env bash
# M2X OMEGA v9 — Pillar 9 Controlled Quantization & IMatrix Ablation Runner
#
# Fixes v8.1 bug: `colab/run_ovh_omega_v81.sh:407` ran `llama-imatrix --chunks 64 || true`
# (only 1/16 of the calibration file, default -c 512, silent fallback on error).
#
# Usage (DEFAULT IS --dry-run to prevent accidental cloud GPU spend!):
#   bash colab/run_v9_quant_ablation.sh --dry-run
#   bash colab/run_v9_quant_ablation.sh --run \
#       --hf-dir /tmp/m2x_ws/runs/omega_v81/dpo_v81_merged \
#       --out-dir /tmp/m2x_ws/models/v9_quant_ablation \
#       --llama-cpp /tmp/m2x_ws/llama.cpp \
#       --reps 3 --port 8095
#
# Requires LF line endings. Does NOT edit train_omega_v7.py or touch frozen bench/.
set -euo pipefail

MODE="dry-run"
HF_DIR=""
OUT_DIR="/tmp/m2x_ws/models/v9_quant_ablation"
LLAMA_CPP="/tmp/m2x_ws/llama.cpp"
V7_CALIB="data/omega_v7/serialized/imatrix_calibration_512.txt"
V9_CALIB="data/omega_v9/imatrix_calibration_v9_1024.txt"
BENCH_REPS=3
PORT=8095
WORKERS=8
INCLUDE_K64_BUG=0
SKIP_BENCH=0
PY="${PYTHON:-python3}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) MODE="dry-run"; shift ;;
    --run) MODE="run"; shift ;;
    --hf-dir) HF_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --llama-cpp) LLAMA_CPP="$2"; shift 2 ;;
    --v7-calib) V7_CALIB="$2"; shift 2 ;;
    --v9-calib) V9_CALIB="$2"; shift 2 ;;
    --reps) BENCH_REPS="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --include-k64-bug) INCLUDE_K64_BUG=1; shift ;;
    --skip-bench) SKIP_BENCH=1; shift ;;
    -h|--help)
      grep '^#' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

log() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*"; }

run_or_echo() {
  if [[ "${MODE}" == "dry-run" ]]; then
    echo "[DRY-RUN] $*"
  else
    log "[EXEC] $*"
    "$@"
  fi
}

if [[ "${MODE}" == "dry-run" ]]; then
  log "=== DRY-RUN MODE (no GPU spend, no files written) ==="
  "${PY}" "${ROOT}/omega_v7/v9_quant_matrix_spec.py" --print-matrix
  echo "--- Planned commands ---"
fi

if [[ "${MODE}" == "run" ]]; then
  if [[ -z "${HF_DIR}" || ! -f "${HF_DIR}/config.json" ]]; then
    echo "ERROR: --hf-dir must point to a valid merged HF checkpoint (missing config.json)" >&2
    exit 1
  fi
  if [[ ! -x "${LLAMA_CPP}/build/bin/llama-imatrix" || ! -x "${LLAMA_CPP}/build/bin/llama-quantize" ]]; then
    echo "ERROR: missing llama-imatrix / llama-quantize in ${LLAMA_CPP}/build/bin" >&2
    exit 1
  fi
  if [[ ! -f "${V9_CALIB}" ]]; then
    echo "ERROR: missing v9 calibration file ${V9_CALIB}" >&2
    exit 1
  fi
  if [[ ! -f "${V7_CALIB}" ]]; then
    echo "ERROR: missing v7 control calibration file ${V7_CALIB}" >&2
    exit 1
  fi
  mkdir -p "${OUT_DIR}/ggufs" "${OUT_DIR}/bench_v3"
fi

F16="${OUT_DIR}/model-F16.tmp.gguf"
IM_V7="${OUT_DIR}/v7_512_c1024.imatrix.gguf"
IM_K64="${OUT_DIR}/v7_512_c512_k64_bug.imatrix.gguf"
IM_V9="${OUT_DIR}/v9_1024_c2048.imatrix.gguf"

# 1. Convert merged HF checkpoint -> F16 (kept only during quantization loop)
run_or_echo "${PY}" -u "${LLAMA_CPP}/convert_hf_to_gguf.py" \
  "${HF_DIR:-/path/to/merged_hf}" --outfile "${F16}" --outtype f16

# 2. Compute imatrices STRICTLY (NO `|| true` silent fallback!)
run_or_echo "${LLAMA_CPP}/build/bin/llama-imatrix" \
  -m "${F16}" -f "${V7_CALIB}" -o "${IM_V7}" \
  -ngl 99 -c 1024 --chunks 512 -b 512

if [[ "${INCLUDE_K64_BUG}" == "1" ]]; then
  run_or_echo "${LLAMA_CPP}/build/bin/llama-imatrix" \
    -m "${F16}" -f "${V7_CALIB}" -o "${IM_K64}" \
    -ngl 99 -c 512 --chunks 64 -b 512
fi

run_or_echo "${LLAMA_CPP}/build/bin/llama-imatrix" \
  -m "${F16}" -f "${V9_CALIB}" -o "${IM_V9}" \
  -ngl 99 -c 2048 --chunks 1024 -b 512

# 3. Quantize full A/B matrix (drops no-op Q5_K_M_io6!)
QBIN="${LLAMA_CPP}/build/bin/llama-quantize"
GDIR="${OUT_DIR}/ggufs"

run_or_echo "${QBIN}" "${F16}" "${GDIR}/m-Q8_0.gguf" Q8_0

for q in Q6_K Q5_K_M Q4_K_M IQ4_XS; do
  run_or_echo "${QBIN}" --imatrix "${IM_V7}" "${F16}" "${GDIR}/m-${q}_v7im.gguf" "${q}"
  if [[ "${INCLUDE_K64_BUG}" == "1" ]]; then
    run_or_echo "${QBIN}" --imatrix "${IM_K64}" "${F16}" "${GDIR}/m-${q}_k64bug.gguf" "${q}"
  fi
  run_or_echo "${QBIN}" --imatrix "${IM_V9}" "${F16}" "${GDIR}/m-${q}_v9im.gguf" "${q}"
done

# Test Q8_0 I/O tensors on Q4_K_M (verified distinct dtype signature from plain Q4_K_M)
run_or_echo "${QBIN}" --imatrix "${IM_V9}" \
  --token-embedding-type Q8_0 --output-tensor-type Q8_0 \
  "${F16}" "${GDIR}/m-Q4_K_M_io8_v9im.gguf" Q4_K_M

# Clean up large temp F16 after quantization
if [[ "${MODE}" == "run" ]]; then
  rm -f "${F16}"
fi

# 4. Audit real GGUF tensor dtypes & fail loudly on duplicate SHA256 / dtype signatures
run_or_echo "${PY}" "${ROOT}/omega_v7/v9_quant_matrix_spec.py" \
  --check-dir "${GDIR}" --out "${OUT_DIR}/tensor_audit.json"

# 5. Evaluate every quant on frozen OMEGA BENCH v3 (paired against Q8_0)
if [[ "${SKIP_BENCH}" != "1" ]]; then
  BDIR="${OUT_DIR}/bench_v3"
  BASE_JSON="${BDIR}/Q8_0_v3.json"
  run_or_echo "${PY}" -u "${ROOT}/bench_omega_v3/run_omega_v3_sim.py" \
    --gguf "Q8_0=${GDIR}/m-Q8_0.gguf" --model-name "Q8_0" \
    --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
    --pilot omega --families all --workers "${WORKERS}" \
    --reps "${BENCH_REPS}" --temp 0.0 --port "${PORT}" \
    --out-json "${BASE_JSON}" --out-md "${BDIR}/Q8_0_v3.md"

  for gg in "${GDIR}"/m-*.gguf; do
    base="$(basename "${gg}" .gguf)"
    lbl="${base#m-}"
    if [[ "${lbl}" == "Q8_0" ]]; then
      continue
    fi
    run_or_echo "${PY}" -u "${ROOT}/bench_omega_v3/run_omega_v3_sim.py" \
      --gguf "${lbl}=${gg}" --model-name "${lbl}" \
      --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
      --pilot omega --families all --workers "${WORKERS}" \
      --reps "${BENCH_REPS}" --temp 0.0 --port "${PORT}" \
      --compare-json "${BASE_JSON}" \
      --out-json "${BDIR}/${lbl}_v3.json" --out-md "${BDIR}/${lbl}_v3.md"

    run_or_echo "${PY}" "${ROOT}/omega_v7/v9_quant_matrix_spec.py" \
      --check-gate --baseline-json "${BASE_JSON}" --candidate-json "${BDIR}/${lbl}_v3.json"
  done
fi

log "=== v9 quant ablation ${MODE} finished ==="
