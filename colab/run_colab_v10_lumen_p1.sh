#!/usr/bin/env bash
# ==============================================================================
# M2X OMEGA v10 DiamondBench v1 + M2X-LUMEN Phase 1 TTC Ablation (Colab GPU)
# ==============================================================================
# Part 1: Evaluate 4 OMEGA v10 (rlA_r2) GGUF quants on DiamondBench v1 (120x1, no GBNF)
# Part 2: Run M2X-LUMEN Phase 1 ablation (Bo1 vs DynamicGBNF vs DreamBo4 vs LUMEN)
#         on omega_v10_rlA_r2-Q8_0 via lumen/eval_lumen_ablation.py
# Zero AWS/OVH credentials ever placed on Colab (single-object presigned URLs only).
# ==============================================================================
set -euo pipefail

ROOT="${M2X_ROOT:-/content/m2x}"
WORK_DIR="${WORK_DIR:-/content/runs/v10_lumen_p1}"
MANIFEST="${MANIFEST:-${WORK_DIR}/v10_lumen_p1_manifest.json}"
LLAMA_CPP="${LLAMA_CPP:-/content/llama.cpp}"
REPS="${REPS:-1}"
TEMP="${TEMP:-0.0}"
PORT="${PORT:-8097}"
NG_LAYERS="${NG_LAYERS:-99}"
CTX_PER_SLOT="${CTX_PER_SLOT:-6144}"
LOG_FILE="${WORK_DIR}/pipeline_v10_lumen_p1.log"
MODELS_TMP="${WORK_DIR}/tmp_models"

mkdir -p "${WORK_DIR}/reports" "${MODELS_TMP}"

export HOME="${HOME:-/root}"
export CARGO_HOME="${CARGO_HOME:-/content/.cargo}"
export RUSTUP_HOME="${RUSTUP_HOME:-/content/.rustup}"
export PATH="${CARGO_HOME}/bin:/usr/local/cuda/bin:${PATH}"
export LD_LIBRARY_PATH="${LLAMA_CPP}/build/bin:${LD_LIBRARY_PATH:-}"
export PYTHONIOENCODING="utf-8"
export PYTHONUNBUFFERED="1"

log() {
  local ts
  ts="$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  printf '[%s] %s\n' "${ts}" "$*" | tee -a "${LOG_FILE}"
}

json_field() {
  python3 -c 'import json,sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
cur = d
for part in sys.argv[2:]:
    cur = cur[int(part)] if isinstance(cur, list) else cur.get(part, "")
print("" if cur is None else cur)' "$@"
}

put_file() {
  local src="$1" url="$2" label="$3"
  if [ -n "${url}" ] && [ -s "${src}" ]; then
    curl -fsS --retry 3 --retry-delay 3 -T "${src}" "${url}" \
      && log "  [S3-PUT] OK: ${label}" \
      || log "  [S3-WARN] PUT failed: ${label}"
  fi
}

ACTIVE_LLAMA_PID=""
cleanup() {
  if [ -n "${ACTIVE_LLAMA_PID}" ]; then
    kill "${ACTIVE_LLAMA_PID}" 2>/dev/null || true
    wait "${ACTIVE_LLAMA_PID}" 2>/dev/null || true
    ACTIVE_LLAMA_PID=""
  fi
}
trap cleanup EXIT

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo unknown)"
VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -dc '0-9' || echo 0)"
VRAM_MB="${VRAM_MB:-0}"
CC_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '.' || echo 80)"

if [ -n "${WORKERS_OVERRIDE:-}" ]; then
  WORKERS="${WORKERS_OVERRIDE}"
elif [ "${VRAM_MB}" -ge 20000 ]; then
  WORKERS=8
else
  WORKERS=4
fi

log "=== M2X v10 DiamondBench v1 + LUMEN Phase 1 START ==="
log "GPU=${GPU_NAME} VRAM=${VRAM_MB}MiB CC=sm_${CC_ARCH} REPS=${REPS} WORKERS=${WORKERS} CTX_PER_SLOT=${CTX_PER_SLOT}"

# System tools
if ! command -v curl >/dev/null 2>&1 || ! command -v cmake >/dev/null 2>&1 || ! command -v git >/dev/null 2>&1; then
  apt-get update -qq && apt-get install -y -qq curl git cmake build-essential ninja-build xz-utils >/dev/null
fi

PY="$(command -v python3)"
"${PY}" -m pip install -q maturin >/dev/null

# Node.js v20
if ! command -v node >/dev/null 2>&1; then
  log "[setup] Installing Node.js v20..."
  mkdir -p /content/node_pkg
  curl -fsSL "https://nodejs.org/dist/v20.18.1/node-v20.18.1-linux-x64.tar.xz" | tar -xJ -C /content/node_pkg
  NODE_DIR="$(find /content/node_pkg -maxdepth 1 -type d -name 'node-*' | head -n 1)"
  export PATH="${NODE_DIR}/bin:${PATH}"
fi
log "[setup] node=$(node -v)"

# Rust + m2x_sim
if ! command -v cargo >/dev/null 2>&1 && [ ! -x "${CARGO_HOME}/bin/cargo" ]; then
  log "[setup] Installing Rust toolchain..."
  curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --no-modify-path >/dev/null
fi
if ! "${PY}" -c "import m2x_sim" >/dev/null 2>&1; then
  log "[setup] Compiling Rust m2x_sim..."
  (cd "${ROOT}/sim" && maturin build --release -i "${PY}" && "${PY}" -m pip install -q --force-reinstall target/wheels/m2x_sim-*.whl)
fi

# llama.cpp official prebuilt CUDA 12.8 binary b13729 (6s download vs 5h compile!)
if [ ! -x "${LLAMA_CPP}/build/bin/llama-server" ]; then
  log "[setup] Fetching official prebuilt llama-server CUDA 12.8 (b13729)..."
  mkdir -p "${LLAMA_CPP}/build/bin" /content/llama_prebuilt
  rm -rf /content/llama_prebuilt/*
  if curl -fSL --retry 3 --retry-delay 3 -o /content/llama_prebuilt/llama.tar.gz \
       "https://github.com/ggml-org/llama.cpp/releases/download/b13729/llama-b13729-bin-ubuntu-cuda-12.8-x64.tar.gz" \
     && curl -fSL --retry 3 --retry-delay 3 -o /content/llama_prebuilt/cudart.tar.gz \
       "https://github.com/ggml-org/llama.cpp/releases/download/b13729/cudart-llama-b13729-bin-ubuntu-cuda-12.8-x64.tar.gz" \
     && tar -xzf /content/llama_prebuilt/llama.tar.gz -C /content/llama_prebuilt \
     && tar -xzf /content/llama_prebuilt/cudart.tar.gz -C /content/llama_prebuilt; then
    find /content/llama_prebuilt \( -type f -o -type l \) \( -name 'llama-server' -o -name '*.so*' \) -exec cp -a {} "${LLAMA_CPP}/build/bin/" \;
    chmod +x "${LLAMA_CPP}/build/bin/llama-server" 2>/dev/null || true
    if LD_LIBRARY_PATH="${LLAMA_CPP}/build/bin:${LD_LIBRARY_PATH:-}" "${LLAMA_CPP}/build/bin/llama-server" --version 2>&1 | tee -a "${LOG_FILE}"; then
      log "[setup] Prebuilt llama-server CUDA b13729 verified OK!"
      rm -rf /content/llama_prebuilt
    else
      log "[WARN] Prebuilt llama-server --version failed; falling back to source build"
      rm -f "${LLAMA_CPP}/build/bin/llama-server"
    fi
  else
    log "[WARN] Prebuilt llama-server download failed; falling back to source build"
    rm -f "${LLAMA_CPP}/build/bin/llama-server"
  fi
fi

if [ ! -x "${LLAMA_CPP}/build/bin/llama-server" ]; then
  log "[setup] Building llama-server CUDA (sm_${CC_ARCH}) on $(nproc) cores..."
  if [ ! -d "${LLAMA_CPP}/.git" ]; then
    rm -rf "${LLAMA_CPP}"
    git clone --depth 1 https://github.com/ggml-org/llama.cpp "${LLAMA_CPP}"
  fi
  cmake -S "${LLAMA_CPP}" -B "${LLAMA_CPP}/build" \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CC_ARCH}" -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
  cmake --build "${LLAMA_CPP}/build" --target llama-server -j "$(nproc)"
fi
log "[setup] llama-server ready: ${LLAMA_CPP}/build/bin/llama-server"

cd "${ROOT}"
# Offline witness + torch-free lumen import gates
"${PY}" -B -c "import lumen.world_state_encoder, lumen.dynamic_gbnf, lumen.dream_before_act, lumen.eval_lumen_ablation; print('[gate] lumen Phase 1 torch-free imports OK')"
"${PY}" -B "${ROOT}/diamondbench_v1/run_diamondbench_v1.py" --witness \
  --out-json "${WORK_DIR}/reports/witness_diamond.json" \
  --out-md "${WORK_DIR}/reports/witness_diamond.md" >/dev/null
log "[gate] diamondbench_v1 witness 120/120 OK"

# ----------------------------- Part 1: 4 v10 quants ---------------------------
COUNT="$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["models"]))' "${MANIFEST}")"
Q8_KEEP_PATH=""
Q8_DL_URL=""
log "=== [Part 1/2] Running ${COUNT} OMEGA v10 quants on DiamondBench v1 (reps=${REPS}, workers=${WORKERS}) ==="

for idx in $(seq 0 $((COUNT - 1))); do
  M_NAME="$(json_field "${MANIFEST}" models "${idx}" name)"
  M_URL="$(json_field "${MANIFEST}" models "${idx}" url)"
  M_KEEP="$(json_field "${MANIFEST}" models "${idx}" keep_for_lumen)"
  M_CHECK_URL="$(json_field "${MANIFEST}" models "${idx}" check_url)"
  M_PUT_JSON="$(json_field "${MANIFEST}" models "${idx}" put_json)"
  M_PUT_MD="$(json_field "${MANIFEST}" models "${idx}" put_md)"
  M_PUT_HTML="$(json_field "${MANIFEST}" models "${idx}" put_html)"

  OUT_JSON="${WORK_DIR}/reports/${M_NAME}_diamond.json"
  OUT_MD="${WORK_DIR}/reports/${M_NAME}_diamond.md"
  OUT_HTML="${WORK_DIR}/reports/${M_NAME}_diamond.html"
  MODEL_FILE="${MODELS_TMP}/${M_NAME}.gguf"

  if [ "${M_KEEP}" = "True" ] || [ "${M_KEEP}" = "true" ] || [ "${M_KEEP}" = "1" ]; then
    Q8_KEEP_PATH="${MODEL_FILE}"
    Q8_DL_URL="${M_URL}"
  fi

  if [ -n "${M_CHECK_URL}" ] && curl -fsI "${M_CHECK_URL}" >/dev/null 2>&1; then
    log "[SKIP-S3 $((idx+1))/${COUNT}] ${M_NAME} already persisted on S3!"
    continue
  fi

  log "[MODEL $((idx+1))/${COUNT}] Downloading presigned URL: ${M_NAME}"
  if ! curl -fSL --retry 4 --retry-delay 5 -o "${MODEL_FILE}" "${M_URL}"; then
    log "[ERR $((idx+1))/${COUNT}] Download failed for ${M_NAME}"
    rm -f "${MODEL_FILE}"
    continue
  fi

  T0="$(date +%s)"
  log "[EVAL $((idx+1))/${COUNT}] ${M_NAME} reps=${REPS} workers=${WORKERS}"
  if "${PY}" -B "${ROOT}/diamondbench_v1/run_diamondbench_v1.py" \
      --gguf "${M_NAME}=${MODEL_FILE}" \
      --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
      --reps "${REPS}" --workers "${WORKERS}" --temp "${TEMP}" \
      --port "${PORT}" --ngl "${NG_LAYERS}" --ctx-per-slot "${CTX_PER_SLOT}" \
      --out-json "${OUT_JSON}" --out-md "${OUT_MD}" --out-html "${OUT_HTML}"; then
    DT="$(( $(date +%s) - T0 ))"
    SCORE="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); m=list(d["models"].values())[0]["summary"]; print(f"diamond={m[\"diamond_score_0_100\"]:.2f} strict={100*m[\"strict_rate\"]:.2f}% goal={100*m[\"goal_rate\"]:.2f}% halluc={100*m[\"hallucination_rate\"]:.2f}% js={m[\"js_parse_errors\"]}")' "${OUT_JSON}" 2>/dev/null || echo "ok")"
    log "[OK $((idx+1))/${COUNT}] ${M_NAME} (${DT}s): ${SCORE}"
    put_file "${OUT_JSON}" "${M_PUT_JSON}" "${M_NAME}_diamond.json"
    put_file "${OUT_MD}" "${M_PUT_MD}" "${M_NAME}_diamond.md"
    put_file "${OUT_HTML}" "${M_PUT_HTML}" "${M_NAME}_diamond.html"
  else
    log "[ERR $((idx+1))/${COUNT}] ${M_NAME} failed"
  fi

  if [ "${M_KEEP}" != "True" ] && [ "${M_KEEP}" != "true" ] && [ "${M_KEEP}" != "1" ]; then
    rm -f "${MODEL_FILE}"
  fi
done

# ----------------------------- Part 2: M2X-LUMEN Phase 1 ----------------------
LUMEN_CHECK_URL="$(json_field "${MANIFEST}" lumen_p1 check_url)"
LUMEN_PUT_JSON="$(json_field "${MANIFEST}" lumen_p1 put_json)"
LUMEN_PUT_MD="$(json_field "${MANIFEST}" lumen_p1 put_md)"
LUMEN_PUT_BOARD_JSON="$(json_field "${MANIFEST}" lumen_p1 put_board_json)"
LUMEN_PUT_BOARD_META="$(json_field "${MANIFEST}" lumen_p1 put_board_meta)"

L_JSON="${WORK_DIR}/reports/lumen_p1_v10_ablation.json"
L_MD="${WORK_DIR}/reports/lumen_p1_v10_ablation.md"
L_BJSON="${WORK_DIR}/reports/lumen_p1_v10_board.json"
L_BMETA="${WORK_DIR}/reports/lumen_p1_v10_board_meta.json"

if [ -n "${LUMEN_CHECK_URL}" ] && curl -fsI "${LUMEN_CHECK_URL}" >/dev/null 2>&1; then
  log "[SKIP-S3] LUMEN Phase 1 ablation already persisted on S3!"
else
  log "=== [Part 2/2] M2X-LUMEN Phase 1 TTC Ablation (Bo1 vs DynamicGBNF vs DreamBo4 vs LUMEN) ==="
  if [ -z "${Q8_KEEP_PATH}" ] || [ ! -s "${Q8_KEEP_PATH}" ]; then
    Q8_KEEP_PATH="${MODELS_TMP}/omega_v10_rlA_r2-Q8_0.gguf"
    log "[LUMEN] Downloading Q8_0 model for Phase 1 ablation..."
    curl -fSL --retry 4 --retry-delay 5 -o "${Q8_KEEP_PATH}" "${Q8_DL_URL}"
  fi

  LLAMA_LOG="${WORK_DIR}/llama_lumen_p1.log"
  CTX_TOTAL="$((WORKERS * CTX_PER_SLOT))"
  log "[LUMEN] Starting llama-server (workers=${WORKERS}, ctx=${CTX_TOTAL}, ngl=${NG_LAYERS})..."
  LD_LIBRARY_PATH="${LLAMA_CPP}/build/bin:${LD_LIBRARY_PATH:-}" \
    "${LLAMA_CPP}/build/bin/llama-server" -m "${Q8_KEEP_PATH}" \
    --host 127.0.0.1 --port "${PORT}" -ngl "${NG_LAYERS}" -fa on \
    -c "${CTX_TOTAL}" --parallel "${WORKERS}" >"${LLAMA_LOG}" 2>&1 &
  ACTIVE_LLAMA_PID=$!

  HEALTH_OK=0
  for i in $(seq 1 90); do
    if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      HEALTH_OK=1
      log "[LUMEN] llama-server healthy after ${i}s"
      break
    fi
    if ! kill -0 "${ACTIVE_LLAMA_PID}" 2>/dev/null; then
      log "[ERR] llama-server exited prematurely!"
      tail -n 40 "${LLAMA_LOG}" || true
      exit 1
    fi
    sleep 1
  done
  [ "${HEALTH_OK}" = "1" ] || { log "[ERR] llama-server health timeout"; tail -n 40 "${LLAMA_LOG}" || true; exit 1; }

  T0="$(date +%s)"
  if "${PY}" -B "${ROOT}/lumen/eval_lumen_ablation.py" \
      --url "http://127.0.0.1:${PORT}" \
      --modes bo1,dynamic_gbnf,dream_bo4,lumen \
      --k 4 --temp 0.45 --reps "${REPS}" --workers "${WORKERS}" --size-gb 3.40 \
      --out-json "${L_JSON}" \
      --out-md "${L_MD}" \
      --out-board-json "${L_BJSON}" \
      --out-board-meta "${L_BMETA}"; then
    DT="$(( $(date +%s) - T0 ))"
    log "[OK LUMEN Phase 1] finished in ${DT}s"
    cat "${L_MD}" | tee -a "${LOG_FILE}"
    put_file "${L_JSON}" "${LUMEN_PUT_JSON}" "lumen_p1_v10_ablation.json"
    put_file "${L_MD}" "${LUMEN_PUT_MD}" "lumen_p1_v10_ablation.md"
    put_file "${L_BJSON}" "${LUMEN_PUT_BOARD_JSON}" "lumen_p1_v10_board.json"
    put_file "${L_BMETA}" "${LUMEN_PUT_BOARD_META}" "lumen_p1_v10_board_meta.json"
  else
    log "[ERR LUMEN Phase 1] eval_lumen_ablation.py exited non-zero"
    tail -n 40 "${LLAMA_LOG}" || true
    cleanup
    rm -f "${Q8_KEEP_PATH}"
    exit 1
  fi

  cleanup
  rm -f "${Q8_KEEP_PATH}"
fi

echo "DONE_V10_LUMEN_P1 $(date -u '+%Y-%m-%dT%H:%M:%SZ')" > "${WORK_DIR}/DONE"
log "=== DONE_V10_LUMEN_P1 ==="
