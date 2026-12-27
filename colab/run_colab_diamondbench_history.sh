#!/usr/bin/env bash
# ==============================================================================
# M2X DiamondBench v1 — Autonomous Historical Evolution Benchmark on Colab GPU
# ==============================================================================
# Runs diamondbench_v1 (120 scenarios, 12 axes, 28 twins, real Rust sim) across
# every historical model in models_manifest.json (Drive paths + short-lived
# read-only S3 presigned GET URLs — ZERO AWS credentials ever placed on Colab!).
# Saves each model's JSON/MD/HTML immediately to Google Drive so progress is
# 100% resumable across disconnects.
# ==============================================================================
set -euo pipefail

ROOT="${M2X_ROOT:-/content/m2x}"
WORK_DIR="${WORK_DIR:-/content/runs/diamondbench_history}"
DRIVE_OUT="${DRIVE_OUT:-/content/drive/MyDrive/M2X/diamondbench_v1_history}"
DRIVE_M2X="${DRIVE_M2X:-/content/drive/MyDrive/M2X}"
MANIFEST="${MANIFEST:-${WORK_DIR}/models_manifest.json}"
LLAMA_CPP="${LLAMA_CPP:-/content/llama.cpp}"
VENV_DIR="${VENV_DIR:-/content/venv}"
REPS="${REPS:-1}"
WORKERS="${WORKERS:-4}"
TEMP="${TEMP:-0.0}"
PORT="${PORT:-8097}"
NG_LAYERS="${NG_LAYERS:-99}"
CTX_PER_SLOT="${CTX_PER_SLOT:-6144}"
LOG_FILE="${WORK_DIR}/pipeline_dbench.log"
STATUS_FILE="${WORK_DIR}/status.json"
MODELS_TMP="${WORK_DIR}/tmp_models"

mkdir -p "${WORK_DIR}/reports" "${MODELS_TMP}"
mkdir -p "${DRIVE_OUT}/reports" 2>/dev/null || true

export HOME="${HOME:-/root}"
export CARGO_HOME="${CARGO_HOME:-/content/.cargo}"
export RUSTUP_HOME="${RUSTUP_HOME:-/content/.rustup}"
export PATH="${VENV_DIR}/bin:${CARGO_HOME}/bin:/usr/local/cuda/bin:${PATH}"
export LD_LIBRARY_PATH="${LLAMA_CPP}/build/bin:${LD_LIBRARY_PATH:-}"
export PYTHONIOENCODING="utf-8"
export PYTHONUNBUFFERED="1"

log() {
  local ts
  ts="$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  printf '[%s] %s\n' "${ts}" "$*" | tee -a "${LOG_FILE}"
}

sync_drive() {
  if [ -d "/content/drive/MyDrive" ]; then
    mkdir -p "${DRIVE_OUT}/reports"
    cp -f "${LOG_FILE}" "${DRIVE_OUT}/pipeline_dbench.log" 2>/dev/null || true
    cp -f "${STATUS_FILE}" "${DRIVE_OUT}/status.json" 2>/dev/null || true
    cp -ru "${WORK_DIR}/reports/." "${DRIVE_OUT}/reports/" 2>/dev/null || true
  fi
}

write_status() {
  local stage="$1" note="${2:-}"
  python3 -c 'import datetime, json, pathlib, sys
pathlib.Path(sys.argv[1]).write_text(json.dumps({
    "stage": sys.argv[2], "note": sys.argv[3], "gpu": sys.argv[4],
    "utc": datetime.datetime.now(datetime.timezone.utc).isoformat()
}, indent=2) + "\n", encoding="utf-8")' "${STATUS_FILE}" "${stage}" "${note}" "${GPU_NAME:-unknown}"
  sync_drive
}

on_exit() {
  sync_drive
  sync || true
}
trap on_exit EXIT

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo unknown)"
VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 || echo 0)"
CC_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '.' || echo 80)"
log "=== M2X DiamondBench v1 Historical Suite START ==="
log "GPU=${GPU_NAME} VRAM=${VRAM_MB}MiB CC=sm_${CC_ARCH} REPS=${REPS} WORKERS=${WORKERS}"
write_status "bootstrap" "installing deps, node, rust m2x_sim, llama.cpp"

# Restore prior reports from Drive if resuming
if [ -d "${DRIVE_OUT}/reports" ]; then
  cp -ru "${DRIVE_OUT}/reports/." "${WORK_DIR}/reports/" 2>/dev/null || true
  log "[resume] Restored $(ls -1 "${WORK_DIR}/reports"/*_diamond.json 2>/dev/null | wc -l) prior reports from Drive"
fi

# System tools
if ! command -v curl >/dev/null 2>&1 || ! command -v cmake >/dev/null 2>&1 || ! command -v git >/dev/null 2>&1; then
  apt-get update -qq && apt-get install -y -qq curl git cmake build-essential ninja-build xz-utils >/dev/null
fi

# Python (use Colab system python directly — ensurepip is absent on Colab)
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

# llama.cpp CUDA llama-server (prefer official prebuilt CUDA 12.8 binary b13729!)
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

# Offline witness gate
cd "${ROOT}"
write_status "witness" "running 120/120 witness check"
"${PY}" -B "${ROOT}/diamondbench_v1/run_diamondbench_v1.py" --witness \
  --out-json "${WORK_DIR}/reports/witness_diamond.json" \
  --out-md "${WORK_DIR}/reports/witness_diamond.md" >/dev/null
log "[gate] diamondbench_v1 witness 120/120 OK"
sync_drive

# Evaluate every model in manifest
COUNT="$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["models"]))' "${MANIFEST}")"
log "=== Running ${COUNT} historical models (reps=${REPS}, workers=${WORKERS}) ==="

for idx in $(seq 0 $((COUNT - 1))); do
  M_NAME="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][int(sys.argv[2])]["name"])' "${MANIFEST}" "${idx}")"
  M_SRC="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][int(sys.argv[2])]["source"])' "${MANIFEST}" "${idx}")"
  M_PATH="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][int(sys.argv[2])].get("path",""))' "${MANIFEST}" "${idx}")"
  M_URL="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][int(sys.argv[2])].get("url",""))' "${MANIFEST}" "${idx}")"
  M_EXTRA="$(python3 -c 'import json,sys; print(str(json.load(open(sys.argv[1]))["models"][int(sys.argv[2])].get("extra_args","")))' "${MANIFEST}" "${idx}")"
  M_CHECK_URL="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][int(sys.argv[2])].get("check_url",""))' "${MANIFEST}" "${idx}")"
  M_PUT_JSON="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][int(sys.argv[2])].get("put_json",""))' "${MANIFEST}" "${idx}")"
  M_PUT_MD="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][int(sys.argv[2])].get("put_md",""))' "${MANIFEST}" "${idx}")"
  M_PUT_HTML="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["models"][int(sys.argv[2])].get("put_html",""))' "${MANIFEST}" "${idx}")"
  OUT_JSON="${WORK_DIR}/reports/${M_NAME}_diamond.json"
  OUT_MD="${WORK_DIR}/reports/${M_NAME}_diamond.md"
  OUT_HTML="${WORK_DIR}/reports/${M_NAME}_diamond.html"

  if [ -f "${OUT_JSON}" ]; then
    log "[SKIP $((idx+1))/${COUNT}] ${M_NAME} already evaluated (${OUT_JSON})"
    continue
  fi
  if [ -n "${M_CHECK_URL}" ] && curl -fsI "${M_CHECK_URL}" >/dev/null 2>&1; then
    log "[SKIP-S3 $((idx+1))/${COUNT}] ${M_NAME} already persisted on S3!"
    continue
  fi

  write_status "evaluating" "$((idx+1))/${COUNT}: ${M_NAME}"
  MODEL_FILE=""
  IS_TEMP=0

  if [ "${M_SRC}" = "drive" ]; then
    CAND="${DRIVE_M2X}/${M_PATH}"
    if [ -f "${CAND}" ]; then
      log "[MODEL $((idx+1))/${COUNT}] Copying from Drive: ${M_NAME} (${M_PATH})"
      MODEL_FILE="${MODELS_TMP}/${M_NAME}.gguf"
      cp -f "${CAND}" "${MODEL_FILE}"
      IS_TEMP=1
    else
      log "[WARN] Missing on Drive: ${CAND} (skipping ${M_NAME})"
      continue
    fi
  elif [ "${M_SRC}" = "local" ]; then
    if [ -f "${M_PATH}" ]; then
      log "[MODEL $((idx+1))/${COUNT}] Using local file: ${M_NAME} (${M_PATH})"
      MODEL_FILE="${M_PATH}"
      IS_TEMP=0
    else
      log "[WARN] Missing local file: ${M_PATH} (skipping ${M_NAME})"
      continue
    fi
  elif [ "${M_SRC}" = "url" ]; then
    log "[MODEL $((idx+1))/${COUNT}] Downloading presigned URL: ${M_NAME}"
    MODEL_FILE="${MODELS_TMP}/${M_NAME}.gguf"
    if ! curl -fSL --retry 4 --retry-delay 5 -o "${MODEL_FILE}" "${M_URL}"; then
      log "[WARN] Download failed for ${M_NAME} (skipping)"
      rm -f "${MODEL_FILE}"
      continue
    fi
    IS_TEMP=1
  else
    log "[WARN] Unknown source ${M_SRC} for ${M_NAME}"
    continue
  fi

  T0="$(date +%s)"
  log "[EVAL $((idx+1))/${COUNT}] ${M_NAME} reps=${REPS} workers=${WORKERS} extra='${M_EXTRA}'"
  EXTRA_ARR=()
  if [ -n "${M_EXTRA}" ]; then
    # shellcheck disable=SC2206
    EXTRA_ARR=(${M_EXTRA})
  fi

  if "${PY}" -B "${ROOT}/diamondbench_v1/run_diamondbench_v1.py" \
      --gguf "${M_NAME}=${MODEL_FILE}" \
      --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
      --reps "${REPS}" --workers "${WORKERS}" --temp "${TEMP}" \
      --port "${PORT}" --ngl "${NG_LAYERS}" --ctx-per-slot "${CTX_PER_SLOT}" \
      "${EXTRA_ARR[@]}" \
      --out-json "${OUT_JSON}" --out-md "${OUT_MD}" --out-html "${OUT_HTML}"; then
    DT="$(( $(date +%s) - T0 ))"
    SCORE="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); m=list(d["models"].values())[0]["summary"]; print(f"diamond={m[\"diamond_score_0_100\"]:.2f} strict={100*m[\"strict_rate\"]:.2f}% goal={100*m[\"goal_rate\"]:.2f}% halluc={100*m[\"hallucination_rate\"]:.2f}% js={m[\"js_parse_errors\"]}")' "${OUT_JSON}" 2>/dev/null || echo "ok")"
    log "[OK $((idx+1))/${COUNT}] ${M_NAME} (${DT}s): ${SCORE}"
    # Persist immediately to S3 via presigned PUT URLs (zero credentials on Colab!)
    if [ -n "${M_PUT_JSON}" ] && [ -f "${OUT_JSON}" ]; then
      curl -fsS --retry 3 --retry-delay 3 -T "${OUT_JSON}" "${M_PUT_JSON}" && log "  [S3-PUT] json OK: ${M_NAME}" || log "  [S3-WARN] json PUT failed: ${M_NAME}"
    fi
    if [ -n "${M_PUT_MD}" ] && [ -f "${OUT_MD}" ]; then
      curl -fsS --retry 3 --retry-delay 3 -T "${OUT_MD}" "${M_PUT_MD}" && log "  [S3-PUT] md OK: ${M_NAME}" || log "  [S3-WARN] md PUT failed: ${M_NAME}"
    fi
    if [ -n "${M_PUT_HTML}" ] && [ -f "${OUT_HTML}" ]; then
      curl -fsS --retry 3 --retry-delay 3 -T "${OUT_HTML}" "${M_PUT_HTML}" && log "  [S3-PUT] html OK: ${M_NAME}" || log "  [S3-WARN] html PUT failed: ${M_NAME}"
    fi
  else
    log "[ERR $((idx+1))/${COUNT}] ${M_NAME} failed"
  fi

  if [ "${IS_TEMP}" = "1" ]; then
    rm -f "${MODEL_FILE}"
  fi
  sync_drive
done

# Build merged Frontier Board if available
write_status "summarizing" "building summary & frontier board"
if [ -f "${ROOT}/frontier_board/build_frontier_board.py" ]; then
  "${PY}" -B "${ROOT}/frontier_board/build_frontier_board.py" \
    --diamond-dir "${WORK_DIR}/reports" \
    --meta "${WORK_DIR}/meta_history.json" \
    --out-html "${WORK_DIR}/reports/m2x_frontier_history.html" \
    --out-json "${WORK_DIR}/reports/m2x_frontier_history.json" \
    --out-md "${WORK_DIR}/reports/m2x_frontier_history.md" \
    --title "M2X Historical Evolution — DiamondBench v1 (v5 -> v9.3)" || log "[WARN] frontier_board build failed"
fi

# Plain combined markdown table fallback
python3 -c '
import glob, json, pathlib
rows = []
for p in sorted(glob.glob("'"${WORK_DIR}/reports"'/*_diamond.json")):
    if p.endswith("witness_diamond.json"): continue
    d = json.load(open(p))
    for name, entry in d.get("models", {}).items():
        s = entry["summary"]
        rows.append((s["diamond_score_0_100"], s["strict_rate"], s["goal_rate"], s["hallucination_rate"], s["world_cf_pair_acc"], s["chat_cf_pair_acc"], s["js_parse_errors"], name))
rows.sort(reverse=True)
lines = ["# M2X DiamondBench v1 Historical Summary", "", "| Model | Diamond | Strict | Goal | Halluc | World Twins | Chat Twins | JS Err |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
for sc, st, go, ha, wt, ct, js, name in rows:
    lines.append(f"| `{name}` | {sc:.1f} | {100*st:.1f}% | {100*go:.1f}% | {100*ha:.1f}% | {100*wt:.1f}% | {100*ct:.1f}% | {js} |")
pathlib.Path("'"${WORK_DIR}/reports/summary_history.md"'").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
' | tee -a "${LOG_FILE}"

echo "DONE_DIAMONDBENCH_HISTORY" > "${WORK_DIR}/DONE"
PUT_SUMMARY_MD="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("put_summary_md",""))' "${MANIFEST}")"
if [ -n "${PUT_SUMMARY_MD}" ] && [ -f "${WORK_DIR}/reports/summary_history.md" ]; then
  curl -fsS --retry 3 -T "${WORK_DIR}/reports/summary_history.md" "${PUT_SUMMARY_MD}" && log "  [S3-PUT] summary_history.md OK" || true
fi
PUT_BOARD_HTML="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("put_board_html",""))' "${MANIFEST}")"
if [ -n "${PUT_BOARD_HTML}" ] && [ -f "${WORK_DIR}/reports/m2x_frontier_history.html" ]; then
  curl -fsS --retry 3 -T "${WORK_DIR}/reports/m2x_frontier_history.html" "${PUT_BOARD_HTML}" && log "  [S3-PUT] m2x_frontier_history.html OK" || true
fi
PUT_BOARD_JSON="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("put_board_json",""))' "${MANIFEST}")"
if [ -n "${PUT_BOARD_JSON}" ] && [ -f "${WORK_DIR}/reports/m2x_frontier_history.json" ]; then
  curl -fsS --retry 3 -T "${WORK_DIR}/reports/m2x_frontier_history.json" "${PUT_BOARD_JSON}" && log "  [S3-PUT] m2x_frontier_history.json OK" || true
fi
cp -f "${WORK_DIR}/DONE" "${DRIVE_OUT}/DONE" 2>/dev/null || true
write_status "DONE" "All historical models evaluated & synced to S3/Drive"
log "=== DONE_DIAMONDBENCH_HISTORY ==="
