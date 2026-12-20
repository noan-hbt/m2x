#!/usr/bin/env bash
# ==============================================================================
# M2X GENESIS v5 — 100% Cloud-Autonomous 24h Colab Pipeline
# ==============================================================================
# Runs inside detached `tmux` (`m2x_v5`) on a Colab GPU VM (T4 / L4 / A100 / H100)
# with full Google Drive persistence (`/content/drive/MyDrive/M2X/genesis_v5/`),
# frequent atomic checkpointing, crash-resume, disk hygiene, and final frozen
# benchmark verification before 23h30.
#
# Designed to run with ZERO dependency on the user's local PC.
# ==============================================================================
set -Euo pipefail

# ----------------------------- Paths & Defaults -------------------------------
ROOT="${M2X_ROOT:-/content/m2x}"
DRIVE_MOUNT="${DRIVE_MOUNT:-/content/drive/MyDrive}"
DRIVE_ROOT="${DRIVE_ROOT:-${DRIVE_MOUNT}/M2X/genesis_v5}"
WORK_DIR="${WORK_DIR:-/content/runs/genesis_v5}"
MODELS_DIR="${MODELS_DIR:-/content/models}"
BASE_TEXT_MODEL="${BASE_TEXT_MODEL:-${MODELS_DIR}/ministral_3b_text}"
LLAMA_CPP="${LLAMA_CPP:-/content/llama.cpp}"
DATA_DIR="${DATA_DIR:-${ROOT}/data/genesis_v5}"
FINAL_GGUF="${FINAL_GGUF:-${MODELS_DIR}/full_ministral_genesis_v5-Q4_K_M.gguf}"
BASE_HF_ID="${BASE_HF_ID:-mistralai/Ministral-3-3B-Base-2512}"
LLAMA_PORT="${LLAMA_PORT:-8090}"
CKPT_SYNC_INTERVAL_SEC="${CKPT_SYNC_INTERVAL_SEC:-1320}"   # 22 min rolling sync
KEEP_CKPT_TARBALLS="${KEEP_CKPT_TARBALLS:-2}"

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
export PYTHONIOENCODING="utf-8"
export PYTHONUNBUFFERED="1"
export TOKENIZERS_PARALLELISM="false"
export HF_HUB_ENABLE_HF_TRANSFER="1"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONPATH="${ROOT}:${ROOT}/sim:${PYTHONPATH:-}"

PY="${PY:-$(command -v python3 || command -v python)}"
START_EPOCH="$(date +%s)"
mkdir -p "${WORK_DIR}" "${MODELS_DIR}" "${ROOT}/results" "${ROOT}/data"
cd "${ROOT}"

PIPELINE_LOG="${WORK_DIR}/pipeline.log"
STATUS_JSON="${WORK_DIR}/status.json"

# Dynamic Google Drive mount detection (supports Drive mounted before OR after launch!)
USE_DRIVE=0
FALLBACK_DRIVE_ROOT="${WORK_DIR}/drive_fallback"
REAL_DRIVE_ROOT="${DRIVE_MOUNT}/M2X/genesis_v5"
refresh_drive_root() {
  if [ -d "${DRIVE_MOUNT}" ]; then
    if [ "${USE_DRIVE}" = "0" ]; then
      mkdir -p \
        "${REAL_DRIVE_ROOT}" \
        "${REAL_DRIVE_ROOT}/checkpoints" \
        "${REAL_DRIVE_ROOT}/sft_lora" \
        "${REAL_DRIVE_ROOT}/best_lora" \
        "${REAL_DRIVE_ROOT}/data" \
        "${REAL_DRIVE_ROOT}/bench" \
        "${REAL_DRIVE_ROOT}/r01_heads"
      if [ -d "${FALLBACK_DRIVE_ROOT}" ]; then
        cp -rn "${FALLBACK_DRIVE_ROOT}/." "${REAL_DRIVE_ROOT}/" 2>/dev/null || true
      fi
    fi
    USE_DRIVE=1
    DRIVE_ROOT="${REAL_DRIVE_ROOT}"
  else
    USE_DRIVE=0
    DRIVE_ROOT="${FALLBACK_DRIVE_ROOT}"
    mkdir -p \
      "${DRIVE_ROOT}" \
      "${DRIVE_ROOT}/checkpoints" \
      "${DRIVE_ROOT}/sft_lora" \
      "${DRIVE_ROOT}/best_lora" \
      "${DRIVE_ROOT}/data" \
      "${DRIVE_ROOT}/bench" \
      "${DRIVE_ROOT}/r01_heads"
  fi
}
refresh_drive_root

# ----------------------------- Helper Functions -------------------------------
elapsed_sec() {
  echo $(( $(date +%s) - START_EPOCH ))
}

elapsed_hours() {
  awk -v s="$(elapsed_sec)" 'BEGIN { printf "%.3f", s / 3600.0 }'
}

remaining_hours_until() {
  local target_h="$1"
  awk -v s="$(elapsed_sec)" -v t="${target_h}" 'BEGIN { r = t - (s / 3600.0); if (r < 0.0) r = 0.0; printf "%.3f", r }'
}

log() {
  local ts eh msg
  ts="$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  eh="$(elapsed_hours)"
  msg="[${ts}] [+${eh}h] $*"
  printf '%s\n' "${msg}" | tee -a "${PIPELINE_LOG}"
}

atomic_copy() {
  refresh_drive_root
  local src="$1"
  local dst="$2"
  if [ "${USE_DRIVE}" = "1" ]; then
    dst="${dst/#${FALLBACK_DRIVE_ROOT}/${REAL_DRIVE_ROOT}}"
  fi
  [ -f "${src}" ] || return 0
  local dst_dir tmp
  dst_dir="$(dirname "${dst}")"
  mkdir -p "${dst_dir}"
  tmp="${dst}.tmp.$$"
  cp -f "${src}" "${tmp}"
  sync "${tmp}" 2>/dev/null || sync
  mv -f "${tmp}" "${dst}"
}

sync_dir_to_drive() {
  refresh_drive_root
  local src="$1"
  local dst="$2"
  if [ "${USE_DRIVE}" = "1" ]; then
    dst="${dst/#${FALLBACK_DRIVE_ROOT}/${REAL_DRIVE_ROOT}}"
  fi
  [ -d "${src}" ] || return 0
  mkdir -p "${dst}"
  if command -v rsync >/dev/null 2>&1; then
    rsync -a --delete \
      --exclude 'consolidated*.safetensors' \
      --exclude '__pycache__' \
      --exclude '*.tmp.*' \
      "${src}/" "${dst}/"
  else
    rm -rf "${dst}.next.$$"
    mkdir -p "${dst}.next.$$"
    cp -a "${src}/." "${dst}.next.$$/" 2>/dev/null || true
    find "${dst}.next.$$" -name 'consolidated*.safetensors' -delete 2>/dev/null || true
    rm -rf "${dst}"
    mv "${dst}.next.$$" "${dst}"
  fi
  sync
}

prune_drive_checkpoints() {
  local ckpt_dir="${DRIVE_ROOT}/checkpoints"
  [ -d "${ckpt_dir}" ] || return 0
  local keep_plus=$(( KEEP_CKPT_TARBALLS + 1 ))
  # shellcheck disable=SC2012
  ls -1t "${ckpt_dir}"/ckpt_*.tar.gz 2>/dev/null | tail -n +"${keep_plus}" | while IFS= read -r old; do
    [ -n "${old}" ] && rm -f "${old}"
  done
}

archive_checkpoint_to_drive() {
  local label="$1"
  local src_dir="$2"
  [ -d "${src_dir}" ] || return 0
  local stamp tar_local tar_dst
  stamp="$(date -u '+%Y%m%d_%H%M%S')"
  tar_local="${WORK_DIR}/ckpt_${label}_${stamp}.tar.gz"
  tar_dst="${DRIVE_ROOT}/checkpoints/ckpt_${label}_${stamp}.tar.gz"
  tar -czf "${tar_local}" \
    --exclude='consolidated*.safetensors' \
    --exclude='*.gguf' \
    --exclude='__pycache__' \
    -C "$(dirname "${src_dir}")" "$(basename "${src_dir}")" 2>/dev/null || {
      rm -f "${tar_local}"
      return 0
    }
  atomic_copy "${tar_local}" "${tar_dst}"
  rm -f "${tar_local}"
  prune_drive_checkpoints
  log "Synced rolling checkpoint -> ${tar_dst} (keeping latest ${KEEP_CKPT_TARBALLS})"
}

GPU_NAME="unknown"
VRAM_GB="0"
CC_RAW="0.0"
CC_MAJOR="0"
HW_PROFILE="t4"
CORPUS_SCALE="medium"
SFT_DEADLINE_H="11.0"
RL_ROUNDS="3"
RL_DEADLINE_H="22.5"
FINALIZE_START_H="22.5"
HARD_DEADLINE_H="23.3"
USE_LIGER="0"
USE_BF16="0"

write_status() {
  local phase="$1"
  local step="$2"
  local detail="$3"
  "${PY}" - "${STATUS_JSON}" "${phase}" "${step}" "${detail}" \
    "${GPU_NAME}" "${VRAM_GB}" "${CC_RAW}" "${CORPUS_SCALE}" \
    "$(elapsed_hours)" "${DRIVE_ROOT}" "${USE_DRIVE}" <<'PYEOF'
import datetime, json, os, sys
out, phase, step, detail, gpu, vram, cc, scale, elapsed_h, drive_root, use_drive = sys.argv[1:]
payload = {
    "phase": phase,
    "step": step,
    "detail": detail,
    "gpu": gpu,
    "vram_gb": int(float(vram)),
    "compute_cap": cc,
    "corpus_scale": scale,
    "elapsed_hours": float(elapsed_h),
    "drive_mounted": use_drive == "1",
    "drive_root": drive_root,
    "pid": os.getpid(),
    "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
}
tmp = out + ".tmp"
with open(tmp, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, indent=2, ensure_ascii=False)
os.replace(tmp, out)
PYEOF
  atomic_copy "${STATUS_JSON}" "${DRIVE_ROOT}/status.json"
  atomic_copy "${PIPELINE_LOG}" "${DRIVE_ROOT}/pipeline.log"
}

# Inspect a Python script's --help once and cache it so we pass exact supported flags.
# IMPORTANT: Never pipe into `grep -q` under `set -o pipefail` (early match causes SIGPIPE rc=141!).
declare -A SCRIPT_HELP_CACHE=()
ensure_script_help() {
  local script="$1"
  if [ -z "${SCRIPT_HELP_CACHE[${script}]+x}" ]; then
    SCRIPT_HELP_CACHE["${script}"]="$("${PY}" "${script}" --help 2>&1 || true)"
  fi
}

has_flag() {
  local script="$1"
  local flag="$2"
  ensure_script_help "${script}"
  grep -qE "(^|[^A-Za-z0-9_-])${flag}([^A-Za-z0-9_-]|$)" <<< "${SCRIPT_HELP_CACHE[${script}]}"
}

# Background daemons & cleanup trap
SYNC_DAEMON_PID=""
LLAMA_BUILD_PID=""
LLAMA_SRV_PID=""

stop_bg_pid() {
  local pid="$1"
  if [ -n "${pid}" ] && kill -0 "${pid}" 2>/dev/null; then
    kill "${pid}" 2>/dev/null || true
    wait "${pid}" 2>/dev/null || true
  fi
}

cleanup_on_exit() {
  local rc=$?
  stop_bg_pid "${SYNC_DAEMON_PID}"
  stop_bg_pid "${LLAMA_SRV_PID}"
  if [ "${rc}" -ne 0 ]; then
    log "ERROR: Pipeline exited with code ${rc}"
    write_status "FAILED" "exit_${rc}" "Pipeline failed with exit code ${rc}; check pipeline.log"
  fi
  atomic_copy "${PIPELINE_LOG}" "${DRIVE_ROOT}/pipeline.log" || true
  sync || true
}
trap cleanup_on_exit EXIT

# -------------------------- 1. GPU Auto-Detection -----------------------------
detect_gpu_and_budget() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    log "FATAL: nvidia-smi not found (no GPU runtime allocated)"
    exit 1
  fi
  local line vram_mb
  line="$(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits | head -n 1)"
  GPU_NAME="$(echo "${line}" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/,"",$1); print $1}')"
  vram_mb="$(echo "${line}" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/,"",$2); print int($2)}')"
  CC_RAW="$(echo "${line}" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/,"",$3); print $3}')"
  CC_MAJOR="${CC_RAW%%.*}"
  VRAM_GB=$(( (vram_mb + 512) / 1024 ))

  if [ "${VRAM_GB}" -le 18 ]; then
    # T4 16 GB (sm_75)
    HW_PROFILE="t4"
    CORPUS_SCALE="${SCALE_OVERRIDE:-medium}"
    SFT_DEADLINE_H="${SFT_DEADLINE_OVERRIDE:-11.0}"
    RL_ROUNDS="${RL_ROUNDS_OVERRIDE:-3}"
    RL_DEADLINE_H="22.5"
    USE_LIGER="0"
    USE_BF16="0"
  elif [ "${VRAM_GB}" -le 32 ]; then
    # L4 24 GB (sm_89)
    HW_PROFILE="l4"
    CORPUS_SCALE="${SCALE_OVERRIDE:-full}"
    SFT_DEADLINE_H="${SFT_DEADLINE_OVERRIDE:-9.0}"
    RL_ROUNDS="${RL_ROUNDS_OVERRIDE:-5}"
    RL_DEADLINE_H="22.5"
    USE_LIGER="1"
    USE_BF16="1"
  else
    # A100 40/80 GB or H100 80 GB (sm_80 / sm_90)
    if echo "${GPU_NAME}" | grep -qi "H100"; then
      HW_PROFILE="h100"
    else
      HW_PROFILE="a100"
    fi
    CORPUS_SCALE="${SCALE_OVERRIDE:-full}"
    SFT_DEADLINE_H="${SFT_DEADLINE_OVERRIDE:-6.0}"
    RL_ROUNDS="${RL_ROUNDS_OVERRIDE:-6}"
    RL_DEADLINE_H="22.5"
    USE_LIGER="1"
    USE_BF16="1"
  fi

  if [ "${CC_MAJOR}" -lt 8 ]; then
    USE_LIGER="0"
    USE_BF16="0"
  fi

  log "======================================================================"
  log "M2X GENESIS v5 — 24h Cloud-Autonomous Pipeline"
  log "GPU=${GPU_NAME} | VRAM=${VRAM_GB} GB | CC=${CC_RAW} (major=${CC_MAJOR})"
  log "Budget: scale=${CORPUS_SCALE} | SFT_deadline=${SFT_DEADLINE_H}h | RL_rounds=${RL_ROUNDS} (until ${RL_DEADLINE_H}h) | Finalize=${FINALIZE_START_H}h-${HARD_DEADLINE_H}h"
  log "Liger=${USE_LIGER} | BF16=${USE_BF16} | Drive=${USE_DRIVE} (${DRIVE_ROOT})"
  log "Disk free on /content: $(df -h /content | awk 'NR==2{print $4" free / "$2" total"}')"
  log "======================================================================"
  write_status "PHASE0" "gpu_detected" "${GPU_NAME} (${VRAM_GB}GB, cc=${CC_RAW}), scale=${CORPUS_SCALE}"
}

# ------------------------ llama.cpp CUDA Builder ------------------------------
build_llama_cpp_sync() {
  if [ ! -d "${LLAMA_CPP}" ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp "${LLAMA_CPP}"
  fi
  if [ ! -x "${LLAMA_CPP}/build/bin/llama-server" ] || [ ! -x "${LLAMA_CPP}/build/bin/llama-quantize" ]; then
    cmake -S "${LLAMA_CPP}" -B "${LLAMA_CPP}/build" \
      -DGGML_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES="75;80;89;90" \
      -DCMAKE_BUILD_TYPE=Release \
      -DLLAMA_CURL=OFF \
      -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_EXAMPLES=OFF
    cmake --build "${LLAMA_CPP}/build" --target llama-server llama-quantize -j "$(nproc)"
  fi
}

wait_llama_build() {
  if [ -n "${LLAMA_BUILD_PID}" ]; then
    log "Waiting for background llama.cpp CUDA build (pid=${LLAMA_BUILD_PID})..."
    if ! wait "${LLAMA_BUILD_PID}"; then
      log "FATAL: llama.cpp CUDA build failed! Tail of /content/llama_build.log:"
      tail -n 40 /content/llama_build.log | tee -a "${PIPELINE_LOG}" || true
      exit 1
    fi
    LLAMA_BUILD_PID=""
  fi
  if [ ! -x "${LLAMA_CPP}/build/bin/llama-server" ] || [ ! -x "${LLAMA_CPP}/build/bin/llama-quantize" ]; then
    log "Building llama.cpp CUDA synchronously..."
    build_llama_cpp_sync
  fi
  log "llama.cpp CUDA binaries ready: $(ls -lh "${LLAMA_CPP}/build/bin/llama-server" "${LLAMA_CPP}/build/bin/llama-quantize" | tr '\n' ' ')"
}

# ---------------------- Helper: Clean Merge -> Q4_K_M -------------------------
merge_and_quantize() {
  local lora_dir="$1"
  local out_gguf="$2"
  local tag="$3"
  local tmp_merged="${WORK_DIR}/${tag}_merged_hf"
  local tmp_f16="${WORK_DIR}/${tag}_f16.gguf"

  wait_llama_build
  rm -rf "${tmp_merged}" "${tmp_f16}"
  mkdir -p "$(dirname "${out_gguf}")"

  log "[${tag}] Merging LoRA (${lora_dir}) into ${BASE_TEXT_MODEL} -> ${tmp_merged}"
  "${PY}" -u "${ROOT}/sft/merge_lora.py" \
    --model "${BASE_TEXT_MODEL}" \
    --lora "${lora_dir}" \
    --out "${tmp_merged}"

  # Disk hygiene & llama.cpp safety: never allow stray consolidated*.safetensors
  find "${tmp_merged}" -maxdepth 1 -name 'consolidated*.safetensors' -delete 2>/dev/null || true

  log "[${tag}] Converting HF -> F16 GGUF (${tmp_f16})"
  "${PY}" -u "${LLAMA_CPP}/convert_hf_to_gguf.py" \
    "${tmp_merged}" \
    --outfile "${tmp_f16}" \
    --outtype f16

  log "[${tag}] Quantizing F16 -> Q4_K_M (${out_gguf})"
  "${LLAMA_CPP}/build/bin/llama-quantize" \
    "${tmp_f16}" \
    "${out_gguf}" \
    Q4_K_M

  # Immediate disk hygiene: drop large intermediate F16 GGUF and merged HF weights
  rm -f "${tmp_f16}"
  if [ "${tag}" != "final_keep_merged" ]; then
    rm -rf "${tmp_merged}"
  fi

  sha256sum "${out_gguf}" > "${out_gguf}.sha256"
  log "[${tag}] Exported ${out_gguf} ($(du -h "${out_gguf}" | awk '{print $1}')) sha256=$(awk '{print $1}' "${out_gguf}.sha256")"
}

# ==============================================================================
# PHASE 0: Deps, Rust sim/, llama.cpp CUDA, Base Model, Corpus + Gate
# ==============================================================================
phase0_setup() {
  log "=== [PHASE 0] Environment, Rust sim/, llama.cpp CUDA, Base Model & Genesis v5 Corpus ==="
  write_status "PHASE0" "python_deps" "Uninstalling torchao/kernels and installing training stack"

  # 0.1 Python packages (ALWAYS remove Colab's broken torchao & conflicting kernels first)
  "${PY}" -m pip uninstall -y torchao kernels >/dev/null 2>&1 || true
  "${PY}" -m pip install -q --upgrade \
    "transformers>=4.51" \
    peft \
    accelerate \
    bitsandbytes \
    safetensors \
    sentencepiece \
    protobuf \
    mistral-common \
    huggingface_hub \
    hf_transfer \
    gguf \
    httpx \
    maturin

  if [ "${USE_LIGER}" = "1" ]; then
    log "CC=${CC_RAW} >= 8.0: installing liger-kernel"
    "${PY}" -m pip install -q liger-kernel || log "WARN: liger-kernel install skipped/unavailable"
  fi

  "${PY}" -c "import torch, transformers, peft, bitsandbytes; print('[env]', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'cuda', torch.cuda.is_available())" | tee -a "${PIPELINE_LOG}"

  # 0.2 Kick off llama.cpp CUDA build in background if >= 4 CPU cores
  write_status "PHASE0" "llama_cpp" "Building llama.cpp CUDA (sm 75/80/89/90)"
  if [ ! -x "${LLAMA_CPP}/build/bin/llama-server" ] || [ ! -x "${LLAMA_CPP}/build/bin/llama-quantize" ]; then
    if [ "$(nproc)" -ge 4 ]; then
      log "Launching llama.cpp CUDA build in background (log: /content/llama_build.log)..."
      ( build_llama_cpp_sync > /content/llama_build.log 2>&1 ) &
      LLAMA_BUILD_PID=$!
    else
      log "Building llama.cpp CUDA synchronously..."
      build_llama_cpp_sync > /content/llama_build.log 2>&1
    fi
  else
    log "llama.cpp CUDA binaries already present."
  fi

  # 0.3 Rust toolchain + maturin compile of sim/
  write_status "PHASE0" "rust_sim" "Building Rust m2x_sim extension"
  if ! command -v cargo >/dev/null 2>&1; then
    log "Installing Rust toolchain (minimal profile)..."
    curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    # shellcheck disable=SC1091
    [ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env"
  fi
  if ! "${PY}" -c "import m2x_sim" >/dev/null 2>&1; then
    log "Compiling sim/ with maturin (--release)..."
    (
      cd "${ROOT}/sim"
      if [ -n "${VIRTUAL_ENV:-}" ] || [ -n "${CONDA_PREFIX:-}" ]; then
        maturin develop --release
      else
        # Colab runs system Python without a venv: build wheel & install directly
        maturin build --release -i "${PY}"
        "${PY}" -m pip install -q --force-reinstall target/wheels/m2x_sim-*.whl
      fi
    )
  fi
  # Sanity test Rust simulator (using non-bench seed 1001)
  "${PY}" -c "import m2x_sim; from m2x import World; w = World(1001); o = w.obs(); assert '<obs>' in o, o; print('[sim ok]', o[:90])" | tee -a "${PIPELINE_LOG}"

  # 0.4 Extract text-only Ministral-3-3B backbone
  write_status "PHASE0" "extract_text" "Extracting text-only Ministral-3-3B base"
  if [ ! -f "${BASE_TEXT_MODEL}/config.json" ]; then
    log "Extracting text-only causal LM from ${BASE_HF_ID} -> ${BASE_TEXT_MODEL}"
    "${PY}" -u "${ROOT}/sft/extract_text.py" \
      --model "${BASE_HF_ID}" \
      --out "${BASE_TEXT_MODEL}"
    # Remove any stray consolidated*.safetensors & purge raw VL cache to reclaim ~9 GB disk
    find "${BASE_TEXT_MODEL}" -maxdepth 1 -name 'consolidated*.safetensors' -delete 2>/dev/null || true
    rm -rf "${HOME}/.cache/huggingface/hub/models--mistralai--Ministral-3-3B-Base-2512" 2>/dev/null || true
  else
    log "Base text model already extracted at ${BASE_TEXT_MODEL}"
  fi

  # 0.5 Build + Validate Genesis v5 Corpus (reuse Drive-cached validated corpus on resume!)
  write_status "PHASE0" "corpus" "Preparing & validating Genesis v5 corpus (scale=${CORPUS_SCALE})"
  local drive_corpus_tar="${DRIVE_ROOT}/data/genesis_v5_${CORPUS_SCALE}.tar.gz"
  local drive_corpus_ok="${DRIVE_ROOT}/data/genesis_v5_${CORPUS_SCALE}.validated"

  if [ ! -f "${DATA_DIR}/train.jsonl" ] || [ ! -f "${DATA_DIR}/val.jsonl" ]; then
    if [ -f "${drive_corpus_tar}" ] && [ -f "${drive_corpus_ok}" ]; then
      log "Restoring Drive-cached validated corpus: ${drive_corpus_tar}"
      mkdir -p "${DATA_DIR}"
      tar -xzf "${drive_corpus_tar}" -C "${DATA_DIR}"
    else
      log "Generating Genesis v5 corpus (scale=${CORPUS_SCALE})..."
      mkdir -p "${DATA_DIR}"
      local build_script="${ROOT}/datagen/build_genesis_v5_corpus.py"
      local build_args=()
      has_flag "${build_script}" "--scale" && build_args+=(--scale "${CORPUS_SCALE}")
      if has_flag "${build_script}" "--out-dir"; then
        build_args+=(--out-dir "${DATA_DIR}")
      elif has_flag "${build_script}" "--out"; then
        build_args+=(--out "${DATA_DIR}")
      fi
      "${PY}" -u "${build_script}" "${build_args[@]}" 2>&1 | tee -a "${PIPELINE_LOG}"
      local build_rc="${PIPESTATUS[0]}"
      if [ "${build_rc}" -ne 0 ]; then
        log "FATAL: build_genesis_v5_corpus.py failed with rc=${build_rc}"
        exit "${build_rc}"
      fi
    fi
  else
    log "Local corpus already present at ${DATA_DIR}"
  fi

  # Always verify corpus through hard v5 gate before training!
  local gate_script="${ROOT}/datagen/v5_gate.py"
  local gate_report="${WORK_DIR}/v5_gate_report.json"
  log "Running hard verification gate (${gate_script})..."
  local gate_args=()
  if has_flag "${gate_script}" "--input"; then
    gate_args+=(--input "${DATA_DIR}/train.jsonl" "${DATA_DIR}/val.jsonl")
  elif has_flag "${gate_script}" "--dir"; then
    gate_args+=(--dir "${DATA_DIR}")
  fi
  has_flag "${gate_script}" "--json-out" && gate_args+=(--json-out "${gate_report}")
  "${PY}" -u "${gate_script}" "${gate_args[@]}" | tee -a "${PIPELINE_LOG}"

  [ -f "${gate_report}" ] && atomic_copy "${gate_report}" "${DRIVE_ROOT}/v5_gate_report.json"

  # Cache validated corpus to Drive so resumes skip generation
  if [ ! -f "${drive_corpus_ok}" ]; then
    log "Caching validated Genesis v5 corpus to Drive -> ${drive_corpus_tar}"
    local tmp_tar="${WORK_DIR}/genesis_v5_${CORPUS_SCALE}.tar.gz"
    tar -czf "${tmp_tar}" -C "${DATA_DIR}" .
    atomic_copy "${tmp_tar}" "${drive_corpus_tar}"
    rm -f "${tmp_tar}"
    printf 'scale=%s\nvalidated_utc=%s\n' "${CORPUS_SCALE}" "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" > "${WORK_DIR}/corpus.validated"
    atomic_copy "${WORK_DIR}/corpus.validated" "${drive_corpus_ok}"
  fi

  log "Phase 0 complete. Disk free on /content: $(df -h /content | awk 'NR==2{print $4}')"
}

# ==============================================================================
# PHASE 1: Multi-Turn SFT with Frequent Drive Checkpointing + Merge + Q4_K_M
# ==============================================================================
start_phase1_sync_daemon() {
  local sft_out="$1"
  local sft_lora="$2"
  (
    local last_ckpt_ts
    last_ckpt_ts="$(date +%s)"
    while true; do
      sleep 300
      atomic_copy "${PIPELINE_LOG}" "${DRIVE_ROOT}/pipeline.log" || true
      atomic_copy "${STATUS_JSON}" "${DRIVE_ROOT}/status.json" || true
      local now
      now="$(date +%s)"
      if [ $(( now - last_ckpt_ts )) -ge "${CKPT_SYNC_INTERVAL_SEC}" ]; then
        last_ckpt_ts="${now}"
        if [ -d "${sft_lora}" ] && [ -n "$(ls -A "${sft_lora}" 2>/dev/null || true)" ]; then
          sync_dir_to_drive "${sft_lora}" "${DRIVE_ROOT}/sft_lora" || true
          sync_dir_to_drive "${sft_lora}" "${DRIVE_ROOT}/best_lora" || true
          archive_checkpoint_to_drive "sft" "${sft_lora}" || true
        elif [ -d "${sft_out}" ] && [ -n "$(ls -A "${sft_out}" 2>/dev/null || true)" ]; then
          archive_checkpoint_to_drive "sft" "${sft_out}" || true
        fi
      fi
    done
  ) &
  SYNC_DAEMON_PID=$!
}

phase1_sft() {
  local sft_out="${WORK_DIR}/sft"
  local sft_lora="${WORK_DIR}/sft_lora"
  local sft_merged="${WORK_DIR}/sft_merged_hf"
  local phase1_gguf="${WORK_DIR}/phase1-Q4_K_M.gguf"
  mkdir -p "${sft_out}" "${sft_lora}"

  if [ -f "${DRIVE_ROOT}/phase1_done.ok" ] && [ -f "${DRIVE_ROOT}/sft_lora/adapter_model.safetensors" ]; then
    log "=== [PHASE 1] Resuming: Phase 1 already completed on Drive; restoring sft_lora & reconstructing sft_merged_hf ==="
    sync_dir_to_drive "${DRIVE_ROOT}/sft_lora" "${sft_lora}"
    if [ ! -f "${sft_merged}/config.json" ]; then
      "${PY}" -u "${ROOT}/sft/merge_lora.py" \
        --model "${BASE_TEXT_MODEL}" \
        --lora "${sft_lora}" \
        --out "${sft_merged}"
      find "${sft_merged}" -maxdepth 1 -name 'consolidated*.safetensors' -delete 2>/dev/null || true
    fi
    if [ -f "${DRIVE_ROOT}/best-Q4_K_M.gguf" ] && [ ! -f "${phase1_gguf}" ]; then
      cp -f "${DRIVE_ROOT}/best-Q4_K_M.gguf" "${phase1_gguf}"
    fi
    write_status "PHASE1" "restored" "Restored completed Phase 1 LoRA + clean merged HF model from Drive"
    return 0
  fi

  # Restore partial SFT checkpoint from Drive if resuming after preemption
  if [ ! -f "${sft_lora}/adapter_model.safetensors" ]; then
    if [ -f "${DRIVE_ROOT}/checkpoints/ckpt.tar.gz" ]; then
      log "Restoring partial SFT ckpt.tar.gz from Drive for --resume..."
      tar -xzf "${DRIVE_ROOT}/checkpoints/ckpt.tar.gz" -C "${sft_lora}" || true
    fi
    if [ -f "${DRIVE_ROOT}/sft_lora/adapter_model.safetensors" ]; then
      log "Restoring partial sft_lora from Drive for --resume..."
      sync_dir_to_drive "${DRIVE_ROOT}/sft_lora" "${sft_lora}"
    else
      local latest_tar
      # shellcheck disable=SC2012
      latest_tar="$(ls -1t "${DRIVE_ROOT}/checkpoints"/ckpt_sft_*.tar.gz 2>/dev/null | head -n 1 || true)"
      if [ -n "${latest_tar}" ] && [ -f "${latest_tar}" ]; then
        log "Restoring partial SFT tarball from Drive: ${latest_tar}"
        tar -xzf "${latest_tar}" -C "${WORK_DIR}" || true
      fi
    fi
  fi

  local sft_rem_h
  sft_rem_h="$(remaining_hours_until "${SFT_DEADLINE_H}")"
  log "=== [PHASE 1] Genesis v5 Multi-Turn SFT (deadline=${SFT_DEADLINE_H}h, remaining=${sft_rem_h}h) ==="
  write_status "PHASE1" "training" "Running train_genesis_v5_sft.py (remaining=${sft_rem_h}h)"

  start_phase1_sync_daemon "${sft_out}" "${sft_lora}"

  local sft_script="${ROOT}/sft/train_genesis_v5_sft.py"
  local sft_args=()
  has_flag "${sft_script}" "--model" && sft_args+=(--model "${BASE_TEXT_MODEL}")
  has_flag "${sft_script}" "--train" && sft_args+=(--train "${DATA_DIR}/train.jsonl")
  has_flag "${sft_script}" "--val" && sft_args+=(--val "${DATA_DIR}/val.jsonl")
  has_flag "${sft_script}" "--data" && ! has_flag "${sft_script}" "--train" && sft_args+=(--data "${DATA_DIR}")
  if has_flag "${sft_script}" "--out-lora"; then
    sft_args+=(--out-lora "${sft_lora}")
  elif has_flag "${sft_script}" "--out-dir"; then
    sft_args+=(--out-dir "${sft_out}")
  elif has_flag "${sft_script}" "--out"; then
    sft_args+=(--out "${sft_out}")
  fi
  has_flag "${sft_script}" "--out-merged" && sft_args+=(--out-merged "${sft_merged}")
  has_flag "${sft_script}" "--profile" && sft_args+=(--profile auto)
  if has_flag "${sft_script}" "--drive-sync-dir"; then
    sft_args+=(--drive-sync-dir "${DRIVE_ROOT}/checkpoints")
  elif has_flag "${sft_script}" "--drive-dir"; then
    sft_args+=(--drive-dir "${DRIVE_ROOT}")
  elif has_flag "${sft_script}" "--drive-root"; then
    sft_args+=(--drive-root "${DRIVE_ROOT}")
  fi
  if has_flag "${sft_script}" "--save-every-mins"; then
    sft_args+=(--save-every-mins 20.0)
  elif has_flag "${sft_script}" "--save-every-min"; then
    sft_args+=(--save-every-min 20)
  elif has_flag "${sft_script}" "--ckpt-every-min"; then
    sft_args+=(--ckpt-every-min 20)
  fi
  has_flag "${sft_script}" "--eval-every-mins" && sft_args+=(--eval-every-mins 20.0)
  if has_flag "${sft_script}" "--deadline-hours"; then
    sft_args+=(--deadline-hours "${sft_rem_h}")
  elif has_flag "${sft_script}" "--max-hours"; then
    sft_args+=(--max-hours "${sft_rem_h}")
  elif has_flag "${sft_script}" "--time-budget-hours"; then
    sft_args+=(--time-budget-hours "${sft_rem_h}")
  fi
  has_flag "${sft_script}" "--resume" && sft_args+=(--resume)
  if [ "${USE_LIGER}" = "1" ] && has_flag "${sft_script}" "--liger"; then
    sft_args+=(--liger)
  fi
  if [ "${USE_BF16}" = "1" ] && has_flag "${sft_script}" "--bf16"; then
    sft_args+=(--bf16)
  fi

  log "Executing: ${PY} -u ${sft_script} ${sft_args[*]}"
  "${PY}" -u "${sft_script}" "${sft_args[@]}" 2>&1 | tee -a "${PIPELINE_LOG}"
  local sft_rc="${PIPESTATUS[0]}"
  stop_bg_pid "${SYNC_DAEMON_PID}"
  SYNC_DAEMON_PID=""

  if [ "${sft_rc}" -ne 0 ]; then
    log "FATAL: Phase 1 SFT failed with rc=${sft_rc}"
    exit "${sft_rc}"
  fi

  # Locate resulting LoRA adapter (support either sft_lora/ or sft/lora/)
  if [ ! -f "${sft_lora}/adapter_model.safetensors" ]; then
    if [ -f "${sft_out}/lora/adapter_model.safetensors" ]; then
      sync_dir_to_drive "${sft_out}/lora" "${sft_lora}"
    elif [ -f "${sft_out}/best_lora/adapter_model.safetensors" ]; then
      sync_dir_to_drive "${sft_out}/best_lora" "${sft_lora}"
    elif [ -f "${sft_out}/adapter_model.safetensors" ]; then
      sync_dir_to_drive "${sft_out}" "${sft_lora}"
    else
      log "FATAL: Phase 1 finished but no adapter_model.safetensors found in ${sft_lora} or ${sft_out}"
      exit 1
    fi
  fi

  # Ensure clean Phase 1 merged HF checkpoint exists (used as --base-model for Phase 2 RL)
  if [ ! -f "${sft_merged}/config.json" ]; then
    log "[phase1] Merging LoRA (${sft_lora}) into ${BASE_TEXT_MODEL} -> ${sft_merged}"
    "${PY}" -u "${ROOT}/sft/merge_lora.py" \
      --model "${BASE_TEXT_MODEL}" \
      --lora "${sft_lora}" \
      --out "${sft_merged}"
  fi
  find "${sft_merged}" -maxdepth 1 -name 'consolidated*.safetensors' -delete 2>/dev/null || true

  # Export Phase 1 Q4_K_M GGUF (immediately remove intermediate F16 GGUF; keep sft_merged for Phase 2)
  write_status "PHASE1" "export_gguf" "Converting Phase 1 merged HF -> F16 -> Q4_K_M"
  wait_llama_build
  local p1_f16="${WORK_DIR}/phase1_f16.gguf"
  rm -f "${p1_f16}"
  "${PY}" -u "${LLAMA_CPP}/convert_hf_to_gguf.py" \
    "${sft_merged}" \
    --outfile "${p1_f16}" \
    --outtype f16
  "${LLAMA_CPP}/build/bin/llama-quantize" \
    "${p1_f16}" \
    "${phase1_gguf}" \
    Q4_K_M
  rm -f "${p1_f16}"
  sha256sum "${phase1_gguf}" > "${phase1_gguf}.sha256"
  log "[phase1] Exported ${phase1_gguf} ($(du -h "${phase1_gguf}" | awk '{print $1}')) sha256=$(awk '{print $1}' "${phase1_gguf}.sha256")"

  write_status "PHASE1" "drive_sync" "Syncing Phase 1 LoRA and Q4_K_M GGUF to Drive"
  sync_dir_to_drive "${sft_lora}" "${DRIVE_ROOT}/sft_lora"
  sync_dir_to_drive "${sft_lora}" "${DRIVE_ROOT}/best_lora"
  atomic_copy "${phase1_gguf}" "${DRIVE_ROOT}/best-Q4_K_M.gguf"
  atomic_copy "${phase1_gguf}.sha256" "${DRIVE_ROOT}/best-Q4_K_M.gguf.sha256"
  archive_checkpoint_to_drive "phase1_final" "${sft_lora}"

  printf 'completed_utc=%s\nelapsed_h=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$(elapsed_hours)" > "${WORK_DIR}/phase1_done.ok"
  atomic_copy "${WORK_DIR}/phase1_done.ok" "${DRIVE_ROOT}/phase1_done.ok"
  log "=== [PHASE 1 COMPLETE] Synced sft_lora + best-Q4_K_M.gguf to Drive ==="
}

# ==============================================================================
# PHASE 2: Autonomous Closed-Loop RL (llama-server + Rust m2x_sim + Eval Gate)
# ==============================================================================
start_phase2_sync_daemon() {
  local rl_dir="$1"
  (
    local last_marker=""
    while true; do
      sleep 180
      atomic_copy "${PIPELINE_LOG}" "${DRIVE_ROOT}/pipeline.log" || true
      atomic_copy "${STATUS_JSON}" "${DRIVE_ROOT}/status.json" || true
      local cur_marker=""
      if [ -f "${rl_dir}/best_lora/adapter_model.safetensors" ]; then
        cur_marker="$(stat -c '%Y:%s' "${rl_dir}/best_lora/adapter_model.safetensors" 2>/dev/null || true)"
      fi
      if [ -n "${cur_marker}" ] && [ "${cur_marker}" != "${last_marker}" ]; then
        last_marker="${cur_marker}"
        sync_dir_to_drive "${rl_dir}/best_lora" "${DRIVE_ROOT}/best_lora" || true
        if [ -f "${rl_dir}/best-Q4_K_M.gguf" ]; then
          atomic_copy "${rl_dir}/best-Q4_K_M.gguf" "${DRIVE_ROOT}/best-Q4_K_M.gguf" || true
        fi
        archive_checkpoint_to_drive "rl_best" "${rl_dir}/best_lora" || true
      fi
    done
  ) &
  SYNC_DAEMON_PID=$!
}

phase2_autonomous_rl() {
  local rl_rem_h
  rl_rem_h="$(remaining_hours_until "${RL_DEADLINE_H}")"
  if awk -v r="${rl_rem_h}" 'BEGIN { exit !(r < 0.25) }'; then
    log "=== [PHASE 2] Skipping Autonomous RL (only ${rl_rem_h}h left before ${RL_DEADLINE_H}h finalize deadline) ==="
    return 0
  fi

  local rl_dir="${WORK_DIR}/autonomous_rl"
  local sft_lora="${WORK_DIR}/sft_lora"
  local sft_merged="${WORK_DIR}/sft_merged_hf"
  local phase1_gguf="${WORK_DIR}/phase1-Q4_K_M.gguf"
  mkdir -p "${rl_dir}"

  # Ensure Phase 1 merged HF model is available for Phase 2 RL
  if [ ! -f "${sft_merged}/config.json" ]; then
    log "Reconstructing ${sft_merged} from ${BASE_TEXT_MODEL} + ${sft_lora}..."
    "${PY}" -u "${ROOT}/sft/merge_lora.py" \
      --model "${BASE_TEXT_MODEL}" \
      --lora "${sft_lora}" \
      --out "${sft_merged}"
    find "${sft_merged}" -maxdepth 1 -name 'consolidated*.safetensors' -delete 2>/dev/null || true
  fi

  # Seed Phase 2 work_dir with Phase 1 GGUF if no RL best GGUF exists yet (avoids redundant quantize)
  if [ ! -f "${rl_dir}/best-Q4_K_M.gguf" ]; then
    if [ -f "${DRIVE_ROOT}/pipeline_state.json" ] && [ -f "${DRIVE_ROOT}/best-Q4_K_M.gguf" ]; then
      cp -f "${DRIVE_ROOT}/best-Q4_K_M.gguf" "${rl_dir}/best-Q4_K_M.gguf"
    elif [ -f "${phase1_gguf}" ]; then
      cp -f "${phase1_gguf}" "${rl_dir}/best-Q4_K_M.gguf"
    fi
  fi

  wait_llama_build
  log "=== [PHASE 2] Genesis v5 Autonomous RL (${RL_ROUNDS} rounds, profile=${HW_PROFILE}, budget=${rl_rem_h}h until ${RL_DEADLINE_H}h) ==="
  write_status "PHASE2" "autonomous_rl" "Running train_genesis_v5_autonomous.py (rounds=${RL_ROUNDS}, rem=${rl_rem_h}h)"

  start_phase2_sync_daemon "${rl_dir}"

  local rl_script="${ROOT}/sft/train_genesis_v5_autonomous.py"
  local rl_args=()
  if has_flag "${rl_script}" "--base-model"; then
    rl_args+=(--base-model "${sft_merged}")
  elif has_flag "${rl_script}" "--model"; then
    rl_args+=(--model "${BASE_TEXT_MODEL}")
  fi
  if has_flag "${rl_script}" "--work-dir"; then
    rl_args+=(--work-dir "${rl_dir}")
  elif has_flag "${rl_script}" "--out-dir"; then
    rl_args+=(--out-dir "${rl_dir}")
  elif has_flag "${rl_script}" "--out"; then
    rl_args+=(--out "${rl_dir}")
  fi
  if has_flag "${rl_script}" "--drive-sync-dir"; then
    rl_args+=(--drive-sync-dir "${DRIVE_ROOT}")
  elif has_flag "${rl_script}" "--drive-dir"; then
    rl_args+=(--drive-dir "${DRIVE_ROOT}")
  elif has_flag "${rl_script}" "--drive-root"; then
    rl_args+=(--drive-root "${DRIVE_ROOT}")
  fi
  has_flag "${rl_script}" "--anchor-data" && [ -f "${DATA_DIR}/train.jsonl" ] && rl_args+=(--anchor-data "${DATA_DIR}/train.jsonl")
  if has_flag "${rl_script}" "--llama-cpp-dir"; then
    rl_args+=(--llama-cpp-dir "${LLAMA_CPP}")
  elif has_flag "${rl_script}" "--llama-cpp"; then
    rl_args+=(--llama-cpp "${LLAMA_CPP}")
  fi
  has_flag "${rl_script}" "--llama-server" && rl_args+=(--llama-server "${LLAMA_CPP}/build/bin/llama-server")
  has_flag "${rl_script}" "--llama-quantize" && rl_args+=(--llama-quantize "${LLAMA_CPP}/build/bin/llama-quantize")
  has_flag "${rl_script}" "--sim-python" && rl_args+=(--sim-python "${PY}")
  has_flag "${rl_script}" "--rounds" && rl_args+=(--rounds "${RL_ROUNDS}")
  has_flag "${rl_script}" "--hardware-profile" && rl_args+=(--hardware-profile "${HW_PROFILE}")
  if has_flag "${rl_script}" "--deadline-hours"; then
    rl_args+=(--deadline-hours "${rl_rem_h}")
  elif has_flag "${rl_script}" "--max-hours"; then
    rl_args+=(--max-hours "${rl_rem_h}")
  fi
  has_flag "${rl_script}" "--resume" && rl_args+=(--resume)

  log "Executing: ${PY} -u ${rl_script} ${rl_args[*]}"
  local rl_rc=0
  "${PY}" -u "${rl_script}" "${rl_args[@]}" 2>&1 | tee -a "${PIPELINE_LOG}" || rl_rc="${PIPESTATUS[0]}"
  stop_bg_pid "${SYNC_DAEMON_PID}"
  SYNC_DAEMON_PID=""

  if [ "${rl_rc}" -ne 0 ]; then
    log "WARN: Phase 2 Autonomous RL exited with rc=${rl_rc}; proceeding to Phase 3 with best available model!"
  fi

  # Sync final RL best artifacts to Drive
  if [ -f "${rl_dir}/best_lora/adapter_model.safetensors" ]; then
    sync_dir_to_drive "${rl_dir}/best_lora" "${DRIVE_ROOT}/best_lora"
    archive_checkpoint_to_drive "rl_final" "${rl_dir}/best_lora"
  fi
  if [ -f "${rl_dir}/best-Q4_K_M.gguf" ]; then
    atomic_copy "${rl_dir}/best-Q4_K_M.gguf" "${DRIVE_ROOT}/best-Q4_K_M.gguf"
  fi
  if [ -d "${rl_dir}" ]; then
    mkdir -p "${DRIVE_ROOT}/rl_state"
    find "${rl_dir}" -maxdepth 2 -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.txt' -o -name '*.md' \) -exec cp -f {} "${DRIVE_ROOT}/rl_state/" \; 2>/dev/null || true
    sync
  fi
  log "=== [PHASE 2 COMPLETE] ==="
}

# ==============================================================================
# PHASE 3: Final Clean Merge, R0.1 Heads, Q4_K_M, Full Frozen Bench & Drive Sync
# ==============================================================================
phase3_finalize_and_bench() {
  log "=== [PHASE 3] Final Merge, R0.1 Heads, Q4_K_M Export, Frozen Bench & Final Drive Sync ==="
  write_status "PHASE3" "select_best" "Selecting best checkpoint (RL best_lora on sft_merged vs Phase 1 SFT)"

  local sft_lora="${WORK_DIR}/sft_lora"
  local sft_merged="${WORK_DIR}/sft_merged_hf"
  local rl_best_lora="${WORK_DIR}/autonomous_rl/best_lora"
  local final_merged="${WORK_DIR}/final_merged_hf"
  local final_f16="${WORK_DIR}/final_f16.gguf"
  rm -rf "${final_merged}" "${final_f16}"

  # Ensure Phase 1 merged base exists
  if [ ! -f "${sft_merged}/config.json" ]; then
    if [ ! -f "${sft_lora}/adapter_model.safetensors" ] && [ -f "${DRIVE_ROOT}/sft_lora/adapter_model.safetensors" ]; then
      sync_dir_to_drive "${DRIVE_ROOT}/sft_lora" "${sft_lora}"
    fi
    if [ -f "${sft_lora}/adapter_model.safetensors" ]; then
      "${PY}" -u "${ROOT}/sft/merge_lora.py" \
        --model "${BASE_TEXT_MODEL}" \
        --lora "${sft_lora}" \
        --out "${sft_merged}"
      find "${sft_merged}" -maxdepth 1 -name 'consolidated*.safetensors' -delete 2>/dev/null || true
    else
      log "FATAL: Neither sft_merged_hf nor sft_lora available for Phase 3!"
      exit 1
    fi
  fi

  # 3.1 Final clean merge: if Phase 2 RL accepted an improved LoRA on top of sft_merged, merge it cleanly
  write_status "PHASE3" "final_merge" "Preparing final clean merged HF checkpoint"
  if [ -f "${rl_best_lora}/adapter_model.safetensors" ]; then
    log "Merging Phase 2 RL best_lora (${rl_best_lora}) into Phase 1 merged HF (${sft_merged}) -> ${final_merged}"
    "${PY}" -u "${ROOT}/sft/merge_lora.py" \
      --model "${sft_merged}" \
      --lora "${rl_best_lora}" \
      --out "${final_merged}"
    find "${final_merged}" -maxdepth 1 -name 'consolidated*.safetensors' -delete 2>/dev/null || true
    sync_dir_to_drive "${rl_best_lora}" "${DRIVE_ROOT}/best_lora"
  else
    log "Phase 2 RL produced no accepted delta; using clean Phase 1 merged HF (${sft_merged}) as final model."
    mv "${sft_merged}" "${final_merged}"
  fi
  # Immediately drop sft_merged if distinct from final_merged to maximize free disk
  rm -rf "${sft_merged}" 2>/dev/null || true

  # 3.2 Optional M2X-R0.1 Auxiliary Heads + Action Decoder (if aux data present)
  local aux_data=""
  for cand in \
    "${DATA_DIR}/genesis_v5_aux_train.jsonl" \
    "${DATA_DIR}/aux_train.jsonl" \
    "${ROOT}/data/genesis_v2/genesis_v2_aux_train.jsonl"; do
    if [ -f "${cand}" ]; then
      aux_data="${cand}"
      break
    fi
  done

  if [ -n "${aux_data}" ] && [ -f "${ROOT}/sft/train_r01_heads_and_action_decoder.py" ]; then
    log "Training R0.1 auxiliary heads & action decoder on ${aux_data}..."
    write_status "PHASE3" "r01_heads" "Training R0.1 heads on ${aux_data}"
    if "${PY}" -u "${ROOT}/sft/train_r01_heads_and_action_decoder.py" \
      --model "${final_merged}" \
      --aux-data "${aux_data}" \
      --out-dir "${WORK_DIR}/r01_heads" \
      --epochs 10 2>&1 | tee -a "${PIPELINE_LOG}"; then
      sync_dir_to_drive "${WORK_DIR}/r01_heads" "${DRIVE_ROOT}/r01_heads"
    else
      log "WARN: R0.1 auxiliary head training failed (non-fatal); continuing final GGUF export."
    fi
  else
    log "No aux_train.jsonl present; skipping optional R0.1 auxiliary heads."
  fi

  # 3.3 Export final Q4_K_M GGUF + SHA256 + immediate disk hygiene
  write_status "PHASE3" "export_final_gguf" "Converting final merged HF -> F16 -> Q4_K_M"
  wait_llama_build
  "${PY}" -u "${LLAMA_CPP}/convert_hf_to_gguf.py" \
    "${final_merged}" \
    --outfile "${final_f16}" \
    --outtype f16
  "${LLAMA_CPP}/build/bin/llama-quantize" \
    "${final_f16}" \
    "${FINAL_GGUF}" \
    Q4_K_M

  # Disk hygiene: immediately remove large F16 GGUF and merged HF checkpoint
  rm -f "${final_f16}"
  rm -rf "${final_merged}"
  rm -f "${WORK_DIR}/phase1-Q4_K_M.gguf" 2>/dev/null || true

  sha256sum "${FINAL_GGUF}" > "${FINAL_GGUF}.sha256"
  log "Final GGUF ready: ${FINAL_GGUF} ($(du -h "${FINAL_GGUF}" | awk '{print $1}')) sha256=$(awk '{print $1}' "${FINAL_GGUF}.sha256")"

  # Sync final GGUF to Drive IMMEDIATELY before running benchmarks (crash-safe!)
  write_status "PHASE3" "sync_final_gguf" "Uploading final Q4_K_M GGUF to Google Drive"
  atomic_copy "${FINAL_GGUF}" "${DRIVE_ROOT}/full_ministral_genesis_v5-Q4_K_M.gguf"
  atomic_copy "${FINAL_GGUF}.sha256" "${DRIVE_ROOT}/full_ministral_genesis_v5-Q4_K_M.gguf.sha256"
  atomic_copy "${FINAL_GGUF}" "${DRIVE_ROOT}/best-Q4_K_M.gguf"
  if [ -f "${rl_best_lora}/adapter_model.safetensors" ]; then
    sync_dir_to_drive "${rl_best_lora}" "${DRIVE_ROOT}/best_lora"
  elif [ -f "${sft_lora}/adapter_model.safetensors" ]; then
    sync_dir_to_drive "${sft_lora}" "${DRIVE_ROOT}/best_lora"
  fi
  [ -d "${sft_lora}" ] && sync_dir_to_drive "${sft_lora}" "${DRIVE_ROOT}/sft_lora"

  # 3.4 Start llama-server & run full frozen bench + diag + causal invariance
  write_status "PHASE3" "frozen_bench" "Starting llama-server and running frozen benchmarks"
  local srv_log="${WORK_DIR}/llama_server_bench.log"
  "${LLAMA_CPP}/build/bin/llama-server" \
    -m "${FINAL_GGUF}" \
    --host 127.0.0.1 \
    --port "${LLAMA_PORT}" \
    -ngl 99 \
    -fa on \
    -c 16384 \
    -np 1 \
    --spec-type ngram-simple \
    --spec-ngram-simple-size-n 3 \
    --spec-ngram-simple-size-m 16 \
    > "${srv_log}" 2>&1 &
  LLAMA_SRV_PID=$!

  local srv_ok=0
  for _ in $(seq 1 60); do
    if curl -s -m 2 "http://127.0.0.1:${LLAMA_PORT}/health" | grep -qi "ok"; then
      srv_ok=1
      break
    fi
    kill -0 "${LLAMA_SRV_PID}" 2>/dev/null || break
    sleep 2
  done

  if [ "${srv_ok}" = "1" ]; then
    export M2X_LLAMA_URL="http://127.0.0.1:${LLAMA_PORT}"
    log "llama-server healthy on ${M2X_LLAMA_URL}; running frozen bench (tasks,reflex,pro)..."
    "${PY}" -u "${ROOT}/bench/run.py" \
      --brain m2x \
      --suites tasks,reflex,pro \
      --judge no \
      --tag genesis_v5 2>&1 | tee -a "${PIPELINE_LOG}" || log "WARN: bench/run.py exited non-zero"

    log "Running diagnostic suite (bench/diag.py)..."
    "${PY}" -u "${ROOT}/bench/diag.py" \
      --brain m2x \
      --tag genesis_v5 2>&1 | tee -a "${PIPELINE_LOG}" || log "WARN: bench/diag.py exited non-zero"

    local causal_eval=""
    for cf in \
      "${DATA_DIR}/eval_causal_invariance.jsonl" \
      "${DATA_DIR}/genesis_v5_eval_causal_invariance.jsonl" \
      "${ROOT}/data/genesis_v2/genesis_v2_eval_causal_invariance.jsonl"; do
      if [ -f "${cf}" ]; then
        causal_eval="${cf}"
        break
      fi
    done
    if [ -n "${causal_eval}" ] && [ -f "${ROOT}/bench/eval_causal_invariance.py" ]; then
      log "Running causal invariance eval on ${causal_eval}..."
      "${PY}" -u "${ROOT}/bench/eval_causal_invariance.py" \
        --url "${M2X_LLAMA_URL}" \
        --eval-file "${causal_eval}" \
        | tee "${ROOT}/results/bench_genesis_v5_causal_invariance.json" | tee -a "${PIPELINE_LOG}" \
        || log "WARN: eval_causal_invariance.py exited non-zero"
    fi
  else
    log "WARN: llama-server failed to start for final bench; tail of ${srv_log}:"
    tail -n 25 "${srv_log}" | tee -a "${PIPELINE_LOG}" || true
  fi

  stop_bg_pid "${LLAMA_SRV_PID}"
  LLAMA_SRV_PID=""

  # 3.5 Sync ALL benchmark reports & logs to Drive
  write_status "PHASE3" "final_drive_sync" "Syncing all final artifacts and writing DONE.manifest.json"
  for f in "${ROOT}"/results/bench_genesis_v5*.txt \
           "${ROOT}"/results/bench_genesis_v5*.jsonl \
           "${ROOT}"/results/bench_genesis_v5*.json \
           "${ROOT}"/results/diag_genesis_v5*.md \
           "${ROOT}"/results/diag_genesis_v5*.jsonl; do
    if [ -f "${f}" ]; then
      atomic_copy "${f}" "${DRIVE_ROOT}/$(basename "${f}")"
      atomic_copy "${f}" "${DRIVE_ROOT}/bench/$(basename "${f}")"
    fi
  done
  atomic_copy "${PIPELINE_LOG}" "${DRIVE_ROOT}/pipeline.log"

  # 3.6 Build DONE.manifest.json with SHA256 hashes of all final Drive artifacts
  "${PY}" - "${DRIVE_ROOT}" "${GPU_NAME}" "${VRAM_GB}" "${CC_RAW}" "${CORPUS_SCALE}" "$(elapsed_hours)" <<'PYEOF'
import datetime, hashlib, json, os, sys
from pathlib import Path

drive_root = Path(sys.argv[1])
gpu_name, vram_gb, cc_raw, scale, elapsed_h = sys.argv[2:7]

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

artifacts = {}
target_files = [
    "full_ministral_genesis_v5-Q4_K_M.gguf",
    "best-Q4_K_M.gguf",
    "bench_genesis_v5.txt",
    "bench_genesis_v5.jsonl",
    "bench_genesis_v5_causal_invariance.json",
    "diag_genesis_v5.md",
    "v5_gate_report.json",
    "status.json",
    "pipeline.log",
    "sft_lora/adapter_model.safetensors",
    "best_lora/adapter_model.safetensors",
    "r01_heads/m2x_heads_r01.json",
    "r01_heads/m2x_r01_pack.pt",
]
for rel in target_files:
    p = drive_root / rel
    if p.is_file():
        artifacts[rel] = {
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }

bench_summary = ""
bt = drive_root / "bench_genesis_v5.txt"
if bt.is_file():
    bench_summary = bt.read_text(encoding="utf-8", errors="replace").strip()

manifest = {
    "pipeline": "M2X_GENESIS_v5_24H",
    "completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "elapsed_hours": float(elapsed_h),
    "gpu": {"name": gpu_name, "vram_gb": int(float(vram_gb)), "compute_cap": cc_raw},
    "corpus_scale": scale,
    "drive_root": str(drive_root),
    "artifacts": artifacts,
    "bench_summary": bench_summary,
}
tmp = drive_root / "DONE.manifest.json.tmp"
dst = drive_root / "DONE.manifest.json"
tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
os.replace(tmp, dst)
print(f"[manifest] Wrote {dst} with {len(artifacts)} verified artifacts")
PYEOF

  atomic_copy "${DRIVE_ROOT}/DONE.manifest.json" "${WORK_DIR}/DONE.manifest.json"
  write_status "DONE" "completed" "All phases complete and synced to Drive"

  # Flush filesystem & write DONE sentinel (triggers Jupyter keep-alive auto-unassign!)
  sync
  printf 'DONE %s elapsed=%sh\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$(elapsed_hours)" > "${WORK_DIR}/DONE"
  atomic_copy "${WORK_DIR}/DONE" "${DRIVE_ROOT}/DONE"
  sync
  log "======================================================================"
  log "M2X GENESIS v5 — ALL PHASES COMPLETE! DONE sentinel written to Drive."
  log "Artifacts: ${DRIVE_ROOT}"
  log "======================================================================"
}

# ==============================================================================
# Main Execution
# ==============================================================================
detect_gpu_and_budget
phase0_setup
phase1_sft
phase2_autonomous_rl
phase3_finalize_and_bench
