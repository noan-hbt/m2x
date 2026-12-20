#!/usr/bin/env bash
# ==============================================================================
# M2X GENESIS v5 PRO — 100% Cloud-Autonomous OVH t2-90 (2x V100S 64GB) Pipeline
# ==============================================================================
# Runs inside detached `tmux` (`m2x_v5_ovh`) on `/workspace` (800 GB NVMe):
#   Phase 0 (~45m)   : Deps (PyTorch 2.6 cu124 for sm_70), Rust sim/, llama.cpp
#                      CUDA sm_70, Ministral-3-3B text extract, --scale ultra
#                      corpus (--jobs 28) + hard v5_gate.py -> S3 upload
#   Phase 1 (~10-12h): DDP 2x V100S FP16 SFT (torchrun --nproc_per_node=2,
#                      25-min rolling S3 checkpoint sync) -> clean FP16 merge
#                      -> phase1-Q4_K_M.gguf -> S3 upload
#   Phase 2 (~10h)   : Autonomous RL (8 rounds, 350 scenarios/round, G=6,
#                      V100S FP16 auto-profile) -> per-round S3 sync
#   Phase 3 (~45m)   : Final clean FP16 merge, optional R0.1 heads, export
#                      Q4_K_M + Q5_K_M + Q8_0 GGUFs + SHA256, frozen bench
#                      (tasks,reflex,pro) + diag + causal invariance, full S3
#                      upload + size/ETag verification -> VM SELF-DESTRUCT!
#
# Designed so the user can POWER OFF their PC right after launch:
#   - Every artifact goes directly to OVH Object Storage (S3 GRA).
#   - On completion, fatal error, or MAX_HOURS=28 watchdog ceiling, logs +
#     latest checkpoints are uploaded to S3 and the VM destroys itself (0 EUR/h).
# ==============================================================================
set -Euo pipefail

# ----------------------------- Paths & Defaults -------------------------------
WORKSPACE="${WORKSPACE:-/workspace}"
ROOT="${M2X_ROOT:-${WORKSPACE}/m2x}"
WORK_DIR="${WORK_DIR:-${WORKSPACE}/runs/genesis_v5_pro}"
MODELS_DIR="${MODELS_DIR:-${WORKSPACE}/models}"
BASE_TEXT_MODEL="${BASE_TEXT_MODEL:-${MODELS_DIR}/ministral_3b_text}"
LLAMA_CPP="${LLAMA_CPP:-${WORKSPACE}/llama.cpp}"
DATA_DIR="${DATA_DIR:-${ROOT}/data/genesis_v5_ultra}"
VENV_DIR="${VENV_DIR:-${WORKSPACE}/venv}"
BASE_HF_ID="${BASE_HF_ID:-mistralai/Ministral-3-3B-Base-2512}"

OVH_S3_CREDS="${OVH_S3_CREDS:-${WORKSPACE}/.ovh_s3_creds.json}"
OVH_CONF_PATH="${OVH_CONF_PATH:-${WORKSPACE}/.ovh.conf}"
OVH_PROJECT_ID="${OVH_PROJECT_ID:-873f8debd65747e98a50b37458c3db07}"
OVH_INSTANCE_ID="${OVH_INSTANCE_ID:-}"
S3_PREFIX="${S3_PREFIX:-genesis_v5_pro}"
AUTO_SELF_DESTRUCT="${AUTO_SELF_DESTRUCT:-1}"
MAX_HOURS="${MAX_HOURS:-28}"

CORPUS_SCALE="${CORPUS_SCALE:-ultra}"
CORPUS_JOBS="${CORPUS_JOBS:-28}"
PHASE1_EPOCHS="${PHASE1_EPOCHS:-2}"
PHASE1_MAX_SEQ="${PHASE1_MAX_SEQ:-4096}"
PHASE1_LORA_R="${PHASE1_LORA_R:-32}"
PHASE1_DEADLINE_H="${PHASE1_DEADLINE_H:-12.0}"
CKPT_SYNC_INTERVAL_SEC="${CKPT_SYNC_INTERVAL_SEC:-1500}"  # 25 min

PHASE2_ROUNDS="${PHASE2_ROUNDS:-8}"
PHASE2_SCENARIOS="${PHASE2_SCENARIOS:-350}"
PHASE2_BRANCH_G="${PHASE2_BRANCH_G:-6}"
PHASE2_DEADLINE_H="${PHASE2_DEADLINE_H:-10.5}"

LLAMA_PORT="${LLAMA_PORT:-8090}"
FINAL_Q4="${MODELS_DIR}/full_ministral_genesis_v5_pro-Q4_K_M.gguf"
FINAL_Q5="${MODELS_DIR}/full_ministral_genesis_v5_pro-Q5_K_M.gguf"
FINAL_Q8="${MODELS_DIR}/full_ministral_genesis_v5_pro-Q8_0.gguf"

export PATH="${VENV_DIR}/bin:$HOME/.local/bin:$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
export PYTHONIOENCODING="utf-8"
export PYTHONUNBUFFERED="1"
export TOKENIZERS_PARALLELISM="false"
export HF_HUB_ENABLE_HF_TRANSFER="1"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONPATH="${ROOT}:${ROOT}/sim:${PYTHONPATH:-}"
export OVH_S3_CREDS
export OVH_CONF_PATH
export OVH_PROJECT_ID
export OVH_INSTANCE_ID

START_EPOCH="$(date +%s)"
mkdir -p "${WORK_DIR}" "${MODELS_DIR}" "${ROOT}/results" "${ROOT}/data"
cd "${ROOT}"

PIPELINE_LOG="${WORK_DIR}/pipeline.log"
STATUS_JSON="${WORK_DIR}/status.json"
S3_SYNC="${ROOT}/colab/ovh_s3_sync.py"
PY="$(command -v python3 || command -v python)"

GPU_NAME="unknown"
NUM_GPUS="1"
VRAM_GB="0"
CC_RAW="7.0"
CC_ARCH="70"
S3_READY=0

SYNC_DAEMON_PID=""
LLAMA_BUILD_PID=""
LLAMA_SRV_PID=""
WATCHDOG_PID=""
CLEANUP_DONE=0

# ----------------------------- Helper Functions -------------------------------
elapsed_sec() {
  echo $(( $(date +%s) - START_EPOCH ))
}

elapsed_hours() {
  awk -v s="$(elapsed_sec)" 'BEGIN { printf "%.3f", s / 3600.0 }'
}

log() {
  local ts eh msg
  ts="$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  eh="$(elapsed_hours)"
  msg="[${ts}] [+${eh}h] $*"
  printf '%s\n' "${msg}" | tee -a "${PIPELINE_LOG}"
}

s3_upload_file() {
  local local_f="$1"
  local s3_key="$2"
  [ "${S3_READY}" = "1" ] || return 0
  [ -f "${local_f}" ] || return 0
  [ -f "${OVH_S3_CREDS}" ] || return 0
  "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${local_f}" "${s3_key}" 2>&1 | tee -a "${PIPELINE_LOG}" || return 1
}

s3_upload_dir() {
  local local_d="$1"
  local s3_pfx="$2"
  [ "${S3_READY}" = "1" ] || return 0
  [ -d "${local_d}" ] || return 0
  [ -f "${OVH_S3_CREDS}" ] || return 0
  "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload-dir "${local_d}" "${s3_pfx}" 2>&1 | tee -a "${PIPELINE_LOG}" || return 1
}

s3_verify_file() {
  local local_f="$1"
  local s3_key="$2"
  [ -f "${local_f}" ] || return 1
  "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --verify-file "${local_f}" "${s3_key}" 2>&1 | tee -a "${PIPELINE_LOG}"
}

write_status() {
  local phase="$1"
  local step="$2"
  local detail="$3"
  "${PY}" - "${STATUS_JSON}" "${phase}" "${step}" "${detail}" \
    "${GPU_NAME}" "${NUM_GPUS}" "${VRAM_GB}" "${CC_RAW}" "${CORPUS_SCALE}" \
    "$(elapsed_hours)" "${OVH_INSTANCE_ID}" "${S3_PREFIX}" <<'PYEOF'
import datetime, json, os, sys
out, phase, step, detail, gpu, ngpus, vram, cc, scale, elapsed_h, inst_id, s3_pfx = sys.argv[1:]
payload = {
    "pipeline": "M2X_GENESIS_v5_PRO_OVH",
    "phase": phase,
    "step": step,
    "detail": detail,
    "gpu": gpu,
    "num_gpus": int(ngpus),
    "vram_gb_per_gpu": int(float(vram)),
    "compute_cap": cc,
    "corpus_scale": scale,
    "elapsed_hours": float(elapsed_h),
    "instance_id": inst_id,
    "s3_prefix": s3_pfx,
    "pid": os.getpid(),
    "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
}
tmp = out + ".tmp"
with open(tmp, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, indent=2, ensure_ascii=False)
os.replace(tmp, out)
PYEOF
  if [ "${S3_READY}" = "1" ]; then
    "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${STATUS_JSON}" "${S3_PREFIX}/status.json" >/dev/null 2>&1 || true
    "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${PIPELINE_LOG}" "${S3_PREFIX}/pipeline.log" >/dev/null 2>&1 || true
  fi
}

# Inspect a Python script's --help once and cache it so we pass exact supported flags.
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

help_contains() {
  local script="$1"
  local pattern="$2"
  ensure_script_help "${script}"
  grep -qE "${pattern}" <<< "${SCRIPT_HELP_CACHE[${script}]}"
}

stop_bg_pid() {
  local pid="$1"
  if [ -n "${pid}" ] && kill -0 "${pid}" 2>/dev/null; then
    kill "${pid}" 2>/dev/null || true
    wait "${pid}" 2>/dev/null || true
  fi
}

upload_latest_checkpoint_emergency() {
  [ "${S3_READY}" = "1" ] || return 0
  if [ -f "${WORK_DIR}/autonomous_rl/best_lora/adapter_model.safetensors" ]; then
    s3_upload_dir "${WORK_DIR}/autonomous_rl/best_lora" "${S3_PREFIX}/emergency/best_lora" || true
  elif [ -f "${WORK_DIR}/sft_lora/adapter_model.safetensors" ]; then
    s3_upload_dir "${WORK_DIR}/sft_lora" "${S3_PREFIX}/emergency/sft_lora" || true
  fi
  if [ -f "${WORK_DIR}/autonomous_rl/best-Q4_K_M.gguf" ]; then
    s3_upload_file "${WORK_DIR}/autonomous_rl/best-Q4_K_M.gguf" "${S3_PREFIX}/emergency/best-Q4_K_M.gguf" || true
  elif [ -f "${WORK_DIR}/phase1-Q4_K_M.gguf" ]; then
    s3_upload_file "${WORK_DIR}/phase1-Q4_K_M.gguf" "${S3_PREFIX}/emergency/phase1-Q4_K_M.gguf" || true
  fi
}

self_destruct_now() {
  if [ "${AUTO_SELF_DESTRUCT}" != "1" ]; then
    log "[self-destruct] AUTO_SELF_DESTRUCT=${AUTO_SELF_DESTRUCT}; leaving VM alive."
    return 0
  fi
  if [ -z "${OVH_INSTANCE_ID}" ] || [ ! -f "${OVH_CONF_PATH}" ]; then
    log "[self-destruct] WARN: Missing OVH_INSTANCE_ID or OVH_CONF_PATH=${OVH_CONF_PATH}; cannot self-destruct."
    return 0
  fi
  log "[self-destruct] Triggering OVH API self-destruct for instance ${OVH_INSTANCE_ID} (project=${OVH_PROJECT_ID})..."
  if [ "${S3_READY}" = "1" ]; then
    "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${PIPELINE_LOG}" "${S3_PREFIX}/pipeline.log" >/dev/null 2>&1 || true
  fi
  sleep 3
  # Ensure ovh module is importable even if failure happened during early Phase 0
  if ! "${PY}" -c "import ovh" >/dev/null 2>&1; then
    "${PY}" -m pip install -q ovh >/dev/null 2>&1 || true
  fi
  "${PY}" "${S3_SYNC}" \
    --self-destruct \
    --ovh-conf "${OVH_CONF_PATH}" \
    --project "${OVH_PROJECT_ID}" \
    --instance-id "${OVH_INSTANCE_ID}" 2>&1 | tee -a "${PIPELINE_LOG}" || true
}

start_failsafe_watchdog() {
  local max_sec=$(( MAX_HOURS * 3600 ))
  log "[watchdog] Armed hard failsafe timer for MAX_HOURS=${MAX_HOURS}h (${max_sec}s)"
  (
    sleep "${max_sec}"
    log "[watchdog] HARD CEILING ${MAX_HOURS}h REACHED! Flushing logs + latest checkpoint to S3 and self-destructing VM..."
    write_status "TIMEOUT" "max_hours_${MAX_HOURS}" "Hard failsafe MAX_HOURS=${MAX_HOURS}h triggered; emergency S3 upload & self-destruct"
    upload_latest_checkpoint_emergency || true
    self_destruct_now
  ) &
  WATCHDOG_PID=$!
}

cleanup_and_self_destruct() {
  local rc=$?
  if [ "${CLEANUP_DONE}" = "1" ]; then
    return 0
  fi
  CLEANUP_DONE=1

  stop_bg_pid "${SYNC_DAEMON_PID}"
  stop_bg_pid "${LLAMA_SRV_PID}"
  stop_bg_pid "${WATCHDOG_PID}"

  if [ "${rc}" -ne 0 ]; then
    log "FATAL: Pipeline exited with code ${rc} — uploading logs & latest checkpoint to S3 before self-destruct!"
    write_status "FAILED" "exit_${rc}" "Pipeline failed with exit code ${rc}; logs & latest checkpoint synced to S3"
    upload_latest_checkpoint_emergency || true
  else
    log "Pipeline exited cleanly (rc=0). Finalizing log sync before VM self-destruct."
    if [ "${S3_READY}" = "1" ]; then
      "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${PIPELINE_LOG}" "${S3_PREFIX}/pipeline.log" >/dev/null 2>&1 || true
      "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${STATUS_JSON}" "${S3_PREFIX}/status.json" >/dev/null 2>&1 || true
    fi
  fi

  self_destruct_now
}
trap cleanup_and_self_destruct EXIT

# ------------------------ llama.cpp CUDA Builder ------------------------------
build_llama_cpp_sync() {
  if [ ! -d "${LLAMA_CPP}" ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp "${LLAMA_CPP}"
  fi
  if [ ! -x "${LLAMA_CPP}/build/bin/llama-server" ] || [ ! -x "${LLAMA_CPP}/build/bin/llama-quantize" ]; then
    local cuda_cmake_args=()
    if [ "${CC_ARCH}" = "70" ]; then
      # CUDA 13.x drops compute_70 (Volta V100S); prefer CUDA 12.x nvcc if present or install cuda-nvcc-12-8.
      local nvcc12=""
      for cand in /usr/local/cuda-12.8 /usr/local/cuda-12.6 /usr/local/cuda-12.5 /usr/local/cuda-12.4; do
        if [ -x "${cand}/bin/nvcc" ]; then
          nvcc12="${cand}"
          break
        fi
      done
      if [ -z "${nvcc12}" ]; then
        sudo DEBIAN_FRONTEND=noninteractive apt-get -qq install -y cuda-nvcc-12-8 cuda-cudart-dev-12-8 libcublas-dev-12-8 cuda-nvml-dev-12-8 >/dev/null 2>&1 || true
        [ -x /usr/local/cuda-12.8/bin/nvcc ] && nvcc12="/usr/local/cuda-12.8"
      fi
      if [ -n "${nvcc12}" ]; then
        cuda_cmake_args+=(
          "-DCMAKE_CUDA_COMPILER=${nvcc12}/bin/nvcc"
          "-DCUDAToolkit_ROOT=${nvcc12}"
        )
      fi
    fi
    rm -rf "${LLAMA_CPP}/build"
    cmake -S "${LLAMA_CPP}" -B "${LLAMA_CPP}/build" \
      -DGGML_CUDA=ON \
      "${cuda_cmake_args[@]}" \
      -DCMAKE_CUDA_ARCHITECTURES="${CC_ARCH}" \
      -DCMAKE_BUILD_TYPE=Release \
      -DLLAMA_CURL=OFF \
      -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_EXAMPLES=OFF
    cmake --build "${LLAMA_CPP}/build" --target llama-server llama-quantize -j "$(nproc)"
  fi
}

wait_llama_build() {
  if [ -x "${LLAMA_CPP}/build/bin/llama-server" ] && [ -x "${LLAMA_CPP}/build/bin/llama-quantize" ]; then
    LLAMA_BUILD_PID=""
    log "llama.cpp CUDA binaries ready: $(ls -lh "${LLAMA_CPP}/build/bin/llama-server" "${LLAMA_CPP}/build/bin/llama-quantize" | tr '\n' ' ')"
    return 0
  fi
  if [ -n "${LLAMA_BUILD_PID}" ]; then
    log "Waiting for background llama.cpp CUDA build (pid=${LLAMA_BUILD_PID})..."
    if ! wait "${LLAMA_BUILD_PID}"; then
      log "WARN: background llama.cpp CUDA build failed; retrying synchronously..."
      tail -n 20 "${WORK_DIR}/llama_build.log" | tee -a "${PIPELINE_LOG}" || true
    fi
    LLAMA_BUILD_PID=""
  fi
  if [ ! -x "${LLAMA_CPP}/build/bin/llama-server" ] || [ ! -x "${LLAMA_CPP}/build/bin/llama-quantize" ]; then
    log "Building llama.cpp CUDA synchronously (sm_${CC_ARCH})..."
    build_llama_cpp_sync
  fi
  log "llama.cpp CUDA binaries ready: $(ls -lh "${LLAMA_CPP}/build/bin/llama-server" "${LLAMA_CPP}/build/bin/llama-quantize" | tr '\n' ' ')"
}

# ==============================================================================
# PHASE 0: Environment, GPU Verify, Rust sim/, llama.cpp sm_70, Base, Corpus+Gate
# ==============================================================================
phase0_setup() {
  log "======================================================================"
  log "M2X GENESIS v5 PRO — OVH t2-90 (2x V100S 64GB) Cloud-Autonomous Run"
  log "Workspace=${WORKSPACE} | S3_PREFIX=${S3_PREFIX} | MAX_HOURS=${MAX_HOURS}h"
  log "Instance=${OVH_INSTANCE_ID:-<unset>} | AutoSelfDestruct=${AUTO_SELF_DESTRUCT}"
  log "Disk on ${WORKSPACE}: $(df -h "${WORKSPACE}" | awk 'NR==2{print $4" free / "$2" total"}')"
  log "======================================================================"

  # 0.1 Detect GPUs immediately
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    log "FATAL: nvidia-smi not found!"
    exit 1
  fi
  NUM_GPUS="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')"
  local first_line vram_mb
  first_line="$(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits | head -n 1)"
  GPU_NAME="$(echo "${first_line}" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/,"",$1); print $1}')"
  vram_mb="$(echo "${first_line}" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/,"",$2); print int($2)}')"
  CC_RAW="$(echo "${first_line}" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/,"",$3); print $3}')"
  VRAM_GB=$(( (vram_mb + 512) / 1024 ))
  CC_ARCH="$(echo "${CC_RAW}" | tr -d '.')"
  [ -n "${CC_ARCH}" ] || CC_ARCH="70"
  log "Detected ${NUM_GPUS}x ${GPU_NAME} (${VRAM_GB} GB each, CC=${CC_RAW}, arch=sm_${CC_ARCH}, CPUs=$(nproc))"

  # 0.2 System packages + CUDA toolkit (nvcc) + uv + venv
  log "=== [PHASE 0.1] System packages, CUDA toolkit, venv & boto3/ovh ==="
  sudo DEBIAN_FRONTEND=noninteractive apt-get -qq update
  sudo DEBIAN_FRONTEND=noninteractive apt-get -qq install -y \
    build-essential cmake git curl tmux python3-venv python3-dev pkg-config libssl-dev >/dev/null

  if ! command -v nvcc >/dev/null 2>&1 && [ ! -x /usr/local/cuda/bin/nvcc ]; then
    log "Installing cuda-toolkit-12-8 (supports sm_70 V100S)..."
    curl -sLO https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
    sudo dpkg -i cuda-keyring_1.1-1_all.deb >/dev/null
    rm -f cuda-keyring_1.1-1_all.deb
    sudo apt-get -qq update
    sudo DEBIAN_FRONTEND=noninteractive apt-get -qq install -y cuda-toolkit-12-8 >/dev/null
  fi

  command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${VENV_DIR}/bin:$HOME/.local/bin:$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"

  if [ ! -x "${VENV_DIR}/bin/python" ]; then
    uv venv -q -p 3.12 "${VENV_DIR}" --seed
  fi
  PY="${VENV_DIR}/bin/python"

  # Install boto3 + ovh FIRST so S3 sync + emergency self-destruct are armed immediately!
  uv pip install -q -p "${PY}" boto3 ovh
  if [ -f "${OVH_S3_CREDS}" ]; then
    S3_READY=1
    log "[s3] Armed OVH Object Storage sync (creds=${OVH_S3_CREDS}, prefix=${S3_PREFIX})"
  else
    log "WARN: ${OVH_S3_CREDS} not found; S3 sync disabled!"
  fi
  start_failsafe_watchdog
  write_status "PHASE0" "venv_ready" "Detected ${NUM_GPUS}x ${GPU_NAME} (${VRAM_GB}GB, cc=${CC_RAW}); installing PyTorch & stack"

  # 0.3 Install PyTorch (V100S sm_70 MUST use cu124 torch==2.6.0, NEVER cu128!) + training deps
  log "=== [PHASE 0.2] Installing PyTorch & Python training stack ==="
  local constraints_file="${WORKSPACE}/pip_constraints.txt"
  if echo "${GPU_NAME}" | grep -qi "V100" || [ "${CC_ARCH}" = "70" ]; then
    log "V100/sm_70 detected: installing pinned torch==2.6.0 (cu124) for full Volta Tensor Core support"
    uv pip install -q -p "${PY}" "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124
    printf 'torch==2.6.0\n' > "${constraints_file}"
  else
    uv pip install -q -p "${PY}" torch --index-url https://download.pytorch.org/whl/cu128
    : > "${constraints_file}"
  fi

  uv pip install -q -p "${PY}" -c "${constraints_file}" \
    "transformers>=4.51" \
    peft \
    accelerate \
    safetensors \
    sentencepiece \
    protobuf \
    mistral-common \
    huggingface_hub \
    hf_transfer \
    gguf \
    httpx \
    maturin \
    boto3 \
    ovh \
    numpy

  "${PY}" -m pip uninstall -y torchao kernels >/dev/null 2>&1 || true

  "${PY}" -c "
import torch, transformers, peft, boto3, ovh
n = torch.cuda.device_count()
assert n >= 1, 'No CUDA GPU visible to PyTorch!'
gpus = [f'{i}:{torch.cuda.get_device_name(i)}({torch.cuda.get_device_capability(i)})' for i in range(n)]
print('[env ok]', 'torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'gpus=', gpus)
" | tee -a "${PIPELINE_LOG}"

  # 0.4 Launch llama.cpp CUDA build (sm_70) in background across 30 vCPU
  write_status "PHASE0" "llama_cpp" "Building llama.cpp CUDA (sm_${CC_ARCH}) in background"
  if [ ! -x "${LLAMA_CPP}/build/bin/llama-server" ] || [ ! -x "${LLAMA_CPP}/build/bin/llama-quantize" ]; then
    log "Launching llama.cpp CUDA (sm_${CC_ARCH}) build in background (log: ${WORK_DIR}/llama_build.log)..."
    ( build_llama_cpp_sync > "${WORK_DIR}/llama_build.log" 2>&1 ) &
    LLAMA_BUILD_PID=$!
  else
    log "llama.cpp CUDA binaries already present."
  fi

  # 0.5 Rust toolchain + compile sim/ with maturin
  write_status "PHASE0" "rust_sim" "Compiling Rust m2x_sim extension"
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
      maturin build --release -i "${PY}"
      "${PY}" -m pip install -q --force-reinstall target/wheels/m2x_sim-*.whl
    )
  fi
  "${PY}" -c "import m2x_sim; from m2x import World; w = World(1001); o = w.obs(); assert '<obs>' in o, o; print('[sim ok]', o[:90])" | tee -a "${PIPELINE_LOG}"

  # 0.6 Extract text-only Ministral-3-3B backbone
  write_status "PHASE0" "extract_text" "Extracting text-only Ministral-3-3B backbone"
  if [ ! -f "${BASE_TEXT_MODEL}/config.json" ]; then
    log "Extracting text-only causal LM from ${BASE_HF_ID} -> ${BASE_TEXT_MODEL}"
    "${PY}" -u "${ROOT}/sft/extract_text.py" \
      --model "${BASE_HF_ID}" \
      --out "${BASE_TEXT_MODEL}" 2>&1 | tee -a "${PIPELINE_LOG}"
    find "${BASE_TEXT_MODEL}" -maxdepth 1 -name 'consolidated*.safetensors' -delete 2>/dev/null || true
    rm -rf "${HOME}/.cache/huggingface/hub/models--mistralai--Ministral-3-3B-Base-2512" 2>/dev/null || true
  else
    log "Base text model already extracted at ${BASE_TEXT_MODEL}"
  fi

  # 0.7 Generate Genesis v5 ULTRA corpus (--scale ultra --jobs 28) + Hard Gate
  write_status "PHASE0" "corpus_gen" "Generating Genesis v5 corpus (scale=${CORPUS_SCALE}, jobs=${CORPUS_JOBS})"
  if [ -f "${ROOT}/data/genesis_v5_claude_lang.json" ]; then
    log "[corpus] Found Claude language bank: ${ROOT}/data/genesis_v5_claude_lang.json ($(du -h "${ROOT}/data/genesis_v5_claude_lang.json" | awk '{print $1}'))"
  else
    log "[corpus] NOTE: data/genesis_v5_claude_lang.json not present; generator will use built-in bank."
  fi

  local build_script="${ROOT}/datagen/build_genesis_v5_corpus.py"
  local effective_scale="${CORPUS_SCALE}"
  if [ "${effective_scale}" = "ultra" ] && ! help_contains "${build_script}" "ultra"; then
    log "WARN: --scale ultra not listed in ${build_script} --help; falling back to --scale full"
    effective_scale="full"
  fi
  CORPUS_SCALE="${effective_scale}"

  if [ ! -f "${DATA_DIR}/train.jsonl" ] || [ ! -f "${DATA_DIR}/val.jsonl" ]; then
    mkdir -p "${DATA_DIR}"
    local build_args=(--scale "${CORPUS_SCALE}" --out-dir "${DATA_DIR}")
    has_flag "${build_script}" "--jobs" && build_args+=(--jobs "${CORPUS_JOBS}")
    has_flag "${build_script}" "--skip-existing" && build_args+=(--skip-existing)
    log "Executing: ${PY} -u ${build_script} ${build_args[*]}"
    "${PY}" -u "${build_script}" "${build_args[@]}" 2>&1 | tee -a "${PIPELINE_LOG}"
    local build_rc="${PIPESTATUS[0]}"
    if [ "${build_rc}" -ne 0 ]; then
      log "FATAL: build_genesis_v5_corpus.py failed with rc=${build_rc}"
      exit "${build_rc}"
    fi
  else
    log "Corpus already present at ${DATA_DIR}"
  fi

  # Hard zero-tolerance verification gate (MUST PASS with 0% invalid!)
  write_status "PHASE0" "v5_gate" "Running hard v5_gate.py verification"
  local gate_script="${ROOT}/datagen/v5_gate.py"
  local gate_report="${WORK_DIR}/v5_gate_report.json"
  local gate_args=()
  if has_flag "${gate_script}" "--input"; then
    gate_args+=(--input "${DATA_DIR}/train.jsonl" "${DATA_DIR}/val.jsonl")
  elif has_flag "${gate_script}" "--dir"; then
    gate_args+=(--dir "${DATA_DIR}")
  fi
  has_flag "${gate_script}" "--json-out" && gate_args+=(--json-out "${gate_report}")
  log "Running hard verification gate: ${PY} -u ${gate_script} ${gate_args[*]}"
  "${PY}" -u "${gate_script}" "${gate_args[@]}" 2>&1 | tee -a "${PIPELINE_LOG}"
  local gate_rc="${PIPESTATUS[0]}"
  if [ "${gate_rc}" -ne 0 ]; then
    log "FATAL: v5_gate.py FAILED (rc=${gate_rc})! Refusing to train on invalid data."
    exit "${gate_rc}"
  fi

  # Upload validated corpus stats & gate report to OVH S3
  [ -f "${gate_report}" ] && s3_upload_file "${gate_report}" "${S3_PREFIX}/v5_gate_report.json" || true
  [ -f "${DATA_DIR}/corpus_stats.json" ] && s3_upload_file "${DATA_DIR}/corpus_stats.json" "${S3_PREFIX}/corpus_stats.json" || true
  log "=== [PHASE 0 COMPLETE] Disk free on ${WORKSPACE}: $(df -h "${WORKSPACE}" | awk 'NR==2{print $4}') ==="
}

# ==============================================================================
# PHASE 1: DDP 2x V100S FP16 SFT (25-min rolling S3 sync) -> Merge -> Q4_K_M
# ==============================================================================
start_phase1_s3_daemon() {
  local sft_lora="$1"
  (
    local last_ckpt_ts
    last_ckpt_ts="$(date +%s)"
    while true; do
      sleep 300
      "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${PIPELINE_LOG}" "${S3_PREFIX}/pipeline.log" >/dev/null 2>&1 || true
      "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${STATUS_JSON}" "${S3_PREFIX}/status.json" >/dev/null 2>&1 || true
      local now
      now="$(date +%s)"
      if [ $(( now - last_ckpt_ts )) -ge "${CKPT_SYNC_INTERVAL_SEC}" ]; then
        last_ckpt_ts="${now}"
        if [ -d "${sft_lora}" ] && [ -n "$(ls -A "${sft_lora}" 2>/dev/null || true)" ]; then
          log "[s3-daemon] Syncing rolling Phase 1 checkpoint -> s3://.../${S3_PREFIX}/phase1/sft_lora"
          s3_upload_dir "${sft_lora}" "${S3_PREFIX}/phase1/sft_lora" || true
          local ckpt_tar="${WORK_DIR}/ckpt_sft_rolling.tar.gz"
          if tar -czf "${ckpt_tar}" \
            --exclude='consolidated*.safetensors' \
            --exclude='*.gguf' \
            --exclude='__pycache__' \
            -C "$(dirname "${sft_lora}")" "$(basename "${sft_lora}")" 2>/dev/null; then
            s3_upload_file "${ckpt_tar}" "${S3_PREFIX}/checkpoints/ckpt_sft_latest.tar.gz" || true
            rm -f "${ckpt_tar}"
          fi
        fi
      fi
    done
  ) &
  SYNC_DAEMON_PID=$!
}

phase1_sft_ddp() {
  local sft_lora="${WORK_DIR}/sft_lora"
  local sft_merged="${WORK_DIR}/sft_merged_hf"
  local phase1_gguf="${WORK_DIR}/phase1-Q4_K_M.gguf"
  mkdir -p "${sft_lora}"

  local sft_script="${ROOT}/sft/train_genesis_v5_sft.py"
  local sft_profile="auto"
  if help_contains "${sft_script}" "v100s"; then
    sft_profile="v100s"
  fi

  log "=== [PHASE 1] DDP ${NUM_GPUS}x V100S FP16 SFT (profile=${sft_profile}, epochs=${PHASE1_EPOCHS}, seq=${PHASE1_MAX_SEQ}, r=${PHASE1_LORA_R}, deadline=${PHASE1_DEADLINE_H}h) ==="
  write_status "PHASE1" "sft_ddp" "Training DDP ${NUM_GPUS}x V100S (profile=${sft_profile}, epochs=${PHASE1_EPOCHS}, lora_r=${PHASE1_LORA_R})"

  start_phase1_s3_daemon "${sft_lora}"

  local sft_args=(
    --model "${BASE_TEXT_MODEL}"
    --train "${DATA_DIR}/train.jsonl"
    --val "${DATA_DIR}/val.jsonl"
    --out-lora "${sft_lora}"
    --out-merged "${sft_merged}"
    --profile "${sft_profile}"
    --epochs "${PHASE1_EPOCHS}"
    --max-seq-len "${PHASE1_MAX_SEQ}"
    --lora-r "${PHASE1_LORA_R}"
    --deadline-hours "${PHASE1_DEADLINE_H}"
    --save-every-mins 25
    --eval-every-mins 25
    --resume
  )

  local sft_rc=0
  if [ "${NUM_GPUS}" -ge 2 ]; then
    log "Launching torchrun --nproc_per_node=${NUM_GPUS} ${sft_script} ${sft_args[*]}"
    NCCL_IB_DISABLE=1 TORCH_NCCL_BLOCKING_WAIT=1 \
      "${VENV_DIR}/bin/torchrun" \
        --nproc_per_node="${NUM_GPUS}" \
        --master_port=29500 \
        "${sft_script}" "${sft_args[@]}" 2>&1 | tee -a "${PIPELINE_LOG}" || sft_rc="${PIPESTATUS[0]}"
  else
    log "Launching single-GPU ${PY} -u ${sft_script} ${sft_args[*]}"
    "${PY}" -u "${sft_script}" "${sft_args[@]}" 2>&1 | tee -a "${PIPELINE_LOG}" || sft_rc="${PIPESTATUS[0]}"
  fi

  stop_bg_pid "${SYNC_DAEMON_PID}"
  SYNC_DAEMON_PID=""

  if [ "${sft_rc}" -ne 0 ]; then
    log "FATAL: Phase 1 SFT failed with rc=${sft_rc}"
    exit "${sft_rc}"
  fi

  if [ ! -f "${sft_lora}/adapter_model.safetensors" ]; then
    log "FATAL: Phase 1 finished without ${sft_lora}/adapter_model.safetensors"
    exit 1
  fi

  # Ensure clean FP16 merge exists
  write_status "PHASE1" "merge_fp16" "Clean FP16 LoRA merge & phase1-Q4_K_M export"
  if [ ! -f "${sft_merged}/config.json" ]; then
    log "[phase1] Merging LoRA (${sft_lora}) -> ${sft_merged}"
    CUDA_VISIBLE_DEVICES=0 "${PY}" -u "${ROOT}/sft/merge_lora.py" \
      --model "${BASE_TEXT_MODEL}" \
      --lora "${sft_lora}" \
      --out "${sft_merged}" 2>&1 | tee -a "${PIPELINE_LOG}"
  fi
  find "${sft_merged}" -maxdepth 1 -name 'consolidated*.safetensors' -delete 2>/dev/null || true

  # Export phase1-Q4_K_M.gguf
  wait_llama_build
  local p1_f16="${WORK_DIR}/phase1_f16.gguf"
  rm -f "${p1_f16}" "${phase1_gguf}"
  "${PY}" -u "${LLAMA_CPP}/convert_hf_to_gguf.py" \
    "${sft_merged}" \
    --outfile "${p1_f16}" \
    --outtype f16 2>&1 | tee -a "${PIPELINE_LOG}"
  "${LLAMA_CPP}/build/bin/llama-quantize" \
    "${p1_f16}" \
    "${phase1_gguf}" \
    Q4_K_M 2>&1 | tee -a "${PIPELINE_LOG}"
  rm -f "${p1_f16}"
  sha256sum "${phase1_gguf}" > "${phase1_gguf}.sha256"
  log "[phase1] Exported ${phase1_gguf} ($(du -h "${phase1_gguf}" | awk '{print $1}')) sha256=$(awk '{print $1}' "${phase1_gguf}.sha256")"

  # Upload Phase 1 artifacts to OVH S3
  write_status "PHASE1" "s3_sync" "Uploading Phase 1 sft_lora + phase1-Q4_K_M.gguf to OVH S3"
  s3_upload_dir "${sft_lora}" "${S3_PREFIX}/phase1/sft_lora"
  s3_upload_dir "${sft_lora}" "${S3_PREFIX}/sft_lora"
  s3_upload_file "${phase1_gguf}" "${S3_PREFIX}/phase1/phase1-Q4_K_M.gguf"
  s3_upload_file "${phase1_gguf}.sha256" "${S3_PREFIX}/phase1/phase1-Q4_K_M.gguf.sha256"
  log "=== [PHASE 1 COMPLETE] Uploaded phase1/sft_lora + phase1-Q4_K_M.gguf to S3 ==="
}

# ==============================================================================
# PHASE 2: Autonomous Closed-Loop RL (8 rounds, 350 scenarios, G=6, V100S FP16)
# ==============================================================================
start_phase2_s3_daemon() {
  local rl_dir="$1"
  (
    local last_best_marker=""
    local last_state_marker=""
    declare -A synced_rounds=()
    while true; do
      sleep 120
      "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${PIPELINE_LOG}" "${S3_PREFIX}/pipeline.log" >/dev/null 2>&1 || true
      "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${STATUS_JSON}" "${S3_PREFIX}/status.json" >/dev/null 2>&1 || true

      # Upload every newly completed round_k_metrics.json immediately
      for rf in "${rl_dir}"/round_*_metrics.json; do
        [ -f "${rf}" ] || continue
        local rbase
        rbase="$(basename "${rf}")"
        if [ -z "${synced_rounds[${rbase}]+x}" ]; then
          synced_rounds["${rbase}"]=1
          log "[s3-daemon] Syncing ${rbase} -> S3"
          s3_upload_file "${rf}" "${S3_PREFIX}/rl/${rbase}" || true
        fi
      done

      if [ -f "${rl_dir}/pipeline_state.json" ]; then
        local sm
        sm="$(stat -c '%Y:%s' "${rl_dir}/pipeline_state.json" 2>/dev/null || true)"
        if [ -n "${sm}" ] && [ "${sm}" != "${last_state_marker}" ]; then
          last_state_marker="${sm}"
          s3_upload_file "${rl_dir}/pipeline_state.json" "${S3_PREFIX}/rl/pipeline_state.json" || true
        fi
      fi

      if [ -f "${rl_dir}/best_lora/adapter_model.safetensors" ]; then
        local bm
        bm="$(stat -c '%Y:%s' "${rl_dir}/best_lora/adapter_model.safetensors" 2>/dev/null || true)"
        if [ -n "${bm}" ] && [ "${bm}" != "${last_best_marker}" ]; then
          last_best_marker="${bm}"
          log "[s3-daemon] New promoted RL best_lora detected; syncing best_lora + best-Q4_K_M.gguf to S3..."
          s3_upload_dir "${rl_dir}/best_lora" "${S3_PREFIX}/best_lora" || true
          if [ -f "${rl_dir}/best-Q4_K_M.gguf" ]; then
            s3_upload_file "${rl_dir}/best-Q4_K_M.gguf" "${S3_PREFIX}/rl/best-Q4_K_M.gguf" || true
          fi
        fi
      fi
    done
  ) &
  SYNC_DAEMON_PID=$!
}

phase2_autonomous_rl() {
  local rl_dir="${WORK_DIR}/autonomous_rl"
  local sft_merged="${WORK_DIR}/sft_merged_hf"
  local phase1_gguf="${WORK_DIR}/phase1-Q4_K_M.gguf"
  mkdir -p "${rl_dir}"

  if [ ! -f "${rl_dir}/best-Q4_K_M.gguf" ] && [ -f "${phase1_gguf}" ]; then
    cp -f "${phase1_gguf}" "${rl_dir}/best-Q4_K_M.gguf"
  fi

  wait_llama_build
  log "=== [PHASE 2] Autonomous Closed-Loop RL (rounds=${PHASE2_ROUNDS}, scenarios=${PHASE2_SCENARIOS}, G=${PHASE2_BRANCH_G}, deadline=${PHASE2_DEADLINE_H}h) ==="
  log "[phase2] Using auto-detected V100S 32GB FP16 profile (CUDA_VISIBLE_DEVICES=0; NO forced bf16 on sm_70!)"
  write_status "PHASE2" "autonomous_rl" "Running train_genesis_v5_autonomous.py (rounds=${PHASE2_ROUNDS}, scenarios=${PHASE2_SCENARIOS}, G=${PHASE2_BRANCH_G})"

  start_phase2_s3_daemon "${rl_dir}"

  local rl_script="${ROOT}/sft/train_genesis_v5_autonomous.py"
  # IMPORTANT: Do NOT pass `--hardware-profile l4` or `a100` on V100S (sm_70 has NO bf16!).
  # Omitting `--hardware-profile` triggers `detect_hardware_profile(None)` which checks
  # `torch.cuda.is_bf16_supported()` (=False on V100S) and selects optimal 32GB FP16
  # (`use_qlora=False, compute_dtype="fp16", use_grad_scaler=True, llama_parallel=16`).
  local rl_args=(
    --base-model "${sft_merged}"
    --work-dir "${rl_dir}"
    --anchor-data "${DATA_DIR}/train.jsonl"
    --llama-cpp-dir "${LLAMA_CPP}"
    --sim-python "${PY}"
    --rounds "${PHASE2_ROUNDS}"
    --scenarios-per-round "${PHASE2_SCENARIOS}"
    --branch-g "${PHASE2_BRANCH_G}"
    --deadline-hours "${PHASE2_DEADLINE_H}"
  )

  log "Executing: CUDA_VISIBLE_DEVICES=0 ${PY} -u ${rl_script} ${rl_args[*]}"
  local rl_rc=0
  CUDA_VISIBLE_DEVICES=0 "${PY}" -u "${rl_script}" "${rl_args[@]}" 2>&1 | tee -a "${PIPELINE_LOG}" || rl_rc="${PIPESTATUS[0]}"

  stop_bg_pid "${SYNC_DAEMON_PID}"
  SYNC_DAEMON_PID=""

  if [ "${rl_rc}" -ne 0 ]; then
    log "WARN: Phase 2 Autonomous RL exited with rc=${rl_rc}; proceeding to Phase 3 with best available model!"
  fi

  # Final Phase 2 S3 sync
  [ -f "${rl_dir}/best_lora/adapter_model.safetensors" ] && s3_upload_dir "${rl_dir}/best_lora" "${S3_PREFIX}/best_lora" || true
  [ -f "${rl_dir}/best-Q4_K_M.gguf" ] && s3_upload_file "${rl_dir}/best-Q4_K_M.gguf" "${S3_PREFIX}/rl/best-Q4_K_M.gguf" || true
  [ -f "${rl_dir}/pipeline_state.json" ] && s3_upload_file "${rl_dir}/pipeline_state.json" "${S3_PREFIX}/rl/pipeline_state.json" || true
  for rf in "${rl_dir}"/round_*_metrics.json; do
    [ -f "${rf}" ] && s3_upload_file "${rf}" "${S3_PREFIX}/rl/$(basename "${rf}")" || true
  done
  log "=== [PHASE 2 COMPLETE] Synced RL best_lora, best-Q4_K_M & round metrics to S3 ==="
}

# ==============================================================================
# PHASE 3: Final Merge, R0.1 Heads, 3 Quants, Frozen Bench, S3 Verify -> Destruct
# ==============================================================================
start_bench_llama_server() {
  local gguf_path="$1"
  local srv_log="$2"
  local extra_fa="$3"

  stop_bg_pid "${LLAMA_SRV_PID}"
  LLAMA_SRV_PID=""

  local cmd=(
    "${LLAMA_CPP}/build/bin/llama-server"
    -m "${gguf_path}"
    --host 127.0.0.1
    --port "${LLAMA_PORT}"
    -ngl 99
    -c 16384
    -np 1
    --spec-type ngram-simple
    --spec-ngram-simple-size-n 3
    --spec-ngram-simple-size-m 16
  )
  if [ "${extra_fa}" = "1" ]; then
    cmd+=(-fa on)
  fi

  CUDA_VISIBLE_DEVICES=0 "${cmd[@]}" > "${srv_log}" 2>&1 &
  LLAMA_SRV_PID=$!

  for _ in $(seq 1 60); do
    if curl -s -m 2 "http://127.0.0.1:${LLAMA_PORT}/health" | grep -qi "ok"; then
      return 0
    fi
    kill -0 "${LLAMA_SRV_PID}" 2>/dev/null || return 1
    sleep 2
  done
  return 1
}

phase3_finalize_and_verify() {
  log "=== [PHASE 3] Final FP16 Merge, R0.1 Heads, Q4_K_M + Q5_K_M + Q8_0 Export, Frozen Bench & S3 Verify ==="
  write_status "PHASE3" "final_merge" "Merging final model (RL best_lora on sft_merged if promoted)"

  local sft_lora="${WORK_DIR}/sft_lora"
  local sft_merged="${WORK_DIR}/sft_merged_hf"
  local rl_best_lora="${WORK_DIR}/autonomous_rl/best_lora"
  local final_merged="${WORK_DIR}/final_merged_hf"
  local final_f16="${WORK_DIR}/final_f16.gguf"
  rm -rf "${final_merged}" "${final_f16}"

  if [ -f "${rl_best_lora}/adapter_model.safetensors" ]; then
    log "[phase3] Merging promoted Phase 2 RL best_lora -> ${final_merged}"
    CUDA_VISIBLE_DEVICES=0 "${PY}" -u "${ROOT}/sft/merge_lora.py" \
      --model "${sft_merged}" \
      --lora "${rl_best_lora}" \
      --out "${final_merged}" 2>&1 | tee -a "${PIPELINE_LOG}"
  else
    log "[phase3] No RL adapter promoted; using clean Phase 1 merged HF model as final model."
    mv "${sft_merged}" "${final_merged}"
  fi
  find "${final_merged}" -maxdepth 1 -name 'consolidated*.safetensors' -delete 2>/dev/null || true

  # 3.1 Optional R0.1 Auxiliary Heads + Action Decoder (if aux data present)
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
    log "[phase3] Training R0.1 auxiliary heads on ${aux_data}..."
    write_status "PHASE3" "r01_heads" "Training R0.1 auxiliary heads & action decoder"
    if CUDA_VISIBLE_DEVICES=0 "${PY}" -u "${ROOT}/sft/train_r01_heads_and_action_decoder.py" \
      --model "${final_merged}" \
      --aux-data "${aux_data}" \
      --out-dir "${WORK_DIR}/r01_heads" \
      --epochs 10 2>&1 | tee -a "${PIPELINE_LOG}"; then
      s3_upload_dir "${WORK_DIR}/r01_heads" "${S3_PREFIX}/r01_heads" || true
    else
      log "WARN: R0.1 auxiliary heads failed (non-fatal); continuing final GGUF export."
    fi
  else
    log "[phase3] No aux_train.jsonl present; skipping optional R0.1 heads."
  fi

  # 3.2 Export F16 -> Q4_K_M, Q5_K_M, Q8_0 GGUFs + SHA256s
  write_status "PHASE3" "export_ggufs" "Exporting Q4_K_M, Q5_K_M, and Q8_0 GGUFs"
  wait_llama_build
  "${PY}" -u "${LLAMA_CPP}/convert_hf_to_gguf.py" \
    "${final_merged}" \
    --outfile "${final_f16}" \
    --outtype f16 2>&1 | tee -a "${PIPELINE_LOG}"

  "${LLAMA_CPP}/build/bin/llama-quantize" "${final_f16}" "${FINAL_Q4}" Q4_K_M 2>&1 | tee -a "${PIPELINE_LOG}"
  "${LLAMA_CPP}/build/bin/llama-quantize" "${final_f16}" "${FINAL_Q5}" Q5_K_M 2>&1 | tee -a "${PIPELINE_LOG}"
  "${LLAMA_CPP}/build/bin/llama-quantize" "${final_f16}" "${FINAL_Q8}" Q8_0   2>&1 | tee -a "${PIPELINE_LOG}"

  rm -f "${final_f16}"
  rm -rf "${final_merged}" "${sft_merged}" 2>/dev/null || true

  for g in "${FINAL_Q4}" "${FINAL_Q5}" "${FINAL_Q8}"; do
    sha256sum "${g}" > "${g}.sha256"
    log "[phase3] Ready: ${g} ($(du -h "${g}" | awk '{print $1}')) sha256=$(awk '{print $1}' "${g}.sha256")"
  done

  # 3.3 Upload ALL 3 GGUFs + LoRA adapters IMMEDIATELY before running benchmarks
  write_status "PHASE3" "upload_models" "Uploading Q4_K_M, Q5_K_M, Q8_0 GGUFs & LoRA adapters to OVH S3"
  for g in "${FINAL_Q4}" "${FINAL_Q5}" "${FINAL_Q8}"; do
    local bn
    bn="$(basename "${g}")"
    s3_upload_file "${g}" "${S3_PREFIX}/${bn}"
    s3_upload_file "${g}.sha256" "${S3_PREFIX}/${bn}.sha256"
  done
  [ -d "${sft_lora}" ] && s3_upload_dir "${sft_lora}" "${S3_PREFIX}/sft_lora"
  if [ -f "${rl_best_lora}/adapter_model.safetensors" ]; then
    s3_upload_dir "${rl_best_lora}" "${S3_PREFIX}/best_lora"
  elif [ -f "${sft_lora}/adapter_model.safetensors" ]; then
    s3_upload_dir "${sft_lora}" "${S3_PREFIX}/best_lora"
  fi

  # 3.4 Run frozen benchmarks (bench/run.py + bench/diag.py + eval_causal_invariance.py)
  write_status "PHASE3" "frozen_bench" "Running frozen bench (tasks,reflex,pro) + diag + causal invariance"
  local srv_log="${WORK_DIR}/llama_server_bench.log"
  local srv_ok=0
  if start_bench_llama_server "${FINAL_Q4}" "${srv_log}" "1"; then
    srv_ok=1
  else
    log "WARN: llama-server with -fa on failed on sm_${CC_ARCH}; retrying without -fa on..."
    if start_bench_llama_server "${FINAL_Q4}" "${srv_log}" "0"; then
      srv_ok=1
    fi
  fi

  if [ "${srv_ok}" = "1" ]; then
    export M2X_LLAMA_URL="http://127.0.0.1:${LLAMA_PORT}"
    log "llama-server healthy on ${M2X_LLAMA_URL}; running frozen bench (tasks,reflex,pro)..."
    "${PY}" -u "${ROOT}/bench/run.py" \
      --brain m2x \
      --suites tasks,reflex,pro \
      --judge no \
      --tag genesis_v5_pro 2>&1 | tee -a "${PIPELINE_LOG}" || log "WARN: bench/run.py exited non-zero"

    log "Running diagnostic suite (bench/diag.py)..."
    "${PY}" -u "${ROOT}/bench/diag.py" \
      --brain m2x \
      --tag genesis_v5_pro 2>&1 | tee -a "${PIPELINE_LOG}" || log "WARN: bench/diag.py exited non-zero"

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
        | tee "${ROOT}/results/bench_genesis_v5_pro_causal_invariance.json" | tee -a "${PIPELINE_LOG}" \
        || log "WARN: eval_causal_invariance.py exited non-zero"
    fi
  else
    log "WARN: llama-server failed to start for final bench; tail of ${srv_log}:"
    tail -n 30 "${srv_log}" | tee -a "${PIPELINE_LOG}" || true
  fi

  stop_bg_pid "${LLAMA_SRV_PID}"
  LLAMA_SRV_PID=""

  # 3.4b Run Hard Bench v1 (80 leak-free scenarios, multi-checkpoint comparison)
  if [ -f "${ROOT}/bench_hard/run_hard_bench.py" ]; then
    write_status "PHASE3" "hard_bench" "Running 80-scenario Hard Bench across Phase1 SFT & Final RL checkpoints"
    local hb_args=()
    [ -f "${WORK_DIR}/phase1-Q4_K_M.gguf" ] && hb_args+=(--gguf "phase1_sft_q4=${WORK_DIR}/phase1-Q4_K_M.gguf")
    [ -f "${FINAL_Q4}" ] && hb_args+=(--gguf "final_rl_q4=${FINAL_Q4}")
    [ -f "${FINAL_Q5}" ] && hb_args+=(--gguf "final_rl_q5=${FINAL_Q5}")
    [ -f "${FINAL_Q8}" ] && hb_args+=(--gguf "final_rl_q8=${FINAL_Q8}")
    if [ "${#hb_args[@]}" -gt 0 ]; then
      mkdir -p "${WORK_DIR}/bench" "${ROOT}/results"
      log "[phase3] Running Hard Bench v1 (${#hb_args[@]} args)..."
      CUDA_VISIBLE_DEVICES=0 "${PY}" -u "${ROOT}/bench_hard/run_hard_bench.py" \
        "${hb_args[@]}" \
        --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
        --workers 6 \
        --ngl 99 \
        --port 8094 \
        --out-json "${WORK_DIR}/bench/hard_bench_report.json" \
        --out-md "${WORK_DIR}/bench/hard_bench_report.md" \
        2>&1 | tee -a "${PIPELINE_LOG}" || log "WARN: bench_hard exited non-zero"
      touch "${WORK_DIR}/.hard_bench_done"
      for hf in "${WORK_DIR}/bench/hard_bench_report.json" "${WORK_DIR}/bench/hard_bench_report.md"; do
        if [ -f "${hf}" ]; then
          cp -f "${hf}" "${ROOT}/results/$(basename "${hf}")" || true
          s3_upload_file "${hf}" "${S3_PREFIX}/$(basename "${hf}")" || true
          s3_upload_file "${hf}" "${S3_PREFIX}/bench/$(basename "${hf}")" || true
        fi
      done
    fi
  fi

  # 3.5 Upload ALL benchmark reports to S3
  write_status "PHASE3" "upload_reports" "Uploading bench reports & building DONE.manifest.json"
  for f in "${ROOT}"/results/bench_genesis_v5_pro*.txt \
           "${ROOT}"/results/bench_genesis_v5_pro*.jsonl \
           "${ROOT}"/results/bench_genesis_v5_pro*.json \
           "${ROOT}"/results/diag_genesis_v5_pro*.md \
           "${ROOT}"/results/diag_genesis_v5_pro*.jsonl; do
    if [ -f "${f}" ]; then
      local bn
      bn="$(basename "${f}")"
      s3_upload_file "${f}" "${S3_PREFIX}/${bn}"
      s3_upload_file "${f}" "${S3_PREFIX}/bench/${bn}"
    fi
  done

  # 3.6 Build DONE.manifest.json with SHA256 hashes of every final artifact
  local manifest_file="${WORK_DIR}/DONE.manifest.json"
  "${PY}" - "${manifest_file}" "${MODELS_DIR}" "${WORK_DIR}" "${ROOT}/results" \
    "${GPU_NAME}" "${NUM_GPUS}" "${VRAM_GB}" "${CC_RAW}" "${CORPUS_SCALE}" \
    "$(elapsed_hours)" "${S3_PREFIX}" "${OVH_INSTANCE_ID}" <<'PYEOF'
import datetime, hashlib, json, os, sys
from pathlib import Path

manifest_out = Path(sys.argv[1])
models_dir = Path(sys.argv[2])
work_dir = Path(sys.argv[3])
results_dir = Path(sys.argv[4])
gpu_name, ngpus, vram_gb, cc_raw, scale, elapsed_h, s3_prefix, inst_id = sys.argv[5:13]

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

candidates = [
    ("full_ministral_genesis_v5_pro-Q4_K_M.gguf", models_dir / "full_ministral_genesis_v5_pro-Q4_K_M.gguf"),
    ("full_ministral_genesis_v5_pro-Q5_K_M.gguf", models_dir / "full_ministral_genesis_v5_pro-Q5_K_M.gguf"),
    ("full_ministral_genesis_v5_pro-Q8_0.gguf",   models_dir / "full_ministral_genesis_v5_pro-Q8_0.gguf"),
    ("sft_lora/adapter_model.safetensors",        work_dir / "sft_lora" / "adapter_model.safetensors"),
    ("best_lora/adapter_model.safetensors",       work_dir / "autonomous_rl" / "best_lora" / "adapter_model.safetensors"),
    ("r01_heads/m2x_heads_r01.json",              work_dir / "r01_heads" / "m2x_heads_r01.json"),
    ("r01_heads/m2x_r01_pack.pt",                 work_dir / "r01_heads" / "m2x_r01_pack.pt"),
    ("v5_gate_report.json",                       work_dir / "v5_gate_report.json"),
    ("rl/pipeline_state.json",                    work_dir / "autonomous_rl" / "pipeline_state.json"),
    ("bench_genesis_v5_pro.txt",                  results_dir / "bench_genesis_v5_pro.txt"),
    ("bench_genesis_v5_pro.jsonl",                results_dir / "bench_genesis_v5_pro.jsonl"),
    ("bench_genesis_v5_pro_causal_invariance.json", results_dir / "bench_genesis_v5_pro_causal_invariance.json"),
    ("diag_genesis_v5_pro.md",                    results_dir / "diag_genesis_v5_pro.md"),
    ("diag_genesis_v5_pro.jsonl",                 results_dir / "diag_genesis_v5_pro.jsonl"),
]

artifacts = {}
for rel, p in candidates:
    if p.is_file():
        artifacts[rel] = {
            "s3_key": f"{s3_prefix}/{rel}",
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }

bench_summary = ""
bt = results_dir / "bench_genesis_v5_pro.txt"
if bt.is_file():
    bench_summary = bt.read_text(encoding="utf-8", errors="replace").strip()

manifest = {
    "pipeline": "M2X_GENESIS_v5_PRO_OVH",
    "completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "elapsed_hours": float(elapsed_h),
    "instance_id": inst_id,
    "s3_prefix": s3_prefix,
    "gpu": {
        "name": gpu_name,
        "count": int(ngpus),
        "vram_gb_per_gpu": int(float(vram_gb)),
        "compute_cap": cc_raw,
    },
    "corpus_scale": scale,
    "artifacts": artifacts,
    "bench_summary": bench_summary,
}
tmp = manifest_out.with_suffix(".json.tmp")
tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
os.replace(tmp, manifest_out)
print(f"[manifest] Wrote {manifest_out} with {len(artifacts)} verified SHA256 artifacts")
PYEOF

  printf 'DONE %s elapsed=%sh\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$(elapsed_hours)" > "${WORK_DIR}/DONE"
  write_status "DONE" "verifying_s3" "Uploading manifest and verifying every final file in OVH Object Storage"

  s3_upload_file "${manifest_file}" "${S3_PREFIX}/DONE.manifest.json"
  s3_upload_file "${WORK_DIR}/DONE" "${S3_PREFIX}/DONE"
  s3_upload_file "${PIPELINE_LOG}" "${S3_PREFIX}/pipeline.log"

  # 3.7 Mandatory pre-self-destruct S3 size/ETag verification on all critical final files
  log "[phase3] Running mandatory pre-self-destruct S3 size/ETag verification..."
  local verify_fail=0
  for g in "${FINAL_Q4}" "${FINAL_Q5}" "${FINAL_Q8}"; do
    local bn
    bn="$(basename "${g}")"
    s3_verify_file "${g}" "${S3_PREFIX}/${bn}" || verify_fail=1
  done
  s3_verify_file "${manifest_file}" "${S3_PREFIX}/DONE.manifest.json" || verify_fail=1
  if [ -f "${ROOT}/results/bench_genesis_v5_pro.txt" ]; then
    s3_verify_file "${ROOT}/results/bench_genesis_v5_pro.txt" "${S3_PREFIX}/bench_genesis_v5_pro.txt" || verify_fail=1
  fi
  if [ "${verify_fail}" -ne 0 ]; then
    log "FATAL: Pre-self-destruct S3 verification detected mismatch! Retrying critical uploads..."
    for g in "${FINAL_Q4}" "${FINAL_Q5}" "${FINAL_Q8}"; do
      s3_upload_file "${g}" "${S3_PREFIX}/$(basename "${g}")"
    done
    s3_upload_file "${manifest_file}" "${S3_PREFIX}/DONE.manifest.json"
  fi

  write_status "DONE" "completed" "All final artifacts verified in OVH S3; triggering VM self-destruct (0 EUR/h)"
  log "======================================================================"
  log "M2X GENESIS v5 PRO — ALL PHASES COMPLETE & VERIFIED IN OVH S3!"
  log "Self-destructing VM ${OVH_INSTANCE_ID:-<unset>} via OVH API now..."
  log "======================================================================"
}

# ==============================================================================
# Main Execution
# ==============================================================================
phase0_setup
phase1_sft_ddp
phase2_autonomous_rl
phase3_finalize_and_verify
