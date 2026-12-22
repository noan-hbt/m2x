#!/usr/bin/env bash
# ==============================================================================
# M2X OMEGA v7.1 — Multi-Day (H0–H168) Adaptive OVH Cloud Orchestrator
# ==============================================================================
# Battle-hardened end-to-end cloud runner for 2x V100S 32GB / 2x A100 40/80GB /
# 2x H100 80GB:
#   - Auto-detects GPUs, provisions venv (pinned cu124 on sm_70 V100S, cu128 on
#     Ampere/Hopper), compiles Rust `sim/` (`m2x_sim`), builds `llama.cpp`
#     (`llama-server`, `llama-quantize`, `llama-imatrix`), extracts text-only
#     Ministral-3-3B (or Qwen3-4B pilot).
#   - Pulls leak-free dataset bundle from OVH S3 (`colab/ovh_s3_sync.py`) or
#     optional Google Drive bundle.
#   - Runs adaptive phases with automatic resume & milestone checkpointing:
#       smoke (H0-H4) -> midtrain (H4-H8, conditional) -> sft (H8-H26, 3-stage)
#       -> dpo (H26-H36, optional --simpo) -> rl (H36-H58, R1+R2 + optional R3
#       H72-H120 via adaptive gate) -> export (IMatrix + Q8_0 / Q5_K_M /
#       Q5_K_M_io6 / Q4_K_M) -> OMEGA BENCH v2 Sim eval across all 4 quants.
#   - Periodic background S3 + optional Google Drive sync + synchronous sync
#     after EVERY milestone so zero GPU hours are ever lost on preemption.
#   - Supports `--auto-destroy` to self-destruct the OVH VM (0 EUR/h) once all
#     artifacts are verified in S3 (or on fatal error / MAX_HOURS watchdog).
# ==============================================================================
set -euo pipefail

# ----------------------------- Defaults & Paths -------------------------------
WORKSPACE="${WORKSPACE:-/workspace}"
ROOT="${M2X_ROOT:-${WORKSPACE}/m2x}"
WORK_DIR="${WORK_DIR:-${WORKSPACE}/runs/omega_v7}"
MODELS_DIR="${MODELS_DIR:-${WORKSPACE}/models/omega_v7}"
DATA_DIR="${DATA_DIR:-${ROOT}/data/omega_v7}"
VENV_DIR="${VENV_DIR:-${WORKSPACE}/venv}"
LLAMA_CPP="${LLAMA_CPP:-${WORKSPACE}/llama.cpp}"

BACKBONE="${BACKBONE:-ministral-3-3b}"
BASE_HF_ID="${BASE_HF_ID:-}"
BASE_TEXT_MODEL="${BASE_TEXT_MODEL:-}"
MODEL_PREFIX="${MODEL_PREFIX:-m2x_omega_v7}"

OVH_S3_CREDS="${OVH_S3_CREDS:-${WORKSPACE}/.ovh_s3_creds.json}"
OVH_CONF_PATH="${OVH_CONF_PATH:-${WORKSPACE}/.ovh.conf}"
OVH_PROJECT_ID="${OVH_PROJECT_ID:-873f8debd65747e98a50b37458c3db07}"
OVH_INSTANCE_ID="${OVH_INSTANCE_ID:-}"
S3_PREFIX="${S3_PREFIX:-omega_v7}"
DATASET_S3_PREFIX="${DATASET_S3_PREFIX:-}"
DRIVE_BUNDLE_URL="${DRIVE_BUNDLE_URL:-}"
DRIVE_SYNC_DIR="${DRIVE_SYNC_DIR:-}"
RCLONE_REMOTE="${RCLONE_REMOTE:-}"

MAX_HOURS="${MAX_HOURS:-72}"
AUTO_DESTROY="${AUTO_DESTROY:-0}"
SKIP_MIDTRAIN="${SKIP_MIDTRAIN:-0}"
USE_SIMPO="${USE_SIMPO:-0}"
DEV_FACTUAL_SCORE="${DEV_FACTUAL_SCORE:-85.0}"
SYNC_INTERVAL_SEC="${SYNC_INTERVAL_SEC:-900}"  # 15 min rolling S3+Drive sync
BENCH_WORKERS="${BENCH_WORKERS:-6}"
BENCH_SUBSET="${BENCH_SUBSET:-all}"
LLAMA_PORT="${LLAMA_PORT:-8092}"

# ----------------------------- CLI Arguments ----------------------------------
usage() {
  cat <<'EOF'
Usage: bash colab/run_ovh_omega_v7.sh [OPTIONS]
  --backbone <ministral-3-3b|qwen3-4b>   Model backbone (default: ministral-3-3b)
  --work-dir <dir>                       Run directory (default: /workspace/runs/omega_v7)
  --data-dir <dir>                       Dataset directory (default: /workspace/m2x/data/omega_v7)
  --s3-prefix <prefix>                   OVH S3 upload prefix (default: omega_v7)
  --dataset-s3-prefix <prefix>           Pull dataset bundle from OVH S3 prefix if missing
  --drive-bundle-url <url>               Optional Drive/HTTPS dataset tarball URL
  --drive-sync-dir <dir>                 Optional local mounted Google Drive sync directory
  --rclone-remote <remote:path>          Optional rclone remote for Google Drive sync
  --max-hours <int>                      Wall-clock ceiling in hours (72 or 168, default: 72)
  --dev-factual-score <float>            Dev factual % for conditional midtrain (default: 85.0)
  --skip-midtrain                        Force-skip H4-H8 midtrain phase
  --simpo                                Enable SimPO ablation during DPO phase
  --bench-subset <all|mirror36|quick24>  Final OMEGA BENCH v2 Sim subset (default: all)
  --auto-destroy                         Self-destruct OVH VM on completion/error/watchdog
  -h, --help                             Show this help message
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --backbone)          BACKBONE="$2"; shift 2 ;;
    --work-dir)          WORK_DIR="$2"; shift 2 ;;
    --data-dir)          DATA_DIR="$2"; shift 2 ;;
    --s3-prefix)         S3_PREFIX="$2"; shift 2 ;;
    --dataset-s3-prefix) DATASET_S3_PREFIX="$2"; shift 2 ;;
    --drive-bundle-url)  DRIVE_BUNDLE_URL="$2"; shift 2 ;;
    --drive-sync-dir)    DRIVE_SYNC_DIR="$2"; shift 2 ;;
    --rclone-remote)     RCLONE_REMOTE="$2"; shift 2 ;;
    --max-hours)         MAX_HOURS="$2"; shift 2 ;;
    --dev-factual-score) DEV_FACTUAL_SCORE="$2"; shift 2 ;;
    --skip-midtrain)     SKIP_MIDTRAIN="1"; shift 1 ;;
    --simpo)             USE_SIMPO="1"; shift 1 ;;
    --bench-subset)      BENCH_SUBSET="$2"; shift 2 ;;
    --auto-destroy)      AUTO_DESTROY="1"; shift 1 ;;
    -h|--help)           usage; exit 0 ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [ -f "/workspace/secrets/run_env.sh" ]; then
  # shellcheck disable=SC1091
  source "/workspace/secrets/run_env.sh"
fi

if [ -z "${BASE_HF_ID}" ]; then
  if [ "${BACKBONE}" = "qwen3-4b" ]; then
    BASE_HF_ID="Qwen/Qwen3-4B-Base"
  else
    BASE_HF_ID="mistralai/Ministral-3-3B-Base-2512"
  fi
fi

if [ -z "${BASE_TEXT_MODEL}" ]; then
  if [ "${BACKBONE}" = "qwen3-4b" ]; then
    BASE_TEXT_MODEL="${WORKSPACE}/models/qwen3_4b_base"
  else
    BASE_TEXT_MODEL="${WORKSPACE}/models/ministral_3b_text"
  fi
fi

export PATH="${VENV_DIR}/bin:${HOME}/.local/bin:${HOME}/.cargo/bin:/usr/local/cuda/bin:${PATH}"
export PYTHONIOENCODING="utf-8"
export PYTHONUNBUFFERED="1"
export TOKENIZERS_PARALLELISM="false"
export HF_HUB_ENABLE_HF_TRANSFER="1"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONPATH="${ROOT}:${ROOT}/sim:${ROOT}/dsl:${PYTHONPATH:-}"
export OVH_S3_CREDS OVH_CONF_PATH OVH_PROJECT_ID OVH_INSTANCE_ID

START_EPOCH="$(date +%s)"
MARKERS_DIR="${WORK_DIR}/markers"
PIPELINE_LOG="${WORK_DIR}/pipeline_omega_v7.log"
STATUS_JSON="${WORK_DIR}/status.json"
S3_SYNC="${ROOT}/colab/ovh_s3_sync.py"
TRAINER="${ROOT}/omega_v7/train_omega_v7.py"
PY="$(command -v python3 || command -v python || echo python3)"

mkdir -p "${WORK_DIR}" "${MARKERS_DIR}" "${MODELS_DIR}" "${DATA_DIR}" "${ROOT}/results"
cd "${ROOT}"

GPU_NAME="unknown"
NUM_GPUS="1"
VRAM_GB="0"
CC_RAW="7.0"
CC_ARCH="70"
S3_READY=0

SYNC_DAEMON_PID=""
WATCHDOG_PID=""
CLEANUP_DONE=0

# ----------------------------- Logging & Sync ---------------------------------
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
  [ "${S3_READY}" = "1" ] || return 0
  [ -f "${local_f}" ] || return 1
  "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --verify-file "${local_f}" "${s3_key}" 2>&1 | tee -a "${PIPELINE_LOG}"
}

drive_mirror_path() {
  local src="$1"
  local rel="$2"
  if [ -n "${DRIVE_SYNC_DIR}" ] && [ -e "${src}" ]; then
    mkdir -p "${DRIVE_SYNC_DIR}/$(dirname "${rel}")"
    if [ -d "${src}" ]; then
      rsync -a --delete "${src}/" "${DRIVE_SYNC_DIR}/${rel}/" 2>/dev/null || cp -ru "${src}" "${DRIVE_SYNC_DIR}/${rel}" || true
    else
      cp -f "${src}" "${DRIVE_SYNC_DIR}/${rel}" || true
    fi
  fi
  if [ -n "${RCLONE_REMOTE}" ] && command -v rclone >/dev/null 2>&1 && [ -e "${src}" ]; then
    rclone copy "${src}" "${RCLONE_REMOTE}/${S3_PREFIX}/${rel}" --transfers 4 --quiet || true
  fi
}

sync_milestone() {
  local tag="$1"
  log "[sync] Syncing milestone '${tag}' to OVH S3 & Drive..."
  s3_upload_file "${PIPELINE_LOG}" "${S3_PREFIX}/pipeline_omega_v7.log" || true
  s3_upload_file "${STATUS_JSON}" "${S3_PREFIX}/status.json" || true
  [ -f "${WORK_DIR}/milestone_ledger.json" ] && s3_upload_file "${WORK_DIR}/milestone_ledger.json" "${S3_PREFIX}/milestone_ledger.json" || true
  [ -f "${WORK_DIR}/gate_decision.json" ] && s3_upload_file "${WORK_DIR}/gate_decision.json" "${S3_PREFIX}/gate_decision.json" || true
  [ -d "${MARKERS_DIR}" ] && s3_upload_dir "${MARKERS_DIR}" "${S3_PREFIX}/markers" || true
  if [ -d "${WORK_DIR}/${tag}" ]; then
    s3_upload_dir "${WORK_DIR}/${tag}" "${S3_PREFIX}/${tag}" || true
    drive_mirror_path "${WORK_DIR}/${tag}" "${tag}"
  fi
  drive_mirror_path "${PIPELINE_LOG}" "pipeline_omega_v7.log"
  drive_mirror_path "${STATUS_JSON}" "status.json"
}

write_status() {
  local phase="$1"
  local step="$2"
  local detail="$3"
  "${PY}" - "${STATUS_JSON}" "${phase}" "${step}" "${detail}" \
    "${BACKBONE}" "${GPU_NAME}" "${NUM_GPUS}" "${VRAM_GB}" "${CC_RAW}" \
    "$(elapsed_hours)" "${MAX_HOURS}" "${S3_PREFIX}" <<'PYEOF'
import datetime, json, os, sys
out, phase, step, detail, bb, gpu, ngpus, vram, cc, eh, max_h, pfx = sys.argv[1:]
payload = {
    "pipeline": "M2X_OMEGA_v7.1_OVH",
    "phase": phase,
    "step": step,
    "detail": detail,
    "backbone": bb,
    "gpu": gpu,
    "num_gpus": int(ngpus),
    "vram_gb_per_gpu": int(float(vram)),
    "compute_cap": cc,
    "elapsed_hours": float(eh),
    "max_hours": float(max_h),
    "s3_prefix": pfx,
    "pid": os.getpid(),
    "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
}
tmp = out + ".tmp"
with open(tmp, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, indent=2, ensure_ascii=False)
os.replace(tmp, out)
PYEOF
  s3_upload_file "${STATUS_JSON}" "${S3_PREFIX}/status.json" >/dev/null 2>&1 || true
}

stop_bg_pid() {
  local pid="${1:-}"
  if [ -n "${pid}" ] && kill -0 "${pid}" 2>/dev/null; then
    kill "${pid}" 2>/dev/null || true
    sleep 1
    kill -9 "${pid}" 2>/dev/null || true
    wait "${pid}" 2>/dev/null || true
  fi
}

start_periodic_sync_daemon() {
  (
    set +e
    while true; do
      sleep "${SYNC_INTERVAL_SEC}"
      [ "${S3_READY}" = "1" ] || continue
      "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${PIPELINE_LOG}" "${S3_PREFIX}/pipeline_omega_v7.log" >/dev/null 2>&1 || true
      "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${STATUS_JSON}" "${S3_PREFIX}/status.json" >/dev/null 2>&1 || true
      [ -f "${WORK_DIR}/milestone_ledger.json" ] && "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${WORK_DIR}/milestone_ledger.json" "${S3_PREFIX}/milestone_ledger.json" >/dev/null 2>&1 || true
      for sub in pre_rl_sft dpo/latest rl/latest; do
        if [ -d "${WORK_DIR}/${sub}" ]; then
          "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload-dir "${WORK_DIR}/${sub}" "${S3_PREFIX}/${sub}" >/dev/null 2>&1 || true
          drive_mirror_path "${WORK_DIR}/${sub}" "${sub}"
        fi
      done
    done
  ) &
  SYNC_DAEMON_PID=$!
}

self_destruct_now() {
  if [ "${AUTO_DESTROY}" != "1" ]; then
    log "[auto-destroy] AUTO_DESTROY=0; leaving OVH VM alive."
    return 0
  fi
  if [ -z "${OVH_INSTANCE_ID}" ] || [ ! -f "${OVH_CONF_PATH}" ]; then
    log "[auto-destroy] WARN: Missing OVH_INSTANCE_ID or OVH_CONF_PATH=${OVH_CONF_PATH}; skipping self-destruct."
    return 0
  fi
  log "[auto-destroy] Triggering OVH VM self-destruct for ${OVH_INSTANCE_ID} (project=${OVH_PROJECT_ID})..."
  s3_upload_file "${PIPELINE_LOG}" "${S3_PREFIX}/pipeline_omega_v7.log" >/dev/null 2>&1 || true
  sleep 2
  "${PY}" "${S3_SYNC}" \
    --self-destruct \
    --ovh-conf "${OVH_CONF_PATH}" \
    --project "${OVH_PROJECT_ID}" \
    --instance-id "${OVH_INSTANCE_ID}" 2>&1 | tee -a "${PIPELINE_LOG}" || true
}

start_watchdog() {
  local max_sec=$(( MAX_HOURS * 3600 ))
  log "[watchdog] Armed hard ceiling at MAX_HOURS=${MAX_HOURS}h (${max_sec}s)"
  (
    set +e
    sleep "${max_sec}"
    log "[watchdog] HARD CEILING ${MAX_HOURS}h REACHED! Flushing checkpoints & logs to S3..."
    write_status "TIMEOUT" "max_hours_${MAX_HOURS}" "Watchdog ceiling reached; emergency sync"
    sync_milestone "emergency_timeout" || true
    self_destruct_now
  ) &
  WATCHDOG_PID=$!
}

cleanup_trap() {
  local rc=$?
  set +e
  if [ "${CLEANUP_DONE}" = "1" ]; then
    return 0
  fi
  CLEANUP_DONE=1
  stop_bg_pid "${SYNC_DAEMON_PID}"
  stop_bg_pid "${WATCHDOG_PID}"
  if [ "${rc}" -ne 0 ]; then
    log "FATAL: OMEGA v7 orchestrator exited with rc=${rc}; flushing latest checkpoints to S3!"
    write_status "FAILED" "exit_${rc}" "Exited with code ${rc}; emergency checkpoints synced"
    sync_milestone "emergency_fail" || true
  else
    log "OMEGA v7 orchestrator completed cleanly (rc=0)."
    s3_upload_file "${PIPELINE_LOG}" "${S3_PREFIX}/pipeline_omega_v7.log" >/dev/null 2>&1 || true
    s3_upload_file "${STATUS_JSON}" "${S3_PREFIX}/status.json" >/dev/null 2>&1 || true
  fi
  self_destruct_now
}
trap cleanup_trap EXIT

# ----------------------------- Phase 0: Setup ---------------------------------
setup_environment() {
  log "======================================================================"
  log "M2X OMEGA v7.1 — Multi-Day Adaptive OVH Cloud Pipeline"
  log "Backbone=${BACKBONE} | MaxHours=${MAX_HOURS}h | S3=${S3_PREFIX} | AutoDestroy=${AUTO_DESTROY}"
  log "======================================================================"

  if command -v nvidia-smi >/dev/null 2>&1; then
    NUM_GPUS="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')"
    local first_line vram_mb
    first_line="$(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits | head -n 1)"
    GPU_NAME="$(echo "${first_line}" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/,"",$1); print $1}')"
    vram_mb="$(echo "${first_line}" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/,"",$2); print int($2)}')"
    CC_RAW="$(echo "${first_line}" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/,"",$3); print $3}')"
    VRAM_GB=$(( (vram_mb + 512) / 1024 ))
    CC_ARCH="$(echo "${CC_RAW}" | tr -d '.')"
    [ -n "${CC_ARCH}" ] || CC_ARCH="70"
    log "Hardware: ${NUM_GPUS}x ${GPU_NAME} (${VRAM_GB}GB/GPU, CC=${CC_RAW}, sm_${CC_ARCH}, CPUs=$(nproc))"
  else
    log "WARN: nvidia-smi unavailable; running in CPU/dry mode."
  fi

  if [ "$(id -u)" -eq 0 ] && command -v apt-get >/dev/null 2>&1; then
    DEBIAN_FRONTEND=noninteractive apt-get -qq update || true
    DEBIAN_FRONTEND=noninteractive apt-get -qq install -y \
      build-essential cmake git curl tmux rsync python3-venv python3-dev pkg-config libssl-dev >/dev/null || true
  else
    log "[setup] Non-root uid=$(id -u); skipping apt-get (using preinstalled toolchain + uv/pip)."
  fi

  command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${VENV_DIR}/bin:${HOME}/.local/bin:${HOME}/.cargo/bin:/usr/local/cuda/bin:${PATH}"

  if [ ! -x "${VENV_DIR}/bin/python" ]; then
    uv venv -q -p 3.12 "${VENV_DIR}" --seed
  fi
  PY="${VENV_DIR}/bin/python"

  uv pip install -q -p "${PY}" boto3 ovh
  if [ -f "${OVH_S3_CREDS}" ]; then
    S3_READY=1
    log "[s3] Armed OVH S3 sync (prefix=${S3_PREFIX})"
  else
    log "[s3] WARN: ${OVH_S3_CREDS} missing; S3 sync disabled."
  fi

  start_watchdog
  start_periodic_sync_daemon
  write_status "SETUP" "packages" "Installing PyTorch, training stack, Rust m2x_sim & llama.cpp"

  local constraints_file="${WORKSPACE}/pip_constraints_omega.txt"
  if echo "${GPU_NAME}" | grep -qi "V100" || [ "${CC_ARCH}" = "70" ]; then
    log "[setup] Volta sm_70 detected -> pinning torch==2.6.0 (cu124)"
    uv pip install -q -p "${PY}" "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124
    printf 'torch==2.6.0\n' > "${constraints_file}"
  elif "${PY}" -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda)" >/dev/null 2>&1; then
    local pre_torch
    pre_torch="$("${PY}" -c "import torch; print(torch.__version__.split('+')[0])")"
    log "[setup] Reusing preinstalled CUDA PyTorch (${pre_torch}) from container."
    printf 'torch==%s\n' "${pre_torch}" > "${constraints_file}"
  else
    uv pip install -q -p "${PY}" torch --index-url https://download.pytorch.org/whl/cu128
    : > "${constraints_file}"
  fi

  uv pip install -q -p "${PY}" -c "${constraints_file}" \
    "transformers>=4.51" peft accelerate safetensors sentencepiece protobuf \
    mistral-common huggingface_hub hf_transfer gguf httpx maturin boto3 ovh numpy

  # Build Rust m2x_sim
  if ! command -v cargo >/dev/null 2>&1; then
    curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    # shellcheck disable=SC1091
    [ -f "${HOME}/.cargo/env" ] && source "${HOME}/.cargo/env"
  fi
  if ! "${PY}" -c "import m2x_sim" >/dev/null 2>&1; then
    log "[setup] Compiling Rust sim/ extension via maturin..."
    (
      cd "${ROOT}/sim"
      maturin build --release -i "${PY}"
      "${PY}" -m pip install -q --force-reinstall target/wheels/m2x_sim-*.whl
    )
  fi

  # Build llama.cpp (llama-server, llama-quantize, llama-imatrix)
  if [ ! -d "${LLAMA_CPP}" ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp "${LLAMA_CPP}"
  fi
  if [ ! -x "${LLAMA_CPP}/build/bin/llama-server" ] || [ ! -x "${LLAMA_CPP}/build/bin/llama-quantize" ] || [ ! -x "${LLAMA_CPP}/build/bin/llama-imatrix" ]; then
    if ! command -v cmake >/dev/null 2>&1; then
      log "[setup] Installing cmake/ninja via uv pip (non-root safe)..."
      uv pip install -q -p "${PY}" cmake ninja
    fi
    log "[setup] Building llama.cpp CUDA (sm_${CC_ARCH}) targets: llama-server, llama-quantize, llama-imatrix..."
    cmake -S "${LLAMA_CPP}" -B "${LLAMA_CPP}/build" \
      -DGGML_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES="${CC_ARCH}" \
      -DCMAKE_BUILD_TYPE=Release \
      -DLLAMA_CURL=OFF \
      -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_EXAMPLES=OFF
    cmake --build "${LLAMA_CPP}/build" \
      --target llama-server llama-quantize llama-imatrix \
      -j "$(nproc)"
  fi

  # Extract text-only Ministral-3-3B backbone (or download Qwen3-4B pilot)
  if [ ! -f "${BASE_TEXT_MODEL}/config.json" ]; then
    if [ "${BACKBONE}" = "ministral-3-3b" ] && [ -f "${ROOT}/sft/extract_text.py" ]; then
      log "[setup] Extracting text-only Ministral-3-3B -> ${BASE_TEXT_MODEL}"
      "${PY}" -u "${ROOT}/sft/extract_text.py" --model "${BASE_HF_ID}" --out "${BASE_TEXT_MODEL}" 2>&1 | tee -a "${PIPELINE_LOG}"
    else
      log "[setup] Downloading backbone ${BASE_HF_ID} -> ${BASE_TEXT_MODEL}"
      "${PY}" -c "from huggingface_hub import snapshot_download; snapshot_download('${BASE_HF_ID}', local_dir='${BASE_TEXT_MODEL}')" 2>&1 | tee -a "${PIPELINE_LOG}"
    fi
  fi

  # Pull dataset bundle from S3 or Drive if local train.jsonl is missing
  if [ ! -f "${DATA_DIR}/train.jsonl" ]; then
    if [ -n "${DATASET_S3_PREFIX}" ] && [ "${S3_READY}" = "1" ]; then
      log "[data] Downloading dataset bundle from s3://.../${DATASET_S3_PREFIX} -> ${DATA_DIR}"
      "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --download-all "${DATASET_S3_PREFIX}" "${DATA_DIR}" 2>&1 | tee -a "${PIPELINE_LOG}"
    elif [ -n "${DRIVE_BUNDLE_URL}" ]; then
      log "[data] Fetching dataset bundle from ${DRIVE_BUNDLE_URL}..."
      local tmp_arc="${WORKSPACE}/omega_v7_dataset_bundle.tar.gz"
      curl -fSL "${DRIVE_BUNDLE_URL}" -o "${tmp_arc}"
      tar -xzf "${tmp_arc}" -C "${DATA_DIR}"
      rm -f "${tmp_arc}"
    fi
  fi

  # Pull prior resume markers from S3 if resuming on a freshly provisioned VM
  if [ "${S3_READY}" = "1" ] && [ -z "$(ls -A "${MARKERS_DIR}" 2>/dev/null || true)" ]; then
    "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --download-all "${S3_PREFIX}/markers" "${MARKERS_DIR}" >/dev/null 2>&1 || true
  fi
}

# ----------------------------- Phase Runner -----------------------------------
run_phase_with_resume() {
  local phase_name="$1"
  local use_ddp="$2"
  shift 2
  local marker="${MARKERS_DIR}/phase_${phase_name}.done"

  if [ -f "${marker}" ]; then
    log "[resume] Phase '${phase_name}' already completed (${marker}); skipping."
    return 0
  fi

  write_status "${phase_name^^}" "running" "Executing omega_v7/train_omega_v7.py --phase ${phase_name}"
  log "=== [PHASE: ${phase_name}] Starting (ddp=${use_ddp}, gpus=${NUM_GPUS}) ==="

  if [ "${use_ddp}" = "1" ] && [ "${NUM_GPUS}" -ge 2 ]; then
    NCCL_IB_DISABLE=1 TORCH_NCCL_BLOCKING_WAIT=1 \
      "${VENV_DIR}/bin/torchrun" \
        --nproc_per_node="${NUM_GPUS}" \
        --master_port=29510 \
        "${TRAINER}" --phase "${phase_name}" "$@" 2>&1 | tee -a "${PIPELINE_LOG}"
  else
    "${PY}" -u "${TRAINER}" --phase "${phase_name}" "$@" 2>&1 | tee -a "${PIPELINE_LOG}"
  fi

  date -u '+%Y-%m-%dT%H:%M:%SZ' > "${marker}"
  sync_milestone "${phase_name}"
  log "=== [PHASE: ${phase_name}] COMPLETE & SYNCED ==="
}

# ----------------------------- Main Adaptive Pipeline -------------------------
main() {
  setup_environment

  local train_jsonl="${DATA_DIR}/train.jsonl"
  local midtrain_jsonl="${DATA_DIR}/midtrain_1_21_11.jsonl"
  local stage1_jsonl="${DATA_DIR}/stage1_foundations.jsonl"
  local stage2_jsonl="${DATA_DIR}/stage2_cf_pro_human_ttf.jsonl"
  local stage3_jsonl="${DATA_DIR}/stage3_live_living_mind.jsonl"
  local dpo_jsonl="${DATA_DIR}/dpo_verified_pairs.jsonl"
  local rl_jsonl="${DATA_DIR}/rl_groups.jsonl"
  local calib_txt="${DATA_DIR}/imatrix_calibration_512.txt"

  [ -f "${midtrain_jsonl}" ] || midtrain_jsonl="${DATA_DIR}/midtrain.jsonl"
  [ -f "${midtrain_jsonl}" ] || midtrain_jsonl="${train_jsonl}"
  [ -f "${dpo_jsonl}" ]      || dpo_jsonl="${DATA_DIR}/dpo_pairs.jsonl"
  [ -f "${stage1_jsonl}" ]   || stage1_jsonl="${train_jsonl}"
  [ -f "${stage2_jsonl}" ]   || stage2_jsonl="${train_jsonl}"
  [ -f "${stage3_jsonl}" ]   || stage3_jsonl="${train_jsonl}"

  # 1. H0-H4: Smoke test (parity, zero-context-grad, 64-example overfit, tok/s & ETA)
  run_phase_with_resume "smoke" "0" \
    --backbone "${BACKBONE}" \
    --model "${BASE_TEXT_MODEL}" \
    --work-dir "${WORK_DIR}" \
    --train "${train_jsonl}" \
    --smoke-steps 20

  # 2. H4-H8: Conditional Mid-Training (auto-skipped if dev_factual_score >= 90%)
  if [ "${SKIP_MIDTRAIN}" = "1" ]; then
    log "[midtrain] Skipped via --skip-midtrain."
    date -u '+%Y-%m-%dT%H:%M:%SZ' > "${MARKERS_DIR}/phase_midtrain.done"
  else
    run_phase_with_resume "midtrain" "1" \
      --backbone "${BACKBONE}" \
      --model "${BASE_TEXT_MODEL}" \
      --work-dir "${WORK_DIR}" \
      --train "${train_jsonl}" \
      --midtrain-data "${midtrain_jsonl}" \
      --dev-factual-score "${DEV_FACTUAL_SCORE}" \
      --resume
  fi

  # 3. H8-H26: 3-Stage Curricular SFT (DDP / FSDP) — chain midtrain LoRA if present
  local sft_extra=()
  if [ -f "${WORK_DIR}/midtrain/latest/adapter_config.json" ]; then
    log "[sft] Chaining midtrain adapter -> ${WORK_DIR}/midtrain/latest"
    sft_extra+=(--init-lora "${WORK_DIR}/midtrain/latest")
  fi
  run_phase_with_resume "sft" "1" \
    --backbone "${BACKBONE}" \
    --model "${BASE_TEXT_MODEL}" \
    --work-dir "${WORK_DIR}" \
    --train "${train_jsonl}" \
    --stage1-data "${stage1_jsonl}" \
    --stage2-data "${stage2_jsonl}" \
    --stage3-data "${stage3_jsonl}" \
    --resume \
    "${sft_extra[@]}"

  # 4. H26-H36: Same-State Verified DPO (optional --simpo ablation)
  if [ -f "${dpo_jsonl}" ]; then
    local dpo_extra=()
    [ "${USE_SIMPO}" = "1" ] && dpo_extra+=(--simpo)
    run_phase_with_resume "dpo" "0" \
      --backbone "${BACKBONE}" \
      --model "${BASE_TEXT_MODEL}" \
      --work-dir "${WORK_DIR}" \
      --dpo-data "${dpo_jsonl}" \
      --anchor-data "${train_jsonl}" \
      --dpo-beta 0.1 \
      --resume \
      "${dpo_extra[@]}"
  else
    log "[dpo] WARN: ${dpo_jsonl} not found; skipping DPO phase."
  fi

  # 5. H36-H58: Logprob-Parity-Verified Dr.GRPO (R1 + R2)
  if [ -f "${rl_jsonl}" ]; then
    run_phase_with_resume "rl" "0" \
      --backbone "${BACKBONE}" \
      --model "${BASE_TEXT_MODEL}" \
      --work-dir "${WORK_DIR}" \
      --rl-groups "${rl_jsonl}" \
      --anchor-data "${train_jsonl}" \
      --rl-beta-kl 0.02 \
      --resume
  else
    log "[rl] WARN: ${rl_jsonl} not found; skipping RL phase."
  fi

  # 6. Export IMatrix + Q8_0, Q5_K_M, Q5_K_M_io6, Q4_K_M + Integrity Verification
  local export_extra=()
  [ -f "${calib_txt}" ] && export_extra+=(--calibration-txt "${calib_txt}")
  run_phase_with_resume "export" "0" \
    --backbone "${BACKBONE}" \
    --model "${BASE_TEXT_MODEL}" \
    --work-dir "${WORK_DIR}" \
    --train "${train_jsonl}" \
    --llama-cpp-dir "${LLAMA_CPP}" \
    --out-models-dir "${MODELS_DIR}" \
    --model-prefix "${MODEL_PREFIX}" \
    "${export_extra[@]}"

  # Upload all 4 GGUFs + SHA256s immediately after export
  write_status "UPLOAD" "ggufs" "Uploading Q8_0, Q5_K_M, Q5_K_M_io6, Q4_K_M GGUFs to OVH S3"
  for q in Q8_0 Q5_K_M Q5_K_M_io6 Q4_K_M; do
    local gfile="${MODELS_DIR}/${MODEL_PREFIX}-${q}.gguf"
    if [ -f "${gfile}" ]; then
      s3_upload_file "${gfile}" "${S3_PREFIX}/models/$(basename "${gfile}")"
      s3_verify_file "${gfile}" "${S3_PREFIX}/models/$(basename "${gfile}")"
      [ -f "${gfile}.sha256" ] && s3_upload_file "${gfile}.sha256" "${S3_PREFIX}/models/$(basename "${gfile}").sha256" || true
      drive_mirror_path "${gfile}" "models/$(basename "${gfile}")"
    fi
  done
  [ -f "${MODELS_DIR}/${MODEL_PREFIX}_export_manifest.json" ] && \
    s3_upload_file "${MODELS_DIR}/${MODEL_PREFIX}_export_manifest.json" "${S3_PREFIX}/models/${MODEL_PREFIX}_export_manifest.json" || true

  # 7. Adaptive Gate Check (H72 -> H168 extension decision on quick24 --pilot omega)
  local q5_gguf="${MODELS_DIR}/${MODEL_PREFIX}-Q5_K_M_io6.gguf"
  [ -f "${q5_gguf}" ] || q5_gguf="${MODELS_DIR}/${MODEL_PREFIX}-Q5_K_M.gguf"
  if [ -f "${q5_gguf}" ] && [ -f "${ROOT}/bench_omega/run_omega_sim_bench.py" ]; then
    write_status "GATE" "quick24" "Evaluating milestone on OMEGA BENCH v2 quick24 (--pilot omega)"
    "${PY}" -u "${TRAINER}" \
      --phase gate \
      --work-dir "${WORK_DIR}" \
      --llama-cpp-dir "${LLAMA_CPP}" \
      --gate-gguf "${q5_gguf}" \
      --gate-tag "${MODEL_PREFIX}_h72" \
      --elapsed-hours "$(elapsed_hours)" \
      --max-hours "${MAX_HOURS}" 2>&1 | tee -a "${PIPELINE_LOG}" || true
    sync_milestone "gate"
  fi

  # 8. Final Full OMEGA BENCH v2 Sim Evaluation Across All 4 Quantizations
  if [ -f "${ROOT}/bench_omega/run_omega_sim_bench.py" ]; then
    write_status "BENCH" "omega_sim_v2" "Running OMEGA BENCH v2 Sim across Q8_0, Q5_K_M, Q5_K_M_io6, Q4_K_M"
    local bench_dir="${WORK_DIR}/bench_omega"
    mkdir -p "${bench_dir}"
    local bench_args=()
    for q in Q8_0 Q5_K_M Q5_K_M_io6 Q4_K_M; do
      local gfile="${MODELS_DIR}/${MODEL_PREFIX}-${q}.gguf"
      [ -f "${gfile}" ] && bench_args+=(--gguf "${MODEL_PREFIX}_${q}=${gfile}")
    done
    if [ "${#bench_args[@]}" -gt 0 ]; then
      CUDA_VISIBLE_DEVICES=0 "${PY}" -u "${ROOT}/bench_omega/run_omega_sim_bench.py" \
        "${bench_args[@]}" \
        --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
        --pilot omega \
        --subset "${BENCH_SUBSET}" \
        --workers "${BENCH_WORKERS}" \
        --reps 1 \
        --temp 0.0 \
        --port "${LLAMA_PORT}" \
        --out-json "${bench_dir}/omega_v2_sim_all_quants.json" \
        --out-md "${bench_dir}/omega_v2_sim_all_quants.md" \
        2>&1 | tee -a "${PIPELINE_LOG}" || log "WARN: OMEGA BENCH v2 Sim exited non-zero"
      s3_upload_dir "${bench_dir}" "${S3_PREFIX}/bench_omega" || true
      drive_mirror_path "${bench_dir}" "bench_omega"
    fi
  fi

  # 9. Final DONE Manifest & S3 Verification
  printf 'DONE_OMEGA_V7 %s elapsed=%sh\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$(elapsed_hours)" > "${WORK_DIR}/DONE"
  s3_upload_file "${WORK_DIR}/DONE" "${S3_PREFIX}/DONE" || true
  write_status "DONE" "completed" "M2X OMEGA v7.1 pipeline finished & verified in OVH S3"
  log "======================================================================"
  log "M2X OMEGA v7.1 COMPLETE! All models & OMEGA BENCH v2 reports synced."
  log "======================================================================"
}

main "$@"
