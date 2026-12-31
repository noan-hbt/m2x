#!/usr/bin/env bash
# ==============================================================================
# M2X-LUMEN — OVH2 Autonomous 3-Phase Pipeline (L40S 46GB / H100 80GB / H200 141GB)
# ==============================================================================
# Retires bench_omega_v3: primary evaluation gate across every phase is
# DiamondBench v1 (diamondbench_v1/run_diamondbench_v1.py: --reps 1 fast gate,
# --reps 3 final gate) + optional M2X Frontier Board HTML generation.
#
# Selectable via LUMEN_PHASE=1|2|3|all:
#   Stage 0: Bootstrap + GPU-tier auto-config + decontam_69 zero-leak audit
#            + DiamondBench v1 offline witness + v10 incumbent baseline
#   Phase 1: $0 Test-Time Ablation on v10 final
#            (Bo1 vs Dynamic State-GBNF vs Dream-Before-Act Bo4)
#   Phase 2: v11-RL (Hint-Annealed GRPO + PAIRED + Token-PRM + QAT-RL
#            + AlphaZero Distill) + 5-quant export + SHA-256 + final gate
#   Phase 3: M2X-LUMEN Upcycling (Retro-Looped Core R=1..4 + 32 Slots
#            + DiffAttn + MTP-4) + ggml_looped/coconut manifest + final gate
#
# Strict bash safety: LF line endings, set -euo pipefail, zero secrets logged.
# ==============================================================================
set -euo pipefail

# ----------------------------- Workspace & Env --------------------------------
if [ -n "${WORKSPACE:-}" ] && [ -d "${WORKSPACE}" ] && [ -w "${WORKSPACE}" ]; then
  :
elif [ -d /workspace ] && [ -w /workspace ]; then
  WORKSPACE="/workspace"
elif [ ! -e /workspace ] && mkdir -p /workspace 2>/dev/null && [ -w /workspace ]; then
  WORKSPACE="/workspace"
else
  WORKSPACE="/tmp/m2x_lumen_ws"
  mkdir -p "${WORKSPACE}"
fi
export WORKSPACE
export HOME="${WORKSPACE}"
export CARGO_HOME="${WORKSPACE}/.cargo"
export RUSTUP_HOME="${WORKSPACE}/.rustup"

NODE_DIR="$(find "${WORKSPACE}/node_pkg" -maxdepth 1 -type d -name 'node-*' 2>/dev/null | head -n 1 || true)"
if [ -n "${NODE_DIR}" ] && [ -d "${NODE_DIR}/bin" ]; then
  export PATH="${NODE_DIR}/bin:${PATH}"
fi
export PATH="${WORKSPACE}/venv/bin:${WORKSPACE}/.local/bin:${CARGO_HOME}/bin:/usr/local/cuda/bin:${PATH}"
export PYTHONIOENCODING="utf-8"
export PYTHONUNBUFFERED="1"
export TOKENIZERS_PARALLELISM="false"
# Proven L40S 46GB lesson: expandable_segments alone (no max_split_size_mb conflict).
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# ----------------------------- Config & Overrides -----------------------------
# Default to Phase 2 (v11-RL standard GGUF, directly runnable on stock llama.cpp & live MC).
LUMEN_PHASE="${LUMEN_PHASE:-2}"
case "${LUMEN_PHASE}" in
  1|2|3|all) ;;
  *)
    printf 'FATAL: invalid LUMEN_PHASE=%s (expected 1|2|3|all)\n' "${LUMEN_PHASE}" >&2
    exit 1
    ;;
esac

S3_BUCKET="${S3_BUCKET:-m2x-omega-v9-3}"
S3_PREFIX="${S3_PREFIX:-lumen_ovh2}"
LAUNCH_S3_PREFIX="${LAUNCH_S3_PREFIX:-lumen_launch}"
V10_BASE_HF_S3="${V10_BASE_HF_S3:-omega_v10_ovh2/winner_hf_final}"
MODEL_PREFIX="${MODEL_PREFIX:-m2x_lumen}"
BACKBONE="${BACKBONE:-ministral-3-3b}"

ROOT="${WORKSPACE}/m2x"
WORK_DIR="${WORKSPACE}/runs/lumen"
MODELS_DIR="${WORKSPACE}/models/lumen"
DATA_DIR="${WORK_DIR}/data"
V10_BASE_HF="${WORKSPACE}/models/v10_final_hf"
LLAMA_CPP="${WORKSPACE}/llama.cpp"
BENCH_DIR="${WORK_DIR}/bench"
SENTINEL_DIR="${WORK_DIR}/sentinels"
PIPELINE_LOG="${WORK_DIR}/pipeline_lumen.log"
MANIFEST_DIR="${WORK_DIR}/manifests"
BOARD_DIR="${WORK_DIR}/frontier_board"
OVH2_S3_CREDS="${WORKSPACE}/.ovh2_s3_creds.json"

DIAMOND_REPS_FAST="${DIAMOND_REPS_FAST:-1}"
DIAMOND_REPS_FINAL="${DIAMOND_REPS_FINAL:-3}"
DIAMOND_WORKERS="${DIAMOND_WORKERS:-8}"
DIAMOND_PORT="${DIAMOND_PORT:-8097}"
RL_PORT="${RL_PORT:-8100}"
BEST_OF_N="${BEST_OF_N:-8}"
ROLLOUT_WORKERS="${ROLLOUT_WORKERS:-4}"
USE_LEGACY_RL_ROLLOUT="${USE_LEGACY_RL_ROLLOUT:-0}"
IMAT_CHUNKS="${IMAT_CHUNKS:-512}"
TTC_K="${TTC_K:-4}"
TTC_TEMP="${TTC_TEMP:-0.45}"
RL_ROUNDS="${RL_ROUNDS:-3}"
EXPORT_MODE="${EXPORT_MODE:-standard_gguf}"
BUILD_FRONTIER_BOARD="${BUILD_FRONTIER_BOARD:-1}"
SKIP_SETUP="${SKIP_SETUP:-0}"
DRY_RUN_CHECK="${DRY_RUN_CHECK:-0}"

mkdir -p "${WORK_DIR}" "${MODELS_DIR}" "${DATA_DIR}" "${BENCH_DIR}" \
  "${SENTINEL_DIR}" "${MANIFEST_DIR}" "${BOARD_DIR}" "${WORK_DIR}/merged" "${V10_BASE_HF}"

log() {
  local ts msg
  ts="$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  msg="[${ts}] $*"
  printf '%s\n' "${msg}" | tee -a "${PIPELINE_LOG}"
}

sentinel_fp() {
  local name="$1"
  case "${name}" in
    stage0_bootstrap) printf '%s' "${STAGE0_BOOTSTRAP_FP:-}" ;;
    stage0_*)         printf '%s' "${STAGE0_FINGERPRINT:-}" ;;
    *)                printf '%s' "${RUN_FINGERPRINT:-}" ;;
  esac
}

has_sentinel() {
  local sfile="${SENTINEL_DIR}/$1.done"
  local fp
  fp="$(sentinel_fp "$1")"
  [ -s "${sfile}" ] || return 1
  if [ -n "${fp}" ] && grep -q "fp=" "${sfile}" 2>/dev/null; then
    grep -q "fp=${fp}" "${sfile}" 2>/dev/null || return 1
  fi
  return 0
}

mark_sentinel() {
  local name="$1" detail="${2:-ok}"
  local tmp="${SENTINEL_DIR}/${name}.done.tmp"
  local fp
  fp="$(sentinel_fp "${name}")"
  printf '%s fp=%s phase=%s %s\n' \
    "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "${fp:-init}" "${LUMEN_PHASE}" "${detail}" > "${tmp}"
  mv -f "${tmp}" "${SENTINEL_DIR}/${name}.done"
  log "[sentinel] ${name}.done (${detail})"
  upload_s3_file "${SENTINEL_DIR}/${name}.done" "sentinels/${name}.done"
}

if [ "${DRY_RUN_CHECK}" = "1" ]; then
  log "[dry-run-check] colab/run_ovh2_lumen.sh OK (phase=${LUMEN_PHASE}, bucket=${S3_BUCKET}, prefix=${S3_PREFIX})"
  exit 0
fi

# ----------------------------- GPU Profile Auto-Detect ------------------------
GPU_NAME="cpu"
GPU_VRAM_MB=0
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo unknown)"
  raw_vram="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d '[:space:]' || true)"
  if [[ "${raw_vram}" =~ ^[0-9]+$ ]]; then
    GPU_VRAM_MB="${raw_vram}"
  else
    log "[gpu-warn] non-numeric nvidia-smi memory.total='${raw_vram}', defaulting GPU_VRAM_MB=0"
    GPU_VRAM_MB=0
  fi
fi

# Default SAFE L40S 46GB envelope: proven zero-OOM settings.
GPU_TIER="l40s_46g"
FULL_GC="${FULL_GC:-1}"
SFT_FULL_GC="${SFT_FULL_GC:-1}"
TOK_BUDGET="${TOK_BUDGET:-4096}"
RL_TOK_BUDGET="${RL_TOK_BUDGET:-2048}"
SFT_MB="${SFT_MB:-4096}"
RL_BS="${RL_BS:-6}"
RL_SLOTS="${RL_SLOTS:-10}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-4096}"
RL_L_FIX="${RL_L_FIX:-288}"

if [ "${GPU_VRAM_MB}" -ge 120000 ]; then
  GPU_TIER="h200_141g"
  FULL_GC="${FORCE_RL_FULL_GC:-1}"
  SFT_FULL_GC="${FORCE_SFT_FULL_GC:-0}"
  TOK_BUDGET="${TOK_BUDGET_OVERRIDE:-16384}"
  RL_TOK_BUDGET="${RL_TOK_BUDGET_OVERRIDE:-12288}"
  SFT_MB="${SFT_MB_OVERRIDE:-16384}"
  RL_BS="${RL_BS_OVERRIDE:-32}"
  RL_SLOTS="${RL_SLOTS_OVERRIDE:-24}"
elif [ "${GPU_VRAM_MB}" -ge 70000 ]; then
  GPU_TIER="h100_80g"
  FULL_GC="${FORCE_RL_FULL_GC:-1}"
  SFT_FULL_GC="${FORCE_SFT_FULL_GC:-0}"
  TOK_BUDGET="${TOK_BUDGET_OVERRIDE:-8192}"
  RL_TOK_BUDGET="${RL_TOK_BUDGET_OVERRIDE:-6144}"
  SFT_MB="${SFT_MB_OVERRIDE:-8192}"
  RL_BS="${RL_BS_OVERRIDE:-16}"
  RL_SLOTS="${RL_SLOTS_OVERRIDE:-16}"
fi

export M2X_GRADIENT_CHECKPOINTING_ALL_LAYERS="${FULL_GC}"
export M2X_GC_REENTRANT="0"
export M2X_TOKEN_BUDGET="${TOK_BUDGET}"
export M2X_RL_TOKEN_BUDGET="${RL_TOK_BUDGET}"
export M2X_DYNAMIC_TOK_BATCH="1"
export S3_BUCKET S3_PREFIX BACKBONE GPU_TIER
STAGE0_BOOTSTRAP_FP="$(python3 -c 'import hashlib,os; h=hashlib.sha256(); [h.update(os.environ.get(k,"").encode()) for k in ("BACKBONE","GPU_TIER")]; print(h.hexdigest()[:12])' 2>/dev/null || echo "local")"
export STAGE0_BOOTSTRAP_FP

log "=== M2X-LUMEN OVH2 START | phase=${LUMEN_PHASE} | gpu='${GPU_NAME}' (${GPU_VRAM_MB} MiB, tier=${GPU_TIER}) | FULL_GC=${FULL_GC} RL_TOK_BUDGET=${RL_TOK_BUDGET} RL_BS=${RL_BS} s3=${S3_BUCKET}/${S3_PREFIX} ==="

# ----------------------------- S3 Helpers & Cleanup ---------------------------
if [ -n "${OVH2_S3_CREDS_B64:-}" ]; then
  (
    umask 077
    python3 -c 'import base64, os; p=os.path.join(os.environ["WORKSPACE"], ".ovh2_s3_creds.json"); fd=os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600); os.write(fd, base64.b64decode(os.environ["OVH2_S3_CREDS_B64"])); os.close(fd); os.chmod(p, 0o600)'
  )
  unset OVH2_S3_CREDS_B64
fi

if [ -f "${OVH2_S3_CREDS}" ]; then
  python3 - <<'PYEOF'
import json, os, pathlib, sys
creds_path = pathlib.Path(os.environ["WORKSPACE"]) / ".ovh2_s3_creds.json"
env_bucket = os.environ.get("S3_BUCKET", "")
try:
    creds_data = json.loads(creds_path.read_text(encoding="utf-8"))
    creds_bucket = creds_data.get("bucket")
except Exception as exc:
    print(f"[WARN] Could not verify bucket in .ovh2_s3_creds.json: {type(exc).__name__}", file=sys.stderr, flush=True)
    raise SystemExit(0)
if creds_bucket and env_bucket and creds_bucket != env_bucket:
    print(
        f"[WARN] S3_BUCKET mismatch: env S3_BUCKET={env_bucket!r} != .ovh2_s3_creds.json bucket={creds_bucket!r}. "
        f"ovh_s3_sync.py always uploads to creds['bucket'] ({creds_bucket!r}).",
        file=sys.stderr,
        flush=True,
    )
PYEOF
fi

S3_SYNC="${ROOT}/colab/ovh_s3_sync.py"
PY="${WORKSPACE}/venv/bin/python"
[ -x "${PY}" ] || PY="$(command -v python3)"

upload_s3_file() {
  local src="$1" key="$2"
  [ -s "${src}" ] || return 0
  [ -f "${OVH2_S3_CREDS}" ] && [ -f "${S3_SYNC}" ] || return 0
  "${PY}" "${S3_SYNC}" --creds "${OVH2_S3_CREDS}" --bucket "${S3_BUCKET}" \
    --upload "${src}" "${S3_PREFIX}/${key}" >>"${PIPELINE_LOG}" 2>&1 || \
  "${PY}" "${S3_SYNC}" --creds "${OVH2_S3_CREDS}" \
    --upload "${src}" "${S3_PREFIX}/${key}" >>"${PIPELINE_LOG}" 2>&1 || true
}

upload_s3_dir() {
  local src="$1" key="$2"
  [ -d "${src}" ] || return 0
  [ -f "${OVH2_S3_CREDS}" ] && [ -f "${S3_SYNC}" ] || return 0
  "${PY}" "${S3_SYNC}" --creds "${OVH2_S3_CREDS}" --bucket "${S3_BUCKET}" \
    --upload-dir "${src}" "${S3_PREFIX}/${key}" >>"${PIPELINE_LOG}" 2>&1 || \
  "${PY}" "${S3_SYNC}" --creds "${OVH2_S3_CREDS}" \
    --upload-dir "${src}" "${S3_PREFIX}/${key}" >>"${PIPELINE_LOG}" 2>&1 || true
}

ACTIVE_SERVER_PID=""
cleanup_on_exit() {
  if [ -n "${ACTIVE_SERVER_PID:-}" ]; then
    kill "${ACTIVE_SERVER_PID}" 2>/dev/null || true
    wait "${ACTIVE_SERVER_PID}" 2>/dev/null || true
  fi
  upload_s3_file "${PIPELINE_LOG}" "pipeline_lumen.log"
}
trap cleanup_on_exit EXIT

# ----------------------------- GPU & Server Helpers ---------------------------
stop_llama_and_wait() {
  local pid="${1:-}"
  if [ -n "${pid}" ]; then
    kill "${pid}" 2>/dev/null || true
    for _ in $(seq 1 15); do
      kill -0 "${pid}" 2>/dev/null || break
      sleep 1
    done
    kill -9 "${pid}" 2>/dev/null || true
    wait "${pid}" 2>/dev/null || true
  fi
  ACTIVE_SERVER_PID=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    for _ in $(seq 1 30); do
      local used_mb
      used_mb="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d '[:space:]' || true)"
      if [[ "${used_mb}" =~ ^[0-9]+$ ]] && [ "${used_mb}" -lt 1500 ]; then
        log "[gpu-handoff] VRAM clear (${used_mb} MiB used < 1500 MiB)"
        return 0
      fi
      sleep 1
    done
  fi
  sleep 2
}

wait_for_server() {
  local port="$1" tries="${2:-90}"
  for _ in $(seq 1 "${tries}"); do
    python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${port}/health', timeout=2)" >/dev/null 2>&1 && return 0
    sleep 1
  done
  log "FATAL: llama-server on port ${port} failed health check"
  return 1
}

hf_to_q8() {
  local name="$1" src_dir="$2" base_dir="${3:-${V10_BASE_HF}}"
  local f16="${WORK_DIR}/merged/${name}-F16.gguf"
  local q8="${WORK_DIR}/merged/${name}-Q8_0.gguf"
  local m_hf="${WORK_DIR}/merged/${name}_hf"
  [ -s "${q8}" ] && [ -f "${m_hf}/config.json" ] && return 0
  mkdir -p "${WORK_DIR}/merged"
  if [ -f "${src_dir}/adapter_config.json" ]; then
    rm -rf "${m_hf}"
    "${PY}" -u - "${base_dir}" "${src_dir}" "${m_hf}" "${BACKBONE}" <<'PYEOF'
import os, pathlib, sys
sys.path.insert(0, os.path.join(os.environ["WORKSPACE"], "m2x"))
import omega_v7.train_omega_v7 as om
st = om.detect_gpu_strategy(override="auto", backbone=sys.argv[4])
om.merge_adapter_clean(sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), st)
PYEOF
    src_dir="${m_hf}"
  elif [ -f "${src_dir}/config.json" ] && [ "${src_dir}" != "${m_hf}" ]; then
    rm -rf "${m_hf}"
    ln -s "${src_dir}" "${m_hf}"
  fi
  "${PY}" -u "${LLAMA_CPP}/convert_hf_to_gguf.py" "${src_dir}" --outfile "${f16}" --outtype f16
  "${LLAMA_CPP}/build/bin/llama-quantize" "${f16}" "${q8}" Q8_0
  rm -f "${f16}"
}

run_diamondbench_gate() {
  local name="$1" q8="$2" reps="${3:-${DIAMOND_REPS_FAST}}" gbnf_flag="${4:-0}"
  local tag="${name}_r${reps}"
  local out_json="${BENCH_DIR}/${tag}_diamond.json"
  local out_md="${BENCH_DIR}/${tag}_diamond.md"
  local out_html="${BENCH_DIR}/${tag}_diamond.html"
  if [ -s "${out_json}" ]; then
    log "[diamondbench] cached ${out_json}"
    return 0
  fi
  local extra_flags=()
  if [ "${gbnf_flag}" = "1" ]; then
    extra_flags+=(--gbnf)
  fi
  if [ -s "${BENCH_DIR}/v10_final_r${reps}_diamond.json" ] && [ "${name}" != "v10_final" ]; then
    extra_flags+=(--compare-json "${BENCH_DIR}/v10_final_r${reps}_diamond.json" --baseline "v10_final")
  fi
  log "[eval:diamondbench_v1] ${name} (reps=${reps}, workers=${DIAMOND_WORKERS}, gbnf=${gbnf_flag})..."
  "${PY}" -B -u "${ROOT}/diamondbench_v1/run_diamondbench_v1.py" \
    --gguf "${name}=${q8}" \
    --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
    --reps "${reps}" --workers "${DIAMOND_WORKERS}" --temp 0.0 --port "${DIAMOND_PORT}" \
    "${extra_flags[@]+"${extra_flags[@]}"}" \
    --out-json "${out_json}" --out-md "${out_md}" --out-html "${out_html}" \
    >"${BENCH_DIR}/${tag}_diamond.log" 2>&1 || log "[diamondbench-warn] ${name} exited non-zero"
  upload_s3_file "${out_json}" "bench/${tag}_diamond.json"
  upload_s3_file "${out_md}" "bench/${tag}_diamond.md"
  upload_s3_file "${out_html}" "bench/${tag}_diamond.html"
}

maybe_build_frontier_board() {
  local label="$1"
  [ "${BUILD_FRONTIER_BOARD}" = "1" ] || return 0
  [ -f "${ROOT}/frontier_board/build_frontier_board.py" ] || return 0
  local out_html="${BOARD_DIR}/frontier_board_${label}.html"
  local out_json="${BOARD_DIR}/frontier_board_${label}.json"
  local out_md="${BOARD_DIR}/frontier_board_${label}.md"
  local extra_args=()
  local meta_file="${BENCH_DIR}/p1_ttc_ablation_meta.json"
  if [ -s "${meta_file}" ]; then
    extra_args+=(--meta "${meta_file}")
  fi
  log "[frontier-board] Generating M2X Frontier Board HTML (${label})..."
  "${PY}" -B -u "${ROOT}/frontier_board/build_frontier_board.py" \
    --diamond-dir "${BENCH_DIR}" \
    "${extra_args[@]+"${extra_args[@]}"}" \
    --title "M2X-LUMEN Frontier Board (${label})" \
    --out-html "${out_html}" \
    --out-json "${out_json}" \
    --out-md "${out_md}" >>"${PIPELINE_LOG}" 2>&1 || log "[frontier-board-warn] generation skipped"
  upload_s3_file "${out_html}" "frontier_board/frontier_board_${label}.html"
  upload_s3_file "${out_json}" "frontier_board/frontier_board_${label}.json"
  upload_s3_file "${out_md}" "frontier_board/frontier_board_${label}.md"
}

export_gguf_5quants_and_manifest() {
  local hf_dir="$1" prefix="$2" mode="${3:-${EXPORT_MODE}}" out_s3_sub="${4:-models}" lumen_ckpt="${5:-}" retro_cfg_json="${6:-}"
  local f16="${MODELS_DIR}/${prefix}-F16.gguf"
  local imat="${MODELS_DIR}/${prefix}.imatrix.gguf"
  local manifest_path="${MANIFEST_DIR}/${prefix}_lumen_export_manifest.json"
  mkdir -p "${MODELS_DIR}" "${MANIFEST_DIR}"
  log "[export] ${prefix}: mode=${mode} HF -> F16 -> imatrix ${IMAT_CHUNKS} -> 5 quants"
  "${PY}" -u "${LLAMA_CPP}/convert_hf_to_gguf.py" "${hf_dir}" --outfile "${f16}" --outtype f16
  "${LLAMA_CPP}/build/bin/llama-quantize" "${f16}" "${MODELS_DIR}/${prefix}-Q8_0.gguf" Q8_0
  sha256sum "${MODELS_DIR}/${prefix}-Q8_0.gguf" > "${MODELS_DIR}/${prefix}-Q8_0.gguf.sha256"
  upload_s3_file "${MODELS_DIR}/${prefix}-Q8_0.gguf" "${out_s3_sub}/${prefix}-Q8_0.gguf"
  upload_s3_file "${MODELS_DIR}/${prefix}-Q8_0.gguf.sha256" "${out_s3_sub}/${prefix}-Q8_0.gguf.sha256"

  "${LLAMA_CPP}/build/bin/llama-imatrix" -m "${f16}" -f "${IMAT_TXT}" -o "${imat}" -ngl 99 -c 2048 --chunks "${IMAT_CHUNKS}"
  for q in Q6_K Q5_K_M Q4_K_M; do
    local og="${MODELS_DIR}/${prefix}-${q}.gguf"
    "${LLAMA_CPP}/build/bin/llama-quantize" --imatrix "${imat}" "${f16}" "${og}" "${q}"
    sha256sum "${og}" > "${og}.sha256"
    upload_s3_file "${og}" "${out_s3_sub}/$(basename "${og}")"
    upload_s3_file "${og}.sha256" "${out_s3_sub}/$(basename "${og}").sha256"
  done
  local mix_q="${MODELS_DIR}/${prefix}-Q4_K_M_sens_Q6K.gguf"
  "${LLAMA_CPP}/build/bin/llama-quantize" --imatrix "${imat}" \
    --tensor-type "token_embd=q6_K" --tensor-type "output=q6_K" \
    --tensor-type "ffn_down=q6_K" --tensor-type "attn_output=q6_K" \
    "${f16}" "${mix_q}" Q4_K_M || log "[quant-warn] mixed tensor-type fallback skipped"
  if [ -s "${mix_q}" ]; then
    sha256sum "${mix_q}" > "${mix_q}.sha256"
    upload_s3_file "${mix_q}" "${out_s3_sub}/$(basename "${mix_q}")"
    upload_s3_file "${mix_q}.sha256" "${out_s3_sub}/$(basename "${mix_q}").sha256"
  fi
  rm -f "${f16}"

  local m_extra=()
  if [ -n "${retro_cfg_json}" ] && [ -f "${retro_cfg_json}" ]; then
    m_extra+=(--retro-config-json "${retro_cfg_json}")
  fi
  if [ -n "${lumen_ckpt}" ]; then
    m_extra+=(--lumen-checkpoint "${lumen_ckpt}")
  fi
  if [ "${REQUIRE_ALL_QUANTS:-0}" = "1" ] || [ -s "${mix_q}" ]; then
    m_extra+=(--require-all-quants)
  fi
  "${PY}" -B -u "${ROOT}/lumen/lumen_export.py" \
    --mode "${mode}" \
    --model-name "${prefix}" \
    --model-dir "${hf_dir}" \
    --gguf-dir "${MODELS_DIR}" \
    --out-manifest "${manifest_path}" \
    "${m_extra[@]+"${m_extra[@]}"}" 2>&1 | tee -a "${PIPELINE_LOG}"
  upload_s3_file "${manifest_path}" "${out_s3_sub}/$(basename "${manifest_path}")"
}

# ----------------------------- Stage 0: Bootstrap -----------------------------
if [ "${SKIP_SETUP}" != "1" ] && ! has_sentinel "stage0_bootstrap"; then
  log "=== [Stage 0] Bootstrap, S3 Pull (${S3_BUCKET}), Toolchains ==="
  python3 -c 'import boto3' >/dev/null 2>&1 || python3 -m pip install -q --user boto3

  if [ -f "${OVH2_S3_CREDS}" ]; then
    python3 - <<'PYEOF'
import inspect, json, os, pathlib, shutil, sys, tarfile, time, urllib.request, boto3
from botocore.config import Config

ws = pathlib.Path(os.environ["WORKSPACE"])
bucket_override = os.environ.get("S3_BUCKET", "m2x-omega-v9-3")
launch_pfx = os.environ.get("LAUNCH_S3_PREFIX", "lumen_launch").rstrip("/")

def safe_extract_tar(tf, dst):
    if hasattr(tarfile, "data_filter"):
        tf.extractall(dst, filter="data")
    else:
        tf.extractall(dst)

def make_s3(creds):
    kw = {
        "signature_version": "s3v4",
        "s3": {"addressing_style": "path"},
        "retries": {"max_attempts": 8, "mode": "standard"},
        "connect_timeout": 30,
        "read_timeout": 300,
    }
    sig = inspect.signature(Config.__init__)
    if "request_checksum_calculation" in sig.parameters:
        kw["request_checksum_calculation"] = "when_required"
    if "response_checksum_validation" in sig.parameters:
        kw["response_checksum_validation"] = "when_required"
    return boto3.client(
        "s3",
        endpoint_url=creds["endpoint_url"],
        region_name=creds["region"],
        aws_access_key_id=creds["access_key"],
        aws_secret_access_key=creds["secret_key"],
        config=Config(**kw),
    )

def dl_retry(creds, key, dst, tries=6):
    b = creds.get("bucket") or bucket_override
    last = None
    for att in range(1, tries + 1):
        try:
            make_s3(creds).download_file(b, key, str(dst))
            return
        except Exception as exc:
            last = exc
            print(f"[s3-retry] {key} {att}/{tries}: {type(exc).__name__}", flush=True)
            time.sleep(min(15, 2 * att))
    raise last

creds = json.loads((ws / ".ovh2_s3_creds.json").read_text(encoding="utf-8"))
s3 = make_s3(creds)
creds_bucket = creds.get("bucket")
if creds_bucket and bucket_override and creds_bucket != bucket_override:
    print(
        f"[WARN] S3_BUCKET mismatch: env S3_BUCKET={bucket_override!r} != .ovh2_s3_creds.json bucket={creds_bucket!r}. "
        f"Using creds['bucket'] ({creds_bucket!r}).",
        file=sys.stderr,
        flush=True,
    )
bucket = creds_bucket or bucket_override

m2x = ws / "m2x"
m2x.mkdir(parents=True, exist_ok=True)
if not (m2x / "sim" / "data" / "mc.json").is_file():
    arc = ws / "m2x_lumen_bundle.tar.gz"
    dl_retry(creds, f"{launch_pfx}/m2x_lumen_bundle.tar.gz", arc)
    with tarfile.open(arc, "r:gz") as tf:
        safe_extract_tar(tf, m2x)
    arc.unlink(missing_ok=True)
assert (m2x / "sim" / "data" / "mc.json").is_file(), "FATAL: missing sim/data/mc.json"

d_dst = ws / "runs" / "lumen" / "data"
d_dst.mkdir(parents=True, exist_ok=True)
data_required = (
    "lumen_rl_bank.jsonl",
    "lumen_upcycle_train.jsonl",
    "lumen_anchor.jsonl",
    "imatrix_calibration_512.txt",
)
if any(not (d_dst / fn).is_file() for fn in data_required):
    darc = ws / "lumen_data_pack.tar.gz"
    dl_retry(creds, f"{launch_pfx}/lumen_data_pack.tar.gz", darc)
    with tarfile.open(darc, "r:gz") as tf:
        safe_extract_tar(tf, d_dst)
    darc.unlink(missing_ok=True)

imat_dst = d_dst / "imatrix_calibration_512.txt"
if not imat_dst.is_file():
    print(f"[stage0] imatrix_calibration_512.txt missing after pack unpack; fetching standalone from {launch_pfx}/", flush=True)
    dl_retry(creds, f"{launch_pfx}/imatrix_calibration_512.txt", imat_dst)

# Verify active-phase required JSONLs inside d_dst (and report nested paths clearly if wrapped in a subdir).
active_phase = os.environ.get("LUMEN_PHASE", "all")
use_legacy = os.environ.get("USE_LEGACY_RL_ROLLOUT", "0") == "1"
phase_req = []
if active_phase in ("2", "all"):
    phase_req.append("lumen_anchor.jsonl")
    if use_legacy:
        phase_req.append("lumen_rl_bank.jsonl")
if active_phase in ("3", "all"):
    for fn in ("lumen_upcycle_train.jsonl", "lumen_anchor.jsonl"):
        if fn not in phase_req:
            phase_req.append(fn)
missing_msgs = []
for fn in phase_req:
    target = d_dst / fn
    if not target.is_file() or target.stat().st_size == 0:
        nested = sorted(
            str(p.relative_to(d_dst))
            for p in d_dst.rglob(fn)
            if p.is_file() and p != target
        )
        if nested:
            missing_msgs.append(f"{fn} (found nested at: {', '.join(nested)})")
        else:
            missing_msgs.append(fn)
if missing_msgs:
    raise SystemExit(
        f"FATAL: Stage 0 data pack missing required JSONL(s) for LUMEN_PHASE={active_phase} "
        f"in {d_dst}: {'; '.join(missing_msgs)}"
    )
if active_phase in ("2", "all") and not (d_dst / "lumen_rl_bank.jsonl").is_file():
    nested_rl = sorted(
        str(p.relative_to(d_dst))
        for p in d_dst.rglob("lumen_rl_bank.jsonl")
        if p.is_file()
    )
    if nested_rl:
        print(f"[stage0-warn] lumen_rl_bank.jsonl missing at top level (found nested: {', '.join(nested_rl)})", flush=True)
    else:
        print("[stage0-warn] lumen_rl_bank.jsonl not present (optional when native lumen_rollout.py is used)", flush=True)

base_dst = ws / "models" / "v10_final_hf"
base_dst.mkdir(parents=True, exist_ok=True)
base_s3_pfx = os.environ.get("V10_BASE_HF_S3", "omega_v10_ovh2/winner_hf_final").rstrip("/") + "/"
if not (base_dst / "config.json").is_file():
    token = None
    while True:
        kw = {"Bucket": bucket, "Prefix": base_s3_pfx}
        if token:
            kw["ContinuationToken"] = token
        resp = s3.list_objects_v2(**kw)
        for o in resp.get("Contents", []):
            fn = o["Key"].split("/")[-1]
            if fn:
                dst_f = base_dst / fn
                if not dst_f.is_file():
                    dl_retry(creds, o["Key"], dst_f)
        if not resp.get("IsTruncated"):
            break
        token = resp.get("NextContinuationToken")
assert (base_dst / "config.json").is_file(), "FATAL: missing v10_final_hf/config.json"

ll = ws / "llama.cpp"
if not (ll / "CMakeLists.txt").is_file():
    if ll.exists():
        shutil.rmtree(ll)
    t = ws / "llama.tar.gz"
    urllib.request.urlretrieve("https://github.com/ggml-org/llama.cpp/archive/refs/heads/master.tar.gz", str(t))
    with tarfile.open(t, "r:gz") as tf:
        safe_extract_tar(tf, ws)
    t.unlink(missing_ok=True)
    for c in ws.glob("llama.cpp-*"):
        if c.is_dir():
            c.rename(ll)
            break

if (
    shutil.which("cargo") is None
    and not (pathlib.Path(os.environ["CARGO_HOME"]) / "bin" / "cargo").exists()
    and not (ws / "rustup-init").exists()
):
    ru = ws / "rustup-init"
    urllib.request.urlretrieve("https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init", str(ru))
    os.chmod(ru, 0o755)
PYEOF
  fi

  if ! command -v cargo >/dev/null 2>&1 && [ -x "${WORKSPACE}/rustup-init" ]; then
    "${WORKSPACE}/rustup-init" -y --profile minimal --no-modify-path
    rm -f "${WORKSPACE}/rustup-init"
  fi
  if [ ! -x "${WORKSPACE}/venv/bin/python" ]; then
    python3 -m venv --system-site-packages "${WORKSPACE}/venv"
  fi
  PY="${WORKSPACE}/venv/bin/python"
  export PYTHONPATH="${ROOT}:${ROOT}/sim:${ROOT}/dsl:${PYTHONPATH:-}"

  "${PY}" -m pip install -q uv
  PRE_TORCH="$("${PY}" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__.split("+")[0])')"
  printf 'torch==%s\n' "${PRE_TORCH}" > "${WORKSPACE}/pip_constraints.txt"
  uv pip install -q -p "${PY}" -c "${WORKSPACE}/pip_constraints.txt" \
    "transformers>=4.51" peft accelerate safetensors sentencepiece protobuf \
    mistral-common huggingface_hub gguf httpx maturin boto3 numpy cmake ninja

  NODE_DIR="$(find "${WORKSPACE}/node_pkg" -maxdepth 1 -type d -name 'node-*' 2>/dev/null | head -n 1 || true)"
  if [ -n "${NODE_DIR}" ] && [ -d "${NODE_DIR}/bin" ]; then
    export PATH="${NODE_DIR}/bin:${PATH}"
  fi
  if ! command -v node >/dev/null 2>&1; then
    python3 - <<'PYEOF'
import os, pathlib, tarfile, urllib.request
ws = pathlib.Path(os.environ["WORKSPACE"])
node_pkg = ws / "node_pkg"
node_pkg.mkdir(parents=True, exist_ok=True)
nt = ws / "node.tar.xz"
urllib.request.urlretrieve("https://nodejs.org/dist/v20.18.1/node-v20.18.1-linux-x64.tar.xz", str(nt))
with tarfile.open(nt, "r:xz") as tf:
    if hasattr(tarfile, "data_filter"):
        tf.extractall(node_pkg, filter="data")
    else:
        tf.extractall(node_pkg)
nt.unlink(missing_ok=True)
PYEOF
    NODE_DIR="$(find "${WORKSPACE}/node_pkg" -maxdepth 1 -type d -name 'node-*' 2>/dev/null | head -n 1 || true)"
    if [ -n "${NODE_DIR}" ] && [ -d "${NODE_DIR}/bin" ]; then
      export PATH="${NODE_DIR}/bin:${PATH}"
    fi
  fi
  command -v node >/dev/null 2>&1 || { log "FATAL: node not found in PATH after auto-install"; exit 1; }
  log "[stage0] node $(node --version)"

  if ! "${PY}" -c "import m2x_sim" >/dev/null 2>&1; then
    (cd "${ROOT}/sim" && maturin build --release -i "${PY}" && "${PY}" -m pip install -q --force-reinstall target/wheels/m2x_sim-*.whl)
  fi

  if [ ! -x "${LLAMA_CPP}/build/bin/llama-server" ]; then
    CC_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' .')"
    cmake -S "${LLAMA_CPP}" -B "${LLAMA_CPP}/build" \
      -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CC_ARCH}" -DCMAKE_BUILD_TYPE=Release \
      -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
    cmake --build "${LLAMA_CPP}/build" --target llama-server llama-quantize llama-imatrix -j "$(nproc)"
  fi

  mark_sentinel "stage0_bootstrap" "gpu=${GPU_TIER}"
fi

export PYTHONPATH="${ROOT}:${ROOT}/sim:${ROOT}/dsl:${PYTHONPATH:-}"
cd "${ROOT}"

# ----------------------------- Required Data Paths ----------------------------
RL_BANK="${DATA_DIR}/lumen_rl_bank.jsonl"
# PAIRED_BANK is generated fresh per-round inside Phase 2 (${WORK_DIR}/${tag}/paired_bank_r${r}.jsonl).
UPCYCLE_DATA="${DATA_DIR}/lumen_upcycle_train.jsonl"
ANCHOR_DATA="${DATA_DIR}/lumen_anchor.jsonl"
IMAT_TXT="${DATA_DIR}/imatrix_calibration_512.txt"

# Verify required JSONLs for the active LUMEN_PHASE (also catches SKIP_SETUP=1 or phase switches).
verify_required_jsonls() {
  local req_files=()
  local missing=()
  if [ "${LUMEN_PHASE}" = "2" ] || [ "${LUMEN_PHASE}" = "all" ]; then
    req_files+=("lumen_anchor.jsonl")
    if [ "${USE_LEGACY_RL_ROLLOUT}" = "1" ]; then
      req_files+=("lumen_rl_bank.jsonl")
    fi
  fi
  if [ "${LUMEN_PHASE}" = "3" ] || [ "${LUMEN_PHASE}" = "all" ]; then
    if [[ " ${req_files[*]-} " != *" lumen_anchor.jsonl "* ]]; then
      req_files+=("lumen_anchor.jsonl")
    fi
    req_files+=("lumen_upcycle_train.jsonl")
  fi
  local fn nested
  for fn in "${req_files[@]+"${req_files[@]}"}"; do
    if [ ! -s "${DATA_DIR}/${fn}" ]; then
      nested="$(find "${DATA_DIR}" -mindepth 2 -type f -name "${fn}" 2>/dev/null | tr '\n' ' ' | sed 's/ $//')"
      if [ -n "${nested}" ]; then
        missing+=("${fn} (found nested at: ${nested})")
      else
        missing+=("${fn}")
      fi
    fi
  done
  if [ "${#missing[@]}" -gt 0 ]; then
    log "FATAL: required JSONL(s) missing or empty for LUMEN_PHASE=${LUMEN_PHASE} in ${DATA_DIR}: ${missing[*]}"
    exit 1
  fi
  if [ "${LUMEN_PHASE}" = "2" ] || [ "${LUMEN_PHASE}" = "all" ]; then
    if [ ! -s "${RL_BANK}" ]; then
      nested="$(find "${DATA_DIR}" -mindepth 2 -type f -name "lumen_rl_bank.jsonl" 2>/dev/null | tr '\n' ' ' | sed 's/ $//')"
      if [ -n "${nested}" ]; then
        log "[stage0-warn] optional legacy lumen_rl_bank.jsonl missing at top level (found nested: ${nested})"
      else
        log "[stage0-warn] optional legacy lumen_rl_bank.jsonl absent; Phase 2 will use native lumen_rollout.py on per-round paired_bank_r*.jsonl"
      fi
    fi
  fi
}
verify_required_jsonls

export BACKBONE GPU_TIER LUMEN_PHASE RL_BANK
# Stage 0 fingerprint excludes LUMEN_PHASE so switching 1 -> 2 -> 3 reuses Stage 0 sentinels cleanly.
STAGE0_FINGERPRINT="$(${PY} -c 'import hashlib,os; h=hashlib.sha256(); [h.update(os.environ.get(k,"").encode()) for k in ("BACKBONE","GPU_TIER")]; p=os.environ.get("RL_BANK",""); h.update(f"{p}:{os.path.getsize(p)}".encode()) if os.path.isfile(p) else None; print(h.hexdigest()[:12])' 2>/dev/null || echo "local")"
RUN_FINGERPRINT="$(${PY} -c 'import hashlib,os; h=hashlib.sha256(); [h.update(os.environ.get(k,"").encode()) for k in ("BACKBONE","GPU_TIER","LUMEN_PHASE")]; p=os.environ.get("RL_BANK",""); h.update(f"{p}:{os.path.getsize(p)}".encode()) if os.path.isfile(p) else None; print(h.hexdigest()[:12])' 2>/dev/null || echo "local")"
export STAGE0_FINGERPRINT RUN_FINGERPRINT

# ----------------------------- Stage 0 Gates ----------------------------------
if ! has_sentinel "stage0_gates"; then
  log "=== [Stage 0] decontam_69 Zero-Leak Audit + DiamondBench v1 Witness + v10 Baseline ==="
  if [ -f "${ROOT}/lumen/decontam_69.py" ]; then
    "${PY}" -B -u - "${DATA_DIR}" "${WORK_DIR}/decontam_69_report.json" <<'PYEOF'
import json, os, pathlib, sys
sys.path.insert(0, str(pathlib.Path(os.environ["WORKSPACE"]) / "m2x"))
from lumen.decontam_69 import find_leaks
data_dir = pathlib.Path(sys.argv[1])
out_path = pathlib.Path(sys.argv[2])
checked = 0
leaks = []
for f in sorted(data_dir.rglob("*.jsonl")):
    with f.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            raw = line.strip()
            if not raw:
                continue
            res_raw = find_leaks(line)
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                res_obj = {"names": [], "seeds": [], "ok": True}
            else:
                res_obj = find_leaks(obj)
            checked += 1
            names = sorted(set(res_obj["names"]) | set(res_raw["names"]))
            seeds = sorted(set(res_obj["seeds"]) | set(res_raw["seeds"]))
            if not (res_obj["ok"] and res_raw["ok"]):
                leaks.append({
                    "file": f.relative_to(data_dir).as_posix(),
                    "line": lineno,
                    "names": names,
                    "seeds": seeds,
                })
report = {"checked_lines": checked, "leaks_count": len(leaks), "leaks": leaks[:20], "ok": len(leaks) == 0}
out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
if leaks:
    raise SystemExit(f"FATAL: decontam_69 detected {len(leaks)} leaks")
print(f"[decontam_69] OK ({checked} lines verified, 0 leaks)")
PYEOF
    upload_s3_file "${WORK_DIR}/decontam_69_report.json" "reports/decontam_69_report.json"
  fi

  if ! command -v node >/dev/null 2>&1; then
    NODE_DIR="$(find "${WORKSPACE}/node_pkg" -maxdepth 1 -type d -name 'node-*' 2>/dev/null | head -n 1 || true)"
    if [ -n "${NODE_DIR}" ] && [ -d "${NODE_DIR}/bin" ]; then
      export PATH="${NODE_DIR}/bin:${PATH}"
    fi
  fi
  command -v node >/dev/null 2>&1 || { log "FATAL: node missing before diamondbench_v1 --witness"; exit 1; }
  log "[stage0:gates] node $(node --version)"

  "${PY}" -B -u "${ROOT}/diamondbench_v1/run_diamondbench_v1.py" --witness \
    --out-json "${WORK_DIR}/diamondbench_witness.json" \
    --out-md "${WORK_DIR}/diamondbench_witness.md" \
    --out-html "${WORK_DIR}/diamondbench_witness.html"
  upload_s3_file "${WORK_DIR}/diamondbench_witness.json" "reports/diamondbench_witness.json"
  upload_s3_file "${WORK_DIR}/diamondbench_witness.html" "reports/diamondbench_witness.html"

  if [ -f "${V10_BASE_HF}/config.json" ]; then
    hf_to_q8 "v10_final" "${V10_BASE_HF}" "${V10_BASE_HF}"
    run_diamondbench_gate "v10_final" "${WORK_DIR}/merged/v10_final-Q8_0.gguf" "${DIAMOND_REPS_FAST}" 0
  fi
  mark_sentinel "stage0_gates" "decontam69=ok,diamond_witness=ok"
fi

# ----------------------------- Phase 1: $0 Test-Time Ablation -----------------
if [ "${LUMEN_PHASE}" = "1" ] || [ "${LUMEN_PHASE}" = "all" ]; then
  if ! has_sentinel "stage1_phase1_ttc"; then
    log "=== [Phase 1] \$0 Test-Time Ablation: Bo1 vs Dynamic State-GBNF vs Dream-Before-Act Bo${TTC_K} ==="
    V10_Q8="${WORK_DIR}/merged/v10_final-Q8_0.gguf"
    [ -s "${V10_Q8}" ] || hf_to_q8 "v10_final" "${V10_BASE_HF}" "${V10_BASE_HF}"

    # 1a. Bo1 baseline (unconstrained greedy on DiamondBench v1)
    run_diamondbench_gate "p1_bo1" "${V10_Q8}" "${DIAMOND_REPS_FAST}" 0

    # 1b. Static --gbnf reference run on DiamondBench v1 (not dynamic state-conditioned GBNF)
    run_diamondbench_gate "p1_static_gbnf_ref" "${V10_Q8}" "${DIAMOND_REPS_FAST}" 1

    # 1c. Full TTC ablation (Bo1 vs Dynamic State-GBNF vs Dream-Before-Act Bo4 vs LUMEN)
    if [ -f "${ROOT}/lumen/eval_lumen_ablation.py" ]; then
      "${LLAMA_CPP}/build/bin/llama-server" -m "${V10_Q8}" \
        --host 127.0.0.1 --port "${DIAMOND_PORT}" -ngl 99 -fa on \
        -c "$((RL_SLOTS * 4608))" --parallel "${RL_SLOTS}" >"${BENCH_DIR}/p1_llama.log" 2>&1 &
      ACTIVE_SERVER_PID=$!
      wait_for_server "${DIAMOND_PORT}" 90
      "${PY}" -B -u "${ROOT}/lumen/eval_lumen_ablation.py" \
        --url "http://127.0.0.1:${DIAMOND_PORT}" \
        --modes bo1,dynamic_gbnf,dream_bo4,lumen \
        --workers "${EVAL_WORKERS:-8}" \
        --k "${TTC_K}" --temp "${TTC_TEMP}" \
        --out-json "${BENCH_DIR}/p1_ttc_ablation.json" \
        --out-board-json "${BENCH_DIR}/p1_ttc_ablation_board.json" \
        --out-board-meta "${BENCH_DIR}/p1_ttc_ablation_meta.json" \
        --out-md "${BENCH_DIR}/p1_ttc_ablation.md" \
        2>&1 | tee -a "${PIPELINE_LOG}" || log "[phase1-warn] eval_lumen_ablation exited non-zero"
      stop_llama_and_wait "${ACTIVE_SERVER_PID}"
      upload_s3_file "${BENCH_DIR}/p1_ttc_ablation.json" "bench/p1_ttc_ablation.json"
      upload_s3_file "${BENCH_DIR}/p1_ttc_ablation_board.json" "bench/p1_ttc_ablation_board.json"
      upload_s3_file "${BENCH_DIR}/p1_ttc_ablation_meta.json" "bench/p1_ttc_ablation_meta.json"
      upload_s3_file "${BENCH_DIR}/p1_ttc_ablation.md" "bench/p1_ttc_ablation.md"
    fi

    maybe_build_frontier_board "phase1_ttc"
    mark_sentinel "stage1_phase1_ttc" "ttc_k=${TTC_K}"
  fi
fi

# ----------------------------- Phase 2: v11-RL --------------------------------
if [ "${LUMEN_PHASE}" = "2" ] || [ "${LUMEN_PHASE}" = "all" ]; then
  if ! has_sentinel "stage2_phase2_v11_rl"; then
    log "=== [Phase 2] v11-RL: Hint-Annealed GRPO + PAIRED + Token-PRM + QAT-RL + AlphaZero Distill ==="
    CUR_HF="${V10_BASE_HF}"
    CUR_Q8="${WORK_DIR}/merged/v10_final-Q8_0.gguf"
    [ -s "${CUR_Q8}" ] || hf_to_q8 "v10_final" "${CUR_HF}" "${CUR_HF}"

    for r in $(seq 1 "${RL_ROUNDS}"); do
      tag="v11_rl_r${r}"
      if has_sentinel "stage2_${tag}"; then
        CUR_HF="${WORK_DIR}/merged/${tag}_hf"
        CUR_Q8="${WORK_DIR}/merged/${tag}-Q8_0.gguf"
        continue
      fi

      # Build fresh per-round PAIRED red-team adversarial curriculum (never reuse round 1 bank on rounds 2..3).
      if [ ! -f "${ROOT}/lumen/paired_redteam_curriculum.py" ]; then
        log "FATAL: missing lumen/paired_redteam_curriculum.py"
        exit 1
      fi
      if [ ! -f "${ROOT}/lumen/lumen_rollout.py" ]; then
        log "FATAL: missing lumen/lumen_rollout.py"
        exit 1
      fi
      mkdir -p "${WORK_DIR}/${tag}"
      PAIRED_BANK="${WORK_DIR}/${tag}/paired_bank_r${r}.jsonl"
      ro="${WORK_DIR}/rollouts_${tag}"
      mkdir -p "${ro}"
      paired_groups="${ro}/paired_rl_groups.jsonl"
      rl_groups_input="${paired_groups}"

      if [ ! -s "${PAIRED_BANK}" ] || [ ! -s "${paired_groups}" ]; then
        rm -f "${PAIRED_BANK}"
        "${PY}" -B -u "${ROOT}/lumen/paired_redteam_curriculum.py" \
          --out "${PAIRED_BANK}" --round "${r}" \
          --seed-base "$((720000 + (r - 1) * 1000))" 2>&1 | tee -a "${PIPELINE_LOG}"
      fi
      if [ ! -s "${PAIRED_BANK}" ]; then
        log "FATAL: PAIRED bank missing or empty at ${PAIRED_BANK}"
        exit 1
      fi

      # Hint annealing ratio matching HintGRPOConfig: (0.50, 0.25, 0.00).
      if [ "${r}" -eq 1 ]; then
        hint_ratio="0.50"
      elif [ "${r}" -eq 2 ]; then
        hint_ratio="0.25"
      else
        hint_ratio="0.00"
      fi

      # Native PAIRED rollout generation via llama-server, then strict VRAM teardown (< 1500 MiB).
      if [ ! -s "${paired_groups}" ]; then
        "${LLAMA_CPP}/build/bin/llama-server" -m "${CUR_Q8}" \
          --host 127.0.0.1 --port "${RL_PORT}" -ngl 99 -fa on \
          -c "$((RL_SLOTS * 4608))" --parallel "${RL_SLOTS}" >"${ro}/llama.log" 2>&1 &
        ACTIVE_SERVER_PID=$!
        wait_for_server "${RL_PORT}" 90
        log "[phase2:${tag}] running lumen_rollout.py (port=${RL_PORT}, group_size=${BEST_OF_N}, hint_ratio=${hint_ratio}, workers=${ROLLOUT_WORKERS})"
        if ! "${PY}" -B -u "${ROOT}/lumen/lumen_rollout.py" \
          --scenario-bank "${PAIRED_BANK}" \
          --out "${paired_groups}" \
          --server "http://127.0.0.1:${RL_PORT}" \
          --group-size "${BEST_OF_N}" \
          --hint-ratio "${hint_ratio}" \
          --round "${r}" \
          --use-dynamic-gbnf \
          --use-dream-before-act \
          --workers "${ROLLOUT_WORKERS}" >"${ro}/paired_rollout.log" 2>&1; then
          stop_llama_and_wait "${ACTIVE_SERVER_PID}"
          log "FATAL: lumen_rollout.py failed for ${tag} (see ${ro}/paired_rollout.log)"
          exit 1
        fi
        if [ ! -s "${paired_groups}" ]; then
          stop_llama_and_wait "${ACTIVE_SERVER_PID}"
          log "FATAL: lumen_rollout.py produced empty output at ${paired_groups}"
          exit 1
        fi
        if [ "${USE_LEGACY_RL_ROLLOUT}" = "1" ] && [ -s "${RL_BANK}" ] && [ -f "${ROOT}/omega_v7/rollout_dr_grpo.py" ]; then
          if "${PY}" -u "${ROOT}/omega_v7/rollout_dr_grpo.py" \
            --url "http://127.0.0.1:${RL_PORT}" \
            --workers "${RL_SLOTS}" --group-size "${BEST_OF_N}" --num-prompts 128 \
            --seed-base "$((720000 + r * 500))" --temp 0.7 --max-turns 8 --timeout-s 55 \
            --scenario-bank "${RL_BANK}" \
            --out-dir "${ro}" >"${ro}/legacy_rollout.log" 2>&1 && [ -s "${ro}/rl_groups.jsonl" ]; then
            cat "${paired_groups}" "${ro}/rl_groups.jsonl" > "${ro}/combined_rl_groups.jsonl"
            rl_groups_input="${ro}/combined_rl_groups.jsonl"
          else
            log "[rollout-warn] optional legacy rollout_dr_grpo.py skipped for ${tag}; using paired_rl_groups.jsonl"
          fi
        fi
        stop_llama_and_wait "${ACTIVE_SERVER_PID}"
      fi
      if [ "${USE_LEGACY_RL_ROLLOUT}" = "1" ] && [ -s "${ro}/combined_rl_groups.jsonl" ]; then
        rl_groups_input="${ro}/combined_rl_groups.jsonl"
      fi
      if [ ! -s "${rl_groups_input}" ]; then
        log "FATAL: rollout groups file missing or empty at ${rl_groups_input}"
        exit 1
      fi

      # Token-Budget Dynamic Batching + FULL_GC=1 OOM backoff loop (L40S 46GB safe).
      cur_bs="${RL_BS}"
      cur_tb="${RL_TOK_BUDGET}"
      rl_ok=0
      for attempt in 1 2 3; do
        log "[phase2:${tag}] attempt=${attempt} rl_bs=${cur_bs} tok_budget=${cur_tb} FULL_GC=${FULL_GC}"
        rm -rf "${WORK_DIR}/${tag}/rl"
        export M2X_GRADIENT_CHECKPOINTING_ALL_LAYERS=1
        export M2X_RL_TOKEN_BUDGET="${cur_tb}"
        if [ -f "${ROOT}/lumen/train_hint_grpo_qat.py" ]; then
          if "${PY}" -u "${ROOT}/lumen/train_hint_grpo_qat.py" \
            --backbone "${BACKBONE}" --model "${CUR_HF}" \
            --work-dir "${WORK_DIR}/${tag}/rl" \
            --rl-groups "${rl_groups_input}" \
            --paired-bank "${PAIRED_BANK}" \
            --anchor-data "${ANCHOR_DATA}" \
            --round "${r}" --total-rounds "${RL_ROUNDS}" \
            --full-gc --token-budget "${cur_tb}" --batch-size "${cur_bs}" \
            --token-prm --qat-bits 4 --alphazero-distill \
            --rl-l-fix "${RL_L_FIX}" 2>&1 | tee -a "${PIPELINE_LOG}"; then
            rl_ok=1
            break
          fi
        else
          log "FATAL: missing lumen/train_hint_grpo_qat.py"
          exit 1
        fi
        cur_bs=$(( cur_bs / 2 ))
        [ "${cur_bs}" -lt 2 ] && cur_bs=1
        cur_tb=$(( cur_tb / 2 ))
        [ "${cur_tb}" -lt 1024 ] && cur_tb=1024
      done
      [ "${rl_ok}" = "1" ] || { log "FATAL: Phase 2 round ${tag} failed after OOM backoff"; exit 1; }

      rl_lat="${WORK_DIR}/${tag}/rl/latest"
      if [ ! -d "${rl_lat}" ] || { [ ! -f "${rl_lat}/config.json" ] && [ ! -f "${rl_lat}/adapter_config.json" ]; }; then
        log "FATAL: Phase 2 round ${tag} produced no valid checkpoint at ${rl_lat} (expected config.json or adapter_config.json)"
        exit 1
      fi
      if [ -f "${rl_lat}/lumen_adapters.pt" ]; then
        log "[phase2:${tag}] verified lumen_adapters.pt in ${rl_lat}"
      fi
      upload_s3_dir "${rl_lat}" "${tag}/latest"
      hf_to_q8 "${tag}" "${rl_lat}" "${CUR_HF}"
      run_diamondbench_gate "${tag}" "${WORK_DIR}/merged/${tag}-Q8_0.gguf" "${DIAMOND_REPS_FAST}" 1
      CUR_HF="${WORK_DIR}/merged/${tag}_hf"
      CUR_Q8="${WORK_DIR}/merged/${tag}-Q8_0.gguf"
      mark_sentinel "stage2_${tag}" "bs=${cur_bs},tb=${cur_tb},gc=all"
    done

    # Never silently export unmodified v10_final as m2x_lumen_v11_RL.
    if [ ! -f "${CUR_HF}/config.json" ] || [ "${CUR_HF}" = "${V10_BASE_HF}" ]; then
      log "FATAL: refusing to export unmodified/missing model as ${MODEL_PREFIX}_v11_RL (CUR_HF=${CUR_HF})"
      exit 1
    fi

    # Final DiamondBench v1 (--reps 3) gate + 5-quant export + manifest.
    export_gguf_5quants_and_manifest "${CUR_HF}" "${MODEL_PREFIX}_v11_RL" "standard_gguf" "models_v11_rl"
    if [ -s "${MODELS_DIR}/${MODEL_PREFIX}_v11_RL-Q8_0.gguf" ]; then
      run_diamondbench_gate "v11_rl_final" "${MODELS_DIR}/${MODEL_PREFIX}_v11_RL-Q8_0.gguf" "${DIAMOND_REPS_FINAL}" 1
    fi
    maybe_build_frontier_board "phase2_v11_rl"
    mark_sentinel "stage2_phase2_v11_rl" "rounds=${RL_ROUNDS}"
  fi
fi

# ----------------------------- Phase 3: M2X-LUMEN Upcycling -------------------
if [ "${LUMEN_PHASE}" = "3" ] || [ "${LUMEN_PHASE}" = "all" ]; then
  if ! has_sentinel "stage3_phase3_upcycle"; then
    log "=== [Phase 3] M2X-LUMEN Upcycling: Retro-Looped Core R=1..4 + 32 Slots + DiffAttn + MTP-4 ==="
    UPCYCLE_INIT="${WORK_DIR}/merged/v11_rl_r${RL_ROUNDS}_hf"
    [ -f "${UPCYCLE_INIT}/config.json" ] || UPCYCLE_INIT="${V10_BASE_HF}"

    # Guarantee GPU memory is clear before initializing looped-core optimizer states.
    stop_llama_and_wait "${ACTIVE_SERVER_PID}"

    if [ ! -f "${ROOT}/lumen/train_hint_grpo_qat.py" ]; then
      log "FATAL: missing lumen/train_hint_grpo_qat.py"
      exit 1
    fi

    cur_bs="${UPCYCLE_BS:-1}"
    cur_tb="${TOK_BUDGET}"
    up_ok=0
    for attempt in 1 2 3; do
      log "[phase3:upcycle] attempt=${attempt} bs=${cur_bs} tok_budget=${cur_tb} FULL_GC=1 max_loops=4 slots=32 mtp_steps=3 diff_v=2 uploop=1 curriculum=1 qat_start=${PHASE3_QAT_START_FRAC:-0.80}"
      rm -rf "${WORK_DIR}/lumen_upcycle"
      export M2X_GRADIENT_CHECKPOINTING_ALL_LAYERS=1
      export M2X_TOKEN_BUDGET="${cur_tb}"
      if "${PY}" -u "${ROOT}/lumen/train_hint_grpo_qat.py" \
        --upcycle-retro-looped \
        --backbone "${BACKBONE}" \
        --model "${UPCYCLE_INIT}" \
        --work-dir "${WORK_DIR}/lumen_upcycle" \
        --rl-groups "${UPCYCLE_DATA}" \
        --anchor-data "${ANCHOR_DATA}" \
        --max-loops 4 --slot-count 32 --mtp-steps 3 \
        --diff-attn-version "${PHASE3_DIFF_VERSION:-2}" \
        --use-uploop-gates --loop-curriculum \
        --deep-supervision-weight "${PHASE3_DEEP_SUP_W:-0.25}" \
        --halting-entropy-weight "${PHASE3_HALT_ENT_W:-0.02}" \
        --qat-start-frac "${PHASE3_QAT_START_FRAC:-0.80}" \
        --use-ema \
        --full-gc --token-budget "${cur_tb}" --batch-size "${cur_bs:-1}" \
        --qat-bits 4 2>&1 | tee -a "${PIPELINE_LOG}"; then
        up_ok=1
        break
      fi
      cur_bs=$(( cur_bs / 2 ))
      [ "${cur_bs}" -lt 1 ] && cur_bs=1
      cur_tb=$(( cur_tb / 2 ))
      [ "${cur_tb}" -lt 1024 ] && cur_tb=1024
    done
    [ "${up_ok}" = "1" ] || { log "FATAL: Phase 3 upcycling failed after OOM backoff"; exit 1; }

    up_lat="${WORK_DIR}/lumen_upcycle/latest"
    if [ ! -d "${up_lat}" ] || { [ ! -f "${up_lat}/config.json" ] && [ ! -f "${up_lat}/lumen_adapters.pt" ]; }; then
      log "FATAL: Phase 3 upcycling produced no checkpoint at ${up_lat} (expected config.json or lumen_adapters.pt)"
      exit 1
    fi
    # Fail-fast guard: verify WorldStateSlotCrossAttention actually received real state slots!
    "${PY}" -B - "${up_lat}/train_metrics.json" <<'PYEOF'
import json, pathlib, sys
mp = pathlib.Path(sys.argv[1])
if not mp.is_file():
    raise SystemExit(f"FATAL: missing {mp}")
m = json.loads(mp.read_text(encoding="utf-8"))
bws = int(m.get("batches_with_slots", 0) or 0)
if bws <= 0:
    raise SystemExit(f"FATAL: Phase 3 batches_with_slots={bws} — WorldStateSlotCrossAttention was NOT trained!")
print(json.dumps({"ok": True, "batches_with_slots": bws}))
PYEOF
    upload_s3_dir "${up_lat}" "lumen_upcycle/latest"

    retro_cfg_json="${WORK_DIR}/lumen_upcycle/retro_config.json"
    "${PY}" -B -u - "${retro_cfg_json}" "${up_lat}" "${cur_tb}" "${MAX_SEQ_LEN}" <<'PYEOF'
import dataclasses, json, os, pathlib, sys
sys.path.insert(0, str(pathlib.Path(os.environ["WORKSPACE"]) / "m2x"))
from lumen.arch_retro_looped import RetroLoopedConfig

out_path = pathlib.Path(sys.argv[1])
up_lat = pathlib.Path(sys.argv[2])
lumen_cfg_path = up_lat / "lumen_config.json"
defaults = {
    "num_layers": 26,
    "prelude_end": 6,
    "core_end": 20,
    "max_loops": 4,
    "d_model": 3072,
    "lora_r": 16,
    "slot_count": 32,
    "slot_dim": 32,
    "mtp_steps": 3,
}
if lumen_cfg_path.is_file():
    loaded = json.loads(lumen_cfg_path.read_text(encoding="utf-8"))
    valid_fields = {f.name for f in dataclasses.fields(RetroLoopedConfig)}
    filtered = {k: v for k, v in loaded.items() if k in valid_fields}
    cfg = RetroLoopedConfig(**filtered) if filtered else RetroLoopedConfig(**defaults)
else:
    cfg = RetroLoopedConfig(**defaults)
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(dataclasses.asdict(cfg), indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps({"ok": True, "retro_config_json": str(out_path)}))
PYEOF
    upload_s3_file "${retro_cfg_json}" "manifests/retro_config.json"

    up_hf_dir="${up_lat}"
    [ -f "${up_hf_dir}/config.json" ] || up_hf_dir="${UPCYCLE_INIT}"
    if [ ! -f "${up_lat}/tokenizer.json" ] && [ ! -f "${up_lat}/tekken.json" ]; then
      log "[phase3:tokenizer] tokenizer.json/tekken.json missing in ${up_lat}; copying tokenizer files from ${UPCYCLE_INIT}"
      for tok_fn in tokenizer.json tokenizer_config.json special_tokens_map.json tekken.json tokenizer.model generation_config.json; do
        if [ -f "${UPCYCLE_INIT}/${tok_fn}" ] && [ ! -f "${up_lat}/${tok_fn}" ]; then
          cp -f "${UPCYCLE_INIT}/${tok_fn}" "${up_lat}/${tok_fn}"
        fi
      done
    fi
    if [ ! -f "${up_lat}/tokenizer.json" ] && [ ! -f "${up_lat}/tekken.json" ]; then
      log "FATAL: neither tokenizer.json nor tekken.json found in ${up_lat} (after copying from ${UPCYCLE_INIT})"
      exit 1
    fi
    if [ "${up_hf_dir}" != "${up_lat}" ] && [ ! -f "${up_hf_dir}/tokenizer.json" ] && [ ! -f "${up_hf_dir}/tekken.json" ]; then
      log "FATAL: neither tokenizer.json nor tekken.json found in ${up_hf_dir}"
      exit 1
    fi
    if [ "${M2X_GGML_LOOPED_PATCHED:-0}" = "1" ]; then
      export_gguf_5quants_and_manifest "${up_hf_dir}" "${MODEL_PREFIX}_UPCYCLED" "ggml_looped" "models_upcycled" "${up_lat}" "${retro_cfg_json}"
      upload_s3_file "${MANIFEST_DIR}/${MODEL_PREFIX}_UPCYCLED_lumen_export_manifest.json" "manifests/m2x_lumen_upcycled_manifest.json"
      if [ ! -s "${MODELS_DIR}/${MODEL_PREFIX}_UPCYCLED-Q8_0.gguf" ]; then
        log "FATAL: Phase 3 export did not produce ${MODELS_DIR}/${MODEL_PREFIX}_UPCYCLED-Q8_0.gguf"
        exit 1
      fi
      run_diamondbench_gate "lumen_upcycled_final" "${MODELS_DIR}/${MODEL_PREFIX}_UPCYCLED-Q8_0.gguf" "${DIAMOND_REPS_FINAL}" 1
      maybe_build_frontier_board "phase3_upcycle"
    else
      log "[phase3:export] SKIPPED stock ggml_looped GGUF export (set M2X_GGML_LOOPED_PATCHED=1 once patched llama.cpp packs lumen_adapters.pt); adapters & retro_config archived in S3."
    fi
    mark_sentinel "stage3_phase3_upcycle" "max_loops=4,slots=32,mtp_steps=3,tb=${cur_tb},bs=${cur_bs}"
  fi
fi

# ----------------------------- Completion Sentinel ----------------------------
DONE_MSG="DONE_LUMEN $(date -u '+%Y-%m-%dT%H:%M:%SZ') phase=${LUMEN_PHASE} tier=${GPU_TIER} bucket=${S3_BUCKET} prefix=${S3_PREFIX} full_gc=${FULL_GC} rl_tok_budget=${RL_TOK_BUDGET} rl_bs=${RL_BS}"
printf '%s\n' "${DONE_MSG}" > "${WORK_DIR}/DONE"
upload_s3_file "${WORK_DIR}/DONE" "DONE"
log "=== M2X-LUMEN COMPLETE! ${DONE_MSG} ==="
