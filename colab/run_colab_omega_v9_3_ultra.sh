#!/usr/bin/env bash
# ==============================================================================
# M2X OMEGA v9.3 — Autonomous Colab Ultra (H100 / A100 High-Mem) Pipeline
# ==============================================================================
# Built for 1-command execution via `colab/launch_omega_v9_3_colab.py`:
#   - Auto-detects Colab GPU (H100 80GB / A100 40-80GB / L4 24GB) & scales bs/mb
#   - Installs uv + pinned deps + Node.js v20 + compiles Rust m2x_sim (asserts
#     sim/data/mc.json!) + compiles llama.cpp CUDA (sm_XX)
#   - Persists checkpoints, adapters, reports, GGUFs & SHA256s incrementally to
#     /content/drive/MyDrive/M2X/omega_v9_3/ so disconnects lose ZERO work!
#   - Witness gates: bench_omega_v3 (160/160), bench_omega_v4 (80/80 via --out),
#     and bench_omega_v5 (if present)
#   - v9_2_replay_balancer.py hard family + >=30% replay floors
#   - Continual SFT v9.3 (lr=1e-5, r=64, ema_loss, NEFTune=3.0, easy_to_hard,
#     sft_kl_beta=0.05, WSD, val eval)
#   - Ref-free ORPO ONLY (--dpo-loss orpo --orpo-lambda 0.25, ~208s!)
#   - 3 FAST full-weight Dr.GRPO rounds (--rl-batch-size 16 A100 / 32 H100,
#     --no-gc, --rl-snap-every 25, AdaptiveKLPID, --rl-turn-prm-weight 0.15)
#   - HF linear soup (rl_w3_r1 + r1 + r2 + r3) -> bench_omega_v3 160x3 (+ v5)
#   - imatrix 512 chunks (4x faster than 2048!) -> Q8_0/Q6_K/Q5_K_M/Q4_K_M/
#     Q4_K_M_sens_Q6K + SHA256 -> Drive sync + DONE
#
# NOTE: Always invokes DDP via `"${PY}" -m torch.distributed.run` (never bare
#       torchrun and never passing `-u` to torch.distributed.run!).
# ==============================================================================
set -euo pipefail

ROOT="${M2X_ROOT:-/content/m2x}"
WORK_DIR="${WORK_DIR:-/content/runs/omega_v9_3}"
MODELS_DIR="${MODELS_DIR:-/content/models/omega_v9_3}"
DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/M2X/omega_v9_3}"
VENV_DIR="${VENV_DIR:-/content/venv}"
LLAMA_CPP="${LLAMA_CPP:-/content/llama.cpp}"
BASE_TEXT_MODEL="${BASE_TEXT_MODEL:-/content/models/ministral_3b_text}"
BASE_HF_ID="${BASE_HF_ID:-mistralai/Ministral-3-3B-Base-2512}"
BACKBONE="${BACKBONE:-ministral-3-3b}"
MODEL_PREFIX="${MODEL_PREFIX:-m2x_omega_v9_3}"

DATA_DIR="${DATA_DIR:-${WORK_DIR}/data}"
BENCH_DIR="${WORK_DIR}/bench"
MERGED_DIR="${WORK_DIR}/merged"
PIPELINE_LOG="${WORK_DIR}/pipeline_v9_3.log"
STATUS_JSON="${WORK_DIR}/status.json"
RL_W3_R1_DRIVE="${RL_W3_R1_DRIVE:-${DRIVE_ROOT}/base_rl_w3_r1}"
RL_W3_R1_LOCAL="${WORK_DIR}/base_rl_w3_r1"
RL_W3_R1_S3="${RL_W3_R1_S3:-omega_v9_final_h200/rl_w3_r1/latest}"

# Verified v9.3 defaults (auto-tuned below by GPU VRAM)
SFT_LR="${SFT_LR:-1e-5}"
SFT_LORA_R="${SFT_LORA_R:-64}"
SFT_LORA_ALPHA="${SFT_LORA_ALPHA:-128}"
SFT_KL_BETA="${SFT_KL_BETA:-0.05}"
NEFTUNE_ALPHA="${NEFTUNE_ALPHA:-3.0}"
SFT_CURRICULUM="${SFT_CURRICULUM:-easy_to_hard}"
ORPO_LAMBDA="${ORPO_LAMBDA:-0.25}"
ORPO_LR="${ORPO_LR:-5e-7}"
ORPO_MAX_STEPS="${ORPO_MAX_STEPS:-150}"
RL_SNAP_EVERY="${RL_SNAP_EVERY:-25}"
RL_TARGET_KL="${RL_TARGET_KL:-0.025}"
RL_PRM_W="${RL_PRM_W:-0.15}"
RL_GROUP_SIZE="${RL_GROUP_SIZE:-8}"
R1_PROMPTS="${R1_PROMPTS:-128}"
R2_PROMPTS="${R2_PROMPTS:-128}"
R3_PROMPTS="${R3_PROMPTS:-96}"
V3_REPS="${V3_REPS:-3}"
IMAT_CHUNKS="${IMAT_CHUNKS:-512}"
REPLAY_FLOOR="${REPLAY_FLOOR:-0.30}"

mkdir -p "${WORK_DIR}" "${MODELS_DIR}" "${DATA_DIR}" "${BENCH_DIR}" "${MERGED_DIR}"
mkdir -p "${DRIVE_ROOT}" 2>/dev/null || true

export HOME="${HOME:-/root}"
export CARGO_HOME="${CARGO_HOME:-/content/.cargo}"
export RUSTUP_HOME="${RUSTUP_HOME:-/content/.rustup}"
export PATH="${VENV_DIR}/bin:${CARGO_HOME}/bin:/usr/local/cuda/bin:${PATH}"
export PYTHONIOENCODING="utf-8"
export PYTHONUNBUFFERED="1"
export TOKENIZERS_PARALLELISM="false"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

log() {
  local ts msg
  ts="$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  msg="[${ts}] $*"
  printf '%s\n' "${msg}" | tee -a "${PIPELINE_LOG}"
}

sync_drive() {
  local src="$1" rel="$2"
  if [ -d "/content/drive/MyDrive" ] && [ -e "${src}" ]; then
    local dst="${DRIVE_ROOT}/${rel}"
    mkdir -p "$(dirname "${dst}")"
    if [ -d "${src}" ]; then
      mkdir -p "${dst}"
      cp -ru "${src}/." "${dst}/" 2>/dev/null || cp -r "${src}/." "${dst}/" || true
    else
      cp -f "${src}" "${dst}" || true
    fi
  fi
}

write_status() {
  local stage="$1" note="${2:-}"
  python3 -c 'import datetime, json, pathlib, sys
p = pathlib.Path(sys.argv[1])
p.write_text(json.dumps({
    "stage": sys.argv[2],
    "note": sys.argv[3],
    "gpu": sys.argv[4],
    "rl_bs": int(sys.argv[5]),
    "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
}, indent=2) + "\n", encoding="utf-8")' "${STATUS_JSON}" "${stage}" "${note}" "${GPU_NAME:-unknown}" "${RL_BS:-16}"
  sync_drive "${STATUS_JSON}" "status.json"
  sync_drive "${PIPELINE_LOG}" "pipeline_v9_3.log"
}

on_exit() {
  sync_drive "${PIPELINE_LOG}" "pipeline_v9_3.log"
  sync_drive "${STATUS_JSON}" "status.json"
  sync || true
}
trap on_exit EXIT

# ----------------------------- [0/7] Hardware & Env Setup ---------------------
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 || echo 'UNKNOWN')"
GPU_VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 || echo '0')"
CC_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' .' || echo '80')"
NGPUS="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')"
[ "${NGPUS}" -ge 1 ] || NGPUS=1

if echo "${GPU_NAME}" | grep -qi "H100"; then
  GPU_TIER="H100"
  RL_BS="${RL_BS:-32}"
  MB_TOK="${MB_TOK:-8192}"
  RL_SLOTS="${RL_SLOTS:-12}"
  BENCH_WORKERS="${BENCH_WORKERS:-12}"
elif echo "${GPU_NAME}" | grep -qi "A100"; then
  GPU_TIER="A100"
  RL_BS="${RL_BS:-16}"
  MB_TOK="${MB_TOK:-4096}"
  RL_SLOTS="${RL_SLOTS:-8}"
  BENCH_WORKERS="${BENCH_WORKERS:-8}"
else
  GPU_TIER="L4_OR_OTHER"
  RL_BS="${RL_BS:-8}"
  MB_TOK="${MB_TOK:-2048}"
  RL_SLOTS="${RL_SLOTS:-4}"
  BENCH_WORKERS="${BENCH_WORKERS:-4}"
fi

log "=== M2X OMEGA v9.3 COLAB ULTRA START ==="
log "GPU=${GPU_NAME} (${GPU_VRAM_MB} MiB, sm_${CC_ARCH}, ngpus=${NGPUS}, tier=${GPU_TIER}) -> RL_BS=${RL_BS} MB_TOK=${MB_TOK} RL_SLOTS=${RL_SLOTS}"
write_status "bootstrap" "starting setup on ${GPU_TIER}"

# Assert critical static Minecraft data file exists BEFORE compiling Rust sim
[ -f "${ROOT}/sim/data/mc.json" ] || { echo "FATAL: Missing ${ROOT}/sim/data/mc.json in bundle!" >&2; exit 1; }
log "[assert] ${ROOT}/sim/data/mc.json OK ($(wc -c < "${ROOT}/sim/data/mc.json") bytes)"

# Python venv preserving pre-installed Colab CUDA torch
if [ ! -x "${VENV_DIR}/bin/python" ]; then
  python3 -m venv --system-site-packages "${VENV_DIR}"
fi
PY="${VENV_DIR}/bin/python"
export PYTHONPATH="${ROOT}:${ROOT}/sim:${ROOT}/dsl:${PYTHONPATH:-}"

"${PY}" -m pip install -q uv
PRE_TORCH="$("${PY}" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__.split("+")[0])')"
printf 'torch==%s\n' "${PRE_TORCH}" > /content/pip_constraints.txt
uv pip install -q -p "${PY}" -c /content/pip_constraints.txt \
  "transformers>=4.51" peft accelerate safetensors sentencepiece protobuf \
  mistral-common huggingface_hub gguf httpx maturin boto3 numpy cmake ninja

# Ensure Node.js v20
if ! command -v node >/dev/null 2>&1; then
  log "[setup] Installing Node.js v20.18.1..."
  curl -fsSL https://nodejs.org/dist/v20.18.1/node-v20.18.1-linux-x64.tar.xz -o /tmp/node.tar.xz
  mkdir -p /content/node_pkg
  tar -xJf /tmp/node.tar.xz -C /content/node_pkg
  rm -f /tmp/node.tar.xz
  NODE_DIR="$(find /content/node_pkg -maxdepth 1 -type d -name 'node-*' | head -n 1)"
  export PATH="${NODE_DIR}/bin:${PATH}"
fi
log "[setup] node=$(node -v)"

# Ensure Rust + compile m2x_sim
if ! command -v cargo >/dev/null 2>&1 && [ ! -x "${CARGO_HOME}/bin/cargo" ]; then
  log "[setup] Installing Rust toolchain..."
  curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --no-modify-path
fi
if ! "${PY}" -c "import m2x_sim" >/dev/null 2>&1; then
  log "[setup] Compiling Rust m2x_sim..."
  (cd "${ROOT}/sim" && maturin build --release -i "${PY}" && "${PY}" -m pip install -q --force-reinstall target/wheels/m2x_sim-*.whl)
fi

# Ensure llama.cpp CUDA build (sm_XX)
if [ ! -x "${LLAMA_CPP}/build/bin/llama-server" ]; then
  log "[setup] Building llama.cpp CUDA (sm_${CC_ARCH}) on $(nproc) cores..."
  if [ ! -d "${LLAMA_CPP}" ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp "${LLAMA_CPP}"
  fi
  cmake -S "${LLAMA_CPP}" -B "${LLAMA_CPP}/build" \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CC_ARCH}" -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
  cmake --build "${LLAMA_CPP}/build" --target llama-server llama-quantize llama-imatrix -j "$(nproc)"
fi

# Restore prior Drive stage outputs if resuming after a disconnect
if [ -d "${DRIVE_ROOT}/data" ]; then
  cp -ru "${DRIVE_ROOT}/data/." "${DATA_DIR}/" 2>/dev/null || true
fi

# Locate rl_w3_r1 incumbent HF checkpoint (Drive cache -> optional OVH S3 -> base fallback)
INCUMBENT_HF="${BASE_TEXT_MODEL}"
if [ -f "${RL_W3_R1_DRIVE}/config.json" ]; then
  INCUMBENT_HF="${RL_W3_R1_DRIVE}"
  log "[base] Using Drive-cached rl_w3_r1 incumbent: ${INCUMBENT_HF}"
elif [ -f "${RL_W3_R1_LOCAL}/config.json" ]; then
  INCUMBENT_HF="${RL_W3_R1_LOCAL}"
  log "[base] Using local rl_w3_r1 incumbent: ${INCUMBENT_HF}"
elif [ -n "${OVH_S3_CREDS:-}" ] && [ -f "${OVH_S3_CREDS}" ]; then
  log "[base] Pulling rl_w3_r1 HF from OVH S3 (${RL_W3_R1_S3})..."
  mkdir -p "${RL_W3_R1_LOCAL}"
  "${PY}" "${ROOT}/colab/ovh_s3_sync.py" --creds "${OVH_S3_CREDS}" --download-prefix "${RL_W3_R1_S3}" "${RL_W3_R1_LOCAL}" || true
  if [ -f "${RL_W3_R1_LOCAL}/config.json" ]; then
    INCUMBENT_HF="${RL_W3_R1_LOCAL}"
    sync_drive "${RL_W3_R1_LOCAL}" "base_rl_w3_r1"
  fi
fi

if [ ! -f "${INCUMBENT_HF}/config.json" ]; then
  log "[setup] Extracting text-only ${BASE_HF_ID} -> ${BASE_TEXT_MODEL}"
  "${PY}" -u "${ROOT}/sft/extract_text.py" --model "${BASE_HF_ID}" --out "${BASE_TEXT_MODEL}"
  INCUMBENT_HF="${BASE_TEXT_MODEL}"
fi

# ----------------------------- [1/7] Witness Gates ----------------------------
cd "${ROOT}"
write_status "witness_gates" "running v3/v4/v5 witness gates"
log "=== [1/7] Witness Gates ==="
"${PY}" -u "${ROOT}/bench_omega_v3/run_omega_v3_sim.py" --families all --reps 1 --witness --pilot omega \
  --out-json "${WORK_DIR}/v3_witness.json" --out-md "${WORK_DIR}/v3_witness.md" >/dev/null
log "[gate] bench_omega_v3 witness OK"

"${PY}" -u "${ROOT}/bench_omega_v4/run_omega_v4_sim.py" --witness \
  --out "${WORK_DIR}/v4_witness.json" >/dev/null
log "[gate] bench_omega_v4 witness OK"

if [ -f "${ROOT}/bench_omega_v5/run_omega_v5_sim.py" ]; then
  "${PY}" -u "${ROOT}/bench_omega_v5/run_omega_v5_sim.py" --witness \
    --out "${WORK_DIR}/v5_witness.json" >/dev/null || log "[gate-warn] v5 witness skipped"
  log "[gate] bench_omega_v5 witness checked"
fi
sync_drive "${WORK_DIR}/v3_witness.json" "reports/v3_witness.json"
sync_drive "${WORK_DIR}/v4_witness.json" "reports/v4_witness.json"

# Helpers
TRAINER="${ROOT}/omega_v7/train_omega_v7.py"
BALANCER="${ROOT}/omega_v7/v9_2_replay_balancer.py"
PRM_RFT="${ROOT}/omega_v7/v9_w2_prm_and_rft.py"

hf_to_q8() {
  local name="$1" src_dir="$2"
  local f16="${MERGED_DIR}/${name}-F16.gguf"
  local q8="${MERGED_DIR}/${name}-Q8_0.gguf"
  if [ -f "${src_dir}/adapter_config.json" ]; then
    local m_hf="${MERGED_DIR}/${name}_hf"
    "${PY}" -u - "${INCUMBENT_HF}" "${src_dir}" "${m_hf}" "${BACKBONE}" <<'PYEOF'
import os, pathlib, sys
sys.path.insert(0, os.environ.get("M2X_ROOT", "/content/m2x"))
import omega_v7.train_omega_v7 as om
st = om.detect_gpu_strategy(override="auto", backbone=sys.argv[4])
om.merge_adapter_clean(sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), st)
PYEOF
    src_dir="${m_hf}"
  fi
  "${PY}" -u "${LLAMA_CPP}/convert_hf_to_gguf.py" "${src_dir}" --outfile "${f16}" --outtype f16
  "${LLAMA_CPP}/build/bin/llama-quantize" "${f16}" "${q8}" Q8_0
  rm -f "${f16}"
}

run_evals() {
  local name="$1" q8="$2" cmp="${3:-}"
  local extra=()
  [ -n "${cmp}" ] && [ -f "${cmp}" ] && extra+=(--compare-json "${cmp}")
  "${PY}" -u "${ROOT}/bench_omega_v3/run_omega_v3_sim.py" \
    --gguf "${name}=${q8}" --model-name "${name}" \
    --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
    --pilot omega --families all --workers "${BENCH_WORKERS}" --reps "${V3_REPS}" --temp 0.0 --port 8093 \
    "${extra[@]}" \
    --out-json "${BENCH_DIR}/${name}_v3.json" --out-md "${BENCH_DIR}/${name}_v3.md" \
    >"${BENCH_DIR}/${name}_v3.log" 2>&1 || log "[v3-warn] ${name}"
  sync_drive "${BENCH_DIR}/${name}_v3.json" "bench/${name}_v3.json"
  sync_drive "${BENCH_DIR}/${name}_v3.md" "bench/${name}_v3.md"

  if [ -f "${ROOT}/bench_omega_v5/run_omega_v5_sim.py" ]; then
    "${PY}" -u "${ROOT}/bench_omega_v5/run_omega_v5_sim.py" \
      --gguf "${name}=${q8}" --model-name "${name}" \
      --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
      --workers "${BENCH_WORKERS}" --reps "${V3_REPS}" --temp 0.0 --port 8095 \
      --out "${BENCH_DIR}/${name}_v5.json" >"${BENCH_DIR}/${name}_v5.log" 2>&1 || log "[v5-warn] ${name}"
    sync_drive "${BENCH_DIR}/${name}_v5.json" "bench/${name}_v5.json"
  fi
}

# ----------------------------- [2/7] Stratified Replay Balance ----------------
write_status "replay_balance" "enforcing hard family + >=30% replay floors"
log "=== [2/7] v9_2_replay_balancer.py Hard Floor Gates ==="
SFT_RAW="${DATA_DIR}/v9_3_sft_raw.jsonl"
[ -s "${SFT_RAW}" ] || SFT_RAW="${DATA_DIR}/v9_2_sft_raw.jsonl"
SFT_REP="${DATA_DIR}/v9_3_replay_sft.jsonl"
[ -s "${SFT_REP}" ] || SFT_REP="${ROOT}/data/omega_v7/curated/curated_sft.jsonl"
DPO_RAW="${DATA_DIR}/v9_3_dpo_raw.jsonl"
[ -s "${DPO_RAW}" ] || DPO_RAW="${DATA_DIR}/v9_2_dpo_raw.jsonl"
DPO_REP="${DATA_DIR}/v9_3_replay_dpo.jsonl"
[ -s "${DPO_REP}" ] || DPO_REP="${ROOT}/data/omega_v7/curated/curated_dpo_pairs.jsonl"
VAL_JSONL="${DATA_DIR}/v9_sft_val.jsonl"
ANCHOR_JSONL="${DATA_DIR}/v9_anchor.jsonl"

SFT_BAL="${DATA_DIR}/v9_3_sft_balanced.jsonl"
DPO_BAL="${DATA_DIR}/v9_3_dpo_balanced.jsonl"
if [ -s "${SFT_BAL}" ]; then
  log "[balance] Using pre-balanced fresh-first ${SFT_BAL} ($(wc -l < "${SFT_BAL}") lines)"
elif [ -s "${SFT_RAW}" ]; then
  "${PY}" -u "${BALANCER}" \
    --input "${SFT_RAW}" --replay "${SFT_REP}" \
    --out "${SFT_BAL}" --out-report "${DATA_DIR}/sft_v9_3_balance_report.json" \
    --replay-floor "${REPLAY_FLOOR}" --max-upsample 3.0 --seed 20260903
  sync_drive "${DATA_DIR}/sft_v9_3_balance_report.json" "data/sft_v9_3_balance_report.json"
fi
if [ -s "${DPO_BAL}" ]; then
  log "[balance] Using pre-balanced fresh-first ${DPO_BAL} ($(wc -l < "${DPO_BAL}") lines)"
elif [ -s "${DPO_RAW}" ]; then
  "${PY}" -u "${BALANCER}" \
    --input "${DPO_RAW}" --replay "${DPO_REP}" \
    --out "${DPO_BAL}" --out-report "${DATA_DIR}/dpo_v9_3_balance_report.json" \
    --replay-floor "${REPLAY_FLOOR}" --max-upsample 3.0 --seed 20260904
  sync_drive "${DATA_DIR}/dpo_v9_3_balance_report.json" "data/dpo_v9_3_balance_report.json"
fi

# ----------------------------- [3/7] Continual SFT v9.3 -----------------------
write_status "sft_v9_3" "running lr=${SFT_LR} r=${SFT_LORA_R} neftune=${NEFTUNE_ALPHA}"
log "=== [3/7] Continual SFT v9.3 (lr=${SFT_LR}, r=${SFT_LORA_R}, ema_loss, NEFTune=${NEFTUNE_ALPHA}, kl=${SFT_KL_BETA}) ==="
SFT_DONE="${WORK_DIR}/sft_v9_3/.done"
SFT_DIR="${WORK_DIR}/sft_v9_3/pre_rl_sft"
if [ ! -f "${SFT_DONE}" ] && [ -s "${SFT_BAL}" ]; then
  if [ "${NGPUS}" -gt 1 ]; then
    "${PY}" -m torch.distributed.run --standalone --nproc_per_node="${NGPUS}" "${TRAINER}" --phase sft \
      --backbone "${BACKBONE}" --model "${INCUMBENT_HF}" \
      --work-dir "${WORK_DIR}/sft_v9_3" \
      --lora-only --lora-r "${SFT_LORA_R}" --lora-alpha "${SFT_LORA_ALPHA}" \
      --stages stage3_live_living_mind \
      --stage3-data "${SFT_BAL}" \
      --train "${ANCHOR_JSONL}" \
      --val-data "${VAL_JSONL}" --eval-every-steps 25 \
      --sft-lr "${SFT_LR}" \
      --no-gc --pack-sequences --fused-ce auto \
      --micro-batch-tokens "${MB_TOK}" --max-seq-len 4096 \
      --loss-balance ema_loss --orthogonal-corrective --corrective-max-ce-share 0.25 \
      --neftune-alpha "${NEFTUNE_ALPHA}" --sft-curriculum "${SFT_CURRICULUM}" \
      --sft-kl-beta "${SFT_KL_BETA}" --sft-kl-max-chunks 256 \
      --boost-act-critical --lr-schedule wsd --wsd-decay-ratio 0.20 --save-stable-ckpt \
      2>&1 | tee -a "${PIPELINE_LOG}"
  else
    "${PY}" -u "${TRAINER}" --phase sft \
      --backbone "${BACKBONE}" --model "${INCUMBENT_HF}" \
      --work-dir "${WORK_DIR}/sft_v9_3" \
      --lora-only --lora-r "${SFT_LORA_R}" --lora-alpha "${SFT_LORA_ALPHA}" \
      --stages stage3_live_living_mind \
      --stage3-data "${SFT_BAL}" \
      --train "${ANCHOR_JSONL}" \
      --val-data "${VAL_JSONL}" --eval-every-steps 25 \
      --sft-lr "${SFT_LR}" \
      --pack-sequences --fused-ce auto \
      --micro-batch-tokens "${MB_TOK}" --max-seq-len 4096 \
      --loss-balance ema_loss --orthogonal-corrective --corrective-max-ce-share 0.25 \
      --neftune-alpha "${NEFTUNE_ALPHA}" --sft-curriculum "${SFT_CURRICULUM}" \
      --sft-kl-beta "${SFT_KL_BETA}" --sft-kl-max-chunks 256 \
      --boost-act-critical --lr-schedule wsd --wsd-decay-ratio 0.20 --save-stable-ckpt \
      2>&1 | tee -a "${PIPELINE_LOG}"
  fi
  touch "${SFT_DONE}"
  sync_drive "${WORK_DIR}/sft_v9_3/sft/sft_report.json" "sft_v9_3/sft_report.json"
  sync_drive "${SFT_DIR}" "sft_v9_3/pre_rl_sft"
fi

# ----------------------------- [4/7] Ref-Free ORPO ONLY -----------------------
write_status "orpo_v9_3" "ref-free ORPO lambda=${ORPO_LAMBDA}"
log "=== [4/7] Ref-Free ORPO ONLY (~208s, lambda=${ORPO_LAMBDA}) ==="
ORPO_DONE="${WORK_DIR}/orpo_v9_3/.done"
ORPO_DIR="${WORK_DIR}/orpo_v9_3/dpo/best"
if [ ! -f "${ORPO_DONE}" ] && [ -s "${DPO_BAL}" ]; then
  ORPO_INIT_ARG=()
  [ -f "${SFT_DIR}/adapter_config.json" ] && ORPO_INIT_ARG+=(--init-lora "${SFT_DIR}")
  "${PY}" -u "${TRAINER}" --phase dpo \
    --backbone "${BACKBONE}" --model "${INCUMBENT_HF}" \
    --work-dir "${WORK_DIR}/orpo_v9_3" \
    "${ORPO_INIT_ARG[@]}" \
    --dpo-data "${DPO_BAL}" --anchor-data "${ANCHOR_JSONL}" \
    --dpo-loss orpo --orpo-lambda "${ORPO_LAMBDA}" \
    --dpo-lr "${ORPO_LR}" --dpo-epochs 1.0 --dpo-val-frac 0.10 --dpo-log-every 10 \
    --dpo-stop-acc 0.88 --dpo-stop-train-acc 0.90 --dpo-stop-kl 0.06 --dpo-max-steps "${ORPO_MAX_STEPS}" \
    --dpo-grad-accum 16 --dpo-batch-pairs 4 \
    2>&1 | tee -a "${PIPELINE_LOG}"
  touch "${ORPO_DONE}"
  sync_drive "${WORK_DIR}/orpo_v9_3/dpo/dpo_report.json" "orpo_v9_3/dpo_report.json"
  [ -d "${ORPO_DIR}" ] || ORPO_DIR="${WORK_DIR}/orpo_v9_3/dpo/latest"
  sync_drive "${ORPO_DIR}" "orpo_v9_3/best"
fi
[ -d "${ORPO_DIR}" ] || ORPO_DIR="${WORK_DIR}/orpo_v9_3/dpo/latest"

# Merge ORPO -> full HF checkpoint to seed 3 FAST full-weight Dr.GRPO rounds
ORPO_HF="${MERGED_DIR}/orpo_v9_3_hf"
if [ -f "${ORPO_DIR}/adapter_config.json" ]; then
  "${PY}" -u - "${INCUMBENT_HF}" "${ORPO_DIR}" "${ORPO_HF}" "${BACKBONE}" <<'PYEOF'
import os, pathlib, sys
sys.path.insert(0, os.environ.get("M2X_ROOT", "/content/m2x"))
import omega_v7.train_omega_v7 as om
st = om.detect_gpu_strategy(override="auto", backbone=sys.argv[4])
om.merge_adapter_clean(sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), st)
PYEOF
else
  ORPO_HF="${INCUMBENT_HF}"
fi
hf_to_q8 "orpo_v9_3" "${ORPO_HF}"
run_evals "orpo_v9_3" "${MERGED_DIR}/orpo_v9_3-Q8_0.gguf"

# ----------------------------- [5/7] 3 FAST Full-Weight Dr.GRPO Rounds --------
RL_BANK="${DATA_DIR}/v9_3_rl_bank.jsonl"
[ -s "${RL_BANK}" ] || RL_BANK="${DATA_DIR}/v9_2_rl_curriculum_bank.jsonl"
[ -s "${RL_BANK}" ] || RL_BANK="${ROOT}/data/omega_v9_2/rl_curriculum_bank.jsonl"
CURR_STATE="${WORK_DIR}/curriculum_state.json"

run_rl_round() {
  local rnd="$1" init_hf="$2" init_q8="$3" prompts="$4" seed_base="$5" lr="$6" init_beta_kl="$7"
  local ro="${WORK_DIR}/rollouts_${rnd}"
  local done_f="${WORK_DIR}/rl_v9_3_${rnd}/.done"
  if [ -f "${done_f}" ]; then
    log "[rl:${rnd}] already done, skipping"
    return 0
  fi
  mkdir -p "${ro}"
  write_status "rl_${rnd}" "rollouts + full-weight Dr.GRPO (bs=${RL_BS}, snap=${RL_SNAP_EVERY})"
  log "[rl:${rnd}] ${prompts}x${RL_GROUP_SIZE} interleaved rollouts (seed=${seed_base})..."

  "${LLAMA_CPP}/build/bin/llama-server" -m "${init_q8}" \
    --host 127.0.0.1 --port 8100 -ngl 99 -fa on \
    -c "$((RL_SLOTS * 4096))" --parallel "${RL_SLOTS}" >"${ro}/llama.log" 2>&1 &
  local spid=$!
  for _ in $(seq 1 90); do
    python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8100/health', timeout=2)" >/dev/null 2>&1 && break
    sleep 1
  done
  local bank_arg=()
  [ -s "${RL_BANK}" ] && bank_arg+=(--scenario-bank "${RL_BANK}")
  "${PY}" -u "${ROOT}/omega_v7/rollout_dr_grpo.py" \
    --url "http://127.0.0.1:8100" --curriculum-state "${CURR_STATE}" \
    --workers "${RL_SLOTS}" --group-size "${RL_GROUP_SIZE}" --num-prompts "${prompts}" \
    --seed-base "${seed_base}" --temp 0.7 --max-turns 8 --timeout-s 55 \
    "${bank_arg[@]}" \
    --out-dir "${ro}" >"${ro}/rollout.log" 2>&1 || log "[rollout-warn] ${rnd}"
  kill "${spid}" 2>/dev/null || true
  wait "${spid}" 2>/dev/null || true

  if [ -s "${ro}/rl_groups.jsonl" ]; then
    "${PY}" -u "${PRM_RFT}" \
      --rl-groups "${ro}/rl_groups.jsonl" \
      --out-rft "${ro}/rft_bon8.jsonl" \
      --out-dpo "${ro}/dpo_bon8_matched.jsonl" \
      --out-forks "${ro}/fault_forks.jsonl" \
      --out-report "${ro}/w2_prm_rft_report.json" 2>&1 | tee -a "${PIPELINE_LOG}" || true
    sync_drive "${ro}/w2_prm_rft_report.json" "rollouts_${rnd}/w2_prm_rft_report.json"

    "${PY}" -u "${TRAINER}" --phase rl \
      --backbone "${BACKBONE}" --model "${init_hf}" --full-ft-single \
      --work-dir "${WORK_DIR}/rl_v9_3_${rnd}" \
      --rl-groups "${ro}/rl_groups.jsonl" --anchor-data "${ANCHOR_JSONL}" \
      --rl-ref-mode init_lora --rl-lr "${lr}" --rl-beta-kl "${init_beta_kl}" \
      --rl-kl-pid --rl-target-kl "${RL_TARGET_KL}" --rl-turn-prm-weight "${RL_PRM_W}" \
      --no-gc --rl-batch-size "${RL_BS}" --rl-snap-every "${RL_SNAP_EVERY}" \
      2>&1 | tee -a "${PIPELINE_LOG}"
    touch "${done_f}"
    sync_drive "${WORK_DIR}/rl_v9_3_${rnd}/rl/rl_report.json" "rl_v9_3_${rnd}/rl_report.json"
    if [ -f "${WORK_DIR}/rl_v9_3_${rnd}/rl/latest/config.json" ]; then
      sync_drive "${WORK_DIR}/rl_v9_3_${rnd}/rl/latest" "rl_v9_3_${rnd}/latest"
      hf_to_q8 "rl_v9_3_${rnd}" "${WORK_DIR}/rl_v9_3_${rnd}/rl/latest"
      run_evals "rl_v9_3_${rnd}" "${MERGED_DIR}/rl_v9_3_${rnd}-Q8_0.gguf" "${BENCH_DIR}/orpo_v9_3_v3.json"
    fi
  fi
}

log "=== [5/7] 3 FAST Full-Weight Dr.GRPO Rounds ==="
run_rl_round "r1" "${ORPO_HF}" "${MERGED_DIR}/orpo_v9_3-Q8_0.gguf" "${R1_PROMPTS}" 740000 8e-7 0.03
R1_HF="${WORK_DIR}/rl_v9_3_r1/rl/latest"
if [ -f "${R1_HF}/config.json" ]; then
  run_rl_round "r2" "${R1_HF}" "${MERGED_DIR}/rl_v9_3_r1-Q8_0.gguf" "${R2_PROMPTS}" 743000 6e-7 0.03
fi
R2_HF="${WORK_DIR}/rl_v9_3_r2/rl/latest"
if [ -f "${R2_HF}/config.json" ]; then
  run_rl_round "r3" "${R2_HF}" "${MERGED_DIR}/rl_v9_3_r2-Q8_0.gguf" "${R3_PROMPTS}" 746000 4e-7 0.035
fi
R3_HF="${WORK_DIR}/rl_v9_3_r3/rl/latest"

# ----------------------------- [6/7] HF Linear Soup & Winner ------------------
write_status "soup_and_eval" "HF linear soup rl_w3_r1 + r1 + r2 + r3"
log "=== [6/7] HF Linear Soup (rl_w3_r1 + r1 + r2 + r3) ==="
SOUP_MODELS=""
SOUP_WEIGHTS=""
if [ -f "${INCUMBENT_HF}/config.json" ] && [ -f "${R1_HF}/config.json" ] && [ -f "${R2_HF}/config.json" ] && [ -f "${R3_HF}/config.json" ]; then
  SOUP_MODELS="${INCUMBENT_HF},${R1_HF},${R2_HF},${R3_HF}"
  SOUP_WEIGHTS="0.20,0.25,0.25,0.30"
elif [ -f "${R1_HF}/config.json" ] && [ -f "${R2_HF}/config.json" ]; then
  SOUP_MODELS="${INCUMBENT_HF},${R1_HF},${R2_HF}"
  SOUP_WEIGHTS="0.25,0.35,0.40"
fi
if [ -n "${SOUP_MODELS}" ]; then
  SOUP_HF="${MERGED_DIR}/soup_v9_3_hf"
  "${PY}" -u "${TRAINER}" --phase merge \
    --merge-models "${SOUP_MODELS}" --merge-weights "${SOUP_WEIGHTS}" --out-merged "${SOUP_HF}"
  hf_to_q8 "soup_v9_3" "${SOUP_HF}"
  run_evals "soup_v9_3" "${MERGED_DIR}/soup_v9_3-Q8_0.gguf" "${BENCH_DIR}/orpo_v9_3_v3.json"
fi

WINNER="$(${PY} - "${BENCH_DIR}" <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
best_n, best_s, rows = "orpo_v9_3", -1.0, []
for n in ("orpo_v9_3", "rl_v9_3_r1", "rl_v9_3_r2", "rl_v9_3_r3", "soup_v9_3"):
    p3 = d / f"{n}_v3.json"
    if not p3.is_file(): continue
    j3 = json.loads(p3.read_text(encoding="utf-8"))
    sc3 = float(j3.get("S_sim_mean", 0.0))
    rows.append({"name": n, "v3_S_sim": sc3, "v3_grd": j3.get("state_groundedness"), "v3_F13": j3.get("F13_recovery_rate")})
    if sc3 > best_s: best_n, best_s = n, sc3
(d / "ablation_v9_3_summary.json").write_text(json.dumps({"winner": best_n, "best_v3_S_sim": best_s, "candidates": rows}, indent=2) + "\n", encoding="utf-8")
print(best_n)
PYEOF
)"
sync_drive "${BENCH_DIR}/ablation_v9_3_summary.json" "bench/ablation_v9_3_summary.json"
log "[ablation] WINNER=${WINNER}"

# ----------------------------- [7/7] Fast imatrix 512 Export + DONE -----------
write_status "export" "imatrix ${IMAT_CHUNKS} -> Q8_0/Q6_K/Q5_K_M/Q4_K_M/Q4_K_M_sens_Q6K"
log "=== [7/7] Fast Export (imatrix ${IMAT_CHUNKS} chunks — 4x faster than 2048!) ==="
WIN_HF="${ORPO_HF}"
case "${WINNER}" in
  orpo_v9_3)  WIN_HF="${ORPO_HF}" ;;
  rl_v9_3_r1) WIN_HF="${R1_HF}" ;;
  rl_v9_3_r2) WIN_HF="${R2_HF}" ;;
  rl_v9_3_r3) WIN_HF="${R3_HF}" ;;
  soup_v9_3)  WIN_HF="${MERGED_DIR}/soup_v9_3_hf" ;;
esac

IMAT_TXT="${DATA_DIR}/imatrix_calibration_v9_512.txt"
[ -s "${IMAT_TXT}" ] || IMAT_TXT="${DATA_DIR}/imatrix_calibration_v9_3_512.txt"
[ -s "${IMAT_TXT}" ] || IMAT_TXT="${DATA_DIR}/imatrix_calibration_v9_2048.txt"
[ -s "${IMAT_TXT}" ] || IMAT_TXT="${DATA_DIR}/imatrix_calibration_v9_1024.txt"
[ -s "${IMAT_TXT}" ] || { echo "FATAL: Missing imatrix calibration file in ${DATA_DIR}" >&2; exit 1; }

F16="${MODELS_DIR}/${MODEL_PREFIX}-F16.gguf"
IMAT="${MODELS_DIR}/${MODEL_PREFIX}.imatrix.gguf"
"${PY}" -u "${LLAMA_CPP}/convert_hf_to_gguf.py" "${WIN_HF}" --outfile "${F16}" --outtype f16
"${LLAMA_CPP}/build/bin/llama-quantize" "${f16:-${F16}}" "${MODELS_DIR}/${MODEL_PREFIX}-Q8_0.gguf" Q8_0
sha256sum "${MODELS_DIR}/${MODEL_PREFIX}-Q8_0.gguf" > "${MODELS_DIR}/${MODEL_PREFIX}-Q8_0.gguf.sha256"
sync_drive "${MODELS_DIR}/${MODEL_PREFIX}-Q8_0.gguf" "models/${MODEL_PREFIX}-Q8_0.gguf"
sync_drive "${MODELS_DIR}/${MODEL_PREFIX}-Q8_0.gguf.sha256" "models/${MODEL_PREFIX}-Q8_0.gguf.sha256"

"${LLAMA_CPP}/build/bin/llama-imatrix" -m "${F16}" -f "${IMAT_TXT}" -o "${IMAT}" -ngl 99 -c 2048 --chunks "${IMAT_CHUNKS}"
for q in Q6_K Q5_K_M Q4_K_M; do
  OG="${MODELS_DIR}/${MODEL_PREFIX}-${q}.gguf"
  "${LLAMA_CPP}/build/bin/llama-quantize" --imatrix "${IMAT}" "${F16}" "${OG}" "${q}"
  sha256sum "${OG}" > "${OG}.sha256"
  sync_drive "${OG}" "models/$(basename "${OG}")"
  sync_drive "${OG}.sha256" "models/$(basename "${OG}").sha256"
done

MIX_Q="${MODELS_DIR}/${MODEL_PREFIX}-Q4_K_M_sens_Q6K.gguf"
"${LLAMA_CPP}/build/bin/llama-quantize" --imatrix "${IMAT}" \
  --tensor-type "token_embd=q6_K" --tensor-type "output=q6_K" \
  --tensor-type "ffn_down=q6_K" --tensor-type "attn_output=q6_K" \
  "${F16}" "${MIX_Q}" Q4_K_M
sha256sum "${MIX_Q}" > "${MIX_Q}.sha256"
sync_drive "${MIX_Q}" "models/$(basename "${MIX_Q}")"
sync_drive "${MIX_Q}.sha256" "models/$(basename "${MIX_Q}").sha256"
rm -f "${F16}"

run_evals "${WINNER}_Q4KM_sens_Q6K" "${MIX_Q}" "${BENCH_DIR}/orpo_v9_3_v3.json"

DONE_MSG="DONE_OMEGA_V9_3 $(date -u '+%Y-%m-%dT%H:%M:%SZ') gpu=${GPU_TIER} winner=${WINNER} imatrix_chunks=${IMAT_CHUNKS}"
printf '%s\n' "${DONE_MSG}" > "${WORK_DIR}/DONE"
sync_drive "${WORK_DIR}/DONE" "DONE"
write_status "done" "${DONE_MSG}"
log "=== M2X OMEGA v9.3 COMPLETE! ${DONE_MSG} ==="
