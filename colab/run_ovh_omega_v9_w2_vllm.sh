#!/usr/bin/env bash
# ==============================================================================
# M2X OMEGA v9 Wave 2 — vLLM Prefix-Cache LoRA Serving + PRM/BoN-RFT + MCTS-lite
#                       + AdaptiveKLPID Dr.GRPO + Delta-Space Merge
# ==============================================================================
# Exclusively uses Wave-2 RL seeds strictly in 700400..729999:
#   - Round 1 (Online + Fault Fork Mining): 700400+
#   - Round 2 (MCTS-lite Fault-Fork Trees): 710000+
#   - Round 3 (Refreshed Hard Curriculum) : 720000+
# Features:
#   - High-throughput vLLM bf16 server with `--enable-prefix-caching` AND
#     `--enable-lora --max-loras 4` (hot-swap adapters without reloading base!).
#   - Automatic fallback to `llama-server` Q8_0 if vLLM is absent/unhealthy.
#   - `omega_v7/v9_w2_prm_and_rft.py`: DeterministicASTPRM filtering, BoN (N=8)
#     RFT SFT + length-matched DPO (`margin>=0.4`, `len_ratio<=1.6`), and
#     deduplicated MCTS-lite fault forks.
#   - `AdaptiveKLPID`: tunes `--rl-beta-kl` smoothly in [0.005, 0.25] toward
#     `target_kl=0.025` after every round (zero windup).
#   - `omega_v7/v9_delta_merge.py`: effective-weight delta_linear / ties / dare.
# ==============================================================================
set -euo pipefail

if [ -d /workspace ] && [ -w /workspace ]; then
  WORKSPACE="/workspace"
elif [ ! -e /workspace ] && mkdir -p /workspace 2>/dev/null && [ -w /workspace ]; then
  WORKSPACE="/workspace"
else
  WORKSPACE="/tmp/m2x_ws"
  mkdir -p "${WORKSPACE}"
fi
export WORKSPACE
export HOME="${WORKSPACE}"
export PATH="${WORKSPACE}/venv/bin:${WORKSPACE}/.local/bin:${WORKSPACE}/.cargo/bin:/usr/local/cuda/bin:${PATH}"
export PYTHONIOENCODING="utf-8"
export PYTHONUNBUFFERED="1"
export TOKENIZERS_PARALLELISM="false"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

S3_PREFIX="${S3_PREFIX:-omega_v9_w2_rl}"
BASE_LORA_S3="${BASE_LORA_S3:-omega_v81/dpo_v81/latest}"
WORK_DIR="${WORKSPACE}/runs/omega_v9_w2"
MODELS_DIR="${WORKSPACE}/models/omega_v9_w2"
ROOT="${WORKSPACE}/m2x"
BASE_TEXT_MODEL="${WORKSPACE}/models/ministral_3b_text"
LLAMA_CPP="${WORKSPACE}/llama.cpp"
OVH_S3_CREDS="${WORKSPACE}/.ovh_s3_creds.json"
PIPELINE_LOG="${WORK_DIR}/pipeline_w2_vllm.log"
MODEL_PREFIX="${MODEL_PREFIX:-m2x_omega_v9_w2}"

CURR_STATE="${WORK_DIR}/curriculum_state.json"
PID_STATE="${WORK_DIR}/kl_pid_state.json"
ANCHOR_FILE="${WORK_DIR}/w2_anchor.jsonl"

# Strictly disjoint Wave-2 RL seed blocks inside 700400..729999
R1_PROMPTS="${R1_PROMPTS:-360}"
R2_FORKS_MAX="${R2_FORKS_MAX:-320}"
R3_PROMPTS="${R3_PROMPTS:-320}"
R1_SEED_BASE="${R1_SEED_BASE:-700400}"
R2_SEED_BASE="${R2_SEED_BASE:-710000}"
R3_SEED_BASE="${R3_SEED_BASE:-720000}"
RL_GROUP_SIZE="${RL_GROUP_SIZE:-8}"
RL_BATCH_SIZE="${RL_BATCH_SIZE:-8}"
MAX_LORA_RANK="${MAX_LORA_RANK:-64}"
VLLM_PORT="${VLLM_PORT:-8000}"
LLAMA_PORT="${LLAMA_PORT:-8093}"
LLAMA_SLOTS="${LLAMA_SLOTS:-12}"
USE_VLLM="${USE_VLLM:-1}"
TARGET_KL="${TARGET_KL:-0.025}"
INIT_BETA_KL="${INIT_BETA_KL:-0.03}"

mkdir -p "${WORK_DIR}" "${MODELS_DIR}" "${WORK_DIR}/merged" "${WORK_DIR}/bench_v3"
cd "${WORKSPACE}"

log() {
  local ts msg
  ts="$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  msg="[${ts}] $*"
  printf '%s\n' "${msg}" | tee -a "${PIPELINE_LOG}"
}

PY="${WORKSPACE}/venv/bin/python"
export PYTHONPATH="${ROOT}:${ROOT}/sim:${ROOT}/dsl:${PYTHONPATH:-}"
TRAINER="${ROOT}/omega_v7/train_omega_v7.py"
ROLLOUT="${ROOT}/omega_v7/rollout_dr_grpo.py"
W2_PRM="${ROOT}/omega_v7/v9_w2_prm_and_rft.py"
DELTA_MERGER="${ROOT}/omega_v7/v9_delta_merge.py"
S3_SYNC="${ROOT}/colab/ovh_s3_sync.py"
BASE_LORA="${WORKSPACE}/base_lora_w2"

upload_s3_file() { [ -f "${OVH_S3_CREDS}" ] && "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "$1" "${S3_PREFIX}/$2" 2>&1 | tee -a "${PIPELINE_LOG}" || true; }
upload_s3_dir() { [ -f "${OVH_S3_CREDS}" ] && "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload-dir "$1" "${S3_PREFIX}/$2" 2>&1 | tee -a "${PIPELINE_LOG}" || true; }
trap 'upload_s3_file "${PIPELINE_LOG}" "pipeline_w2_vllm.log"' EXIT

log "=== M2X OMEGA v9 WAVE 2 RL (vLLM Prefix-Cache + LoRA + PRM + MCTS-lite + KL-PID) ==="

# Initialize AdaptiveKLPID state
"${PY}" -u - "${PID_STATE}" "${TARGET_KL}" "${INIT_BETA_KL}" <<'PYEOF'
import json, pathlib, sys
from omega_v7.v9_w2_prm_and_rft import AdaptiveKLPID
p = pathlib.Path(sys.argv[1])
if not p.is_file():
    pid = AdaptiveKLPID(target_kl=float(sys.argv[2]), beta_kl=float(sys.argv[3]))
    p.write_text(json.dumps(pid.to_dict(), indent=2) + "\n", encoding="utf-8")
print(f"[kl-pid] init beta_kl={json.loads(p.read_text())['beta_kl']:.5f} target={sys.argv[2]}", flush=True)
PYEOF

pid_get_beta() {
  "${PY}" -c "import json; print(round(float(json.load(open('${PID_STATE}'))['beta_kl']), 6))"
}

pid_update_from_report() {
  local rep_json="$1"
  "${PY}" -u - "${PID_STATE}" "${rep_json}" <<'PYEOF'
import json, pathlib, sys
from omega_v7.v9_w2_prm_and_rft import AdaptiveKLPID
pid_p, rep_p = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
if not rep_p.is_file():
    raise SystemExit(0)
pid = AdaptiveKLPID.from_dict(json.loads(pid_p.read_text(encoding="utf-8")))
obs_kl = float(json.loads(rep_p.read_text(encoding="utf-8")).get("mean_kl", pid.target_kl))
new_beta = pid.update(obs_kl)
pid_p.write_text(json.dumps(pid.to_dict(), indent=2) + "\n", encoding="utf-8")
print(f"[kl-pid] obs_kl={obs_kl:.5f} -> beta_kl={new_beta:.5f} (integral={pid.integral:.4f})", flush=True)
PYEOF
}

merge_hf_and_q8() {
  local name="$1" lora_dir="$2"
  local m_hf="${WORK_DIR}/merged/${name}_hf"
  local f16="${WORK_DIR}/merged/${name}-F16.gguf"
  local q8="${WORK_DIR}/merged/${name}-Q8_0.gguf"
  "${PY}" -u - "${BASE_TEXT_MODEL}" "${lora_dir}" "${m_hf}" <<'PYEOF'
import os, pathlib, sys
sys.path.insert(0, os.path.join(os.environ["WORKSPACE"], "m2x"))
import omega_v7.train_omega_v7 as om
st = om.detect_gpu_strategy(override="auto", backbone="ministral-3-3b")
om.merge_adapter_clean(sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), st)
PYEOF
  if [ -x "${LLAMA_CPP}/build/bin/llama-quantize" ]; then
    "${PY}" -u "${LLAMA_CPP}/convert_hf_to_gguf.py" "${m_hf}" --outfile "${f16}" --outtype f16
    "${LLAMA_CPP}/build/bin/llama-quantize" "${f16}" "${q8}" Q8_0
    rm -f "${f16}"
  fi
}

# Run rollouts using vLLM bf16 prefix-caching + LoRA hot-swap, falling back to llama-server Q8_0
run_vllm_lora_rollouts() {
  local tag="$1" lora_name="$2" lora_dir="$3" q8_fallback="$4" prompts="$5" seed_base="$6" scenarios_arg="${7:-}"
  local ro="${WORK_DIR}/rollouts_${tag}"
  mkdir -p "${ro}"
  local extra_ro=()
  if [ -n "${scenarios_arg}" ] && [ -s "${scenarios_arg}" ]; then
    extra_ro+=(--scenarios-jsonl "${scenarios_arg}")
  fi
  local used_vllm=0

  if [ "${USE_VLLM}" = "1" ] && "${PY}" -c "import vllm" >/dev/null 2>&1; then
    log "[vllm:${tag}] Serving base+LoRA (${lora_name}) w/ prefix caching (seeds=${seed_base}+)..."
    (
      "${PY}" -m vllm.entrypoints.openai.api_server \
        --model "${BASE_TEXT_MODEL}" \
        --dtype bfloat16 --enable-prefix-caching \
        --enable-lora --max-loras 4 --max-lora-rank "${MAX_LORA_RANK}" \
        --lora-modules "${lora_name}=${lora_dir}" \
        --max-model-len 4096 --gpu-memory-utilization 0.85 \
        --host 127.0.0.1 --port "${VLLM_PORT}" >"${ro}/vllm.log" 2>&1 &
      vpid=$!
      trap "kill ${vpid} 2>/dev/null || true; wait ${vpid} 2>/dev/null || true" EXIT
      ready=0
      for _ in $(seq 1 120); do
        if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${VLLM_PORT}/health', timeout=2)" >/dev/null 2>&1; then
          ready=1; break
        fi
        sleep 1
      done
      if [ "${ready}" -eq 1 ]; then
        "${PY}" -u "${ROLLOUT}" \
          --url "http://127.0.0.1:${VLLM_PORT}" --model "${lora_name}" --vllm-bf16 \
          --curriculum-state "${CURR_STATE}" \
          --workers 24 --group-size "${RL_GROUP_SIZE}" --num-prompts "${prompts}" \
          --seed-base "${seed_base}" --temp 0.7 --max-turns 8 --timeout-s 50 \
          "${extra_ro[@]}" \
          --out-dir "${ro}" >"${ro}/rollout_vllm.log" 2>&1
      else
        echo "[vllm-warn] server failed health check" >>"${ro}/rollout_vllm.log"
        exit 2
      fi
    ) && used_vllm=1 || log "[vllm:${tag}] fallback -> llama-server Q8_0"
  fi

  if [ "${used_vllm}" -eq 0 ]; then
    (
      "${LLAMA_CPP}/build/bin/llama-server" \
        -m "${q8_fallback}" --host 127.0.0.1 --port "${LLAMA_PORT}" -ngl 99 -fa on \
        -c "$((LLAMA_SLOTS * 4096))" --parallel "${LLAMA_SLOTS}" >"${ro}/llama.log" 2>&1 &
      spid=$!
      trap "kill ${spid} 2>/dev/null || true; wait ${spid} 2>/dev/null || true" EXIT
      for _ in $(seq 1 90); do
        python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${LLAMA_PORT}/health', timeout=2)" >/dev/null 2>&1 && break
        sleep 1
      done
      "${PY}" -u "${ROLLOUT}" \
        --url "http://127.0.0.1:${LLAMA_PORT}" \
        --curriculum-state "${CURR_STATE}" \
        --workers "${LLAMA_SLOTS}" --group-size "${RL_GROUP_SIZE}" --num-prompts "${prompts}" \
        --seed-base "${seed_base}" --temp 0.7 --max-turns 8 --timeout-s 50 \
        "${extra_ro[@]}" \
        --out-dir "${ro}" >"${ro}/rollout_llama.log" 2>&1
    )
  fi
  upload_s3_file "${ro}/rollout_report.json" "rollouts_${tag}/rollout_report.json"
  log "[rollouts:${tag}] backend=$([ ${used_vllm} -eq 1 ] && echo vllm_bf16_lora || echo llama_q8) groups=$(wc -l < "${ro}/rl_groups.jsonl" 2>/dev/null || echo 0)"
}

# Unit gate before spending GPU time
log "=== [0/5] Running Wave-2 RL PRM/PID/Fork/BoN-RFT unit gate ==="
"${PY}" -u "${ROOT}/omega_v7/test_v9_w2_rl.py" 2>&1 | tee -a "${PIPELINE_LOG}"

CUR_LORA="${BASE_LORA}"
CUR_TAG="base_w2"
[ -f "${WORK_DIR}/merged/${CUR_TAG}-Q8_0.gguf" ] || merge_hf_and_q8 "${CUR_TAG}" "${CUR_LORA}"

# ==============================================================================
# [1/5] Round 1: Online Rollouts + PRM BoN-RFT + MCTS-lite Fault Forks + Dr.GRPO
# ==============================================================================
BETA_R1="$(pid_get_beta)"
log "=== [1/5] Round 1 (seeds=${R1_SEED_BASE}+, beta_kl=${BETA_R1}) ==="
run_vllm_lora_rollouts "r1" "w2_base" "${CUR_LORA}" "${WORK_DIR}/merged/${CUR_TAG}-Q8_0.gguf" "${R1_PROMPTS}" "${R1_SEED_BASE}"
RO1="${WORK_DIR}/rollouts_r1"

"${PY}" -u "${W2_PRM}" \
  --rl-groups "${RO1}/rl_groups.jsonl" \
  --out-rft "${WORK_DIR}/rft_bon8_r1.jsonl" \
  --out-dpo "${WORK_DIR}/dpo_bon8_r1.jsonl" \
  --out-forks "${WORK_DIR}/fault_forks_r1.jsonl" \
  --out-report "${WORK_DIR}/w2_prm_rft_r1.json" \
  --best-of-n "${RL_GROUP_SIZE}" --min-reward 0.85 --min-dpo-margin 0.40 --max-len-ratio 1.60 \
  --seed-base "${R2_SEED_BASE}" --max-total-forks "${R2_FORKS_MAX}" 2>&1 | tee -a "${PIPELINE_LOG}"
upload_s3_file "${WORK_DIR}/w2_prm_rft_r1.json" "w2_prm_rft_r1.json"

if [ -s "${RO1}/rl_groups.jsonl" ]; then
  "${PY}" -u "${TRAINER}" --phase rl \
    --backbone ministral-3-3b --model "${BASE_TEXT_MODEL}" \
    --work-dir "${WORK_DIR}/rl_w2_r1" \
    --init-lora "${CUR_LORA}" \
    --rl-groups "${RO1}/rl_groups.jsonl" \
    --anchor-data "${ANCHOR_FILE}" \
    --rl-ref-mode init_lora --rl-lr 8e-7 --rl-beta-kl "${BETA_R1}" --rl-batch-size "${RL_BATCH_SIZE}" \
    2>&1 | tee -a "${PIPELINE_LOG}"
  pid_update_from_report "${WORK_DIR}/rl_w2_r1/rl/rl_report.json"
  upload_s3_dir "${WORK_DIR}/rl_w2_r1/rl/latest" "rl_w2_r1/latest"
  CUR_LORA="${WORK_DIR}/rl_w2_r1/rl/latest"
  CUR_TAG="rl_w2_r1"
  merge_hf_and_q8 "${CUR_TAG}" "${CUR_LORA}"
fi

# ==============================================================================
# [2/5] Round 2: MCTS-lite Fault-Fork Tree Rollouts + PID-Tuned Dr.GRPO
# ==============================================================================
BETA_R2="$(pid_get_beta)"
log "=== [2/5] Round 2 MCTS-lite Fault Forks (seeds=${R2_SEED_BASE}+, beta_kl=${BETA_R2}) ==="
run_vllm_lora_rollouts "r2_forks" "w2_r1" "${CUR_LORA}" "${WORK_DIR}/merged/${CUR_TAG}-Q8_0.gguf" "${R2_FORKS_MAX}" "${R2_SEED_BASE}" "${WORK_DIR}/fault_forks_r1.jsonl"
RO2="${WORK_DIR}/rollouts_r2_forks"

"${PY}" -u "${W2_PRM}" \
  --rl-groups "${RO2}/rl_groups.jsonl" \
  --out-rft "${WORK_DIR}/rft_bon8_r2.jsonl" \
  --out-dpo "${WORK_DIR}/dpo_bon8_r2.jsonl" \
  --out-report "${WORK_DIR}/w2_prm_rft_r2.json" \
  --best-of-n "${RL_GROUP_SIZE}" --min-reward 0.85 --min-dpo-margin 0.40 --max-len-ratio 1.60 2>&1 | tee -a "${PIPELINE_LOG}"

if [ -s "${RO2}/rl_groups.jsonl" ]; then
  "${PY}" -u "${TRAINER}" --phase rl \
    --backbone ministral-3-3b --model "${BASE_TEXT_MODEL}" \
    --work-dir "${WORK_DIR}/rl_w2_r2" \
    --init-lora "${CUR_LORA}" \
    --rl-groups "${RO2}/rl_groups.jsonl" \
    --anchor-data "${ANCHOR_FILE}" \
    --rl-ref-mode init_lora --rl-lr 6e-7 --rl-beta-kl "${BETA_R2}" --rl-batch-size "${RL_BATCH_SIZE}" \
    2>&1 | tee -a "${PIPELINE_LOG}"
  pid_update_from_report "${WORK_DIR}/rl_w2_r2/rl/rl_report.json"
  upload_s3_dir "${WORK_DIR}/rl_w2_r2/rl/latest" "rl_w2_r2/latest"
  CUR_LORA="${WORK_DIR}/rl_w2_r2/rl/latest"
  CUR_TAG="rl_w2_r2"
  merge_hf_and_q8 "${CUR_TAG}" "${CUR_LORA}"
fi

# ==============================================================================
# [3/5] Round 3: Refreshed Auto-Curriculum Rollouts + PID-Tuned Dr.GRPO
# ==============================================================================
BETA_R3="$(pid_get_beta)"
log "=== [3/5] Round 3 Hard Curriculum (seeds=${R3_SEED_BASE}+, beta_kl=${BETA_R3}) ==="
run_vllm_lora_rollouts "r3" "w2_r2" "${CUR_LORA}" "${WORK_DIR}/merged/${CUR_TAG}-Q8_0.gguf" "${R3_PROMPTS}" "${R3_SEED_BASE}"
RO3="${WORK_DIR}/rollouts_r3"

if [ -s "${RO3}/rl_groups.jsonl" ]; then
  "${PY}" -u "${TRAINER}" --phase rl \
    --backbone ministral-3-3b --model "${BASE_TEXT_MODEL}" \
    --work-dir "${WORK_DIR}/rl_w2_r3" \
    --init-lora "${CUR_LORA}" \
    --rl-groups "${RO3}/rl_groups.jsonl" \
    --anchor-data "${ANCHOR_FILE}" \
    --rl-ref-mode init_lora --rl-lr 4e-7 --rl-beta-kl "${BETA_R3}" --rl-batch-size "${RL_BATCH_SIZE}" \
    2>&1 | tee -a "${PIPELINE_LOG}"
  pid_update_from_report "${WORK_DIR}/rl_w2_r3/rl/rl_report.json"
  upload_s3_dir "${WORK_DIR}/rl_w2_r3/rl/latest" "rl_w2_r3/latest"
fi
upload_s3_file "${PID_STATE}" "kl_pid_state.json"

# ==============================================================================
# [4/5] Effective-Weight Delta-Space Merge (v9_delta_merge.py)
# ==============================================================================
L1="${WORK_DIR}/rl_w2_r1/rl/latest"
L2="${WORK_DIR}/rl_w2_r2/rl/latest"
L3="${WORK_DIR}/rl_w2_r3/rl/latest"
if [ -f "${L1}/adapter_config.json" ] && [ -f "${L2}/adapter_config.json" ] && [ -f "${L3}/adapter_config.json" ]; then
  for spec in "w2_delta_lin:delta_linear:1.0:1.0" "w2_ties_s08:ties:0.8:0.5" "w2_dare_s09:dare:0.9:0.5"; do
    IFS=':' read -r mname mmeth mscale mdens <<< "${spec}"
    log "[delta-merge] ${mname} (${mmeth}, scale=${mscale}, density=${mdens})"
    "${PY}" -u "${DELTA_MERGER}" \
      --base-model "${BASE_TEXT_MODEL}" \
      --loras "${L1},${L2},${L3}" \
      --base-lora "${BASE_LORA}" \
      --weights "0.25,0.40,0.35" \
      --method "${mmeth}" --scale "${mscale}" --density "${mdens}" --seed 2026092 \
      --out-dir "${WORK_DIR}/merged/${mname}_hf" 2>&1 | tee -a "${PIPELINE_LOG}"
  done
fi

# ==============================================================================
# [5/5] Done Marker
# ==============================================================================
printf 'DONE_OMEGA_V9_W2_VLLM %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" > "${WORK_DIR}/DONE"
upload_s3_file "${WORK_DIR}/DONE" "DONE"
log "=== M2X OMEGA v9 WAVE 2 vLLM RL PIPELINE COMPLETE ==="
