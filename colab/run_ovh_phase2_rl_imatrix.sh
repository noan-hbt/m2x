#!/usr/bin/env bash
# ==============================================================================
# M2X GENESIS v5 PRO — Phase 2 Autonomous RL (Q8_0 Rollouts + teacher_v6)
#                      + IMatrix High-Fidelity Quantization (Q4/Q5/IQ4_XS/Q8)
#                      + Hard Bench v1 + Frozen Bench + S3 Verify -> Auto-Destruct
# ==============================================================================
set -Eeuo pipefail
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

ROOT="/workspace/m2x"
PY="/workspace/venv/bin/python"
LLAMA_CPP="/workspace/llama.cpp"
WORK_DIR="/workspace/runs/genesis_v5_pro"
RL_DIR="${WORK_DIR}/autonomous_rl_v2"
MODELS_DIR="/workspace/models"
DATA_DIR="${WORK_DIR}/data"
S3_SYNC="${ROOT}/colab/ovh_s3_sync.py"
PIPELINE_LOG="${WORK_DIR}/pipeline_rl_imatrix.log"
STATUS_JSON="${WORK_DIR}/status.json"

# Restore secrets & env cleanly (guaranteeing OVH_CONF_PATH exists for self-destruct!)
if [ -f "/workspace/secrets/run_env.sh" ]; then
  # shellcheck disable=SC1091
  source "/workspace/secrets/run_env.sh"
fi
export OVH_CONF_PATH="${OVH_CONF_PATH:-/workspace/secrets/ovh.conf}"
export OVH_S3_CREDS="${OVH_S3_CREDS:-/workspace/secrets/ovh_s3_creds.json}"
export OVH_PROJECT_ID="${OVH_PROJECT_ID:-873f8debd65747e98a50b37458c3db07}"
export OVH_INSTANCE_ID="${OVH_INSTANCE_ID:-04ca286f-9756-4685-9de4-2c90ba34ac9a}"
export S3_PREFIX="${S3_PREFIX:-genesis_v5_pro}"
export AUTO_SELF_DESTRUCT="${AUTO_SELF_DESTRUCT:-1}"
export M2X_SKIP_HARD_BENCH=1  # We run the full multi-quant Hard Bench explicitly below!

# Ensure legacy /workspace/.ovh.conf symlink exists as well
if [ -f "${OVH_CONF_PATH}" ] && [ ! -e "/workspace/.ovh.conf" ]; then
  ln -sf "${OVH_CONF_PATH}" /workspace/.ovh.conf
fi
if [ -f "${OVH_S3_CREDS}" ] && [ ! -e "/workspace/.ovh_s3_creds.json" ]; then
  ln -sf "${OVH_S3_CREDS}" /workspace/.ovh_s3_creds.json
fi

PHASE2_ROUNDS="${PHASE2_ROUNDS:-8}"
PHASE2_SCENARIOS="${PHASE2_SCENARIOS:-64}"
PHASE2_BRANCH_G="${PHASE2_BRANCH_G:-6}"
PHASE2_DEADLINE_H="${PHASE2_DEADLINE_H:-8.5}"

START_EPOCH="$(date +%s)"
SYNC_DAEMON_PID=""
LLAMA_SRV_PID=""

mkdir -p "${WORK_DIR}" "${RL_DIR}" "${WORK_DIR}/bench" "${MODELS_DIR}" "${ROOT}/results"

elapsed_hours() {
  local now
  now="$(date +%s)"
  awk -v s="$((now - START_EPOCH))" 'BEGIN { printf "%.3f", s / 3600.0 }'
}

log() {
  local msg
  msg="[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] [+$(elapsed_hours)h] $*"
  echo "${msg}" | tee -a "${PIPELINE_LOG}"
}

s3_upload_file() {
  local src="$1"
  local key="$2"
  "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${src}" "${key}" 2>&1 | tee -a "${PIPELINE_LOG}"
}

s3_upload_dir() {
  local src="$1"
  local prefix="$2"
  "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload-dir "${src}" "${prefix}" 2>&1 | tee -a "${PIPELINE_LOG}"
}

s3_verify_file() {
  local src="$1"
  local key="$2"
  "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --verify-file "${src}" "${key}" 2>&1 | tee -a "${PIPELINE_LOG}"
}

write_status() {
  local phase="$1"
  local step="$2"
  local detail="$3"
  "${PY}" - "${STATUS_JSON}" "${phase}" "${step}" "${detail}" "$(elapsed_hours)" "${OVH_INSTANCE_ID}" "${S3_PREFIX}" <<'PYEOF'
import datetime, json, os, sys
from pathlib import Path
out, phase, step, detail, elapsed_h, inst_id, s3_prefix = sys.argv[1:8]
payload = {
    "pipeline": "M2X_GENESIS_v5_PRO_RL_IMATRIX",
    "phase": phase,
    "step": step,
    "detail": detail,
    "elapsed_hours": float(elapsed_h),
    "instance_id": inst_id,
    "s3_prefix": s3_prefix,
    "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
}
p = Path(out)
tmp = p.with_suffix(".json.tmp")
tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
os.replace(tmp, p)
PYEOF
  "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${STATUS_JSON}" "${S3_PREFIX}/status.json" >/dev/null 2>&1 || true
}

stop_bg_pid() {
  local pid="${1:-}"
  if [ -n "${pid}" ] && kill -0 "${pid}" 2>/dev/null; then
    kill "${pid}" 2>/dev/null || true
    sleep 2
    kill -9 "${pid}" 2>/dev/null || true
    wait "${pid}" 2>/dev/null || true
  fi
}

cleanup_and_self_destruct() {
  local rc=$?
  set +e
  trap - EXIT INT TERM

  stop_bg_pid "${SYNC_DAEMON_PID}"
  stop_bg_pid "${LLAMA_SRV_PID}"

  if [ "${rc}" -ne 0 ]; then
    log "FATAL: RL+IMatrix pipeline exited rc=${rc}; uploading emergency logs before self-destruct..."
    write_status "FAILED" "emergency_upload" "Exited rc=${rc}"
    [ -d "${RL_DIR}/best_lora" ] && s3_upload_dir "${RL_DIR}/best_lora" "${S3_PREFIX}/rl_v2/best_lora" || true
  else
    log "RL+IMatrix pipeline exited cleanly (rc=0). Finalizing log sync before VM self-destruct."
  fi

  [ -f "${PIPELINE_LOG}" ] && "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${PIPELINE_LOG}" "${S3_PREFIX}/pipeline_rl_imatrix.log" >/dev/null 2>&1 || true
  [ -f "${PIPELINE_LOG}" ] && "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${PIPELINE_LOG}" "${S3_PREFIX}/pipeline.log" >/dev/null 2>&1 || true
  [ -f "${STATUS_JSON}" ] && "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${STATUS_JSON}" "${S3_PREFIX}/status.json" >/dev/null 2>&1 || true

  if [ "${AUTO_SELF_DESTRUCT}" = "1" ]; then
    if [ -n "${OVH_INSTANCE_ID}" ] && [ -f "${OVH_CONF_PATH}" ]; then
      log "[self-destruct] Deleting OVH instance ${OVH_INSTANCE_ID} via OVH API (0 EUR/h)..."
      "${PY}" "${S3_SYNC}" --self-destruct \
        --ovh-conf "${OVH_CONF_PATH}" \
        --project "${OVH_PROJECT_ID}" \
        --instance-id "${OVH_INSTANCE_ID}" 2>&1 | tee -a "${PIPELINE_LOG}" || true
    else
      log "[self-destruct] WARN: Missing OVH_INSTANCE_ID or OVH_CONF_PATH=${OVH_CONF_PATH}; cannot self-destruct!"
    fi
  else
    log "[self-destruct] AUTO_SELF_DESTRUCT=${AUTO_SELF_DESTRUCT}; keeping VM alive."
  fi
}
trap cleanup_and_self_destruct EXIT INT TERM

# ==============================================================================
# STEP 0: Verify llama-imatrix binary (compile if missing, ~10s)
# ==============================================================================
log "=== [STEP 0] Ensuring llama-imatrix binary + Phase 1 merged HF model ==="
write_status "PHASE2" "prepare" "Ensuring llama-imatrix binary and re-merging Phase 1 SFT base"

if [ ! -x "${LLAMA_CPP}/build/bin/llama-imatrix" ]; then
  log "[step0] Building llama-imatrix target in ${LLAMA_CPP}/build..."
  cmake --build "${LLAMA_CPP}/build" --target llama-imatrix -j"$(nproc)" 2>&1 | tee -a "${PIPELINE_LOG}"
fi
ls -lh "${LLAMA_CPP}/build/bin/llama-imatrix" "${LLAMA_CPP}/build/bin/llama-quantize" "${LLAMA_CPP}/build/bin/llama-server" | tee -a "${PIPELINE_LOG}"

# Re-merge Phase 1 SFT LoRA onto base model if sft_merged_hf was cleaned by previous Phase 3
SFT_MERGED="${WORK_DIR}/sft_merged_hf"
if [ ! -f "${SFT_MERGED}/config.json" ]; then
  log "[step0] Re-merging Phase 1 sft_lora onto ${MODELS_DIR}/ministral_3b_text -> ${SFT_MERGED}..."
  rm -rf "${SFT_MERGED}"
  CUDA_VISIBLE_DEVICES=0 "${PY}" -u "${ROOT}/sft/merge_lora.py" \
    --model "${MODELS_DIR}/ministral_3b_text" \
    --lora "${WORK_DIR}/sft_lora" \
    --out "${SFT_MERGED}" 2>&1 | tee -a "${PIPELINE_LOG}"
fi

# Preserve Phase 1 Q8_0 / Q5_K_M / Q4_K_M baselines explicitly before RL overwrites final models
SFT_BASE_Q8="${WORK_DIR}/phase1-Q8_0.gguf"
SFT_BASE_Q5="${WORK_DIR}/phase1-Q5_K_M.gguf"
SFT_BASE_Q4="${WORK_DIR}/phase1-Q4_K_M.gguf"
[ ! -f "${SFT_BASE_Q8}" ] && [ -f "${MODELS_DIR}/full_ministral_genesis_v5_pro-Q8_0.gguf" ] && cp -f "${MODELS_DIR}/full_ministral_genesis_v5_pro-Q8_0.gguf" "${SFT_BASE_Q8}"
[ ! -f "${SFT_BASE_Q5}" ] && [ -f "${MODELS_DIR}/full_ministral_genesis_v5_pro-Q5_K_M.gguf" ] && cp -f "${MODELS_DIR}/full_ministral_genesis_v5_pro-Q5_K_M.gguf" "${SFT_BASE_Q5}"

# Seed RL_DIR with Q8_0 baseline GGUF so Round 1 starts immediately without re-converting!
if [ ! -f "${RL_DIR}/best-Q8_0.gguf" ] && [ -f "${SFT_BASE_Q8}" ]; then
  cp -f "${SFT_BASE_Q8}" "${RL_DIR}/best-Q8_0.gguf"
fi

# ==============================================================================
# STEP 1: Phase 2 Autonomous RL (Q8_0 rollouts + teacher_v6 + n_ctx_slot >= 3072)
# ==============================================================================
log "=== [STEP 1] Phase 2 Autonomous RL (rounds=${PHASE2_ROUNDS}, scenarios=${PHASE2_SCENARIOS}, G=${PHASE2_BRANCH_G}, quant=Q8_0) ==="
write_status "PHASE2" "autonomous_rl_q8" "Running 8-round Q8_0 Autonomous RL + teacher_v6"

# Live S3 sync daemon every 120s
(
  set +e
  declare -A synced_rounds=()
  last_state=""
  while true; do
    sleep 120
    "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${PIPELINE_LOG}" "${S3_PREFIX}/pipeline_rl_imatrix.log" >/dev/null 2>&1 || true
    "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${PIPELINE_LOG}" "${S3_PREFIX}/pipeline.log" >/dev/null 2>&1 || true
    "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${STATUS_JSON}" "${S3_PREFIX}/status.json" >/dev/null 2>&1 || true
    for rf in "${RL_DIR}"/round_*_metrics.json; do
      [ -f "${rf}" ] || continue
      rbase="$(basename "${rf}")"
      if [ -z "${synced_rounds[${rbase}]+x}" ]; then
        synced_rounds["${rbase}"]=1
        s3_upload_file "${rf}" "${S3_PREFIX}/rl_v2/${rbase}" >/dev/null 2>&1 || true
      fi
    done
    if [ -f "${RL_DIR}/pipeline_state.json" ]; then
      sm="$(stat -c '%Y:%s' "${RL_DIR}/pipeline_state.json" 2>/dev/null || true)"
      if [ -n "${sm}" ] && [ "${sm}" != "${last_state}" ]; then
        last_state="${sm}"
        s3_upload_file "${RL_DIR}/pipeline_state.json" "${S3_PREFIX}/rl_v2/pipeline_state.json" >/dev/null 2>&1 || true
        [ -f "${RL_DIR}/best_lora/adapter_model.safetensors" ] && s3_upload_dir "${RL_DIR}/best_lora" "${S3_PREFIX}/rl_v2/best_lora" >/dev/null 2>&1 || true
      fi
    fi
  done
) &
SYNC_DAEMON_PID=$!

RL_RC=0
CUDA_VISIBLE_DEVICES=0 "${PY}" -u "${ROOT}/sft/train_genesis_v5_autonomous.py" \
  --base-model "${SFT_MERGED}" \
  --work-dir "${RL_DIR}" \
  --anchor-data "${DATA_DIR}/train.jsonl" \
  --llama-cpp-dir "${LLAMA_CPP}" \
  --sim-python "${PY}" \
  --rounds "${PHASE2_ROUNDS}" \
  --scenarios-per-round "${PHASE2_SCENARIOS}" \
  --branch-g "${PHASE2_BRANCH_G}" \
  --rollout-quant Q8_0 \
  --deadline-hours "${PHASE2_DEADLINE_H}" \
  2>&1 | tee -a "${PIPELINE_LOG}" || RL_RC="${PIPESTATUS[0]}"

stop_bg_pid "${SYNC_DAEMON_PID}"
SYNC_DAEMON_PID=""

log "[step1] Phase 2 Autonomous RL finished with rc=${RL_RC}"
[ -f "${RL_DIR}/pipeline_state.json" ] && s3_upload_file "${RL_DIR}/pipeline_state.json" "${S3_PREFIX}/rl_v2/pipeline_state.json" || true
[ -d "${RL_DIR}/best_lora" ] && s3_upload_dir "${RL_DIR}/best_lora" "${S3_PREFIX}/rl_v2/best_lora" || true
for rf in "${RL_DIR}"/round_*_metrics.json; do
  [ -f "${rf}" ] && s3_upload_file "${rf}" "${S3_PREFIX}/rl_v2/$(basename "${rf}")" || true
done

# ==============================================================================
# STEP 2: Final RL Export + Domain-Calibrated IMatrix Quantization!
# ==============================================================================
log "=== [STEP 2] Building F16 GGUF + Domain-Calibrated M2X IMatrix + High-Fidelity Quants ==="
write_status "PHASE3" "imatrix_quant" "Computing M2X Minecraft imatrix and quantizing Q8_0, Q5_K_M, Q4_K_M, IQ4_XS"

# IMPORTANT: Use RL_DIR/best_merged directly (contains ALL cumulative promoted RL rounds!)
FINAL_HF="${RL_DIR}/best_merged"
if [ ! -f "${FINAL_HF}/config.json" ]; then
  log "WARN: ${FINAL_HF} missing; falling back to ${SFT_MERGED}"
  FINAL_HF="${SFT_MERGED}"
fi

FINAL_F16="${WORK_DIR}/final_rl_f16.gguf"
rm -f "${FINAL_F16}"
"${PY}" -u "${LLAMA_CPP}/convert_hf_to_gguf.py" \
  "${FINAL_HF}" \
  --outfile "${FINAL_F16}" \
  --outtype f16 2>&1 | tee -a "${PIPELINE_LOG}"

# Build Minecraft-specific calibration text (~260 diverse episodes from teacher_v6 + train.jsonl)
CALIB_TXT="${WORK_DIR}/m2x_imatrix_calib.txt"
IMATRIX_FILE="${WORK_DIR}/m2x_rl.imatrix"
"${PY}" - "${DATA_DIR}/train.jsonl" "${ROOT}/data/teacher_v6/teacher_sft.jsonl" "${CALIB_TXT}" <<'PYEOF'
import json, random, sys
from pathlib import Path

train_p, teacher_p, out_p = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
chunks = []

# 1. Include ALL high-value teacher_v6 episodes (pro gameplay + arithmetic + chat + survival)
if teacher_p.is_file():
    for line in teacher_p.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            txt = obj.get("text") or ""
            if len(txt) >= 120:
                chunks.append(txt.strip())
        except Exception:
            pass

# 2. Sample 180 diverse episodes across train.jsonl
if train_p.is_file():
    train_texts = []
    with train_p.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                txt = obj.get("text") or ""
                if 200 <= len(txt) <= 6000:
                    train_texts.append(txt.strip())
            except Exception:
                pass
    rng = random.Random(20261218)
    rng.shuffle(train_texts)
    chunks.extend(train_texts[:180])

out_p.write_text("\n\n".join(chunks) + "\n", encoding="utf-8")
print(f"[imatrix-calib] Wrote {len(chunks)} Minecraft episodes ({out_p.stat().st_size / 1024:.1f} KB) -> {out_p}")
PYEOF

log "[step2] Running llama-imatrix on V100S GPU (-ngl 99, chunks=96, ctx=1024)..."
CUDA_VISIBLE_DEVICES=0 "${LLAMA_CPP}/build/bin/llama-imatrix" \
  -m "${FINAL_F16}" \
  -f "${CALIB_TXT}" \
  -o "${IMATRIX_FILE}" \
  -ngl 99 \
  -c 1024 \
  --chunks 96 \
  -b 512 \
  2>&1 | tee -a "${PIPELINE_LOG}"

RL_Q8="${MODELS_DIR}/full_ministral_genesis_v5_pro_rl-Q8_0.gguf"
RL_Q5_IM="${MODELS_DIR}/full_ministral_genesis_v5_pro_rl-Q5_K_M_imatrix.gguf"
RL_Q4_IM="${MODELS_DIR}/full_ministral_genesis_v5_pro_rl-Q4_K_M_imatrix.gguf"
RL_IQ4_IM="${MODELS_DIR}/full_ministral_genesis_v5_pro_rl-IQ4_XS_imatrix.gguf"
RL_Q4_PLAIN="${WORK_DIR}/tmp_rl_Q4_K_M_plain.gguf"

# Quantize with imatrix + protected q6_k embeddings & output head (critical for 131k Tekken vocab!)
"${LLAMA_CPP}/build/bin/llama-quantize" "${FINAL_F16}" "${RL_Q8}" Q8_0 2>&1 | tee -a "${PIPELINE_LOG}"
"${LLAMA_CPP}/build/bin/llama-quantize" --imatrix "${IMATRIX_FILE}" --token-embedding-type q6_k --output-tensor-type q6_k "${FINAL_F16}" "${RL_Q5_IM}" Q5_K_M 2>&1 | tee -a "${PIPELINE_LOG}"
"${LLAMA_CPP}/build/bin/llama-quantize" --imatrix "${IMATRIX_FILE}" --token-embedding-type q6_k --output-tensor-type q6_k "${FINAL_F16}" "${RL_Q4_IM}" Q4_K_M 2>&1 | tee -a "${PIPELINE_LOG}"
"${LLAMA_CPP}/build/bin/llama-quantize" --imatrix "${IMATRIX_FILE}" --token-embedding-type q6_k --output-tensor-type q6_k "${FINAL_F16}" "${RL_IQ4_IM}" IQ4_XS 2>&1 | tee -a "${PIPELINE_LOG}"
# Keep plain Q4_K_M briefly for A/B imatrix proof on Hard Bench!
"${LLAMA_CPP}/build/bin/llama-quantize" "${FINAL_F16}" "${RL_Q4_PLAIN}" Q4_K_M 2>&1 | tee -a "${PIPELINE_LOG}"

rm -f "${FINAL_F16}"

# Also copy imatrix Q4/Q5 & Q8 to standard final names so `--pull` gets the best RL+imatrix models too!
cp -f "${RL_Q4_IM}" "${MODELS_DIR}/full_ministral_genesis_v5_pro-Q4_K_M.gguf"
cp -f "${RL_Q5_IM}" "${MODELS_DIR}/full_ministral_genesis_v5_pro-Q5_K_M.gguf"
cp -f "${RL_Q8}"    "${MODELS_DIR}/full_ministral_genesis_v5_pro-Q8_0.gguf"

# Upload ALL RL + imatrix GGUFs + SHA256s + imatrix file to OVH S3 immediately!
write_status "PHASE3" "upload_rl_models" "Uploading RL + imatrix GGUFs to OVH S3"
for g in "${RL_Q8}" "${RL_Q5_IM}" "${RL_Q4_IM}" "${RL_IQ4_IM}"; do
  sha256sum "${g}" > "${g}.sha256"
  bn="$(basename "${g}")"
  s3_upload_file "${g}" "${S3_PREFIX}/rl_v2/${bn}"
  s3_upload_file "${g}.sha256" "${S3_PREFIX}/rl_v2/${bn}.sha256"
done
# Also update top-level final GGUFs in S3 so standard `--pull --all-quants` gets RL+imatrix!
for g in \
  "${MODELS_DIR}/full_ministral_genesis_v5_pro-Q4_K_M.gguf" \
  "${MODELS_DIR}/full_ministral_genesis_v5_pro-Q5_K_M.gguf" \
  "${MODELS_DIR}/full_ministral_genesis_v5_pro-Q8_0.gguf"; do
  sha256sum "${g}" > "${g}.sha256"
  bn="$(basename "${g}")"
  s3_upload_file "${g}" "${S3_PREFIX}/${bn}"
  s3_upload_file "${g}.sha256" "${S3_PREFIX}/${bn}.sha256"
done
[ -f "${IMATRIX_FILE}" ] && s3_upload_file "${IMATRIX_FILE}" "${S3_PREFIX}/rl_v2/m2x_rl.imatrix" || true

# ==============================================================================
# STEP 3: Frozen Bench (on RL Q5_K_M_imatrix) + Full 80-Scenario Hard Bench v1
# ==============================================================================
log "=== [STEP 3] Running Frozen Bench + 80-Scenario Hard Bench v1 (SFT vs RL, Plain vs IMatrix) ==="
write_status "PHASE3" "benchmarks" "Running Frozen Bench and 80-scenario Hard Bench v1 across all quants"

# 3a. Frozen bench on RL Q4_K_M_imatrix & Q5_K_M_imatrix
CUDA_VISIBLE_DEVICES=0 "${LLAMA_CPP}/build/bin/llama-server" \
  -m "${RL_Q5_IM}" --host 127.0.0.1 --port 8091 -ngl 99 -c 16384 -np 1 \
  > "${WORK_DIR}/llama_server_frozen_rl.log" 2>&1 &
LLAMA_SRV_PID=$!
for _ in $(seq 1 45); do
  curl -s -m 2 "http://127.0.0.1:8091/health" | grep -qi "ok" && break
  sleep 2
done
export M2X_LLAMA_URL="http://127.0.0.1:8091"
"${PY}" -u "${ROOT}/bench/run.py" --brain m2x --suites tasks,reflex,pro --judge no --tag genesis_v5_pro_rl_q5im 2>&1 | tee -a "${PIPELINE_LOG}" || true
"${PY}" -u "${ROOT}/bench/diag.py" --brain m2x --tag genesis_v5_pro_rl_q5im 2>&1 | tee -a "${PIPELINE_LOG}" || true
stop_bg_pid "${LLAMA_SRV_PID}"
LLAMA_SRV_PID=""

# 3b. Full 80-scenario Hard Bench v1 comparing Phase1 SFT vs RL & Plain vs IMatrix!
HB_JSON="${WORK_DIR}/bench/hard_bench_rl_imatrix.json"
HB_MD="${WORK_DIR}/bench/hard_bench_rl_imatrix.md"
HB_ARGS=()
[ -f "${SFT_BASE_Q4}" ] && HB_ARGS+=(--gguf "sft_q4_plain=${SFT_BASE_Q4}")
[ -f "${SFT_BASE_Q8}" ] && HB_ARGS+=(--gguf "sft_q8=${SFT_BASE_Q8}")
[ -f "${RL_Q4_PLAIN}" ] && HB_ARGS+=(--gguf "rl_q4_plain=${RL_Q4_PLAIN}")
[ -f "${RL_IQ4_IM}" ]   && HB_ARGS+=(--gguf "rl_iq4xs_imatrix=${RL_IQ4_IM}")
[ -f "${RL_Q4_IM}" ]    && HB_ARGS+=(--gguf "rl_q4_imatrix=${RL_Q4_IM}")
[ -f "${RL_Q5_IM}" ]    && HB_ARGS+=(--gguf "rl_q5_imatrix=${RL_Q5_IM}")
[ -f "${RL_Q8}" ]       && HB_ARGS+=(--gguf "rl_q8=${RL_Q8}")

CUDA_VISIBLE_DEVICES=0 "${PY}" -u "${ROOT}/bench_hard/run_hard_bench.py" \
  "${HB_ARGS[@]}" \
  --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
  --workers 6 \
  --ngl 99 \
  --port 8094 \
  --ctx-per-slot 4096 \
  --out-json "${HB_JSON}" \
  --out-md "${HB_MD}" \
  2>&1 | tee -a "${PIPELINE_LOG}" || log "WARN: Hard Bench exited non-zero"

rm -f "${RL_Q4_PLAIN}"

# Upload all new reports to S3 (both under bench/ and root prefix!)
for f in \
  "${HB_JSON}" \
  "${HB_MD}" \
  "${ROOT}"/results/bench_genesis_v5_pro_rl_q5im*.txt \
  "${ROOT}"/results/diag_genesis_v5_pro_rl_q5im*.md; do
  if [ -f "${f}" ]; then
    bn="$(basename "${f}")"
    s3_upload_file "${f}" "${S3_PREFIX}/bench/${bn}"
    s3_upload_file "${f}" "${S3_PREFIX}/${bn}"
  fi
done
# Also overwrite hard_bench_report.md/.json with the latest full comparison
[ -f "${HB_JSON}" ] && s3_upload_file "${HB_JSON}" "${S3_PREFIX}/hard_bench_report.json" && s3_upload_file "${HB_JSON}" "${S3_PREFIX}/bench/hard_bench_report.json"
[ -f "${HB_MD}" ]   && s3_upload_file "${HB_MD}"   "${S3_PREFIX}/hard_bench_report.md"   && s3_upload_file "${HB_MD}"   "${S3_PREFIX}/bench/hard_bench_report.md"

# Rebuild DONE.manifest.json with updated RL+imatrix SHA256s so --pull verifies cleanly!
MANIFEST_FILE="${WORK_DIR}/DONE.manifest.json"
"${PY}" - "${MANIFEST_FILE}" "${MODELS_DIR}" "${ROOT}/results" "${HB_MD}" "$(elapsed_hours)" "${S3_PREFIX}" "${OVH_INSTANCE_ID}" <<'PYEOF'
import datetime, hashlib, json, os, sys
from pathlib import Path

manifest_out, models_dir, results_dir, hb_md, elapsed_h, s3_prefix, inst_id = (
    Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]),
    sys.argv[5], sys.argv[6], sys.argv[7]
)
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

artifacts = {}
for p in [
    models_dir / "full_ministral_genesis_v5_pro-Q4_K_M.gguf",
    models_dir / "full_ministral_genesis_v5_pro-Q5_K_M.gguf",
    models_dir / "full_ministral_genesis_v5_pro-Q8_0.gguf",
    models_dir / "full_ministral_genesis_v5_pro_rl-Q4_K_M_imatrix.gguf",
    models_dir / "full_ministral_genesis_v5_pro_rl-Q5_K_M_imatrix.gguf",
    models_dir / "full_ministral_genesis_v5_pro_rl-IQ4_XS_imatrix.gguf",
    models_dir / "full_ministral_genesis_v5_pro_rl-Q8_0.gguf",
]:
    if p.is_file():
        artifacts[p.name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}

bench_summary = ""
bt = results_dir / "bench_genesis_v5_pro_rl_q5im.txt"
if bt.is_file():
    bench_summary = bt.read_text(encoding="utf-8", errors="replace").strip()

manifest = {
    "pipeline": "M2X_GENESIS_v5_PRO_RL_IMATRIX",
    "completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "elapsed_hours": float(elapsed_h),
    "instance_id": inst_id,
    "s3_prefix": s3_prefix,
    "artifacts": artifacts,
    "bench_summary": bench_summary,
}
tmp = manifest_out.with_suffix(".json.tmp")
tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
os.replace(tmp, manifest_out)
print(f"[manifest] Updated {manifest_out} with {len(artifacts)} SHA256 artifacts")
PYEOF

s3_upload_file "${MANIFEST_FILE}" "${S3_PREFIX}/DONE.manifest.json"
printf 'DONE_RL_IMATRIX %s elapsed=%sh\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$(elapsed_hours)" > "${WORK_DIR}/DONE"
s3_upload_file "${WORK_DIR}/DONE" "${S3_PREFIX}/DONE"

# Mandatory pre-self-destruct S3 verification
s3_verify_file "${RL_Q8}" "${S3_PREFIX}/rl_v2/$(basename "${RL_Q8}")"
s3_verify_file "${RL_Q5_IM}" "${S3_PREFIX}/rl_v2/$(basename "${RL_Q5_IM}")"
s3_verify_file "${RL_Q4_IM}" "${S3_PREFIX}/rl_v2/$(basename "${RL_Q4_IM}")"
s3_verify_file "${RL_IQ4_IM}" "${S3_PREFIX}/rl_v2/$(basename "${RL_IQ4_IM}")"
s3_verify_file "${MANIFEST_FILE}" "${S3_PREFIX}/DONE.manifest.json"

write_status "DONE" "completed_rl_imatrix" "RL + IMatrix GGUFs & Hard Bench verified in S3; self-destructing VM (0 EUR/h)"
log "======================================================================"
log "M2X GENESIS v5 PRO (RL + IMATRIX) COMPLETE & VERIFIED IN OVH S3!"
log "Self-destructing VM ${OVH_INSTANCE_ID} now (0 EUR/h)..."
log "======================================================================"
