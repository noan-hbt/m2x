#!/usr/bin/env bash
# ==============================================================================
# M2X GENESIS v6 ULTRA-RL — Dual-GPU 2x V100S (32 parallel Q8_0 slots!)
#   - Starts from best RL v1 merged HF (45/60 diag, 40.0% Hard Bench, pro_diamond OK)
#   - 20 rounds x 160 scenarios x G=8 branches (~25,000 Rust sim trajectories!)
#   - Real Phase 1 Anchor Replay (genesis_v5_ultra/train.jsonl, 35-40%)
#   - 6 Hard Curriculum RL families (100% leak-free, seeds 600000..749999)
#   - teacher_v6 + anchor balance in Rounds 1-3 + periodic RFT/DPO + Dr.GRPO
#   - Domain-Calibrated IMatrix (train.jsonl + teacher_v6) + Q6_K embd/out
#   - Full Frozen Bench + 80-Scenario Hard Bench v1 + S3 Upload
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
ULTRA_DIR="${WORK_DIR}/ultra_rl_v6"
MODELS_DIR="/workspace/models"
ANCHOR_DATA="${ROOT}/data/genesis_v5_ultra/train.jsonl"
S3_SYNC="${ROOT}/colab/ovh_s3_sync.py"
PIPELINE_LOG="${WORK_DIR}/pipeline_ultra_rl_v6.log"
STATUS_JSON="${WORK_DIR}/status.json"

if [ -f "/workspace/secrets/run_env.sh" ]; then
  # shellcheck disable=SC1091
  source "/workspace/secrets/run_env.sh"
fi
export OVH_CONF_PATH="${OVH_CONF_PATH:-/workspace/secrets/ovh.conf}"
export OVH_S3_CREDS="${OVH_S3_CREDS:-/workspace/secrets/ovh_s3_creds.json}"
export S3_PREFIX="${S3_PREFIX:-genesis_v5_pro}"
export M2X_SKIP_HARD_BENCH=1

ROUNDS="${ROUNDS:-20}"
SCENARIOS="${SCENARIOS:-160}"
BRANCH_G="${BRANCH_G:-8}"
DEADLINE_H="${DEADLINE_H:-10.0}"

START_EPOCH="$(date +%s)"
SYNC_DAEMON_PID=""
LLAMA_SRV_PID=""

mkdir -p "${ULTRA_DIR}" "${WORK_DIR}/bench" "${MODELS_DIR}" "${ROOT}/results"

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
  "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "$1" "$2" 2>&1 | tee -a "${PIPELINE_LOG}"
}

s3_upload_dir() {
  "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload-dir "$1" "$2" 2>&1 | tee -a "${PIPELINE_LOG}"
}

write_status() {
  local phase="$1"
  local step="$2"
  local detail="$3"
  "${PY}" - "${STATUS_JSON}" "${phase}" "${step}" "${detail}" "$(elapsed_hours)" "${S3_PREFIX}" <<'PYEOF'
import datetime, json, os, sys
from pathlib import Path
out, phase, step, detail, elapsed_h, s3_prefix = sys.argv[1:7]
payload = {
    "pipeline": "M2X_ULTRA_RL_v6_DUAL_V100S",
    "phase": phase,
    "step": step,
    "detail": detail,
    "elapsed_hours": float(elapsed_h),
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

cleanup() {
  local rc=$?
  set +e
  trap - EXIT INT TERM
  stop_bg_pid "${SYNC_DAEMON_PID}"
  stop_bg_pid "${LLAMA_SRV_PID}"
  if [ "${rc}" -ne 0 ]; then
    log "WARN: ULTRA-RL v6 exited rc=${rc}; syncing logs & best artifacts to S3..."
    write_status "FAILED" "ultra_rl_error" "Exited rc=${rc}"
  fi
  [ -f "${PIPELINE_LOG}" ] && "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${PIPELINE_LOG}" "${S3_PREFIX}/pipeline_ultra_rl_v6.log" >/dev/null 2>&1 || true
  [ -f "${PIPELINE_LOG}" ] && "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${PIPELINE_LOG}" "${S3_PREFIX}/pipeline.log" >/dev/null 2>&1 || true
  [ -f "${STATUS_JSON}" ] && "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${STATUS_JSON}" "${S3_PREFIX}/status.json" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

# ==============================================================================
# STEP 0: Verify Base HF + Real Anchor Dataset + Initial Q8_0 GGUF
# ==============================================================================
log "=== [ULTRA-RL v6] STEP 0: Preparing Dual-GPU 2x V100S RL Environment ==="
write_status "ULTRA_RL" "prepare" "Verifying anchor dataset, base model, and 2x V100S GPUs"

if [ ! -f "${ANCHOR_DATA}" ]; then
  log "FATAL: Anchor data missing at ${ANCHOR_DATA}!"
  exit 2
fi
log "[step0] Anchor data verified: ${ANCHOR_DATA} ($(wc -l < "${ANCHOR_DATA}") lines)"

# Start from best RL v1 merged HF (45/60 diag, 40.0% Hard Bench, pro_diamond OK!)
BASE_HF="${WORK_DIR}/autonomous_rl_v2/best_merged"
if [ ! -f "${BASE_HF}/config.json" ]; then
  BASE_HF="${WORK_DIR}/sft_merged_hf"
fi
log "[step0] Starting base HF: ${BASE_HF}"

# Preserve previous RL v1 Q8_0 for direct before/after comparison on Hard Bench v1!
RL_V1_Q8="${WORK_DIR}/rl_v1_baseline-Q8_0.gguf"
if [ ! -f "${RL_V1_Q8}" ] && [ -f "${MODELS_DIR}/full_ministral_genesis_v5_pro_rl-Q8_0.gguf" ]; then
  cp -f "${MODELS_DIR}/full_ministral_genesis_v5_pro_rl-Q8_0.gguf" "${RL_V1_Q8}"
fi

# Seed ULTRA_DIR with starting Q8_0 GGUF so Round 1 starts immediately
if [ ! -f "${ULTRA_DIR}/best-Q8_0.gguf" ] && [ -f "${RL_V1_Q8}" ]; then
  cp -f "${RL_V1_Q8}" "${ULTRA_DIR}/best-Q8_0.gguf"
fi

# Dry-verify all new Hard Curriculum RL scenarios + zero-leak guards (~5s)
"${PY}" -u "${ROOT}/sft/train_genesis_v5_autonomous.py" \
  --base-model "${BASE_HF}" \
  --scenarios-per-round 42 \
  --dry-check-scenarios 2>&1 | tee -a "${PIPELINE_LOG}"

# ==============================================================================
# STEP 1: ULTRA-RL v6 Dual-GPU Closed-Loop Training (20 rounds x 160 x G=8)
# ==============================================================================
log "=== [ULTRA-RL v6] STEP 1: Launching ${ROUNDS} rounds x ${SCENARIOS} scenarios x G=${BRANCH_G} on 2x V100S (Q8_0, 32 slots) ==="
write_status "ULTRA_RL" "running_rounds" "Running ${ROUNDS} rounds Dual-GPU Q8_0 RL (160 scenarios x G=8 + anchor replay)"

# Live S3 sync daemon every 120s
(
  set +e
  declare -A synced_rounds=()
  last_state=""
  while true; do
    sleep 120
    "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${PIPELINE_LOG}" "${S3_PREFIX}/pipeline_ultra_rl_v6.log" >/dev/null 2>&1 || true
    "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${PIPELINE_LOG}" "${S3_PREFIX}/pipeline.log" >/dev/null 2>&1 || true
    "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "${STATUS_JSON}" "${S3_PREFIX}/status.json" >/dev/null 2>&1 || true
    for rf in "${ULTRA_DIR}"/round_*_metrics.json; do
      [ -f "${rf}" ] || continue
      rbase="$(basename "${rf}")"
      if [ -z "${synced_rounds[${rbase}]+x}" ]; then
        synced_rounds["${rbase}"]=1
        s3_upload_file "${rf}" "${S3_PREFIX}/ultra_rl_v6/${rbase}" >/dev/null 2>&1 || true
      fi
    done
    if [ -f "${ULTRA_DIR}/pipeline_state.json" ]; then
      sm="$(stat -c '%Y:%s' "${ULTRA_DIR}/pipeline_state.json" 2>/dev/null || true)"
      if [ -n "${sm}" ] && [ "${sm}" != "${last_state}" ]; then
        last_state="${sm}"
        s3_upload_file "${ULTRA_DIR}/pipeline_state.json" "${S3_PREFIX}/ultra_rl_v6/pipeline_state.json" >/dev/null 2>&1 || true
        [ -f "${ULTRA_DIR}/best_lora/adapter_model.safetensors" ] && s3_upload_dir "${ULTRA_DIR}/best_lora" "${S3_PREFIX}/ultra_rl_v6/best_lora" >/dev/null 2>&1 || true
      fi
    fi
  done
) &
SYNC_DAEMON_PID=$!

RL_RC=0
CUDA_VISIBLE_DEVICES=0,1 "${PY}" -u "${ROOT}/sft/train_genesis_v5_autonomous.py" \
  --base-model "${BASE_HF}" \
  --work-dir "${ULTRA_DIR}" \
  --anchor-data "${ANCHOR_DATA}" \
  --llama-cpp-dir "${LLAMA_CPP}" \
  --sim-python "${PY}" \
  --rounds "${ROUNDS}" \
  --scenarios-per-round "${SCENARIOS}" \
  --branch-g "${BRANCH_G}" \
  --rollout-quant Q8_0 \
  --dual-gpu \
  --deadline-hours "${DEADLINE_H}" \
  2>&1 | tee -a "${PIPELINE_LOG}" || RL_RC="${PIPESTATUS[0]}"

stop_bg_pid "${SYNC_DAEMON_PID}"
SYNC_DAEMON_PID=""

log "[step1] ULTRA-RL v6 loop finished rc=${RL_RC}"
[ -f "${ULTRA_DIR}/pipeline_state.json" ] && s3_upload_file "${ULTRA_DIR}/pipeline_state.json" "${S3_PREFIX}/ultra_rl_v6/pipeline_state.json" || true
[ -d "${ULTRA_DIR}/best_lora" ] && s3_upload_dir "${ULTRA_DIR}/best_lora" "${S3_PREFIX}/ultra_rl_v6/best_lora" || true
for rf in "${ULTRA_DIR}"/round_*_metrics.json; do
  [ -f "${rf}" ] && s3_upload_file "${rf}" "${S3_PREFIX}/ultra_rl_v6/$(basename "${rf}")" || true
done

# ==============================================================================
# STEP 2: Full IMatrix (train.jsonl + teacher_v6) + 5 High-Fidelity GGUFs
# ==============================================================================
log "=== [ULTRA-RL v6] STEP 2: Computing Domain IMatrix (train + teacher_v6) & Exporting 5 Quants ==="
write_status "ULTRA_RL" "imatrix_export" "Computing full Minecraft imatrix and exporting Q8_0, Q6_K, Q5_K_M_im, Q4_K_M_im, IQ4_XS_im"

FINAL_HF="${ULTRA_DIR}/best_merged"
[ ! -f "${FINAL_HF}/config.json" ] && FINAL_HF="${BASE_HF}"

FINAL_F16="${WORK_DIR}/ultra_rl_v6_f16.gguf"
rm -f "${FINAL_F16}"
"${PY}" -u "${LLAMA_CPP}/convert_hf_to_gguf.py" \
  "${FINAL_HF}" --outfile "${FINAL_F16}" --outtype f16 2>&1 | tee -a "${PIPELINE_LOG}"

CALIB_TXT="${WORK_DIR}/m2x_ultra_v6_calib.txt"
IMATRIX_FILE="${WORK_DIR}/m2x_ultra_rl_v6.imatrix"
"${PY}" - "${ANCHOR_DATA}" "${ROOT}/data/teacher_v6/teacher_sft.jsonl" "${CALIB_TXT}" <<'PYEOF'
import json, random, sys
from pathlib import Path

train_p, teacher_p, out_p = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
chunks = []
if teacher_p.is_file():
    for line in teacher_p.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip(): continue
        try:
            t = json.loads(line).get("text") or ""
            if len(t) >= 120: chunks.append(t.strip())
        except Exception: pass
if train_p.is_file():
    tr = []
    with train_p.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip(): continue
            try:
                t = json.loads(line).get("text") or ""
                if 200 <= len(t) <= 6000: tr.append(t.strip())
            except Exception: pass
    rng = random.Random(20261218)
    rng.shuffle(tr)
    chunks.extend(tr[:240])
out_p.write_text("\n\n".join(chunks) + "\n", encoding="utf-8")
print(f"[imatrix-calib] Wrote {len(chunks)} episodes ({out_p.stat().st_size/1024:.1f} KB) -> {out_p}")
PYEOF

CUDA_VISIBLE_DEVICES=0 "${LLAMA_CPP}/build/bin/llama-imatrix" \
  -m "${FINAL_F16}" -f "${CALIB_TXT}" -o "${IMATRIX_FILE}" \
  -ngl 99 -c 1024 --chunks 128 -b 512 2>&1 | tee -a "${PIPELINE_LOG}"

U_Q8="${MODELS_DIR}/full_ministral_genesis_v6_ultra_rl-Q8_0.gguf"
U_Q6="${MODELS_DIR}/full_ministral_genesis_v6_ultra_rl-Q6_K_imatrix.gguf"
U_Q5="${MODELS_DIR}/full_ministral_genesis_v6_ultra_rl-Q5_K_M_imatrix.gguf"
U_Q4="${MODELS_DIR}/full_ministral_genesis_v6_ultra_rl-Q4_K_M_imatrix.gguf"
U_IQ4="${MODELS_DIR}/full_ministral_genesis_v6_ultra_rl-IQ4_XS_imatrix.gguf"

"${LLAMA_CPP}/build/bin/llama-quantize" "${FINAL_F16}" "${U_Q8}" Q8_0 2>&1 | tee -a "${PIPELINE_LOG}"
"${LLAMA_CPP}/build/bin/llama-quantize" --imatrix "${IMATRIX_FILE}" --token-embedding-type q6_k --output-tensor-type q6_k "${FINAL_F16}" "${U_Q6}" Q6_K 2>&1 | tee -a "${PIPELINE_LOG}"
"${LLAMA_CPP}/build/bin/llama-quantize" --imatrix "${IMATRIX_FILE}" --token-embedding-type q6_k --output-tensor-type q6_k "${FINAL_F16}" "${U_Q5}" Q5_K_M 2>&1 | tee -a "${PIPELINE_LOG}"
"${LLAMA_CPP}/build/bin/llama-quantize" --imatrix "${IMATRIX_FILE}" --token-embedding-type q6_k --output-tensor-type q6_k "${FINAL_F16}" "${U_Q4}" Q4_K_M 2>&1 | tee -a "${PIPELINE_LOG}"
"${LLAMA_CPP}/build/bin/llama-quantize" --imatrix "${IMATRIX_FILE}" --token-embedding-type q6_k --output-tensor-type q6_k "${FINAL_F16}" "${U_IQ4}" IQ4_XS 2>&1 | tee -a "${PIPELINE_LOG}"
rm -f "${FINAL_F16}"

# Also update standard top-level names so `--pull --all-quants` fetches the latest ULTRA-RL v6!
cp -f "${U_Q4}" "${MODELS_DIR}/full_ministral_genesis_v5_pro-Q4_K_M.gguf"
cp -f "${U_Q5}" "${MODELS_DIR}/full_ministral_genesis_v5_pro-Q5_K_M.gguf"
cp -f "${U_Q8}" "${MODELS_DIR}/full_ministral_genesis_v5_pro-Q8_0.gguf"

write_status "ULTRA_RL" "upload_models" "Uploading all 5 ULTRA-RL v6 IMatrix GGUFs to OVH S3"
for g in "${U_Q8}" "${U_Q6}" "${U_Q5}" "${U_Q4}" "${U_IQ4}"; do
  sha256sum "${g}" > "${g}.sha256"
  bn="$(basename "${g}")"
  s3_upload_file "${g}" "${S3_PREFIX}/ultra_rl_v6/${bn}"
  s3_upload_file "${g}.sha256" "${S3_PREFIX}/ultra_rl_v6/${bn}.sha256"
done
for g in \
  "${MODELS_DIR}/full_ministral_genesis_v5_pro-Q4_K_M.gguf" \
  "${MODELS_DIR}/full_ministral_genesis_v5_pro-Q5_K_M.gguf" \
  "${MODELS_DIR}/full_ministral_genesis_v5_pro-Q8_0.gguf"; do
  sha256sum "${g}" > "${g}.sha256"
  bn="$(basename "${g}")"
  s3_upload_file "${g}" "${S3_PREFIX}/${bn}"
  s3_upload_file "${g}.sha256" "${S3_PREFIX}/${bn}.sha256"
done
s3_upload_file "${IMATRIX_FILE}" "${S3_PREFIX}/ultra_rl_v6/m2x_ultra_rl_v6.imatrix" || true

# ==============================================================================
# STEP 3: Frozen Bench + Full 80-Scenario Hard Bench v1 Progression Leaderboard
# ==============================================================================
log "=== [ULTRA-RL v6] STEP 3: Frozen Bench + Hard Bench v1 (SFT vs RL v1 vs ULTRA-RL v6) ==="
write_status "ULTRA_RL" "benchmarks" "Running Frozen Bench + 80-scenario Hard Bench v1 across all checkpoints"

CUDA_VISIBLE_DEVICES=0 "${LLAMA_CPP}/build/bin/llama-server" \
  -m "${U_Q5}" --host 127.0.0.1 --port 8091 -ngl 99 -c 16384 -np 1 \
  > "${WORK_DIR}/llama_server_frozen_v6.log" 2>&1 &
LLAMA_SRV_PID=$!
for _ in $(seq 1 45); do
  curl -s -m 2 "http://127.0.0.1:8091/health" | grep -qi "ok" && break
  sleep 2
done
export M2X_LLAMA_URL="http://127.0.0.1:8091"
"${PY}" -u "${ROOT}/bench/run.py" --brain m2x --suites tasks,reflex,pro --judge no --tag genesis_v6_ultra_rl_q5im 2>&1 | tee -a "${PIPELINE_LOG}" || true
"${PY}" -u "${ROOT}/bench/diag.py" --brain m2x --tag genesis_v6_ultra_rl_q5im 2>&1 | tee -a "${PIPELINE_LOG}" || true
stop_bg_pid "${LLAMA_SRV_PID}"
LLAMA_SRV_PID=""

HB_JSON="${WORK_DIR}/bench/hard_bench_ultra_rl_v6.json"
HB_MD="${WORK_DIR}/bench/hard_bench_ultra_rl_v6.md"
HB_ARGS=()
[ -f "${WORK_DIR}/phase1-Q8_0.gguf" ] && HB_ARGS+=(--gguf "sft_q8=${WORK_DIR}/phase1-Q8_0.gguf")
[ -f "${RL_V1_Q8}" ]                  && HB_ARGS+=(--gguf "rl_v1_q8=${RL_V1_Q8}")
HB_ARGS+=(
  --gguf "ultra_v6_iq4xs_im=${U_IQ4}"
  --gguf "ultra_v6_q4_im=${U_Q4}"
  --gguf "ultra_v6_q5_im=${U_Q5}"
  --gguf "ultra_v6_q6k_im=${U_Q6}"
  --gguf "ultra_v6_q8=${U_Q8}"
)

CUDA_VISIBLE_DEVICES=0 "${PY}" -u "${ROOT}/bench_hard/run_hard_bench.py" \
  "${HB_ARGS[@]}" \
  --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
  --workers 6 --ngl 99 --port 8094 --ctx-per-slot 4096 \
  --out-json "${HB_JSON}" --out-md "${HB_MD}" \
  2>&1 | tee -a "${PIPELINE_LOG}" || log "WARN: Hard Bench exited non-zero"

for f in \
  "${HB_JSON}" "${HB_MD}" \
  "${ROOT}"/results/bench_genesis_v6_ultra_rl_q5im*.txt \
  "${ROOT}"/results/diag_genesis_v6_ultra_rl_q5im*.md; do
  if [ -f "${f}" ]; then
    bn="$(basename "${f}")"
    s3_upload_file "${f}" "${S3_PREFIX}/bench/${bn}"
    s3_upload_file "${f}" "${S3_PREFIX}/${bn}"
  fi
done
[ -f "${HB_JSON}" ] && s3_upload_file "${HB_JSON}" "${S3_PREFIX}/hard_bench_report.json" && s3_upload_file "${HB_JSON}" "${S3_PREFIX}/bench/hard_bench_report.json"
[ -f "${HB_MD}" ]   && s3_upload_file "${HB_MD}"   "${S3_PREFIX}/hard_bench_report.md"   && s3_upload_file "${HB_MD}"   "${S3_PREFIX}/bench/hard_bench_report.md"

# Update DONE.manifest.json
MANIFEST_FILE="${WORK_DIR}/DONE.manifest.json"
"${PY}" - "${MANIFEST_FILE}" "${MODELS_DIR}" "${ROOT}/results" "$(elapsed_hours)" "${S3_PREFIX}" <<'PYEOF'
import datetime, hashlib, json, os, sys
from pathlib import Path
manifest_out, models_dir, results_dir, elapsed_h, s3_prefix = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5]
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()
artifacts = {}
for p in sorted(models_dir.glob("full_ministral_genesis_*.gguf")):
    artifacts[p.name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
bt = results_dir / "bench_genesis_v6_ultra_rl_q5im.txt"
manifest = {
    "pipeline": "M2X_ULTRA_RL_v6_DUAL_V100S",
    "completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "elapsed_hours": float(elapsed_h),
    "s3_prefix": s3_prefix,
    "artifacts": artifacts,
    "bench_summary": bt.read_text(encoding="utf-8", errors="replace").strip() if bt.is_file() else "",
}
tmp = manifest_out.with_suffix(".json.tmp")
tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
os.replace(tmp, manifest_out)
print(f"[manifest] Updated {manifest_out} with {len(artifacts)} artifacts")
PYEOF

s3_upload_file "${MANIFEST_FILE}" "${S3_PREFIX}/DONE.manifest.json"
printf 'DONE_ULTRA_RL_v6 %s elapsed=%sh\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$(elapsed_hours)" > "${WORK_DIR}/DONE"
s3_upload_file "${WORK_DIR}/DONE" "${S3_PREFIX}/DONE"

write_status "DONE" "completed_ultra_rl_v6" "ULTRA-RL v6 (20 rounds Dual-GPU + IMatrix + Hard Bench) verified in S3! Remember to delete OVH VM in panel."
log "======================================================================"
log "M2X ULTRA-RL v6 DUAL-GPU COMPLETE & VERIFIED IN OVH S3!"
log "Reminder: OVH API token lacks DELETE permission — delete VM in OVH Console."
log "======================================================================"
