#!/usr/bin/env bash
# ==============================================================================
# M2X OMEGA v9 — 3-Round Iterative Multi-Turn Dr.GRPO + Delta-Space Merge Pipeline
# ==============================================================================
# Key v9 upgrades over v8.3:
#   1. Interleaved multi-turn RL artifacts (`turns: [{prompt, completion,
#      token_ids, sampler_logprobs, turn_reward, turn_res_lines}]`).
#   2. Strict anti-hack deterministic reward verifier (`rollout_dr_grpo.py`).
#   3. Auto-promoting curriculum (`--curriculum-state`): caps >90% EMA families
#      at 2% replay, upweights 15%-75% high-variance band.
#   4. Exact bf16 vLLM rollout engine (`--vllm-bf16`) for fast prefix-cached
#      generation & logprob parity, with automatic `llama-server` Q8_0 fallback.
#   5. 3 disjoint RL rounds (seeds 660000..660399, 680000..680399, 700000..700399).
#   6. Effective-weight delta-space LoRA merging (`omega_v7/v9_delta_merge.py`:
#      delta_linear, task_arith, ties, dare) — NEVER naive A/B averaging!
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
export CARGO_HOME="${WORKSPACE}/.cargo"
export RUSTUP_HOME="${WORKSPACE}/.rustup"
export PATH="${WORKSPACE}/venv/bin:${WORKSPACE}/.local/bin:${CARGO_HOME}/bin:/usr/local/cuda/bin:${PATH}"
export PYTHONIOENCODING="utf-8"
export PYTHONUNBUFFERED="1"
export TOKENIZERS_PARALLELISM="false"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

S3_PREFIX="${S3_PREFIX:-omega_v9_rl}"
LAUNCH_S3_PREFIX="${LAUNCH_S3_PREFIX:-omega_v9_launch}"
BASE_LORA_S3="${BASE_LORA_S3:-omega_v81/dpo_v81/latest}"

WORK_DIR="${WORKSPACE}/runs/omega_v9_rl"
MODELS_DIR="${WORKSPACE}/models/omega_v9_rl"
ROOT="${WORKSPACE}/m2x"
DATA_DIR="${ROOT}/data/omega_v7"
LLAMA_CPP="${WORKSPACE}/llama.cpp"
BASE_TEXT_MODEL="${WORKSPACE}/models/ministral_3b_text"
PIPELINE_LOG="${WORK_DIR}/pipeline_v9_rl.log"
OVH_S3_CREDS="${WORKSPACE}/.ovh_s3_creds.json"
MODEL_PREFIX="${MODEL_PREFIX:-m2x_omega_v9_rl}"
CURR_STATE="${WORK_DIR}/curriculum_state.json"

R1_PROMPTS="${R1_PROMPTS:-400}"
R2_PROMPTS="${R2_PROMPTS:-400}"
R3_PROMPTS="${R3_PROMPTS:-400}"
R1_SEED_BASE="${R1_SEED_BASE:-660000}"
R2_SEED_BASE="${R2_SEED_BASE:-680000}"
R3_SEED_BASE="${R3_SEED_BASE:-700000}"
RL_GROUP_SIZE="${RL_GROUP_SIZE:-8}"
RL_BATCH_SIZE="${RL_BATCH_SIZE:-8}"
VLLM_PORT="${VLLM_PORT:-8000}"
LLAMA_PORT="${LLAMA_PORT:-8093}"
LLAMA_SLOTS="${LLAMA_SLOTS:-12}"
USE_VLLM="${USE_VLLM:-1}"
V3_REPS="${V3_REPS:-3}"

mkdir -p "${WORK_DIR}" "${MODELS_DIR}" "${DATA_DIR}" "${WORK_DIR}/merged" "${WORK_DIR}/bench_v3"
cd "${WORKSPACE}"

log() {
  local ts msg
  ts="$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  msg="[${ts}] $*"
  printf '%s\n' "${msg}" | tee -a "${PIPELINE_LOG}"
}

log "=== M2X OMEGA v9 3-ROUND RL PIPELINE (s3=${S3_PREFIX}, base=${BASE_LORA_S3}, use_vllm=${USE_VLLM}) ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

if [ -n "${OVH_S3_CREDS_B64:-}" ]; then
  python3 -c 'import base64, os; p=os.path.join(os.environ["WORKSPACE"], ".ovh_s3_creds.json"); open(p,"wb").write(base64.b64decode(os.environ["OVH_S3_CREDS_B64"])); os.chmod(p, 0o600)'
  unset OVH_S3_CREDS_B64
fi

PY="${WORKSPACE}/venv/bin/python"
if [ ! -x "${PY}" ]; then
  python3 -m venv --system-site-packages "${WORKSPACE}/venv"
fi
export PYTHONPATH="${ROOT}:${ROOT}/sim:${ROOT}/dsl:${PYTHONPATH:-}"

# Download repo bundle + base adapter + optional calibration data from S3
python3 - <<'PYEOF'
import json, os, pathlib, tarfile, time, boto3
from botocore.config import Config

ws = pathlib.Path(os.environ["WORKSPACE"])
creds_p = ws / ".ovh_s3_creds.json"
if not creds_p.is_file():
    print("[s3-skip] no credentials file present (assuming pre-staged workspace)", flush=True)
    raise SystemExit(0)
creds = json.loads(creds_p.read_text(encoding="utf-8"))
cfg = Config(signature_version="s3v4", s3={"addressing_style": "path"}, retries={"max_attempts": 8, "mode": "standard"})
s3 = boto3.client("s3", endpoint_url=creds["endpoint_url"], region_name=creds["region"],
                  aws_access_key_id=creds["access_key"], aws_secret_access_key=creds["secret_key"], config=cfg)
b = creds["bucket"]
launch_pfx = os.environ.get("LAUNCH_S3_PREFIX", "omega_v9_launch")
m2x = ws / "m2x"
if not (m2x / "omega_v7" / "rollout_dr_grpo.py").is_file():
    arc = ws / "m2x_repo_v9.tar.gz"
    s3.download_file(b, f"{launch_pfx}/m2x_repo.tar.gz", str(arc))
    m2x.mkdir(parents=True, exist_ok=True)
    with tarfile.open(arc, "r:gz") as tf:
        tf.extractall(m2x)
    arc.unlink(missing_ok=True)

base_lora_dst = ws / "base_lora_v9"
if not (base_lora_dst / "adapter_config.json").is_file():
    base_lora_dst.mkdir(parents=True, exist_ok=True)
    pfx = os.environ.get("BASE_LORA_S3", "omega_v81/dpo_v81/latest").rstrip("/") + "/"
    for o in s3.list_objects_v2(Bucket=b, Prefix=pfx).get("Contents", []):
        fn = o["Key"].split("/")[-1]
        if fn:
            s3.download_file(b, o["Key"], str(base_lora_dst / fn))
    assert (base_lora_dst / "adapter_config.json").is_file(), f"missing adapter_config.json in {pfx}"
print(f"[s3-ok] staged {base_lora_dst}", flush=True)
PYEOF

cd "${ROOT}"
S3_SYNC="${ROOT}/colab/ovh_s3_sync.py"
TRAINER="${ROOT}/omega_v7/train_omega_v7.py"
DELTA_MERGER="${ROOT}/omega_v7/v9_delta_merge.py"
BASE_LORA="${WORKSPACE}/base_lora_v9"
ANCHOR_FILE="${WORK_DIR}/v9_anchor.jsonl"

upload_s3_dir() { [ -f "${OVH_S3_CREDS}" ] && "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload-dir "$1" "${S3_PREFIX}/$2" 2>&1 | tee -a "${PIPELINE_LOG}" || true; }
upload_s3_file() { [ -f "${OVH_S3_CREDS}" ] && "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "$1" "${S3_PREFIX}/$2" 2>&1 | tee -a "${PIPELINE_LOG}" || true; }
trap 'upload_s3_file "${PIPELINE_LOG}" "pipeline_v9_rl.log"' EXIT

# Anchor slice for KL / CE regularization
if [ -f "${DATA_DIR}/stage2_cf_pro_human_ttf.jsonl" ] && [ ! -s "${ANCHOR_FILE}" ]; then
  "${PY}" -u - "${DATA_DIR}/stage2_cf_pro_human_ttf.jsonl" "${ANCHOR_FILE}" <<'PYEOF'
import pathlib, random, sys
src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
lines = [l for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
rng = random.Random(2026090)
rng.shuffle(lines)
dst.write_text("\n".join(lines[:1500]) + "\n", encoding="utf-8")
print(f"[anchor] wrote {min(1500, len(lines))} lines", flush=True)
PYEOF
fi

merge_hf_and_q8() {
  local name="$1" lora_dir="$2"
  local m_hf="${WORK_DIR}/merged/${name}_hf"
  local f16="${WORK_DIR}/merged/${name}-F16.gguf"
  local q8="${WORK_DIR}/merged/${name}-Q8_0.gguf"
  log "[merge] ${name} -> HF (${m_hf}) & Q8_0 (${q8})"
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

hf_to_q8() {
  local name="$1" m_hf="$2"
  local f16="${WORK_DIR}/merged/${name}-F16.gguf"
  local q8="${WORK_DIR}/merged/${name}-Q8_0.gguf"
  "${PY}" -u "${LLAMA_CPP}/convert_hf_to_gguf.py" "${m_hf}" --outfile "${f16}" --outtype f16
  "${LLAMA_CPP}/build/bin/llama-quantize" "${f16}" "${q8}" Q8_0
  rm -f "${f16}"
}

run_v3() {
  local name="$1" q8="$2" cmp="${3:-}"
  local extra=()
  [ -n "${cmp}" ] && [ -f "${cmp}" ] && extra+=(--compare-json "${cmp}")
  log "[bench_v3] ${name}..."
  "${PY}" -u "${ROOT}/bench_omega_v3/run_omega_v3_sim.py" \
    --gguf "${name}=${q8}" --model-name "${name}" \
    --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
    --pilot omega --families all --workers 8 --reps "${V3_REPS}" --temp 0.0 --port "${LLAMA_PORT}" \
    "${extra[@]}" \
    --out-json "${WORK_DIR}/bench_v3/${name}_v3.json" \
    --out-md "${WORK_DIR}/bench_v3/${name}_v3.md" >"${WORK_DIR}/bench_v3/${name}.log" 2>&1 || log "[bench_v3-warn] ${name} failed"
  upload_s3_file "${WORK_DIR}/bench_v3/${name}_v3.json" "bench_v3/${name}_v3.json"
  upload_s3_file "${WORK_DIR}/bench_v3/${name}_v3.md" "bench_v3/${name}_v3.md"
}

run_rollouts_round() {
  local tag="$1" hf_dir="$2" q8_path="$3" prompts="$4" seed_base="$5"
  local ro="${WORK_DIR}/rollouts_${tag}"
  mkdir -p "${ro}"
  local used_vllm=0

  if [ "${USE_VLLM}" = "1" ] && "${PY}" -c "import vllm" >/dev/null 2>&1; then
    log "[rollouts:${tag}] Trying vLLM bf16 (${prompts}x${RL_GROUP_SIZE}, seed=${seed_base})..."
    (
      "${PY}" -m vllm.entrypoints.openai.api_server \
        --model "${hf_dir}" --served-model-name local \
        --dtype bfloat16 --enable-prefix-caching \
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
        "${PY}" -u "${ROOT}/omega_v7/rollout_dr_grpo.py" \
          --url "http://127.0.0.1:${VLLM_PORT}" --model local --vllm-bf16 \
          --curriculum-state "${CURR_STATE}" \
          --workers 16 --group-size "${RL_GROUP_SIZE}" --num-prompts "${prompts}" \
          --seed-base "${seed_base}" --temp 0.7 --max-turns 8 --timeout-s 50 \
          --out-dir "${ro}" >"${ro}/rollout_vllm.log" 2>&1
      else
        echo "[vllm-warn] server did not become healthy" >>"${ro}/rollout_vllm.log"
        exit 2
      fi
    ) && used_vllm=1 || log "[rollouts:${tag}] vLLM bf16 failed/unsupported -> falling back to llama-server Q8_0"
  fi

  if [ "${used_vllm}" -eq 0 ]; then
    log "[rollouts:${tag}] Running llama-server Q8_0 fallback (${prompts}x${RL_GROUP_SIZE}, seed=${seed_base})..."
    (
      "${LLAMA_CPP}/build/bin/llama-server" \
        -m "${q8_path}" --host 127.0.0.1 --port "${LLAMA_PORT}" -ngl 99 -fa on \
        -c "$((LLAMA_SLOTS * 4096))" --parallel "${LLAMA_SLOTS}" >"${ro}/llama.log" 2>&1 &
      spid=$!
      trap "kill ${spid} 2>/dev/null || true; wait ${spid} 2>/dev/null || true" EXIT
      for _ in $(seq 1 90); do
        python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${LLAMA_PORT}/health', timeout=2)" >/dev/null 2>&1 && break
        sleep 1
      done
      "${PY}" -u "${ROOT}/omega_v7/rollout_dr_grpo.py" \
        --url "http://127.0.0.1:${LLAMA_PORT}" \
        --curriculum-state "${CURR_STATE}" \
        --workers "${LLAMA_SLOTS}" --group-size "${RL_GROUP_SIZE}" --num-prompts "${prompts}" \
        --seed-base "${seed_base}" --temp 0.7 --max-turns 8 --timeout-s 50 \
        --out-dir "${ro}" >"${ro}/rollout_llama.log" 2>&1
    )
  fi

  upload_s3_file "${ro}/rollout_report.json" "rollouts_${tag}/rollout_report.json"
  upload_s3_file "${CURR_STATE}" "curriculum_state.json"
  log "[rollouts:${tag}] backend=$([ ${used_vllm} -eq 1 ] && echo vllm_bf16 || echo llama_q8) mixed_groups=$(wc -l < "${ro}/rl_groups.jsonl" 2>/dev/null || echo 0)"
}

# ==============================================================================
# [0/5] Witness & Unit Gate
# ==============================================================================
log "=== [0/5] Running v9 RL unit gate ==="
"${PY}" -u "${ROOT}/omega_v7/test_v9_rl.py" --suite all 2>&1 | tee -a "${PIPELINE_LOG}" || true

# Baseline merge & v3 eval
merge_hf_and_q8 "base_v9" "${BASE_LORA}"
run_v3 "base_v9" "${WORK_DIR}/merged/base_v9-Q8_0.gguf"

CUR_LORA="${BASE_LORA}"
CUR_TAG="base_v9"

# ==============================================================================
# [1/5..3/5] 3 Disjoint Iterative Online Dr.GRPO Rounds (660k, 680k, 700k)
# ==============================================================================
run_rl_round() {
  local rnum="$1" prompts="$2" seed_base="$3" lr="$4" beta_kl="$5"
  local tag="r${rnum}"
  log "=== [${rnum}/5] Round ${rnum} Online RL (${prompts}x${RL_GROUP_SIZE}, seeds=${seed_base}+, lr=${lr}, beta_kl=${beta_kl}) ==="
  run_rollouts_round "${tag}" "${WORK_DIR}/merged/${CUR_TAG}_hf" "${WORK_DIR}/merged/${CUR_TAG}-Q8_0.gguf" "${prompts}" "${seed_base}"
  local ro="${WORK_DIR}/rollouts_${tag}"
  if [ -s "${ro}/rl_groups.jsonl" ]; then
    "${PY}" -u "${TRAINER}" --phase rl \
      --backbone ministral-3-3b --model "${BASE_TEXT_MODEL}" \
      --work-dir "${WORK_DIR}/rl_v9_${tag}" \
      --init-lora "${CUR_LORA}" \
      --rl-groups "${ro}/rl_groups.jsonl" \
      --anchor-data "${ANCHOR_FILE}" \
      --rl-ref-mode init_lora --rl-lr "${lr}" --rl-beta-kl "${beta_kl}" --rl-batch-size "${RL_BATCH_SIZE}" \
      2>&1 | tee -a "${PIPELINE_LOG}"
    upload_s3_file "${WORK_DIR}/rl_v9_${tag}/rl/rl_report.json" "rl_v9_${tag}/rl_report.json"
    upload_s3_dir "${WORK_DIR}/rl_v9_${tag}/rl/latest" "rl_v9_${tag}/latest"
    merge_hf_and_q8 "rl_v9_${tag}" "${WORK_DIR}/rl_v9_${tag}/rl/latest"
    run_v3 "rl_v9_${tag}" "${WORK_DIR}/merged/rl_v9_${tag}-Q8_0.gguf" "${WORK_DIR}/bench_v3/base_v9_v3.json"
    CUR_LORA="${WORK_DIR}/rl_v9_${tag}/rl/latest"
    CUR_TAG="rl_v9_${tag}"
  else
    log "[${tag}-warn] empty rl_groups.jsonl, keeping ${CUR_TAG}"
  fi
}

run_rl_round 1 "${R1_PROMPTS}" "${R1_SEED_BASE}" "8e-7" "0.03"
run_rl_round 2 "${R2_PROMPTS}" "${R2_SEED_BASE}" "6e-7" "0.035"
run_rl_round 3 "${R3_PROMPTS}" "${R3_SEED_BASE}" "4e-7" "0.04"

# ==============================================================================
# [4/5] Effective-Weight Delta-Space Merge Sweep (delta_linear / ties / dare)
# ==============================================================================
log "=== [4/5] Effective-Weight Delta-Space Merge Sweep ==="
LORA_R1="${WORK_DIR}/rl_v9_r1/rl/latest"
LORA_R2="${WORK_DIR}/rl_v9_r2/rl/latest"
LORA_R3="${WORK_DIR}/rl_v9_r3/rl/latest"

if [ -f "${LORA_R1}/adapter_config.json" ] && [ -f "${LORA_R2}/adapter_config.json" ] && [ -f "${LORA_R3}/adapter_config.json" ]; then
  for spec in \
    "delta_lin_v9:delta_linear:1.0:1.0" \
    "ties_v9_s08:ties:0.8:0.5" \
    "ties_v9_s10:ties:1.0:0.5" \
    "dare_v9_s09:dare:0.9:0.5"
  do
    IFS=':' read -r mname mmeth mscale mdens <<< "${spec}"
    log "[delta-merge] ${mname} (${mmeth}, scale=${mscale}, density=${mdens})"
    "${PY}" -u "${DELTA_MERGER}" \
      --base-model "${BASE_TEXT_MODEL}" \
      --loras "${LORA_R1},${LORA_R2},${LORA_R3}" \
      --base-lora "${BASE_LORA}" \
      --weights "0.25,0.35,0.40" \
      --method "${mmeth}" --scale "${mscale}" --density "${mdens}" --seed 202609 \
      --out-dir "${WORK_DIR}/merged/${mname}_hf" 2>&1 | tee -a "${PIPELINE_LOG}"
    hf_to_q8 "${mname}" "${WORK_DIR}/merged/${mname}_hf"
    run_v3 "${mname}" "${WORK_DIR}/merged/${mname}-Q8_0.gguf" "${WORK_DIR}/bench_v3/base_v9_v3.json"
  done
fi

# ==============================================================================
# [5/5] Select Winner & Export Summary + SHA256
# ==============================================================================
WINNER="$(${PY} - "${WORK_DIR}/bench_v3" <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
cands = ("base_v9", "rl_v9_r1", "rl_v9_r2", "rl_v9_r3", "delta_lin_v9", "ties_v9_s08", "ties_v9_s10", "dare_v9_s09")
best_n, best_s, rows = "base_v9", -1.0, []
for n in cands:
    p = d / f"{n}_v3.json"
    if not p.is_file():
        continue
    j = json.loads(p.read_text(encoding="utf-8"))
    sc = float(j.get("S_sim_mean", 0.0))
    rows.append({"name": n, "S_sim_mean": sc, "CI95": j.get("CI95"), "state_groundedness": j.get("state_groundedness"), "F13_recovery_rate": j.get("F13_recovery_rate")})
    if sc > best_s:
        best_n, best_s = n, sc
(d / "v9_rl_ablation_summary.json").write_text(json.dumps({"winner": best_n, "best_S_sim_mean": best_s, "candidates": rows}, indent=2) + "\n", encoding="utf-8")
print(best_n)
PYEOF
)"
upload_s3_file "${WORK_DIR}/bench_v3/v9_rl_ablation_summary.json" "bench_v3/v9_rl_ablation_summary.json"
log "=== M2X OMEGA v9 3-ROUND RL COMPLETE! WINNER=${WINNER} ==="

WIN_Q8="${WORK_DIR}/merged/${WINNER}-Q8_0.gguf"
if [ -f "${WIN_Q8}" ]; then
  OUT_G="${MODELS_DIR}/${MODEL_PREFIX}-Q8_0.gguf"
  cp -f "${WIN_Q8}" "${OUT_G}"
  sha256sum "${OUT_G}" > "${OUT_G}.sha256"
  upload_s3_file "${OUT_G}" "models/$(basename "${OUT_G}")"
  upload_s3_file "${OUT_G}.sha256" "models/$(basename "${OUT_G}").sha256"
fi
printf 'DONE_OMEGA_V9_RL %s winner=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "${WINNER}" > "${WORK_DIR}/DONE"
upload_s3_file "${WORK_DIR}/DONE" "DONE"
