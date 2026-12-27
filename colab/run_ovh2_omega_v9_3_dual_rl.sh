#!/usr/bin/env bash
# ==============================================================================
# M2X OMEGA v9.3 — Dual-Track Dr.GRPO + Super-Soups + Dual v3/v5 Eval (L40S 46GB)
# ==============================================================================
# [1/5] Bench existing sft_v9_3, orpo_v9_3, soup_orpo_rl on bench_omega_v5 (96x1)
# [2/5] Track A: 3-round Dr.GRPO from orpo_v9_3 (F04=100%, DSL=100%)
# [3/5] Track B: 3-round Dr.GRPO from rl_w3_r1 (45.73% incumbent)
# [4/5] Track C: Super-soups (50/50, 35/65, 65/35 of BEST_A + BEST_B)
#                + within-best-track trajectory soup (start + r1 + r2 + r3)
# [5/5] Winner selection + imatrix 512 export (5 quants + SHA256)
#       + dual v3/v5 eval on WINNER_Q4KM_sens_Q6K + DONE sentinel
# ==============================================================================
set -euo pipefail

WORKSPACE="${WORKSPACE:-/workspace}"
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
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

S3_PREFIX="${S3_PREFIX:-omega_v9_3_l40s_rl}"
OLD_WORK="${WORKSPACE}/runs/omega_v9_3"
WORK_DIR="${WORKSPACE}/runs/omega_v9_3_rl"
MODELS_DIR="${WORKSPACE}/models/omega_v9_3_rl"
MODEL_PREFIX="m2x_omega_v9_3_rl"
BACKBONE="ministral-3-3b"
ROOT="${WORKSPACE}/m2x"
V93_DATA="${OLD_WORK}/v9_3_data"
RL_BASE_MODEL="${WORKSPACE}/models/rl_w3_r1_hf"
ORPO_BASE_HF="${OLD_WORK}/merged/orpo_v9_3_hf"
LLAMA_CPP="${WORKSPACE}/llama.cpp"
PIPELINE_LOG="${WORK_DIR}/pipeline_dual_rl.log"
OVH2_S3_CREDS="${WORKSPACE}/.ovh2_s3_creds.json"
BENCH_DIR="${WORK_DIR}/bench"
PY="${WORKSPACE}/venv/bin/python"
export PYTHONPATH="${ROOT}:${ROOT}/sim:${ROOT}/dsl:${PYTHONPATH:-}"

RL_BS="${RL_BS:-6}"
RL_SLOTS="${RL_SLOTS:-10}"
V3_REPS="${V3_REPS:-3}"
IMAT_CHUNKS="${IMAT_CHUNKS:-512}"

mkdir -p "${WORK_DIR}" "${MODELS_DIR}" "${BENCH_DIR}" "${WORK_DIR}/merged"

log() {
  local ts msg
  ts="$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  msg="[${ts}] $*"
  printf '%s\n' "${msg}" | tee -a "${PIPELINE_LOG}"
}

for req in \
  "${PY}" \
  "${LLAMA_CPP}/build/bin/llama-server" \
  "${OVH2_S3_CREDS}" \
  "${RL_BASE_MODEL}/config.json" \
  "${ORPO_BASE_HF}/config.json" \
  "${OLD_WORK}/merged/rl_w3_r1-Q8_0.gguf" \
  "${OLD_WORK}/merged/sft_v9_3-Q8_0.gguf" \
  "${OLD_WORK}/merged/orpo_v9_3-Q8_0.gguf" \
  "${OLD_WORK}/merged/soup_orpo_rl-Q8_0.gguf" \
  "${OLD_WORK}/bench/rl_w3_r1_v3.json" \
  "${OLD_WORK}/bench/rl_w3_r1_v5.json" \
  "${V93_DATA}/v9_3_rl_bank.jsonl" \
  "${V93_DATA}/v9_anchor.jsonl" \
  "${V93_DATA}/imatrix_calibration_v9_512.txt" \
  "${ROOT}/bench_omega_v5/run_omega_v5_sim.py"; do
  [ -e "${req}" ] || { echo "FATAL: Missing required artifact: ${req}" >&2; exit 1; }
done

cp -f "${OLD_WORK}/bench/rl_w3_r1_v3.json" "${BENCH_DIR}/rl_w3_r1_v3.json"
cp -f "${OLD_WORK}/bench/rl_w3_r1_v3.md" "${BENCH_DIR}/rl_w3_r1_v3.md" 2>/dev/null || true
cp -f "${OLD_WORK}/bench/rl_w3_r1_v5.json" "${BENCH_DIR}/rl_w3_r1_v5.json"
cp -f "${OLD_WORK}/bench/rl_w3_r1_v5.md" "${BENCH_DIR}/rl_w3_r1_v5.md" 2>/dev/null || true
cp -f "${OLD_WORK}/bench/orpo_v9_3_v3.json" "${BENCH_DIR}/orpo_v9_3_v3.json" 2>/dev/null || true
cp -f "${OLD_WORK}/bench/sft_v9_3_v3.json" "${BENCH_DIR}/sft_v9_3_v3.json" 2>/dev/null || true
cp -f "${OLD_WORK}/bench/soup_orpo_rl_v3.json" "${BENCH_DIR}/soup_orpo_rl_v3.json" 2>/dev/null || true

cd "${ROOT}"
S3_SYNC="${ROOT}/colab/ovh_s3_sync.py"
TRAINER="${ROOT}/omega_v7/train_omega_v7.py"
PRM_RFT="${ROOT}/omega_v7/v9_w2_prm_and_rft.py"
IMAT_TXT="${V93_DATA}/imatrix_calibration_v9_512.txt"

upload_s3_dir() { "${PY}" "${S3_SYNC}" --creds "${OVH2_S3_CREDS}" --upload-dir "$1" "${S3_PREFIX}/$2" 2>&1 | tee -a "${PIPELINE_LOG}" || true; }
upload_s3_file() { "${PY}" "${S3_SYNC}" --creds "${OVH2_S3_CREDS}" --upload "$1" "${S3_PREFIX}/$2" 2>&1 | tee -a "${PIPELINE_LOG}" || true; }
trap 'upload_s3_file "${PIPELINE_LOG}" "pipeline_dual_rl.log"' EXIT

log "=== M2X OMEGA v9.3 DUAL-TRACK DR.GRPO START (L40S 46GB, RL_BS=${RL_BS}, RL_SLOTS=${RL_SLOTS}, S3=${S3_PREFIX}) ==="
nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv || true

hf_to_q8() {
  local name="$1" src_dir="$2" base_dir="${3:-${RL_BASE_MODEL}}"
  local f16="${WORK_DIR}/merged/${name}-F16.gguf"
  local q8="${WORK_DIR}/merged/${name}-Q8_0.gguf"
  local m_hf="${WORK_DIR}/merged/${name}_hf"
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

run_eval_v5_only() {
  local name="$1" q8="$2"
  if [ -s "${BENCH_DIR}/${name}_v5.json" ]; then
    log "[eval:v5] ${name}: already done, skipping"
    return 0
  fi
  log "[eval:v5] ${name}..."
  "${PY}" -u "${ROOT}/bench_omega_v5/run_omega_v5_sim.py" \
    --gguf "${name}=${q8}" \
    --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
    --workers 10 --reps 1 --temp 0.0 \
    --compare-json "${BENCH_DIR}/rl_w3_r1_v5.json" \
    --out-json "${BENCH_DIR}/${name}_v5.json" --out-md "${BENCH_DIR}/${name}_v5.md" \
    >"${BENCH_DIR}/${name}_v5.log" 2>&1 || log "[v5-warn] ${name}"
  upload_s3_file "${BENCH_DIR}/${name}_v5.json" "bench/${name}_v5.json"
  upload_s3_file "${BENCH_DIR}/${name}_v5.md" "bench/${name}_v5.md"
}

run_eval_both() {
  local name="$1" q8="$2"
  log "[eval:v3] ${name}..."
  "${PY}" -u "${ROOT}/bench_omega_v3/run_omega_v3_sim.py" \
    --gguf "${name}=${q8}" --model-name "${name}" \
    --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
    --pilot omega --families all --workers 12 --reps "${V3_REPS}" --temp 0.0 --port 8093 \
    --compare-json "${BENCH_DIR}/rl_w3_r1_v3.json" \
    --out-json "${BENCH_DIR}/${name}_v3.json" --out-md "${BENCH_DIR}/${name}_v3.md" \
    >"${BENCH_DIR}/${name}_v3.log" 2>&1 || log "[v3-warn] ${name}"
  upload_s3_file "${BENCH_DIR}/${name}_v3.json" "bench/${name}_v3.json"
  upload_s3_file "${BENCH_DIR}/${name}_v3.md" "bench/${name}_v3.md"
  run_eval_v5_only "${name}" "${q8}"
}

merge_soup_both() {
  local name="$1" models_csv="$2" weights_csv="$3"
  local out_hf="${WORK_DIR}/merged/${name}_hf"
  if [ -s "${BENCH_DIR}/${name}_v3.json" ] && [ -s "${BENCH_DIR}/${name}_v5.json" ] && [ -f "${out_hf}/config.json" ]; then
    log "[soup] ${name}: already done, skipping"
    return 0
  fi
  log "[soup] ${name}: weights=${weights_csv}"
  rm -rf "${out_hf}"
  "${PY}" -u "${TRAINER}" --phase merge \
    --merge-models "${models_csv}" \
    --merge-weights "${weights_csv}" --out-merged "${out_hf}" 2>&1 | tee -a "${PIPELINE_LOG}"
  hf_to_q8 "${name}" "${out_hf}"
  run_eval_both "${name}" "${WORK_DIR}/merged/${name}-Q8_0.gguf"
}

run_rl_round() {
  local tag="$1" init_hf="$2" init_q8="$3" prompts="$4" seed_base="$5" lr="$6" beta_kl="$7" curr_state="$8"
  local ro="${WORK_DIR}/rollouts_${tag}"
  local rl_lat="${WORK_DIR}/${tag}/rl/latest"
  if [ -s "${BENCH_DIR}/${tag}_v3.json" ] && [ -s "${BENCH_DIR}/${tag}_v5.json" ] && [ -f "${WORK_DIR}/merged/${tag}_hf/config.json" ]; then
    log "[rl:${tag}] already complete, skipping"
    return 0
  fi
  mkdir -p "${ro}"
  log "[rl:${tag}] ${prompts}x8 interleaved rollouts via v9_3_rl_bank.jsonl (seed=${seed_base}, lr=${lr}, beta_kl=${beta_kl})..."

  if [ -s "${ro}/rl_groups.jsonl" ] && [ -s "${ro}/rollout_report.json" ]; then
    log "[rl:${tag}] reusing existing rollouts (${ro}/rl_groups.jsonl)"
  else
    "${LLAMA_CPP}/build/bin/llama-server" -m "${init_q8}" \
      --host 127.0.0.1 --port 8100 -ngl 99 -fa on \
      -c "$((RL_SLOTS * 4608))" --parallel "${RL_SLOTS}" >"${ro}/llama.log" 2>&1 &
    local spid=$!
    for _ in $(seq 1 90); do
      python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8100/health', timeout=2)" >/dev/null 2>&1 && break
      sleep 1
    done
    "${PY}" -u "${ROOT}/omega_v7/rollout_dr_grpo.py" \
      --url "http://127.0.0.1:8100" --curriculum-state "${curr_state}" \
      --workers "${RL_SLOTS}" --group-size 8 --num-prompts "${prompts}" \
      --seed-base "${seed_base}" --temp 0.7 --max-turns 8 --timeout-s 55 \
      --scenario-bank "${V93_DATA}/v9_3_rl_bank.jsonl" \
      --out-dir "${ro}" >"${ro}/rollout.log" 2>&1 || log "[rollout-warn] ${tag}"
    kill "${spid}" 2>/dev/null || true
    wait "${spid}" 2>/dev/null || true
    upload_s3_file "${ro}/rollout_report.json" "rollouts_${tag}/rollout_report.json" || true
  fi

  if [ -s "${ro}/rl_groups.jsonl" ]; then
    "${PY}" -u "${PRM_RFT}" --rl-groups "${ro}/rl_groups.jsonl" \
      --out-rft "${ro}/rft_bon8.jsonl" --out-report "${ro}/w2_prm_rft_report.json" 2>&1 | tee -a "${PIPELINE_LOG}" || true
    upload_s3_file "${ro}/w2_prm_rft_report.json" "rollouts_${tag}/w2_prm_rft_report.json" || true

    rm -rf "${WORK_DIR}/${tag}/rl"
    "${PY}" -u "${TRAINER}" --phase rl \
      --backbone "${BACKBONE}" --model "${init_hf}" \
      --work-dir "${WORK_DIR}/${tag}" \
      --rl-groups "${ro}/rl_groups.jsonl" --anchor-data "${V93_DATA}/v9_anchor.jsonl" \
      --rl-batch-size "${RL_BS}" --rl-snap-every 25 \
      --rl-ref-mode init_lora --rl-lr "${lr}" --rl-beta-kl "${beta_kl}" \
      --rl-kl-pid --rl-target-kl 0.025 --rl-turn-prm-weight 0.15 \
      2>&1 | tee -a "${PIPELINE_LOG}"
    upload_s3_file "${WORK_DIR}/${tag}/rl/rl_report.json" "${tag}/rl_report.json"
    if [ -f "${rl_lat}/config.json" ] || [ -f "${rl_lat}/adapter_config.json" ]; then
      upload_s3_dir "${rl_lat}" "${tag}/latest"
      hf_to_q8 "${tag}" "${rl_lat}" "${init_hf}"
      run_eval_both "${tag}" "${WORK_DIR}/merged/${tag}-Q8_0.gguf"
    else
      log "[rl-warn] ${tag}: neither config.json nor adapter_config.json found in ${rl_lat}"
    fi
  else
    log "[rl-warn] ${tag}: empty rl_groups.jsonl"
    tail -n 20 "${ro}/rollout.log" 2>/dev/null | tee -a "${PIPELINE_LOG}" || true
  fi
}

export_gguf_suite() {
  local hf_dir="$1" prefix="$2" out_s3_sub="$3"
  local f16="${MODELS_DIR}/${prefix}-F16.gguf"
  local imat="${MODELS_DIR}/${prefix}.imatrix.gguf"
  mkdir -p "${MODELS_DIR}"
  log "[export] ${prefix}: HF -> F16 -> imatrix ${IMAT_CHUNKS} -> Q8_0/Q6_K/Q5_K_M/Q4_K_M/Q4_K_M_sens_Q6K"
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
}

# ----------------------------- [1/5] v5 Eval of Existing Models ---------------
log "=== [1/5] bench_omega_v5 (96x1) of sft_v9_3, orpo_v9_3, soup_orpo_rl ==="
run_eval_v5_only "sft_v9_3" "${OLD_WORK}/merged/sft_v9_3-Q8_0.gguf"
run_eval_v5_only "orpo_v9_3" "${OLD_WORK}/merged/orpo_v9_3-Q8_0.gguf"
run_eval_v5_only "soup_orpo_rl" "${OLD_WORK}/merged/soup_orpo_rl-Q8_0.gguf"

# ----------------------------- [2/5] Track A: Dr.GRPO from orpo_v9_3 ----------
log "=== [2/5] Track A: 3-Round Dr.GRPO from orpo_v9_3 (F04=100%, DSL=100%) ==="
CURR_A="${WORK_DIR}/curriculum_A.json"
run_rl_round "rlA_r1" "${ORPO_BASE_HF}" "${OLD_WORK}/merged/orpo_v9_3-Q8_0.gguf" 128 740000 2e-6 0.03 "${CURR_A}"
RLA1_HF="${WORK_DIR}/merged/rlA_r1_hf"
if [ -f "${RLA1_HF}/config.json" ]; then
  run_rl_round "rlA_r2" "${RLA1_HF}" "${WORK_DIR}/merged/rlA_r1-Q8_0.gguf" 128 743000 1.5e-6 0.03 "${CURR_A}"
fi
RLA2_HF="${WORK_DIR}/merged/rlA_r2_hf"
if [ -f "${RLA2_HF}/config.json" ]; then
  run_rl_round "rlA_r3" "${RLA2_HF}" "${WORK_DIR}/merged/rlA_r2-Q8_0.gguf" 96 746000 1e-6 0.035 "${CURR_A}"
fi
RLA3_HF="${WORK_DIR}/merged/rlA_r3_hf"

# ----------------------------- [3/5] Track B: Dr.GRPO from rl_w3_r1 -----------
log "=== [3/5] Track B: 3-Round Dr.GRPO from rl_w3_r1 (45.73% incumbent) ==="
CURR_B="${WORK_DIR}/curriculum_B.json"
run_rl_round "rlB_r1" "${RL_BASE_MODEL}" "${OLD_WORK}/merged/rl_w3_r1-Q8_0.gguf" 128 741000 2e-6 0.03 "${CURR_B}"
RLB1_HF="${WORK_DIR}/merged/rlB_r1_hf"
if [ -f "${RLB1_HF}/config.json" ]; then
  run_rl_round "rlB_r2" "${RLB1_HF}" "${WORK_DIR}/merged/rlB_r1-Q8_0.gguf" 128 744000 1.5e-6 0.03 "${CURR_B}"
fi
RLB2_HF="${WORK_DIR}/merged/rlB_r2_hf"
if [ -f "${RLB2_HF}/config.json" ]; then
  run_rl_round "rlB_r3" "${RLB2_HF}" "${WORK_DIR}/merged/rlB_r2-Q8_0.gguf" 96 747000 1e-6 0.035 "${CURR_B}"
fi
RLB3_HF="${WORK_DIR}/merged/rlB_r3_hf"

# ----------------------------- [4/5] Track C: Super-Soups ---------------------
log "=== [4/5] Track C: Super-Soups (Best A + Best B) & Trajectory Soup ==="
read -r BEST_A BEST_B < <("${PY}" - "${BENCH_DIR}" <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
def score(name):
    p3, p5 = d / f"{name}_v3.json", d / f"{name}_v5.json"
    if not p3.is_file(): return (-1.0, -1.0)
    v3 = float(json.loads(p3.read_text(encoding="utf-8")).get("S_sim_mean", 0.0))
    v5 = 100.0 * float(json.loads(p5.read_text(encoding="utf-8")).get("strict_rate", 0.0)) if p5.is_file() else 0.0
    return (0.5 * v3 + 0.5 * v5, v3)
ba = max(("orpo_v9_3", "rlA_r1", "rlA_r2", "rlA_r3"), key=score)
bb = max(("rl_w3_r1", "rlB_r1", "rlB_r2", "rlB_r3"), key=score)
print(f"{ba} {bb}")
PYEOF
)
log "[soup-pick] BEST_A=${BEST_A} BEST_B=${BEST_B}"

resolve_hf() {
  case "$1" in
    rl_w3_r1)  echo "${RL_BASE_MODEL}" ;;
    orpo_v9_3) echo "${ORPO_BASE_HF}" ;;
    *)         echo "${WORK_DIR}/merged/$1_hf" ;;
  esac
}
HF_A="$(resolve_hf "${BEST_A}")"
HF_B="$(resolve_hf "${BEST_B}")"
if [ -f "${HF_A}/config.json" ] && [ -f "${HF_B}/config.json" ]; then
  merge_soup_both "supersoup_50_50" "${HF_A},${HF_B}" "0.50,0.50"
  merge_soup_both "supersoup_35_65" "${HF_A},${HF_B}" "0.35,0.65"
  merge_soup_both "supersoup_65_35" "${HF_A},${HF_B}" "0.65,0.35"
fi

# Trajectory soup within Track A and Track B if all 3 rounds finished
if [ -f "${ORPO_BASE_HF}/config.json" ] && [ -f "${RLA1_HF}/config.json" ] && [ -f "${RLA2_HF}/config.json" ] && [ -f "${RLA3_HF}/config.json" ]; then
  merge_soup_both "traj_soup_A" "${ORPO_BASE_HF},${RLA1_HF},${RLA2_HF},${RLA3_HF}" "0.20,0.25,0.25,0.30"
fi
if [ -f "${RL_BASE_MODEL}/config.json" ] && [ -f "${RLB1_HF}/config.json" ] && [ -f "${RLB2_HF}/config.json" ] && [ -f "${RLB3_HF}/config.json" ]; then
  merge_soup_both "traj_soup_B" "${RL_BASE_MODEL},${RLB1_HF},${RLB2_HF},${RLB3_HF}" "0.20,0.25,0.25,0.30"
fi

# ----------------------------- [5/5] Winner Selection + Export ----------------
WINNER="$("${PY}" - "${BENCH_DIR}" <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
cands = [
    "rl_w3_r1", "sft_v9_3", "orpo_v9_3", "soup_orpo_rl",
    "rlA_r1", "rlA_r2", "rlA_r3",
    "rlB_r1", "rlB_r2", "rlB_r3",
    "supersoup_50_50", "supersoup_35_65", "supersoup_65_35",
    "traj_soup_A", "traj_soup_B",
]
rows = []
for n in cands:
    p3, p5 = d / f"{n}_v3.json", d / f"{n}_v5.json"
    if not p3.is_file(): continue
    j3 = json.loads(p3.read_text(encoding="utf-8"))
    f_rates = {}
    for ep in (j3.get("episodes") or []):
        fk = str(ep.get("family") or "").split("_", 1)[0]
        if fk:
            t, o = f_rates.get(fk, (0, 0))
            f_rates[fk] = (t + 1, o + (1 if ep.get("strict_ok") else 0))
    f04 = round(100.0 * f_rates["F04"][1] / f_rates["F04"][0], 2) if "F04" in f_rates else None
    v3_s = float(j3.get("S_sim_mean", 0.0))
    v5_strict = v5_goal = v5_cf = v5_hal = None
    if p5.is_file():
        j5 = json.loads(p5.read_text(encoding="utf-8"))
        v5_strict = round(100.0 * float(j5.get("strict_rate", 0.0)), 2)
        v5_goal = round(100.0 * float(j5.get("goal_rate", 0.0)), 2)
        v5_cf = round(100.0 * float(j5.get("counterfactual_pair_acc", 0.0)), 2)
        v5_hal = round(100.0 * float(j5.get("hallucination_rate", 0.0)), 2)
    comp = round(v3_s + (v5_strict if v5_strict is not None else 0.0), 2)
    rows.append({
        "name": n,
        "v3_S_sim": round(v3_s, 2),
        "v3_F04": f04,
        "v3_F13": j3.get("F13_recovery_rate"),
        "v3_grd": j3.get("state_groundedness"),
        "v5_strict": v5_strict,
        "v5_goal": v5_goal,
        "v5_cf_pairs": v5_cf,
        "v5_halluc": v5_hal,
        "composite": comp,
    })

elig = [r for r in rows if r["v3_S_sim"] >= 45.0]
win_row = max(elig, key=lambda r: (r["composite"], r["v3_S_sim"])) if elig else max(rows, key=lambda r: r["v3_S_sim"])
rows.sort(key=lambda r: (r["composite"], r["v3_S_sim"]), reverse=True)
summary = {"winner": win_row["name"], "winner_metrics": win_row, "ranking": rows}
(d / "ablation_v9_3_dual_rl_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(win_row["name"])
PYEOF
)"
upload_s3_file "${BENCH_DIR}/ablation_v9_3_dual_rl_summary.json" "bench/ablation_v9_3_dual_rl_summary.json"
log "[ablation] WINNER=${WINNER}"

WIN_HF="$(resolve_hf "${WINNER}")"
export_gguf_suite "${WIN_HF}" "${MODEL_PREFIX}_${WINNER}" "models"

MIX_Q="${MODELS_DIR}/${MODEL_PREFIX}_${WINNER}-Q4_K_M_sens_Q6K.gguf"
if [ -s "${MIX_Q}" ]; then
  run_eval_both "${WINNER}_Q4KM_sens_Q6K" "${MIX_Q}"
fi

DONE_MSG="DONE_OMEGA_V9_3_DUAL_RL $(date -u '+%Y-%m-%dT%H:%M:%SZ') winner=${WINNER} best_A=${BEST_A} best_B=${BEST_B} imatrix_chunks=${IMAT_CHUNKS}"
printf '%s\n' "${DONE_MSG}" > "${WORK_DIR}/DONE"
upload_s3_file "${WORK_DIR}/DONE" "DONE"
log "=== M2X OMEGA v9.3 DUAL-TRACK DR.GRPO COMPLETE! ${DONE_MSG} ==="
