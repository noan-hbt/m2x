#!/usr/bin/env bash
# ==============================================================================
# M2X OMEGA v9.3 — Resume Pipeline on OVH2 L40S 46GB (from [2/6], zero wasted work)
# ==============================================================================
# Reuses completed [0/6] rl_w3_r1 baseline (45.73%) & [1/6] sft_v9_3 (F04=75.0%!)
# Fixes:
#   - ORPO OOM (350 MiB over 44.39 GiB at bp=4): --dpo-batch-pairs 2 --dpo-grad-accum 32
#     (keeps L40S VRAM in ~26-32 GiB sweet spot with full Tensor Core speed!)
#   - L40S (a100_40) RL saves adapter_config.json (LoRA r=64), NOT config.json!
#     Both adapter_config.json and config.json are handled cleanly across r1/r2/r3.
#   - Adds pre-ORPO (soup_sft_rl) & post-ORPO (soup_orpo_rl) 50/50 complementarity soups.
#   - Evaluates rl_w3_r1 & WINNER on BOTH bench_omega_v3 AND brand-new bench_omega_v5!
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

S3_PREFIX="${S3_PREFIX:-omega_v9_3_l40s}"
MODEL_PREFIX="${MODEL_PREFIX:-m2x_omega_v9_3}"
BACKBONE="${BACKBONE:-ministral-3-3b}"
RL_SLOTS="${RL_SLOTS:-10}"
RL_BS="${RL_BS:-16}"
V3_REPS="${V3_REPS:-3}"
IMAT_CHUNKS="${IMAT_CHUNKS:-512}"

WORK_DIR="${WORKSPACE}/runs/omega_v9_3"
MODELS_DIR="${WORKSPACE}/models/omega_v9_3"
ROOT="${WORKSPACE}/m2x"
V93_DATA="${WORK_DIR}/v9_3_data"
RL_BASE_MODEL="${WORKSPACE}/models/rl_w3_r1_hf"
LLAMA_CPP="${WORKSPACE}/llama.cpp"
PIPELINE_LOG="${WORK_DIR}/pipeline_v9_3.log"
OVH2_S3_CREDS="${WORKSPACE}/.ovh2_s3_creds.json"
BENCH_DIR="${WORK_DIR}/bench"
PY="${WORKSPACE}/venv/bin/python"
export PYTHONPATH="${ROOT}:${ROOT}/sim:${ROOT}/dsl:${PYTHONPATH:-}"

log() {
  local ts msg
  ts="$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  msg="[${ts}] $*"
  printf '%s\n' "${msg}" | tee -a "${PIPELINE_LOG}"
}

# Assert all required pre-existing artifacts are present before burning compute
for req in \
  "${PY}" \
  "${LLAMA_CPP}/build/bin/llama-server" \
  "${OVH2_S3_CREDS}" \
  "${RL_BASE_MODEL}/config.json" \
  "${WORK_DIR}/sft_v9_3/pre_rl_sft/adapter_config.json" \
  "${WORK_DIR}/merged/sft_v9_3_hf/config.json" \
  "${V93_DATA}/v9_3_dpo_balanced.jsonl" \
  "${V93_DATA}/v9_anchor.jsonl" \
  "${V93_DATA}/v9_3_rl_bank.jsonl" \
  "${V93_DATA}/imatrix_calibration_v9_512.txt"; do
  [ -e "${req}" ] || { echo "FATAL: Missing required resume artifact: ${req}" >&2; exit 1; }
done

cd "${ROOT}"
S3_SYNC="${ROOT}/colab/ovh_s3_sync.py"
TRAINER="${ROOT}/omega_v7/train_omega_v7.py"
PRM_RFT="${ROOT}/omega_v7/v9_w2_prm_and_rft.py"
IMAT_TXT="${V93_DATA}/imatrix_calibration_v9_512.txt"

upload_s3_dir() { "${PY}" "${S3_SYNC}" --creds "${OVH2_S3_CREDS}" --upload-dir "$1" "${S3_PREFIX}/$2" 2>&1 | tee -a "${PIPELINE_LOG}" || true; }
upload_s3_file() { "${PY}" "${S3_SYNC}" --creds "${OVH2_S3_CREDS}" --upload "$1" "${S3_PREFIX}/$2" 2>&1 | tee -a "${PIPELINE_LOG}" || true; }
trap 'upload_s3_file "${PIPELINE_LOG}" "pipeline_v9_3.log"' EXIT

log "=== M2X OMEGA v9.3 RESUME START (L40S 46GB, bp=2/ga=32, RL_BS=${RL_BS}, RL_SLOTS=${RL_SLOTS}) ==="
nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv || true
log "[assert] All resume artifacts OK | node=$(command -v node >/dev/null 2>&1 && node -v || echo MISSING)"

hf_to_q8() {
  local name="$1" src_dir="$2" base_dir="${3:-${RL_BASE_MODEL}}"
  local f16="${WORK_DIR}/merged/${name}-F16.gguf"
  local q8="${WORK_DIR}/merged/${name}-Q8_0.gguf"
  local m_hf="${WORK_DIR}/merged/${name}_hf"
  mkdir -p "${WORK_DIR}/merged"
  if [ -f "${src_dir}/adapter_config.json" ]; then
    "${PY}" -u - "${base_dir}" "${src_dir}" "${m_hf}" "${BACKBONE}" <<'PYEOF'
import os, pathlib, sys
sys.path.insert(0, os.path.join(os.environ["WORKSPACE"], "m2x"))
import omega_v7.train_omega_v7 as om
st = om.detect_gpu_strategy(override="auto", backbone=sys.argv[4])
om.merge_adapter_clean(sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), st)
PYEOF
    src_dir="${m_hf}"
  elif [ -f "${src_dir}/config.json" ] && [ "${src_dir}" != "${m_hf}" ] && [ "${src_dir}" != "${RL_BASE_MODEL}" ]; then
    rm -rf "${m_hf}"
    ln -s "${src_dir}" "${m_hf}"
  fi
  "${PY}" -u "${LLAMA_CPP}/convert_hf_to_gguf.py" "${src_dir}" --outfile "${f16}" --outtype f16
  "${LLAMA_CPP}/build/bin/llama-quantize" "${f16}" "${q8}" Q8_0
  rm -f "${f16}"
}

run_eval_v3() {
  local name="$1" q8="$2" cmp="${3:-}"
  local extra=()
  [ -n "${cmp}" ] && [ -f "${cmp}" ] && extra+=(--compare-json "${cmp}")
  log "[eval:v3] ${name}..."
  "${PY}" -u "${ROOT}/bench_omega_v3/run_omega_v3_sim.py" \
    --gguf "${name}=${q8}" --model-name "${name}" \
    --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
    --pilot omega --families all --workers 12 --reps "${V3_REPS}" --temp 0.0 --port 8093 \
    "${extra[@]}" \
    --out-json "${BENCH_DIR}/${name}_v3.json" --out-md "${BENCH_DIR}/${name}_v3.md" \
    >"${BENCH_DIR}/${name}_v3.log" 2>&1 || log "[v3-warn] ${name}"
  upload_s3_file "${BENCH_DIR}/${name}_v3.json" "bench/${name}_v3.json"
  upload_s3_file "${BENCH_DIR}/${name}_v3.md" "bench/${name}_v3.md"
}

merge_soup() {
  local name="$1" models_csv="$2" weights_csv="$3"
  local out_hf="${WORK_DIR}/merged/${name}_hf"
  log "[soup] ${name}: weights=${weights_csv}"
  rm -rf "${out_hf}"
  "${PY}" -u "${TRAINER}" --phase merge \
    --merge-models "${models_csv}" \
    --merge-weights "${weights_csv}" --out-merged "${out_hf}" 2>&1 | tee -a "${PIPELINE_LOG}"
  hf_to_q8 "${name}" "${out_hf}"
  run_eval_v3 "${name}" "${WORK_DIR}/merged/${name}-Q8_0.gguf" "${BENCH_DIR}/rl_w3_r1_v3.json"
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

# ----------------------------- [A] Backup sft_v9_3 LoRA to S3 -----------------
log "=== [A] Backing up sft_v9_3/pre_rl_sft (F04=75.0%!) to OVH2 S3 ==="
upload_s3_dir "${WORK_DIR}/sft_v9_3/pre_rl_sft" "sft_v9_3/pre_rl_sft"

# ----------------------------- [B] Pre-ORPO Complementarity Soup --------------
log "=== [B] Pre-ORPO Complementarity Soup (0.50 rl_w3_r1 + 0.50 sft_v9_3) ==="
if [ ! -f "${BENCH_DIR}/soup_sft_rl_v3.json" ]; then
  merge_soup "soup_sft_rl" "${RL_BASE_MODEL},${WORK_DIR}/merged/sft_v9_3_hf" "0.50,0.50"
fi

# ----------------------------- [C] Fast Ref-Free ORPO v9.3 (OOM-Fixed) --------
log "=== [C] Fast Ref-Free ORPO v9.3 (bp=2, ga=32, ref_bp=8, lambda=0.25, lr=5e-7) ==="
if [ ! -f "${BENCH_DIR}/orpo_v9_3_v3.json" ]; then
  rm -rf "${WORK_DIR}/orpo_v9_3"
  "${PY}" -u "${TRAINER}" --phase dpo \
    --backbone "${BACKBONE}" --model "${RL_BASE_MODEL}" \
    --work-dir "${WORK_DIR}/orpo_v9_3" \
    --init-lora "${WORK_DIR}/sft_v9_3/pre_rl_sft" \
    --dpo-data "${V93_DATA}/v9_3_dpo_balanced.jsonl" \
    --anchor-data "${V93_DATA}/v9_anchor.jsonl" \
    --dpo-loss orpo --dpo-adaptive-beta --dpo-beta 0.10 \
    --dpo-len-norm-alpha 1.0 --orpo-lambda 0.25 \
    --dpo-lr 5e-7 --dpo-epochs 1.0 --dpo-val-frac 0.10 --dpo-log-every 10 \
    --dpo-stop-acc 0.88 --dpo-stop-train-acc 0.90 --dpo-stop-kl 0.06 --dpo-max-steps 150 \
    --dpo-grad-accum 32 --dpo-batch-pairs 2 --dpo-ref-batch-pairs 8 \
    2>&1 | tee -a "${PIPELINE_LOG}"
  ORPO_BEST="${WORK_DIR}/orpo_v9_3/dpo/best"
  [ -d "${ORPO_BEST}" ] || ORPO_BEST="${WORK_DIR}/orpo_v9_3/dpo/latest"
  upload_s3_file "${WORK_DIR}/orpo_v9_3/dpo/dpo_report.json" "orpo_v9_3/dpo_report.json"
  upload_s3_dir "${ORPO_BEST}" "orpo_v9_3/best"
  hf_to_q8 "orpo_v9_3" "${ORPO_BEST}" "${RL_BASE_MODEL}"
  run_eval_v3 "orpo_v9_3" "${WORK_DIR}/merged/orpo_v9_3-Q8_0.gguf" "${BENCH_DIR}/rl_w3_r1_v3.json"
fi

# ----------------------------- [D] Post-ORPO Complementarity Soup -------------
log "=== [D] Post-ORPO Complementarity Soup (0.50 rl_w3_r1 + 0.50 orpo_v9_3) ==="
if [ -f "${WORK_DIR}/merged/orpo_v9_3_hf/config.json" ] && [ ! -f "${BENCH_DIR}/soup_orpo_rl_v3.json" ]; then
  merge_soup "soup_orpo_rl" "${RL_BASE_MODEL},${WORK_DIR}/merged/orpo_v9_3_hf" "0.50,0.50"
fi

# ----------------------------- [E] Auto-Select Best RL Starting Checkpoint ----
RL_START_NAME="$(${PY} - "${BENCH_DIR}" <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
best_n, best_s = "rl_w3_r1", -1.0
for n in ("rl_w3_r1", "sft_v9_3", "soup_sft_rl", "orpo_v9_3", "soup_orpo_rl"):
    p = d / f"{n}_v3.json"
    if p.is_file():
        sc = float(json.loads(p.read_text(encoding="utf-8")).get("S_sim_mean", 0.0))
        if sc > best_s:
            best_n, best_s = n, sc
print(best_n)
PYEOF
)"
if [ "${RL_START_NAME}" = "rl_w3_r1" ]; then
  RL_START_HF="${RL_BASE_MODEL}"
  RL_START_Q8="${WORK_DIR}/merged/rl_w3_r1-Q8_0.gguf"
else
  RL_START_HF="${WORK_DIR}/merged/${RL_START_NAME}_hf"
  RL_START_Q8="${WORK_DIR}/merged/${RL_START_NAME}-Q8_0.gguf"
fi
log "[rl-init] Starting 3 FAST Dr.GRPO rounds from ${RL_START_NAME} (${RL_START_HF})"

# ----------------------------- [F] 3 FAST Dr.GRPO Rounds (LoRA/Full safe!) ----
CURR_STATE="${WORK_DIR}/curriculum_state.json"
run_fast_rl() {
  local rnd="$1" init_hf="$2" init_q8="$3" prompts="$4" seed_base="$5" lr="$6" beta_kl="$7"
  local ro="${WORK_DIR}/rollouts_${rnd}"
  local rl_lat="${WORK_DIR}/rl_v9_3_${rnd}/rl/latest"
  mkdir -p "${ro}"
  log "[rl:${rnd}] ${prompts}x8 interleaved rollouts via v9_3_rl_bank.jsonl (seed=${seed_base})..."

  "${LLAMA_CPP}/build/bin/llama-server" -m "${init_q8}" \
    --host 127.0.0.1 --port 8100 -ngl 99 -fa on \
    -c "$((RL_SLOTS * 4096))" --parallel "${RL_SLOTS}" >"${ro}/llama.log" 2>&1 &
  local spid=$!
  for _ in $(seq 1 90); do
    python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8100/health', timeout=2)" >/dev/null 2>&1 && break
    sleep 1
  done
  "${PY}" -u "${ROOT}/omega_v7/rollout_dr_grpo.py" \
    --url "http://127.0.0.1:8100" --curriculum-state "${CURR_STATE}" \
    --workers "${RL_SLOTS}" --group-size 8 --num-prompts "${prompts}" \
    --seed-base "${seed_base}" --temp 0.7 --max-turns 8 --timeout-s 55 \
    --scenario-bank "${V93_DATA}/v9_3_rl_bank.jsonl" \
    --out-dir "${ro}" >"${ro}/rollout.log" 2>&1 || log "[rollout-warn] ${rnd}"
  kill "${spid}" 2>/dev/null || true
  wait "${spid}" 2>/dev/null || true
  upload_s3_file "${ro}/rollout_report.json" "rollouts_${rnd}/rollout_report.json" || true

  if [ -s "${ro}/rl_groups.jsonl" ]; then
    "${PY}" -u "${PRM_RFT}" --rl-groups "${ro}/rl_groups.jsonl" \
      --out-rft "${ro}/rft_bon8.jsonl" --out-report "${ro}/w2_prm_rft_report.json" 2>&1 | tee -a "${PIPELINE_LOG}" || true
    upload_s3_file "${ro}/w2_prm_rft_report.json" "rollouts_${rnd}/w2_prm_rft_report.json" || true

    "${PY}" -u "${TRAINER}" --phase rl \
      --backbone "${BACKBONE}" --model "${init_hf}" \
      --work-dir "${WORK_DIR}/rl_v9_3_${rnd}" \
      --rl-groups "${ro}/rl_groups.jsonl" --anchor-data "${V93_DATA}/v9_anchor.jsonl" \
      --no-gc --rl-batch-size "${RL_BS}" --rl-snap-every 25 \
      --rl-ref-mode init_lora --rl-lr "${lr}" --rl-beta-kl "${beta_kl}" \
      --rl-kl-pid --rl-target-kl 0.025 --rl-turn-prm-weight 0.15 \
      2>&1 | tee -a "${PIPELINE_LOG}"
    upload_s3_file "${WORK_DIR}/rl_v9_3_${rnd}/rl/rl_report.json" "rl_v9_3_${rnd}/rl_report.json"
    if [ -f "${rl_lat}/config.json" ] || [ -f "${rl_lat}/adapter_config.json" ]; then
      upload_s3_dir "${rl_lat}" "rl_v9_3_${rnd}/latest"
      hf_to_q8 "rl_v9_3_${rnd}" "${rl_lat}" "${init_hf}"
      run_eval_v3 "rl_v9_3_${rnd}" "${WORK_DIR}/merged/rl_v9_3_${rnd}-Q8_0.gguf" "${BENCH_DIR}/rl_w3_r1_v3.json"
    else
      log "[rl-warn] ${rnd}: neither config.json nor adapter_config.json found in ${rl_lat}"
    fi
  else
    log "[rl-warn] ${rnd}: empty rl_groups.jsonl"
  fi
}

log "=== [F] Three FAST Dr.GRPO Rounds (L40S LoRA r=64 safe: lr=2e-6 / 1.5e-6 / 1e-6) ==="
run_fast_rl "r1" "${RL_START_HF}" "${RL_START_Q8}" 128 740000 2e-6 0.03
R1_HF="${WORK_DIR}/merged/rl_v9_3_r1_hf"
if [ -f "${R1_HF}/config.json" ]; then
  run_fast_rl "r2" "${R1_HF}" "${WORK_DIR}/merged/rl_v9_3_r1-Q8_0.gguf" 128 743000 1.5e-6 0.03
fi
R2_HF="${WORK_DIR}/merged/rl_v9_3_r2_hf"
if [ -f "${R2_HF}/config.json" ]; then
  run_fast_rl "r3" "${R2_HF}" "${WORK_DIR}/merged/rl_v9_3_r2-Q8_0.gguf" 96 746000 1e-6 0.035
fi
R3_HF="${WORK_DIR}/merged/rl_v9_3_r3_hf"

# ----------------------------- [G] Final HF Linear Soup -----------------------
if [ -f "${RL_START_HF}/config.json" ] && [ -f "${R1_HF}/config.json" ] && [ -f "${R2_HF}/config.json" ] && [ -f "${R3_HF}/config.json" ]; then
  log "=== [G] Final 4-way HF Linear Soup (0.20,0.25,0.25,0.30) ==="
  merge_soup "soup_v9_3" "${RL_START_HF},${R1_HF},${R2_HF},${R3_HF}" "0.20,0.25,0.25,0.30"
elif [ -f "${RL_START_HF}/config.json" ] && [ -f "${R1_HF}/config.json" ] && [ -f "${R2_HF}/config.json" ]; then
  log "=== [G] Final 3-way HF Linear Soup (0.25,0.35,0.40) ==="
  merge_soup "soup_v9_3" "${RL_START_HF},${R1_HF},${R2_HF}" "0.25,0.35,0.40"
fi

# ----------------------------- [H] Overall Winner + v5 & v4 Evals -------------
WINNER="$(${PY} - "${BENCH_DIR}" <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
best_n, best_s, rows = "rl_w3_r1", -1.0, []
for n in ("rl_w3_r1", "sft_v9_3", "soup_sft_rl", "orpo_v9_3", "soup_orpo_rl", "rl_v9_3_r1", "rl_v9_3_r2", "rl_v9_3_r3", "soup_v9_3"):
    p = d / f"{n}_v3.json"
    if not p.is_file():
        continue
    j = json.loads(p.read_text(encoding="utf-8"))
    sc = float(j.get("S_sim_mean", 0.0))
    rows.append({
        "name": n,
        "v3_S_sim": sc,
        "grd": j.get("state_groundedness"),
        "F13": j.get("F13_recovery_rate"),
        "cmp": j.get("comparison"),
    })
    if sc > best_s:
        best_n, best_s = n, sc
(d / "ablation_v9_3_summary.json").write_text(
    json.dumps({"winner": best_n, "best_v3_S_sim": best_s, "candidates": rows}, indent=2) + "\n",
    encoding="utf-8",
)
print(best_n)
PYEOF
)"
upload_s3_file "${BENCH_DIR}/ablation_v9_3_summary.json" "bench/ablation_v9_3_summary.json"
log "[ablation] WINNER=${WINNER}"

if [ -f "${ROOT}/bench_omega_v5/run_omega_v5_sim.py" ]; then
  log "=== [H] bench_omega_v5 (96x1 anti-overfit holdout): rl_w3_r1 vs ${WINNER} ==="
  "${PY}" -u "${ROOT}/bench_omega_v5/run_omega_v5_sim.py" \
    --gguf "rl_w3_r1=${WORK_DIR}/merged/rl_w3_r1-Q8_0.gguf" \
    --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
    --workers 10 --reps 1 --temp 0.0 \
    --out-json "${BENCH_DIR}/rl_w3_r1_v5.json" --out-md "${BENCH_DIR}/rl_w3_r1_v5.md" \
    >"${BENCH_DIR}/rl_w3_r1_v5.log" 2>&1 || log "[v5-warn] rl_w3_r1"
  upload_s3_file "${BENCH_DIR}/rl_w3_r1_v5.json" "bench/rl_w3_r1_v5.json"
  upload_s3_file "${BENCH_DIR}/rl_w3_r1_v5.md" "bench/rl_w3_r1_v5.md"

  WIN_Q8="${WORK_DIR}/merged/${WINNER}-Q8_0.gguf"
  if [ -s "${WIN_Q8}" ] && [ "${WINNER}" != "rl_w3_r1" ]; then
    cmp_arg=()
    [ -f "${BENCH_DIR}/rl_w3_r1_v5.json" ] && cmp_arg+=(--compare-json "${BENCH_DIR}/rl_w3_r1_v5.json")
    "${PY}" -u "${ROOT}/bench_omega_v5/run_omega_v5_sim.py" \
      --gguf "${WINNER}=${WIN_Q8}" \
      --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
      --workers 10 --reps 1 --temp 0.0 \
      "${cmp_arg[@]}" \
      --out-json "${BENCH_DIR}/${WINNER}_v5.json" --out-md "${BENCH_DIR}/${WINNER}_v5.md" \
      >"${BENCH_DIR}/${WINNER}_v5.log" 2>&1 || log "[v5-warn] ${WINNER}"
    upload_s3_file "${BENCH_DIR}/${WINNER}_v5.json" "bench/${WINNER}_v5.json"
    upload_s3_file "${BENCH_DIR}/${WINNER}_v5.md" "bench/${WINNER}_v5.md"
  fi
fi

WIN_Q8="${WORK_DIR}/merged/${WINNER}-Q8_0.gguf"
if [ -s "${WIN_Q8}" ]; then
  log "[eval:v4] ${WINNER}..."
  "${PY}" -u "${ROOT}/bench_omega_v4/run_omega_v4_sim.py" \
    --gguf "${WINNER}=${WIN_Q8}" --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
    --out "${BENCH_DIR}/${WINNER}_v4.json" >"${BENCH_DIR}/${WINNER}_v4.log" 2>&1 || log "[v4-warn] ${WINNER}"
  upload_s3_file "${BENCH_DIR}/${WINNER}_v4.json" "bench/${WINNER}_v4.json" || true
fi

# ----------------------------- [I] Fast imatrix 512 Export ------------------
log "=== [I] Fast imatrix ${IMAT_CHUNKS} Export on ${WINNER} ==="
if [ "${WINNER}" = "rl_w3_r1" ]; then
  WIN_HF="${RL_BASE_MODEL}"
else
  WIN_HF="${WORK_DIR}/merged/${WINNER}_hf"
fi
export_gguf_suite "${WIN_HF}" "${MODEL_PREFIX}_${WINNER}" "models"

MIX_Q="${MODELS_DIR}/${MODEL_PREFIX}_${WINNER}-Q4_K_M_sens_Q6K.gguf"
if [ -s "${MIX_Q}" ]; then
  run_eval_v3 "${WINNER}_Q4KM_sens_Q6K" "${MIX_Q}" "${BENCH_DIR}/rl_w3_r1_v3.json"
fi

DONE_MSG="DONE_OMEGA_V9_3_RESUME $(date -u '+%Y-%m-%dT%H:%M:%SZ') winner=${WINNER} rl_start=${RL_START_NAME} imatrix_chunks=${IMAT_CHUNKS}"
printf '%s\n' "${DONE_MSG}" > "${WORK_DIR}/DONE"
upload_s3_file "${WORK_DIR}/DONE" "DONE"
log "=== M2X OMEGA v9.3 RESUME COMPLETE! ${DONE_MSG} ==="
