#!/usr/bin/env bash
# M2X-LUMEN R3 Precondition / 3D-Build / Anti-Loop Shootout (after R2-v2 finishes).
# Runs:
#   1. R3_PRECOND (Retro-Looped 4x, --gate-lr-mult 10.0, RL + r3_precond_960.jsonl) -> DiamondBench 120
#   2. Adapter Soup (R1_v2 + R2_v2 + R3_PRECOND in FP32) -> DiamondBench 120
#   3. Sparse MoE 4e Top-2 test + Pack GGUF
#
# NEVER stops m2x_g4!
set -euo pipefail

WS="/content/workspace"
ROOT="${WS}/m2x"
RUNS="${WS}/runs/lumen"
DATA="${RUNS}/data"
BENCH="${RUNS}/bench"
BASE_HF="${WS}/models/v11_rl_r2_hf"
BASE_GGUF="${WS}/models/export/m2x_lumen_v11_RL-Q8_0.gguf"
GBNF_LIB="${WS}/llama.cpp/build/bin/liblumen_gbnf.so"
PORT=8098
WORKERS=4
PY="python3"

export PYTHONPATH="${ROOT}:${ROOT}/sim:${ROOT}/dsl:${PYTHONPATH:-}"
log() { printf '[%s] [r3-shootout] %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$*"; }

SRV_PID=""
stop_server() {
  if [[ -n "${SRV_PID:-}" ]]; then
    kill "${SRV_PID}" 2>/dev/null || true
    wait "${SRV_PID}" 2>/dev/null || true
    SRV_PID=""
  fi
  pkill -f "lumen_hf_pool.py" 2>/dev/null || true
  pkill -f "lumen_hf_server.py" 2>/dev/null || true
  sleep 2
}
trap stop_server EXIT INT TERM

eval_pool() {
  local name="$1" adapters="$2" cfg="$3" out_prefix="$4"
  stop_server
  log "Starting 4-worker GBNF pool for ${name}..."
  "${PY}" -B -u "${ROOT}/lumen/lumen_hf_pool.py" \
    --num-workers "${WORKERS}" --host 127.0.0.1 --port "${PORT}" \
    --model "${BASE_HF}" --adapters "${adapters}" --lumen-config "${cfg}" \
    --max-loops 4 --dtype bf16 \
    --gbnf-vocab-gguf "${BASE_GGUF}" --gbnf-lib "${GBNF_LIB}" > "${WS}/lumen_srv_${name}.log" 2>&1 &
  SRV_PID=$!
  for i in $(seq 1 180); do
    kill -0 "${SRV_PID}" 2>/dev/null || { log "FATAL: pool died for ${name}"; tail -n 20 "${WS}/lumen_srv_${name}.log"; exit 1; }
    curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 && break
    sleep 1
  done
  "${PY}" -B "${ROOT}/diamondbench_v1/run_diamondbench_v1.py" \
    --url "${name}=http://127.0.0.1:${PORT}" \
    --reps 1 --workers "${WORKERS}" --temp 0.0 --n-predict 512 --gbnf \
    --compare-json "${BENCH}/v10_final_r1_diamond.json" --baseline v10_final \
    --compare-json "${BENCH}/v11_rl_final_r3_diamond.json" \
    --out-json "${out_prefix}.json" --out-md "${out_prefix}.md" --out-html "${out_prefix}.html"
  stop_server
}

# Wait until R2-v2 finishes cleanly if still running
while tmux has-session -t g4_post_p3 2>/dev/null; do
  log "Waiting for g4_post_p3 (R2-v2) to finish..."
  sleep 60
done

R1_AD="${RUNS}/phase3_5/round_1_v2/ckpt/latest/lumen_adapters.pt"
R2_AD="${RUNS}/phase3_5/round_2_v2/ckpt/latest/lumen_adapters.pt"
R2_CFG="${RUNS}/phase3_5/round_2_v2/ckpt/latest/lumen_config.json"
R2_GROUPS="${RUNS}/phase3_5/round_2_v2/rl_groups_r2.jsonl"
R3_DIR="${RUNS}/phase3_5/round_3_precond"
mkdir -p "${R3_DIR}"

# 1. R3 Precondition + 3D + Anti-Loop + Tool-Tier + 10x Gate LR (opens slots & DiffAttn V2!)
log "=== [R3] Training with r3_precond_960.jsonl + --gate-lr-mult 10.0 ==="
"${PY}" -B -u "${ROOT}/lumen/train_hint_grpo_qat.py" \
  --rl-retro-looped --backbone ministral-3-3b \
  --model "${BASE_HF}" \
  --lumen-adapters-init "${R2_AD}" \
  --lumen-config-json "${R2_CFG}" \
  --work-dir "${R3_DIR}/ckpt" \
  --rl-groups "${R2_GROUPS}" \
  --anchor-data "${DATA}/r3_precond_960.jsonl" \
  --round 3 --total-rounds 3 \
  --token-prm --use-cispo --use-ema \
  --lr 2e-5 --gate-lr-mult 10.0 --beta-kl 0.02 \
  --epochs 2 --batch-size 4 --token-budget 2048 --full-gc

R3_AD="${R3_DIR}/ckpt/latest/lumen_adapters.pt"
R3_CFG="${R3_DIR}/ckpt/latest/lumen_config.json"
eval_pool "lumen_p35_r3_precond" "${R3_AD}" "${R3_CFG}" "${BENCH}/lumen_p35_r3_precond_diamond"

# 2. Adapter Soup (R1_v2 0.25 + R2_v2 0.35 + R3_PRECOND 0.40 in FP32)
SOUP_AD="${RUNS}/phase3_5/soup_r1_r2_r3_adapters.pt"
"${PY}" -B "${ROOT}/lumen/adapter_soup.py" \
  --adapters "${R1_AD}" "${R2_AD}" "${R3_AD}" \
  --weights 0.25 0.35 0.40 \
  --out "${SOUP_AD}"
eval_pool "lumen_p35_soup" "${SOUP_AD}" "${R3_CFG}" "${BENCH}/lumen_p35_soup_diamond"

log "=== R3 SHOOTOUT COMPLETE (m2x_g4 kept alive) ==="
