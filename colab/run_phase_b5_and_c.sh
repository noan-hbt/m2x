#!/usr/bin/env bash
# =============================================================================
# M2X Post-1.2B Master Pipeline: Phase B.5 Annealing -> Phase C Tree-GiGPO RL -> Phase D Low-End Export
# =============================================================================
# End-to-end automated pipeline for RTX PRO 6000 Blackwell (96 GB VRAM), starting
# directly from Phase B v2 `milestone_tok_1200M_final`:
#
#   Stage 1 (Phase B.5 — Surgical Grounding & Anti-Refusal Annealing, ~15-20 CU):
#     - Generates `--b5-episodes` (default 60,000) real-Rust + parse.py + parse.js
#       verified episodes (50/50 v1+v2 headers, 1007 dynamic zero-leak players,
#       85/15 feasible vs true refusal) + M1/M2/M3 RL prompt banks.
#     - Runs `lumen/train_omni_sft.py` (`--mode full --master-fp32 --lr 8e-6 --min-lr 1e-6 --epochs 1`).
#     - Evaluates BOTH `DiamondBench v1` (`gbnf=False`) AND `DiamondBench v2` (`144` sc., `gbnf=False` & `True`).
#
#   Stage 2 (Phase C — 4 Rounds Closed-Loop Multi-Turn `Tree-GiGPO` RL):
#     - Round 1: M1 (T=12, hint=0.35)
#     - Round 2: M1 (T=12, hint=0.20)
#     - Round 3: M2 (T=32, hint=0.15)
#     - Round 4: M3 (T=64, hint=0.05)
#     - Each round: `llama-server -ngl 99 -np 12` -> `lumen/tree_rollout.py` ->
#       `lumen/train_tree_gigpo.py` (G0-safe: `--master-fp32 --grad-checkpoint --lr 5e-7 --epochs 1 --beta-kl 0.04`)
#       -> eval `DiamondBench v1` + `DiamondBench v2` (`gbnf=False` & `True`).
#
#   Stage 3 (Phase D — Low-End Flagship Export: `imatrix Q4_K_M` ~2.1 GB + `Q8_0` ~3.6 GB):
#     - Builds zero-leak calibration file from Phase B.5 SFT -> `llama-imatrix` ->
#       exports best checkpoint to `Q4_K_M` & `Q8_0` -> evaluates `Q4_K_M` on `DiamondBench v2`.
#
# Usage:
#   bash colab/run_phase_b5_and_c.sh \
#     --base-hf /content/workspace/runs/phase_b_v2_1b/sft_stream/milestone_tok_1200M_final \
#     --run-dir /content/workspace/runs/phase_b5_c_flagship
# =============================================================================
set -euo pipefail

WS="${WS:-/content/workspace}"
ROOT="${ROOT:-${WS}/m2x}"
LLAMA_CPP="${LLAMA_CPP:-${WS}/llama.cpp}"
LLAMA_SERVER="${LLAMA_SERVER:-${LLAMA_CPP}/build/bin/llama-server}"
CONVERT_GGUF="${CONVERT_GGUF:-${LLAMA_CPP}/convert_hf_to_gguf.py}"
PY="${PY:-python3}"

BASE_HF="${BASE_HF:-${WS}/runs/phase_b_v2_1b/sft_stream/milestone_tok_1200M_final}"
RUN_DIR="${RUN_DIR:-${WS}/runs/phase_b5_c_flagship}"
B5_EPISODES=60000
B5_LR="8e-6"
B5_MIN_LR="1e-6"
B5_EPOCHS=1
B5_BS=4
B5_GA=8
RL_ROUNDS=4
RL_LR="5e-7"
RL_MIN_LR="1.5e-7"
RL_BETA_KL="0.04"
RL_LAMBDA_CE="0.15"
RL_MAX_PROMPTS=400
NP=12
PORT=8091
CTX_PER_SLOT=4096
SKIP_B5_DATAGEN=0
SKIP_B5_TRAIN=0
SKIP_RL=0
SKIP_EXPORT=0

NCPU="$(nproc 2>/dev/null || echo 16)"
WORKERS=$(( NCPU > 32 ? 32 : (NCPU < 8 ? 8 : NCPU) ))

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base-hf) BASE_HF="$2"; shift 2 ;;
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --b5-episodes) B5_EPISODES="$2"; shift 2 ;;
    --b5-lr) B5_LR="$2"; shift 2 ;;
    --b5-epochs) B5_EPOCHS="$2"; shift 2 ;;
    --rl-rounds) RL_ROUNDS="$2"; shift 2 ;;
    --rl-lr) RL_LR="$2"; shift 2 ;;
    --rl-beta-kl) RL_BETA_KL="$2"; shift 2 ;;
    --rl-max-prompts) RL_MAX_PROMPTS="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --np) NP="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --skip-b5-datagen) SKIP_B5_DATAGEN=1; shift 1 ;;
    --skip-b5-train) SKIP_B5_TRAIN=1; shift 1 ;;
    --skip-rl) SKIP_RL=1; shift 1 ;;
    --skip-export) SKIP_EXPORT=1; shift 1 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

DATA_DIR="${RUN_DIR}/data"
CKPT_DIR="${RUN_DIR}/checkpoints"
GGUF_DIR="${RUN_DIR}/gguf"
RL_DIR="${RUN_DIR}/rl_rollouts"
EVAL_DIR="${RUN_DIR}/eval"
LOG_DIR="${RUN_DIR}/logs"
EXPORT_DIR="${RUN_DIR}/export_lowend"

mkdir -p "${DATA_DIR}" "${CKPT_DIR}" "${GGUF_DIR}" "${RL_DIR}" "${EVAL_DIR}" "${LOG_DIR}" "${EXPORT_DIR}"

export PATH="$HOME/.cargo/bin:/usr/local/bin:$PATH"
export LD_LIBRARY_PATH="${LLAMA_CPP}/build/bin:/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${ROOT}:${ROOT}/sim:${ROOT}/dsl:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

log() {
  printf '[%s] [M2X-B5-C] %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$*"
}

SRV_PID=""
stop_llama_server() {
  if [[ -n "${SRV_PID:-}" ]]; then
    kill "${SRV_PID}" 2>/dev/null || true
    for _i in $(seq 1 15); do
      kill -0 "${SRV_PID}" 2>/dev/null || break
      sleep 1
    done
    kill -9 "${SRV_PID}" 2>/dev/null || true
    wait "${SRV_PID}" 2>/dev/null || true
    SRV_PID=""
  fi
  pkill -f "llama-server.*--port ${PORT}" 2>/dev/null || true
  sleep 1
}
trap stop_llama_server EXIT INT TERM

resolve_bin() {
  local name="$1"
  if [[ -x "${LLAMA_CPP}/build/bin/${name}" ]]; then
    echo "${LLAMA_CPP}/build/bin/${name}"
    return 0
  fi
  if command -v "${name}" >/dev/null 2>&1; then
    command -v "${name}"
    return 0
  fi
  log "Building ${name} in ${LLAMA_CPP}/build..."
  cmake --build "${LLAMA_CPP}/build" --target "${name}" -j "$(nproc)"
  echo "${LLAMA_CPP}/build/bin/${name}"
}

convert_hf_to_q8() {
  local hf_dir="$1" out_q8="$2"
  if [[ -f "${out_q8}" ]]; then
    log "Reusing existing Q8_0 GGUF: ${out_q8}"
    return 0
  fi
  local tmp_f16="${out_q8%.gguf}.f16.tmp.gguf"
  local qbin
  qbin="$(resolve_bin llama-quantize)"
  log "Converting ${hf_dir} -> ${out_q8} (Q8_0)..."
  "${PY}" -u "${CONVERT_GGUF}" "${hf_dir}" --outfile "${tmp_f16}" --outtype f16
  "${qbin}" "${tmp_f16}" "${out_q8}" Q8_0
  rm -f "${tmp_f16}"
  ls -lh "${out_q8}"
}

start_llama_server() {
  local gguf="$1" tag="$2"
  stop_llama_server
  local total_ctx=$(( NP * CTX_PER_SLOT ))
  log "Starting llama-server (${tag}, -ngl 99 -np ${NP} -c ${total_ctx} port=${PORT})..."
  "${LLAMA_SERVER}" \
    -m "${gguf}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    -ngl 99 \
    -np "${NP}" \
    -c "${total_ctx}" \
    --flash-attn on \
    > "${LOG_DIR}/llama_server_${tag}.log" 2>&1 &
  SRV_PID=$!
  for i in $(seq 1 180); do
    if ! kill -0 "${SRV_PID}" 2>/dev/null; then
      log "FATAL: llama-server (${tag}) crashed:"
      tail -n 30 "${LOG_DIR}/llama_server_${tag}.log" || true
      exit 1
    fi
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      log "llama-server (${tag}) ready in ${i}s"
      return 0
    fi
    sleep 1
  done
  log "FATAL: llama-server (${tag}) timed out"
  exit 1
}

eval_v1_and_v2() {
  local gguf="$1" tag="$2"
  start_llama_server "${gguf}" "eval_${tag}"
  if [[ ! -f "${EVAL_DIR}/v1_nogbnf_${tag}.json" ]]; then
    log "Evaluating ${tag} on DiamondBench v1 (gbnf=False, weights-only)..."
    "${PY}" -B "${ROOT}/diamondbench_v1/run_diamondbench_v1.py" \
      --url "${tag}=http://127.0.0.1:${PORT}" \
      --reps 1 --workers "${NP}" --temp 0.0 --n-predict 512 \
      --out-json "${EVAL_DIR}/v1_nogbnf_${tag}.json" \
      --out-md "${EVAL_DIR}/v1_nogbnf_${tag}.md"
  fi
  if [[ ! -f "${EVAL_DIR}/v2_nogbnf_${tag}.json" ]]; then
    log "Evaluating ${tag} on DiamondBench v2 (144 sc., gbnf=False)..."
    "${PY}" -B "${ROOT}/diamondbench_v2/run_diamondbench_v2.py" \
      --suite all --url "${tag}=http://127.0.0.1:${PORT}" \
      --reps 1 --workers "${NP}" --temp 0.0 --n-predict 512 \
      --out-json "${EVAL_DIR}/v2_nogbnf_${tag}.json" \
      --out-md "${EVAL_DIR}/v2_nogbnf_${tag}.md"
  fi
  if [[ ! -f "${EVAL_DIR}/v2_gbnf_${tag}.json" ]]; then
    log "Evaluating ${tag} on DiamondBench v2 (144 sc., gbnf=True)..."
    "${PY}" -B "${ROOT}/diamondbench_v2/run_diamondbench_v2.py" \
      --suite all --gbnf --url "${tag}=http://127.0.0.1:${PORT}" \
      --reps 1 --workers "${NP}" --temp 0.0 --n-predict 512 \
      --out-json "${EVAL_DIR}/v2_gbnf_${tag}.json" \
      --out-md "${EVAL_DIR}/v2_gbnf_${tag}.md"
  fi
  stop_llama_server
}

# =============================================================================
# STAGE 1: Phase B.5 Surgical Grounding & Anti-Refusal Annealing
# =============================================================================
B5_SFT_JSONL="${DATA_DIR}/phase_b5_sft.jsonl"
RL_M1_JSONL="${DATA_DIR}/rl_bank_m1.jsonl"
RL_M2_JSONL="${DATA_DIR}/rl_bank_m2.jsonl"
RL_M3_JSONL="${DATA_DIR}/rl_bank_m3.jsonl"
B5_CKPT="${CKPT_DIR}/phase_b5_hf"
B5_GGUF="${GGUF_DIR}/m2x_phase_b5-Q8_0.gguf"

if [[ "${SKIP_B5_DATAGEN}" == "0" || ! -f "${B5_SFT_JSONL}" ]]; then
  log "=== [Stage 1a] Generating ${B5_EPISODES} Phase B.5 Grounding Episodes + M1/M2/M3 RL Banks ==="
  "${PY}" -B -u "${ROOT}/datagen/build_phase_b5_grounding.py" \
    --num-episodes "${B5_EPISODES}" \
    --workers "${WORKERS}" \
    --out-sft "${B5_SFT_JSONL}" \
    --out-rl-m1 "${RL_M1_JSONL}" \
    --out-rl-m2 "${RL_M2_JSONL}" \
    --out-rl-m3 "${RL_M3_JSONL}" \
    --rl-m1-cap 800 \
    --rl-m2-cap 500 \
    --rl-m3-cap 300
fi

if [[ "${SKIP_B5_TRAIN}" == "0" && ! -f "${B5_CKPT}/train_metrics.json" ]]; then
  log "=== [Stage 1b] Phase B.5 Surgical Annealing SFT (${BASE_HF} -> ${B5_CKPT}) ==="
  "${PY}" -B -u "${ROOT}/lumen/train_omni_sft.py" \
    --model "${BASE_HF}" \
    --data "${B5_SFT_JSONL}" \
    --out-dir "${B5_CKPT}" \
    --mode full \
    --master-fp32 \
    --seq-len 2048 \
    --batch-size "${B5_BS}" \
    --grad-accum "${B5_GA}" \
    --epochs "${B5_EPOCHS}" \
    --lr "${B5_LR}" \
    --min-lr "${B5_MIN_LR}" \
    --think-ground-weight 3.0 \
    --save-dtype bf16 \
    --log-every 10
fi

convert_hf_to_q8 "${B5_CKPT}" "${B5_GGUF}"
eval_v1_and_v2 "${B5_GGUF}" "phase_b5"

# =============================================================================
# STAGE 2: Phase C Multi-Round Closed-Loop Tree-GiGPO RL (G0-Safe Hyperparams)
# =============================================================================
CUR_HF="${B5_CKPT}"
CUR_GGUF="${B5_GGUF}"
REF_HF="${B5_CKPT}"

if [[ "${SKIP_RL}" == "0" ]]; then
  for R in $(seq 1 "${RL_ROUNDS}"); do
    case "${R}" in
      1) STAGE="M1"; BANK="${RL_M1_JSONL}"; MAX_T=12; HINT="0.35" ;;
      2) STAGE="M1"; BANK="${RL_M1_JSONL}"; MAX_T=12; HINT="0.20" ;;
      3) STAGE="M2"; BANK="${RL_M2_JSONL}"; MAX_T=32; HINT="0.15" ;;
      *) STAGE="M3"; BANK="${RL_M3_JSONL}"; MAX_T=64; HINT="0.05" ;;
    esac

    RTAG="rl_r${R}_${STAGE}"
    ROLLOUT_JSONL="${RL_DIR}/${RTAG}_groups.jsonl"
    NEXT_HF="${CKPT_DIR}/${RTAG}_hf"
    NEXT_GGUF="${GGUF_DIR}/m2x_${RTAG}-Q8_0.gguf"

    if [[ ! -f "${NEXT_HF}/rl_train_metrics.json" ]]; then
      if [[ ! -f "${ROLLOUT_JSONL}" ]]; then
        log "=== [Stage 2 / Round ${R}/${RL_ROUNDS}] Tree-ARPO + VinePPO Rollouts (${STAGE}, T=${MAX_T}, hint=${HINT}) ==="
        start_llama_server "${CUR_GGUF}" "rollout_${RTAG}"
        "${PY}" -B -u "${ROOT}/lumen/tree_rollout.py" \
          --scenario-bank "${BANK}" \
          --out "${ROLLOUT_JSONL}" \
          --server "http://127.0.0.1:${PORT}" \
          --stage "${STAGE}" \
          --max-turns "${MAX_T}" \
          --group-size 4 \
          --max-forks-per-trunk 3 \
          --branch-width 4 \
          --max-leaves-per-prompt 24 \
          --hint-ratio "${HINT}" \
          --workers "${NP}" \
          --temperature 0.70 \
          --max-tokens 384 \
          --max-prompts "${RL_MAX_PROMPTS}" \
          --seed-offset "$(( R * 100000 ))" \
          --log-every 20
        stop_llama_server
      fi

      log "=== [Stage 2 / Round ${R}/${RL_ROUNDS}] Tree-GiGPO Policy Update (G0-safe: lr=${RL_LR}, ep=1, beta_kl=${RL_BETA_KL}) ==="
      "${PY}" -B -u "${ROOT}/lumen/train_tree_gigpo.py" \
        --model "${CUR_HF}" \
        --ref-model "${REF_HF}" \
        --rl-groups "${ROLLOUT_JSONL}" \
        --anchor-data "${B5_SFT_JSONL}" \
        --out-dir "${NEXT_HF}" \
        --mode full \
        --master-fp32 \
        --grad-checkpoint \
        --max-seq-len 2048 \
        --batch-size 2 \
        --grad-accum 8 \
        --epochs 1 \
        --lr "${RL_LR}" \
        --min-lr "${RL_MIN_LR}" \
        --beta-kl "${RL_BETA_KL}" \
        --lambda-ce "${RL_LAMBDA_CE}" \
        --entropy-floor 0.15 \
        --clip-high 5.0 \
        --save-dtype bf16 \
        --log-every 5
    fi

    convert_hf_to_q8 "${NEXT_HF}" "${NEXT_GGUF}"
    eval_v1_and_v2 "${NEXT_GGUF}" "${RTAG}"
    CUR_HF="${NEXT_HF}"
    CUR_GGUF="${NEXT_GGUF}"
  done
fi

# =============================================================================
# STAGE 3: Scorecard + Low-End Flagship `imatrix Q4_K_M` Export (~2.1 GB!)
# =============================================================================
SCORECARD="${RUN_DIR}/phase_b5_c_scorecard.json"
BEST_HF="$("${PY}" -B - "${EVAL_DIR}" "${CKPT_DIR}" "${SCORECARD}" <<'PY'
import json, sys
from pathlib import Path

eval_dir, ckpt_dir, out_p = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
rows = []
for p in sorted(eval_dir.glob("v2_gbnf_*.json")):
    tag = p.stem[len("v2_gbnf_"):]
    d_v2g = json.loads(p.read_text(encoding="utf-8"))
    d_v2n = json.loads((eval_dir / f"v2_nogbnf_{tag}.json").read_text(encoding="utf-8")) if (eval_dir / f"v2_nogbnf_{tag}.json").is_file() else {}
    d_v1n = json.loads((eval_dir / f"v1_nogbnf_{tag}.json").read_text(encoding="utf-8")) if (eval_dir / f"v1_nogbnf_{tag}.json").is_file() else {}

    m_v2g = ((d_v2g.get("models") or {}).get(tag) or {})
    m_v2n = ((d_v2n.get("models") or {}).get(tag) or {})
    m_v1n = ((d_v1n.get("models") or {}).get(tag) or {})
    rows.append({
        "tag": tag,
        "hf_dir": str(ckpt_dir / f"{tag}_hf"),
        "v1_nogbnf_score": round(float((m_v1n.get("summary") or {}).get("diamond_score_0_100") or 0.0), 2),
        "v1_nogbnf_strict": round(float((m_v1n.get("summary") or {}).get("strict_rate") or 0.0), 4),
        "v2_nogbnf_score": round(float((m_v2n.get("summary") or {}).get("diamond_score_0_100") or 0.0), 2),
        "v2_nogbnf_strict": round(float((m_v2n.get("summary") or {}).get("strict_rate") or 0.0), 4),
        "v2_gbnf_score": round(float((m_v2g.get("summary") or {}).get("diamond_score_0_100") or 0.0), 2),
        "v2_gbnf_strict": round(float((m_v2g.get("summary") or {}).get("strict_rate") or 0.0), 4),
        "v2_gbnf_endgame_score": round(float((m_v2g.get("endgame_24") or {}).get("diamond_score_0_100") or 0.0), 2),
    })

best = max(rows, key=lambda r: (r["v2_gbnf_score"] + r["v1_nogbnf_score"])) if rows else None
out_p.write_text(json.dumps({"rows": rows, "best": best}, indent=2) + "\n", encoding="utf-8")
for r in rows:
    print(f"[SCORECARD] {r['tag']:14s} | v1_raw={r['v1_nogbnf_score']:5.2f} | v2_raw={r['v2_nogbnf_score']:5.2f} | v2_gbnf={r['v2_gbnf_score']:5.2f} (endgame={r['v2_gbnf_endgame_score']:5.2f})", file=sys.stderr)
print(best["hf_dir"] if best else "")
PY
)"

if [[ "${SKIP_EXPORT}" == "0" && -n "${BEST_HF}" && -d "${BEST_HF}" ]]; then
  log "=== [Stage 3] Exporting Flagship Low-End GGUFs (imatrix Q4_K_M ~2.1 GB + Q8_0 ~3.6 GB) from ${BEST_HF} ==="
  F16_GGUF="${EXPORT_DIR}/m2x_flagship-f16.gguf"
  Q8_GGUF="${EXPORT_DIR}/m2x_flagship-Q8_0.gguf"
  Q4_GGUF="${EXPORT_DIR}/m2x_flagship-Q4_K_M.gguf"
  CALIB_TXT="${EXPORT_DIR}/imatrix_calib.txt"
  IMATRIX_DAT="${EXPORT_DIR}/m2x_flagship.imatrix.gguf"

  "${PY}" -B - "${B5_SFT_JSONL}" "${CALIB_TXT}" <<'PY'
import json, sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
chunks = []
with src.open("r", encoding="utf-8") as fh:
    for i, ln in enumerate(fh):
        if i >= 600:
            break
        rec = json.loads(ln)
        chunks.append("\n".join(rec.get("stream") or ()))
dst.write_text("\n\n".join(chunks) + "\n", encoding="utf-8")
print(f"[imatrix-calib] wrote {len(chunks)} episodes ({dst.stat().st_size // 1024} KB)")
PY

  QBIN="$(resolve_bin llama-quantize)"
  IMBIN="$(resolve_bin llama-imatrix)"
  "${PY}" -u "${CONVERT_GGUF}" "${BEST_HF}" --outfile "${F16_GGUF}" --outtype f16
  "${IMBIN}" -m "${F16_GGUF}" -f "${CALIB_TXT}" -ngl 99 --chunks 120 -o "${IMATRIX_DAT}"
  "${QBIN}" --imatrix "${IMATRIX_DAT}" "${F16_GGUF}" "${Q4_GGUF}" Q4_K_M
  "${QBIN}" "${F16_GGUF}" "${Q8_GGUF}" Q8_0
  rm -f "${F16_GGUF}"
  ls -lh "${Q4_GGUF}" "${Q8_GGUF}"

  # Verify Q4_K_M low-end quant fidelity on DiamondBench v2!
  eval_v1_and_v2 "${Q4_GGUF}" "flagship_Q4_K_M"
fi

log "ALL STAGES COMPLETE! Scorecard: ${SCORECARD}"
