#!/usr/bin/env bash
# M2X-LUMEN Post-Phase 3 Orchestrator for Colab m2x_g4 (Blackwell 96 GB).
#
# Modular stages (run all or individually):
#   bash colab/run_g4_post_phase3.sh --stage all|eval_p3|phase3_5|pack_gguf|moe_test
#
# NEVER stops or kills m2x_g4! All artifacts upload via presigned S3 PUT URLs
# (`/content/workspace/put_urls_post_p3.json`, zero raw credentials on Colab).
set -euo pipefail

STAGE="all"
RL_ROUNDS=2
RL_COUNT_PER_ARCH=6
MOE_STEPS=300
PORT=8098
POOL_WORKERS=4

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --rl-rounds) RL_ROUNDS="$2"; shift 2 ;;
    --rl-count) RL_COUNT_PER_ARCH="$2"; shift 2 ;;
    --moe-steps) MOE_STEPS="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --workers) POOL_WORKERS="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

WS="/content/workspace"
ROOT="${WS}/m2x"
RUNS="${WS}/runs/lumen"
DATA="${RUNS}/data"
BENCH="${RUNS}/bench"
EXP="${WS}/models/export"
MAN="${RUNS}/manifests"
UP_DIR="${RUNS}/lumen_upcycle_v2"
UP_LAT="${UP_DIR}/latest"
BASE_HF="${WS}/models/v11_rl_r2_hf"
BASE_GGUF="${EXP}/m2x_lumen_v11_RL-Q8_0.gguf"
GBNF_LIB="${WS}/llama.cpp/build/bin/liblumen_gbnf.so"
PUT_JSON="${WS}/put_urls_post_p3.json"
PY="python3"

export PYTHONPATH="${ROOT}:${ROOT}/sim:${ROOT}/dsl:${PYTHONPATH:-}"
mkdir -p "${BENCH}" "${MAN}" "${RUNS}/phase3_5" "${RUNS}/moe_test"

log() { printf '[%s] [post-p3] %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$*"; }

s3_put() {
  local key="$1" fpath="$2"
  [ -s "${fpath}" ] || { log "[s3-put-skip] missing/empty ${fpath}"; return 0; }
  [ -f "${PUT_JSON}" ] || { log "[s3-put-skip] missing ${PUT_JSON}"; return 0; }
  local url
  url="$("${PY}" -c 'import json,sys; print(json.load(open(sys.argv[1])).get(sys.argv[2],""))' "${PUT_JSON}" "${key}")"
  [ -n "${url}" ] || { log "[s3-put-skip] no url for ${key}"; return 0; }
  if curl -fsSL --retry 5 --retry-delay 2 -T "${fpath}" "${url}"; then
    log "[s3-put] OK ${key} ($(stat -c%s "${fpath}") B)"
  else
    log "[s3-put] WARN FAILED ${key} rc=$?"
  fi
}

SRV_PID=""
stop_server() {
  if [[ -n "${SRV_PID:-}" ]]; then
    kill "${SRV_PID}" 2>/dev/null || true
    for _w in $(seq 1 10); do
      kill -0 "${SRV_PID}" 2>/dev/null || break
      sleep 1
    done
    kill -9 "${SRV_PID}" 2>/dev/null || true
    wait "${SRV_PID}" 2>/dev/null || true
    SRV_PID=""
  fi
  pkill -f "lumen_hf_pool.py" 2>/dev/null || true
  pkill -f "lumen_hf_server.py" 2>/dev/null || true
  sleep 1
}
trap stop_server EXIT INT TERM

start_lumen_server() {
  local adapters="$1" cfg="$2" loops="${3:-4}" tag="${4:-srv}"
  stop_server
  local gbnf_args=()
  if [[ -f "${GBNF_LIB}" && -f "${BASE_GGUF}" ]]; then
    gbnf_args=(--gbnf-vocab-gguf "${BASE_GGUF}" --gbnf-lib "${GBNF_LIB}")
  fi
  if (( POOL_WORKERS > 1 )); then
    log "Starting lumen_hf_pool (${tag}, workers=${POOL_WORKERS}, loops=${loops}, gbnf=${#gbnf_args[@]})..."
    "${PY}" -B -u "${ROOT}/lumen/lumen_hf_pool.py" \
      --num-workers "${POOL_WORKERS}" \
      --model "${BASE_HF}" \
      --adapters "${adapters}" \
      --lumen-config "${cfg}" \
      --host 127.0.0.1 \
      --port "${PORT}" \
      --max-loops "${loops}" \
      --dtype bf16 \
      "${gbnf_args[@]}" > "${WS}/lumen_srv_${tag}.log" 2>&1 &
  else
    log "Starting lumen_hf_server (${tag}, loops=${loops}, gbnf=${#gbnf_args[@]})..."
    "${PY}" -B -u "${ROOT}/lumen/lumen_hf_server.py" \
      --model "${BASE_HF}" \
      --adapters "${adapters}" \
      --lumen-config "${cfg}" \
      --host 127.0.0.1 \
      --port "${PORT}" \
      --max-loops "${loops}" \
      --dtype bf16 \
      "${gbnf_args[@]}" > "${WS}/lumen_srv_${tag}.log" 2>&1 &
  fi
  SRV_PID=$!
  for i in $(seq 1 240); do
    if ! kill -0 "${SRV_PID}" 2>/dev/null; then
      log "FATAL: lumen server (${tag}) died. Tail:"
      tail -n 30 "${WS}/lumen_srv_${tag}.log" || true
      exit 1
    fi
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      log "Server ${tag} ready in ${i}s: $(curl -sf "http://127.0.0.1:${PORT}/health")"
      return 0
    fi
    sleep 1
  done
  log "FATAL: server ${tag} health timeout"
  exit 1
}

run_full_diamondbench() {
  local name="$1" out_prefix="$2"
  local cmp_args=()
  if [[ -f "${BENCH}/v10_final_r1_diamond.json" ]]; then
    cmp_args+=(--compare-json "${BENCH}/v10_final_r1_diamond.json" --baseline v10_final)
  fi
  if [[ -f "${BENCH}/v11_rl_final_r3_diamond.json" ]]; then
    cmp_args+=(--compare-json "${BENCH}/v11_rl_final_r3_diamond.json")
  fi
  local gbnf_flag=()
  if [[ -f "${GBNF_LIB}" && -f "${BASE_GGUF}" ]]; then
    gbnf_flag=(--gbnf)
  fi
  log "Running full DiamondBench v1 (120 scenarios, reps=1, workers=${POOL_WORKERS}, gbnf=${#gbnf_flag[@]}) for ${name}..."
  "${PY}" -B "${ROOT}/diamondbench_v1/run_diamondbench_v1.py" \
    --url "${name}=http://127.0.0.1:${PORT}" \
    --reps 1 --workers "${POOL_WORKERS}" --temp 0.0 --n-predict 512 \
    "${gbnf_flag[@]}" \
    "${cmp_args[@]}" \
    --out-json "${out_prefix}.json" \
    --out-md "${out_prefix}.md" \
    --out-html "${out_prefix}.html"
}

# -----------------------------------------------------------------------------
# STAGE 1: Full DiamondBench on Phase 3 latest vs EMA -> select best champion
# -----------------------------------------------------------------------------
if [[ "${STAGE}" == "all" || "${STAGE}" == "eval_p3" ]]; then
  log "=== [Stage 1] Full DiamondBench Evaluation (Phase 3 latest vs EMA) ==="
  P3_CFG="${UP_LAT}/lumen_config.json"
  [[ -f "${P3_CFG}" ]] || P3_CFG="${UP_DIR}/retro_config.json"

  start_lumen_server "${UP_LAT}/lumen_adapters.pt" "${P3_CFG}" 4 "p3_latest"
  run_full_diamondbench "lumen_p3_latest" "${BENCH}/lumen_p3_latest_r1_diamond"
  stop_server
  s3_put p3_latest_bench_json "${BENCH}/lumen_p3_latest_r1_diamond.json"
  s3_put p3_latest_bench_md   "${BENCH}/lumen_p3_latest_r1_diamond.md"
  s3_put p3_latest_bench_html "${BENCH}/lumen_p3_latest_r1_diamond.html"

  if [[ -f "${UP_LAT}/lumen_ema_adapters.pt" ]]; then
    start_lumen_server "${UP_LAT}/lumen_ema_adapters.pt" "${P3_CFG}" 4 "p3_ema"
    run_full_diamondbench "lumen_p3_ema" "${BENCH}/lumen_p3_ema_r1_diamond"
    stop_server
    s3_put p3_ema_bench_json "${BENCH}/lumen_p3_ema_r1_diamond.json"
    s3_put p3_ema_bench_md   "${BENCH}/lumen_p3_ema_r1_diamond.md"
    s3_put p3_ema_bench_html "${BENCH}/lumen_p3_ema_r1_diamond.html"
  fi

  # Pick best Phase 3 adapters (latest vs EMA) by diamond_score then strict_rate
  "${PY}" -B - "${BENCH}/lumen_p3_latest_r1_diamond.json" "${BENCH}/lumen_p3_ema_r1_diamond.json" "${UP_LAT}" "${RUNS}/BEST_P3_ADAPTERS.txt" <<'PY'
import json, pathlib, sys
p_lat, p_ema, up_lat, out_txt = map(pathlib.Path, sys.argv[1:5])
def score_of(p, mname):
    if not p.is_file():
        return (-1.0, -1.0)
    d = json.loads(p.read_text(encoding="utf-8"))
    m = (d.get("models") or {}).get(mname) or {}
    s = m.get("summary") or {}
    return (float(s.get("diamond_score", s.get("score", -1.0)) or -1.0), float(s.get("strict_rate", -1.0) or -1.0))
s_lat = score_of(p_lat, "lumen_p3_latest")
s_ema = score_of(p_ema, "lumen_p3_ema")
best = (up_lat / "lumen_ema_adapters.pt") if (s_ema > s_lat and (up_lat / "lumen_ema_adapters.pt").is_file()) else (up_lat / "lumen_adapters.pt")
out_txt.write_text(str(best) + "\n", encoding="utf-8")
print(json.dumps({"latest": s_lat, "ema": s_ema, "selected": str(best)}))
PY
fi

# -----------------------------------------------------------------------------
# STAGE 2: Phase 3.5 RL (--rl-retro-looped --use-cispo --use-ema)
# -----------------------------------------------------------------------------
if [[ "${STAGE}" == "all" || "${STAGE}" == "phase3_5" ]]; then
  log "=== [Stage 2] Phase 3.5 RL (CISPO + Token-PRM + Dynamic GBNF + EMA) ==="
  P3_CFG="${UP_LAT}/lumen_config.json"
  [[ -f "${P3_CFG}" ]] || P3_CFG="${UP_DIR}/retro_config.json"
  CUR_ADAPTERS="$(cat "${RUNS}/BEST_P3_ADAPTERS.txt" 2>/dev/null || echo "${UP_LAT}/lumen_adapters.pt")"
  CUR_ADAPTERS="${CUR_ADAPTERS//$'\n'/}"

  for r in $(seq 1 "${RL_ROUNDS}"); do
    RDIR="${RUNS}/phase3_5/round_${r}"
    mkdir -p "${RDIR}"
    BANK="${RDIR}/paired_bank_r${r}.jsonl"
    RL_GROUPS="${RDIR}/rl_groups_r${r}.jsonl"
    HINT_RATIO=$([[ "${r}" -eq 1 ]] && echo "0.35" || echo "0.30")

    log "[Phase 3.5 R${r}] Building PAIRED counterfactual curriculum (count=${RL_COUNT_PER_ARCH}/archetype)..."
    "${PY}" -B -u "${ROOT}/lumen/paired_redteam_curriculum.py" \
      --out "${BANK}" \
      --round $((r + 10)) \
      --count-per-archetype "${RL_COUNT_PER_ARCH}" \
      --seed-base 730000

    log "[Phase 3.5 R${r}] Collecting real Retro-Looped rollouts via lumen_hf_server..."
    start_lumen_server "${CUR_ADAPTERS}" "${P3_CFG}" 4 "p35_r${r}"
    "${PY}" -B -u "${ROOT}/lumen/lumen_rollout.py" \
      --scenario-bank "${BANK}" \
      --out "${RL_GROUPS}" \
      --server "http://127.0.0.1:${PORT}" \
      --group-size 8 \
      --hint-ratio "${HINT_RATIO}" \
      --round "${r}" \
      --use-dynamic-gbnf \
      --workers "${POOL_WORKERS}" \
      --temperature 0.75 \
      --max-tokens 384
    stop_server

    log "[Phase 3.5 R${r}] Training --rl-retro-looped --use-cispo --use-ema..."
    "${PY}" -B -u "${ROOT}/lumen/train_hint_grpo_qat.py" \
      --rl-retro-looped \
      --backbone ministral-3-3b \
      --model "${BASE_HF}" \
      --lumen-adapters-init "${CUR_ADAPTERS}" \
      --lumen-config-json "${P3_CFG}" \
      --work-dir "${RDIR}/ckpt" \
      --rl-groups "${RL_GROUPS}" \
      --anchor-data "${DATA}/lumen_anchor.jsonl" \
      --round "${r}" \
      --total-rounds "${RL_ROUNDS}" \
      --token-prm \
      --use-cispo \
      --use-ema \
      --lr 1e-5 \
      --beta-kl 0.03 \
      --batch-size 4 \
      --token-budget 2048 \
      --full-gc

    NEXT_AD="${RDIR}/ckpt/latest/lumen_adapters.pt"
    NEXT_EMA="${RDIR}/ckpt/latest/lumen_ema_adapters.pt"
    NEXT_CFG="${RDIR}/ckpt/latest/lumen_config.json"

    start_lumen_server "${NEXT_AD}" "${NEXT_CFG}" 4 "p35_r${r}_eval"
    run_full_diamondbench "lumen_p35_r${r}" "${BENCH}/lumen_p35_r${r}_diamond"
    stop_server

    s3_put "p35_r${r}_adapters"   "${NEXT_AD}"
    s3_put "p35_r${r}_ema"        "${NEXT_EMA}"
    s3_put "p35_r${r}_config"     "${NEXT_CFG}"
    s3_put "p35_r${r}_bench_json" "${BENCH}/lumen_p35_r${r}_diamond.json"
    s3_put "p35_r${r}_bench_md"   "${BENCH}/lumen_p35_r${r}_diamond.md"

    CUR_ADAPTERS="${NEXT_AD}"
    P3_CFG="${NEXT_CFG}"
  done
  echo "${CUR_ADAPTERS}" > "${RUNS}/BEST_P35_ADAPTERS.txt"
fi

# -----------------------------------------------------------------------------
# STAGE 3: Pack ggml_looped GGUF + fix v11_RL manifest -> S3
# -----------------------------------------------------------------------------
if [[ "${STAGE}" == "all" || "${STAGE}" == "pack_gguf" ]]; then
  log "=== [Stage 3] Packing ggml_looped GGUF & fixing v11_RL manifest ==="
  "${PY}" -B -u "${ROOT}/lumen/lumen_export.py" \
    --mode standard_gguf \
    --model-name m2x_lumen_v11_RL \
    --model-dir "${BASE_HF}" \
    --gguf-dir "${EXP}" \
    --out-manifest "${MAN}/m2x_lumen_v11_RL_lumen_export_manifest.json"
  s3_put v11_rl_manifest "${MAN}/m2x_lumen_v11_RL_lumen_export_manifest.json"

  BEST_AD="$(cat "${RUNS}/BEST_P35_ADAPTERS.txt" 2>/dev/null || cat "${RUNS}/BEST_P3_ADAPTERS.txt" 2>/dev/null || echo "${UP_LAT}/lumen_adapters.pt")"
  BEST_AD="${BEST_AD//$'\n'/}"
  BEST_CFG="$(dirname "${BEST_AD}")/lumen_config.json"
  [[ -f "${BEST_CFG}" ]] || BEST_CFG="${UP_LAT}/lumen_config.json"
  OUT_GGUF="${EXP}/m2x_lumen_v2_looped-Q8_0.gguf"

  "${PY}" -B -u "${ROOT}/lumen/pack_lumen_gguf.py" \
    --base-gguf "${BASE_GGUF}" \
    --adapters "${BEST_AD}" \
    --lumen-config "${BEST_CFG}" \
    --out-gguf "${OUT_GGUF}"
  s3_put v2_looped_Q8_0_gguf "${OUT_GGUF}"
fi

# -----------------------------------------------------------------------------
# STAGE 4: Sparse MoE Conversion Test (4 experts Top-2 on Core layers 6..20)
# -----------------------------------------------------------------------------
if [[ "${STAGE}" == "all" || "${STAGE}" == "moe_test" ]]; then
  log "=== [Stage 4] Dense-to-MoE Sparse Upcycling Test (4 experts, Top-2, layers 6..20) ==="
  MOE_DIR="${RUNS}/moe_test"
  "${PY}" -B -u "${ROOT}/lumen/moe_upcycle.py" \
    --model "${BASE_HF}" \
    --layers 6-20 \
    --num-experts 4 \
    --top-k 2 \
    --verify-identity \
    --symmetry-noise 1e-3 \
    --aux-loss-coef 0.01 \
    --train-data "${DATA}/lumen_upcycle_train.jsonl" \
    --train-steps "${MOE_STEPS}" \
    --batch-size 2 \
    --token-budget 1024 \
    --lr 5e-5 \
    --save-dir "${MOE_DIR}"

  # Evaluate the converted MoE model on the 24-scenario balanced DiamondBench subset with GBNF!
  local_gbnf=()
  [[ -f "${GBNF_LIB}" && -f "${BASE_GGUF}" ]] && local_gbnf=(--gbnf-vocab-gguf "${BASE_GGUF}" --gbnf-lib "${GBNF_LIB}")
  "${PY}" -B -u "${ROOT}/lumen/moe_upcycle.py" \
    --model "${BASE_HF}" \
    --layers 6-20 \
    --num-experts 4 \
    --top-k 2 \
    --load-moe-state "${MOE_DIR}/moe_experts.pt" \
    --serve-port "${PORT}" \
    "${local_gbnf[@]}" > "${WS}/lumen_srv_moe.log" 2>&1 &
  SRV_PID=$!
  for i in $(seq 1 120); do
    if ! kill -0 "${SRV_PID}" 2>/dev/null; then
      log "FATAL: moe_upcycle server died"; tail -n 30 "${WS}/lumen_srv_moe.log" || true; exit 1
    fi
    curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 && break
    sleep 1
  done

  SUBSET="dd_d01_s01,dd_d01_s06,dd_d02_s01,dd_d02_s06,dd_d03_s01,dd_d03_s06,dd_d04_s01,dd_d04_s06,dd_d05_s01,dd_d05_s06,dd_d06_s01,dd_d06_s06,dd_d07_s01,dd_d07_s06,dd_d08_s01,dd_d08_s06,dd_d09_s01,dd_d09_s06,dd_d10_s01,dd_d10_s06,dd_d11_s01,dd_d11_s06,dd_d12_s01,dd_d12_s06"
  gbnf_flag=()
  [[ -f "${GBNF_LIB}" && -f "${BASE_GGUF}" ]] && gbnf_flag=(--gbnf)
  "${PY}" -B "${ROOT}/diamondbench_v1/run_diamondbench_v1.py" \
    --url "m2x_moe_4e2_test=http://127.0.0.1:${PORT}" \
    --subset "${SUBSET}" \
    --reps 1 --workers 1 --temp 0.0 --n-predict 384 \
    "${gbnf_flag[@]}" \
    --out-json "${BENCH}/moe_4e2_quick24.json" \
    --out-md "${BENCH}/moe_4e2_quick24.md"
  stop_server

  s3_put moe_test_report     "${MOE_DIR}/moe_report.json"
  s3_put moe_test_bench_json "${BENCH}/moe_4e2_quick24.json"
  s3_put moe_test_bench_md   "${BENCH}/moe_4e2_quick24.md"
fi

log "=== DONE stage=${STAGE} (m2x_g4 kept alive as requested) ==="
