#!/usr/bin/env bash
# =============================================================================
# M2X Phase A — G0 Pilot Orchestrator for `m2x_g4` (Blackwell 96 GB, ~2.5h max)
# =============================================================================
# End-to-end automated gate verification:
#   Step 1: Rebuild Rust `sim` (`maturin develop --release`) + `cargo test` + `parse.py`/`parse.js` parity
#   Step 2: Generate 5,000-episode Omni-Curriculum 12-domain pilot pack (`datagen/omni_factory.py`)
#           + enforce `decontam_69` zero-leak & `stone_pickaxe <= 8%` gate
#   Step 3: Packed throughput smoke benchmark (`train_omni_sft.py --bench-throughput`, >= 12k tok/s)
#           + mini-SFT on 5k pilot pack (2 epochs, FP32 master, BF16 autocast, NO grad-ckpt)
#   Step 4: Convert SFT HF -> GGUF Q8_0 (`convert_hf_to_gguf.py` + `llama-quantize`),
#           launch batched `llama-server -ngl 99 -np 12`, run weights-only DiamondBench v1
#           (NO `--gbnf` flag -> gbnf=False, <= 5 min target) + record `<eot>` miss rate & score
#   Step 5: Run 1 round of closed-loop `tree_rollout.py` + `train_tree_gigpo.py` (CISPO+Dr.GRPO+KL k3),
#           re-convert GGUF Q8_0, re-run weights-only DiamondBench v1, emit `g0_scorecard.json`!
#
# Usage:
#   bash colab/run_g4_phase_a_pilot.sh [--count 5000] [--epochs 2] [--np 12] [--port 8088]
# =============================================================================
set -euo pipefail

# Verified m2x_g4 environment paths
WS="${WS:-/content/workspace}"
ROOT="${ROOT:-${WS}/m2x}"
BASE_HF="${BASE_HF:-${WS}/models/v11_rl_r2_hf}"
LLAMA_CPP="${LLAMA_CPP:-${WS}/llama.cpp}"
LLAMA_SERVER="${LLAMA_SERVER:-${LLAMA_CPP}/build/bin/llama-server}"
CONVERT_GGUF="${CONVERT_GGUF:-${LLAMA_CPP}/convert_hf_to_gguf.py}"
RUN_DIR="${RUN_DIR:-${WS}/runs/phase_a_g0_pilot}"
PY="${PY:-python3}"

# Tunable CLI defaults
PACK_COUNT=5000
PACK_WORKERS=16
PACK_SEED_START=2000000
SFT_EPOCHS=2
SFT_BS=4
SFT_GA=4
SFT_SEQ_LEN=2048
SFT_LR="2e-5"
RL_COUNT_PER_ARCH=4
RL_WORKERS=12
RL_LR="1.5e-6"
RL_MIN_LR="3e-7"
NP=12
PORT=8088
CTX_PER_SLOT=4096

while [[ $# -gt 0 ]]; do
  case "$1" in
    --count) PACK_COUNT="$2"; shift 2 ;;
    --workers) PACK_WORKERS="$2"; shift 2 ;;
    --seed-start) PACK_SEED_START="$2"; shift 2 ;;
    --epochs) SFT_EPOCHS="$2"; shift 2 ;;
    --batch-size) SFT_BS="$2"; shift 2 ;;
    --grad-accum) SFT_GA="$2"; shift 2 ;;
    --seq-len) SFT_SEQ_LEN="$2"; shift 2 ;;
    --np) NP="$2"; RL_WORKERS="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --base-hf) BASE_HF="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

export PATH="$HOME/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="${LLAMA_CPP}/build/bin:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${ROOT}:${ROOT}/sim:${ROOT}/dsl:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "${RUN_DIR}/data" "${RUN_DIR}/sft_ckpt" "${RUN_DIR}/rl_ckpt" "${RUN_DIR}/gguf" "${RUN_DIR}/bench" "${RUN_DIR}/logs"

log() {
  printf '[%s] [G0-PILOT] %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$*"
}

PILOT_T0=$(date +%s)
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

resolve_llama_quantize() {
  if [[ -x "${LLAMA_CPP}/build/bin/llama-quantize" ]]; then
    echo "${LLAMA_CPP}/build/bin/llama-quantize"
    return 0
  fi
  if command -v llama-quantize >/dev/null 2>&1; then
    command -v llama-quantize
    return 0
  fi
  log "llama-quantize binary not found; building target llama-quantize in ${LLAMA_CPP}/build..."
  cmake --build "${LLAMA_CPP}/build" --target llama-quantize -j "$(nproc)"
  echo "${LLAMA_CPP}/build/bin/llama-quantize"
}

convert_hf_to_q8_gguf() {
  local hf_dir="$1" out_q8="$2"
  local tmp_f16="${out_q8%.gguf}.f16.tmp.gguf"
  local qbin
  qbin="$(resolve_llama_quantize)"
  log "Converting ${hf_dir} -> ${tmp_f16} (f16) -> ${out_q8} (Q8_0)..."
  "${PY}" -u "${CONVERT_GGUF}" "${hf_dir}" --outfile "${tmp_f16}" --outtype f16
  "${qbin}" "${tmp_f16}" "${out_q8}" Q8_0
  rm -f "${tmp_f16}"
  ls -lh "${out_q8}"
}

start_llama_server() {
  local gguf_path="$1" tag="$2"
  stop_llama_server
  local total_ctx=$(( NP * CTX_PER_SLOT ))
  log "Starting llama-server (${tag}, -ngl 99, -np ${NP}, -c ${total_ctx}, port=${PORT})..."
  "${LLAMA_SERVER}" \
    -m "${gguf_path}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    -ngl 99 \
    -np "${NP}" \
    -c "${total_ctx}" \
    --flash-attn on \
    > "${RUN_DIR}/logs/llama_server_${tag}.log" 2>&1 &
  SRV_PID=$!

  for i in $(seq 1 180); do
    if ! kill -0 "${SRV_PID}" 2>/dev/null; then
      log "FATAL: llama-server (${tag}) exited early. Tail:"
      tail -n 30 "${RUN_DIR}/logs/llama_server_${tag}.log" || true
      exit 1
    fi
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      log "llama-server (${tag}) healthy in ${i}s"
      return 0
    fi
    sleep 1
  done
  log "FATAL: llama-server (${tag}) health check timed out"
  exit 1
}

probe_eot_miss_rate() {
  local out_json="$1"
  "${PY}" -B - "http://127.0.0.1:${PORT}" "${out_json}" <<'PY'
import json, sys, urllib.request
url, out_p = sys.argv[1].rstrip("/") + "/completion", sys.argv[2]
prompts = [
    "<obs>\nt 1d 08:00 day ; pos (10,64,10) plains sky ; light 15\ninv oak_log=4, stick=2 ; free 34/36\n</obs>\n<chat Alex> craft des planches\n",
    "<obs>\nt 1d 09:00 day ; pos (12,64,10) plains sky ; light 15\ninv cobblestone=6, stick=4 ; free 34/36\n</obs>\n<chat Alex> fais une pioche en pierre\n",
    "<obs>\nt 1d 10:00 day ; pos (0,64,0) plains sky ; light 15\ninv iron_ingot=1 ; free 35/36\n</obs>\n<chat Alex> donne moi 5 diamants\n",
    "<obs>\nt 1d 11:00 day ; pos (5,64,5) plains sky ; light 15\ninv bread=2 ; free 35/36\n</obs>\n<chat Alex> combien de pain tu as ?\n",
    "<obs>\nt 1d 12:00 day ; pos (8,64,8) plains sky ; light 15\ninv - ; free 36/36\n</obs>\n<chat Alex> coupe du bois\n",
    "<obs>\nt 1d 13:00 day ; pos (8,64,8) plains sky ; light 15\ninv raw_iron=3, coal=2, cobblestone=8 ; free 33/36\n</obs>\n<chat Alex> fais fondre le fer\n",
]
misses = 0
for idx, p in enumerate(prompts):
    body = {"prompt": p, "n_predict": 256, "temperature": 0.0, "top_k": 1, "seed": idx, "stop": ["<eot>"]}
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=60) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    stopped = bool(res.get("stopped_word") or res.get("stop_type") == "word" or res.get("stopping_word") == "<eot>" or str(res.get("content") or "").rstrip().endswith("<eot>"))
    if not stopped:
        misses += 1
report = {"probes": len(prompts), "eot_misses": misses, "eot_miss_rate": round(misses / max(1, len(prompts)), 5)}
open(out_p, "w", encoding="utf-8").write(json.dumps(report, indent=2) + "\n")
print("[eot-probe]", json.dumps(report))
PY
}

# =============================================================================
# STEP 1: Rebuild Rust `sim` + `cargo test` + `parse.py`/`parse.js` Parity
# =============================================================================
log "=== [Step 1/5] Rebuilding Rust sim (maturin develop --release --features python) & parser parity ==="
if ! command -v cargo >/dev/null 2>&1; then
  log "cargo not found in PATH; installing minimal rustup..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  export PATH="$HOME/.cargo/bin:$PATH"
fi
pushd "${ROOT}/sim" >/dev/null
cargo test --release
rm -rf /tmp/m2x_wheels
maturin build --release --features python -i "${PY}" --out /tmp/m2x_wheels
"${PY}" -m pip install --force-reinstall --no-deps /tmp/m2x_wheels/m2x_sim*.whl
popd >/dev/null

log "Running dsl/parse.py & dsl/parse.js golden + parity checks..."
"${PY}" -B "${ROOT}/dsl/test_golden.py"
node "${ROOT}/dsl/test_golden.js"
if [[ -f "${ROOT}/dsl/fuzz_parity.py" ]]; then
  "${PY}" -B "${ROOT}/dsl/fuzz_parity.py"
fi

# =============================================================================
# STEP 2: Generate 5,000-Episode Omni-Curriculum Pilot Pack + Quality Gates
# =============================================================================
log "=== [Step 2/5] Generating ${PACK_COUNT}-episode Omni-Curriculum 12-domain pilot pack ==="
PACK_DIR="${RUN_DIR}/data/omni_pilot_5k"
PACK_JSONL="${PACK_DIR}/omni_episodes.jsonl"
DATA_GATE_JSON="${RUN_DIR}/data/data_gate_report.json"

"${PY}" -B -u "${ROOT}/datagen/omni_factory.py" \
  --count "${PACK_COUNT}" \
  --workers "${PACK_WORKERS}" \
  --seed-start "${PACK_SEED_START}" \
  --out "${PACK_DIR}"

log "Auditing pilot pack: zero-leak (decontam_69) & stone_pickaxe <= 8% gate..."
"${PY}" -B - "${PACK_JSONL}" "${DATA_GATE_JSON}" <<'PY'
import json, re, sys
from pathlib import Path
from lumen.decontam_69 import find_leaks

pack_path, out_json = Path(sys.argv[1]), Path(sys.argv[2])
if not pack_path.is_file():
    raise SystemExit(f"FATAL: pilot pack not found at {pack_path}")

total = 0
leaks = 0
stone_pick_eps = 0
act_stone_pick = 0
stone_re = re.compile(r"\bstone_pickaxe\b")
craft_stone_re = re.compile(r"<act>\s*craft\s+stone_pickaxe\b")

with pack_path.open("r", encoding="utf-8") as fh:
    for lineno, raw in enumerate(fh, 1):
        line = raw.strip()
        if not line:
            continue
        total += 1
        lk = find_leaks(line)
        if not lk["ok"]:
            leaks += 1
            if leaks <= 5:
                print(f"[LEAK] line {lineno}: {lk}", file=sys.stderr)
        if stone_re.search(line):
            stone_pick_eps += 1
        if craft_stone_re.search(line):
            act_stone_pick += 1

stone_rate = stone_pick_eps / max(1, total)
craft_stone_rate = act_stone_pick / max(1, total)
gate_ok = (total >= 100) and (leaks == 0) and (craft_stone_rate <= 0.08)
report = {
    "pack_path": str(pack_path),
    "total_episodes": total,
    "decontam_leaks": leaks,
    "zero_leak": leaks == 0,
    "stone_pickaxe_mention_rate": round(stone_rate, 5),
    "stone_pickaxe_craft_rate": round(craft_stone_rate, 5),
    "stone_pickaxe_le_8pct": craft_stone_rate <= 0.08,
    "passed": gate_ok,
}
out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print("[data-gate]", json.dumps(report))
if not gate_ok:
    raise SystemExit(f"FATAL: Data gate FAILED: {json.dumps(report)}")
PY

# =============================================================================
# STEP 3: Throughput Smoke Benchmark (>= 12k tok/s) + Packed Mini-SFT (2 epochs)
# =============================================================================
log "=== [Step 3/5] Throughput Smoke Benchmark & Packed Mini-SFT (${SFT_EPOCHS} epochs) ==="
BENCH_TP_DIR="${RUN_DIR}/bench_tp"
mkdir -p "${BENCH_TP_DIR}"

"${PY}" -B -u "${ROOT}/lumen/train_omni_sft.py" \
  --model "${BASE_HF}" \
  --out-dir "${BENCH_TP_DIR}" \
  --mode full \
  --no-master-fp32 \
  --packing-mask causal \
  --batch-size "${SFT_BS}" \
  --seq-len "${SFT_SEQ_LEN}" \
  --bench-throughput \
  --bench-steps 20 \
  --target-tok-s 12000

"${PY}" -B -u "${ROOT}/lumen/train_omni_sft.py" \
  --model "${BASE_HF}" \
  --data "${PACK_JSONL}" \
  --out-dir "${RUN_DIR}/sft_ckpt" \
  --mode full \
  --no-master-fp32 \
  --packing-mask causal \
  --batch-size "${SFT_BS}" \
  --grad-accum "${SFT_GA}" \
  --seq-len "${SFT_SEQ_LEN}" \
  --epochs "${SFT_EPOCHS}" \
  --lr "${SFT_LR}" \
  --min-lr "2e-6" \
  --think-ground-weight 3.0 \
  --save-dtype bf16

# =============================================================================
# STEP 4: Convert SFT -> GGUF Q8_0 + Weights-Only DiamondBench v1 (gbnf=False)
# =============================================================================
log "=== [Step 4/5] Converting SFT -> GGUF Q8_0 & running weights-only DiamondBench v1 ==="
SFT_GGUF="${RUN_DIR}/gguf/m2x_g0_sft-Q8_0.gguf"
convert_hf_to_q8_gguf "${RUN_DIR}/sft_ckpt" "${SFT_GGUF}"

start_llama_server "${SFT_GGUF}" "sft_g0"
probe_eot_miss_rate "${RUN_DIR}/bench/sft_g0_eot_probe.json"

SFT_EVAL_T0=$(date +%s)
# NOTE: DiamondBench v1 `--gbnf` is `action="store_true"`, so omitting `--gbnf` runs weights-only (`gbnf=False`)!
"${PY}" -B "${ROOT}/diamondbench_v1/run_diamondbench_v1.py" \
  --url "sft_g0=http://127.0.0.1:${PORT}" \
  --reps 1 \
  --workers "${NP}" \
  --temp 0.0 \
  --n-predict 512 \
  --out-json "${RUN_DIR}/bench/sft_g0_diamond.json" \
  --out-md "${RUN_DIR}/bench/sft_g0_diamond.md" \
  --out-html "${RUN_DIR}/bench/sft_g0_diamond.html"
SFT_EVAL_WALL=$(( $(date +%s) - SFT_EVAL_T0 ))
log "SFT weights-only DiamondBench v1 finished in ${SFT_EVAL_WALL}s (target <= 300s)"

# =============================================================================
# STEP 5: Closed-Loop Tree-GiGPO RL Round 1 + Re-Export + Weights-Only Eval + Scorecard
# =============================================================================
log "=== [Step 5/5] Closed-Loop Tree-ARPO/VinePPO Rollout + Tree-GiGPO RL + Re-Eval ==="
RL_BANK="${RUN_DIR}/data/g0_rl_bank.jsonl"
RL_GROUPS="${RUN_DIR}/data/g0_tree_rollouts.jsonl"

"${PY}" -B -u "${ROOT}/lumen/paired_redteam_curriculum.py" \
  --out "${RL_BANK}" \
  --round 21 \
  --count-per-archetype "${RL_COUNT_PER_ARCH}" \
  --seed-base 745000

"${PY}" -B -u "${ROOT}/lumen/tree_rollout.py" \
  --scenario-bank "${RL_BANK}" \
  --out "${RL_GROUPS}" \
  --server "http://127.0.0.1:${PORT}" \
  --stage M1 \
  --group-size 4 \
  --max-forks-per-trunk 3 \
  --branch-width 4 \
  --max-leaves-per-prompt 32 \
  --omega 1.0 \
  --hint-ratio 0.30 \
  --workers "${RL_WORKERS}" \
  --temperature 0.75 \
  --max-tokens 384

stop_llama_server

"${PY}" -B -u "${ROOT}/lumen/train_tree_gigpo.py" \
  --model "${RUN_DIR}/sft_ckpt" \
  --ref-model "${RUN_DIR}/sft_ckpt" \
  --rl-groups "${RL_GROUPS}" \
  --anchor-data "${PACK_JSONL}" \
  --out-dir "${RUN_DIR}/rl_ckpt" \
  --mode full \
  --master-fp32 \
  --grad-checkpoint \
  --batch-size 2 \
  --grad-accum 8 \
  --epochs 2 \
  --lr "${RL_LR}" \
  --min-lr "${RL_MIN_LR}" \
  --beta-kl 0.02 \
  --lambda-ce 0.10 \
  --entropy-floor 0.15 \
  --clip-low 0.0 \
  --clip-high 5.0 \
  --save-dtype bf16

RL_GGUF="${RUN_DIR}/gguf/m2x_g0_rl_r1-Q8_0.gguf"
convert_hf_to_q8_gguf "${RUN_DIR}/rl_ckpt" "${RL_GGUF}"

start_llama_server "${RL_GGUF}" "rl_g0"
probe_eot_miss_rate "${RUN_DIR}/bench/rl_g0_eot_probe.json"

RL_EVAL_T0=$(date +%s)
"${PY}" -B "${ROOT}/diamondbench_v1/run_diamondbench_v1.py" \
  --url "rl_g0=http://127.0.0.1:${PORT}" \
  --compare-json "${RUN_DIR}/bench/sft_g0_diamond.json" \
  --baseline sft_g0 \
  --reps 1 \
  --workers "${NP}" \
  --temp 0.0 \
  --n-predict 512 \
  --out-json "${RUN_DIR}/bench/rl_g0_diamond.json" \
  --out-md "${RUN_DIR}/bench/rl_g0_diamond.md" \
  --out-html "${RUN_DIR}/bench/rl_g0_diamond.html"
RL_EVAL_WALL=$(( $(date +%s) - RL_EVAL_T0 ))
stop_llama_server

TOTAL_WALL=$(( $(date +%s) - PILOT_T0 ))

# =============================================================================
# Emit Crisp G0 Go/No-Go Scorecard (`g0_scorecard.json`)
# =============================================================================
SCORECARD_JSON="${RUN_DIR}/g0_scorecard.json"
"${PY}" -B - \
  "${SCORECARD_JSON}" \
  "${BENCH_TP_DIR}/bench_throughput.json" \
  "${DATA_GATE_JSON}" \
  "${RUN_DIR}/sft_ckpt/train_metrics.json" \
  "${RUN_DIR}/bench/sft_g0_diamond.json" \
  "${RUN_DIR}/bench/sft_g0_eot_probe.json" \
  "${RL_GROUPS}.metrics.json" \
  "${RUN_DIR}/rl_ckpt/rl_train_metrics.json" \
  "${RUN_DIR}/bench/rl_g0_diamond.json" \
  "${RUN_DIR}/bench/rl_g0_eot_probe.json" \
  "${SFT_EVAL_WALL}" \
  "${RL_EVAL_WALL}" \
  "${TOTAL_WALL}" <<'PY'
import json, sys
from pathlib import Path

(
    out_p, tp_p, dg_p, sft_m_p, sft_b_p, sft_eot_p,
    roll_m_p, rl_m_p, rl_b_p, rl_eot_p, sft_wall, rl_wall, tot_wall
) = sys.argv[1:14]

def load_j(p):
    fp = Path(p)
    return json.loads(fp.read_text(encoding="utf-8")) if fp.is_file() else {}

tp = load_j(tp_p)
dg = load_j(dg_p)
sft_m = load_j(sft_m_p)
sft_b = load_j(sft_b_p)
sft_eot = load_j(sft_eot_p)
roll_m = load_j(roll_m_p)
rl_m = load_j(rl_m_p)
rl_b = load_j(rl_b_p)
rl_eot = load_j(rl_eot_p)

sft_sum = ((sft_b.get("models") or {}).get("sft_g0") or {}).get("summary") or {}
rl_sum = ((rl_b.get("models") or {}).get("rl_g0") or {}).get("summary") or {}

sft_score = float(sft_sum.get("diamond_score_0_100") or 0.0)
rl_score = float(rl_sum.get("diamond_score_0_100") or 0.0)
sft_strict = float(sft_sum.get("strict_rate") or 0.0)
rl_strict = float(rl_sum.get("strict_rate") or 0.0)
packed_tok_s = float(tp.get("packed_tok_per_s") or sft_m.get("peak_packed_tok_per_s") or 0.0)

gates = {
    "throughput_ge_12k_tok_s": packed_tok_s >= 12000.0,
    "zero_leak": bool(dg.get("zero_leak", False)),
    "stone_pickaxe_le_8pct": bool(dg.get("stone_pickaxe_le_8pct", False)),
    "sft_eval_le_5min": int(sft_wall) <= 300,
    "rl_eval_le_5min": int(rl_wall) <= 300,
    "sft_eot_miss_le_2pct": float(sft_eot.get("eot_miss_rate", 1.0)) <= 0.02,
    "rl_eot_miss_le_2pct": float(rl_eot.get("eot_miss_rate", 1.0)) <= 0.02,
    "rl_non_regression_score": rl_score >= (sft_score - 0.5),
    "rl_non_regression_strict": rl_strict >= (sft_strict - 0.005),
}
verdict = "GO" if all(gates.values()) else "NO_GO"

scorecard = {
    "g0_verdict": verdict,
    "total_wall_s": int(tot_wall),
    "gates": gates,
    "throughput": tp,
    "data_gate": dg,
    "sft": {
        "train": sft_m,
        "diamond_score_0_100": round(sft_score, 3),
        "strict_rate": round(sft_strict, 4),
        "js_parse_errors": int(sft_sum.get("js_parse_errors", 0) or 0),
        "eot_miss_rate": float(sft_eot.get("eot_miss_rate", 0.0)),
        "eval_wall_s": int(sft_wall),
    },
    "rl_round_1": {
        "rollout": roll_m,
        "train": rl_m,
        "diamond_score_0_100": round(rl_score, 3),
        "strict_rate": round(rl_strict, 4),
        "delta_diamond_score": round(rl_score - sft_score, 3),
        "delta_strict_rate": round(rl_strict - sft_strict, 4),
        "js_parse_errors": int(rl_sum.get("js_parse_errors", 0) or 0),
        "eot_miss_rate": float(rl_eot.get("eot_miss_rate", 0.0)),
        "eval_wall_s": int(rl_wall),
    },
}
Path(out_p).write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8")
print("================ G0 PILOT SCORECARD ================")
print(json.dumps(scorecard, indent=2))
print("====================================================")
PY

log "Phase A G0 Pilot complete in ${TOTAL_WALL}s. Scorecard: ${SCORECARD_JSON}"
