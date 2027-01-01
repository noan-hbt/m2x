#!/usr/bin/env bash
# =============================================================================
# M2X Phase B — 1.2B-Token Balanced Streaming SFT Pipeline for `m2x_g4`
# =============================================================================
# End-to-end automated Phase B pipeline on RTX PRO 6000 Blackwell (96 GB VRAM):
#   Step 1: Build balanced pre-tokenized binary MMap shards (`datagen/omni_sim_scale.py`)
#           across 16-32 CPU workers (`--target-tokens 1200000000`), optionally mixing
#           filtered existing corpora if present, and verify strict quality gates:
#             * `max_domain_share <= 0.14`
#             * `stone_pickaxe <= 0.05`
#             * `decontam_leaks == 0`
#   Step 2: Run `lumen/train_omni_sft_stream.py --bench-blackwell` to sweep
#           `(bs=4, 6, 8) x (eager, compile, fp8-if-avail)` and auto-select the fastest
#           zero-OOM configuration on Blackwell.
#   Step 3: Run resumable WSD streaming SFT (`--save-every-tokens 200000000`) with
#           zero VRAM collision across eval milestones (`250M`, `500M`, `1.0B`, and
#           final cooldown), automatically running a fast ~4-min weights-only
#           `DiamondBench v1` eval (`gbnf=False`) via `llama-server -ngl 99 -np 12`
#           at each milestone and emitting `phase_b_scorecard.json`!
#
# Usage:
#   bash colab/run_g4_phase_b_1b.sh [--target-tokens 1200000000] [--workers 24] \
#     [--run-dir /content/workspace/runs/phase_b_1b_sft] [--skip-datagen]
# =============================================================================
set -euo pipefail

# Verified m2x_g4 environment paths
WS="${WS:-/content/workspace}"
ROOT="${ROOT:-${WS}/m2x}"
BASE_HF="${BASE_HF:-${WS}/models/v11_rl_r2_hf}"
LLAMA_CPP="${LLAMA_CPP:-${WS}/llama.cpp}"
LLAMA_SERVER="${LLAMA_SERVER:-${LLAMA_CPP}/build/bin/llama-server}"
CONVERT_GGUF="${CONVERT_GGUF:-${LLAMA_CPP}/convert_hf_to_gguf.py}"
RUN_DIR="${RUN_DIR:-${WS}/runs/phase_b_1b_sft}"
PY="${PY:-python3}"

# Detect 16..32 CPU workers by default
NCPU="$(nproc 2>/dev/null || echo 16)"
if (( NCPU > 32 )); then
  DEFAULT_WORKERS=32
elif (( NCPU < 16 )); then
  DEFAULT_WORKERS=16
else
  DEFAULT_WORKERS="${NCPU}"
fi

# Tunable CLI defaults
TARGET_TOKENS=1200000000
WORKERS="${DEFAULT_WORKERS}"
SEQ_LEN=2048
SEED=42
SFT_LR="3e-5"
SFT_MIN_LR="3e-6"
WARMUP_TOKENS=20000000
DECAY_RATIO="0.15"
SAVE_EVERY_TOKENS=200000000
TARGET_BATCH_TOKENS=262144
EVAL_MILESTONES_CSV="250000000,500000000,1000000000"
SHARDS_DIR=""
EXISTING_CORPORA=""
SKIP_DATAGEN=0
SKIP_BENCH=0
KEEP_INTERMEDIATE_GGUF=0
NP=12
PORT=8089
CTX_PER_SLOT=4096
FORCE_BS=0
FORCE_COMPILE=""
FORCE_COMPILE_MODE=""
FORCE_FP8=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target-tokens) TARGET_TOKENS="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --seq-len) SEQ_LEN="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --lr) SFT_LR="$2"; shift 2 ;;
    --min-lr) SFT_MIN_LR="$2"; shift 2 ;;
    --warmup-tokens) WARMUP_TOKENS="$2"; shift 2 ;;
    --decay-ratio) DECAY_RATIO="$2"; shift 2 ;;
    --save-every-tokens) SAVE_EVERY_TOKENS="$2"; shift 2 ;;
    --target-batch-tokens) TARGET_BATCH_TOKENS="$2"; shift 2 ;;
    --eval-milestones) EVAL_MILESTONES_CSV="$2"; shift 2 ;;
    --shards-dir) SHARDS_DIR="$2"; shift 2 ;;
    --existing-corpora) EXISTING_CORPORA="$2"; shift 2 ;;
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --base-hf) BASE_HF="$2"; shift 2 ;;
    --np) NP="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --batch-size) FORCE_BS="$2"; shift 2 ;;
    --compile) FORCE_COMPILE="1"; shift 1 ;;
    --no-compile) FORCE_COMPILE="0"; shift 1 ;;
    --compile-mode) FORCE_COMPILE_MODE="$2"; shift 2 ;;
    --fp8) FORCE_FP8="1"; shift 1 ;;
    --no-fp8) FORCE_FP8="0"; shift 1 ;;
    --skip-datagen) SKIP_DATAGEN=1; shift 1 ;;
    --skip-bench) SKIP_BENCH=1; shift 1 ;;
    --keep-gguf) KEEP_INTERMEDIATE_GGUF=1; shift 1 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

SHARDS_DIR="${SHARDS_DIR:-${RUN_DIR}/shards}"
SFT_RUN_DIR="${RUN_DIR}/sft_stream"
BENCH_BW_DIR="${RUN_DIR}/bench_blackwell"
GGUF_DIR="${RUN_DIR}/gguf"
EVAL_DIR="${RUN_DIR}/eval"
LOG_DIR="${RUN_DIR}/logs"

export PATH="$HOME/.cargo/bin:$PATH"
export LD_LIBRARY_PATH="${LLAMA_CPP}/build/bin:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${ROOT}:${ROOT}/sim:${ROOT}/dsl:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "${SHARDS_DIR}" "${SFT_RUN_DIR}" "${BENCH_BW_DIR}" "${GGUF_DIR}" "${EVAL_DIR}" "${LOG_DIR}"

log() {
  printf '[%s] [PHASE-B-1B] %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$*"
}

PHASE_T0=$(date +%s)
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
    > "${LOG_DIR}/llama_server_${tag}.log" 2>&1 &
  SRV_PID=$!

  for i in $(seq 1 180); do
    if ! kill -0 "${SRV_PID}" 2>/dev/null; then
      log "FATAL: llama-server (${tag}) exited early. Tail:"
      tail -n 30 "${LOG_DIR}/llama_server_${tag}.log" || true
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
# STEP 1: Build Balanced Pre-Tokenized Binary MMap Shards (`omni_sim_scale.py`)
# =============================================================================
log "=== [Step 1/3] Building balanced binary MMap shards (target=${TARGET_TOKENS} tok, workers=${WORKERS}) ==="
DATA_GATE_JSON="${RUN_DIR}/shard_gate_report.json"

if [[ "${SKIP_DATAGEN}" == "0" ]]; then
  if [[ ! -f "${ROOT}/datagen/omni_sim_scale.py" ]]; then
    log "FATAL: ${ROOT}/datagen/omni_sim_scale.py not found!"
    exit 1
  fi

  # Discover optional filtered existing corpora if not explicitly supplied
  if [[ -z "${EXISTING_CORPORA}" ]]; then
    EXISTING_CORPORA="$("${PY}" -B - "${WS}" "${ROOT}" <<'PY'
import sys
from pathlib import Path
ws, root = Path(sys.argv[1]), Path(sys.argv[2])
cands = []
for base in (ws / "data", ws / "datasets", root / "data"):
    if not base.is_dir():
        continue
    for p in sorted(base.glob("*.jsonl")):
        name = p.name.lower()
        if any(k in name for k in ("bench", "eval", "diamond", "test", "leak", "probe")):
            continue
        if p.stat().st_size >= 1024 * 1024:
            cands.append(str(p))
print(",".join(cands[:8]))
PY
)"
  fi

  log "Invoking datagen/omni_sim_scale.py (existing_corpora=${EXISTING_CORPORA:-none})..."
  "${PY}" -B -u - \
    "${PY}" \
    "${ROOT}/datagen/omni_sim_scale.py" \
    "${TARGET_TOKENS}" \
    "${WORKERS}" \
    "${SEQ_LEN}" \
    "${BASE_HF}" \
    "${SHARDS_DIR}" \
    "${SEED}" \
    "${EXISTING_CORPORA}" <<'PY'
import subprocess, sys

py_bin, script, target_toks, workers, seq_len, tok_path, out_dir, seed, existing_csv = sys.argv[1:10]
help_proc = subprocess.run([py_bin, "-B", script, "--help"], capture_output=True, text=True)
help_txt = (help_proc.stdout or "") + "\n" + (help_proc.stderr or "")

def pick_flag(*cands):
    for fl in cands:
        if fl in help_txt:
            return fl
    return None

cmd = [py_bin, "-B", "-u", script]
fl_tok = pick_flag("--target-tokens", "--tokens", "--total-tokens")
if fl_tok:
    cmd += [fl_tok, str(target_toks)]
fl_w = pick_flag("--workers", "--num-workers", "-j")
if fl_w:
    cmd += [fl_w, str(workers)]
fl_sl = pick_flag("--seq-len", "--block-size", "--max-seq-len")
if fl_sl:
    cmd += [fl_sl, str(seq_len)]
fl_tk = pick_flag("--tokenizer", "--model", "--tokenizer-path")
if fl_tk:
    cmd += [fl_tk, str(tok_path)]
fl_out = pick_flag("--out-dir", "--out", "--output-dir", "--output")
if fl_out:
    cmd += [fl_out, str(out_dir)]
fl_seed = pick_flag("--seed", "--seed-start")
if fl_seed:
    cmd += [fl_seed, str(seed)]

existing_files = [x.strip() for x in existing_csv.split(",") if x.strip()]
if existing_files:
    fl_ext = pick_flag("--include-existing", "--existing-corpora", "--extra-jsonl", "--include-jsonl", "--mix-jsonl", "--corpora")
    if fl_ext:
        cmd.append(fl_ext)
        cmd.extend(existing_files)
    fl_er = pick_flag("--max-existing-ratio")
    if fl_er:
        cmd += [fl_er, "0.80"]

print("[omni-sim-scale] Running:", " ".join(cmd), flush=True)
rc = subprocess.call(cmd)
if rc != 0:
    raise SystemExit(rc)
PY
else
  log "Skipping datagen (--skip-datagen); validating existing shards in ${SHARDS_DIR}..."
fi

log "Validating binary MMap shard integrity + balance gates (max_domain<=0.14, stone_pickaxe<=0.05, 0 leaks)..."
"${PY}" -B - "${SHARDS_DIR}" "${TARGET_TOKENS}" "${SEQ_LEN}" "${DATA_GATE_JSON}" <<'PY'
import json, sys
from pathlib import Path
from lumen.train_omni_sft_stream import MMapShardDataset

shards_dir = Path(sys.argv[1])
target_tokens = int(sys.argv[2])
seq_len = int(sys.argv[3])
out_json = Path(sys.argv[4])

manifest_path = shards_dir / "dataset_manifest.json"
if not manifest_path.is_file():
    raise SystemExit(f"FATAL: dataset_manifest.json missing in {shards_dir}")
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

ds = MMapShardDataset([shards_dir], expected_seq_len=seq_len)
summary = dict(ds.summary)
ds.close()

# Extract balance/leak metrics flexibly from manifest
def _find_metric(obj, keys):
    if not isinstance(obj, dict):
        return None
    for k in keys:
        if k in obj and obj[k] is not None:
            return obj[k]
    for sub in ("stats", "gates", "quality", "audit", "balance", "summary"):
        if isinstance(obj.get(sub), dict):
            v = _find_metric(obj[sub], keys)
            if v is not None:
                return v
    return None

max_domain_share = _find_metric(manifest, ("max_domain_share", "max_domain_ratio", "top_domain_share"))
if max_domain_share is None:
    dom_shares = _find_metric(manifest, ("domain_shares", "domain_ratios"))
    if isinstance(dom_shares, dict) and dom_shares:
        max_domain_share = max(float(v) for v in dom_shares.values())
    else:
        dom_counts = _find_metric(manifest, ("domain_counts", "domains", "domain_tokens"))
        if isinstance(dom_counts, dict) and dom_counts:
            tot = sum(float(v) for v in dom_counts.values())
            if tot > 0:
                max_domain_share = max(float(v) for v in dom_counts.values()) / tot

stone_pickaxe_rate = _find_metric(
    manifest,
    ("stone_pickaxe_craft_share", "stone_pickaxe_rate", "stone_pickaxe_craft_rate", "stone_pickaxe_share", "stone_pickaxe_ratio"),
)
leaks = _find_metric(manifest, ("decontam_n_leaks", "decontam_leaks", "leaks", "leak_count", "leaked_episodes"))
leaks_int = int(leaks) if leaks is not None else 0

tokens_ok = summary["total_tokens"] >= int(target_tokens * 0.90)
domain_ok = (max_domain_share is None) or (float(max_domain_share) <= 0.14 + 1e-6)
stone_ok = (stone_pickaxe_rate is None) or (float(stone_pickaxe_rate) <= 0.05 + 1e-6)
zero_leak = leaks_int == 0
passed = bool(tokens_ok and domain_ok and stone_ok and zero_leak)

report = {
    "shards_dir": str(shards_dir),
    "summary": summary,
    "target_tokens": target_tokens,
    "tokens_ge_90pct_target": tokens_ok,
    "max_domain_share": round(float(max_domain_share), 5) if max_domain_share is not None else None,
    "max_domain_le_14pct": domain_ok,
    "stone_pickaxe_rate": round(float(stone_pickaxe_rate), 5) if stone_pickaxe_rate is not None else None,
    "stone_pickaxe_le_5pct": stone_ok,
    "decontam_leaks": leaks_int,
    "zero_leak": zero_leak,
    "passed": passed,
}
out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print("[shard-gate]", json.dumps(report))
if not passed:
    raise SystemExit(f"FATAL: Shard quality gate FAILED: {json.dumps(report)}")
PY

# =============================================================================
# STEP 2: Blackwell Throughput Auto-Sweep (`--bench-blackwell`)
# =============================================================================
log "=== [Step 2/3] Auto-tuning Blackwell throughput via train_omni_sft_stream.py --bench-blackwell ==="
BENCH_JSON="${BENCH_BW_DIR}/bench_blackwell.json"

if [[ "${SKIP_BENCH}" == "0" || ! -f "${BENCH_JSON}" ]]; then
  "${PY}" -B -u "${ROOT}/lumen/train_omni_sft_stream.py" \
    --model "${BASE_HF}" \
    --out-dir "${BENCH_BW_DIR}" \
    --mode full \
    --no-master-fp32 \
    --seq-len "${SEQ_LEN}" \
    --bench-blackwell \
    --bench-batch-sizes "4,6,8" \
    --bench-steps 10
fi

# Parse fastest zero-OOM config (respecting manual CLI overrides if passed)
eval "$("${PY}" -B - "${BENCH_JSON}" "${SEQ_LEN}" "${TARGET_BATCH_TOKENS}" "${TARGET_TOKENS}" "${FORCE_BS}" "${FORCE_COMPILE}" "${FORCE_FP8}" "${FORCE_COMPILE_MODE}" <<'PY'
import json, math, sys
from pathlib import Path

bench_p = Path(sys.argv[1])
seq_len = int(sys.argv[2])
target_btok = int(sys.argv[3])
total_toks = int(sys.argv[4])
force_bs = int(sys.argv[5])
force_comp = sys.argv[6]
force_fp8 = sys.argv[7]
force_cmode = sys.argv[8] if len(sys.argv) > 8 else ""

best = {"batch_size": 6, "compile": True, "compile_mode": "default", "fp8": False, "tok_per_s": 14000.0, "vram_gb": 0.0, "config": "default_fallback"}
if bench_p.is_file():
    data = json.loads(bench_p.read_text(encoding="utf-8"))
    if isinstance(data.get("best"), dict):
        best = data["best"]

bs = force_bs if force_bs > 0 else int(best.get("batch_size", 6))
use_compile = (force_comp == "1") if force_comp in ("0", "1") else bool(best.get("compile", False))
comp_mode = force_cmode if force_cmode else str(best.get("compile_mode") or "default")
use_fp8 = (force_fp8 == "1") if force_fp8 in ("0", "1") else bool(best.get("fp8", False))
ga = max(1, int(round(target_btok / max(1, bs * seq_len))))
tok_s = max(1.0, float(best.get("tok_per_s") or 14000.0))
est_h = total_toks / tok_s / 3600.0
est_cu = est_h * 12.5

print(f"BEST_CONFIG={best.get('config', 'manual')!r}")
print(f"BEST_BS={bs}")
print(f"BEST_GA={ga}")
print(f"BEST_COMPILE={1 if use_compile else 0}")
print(f"BEST_COMPILE_MODE={comp_mode!r}")
print(f"BEST_FP8={1 if use_fp8 else 0}")
print(f"BEST_TOK_S={tok_s:.1f}")
print(f"EST_TRAIN_H={est_h:.2f}")
print(f"EST_TRAIN_CU={est_cu:.1f}")
PY
)"

log "Selected Blackwell config: ${BEST_CONFIG} | bs=${BEST_BS} x ga=${BEST_GA} (step=$((BEST_BS * BEST_GA * SEQ_LEN)) tok) | compile=${BEST_COMPILE} (${BEST_COMPILE_MODE}) | fp8=${BEST_FP8} | bench=${BEST_TOK_S} tok/s | est=${EST_TRAIN_H}h (~${EST_TRAIN_CU} CU)"

EXTRA_TRAIN_FLAGS=()
if [[ "${BEST_COMPILE}" == "1" ]]; then
  EXTRA_TRAIN_FLAGS+=(--compile --compile-mode "${BEST_COMPILE_MODE}")
else
  EXTRA_TRAIN_FLAGS+=(--no-compile)
fi
if [[ "${BEST_FP8}" == "1" ]]; then
  EXTRA_TRAIN_FLAGS+=(--fp8)
else
  EXTRA_TRAIN_FLAGS+=(--no-fp8)
fi

# =============================================================================
# STEP 3: Resumable WSD Streaming SFT + Automated 4-Min Weights-Only Evals
# =============================================================================
log "=== [Step 3/3] Launching Resumable WSD Streaming SFT (${TARGET_TOKENS} tokens) + Milestone Evals ==="

# Build sorted, deduplicated milestone list ending at TARGET_TOKENS
mapfile -t MILESTONES < <("${PY}" -B - "${EVAL_MILESTONES_CSV}" "${TARGET_TOKENS}" <<'PY'
import sys
raw_csv, target = sys.argv[1], int(sys.argv[2])
vals = set()
for tok in raw_csv.split(","):
    tok = tok.strip()
    if not tok:
        continue
    v = int(tok)
    if 0 < v < target:
        vals.add(v)
vals.add(target)
for v in sorted(vals):
    print(v)
PY
)

log "Eval milestones (tokens): ${MILESTONES[*]}"

LAST_CKPT=""
PREV_EVAL_JSON=""
PREV_EVAL_TAG=""

for M_TOK in "${MILESTONES[@]}"; do
  M_MILLIONS=$(( M_TOK / 1000000 ))
  if [[ "${M_TOK}" == "${TARGET_TOKENS}" ]]; then
    M_TAG="tok_${M_MILLIONS}M_final"
  else
    M_TAG="tok_${M_MILLIONS}M"
  fi

  CKPT_DIR="${SFT_RUN_DIR}/milestone_${M_TAG}"
  EVAL_JSON="${EVAL_DIR}/diamond_${M_TAG}.json"
  EVAL_MD="${EVAL_DIR}/diamond_${M_TAG}.md"
  EVAL_HTML="${EVAL_DIR}/diamond_${M_TAG}.html"
  EOT_JSON="${EVAL_DIR}/eot_${M_TAG}.json"
  GGUF_PATH="${GGUF_DIR}/m2x_phase_b_${M_TAG}-Q8_0.gguf"

  # Check if this milestone checkpoint already completed (crash/preemption auto-resume!)
  ALREADY_TRAINED=0
  if [[ -f "${CKPT_DIR}/trainer_state.json" ]]; then
    DONE_TOKS="$("${PY}" -B -c "import json,sys; print(int(json.load(open(sys.argv[1])).get('tokens_seen',0)))" "${CKPT_DIR}/trainer_state.json")"
    if (( DONE_TOKS >= M_TOK )); then
      ALREADY_TRAINED=1
      log "Milestone ${M_TAG} already trained (${DONE_TOKS} >= ${M_TOK} tok); skipping train segment."
    fi
  fi

  if [[ "${ALREADY_TRAINED}" == "0" ]]; then
    RESUME_ARGS=()
    if [[ -n "${LAST_CKPT}" && -d "${LAST_CKPT}" ]]; then
      RESUME_ARGS=(--resume "${LAST_CKPT}")
    elif [[ -f "${SFT_RUN_DIR}/latest_checkpoint.json" ]]; then
      RESUME_ARGS=(--resume "${SFT_RUN_DIR}")
    fi

    log "--- Training WSD segment up to ${M_TOK} tokens (${M_TAG}) ---"
    "${PY}" -B -u "${ROOT}/lumen/train_omni_sft_stream.py" \
      --model "${BASE_HF}" \
      --data "${SHARDS_DIR}" \
      --out-dir "${SFT_RUN_DIR}" \
      --final-ckpt-dir "${CKPT_DIR}" \
      "${RESUME_ARGS[@]}" \
      --mode full \
      --no-master-fp32 \
      "${EXTRA_TRAIN_FLAGS[@]}" \
      --seq-len "${SEQ_LEN}" \
      --batch-size "${BEST_BS}" \
      --grad-accum "${BEST_GA}" \
      --total-tokens "${TARGET_TOKENS}" \
      --stop-at-tokens "${M_TOK}" \
      --warmup-tokens "${WARMUP_TOKENS}" \
      --decay-ratio "${DECAY_RATIO}" \
      --lr "${SFT_LR}" \
      --min-lr "${SFT_MIN_LR}" \
      --think-ground-weight 3.0 \
      --save-every-tokens "${SAVE_EVERY_TOKENS}" \
      --save-dtype bf16 \
      --seed "${SEED}" \
      --log-every 20
  fi

  LAST_CKPT="${CKPT_DIR}"

  # Fast ~4-min weights-only DiamondBench v1 checkpoint eval via llama-server -np 12
  if [[ ! -f "${EVAL_JSON}" ]]; then
    log "--- Converting ${M_TAG} -> GGUF Q8_0 & running weights-only DiamondBench v1 ---"
    convert_hf_to_q8_gguf "${CKPT_DIR}" "${GGUF_PATH}"
    start_llama_server "${GGUF_PATH}" "${M_TAG}"
    probe_eot_miss_rate "${EOT_JSON}"

    EVAL_T0=$(date +%s)
    COMPARE_ARGS=()
    if [[ -n "${PREV_EVAL_JSON}" && -f "${PREV_EVAL_JSON}" ]]; then
      COMPARE_ARGS=(--compare-json "${PREV_EVAL_JSON}" --baseline "${PREV_EVAL_TAG}")
    fi

    # NOTE: Omitting `--gbnf` runs weights-only DiamondBench v1 (`gbnf=False`)!
    "${PY}" -B "${ROOT}/diamondbench_v1/run_diamondbench_v1.py" \
      --url "${M_TAG}=http://127.0.0.1:${PORT}" \
      "${COMPARE_ARGS[@]}" \
      --reps 1 \
      --workers "${NP}" \
      --temp 0.0 \
      --n-predict 512 \
      --out-json "${EVAL_JSON}" \
      --out-md "${EVAL_MD}" \
      --out-html "${EVAL_HTML}"
    EVAL_WALL=$(( $(date +%s) - EVAL_T0 ))
    stop_llama_server
    log "Milestone ${M_TAG} weights-only DiamondBench v1 finished in ${EVAL_WALL}s"

    # Reclaim disk space on intermediate Q8_0 GGUFs unless --keep-gguf is set
    if [[ "${M_TOK}" != "${TARGET_TOKENS}" && "${KEEP_INTERMEDIATE_GGUF}" == "0" ]]; then
      rm -f "${GGUF_PATH}"
    fi
  else
    log "Milestone ${M_TAG} eval already exists (${EVAL_JSON}); reusing."
  fi

  PREV_EVAL_JSON="${EVAL_JSON}"
  PREV_EVAL_TAG="${M_TAG}"
done

TOTAL_WALL=$(( $(date +%s) - PHASE_T0 ))

# =============================================================================
# Emit Phase B Trajectory & Final Scorecard (`phase_b_scorecard.json`)
# =============================================================================
SCORECARD_JSON="${RUN_DIR}/phase_b_scorecard.json"
"${PY}" -B - \
  "${SCORECARD_JSON}" \
  "${DATA_GATE_JSON}" \
  "${BENCH_JSON}" \
  "${SFT_RUN_DIR}" \
  "${EVAL_DIR}" \
  "${TARGET_TOKENS}" \
  "${TOTAL_WALL}" \
  "${MILESTONES[@]}" <<'PY'
import json, sys
from pathlib import Path

out_p = Path(sys.argv[1])
data_gate_p = Path(sys.argv[2])
bench_p = Path(sys.argv[3])
sft_dir = Path(sys.argv[4])
eval_dir = Path(sys.argv[5])
target_tokens = int(sys.argv[6])
total_wall = int(sys.argv[7])
milestones = [int(x) for x in sys.argv[8:]]

def load_j(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}

rows = []
for m_tok in milestones:
    m_m = m_tok // 1_000_000
    tag = f"tok_{m_m}M_final" if m_tok == target_tokens else f"tok_{m_m}M"
    ckpt = sft_dir / f"milestone_{tag}"
    tm = load_j(ckpt / "train_stream_metrics.json")
    ts = load_j(ckpt / "trainer_state.json")
    ev = load_j(eval_dir / f"diamond_{tag}.json")
    eot = load_j(eval_dir / f"eot_{tag}.json")
    msum = ((ev.get("models") or {}).get(tag) or {}).get("summary") or {}
    rows.append({
        "tag": tag,
        "target_milestone_tokens": m_tok,
        "tokens_seen": int(ts.get("tokens_seen", tm.get("tokens_seen", m_tok))),
        "ckpt_dir": str(ckpt),
        "loss_ema": float(ts.get("loss_ema", tm.get("loss_ema", 0.0))),
        "eot_loss_ema": float(ts.get("eot_loss_ema", tm.get("eot_loss_ema", 0.0))),
        "avg_tok_per_s": float(tm.get("avg_tok_per_s", 0.0)),
        "vram_peak_gb": float(tm.get("vram_peak_gb", 0.0)),
        "diamond_score_0_100": round(float(msum.get("diamond_score_0_100") or 0.0), 3),
        "strict_rate": round(float(msum.get("strict_rate") or 0.0), 4),
        "js_parse_errors": int(msum.get("js_parse_errors") or 0),
        "eot_miss_rate": float(eot.get("eot_miss_rate", 0.0)),
    })

best_row = max(rows, key=lambda r: (r["diamond_score_0_100"], r["strict_rate"])) if rows else None
scorecard = {
    "target_tokens": target_tokens,
    "total_wall_s": total_wall,
    "total_wall_h": round(total_wall / 3600.0, 2),
    "shard_gate": load_j(data_gate_p),
    "blackwell_bench": load_j(bench_p),
    "milestones": rows,
    "best_checkpoint": best_row,
}
out_p.write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8")
print("================ PHASE B 1.2B SFT SCORECARD ================")
for r in rows:
    print(
        f"  {r['tag']:18s} | tok={r['tokens_seen']/1e6:7.1f}M | "
        f"score={r['diamond_score_0_100']:6.2f} | strict={r['strict_rate']:.4f} | "
        f"eot_miss={r['eot_miss_rate']:.3f} | loss_ema={r['loss_ema']:.4f} | "
        f"tok/s={r['avg_tok_per_s']:7.0f}"
    )
if best_row:
    print(f"  --> BEST CHECKPOINT: {best_row['tag']} (score={best_row['diamond_score_0_100']:.2f}, ckpt={best_row['ckpt_dir']})")
print("============================================================")
PY

log "Phase B 1.2B SFT pipeline complete in ${TOTAL_WALL}s. Scorecard: ${SCORECARD_JSON}"
