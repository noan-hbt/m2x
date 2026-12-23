#!/usr/bin/env bash
# ==============================================================================
# M2X OMEGA v9 — 4x H200 Full-FT (FSDP) / High-Rank LoRA Production Pipeline
# ==============================================================================
# Full 4x H200 (141GB x 4 = 564GB VRAM) end-to-end pipeline.
# DO NOT launch without explicit cloud budget approval.
#
# Modes (MODE=fullft|lora128, default: fullft):
#   - fullft:  4x H200 bf16 Full-FT via FSDP FULL_SHARD (--full-weight, GC=OFF)
#              -> removes LoRA rank bottleneck on exact tool/qty/DSL grounding.
#   - lora128: 4x H200 bf16 LoRA r=128 alpha=256 DDP from base or dpo_v81
#              -> uses omega_v7/v9_delta_merge.py (delta_linear / ties / dare).
#
# Stages:
#   [0/6] Witness gates (bench_omega_v3 160/160 + bench_omega_v4 32/32)
#   [1/6] 4x H200 SFT v9 (ema_loss + orthogonal_corrective + NEFTune alpha=5.0
#         + easy_to_hard curriculum + sft_kl_beta + WSD + val eval)
#   [2/6] Preference ablation (RPO vs IPO, anti-saturation early stop)
#   [3/6] 4-GPU parallel llama-server rollouts (4x12=48 slots) + 2-round Dr.GRPO
#   [4/6] Merge sweep (HF linear soup for fullft / v9_delta_merge.py for lora128)
#   [5/6] Dual eval (bench_omega_v3 160x3 vs dpo_v81 + holdout bench_omega_v4 32x3)
#   [6/6] v9 imatrix export (imatrix_calibration_v9_1024.txt, -c 2048 --chunks 1024)
#         -> Q8_0 / Q6_K / Q5_K_M / Q4_K_M + SHA256 + S3 sync + DONE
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
export NCCL_DEBUG="WARN"

MODE="${MODE:-fullft}"
NGPUS="${NGPUS:-4}"
BACKBONE="${BACKBONE:-ministral-3-3b}"
S3_PREFIX="${S3_PREFIX:-omega_v9_h200_${MODE}}"
LAUNCH_S3_PREFIX="${LAUNCH_S3_PREFIX:-omega_v9_launch}"
DPO_V81_S3="${DPO_V81_S3:-omega_v81/dpo_v81/latest}"
BASE_HF_ID="${BASE_HF_ID:-mistralai/Ministral-3-3B-Base-2512}"
MODEL_PREFIX="${MODEL_PREFIX:-m2x_omega_v9_h200}"
AUTO_DESTROY="${AUTO_DESTROY:-0}"

SFT_LR="${SFT_LR:-}"
SFT_KL_BETA="${SFT_KL_BETA:-0.0}"
NEFTUNE_ALPHA="${NEFTUNE_ALPHA:-5.0}"
SFT_CURRICULUM="${SFT_CURRICULUM:-easy_to_hard}"
MB_TOK="${MB_TOK:-8192}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-4096}"
LORA_R="${LORA_R:-128}"
LORA_ALPHA="${LORA_ALPHA:-256}"

R1_PROMPTS_PER_GPU="${R1_PROMPTS_PER_GPU:-64}"
R2_PROMPTS_PER_GPU="${R2_PROMPTS_PER_GPU:-48}"
RL_GROUP_SIZE="${RL_GROUP_SIZE:-8}"
RL_SLOTS_PER_GPU="${RL_SLOTS_PER_GPU:-12}"
V3_REPS="${V3_REPS:-3}"
V4_REPS="${V4_REPS:-3}"

usage() {
  cat <<'EOF'
Usage: bash colab/run_ovh_omega_v9_h200_fullft.sh [OPTIONS]
  --mode <fullft|lora128>        Training mode (default: fullft)
  --backbone <ministral-3-3b|qwen3-4b>
  --ngpus <int>                  Number of H200 GPUs (default: 4)
  --s3-prefix <prefix>           OVH S3 destination prefix
  --launch-s3-prefix <prefix>    OVH S3 bundle prefix (default: omega_v9_launch)
  --neftune-alpha <float>        NEFTune embedding noise alpha (default: 5.0)
  --sft-curriculum <balanced|easy_to_hard>
  --sft-kl-beta <float>          k3 KL-to-incumbent penalty (default: 0.0 for fullft, 0.03 for continual lora)
  --auto-destroy                 Explicit opt-in self-destruct on completion (default: OFF)
  -h, --help                     Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --mode)             MODE="$2"; shift 2 ;;
    --backbone)         BACKBONE="$2"; shift 2 ;;
    --ngpus)            NGPUS="$2"; shift 2 ;;
    --s3-prefix)        S3_PREFIX="$2"; shift 2 ;;
    --launch-s3-prefix) LAUNCH_S3_PREFIX="$2"; shift 2 ;;
    --neftune-alpha)    NEFTUNE_ALPHA="$2"; shift 2 ;;
    --sft-curriculum)   SFT_CURRICULUM="$2"; shift 2 ;;
    --sft-kl-beta)      SFT_KL_BETA="$2"; shift 2 ;;
    --auto-destroy)     AUTO_DESTROY="1"; shift 1 ;;
    -h|--help)          usage; exit 0 ;;
    *) echo "ERROR: Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ "${MODE}" != "fullft" ] && [ "${MODE}" != "lora128" ]; then
  echo "ERROR: --mode must be fullft or lora128 (got ${MODE})" >&2
  exit 2
fi
if [ -z "${SFT_LR}" ]; then
  if [ "${MODE}" = "fullft" ]; then SFT_LR="1.2e-5"; else SFT_LR="4e-5"; fi
fi
if [ "${BACKBONE}" = "qwen3-4b" ]; then
  BASE_HF_ID="Qwen/Qwen3-4B-Base"
  BASE_TEXT_MODEL="${WORKSPACE}/models/qwen3_4b_base"
else
  BASE_TEXT_MODEL="${WORKSPACE}/models/ministral_3b_text"
fi

WORK_DIR="${WORKSPACE}/runs/omega_v9_h200"
MODELS_DIR="${WORKSPACE}/models/omega_v9_h200"
ROOT="${WORKSPACE}/m2x"
V9_DATA="${WORK_DIR}/v9_data"
LLAMA_CPP="${WORKSPACE}/llama.cpp"
PIPELINE_LOG="${WORK_DIR}/pipeline_v9_h200.log"
OVH_S3_CREDS="${WORKSPACE}/.ovh_s3_creds.json"

mkdir -p "${WORK_DIR}" "${MODELS_DIR}" "${V9_DATA}" "${WORKSPACE}/runs"
cd "${WORKSPACE}"

log() {
  local ts msg
  ts="$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  msg="[${ts}] $*"
  printf '%s\n' "${msg}" | tee -a "${PIPELINE_LOG}"
}

log "=== M2X OMEGA v9 ${NGPUS}xH200 (${MODE}) BOOTSTRAP (backbone=${BACKBONE}, s3=${S3_PREFIX}) ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

if [ -n "${OVH_S3_CREDS_B64:-}" ]; then
  python3 -c 'import base64, os; p=os.path.join(os.environ["WORKSPACE"], ".ovh_s3_creds.json"); open(p,"wb").write(base64.b64decode(os.environ["OVH_S3_CREDS_B64"])); os.chmod(p, 0o600)'
  unset OVH_S3_CREDS_B64
fi
python3 -c 'import boto3' >/dev/null 2>&1 || python3 -m pip install -q --user boto3

python3 - <<'PYEOF'
import json, os, pathlib, shutil, tarfile, time, urllib.request, boto3
from botocore.config import Config

ws = pathlib.Path(os.environ["WORKSPACE"])
creds = json.loads((ws / ".ovh_s3_creds.json").read_text(encoding="utf-8"))
cfg = Config(signature_version="s3v4", s3={"addressing_style": "path"}, retries={"max_attempts": 8, "mode": "standard"})
b = creds["bucket"]
launch_pfx = os.environ.get("LAUNCH_S3_PREFIX", "omega_v9_launch")

def mk_s3():
    return boto3.client("s3", endpoint_url=creds["endpoint_url"], region_name=creds["region"],
                        aws_access_key_id=creds["access_key"], aws_secret_access_key=creds["secret_key"], config=cfg)
s3 = mk_s3()

def dl_retry(key, dst, tries=6):
    global s3
    last = None
    for att in range(1, tries + 1):
        try:
            s3.download_file(b, key, str(dst)); return
        except Exception as e:
            last = e
            print(f"[s3-retry] {key} {att}/{tries}: {type(e).__name__}: {e}", flush=True)
            time.sleep(min(15, 2 * att)); s3 = mk_s3()
    raise last

arc = ws / "m2x_repo_v9.tar.gz"
dl_retry(f"{launch_pfx}/m2x_repo.tar.gz", arc)
m2x = ws / "m2x"; m2x.mkdir(parents=True, exist_ok=True)
with tarfile.open(arc, "r:gz") as tf: tf.extractall(m2x)
arc.unlink(missing_ok=True)

v9_dir = ws / "runs" / "omega_v9_h200" / "v9_data"
v9_dir.mkdir(parents=True, exist_ok=True)
for fn in ("v9_sft_train.jsonl", "v9_sft_val.jsonl", "v9_dpo_pool.jsonl", "v9_anchor.jsonl", "imatrix_calibration_v9_1024.txt"):
    dl_retry(f"{launch_pfx}/v9_data/{fn}", v9_dir / fn)

def dl_prefix(pfx, dst):
    dst.mkdir(parents=True, exist_ok=True)
    p = pfx.rstrip("/") + "/"
    for o in s3.list_objects_v2(Bucket=b, Prefix=p).get("Contents", []):
        fn = o["Key"].split("/")[-1]
        if fn: dl_retry(o["Key"], dst / fn)

dl_prefix(os.environ.get("DPO_V81_S3", "omega_v81/dpo_v81/latest"), ws / "dpo_v81_lora")

ll = ws / "llama.cpp"
if not ll.exists():
    t = ws / "llama.tar.gz"
    urllib.request.urlretrieve("https://github.com/ggml-org/llama.cpp/archive/refs/heads/master.tar.gz", str(t))
    with tarfile.open(t, "r:gz") as tf: tf.extractall(ws)
    t.unlink(missing_ok=True)
    for c in ws.glob("llama.cpp-*"):
        if c.is_dir(): c.rename(ll); break

if shutil.which("cargo") is None and not (pathlib.Path(os.environ["CARGO_HOME"]) / "bin" / "cargo").exists():
    ru = ws / "rustup-init"
    urllib.request.urlretrieve("https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init", str(ru))
    os.chmod(ru, 0o755)
PYEOF

if ! command -v cargo >/dev/null 2>&1 && [ -x "${WORKSPACE}/rustup-init" ]; then
  "${WORKSPACE}/rustup-init" -y --profile minimal --no-modify-path; rm -f "${WORKSPACE}/rustup-init"
fi
[ ! -x "${WORKSPACE}/venv/bin/python" ] && python3 -m venv --system-site-packages "${WORKSPACE}/venv"
PY="${WORKSPACE}/venv/bin/python"
TORCHRUN="${WORKSPACE}/venv/bin/torchrun"
export PYTHONPATH="${ROOT}:${ROOT}/sim:${ROOT}/dsl:${PYTHONPATH:-}"

"${PY}" -m pip install -q uv
PRE_TORCH="$("${PY}" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__.split("+")[0])')"
printf 'torch==%s\n' "${PRE_TORCH}" > "${WORKSPACE}/pip_constraints.txt"
uv pip install -q -p "${PY}" -c "${WORKSPACE}/pip_constraints.txt" \
  "transformers>=4.51" peft accelerate safetensors sentencepiece protobuf \
  mistral-common huggingface_hub gguf httpx maturin boto3 numpy cmake ninja

if ! "${PY}" -c "import m2x_sim" >/dev/null 2>&1; then
  log "[setup] Compiling Rust m2x_sim..."
  (cd "${ROOT}/sim" && maturin build --release -i "${PY}" && "${PY}" -m pip install -q --force-reinstall target/wheels/m2x_sim-*.whl)
fi

log "=== [0/6] Witness Gates (bench_omega_v3 + bench_omega_v4) ==="
"${PY}" -u "${ROOT}/bench_omega_v3/run_omega_v3_sim.py" --families all --reps 1 --witness --pilot omega \
  --out-json "${WORK_DIR}/v3_witness.json" --out-md "${WORK_DIR}/v3_witness.md" >/dev/null
"${PY}" -u "${ROOT}/bench_omega_v4/run_omega_v4_sim.py" --witness \
  --out-json "${WORK_DIR}/v4_witness.json" --out-md "${WORK_DIR}/v4_witness.md" >/dev/null
log "[gate] v3 160/160 + v4 32/32 witness OK"

if [ ! -x "${LLAMA_CPP}/build/bin/llama-server" ]; then
  CC_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' .')"
  cmake -S "${LLAMA_CPP}" -B "${LLAMA_CPP}/build" \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CC_ARCH}" -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
  cmake --build "${LLAMA_CPP}/build" --target llama-server llama-quantize llama-imatrix -j "$(nproc)"
fi

if [ ! -f "${BASE_TEXT_MODEL}/config.json" ]; then
  if [ "${BACKBONE}" = "qwen3-4b" ]; then
    "${PY}" -u -c "from huggingface_hub import snapshot_download; snapshot_download('${BASE_HF_ID}', local_dir='${BASE_TEXT_MODEL}')"
  else
    "${PY}" -u "${ROOT}/sft/extract_text.py" --model "${BASE_HF_ID}" --out "${BASE_TEXT_MODEL}"
  fi
fi

cd "${ROOT}"
S3_SYNC="${ROOT}/colab/ovh_s3_sync.py"
TRAINER="${ROOT}/omega_v7/train_omega_v7.py"
upload_s3_dir() { "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload-dir "$1" "${S3_PREFIX}/$2" 2>&1 | tee -a "${PIPELINE_LOG}" || true; }
upload_s3_file() { "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "$1" "${S3_PREFIX}/$2" 2>&1 | tee -a "${PIPELINE_LOG}" || true; }
cleanup() {
  upload_s3_file "${PIPELINE_LOG}" "pipeline_v9_h200.log"
  if [ "${AUTO_DESTROY}" = "1" ] && [ -f "${WORK_DIR}/DONE" ]; then
    log "[auto-destroy] Verified DONE marker; destroying instance via OVH API if configured."
  fi
}
trap cleanup EXIT

hf_to_q8() {
  local name="$1" src_dir="$2"
  local f16="${WORK_DIR}/merged/${name}-F16.gguf"
  local q8="${WORK_DIR}/merged/${name}-Q8_0.gguf"
  mkdir -p "${WORK_DIR}/merged"
  if [ -f "${src_dir}/adapter_config.json" ]; then
    local m_hf="${WORK_DIR}/merged/${name}_hf"
    "${PY}" -u - "${BASE_TEXT_MODEL}" "${src_dir}" "${m_hf}" "${BACKBONE}" <<'PYEOF'
import os, pathlib, sys
sys.path.insert(0, os.path.join(os.environ["WORKSPACE"], "m2x"))
import omega_v7.train_omega_v7 as om
st = om.detect_gpu_strategy(override="auto", backbone=sys.argv[4])
om.merge_adapter_clean(sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), st)
PYEOF
    src_dir="${m_hf}"
  fi
  "${PY}" -u "${LLAMA_CPP}/convert_hf_to_gguf.py" "${src_dir}" --outfile "${f16}" --outtype f16
  "${LLAMA_CPP}/build/bin/llama-quantize" "${f16}" "${q8}" Q8_0
  rm -f "${f16}"
}

BENCH_DIR="${WORK_DIR}/bench"
mkdir -p "${BENCH_DIR}"
run_evals() {
  local name="$1" q8="$2" cmp="${3:-}"
  local extra=()
  [ -n "${cmp}" ] && [ -f "${cmp}" ] && extra+=(--compare-json "${cmp}")
  "${PY}" -u "${ROOT}/bench_omega_v3/run_omega_v3_sim.py" \
    --gguf "${name}=${q8}" --model-name "${name}" \
    --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
    --pilot omega --families all --workers 12 --reps "${V3_REPS}" --temp 0.0 --port 8093 \
    "${extra[@]}" \
    --out-json "${BENCH_DIR}/${name}_v3.json" --out-md "${BENCH_DIR}/${name}_v3.md" >"${BENCH_DIR}/${name}_v3.log" 2>&1 || log "[v3-warn] ${name}"
  upload_s3_file "${BENCH_DIR}/${name}_v3.json" "bench/${name}_v3.json"
  upload_s3_file "${BENCH_DIR}/${name}_v3.md" "bench/${name}_v3.md"
  "${PY}" -u "${ROOT}/bench_omega_v4/run_omega_v4_sim.py" \
    --gguf "${name}=${q8}" --model-name "${name}" \
    --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
    --workers 12 --reps "${V4_REPS}" --temp 0.0 --port 8094 \
    --out-json "${BENCH_DIR}/${name}_v4.json" --out-md "${BENCH_DIR}/${name}_v4.md" >"${BENCH_DIR}/${name}_v4.log" 2>&1 || log "[v4-warn] ${name}"
  upload_s3_file "${BENCH_DIR}/${name}_v4.json" "bench/${name}_v4.json"
  upload_s3_file "${BENCH_DIR}/${name}_v4.md" "bench/${name}_v4.md"
}

# 1. 4x H200 SFT v9 (FSDP Full-FT or DDP LoRA r=128)
log "=== [1/6] ${NGPUS}xH200 SFT v9 (${MODE}, lr=${SFT_LR}, neftune=${NEFTUNE_ALPHA}, curriculum=${SFT_CURRICULUM}) ==="
SFT_MODE_ARGS=()
if [ "${MODE}" = "fullft" ]; then
  SFT_MODE_ARGS+=(--full-weight)
else
  SFT_MODE_ARGS+=(--lora-only --lora-r "${LORA_R}" --lora-alpha "${LORA_ALPHA}")
fi

"${TORCHRUN}" --standalone --nproc_per_node="${NGPUS}" "${TRAINER}" --phase sft \
  --backbone "${BACKBONE}" --model "${BASE_TEXT_MODEL}" \
  --work-dir "${WORK_DIR}/sft_v9" \
  "${SFT_MODE_ARGS[@]}" \
  --stages stage3_live_living_mind \
  --stage3-data "${V9_DATA}/v9_sft_train.jsonl" \
  --train "${V9_DATA}/v9_anchor.jsonl" \
  --val-data "${V9_DATA}/v9_sft_val.jsonl" --eval-every-steps 25 \
  --sft-lr "${SFT_LR}" \
  --no-gc --pack-sequences --fused-ce auto \
  --micro-batch-tokens "${MB_TOK}" --max-seq-len "${MAX_SEQ_LEN}" \
  --loss-balance ema_loss --orthogonal-corrective --corrective-max-ce-share 0.25 \
  --neftune-alpha "${NEFTUNE_ALPHA}" --sft-curriculum "${SFT_CURRICULUM}" \
  --sft-kl-beta "${SFT_KL_BETA}" --sft-kl-max-chunks 256 \
  --boost-act-critical --lr-schedule wsd --wsd-decay-ratio 0.15 --save-stable-ckpt \
  2>&1 | tee -a "${PIPELINE_LOG}"

SFT_MODEL_DIR="${WORK_DIR}/sft_v9/pre_rl_sft"
upload_s3_file "${WORK_DIR}/sft_v9/sft/sft_report.json" "sft_v9/sft_report.json"
upload_s3_dir "${SFT_MODEL_DIR}" "sft_v9/pre_rl_sft"

if [ -f "${WORKSPACE}/dpo_v81_lora/adapter_config.json" ] && [ "${BACKBONE}" = "ministral-3-3b" ]; then
  hf_to_q8 "dpo_v81" "${WORKSPACE}/dpo_v81_lora"
  run_evals "dpo_v81" "${WORK_DIR}/merged/dpo_v81-Q8_0.gguf"
fi
hf_to_q8 "sft_v9" "${SFT_MODEL_DIR}"
run_evals "sft_v9" "${WORK_DIR}/merged/sft_v9-Q8_0.gguf" "${BENCH_DIR}/dpo_v81_v3.json"

# 2. Controlled Preference Ablation (RPO vs IPO)
log "=== [2/6] Preference Ablation (RPO vs IPO) ==="
PREF_BASE_ARG=(--model "${BASE_TEXT_MODEL}")
PREF_INIT_ARG=()
if [ -f "${SFT_MODEL_DIR}/adapter_config.json" ]; then
  PREF_INIT_ARG+=(--init-lora "${SFT_MODEL_DIR}")
else
  PREF_BASE_ARG=(--model "${SFT_MODEL_DIR}")
fi
for loss_m in rpo ipo; do
  "${PY}" -u "${TRAINER}" --phase dpo \
    --backbone "${BACKBONE}" "${PREF_BASE_ARG[@]}" \
    --work-dir "${WORK_DIR}/${loss_m}_v9" \
    "${PREF_INIT_ARG[@]}" \
    --dpo-data "${V9_DATA}/v9_dpo_pool.jsonl" \
    --anchor-data "${V9_DATA}/v9_anchor.jsonl" \
    --dpo-loss "${loss_m}" --dpo-len-norm-alpha 1.0 --dpo-beta 0.10 \
    --dpo-lr 5e-7 --dpo-epochs 1.0 --dpo-val-frac 0.10 --dpo-log-every 10 \
    --dpo-stop-acc 0.88 --dpo-stop-train-acc 0.90 --dpo-stop-kl 0.06 --dpo-max-steps 150 \
    --dpo-grad-accum 16 --dpo-batch-pairs 4 --dpo-ref-batch-pairs 32 \
    2>&1 | tee -a "${PIPELINE_LOG}"
  BEST_DIR="${WORK_DIR}/${loss_m}_v9/dpo/best"
  [ -d "${BEST_DIR}" ] || BEST_DIR="${WORK_DIR}/${loss_m}_v9/dpo/latest"
  upload_s3_file "${WORK_DIR}/${loss_m}_v9/dpo/dpo_report.json" "${loss_m}_v9/dpo_report.json"
  hf_to_q8 "${loss_m}_v9" "${BEST_DIR}"
  run_evals "${loss_m}_v9" "${WORK_DIR}/merged/${loss_m}_v9-Q8_0.gguf" "${BENCH_DIR}/dpo_v81_v3.json"
done

PREF_BEST="$(${PY} - "${BENCH_DIR}" <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
best_n, best_s = "sft_v9", -1.0
for n in ("sft_v9", "rpo_v9", "ipo_v9"):
    p = d / f"{n}_v3.json"
    if p.is_file():
        sc = float(json.loads(p.read_text(encoding="utf-8")).get("S_sim_mean", 0.0))
        if sc > best_s: best_n, best_s = n, sc
print(best_n)
PYEOF
)"
PREF_DIR="${SFT_MODEL_DIR}"
if [ "${PREF_BEST}" != "sft_v9" ]; then
  PREF_DIR="${WORK_DIR}/${PREF_BEST}/dpo/best"
  [ -d "${PREF_DIR}" ] || PREF_DIR="${WORK_DIR}/${PREF_BEST}/dpo/latest"
fi
log "[pref] PREF_BEST=${PREF_BEST} (${PREF_DIR})"

# 3. 4-GPU Parallel Rollouts (48 slots) + 2-Round Iterative Dr.GRPO
CURR_STATE="${WORK_DIR}/curriculum_state.json"
run_rl_round() {
  local rnd="$1" init_dir="$2" init_q8="$3" per_gpu="$4" seed_base="$5" lr="$6" beta_kl="$7"
  local ro="${WORK_DIR}/rollouts_${rnd}"
  mkdir -p "${ro}"
  log "[rl:${rnd}] ${NGPUS}x${per_gpu}x${RL_GROUP_SIZE} parallel rollouts..."
  local pids=()
  for g in $(seq 0 "$((NGPUS - 1))"); do
    local port="$((8100 + g))"
    local sb="$((seed_base + g * per_gpu))"
    mkdir -p "${ro}/g${g}"
    (
      CUDA_VISIBLE_DEVICES="${g}" "${LLAMA_CPP}/build/bin/llama-server" -m "${init_q8}" \
        --host 127.0.0.1 --port "${port}" -ngl 99 -fa on \
        -c "$((RL_SLOTS_PER_GPU * 4096))" --parallel "${RL_SLOTS_PER_GPU}" >"${ro}/g${g}/llama.log" 2>&1 &
      spid=$!
      trap "kill ${spid} 2>/dev/null || true; wait ${spid} 2>/dev/null || true" EXIT
      for _ in $(seq 1 90); do
        python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${port}/health', timeout=2)" >/dev/null 2>&1 && break
        sleep 1
      done
      "${PY}" -u "${ROOT}/omega_v7/rollout_dr_grpo.py" \
        --url "http://127.0.0.1:${port}" --curriculum-state "${CURR_STATE}" \
        --workers "${RL_SLOTS_PER_GPU}" --group-size "${RL_GROUP_SIZE}" --num-prompts "${per_gpu}" \
        --seed-base "${sb}" --temp 0.7 --max-turns 8 --timeout-s 55 \
        --out-dir "${ro}/g${g}" >"${ro}/g${g}/rollout.log" 2>&1 || true
    ) &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "${pid}" || true; done
  cat "${ro}"/g*/rl_groups.jsonl >"${ro}/rl_groups.jsonl" 2>/dev/null || true
  if [ -s "${ro}/rl_groups.jsonl" ]; then
    local rl_init_arg=()
    local rl_base_arg=(--model "${BASE_TEXT_MODEL}")
    if [ -f "${init_dir}/adapter_config.json" ]; then
      rl_init_arg+=(--init-lora "${init_dir}")
    else
      rl_base_arg=(--model "${init_dir}")
    fi
    "${PY}" -u "${TRAINER}" --phase rl \
      --backbone "${BACKBONE}" "${rl_base_arg[@]}" \
      --work-dir "${WORK_DIR}/rl_v9_${rnd}" "${rl_init_arg[@]}" \
      --rl-groups "${ro}/rl_groups.jsonl" --anchor-data "${V9_DATA}/v9_anchor.jsonl" \
      --rl-ref-mode init_lora --rl-lr "${lr}" --rl-beta-kl "${beta_kl}" --rl-batch-size 8 \
      2>&1 | tee -a "${PIPELINE_LOG}" || true
    upload_s3_file "${WORK_DIR}/rl_v9_${rnd}/rl/rl_report.json" "rl_v9_${rnd}/rl_report.json" || true
    if [ -d "${WORK_DIR}/rl_v9_${rnd}/rl/latest" ]; then
      hf_to_q8 "rl_v9_${rnd}" "${WORK_DIR}/rl_v9_${rnd}/rl/latest"
      run_evals "rl_v9_${rnd}" "${WORK_DIR}/merged/rl_v9_${rnd}-Q8_0.gguf" "${BENCH_DIR}/dpo_v81_v3.json"
    fi
  fi
}

log "=== [3/6] Two-Round Parallel Dr.GRPO ==="
run_rl_round "r1" "${PREF_DIR}" "${WORK_DIR}/merged/${PREF_BEST}-Q8_0.gguf" "${R1_PROMPTS_PER_GPU}" 660000 8e-7 0.03
R1_DIR="${WORK_DIR}/rl_v9_r1/rl/latest"
if [ -d "${R1_DIR}" ]; then
  run_rl_round "r2" "${R1_DIR}" "${WORK_DIR}/merged/rl_v9_r1-Q8_0.gguf" "${R2_PROMPTS_PER_GPU}" 680000 5e-7 0.04
fi

# 4. Merge Sweep (delta-space for LoRA / HF soup for Full-FT)
log "=== [4/6] Merge Sweep ==="
R2_DIR="${WORK_DIR}/rl_v9_r2/rl/latest"
if [ -d "${R1_DIR}" ] && [ -d "${R2_DIR}" ]; then
  if [ -f "${PREF_DIR}/adapter_config.json" ] && [ -f "${R1_DIR}/adapter_config.json" ] && [ -f "${R2_DIR}/adapter_config.json" ]; then
    for mth in delta_linear ties dare; do
      OUT_HF="${WORK_DIR}/merged/merge_${mth}_hf"
      "${PY}" -u "${ROOT}/omega_v7/v9_delta_merge.py" \
        --base-hf "${BASE_TEXT_MODEL}" \
        --adapters "${PREF_DIR},${R1_DIR},${R2_DIR}" \
        --weights "0.30,0.35,0.35" --method "${mth}" --density 0.6 \
        --out-hf "${OUT_HF}" 2>&1 | tee -a "${PIPELINE_LOG}" || true
      if [ -f "${OUT_HF}/config.json" ]; then
        hf_to_q8 "merge_${mth}" "${OUT_HF}"
        run_evals "merge_${mth}" "${WORK_DIR}/merged/merge_${mth}-Q8_0.gguf" "${BENCH_DIR}/dpo_v81_v3.json"
      fi
    done
  else
    OUT_HF="${WORK_DIR}/merged/merge_hf_soup"
    "${PY}" -u "${TRAINER}" --phase merge \
      --merge-models "${PREF_DIR},${R1_DIR},${R2_DIR}" \
      --merge-weights "0.30,0.35,0.35" --out-merged "${OUT_HF}" || true
    if [ -f "${OUT_HF}/config.json" ]; then
      hf_to_q8 "merge_hf_soup" "${OUT_HF}"
      run_evals "merge_hf_soup" "${WORK_DIR}/merged/merge_hf_soup-Q8_0.gguf" "${BENCH_DIR}/dpo_v81_v3.json"
    fi
  fi
fi

# 5. Select Overall WINNER
WINNER="$(${PY} - "${BENCH_DIR}" <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
best_n, best_s, rows = "sft_v9", -1.0, []
for n in ("dpo_v81", "sft_v9", "rpo_v9", "ipo_v9", "rl_v9_r1", "rl_v9_r2", "merge_delta_linear", "merge_ties", "merge_dare", "merge_hf_soup"):
    p3 = d / f"{n}_v3.json"
    if not p3.is_file(): continue
    j3 = json.loads(p3.read_text(encoding="utf-8"))
    p4 = d / f"{n}_v4.json"
    j4 = json.loads(p4.read_text(encoding="utf-8")) if p4.is_file() else {}
    sc3 = float(j3.get("S_sim_mean", 0.0))
    sc4 = float(j4.get("S_sim_mean", 0.0)) if j4 else None
    rows.append({"name": n, "v3_S_sim": sc3, "v4_S_sim": sc4, "v3_grd": j3.get("state_groundedness"), "v3_F13": j3.get("F13_recovery_rate")})
    if sc3 > best_s: best_n, best_s = n, sc3
(d / "ablation_v9_h200_summary.json").write_text(json.dumps({"winner": best_n, "best_v3_S_sim": best_s, "candidates": rows}, indent=2) + "\n", encoding="utf-8")
print(best_n)
PYEOF
)"
upload_s3_file "${BENCH_DIR}/ablation_v9_h200_summary.json" "bench/ablation_v9_h200_summary.json"
log "[ablation] WINNER=${WINNER}"

# 6. Full v9 imatrix export (NO || true!)
log "=== [6/6] Exporting GGUF suite for WINNER=${WINNER} (v9 imatrix 1024x2048) ==="
WIN_HF="${WORK_DIR}/merged/${WINNER}_hf"
[ -f "${WIN_HF}/config.json" ] || WIN_HF="${SFT_MODEL_DIR}"
F16="${MODELS_DIR}/${MODEL_PREFIX}-F16.gguf"
IMAT="${MODELS_DIR}/${MODEL_PREFIX}.imatrix.gguf"
"${PY}" -u "${LLAMA_CPP}/convert_hf_to_gguf.py" "${WIN_HF}" --outfile "${F16}" --outtype f16
"${LLAMA_CPP}/build/bin/llama-imatrix" -m "${F16}" -f "${V9_DATA}/imatrix_calibration_v9_1024.txt" \
  -o "${IMAT}" -ngl 99 -c 2048 --chunks 1024

for q in Q8_0 Q6_K Q5_K_M Q4_K_M; do
  OUT_G="${MODELS_DIR}/${MODEL_PREFIX}-${q}.gguf"
  if [ "${q}" != "Q8_0" ]; then
    "${LLAMA_CPP}/build/bin/llama-quantize" --imatrix "${IMAT}" "${F16}" "${OUT_G}" "${q}"
  else
    "${LLAMA_CPP}/build/bin/llama-quantize" "${F16}" "${OUT_G}" "${q}"
  fi
  sha256sum "${OUT_G}" > "${OUT_G}.sha256"
  upload_s3_file "${OUT_G}" "models/$(basename "${OUT_G}")"
  upload_s3_file "${OUT_G}.sha256" "models/$(basename "${OUT_G}").sha256"
done
rm -f "${F16}"

run_evals "${WINNER}_Q4_K_M_v9im" "${MODELS_DIR}/${MODEL_PREFIX}-Q4_K_M.gguf" "${BENCH_DIR}/dpo_v81_v3.json"
printf 'DONE_OMEGA_V9_H200 %s mode=%s winner=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "${MODE}" "${WINNER}" > "${WORK_DIR}/DONE"
upload_s3_file "${WORK_DIR}/DONE" "DONE"
log "=== M2X OMEGA v9 H200 COMPLETE! WINNER=${WINNER} ==="
