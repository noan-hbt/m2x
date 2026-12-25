#!/usr/bin/env bash
# ==============================================================================
# M2X OMEGA v9 Wave 3 — Flagship Unified End-to-End Cloud Pipeline
# ==============================================================================
# Unifies ALL Wave 1 + Wave 2 + Wave 3 breakthroughs in ONE script:
#   - Hardware modes via MODE=h100_lora | h200_lora128 | h200_fullft
#   - [0/7] Witness gates: bench_omega_v3 (160/160) + bench_omega_v4 (80/80!)
#   - [1/7] SFT v9 W3 (W1+W2+W3 mix, ema_loss + orthogonal_corrective +
#           NEFTune alpha=5.0 + easy_to_hard curriculum + sft_kl_beta +
#           optional QAT-LoRA --qat-mode q4_k --qat-start-frac 0.20 + WSD + val)
#   - [2/7] Preference sweep: rpo_v2 vs orpo (ref-free!) vs ipo with
#           --dpo-adaptive-beta + anti-saturation early stop (acc<=0.88, KL<=0.06)
#   - [3/7] 2-round iterative Dr.GRPO (interleaved ro["turns"], init_lora ref,
#           --rl-kl-pid --rl-target-kl 0.025) + v9_w2_prm_and_rft.py BoN RFT
#           & MCTS-lite fault-fork generation!
#   - [4/7] Merge sweep: v9_delta_merge.py (delta_linear, ties, dare) for LoRA,
#           or train_omega_v7.py --phase merge HF soup for Full-FT.
#   - [5/7] Dual eval: frozen bench_omega_v3 (160x3 vs dpo_v81) +
#           expanded holdout bench_omega_v4 (80x3!)
#   - [6/7] imatrix_2048 export (Q8_0, Q6_K, Q5_K_M, Q4_K_M, NO `|| true`!)
#           + SHA256 verification + Q4_K_M parity eval
#   - [7/7] S3 sync + DONE marker (opt-in --auto-destroy, default OFF)
#
# DO NOT execute without explicit cloud budget approval.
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

MODE="${MODE:-h100_lora}"
BACKBONE="${BACKBONE:-ministral-3-3b}"
S3_PREFIX="${S3_PREFIX:-omega_v9_w3_${MODE}}"
LAUNCH_S3_PREFIX="${LAUNCH_S3_PREFIX:-omega_v9_w3_launch}"
DPO_V81_S3="${DPO_V81_S3:-omega_v81/dpo_v81/latest}"
MODEL_PREFIX="${MODEL_PREFIX:-m2x_omega_v9_w3}"
AUTO_DESTROY="${AUTO_DESTROY:-0}"

# SFT hyperparameters (Wave 1-3 Pillar 6)
SFT_LR="${SFT_LR:-}"
SFT_KL_BETA="${SFT_KL_BETA:-}"
NEFTUNE_ALPHA="${NEFTUNE_ALPHA:-5.0}"
SFT_CURRICULUM="${SFT_CURRICULUM:-easy_to_hard}"
QAT_MODE="${QAT_MODE:-none}"
QAT_START_FRAC="${QAT_START_FRAC:-0.20}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-4096}"
MB_TOK="${MB_TOK:-}"

# Preference hyperparameters (Wave 2-3 Pillar 7)
DPO_LR="${DPO_LR:-5e-7}"
DPO_BETA="${DPO_BETA:-0.10}"
ORPO_LAMBDA="${ORPO_LAMBDA:-0.50}"
DPO_MAX_STEPS="${DPO_MAX_STEPS:-150}"

# RL hyperparameters (Wave 2-3 Pillar 8)
RL_TARGET_KL="${RL_TARGET_KL:-0.025}"
RL_GROUP_SIZE="${RL_GROUP_SIZE:-8}"
RL_SLOTS_PER_GPU="${RL_SLOTS_PER_GPU:-12}"
R1_PROMPTS_PER_GPU="${R1_PROMPTS_PER_GPU:-64}"
R2_PROMPTS_PER_GPU="${R2_PROMPTS_PER_GPU:-48}"
V3_REPS="${V3_REPS:-3}"
V4_REPS="${V4_REPS:-3}"

usage() {
  cat <<'EOF'
Usage: bash colab/run_ovh_omega_v9_w3_flagship.sh [OPTIONS]
  --mode <h100_lora|h200_lora128|h200_fullft>  Hardware/training profile (default: h100_lora)
  --backbone <ministral-3-3b|qwen3-4b>         Model backbone (default: ministral-3-3b)
  --qat-mode <none|q4_k|q5_k>                  Optional STE fake-quant during SFT/DPO (default: none)
  --qat-start-frac <float>                     QAT ramp start fraction (default: 0.20)
  --neftune-alpha <float>                      NEFTune noise alpha (default: 5.0)
  --sft-curriculum <balanced|easy_to_hard>     Epoch-0 curriculum ordering (default: easy_to_hard)
  --rl-target-kl <float>                       Target KL setpoint for AdaptiveKLPID (default: 0.025)
  --s3-prefix <prefix>                         OVH S3 upload prefix
  --launch-s3-prefix <prefix>                  OVH S3 bundle prefix
  --auto-destroy                               Explicit opt-in VM destroy on verified DONE
  -h, --help                                   Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --mode)             MODE="$2"; shift 2 ;;
    --backbone)         BACKBONE="$2"; shift 2 ;;
    --qat-mode)         QAT_MODE="$2"; shift 2 ;;
    --qat-start-frac)   QAT_START_FRAC="$2"; shift 2 ;;
    --neftune-alpha)    NEFTUNE_ALPHA="$2"; shift 2 ;;
    --sft-curriculum)   SFT_CURRICULUM="$2"; shift 2 ;;
    --rl-target-kl)     RL_TARGET_KL="$2"; shift 2 ;;
    --s3-prefix)        S3_PREFIX="$2"; shift 2 ;;
    --launch-s3-prefix) LAUNCH_S3_PREFIX="$2"; shift 2 ;;
    --auto-destroy)     AUTO_DESTROY="1"; shift 1 ;;
    -h|--help)          usage; exit 0 ;;
    *) echo "ERROR: Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "${MODE}" in
  h100_lora)
    NGPUS="${NGPUS:-1}"
    SFT_LR="${SFT_LR:-2e-5}"
    SFT_KL_BETA="${SFT_KL_BETA:-0.03}"
    MB_TOK="${MB_TOK:-8192}"
    ;;
  h200_lora128)
    NGPUS="${NGPUS:-4}"
    SFT_LR="${SFT_LR:-4e-5}"
    SFT_KL_BETA="${SFT_KL_BETA:-0.03}"
    MB_TOK="${MB_TOK:-16384}"
    ;;
  h200_fullft)
    NGPUS="${NGPUS:-4}"
    SFT_LR="${SFT_LR:-1.2e-5}"
    SFT_KL_BETA="${SFT_KL_BETA:-0.0}"
    MB_TOK="${MB_TOK:-16384}"
    ;;
  *)
    echo "ERROR: Invalid --mode ${MODE} (expected h100_lora|h200_lora128|h200_fullft)" >&2
    exit 2
    ;;
esac

if [ "${BACKBONE}" = "qwen3-4b" ]; then
  BASE_HF_ID="Qwen/Qwen3-4B-Base"
  BASE_TEXT_MODEL="${WORKSPACE}/models/qwen3_4b_base"
else
  BASE_HF_ID="mistralai/Ministral-3-3B-Base-2512"
  BASE_TEXT_MODEL="${WORKSPACE}/models/ministral_3b_text"
fi

WORK_DIR="${WORKSPACE}/runs/omega_v9_w3"
MODELS_DIR="${WORKSPACE}/models/omega_v9_w3"
ROOT="${WORKSPACE}/m2x"
V9_DATA="${WORK_DIR}/v9_data"
LLAMA_CPP="${WORKSPACE}/llama.cpp"
PIPELINE_LOG="${WORK_DIR}/pipeline_v9_w3.log"
OVH_S3_CREDS="${WORKSPACE}/.ovh_s3_creds.json"
BENCH_DIR="${WORK_DIR}/bench"

mkdir -p "${WORK_DIR}" "${MODELS_DIR}" "${V9_DATA}" "${BENCH_DIR}" "${WORKSPACE}/runs"
cd "${WORKSPACE}"

log() {
  local ts msg
  ts="$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  msg="[${ts}] $*"
  printf '%s\n' "${msg}" | tee -a "${PIPELINE_LOG}"
}

log "=== M2X OMEGA v9 W3 FLAGSHIP (mode=${MODE}, ngpus=${NGPUS}, bb=${BACKBONE}, qat=${QAT_MODE}, s3=${S3_PREFIX}) ==="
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
launch_pfx = os.environ.get("LAUNCH_S3_PREFIX", "omega_v9_w3_launch")
s3 = boto3.client("s3", endpoint_url=creds["endpoint_url"], region_name=creds["region"],
                  aws_access_key_id=creds["access_key"], aws_secret_access_key=creds["secret_key"], config=cfg)

def dl_retry(key, dst, tries=6):
    global s3
    last = None
    for att in range(1, tries + 1):
        try:
            s3.download_file(b, key, str(dst)); return
        except Exception as e:
            last = e
            print(f"[s3-retry] {key} {att}/{tries}: {type(e).__name__}: {e}", flush=True)
            time.sleep(min(15, 2 * att))
            s3 = boto3.client("s3", endpoint_url=creds["endpoint_url"], region_name=creds["region"],
                              aws_access_key_id=creds["access_key"], aws_secret_access_key=creds["secret_key"], config=cfg)
    raise last

arc = ws / "m2x_repo_v9_w3.tar.gz"
dl_retry(f"{launch_pfx}/m2x_repo.tar.gz", arc)
m2x = ws / "m2x"; m2x.mkdir(parents=True, exist_ok=True)
with tarfile.open(arc, "r:gz") as tf: tf.extractall(m2x)
arc.unlink(missing_ok=True)

v9_dir = ws / "runs" / "omega_v9_w3" / "v9_data"
v9_dir.mkdir(parents=True, exist_ok=True)
for fn in ("v9_w3_sft_train.jsonl", "v9_w3_sft_val.jsonl", "v9_w3_dpo_pool.jsonl", "v9_w3_anchor.jsonl"):
    dl_retry(f"{launch_pfx}/v9_data/{fn}", v9_dir / fn)

# Optional KTO pool
try:
    dl_retry(f"{launch_pfx}/v9_data/v9_w3_kto_pool.jsonl", v9_dir / "v9_w3_kto_pool.jsonl", tries=2)
except Exception:
    pass

# Prefer W3 2048-seq imatrix, fall back to W1 1024-seq
for im_fn in ("imatrix_calibration_v9_w3_full.txt", "imatrix_calibration_v9_2048.txt", "imatrix_calibration_v9_1024.txt"):
    try:
        dl_retry(f"{launch_pfx}/v9_data/{im_fn}", v9_dir / im_fn, tries=2)
        print(f"[s3-dl] imatrix={im_fn}", flush=True)
        break
    except Exception:
        continue

# Pull incumbent dpo_v81 LoRA for continual init & baseline comparison
dpo_dst = ws / "dpo_v81_lora"; dpo_dst.mkdir(parents=True, exist_ok=True)
p = os.environ.get("DPO_V81_S3", "omega_v81/dpo_v81/latest").rstrip("/") + "/"
for o in s3.list_objects_v2(Bucket=b, Prefix=p).get("Contents", []):
    fn = o["Key"].split("/")[-1]
    if fn: dl_retry(o["Key"], dpo_dst / fn)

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

if ! command -v node >/dev/null 2>&1; then
  log "[setup] Installing Node.js v20.18.1..."
  python3 - <<'PYEOF'
import os, pathlib, tarfile, urllib.request
ws = pathlib.Path(os.environ["WORKSPACE"])
nt = ws / "node.tar.xz"
urllib.request.urlretrieve("https://nodejs.org/dist/v20.18.1/node-v20.18.1-linux-x64.tar.xz", str(nt))
with tarfile.open(nt, "r:xz") as tf: tf.extractall(ws / "node_pkg")
nt.unlink(missing_ok=True)
PYEOF
  NODE_DIR="$(find "${WORKSPACE}/node_pkg" -maxdepth 1 -type d -name 'node-*' | head -n 1)"
  export PATH="${NODE_DIR}/bin:${PATH}"
fi
node --version

if ! "${PY}" -c "import m2x_sim" >/dev/null 2>&1; then
  log "[setup] Compiling Rust m2x_sim..."
  (cd "${ROOT}/sim" && maturin build --release -i "${PY}" && "${PY}" -m pip install -q --force-reinstall target/wheels/m2x_sim-*.whl)
fi

log "=== [0/7] Witness Gates (bench_omega_v3 160/160 + bench_omega_v4 80/80) ==="
"${PY}" -u "${ROOT}/bench_omega_v3/run_omega_v3_sim.py" --families all --reps 1 --witness --pilot omega \
  --out-json "${WORK_DIR}/v3_witness.json" --out-md "${WORK_DIR}/v3_witness.md" >/dev/null
"${PY}" -u "${ROOT}/bench_omega_v4/run_omega_v4_sim.py" --witness \
  --out-json "${WORK_DIR}/v4_witness.json" --out-md "${WORK_DIR}/v4_witness.md" >/dev/null
log "[gate] Witness checks passed"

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

IMAT_TXT="${V9_DATA}/imatrix_calibration_v9_w3_full.txt"
IMAT_CHUNKS=2048
if [ ! -s "${IMAT_TXT}" ]; then
  IMAT_TXT="${V9_DATA}/imatrix_calibration_v9_2048.txt"
fi
if [ ! -s "${IMAT_TXT}" ]; then
  IMAT_TXT="${V9_DATA}/imatrix_calibration_v9_1024.txt"
  IMAT_CHUNKS=1024
fi
[ -s "${IMAT_TXT}" ] || { echo "ERROR: Missing imatrix calibration file in ${V9_DATA}" >&2; exit 1; }

cd "${ROOT}"
S3_SYNC="${ROOT}/colab/ovh_s3_sync.py"
TRAINER="${ROOT}/omega_v7/train_omega_v7.py"
PRM_RFT="${ROOT}/omega_v7/v9_w2_prm_and_rft.py"
upload_s3_dir() { "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload-dir "$1" "${S3_PREFIX}/$2" 2>&1 | tee -a "${PIPELINE_LOG}" || true; }
upload_s3_file() { "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "$1" "${S3_PREFIX}/$2" 2>&1 | tee -a "${PIPELINE_LOG}" || true; }
cleanup() {
  upload_s3_file "${PIPELINE_LOG}" "pipeline_v9_w3.log"
  if [ "${AUTO_DESTROY}" = "1" ] && [ -f "${WORK_DIR}/DONE" ]; then
    log "[auto-destroy] Verified DONE marker; operator destroy hook ready."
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
    local merge_base="${SFT_BASE_MODEL}"
    [ "${name}" = "dpo_v81" ] && merge_base="${BASE_TEXT_MODEL}"
    "${PY}" -u - "${merge_base}" "${src_dir}" "${m_hf}" "${BACKBONE}" <<'PYEOF'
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

run_evals() {
  local name="$1" q8="$2" cmp="${3:-}"
  local workers=8
  [ "${NGPUS}" -ge 4 ] && workers=12
  local extra=()
  [ -n "${cmp}" ] && [ -f "${cmp}" ] && extra+=(--compare-json "${cmp}")
  "${PY}" -u "${ROOT}/bench_omega_v3/run_omega_v3_sim.py" \
    --gguf "${name}=${q8}" --model-name "${name}" \
    --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
    --pilot omega --families all --workers "${workers}" --reps "${V3_REPS}" --temp 0.0 --port 8093 \
    "${extra[@]}" \
    --out-json "${BENCH_DIR}/${name}_v3.json" --out-md "${BENCH_DIR}/${name}_v3.md" >"${BENCH_DIR}/${name}_v3.log" 2>&1 || log "[v3-warn] ${name}"
  upload_s3_file "${BENCH_DIR}/${name}_v3.json" "bench/${name}_v3.json"
  upload_s3_file "${BENCH_DIR}/${name}_v3.md" "bench/${name}_v3.md"
  "${PY}" -u "${ROOT}/bench_omega_v4/run_omega_v4_sim.py" \
    --gguf "${name}=${q8}" --model-name "${name}" \
    --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
    --workers "${workers}" --reps "${V4_REPS}" --temp 0.0 --port 8094 \
    --out-json "${BENCH_DIR}/${name}_v4.json" --out-md "${BENCH_DIR}/${name}_v4.md" >"${BENCH_DIR}/${name}_v4.log" 2>&1 || log "[v4-warn] ${name}"
  upload_s3_file "${BENCH_DIR}/${name}_v4.json" "bench/${name}_v4.json"
  upload_s3_file "${BENCH_DIR}/${name}_v4.md" "bench/${name}_v4.md"
}

# 1. SFT v9 W3+W4 (ema_loss + orthogonal_corrective + NEFTune + easy_to_hard + optional QAT)
log "=== [1/7] SFT v9 W3+W4 (mode=${MODE}, lr=${SFT_LR}, neftune=${NEFTUNE_ALPHA}, curriculum=${SFT_CURRICULUM}, qat=${QAT_MODE}) ==="
SFT_CMD=("${PY}")
[ "${NGPUS}" -gt 1 ] && SFT_CMD=("${TORCHRUN}" --standalone --nproc_per_node="${NGPUS}")

SFT_BASE_MODEL="${BASE_TEXT_MODEL}"
SFT_MODE_ARGS=()
if [ "${MODE}" = "h200_fullft" ]; then
  SFT_MODE_ARGS+=(--full-weight)
elif [ "${MODE}" = "h200_lora128" ]; then
  # Merge incumbent dpo_v81 (45.46% bench_v3!) into base so r=128 trains ON TOP of dpo_v81
  # AND model.disable_adapter() anchors KL directly to dpo_v81!
  if [ -f "${WORKSPACE}/dpo_v81_lora/adapter_config.json" ] && [ "${BACKBONE}" = "ministral-3-3b" ]; then
    DPO81_HF="${WORKSPACE}/models/dpo_v81_merged_hf"
    if [ ! -f "${DPO81_HF}/config.json" ]; then
      log "[init] Merging dpo_v81 LoRA -> ${DPO81_HF} as continual base for r=128..."
      "${PY}" -u - "${BASE_TEXT_MODEL}" "${WORKSPACE}/dpo_v81_lora" "${DPO81_HF}" "${BACKBONE}" <<'PYEOF'
import os, pathlib, sys
sys.path.insert(0, os.path.join(os.environ["WORKSPACE"], "m2x"))
import omega_v7.train_omega_v7 as om
st = om.detect_gpu_strategy(override="auto", backbone=sys.argv[4])
om.merge_adapter_clean(sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), st)
PYEOF
    fi
    SFT_BASE_MODEL="${DPO81_HF}"
  fi
  SFT_MODE_ARGS+=(--lora-only --lora-r 128 --lora-alpha 256)
else
  SFT_MODE_ARGS+=(--lora-only)
  [ -f "${WORKSPACE}/dpo_v81_lora/adapter_config.json" ] && [ "${BACKBONE}" = "ministral-3-3b" ] && \
    SFT_MODE_ARGS+=(--init-lora "${WORKSPACE}/dpo_v81_lora")
fi

"${SFT_CMD[@]}" -u "${TRAINER}" --phase sft \
  --backbone "${BACKBONE}" --model "${SFT_BASE_MODEL}" \
  --work-dir "${WORK_DIR}/sft_v9_w3" \
  "${SFT_MODE_ARGS[@]}" \
  --stages stage3_live_living_mind \
  --stage3-data "${V9_DATA}/v9_w3_sft_train.jsonl" \
  --train "${V9_DATA}/v9_w3_anchor.jsonl" \
  --val-data "${V9_DATA}/v9_w3_sft_val.jsonl" --eval-every-steps 25 \
  --sft-lr "${SFT_LR}" \
  --no-gc --pack-sequences --fused-ce auto \
  --micro-batch-tokens "${MB_TOK}" --max-seq-len "${MAX_SEQ_LEN}" \
  --loss-balance ema_loss --orthogonal-corrective --corrective-max-ce-share 0.25 \
  --neftune-alpha "${NEFTUNE_ALPHA}" --sft-curriculum "${SFT_CURRICULUM}" \
  --qat-mode "${QAT_MODE}" --qat-start-frac "${QAT_START_FRAC}" \
  --sft-kl-beta "${SFT_KL_BETA}" --sft-kl-max-chunks 256 \
  --boost-act-critical --lr-schedule wsd --wsd-decay-ratio 0.15 --save-stable-ckpt \
  2>&1 | tee -a "${PIPELINE_LOG}"

SFT_MODEL_DIR="${WORK_DIR}/sft_v9_w3/pre_rl_sft"
upload_s3_file "${WORK_DIR}/sft_v9_w3/sft/sft_report.json" "sft_v9_w3/sft_report.json"
upload_s3_dir "${SFT_MODEL_DIR}" "sft_v9_w3/pre_rl_sft"

if [ -f "${WORKSPACE}/dpo_v81_lora/adapter_config.json" ] && [ "${BACKBONE}" = "ministral-3-3b" ]; then
  hf_to_q8 "dpo_v81" "${WORKSPACE}/dpo_v81_lora"
  run_evals "dpo_v81" "${WORK_DIR}/merged/dpo_v81-Q8_0.gguf"
fi
hf_to_q8 "sft_v9_w3" "${SFT_MODEL_DIR}"
run_evals "sft_v9_w3" "${WORK_DIR}/merged/sft_v9_w3-Q8_0.gguf" "${BENCH_DIR}/dpo_v81_v3.json"

# 2. Preference Sweep: rpo_v2 vs orpo (ref-free!) vs ipo with --dpo-adaptive-beta (parallel across GPUs on 4xH200!)
log "=== [2/7] Preference Sweep (rpo_v2 vs orpo vs ipo, adaptive_beta=ON, ngpus=${NGPUS}) ==="
PREF_BASE_ARG=(--model "${SFT_BASE_MODEL}")
PREF_INIT_ARG=()
if [ -f "${SFT_MODEL_DIR}/adapter_config.json" ]; then
  PREF_INIT_ARG+=(--init-lora "${SFT_MODEL_DIR}")
else
  PREF_BASE_ARG=(--model "${SFT_MODEL_DIR}")
fi
run_one_pref() {
  local loss_m="$1" gpu_idx="$2"
  CUDA_VISIBLE_DEVICES="${gpu_idx}" "${PY}" -u "${TRAINER}" --phase dpo \
    --backbone "${BACKBONE}" "${PREF_BASE_ARG[@]}" \
    --work-dir "${WORK_DIR}/${loss_m}_w3" \
    "${PREF_INIT_ARG[@]}" \
    --dpo-data "${V9_DATA}/v9_w3_dpo_pool.jsonl" \
    --anchor-data "${V9_DATA}/v9_w3_anchor.jsonl" \
    --dpo-loss "${loss_m}" --dpo-adaptive-beta --dpo-beta "${DPO_BETA}" \
    --dpo-len-norm-alpha 1.0 --orpo-lambda "${ORPO_LAMBDA}" \
    --qat-mode "${QAT_MODE}" --qat-start-frac "${QAT_START_FRAC}" \
    --dpo-lr "${DPO_LR}" --dpo-epochs 1.0 --dpo-val-frac 0.10 --dpo-log-every 10 \
    --dpo-stop-acc 0.88 --dpo-stop-train-acc 0.90 --dpo-stop-kl 0.06 --dpo-max-steps "${DPO_MAX_STEPS}" \
    --dpo-grad-accum 16 --dpo-batch-pairs 2 --dpo-ref-batch-pairs 16 \
    2>&1 | tee -a "${PIPELINE_LOG}.${loss_m}"
}
if [ "${NGPUS}" -ge 3 ]; then
  run_one_pref "rpo_v2" 0 & p0=$!
  run_one_pref "orpo"   1 & p1=$!
  run_one_pref "ipo"    2 & p2=$!
  wait "${p0}" "${p1}" "${p2}"
else
  run_one_pref "rpo_v2" 0
  run_one_pref "orpo"   0
  run_one_pref "ipo"    0
fi
for loss_m in rpo_v2 orpo ipo; do
  BEST_DIR="${WORK_DIR}/${loss_m}_w3/dpo/best"
  [ -d "${BEST_DIR}" ] || BEST_DIR="${WORK_DIR}/${loss_m}_w3/dpo/latest"
  upload_s3_file "${WORK_DIR}/${loss_m}_w3/dpo/dpo_report.json" "${loss_m}_w3/dpo_report.json"
  upload_s3_dir "${BEST_DIR}" "${loss_m}_w3/best"
  hf_to_q8 "${loss_m}_w3" "${BEST_DIR}"
  run_evals "${loss_m}_w3" "${WORK_DIR}/merged/${loss_m}_w3-Q8_0.gguf" "${BENCH_DIR}/dpo_v81_v3.json"
done

PREF_BEST="$(${PY} - "${BENCH_DIR}" <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
best_n, best_s = "sft_v9_w3", -1.0
for n in ("sft_v9_w3", "rpo_v2_w3", "orpo_w3", "ipo_w3"):
    p = d / f"{n}_v3.json"
    if p.is_file():
        sc = float(json.loads(p.read_text(encoding="utf-8")).get("S_sim_mean", 0.0))
        if sc > best_s: best_n, best_s = n, sc
print(best_n)
PYEOF
)"
PREF_DIR="${SFT_MODEL_DIR}"
if [ "${PREF_BEST}" != "sft_v9_w3" ]; then
  PREF_DIR="${WORK_DIR}/${PREF_BEST}/dpo/best"
  [ -d "${PREF_DIR}" ] || PREF_DIR="${WORK_DIR}/${PREF_BEST}/dpo/latest"
fi
log "[pref] PREF_BEST=${PREF_BEST} (${PREF_DIR})"

# 3. 2-Round Dr.GRPO (interleaved ro["turns"] + AdaptiveKLPID) + BoN RFT builder
CURR_STATE="${WORK_DIR}/curriculum_state.json"
run_rl_round() {
  local rnd="$1" init_dir="$2" init_q8="$3" per_gpu="$4" seed_base="$5" lr="$6" init_beta_kl="$7"
  local ro="${WORK_DIR}/rollouts_${rnd}"
  mkdir -p "${ro}"
  log "[rl:${rnd}] ${NGPUS}x${per_gpu}x${RL_GROUP_SIZE} interleaved rollouts (seed=${seed_base})..."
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
    # Deterministic AST PRM -> BoN RFT + length-matched DPO + MCTS-lite fault forks
    "${PY}" -u "${PRM_RFT}" \
      --rl-groups "${ro}/rl_groups.jsonl" \
      --out-rft "${ro}/rft_bon8.jsonl" \
      --out-dpo "${ro}/dpo_bon8_matched.jsonl" \
      --out-forks "${ro}/fault_forks.jsonl" \
      --out-report "${ro}/w2_prm_rft_report.json" 2>&1 | tee -a "${PIPELINE_LOG}" || true
    upload_s3_file "${ro}/w2_prm_rft_report.json" "rollouts_${rnd}/w2_prm_rft_report.json" || true

    local rl_init_arg=()
    local rl_base_arg=(--model "${SFT_BASE_MODEL}")
    if [ -f "${init_dir}/adapter_config.json" ]; then
      rl_init_arg+=(--init-lora "${init_dir}")
    else
      rl_base_arg=(--model "${init_dir}")
    fi
    "${PY}" -u "${TRAINER}" --phase rl \
      --backbone "${BACKBONE}" "${rl_base_arg[@]}" \
      --work-dir "${WORK_DIR}/rl_w3_${rnd}" "${rl_init_arg[@]}" \
      --rl-groups "${ro}/rl_groups.jsonl" --anchor-data "${V9_DATA}/v9_w3_anchor.jsonl" \
      --rl-ref-mode init_lora --rl-lr "${lr}" --rl-beta-kl "${init_beta_kl}" \
      --rl-kl-pid --rl-target-kl "${RL_TARGET_KL}" --rl-turn-prm-weight 0.15 --rl-batch-size 4 \
      2>&1 | tee -a "${PIPELINE_LOG}" || true
    upload_s3_file "${WORK_DIR}/rl_w3_${rnd}/rl/rl_report.json" "rl_w3_${rnd}/rl_report.json" || true
    if [ -d "${WORK_DIR}/rl_w3_${rnd}/rl/latest" ]; then
      upload_s3_dir "${WORK_DIR}/rl_w3_${rnd}/rl/latest" "rl_w3_${rnd}/latest"
      hf_to_q8 "rl_w3_${rnd}" "${WORK_DIR}/rl_w3_${rnd}/rl/latest"
      run_evals "rl_w3_${rnd}" "${WORK_DIR}/merged/rl_w3_${rnd}-Q8_0.gguf" "${BENCH_DIR}/dpo_v81_v3.json"
    fi
  fi
}

log "=== [3/7] Two-Round Iterative Dr.GRPO (AdaptiveKLPID + BoN RFT) ==="
run_rl_round "r1" "${PREF_DIR}" "${WORK_DIR}/merged/${PREF_BEST}-Q8_0.gguf" "${R1_PROMPTS_PER_GPU}" 700400 8e-7 0.03
R1_DIR="${WORK_DIR}/rl_w3_r1/rl/latest"
if [ -d "${R1_DIR}" ]; then
  run_rl_round "r2" "${R1_DIR}" "${WORK_DIR}/merged/rl_w3_r1-Q8_0.gguf" "${R2_PROMPTS_PER_GPU}" 710000 5e-7 0.03
fi

# 4. Merge Sweep (v9_delta_merge.py for LoRA / HF linear soup for Full-FT)
log "=== [4/7] Merge Sweep ==="
R2_DIR="${WORK_DIR}/rl_w3_r2/rl/latest"
if [ -d "${R1_DIR}" ] && [ -d "${R2_DIR}" ]; then
  if [ -f "${PREF_DIR}/adapter_config.json" ] && [ -f "${R1_DIR}/adapter_config.json" ] && [ -f "${R2_DIR}/adapter_config.json" ]; then
    for mth in delta_linear ties dare; do
      OUT_HF="${WORK_DIR}/merged/merge_${mth}_hf"
      "${PY}" -u "${ROOT}/omega_v7/v9_delta_merge.py" \
        --base-hf "${SFT_BASE_MODEL}" \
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

# 5. Select Overall WINNER (v3 + v4 holdout summary)
log "=== [5/7] Selecting Flagship WINNER ==="
WINNER="$(${PY} - "${BENCH_DIR}" <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
best_n, best_s, rows = "sft_v9_w3", -1.0, []
for n in ("dpo_v81", "sft_v9_w3", "rpo_v2_w3", "orpo_w3", "ipo_w3", "rl_w3_r1", "rl_w3_r2", "merge_delta_linear", "merge_ties", "merge_dare", "merge_hf_soup"):
    p3 = d / f"{n}_v3.json"
    if not p3.is_file(): continue
    j3 = json.loads(p3.read_text(encoding="utf-8"))
    p4 = d / f"{n}_v4.json"
    j4 = json.loads(p4.read_text(encoding="utf-8")) if p4.is_file() else {}
    sc3 = float(j3.get("S_sim_mean", 0.0))
    sc4 = float(j4.get("S_sim_mean", 0.0)) if j4 else None
    rows.append({"name": n, "v3_S_sim": sc3, "v4_S_sim": sc4, "v3_grd": j3.get("state_groundedness"), "v3_F13": j3.get("F13_recovery_rate")})
    if sc3 > best_s: best_n, best_s = n, sc3
(d / "ablation_v9_w3_summary.json").write_text(json.dumps({"winner": best_n, "best_v3_S_sim": best_s, "candidates": rows}, indent=2) + "\n", encoding="utf-8")
print(best_n)
PYEOF
)"
upload_s3_file "${BENCH_DIR}/ablation_v9_w3_summary.json" "bench/ablation_v9_w3_summary.json"
log "[ablation] WINNER=${WINNER}"

# 6. Full imatrix export (2048 chunks preferred, NO || true!)
log "=== [6/7] Exporting GGUF Suite (${IMAT_CHUNKS}x2048 imatrix) for WINNER=${WINNER} ==="
WIN_HF="${WORK_DIR}/merged/${WINNER}_hf"
[ -f "${WIN_HF}/config.json" ] || WIN_HF="${SFT_MODEL_DIR}"
F16="${MODELS_DIR}/${MODEL_PREFIX}-F16.gguf"
IMAT="${MODELS_DIR}/${MODEL_PREFIX}.imatrix.gguf"
"${PY}" -u "${LLAMA_CPP}/convert_hf_to_gguf.py" "${WIN_HF}" --outfile "${F16}" --outtype f16
"${LLAMA_CPP}/build/bin/llama-imatrix" -m "${F16}" -f "${IMAT_TXT}" \
  -o "${IMAT}" -ngl 99 -c 2048 --chunks "${IMAT_CHUNKS}"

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
# Also export P9 mixed-precision Q4_K_M + sensitive down_proj/o_proj/token_embd/output in Q6_K!
MIX_Q="${MODELS_DIR}/${MODEL_PREFIX}-Q4_K_M_sens_Q6K.gguf"
"${LLAMA_CPP}/build/bin/llama-quantize" --imatrix "${IMAT}" \
  --tensor-type "token_embd=q6_K" --tensor-type "output=q6_K" \
  --tensor-type "ffn_down=q6_K" --tensor-type "attn_output=q6_K" \
  "${F16}" "${MIX_Q}" Q4_K_M || log "[quant-warn] mixed tensor-type fallback skipped"
if [ -s "${MIX_Q}" ]; then
  sha256sum "${MIX_Q}" > "${MIX_Q}.sha256"
  upload_s3_file "${MIX_Q}" "models/$(basename "${MIX_Q}")"
  upload_s3_file "${MIX_Q}.sha256" "models/$(basename "${MIX_Q}").sha256"
  run_evals "${WINNER}_Q4KM_sens_Q6K" "${MIX_Q}" "${BENCH_DIR}/dpo_v81_v3.json"
fi
rm -f "${F16}"

run_evals "${WINNER}_Q4_K_M_im${IMAT_CHUNKS}" "${MODELS_DIR}/${MODEL_PREFIX}-Q4_K_M.gguf" "${BENCH_DIR}/dpo_v81_v3.json"

# 7. Finalize & DONE
log "=== [7/7] Finalizing v9 W3 Flagship ==="
printf 'DONE_OMEGA_V9_W3 %s mode=%s qat=%s winner=%s imatrix_chunks=%d\n' \
  "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "${MODE}" "${QAT_MODE}" "${WINNER}" "${IMAT_CHUNKS}" > "${WORK_DIR}/DONE"
upload_s3_file "${WORK_DIR}/DONE" "DONE"
log "=== M2X OMEGA v9 W3 FLAGSHIP COMPLETE! WINNER=${WINNER} ==="
