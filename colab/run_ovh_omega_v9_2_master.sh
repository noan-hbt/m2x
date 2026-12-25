#!/usr/bin/env bash
# ==============================================================================
# M2X OMEGA v9.2 — Next-Gen 4x H200 Master Pipeline (Empirical v9.1 Winners!)
# ==============================================================================
# Built directly from verified 4x H200 v9.1 results (dbb420e9):
#   - sft_v9_w3 (lr=4e-5, r=128) overfit to loss=0.012, F07 52.8->13.9%
#     -> FIXED: v9_2_replay_balancer.py hard family floors (F07>=10%, F11>=8%,
#               F12>=8%, F13>=12%, F04>=10%, F01>=8%, F08>=8%, F09>=8%,
#               replay>=30%) + gentle continual SFT lr=1e-5 + NEFTune 5.0 + WSD!
#   - ORPO ref-free beat RPO_v2 & IPO AND ran 7.6x faster (208s vs 1,583s)
#     -> FIXED: single fast ref-free ORPO stage (--dpo-loss orpo)!
#   - Full-weight Dr.GRPO (rl_w3_r1) broke ALL-TIME record (46.42%, +2.71pp SIG
#     vs dpo_v81, 0 rollbacks, 221/221 active groups!)
#     -> UPGRADED: 3-round FAST full-weight Dr.GRPO (--rl-batch-size 32 --no-gc
#                  --rl-snap-every 25 --rl-kl-pid --rl-turn-prm-weight 0.15)!
#   - HF weight-space soup across {orpo_v92, rl_r1, rl_r2, rl_r3}
#   - Dual eval: bench_omega_v3 (160x3) + bench_omega_v4 (80x3)
#   - Full imatrix 2048 export: Q8_0 / Q6_K / Q5_K_M / Q4_K_M / Q4_K_M_sens_Q6K
#
# DO NOT launch without explicit cloud budget approval.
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

NGPUS="${NGPUS:-4}"
BACKBONE="${BACKBONE:-ministral-3-3b}"
S3_PREFIX="${S3_PREFIX:-omega_v9_2_h200}"
LAUNCH_S3_PREFIX="${LAUNCH_S3_PREFIX:-omega_v9_2_launch}"
DPO_V81_S3="${DPO_V81_S3:-omega_v81/dpo_v81/latest}"
RL_BASE_S3="${RL_BASE_S3:-omega_v9_w3_h200_lora128/rl_w3_r1/hf}"
MODEL_PREFIX="${MODEL_PREFIX:-m2x_omega_v9_2}"
AUTO_DESTROY="${AUTO_DESTROY:-0}"

# Verified v9.2 hyperparameters
SFT_LR="${SFT_LR:-1e-5}"
SFT_KL_BETA="${SFT_KL_BETA:-0.04}"
NEFTUNE_ALPHA="${NEFTUNE_ALPHA:-5.0}"
SFT_CURRICULUM="${SFT_CURRICULUM:-easy_to_hard}"
MB_TOK="${MB_TOK:-8192}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-4096}"
REPLAY_FLOOR="${REPLAY_FLOOR:-0.30}"

ORPO_LR="${ORPO_LR:-5e-7}"
ORPO_LAMBDA="${ORPO_LAMBDA:-0.50}"
ORPO_MAX_STEPS="${ORPO_MAX_STEPS:-150}"

RL_BS="${RL_BS:-32}"
RL_SNAP_EVERY="${RL_SNAP_EVERY:-25}"
RL_TARGET_KL="${RL_TARGET_KL:-0.025}"
RL_PRM_W="${RL_PRM_W:-0.15}"
RL_GROUP_SIZE="${RL_GROUP_SIZE:-8}"
RL_SLOTS_PER_GPU="${RL_SLOTS_PER_GPU:-12}"
R1_PROMPTS_PER_GPU="${R1_PROMPTS_PER_GPU:-64}"
R2_PROMPTS_PER_GPU="${R2_PROMPTS_PER_GPU:-64}"
R3_PROMPTS_PER_GPU="${R3_PROMPTS_PER_GPU:-48}"
V3_REPS="${V3_REPS:-3}"
V4_REPS="${V4_REPS:-3}"

usage() {
  cat <<'EOF'
Usage: bash colab/run_ovh_omega_v9_2_master.sh [OPTIONS]
  --ngpus <int>                 Number of H200 GPUs (default: 4)
  --s3-prefix <prefix>          OVH S3 output prefix (default: omega_v9_2_h200)
  --launch-s3-prefix <prefix>   OVH S3 bundle prefix (default: omega_v9_2_launch)
  --sft-lr <float>              Continual SFT LR (default: 1e-5)
  --orpo-lambda <float>         ORPO odds-ratio weight (default: 0.50)
  --rl-batch-size <int>         Full-weight Dr.GRPO batch size (default: 32)
  --rl-snap-every <int>         Rollback snapshot cadence in groups (default: 25)
  --rl-prm-weight <float>       Turn-level PRM advantage blend weight (default: 0.15)
  --auto-destroy                Explicit opt-in VM destroy after verified DONE
  -h, --help                    Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --ngpus)            NGPUS="$2"; shift 2 ;;
    --s3-prefix)        S3_PREFIX="$2"; shift 2 ;;
    --launch-s3-prefix) LAUNCH_S3_PREFIX="$2"; shift 2 ;;
    --sft-lr)           SFT_LR="$2"; shift 2 ;;
    --orpo-lambda)      ORPO_LAMBDA="$2"; shift 2 ;;
    --rl-batch-size)    RL_BS="$2"; shift 2 ;;
    --rl-snap-every)    RL_SNAP_EVERY="$2"; shift 2 ;;
    --rl-prm-weight)    RL_PRM_W="$2"; shift 2 ;;
    --auto-destroy)     AUTO_DESTROY="1"; shift 1 ;;
    -h|--help)          usage; exit 0 ;;
    *) echo "ERROR: Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

WORK_DIR="${WORKSPACE}/runs/omega_v9_2"
MODELS_DIR="${WORKSPACE}/models/omega_v9_2"
ROOT="${WORKSPACE}/m2x"
V92_DATA="${WORK_DIR}/v9_2_data"
BENCH_DIR="${WORK_DIR}/bench"
LLAMA_CPP="${WORKSPACE}/llama.cpp"
BASE_TEXT_MODEL="${WORKSPACE}/models/ministral_3b_text"
PIPELINE_LOG="${WORK_DIR}/pipeline_v9_2.log"
OVH_S3_CREDS="${WORKSPACE}/.ovh_s3_creds.json"

mkdir -p "${WORK_DIR}" "${MODELS_DIR}" "${V92_DATA}" "${BENCH_DIR}" "${WORKSPACE}/runs"
cd "${WORKSPACE}"

log() {
  local ts msg
  ts="$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  msg="[${ts}] $*"
  printf '%s\n' "${msg}" | tee -a "${PIPELINE_LOG}"
}

log "=== M2X OMEGA v9.2 MASTER (${NGPUS}xH200, sft_lr=${SFT_LR}, orpo=ref-free, rl_bs=${RL_BS}, snap=${RL_SNAP_EVERY}) ==="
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
launch_pfx = os.environ.get("LAUNCH_S3_PREFIX", "omega_v9_2_launch")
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

arc = ws / "m2x_repo_v9_2.tar.gz"
dl_retry(f"{launch_pfx}/m2x_repo.tar.gz", arc)
m2x = ws / "m2x"; m2x.mkdir(parents=True, exist_ok=True)
with tarfile.open(arc, "r:gz") as tf: tf.extractall(m2x)
arc.unlink(missing_ok=True)

dd = ws / "runs" / "omega_v9_2" / "v9_2_data"
dd.mkdir(parents=True, exist_ok=True)
for fn in (
    "v9_2_sft_raw.jsonl", "v9_2_replay_sft.jsonl", "v9_sft_val.jsonl",
    "v9_2_dpo_raw.jsonl", "v9_2_replay_dpo.jsonl", "v9_anchor.jsonl",
    "imatrix_calibration_v9_2048.txt",
):
    dl_retry(f"{launch_pfx}/v9_2_data/{fn}", dd / fn)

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

if [ ! -x "${LLAMA_CPP}/build/bin/llama-server" ]; then
  CC_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' .')"
  cmake -S "${LLAMA_CPP}" -B "${LLAMA_CPP}/build" \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CC_ARCH}" -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
  cmake --build "${LLAMA_CPP}/build" --target llama-server llama-quantize llama-imatrix -j "$(nproc)"
fi

if [ ! -f "${BASE_TEXT_MODEL}/config.json" ]; then
  "${PY}" -u "${ROOT}/sft/extract_text.py" --model "mistralai/Ministral-3-3B-Base-2512" --out "${BASE_TEXT_MODEL}"
fi

cd "${ROOT}"
S3_SYNC="${ROOT}/colab/ovh_s3_sync.py"
TRAINER="${ROOT}/omega_v7/train_omega_v7.py"
BALANCER="${ROOT}/omega_v7/v9_2_replay_balancer.py"
PRM_RFT="${ROOT}/omega_v7/v9_w2_prm_and_rft.py"
IMAT_TXT="${V92_DATA}/imatrix_calibration_v9_2048.txt"

upload_s3_dir() { "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload-dir "$1" "${S3_PREFIX}/$2" 2>&1 | tee -a "${PIPELINE_LOG}" || true; }
upload_s3_file() { "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "$1" "${S3_PREFIX}/$2" 2>&1 | tee -a "${PIPELINE_LOG}" || true; }
cleanup() {
  upload_s3_file "${PIPELINE_LOG}" "pipeline_v9_2.log"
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

export_gguf_suite() {
  local hf_dir="$1" prefix="$2" out_s3_sub="$3"
  local f16="${MODELS_DIR}/${prefix}-F16.gguf"
  local imat="${MODELS_DIR}/${prefix}.imatrix.gguf"
  log "[export] ${prefix}: F16 -> imatrix 2048 -> Q8_0 / Q6_K / Q5_K_M / Q4_K_M / Q4_K_M_sens_Q6K"
  "${PY}" -u "${LLAMA_CPP}/convert_hf_to_gguf.py" "${hf_dir}" --outfile "${f16}" --outtype f16
  "${LLAMA_CPP}/build/bin/llama-quantize" "${f16}" "${MODELS_DIR}/${prefix}-Q8_0.gguf" Q8_0
  sha256sum "${MODELS_DIR}/${prefix}-Q8_0.gguf" > "${MODELS_DIR}/${prefix}-Q8_0.gguf.sha256"
  upload_s3_file "${MODELS_DIR}/${prefix}-Q8_0.gguf" "${out_s3_sub}/${prefix}-Q8_0.gguf"
  upload_s3_file "${MODELS_DIR}/${prefix}-Q8_0.gguf.sha256" "${out_s3_sub}/${prefix}-Q8_0.gguf.sha256"

  "${LLAMA_CPP}/build/bin/llama-imatrix" -m "${f16}" -f "${IMAT_TXT}" -o "${imat}" -ngl 99 -c 2048 --chunks 2048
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
    "${f16}" "${mix_q}" Q4_K_M
  sha256sum "${mix_q}" > "${mix_q}.sha256"
  upload_s3_file "${mix_q}" "${out_s3_sub}/$(basename "${mix_q}")"
  upload_s3_file "${mix_q}.sha256" "${out_s3_sub}/$(basename "${mix_q}").sha256"
  rm -f "${f16}"
}

# [0/6] Witness Gates + Hard Stratified Replay Quota Balancing (FAILS LOUDLY if ANY floor misses!)
log "=== [0/6] Witness Gates + v9_2_replay_balancer.py Hard Floor Checks ==="
"${PY}" -u "${ROOT}/bench_omega_v3/run_omega_v3_sim.py" --families all --reps 1 --witness --pilot omega \
  --out-json "${WORK_DIR}/v3_witness.json" --out-md "${WORK_DIR}/v3_witness.md" >/dev/null
"${PY}" -u "${ROOT}/bench_omega_v4/run_omega_v4_sim.py" --witness \
  --out-json "${WORK_DIR}/v4_witness.json" --out-md "${WORK_DIR}/v4_witness.md" >/dev/null

"${PY}" -u "${BALANCER}" \
  --input "${V92_DATA}/v9_2_sft_raw.jsonl" \
  --replay "${V92_DATA}/v9_2_replay_sft.jsonl" \
  --out "${V92_DATA}/v9_2_sft_balanced.jsonl" \
  --out-report "${V92_DATA}/sft_balance_report.json" \
  --replay-floor "${REPLAY_FLOOR}" --max-upsample 3.0 --seed 20260902
upload_s3_file "${V92_DATA}/sft_balance_report.json" "data/sft_balance_report.json"

"${PY}" -u "${BALANCER}" \
  --input "${V92_DATA}/v9_2_dpo_raw.jsonl" \
  --replay "${V92_DATA}/v9_2_replay_dpo.jsonl" \
  --out "${V92_DATA}/v9_2_dpo_balanced.jsonl" \
  --out-report "${V92_DATA}/dpo_balance_report.json" \
  --replay-floor "${REPLAY_FLOOR}" --max-upsample 3.0 --seed 20260903
upload_s3_file "${V92_DATA}/dpo_balance_report.json" "data/dpo_balance_report.json"

# [1/6] Continual SFT v9.2 (gentle lr=1e-5, full-weight FSDP, ema_loss, NEFTune 5.0, easy_to_hard)
log "=== [1/6] ${NGPUS}xH200 Full-Weight SFT v9.2 (lr=${SFT_LR}, kl_beta=${SFT_KL_BETA}) ==="
INIT_BASE_HF="${BASE_TEXT_MODEL}"
if [ -f "${WORKSPACE}/dpo_v81_lora/adapter_config.json" ]; then
  INIT_BASE_HF="${WORK_DIR}/merged/dpo_v81_hf"
  "${PY}" -u - "${BASE_TEXT_MODEL}" "${WORKSPACE}/dpo_v81_lora" "${INIT_BASE_HF}" "${BACKBONE}" <<'PYEOF'
import os, pathlib, sys
sys.path.insert(0, os.path.join(os.environ["WORKSPACE"], "m2x"))
import omega_v7.train_omega_v7 as om
st = om.detect_gpu_strategy(override="auto", backbone=sys.argv[4])
om.merge_adapter_clean(sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), st)
PYEOF
  hf_to_q8 "dpo_v81" "${INIT_BASE_HF}"
  run_evals "dpo_v81" "${WORK_DIR}/merged/dpo_v81-Q8_0.gguf"
fi

"${TORCHRUN}" --standalone --nproc_per_node="${NGPUS}" "${TRAINER}" --phase sft \
  --backbone "${BACKBONE}" --model "${INIT_BASE_HF}" \
  --work-dir "${WORK_DIR}/sft_v9_2" \
  --full-weight \
  --stages stage3_live_living_mind \
  --stage3-data "${V92_DATA}/v9_2_sft_balanced.jsonl" \
  --train "${V92_DATA}/v9_anchor.jsonl" \
  --val-data "${V92_DATA}/v9_sft_val.jsonl" --eval-every-steps 25 \
  --sft-lr "${SFT_LR}" \
  --no-gc --pack-sequences --fused-ce auto \
  --micro-batch-tokens "${MB_TOK}" --max-seq-len "${MAX_SEQ_LEN}" \
  --loss-balance ema_loss --orthogonal-corrective --corrective-max-ce-share 0.25 \
  --neftune-alpha "${NEFTUNE_ALPHA}" --sft-curriculum "${SFT_CURRICULUM}" \
  --sft-kl-beta "${SFT_KL_BETA}" --sft-kl-max-chunks 256 \
  --boost-act-critical --lr-schedule wsd --wsd-decay-ratio 0.20 --save-stable-ckpt \
  2>&1 | tee -a "${PIPELINE_LOG}"

SFT_HF="${WORK_DIR}/sft_v9_2/pre_rl_sft"
upload_s3_file "${WORK_DIR}/sft_v9_2/sft/sft_report.json" "sft_v9_2/sft_report.json"
hf_to_q8 "sft_v9_2" "${SFT_HF}"
run_evals "sft_v9_2" "${WORK_DIR}/merged/sft_v9_2-Q8_0.gguf" "${BENCH_DIR}/dpo_v81_v3.json"

# [2/6] Fast Ref-Free ORPO (7.6x faster than RPO_v2/IPO!)
log "=== [2/6] Ref-Free ORPO v9.2 (lambda=${ORPO_LAMBDA}, lr=${ORPO_LR}, max_steps=${ORPO_MAX_STEPS}) ==="
"${PY}" -u "${TRAINER}" --phase dpo \
  --backbone "${BACKBONE}" --model "${SFT_HF}" --full-ft-single \
  --work-dir "${WORK_DIR}/orpo_v9_2" \
  --dpo-data "${V92_DATA}/v9_2_dpo_balanced.jsonl" \
  --anchor-data "${V92_DATA}/v9_anchor.jsonl" \
  --dpo-loss orpo --orpo-lambda "${ORPO_LAMBDA}" \
  --dpo-lr "${ORPO_LR}" --dpo-epochs 1.0 --dpo-val-frac 0.10 --dpo-log-every 10 \
  --dpo-stop-acc 0.88 --dpo-stop-train-acc 0.90 --dpo-stop-kl 0.06 --dpo-max-steps "${ORPO_MAX_STEPS}" \
  --dpo-grad-accum 16 --dpo-batch-pairs 4 \
  2>&1 | tee -a "${PIPELINE_LOG}"

ORPO_HF="${WORK_DIR}/orpo_v9_2/dpo/best"
[ -f "${ORPO_HF}/config.json" ] || ORPO_HF="${WORK_DIR}/orpo_v9_2/dpo/latest"
upload_s3_file "${WORK_DIR}/orpo_v9_2/dpo/dpo_report.json" "orpo_v9_2/dpo_report.json"
hf_to_q8 "orpo_v9_2" "${ORPO_HF}"
run_evals "orpo_v9_2" "${WORK_DIR}/merged/orpo_v9_2-Q8_0.gguf" "${BENCH_DIR}/dpo_v81_v3.json"

# [3/6] 3-Round FAST Full-Weight Dr.GRPO (--rl-batch-size 32 --no-gc --rl-snap-every 25)
CURR_STATE="${WORK_DIR}/curriculum_state.json"
run_rl_round() {
  local rnd="$1" init_hf="$2" init_q8="$3" per_gpu="$4" seed_base="$5" lr="$6" init_beta_kl="$7"
  local ro="${WORK_DIR}/rollouts_${rnd}"
  mkdir -p "${ro}"
  log "[rl:${rnd}] ${NGPUS}x${per_gpu}x${RL_GROUP_SIZE} parallel interleaved rollouts..."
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
    "${PY}" -u "${PRM_RFT}" \
      --rl-groups "${ro}/rl_groups.jsonl" \
      --out-rft "${ro}/rft_bon8.jsonl" \
      --out-dpo "${ro}/dpo_bon8_matched.jsonl" \
      --out-forks "${ro}/fault_forks.jsonl" \
      --out-report "${ro}/w2_prm_rft_report.json" 2>&1 | tee -a "${PIPELINE_LOG}" || true
    upload_s3_file "${ro}/w2_prm_rft_report.json" "rollouts_${rnd}/w2_prm_rft_report.json" || true

    "${PY}" -u "${TRAINER}" --phase rl \
      --backbone "${BACKBONE}" --model "${init_hf}" --full-ft-single \
      --work-dir "${WORK_DIR}/rl_v9_2_${rnd}" \
      --rl-groups "${ro}/rl_groups.jsonl" --anchor-data "${V92_DATA}/v9_anchor.jsonl" \
      --rl-ref-mode init_lora --rl-lr "${lr}" --rl-beta-kl "${init_beta_kl}" \
      --rl-kl-pid --rl-target-kl "${RL_TARGET_KL}" --rl-turn-prm-weight "${RL_PRM_W}" \
      --no-gc --rl-batch-size "${RL_BS}" --rl-snap-every "${RL_SNAP_EVERY}" \
      2>&1 | tee -a "${PIPELINE_LOG}" || true
    upload_s3_file "${WORK_DIR}/rl_v9_2_${rnd}/rl/rl_report.json" "rl_v9_2_${rnd}/rl_report.json" || true
    if [ -f "${WORK_DIR}/rl_v9_2_${rnd}/rl/latest/config.json" ]; then
      hf_to_q8 "rl_v9_2_${rnd}" "${WORK_DIR}/rl_v9_2_${rnd}/rl/latest"
      run_evals "rl_v9_2_${rnd}" "${WORK_DIR}/merged/rl_v9_2_${rnd}-Q8_0.gguf" "${BENCH_DIR}/dpo_v81_v3.json"
    fi
  fi
}

log "=== [3/6] 3-Round FAST Full-Weight Dr.GRPO (bs=${RL_BS}, no-gc, snap=${RL_SNAP_EVERY}, prm_w=${RL_PRM_W}) ==="
run_rl_round "r1" "${ORPO_HF}" "${WORK_DIR}/merged/orpo_v9_2-Q8_0.gguf" "${R1_PROMPTS_PER_GPU}" 700400 8e-7 0.03
R1_HF="${WORK_DIR}/rl_v9_2_r1/rl/latest"
if [ -f "${R1_HF}/config.json" ]; then
  run_rl_round "r2" "${R1_HF}" "${WORK_DIR}/merged/rl_v9_2_r1-Q8_0.gguf" "${R2_PROMPTS_PER_GPU}" 710000 6e-7 0.03
fi
R2_HF="${WORK_DIR}/rl_v9_2_r2/rl/latest"
if [ -f "${R2_HF}/config.json" ]; then
  run_rl_round "r3" "${R2_HF}" "${WORK_DIR}/merged/rl_v9_2_r2-Q8_0.gguf" "${R3_PROMPTS_PER_GPU}" 718000 4e-7 0.035
fi
R3_HF="${WORK_DIR}/rl_v9_2_r3/rl/latest"

# [4/6] HF Weight-Space Checkpoint Soup Sweep
log "=== [4/6] HF Checkpoint Soup Sweep ==="
if [ -f "${R1_HF}/config.json" ] && [ -f "${R2_HF}/config.json" ] && [ -f "${R3_HF}/config.json" ]; then
  SOUP_EQ="${WORK_DIR}/merged/soup_r123_eq_hf"
  "${PY}" -u "${TRAINER}" --phase merge \
    --merge-models "${R1_HF},${R2_HF},${R3_HF}" \
    --merge-weights "0.34,0.33,0.33" --out-merged "${SOUP_EQ}" || true
  if [ -f "${SOUP_EQ}/config.json" ]; then
    hf_to_q8 "soup_r123_eq" "${SOUP_EQ}"
    run_evals "soup_r123_eq" "${WORK_DIR}/merged/soup_r123_eq-Q8_0.gguf" "${BENCH_DIR}/dpo_v81_v3.json"
  fi
  SOUP_4="${WORK_DIR}/merged/soup_orpo_r123_hf"
  "${PY}" -u "${TRAINER}" --phase merge \
    --merge-models "${ORPO_HF},${R1_HF},${R2_HF},${R3_HF}" \
    --merge-weights "0.15,0.25,0.30,0.30" --out-merged "${SOUP_4}" || true
  if [ -f "${SOUP_4}/config.json" ]; then
    hf_to_q8 "soup_orpo_r123" "${SOUP_4}"
    run_evals "soup_orpo_r123" "${WORK_DIR}/merged/soup_orpo_r123-Q8_0.gguf" "${BENCH_DIR}/dpo_v81_v3.json"
  fi
fi

# [5/6] Select Overall WINNER
log "=== [5/6] Selecting v9.2 WINNER ==="
WINNER="$(${PY} - "${BENCH_DIR}" <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
best_n, best_s, rows = "orpo_v9_2", -1.0, []
for n in ("dpo_v81", "sft_v9_2", "orpo_v9_2", "rl_v9_2_r1", "rl_v9_2_r2", "rl_v9_2_r3", "soup_r123_eq", "soup_orpo_r123"):
    p3 = d / f"{n}_v3.json"
    if not p3.is_file(): continue
    j3 = json.loads(p3.read_text(encoding="utf-8"))
    p4 = d / f"{n}_v4.json"
    j4 = json.loads(p4.read_text(encoding="utf-8")) if p4.is_file() else {}
    sc3 = float(j3.get("S_sim_mean", 0.0))
    sc4 = float(j4.get("S_sim_mean", 0.0)) if j4 else None
    rows.append({"name": n, "v3_S_sim": sc3, "v4_S_sim": sc4, "v3_grd": j3.get("state_groundedness"), "v3_F13": j3.get("F13_recovery_rate")})
    if sc3 > best_s: best_n, best_s = n, sc3
(d / "ablation_v9_2_summary.json").write_text(json.dumps({"winner": best_n, "best_v3_S_sim": best_s, "candidates": rows}, indent=2) + "\n", encoding="utf-8")
print(best_n)
PYEOF
)"
upload_s3_file "${BENCH_DIR}/ablation_v9_2_summary.json" "bench/ablation_v9_2_summary.json"
log "[ablation] WINNER=${WINNER}"

# [6/6] Export WINNER with imatrix 2048 + Q4_K_M_sens_Q6K
WIN_HF="${ORPO_HF}"
case "${WINNER}" in
  sft_v9_2)       WIN_HF="${SFT_HF}" ;;
  orpo_v9_2)      WIN_HF="${ORPO_HF}" ;;
  rl_v9_2_r1)     WIN_HF="${R1_HF}" ;;
  rl_v9_2_r2)     WIN_HF="${R2_HF}" ;;
  rl_v9_2_r3)     WIN_HF="${R3_HF}" ;;
  soup_r123_eq)   WIN_HF="${WORK_DIR}/merged/soup_r123_eq_hf" ;;
  soup_orpo_r123) WIN_HF="${WORK_DIR}/merged/soup_orpo_r123_hf" ;;
esac
export_gguf_suite "${WIN_HF}" "${MODEL_PREFIX}" "models"
run_evals "${WINNER}_Q4KM_sens_Q6K" "${MODELS_DIR}/${MODEL_PREFIX}-Q4_K_M_sens_Q6K.gguf" "${BENCH_DIR}/dpo_v81_v3.json"

printf 'DONE_OMEGA_V9_2 %s winner=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "${WINNER}" > "${WORK_DIR}/DONE"
upload_s3_file "${WORK_DIR}/DONE" "DONE"
log "=== M2X OMEGA v9.2 MASTER COMPLETE! WINNER=${WINNER} ==="
