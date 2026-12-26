#!/usr/bin/env bash
# ==============================================================================
# M2X OMEGA v9.3 — 1x H100 80GB (OVH2 GRA) Autonomous Training Pipeline
# ==============================================================================
# Modelled after proven colab/run_ovh_omega_v9_1_turbo.sh:
#   - [0/6] Witness gates (v3 160/160 + v4 80/80) + fast Q8_0 baseline of
#           rl_w3_r1 (46.42% record, read-only pull from OVH1 S3 GRA)
#   - [1/6] Surgical Continual SFT v9.3 (from rl_w3_r1, r=64, lr=1e-5,
#           ema_loss, NEFTune=3.0, easy_to_hard, sft_kl_beta=0.05, WSD)
#   - [2/6] Fast Ref-Free ORPO v9.3 (orpo_lambda=0.25, lr=5e-7, max_steps=150)
#   - Auto-select best RL starting checkpoint (rl_w3_r1 vs sft_v9_3 vs orpo_v9_3)
#   - [3/6] 3 FAST Full-Weight Dr.GRPO rounds (r1/r2/r3, --rl-batch-size 32,
#           --no-gc, --rl-snap-every 25, AdaptiveKLPID, prm_w=0.15,
#           --scenario-bank v9_3_rl_bank.jsonl 320 real-Rust CF scenarios!)
#   - [4/6] HF Linear Soup (RL_START + r1 + r2 + r3) -> bench_omega_v3 160x3
#   - [5/6] Pick overall winner -> ablation_v9_3_summary.json + v4 eval
#   - [6/6] Fast imatrix 512 export (Q8_0/Q6_K/Q5_K_M/Q4_K_M/Q4_K_M_sens_Q6K)
#           + SHA256 -> OVH2 S3 upload -> eval WINNER_Q4KM_sens_Q6K -> DONE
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

S3_PREFIX="${S3_PREFIX:-omega_v9_3_h100}"
LAUNCH_S3_PREFIX="${LAUNCH_S3_PREFIX:-omega_v9_3_launch}"
INCUMBENT_S3="${INCUMBENT_S3:-omega_v9_final_h200/rl_w3_r1/latest}"
MODEL_PREFIX="${MODEL_PREFIX:-m2x_omega_v9_3}"
BACKBONE="${BACKBONE:-ministral-3-3b}"

NGPUS=1
RL_SLOTS="${RL_SLOTS:-12}"
RL_BS="${RL_BS:-32}"
SFT_MB="${SFT_MB:-8192}"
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
OVH1_READ_CREDS="${WORKSPACE}/.ovh1_read_s3_creds.json"
BENCH_DIR="${WORK_DIR}/bench"

mkdir -p "${WORK_DIR}" "${MODELS_DIR}" "${V93_DATA}" "${BENCH_DIR}" "${RL_BASE_MODEL}" "${WORKSPACE}/runs"
cd "${WORKSPACE}"

log() {
  local ts msg
  ts="$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  msg="[${ts}] $*"
  printf '%s\n' "${msg}" | tee -a "${PIPELINE_LOG}"
}

log "=== M2X OMEGA v9.3 OVH2 1xH100 START (s3=${S3_PREFIX}, launch=${LAUNCH_S3_PREFIX}) ==="
nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv || true

if [ -n "${OVH2_S3_CREDS_B64:-}" ]; then
  python3 -c 'import base64, os; p=os.path.join(os.environ["WORKSPACE"], ".ovh2_s3_creds.json"); open(p,"wb").write(base64.b64decode(os.environ["OVH2_S3_CREDS_B64"])); os.chmod(p, 0o600)'
  unset OVH2_S3_CREDS_B64
fi
if [ -n "${OVH1_READ_S3_CREDS_B64:-}" ]; then
  python3 -c 'import base64, os; p=os.path.join(os.environ["WORKSPACE"], ".ovh1_read_s3_creds.json"); open(p,"wb").write(base64.b64decode(os.environ["OVH1_READ_S3_CREDS_B64"])); os.chmod(p, 0o600)'
  unset OVH1_READ_S3_CREDS_B64
fi
python3 -c 'import boto3' >/dev/null 2>&1 || python3 -m pip install -q --user boto3

python3 - <<'PYEOF'
import inspect, json, os, pathlib, shutil, tarfile, time, urllib.request, boto3
from botocore.config import Config

ws = pathlib.Path(os.environ["WORKSPACE"])
launch_pfx = os.environ.get("LAUNCH_S3_PREFIX", "omega_v9_3_launch").rstrip("/")
inc_pfx = os.environ.get("INCUMBENT_S3", "omega_v9_final_h200/rl_w3_r1/latest").rstrip("/") + "/"

def make_s3(creds):
    kw = {
        "signature_version": "s3v4",
        "s3": {"addressing_style": "path"},
        "retries": {"max_attempts": 8, "mode": "standard"},
        "connect_timeout": 30,
        "read_timeout": 300,
    }
    sig = inspect.signature(Config.__init__)
    if "request_checksum_calculation" in sig.parameters:
        kw["request_checksum_calculation"] = "when_required"
    if "response_checksum_validation" in sig.parameters:
        kw["response_checksum_validation"] = "when_required"
    return boto3.client(
        "s3",
        endpoint_url=creds["endpoint_url"],
        region_name=creds["region"],
        aws_access_key_id=creds["access_key"],
        aws_secret_access_key=creds["secret_key"],
        config=Config(**kw),
    )

def dl_retry(creds, key, dst, tries=6):
    b = creds["bucket"]
    last = None
    for att in range(1, tries + 1):
        try:
            s3 = make_s3(creds)
            s3.download_file(b, key, str(dst))
            return
        except Exception as e:
            last = e
            print(f"[s3-retry] {key} {att}/{tries}: {type(e).__name__}: {e}", flush=True)
            time.sleep(min(15, 2 * att))
    raise last

def ul_retry(creds, src, key, tries=5):
    b = creds["bucket"]
    last = None
    for att in range(1, tries + 1):
        try:
            s3 = make_s3(creds)
            s3.upload_file(str(src), b, key)
            return
        except Exception as e:
            last = e
            print(f"[s3-ul-retry] {key} {att}/{tries}: {type(e).__name__}: {e}", flush=True)
            time.sleep(min(15, 2 * att))
    raise last

ovh2_creds = json.loads((ws / ".ovh2_s3_creds.json").read_text(encoding="utf-8"))
s3_2 = make_s3(ovh2_creds)

# 1. Code bundle -> /workspace/m2x
arc = ws / "m2x_v9_3_ovh2_bundle.tar.gz"
dl_retry(ovh2_creds, f"{launch_pfx}/m2x_v9_3_ovh2_bundle.tar.gz", arc)
m2x = ws / "m2x"
m2x.mkdir(parents=True, exist_ok=True)
with tarfile.open(arc, "r:gz") as tf:
    tf.extractall(m2x)
arc.unlink(missing_ok=True)
assert (m2x / "sim" / "data" / "mc.json").is_file(), "FATAL: missing sim/data/mc.json!"
print("[s3-dl] m2x_v9_3_ovh2_bundle.tar.gz extracted (mc.json OK)", flush=True)

# 2. Data pack -> /workspace/runs/omega_v9_3/v9_3_data
darc = ws / "v9_3_data_pack.tar.gz"
dl_retry(ovh2_creds, f"{launch_pfx}/v9_3_data_pack.tar.gz", darc)
d_dst = ws / "runs" / "omega_v9_3" / "v9_3_data"
d_dst.mkdir(parents=True, exist_ok=True)
with tarfile.open(darc, "r:gz") as tf:
    tf.extractall(d_dst)
darc.unlink(missing_ok=True)
for fn in (
    "v9_3_sft_balanced.jsonl",
    "v9_3_dpo_balanced.jsonl",
    "v9_sft_val.jsonl",
    "v9_anchor.jsonl",
    "v9_3_rl_bank.jsonl",
    "imatrix_calibration_v9_512.txt",
):
    assert (d_dst / fn).is_file(), f"FATAL: missing {fn} in data pack!"
print("[s3-dl] v9_3_data_pack.tar.gz extracted (all 6 files OK)", flush=True)

# 3. Incumbent rl_w3_r1 HF checkpoint (46.42% record): prefer OVH2 mirror, else read-only pull from OVH1 GRA
inc_dst = ws / "models" / "rl_w3_r1_hf"
inc_dst.mkdir(parents=True, exist_ok=True)
ovh2_base_objs = s3_2.list_objects_v2(Bucket=ovh2_creds["bucket"], Prefix="base_rl_w3_r1/").get("Contents", [])
has_ovh2_base = any(o["Key"].endswith("/config.json") for o in ovh2_base_objs)
ovh1_path = ws / ".ovh1_read_s3_creds.json"
if has_ovh2_base:
    print("[base] Downloading rl_w3_r1 from OVH2 S3 base_rl_w3_r1/...", flush=True)
    for o in ovh2_base_objs:
        fn = o["Key"].split("/")[-1]
        if fn:
            dl_retry(ovh2_creds, o["Key"], inc_dst / fn)
            print(f"[s3-dl] ovh2:base_rl_w3_r1/{fn} ({o['Size']} B)", flush=True)
elif ovh1_path.is_file():
    print(f"[base] Read-only pull rl_w3_r1 from OVH1 S3 GRA ({inc_pfx})...", flush=True)
    ovh1_creds = json.loads(ovh1_path.read_text(encoding="utf-8"))
    s3_1 = make_s3(ovh1_creds)
    objs = s3_1.list_objects_v2(Bucket=ovh1_creds["bucket"], Prefix=inc_pfx).get("Contents", [])
    for o in objs:
        fn = o["Key"].split("/")[-1]
        if fn:
            dl_retry(ovh1_creds, o["Key"], inc_dst / fn)
            print(f"[s3-dl] ovh1:rl_w3_r1/{fn} ({o['Size']} B)", flush=True)
    # Immediately destroy OVH1 read-only creds inside container!
    ovh1_path.unlink(missing_ok=True)
    print("[base] Removed .ovh1_read_s3_creds.json immediately.", flush=True)
    # Mirror once to OVH2 S3 base_rl_w3_r1/
    assert (inc_dst / "config.json").is_file(), "Missing rl_w3_r1 config.json after OVH1 download!"
    for f in sorted(inc_dst.iterdir()):
        if f.is_file():
            ul_retry(ovh2_creds, f, f"base_rl_w3_r1/{f.name}")
            print(f"[s3-ul] mirrored base_rl_w3_r1/{f.name} ({f.stat().st_size} B)", flush=True)
ovh1_path.unlink(missing_ok=True)
assert (inc_dst / "config.json").is_file(), "FATAL: Missing rl_w3_r1 config.json!"

# 4. llama.cpp + rustup-init
ll = ws / "llama.cpp"
if not ll.exists():
    t = ws / "llama.tar.gz"
    urllib.request.urlretrieve("https://github.com/ggml-org/llama.cpp/archive/refs/heads/master.tar.gz", str(t))
    with tarfile.open(t, "r:gz") as tf:
        tf.extractall(ws)
    t.unlink(missing_ok=True)
    for c in ws.glob("llama.cpp-*"):
        if c.is_dir():
            c.rename(ll)
            break

if shutil.which("cargo") is None and not (pathlib.Path(os.environ["CARGO_HOME"]) / "bin" / "cargo").exists():
    ru = ws / "rustup-init"
    urllib.request.urlretrieve("https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init", str(ru))
    os.chmod(ru, 0o755)
PYEOF

if ! command -v cargo >/dev/null 2>&1 && [ -x "${WORKSPACE}/rustup-init" ]; then
  "${WORKSPACE}/rustup-init" -y --profile minimal --no-modify-path
  rm -f "${WORKSPACE}/rustup-init"
fi
[ ! -x "${WORKSPACE}/venv/bin/python" ] && python3 -m venv --system-site-packages "${WORKSPACE}/venv"
PY="${WORKSPACE}/venv/bin/python"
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
with tarfile.open(nt, "r:xz") as tf:
    tf.extractall(ws / "node_pkg")
nt.unlink(missing_ok=True)
PYEOF
  NODE_DIR="$(find "${WORKSPACE}/node_pkg" -maxdepth 1 -type d -name 'node-*' | head -n 1)"
  export PATH="${NODE_DIR}/bin:${PATH}"
fi
log "[setup] node=$(node -v)"

if ! "${PY}" -c "import m2x_sim" >/dev/null 2>&1; then
  log "[setup] Compiling Rust m2x_sim..."
  (cd "${ROOT}/sim" && maturin build --release -i "${PY}" && "${PY}" -m pip install -q --force-reinstall target/wheels/m2x_sim-*.whl)
fi

if [ ! -x "${LLAMA_CPP}/build/bin/llama-server" ]; then
  CC_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' .')"
  log "[setup] Building llama.cpp CUDA (sm_${CC_ARCH}) on $(nproc) cores..."
  cmake -S "${LLAMA_CPP}" -B "${LLAMA_CPP}/build" \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CC_ARCH}" -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
  cmake --build "${LLAMA_CPP}/build" --target llama-server llama-quantize llama-imatrix -j "$(nproc)"
fi

cd "${ROOT}"
S3_SYNC="${ROOT}/colab/ovh_s3_sync.py"
TRAINER="${ROOT}/omega_v7/train_omega_v7.py"
PRM_RFT="${ROOT}/omega_v7/v9_w2_prm_and_rft.py"
IMAT_TXT="${V93_DATA}/imatrix_calibration_v9_512.txt"

upload_s3_dir() { "${PY}" "${S3_SYNC}" --creds "${OVH2_S3_CREDS}" --upload-dir "$1" "${S3_PREFIX}/$2" 2>&1 | tee -a "${PIPELINE_LOG}" || true; }
upload_s3_file() { "${PY}" "${S3_SYNC}" --creds "${OVH2_S3_CREDS}" --upload "$1" "${S3_PREFIX}/$2" 2>&1 | tee -a "${PIPELINE_LOG}" || true; }
trap 'upload_s3_file "${PIPELINE_LOG}" "pipeline_v9_3.log"' EXIT

hf_to_q8() {
  local name="$1" src_dir="$2" base_dir="${3:-${RL_BASE_MODEL}}"
  local f16="${WORK_DIR}/merged/${name}-F16.gguf"
  local q8="${WORK_DIR}/merged/${name}-Q8_0.gguf"
  mkdir -p "${WORK_DIR}/merged"
  if [ -f "${src_dir}/adapter_config.json" ]; then
    local m_hf="${WORK_DIR}/merged/${name}_hf"
    "${PY}" -u - "${base_dir}" "${src_dir}" "${m_hf}" "${BACKBONE}" <<'PYEOF'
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

export_gguf_suite() {
  local hf_dir="$1" prefix="$2" out_s3_sub="$3"
  local f16="${MODELS_DIR}/${prefix}-F16.gguf"
  local imat="${MODELS_DIR}/${prefix}.imatrix.gguf"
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

# ----------------------------- [0/6] Witness Gates & Baseline -----------------
log "=== [0/6] Witness Gates & Incumbent rl_w3_r1 Baseline (no imatrix) ==="
"${PY}" -u "${ROOT}/bench_omega_v3/run_omega_v3_sim.py" --families all --reps 1 --witness --pilot omega \
  --out-json "${WORK_DIR}/v3_witness.json" --out-md "${WORK_DIR}/v3_witness.md" >/dev/null
log "[gate] bench_omega_v3 witness OK"
"${PY}" -u "${ROOT}/bench_omega_v4/run_omega_v4_sim.py" --witness \
  --out "${WORK_DIR}/v4_witness.json" >/dev/null
log "[gate] bench_omega_v4 witness OK"
upload_s3_file "${WORK_DIR}/v3_witness.json" "reports/v3_witness.json"
upload_s3_file "${WORK_DIR}/v4_witness.json" "reports/v4_witness.json"

hf_to_q8 "rl_w3_r1" "${RL_BASE_MODEL}"
run_eval_v3 "rl_w3_r1" "${WORK_DIR}/merged/rl_w3_r1-Q8_0.gguf"

# ----------------------------- [1/6] Surgical Continual SFT v9.3 --------------
log "=== [1/6] Surgical Continual SFT v9.3 (from rl_w3_r1, r=64, lr=1e-5, kl=0.05, NEFTune=3.0) ==="
"${PY}" -u "${TRAINER}" --phase sft \
  --backbone "${BACKBONE}" --model "${RL_BASE_MODEL}" \
  --work-dir "${WORK_DIR}/sft_v9_3" \
  --lora-only --lora-r 64 --lora-alpha 128 \
  --stages stage3_live_living_mind \
  --stage3-data "${V93_DATA}/v9_3_sft_balanced.jsonl" \
  --train "${V93_DATA}/v9_anchor.jsonl" \
  --val-data "${V93_DATA}/v9_sft_val.jsonl" --eval-every-steps 25 \
  --sft-lr 1e-5 \
  --no-gc --pack-sequences --fused-ce auto \
  --micro-batch-tokens "${SFT_MB}" --max-seq-len 4096 \
  --loss-balance ema_loss --orthogonal-corrective --corrective-max-ce-share 0.25 \
  --neftune-alpha 3.0 --sft-curriculum easy_to_hard \
  --sft-kl-beta 0.05 --sft-kl-max-chunks 256 \
  --boost-act-critical --lr-schedule wsd --wsd-decay-ratio 0.20 --save-stable-ckpt \
  2>&1 | tee -a "${PIPELINE_LOG}"
upload_s3_file "${WORK_DIR}/sft_v9_3/sft/sft_report.json" "sft_v9_3/sft_report.json"
hf_to_q8 "sft_v9_3" "${WORK_DIR}/sft_v9_3/pre_rl_sft" "${RL_BASE_MODEL}"
run_eval_v3 "sft_v9_3" "${WORK_DIR}/merged/sft_v9_3-Q8_0.gguf" "${BENCH_DIR}/rl_w3_r1_v3.json"

# ----------------------------- [2/6] Fast Ref-Free ORPO v9.3 ------------------
log "=== [2/6] Fast Ref-Free ORPO v9.3 (lambda=0.25, lr=5e-7, max_steps=150) ==="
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
  --dpo-grad-accum 16 --dpo-batch-pairs 4 --dpo-ref-batch-pairs 16 \
  2>&1 | tee -a "${PIPELINE_LOG}"
ORPO_BEST="${WORK_DIR}/orpo_v9_3/dpo/best"
[ -d "${ORPO_BEST}" ] || ORPO_BEST="${WORK_DIR}/orpo_v9_3/dpo/latest"
upload_s3_file "${WORK_DIR}/orpo_v9_3/dpo/dpo_report.json" "orpo_v9_3/dpo_report.json"
hf_to_q8 "orpo_v9_3" "${ORPO_BEST}" "${RL_BASE_MODEL}"
run_eval_v3 "orpo_v9_3" "${WORK_DIR}/merged/orpo_v9_3-Q8_0.gguf" "${BENCH_DIR}/rl_w3_r1_v3.json"

# Auto-select best starting full-HF checkpoint for FAST Dr.GRPO rounds
RL_START_NAME="$(${PY} - "${BENCH_DIR}" <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
best_n, best_s = "rl_w3_r1", -1.0
for n in ("rl_w3_r1", "sft_v9_3", "orpo_v9_3"):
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
log "[rl-init] Starting 3 FAST full-weight Dr.GRPO rounds from ${RL_START_NAME} (${RL_START_HF})"

# ----------------------------- [3/6] 3 FAST Full-Weight Dr.GRPO Rounds --------
CURR_STATE="${WORK_DIR}/curriculum_state.json"
run_fast_rl() {
  local rnd="$1" init_hf="$2" init_q8="$3" prompts="$4" seed_base="$5" lr="$6" beta_kl="$7"
  local ro="${WORK_DIR}/rollouts_${rnd}"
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

    # Full-weight Dr.GRPO (no --lora-only!) matching proven v9.1 rl_w3_r1 record
    "${PY}" -u "${TRAINER}" --phase rl \
      --backbone "${BACKBONE}" --model "${init_hf}" \
      --work-dir "${WORK_DIR}/rl_v9_3_${rnd}" \
      --rl-groups "${ro}/rl_groups.jsonl" --anchor-data "${V93_DATA}/v9_anchor.jsonl" \
      --no-gc --rl-batch-size "${RL_BS}" --rl-snap-every 25 \
      --rl-ref-mode init_lora --rl-lr "${lr}" --rl-beta-kl "${beta_kl}" \
      --rl-kl-pid --rl-target-kl 0.025 --rl-turn-prm-weight 0.15 \
      2>&1 | tee -a "${PIPELINE_LOG}"
    upload_s3_file "${WORK_DIR}/rl_v9_3_${rnd}/rl/rl_report.json" "rl_v9_3_${rnd}/rl_report.json"
    if [ -f "${WORK_DIR}/rl_v9_3_${rnd}/rl/latest/config.json" ]; then
      upload_s3_dir "${WORK_DIR}/rl_v9_3_${rnd}/rl/latest" "rl_v9_3_${rnd}/latest"
      hf_to_q8 "rl_v9_3_${rnd}" "${WORK_DIR}/rl_v9_3_${rnd}/rl/latest"
      run_eval_v3 "rl_v9_3_${rnd}" "${WORK_DIR}/merged/rl_v9_3_${rnd}-Q8_0.gguf" "${BENCH_DIR}/rl_w3_r1_v3.json"
    fi
  else
    log "[rl-warn] ${rnd}: empty rl_groups.jsonl"
  fi
}

log "=== [3/6] Three FAST Full-Weight Dr.GRPO Rounds ==="
run_fast_rl "r1" "${RL_START_HF}" "${RL_START_Q8}" 128 740000 8e-7 0.03
R1_HF="${WORK_DIR}/rl_v9_3_r1/rl/latest"
if [ -f "${R1_HF}/config.json" ]; then
  run_fast_rl "r2" "${R1_HF}" "${WORK_DIR}/merged/rl_v9_3_r1-Q8_0.gguf" 128 743000 6e-7 0.03
fi
R2_HF="${WORK_DIR}/rl_v9_3_r2/rl/latest"
if [ -f "${R2_HF}/config.json" ]; then
  run_fast_rl "r3" "${R2_HF}" "${WORK_DIR}/merged/rl_v9_3_r2-Q8_0.gguf" 96 746000 4e-7 0.035
fi
R3_HF="${WORK_DIR}/rl_v9_3_r3/rl/latest"

# ----------------------------- [4/6] HF Linear Soup ---------------------------
SOUP_MODELS=""
SOUP_WEIGHTS=""
if [ -f "${RL_START_HF}/config.json" ] && [ -f "${R1_HF}/config.json" ] && [ -f "${R2_HF}/config.json" ] && [ -f "${R3_HF}/config.json" ]; then
  SOUP_MODELS="${RL_START_HF},${R1_HF},${R2_HF},${R3_HF}"
  SOUP_WEIGHTS="0.20,0.25,0.25,0.30"
elif [ -f "${RL_START_HF}/config.json" ] && [ -f "${R1_HF}/config.json" ] && [ -f "${R2_HF}/config.json" ]; then
  SOUP_MODELS="${RL_START_HF},${R1_HF},${R2_HF}"
  SOUP_WEIGHTS="0.25,0.35,0.40"
fi
if [ -n "${SOUP_MODELS}" ]; then
  log "=== [4/6] HF Linear Soup Merge (${SOUP_WEIGHTS}) ==="
  OUT_HF="${WORK_DIR}/merged/soup_v9_3_hf"
  "${PY}" -u "${TRAINER}" --phase merge \
    --merge-models "${SOUP_MODELS}" \
    --merge-weights "${SOUP_WEIGHTS}" --out-merged "${OUT_HF}" 2>&1 | tee -a "${PIPELINE_LOG}" || true
  if [ -f "${OUT_HF}/config.json" ]; then
    hf_to_q8 "soup_v9_3" "${OUT_HF}"
    run_eval_v3 "soup_v9_3" "${WORK_DIR}/merged/soup_v9_3-Q8_0.gguf" "${BENCH_DIR}/rl_w3_r1_v3.json"
  fi
fi

# ----------------------------- [5/6] Overall Winner & v4 Eval -----------------
WINNER="$(${PY} - "${BENCH_DIR}" <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
best_n, best_s, rows = "rl_w3_r1", -1.0, []
for n in ("rl_w3_r1", "sft_v9_3", "orpo_v9_3", "rl_v9_3_r1", "rl_v9_3_r2", "rl_v9_3_r3", "soup_v9_3"):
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

WIN_Q8="${WORK_DIR}/merged/${WINNER}-Q8_0.gguf"
if [ -s "${WIN_Q8}" ]; then
  log "[eval:v4] ${WINNER}..."
  "${PY}" -u "${ROOT}/bench_omega_v4/run_omega_v4_sim.py" \
    --gguf "${WINNER}=${WIN_Q8}" --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
    --out "${BENCH_DIR}/${WINNER}_v4.json" >"${BENCH_DIR}/${WINNER}_v4.log" 2>&1 || log "[v4-warn] ${WINNER}"
  upload_s3_file "${BENCH_DIR}/${WINNER}_v4.json" "bench/${WINNER}_v4.json" || true
fi

# ----------------------------- [6/6] Fast imatrix 512 Export ------------------
log "=== [6/6] Fast imatrix ${IMAT_CHUNKS} Export on ${WINNER} ==="
WIN_HF="${RL_BASE_MODEL}"
case "${WINNER}" in
  rl_w3_r1)   WIN_HF="${RL_BASE_MODEL}" ;;
  sft_v9_3)   WIN_HF="${WORK_DIR}/merged/sft_v9_3_hf" ;;
  orpo_v9_3)  WIN_HF="${WORK_DIR}/merged/orpo_v9_3_hf" ;;
  rl_v9_3_r1) WIN_HF="${R1_HF}" ;;
  rl_v9_3_r2) WIN_HF="${R2_HF}" ;;
  rl_v9_3_r3) WIN_HF="${R3_HF}" ;;
  soup_v9_3)  WIN_HF="${WORK_DIR}/merged/soup_v9_3_hf" ;;
esac
export_gguf_suite "${WIN_HF}" "${MODEL_PREFIX}_${WINNER}" "models"

MIX_Q="${MODELS_DIR}/${MODEL_PREFIX}_${WINNER}-Q4_K_M_sens_Q6K.gguf"
if [ -s "${MIX_Q}" ]; then
  run_eval_v3 "${WINNER}_Q4KM_sens_Q6K" "${MIX_Q}" "${BENCH_DIR}/rl_w3_r1_v3.json"
fi

DONE_MSG="DONE_OMEGA_V9_3_OVH2 $(date -u '+%Y-%m-%dT%H:%M:%SZ') winner=${WINNER} imatrix_chunks=${IMAT_CHUNKS}"
printf '%s\n' "${DONE_MSG}" > "${WORK_DIR}/DONE"
upload_s3_file "${WORK_DIR}/DONE" "DONE"
log "=== M2X OMEGA v9.3 COMPLETE! ${DONE_MSG} ==="
