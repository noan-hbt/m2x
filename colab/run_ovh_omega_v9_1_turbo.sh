#!/usr/bin/env bash
# ==============================================================================
# M2X OMEGA v9.1 TURBO — Export rl_w3_r1 (46.42%) + Push Past 50-58%+ on 4x H200
# ==============================================================================
# 1. [0/6] Immediately export rl_w3_r1 (46.42%, +2.71pp SIG!) to GGUF:
#          Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q4_K_M_sens_Q6K (imatrix 2048x2048)
#          and upload to S3 IMMEDIATELY so live DE1 viewer can grab Q8_0 in ~5 min!
# 2. [1/6] Non-overfit continual SFT v9.1 (from rl_w3_r1, r=64, lr=1e-5,
#          sft_kl_beta=0.05, NEFTune=3.0, ema_loss, val eval!)
# 3. [2/6] Fast ORPO ref-free ONLY (208s, beat rpo_v2 & ipo, F08=86.1%!)
# 4. [3/6] 2 FAST rounds of FULL-WEIGHT interleaved Dr.GRPO directly from
#          rl_w3_r1 (or v9.1 winner!): --rl-batch-size 32 --no-gc --rl-snap-every 25
#          + AdaptiveKLPID + prm_w=0.15 (~10x faster than v9 r1!)
# 5. [4/6] HF linear soup sweep (rl_w3_r1 + r1 + r2)
# 6. [5/6] Eval WINNER vs rl_w3_r1 (46.42%) & export full GGUF suite + DONE!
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

MODE="${MODE:-h200_turbo}"
S3_PREFIX="${S3_PREFIX:-omega_v9_1_turbo}"
LAUNCH_S3_PREFIX="${LAUNCH_S3_PREFIX:-omega_v9_w3_launch}"
INCUMBENT_S3="${INCUMBENT_S3:-omega_v9_final_h200/rl_w3_r1/latest}"
MODEL_PREFIX="${MODEL_PREFIX:-m2x_omega_v9_1}"

WORK_DIR="${WORKSPACE}/runs/omega_v9_1_turbo"
MODELS_DIR="${WORKSPACE}/models/omega_v9_1_turbo"
ROOT="${WORKSPACE}/m2x"
V9_DATA="${WORK_DIR}/v9_data"
RL_BASE_MODEL="${WORKSPACE}/models/rl_w3_r1_hf"
LLAMA_CPP="${WORKSPACE}/llama.cpp"
PIPELINE_LOG="${WORK_DIR}/pipeline_v9_1.log"
OVH_S3_CREDS="${WORKSPACE}/.ovh_s3_creds.json"
BENCH_DIR="${WORK_DIR}/bench"

if [ "${MODE}" = "h100_turbo" ]; then
  NGPUS=1; RL_SLOTS=12; R1_PER_GPU=120; R2_PER_GPU=96; RL_BS=16; SFT_MB=8192
else
  NGPUS=4; RL_SLOTS=12; R1_PER_GPU=80;  R2_PER_GPU=64; RL_BS=32; SFT_MB=16384
fi

mkdir -p "${WORK_DIR}" "${MODELS_DIR}" "${V9_DATA}" "${BENCH_DIR}" "${RL_BASE_MODEL}" "${WORKSPACE}/runs"
cd "${WORKSPACE}"

log() {
  local ts msg
  ts="$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  msg="[${ts}] $*"
  printf '%s\n' "${msg}" | tee -a "${PIPELINE_LOG}"
}

log "=== M2X OMEGA v9.1 TURBO START (mode=${MODE}, ngpus=${NGPUS}, s3=${S3_PREFIX}) ==="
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
inc_pfx = os.environ.get("INCUMBENT_S3", "omega_v9_final_h200/rl_w3_r1/latest").rstrip("/") + "/"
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

arc = ws / "m2x_repo_v9_1.tar.gz"
dl_retry(f"{launch_pfx}/m2x_repo.tar.gz", arc)
m2x = ws / "m2x"; m2x.mkdir(parents=True, exist_ok=True)
with tarfile.open(arc, "r:gz") as tf: tf.extractall(m2x)
arc.unlink(missing_ok=True)

v9_dir = ws / "runs" / "omega_v9_1_turbo" / "v9_data"
v9_dir.mkdir(parents=True, exist_ok=True)
for fn in ("v9_w3_sft_train.jsonl", "v9_w3_sft_val.jsonl", "v9_w3_dpo_pool.jsonl", "v9_w3_anchor.jsonl", "imatrix_calibration_v9_w3_full.txt"):
    dl_retry(f"{launch_pfx}/v9_data/{fn}", v9_dir / fn)
    print(f"[s3-dl] {fn}", flush=True)

# Pull incumbent rl_w3_r1 FULL HF checkpoint (46.42%, +2.71pp SIG!)
inc_dst = ws / "models" / "rl_w3_r1_hf"
inc_dst.mkdir(parents=True, exist_ok=True)
for o in s3.list_objects_v2(Bucket=b, Prefix=inc_pfx).get("Contents", []):
    fn = o["Key"].split("/")[-1]
    if fn:
        dl_retry(o["Key"], inc_dst / fn)
        print(f"[s3-dl] rl_w3_r1/{fn} ({o['Size']} B)", flush=True)
assert (inc_dst / "config.json").is_file(), "Missing rl_w3_r1 config.json!"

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
export PYTHONPATH="${ROOT}:${ROOT}/sim:${ROOT}/dsl:${PYTHONPATH:-}"

"${PY}" -m pip install -q uv
PRE_TORCH="$("${PY}" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__.split("+")[0])')"
printf 'torch==%s\n' "${PRE_TORCH}" > "${WORKSPACE}/pip_constraints.txt"
uv pip install -q -p "${PY}" -c "${WORKSPACE}/pip_constraints.txt" \
  "transformers>=4.51" peft accelerate safetensors sentencepiece protobuf \
  mistral-common huggingface_hub gguf httpx maturin boto3 numpy cmake ninja

if ! command -v node >/dev/null 2>&1; then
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
IMAT_TXT="${V9_DATA}/imatrix_calibration_v9_w3_full.txt"
upload_s3_dir() { "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload-dir "$1" "${S3_PREFIX}/$2" 2>&1 | tee -a "${PIPELINE_LOG}" || true; }
upload_s3_file() { "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "$1" "${S3_PREFIX}/$2" 2>&1 | tee -a "${PIPELINE_LOG}" || true; }
trap 'upload_s3_file "${PIPELINE_LOG}" "pipeline_v9_1.log"' EXIT

export_gguf_suite() {
  local hf_dir="$1" prefix="$2" out_s3_sub="$3"
  local f16="${MODELS_DIR}/${prefix}-F16.gguf"
  local imat="${MODELS_DIR}/${prefix}.imatrix.gguf"
  log "[export] ${prefix}: HF -> F16 -> imatrix 2048 -> Q8_0/Q6_K/Q5_K_M/Q4_K_M/sens_Q6K"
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
    "${f16}" "${mix_q}" Q4_K_M || log "[quant-warn] mixed tensor-type fallback skipped"
  if [ -s "${mix_q}" ]; then
    sha256sum "${mix_q}" > "${mix_q}.sha256"
    upload_s3_file "${mix_q}" "${out_s3_sub}/$(basename "${mix_q}")"
    upload_s3_file "${mix_q}.sha256" "${out_s3_sub}/$(basename "${mix_q}").sha256"
  fi
  rm -f "${f16}"
}

hf_to_q8() {
  local name="$1" src_dir="$2" base_dir="${3:-${RL_BASE_MODEL}}"
  local f16="${WORK_DIR}/merged/${name}-F16.gguf"
  local q8="${WORK_DIR}/merged/${name}-Q8_0.gguf"
  mkdir -p "${WORK_DIR}/merged"
  if [ -f "${src_dir}/adapter_config.json" ]; then
    local m_hf="${WORK_DIR}/merged/${name}_hf"
    "${PY}" -u - "${base_dir}" "${src_dir}" "${m_hf}" <<'PYEOF'
import os, pathlib, sys
sys.path.insert(0, os.path.join(os.environ["WORKSPACE"], "m2x"))
import omega_v7.train_omega_v7 as om
st = om.detect_gpu_strategy(override="auto", backbone="ministral-3-3b")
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
  local workers=8; [ "${NGPUS}" -ge 4 ] && workers=12
  local extra=()
  [ -n "${cmp}" ] && [ -f "${cmp}" ] && extra+=(--compare-json "${cmp}")
  log "[eval:v3] ${name}..."
  "${PY}" -u "${ROOT}/bench_omega_v3/run_omega_v3_sim.py" \
    --gguf "${name}=${q8}" --model-name "${name}" \
    --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
    --pilot omega --families all --workers "${workers}" --reps 3 --temp 0.0 --port 8093 \
    "${extra[@]}" \
    --out-json "${BENCH_DIR}/${name}_v3.json" --out-md "${BENCH_DIR}/${name}_v3.md" >"${BENCH_DIR}/${name}_v3.log" 2>&1 || log "[v3-warn] ${name}"
  upload_s3_file "${BENCH_DIR}/${name}_v3.json" "bench/${name}_v3.json"
  upload_s3_file "${BENCH_DIR}/${name}_v3.md" "bench/${name}_v3.md"
}

# [0/6] IMMEDIATELY export incumbent rl_w3_r1 (46.42%) to GGUF & push Q8_0 FIRST so live DE1 VM pulls it right away!
log "=== [0/6] Immediate GGUF Export of rl_w3_r1 (46.42% record!) ==="
export_gguf_suite "${RL_BASE_MODEL}" "m2x_rl_w3_r1" "rl_w3_r1_models"
printf 'RL_W3_R1_EXPORTED %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" > "${WORK_DIR}/RL_EXPORTED"
upload_s3_file "${WORK_DIR}/RL_EXPORTED" "RL_EXPORTED"
run_eval_v3 "rl_w3_r1" "${MODELS_DIR}/m2x_rl_w3_r1-Q8_0.gguf"

# [1/6] Surgical Non-Overfit SFT v9.1 (r=64, lr=1e-5, kl=0.05, NEFTune=3.0, ema_loss)
log "=== [1/6] Surgical Continual SFT v9.1 (from rl_w3_r1, r=64, lr=1e-5, kl=0.05) ==="
SFT_CMD=("${PY}" -u)
[ "${NGPUS}" -gt 1 ] && SFT_CMD=("${PY}" -m torch.distributed.run --standalone --nproc_per_node="${NGPUS}")
"${SFT_CMD[@]}" "${TRAINER}" --phase sft \
  --backbone ministral-3-3b --model "${RL_BASE_MODEL}" \
  --work-dir "${WORK_DIR}/sft_v9_1" \
  --lora-only --lora-r 64 --lora-alpha 128 \
  --stages stage3_live_living_mind \
  --stage3-data "${V9_DATA}/v9_w3_sft_train.jsonl" \
  --train "${V9_DATA}/v9_w3_anchor.jsonl" \
  --val-data "${V9_DATA}/v9_w3_sft_val.jsonl" --eval-every-steps 25 \
  --sft-lr 1e-5 \
  --no-gc --pack-sequences --fused-ce auto \
  --micro-batch-tokens "${SFT_MB}" --max-seq-len 4096 \
  --loss-balance ema_loss --orthogonal-corrective --corrective-max-ce-share 0.25 \
  --neftune-alpha 3.0 --sft-curriculum easy_to_hard \
  --sft-kl-beta 0.05 --sft-kl-max-chunks 256 \
  --boost-act-critical --lr-schedule wsd --wsd-decay-ratio 0.20 --save-stable-ckpt \
  2>&1 | tee -a "${PIPELINE_LOG}"
upload_s3_file "${WORK_DIR}/sft_v9_1/sft/sft_report.json" "sft_v9_1/sft_report.json"
hf_to_q8 "sft_v9_1" "${WORK_DIR}/sft_v9_1/pre_rl_sft" "${RL_BASE_MODEL}"
run_eval_v3 "sft_v9_1" "${WORK_DIR}/merged/sft_v9_1-Q8_0.gguf" "${BENCH_DIR}/rl_w3_r1_v3.json"

# [2/6] Fast ORPO ref-free ONLY (208s!)
log "=== [2/6] Fast Ref-Free ORPO (208s) ==="
"${PY}" -u "${TRAINER}" --phase dpo \
  --backbone ministral-3-3b --model "${RL_BASE_MODEL}" \
  --work-dir "${WORK_DIR}/orpo_v9_1" \
  --init-lora "${WORK_DIR}/sft_v9_1/pre_rl_sft" \
  --dpo-data "${V9_DATA}/v9_w3_dpo_pool.jsonl" \
  --anchor-data "${V9_DATA}/v9_w3_anchor.jsonl" \
  --dpo-loss orpo --dpo-adaptive-beta --dpo-beta 0.10 \
  --dpo-len-norm-alpha 1.0 --orpo-lambda 0.40 \
  --dpo-lr 3e-7 --dpo-epochs 1.0 --dpo-val-frac 0.10 --dpo-log-every 10 \
  --dpo-stop-acc 0.88 --dpo-stop-train-acc 0.90 --dpo-stop-kl 0.05 --dpo-max-steps 80 \
  --dpo-grad-accum 16 --dpo-batch-pairs 2 --dpo-ref-batch-pairs 16 \
  2>&1 | tee -a "${PIPELINE_LOG}"
ORPO_BEST="${WORK_DIR}/orpo_v9_1/dpo/best"
[ -d "${ORPO_BEST}" ] || ORPO_BEST="${WORK_DIR}/orpo_v9_1/dpo/latest"
upload_s3_file "${WORK_DIR}/orpo_v9_1/dpo/dpo_report.json" "orpo_v9_1/dpo_report.json"
hf_to_q8 "orpo_v9_1" "${ORPO_BEST}" "${RL_BASE_MODEL}"
run_eval_v3 "orpo_v9_1" "${WORK_DIR}/merged/orpo_v9_1-Q8_0.gguf" "${BENCH_DIR}/rl_w3_r1_v3.json"

# Pick best starting full-HF checkpoint for FAST Dr.GRPO rounds!
RL_START_NAME="$(${PY} - "${BENCH_DIR}" <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
best_n, best_s = "rl_w3_r1", -1.0
for n in ("rl_w3_r1", "sft_v9_1", "orpo_v9_1"):
    p = d / f"{n}_v3.json"
    if p.is_file():
        sc = float(json.loads(p.read_text(encoding="utf-8")).get("S_sim_mean", 0.0))
        if sc > best_s: best_n, best_s = n, sc
print(best_n)
PYEOF
)"
if [ "${RL_START_NAME}" = "rl_w3_r1" ]; then
  RL_START_HF="${RL_BASE_MODEL}"
  RL_START_Q8="${MODELS_DIR}/m2x_rl_w3_r1-Q8_0.gguf"
else
  RL_START_HF="${WORK_DIR}/merged/${RL_START_NAME}_hf"
  RL_START_Q8="${WORK_DIR}/merged/${RL_START_NAME}-Q8_0.gguf"
fi
log "[rl-init] Starting FAST full-weight Dr.GRPO from ${RL_START_NAME} (${RL_START_HF})"

# [3/6] 2 FAST Rounds of FULL-WEIGHT interleaved Dr.GRPO (--rl-batch-size 32 --no-gc --rl-snap-every 25!)
CURR_STATE="${WORK_DIR}/curriculum_state.json"
run_fast_rl() {
  local rnd="$1" init_hf="$2" init_q8="$3" per_gpu="$4" seed_base="$5" lr="$6" beta_kl="$7"
  local ro="${WORK_DIR}/rollouts_${rnd}"
  mkdir -p "${ro}"
  log "[rl:${rnd}] ${NGPUS}x${per_gpu}x8 interleaved rollouts (seed=${seed_base})..."
  local pids=()
  for g in $(seq 0 "$((NGPUS - 1))"); do
    local port="$((8100 + g))"
    local sb="$((seed_base + g * per_gpu))"
    mkdir -p "${ro}/g${g}"
    (
      CUDA_VISIBLE_DEVICES="${g}" "${LLAMA_CPP}/build/bin/llama-server" -m "${init_q8}" \
        --host 127.0.0.1 --port "${port}" -ngl 99 -fa on \
        -c "$((RL_SLOTS * 4096))" --parallel "${RL_SLOTS}" >"${ro}/g${g}/llama.log" 2>&1 &
      spid=$!
      trap "kill ${spid} 2>/dev/null || true; wait ${spid} 2>/dev/null || true" EXIT
      for _ in $(seq 1 90); do
        python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${port}/health', timeout=2)" >/dev/null 2>&1 && break
        sleep 1
      done
      "${PY}" -u "${ROOT}/omega_v7/rollout_dr_grpo.py" \
        --url "http://127.0.0.1:${port}" --curriculum-state "${CURR_STATE}" \
        --workers "${RL_SLOTS}" --group-size 8 --num-prompts "${per_gpu}" \
        --seed-base "${sb}" --temp 0.7 --max-turns 8 --timeout-s 55 \
        --out-dir "${ro}/g${g}" >"${ro}/g${g}/rollout.log" 2>&1 || true
    ) &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "${pid}" || true; done
  cat "${ro}"/g*/rl_groups.jsonl >"${ro}/rl_groups.jsonl" 2>/dev/null || true

  if [ -s "${ro}/rl_groups.jsonl" ]; then
    "${PY}" -u "${PRM_RFT}" --rl-groups "${ro}/rl_groups.jsonl" \
      --out-rft "${ro}/rft_bon8.jsonl" --out-report "${ro}/w2_prm_rft_report.json" 2>&1 | tee -a "${PIPELINE_LOG}" || true
    upload_s3_file "${ro}/w2_prm_rft_report.json" "rollouts_${rnd}/w2_prm_rft_report.json" || true
    "${PY}" -u "${TRAINER}" --phase rl \
      --backbone ministral-3-3b --model "${init_hf}" \
      --work-dir "${WORK_DIR}/rl_v9_1_${rnd}" \
      --rl-groups "${ro}/rl_groups.jsonl" --anchor-data "${V9_DATA}/v9_w3_anchor.jsonl" \
      --no-gc --rl-batch-size "${RL_BS}" --rl-snap-every 25 \
      --rl-ref-mode init_lora --rl-lr "${lr}" --rl-beta-kl "${beta_kl}" \
      --rl-kl-pid --rl-target-kl 0.025 --rl-turn-prm-weight 0.15 \
      2>&1 | tee -a "${PIPELINE_LOG}"
    upload_s3_file "${WORK_DIR}/rl_v9_1_${rnd}/rl/rl_report.json" "rl_v9_1_${rnd}/rl_report.json"
    if [ -f "${WORK_DIR}/rl_v9_1_${rnd}/rl/latest/config.json" ]; then
      upload_s3_dir "${WORK_DIR}/rl_v9_1_${rnd}/rl/latest" "rl_v9_1_${rnd}/latest"
      hf_to_q8 "rl_v9_1_${rnd}" "${WORK_DIR}/rl_v9_1_${rnd}/rl/latest"
      run_eval_v3 "rl_v9_1_${rnd}" "${WORK_DIR}/merged/rl_v9_1_${rnd}-Q8_0.gguf" "${BENCH_DIR}/rl_w3_r1_v3.json"
    fi
  fi
}

log "=== [3/6] Two FAST Full-Weight Dr.GRPO Rounds ==="
run_fast_rl "r1" "${RL_START_HF}" "${RL_START_Q8}" "${R1_PER_GPU}" 715000 7e-7 0.025
R1_HF="${WORK_DIR}/rl_v9_1_r1/rl/latest"
if [ -f "${R1_HF}/config.json" ]; then
  run_fast_rl "r2" "${R1_HF}" "${WORK_DIR}/merged/rl_v9_1_r1-Q8_0.gguf" "${R2_PER_GPU}" 722000 5e-7 0.03
fi

# [4/6] HF Linear Soup Sweep (rl_w3_r1 + r1 + r2)
R2_HF="${WORK_DIR}/rl_v9_1_r2/rl/latest"
if [ -f "${R1_HF}/config.json" ] && [ -f "${R2_HF}/config.json" ]; then
  log "=== [4/6] HF Linear Soup Merge ==="
  OUT_HF="${WORK_DIR}/merged/soup_v9_1_hf"
  "${PY}" -u "${TRAINER}" --phase merge \
    --merge-models "${RL_START_HF},${R1_HF},${R2_HF}" \
    --merge-weights "0.25,0.35,0.40" --out-merged "${OUT_HF}" 2>&1 | tee -a "${PIPELINE_LOG}" || true
  if [ -f "${OUT_HF}/config.json" ]; then
    hf_to_q8 "soup_v9_1" "${OUT_HF}"
    run_eval_v3 "soup_v9_1" "${WORK_DIR}/merged/soup_v9_1-Q8_0.gguf" "${BENCH_DIR}/rl_w3_r1_v3.json"
  fi
fi

# [5/6] Pick overall WINNER vs rl_w3_r1 (46.42%)
WINNER="$(${PY} - "${BENCH_DIR}" <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
best_n, best_s, rows = "rl_w3_r1", -1.0, []
for n in ("rl_w3_r1", "sft_v9_1", "orpo_v9_1", "rl_v9_1_r1", "rl_v9_1_r2", "soup_v9_1"):
    p = d / f"{n}_v3.json"
    if not p.is_file(): continue
    j = json.loads(p.read_text(encoding="utf-8"))
    sc = float(j.get("S_sim_mean", 0.0))
    rows.append({"name": n, "v3_S_sim": sc, "grd": j.get("state_groundedness"), "F13": j.get("F13_recovery_rate"), "cmp": j.get("comparison")})
    if sc > best_s: best_n, best_s = n, sc
(d / "ablation_v9_1_summary.json").write_text(json.dumps({"winner": best_n, "best_v3_S_sim": best_s, "candidates": rows}, indent=2) + "\n", encoding="utf-8")
print(best_n)
PYEOF
)"
upload_s3_file "${BENCH_DIR}/ablation_v9_1_summary.json" "bench/ablation_v9_1_summary.json"
log "[ablation] WINNER=${WINNER}"

# [6/6] Export WINNER GGUF Suite (if winner != rl_w3_r1, already exported in [0/6]!)
if [ "${WINNER}" != "rl_w3_r1" ]; then
  WIN_HF="${WORK_DIR}/merged/${WINNER}_hf"
  [ -f "${WIN_HF}/config.json" ] || WIN_HF="${WORK_DIR}/${WINNER}/rl/latest"
  if [ -f "${WIN_HF}/config.json" ]; then
    export_gguf_suite "${WIN_HF}" "${MODEL_PREFIX}_${WINNER}" "models"
  fi
fi
printf 'DONE_OMEGA_V9_1_TURBO %s winner=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "${WINNER}" > "${WORK_DIR}/DONE"
upload_s3_file "${WORK_DIR}/DONE" "DONE"
log "=== M2X OMEGA v9.1 TURBO COMPLETE! WINNER=${WINNER} ==="
