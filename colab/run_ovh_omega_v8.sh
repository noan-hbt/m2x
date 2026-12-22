#!/usr/bin/env bash
# ==============================================================================
# M2X OMEGA v8 — Ultra-Optimized H100 Pipeline (WSD + Packing + On-Policy RL)
# ==============================================================================
# 0. PyTorch H100 parity gate (single-pass CE, packed mask, completion-only DPO/GRPO, merge)
# 1. 20-step throughput micro-bench: LoRA r=128 vs Full-FT bf16 (GC=OFF, packing, fused CE)
# 2. Continual SFT v8.0 from stage2_base (WSD + --save-stable-ckpt + bucket-balanced loss
#    cap corrective<=0.20, act>=0.35 + v8_friction + unique stage3 + 40% stage2 replay)
# 3. Online parallel Rust m2x_sim rollouts via llama-server (--parallel 16, K=8, train seeds)
#    -> rl_groups.jsonl (mixed std>0) + on_policy_dpo.jsonl + rft_sft.jsonl
# 4. On-policy DPO (--dpo-epochs 0.5, completion-only lm_head) + Dr.GRPO (batched ref_lps)
# 5. Optional Model Soup (--phase merge) combining decay SFT + RL branch
# 6. Export clean GGUF suite (Q8_0, Q6_K, Q5_K_M, Q4_K_M — no no-op io6!)
# 7. Bench OMEGA v3 (F01..F13, reps=3, paired bootstrap CI95 vs stage2_base)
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

S3_PREFIX="${S3_PREFIX:-omega_v8_h100}"
LAUNCH_S3_PREFIX="${LAUNCH_S3_PREFIX:-omega_v8_launch}"
BASE_S3_STAGE2="${BASE_S3_STAGE2:-omega_v7_h100/sft/stage2_cf_pro_human_ttf/latest}"
WORK_DIR="${WORKSPACE}/runs/omega_v8"
MODELS_DIR="${WORKSPACE}/models/omega_v8"
ROOT="${WORKSPACE}/m2x"
DATA_DIR="${ROOT}/data/omega_v7"
V8_DATA_DIR="${WORK_DIR}/v8_data"
LLAMA_CPP="${WORKSPACE}/llama.cpp"
BASE_TEXT_MODEL="${WORKSPACE}/models/ministral_3b_text"
PIPELINE_LOG="${WORK_DIR}/pipeline_v8.log"
OVH_S3_CREDS="${WORKSPACE}/.ovh_s3_creds.json"
MODEL_PREFIX="${MODEL_PREFIX:-m2x_omega_v8}"

# Tunables
FRICTION_PER_FAMILY="${FRICTION_PER_FAMILY:-800}"
STAGE2_REPLAY_N="${STAGE2_REPLAY_N:-12000}"
MAX_LIVE_REPEAT="${MAX_LIVE_REPEAT:-2}"
SFT_V8_LR="${SFT_V8_LR:-3e-5}"
MICRO_BATCH_TOKENS="${MICRO_BATCH_TOKENS:-16384}"
RL_NUM_PROMPTS="${RL_NUM_PROMPTS:-128}"
RL_GROUP_SIZE="${RL_GROUP_SIZE:-8}"
RL_WORKERS="${RL_WORKERS:-16}"
RUN_FULL_FT_BENCH="${RUN_FULL_FT_BENCH:-1}"
DO_SOUP_MERGE="${DO_SOUP_MERGE:-1}"
V3_REPS="${V3_REPS:-3}"

mkdir -p "${WORK_DIR}" "${MODELS_DIR}" "${DATA_DIR}" "${V8_DATA_DIR}" "${WORKSPACE}/runs"
cd "${WORKSPACE}"

log() {
  local ts msg
  ts="$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  msg="[${ts}] $*"
  printf '%s\n' "${msg}" | tee -a "${PIPELINE_LOG}"
}

log "=== M2X OMEGA v8 BOOTSTRAP (uid=$(id -u), ws=${WORKSPACE}, s3=${S3_PREFIX}) ==="
nvidia-smi || true

if [ -n "${OVH_S3_CREDS_B64:-}" ]; then
  python3 -c 'import base64, os; p=os.path.join(os.environ["WORKSPACE"], ".ovh_s3_creds.json"); open(p,"wb").write(base64.b64decode(os.environ["OVH_S3_CREDS_B64"])); os.chmod(p, 0o600)'
  unset OVH_S3_CREDS_B64
fi

python3 -c 'import boto3' >/dev/null 2>&1 || python3 -m pip install -q --user boto3

python3 - <<'PYEOF'
import json, os, pathlib, shutil, tarfile, urllib.request, boto3
from botocore.config import Config

ws = pathlib.Path(os.environ["WORKSPACE"])
creds = json.loads((ws / ".ovh_s3_creds.json").read_text(encoding="utf-8"))
cfg = Config(signature_version="s3v4", s3={"addressing_style": "path"}, retries={"max_attempts": 5})
s3 = boto3.client("s3", endpoint_url=creds["endpoint_url"], region_name=creds["region"],
                  aws_access_key_id=creds["access_key"], aws_secret_access_key=creds["secret_key"], config=cfg)
b = creds["bucket"]
launch_pfx = os.environ.get("LAUNCH_S3_PREFIX", "omega_v8_launch")

# 1. Repo bundle (v8)
arc = ws / "m2x_repo_v8.tar.gz"
print(f"[fetch] {launch_pfx}/m2x_repo.tar.gz", flush=True)
s3.download_file(b, f"{launch_pfx}/m2x_repo.tar.gz", str(arc))
m2x = ws / "m2x"
m2x.mkdir(parents=True, exist_ok=True)
with tarfile.open(arc, "r:gz") as tf:
    tf.extractall(m2x)
arc.unlink(missing_ok=True)

# 2. Serialized v7.1 corpora
data_dir = m2x / "data" / "omega_v7"
data_dir.mkdir(parents=True, exist_ok=True)
for o in s3.list_objects_v2(Bucket=b, Prefix="omega_v7_serialized/").get("Contents", []):
    k = o["Key"]
    fn = k.split("/")[-1]
    if not fn or fn == "manifest.json":
        continue
    dst = data_dir / fn
    print(f"[fetch] {k} ({o['Size']/1e6:.2f} MB)", flush=True)
    s3.download_file(b, k, str(dst))
    assert dst.stat().st_size == o["Size"]

# Optional prebuilt v8_friction dataset uploaded alongside repo bundle
v8_dir = ws / "runs" / "omega_v8" / "v8_data"
v8_dir.mkdir(parents=True, exist_ok=True)
for fn in ("v8_friction_sft.jsonl", "v8_friction_dpo.jsonl", "v8_friction_report.json"):
    key = f"{launch_pfx}/v8_friction/{fn}"
    try:
        s3.head_object(Bucket=b, Key=key)
        print(f"[fetch] {key}", flush=True)
        s3.download_file(b, key, str(v8_dir / fn))
    except Exception:
        pass

# 3. Base stage2 adapter (v7.1/v7.2 winning trunk)
st2_pfx = os.environ.get("BASE_S3_STAGE2", "omega_v7_h100/sft/stage2_cf_pro_human_ttf/latest") + "/"
st2_dst = ws / "base_stage2_lora"
st2_dst.mkdir(parents=True, exist_ok=True)
for o in s3.list_objects_v2(Bucket=b, Prefix=st2_pfx).get("Contents", []):
    k = o["Key"]
    fn = k.split("/")[-1]
    if fn:
        print(f"[fetch] {k} ({o['Size']/1e6:.2f} MB)", flush=True)
        s3.download_file(b, k, str(st2_dst / fn))
assert (st2_dst / "adapter_config.json").is_file(), "Missing stage2 adapter_config.json"

# 4. llama.cpp tarball
ll = ws / "llama.cpp"
if not ll.exists():
    print("[fetch] llama.cpp master tarball...", flush=True)
    t = ws / "llama.tar.gz"
    urllib.request.urlretrieve("https://github.com/ggml-org/llama.cpp/archive/refs/heads/master.tar.gz", str(t))
    with tarfile.open(t, "r:gz") as tf:
        tf.extractall(ws)
    t.unlink(missing_ok=True)
    for c in ws.glob("llama.cpp-*"):
        if c.is_dir():
            c.rename(ll)
            break

# 5. rustup-init binary
if shutil.which("cargo") is None and not (pathlib.Path(os.environ["CARGO_HOME"]) / "bin" / "cargo").exists():
    ru = ws / "rustup-init"
    urllib.request.urlretrieve("https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init", str(ru))
    os.chmod(ru, 0o755)
PYEOF

if ! command -v cargo >/dev/null 2>&1 && [ -x "${WORKSPACE}/rustup-init" ]; then
  "${WORKSPACE}/rustup-init" -y --profile minimal --no-modify-path
  rm -f "${WORKSPACE}/rustup-init"
fi

if [ ! -x "${WORKSPACE}/venv/bin/python" ]; then
  python3 -m venv --system-site-packages "${WORKSPACE}/venv"
fi
PY="${WORKSPACE}/venv/bin/python"
export PYTHONPATH="${ROOT}:${ROOT}/sim:${ROOT}/dsl:${PYTHONPATH:-}"

"${PY}" -m pip install -q uv
PRE_TORCH="$("${PY}" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__.split("+")[0])')"
printf 'torch==%s\n' "${PRE_TORCH}" > "${WORKSPACE}/pip_constraints.txt"
uv pip install -q -p "${PY}" -c "${WORKSPACE}/pip_constraints.txt" \
  "transformers>=4.51" peft accelerate safetensors sentencepiece protobuf \
  mistral-common huggingface_hub gguf httpx maturin boto3 numpy cmake ninja
# Optional H100 accelerators (non-fatal if incompatible wheel)
uv pip install -q -p "${PY}" -c "${WORKSPACE}/pip_constraints.txt" liger-kernel bitsandbytes || true

if ! command -v node >/dev/null 2>&1; then
  log "[setup] Fetching portable Node.js 20 binary for dsl/parse.js..."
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

if ! "${PY}" -c "import m2x_sim" >/dev/null 2>&1; then
  log "[setup] Compiling Rust m2x_sim..."
  (cd "${ROOT}/sim" && maturin build --release -i "${PY}" && "${PY}" -m pip install -q --force-reinstall target/wheels/m2x_sim-*.whl)
fi

# ------------------------------------------------------------------------------
# 0. Early PyTorch Parity Gate (fail fast BEFORE llama.cpp build & HF download!)
# ------------------------------------------------------------------------------
log "=== [0/7] PyTorch H100 Parity Gate (single-pass CE, packed mask, DPO, merge) ==="
(cd "${ROOT}" && "${PY}" -u -m unittest \
  omega_v7.test_train_omega_v7.TestDrGRPOAndDPO.test_batched_dpo_logprob_and_grad_parity \
  omega_v7.test_train_omega_v7.TestOmegaV73Upgrades.test_torch_single_pass_ce_packed_parity_comp_only_and_merge) \
  2>&1 | tee -a "${PIPELINE_LOG}"

if [ ! -x "${LLAMA_CPP}/build/bin/llama-server" ]; then
  CC_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' .')"
  log "[setup] Building llama.cpp CUDA (sm_${CC_ARCH})..."
  cmake -S "${LLAMA_CPP}" -B "${LLAMA_CPP}/build" \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CC_ARCH}" -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
  cmake --build "${LLAMA_CPP}/build" --target llama-server llama-quantize llama-imatrix -j "$(nproc)"
fi

if [ ! -f "${BASE_TEXT_MODEL}/config.json" ]; then
  log "[setup] Extracting text-only Ministral-3-3B..."
  "${PY}" -u "${ROOT}/sft/extract_text.py" --model "mistralai/Ministral-3-3B-Base-2512" --out "${BASE_TEXT_MODEL}" 2>&1 | tee -a "${PIPELINE_LOG}"
fi

cd "${ROOT}"
S3_SYNC="${ROOT}/colab/ovh_s3_sync.py"
TRAINER="${ROOT}/omega_v7/train_omega_v7.py"

upload_s3_dir() {
  "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload-dir "$1" "${S3_PREFIX}/$2" 2>&1 | tee -a "${PIPELINE_LOG}" || true
}
upload_s3_file() {
  "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "$1" "${S3_PREFIX}/$2" 2>&1 | tee -a "${PIPELINE_LOG}" || true
}
trap 'upload_s3_file "${PIPELINE_LOG}" "pipeline_v8.log"' EXIT

# ------------------------------------------------------------------------------
# 1. Build v8 continual SFT mixture (v8_friction + dedup stage3 unique + replay)
# ------------------------------------------------------------------------------
log "=== [1/7] Preparing v8 continual SFT + anchor corpora ==="
if [ ! -f "${V8_DATA_DIR}/v8_friction_sft.jsonl" ]; then
  "${PY}" -u "${ROOT}/omega_v7/build_v8_friction_data.py" \
    --per-family "${FRICTION_PER_FAMILY}" \
    --out-dir "${V8_DATA_DIR}" 2>&1 | tee -a "${PIPELINE_LOG}"
fi
upload_s3_file "${V8_DATA_DIR}/v8_friction_report.json" "v8_data/v8_friction_report.json"

"${PY}" -u - "${DATA_DIR}" "${V8_DATA_DIR}" "${STAGE2_REPLAY_N}" "${MAX_LIVE_REPEAT}" <<'PYEOF'
import json, pathlib, random, sys
from collections import Counter

data_dir = pathlib.Path(sys.argv[1])
v8_dir = pathlib.Path(sys.argv[2])
s2_n = int(sys.argv[3])
max_rep = int(sys.argv[4])
rng = random.Random(202608)

def read_jsonl(p):
    if not p.is_file():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

friction = read_jsonl(v8_dir / "v8_friction_sft.jsonl")
s3_raw = read_jsonl(data_dir / "stage3_live_living_mind.jsonl")
s2_raw = read_jsonl(data_dir / "stage2_cf_pro_human_ttf.jsonl")

# Cap repetition strictly at max_rep (NO 7.98x memorization!)
counts = Counter()
s3_kept = []
for r in s3_raw:
    key = r.get("root_id") or r.get("id") or r.get("text", "")[:120]
    if counts[key] < max_rep:
        counts[key] += 1
        s3_kept.append(r)

rng.shuffle(s2_raw)
s2_replay = s2_raw[: min(s2_n, len(s2_raw))]

mix = list(friction) + list(s3_kept) + list(s2_replay)
rng.shuffle(mix)
out_mix = v8_dir / "v8_continual_sft.jsonl"
with out_mix.open("w", encoding="utf-8") as fh:
    for r in mix:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")

out_anchor = v8_dir / "v8_anchor.jsonl"
with out_anchor.open("w", encoding="utf-8") as fh:
    for r in s2_replay[: min(4000, len(s2_replay))]:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")

rep = {
    "friction_rows": len(friction),
    "stage3_kept_rows": len(s3_kept),
    "stage2_replay_rows": len(s2_replay),
    "total_rows": len(mix),
    "max_live_repeat": max_rep,
}
(v8_dir / "v8_mix_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
print("[v8-mix]", json.dumps(rep), flush=True)
PYEOF

# ------------------------------------------------------------------------------
# 2. 20-step H100 Throughput Micro-Bench (OOM-safe auto-selector!)
# ------------------------------------------------------------------------------
# Note: Ministral-3-3B LoRA with GC=OFF @ 16384 tok/microbatch OOMs 80GB H100
# because LoRA dropout saves 7 extra activation copies/layer + 4D packed mask.
# Benchmark max_seq_len=4096 across safe configs & auto-select fastest winner!
V8_MAX_SEQ="${V8_MAX_SEQ:-4096}"
log "=== [2/7] 20-step H100 throughput micro-bench (max_seq_len=${V8_MAX_SEQ}) ==="
mkdir -p "${WORK_DIR}/microbench"

BEST_CFG="lora_nogc_4k"
BEST_TPS="0"
BENCH_ARGS_MAP_FILE="${WORK_DIR}/microbench/candidates.txt"
cat > "${BENCH_ARGS_MAP_FILE}" <<EOF
lora_nogc_4k|--init-lora ${WORKSPACE}/base_stage2_lora --no-gc --pack-sequences --micro-batch-tokens 4096 --max-seq-len ${V8_MAX_SEQ} --sft-lr ${SFT_V8_LR}
lora_nogc_8k|--init-lora ${WORKSPACE}/base_stage2_lora --no-gc --pack-sequences --micro-batch-tokens 8192 --max-seq-len ${V8_MAX_SEQ} --sft-lr ${SFT_V8_LR}
lora_gc_16k|--init-lora ${WORKSPACE}/base_stage2_lora --pack-sequences --micro-batch-tokens 16384 --max-seq-len ${V8_MAX_SEQ} --sft-lr ${SFT_V8_LR}
EOF
if [ "${RUN_FULL_FT_BENCH}" = "1" ]; then
  echo "fullft_nogc_4k|--full-ft-single --no-gc --pack-sequences --micro-batch-tokens 4096 --max-seq-len ${V8_MAX_SEQ} --sft-lr 1.5e-5" >> "${BENCH_ARGS_MAP_FILE}"
fi

WIN_TRAIN_FLAGS=""
WIN_NAME="lora_nogc_4k"
while IFS='|' read -r cname cflags; do
  [ -z "${cname}" ] && continue
  cdir="${WORK_DIR}/bench_${cname}"
  rm -rf "${cdir}"
  log "[microbench] Trying ${cname}: ${cflags}"
  # shellcheck disable=SC2086
  if "${PY}" -u "${TRAINER}" --phase sft \
    --backbone ministral-3-3b --model "${BASE_TEXT_MODEL}" \
    --work-dir "${cdir}" \
    --stages stage3_live_living_mind --stage3-data "${V8_DATA_DIR}/v8_continual_sft.jsonl" \
    --max-steps 20 --fused-ce auto \
    --loss-balance bucket --corrective-max-share 0.20 --act-min-share 0.35 \
    --lr-schedule wsd --wsd-decay-ratio 0.15 \
    ${cflags} 2>&1 | tee -a "${PIPELINE_LOG}"; then
    rpt="${cdir}/sft/sft_report.json"
    if [ -f "${rpt}" ]; then
      upload_s3_file "${rpt}" "microbench/${cname}_sft_report.json"
      ctps="$("${PY}" -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['stages'][0]['tok_per_s'])" "${rpt}")"
      log "[microbench] RESULT ${cname}: tok_per_s=${ctps}"
      # Only continual LoRA candidates (initialized from base_stage2_lora) compete for Stage 3 winner!
      if [ "${cname}" != "fullft_nogc_4k" ]; then
        is_better="$("${PY}" -c "import sys; print(1 if float(sys.argv[1]) > float(sys.argv[2]) else 0)" "${ctps}" "${BEST_TPS}")"
        if [ "${is_better}" = "1" ]; then
          BEST_TPS="${ctps}"
          WIN_NAME="${cname}"
          WIN_TRAIN_FLAGS="${cflags}"
        fi
      fi
    fi
  else
    log "[microbench] SKIP ${cname} (OOM or error — continuing)"
  fi
done < "${BENCH_ARGS_MAP_FILE}"

# Fallback strictly if every microbench had an issue
if [ -z "${WIN_TRAIN_FLAGS}" ]; then
  WIN_NAME="lora_gc_8k_fallback"
  WIN_TRAIN_FLAGS="--init-lora ${WORKSPACE}/base_stage2_lora --pack-sequences --micro-batch-tokens 8192 --max-seq-len ${V8_MAX_SEQ} --sft-lr ${SFT_V8_LR}"
fi
log "[microbench] WINNER=${WIN_NAME} tok_per_s=${BEST_TPS} flags=${WIN_TRAIN_FLAGS}"
printf '{"winner":"%s","tok_per_s":%s,"flags":"%s"}\n' "${WIN_NAME}" "${BEST_TPS}" "${WIN_TRAIN_FLAGS}" > "${WORK_DIR}/microbench/winner.json"
upload_s3_file "${WORK_DIR}/microbench/winner.json" "microbench/winner.json"

# ------------------------------------------------------------------------------
# 3. Continual SFT v8.0 from stage2_base (WSD + stable plateau + bucket balance)
# ------------------------------------------------------------------------------
log "=== [3/7] Continual SFT v8.0 (${WIN_NAME}, WSD, save-stable-ckpt, packing, bucket balance) ==="
# shellcheck disable=SC2086
"${PY}" -u "${TRAINER}" --phase sft \
  --backbone ministral-3-3b --model "${BASE_TEXT_MODEL}" \
  --work-dir "${WORK_DIR}/sft_v8" \
  --stages stage3_live_living_mind \
  --stage3-data "${V8_DATA_DIR}/v8_continual_sft.jsonl" \
  --train "${V8_DATA_DIR}/v8_anchor.jsonl" \
  --fused-ce auto \
  --loss-balance bucket --corrective-max-share 0.20 --act-min-share 0.35 \
  --boost-act-critical \
  --lr-schedule wsd --wsd-decay-ratio 0.15 --save-stable-ckpt \
  ${WIN_TRAIN_FLAGS} \
  2>&1 | tee -a "${PIPELINE_LOG}"
if [ -d "${WORK_DIR}/sft_v8/pre_rl_sft" ]; then
  upload_s3_dir "${WORK_DIR}/sft_v8/pre_rl_sft" "sft_v8/pre_rl_sft"
fi
upload_s3_file "${WORK_DIR}/sft_v8/sft/sft_report.json" "sft_v8/sft_report.json"
[ -d "${WORK_DIR}/sft_v8/sft/stable_plateau" ] && \
  upload_s3_dir "${WORK_DIR}/sft_v8/sft/stable_plateau" "sft_v8/stable_plateau" || true

# Helper: handle both LoRA adapter dir and full HF checkpoint dir seamlessly
merge_to_q8() {
  local name="$1"
  local src_dir="$2"
  local m_hf="${WORK_DIR}/merged/${name}_hf"
  local f16="${WORK_DIR}/merged/${name}-F16.gguf"
  local q8="${WORK_DIR}/merged/${name}-Q8_0.gguf"
  mkdir -p "${WORK_DIR}/merged"
  if [ -f "${src_dir}/adapter_config.json" ]; then
    log "[merge] LoRA ${name} (${src_dir}) -> ${q8}"
    "${PY}" -u - "${BASE_TEXT_MODEL}" "${src_dir}" "${m_hf}" <<'PYEOF'
import os, pathlib, sys
sys.path.insert(0, os.path.join(os.environ["WORKSPACE"], "m2x"))
import omega_v7.train_omega_v7 as om
st = om.detect_gpu_strategy(override="auto", backbone="ministral-3-3b")
om.merge_adapter_clean(sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), st)
PYEOF
  else
    log "[merge] Full-HF ${name} (${src_dir}) -> ${q8}"
    rm -rf "${m_hf}"
    ln -s "${src_dir}" "${m_hf}"
  fi
  "${PY}" -u "${LLAMA_CPP}/convert_hf_to_gguf.py" "${m_hf}" --outfile "${f16}" --outtype f16
  "${LLAMA_CPP}/build/bin/llama-quantize" "${f16}" "${q8}" Q8_0
  rm -f "${f16}"
}

merge_to_q8 "stage2_base" "${WORKSPACE}/base_stage2_lora"
merge_to_q8 "sft_v8" "${WORK_DIR}/sft_v8/pre_rl_sft"

# ------------------------------------------------------------------------------
# 4. Online Parallel Rust m2x_sim Rollouts (RFT + On-Policy DPO + Dr.GRPO)
# ------------------------------------------------------------------------------
RL_OUT="${WORK_DIR}/rl_rollouts"
mkdir -p "${RL_OUT}"
log "=== [4/7] Running parallel Rust rollouts (prompts=${RL_NUM_PROMPTS}, G=${RL_GROUP_SIZE}) ==="
"${LLAMA_CPP}/build/bin/llama-server" \
  -m "${WORK_DIR}/merged/sft_v8-Q8_0.gguf" \
  --host 127.0.0.1 --port 8093 -ngl 99 -fa on \
  -c "$((RL_WORKERS * 4096))" --parallel "${RL_WORKERS}" >"${RL_OUT}/llama_rollout.log" 2>&1 &
SRV_PID=$!
for _ in $(seq 1 90); do
  if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8093/health', timeout=2)" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
"${PY}" -u "${ROOT}/omega_v7/rollout_dr_grpo.py" \
  --url http://127.0.0.1:8093 \
  --workers "${RL_WORKERS}" \
  --group-size "${RL_GROUP_SIZE}" \
  --num-prompts "${RL_NUM_PROMPTS}" \
  --temp 0.7 \
  --max-turns 8 \
  --out-dir "${RL_OUT}" 2>&1 | tee -a "${PIPELINE_LOG}" || true
kill "${SRV_PID}" 2>/dev/null || true
wait "${SRV_PID}" 2>/dev/null || true
upload_s3_file "${RL_OUT}/rollout_report.json" "rl_rollouts/rollout_report.json"

# ------------------------------------------------------------------------------
# 5. On-Policy DPO (fractional epoch) + Batched Dr.GRPO
# ------------------------------------------------------------------------------
log "=== [5/7] On-Policy DPO + Batched Dr.GRPO ==="
DPO_SRC="${V8_DATA_DIR}/v8_friction_dpo.jsonl"
if [ -s "${RL_OUT}/on_policy_dpo.jsonl" ]; then
  cat "${RL_OUT}/on_policy_dpo.jsonl" "${V8_DATA_DIR}/v8_friction_dpo.jsonl" > "${V8_DATA_DIR}/combined_onpolicy_dpo.jsonl"
  DPO_SRC="${V8_DATA_DIR}/combined_onpolicy_dpo.jsonl"
fi
"${PY}" -u "${TRAINER}" --phase dpo \
  --backbone ministral-3-3b --model "${BASE_TEXT_MODEL}" \
  --work-dir "${WORK_DIR}/dpo_v8" \
  --init-lora "${WORK_DIR}/sft_v8/pre_rl_sft" \
  --dpo-data "${DPO_SRC}" \
  --anchor-data "${V8_DATA_DIR}/v8_anchor.jsonl" \
  --dpo-lr 1e-6 --dpo-beta 0.15 --dpo-epochs 0.5 \
  --dpo-grad-accum 8 --dpo-batch-pairs 8 --dpo-ref-batch-pairs 32 \
  2>&1 | tee -a "${PIPELINE_LOG}"
upload_s3_dir "${WORK_DIR}/dpo_v8/dpo/latest" "dpo_v8/latest"
upload_s3_file "${WORK_DIR}/dpo_v8/dpo/dpo_report.json" "dpo_v8/dpo_report.json"

FINAL_LORA="${WORK_DIR}/dpo_v8/dpo/latest"
if [ -s "${RL_OUT}/rl_groups.jsonl" ]; then
  "${PY}" -u "${TRAINER}" --phase rl \
    --backbone ministral-3-3b --model "${BASE_TEXT_MODEL}" \
    --work-dir "${WORK_DIR}/rl_v8" \
    --init-lora "${WORK_DIR}/dpo_v8/dpo/latest" \
    --rl-groups "${RL_OUT}/rl_groups.jsonl" \
    --anchor-data "${V8_DATA_DIR}/v8_anchor.jsonl" \
    --rl-lr 1e-6 --rl-beta-kl 0.04 \
    2>&1 | tee -a "${PIPELINE_LOG}" || true
  if [ -f "${WORK_DIR}/rl_v8/rl/latest/adapter_config.json" ]; then
    upload_s3_dir "${WORK_DIR}/rl_v8/rl/latest" "rl_v8/latest"
    upload_s3_file "${WORK_DIR}/rl_v8/rl/rl_report.json" "rl_v8/rl_report.json"
    FINAL_LORA="${WORK_DIR}/rl_v8/rl/latest"
  fi
fi

# Optional Model Soup (0.5 sft_v8 + 0.5 final RL/DPO)
if [ "${DO_SOUP_MERGE}" = "1" ] && [ "${FINAL_LORA}" != "${WORK_DIR}/sft_v8/pre_rl_sft" ]; then
  log "=== [5b/7] Model Soup: 0.5*sft_v8 + 0.5*final_dpo_rl ==="
  "${PY}" -u "${TRAINER}" --phase merge \
    --merge-models "${WORK_DIR}/sft_v8/pre_rl_sft,${FINAL_LORA}" \
    --merge-weights "0.5,0.5" \
    --out-merged "${WORK_DIR}/soup_v8" 2>&1 | tee -a "${PIPELINE_LOG}" || true
  [ -f "${WORK_DIR}/soup_v8/adapter_config.json" ] && upload_s3_dir "${WORK_DIR}/soup_v8" "soup_v8" || true
fi

# ------------------------------------------------------------------------------
# 6. Export Q8_0 candidates & benchmark OMEGA v3 (reps=3, paired bootstrap CI95!)
# ------------------------------------------------------------------------------
log "=== [6/7] OMEGA BENCH v3 Ablation (F01..F13, reps=${V3_REPS}) ==="
BENCH_DIR="${WORK_DIR}/bench_v3"
mkdir -p "${BENCH_DIR}"

eval_v3() {
  local name="$1"
  local q8="$2"
  local cmp="${3:-}"
  local extra=()
  [ -n "${cmp}" ] && [ -f "${cmp}" ] && extra+=(--compare-json "${cmp}")
  CUDA_VISIBLE_DEVICES=0 "${PY}" -u "${ROOT}/bench_omega_v3/run_omega_v3_sim.py" \
    --gguf "${name}=${q8}" \
    --model-name "${name}" \
    --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
    --pilot omega --families all --workers 6 --reps "${V3_REPS}" --temp 0.0 --port 8094 \
    "${extra[@]}" \
    --out-json "${BENCH_DIR}/${name}_v3.json" \
    --out-md "${BENCH_DIR}/${name}_v3.md" 2>&1 | tee -a "${PIPELINE_LOG}"
}

eval_v3 "stage2_base" "${WORK_DIR}/merged/stage2_base-Q8_0.gguf"
BASE_V3="${BENCH_DIR}/stage2_base_v3.json"
eval_v3 "sft_v8" "${WORK_DIR}/merged/sft_v8-Q8_0.gguf" "${BASE_V3}"

merge_to_q8 "dpo_v8" "${WORK_DIR}/dpo_v8/dpo/latest"
eval_v3 "dpo_v8" "${WORK_DIR}/merged/dpo_v8-Q8_0.gguf" "${BASE_V3}"

CANDS="stage2_base sft_v8 dpo_v8"
if [ -f "${WORK_DIR}/rl_v8/rl/latest/adapter_config.json" ]; then
  merge_to_q8 "rl_v8" "${WORK_DIR}/rl_v8/rl/latest"
  eval_v3 "rl_v8" "${WORK_DIR}/merged/rl_v8-Q8_0.gguf" "${BASE_V3}"
  CANDS="${CANDS} rl_v8"
fi
if [ -f "${WORK_DIR}/soup_v8/adapter_config.json" ]; then
  merge_to_q8 "soup_v8" "${WORK_DIR}/soup_v8"
  eval_v3 "soup_v8" "${WORK_DIR}/merged/soup_v8-Q8_0.gguf" "${BASE_V3}"
  CANDS="${CANDS} soup_v8"
fi

WINNER="$(${PY} - "${BENCH_DIR}" "${CANDS}" <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
best_n, best_s, rows = "stage2_base", -1.0, []
for n in sys.argv[2].split():
    p = d / f"{n}_v3.json"
    if not p.is_file():
        continue
    j = json.loads(p.read_text(encoding="utf-8"))
    sc = float(j.get("S_sim_mean", 0.0))
    rows.append({"name": n, "S_sim_mean": sc, "CI95": j.get("CI95"), "state_groundedness": j.get("state_groundedness"), "F13_recovery_rate": j.get("F13_recovery_rate"), "comparison": j.get("comparison")})
    if sc > best_s:
        best_n, best_s = n, sc
(d / "ablation_v3_summary.json").write_text(json.dumps({"winner": best_n, "best_S_sim_mean": best_s, "candidates": rows}, indent=2) + "\n", encoding="utf-8")
print(best_n)
PYEOF
)"
upload_s3_dir "${BENCH_DIR}" "bench_v3"

# ------------------------------------------------------------------------------
# 7. Export Winner Clean GGUFs (Q8_0, Q6_K, Q5_K_M, Q4_K_M — no no-op io6)
# ------------------------------------------------------------------------------
log "=== [7/7] WINNER=${WINNER}! Exporting clean GGUF suite ==="
WIN_HF="${WORK_DIR}/merged/${WINNER}_hf"
F16="${MODELS_DIR}/${MODEL_PREFIX}-F16.gguf"
IMAT="${MODELS_DIR}/${MODEL_PREFIX}.imatrix.gguf"
"${PY}" -u "${LLAMA_CPP}/convert_hf_to_gguf.py" "${WIN_HF}" --outfile "${F16}" --outtype f16
if [ -f "${DATA_DIR}/imatrix_calibration_512.txt" ]; then
  "${LLAMA_CPP}/build/bin/llama-imatrix" -m "${F16}" -f "${DATA_DIR}/imatrix_calibration_512.txt" -o "${IMAT}" -ngl 99 --chunks 64 || true
fi
for q in Q8_0 Q6_K Q5_K_M Q4_K_M; do
  OUT_G="${MODELS_DIR}/${MODEL_PREFIX}-${q}.gguf"
  if [ "${q}" != "Q8_0" ] && [ -f "${IMAT}" ]; then
    "${LLAMA_CPP}/build/bin/llama-quantize" --imatrix "${IMAT}" "${F16}" "${OUT_G}" "${q}"
  else
    "${LLAMA_CPP}/build/bin/llama-quantize" "${F16}" "${OUT_G}" "${q}"
  fi
  sha256sum "${OUT_G}" > "${OUT_G}.sha256"
  upload_s3_file "${OUT_G}" "models/$(basename "${OUT_G}")"
  upload_s3_file "${OUT_G}.sha256" "models/$(basename "${OUT_G}").sha256"
done
rm -f "${F16}"

printf 'DONE_OMEGA_V8 %s winner=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "${WINNER}" > "${WORK_DIR}/DONE"
upload_s3_file "${WORK_DIR}/DONE" "DONE"
log "=== M2X OMEGA v8 COMPLETE! WINNER=${WINNER} ==="
