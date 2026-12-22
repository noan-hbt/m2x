#!/usr/bin/env bash
# ==============================================================================
# M2X OMEGA v8 — 4x H200 Turbo Pipeline (ALL 4 GPUs utilized! Hard cap 90 min)
# ==============================================================================
# - [0/7] Early PyTorch Parity Gate (2s, right after m2x_sim)
# - [1/7] Mix v8_friction + dedup stage3 (max 2x) + 12k stage2 replay
# - [2/7] 4x H200 DDP SFT v8.0 (torchrun --nproc_per_node=4, WSD + packing +
#         bucket-balanced loss + GC=OFF on 141GB H200 VRAM!)
# - [3/7] 4-GPU parallel llama-server rollouts (4x12=48 slots, 256x8=2048 eps!)
# - [4/7] On-policy DPO (0.5 ep, bs=16, ref_bs=64) + Batched Dr.GRPO + Soup
# - [5/7] 4-GPU parallel OMEGA BENCH v3 (stage2_base/sft_v8/dpo_v8/rl_v8/soup_v8)
# - [6/7] Clean GGUF export (Q8_0, Q6_K, Q5_K_M, Q4_K_M) + S3 sync + DONE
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

S3_PREFIX="${S3_PREFIX:-omega_v8_h200}"
LAUNCH_S3_PREFIX="${LAUNCH_S3_PREFIX:-omega_v8_launch}"
BASE_S3_STAGE2="${BASE_S3_STAGE2:-omega_v7_h100/sft/stage2_cf_pro_human_ttf/latest}"
WORK_DIR="${WORKSPACE}/runs/omega_v8"
MODELS_DIR="${WORKSPACE}/models/omega_v8"
ROOT="${WORKSPACE}/m2x"
DATA_DIR="${ROOT}/data/omega_v7"
V8_DATA_DIR="${WORK_DIR}/v8_data"
LLAMA_CPP="${WORKSPACE}/llama.cpp"
BASE_TEXT_MODEL="${WORKSPACE}/models/ministral_3b_text"
PIPELINE_LOG="${WORK_DIR}/pipeline_v8_h200.log"
OVH_S3_CREDS="${WORKSPACE}/.ovh_s3_creds.json"
MODEL_PREFIX="${MODEL_PREFIX:-m2x_omega_v8}"

NGPUS="${NGPUS:-4}"
STAGE2_REPLAY_N="${STAGE2_REPLAY_N:-12000}"
MAX_LIVE_REPEAT="${MAX_LIVE_REPEAT:-2}"
SFT_V8_LR="${SFT_V8_LR:-4e-5}"
V8_MAX_SEQ="${V8_MAX_SEQ:-4096}"
MB_TOK="${MB_TOK:-8192}"
RL_PROMPTS_PER_GPU="${RL_PROMPTS_PER_GPU:-64}"
RL_GROUP_SIZE="${RL_GROUP_SIZE:-8}"
RL_SLOTS_PER_GPU="${RL_SLOTS_PER_GPU:-12}"
V3_REPS="${V3_REPS:-3}"

mkdir -p "${WORK_DIR}" "${MODELS_DIR}" "${DATA_DIR}" "${V8_DATA_DIR}" "${WORKSPACE}/runs"
cd "${WORKSPACE}"

log() {
  local ts msg
  ts="$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  msg="[${ts}] $*"
  printf '%s\n' "${msg}" | tee -a "${PIPELINE_LOG}"
}

log "=== M2X OMEGA v8 4xH200 TURBO BOOTSTRAP (uid=$(id -u), ws=${WORKSPACE}, s3=${S3_PREFIX}) ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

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

arc = ws / "m2x_repo_v8.tar.gz"
s3.download_file(b, f"{launch_pfx}/m2x_repo.tar.gz", str(arc))
m2x = ws / "m2x"
m2x.mkdir(parents=True, exist_ok=True)
with tarfile.open(arc, "r:gz") as tf:
    tf.extractall(m2x)
arc.unlink(missing_ok=True)

data_dir = m2x / "data" / "omega_v7"
data_dir.mkdir(parents=True, exist_ok=True)
for o in s3.list_objects_v2(Bucket=b, Prefix="omega_v7_serialized/").get("Contents", []):
    k = o["Key"]
    fn = k.split("/")[-1]
    if not fn or fn == "manifest.json":
        continue
    dst = data_dir / fn
    s3.download_file(b, k, str(dst))
    assert dst.stat().st_size == o["Size"]

v8_dir = ws / "runs" / "omega_v8" / "v8_data"
v8_dir.mkdir(parents=True, exist_ok=True)
for fn in ("v8_friction_sft.jsonl", "v8_friction_dpo.jsonl", "v8_friction_report.json"):
    s3.download_file(b, f"{launch_pfx}/v8_friction/{fn}", str(v8_dir / fn))

st2_pfx = os.environ.get("BASE_S3_STAGE2", "omega_v7_h100/sft/stage2_cf_pro_human_ttf/latest") + "/"
st2_dst = ws / "base_stage2_lora"
st2_dst.mkdir(parents=True, exist_ok=True)
for o in s3.list_objects_v2(Bucket=b, Prefix=st2_pfx).get("Contents", []):
    fn = o["Key"].split("/")[-1]
    if fn:
        s3.download_file(b, o["Key"], str(st2_dst / fn))
assert (st2_dst / "adapter_config.json").is_file()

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

if [ ! -x "${WORKSPACE}/venv/bin/python" ]; then
  python3 -m venv --system-site-packages "${WORKSPACE}/venv"
fi
PY="${WORKSPACE}/venv/bin/python"
TORCHRUN="${WORKSPACE}/venv/bin/torchrun"
export PYTHONPATH="${ROOT}:${ROOT}/sim:${ROOT}/dsl:${PYTHONPATH:-}"

"${PY}" -m pip install -q uv
PRE_TORCH="$("${PY}" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__.split("+")[0])')"
printf 'torch==%s\n' "${PRE_TORCH}" > "${WORKSPACE}/pip_constraints.txt"
uv pip install -q -p "${PY}" -c "${WORKSPACE}/pip_constraints.txt" \
  "transformers>=4.51" peft accelerate safetensors sentencepiece protobuf \
  mistral-common huggingface_hub gguf httpx maturin boto3 numpy cmake ninja
uv pip install -q -p "${PY}" -c "${WORKSPACE}/pip_constraints.txt" liger-kernel bitsandbytes || true

if ! command -v node >/dev/null 2>&1; then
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

log "=== [0/6] PyTorch Parity Gate ==="
(cd "${ROOT}" && "${PY}" -u -m unittest \
  omega_v7.test_train_omega_v7.TestDrGRPOAndDPO.test_batched_dpo_logprob_and_grad_parity \
  omega_v7.test_train_omega_v7.TestOmegaV73Upgrades.test_torch_single_pass_ce_packed_parity_comp_only_and_merge) \
  2>&1 | tee -a "${PIPELINE_LOG}"

if [ ! -x "${LLAMA_CPP}/build/bin/llama-server" ]; then
  CC_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' .')"
  log "[setup] Building llama.cpp CUDA (sm_${CC_ARCH}) on $(nproc) cores..."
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
upload_s3_dir() { "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload-dir "$1" "${S3_PREFIX}/$2" 2>&1 | tee -a "${PIPELINE_LOG}" || true; }
upload_s3_file() { "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "$1" "${S3_PREFIX}/$2" 2>&1 | tee -a "${PIPELINE_LOG}" || true; }
trap 'upload_s3_file "${PIPELINE_LOG}" "pipeline_v8_h200.log"' EXIT

# 1. Build v8 continual mixture
log "=== [1/6] Building v8 continual SFT + anchor corpora ==="
"${PY}" -u - "${DATA_DIR}" "${V8_DATA_DIR}" "${STAGE2_REPLAY_N}" "${MAX_LIVE_REPEAT}" <<'PYEOF'
import json, pathlib, random, sys
from collections import Counter

data_dir, v8_dir, s2_n, max_rep = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
rng = random.Random(202608)
def read_jsonl(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.is_file() else []

friction = read_jsonl(v8_dir / "v8_friction_sft.jsonl")
s3_raw = read_jsonl(data_dir / "stage3_live_living_mind.jsonl")
s2_raw = read_jsonl(data_dir / "stage2_cf_pro_human_ttf.jsonl")

counts = Counter()
s3_kept = []
for r in s3_raw:
    k = r.get("root_id") or r.get("id") or r.get("text", "")[:120]
    if counts[k] < max_rep:
        counts[k] += 1
        s3_kept.append(r)

rng.shuffle(s2_raw)
s2_replay = s2_raw[: min(s2_n, len(s2_raw))]
mix = list(friction) + list(s3_kept) + list(s2_replay)
rng.shuffle(mix)

with (v8_dir / "v8_continual_sft.jsonl").open("w", encoding="utf-8") as fh:
    for r in mix:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
with (v8_dir / "v8_anchor.jsonl").open("w", encoding="utf-8") as fh:
    for r in s2_replay[: min(4000, len(s2_replay))]:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
rep = {"friction_rows": len(friction), "stage3_kept_rows": len(s3_kept), "stage2_replay_rows": len(s2_replay), "total_rows": len(mix)}
(v8_dir / "v8_mix_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
print("[v8-mix]", json.dumps(rep), flush=True)
PYEOF
upload_s3_file "${V8_DATA_DIR}/v8_mix_report.json" "v8_data/v8_mix_report.json"

# 2. 4x H200 DDP Continual SFT v8.0 (WSD + packing + GC=OFF on 141GB VRAM + bucket balance)
log "=== [2/6] 4x H200 DDP Continual SFT v8.0 (mb=${MB_TOK}, seq=${V8_MAX_SEQ}, lr=${SFT_V8_LR}) ==="
"${TORCHRUN}" --standalone --nproc_per_node="${NGPUS}" "${TRAINER}" --phase sft \
  --backbone ministral-3-3b --model "${BASE_TEXT_MODEL}" \
  --work-dir "${WORK_DIR}/sft_v8" \
  --lora-only --init-lora "${WORKSPACE}/base_stage2_lora" \
  --stages stage3_live_living_mind \
  --stage3-data "${V8_DATA_DIR}/v8_continual_sft.jsonl" \
  --train "${V8_DATA_DIR}/v8_anchor.jsonl" \
  --sft-lr "${SFT_V8_LR}" \
  --no-gc --pack-sequences --fused-ce auto \
  --micro-batch-tokens "${MB_TOK}" --max-seq-len "${V8_MAX_SEQ}" \
  --loss-balance bucket --corrective-max-share 0.20 --act-min-share 0.35 \
  --boost-act-critical \
  --lr-schedule wsd --wsd-decay-ratio 0.15 --save-stable-ckpt \
  2>&1 | tee -a "${PIPELINE_LOG}"
upload_s3_dir "${WORK_DIR}/sft_v8/pre_rl_sft" "sft_v8/pre_rl_sft"
upload_s3_file "${WORK_DIR}/sft_v8/sft/sft_report.json" "sft_v8/sft_report.json"
[ -d "${WORK_DIR}/sft_v8/sft/stable_plateau" ] && upload_s3_dir "${WORK_DIR}/sft_v8/sft/stable_plateau" "sft_v8/stable_plateau" || true

merge_to_q8() {
  local name="$1"
  local lora_dir="$2"
  local m_hf="${WORK_DIR}/merged/${name}_hf"
  local f16="${WORK_DIR}/merged/${name}-F16.gguf"
  local q8="${WORK_DIR}/merged/${name}-Q8_0.gguf"
  mkdir -p "${WORK_DIR}/merged"
  log "[merge] ${name} -> ${q8}"
  "${PY}" -u - "${BASE_TEXT_MODEL}" "${lora_dir}" "${m_hf}" <<'PYEOF'
import os, pathlib, sys
sys.path.insert(0, os.path.join(os.environ["WORKSPACE"], "m2x"))
import omega_v7.train_omega_v7 as om
st = om.detect_gpu_strategy(override="auto", backbone="ministral-3-3b")
om.merge_adapter_clean(sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), st)
PYEOF
  "${PY}" -u "${LLAMA_CPP}/convert_hf_to_gguf.py" "${m_hf}" --outfile "${f16}" --outtype f16
  "${LLAMA_CPP}/build/bin/llama-quantize" "${f16}" "${q8}" Q8_0
  rm -f "${f16}"
}

merge_to_q8 "stage2_base" "${WORKSPACE}/base_stage2_lora"
merge_to_q8 "sft_v8" "${WORK_DIR}/sft_v8/pre_rl_sft"

# 3. 4-GPU Parallel Online Rust m2x_sim Rollouts (4 x 12 = 48 slots!)
RL_OUT="${WORK_DIR}/rl_rollouts"
mkdir -p "${RL_OUT}"
log "=== [3/6] 4-GPU parallel Rust rollouts (${NGPUS}x${RL_PROMPTS_PER_GPU} prompts, G=${RL_GROUP_SIZE}) ==="
PIDS=()
for g in $(seq 0 $((NGPUS - 1))); do
  port=$((8093 + g))
  sdir="${RL_OUT}/shard_${g}"
  mkdir -p "${sdir}"
  seed_base=$((600000 + g * 10000))
  (
    CUDA_VISIBLE_DEVICES="${g}" "${LLAMA_CPP}/build/bin/llama-server" \
      -m "${WORK_DIR}/merged/sft_v8-Q8_0.gguf" \
      --host 127.0.0.1 --port "${port}" -ngl 99 -fa on \
      -c "$((RL_SLOTS_PER_GPU * 4096))" --parallel "${RL_SLOTS_PER_GPU}" >"${sdir}/llama.log" 2>&1 &
    spid=$!
    trap "kill ${spid} 2>/dev/null || true; wait ${spid} 2>/dev/null || true" EXIT
    for _ in $(seq 1 90); do
      python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${port}/health', timeout=2)" >/dev/null 2>&1 && break
      sleep 1
    done
    "${PY}" -u "${ROOT}/omega_v7/rollout_dr_grpo.py" \
      --url "http://127.0.0.1:${port}" \
      --workers "${RL_SLOTS_PER_GPU}" \
      --group-size "${RL_GROUP_SIZE}" \
      --num-prompts "${RL_PROMPTS_PER_GPU}" \
      --seed-base "${seed_base}" \
      --temp 0.7 --max-turns 8 \
      --out-dir "${sdir}" >"${sdir}/rollout.log" 2>&1 || true
  ) &
  PIDS+=("$!")
done
for pid in "${PIDS[@]}"; do wait "${pid}" || true; done
for fn in rl_groups.jsonl on_policy_dpo.jsonl rft_sft.jsonl; do
  cat "${RL_OUT}"/shard_*/"${fn}" > "${RL_OUT}/${fn}" 2>/dev/null || true
done
log "[rollouts] rl_groups=$(wc -l < "${RL_OUT}/rl_groups.jsonl" 2>/dev/null || echo 0) on_policy_dpo=$(wc -l < "${RL_OUT}/on_policy_dpo.jsonl" 2>/dev/null || echo 0) rft_sft=$(wc -l < "${RL_OUT}/rft_sft.jsonl" 2>/dev/null || echo 0)"
upload_s3_file "${RL_OUT}/shard_0/rollout_report.json" "rl_rollouts/shard0_report.json"

# 4. On-policy DPO (fractional 0.5 ep, H200 141GB -> bs=16, ref_bs=64!) + Batched Dr.GRPO + Soup
log "=== [4/6] On-Policy DPO + Batched Dr.GRPO + Model Soup ==="
DPO_SRC="${V8_DATA_DIR}/v8_friction_dpo.jsonl"
if [ -s "${RL_OUT}/on_policy_dpo.jsonl" ]; then
  cat "${RL_OUT}/on_policy_dpo.jsonl" "${V8_DATA_DIR}/v8_friction_dpo.jsonl" > "${V8_DATA_DIR}/combined_onpolicy_dpo.jsonl"
  DPO_SRC="${V8_DATA_DIR}/combined_onpolicy_dpo.jsonl"
fi
CUDA_VISIBLE_DEVICES=0 "${PY}" -u "${TRAINER}" --phase dpo \
  --backbone ministral-3-3b --model "${BASE_TEXT_MODEL}" \
  --work-dir "${WORK_DIR}/dpo_v8" \
  --init-lora "${WORK_DIR}/sft_v8/pre_rl_sft" \
  --dpo-data "${DPO_SRC}" \
  --anchor-data "${V8_DATA_DIR}/v8_anchor.jsonl" \
  --dpo-lr 1e-6 --dpo-beta 0.15 --dpo-epochs 0.5 \
  --dpo-grad-accum 16 --dpo-batch-pairs 16 --dpo-ref-batch-pairs 64 \
  2>&1 | tee -a "${PIPELINE_LOG}"
upload_s3_dir "${WORK_DIR}/dpo_v8/dpo/latest" "dpo_v8/latest"
upload_s3_file "${WORK_DIR}/dpo_v8/dpo/dpo_report.json" "dpo_v8/dpo_report.json"

FINAL_LORA="${WORK_DIR}/dpo_v8/dpo/latest"
if [ -s "${RL_OUT}/rl_groups.jsonl" ]; then
  CUDA_VISIBLE_DEVICES=0 "${PY}" -u "${TRAINER}" --phase rl \
    --backbone ministral-3-3b --model "${BASE_TEXT_MODEL}" \
    --work-dir "${WORK_DIR}/rl_v8" \
    --init-lora "${WORK_DIR}/dpo_v8/dpo/latest" \
    --rl-groups "${RL_OUT}/rl_groups.jsonl" \
    --anchor-data "${V8_DATA_DIR}/v8_anchor.jsonl" \
    --rl-lr 1e-6 --rl-beta-kl 0.04 --rl-batch-size 32 \
    2>&1 | tee -a "${PIPELINE_LOG}" || true
  if [ -f "${WORK_DIR}/rl_v8/rl/latest/adapter_config.json" ]; then
    upload_s3_dir "${WORK_DIR}/rl_v8/rl/latest" "rl_v8/latest"
    upload_s3_file "${WORK_DIR}/rl_v8/rl/rl_report.json" "rl_v8/rl_report.json"
    FINAL_LORA="${WORK_DIR}/rl_v8/rl/latest"
  fi
fi

# Model Soup (0.5 sft_v8 + 0.5 final RL/DPO)
"${PY}" -u "${TRAINER}" --phase merge \
  --merge-models "${WORK_DIR}/sft_v8/pre_rl_sft,${FINAL_LORA}" \
  --merge-weights "0.5,0.5" \
  --out-merged "${WORK_DIR}/soup_v8" 2>&1 | tee -a "${PIPELINE_LOG}" || true
[ -f "${WORK_DIR}/soup_v8/adapter_config.json" ] && upload_s3_dir "${WORK_DIR}/soup_v8" "soup_v8" || true

merge_to_q8 "dpo_v8" "${WORK_DIR}/dpo_v8/dpo/latest"
[ -f "${WORK_DIR}/rl_v8/rl/latest/adapter_config.json" ] && merge_to_q8 "rl_v8" "${WORK_DIR}/rl_v8/rl/latest" || true
[ -f "${WORK_DIR}/soup_v8/adapter_config.json" ] && merge_to_q8 "soup_v8" "${WORK_DIR}/soup_v8" || true

# 5. 4-GPU Parallel OMEGA BENCH v3 (F01..F13, reps=3, paired bootstrap CI95!)
BENCH_DIR="${WORK_DIR}/bench_v3"
mkdir -p "${BENCH_DIR}"
log "=== [5/6] 4-GPU parallel OMEGA BENCH v3 (F01..F13, reps=${V3_REPS}) ==="
run_v3_on_gpu() {
  local gpu="$1" name="$2" port="$3" q8="$4" cmp="${5:-}"
  local extra=()
  [ -n "${cmp}" ] && [ -f "${cmp}" ] && extra+=(--compare-json "${cmp}")
  CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" -u "${ROOT}/bench_omega_v3/run_omega_v3_sim.py" \
    --gguf "${name}=${q8}" --model-name "${name}" \
    --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
    --pilot omega --families all --workers 8 --reps "${V3_REPS}" --temp 0.0 --port "${port}" \
    "${extra[@]}" \
    --out-json "${BENCH_DIR}/${name}_v3.json" \
    --out-md "${BENCH_DIR}/${name}_v3.md" >"${BENCH_DIR}/${name}.log" 2>&1
}

run_v3_on_gpu 0 "stage2_base" 8093 "${WORK_DIR}/merged/stage2_base-Q8_0.gguf" & P0=$!
run_v3_on_gpu 1 "sft_v8"      8094 "${WORK_DIR}/merged/sft_v8-Q8_0.gguf" & P1=$!
run_v3_on_gpu 2 "dpo_v8"      8095 "${WORK_DIR}/merged/dpo_v8-Q8_0.gguf" & P2=$!
if [ -f "${WORK_DIR}/merged/rl_v8-Q8_0.gguf" ]; then
  run_v3_on_gpu 3 "rl_v8"     8096 "${WORK_DIR}/merged/rl_v8-Q8_0.gguf" & P3=$!
  wait "${P0}" "${P1}" "${P2}" "${P3}" || true
else
  wait "${P0}" "${P1}" "${P2}" || true
fi
if [ -f "${WORK_DIR}/merged/soup_v8-Q8_0.gguf" ]; then
  run_v3_on_gpu 0 "soup_v8"   8093 "${WORK_DIR}/merged/soup_v8-Q8_0.gguf" "${BENCH_DIR}/stage2_base_v3.json" || true
fi

WINNER="$(${PY} - "${BENCH_DIR}" <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
best_n, best_s, rows = "stage2_base", -1.0, []
for n in ("stage2_base", "sft_v8", "dpo_v8", "rl_v8", "soup_v8"):
    p = d / f"{n}_v3.json"
    if not p.is_file():
        continue
    j = json.loads(p.read_text(encoding="utf-8"))
    sc = float(j.get("S_sim_mean", 0.0))
    rows.append({"name": n, "S_sim_mean": sc, "CI95": j.get("CI95"), "state_groundedness": j.get("state_groundedness"), "F13_recovery_rate": j.get("F13_recovery_rate")})
    if sc > best_s:
        best_n, best_s = n, sc
(d / "ablation_v3_summary.json").write_text(json.dumps({"winner": best_n, "best_S_sim_mean": best_s, "candidates": rows}, indent=2) + "\n", encoding="utf-8")
print(best_n)
PYEOF
)"
upload_s3_dir "${BENCH_DIR}" "bench_v3"
log "[ablation] WINNER=${WINNER}"

# 6. Export clean GGUF suite (Q8_0, Q6_K, Q5_K_M, Q4_K_M)
log "=== [6/6] Exporting clean GGUF suite for WINNER=${WINNER} ==="
WIN_HF="${WORK_DIR}/merged/${WINNER}_hf"
F16="${MODELS_DIR}/${MODEL_PREFIX}-F16.gguf"
IMAT="${MODELS_DIR}/${MODEL_PREFIX}.imatrix.gguf"
"${PY}" -u "${LLAMA_CPP}/convert_hf_to_gguf.py" "${WIN_HF}" --outfile "${F16}" --outtype f16
if [ -f "${DATA_DIR}/imatrix_calibration_512.txt" ]; then
  CUDA_VISIBLE_DEVICES=0 "${LLAMA_CPP}/build/bin/llama-imatrix" -m "${F16}" -f "${DATA_DIR}/imatrix_calibration_512.txt" -o "${IMAT}" -ngl 99 --chunks 64 || true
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

printf 'DONE_OMEGA_V8_H200 %s winner=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "${WINNER}" > "${WORK_DIR}/DONE"
upload_s3_file "${WORK_DIR}/DONE" "DONE"
log "=== M2X OMEGA v8 4xH200 COMPLETE! WINNER=${WINNER} ==="
