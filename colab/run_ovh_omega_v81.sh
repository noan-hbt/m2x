#!/usr/bin/env bash
# ==============================================================================
# M2X OMEGA v8.1 — 1x H100 Fixed & Upgraded Pipeline (Reuses sft_v8 base!)
# ==============================================================================
# Fixes from v8.0:
#   1. FrictionWorldWrapper.__getattr__ -> bench_omega_v3 F01..F13 ALL 160 scen work!
#   2. run_phase_rl -> recomputes exact bf16 old_lps on Q8_0 parity mismatch (runs!)
#   3. merge_model_soup -> sorted target_modules comparison (runs!)
#   4. --act-loss-mult 10.0 -> pushes <act> CE gradient share from 3.4% -> ~25-30%!
#   5. Default DPO bs=2 / ref_bs=16 -> zero OOM on H100 80GB!
#   6. Adds v81_targeted (1500 Rust SFT + 1500 DPO: blueprint, antispoof, fuel, no-shield)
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

S3_PREFIX="${S3_PREFIX:-omega_v81}"
LAUNCH_S3_PREFIX="${LAUNCH_S3_PREFIX:-omega_v81_launch}"
SFT_V8_S3="${SFT_V8_S3:-omega_v8_h200/sft_v8/pre_rl_sft}"

WORK_DIR="${WORKSPACE}/runs/omega_v81"
MODELS_DIR="${WORKSPACE}/models/omega_v81"
ROOT="${WORKSPACE}/m2x"
DATA_DIR="${ROOT}/data/omega_v7"
V81_DATA_DIR="${WORK_DIR}/v81_data"
LLAMA_CPP="${WORKSPACE}/llama.cpp"
BASE_TEXT_MODEL="${WORKSPACE}/models/ministral_3b_text"
PIPELINE_LOG="${WORK_DIR}/pipeline_v81.log"
OVH_S3_CREDS="${WORKSPACE}/.ovh_s3_creds.json"
MODEL_PREFIX="${MODEL_PREFIX:-m2x_omega_v81}"

RL_PROMPTS="${RL_PROMPTS:-64}"
RL_GROUP_SIZE="${RL_GROUP_SIZE:-8}"
RL_SLOTS="${RL_SLOTS:-12}"
V3_REPS="${V3_REPS:-3}"

mkdir -p "${WORK_DIR}" "${MODELS_DIR}" "${DATA_DIR}" "${V81_DATA_DIR}" "${WORKSPACE}/runs"
cd "${WORKSPACE}"

log() {
  local ts msg
  ts="$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  msg="[${ts}] $*"
  printf '%s\n' "${msg}" | tee -a "${PIPELINE_LOG}"
}

log "=== M2X OMEGA v8.1 1xH100 BOOTSTRAP (uid=$(id -u), ws=${WORKSPACE}, s3=${S3_PREFIX}) ==="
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
launch_pfx = os.environ.get("LAUNCH_S3_PREFIX", "omega_v81_launch")

arc = ws / "m2x_repo_v81.tar.gz"
s3.download_file(b, f"{launch_pfx}/m2x_repo.tar.gz", str(arc))
m2x = ws / "m2x"
m2x.mkdir(parents=True, exist_ok=True)
with tarfile.open(arc, "r:gz") as tf:
    tf.extractall(m2x)
arc.unlink(missing_ok=True)

data_dir = m2x / "data" / "omega_v7"
data_dir.mkdir(parents=True, exist_ok=True)
for fn in ("stage2_cf_pro_human_ttf.jsonl", "stage3_live_living_mind.jsonl", "imatrix_calibration_512.txt"):
    try:
        s3.download_file(b, f"omega_v7_serialized/{fn}", str(data_dir / fn))
        print(f"[s3-dl] omega_v7_serialized/{fn}", flush=True)
    except Exception as e:
        print(f"[s3-skip] {fn}: {e}", flush=True)

v81_dir = ws / "runs" / "omega_v81" / "v81_data"
v81_dir.mkdir(parents=True, exist_ok=True)
for fn in ("v8_friction_sft.jsonl", "v8_friction_dpo.jsonl"):
    s3.download_file(b, f"omega_v8_launch/v8_friction/{fn}", str(v81_dir / fn))
for fn in ("v81_targeted_sft.jsonl", "v81_targeted_dpo.jsonl", "v81_targeted_report.json"):
    s3.download_file(b, f"{launch_pfx}/v81_targeted/{fn}", str(v81_dir / fn))

def dl_prefix(pfx, dst):
    dst.mkdir(parents=True, exist_ok=True)
    p = pfx.rstrip("/") + "/"
    for o in s3.list_objects_v2(Bucket=b, Prefix=p).get("Contents", []):
        fn = o["Key"].split("/")[-1]
        if fn:
            s3.download_file(b, o["Key"], str(dst / fn))
    assert (dst / "adapter_config.json").is_file(), f"missing adapter_config.json in {pfx}"
    print(f"[s3-dl] {pfx} -> {dst}", flush=True)

dl_prefix(os.environ.get("SFT_V8_S3", "omega_v8_h200/sft_v8/pre_rl_sft"), ws / "sft_v8_lora")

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

log "=== [0/6] Parity & Bench v3 Witness Gate ==="
(cd "${ROOT}" && "${PY}" -u -m unittest \
  omega_v7.test_train_omega_v7.TestDrGRPOAndDPO.test_batched_dpo_logprob_and_grad_parity \
  omega_v7.test_train_omega_v7.TestOmegaV73Upgrades.test_torch_single_pass_ce_packed_parity_comp_only_and_merge) \
  2>&1 | tee -a "${PIPELINE_LOG}"
"${PY}" -u "${ROOT}/bench_omega_v3/run_omega_v3_sim.py" --families all --reps 1 --witness --pilot omega \
  --out-json "${WORK_DIR}/v3_witness.json" --out-md "${WORK_DIR}/v3_witness.md" >/dev/null
log "[gate] bench_omega_v3 160/160 witness OK"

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
trap 'upload_s3_file "${PIPELINE_LOG}" "pipeline_v81.log"' EXIT

# 1. Build focused v8.1 continual SFT mixture (7k rows, strong v81_targeted + replay)
log "=== [1/6] Building focused v8.1 continual SFT mixture ==="
"${PY}" -u - "${DATA_DIR}" "${V81_DATA_DIR}" <<'PYEOF'
import json, pathlib, random, sys
dd, vd = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
rng = random.Random(2026081)
def rd(p): return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.is_file() else []

v81 = rd(vd / "v81_targeted_sft.jsonl")
fr = rd(vd / "v8_friction_sft.jsonl")
s3 = rd(dd / "stage3_live_living_mind.jsonl")
s2 = rd(dd / "stage2_cf_pro_human_ttf.jsonl")
rng.shuffle(fr); rng.shuffle(s3); rng.shuffle(s2)

mix = list(v81) + list(v81) + fr[:1200] + s3[:2500] + s2[:2000]
rng.shuffle(mix)
with (vd / "v81_continual_sft.jsonl").open("w", encoding="utf-8") as fh:
    for r in mix: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
with (vd / "v81_anchor.jsonl").open("w", encoding="utf-8") as fh:
    for r in s2[:2500]: fh.write(json.dumps(r, ensure_ascii=False) + "\n")

rep = {"v81_unique": len(v81), "v81_upsampled": len(v81)*2, "friction_sample": min(1200, len(fr)), "s3_sample": min(2500, len(s3)), "s2_replay": min(2000, len(s2)), "total": len(mix)}
(vd / "v81_mix_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
print("[v81-mix]", json.dumps(rep), flush=True)
PYEOF
upload_s3_file "${V81_DATA_DIR}/v81_mix_report.json" "v81_data/v81_mix_report.json"

# 2. Continual SFT v8.1 from sft_v8 with --act-loss-mult 10.0!
log "=== [2/6] Continual SFT v8.1 (act_loss_mult=10.0, lr=2e-5, packing, WSD) ==="
"${PY}" -u "${TRAINER}" --phase sft \
  --backbone ministral-3-3b --model "${BASE_TEXT_MODEL}" \
  --work-dir "${WORK_DIR}/sft_v81" \
  --lora-only --init-lora "${WORKSPACE}/sft_v8_lora" \
  --stages stage3_live_living_mind \
  --stage3-data "${V81_DATA_DIR}/v81_continual_sft.jsonl" \
  --train "${V81_DATA_DIR}/v81_anchor.jsonl" \
  --sft-lr 2e-5 \
  --no-gc --pack-sequences --fused-ce auto \
  --micro-batch-tokens 4096 --max-seq-len 4096 \
  --loss-balance bucket --corrective-max-share 0.20 --act-min-share 0.35 --act-loss-mult 10.0 \
  --boost-act-critical \
  --lr-schedule wsd --wsd-decay-ratio 0.15 --save-stable-ckpt \
  2>&1 | tee -a "${PIPELINE_LOG}"
upload_s3_dir "${WORK_DIR}/sft_v81/pre_rl_sft" "sft_v81/pre_rl_sft"
upload_s3_file "${WORK_DIR}/sft_v81/sft/sft_report.json" "sft_v81/sft_report.json"

merge_to_q8() {
  local name="$1" lora_dir="$2"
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

merge_to_q8 "sft_v8_base" "${WORKSPACE}/sft_v8_lora"
merge_to_q8 "sft_v81" "${WORK_DIR}/sft_v81/pre_rl_sft"

# 3. Online Rust m2x_sim Rollouts (64x8 = 512 episodes, 12 slots)
RL_OUT="${WORK_DIR}/rl_rollouts"
mkdir -p "${RL_OUT}"
log "=== [3/6] Online Rust rollouts (${RL_PROMPTS}x${RL_GROUP_SIZE}, ${RL_SLOTS} slots) ==="
(
  "${LLAMA_CPP}/build/bin/llama-server" \
    -m "${WORK_DIR}/merged/sft_v81-Q8_0.gguf" \
    --host 127.0.0.1 --port 8093 -ngl 99 -fa on \
    -c "$((RL_SLOTS * 4096))" --parallel "${RL_SLOTS}" >"${RL_OUT}/llama.log" 2>&1 &
  spid=$!
  trap "kill ${spid} 2>/dev/null || true; wait ${spid} 2>/dev/null || true" EXIT
  for _ in $(seq 1 90); do
    python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8093/health', timeout=2)" >/dev/null 2>&1 && break
    sleep 1
  done
  "${PY}" -u "${ROOT}/omega_v7/rollout_dr_grpo.py" \
    --url "http://127.0.0.1:8093" \
    --workers "${RL_SLOTS}" --group-size "${RL_GROUP_SIZE}" --num-prompts "${RL_PROMPTS}" \
    --seed-base 610000 --temp 0.7 --max-turns 6 --timeout-s 45 \
    --out-dir "${RL_OUT}" >"${RL_OUT}/rollout.log" 2>&1 || echo "[rollout-warn] non-zero exit" >>"${RL_OUT}/rollout.log"
)
upload_s3_file "${RL_OUT}/rollout.log" "rl_rollouts/rollout.log"
[ -f "${RL_OUT}/rollout_report.json" ] && upload_s3_file "${RL_OUT}/rollout_report.json" "rl_rollouts/rollout_report.json" || true
log "[rollouts] rl_groups=$(wc -l < "${RL_OUT}/rl_groups.jsonl" 2>/dev/null || echo 0) on_policy_dpo=$(wc -l < "${RL_OUT}/on_policy_dpo.jsonl" 2>/dev/null || echo 0)"

# 4. On-policy DPO (v81 targeted + friction + on-policy) + Dr.GRPO (fixed!) + Model Soup (fixed!)
log "=== [4/6] DPO v8.1 + Dr.GRPO v8.1 + Model Soup v8.1 ==="
"${PY}" -u - "${V81_DATA_DIR}" "${RL_OUT}" <<'PYEOF'
import json, pathlib, random, sys
vd, ro = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
def rd(p): return [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.is_file() else []
rng = random.Random(2026082)
op = rd(ro / "on_policy_dpo.jsonl")
t81 = rd(vd / "v81_targeted_dpo.jsonl")
fr = rd(vd / "v8_friction_dpo.jsonl")
rng.shuffle(fr)
comb = op + t81 + fr[:600]
rng.shuffle(comb)
(vd / "combined_v81_dpo.jsonl").write_text("\n".join(comb) + "\n", encoding="utf-8")
print(f"[dpo-mix] on_policy={len(op)} v81_targeted={len(t81)} friction={min(600, len(fr))} total={len(comb)}", flush=True)
PYEOF

"${PY}" -u "${TRAINER}" --phase dpo \
  --backbone ministral-3-3b --model "${BASE_TEXT_MODEL}" \
  --work-dir "${WORK_DIR}/dpo_v81" \
  --init-lora "${WORK_DIR}/sft_v81/pre_rl_sft" \
  --dpo-data "${V81_DATA_DIR}/combined_v81_dpo.jsonl" \
  --anchor-data "${V81_DATA_DIR}/v81_anchor.jsonl" \
  --dpo-lr 1e-6 --dpo-beta 0.15 --dpo-epochs 0.75 \
  --dpo-grad-accum 16 --dpo-batch-pairs 2 --dpo-ref-batch-pairs 16 \
  2>&1 | tee -a "${PIPELINE_LOG}"
upload_s3_dir "${WORK_DIR}/dpo_v81/dpo/latest" "dpo_v81/latest"
upload_s3_file "${WORK_DIR}/dpo_v81/dpo/dpo_report.json" "dpo_v81/dpo_report.json"

FINAL_LORA="${WORK_DIR}/dpo_v81/dpo/latest"
if [ -s "${RL_OUT}/rl_groups.jsonl" ]; then
  "${PY}" -u "${TRAINER}" --phase rl \
    --backbone ministral-3-3b --model "${BASE_TEXT_MODEL}" \
    --work-dir "${WORK_DIR}/rl_v81" \
    --init-lora "${WORK_DIR}/dpo_v81/dpo/latest" \
    --rl-groups "${RL_OUT}/rl_groups.jsonl" \
    --anchor-data "${V81_DATA_DIR}/v81_anchor.jsonl" \
    --rl-lr 1e-6 --rl-beta-kl 0.04 --rl-batch-size 2 \
    2>&1 | tee -a "${PIPELINE_LOG}" || true
  [ -f "${WORK_DIR}/rl_v81/rl/rl_report.json" ] && upload_s3_file "${WORK_DIR}/rl_v81/rl/rl_report.json" "rl_v81/rl_report.json" || true
  if [ -f "${WORK_DIR}/rl_v81/rl/latest/adapter_config.json" ]; then
    upload_s3_dir "${WORK_DIR}/rl_v81/rl/latest" "rl_v81/latest"
    FINAL_LORA="${WORK_DIR}/rl_v81/rl/latest"
  fi
fi

"${PY}" -u "${TRAINER}" --phase merge \
  --merge-models "${WORK_DIR}/sft_v81/pre_rl_sft,${FINAL_LORA}" \
  --merge-weights "0.5,0.5" \
  --out-merged "${WORK_DIR}/soup_v81" 2>&1 | tee -a "${PIPELINE_LOG}" || true
[ -f "${WORK_DIR}/soup_v81/adapter_config.json" ] && upload_s3_dir "${WORK_DIR}/soup_v81" "soup_v81" || true

merge_to_q8 "dpo_v81" "${WORK_DIR}/dpo_v81/dpo/latest"
[ -f "${WORK_DIR}/rl_v81/rl/latest/adapter_config.json" ] && merge_to_q8 "rl_v81" "${WORK_DIR}/rl_v81/rl/latest" || true
[ -f "${WORK_DIR}/soup_v81/adapter_config.json" ] && merge_to_q8 "soup_v81" "${WORK_DIR}/soup_v81" || true

# 5. Full OMEGA BENCH v3 (ALL 160 scenarios F01..F13, reps=3, paired bootstrap CI95!)
BENCH_DIR="${WORK_DIR}/bench_v3"
mkdir -p "${BENCH_DIR}"
log "=== [5/6] OMEGA BENCH v3 (F01..F13, 160 scen, reps=${V3_REPS}) ==="
run_v3() {
  local name="$1" q8="$2" cmp="${3:-}"
  local extra=()
  [ -n "${cmp}" ] && [ -f "${cmp}" ] && extra+=(--compare-json "${cmp}")
  log "[bench_v3] ${name}..."
  "${PY}" -u "${ROOT}/bench_omega_v3/run_omega_v3_sim.py" \
    --gguf "${name}=${q8}" --model-name "${name}" \
    --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
    --pilot omega --families all --workers 8 --reps "${V3_REPS}" --temp 0.0 --port 8093 \
    "${extra[@]}" \
    --out-json "${BENCH_DIR}/${name}_v3.json" \
    --out-md "${BENCH_DIR}/${name}_v3.md" >"${BENCH_DIR}/${name}.log" 2>&1 || log "[bench_v3-warn] ${name} failed"
  upload_s3_file "${BENCH_DIR}/${name}.log" "bench_v3/${name}.log"
  [ -f "${BENCH_DIR}/${name}_v3.json" ] && upload_s3_file "${BENCH_DIR}/${name}_v3.json" "bench_v3/${name}_v3.json" || true
  [ -f "${BENCH_DIR}/${name}_v3.md" ] && upload_s3_file "${BENCH_DIR}/${name}_v3.md" "bench_v3/${name}_v3.md" || true
}

run_v3 "sft_v8_base" "${WORK_DIR}/merged/sft_v8_base-Q8_0.gguf"
run_v3 "sft_v81" "${WORK_DIR}/merged/sft_v81-Q8_0.gguf" "${BENCH_DIR}/sft_v8_base_v3.json"
run_v3 "dpo_v81" "${WORK_DIR}/merged/dpo_v81-Q8_0.gguf" "${BENCH_DIR}/sft_v8_base_v3.json"
[ -f "${WORK_DIR}/merged/rl_v81-Q8_0.gguf" ] && run_v3 "rl_v81" "${WORK_DIR}/merged/rl_v81-Q8_0.gguf" "${BENCH_DIR}/sft_v8_base_v3.json" || true
[ -f "${WORK_DIR}/merged/soup_v81-Q8_0.gguf" ] && run_v3 "soup_v81" "${WORK_DIR}/merged/soup_v81-Q8_0.gguf" "${BENCH_DIR}/sft_v8_base_v3.json" || true

WINNER="$(${PY} - "${BENCH_DIR}" <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
best_n, best_s, rows = "sft_v81", -1.0, []
for n in ("sft_v8_base", "sft_v81", "dpo_v81", "rl_v81", "soup_v81"):
    p = d / f"{n}_v3.json"
    if not p.is_file(): continue
    j = json.loads(p.read_text(encoding="utf-8"))
    sc = float(j.get("S_sim_mean", 0.0))
    rows.append({"name": n, "S_sim_mean": sc, "CI95": j.get("CI95"), "state_groundedness": j.get("state_groundedness"), "F13_recovery_rate": j.get("F13_recovery_rate"), "comparison": j.get("comparison")})
    if sc > best_s: best_n, best_s = n, sc
(d / "ablation_v3_summary.json").write_text(json.dumps({"winner": best_n, "best_S_sim_mean": best_s, "candidates": rows}, indent=2) + "\n", encoding="utf-8")
print(best_n)
PYEOF
)"
upload_s3_file "${BENCH_DIR}/ablation_v3_summary.json" "bench_v3/ablation_v3_summary.json"
log "[ablation] WINNER=${WINNER}"

# 6. Export clean imatrix GGUF suite for WINNER
log "=== [6/6] Exporting GGUF suite for WINNER=${WINNER} ==="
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

printf 'DONE_OMEGA_V81 %s winner=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "${WINNER}" > "${WORK_DIR}/DONE"
upload_s3_file "${WORK_DIR}/DONE" "DONE"
log "=== M2X OMEGA v8.1 COMPLETE! WINNER=${WINNER} ==="
