#!/usr/bin/env bash
# ==============================================================================
# M2X OMEGA v8.3 — Zero-Forgetting Dual-Round Hard-Curriculum Dr.GRPO Pipeline
# ==============================================================================
# Built directly from verified v8.1 + v8.2 empirical evidence:
#   - dpo_v81 (45.46%, F13=35.4%, DSL=99.9%) + sft_v82 (F04=25.0%, F12=77.8%, F03=50.0%)
#     are BOTH already on S3 — NEVER test an un-merged or over-saturated dpo_v82 (loss 0.0029)!
#   - Phase 1: Test soup(dpo_v81, sft_v82) at 50/50 and 65/35 vs dpo_v81 -> pick BASE_BEST.
#   - Phase 2 (Round-1 Online RL): 230x8 = 1,840 rollouts from BASE_BEST with --hard-curriculum
#     across 13 families (F01/F02/F04/F05/F06/F08/F09/F13, zero wasted 99%-solved families!).
#   - Phase 3:
#       (a) rl_v83_r1  : Dr.GRPO init_lora (lr=8e-7, beta_kl=0.03)
#       (b) rl_v83_agg : Dr.GRPO init_lora (lr=1.5e-6, beta_kl=0.02)
#       (c) dpo_onpol  : pure on-policy DPO ONLY (~200 pairs from BASE_BEST itself, lr=4e-7, beta=0.15)
#       (d) soup_r1    : 0.50 rl_v83_r1 + 0.50 dpo_onpol (if both built)
#   - Phase 4 (Round-2 Iterative RL!): 138x8 = 1,104 fresh disjoint rollouts (seed 650000+)
#     from Round-1 winner -> rl_v83_r2 (lr=5e-7, beta_kl=0.04) + soup_v83_final!
#   - Phase 5: Full bench_omega_v3 (160x3=480 eps) paired-bootstrapped vs dpo_v81.
#   - Phase 6: Export WINNER imatrix GGUF suite (Q8_0/Q6_K/Q5_K_M/Q4_K_M) + SHA256.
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

S3_PREFIX="${S3_PREFIX:-omega_v83}"
LAUNCH_S3_PREFIX="${LAUNCH_S3_PREFIX:-omega_v83_launch}"
DPO_V81_S3="${DPO_V81_S3:-omega_v81/dpo_v81/latest}"
SFT_V82_S3="${SFT_V82_S3:-omega_v82/sft_v82/pre_rl_sft}"

WORK_DIR="${WORKSPACE}/runs/omega_v83"
MODELS_DIR="${WORKSPACE}/models/omega_v83"
ROOT="${WORKSPACE}/m2x"
DATA_DIR="${ROOT}/data/omega_v7"
LLAMA_CPP="${WORKSPACE}/llama.cpp"
BASE_TEXT_MODEL="${WORKSPACE}/models/ministral_3b_text"
PIPELINE_LOG="${WORK_DIR}/pipeline_v83.log"
OVH_S3_CREDS="${WORKSPACE}/.ovh_s3_creds.json"
MODEL_PREFIX="${MODEL_PREFIX:-m2x_omega_v83}"

R1_PROMPTS="${R1_PROMPTS:-230}"
R2_PROMPTS="${R2_PROMPTS:-138}"
RL_GROUP_SIZE="${RL_GROUP_SIZE:-8}"
RL_SLOTS="${RL_SLOTS:-12}"
V3_REPS="${V3_REPS:-3}"

mkdir -p "${WORK_DIR}" "${MODELS_DIR}" "${DATA_DIR}" "${WORKSPACE}/runs"
cd "${WORKSPACE}"

log() {
  local ts msg
  ts="$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  msg="[${ts}] $*"
  printf '%s\n' "${msg}" | tee -a "${PIPELINE_LOG}"
}

log "=== M2X OMEGA v8.3 1xH100 BOOTSTRAP (uid=$(id -u), ws=${WORKSPACE}, s3=${S3_PREFIX}) ==="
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
launch_pfx = os.environ.get("LAUNCH_S3_PREFIX", "omega_v83_launch")

def mk_s3():
    return boto3.client("s3", endpoint_url=creds["endpoint_url"], region_name=creds["region"],
                       aws_access_key_id=creds["access_key"], aws_secret_access_key=creds["secret_key"], config=cfg)

s3 = mk_s3()

def dl_retry(key, dst, tries=6):
    global s3
    last = None
    for att in range(1, tries + 1):
        try:
            s3.download_file(b, key, str(dst))
            return
        except Exception as e:
            last = e
            print(f"[s3-retry] {key} attempt {att}/{tries}: {type(e).__name__}: {e}", flush=True)
            time.sleep(min(15, 2 * att))
            s3 = mk_s3()
    raise last

arc = ws / "m2x_repo_v83.tar.gz"
dl_retry(f"{launch_pfx}/m2x_repo.tar.gz", arc)
m2x = ws / "m2x"
m2x.mkdir(parents=True, exist_ok=True)
with tarfile.open(arc, "r:gz") as tf:
    tf.extractall(m2x)
arc.unlink(missing_ok=True)

data_dir = m2x / "data" / "omega_v7"
data_dir.mkdir(parents=True, exist_ok=True)
for fn in ("stage2_cf_pro_human_ttf.jsonl", "imatrix_calibration_512.txt"):
    try:
        dl_retry(f"omega_v7_serialized/{fn}", data_dir / fn, tries=3)
        print(f"[s3-dl] omega_v7_serialized/{fn}", flush=True)
    except Exception as e:
        print(f"[s3-skip] {fn}: {e}", flush=True)

def dl_prefix(pfx, dst):
    dst.mkdir(parents=True, exist_ok=True)
    p = pfx.rstrip("/") + "/"
    for o in s3.list_objects_v2(Bucket=b, Prefix=p).get("Contents", []):
        fn = o["Key"].split("/")[-1]
        if fn:
            dl_retry(o["Key"], dst / fn, tries=6)
    assert (dst / "adapter_config.json").is_file(), f"missing adapter_config.json in {pfx}"
    print(f"[s3-dl] {pfx} -> {dst}", flush=True)

dl_prefix(os.environ.get("DPO_V81_S3", "omega_v81/dpo_v81/latest"), ws / "dpo_v81_lora")
dl_prefix(os.environ.get("SFT_V82_S3", "omega_v82/sft_v82/pre_rl_sft"), ws / "sft_v82_lora")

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
trap 'upload_s3_file "${PIPELINE_LOG}" "pipeline_v83.log"' EXIT

# Anchor file for gentle on-policy DPO / Dr.GRPO
ANCHOR_FILE="${WORK_DIR}/v83_anchor.jsonl"
"${PY}" -u - "${DATA_DIR}/stage2_cf_pro_human_ttf.jsonl" "${ANCHOR_FILE}" <<'PYEOF'
import pathlib, random, sys
src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
lines = [l for l in src.read_text(encoding="utf-8").splitlines() if l.strip()] if src.is_file() else []
rng = random.Random(2026083)
rng.shuffle(lines)
dst.write_text("\n".join(lines[:1500]) + "\n", encoding="utf-8")
print(f"[anchor] wrote {min(1500, len(lines))} lines", flush=True)
PYEOF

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

BENCH_DIR="${WORK_DIR}/bench_v3"
mkdir -p "${BENCH_DIR}"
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

run_rollouts() {
  local tag="$1" q8="$2" prompts="$3" seed_base="$4"
  local ro="${WORK_DIR}/rollouts_${tag}"
  mkdir -p "${ro}"
  log "[rollouts:${tag}] ${prompts}x${RL_GROUP_SIZE} hard-curriculum seed=${seed_base}..."
  (
    "${LLAMA_CPP}/build/bin/llama-server" \
      -m "${q8}" --host 127.0.0.1 --port 8093 -ngl 99 -fa on \
      -c "$((RL_SLOTS * 4096))" --parallel "${RL_SLOTS}" >"${ro}/llama.log" 2>&1 &
    spid=$!
    trap "kill ${spid} 2>/dev/null || true; wait ${spid} 2>/dev/null || true" EXIT
    for _ in $(seq 1 90); do
      python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8093/health', timeout=2)" >/dev/null 2>&1 && break
      sleep 1
    done
    "${PY}" -u "${ROOT}/omega_v7/rollout_dr_grpo.py" \
      --url "http://127.0.0.1:8093" --hard-curriculum \
      --workers "${RL_SLOTS}" --group-size "${RL_GROUP_SIZE}" --num-prompts "${prompts}" \
      --seed-base "${seed_base}" --temp 0.7 --max-turns 7 --timeout-s 50 \
      --out-dir "${ro}" >"${ro}/rollout.log" 2>&1 || echo "[rollout-warn] non-zero exit" >>"${ro}/rollout.log"
  )
  upload_s3_file "${ro}/rollout.log" "rollouts_${tag}/rollout.log"
  [ -f "${ro}/rollout_report.json" ] && upload_s3_file "${ro}/rollout_report.json" "rollouts_${tag}/rollout_report.json" || true
  log "[rollouts:${tag}] rl_groups=$(wc -l < "${ro}/rl_groups.jsonl" 2>/dev/null || echo 0) on_policy_dpo=$(wc -l < "${ro}/on_policy_dpo.jsonl" 2>/dev/null || echo 0)"
}

# ==============================================================================
# PHASE 1: Test soup(dpo_v81, sft_v82) vs dpo_v81 (ZERO over-saturated dpo_v82!)
# ==============================================================================
log "=== [1/6] Phase 1: Base policy selection (dpo_v81 vs soup_81_sft82) ==="
"${PY}" -u "${TRAINER}" --phase merge \
  --merge-models "${WORKSPACE}/dpo_v81_lora,${WORKSPACE}/sft_v82_lora" \
  --merge-weights "0.50,0.50" --out-merged "${WORK_DIR}/soup_base_50_50" 2>&1 | tee -a "${PIPELINE_LOG}"
"${PY}" -u "${TRAINER}" --phase merge \
  --merge-models "${WORKSPACE}/dpo_v81_lora,${WORKSPACE}/sft_v82_lora" \
  --merge-weights "0.65,0.35" --out-merged "${WORK_DIR}/soup_base_65_35" 2>&1 | tee -a "${PIPELINE_LOG}"

merge_to_q8 "dpo_v81" "${WORKSPACE}/dpo_v81_lora"
merge_to_q8 "soup_base_50_50" "${WORK_DIR}/soup_base_50_50"
merge_to_q8 "soup_base_65_35" "${WORK_DIR}/soup_base_65_35"

run_v3 "dpo_v81" "${WORK_DIR}/merged/dpo_v81-Q8_0.gguf"
run_v3 "soup_base_50_50" "${WORK_DIR}/merged/soup_base_50_50-Q8_0.gguf" "${BENCH_DIR}/dpo_v81_v3.json"
run_v3 "soup_base_65_35" "${WORK_DIR}/merged/soup_base_65_35-Q8_0.gguf" "${BENCH_DIR}/dpo_v81_v3.json"

BASE_BEST="$(${PY} - "${BENCH_DIR}" <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
best_n, best_s = "dpo_v81", -1.0
for n in ("dpo_v81", "soup_base_50_50", "soup_base_65_35"):
    p = d / f"{n}_v3.json"
    if not p.is_file(): continue
    sc = float(json.loads(p.read_text(encoding="utf-8")).get("S_sim_mean", 0.0))
    if sc > best_s: best_n, best_s = n, sc
print(best_n)
PYEOF
)"
if [ "${BASE_BEST}" = "dpo_v81" ]; then
  BASE_LORA="${WORKSPACE}/dpo_v81_lora"
else
  BASE_LORA="${WORK_DIR}/${BASE_BEST}"
fi
log "[phase1] BASE_BEST=${BASE_BEST} (${BASE_LORA})"

# ==============================================================================
# PHASE 2: Round-1 Massive Hard-Curriculum Online Rust Rollouts (230x8 = 1,840!)
# ==============================================================================
log "=== [2/6] Phase 2: Round-1 Hard-Curriculum Rollouts (${R1_PROMPTS}x${RL_GROUP_SIZE}) from ${BASE_BEST} ==="
run_rollouts "r1" "${WORK_DIR}/merged/${BASE_BEST}-Q8_0.gguf" "${R1_PROMPTS}" 640000
RO1="${WORK_DIR}/rollouts_r1"

# ==============================================================================
# PHASE 3: Round-1 Dr.GRPO (init_lora!) + Pure On-Policy DPO + Soup
# ==============================================================================
log "=== [3/6] Phase 3: Round-1 Dr.GRPO (2 configs) + Pure On-Policy DPO ==="
if [ -s "${RO1}/rl_groups.jsonl" ]; then
  "${PY}" -u "${TRAINER}" --phase rl \
    --backbone ministral-3-3b --model "${BASE_TEXT_MODEL}" \
    --work-dir "${WORK_DIR}/rl_v83_r1" \
    --init-lora "${BASE_LORA}" \
    --rl-groups "${RO1}/rl_groups.jsonl" \
    --anchor-data "${ANCHOR_FILE}" \
    --rl-ref-mode init_lora --rl-lr 8e-7 --rl-beta-kl 0.03 --rl-batch-size 2 \
    2>&1 | tee -a "${PIPELINE_LOG}" || true
  [ -f "${WORK_DIR}/rl_v83_r1/rl/rl_report.json" ] && upload_s3_file "${WORK_DIR}/rl_v83_r1/rl/rl_report.json" "rl_v83_r1/rl_report.json" || true
  [ -f "${WORK_DIR}/rl_v83_r1/rl/latest/adapter_config.json" ] && upload_s3_dir "${WORK_DIR}/rl_v83_r1/rl/latest" "rl_v83_r1/latest" || true

  "${PY}" -u "${TRAINER}" --phase rl \
    --backbone ministral-3-3b --model "${BASE_TEXT_MODEL}" \
    --work-dir "${WORK_DIR}/rl_v83_agg" \
    --init-lora "${BASE_LORA}" \
    --rl-groups "${RO1}/rl_groups.jsonl" \
    --anchor-data "${ANCHOR_FILE}" \
    --rl-ref-mode init_lora --rl-lr 1.5e-6 --rl-beta-kl 0.02 --rl-batch-size 2 \
    2>&1 | tee -a "${PIPELINE_LOG}" || true
  [ -f "${WORK_DIR}/rl_v83_agg/rl/rl_report.json" ] && upload_s3_file "${WORK_DIR}/rl_v83_agg/rl/rl_report.json" "rl_v83_agg/rl_report.json" || true
  [ -f "${WORK_DIR}/rl_v83_agg/rl/latest/adapter_config.json" ] && upload_s3_dir "${WORK_DIR}/rl_v83_agg/rl/latest" "rl_v83_agg/latest" || true
fi

if [ -s "${RO1}/on_policy_dpo.jsonl" ]; then
  "${PY}" -u "${TRAINER}" --phase dpo \
    --backbone ministral-3-3b --model "${BASE_TEXT_MODEL}" \
    --work-dir "${WORK_DIR}/dpo_onpol_v83" \
    --init-lora "${BASE_LORA}" \
    --dpo-data "${RO1}/on_policy_dpo.jsonl" \
    --anchor-data "${ANCHOR_FILE}" \
    --dpo-lr 4e-7 --dpo-beta 0.15 --dpo-epochs 1.0 --dpo-anchor-weight 0.15 \
    --dpo-grad-accum 8 --dpo-batch-pairs 2 --dpo-ref-batch-pairs 16 \
    2>&1 | tee -a "${PIPELINE_LOG}" || true
  [ -f "${WORK_DIR}/dpo_onpol_v83/dpo/dpo_report.json" ] && upload_s3_file "${WORK_DIR}/dpo_onpol_v83/dpo/dpo_report.json" "dpo_onpol_v83/dpo_report.json" || true
  [ -f "${WORK_DIR}/dpo_onpol_v83/dpo/latest/adapter_config.json" ] && upload_s3_dir "${WORK_DIR}/dpo_onpol_v83/dpo/latest" "dpo_onpol_v83/latest" || true
fi

if [ -f "${WORK_DIR}/rl_v83_r1/rl/latest/adapter_config.json" ] && [ -f "${WORK_DIR}/dpo_onpol_v83/dpo/latest/adapter_config.json" ]; then
  "${PY}" -u "${TRAINER}" --phase merge \
    --merge-models "${WORK_DIR}/rl_v83_r1/rl/latest,${WORK_DIR}/dpo_onpol_v83/dpo/latest" \
    --merge-weights "0.50,0.50" --out-merged "${WORK_DIR}/soup_r1" 2>&1 | tee -a "${PIPELINE_LOG}" || true
fi

for pair in \
  "rl_v83_r1:${WORK_DIR}/rl_v83_r1/rl/latest" \
  "rl_v83_agg:${WORK_DIR}/rl_v83_agg/rl/latest" \
  "dpo_onpol_v83:${WORK_DIR}/dpo_onpol_v83/dpo/latest" \
  "soup_r1:${WORK_DIR}/soup_r1"
do
  nm="${pair%%:*}"; lp="${pair#*:}"
  if [ -f "${lp}/adapter_config.json" ]; then
    merge_to_q8 "${nm}" "${lp}"
    run_v3 "${nm}" "${WORK_DIR}/merged/${nm}-Q8_0.gguf" "${BENCH_DIR}/dpo_v81_v3.json"
  fi
done

R1_BEST="$(${PY} - "${BENCH_DIR}" "${BASE_BEST}" <<'PYEOF'
import json, pathlib, sys
d, base = pathlib.Path(sys.argv[1]), sys.argv[2]
best_n, best_s = base, -1.0
for n in (base, "rl_v83_r1", "rl_v83_agg", "dpo_onpol_v83", "soup_r1"):
    p = d / f"{n}_v3.json"
    if not p.is_file(): continue
    sc = float(json.loads(p.read_text(encoding="utf-8")).get("S_sim_mean", 0.0))
    if sc > best_s: best_n, best_s = n, sc
print(best_n)
PYEOF
)"
if [ "${R1_BEST}" = "dpo_v81" ]; then
  R1_LORA="${WORKSPACE}/dpo_v81_lora"
elif [ "${R1_BEST}" = "soup_base_50_50" ] || [ "${R1_BEST}" = "soup_base_65_35" ] || [ "${R1_BEST}" = "soup_r1" ]; then
  R1_LORA="${WORK_DIR}/${R1_BEST}"
elif [ "${R1_BEST}" = "dpo_onpol_v83" ]; then
  R1_LORA="${WORK_DIR}/${R1_BEST}/dpo/latest"
else
  R1_LORA="${WORK_DIR}/${R1_BEST}/rl/latest"
fi
log "[phase3] R1_BEST=${R1_BEST} (${R1_LORA})"

# ==============================================================================
# PHASE 4: Round-2 Iterative On-Policy Dr.GRPO (fresh disjoint seeds 650000+)!
# ==============================================================================
log "=== [4/6] Phase 4: Round-2 Iterative Online Rollouts (${R2_PROMPTS}x${RL_GROUP_SIZE}) from ${R1_BEST} ==="
run_rollouts "r2" "${WORK_DIR}/merged/${R1_BEST}-Q8_0.gguf" "${R2_PROMPTS}" 650000
RO2="${WORK_DIR}/rollouts_r2"

if [ -s "${RO2}/rl_groups.jsonl" ]; then
  "${PY}" -u "${TRAINER}" --phase rl \
    --backbone ministral-3-3b --model "${BASE_TEXT_MODEL}" \
    --work-dir "${WORK_DIR}/rl_v83_r2" \
    --init-lora "${R1_LORA}" \
    --rl-groups "${RO2}/rl_groups.jsonl" \
    --anchor-data "${ANCHOR_FILE}" \
    --rl-ref-mode init_lora --rl-lr 5e-7 --rl-beta-kl 0.04 --rl-batch-size 2 \
    2>&1 | tee -a "${PIPELINE_LOG}" || true
  [ -f "${WORK_DIR}/rl_v83_r2/rl/rl_report.json" ] && upload_s3_file "${WORK_DIR}/rl_v83_r2/rl/rl_report.json" "rl_v83_r2/rl_report.json" || true
  if [ -f "${WORK_DIR}/rl_v83_r2/rl/latest/adapter_config.json" ]; then
    upload_s3_dir "${WORK_DIR}/rl_v83_r2/rl/latest" "rl_v83_r2/latest"
    merge_to_q8 "rl_v83_r2" "${WORK_DIR}/rl_v83_r2/rl/latest"
    run_v3 "rl_v83_r2" "${WORK_DIR}/merged/rl_v83_r2-Q8_0.gguf" "${BENCH_DIR}/dpo_v81_v3.json"

    # Final anchor soup combining Round-2 peak + Round-1 best + dpo_v81
    "${PY}" -u "${TRAINER}" --phase merge \
      --merge-models "${WORKSPACE}/dpo_v81_lora,${R1_LORA},${WORK_DIR}/rl_v83_r2/rl/latest" \
      --merge-weights "0.20,0.35,0.45" --out-merged "${WORK_DIR}/soup_v83_final" 2>&1 | tee -a "${PIPELINE_LOG}" || true
    if [ -f "${WORK_DIR}/soup_v83_final/adapter_config.json" ]; then
      upload_s3_dir "${WORK_DIR}/soup_v83_final" "soup_v83_final"
      merge_to_q8 "soup_v83_final" "${WORK_DIR}/soup_v83_final"
      run_v3 "soup_v83_final" "${WORK_DIR}/merged/soup_v83_final-Q8_0.gguf" "${BENCH_DIR}/dpo_v81_v3.json"
    fi
  fi
fi

# ==============================================================================
# PHASE 5: Pick Overall WINNER & Write Summary
# ==============================================================================
WINNER="$(${PY} - "${BENCH_DIR}" <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
best_n, best_s, rows = "dpo_v81", -1.0, []
for n in ("dpo_v81", "soup_base_50_50", "soup_base_65_35", "rl_v83_r1", "rl_v83_agg", "dpo_onpol_v83", "soup_r1", "rl_v83_r2", "soup_v83_final"):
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

# ==============================================================================
# PHASE 6: Export clean imatrix GGUF suite for WINNER (Q8_0 recommended live!)
# ==============================================================================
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

printf 'DONE_OMEGA_V83 %s winner=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "${WINNER}" > "${WORK_DIR}/DONE"
upload_s3_file "${WORK_DIR}/DONE" "DONE"
log "=== M2X OMEGA v8.3 COMPLETE! WINNER=${WINNER} ==="
