#!/usr/bin/env bash
# ==============================================================================
# M2X OMEGA v10 — Grand Unified Brain OVH2 Pipeline (L40S 46GB / H100 80GB / H200 141GB)
# ==============================================================================
# End-to-end resumable 5-stage autonomous recipe with per-stage `.done` sentinels:
#   Stage 0: Bootstrap + GPU-tier auto-config + zero-leak gate + v3/v5 witness + baseline
#   Stage 1: World-Model + Selective-Token SFT (WSD, EMA-loss, NEFTune, KL anchor)
#   Stage 2: CTCL Twin-ORPO (cluster-twin contrastive + ref-free length-norm ORPO)
#   Stage 3: Dual-Track Multi-Round DAPO/GSPO
#            - Full-GC (`gc=all layers`) to prevent the L40S 46GB VRAM OOM!
#            - Token-Budget Dynamic Batching + automatic OOM backoff
#            - Rust-PRM (`v10_rl_bank_300.jsonl`, 150 twin pairs = 300 real-Rust scenarios)
#   Stage 4: TIES/DARE-SLERP Spectral Merge (cross-track + trajectory soups)
#   Stage 5: QAT-LoRA (`q4_k`) + imatrix 512 5-quant export + SHA256
#            + dual v3+v5 eval + TTC GBNF Best-of-K eval + S3 upload + DONE sentinel
#
# Strict bash safety: LF line endings, `set -euo pipefail`, zero secrets logged.
# ==============================================================================
set -euo pipefail

# ----------------------------- Workspace & Env --------------------------------
if [ -n "${WORKSPACE:-}" ] && [ -d "${WORKSPACE}" ] && [ -w "${WORKSPACE}" ]; then
  :
elif [ -d /workspace ] && [ -w /workspace ]; then
  WORKSPACE="/workspace"
elif [ ! -e /workspace ] && mkdir -p /workspace 2>/dev/null && [ -w /workspace ]; then
  WORKSPACE="/workspace"
else
  WORKSPACE="/tmp/m2x_v10_ws"
  mkdir -p "${WORKSPACE}"
fi
export WORKSPACE
export HOME="${WORKSPACE}"
export CARGO_HOME="${WORKSPACE}/.cargo"
export RUSTUP_HOME="${WORKSPACE}/.rustup"

NODE_DIR="$(find "${WORKSPACE}/node_pkg" -maxdepth 1 -type d -name 'node-*' 2>/dev/null | head -n 1 || true)"
if [ -n "${NODE_DIR}" ] && [ -d "${NODE_DIR}/bin" ]; then
  export PATH="${NODE_DIR}/bin:${PATH}"
fi
export PATH="${WORKSPACE}/venv/bin:${WORKSPACE}/.local/bin:${CARGO_HOME}/bin:/usr/local/cuda/bin:${PATH}"
export PYTHONIOENCODING="utf-8"
export PYTHONUNBUFFERED="1"
export TOKENIZERS_PARALLELISM="false"
# Real L40S OOM lesson: expandable_segments alone (cc_03 #8: avoid max_split_size_mb conflict).
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# ----------------------------- Config & Overrides -----------------------------
S3_PREFIX="${S3_PREFIX:-omega_v10_ovh2}"
LAUNCH_S3_PREFIX="${LAUNCH_S3_PREFIX:-omega_v10_launch}"
BASE_HF_S3="${BASE_HF_S3:-omega_v9_3_l40s_rl/winner_hf_supersoup_50_50}"
INCUMBENT_S3="${INCUMBENT_S3:-omega_v9_final_h200/rl_w3_r1/latest}"
MODEL_PREFIX="${MODEL_PREFIX:-m2x_omega_v10}"
BACKBONE="${BACKBONE:-ministral-3-3b}"

ROOT="${WORKSPACE}/m2x"
WORK_DIR="${WORKSPACE}/runs/omega_v10"
MODELS_DIR="${WORKSPACE}/models/omega_v10"
DATA_DIR="${WORK_DIR}/v10_data"
RL_BASE_MODEL="${WORKSPACE}/models/v10_base_hf"
LLAMA_CPP="${WORKSPACE}/llama.cpp"
BENCH_DIR="${WORK_DIR}/bench"
SENTINEL_DIR="${WORK_DIR}/sentinels"
PIPELINE_LOG="${WORK_DIR}/pipeline_v10.log"
OVH2_S3_CREDS="${WORKSPACE}/.ovh2_s3_creds.json"
OVH1_READ_CREDS="${WORKSPACE}/.ovh1_read_s3_creds.json"

V3_REPS="${V3_REPS:-3}"
V5_REPS="${V5_REPS:-1}"
IMAT_CHUNKS="${IMAT_CHUNKS:-512}"
TTC_K="${TTC_K:-4}"
TTC_TEMP="${TTC_TEMP:-0.45}"
RL_ROUNDS="${RL_ROUNDS:-3}"
SKIP_SETUP="${SKIP_SETUP:-0}"
DRY_RUN_CHECK="${DRY_RUN_CHECK:-0}"

mkdir -p "${WORK_DIR}" "${MODELS_DIR}" "${DATA_DIR}" "${BENCH_DIR}" "${SENTINEL_DIR}" "${WORK_DIR}/merged" "${RL_BASE_MODEL}"

log() {
  local ts msg
  ts="$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  msg="[${ts}] $*"
  printf '%s\n' "${msg}" | tee -a "${PIPELINE_LOG}"
}

has_sentinel() {
  local sfile="${SENTINEL_DIR}/$1.done"
  [ -s "${sfile}" ] || return 1
  if [ -n "${RUN_FINGERPRINT:-}" ] && grep -q "fp=" "${sfile}" 2>/dev/null; then
    grep -q "fp=${RUN_FINGERPRINT}" "${sfile}" 2>/dev/null || return 1
  fi
  return 0
}
mark_sentinel() {
  local name="$1" detail="${2:-ok}"
  local tmp="${SENTINEL_DIR}/${name}.done.tmp"
  printf '%s fp=%s %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "${RUN_FINGERPRINT:-init}" "${detail}" > "${tmp}"
  mv -f "${tmp}" "${SENTINEL_DIR}/${name}.done"
  log "[sentinel] ${name}.done (fp=${RUN_FINGERPRINT:-init} ${detail})"
  if [ -f "${OVH2_S3_CREDS}" ] && [ -f "${ROOT}/colab/ovh_s3_sync.py" ]; then
    upload_s3_file "${SENTINEL_DIR}/${name}.done" "sentinels/${name}.done"
  fi
}

if [ "${DRY_RUN_CHECK}" = "1" ]; then
  log "[dry-run-check] colab/run_ovh2_omega_v10.sh initialized OK"
  exit 0
fi

# ----------------------------- GPU Profile Auto-Detect ------------------------
GPU_NAME="cpu"
GPU_VRAM_MB=0
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 || echo unknown)"
  GPU_VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ' || echo 0)"
fi

# Default SAFE L40S 46GB envelope: FULL_GC=1 (gc=all layers) + proven zero-OOM v9.3 settings!
GPU_TIER="l40s_46g"
FULL_GC="${FULL_GC:-1}"
SFT_FULL_GC="${SFT_FULL_GC:-1}"
TOK_BUDGET="${TOK_BUDGET:-4096}"
RL_TOK_BUDGET="${RL_TOK_BUDGET:-2048}"
SFT_MB="${SFT_MB:-4096}"
RL_BS="${RL_BS:-6}"
RL_SLOTS="${RL_SLOTS:-10}"
DPO_BP="${DPO_BP:-2}"
DPO_GA="${DPO_GA:-32}"
DPO_RBP="${DPO_RBP:-8}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-4096}"
RL_L_FIX="${RL_L_FIX:-288}"

if [ "${GPU_VRAM_MB}" -ge 120000 ]; then
  GPU_TIER="h200_141g"
  FULL_GC="${FORCE_RL_FULL_GC:-1}"
  SFT_FULL_GC="${FORCE_SFT_FULL_GC:-0}"
  TOK_BUDGET="${TOK_BUDGET_OVERRIDE:-16384}"
  RL_TOK_BUDGET="${RL_TOK_BUDGET_OVERRIDE:-12288}"
  SFT_MB="${SFT_MB_OVERRIDE:-16384}"
  RL_BS="${RL_BS_OVERRIDE:-32}"
  RL_SLOTS="${RL_SLOTS_OVERRIDE:-24}"
  DPO_BP="${DPO_BP_OVERRIDE:-8}"
  DPO_RBP="${DPO_RBP_OVERRIDE:-32}"
elif [ "${GPU_VRAM_MB}" -ge 70000 ]; then
  GPU_TIER="h100_80g"
  FULL_GC="${FORCE_RL_FULL_GC:-1}"
  SFT_FULL_GC="${FORCE_SFT_FULL_GC:-0}"
  TOK_BUDGET="${TOK_BUDGET_OVERRIDE:-8192}"
  RL_TOK_BUDGET="${RL_TOK_BUDGET_OVERRIDE:-6144}"
  SFT_MB="${SFT_MB_OVERRIDE:-8192}"
  RL_BS="${RL_BS_OVERRIDE:-16}"
  RL_SLOTS="${RL_SLOTS_OVERRIDE:-16}"
  DPO_BP="${DPO_BP_OVERRIDE:-4}"
  DPO_RBP="${DPO_RBP_OVERRIDE:-16}"
fi

# Export hooks consumed by v10 trainer modules (`gc=all layers` + token-budget packing).
export M2X_GRADIENT_CHECKPOINTING_ALL_LAYERS="${FULL_GC}"
export M2X_GC_REENTRANT="0"
export M2X_TOKEN_BUDGET="${TOK_BUDGET}"
export M2X_RL_TOKEN_BUDGET="${RL_TOK_BUDGET}"
export M2X_DYNAMIC_TOK_BATCH="1"

log "=== M2X OMEGA v10 START | gpu='${GPU_NAME}' (${GPU_VRAM_MB} MiB, tier=${GPU_TIER}) | FULL_GC=${FULL_GC} TOK_BUDGET=${TOK_BUDGET} RL_TOK_BUDGET=${RL_TOK_BUDGET} RL_BS=${RL_BS} RL_SLOTS=${RL_SLOTS} ==="

# ----------------------------- S3 Helpers & Cleanup ---------------------------
if [ -n "${OVH2_S3_CREDS_B64:-}" ]; then
  python3 -c 'import base64, os; p=os.path.join(os.environ["WORKSPACE"], ".ovh2_s3_creds.json"); open(p,"wb").write(base64.b64decode(os.environ["OVH2_S3_CREDS_B64"])); os.chmod(p, 0o600)'
  unset OVH2_S3_CREDS_B64
fi
if [ -n "${OVH1_READ_S3_CREDS_B64:-}" ]; then
  python3 -c 'import base64, os; p=os.path.join(os.environ["WORKSPACE"], ".ovh1_read_s3_creds.json"); open(p,"wb").write(base64.b64decode(os.environ["OVH1_READ_S3_CREDS_B64"])); os.chmod(p, 0o600)'
  unset OVH1_READ_S3_CREDS_B64
fi

S3_SYNC="${ROOT}/colab/ovh_s3_sync.py"
PY="${WORKSPACE}/venv/bin/python"
[ -x "${PY}" ] || PY="$(command -v python3)"

upload_s3_file() {
  local src="$1" key="$2"
  [ -s "${src}" ] || return 0
  [ -f "${OVH2_S3_CREDS}" ] && [ -f "${S3_SYNC}" ] || return 0
  "${PY}" "${S3_SYNC}" --creds "${OVH2_S3_CREDS}" --upload "${src}" "${S3_PREFIX}/${key}" >>"${PIPELINE_LOG}" 2>&1 || true
}
upload_s3_dir() {
  local src="$1" key="$2"
  [ -d "${src}" ] || return 0
  [ -f "${OVH2_S3_CREDS}" ] && [ -f "${S3_SYNC}" ] || return 0
  "${PY}" "${S3_SYNC}" --creds "${OVH2_S3_CREDS}" --upload-dir "${src}" "${S3_PREFIX}/${key}" >>"${PIPELINE_LOG}" 2>&1 || true
}

cleanup_on_exit() {
  if [ -n "${ACTIVE_SERVER_PID:-}" ]; then
    kill "${ACTIVE_SERVER_PID}" 2>/dev/null || true
    wait "${ACTIVE_SERVER_PID}" 2>/dev/null || true
  fi
  upload_s3_file "${PIPELINE_LOG}" "pipeline_v10.log"
}
trap cleanup_on_exit EXIT

# ----------------------------- Stage 0: Bootstrap -----------------------------
if [ "${SKIP_SETUP}" != "1" ] && ! has_sentinel "stage0_bootstrap"; then
  log "=== [Stage 0/5] Bootstrap, S3 Pull, Toolchains & Zero-Leak Gates ==="
  python3 -c 'import boto3' >/dev/null 2>&1 || python3 -m pip install -q --user boto3

  if [ -f "${OVH2_S3_CREDS}" ] && [ ! -f "${ROOT}/sim/data/mc.json" ]; then
    python3 - <<'PYEOF'
import inspect, json, os, pathlib, shutil, tarfile, time, urllib.request, boto3
from botocore.config import Config

ws = pathlib.Path(os.environ["WORKSPACE"])
launch_pfx = os.environ.get("LAUNCH_S3_PREFIX", "omega_v10_launch").rstrip("/")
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
            make_s3(creds).download_file(b, key, str(dst))
            return
        except Exception as exc:
            last = exc
            print(f"[s3-retry] {key} {att}/{tries}: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(min(15, 2 * att))
    raise last

ovh2_creds = json.loads((ws / ".ovh2_s3_creds.json").read_text(encoding="utf-8"))
s3_2 = make_s3(ovh2_creds)

arc = ws / "m2x_v10_ovh2_bundle.tar.gz"
dl_retry(ovh2_creds, f"{launch_pfx}/m2x_v10_ovh2_bundle.tar.gz", arc)
m2x = ws / "m2x"
m2x.mkdir(parents=True, exist_ok=True)
with tarfile.open(arc, "r:gz") as tf:
    tf.extractall(m2x)
arc.unlink(missing_ok=True)
assert (m2x / "sim" / "data" / "mc.json").is_file(), "FATAL: missing sim/data/mc.json"

darc = ws / "v10_data_pack.tar.gz"
dl_retry(ovh2_creds, f"{launch_pfx}/v10_data_pack.tar.gz", darc)
d_dst = ws / "runs" / "omega_v10" / "v10_data"
d_dst.mkdir(parents=True, exist_ok=True)
with tarfile.open(darc, "r:gz") as tf:
    tf.extractall(d_dst)
darc.unlink(missing_ok=True)

inc_dst = ws / "models" / "v10_base_hf"
inc_dst.mkdir(parents=True, exist_ok=True)
base_s3_pfx = os.environ.get("BASE_HF_S3", "omega_v9_3_l40s_rl/winner_hf_supersoup_50_50").rstrip("/") + "/"
if not (inc_dst / "config.json").is_file():
    objs = s3_2.list_objects_v2(Bucket=ovh2_creds["bucket"], Prefix=base_s3_pfx).get("Contents", [])
    if not any(o["Key"].endswith("/config.json") for o in objs):
        objs = s3_2.list_objects_v2(Bucket=ovh2_creds["bucket"], Prefix="base_rl_w3_r1/").get("Contents", [])
    if any(o["Key"].endswith("/config.json") for o in objs):
        for o in objs:
            fn = o["Key"].split("/")[-1]
            if fn:
                dl_retry(ovh2_creds, o["Key"], inc_dst / fn)
assert (inc_dst / "config.json").is_file(), "FATAL: missing v10_base_hf config.json"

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
  fi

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
    (cd "${ROOT}/sim" && maturin build --release -i "${PY}" && "${PY}" -m pip install -q --force-reinstall target/wheels/m2x_sim-*.whl)
  fi

  if [ ! -x "${LLAMA_CPP}/build/bin/llama-server" ]; then
    CC_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' .')"
    cmake -S "${LLAMA_CPP}" -B "${LLAMA_CPP}/build" \
      -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CC_ARCH}" -DCMAKE_BUILD_TYPE=Release \
      -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
    cmake --build "${LLAMA_CPP}/build" --target llama-server llama-quantize llama-imatrix -j "$(nproc)"
  fi

  mark_sentinel "stage0_bootstrap" "gpu=${GPU_TIER}"
fi

export PYTHONPATH="${ROOT}:${ROOT}/sim:${ROOT}/dsl:${PYTHONPATH:-}"
cd "${ROOT}"

# ----------------------------- Required Data Paths ----------------------------
SFT_TRAIN="${DATA_DIR}/v10_sft_train.jsonl"
SFT_VAL="${DATA_DIR}/v10_sft_val.jsonl"
DPO_TRAIN="${DATA_DIR}/v10_dpo_train.jsonl"
ANCHOR_DATA="${DATA_DIR}/v10_anchor.jsonl"
RL_BANK="${DATA_DIR}/v10_rl_bank_300.jsonl"
IMAT_TXT="${DATA_DIR}/imatrix_calibration_v10_512.txt"

[ -s "${SFT_TRAIN}" ] || { log "FATAL: missing ${SFT_TRAIN}"; exit 1; }
[ -s "${SFT_VAL}" ]   || { log "FATAL: missing ${SFT_VAL}"; exit 1; }
[ -s "${DPO_TRAIN}" ] || { log "FATAL: missing ${DPO_TRAIN}"; exit 1; }
[ -s "${ANCHOR_DATA}" ] || { log "FATAL: missing ${ANCHOR_DATA}"; exit 1; }
[ -s "${RL_BANK}" ]   || { log "FATAL: missing ${RL_BANK}"; exit 1; }
[ -s "${IMAT_TXT}" ]  || { log "FATAL: missing ${IMAT_TXT}"; exit 1; }

TRAINER="${ROOT}/omega_v7/train_omega_v7.py"
ORCH="${ROOT}/omega_v7/v10_p10_master_orchestrator.py"
PRM_RFT="${ROOT}/omega_v7/v9_w2_prm_and_rft.py"
DELTA_MERGE="${ROOT}/omega_v7/v9_delta_merge.py"
QAT_MOD="${ROOT}/omega_v7/v9_w2_qat_lora.py"

# Optional v10 specialist hooks (used automatically when present in code bundle).
V10_SFT_HOOK="${ROOT}/omega_v7/v10_selective_sft.py"
V10_CTCL_HOOK="${ROOT}/omega_v7/v10_ctcl_orpo.py"
V10_DAPO_HOOK="${ROOT}/omega_v7/v10_dapo_gspo_trainer.py"
V10_SPECTRAL_MERGE="${ROOT}/omega_v7/v10_spectral_merge.py"
V10_TTC_EVAL="${ROOT}/omega_v7/v10_ttc_gbnf_bok.py"

export BACKBONE GPU_TIER SFT_TRAIN DPO_TRAIN RL_BANK
RUN_FINGERPRINT="$(${PY} -c 'import hashlib,os; h=hashlib.sha256(); h.update(os.environ.get("BACKBONE","").encode()); h.update(os.environ.get("GPU_TIER","").encode()); [h.update(f"{p}:{os.path.getsize(p)}".encode()) for p in (os.environ["SFT_TRAIN"],os.environ["DPO_TRAIN"],os.environ["RL_BANK"]) if os.path.isfile(p)]; print(h.hexdigest()[:12])' 2>/dev/null || echo "local")"
export RUN_FINGERPRINT

# ----------------------------- Helper Functions -------------------------------
stop_llama_and_wait() {
  local pid="${1:-}"
  if [ -n "${pid}" ]; then
    kill "${pid}" 2>/dev/null || true
    for _ in $(seq 1 15); do
      kill -0 "${pid}" 2>/dev/null || break
      sleep 1
    done
    kill -9 "${pid}" 2>/dev/null || true
    wait "${pid}" 2>/dev/null || true
  fi
  ACTIVE_SERVER_PID=""
  # Poll GPU VRAM release before loading PyTorch optimizer states (cc_03 #3).
  if command -v nvidia-smi >/dev/null 2>&1; then
    for _ in $(seq 1 30); do
      local used_mb
      used_mb="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ' || echo 0)"
      if [ "${used_mb:-0}" -lt 1500 ]; then
        log "[gpu-handoff] VRAM clear (${used_mb} MiB used)"
        return 0
      fi
      sleep 1
    done
  fi
  sleep 2
}

wait_for_server() {
  local port="$1" tries="${2:-90}"
  for _ in $(seq 1 "${tries}"); do
    python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${port}/health', timeout=2)" >/dev/null 2>&1 && return 0
    sleep 1
  done
  log "FATAL: llama-server on port ${port} failed health check"
  return 1
}

hf_to_q8() {
  local name="$1" src_dir="$2" base_dir="${3:-${RL_BASE_MODEL}}"
  local f16="${WORK_DIR}/merged/${name}-F16.gguf"
  local q8="${WORK_DIR}/merged/${name}-Q8_0.gguf"
  local m_hf="${WORK_DIR}/merged/${name}_hf"
  [ -s "${q8}" ] && [ -f "${m_hf}/config.json" ] && return 0
  mkdir -p "${WORK_DIR}/merged"
  if [ -f "${src_dir}/adapter_config.json" ]; then
    rm -rf "${m_hf}"
    "${PY}" -u - "${base_dir}" "${src_dir}" "${m_hf}" "${BACKBONE}" <<'PYEOF'
import os, pathlib, sys
sys.path.insert(0, os.path.join(os.environ["WORKSPACE"], "m2x"))
import omega_v7.train_omega_v7 as om
st = om.detect_gpu_strategy(override="auto", backbone=sys.argv[4])
om.merge_adapter_clean(sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), st)
PYEOF
    src_dir="${m_hf}"
  elif [ -f "${src_dir}/config.json" ] && [ "${src_dir}" != "${m_hf}" ]; then
    rm -rf "${m_hf}"
    ln -s "${src_dir}" "${m_hf}"
  fi
  "${PY}" -u "${LLAMA_CPP}/convert_hf_to_gguf.py" "${src_dir}" --outfile "${f16}" --outtype f16
  "${LLAMA_CPP}/build/bin/llama-quantize" "${f16}" "${q8}" Q8_0
  rm -f "${f16}"
}

run_eval_both() {
  local name="$1" q8="$2"
  if [ ! -s "${BENCH_DIR}/${name}_v3.json" ]; then
    log "[eval:v3] ${name} (reps=${V3_REPS})..."
    local cmp_v3=()
    [ -s "${BENCH_DIR}/rl_w3_r1_v3.json" ] && cmp_v3+=(--compare-json "${BENCH_DIR}/rl_w3_r1_v3.json")
    "${PY}" -u "${ROOT}/bench_omega_v3/run_omega_v3_sim.py" \
      --gguf "${name}=${q8}" --model-name "${name}" \
      --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
      --pilot omega --families all --workers 12 --reps "${V3_REPS}" --temp 0.0 --port 8093 \
      "${cmp_v3[@]}" \
      --out-json "${BENCH_DIR}/${name}_v3.json" --out-md "${BENCH_DIR}/${name}_v3.md" \
      >"${BENCH_DIR}/${name}_v3.log" 2>&1 || log "[v3-warn] ${name}"
    upload_s3_file "${BENCH_DIR}/${name}_v3.json" "bench/${name}_v3.json"
    upload_s3_file "${BENCH_DIR}/${name}_v3.md" "bench/${name}_v3.md"
  fi
  if [ ! -s "${BENCH_DIR}/${name}_v5.json" ] && [ -f "${ROOT}/bench_omega_v5/run_omega_v5_sim.py" ]; then
    log "[eval:v5] ${name} (reps=${V5_REPS})..."
    local cmp_v5=()
    [ -s "${BENCH_DIR}/rl_w3_r1_v5.json" ] && cmp_v5+=(--compare-json "${BENCH_DIR}/rl_w3_r1_v5.json")
    "${PY}" -u "${ROOT}/bench_omega_v5/run_omega_v5_sim.py" \
      --gguf "${name}=${q8}" \
      --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
      --workers 10 --reps "${V5_REPS}" --temp 0.0 \
      "${cmp_v5[@]}" \
      --out-json "${BENCH_DIR}/${name}_v5.json" --out-md "${BENCH_DIR}/${name}_v5.md" \
      >"${BENCH_DIR}/${name}_v5.log" 2>&1 || log "[v5-warn] ${name}"
    upload_s3_file "${BENCH_DIR}/${name}_v5.json" "bench/${name}_v5.json"
    upload_s3_file "${BENCH_DIR}/${name}_v5.md" "bench/${name}_v5.md"
  fi
}

# Zero-leak + Witness gate + Baseline (resumable)
if ! has_sentinel "stage0_gates"; then
  log "=== [Stage 0/5] Zero-Leak Audit Gate, Witness Checks & Incumbent Baseline ==="
  "${PY}" -u "${ORCH}" --audit-only \
    --sft-train "${SFT_TRAIN}" --sft-val "${SFT_VAL}" \
    --dpo-train "${DPO_TRAIN}" --rl-bank "${RL_BANK}" \
    --imatrix "${IMAT_TXT}" --strict \
    --out-dir "${WORK_DIR}/pretrain_audit" 2>&1 | tee -a "${PIPELINE_LOG}"
  upload_s3_file "${WORK_DIR}/pretrain_audit/report.json" "reports/pretrain_audit.json"

  "${PY}" -u "${ROOT}/bench_omega_v3/run_omega_v3_sim.py" --families all --reps 1 --witness --pilot omega \
    --out-json "${WORK_DIR}/v3_witness.json" --out-md "${WORK_DIR}/v3_witness.md" >/dev/null
  upload_s3_file "${WORK_DIR}/v3_witness.json" "reports/v3_witness.json"

  if [ -f "${ROOT}/bench_omega_v5/run_omega_v5_sim.py" ]; then
    "${PY}" -u "${ROOT}/bench_omega_v5/run_omega_v5_sim.py" --witness \
      --out-json "${WORK_DIR}/v5_witness.json" >/dev/null 2>&1 || log "[v5-witness-warn] check CLI flags"
  fi

  hf_to_q8 "rl_w3_r1" "${RL_BASE_MODEL}"
  run_eval_both "rl_w3_r1" "${WORK_DIR}/merged/rl_w3_r1-Q8_0.gguf"
  mark_sentinel "stage0_gates" "audit_ok=true"
fi

# ----------------------------- Stage 1: World-Model + Selective-Token SFT -----
if ! has_sentinel "stage1_sft"; then
  log "=== [Stage 1/5] World-Model + Selective-Token SFT (tier=${GPU_TIER}, sft_gc=${SFT_FULL_GC}, mb=${SFT_MB}) ==="
  SFT_GC_FLAG=()
  if [ "${SFT_FULL_GC}" = "0" ]; then
    SFT_GC_FLAG+=(--no-gc)
  fi

  cur_mb="${SFT_MB}"
  sft_ok=0
  for attempt in 1 2 3; do
    log "[stage1] attempt=${attempt} micro_batch_tokens=${cur_mb} full_gc=${SFT_FULL_GC}"
    rm -rf "${WORK_DIR}/sft_v10"
    if [ -f "${V10_SFT_HOOK}" ]; then
      if "${PY}" -u "${V10_SFT_HOOK}" \
        --backbone "${BACKBONE}" --model "${RL_BASE_MODEL}" \
        --work-dir "${WORK_DIR}/sft_v10" \
        --train "${SFT_TRAIN}" --val-data "${SFT_VAL}" --anchor "${ANCHOR_DATA}" \
        --token-budget "${cur_mb}" --max-seq-len "${MAX_SEQ_LEN}" \
        --full-gc "${SFT_FULL_GC}" --neftune-alpha 3.0 --sft-kl-beta 0.05 \
        --lr-schedule wsd --wsd-decay-ratio 0.20 2>&1 | tee -a "${PIPELINE_LOG}"; then
        sft_ok=1; break
      fi
    else
      if "${PY}" -u "${TRAINER}" --phase sft \
        --backbone "${BACKBONE}" --model "${RL_BASE_MODEL}" \
        --work-dir "${WORK_DIR}/sft_v10" \
        --lora-only --lora-r 64 --lora-alpha 128 \
        --stages stage3_live_living_mind \
        --stage3-data "${SFT_TRAIN}" \
        --train "${ANCHOR_DATA}" \
        --val-data "${SFT_VAL}" --eval-every-steps 25 \
        --sft-lr 1e-5 \
        "${SFT_GC_FLAG[@]}" --pack-sequences --fused-ce auto \
        --micro-batch-tokens "${cur_mb}" --max-seq-len "${MAX_SEQ_LEN}" \
        --loss-balance ema_loss --orthogonal-corrective --corrective-max-ce-share 0.25 \
        --neftune-alpha 3.0 --sft-curriculum easy_to_hard \
        --sft-kl-beta 0.05 --sft-kl-max-chunks 256 \
        --boost-act-critical --lr-schedule wsd --wsd-decay-ratio 0.20 --save-stable-ckpt \
        2>&1 | tee -a "${PIPELINE_LOG}"; then
        sft_ok=1; break
      fi
    fi
    # OOM-safe dynamic backoff: enable full-GC + halve token budget.
    SFT_FULL_GC=1
    SFT_GC_FLAG=()
    cur_mb=$(( cur_mb / 2 ))
    [ "${cur_mb}" -lt 1024 ] && cur_mb=1024
  done
  [ "${sft_ok}" = "1" ] || { log "FATAL: Stage 1 SFT failed after OOM backoff"; exit 1; }

  upload_s3_file "${WORK_DIR}/sft_v10/sft/sft_report.json" "sft_v10/sft_report.json"
  hf_to_q8 "sft_v10" "${WORK_DIR}/sft_v10/pre_rl_sft" "${RL_BASE_MODEL}"
  run_eval_both "sft_v10" "${WORK_DIR}/merged/sft_v10-Q8_0.gguf"
  mark_sentinel "stage1_sft" "mb=${cur_mb},gc=${SFT_FULL_GC}"
fi

# ----------------------------- Stage 2: CTCL Twin-ORPO ------------------------
if ! has_sentinel "stage2_ctcl_orpo"; then
  log "=== [Stage 2/5] CTCL Twin-ORPO (bp=${DPO_BP}, rbp=${DPO_RBP}, full_gc=1) ==="
  rm -rf "${WORK_DIR}/orpo_v10"
  if [ -f "${V10_CTCL_HOOK}" ]; then
    "${PY}" -u "${V10_CTCL_HOOK}" \
      --backbone "${BACKBONE}" --model "${RL_BASE_MODEL}" \
      --init-lora "${WORK_DIR}/sft_v10/pre_rl_sft" \
      --work-dir "${WORK_DIR}/orpo_v10" \
      --dpo-data "${DPO_TRAIN}" --anchor-data "${ANCHOR_DATA}" \
      --orpo-lambda 0.25 --dpo-lr 5e-7 --dpo-len-norm-alpha 1.0 \
      --batch-pairs "${DPO_BP}" --ref-batch-pairs "${DPO_RBP}" \
      2>&1 | tee -a "${PIPELINE_LOG}"
  else
    "${PY}" -u "${TRAINER}" --phase dpo \
      --backbone "${BACKBONE}" --model "${RL_BASE_MODEL}" \
      --work-dir "${WORK_DIR}/orpo_v10" \
      --init-lora "${WORK_DIR}/sft_v10/pre_rl_sft" \
      --dpo-data "${DPO_TRAIN}" \
      --anchor-data "${ANCHOR_DATA}" \
      --dpo-loss orpo --dpo-adaptive-beta --dpo-beta 0.10 \
      --dpo-len-norm-alpha 1.0 --orpo-lambda 0.25 \
      --dpo-lr 5e-7 --dpo-epochs 1.0 --dpo-val-frac 0.10 --dpo-log-every 10 \
      --dpo-stop-acc 0.88 --dpo-stop-train-acc 0.90 --dpo-stop-kl 0.06 --dpo-max-steps 150 \
      --dpo-grad-accum "${DPO_GA:-32}" --dpo-batch-pairs "${DPO_BP}" --dpo-ref-batch-pairs "${DPO_RBP}" \
      2>&1 | tee -a "${PIPELINE_LOG}"
  fi
  ORPO_BEST="${WORK_DIR}/orpo_v10/dpo/best"
  [ -d "${ORPO_BEST}" ] || ORPO_BEST="${WORK_DIR}/orpo_v10/dpo/latest"
  upload_s3_file "${WORK_DIR}/orpo_v10/dpo/dpo_report.json" "orpo_v10/dpo_report.json"
  hf_to_q8 "orpo_v10" "${ORPO_BEST}" "${RL_BASE_MODEL}"
  run_eval_both "orpo_v10" "${WORK_DIR}/merged/orpo_v10-Q8_0.gguf"
  mark_sentinel "stage2_ctcl_orpo" "ok"
fi

# ----------------------------- Stage 3: Dual-Track DAPO/GSPO ------------------
# NEVER pass --no-gc in Stage 3! Real L40S 46GB OOM fix:
# Full-GC (`gc=all layers`) + Token-Budget Dynamic Batching + Rust-PRM.
run_rl_round_v10() {
  local tag="$1" init_hf="$2" init_q8="$3" prompts="$4" seed_base="$5" lr="$6" beta_kl="$7" curr_state="$8"
  local ro="${WORK_DIR}/rollouts_${tag}"
  local rl_lat="${WORK_DIR}/${tag}/rl/latest"
  if has_sentinel "stage3_${tag}"; then
    log "[rl:${tag}] sentinel present, skipping"
    return 0
  fi
  mkdir -p "${ro}"
  log "[rl:${tag}] ${prompts}x8 rollouts via v10_rl_bank_300.jsonl (seed=${seed_base}, FULL_GC=1, tok_budget=${RL_TOK_BUDGET}, bs=${RL_BS})"

  if ! has_sentinel "rollout_${tag}" || [ ! -s "${ro}/rl_groups.jsonl" ]; then
    local ro_tmp="${ro}/tmp_atomic"
    rm -rf "${ro_tmp}" && mkdir -p "${ro_tmp}"
    "${LLAMA_CPP}/build/bin/llama-server" -m "${init_q8}" \
      --host 127.0.0.1 --port 8100 -ngl 99 -fa on \
      -c "$((RL_SLOTS * 4608))" --parallel "${RL_SLOTS}" >"${ro}/llama.log" 2>&1 &
    ACTIVE_SERVER_PID=$!
    wait_for_server 8100 90
    "${PY}" -u "${ROOT}/omega_v7/rollout_dr_grpo.py" \
      --url "http://127.0.0.1:8100" --curriculum-state "${curr_state}" \
      --workers "${RL_SLOTS}" --group-size 8 --num-prompts "${prompts}" \
      --seed-base "${seed_base}" --temp 0.7 --max-turns 8 --timeout-s 55 \
      --scenario-bank "${RL_BANK}" \
      --out-dir "${ro_tmp}" >"${ro}/rollout.log" 2>&1 || log "[rollout-warn] ${tag}"
    stop_llama_and_wait "${ACTIVE_SERVER_PID}"
    if [ -s "${ro_tmp}/rl_groups.jsonl" ]; then
      mv -f "${ro_tmp}/rl_groups.jsonl" "${ro}/rl_groups.jsonl"
      [ -s "${ro_tmp}/rollout_report.json" ] && mv -f "${ro_tmp}/rollout_report.json" "${ro}/rollout_report.json"
      mark_sentinel "rollout_${tag}" "groups=ok"
      upload_s3_file "${ro}/rollout_report.json" "rollouts_${tag}/rollout_report.json"
    fi
    rm -rf "${ro_tmp}"
  fi

  if [ ! -s "${ro}/rl_groups.jsonl" ]; then
    log "[rl-warn] ${tag}: empty rl_groups.jsonl"
    return 0
  fi

  "${PY}" -u "${PRM_RFT}" --rl-groups "${ro}/rl_groups.jsonl" \
    --out-rft "${ro}/rft_bon8.jsonl" --out-report "${ro}/rust_prm_rft_report.json" 2>&1 | tee -a "${PIPELINE_LOG}" || true
  upload_s3_file "${ro}/rust_prm_rft_report.json" "rollouts_${tag}/rust_prm_rft_report.json"

  # Token-Budget Dynamic Batching + Full-GC backoff loop (guards L40S 46GB VRAM!).
  local cur_bs="${RL_BS}" cur_tb="${RL_TOK_BUDGET}" rl_ok=0
  for attempt in 1 2 3; do
    log "[rl:${tag}] train attempt=${attempt} rl_bs=${cur_bs} tok_budget=${cur_tb} gc=all_layers"
    rm -rf "${WORK_DIR}/${tag}/rl"
    export M2X_GRADIENT_CHECKPOINTING_ALL_LAYERS=1
    export M2X_RL_TOKEN_BUDGET="${cur_tb}"
    if [ -f "${V10_DAPO_HOOK}" ]; then
      if "${PY}" -u "${V10_DAPO_HOOK}" \
        --backbone "${BACKBONE}" --model "${init_hf}" \
        --work-dir "${WORK_DIR}/${tag}" \
        --rl-groups "${ro}/rl_groups.jsonl" --anchor-data "${ANCHOR_DATA}" \
        --algo dapo_gspo --full-gc --gc-all-layers \
        --token-budget "${cur_tb}" --batch-size "${cur_bs}" \
        --rl-lr "${lr}" --rl-beta-kl "${beta_kl}" --rl-kl-pid --rl-target-kl 0.025 \
        --rl-turn-prm-weight 0.15 --rl-l-fix "${RL_L_FIX}" \
        2>&1 | tee -a "${PIPELINE_LOG}"; then
        rl_ok=1; break
      fi
    else
      if "${PY}" -u "${TRAINER}" --phase rl \
        --backbone "${BACKBONE}" --model "${init_hf}" \
        --work-dir "${WORK_DIR}/${tag}" \
        --rl-groups "${ro}/rl_groups.jsonl" --anchor-data "${ANCHOR_DATA}" \
        --rl-batch-size "${cur_bs}" --rl-snap-every 25 --rl-l-fix "${RL_L_FIX}" \
        --rl-ref-mode init_lora --rl-lr "${lr}" --rl-beta-kl "${beta_kl}" \
        --rl-kl-pid --rl-target-kl 0.025 --rl-turn-prm-weight 0.15 \
        2>&1 | tee -a "${PIPELINE_LOG}"; then
        rl_ok=1; break
      fi
    fi
    cur_bs=$(( cur_bs / 2 ))
    if [ "${cur_bs}" -lt 2 ]; then
      log "[rl-warn] ${tag}: rl_bs hit floor (${cur_bs}); monitor group-advantage variance (cc_03 #7)"
      cur_bs=1
    fi
    cur_tb=$(( cur_tb / 2 ))
    [ "${cur_tb}" -lt 1024 ] && cur_tb=1024
  done
  [ "${rl_ok}" = "1" ] || { log "FATAL: RL round ${tag} failed after OOM backoff"; exit 1; }

  upload_s3_file "${WORK_DIR}/${tag}/rl/rl_report.json" "${tag}/rl_report.json"
  if [ -f "${rl_lat}/config.json" ] || [ -f "${rl_lat}/adapter_config.json" ]; then
    upload_s3_dir "${rl_lat}" "${tag}/latest"
    hf_to_q8 "${tag}" "${rl_lat}" "${init_hf}"
    run_eval_both "${tag}" "${WORK_DIR}/merged/${tag}-Q8_0.gguf"
  fi
  mark_sentinel "stage3_${tag}" "bs=${cur_bs},tb=${cur_tb},gc=all"
}

CURR_A="${WORK_DIR}/curriculum_A.json"
CURR_B="${WORK_DIR}/curriculum_B.json"
ORPO_HF="${WORK_DIR}/merged/orpo_v10_hf"
if ! has_sentinel "stage3_dual_rl"; then
  log "=== [Stage 3/5] Dual-Track DAPO/GSPO (Track A: orpo_v10 | Track B: rl_w3_r1) ==="
  # Track A (seeds strictly inside v10 RL band 715000..719999)
  run_rl_round_v10 "rlA_r1" "${ORPO_HF}" "${WORK_DIR}/merged/orpo_v10-Q8_0.gguf" 128 715500 2e-6 0.03 "${CURR_A}"
  if [ "${RL_ROUNDS}" -ge 2 ] && [ -f "${WORK_DIR}/merged/rlA_r1_hf/config.json" ]; then
    run_rl_round_v10 "rlA_r2" "${WORK_DIR}/merged/rlA_r1_hf" "${WORK_DIR}/merged/rlA_r1-Q8_0.gguf" 128 716000 1.5e-6 0.03 "${CURR_A}"
  fi
  if [ "${RL_ROUNDS}" -ge 3 ] && [ -f "${WORK_DIR}/merged/rlA_r2_hf/config.json" ]; then
    run_rl_round_v10 "rlA_r3" "${WORK_DIR}/merged/rlA_r2_hf" "${WORK_DIR}/merged/rlA_r2-Q8_0.gguf" 96 716500 1e-6 0.035 "${CURR_A}"
  fi

  # Track B (seeds strictly inside v10 RL band 715000..719999)
  run_rl_round_v10 "rlB_r1" "${RL_BASE_MODEL}" "${WORK_DIR}/merged/rl_w3_r1-Q8_0.gguf" 128 717000 2e-6 0.03 "${CURR_B}"
  if [ "${RL_ROUNDS}" -ge 2 ] && [ -f "${WORK_DIR}/merged/rlB_r1_hf/config.json" ]; then
    run_rl_round_v10 "rlB_r2" "${WORK_DIR}/merged/rlB_r1_hf" "${WORK_DIR}/merged/rlB_r1-Q8_0.gguf" 128 717500 1.5e-6 0.03 "${CURR_B}"
  fi
  if [ "${RL_ROUNDS}" -ge 3 ] && [ -f "${WORK_DIR}/merged/rlB_r2_hf/config.json" ]; then
    run_rl_round_v10 "rlB_r3" "${WORK_DIR}/merged/rlB_r2_hf" "${WORK_DIR}/merged/rlB_r2-Q8_0.gguf" 96 718000 1e-6 0.035 "${CURR_B}"
  fi
  mark_sentinel "stage3_dual_rl" "rounds=${RL_ROUNDS}"
fi

# ----------------------------- Stage 4: TIES/DARE-SLERP Spectral Merge --------
resolve_hf() {
  case "$1" in
    rl_w3_r1) echo "${RL_BASE_MODEL}" ;;
    *)        echo "${WORK_DIR}/merged/$1_hf" ;;
  esac
}

merge_candidate() {
  local name="$1" models_csv="$2" weights_csv="$3" method="${4:-ties_dare_slerp}"
  local out_hf="${WORK_DIR}/merged/${name}_hf"
  if has_sentinel "stage4_${name}" && [ -f "${out_hf}/config.json" ]; then
    return 0
  fi
  log "[merge:${method}] ${name}: weights=${weights_csv}"
  rm -rf "${out_hf}"
  if [ -f "${V10_SPECTRAL_MERGE}" ]; then
    "${PY}" -u "${V10_SPECTRAL_MERGE}" \
      --base-model "${RL_BASE_MODEL}" \
      --models "${models_csv}" --weights "${weights_csv}" \
      --method "${method}" --density 0.50 --scale 0.85 --slerp-t 0.50 \
      --out-dir "${out_hf}" 2>&1 | tee -a "${PIPELINE_LOG}"
  elif [ -f "${DELTA_MERGE}" ] && echo "${models_csv}" | grep -q "adapter" 2>/dev/null; then
    "${PY}" -u "${DELTA_MERGE}" \
      --base-model "${RL_BASE_MODEL}" \
      --loras "${models_csv}" --weights "${weights_csv}" \
      --method ties --density 0.50 --scale 0.85 \
      --out-dir "${out_hf}" 2>&1 | tee -a "${PIPELINE_LOG}"
  else
    "${PY}" -u "${TRAINER}" --phase merge \
      --merge-models "${models_csv}" --merge-weights "${weights_csv}" \
      --out-merged "${out_hf}" 2>&1 | tee -a "${PIPELINE_LOG}"
  fi
  hf_to_q8 "${name}" "${out_hf}"
  run_eval_both "${name}" "${WORK_DIR}/merged/${name}-Q8_0.gguf"
  mark_sentinel "stage4_${name}" "${method}"
}

if ! has_sentinel "stage4_spectral_merge"; then
  log "=== [Stage 4/5] TIES/DARE-SLERP Spectral Merge ==="
  read -r BEST_A BEST_B < <("${PY}" - "${BENCH_DIR}" <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
def score(name):
    p3, p5 = d / f"{name}_v3.json", d / f"{name}_v5.json"
    if not p3.is_file():
        return (-1.0, -1.0)
    v3 = float(json.loads(p3.read_text(encoding="utf-8")).get("S_sim_mean", 0.0))
    v5 = 0.0
    if p5.is_file():
        j5 = json.loads(p5.read_text(encoding="utf-8"))
        r5 = (j5.get("reports") or [j5])[0]
        v5 = 100.0 * float(r5.get("strict_rate", 0.0))
    return (0.5 * v3 + 0.5 * v5, v3)
ba = max(("orpo_v10", "rlA_r1", "rlA_r2", "rlA_r3"), key=score)
bb = max(("rl_w3_r1", "rlB_r1", "rlB_r2", "rlB_r3"), key=score)
print(f"{ba} {bb}")
PYEOF
  )
  log "[merge-pick] BEST_A=${BEST_A} BEST_B=${BEST_B}"
  HF_A="$(resolve_hf "${BEST_A}")"
  HF_B="$(resolve_hf "${BEST_B}")"
  if [ -f "${HF_A}/config.json" ] && [ -f "${HF_B}/config.json" ]; then
    merge_candidate "spectral_50_50" "${HF_A},${HF_B}" "0.50,0.50" "ties_dare_slerp"
    merge_candidate "spectral_65_35" "${HF_A},${HF_B}" "0.65,0.35" "ties_dare_slerp"
    merge_candidate "spectral_35_65" "${HF_A},${HF_B}" "0.35,0.65" "ties_dare_slerp"
  fi
  if [ -f "${ORPO_HF}/config.json" ] && [ -f "${WORK_DIR}/merged/rlA_r1_hf/config.json" ] && [ -f "${WORK_DIR}/merged/rlA_r2_hf/config.json" ] && [ -f "${WORK_DIR}/merged/rlA_r3_hf/config.json" ]; then
    merge_candidate "traj_soup_A" "${ORPO_HF},${WORK_DIR}/merged/rlA_r1_hf,${WORK_DIR}/merged/rlA_r2_hf,${WORK_DIR}/merged/rlA_r3_hf" "0.20,0.25,0.25,0.30" "delta_linear"
  fi
  if [ -f "${RL_BASE_MODEL}/config.json" ] && [ -f "${WORK_DIR}/merged/rlB_r1_hf/config.json" ] && [ -f "${WORK_DIR}/merged/rlB_r2_hf/config.json" ] && [ -f "${WORK_DIR}/merged/rlB_r3_hf/config.json" ]; then
    merge_candidate "traj_soup_B" "${RL_BASE_MODEL},${WORK_DIR}/merged/rlB_r1_hf,${WORK_DIR}/merged/rlB_r2_hf,${WORK_DIR}/merged/rlB_r3_hf" "0.20,0.25,0.25,0.30" "delta_linear"
  fi
  mark_sentinel "stage4_spectral_merge" "best_A=${BEST_A},best_B=${BEST_B}"
fi

# ----------------------------- Winner Selection -------------------------------
WINNER="$("${PY}" - "${BENCH_DIR}" <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
cands = [
    "rl_w3_r1", "sft_v10", "orpo_v10",
    "rlA_r1", "rlA_r2", "rlA_r3",
    "rlB_r1", "rlB_r2", "rlB_r3",
    "spectral_50_50", "spectral_65_35", "spectral_35_65",
    "traj_soup_A", "traj_soup_B",
]
rows = []
for n in cands:
    p3, p5 = d / f"{n}_v3.json", d / f"{n}_v5.json"
    if not p3.is_file():
        continue
    j3 = json.loads(p3.read_text(encoding="utf-8"))
    v3_s = float(j3.get("S_sim_mean", 0.0))
    v5_strict = v5_goal = v5_cf = v5_hal = None
    if p5.is_file():
        j5 = json.loads(p5.read_text(encoding="utf-8"))
        r5 = (j5.get("reports") or [j5])[0]
        v5_strict = round(100.0 * float(r5.get("strict_rate", 0.0)), 2)
        v5_goal = round(100.0 * float(r5.get("goal_rate", 0.0)), 2)
        v5_cf = round(100.0 * float(r5.get("counterfactual_pair_acc", 0.0)), 2)
        v5_hal = round(100.0 * float(r5.get("hallucination_rate", 0.0)), 2)
    comp = round(0.5 * v3_s + 0.5 * (v5_strict if v5_strict is not None else v3_s), 2)
    rows.append({"name": n, "v3_S_sim": round(v3_s, 2), "v5_strict": v5_strict, "v5_goal": v5_goal, "v5_cf_pairs": v5_cf, "v5_halluc": v5_hal, "composite": comp})
if not rows:
    print("rl_w3_r1")
    sys.exit(0)
win = max(rows, key=lambda r: (r["composite"], r["v3_S_sim"]))
rows.sort(key=lambda r: (r["composite"], r["v3_S_sim"]), reverse=True)
(d / "ablation_v10_summary.json").write_text(json.dumps({"winner": win["name"], "winner_metrics": win, "ranking": rows}, indent=2) + "\n", encoding="utf-8")
print(win["name"])
PYEOF
)"
upload_s3_file "${BENCH_DIR}/ablation_v10_summary.json" "bench/ablation_v10_summary.json"
WIN_HF="$(resolve_hf "${WINNER}")"
log "[winner] ${WINNER} (${WIN_HF})"

# ----------------------------- Stage 5: QAT-LoRA + imatrix 512 + TTC GBNF -----
export_gguf_5quants() {
  local hf_dir="$1" prefix="$2" out_s3_sub="$3"
  local f16="${MODELS_DIR}/${prefix}-F16.gguf"
  local imat="${MODELS_DIR}/${prefix}.imatrix.gguf"
  mkdir -p "${MODELS_DIR}"
  log "[export] ${prefix}: HF -> F16 -> imatrix ${IMAT_CHUNKS} -> 5 quants (Q8_0/Q6_K/Q5_K_M/Q4_K_M/Q4_K_M_sens_Q6K)"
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

if ! has_sentinel "stage5_qat_export_eval"; then
  log "=== [Stage 5/5] QAT-LoRA + imatrix ${IMAT_CHUNKS} 5-quant + Dual v3/v5 + TTC GBNF Best-of-${TTC_K} ==="
  QAT_HF="${WORK_DIR}/merged/${WINNER}_qat_hf"
  if [ ! -f "${QAT_HF}/config.json" ]; then
    if [ -f "${QAT_MOD}" ]; then
      "${PY}" -u "${QAT_MOD}" --demo-report > "${WORK_DIR}/qat_sensitivity_report.json" 2>&1 || true
      upload_s3_file "${WORK_DIR}/qat_sensitivity_report.json" "reports/qat_sensitivity_report.json"
    fi
    rm -rf "${WORK_DIR}/qat_v10"
    "${PY}" -u "${TRAINER}" --phase sft \
      --backbone "${BACKBONE}" --model "${WIN_HF}" \
      --work-dir "${WORK_DIR}/qat_v10" \
      --lora-only --lora-r 32 --lora-alpha 64 \
      --stages stage3_live_living_mind \
      --stage3-data "${SFT_TRAIN}" --train "${ANCHOR_DATA}" \
      --max-steps 80 --sft-lr 2e-6 \
      --qat-mode q4_k --qat-start-frac 0.20 \
      --micro-batch-tokens "${SFT_MB}" --max-seq-len "${MAX_SEQ_LEN}" \
      --loss-balance ema_loss --boost-act-critical \
      2>&1 | tee -a "${PIPELINE_LOG}" || log "[qat-warn] falling back to pre-QAT winner HF"
    if [ -d "${WORK_DIR}/qat_v10/pre_rl_sft" ]; then
      "${PY}" -u - "${WIN_HF}" "${WORK_DIR}/qat_v10/pre_rl_sft" "${QAT_HF}" "${BACKBONE}" <<'PYEOF'
import os, pathlib, sys
sys.path.insert(0, os.path.join(os.environ["WORKSPACE"], "m2x"))
import omega_v7.train_omega_v7 as om
st = om.detect_gpu_strategy(override="auto", backbone=sys.argv[4])
om.merge_adapter_clean(sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), st)
PYEOF
    else
      rm -rf "${QAT_HF}"
      ln -s "${WIN_HF}" "${QAT_HF}"
    fi
  fi

  EXPORT_PREFIX="${MODEL_PREFIX}_${WINNER}_QAT"
  export_gguf_5quants "${QAT_HF}" "${EXPORT_PREFIX}" "models"
  upload_s3_dir "${QAT_HF}" "winner_hf_${WINNER}_QAT"

  Q6_Q="${MODELS_DIR}/${EXPORT_PREFIX}-Q6_K.gguf"
  if [ -s "${Q6_Q}" ]; then
    run_eval_both "${WINNER}_QAT_Q6K" "${Q6_Q}"
  fi
  MIX_Q="${MODELS_DIR}/${EXPORT_PREFIX}-Q4_K_M_sens_Q6K.gguf"
  EVAL_Q="${MIX_Q}"
  [ -s "${EVAL_Q}" ] || EVAL_Q="${MODELS_DIR}/${EXPORT_PREFIX}-Q4_K_M.gguf"
  if [ -s "${EVAL_Q}" ]; then
    run_eval_both "${WINNER}_QAT_Q4KM_sens_Q6K" "${EVAL_Q}"
  fi

  # TTC GBNF Best-of-K constrained decoding eval (v10 P9 93/93 GBNF + fallback dsl/gbnf.py).
  GBNF_FILE="${WORK_DIR}/turn_v10.gbnf"
  "${PY}" -u -c "import pathlib, sys; sys.path.insert(0, '${ROOT}'); from omega_v7.v10_p9_ttc_and_harness import build_m2x_dsl_gbnf; pathlib.Path('${GBNF_FILE}').write_text(build_m2x_dsl_gbnf(), encoding='utf-8')" 2>/dev/null \
    || "${PY}" -u "${ROOT}/dsl/gbnf.py" > "${GBNF_FILE}" 2>/dev/null \
    || log "[gbnf-warn] failed to emit turn_v10.gbnf"
  upload_s3_file "${GBNF_FILE}" "models/turn_v10.gbnf"
  if [ -s "${EVAL_Q}" ] && [ -f "${V10_TTC_EVAL}" ]; then
    log "[ttc-gbnf] Running Best-of-${TTC_K} (temp=${TTC_TEMP}) constrained decoding eval..."
    "${PY}" -u "${V10_TTC_EVAL}" \
      --gguf "${EVAL_Q}" --gbnf "${GBNF_FILE}" \
      --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
      --k "${TTC_K}" --temp "${TTC_TEMP}" \
      --out-json "${BENCH_DIR}/${WINNER}_ttc_gbnf_bo${TTC_K}.json" \
      2>&1 | tee -a "${PIPELINE_LOG}" || log "[ttc-warn] hook exited non-zero"
    upload_s3_file "${BENCH_DIR}/${WINNER}_ttc_gbnf_bo${TTC_K}.json" "bench/${WINNER}_ttc_gbnf_bo${TTC_K}.json"
  elif [ -s "${EVAL_Q}" ] && [ -s "${GBNF_FILE}" ]; then
    printf '{"status":"grammar_exported_only","k":%s,"temp":%s,"gbnf":"%s","gguf":"%s"}\n' \
      "${TTC_K}" "${TTC_TEMP}" "${GBNF_FILE}" "${EVAL_Q}" > "${BENCH_DIR}/${WINNER}_ttc_gbnf_bo${TTC_K}.json"
    upload_s3_file "${BENCH_DIR}/${WINNER}_ttc_gbnf_bo${TTC_K}.json" "bench/${WINNER}_ttc_gbnf_bo${TTC_K}.json"
  fi
  mark_sentinel "stage5_qat_export_eval" "prefix=${EXPORT_PREFIX}"
fi

DONE_MSG="DONE_OMEGA_V10 $(date -u '+%Y-%m-%dT%H:%M:%SZ') winner=${WINNER} tier=${GPU_TIER} full_gc=${FULL_GC} imatrix_chunks=${IMAT_CHUNKS} ttc_k=${TTC_K}"
printf '%s\n' "${DONE_MSG}" > "${WORK_DIR}/DONE"
upload_s3_file "${WORK_DIR}/DONE" "DONE"
log "=== M2X OMEGA v10 COMPLETE! ${DONE_MSG} ==="
