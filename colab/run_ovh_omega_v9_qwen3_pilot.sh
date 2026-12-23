#!/usr/bin/env bash
# ==============================================================================
# M2X OMEGA v9 — Matched-Token (8M tok) Backbone Pilot: Qwen3-4B vs Ministral-3-3B
# ==============================================================================
# Controlled A/B comparison on IDENTICAL v9 data, IDENTICAL Pillar 6 SFT config
# (ema_loss + orthogonal_corrective + NEFTune alpha=5.0 + easy_to_hard + WSD),
# and IDENTICAL LoRA r=64 alpha=128 budget capped at PILOT_TOKENS (default 8M).
#
# DO NOT launch without explicit cloud budget approval.
#
# Promotion gate -> writes backbone_pilot_manifest.json:
#   PROMOTE_QWEN3 iff ALL hold on frozen bench_omega_v3 (160x3 paired bootstrap):
#     1. delta_v3_pp (qwen3_pilot - ministral_pilot) >= +3.0 pp
#     2. CI95_low > 0.0
#     3. qwen3_dsl_valid >= 0.99
#   Otherwise verdict = KEEP_MINISTRAL.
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

S3_PREFIX="${S3_PREFIX:-omega_v9_qwen3_pilot}"
LAUNCH_S3_PREFIX="${LAUNCH_S3_PREFIX:-omega_v9_launch}"
PILOT_TOKENS="${PILOT_TOKENS:-8000000}"
GLOBAL_BATCH_TOKENS="${GLOBAL_BATCH_TOKENS:-65536}"
PILOT_MAX_STEPS="${PILOT_MAX_STEPS:-0}"
SFT_LR="${SFT_LR:-1e-4}"
LORA_R="${LORA_R:-64}"
LORA_ALPHA="${LORA_ALPHA:-128}"
NEFTUNE_ALPHA="${NEFTUNE_ALPHA:-5.0}"
SFT_CURRICULUM="${SFT_CURRICULUM:-easy_to_hard}"
MB_TOK="${MB_TOK:-8192}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-4096}"
V3_REPS="${V3_REPS:-3}"
V4_REPS="${V4_REPS:-3}"
PROMOTE_MIN_DELTA_PP="${PROMOTE_MIN_DELTA_PP:-3.0}"

usage() {
  cat <<'EOF'
Usage: bash colab/run_ovh_omega_v9_qwen3_pilot.sh [OPTIONS]
  --pilot-tokens <int>         Matched token budget per backbone (default: 8000000)
  --max-steps <int>            Explicit optimizer step cap (0=PILOT_TOKENS/65536)
  --s3-prefix <prefix>         OVH S3 upload prefix (default: omega_v9_qwen3_pilot)
  --launch-s3-prefix <prefix>  OVH S3 bundle prefix (default: omega_v9_launch)
  --neftune-alpha <float>      NEFTune alpha (default: 5.0)
  --sft-curriculum <balanced|easy_to_hard>
  -h, --help                   Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --pilot-tokens)     PILOT_TOKENS="$2"; shift 2 ;;
    --max-steps)        PILOT_MAX_STEPS="$2"; shift 2 ;;
    --s3-prefix)        S3_PREFIX="$2"; shift 2 ;;
    --launch-s3-prefix) LAUNCH_S3_PREFIX="$2"; shift 2 ;;
    --neftune-alpha)    NEFTUNE_ALPHA="$2"; shift 2 ;;
    --sft-curriculum)   SFT_CURRICULUM="$2"; shift 2 ;;
    -h|--help)          usage; exit 0 ;;
    *) echo "ERROR: Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ "${PILOT_MAX_STEPS}" -le 0 ]; then
  PILOT_MAX_STEPS="$(python3 -c "print(max(1, int(${PILOT_TOKENS}) // int(${GLOBAL_BATCH_TOKENS})))")"
fi

WORK_DIR="${WORKSPACE}/runs/omega_v9_qwen3_pilot"
ROOT="${WORKSPACE}/m2x"
V9_DATA="${WORK_DIR}/v9_data"
LLAMA_CPP="${WORKSPACE}/llama.cpp"
MINISTRAL_DIR="${WORKSPACE}/models/ministral_3b_text"
QWEN3_DIR="${WORKSPACE}/models/qwen3_4b_base"
PIPELINE_LOG="${WORK_DIR}/pipeline_qwen3_pilot.log"
OVH_S3_CREDS="${WORKSPACE}/.ovh_s3_creds.json"
MANIFEST_OUT="${WORK_DIR}/backbone_pilot_manifest.json"

mkdir -p "${WORK_DIR}/bench" "${WORK_DIR}/merged" "${V9_DATA}" "${WORKSPACE}/models"
cd "${WORKSPACE}"

log() {
  local ts msg
  ts="$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  msg="[${ts}] $*"
  printf '%s\n' "${msg}" | tee -a "${PIPELINE_LOG}"
}

log "=== M2X OMEGA v9 BACKBONE PILOT: Qwen3-4B vs Ministral-3-3B (${PILOT_TOKENS} tok, max_steps=${PILOT_MAX_STEPS}) ==="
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
s3 = boto3.client("s3", endpoint_url=creds["endpoint_url"], region_name=creds["region"],
                  aws_access_key_id=creds["access_key"], aws_secret_access_key=creds["secret_key"], config=cfg)

arc = ws / "m2x_repo_v9.tar.gz"
s3.download_file(b, f"{launch_pfx}/m2x_repo.tar.gz", str(arc))
m2x = ws / "m2x"; m2x.mkdir(parents=True, exist_ok=True)
with tarfile.open(arc, "r:gz") as tf: tf.extractall(m2x)
arc.unlink(missing_ok=True)

v9_dir = ws / "runs" / "omega_v9_qwen3_pilot" / "v9_data"
v9_dir.mkdir(parents=True, exist_ok=True)
for fn in ("v9_sft_train.jsonl", "v9_sft_val.jsonl", "v9_anchor.jsonl"):
    s3.download_file(b, f"{launch_pfx}/v9_data/{fn}", str(v9_dir / fn))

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

if ! "${PY}" -c "import m2x_sim" >/dev/null 2>&1; then
  (cd "${ROOT}/sim" && maturin build --release -i "${PY}" && "${PY}" -m pip install -q --force-reinstall target/wheels/m2x_sim-*.whl)
fi

log "=== [0/4] Witness Gates (v3 160/160 + v4 32/32) ==="
"${PY}" -u "${ROOT}/bench_omega_v3/run_omega_v3_sim.py" --families all --reps 1 --witness --pilot omega \
  --out-json "${WORK_DIR}/v3_witness.json" --out-md "${WORK_DIR}/v3_witness.md" >/dev/null
"${PY}" -u "${ROOT}/bench_omega_v4/run_omega_v4_sim.py" --witness \
  --out-json "${WORK_DIR}/v4_witness.json" --out-md "${WORK_DIR}/v4_witness.md" >/dev/null

if [ ! -x "${LLAMA_CPP}/build/bin/llama-server" ]; then
  CC_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' .')"
  cmake -S "${LLAMA_CPP}" -B "${LLAMA_CPP}/build" \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CC_ARCH}" -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
  cmake --build "${LLAMA_CPP}/build" --target llama-server llama-quantize -j "$(nproc)"
fi

if [ ! -f "${MINISTRAL_DIR}/config.json" ]; then
  "${PY}" -u "${ROOT}/sft/extract_text.py" --model "mistralai/Ministral-3-3B-Base-2512" --out "${MINISTRAL_DIR}"
fi
if [ ! -f "${QWEN3_DIR}/config.json" ]; then
  "${PY}" -u -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-4B-Base', local_dir='${QWEN3_DIR}')"
fi

cd "${ROOT}"
S3_SYNC="${ROOT}/colab/ovh_s3_sync.py"
TRAINER="${ROOT}/omega_v7/train_omega_v7.py"
upload_s3_dir() { "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload-dir "$1" "${S3_PREFIX}/$2" 2>&1 | tee -a "${PIPELINE_LOG}" || true; }
upload_s3_file() { "${PY}" "${S3_SYNC}" --creds "${OVH_S3_CREDS}" --upload "$1" "${S3_PREFIX}/$2" 2>&1 | tee -a "${PIPELINE_LOG}" || true; }
trap 'upload_s3_file "${PIPELINE_LOG}" "pipeline_qwen3_pilot.log"' EXIT

run_pilot_arm() {
  local arm="$1" bb="$2" base_dir="$3" port="$4"
  local wd="${WORK_DIR}/${arm}"
  log "=== Arm ${arm}: backbone=${bb}, max_steps=${PILOT_MAX_STEPS}, lr=${SFT_LR}, neftune=${NEFTUNE_ALPHA} ==="
  "${PY}" -u "${TRAINER}" --phase sft \
    --backbone "${bb}" --model "${base_dir}" \
    --work-dir "${wd}" \
    --lora-only --lora-r "${LORA_R}" --lora-alpha "${LORA_ALPHA}" \
    --stages stage3_live_living_mind \
    --stage3-data "${V9_DATA}/v9_sft_train.jsonl" \
    --train "${V9_DATA}/v9_anchor.jsonl" \
    --val-data "${V9_DATA}/v9_sft_val.jsonl" --eval-every-steps 25 \
    --max-steps "${PILOT_MAX_STEPS}" --sft-lr "${SFT_LR}" \
    --no-gc --pack-sequences --fused-ce auto \
    --micro-batch-tokens "${MB_TOK}" --max-seq-len "${MAX_SEQ_LEN}" \
    --loss-balance ema_loss --orthogonal-corrective --corrective-max-ce-share 0.25 \
    --neftune-alpha "${NEFTUNE_ALPHA}" --sft-curriculum "${SFT_CURRICULUM}" \
    --boost-act-critical --lr-schedule wsd --wsd-decay-ratio 0.15 \
    2>&1 | tee -a "${PIPELINE_LOG}"

  upload_s3_file "${wd}/sft/sft_report.json" "${arm}/sft_report.json"
  upload_s3_dir "${wd}/pre_rl_sft" "${arm}/pre_rl_sft"

  local m_hf="${WORK_DIR}/merged/${arm}_hf"
  local f16="${WORK_DIR}/merged/${arm}-F16.gguf"
  local q8="${WORK_DIR}/merged/${arm}-Q8_0.gguf"
  "${PY}" -u - "${base_dir}" "${wd}/pre_rl_sft" "${m_hf}" "${bb}" <<'PYEOF'
import os, pathlib, sys
sys.path.insert(0, os.path.join(os.environ["WORKSPACE"], "m2x"))
import omega_v7.train_omega_v7 as om
st = om.detect_gpu_strategy(override="auto", backbone=sys.argv[4])
om.merge_adapter_clean(sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), st)
PYEOF
  "${PY}" -u "${LLAMA_CPP}/convert_hf_to_gguf.py" "${m_hf}" --outfile "${f16}" --outtype f16
  "${LLAMA_CPP}/build/bin/llama-quantize" "${f16}" "${q8}" Q8_0
  rm -f "${f16}"
  sha256sum "${q8}" > "${q8}.sha256"

  local cmp_args=()
  [ "${arm}" = "qwen3_pilot" ] && [ -f "${WORK_DIR}/bench/ministral_pilot_v3.json" ] && \
    cmp_args+=(--compare-json "${WORK_DIR}/bench/ministral_pilot_v3.json")

  "${PY}" -u "${ROOT}/bench_omega_v3/run_omega_v3_sim.py" \
    --gguf "${arm}=${q8}" --model-name "${arm}" \
    --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
    --pilot omega --families all --workers 8 --reps "${V3_REPS}" --temp 0.0 --port "${port}" \
    "${cmp_args[@]}" \
    --out-json "${WORK_DIR}/bench/${arm}_v3.json" --out-md "${WORK_DIR}/bench/${arm}_v3.md" \
    >"${WORK_DIR}/bench/${arm}_v3.log" 2>&1
  upload_s3_file "${WORK_DIR}/bench/${arm}_v3.json" "bench/${arm}_v3.json"
  upload_s3_file "${WORK_DIR}/bench/${arm}_v3.md" "bench/${arm}_v3.md"

  "${PY}" -u "${ROOT}/bench_omega_v4/run_omega_v4_sim.py" \
    --gguf "${arm}=${q8}" --model-name "${arm}" \
    --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
    --workers 8 --reps "${V4_REPS}" --temp 0.0 --port "$((port + 1))" \
    --out-json "${WORK_DIR}/bench/${arm}_v4.json" --out-md "${WORK_DIR}/bench/${arm}_v4.md" \
    >"${WORK_DIR}/bench/${arm}_v4.log" 2>&1
  upload_s3_file "${WORK_DIR}/bench/${arm}_v4.json" "bench/${arm}_v4.json"
  upload_s3_file "${WORK_DIR}/bench/${arm}_v4.md" "bench/${arm}_v4.md"
}

log "=== [1/4] Control Arm: ministral-3-3b ==="
run_pilot_arm "ministral_pilot" "ministral-3-3b" "${MINISTRAL_DIR}" 8093

log "=== [2/4] Challenger Arm: qwen3-4b ==="
run_pilot_arm "qwen3_pilot" "qwen3-4b" "${QWEN3_DIR}" 8095

log "=== [3/4] Promotion Gate -> backbone_pilot_manifest.json ==="
"${PY}" -u - "${WORK_DIR}" "${PILOT_TOKENS}" "${PILOT_MAX_STEPS}" "${PROMOTE_MIN_DELTA_PP}" "${MANIFEST_OUT}" <<'PYEOF'
import json, pathlib, sys
wd = pathlib.Path(sys.argv[1])
pilot_toks = int(sys.argv[2])
max_steps = int(sys.argv[3])
min_delta = float(sys.argv[4])
out_path = pathlib.Path(sys.argv[5])

def load_json(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}

m_sft = load_json(wd / "ministral_pilot" / "sft" / "sft_report.json")
q_sft = load_json(wd / "qwen3_pilot" / "sft" / "sft_report.json")
m_v3 = load_json(wd / "bench" / "ministral_pilot_v3.json")
q_v3 = load_json(wd / "bench" / "qwen3_pilot_v3.json")
m_v4 = load_json(wd / "bench" / "ministral_pilot_v4.json")
q_v4 = load_json(wd / "bench" / "qwen3_pilot_v4.json")

m_score = float(m_v3.get("S_sim_mean", 0.0))
q_score = float(q_v3.get("S_sim_mean", 0.0))
delta_pp = round(q_score - m_score, 4)

cmp_blk = q_v3.get("comparison") or {}
ci95 = cmp_blk.get("ci95_delta_pp") or cmp_blk.get("ci95") or [None, None]
ci95_low = float(ci95[0]) if isinstance(ci95, list) and len(ci95) >= 1 and ci95[0] is not None else 0.0

q_dsl_raw = float(q_v3.get("dsl_valid_rate", q_v3.get("dsl_valid_pct", 0.0)))
q_dsl = q_dsl_raw / 100.0 if q_dsl_raw > 1.0 else q_dsl_raw

promote_qwen3 = (delta_pp >= min_delta) and (ci95_low > 0.0) and (q_dsl >= 0.99)
verdict = "PROMOTE_QWEN3" if promote_qwen3 else "KEEP_MINISTRAL"

def stage0(rep):
    st = rep.get("stages") or []
    return st[0] if st else {}

manifest = {
    "schema_version": "omega_v9_backbone_pilot_v1",
    "matched_token_budget": pilot_toks,
    "max_steps": max_steps,
    "promotion_gate": {
        "min_delta_v3_pp": min_delta,
        "require_ci95_low_gt_0": True,
        "min_qwen3_dsl_valid": 0.99,
    },
    "arms": {
        "ministral_pilot": {
            "backbone": "ministral-3-3b",
            "seen_tokens": stage0(m_sft).get("seen_tokens", 0),
            "final_raw_ce": stage0(m_sft).get("raw_ce_mean"),
            "v3_S_sim_mean": m_score,
            "v3_groundedness": m_v3.get("state_groundedness"),
            "v3_F13_recovery": m_v3.get("F13_recovery_rate"),
            "v4_S_sim_mean": m_v4.get("S_sim_mean"),
        },
        "qwen3_pilot": {
            "backbone": "qwen3-4b",
            "seen_tokens": stage0(q_sft).get("seen_tokens", 0),
            "final_raw_ce": stage0(q_sft).get("raw_ce_mean"),
            "v3_S_sim_mean": q_score,
            "v3_groundedness": q_v3.get("state_groundedness"),
            "v3_F13_recovery": q_v3.get("F13_recovery_rate"),
            "v3_dsl_valid_rate": round(q_dsl, 6),
            "v4_S_sim_mean": q_v4.get("S_sim_mean"),
        },
    },
    "delta_v3_pp": delta_pp,
    "ci95_delta_pp": ci95,
    "ci95_low": ci95_low,
    "promote_qwen3": promote_qwen3,
    "verdict": verdict,
}
out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(json.dumps(manifest, indent=2))
PYEOF

upload_s3_file "${MANIFEST_OUT}" "backbone_pilot_manifest.json"
printf 'DONE_OMEGA_V9_QWEN3_PILOT %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" > "${WORK_DIR}/DONE"
upload_s3_file "${WORK_DIR}/DONE" "DONE"
log "=== [4/4] BACKBONE PILOT COMPLETE -> ${MANIFEST_OUT} ==="
