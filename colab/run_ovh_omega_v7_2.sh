#!/usr/bin/env bash
# ==============================================================================
# M2X OMEGA v7.2 — Targeted Diagnostic Cure, Batched DPO & 3-Way Ablation
# ==============================================================================
# Starts directly from S3 `omega_v7_h100/sft/stage2_cf_pro_human_ttf/latest/`
# (saves ~2h!), generates 12k fresh Rust CF + 2.4k targeted F04/F03/F09/F01
# cure episodes on 28 vCPU, runs gentle continuation SFT (no 7.98x overfit!) +
# batched DPO (~7 min!), ablates stage2 vs sft_v72 vs dpo_v72 on full
# OMEGA BENCH v2 Sim (144 scen each), exports full GGUF suite (incl. Q4_K_M_io6)
# of the winning checkpoint, syncs to S3 `omega_v7_2_h100/`, and exits cleanly.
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

S3_PREFIX="${S3_PREFIX:-omega_v7_2_h100}"
BASE_S3_STAGE2="${BASE_S3_STAGE2:-omega_v7_h100/sft/stage2_cf_pro_human_ttf/latest}"
WORK_DIR="${WORKSPACE}/runs/omega_v7_2"
MODELS_DIR="${WORKSPACE}/models/omega_v7_2"
ROOT="${WORKSPACE}/m2x"
DATA_DIR="${ROOT}/data/omega_v7"
LLAMA_CPP="${WORKSPACE}/llama.cpp"
BASE_TEXT_MODEL="${WORKSPACE}/models/ministral_3b_text"
PIPELINE_LOG="${WORK_DIR}/pipeline_v72.log"
OVH_S3_CREDS="${WORKSPACE}/.ovh_s3_creds.json"
MODEL_PREFIX="m2x_omega_v7_2"

mkdir -p "${WORK_DIR}" "${MODELS_DIR}" "${DATA_DIR}" "${WORKSPACE}/runs"
cd "${WORKSPACE}"

log() {
  local ts msg
  ts="$(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  msg="[${ts}] $*"
  printf '%s\n' "${msg}" | tee -a "${PIPELINE_LOG}"
}

log "=== M2X OMEGA v7.2 BOOTSTRAP (uid=$(id -u), ws=${WORKSPACE}, s3=${S3_PREFIX}) ==="
nvidia-smi || true

if [ -n "${OVH_S3_CREDS_B64:-}" ]; then
  python3 -c 'import base64, os; p=os.path.join(os.environ["WORKSPACE"], ".ovh_s3_creds.json"); open(p,"wb").write(base64.b64decode(os.environ["OVH_S3_CREDS_B64"])); os.chmod(p, 0o600)'
  unset OVH_S3_CREDS_B64
fi

python3 -c 'import boto3' >/dev/null 2>&1 || python3 -m pip install -q --user boto3

# Fetch repo bundle, serialized v7.1 datasets, stage2 LoRA adapter, llama.cpp & rustup-init
python3 - <<'PYEOF'
import json, os, pathlib, shutil, tarfile, urllib.request, boto3
from botocore.config import Config

ws = pathlib.Path(os.environ["WORKSPACE"])
creds = json.loads((ws / ".ovh_s3_creds.json").read_text(encoding="utf-8"))
cfg = Config(signature_version="s3v4", s3={"addressing_style": "path"}, retries={"max_attempts": 5})
s3 = boto3.client("s3", endpoint_url=creds["endpoint_url"], region_name=creds["region"],
                  aws_access_key_id=creds["access_key"], aws_secret_access_key=creds["secret_key"], config=cfg)
b = creds["bucket"]

# 1. Repo bundle (v7.2)
arc = ws / "m2x_repo_v72.tar.gz"
print("[fetch] omega_v7_2_launch/m2x_repo.tar.gz", flush=True)
s3.download_file(b, "omega_v7_2_launch/m2x_repo.tar.gz", str(arc))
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

# Build train.jsonl (for anchor / export fallback)
seen = set()
with (data_dir / "train.jsonl").open("w", encoding="utf-8") as out:
    for fn in ("stage2_cf_pro_human_ttf.jsonl", "stage1_foundations.jsonl", "stage3_live_living_mind.jsonl"):
        src = data_dir / fn
        if not src.exists():
            continue
        with src.open("r", encoding="utf-8") as fin:
            for line in fin:
                s = line.strip()
                if not s:
                    continue
                rid = json.loads(s).get("id")
                if rid and rid in seen:
                    continue
                if rid:
                    seen.add(rid)
                out.write(s + "\n")

# 3. Base stage2 adapter (from v7.1 H100!)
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

# Install uv + packages (reusing preinstalled CUDA torch 2.7.1)
"${PY}" -m pip install -q uv
PRE_TORCH="$("${PY}" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__.split("+")[0])')"
printf 'torch==%s\n' "${PRE_TORCH}" > "${WORKSPACE}/pip_constraints.txt"
uv pip install -q -p "${PY}" -c "${WORKSPACE}/pip_constraints.txt" \
  "transformers>=4.51" peft accelerate safetensors sentencepiece protobuf \
  mistral-common huggingface_hub gguf httpx maturin boto3 numpy cmake ninja

# Install Node? Check node availability for dsl/parse.js check!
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
log "[setup] node=$(command -v node || echo MISSING) ($(node -v 2>/dev/null || true))"

# Compile Rust m2x_sim
if ! "${PY}" -c "import m2x_sim" >/dev/null 2>&1; then
  log "[setup] Compiling Rust m2x_sim..."
  (cd "${ROOT}/sim" && maturin build --release -i "${PY}" && "${PY}" -m pip install -q --force-reinstall target/wheels/m2x_sim-*.whl)
fi

# Build llama.cpp CUDA sm_90
if [ ! -x "${LLAMA_CPP}/build/bin/llama-server" ]; then
  CC_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' .')"
  log "[setup] Building llama.cpp CUDA (sm_${CC_ARCH})..."
  cmake -S "${LLAMA_CPP}" -B "${LLAMA_CPP}/build" \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CC_ARCH}" -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
  cmake --build "${LLAMA_CPP}/build" --target llama-server llama-quantize llama-imatrix -j "$(nproc)"
fi

# Extract text-only Ministral-3-3B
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

# Upload log on exit (even on failure)
trap 'upload_s3_file "${PIPELINE_LOG}" "pipeline_v72.log"' EXIT

# 0. Fast PyTorch batched-DPO parity & milestone-parser preflight (<2s, fail fast!)
log "=== [0/6] Preflight: batched DPO parity & unit assertions ==="
"${PY}" -u - <<'PYEOF'
import os, sys, torch, torch.nn as nn
sys.path.insert(0, os.path.join(os.environ["WORKSPACE"], "m2x"))
import omega_v7.train_omega_v7 as om

class TinyCausalLM(nn.Module):
    def __init__(self, vocab=32, dim=16):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.head = nn.Linear(dim, vocab, bias=False)
    def forward(self, input_ids, attention_mask=None, use_cache=False):
        x = self.emb(input_ids)
        h = torch.cumsum(x, dim=1) / torch.arange(1, x.shape[1]+1, device=x.device).view(1, -1, 1)
        return type("Out", (), {"logits": self.head(torch.tanh(self.proj(h)))})()

torch.manual_seed(7)
m = TinyCausalLM()
seqs = [[1,5,6,7,10,11], [1,2,3,4,5,8,9,12,13,14], [1,6,9,15], [1,4,7,8,2,19,20,21]]
plens = [4, 5, 2, 4]
dev = torch.device("cpu")
single = torch.stack([om._completion_token_lps(m, torch.tensor([s]), pl).sum() for s, pl in zip(seqs, plens)])
bsums, bcnts = om._batched_completion_lp_stats(m, seqs, plens, 0, dev)
assert torch.allclose(bsums, single, atol=1e-5, rtol=1e-5), (bsums, single)
assert bcnts.tolist() == [2.0, 5.0, 2.0, 4.0], bcnts
m.zero_grad()
rc = torch.tensor([-3.0, -5.0]); rr = torch.tensor([-3.2, -4.8])
ls_tot = 0.0
for i in range(2):
    l, _ = om.compute_dpo_loss_torch(
        om._completion_token_lps(m, torch.tensor([seqs[i]]), plens[i]),
        om._completion_token_lps(m, torch.tensor([seqs[i+2]]), plens[i+2]),
        rc[i], rr[i], beta=0.1,
    )
    (l / 2.0).backward()
    ls_tot += float(l.detach().item())
gs = {k: p.grad.detach().clone() for k, p in m.named_parameters()}
m.zero_grad()
bs, _ = om._batched_completion_lp_stats(m, seqs, plens, 0, dev)
vec_l = -torch.nn.functional.logsigmoid(0.1 * ((bs[:2] - rc) - (bs[2:] - rr)))
(vec_l.sum() / 2.0).backward()
assert abs(float(vec_l.sum().item()) - ls_tot) < 1e-5
for k, p in m.named_parameters():
    assert torch.allclose(p.grad, gs[k], atol=1e-5, rtol=1e-5), k
es, ec = om._batched_completion_lp_stats(m, [[1,2,3], [1,2,3,4]], [3, 2], 0, dev)
assert ec.tolist() == [0.0, 2.0] and float(es[0].item()) == 0.0
print("[preflight] BATCHED_DPO_PARITY_OK", flush=True)
PYEOF

# 1. Generate 12,000 fresh targeted Rust CF episodes (disjoint seeds 320000..369999)
RUST_CF_DIR="${WORK_DIR}/rust_cf_v72"
log "=== [1/6] Generating 12,000 targeted Rust CF episodes (workers=$(nproc)) ==="
"${PY}" -u "${ROOT}/omega_v7/datagen_counterfactual_rust.py" \
  --episodes 12000 \
  --workers "$(nproc)" \
  --seed-base 320000 \
  --family-weights "G1=0.18,G2=0.12,G3=0.05,G4=0.25,G5=0.35,G6=0.05" \
  --out-dir "${RUST_CF_DIR}" 2>&1 | tee -a "${PIPELINE_LOG}"

# 2. Build targeted cure episodes + balanced v72_stage3.jsonl & v72_dpo_pairs.jsonl
V72_DATA="${WORK_DIR}/v72_data"
log "=== [2/6] Building v7.2 targeted SFT + DPO datasets ==="
"${PY}" -u "${ROOT}/omega_v7/build_v72_targeted.py" \
  --data-dir "${DATA_DIR}" \
  --rust-cf-dir "${RUST_CF_DIR}" \
  --out-dir "${V72_DATA}" \
  --seed-base 370000 \
  --n-bp 1600 --n-arith 500 --n-spoof 500 --n-death 500 \
  --n-lm-replay 4000 --n-stage2-replay 8000 --max-live-repeat 2 \
  --dpo-existing-sample 5600 2>&1 | tee -a "${PIPELINE_LOG}"
upload_s3_file "${V72_DATA}/v72_build_report.json" "v72_build_report.json"

# 3. Gentle SFT continuation from stage2_cf_pro_human_ttf (NO 7.98x upsampling!)
log "=== [3/6] SFT continuation from stage2 (lr=3e-5, stage3_live_living_mind only) ==="
"${PY}" -u "${TRAINER}" --phase sft \
  --backbone ministral-3-3b \
  --model "${BASE_TEXT_MODEL}" \
  --work-dir "${WORK_DIR}/sft_v72" \
  --init-lora "${WORKSPACE}/base_stage2_lora" \
  --stages stage3_live_living_mind \
  --sft-lr 3e-5 \
  --train "${DATA_DIR}/train.jsonl" \
  --stage3-data "${V72_DATA}/v72_stage3.jsonl" 2>&1 | tee -a "${PIPELINE_LOG}"
upload_s3_dir "${WORK_DIR}/sft_v72/pre_rl_sft" "sft_v72/pre_rl_sft"
upload_s3_file "${WORK_DIR}/sft_v72/sft/sft_report.json" "sft_v72/sft_report.json"

# 4. Batched DPO (gentle lr=2e-6, beta=0.2, ~6-8 min on H100!)
log "=== [4/6] Batched DPO from sft_v72 (lr=2e-6, beta=0.2, bs_pairs=8, ref_bs=32) ==="
"${PY}" -u "${TRAINER}" --phase dpo \
  --backbone ministral-3-3b \
  --model "${BASE_TEXT_MODEL}" \
  --work-dir "${WORK_DIR}/dpo_v72" \
  --init-lora "${WORK_DIR}/sft_v72/pre_rl_sft" \
  --dpo-data "${V72_DATA}/v72_dpo_pairs.jsonl" \
  --anchor-data "${DATA_DIR}/train.jsonl" \
  --dpo-lr 2e-6 \
  --dpo-beta 0.2 \
  --dpo-grad-accum 8 \
  --dpo-batch-pairs 8 \
  --dpo-ref-batch-pairs 32 2>&1 | tee -a "${PIPELINE_LOG}"
upload_s3_dir "${WORK_DIR}/dpo_v72/dpo/latest" "dpo_v72/latest"
upload_s3_file "${WORK_DIR}/dpo_v72/dpo/dpo_report.json" "dpo_v72/dpo_report.json"

# 5. Scientific 3-way Q8_0 ablation on full OMEGA BENCH v2 Sim (144 scen each!)
log "=== [5/6] 3-Way Q8_0 Ablation: stage2_base vs sft_v72 vs dpo_v72 ==="
ABL_DIR="${WORK_DIR}/ablation"
mkdir -p "${ABL_DIR}"

merge_and_eval_q8() {
  local name="$1"
  local lora_dir="$2"
  local m_hf="${ABL_DIR}/${name}_hf"
  local f16="${ABL_DIR}/${name}-F16.gguf"
  local q8="${ABL_DIR}/${name}-Q8_0.gguf"
  log "[ablation] Merging ${name} (${lora_dir})..."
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
  log "[ablation] Evaluating ${name} on full 144 OMEGA BENCH v2 Sim..."
  CUDA_VISIBLE_DEVICES=0 "${PY}" -u "${ROOT}/bench_omega/run_omega_sim_bench.py" \
    --gguf "${name}=${q8}" \
    --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
    --pilot omega --subset all --workers 6 --reps 1 --temp 0.0 --port 8092 \
    --out-json "${ABL_DIR}/${name}_bench.json" \
    --out-md "${ABL_DIR}/${name}_bench.md" 2>&1 | tee -a "${PIPELINE_LOG}"
}

merge_and_eval_q8 "stage2_base" "${WORKSPACE}/base_stage2_lora"
merge_and_eval_q8 "sft_v72" "${WORK_DIR}/sft_v72/pre_rl_sft"
merge_and_eval_q8 "dpo_v72" "${WORK_DIR}/dpo_v72/dpo/latest"

# Select winner & export full GGUF suite (incl. Q4_K_M_io6!)
WINNER="$(${PY} - "${ABL_DIR}" <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
best_name, best_score = "dpo_v72", -1.0
summary = []
for name in ("stage2_base", "sft_v72", "dpo_v72"):
    p = d / f"{name}_bench.json"
    j = json.loads(p.read_text(encoding="utf-8"))
    r = j["reports"][0]
    sc = float(r["S_sim"])
    summary.append({"name": name, "S_sim": sc, "S_sim_mirror36": r["S_sim_mirror36"], "goal_pct": r["goal_pct"], "F04": r["families"]["F04_forest_build"]["strict_pct"]})
    if sc > best_score:
        best_name, best_score = name, sc
(d / "ablation_summary.json").write_text(json.dumps({"winner": best_name, "best_S_sim": best_score, "candidates": summary}, indent=2) + "\n", encoding="utf-8")
print(best_name)
PYEOF
)"
log "=== [6/6] WINNER=${WINNER}! Exporting full GGUF suite + final bench ==="
upload_s3_file "${ABL_DIR}/ablation_summary.json" "ablation/ablation_summary.json"
for name in stage2_base sft_v72 dpo_v72; do
  [ -f "${ABL_DIR}/${name}_bench.json" ] && upload_s3_file "${ABL_DIR}/${name}_bench.json" "ablation/${name}_bench.json" || true
  [ -f "${ABL_DIR}/${name}_bench.md" ] && upload_s3_file "${ABL_DIR}/${name}_bench.md" "ablation/${name}_bench.md" || true
done

WINNER_HF="${ABL_DIR}/${WINNER}_hf"
"${PY}" -u "${TRAINER}" --phase export \
  --backbone ministral-3-3b \
  --model "${BASE_TEXT_MODEL}" \
  --merged-dir "${WINNER_HF}" \
  --work-dir "${WORK_DIR}/export_winner" \
  --llama-cpp-dir "${LLAMA_CPP}" \
  --out-models-dir "${MODELS_DIR}" \
  --model-prefix "${MODEL_PREFIX}" \
  --calibration-txt "${DATA_DIR}/imatrix_calibration_512.txt" 2>&1 | tee -a "${PIPELINE_LOG}"

for q in Q8_0 Q5_K_M Q4_K_M_io6 Q4_K_M; do
  gf="${MODELS_DIR}/${MODEL_PREFIX}-${q}.gguf"
  if [ -f "${gf}" ]; then
    upload_s3_file "${gf}" "models/$(basename "${gf}")"
    [ -f "${gf}.sha256" ] && upload_s3_file "${gf}.sha256" "models/$(basename "${gf}").sha256" || true
  fi
done
[ -f "${MODELS_DIR}/${MODEL_PREFIX}_export_manifest.json" ] && \
  upload_s3_file "${MODELS_DIR}/${MODEL_PREFIX}_export_manifest.json" "models/${MODEL_PREFIX}_export_manifest.json" || true

BENCH_DIR="${WORK_DIR}/bench_omega"
mkdir -p "${BENCH_DIR}"
CUDA_VISIBLE_DEVICES=0 "${PY}" -u "${ROOT}/bench_omega/run_omega_sim_bench.py" \
  --gguf "${MODEL_PREFIX}_Q8_0=${MODELS_DIR}/${MODEL_PREFIX}-Q8_0.gguf" \
  --gguf "${MODEL_PREFIX}_Q5_K_M=${MODELS_DIR}/${MODEL_PREFIX}-Q5_K_M.gguf" \
  --gguf "${MODEL_PREFIX}_Q4_K_M_io6=${MODELS_DIR}/${MODEL_PREFIX}-Q4_K_M_io6.gguf" \
  --gguf "${MODEL_PREFIX}_Q4_K_M=${MODELS_DIR}/${MODEL_PREFIX}-Q4_K_M.gguf" \
  --llama-server "${LLAMA_CPP}/build/bin/llama-server" \
  --pilot omega --subset all --workers 6 --reps 1 --temp 0.0 --port 8092 \
  --out-json "${BENCH_DIR}/omega_v2_sim_all_quants.json" \
  --out-md "${BENCH_DIR}/omega_v2_sim_all_quants.md" 2>&1 | tee -a "${PIPELINE_LOG}"
upload_s3_dir "${BENCH_DIR}" "bench_omega"

printf 'DONE_OMEGA_V7_2 %s winner=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "${WINNER}" > "${WORK_DIR}/DONE"
upload_s3_file "${WORK_DIR}/DONE" "DONE"
log "=== M2X OMEGA v7.2 COMPLETE! WINNER=${WINNER} ==="
