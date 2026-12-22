#!/usr/bin/env bash
set -euo pipefail

# Pick strictly WRITABLE workspace (OVH AI Training runs as non-root uid=42420)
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
export PATH="${WORKSPACE}/.local/bin:${CARGO_HOME}/bin:${PATH}"
cd "${WORKSPACE}"

echo "[bootstrap] uid=$(id -u) workspace=${WORKSPACE} pwd=$(pwd)"
df -h "${WORKSPACE}" || true
for tool in python3 git gcc g++ nvcc cmake curl; do
  echo "  tool ${tool}: $(command -v "${tool}" || echo MISSING)"
done
nvidia-smi || true

# Materialize OVH S3 credentials cleanly (never printed)
if [ -n "${OVH_S3_CREDS_B64:-}" ]; then
  python3 -c 'import base64, os; p=os.path.join(os.environ["WORKSPACE"], ".ovh_s3_creds.json"); open(p,"wb").write(base64.b64decode(os.environ["OVH_S3_CREDS_B64"])); os.chmod(p, 0o600)'
  unset OVH_S3_CREDS_B64
fi

# Ensure boto3 & uv are installed in non-root user site
if ! python3 -c "import boto3" >/dev/null 2>&1; then
  python3 -m pip install -q --user boto3
fi
if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install -q --user uv || true
fi

# Download & extract m2x repo + omega_v7_serialized datasets + llama.cpp source (no git/curl needed!)
python3 - <<'PYEOF'
import json, os, pathlib, shutil, tarfile, urllib.request, boto3
from botocore.config import Config

ws = pathlib.Path(os.environ['WORKSPACE'])
creds = json.loads((ws / '.ovh_s3_creds.json').read_text(encoding='utf-8'))
cfg = Config(signature_version='s3v4', s3={'addressing_style': 'path'}, retries={'max_attempts': 5})
s3 = boto3.client('s3', endpoint_url=creds['endpoint_url'], region_name=creds['region'],
                  aws_access_key_id=creds['access_key'], aws_secret_access_key=creds['secret_key'], config=cfg)
bucket = creds['bucket']

# 1. Repo bundle
repo_arc = ws / 'm2x_repo.tar.gz'
print('[bootstrap] Downloading m2x_repo.tar.gz from S3...', flush=True)
s3.download_file(bucket, 'omega_v7_launch/m2x_repo.tar.gz', str(repo_arc))
m2x_dir = ws / 'm2x'
m2x_dir.mkdir(parents=True, exist_ok=True)
with tarfile.open(repo_arc, 'r:gz') as tf:
    tf.extractall(m2x_dir)
repo_arc.unlink(missing_ok=True)
print(f'[bootstrap] Extracted {m2x_dir}', flush=True)

# 2. Serialized datasets
data_dir = m2x_dir / 'data' / 'omega_v7'
data_dir.mkdir(parents=True, exist_ok=True)
objs = s3.list_objects_v2(Bucket=bucket, Prefix='omega_v7_serialized/').get('Contents', [])
for o in objs:
    key = o['Key']
    fname = key.split('/')[-1]
    if not fname or fname == 'manifest.json':
        continue
    dst = data_dir / fname
    print(f'[bootstrap] Downloading {key} ({o["Size"]/1e6:.2f} MB) -> {dst}', flush=True)
    s3.download_file(bucket, key, str(dst))
    assert dst.stat().st_size == o['Size'], f'Size mismatch {fname}'

# 3. Build train.jsonl (unique union of stage1/2/3 for smoke/anchor/export)
seen = set()
n_train = 0
train_p = data_dir / 'train.jsonl'
with train_p.open('w', encoding='utf-8') as out:
    for fn in ('stage3_live_living_mind.jsonl', 'stage2_cf_pro_human_ttf.jsonl', 'stage1_foundations.jsonl'):
        src = data_dir / fn
        if not src.exists():
            continue
        with src.open('r', encoding='utf-8') as fin:
            for line in fin:
                s = line.strip()
                if not s:
                    continue
                rid = json.loads(s).get('id')
                if rid and rid in seen:
                    continue
                if rid:
                    seen.add(rid)
                out.write(s + '\n')
                n_train += 1
print(f'[bootstrap] Built train.jsonl with {n_train} unique records', flush=True)

# 4. Pre-fetch llama.cpp tarball (no git needed)
llama_dir = ws / 'llama.cpp'
if not llama_dir.exists():
    print('[bootstrap] Fetching llama.cpp source tarball...', flush=True)
    tmp_ll = ws / 'llama_cpp.tar.gz'
    urllib.request.urlretrieve('https://github.com/ggml-org/llama.cpp/archive/refs/heads/master.tar.gz', str(tmp_ll))
    with tarfile.open(tmp_ll, 'r:gz') as tf:
        tf.extractall(ws)
    tmp_ll.unlink(missing_ok=True)
    for cand in ws.glob('llama.cpp-*'):
        if cand.is_dir():
            cand.rename(llama_dir)
            break
    print(f'[bootstrap] Ready llama.cpp at {llama_dir}', flush=True)

# 5. Pre-fetch rustup-init binary directly if cargo missing (no curl/wget needed!)
if shutil.which('cargo') is None and not (pathlib.Path(os.environ['CARGO_HOME']) / 'bin' / 'cargo').exists():
    print('[bootstrap] Fetching rustup-init binary...', flush=True)
    ru_bin = ws / 'rustup-init'
    urllib.request.urlretrieve(
        'https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init',
        str(ru_bin),
    )
    os.chmod(ru_bin, 0o755)
PYEOF

# Install rustup non-interactively under non-root CARGO_HOME/RUSTUP_HOME
if ! command -v cargo >/dev/null 2>&1 && [ -x "${WORKSPACE}/rustup-init" ]; then
  echo "[bootstrap] Installing minimal Rust toolchain..."
  "${WORKSPACE}/rustup-init" -y --profile minimal --no-modify-path
  rm -f "${WORKSPACE}/rustup-init"
fi

# Create venv inheriting container's preinstalled CUDA 12.8 PyTorch 2.7.1!
if [ ! -x "${WORKSPACE}/venv/bin/python" ]; then
  python3 -m venv --system-site-packages "${WORKSPACE}/venv"
fi

cd "${WORKSPACE}/m2x"
chmod +x colab/run_ovh_omega_v7.sh

# Launch full OMEGA v7.1 pipeline (AI Training bills per-minute & auto-stops at 0 EUR/h when this exits)
export OVH_S3_CREDS="${WORKSPACE}/.ovh_s3_creds.json"
export M2X_ROOT="${WORKSPACE}/m2x"
export WORK_DIR="${WORKSPACE}/runs/omega_v7"
export MODELS_DIR="${WORKSPACE}/models/omega_v7"
export VENV_DIR="${WORKSPACE}/venv"
export LLAMA_CPP="${WORKSPACE}/llama.cpp"

exec bash colab/run_ovh_omega_v7.sh \
  --backbone ministral-3-3b \
  --s3-prefix omega_v7_run \
  --max-hours "${MAX_HOURS:-20}" \
  --dev-factual-score "${DEV_FACTUAL_SCORE:-75.0}" \
  --bench-subset all
