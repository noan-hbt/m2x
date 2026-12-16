#!/usr/bin/env bash
# Make an OVH Public Cloud GPU instance (image "Ubuntu 24.04 - NVIDIA - v580") look like a Colab VM, so that
# colab/mini_one.sh runs unchanged: /content -> ~/content, a venv first in PATH (python/pip = torch + CUDA),
# CUDA toolkit (nvcc, for the llama.cpp build), uv, rust (sim). Idempotent.
#   scp m2x.tgz + this file, then: bash ovh_setup.sh && cd /content && tar xzf m2x.tgz
set -euo pipefail
log() { printf '\n=== %s %s\n' "$(date +%T)" "$*"; }
sudo mkdir -p /content && sudo chown "$USER" /content
log "apt"
sudo DEBIAN_FRONTEND=noninteractive apt-get -qq update
sudo DEBIAN_FRONTEND=noninteractive apt-get -qq install -y build-essential cmake git curl tmux python3-venv python3-dev pkg-config libssl-dev >/dev/null
if ! command -v nvcc >/dev/null && [ ! -x /usr/local/cuda/bin/nvcc ]; then
  log "cuda toolkit"
  curl -sLO https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
  sudo dpkg -i cuda-keyring_1.1-1_all.deb >/dev/null && sudo apt-get -qq update
  sudo DEBIAN_FRONTEND=noninteractive apt-get -qq install -y cuda-toolkit-12-8 >/dev/null
fi
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
if [ ! -x /content/venv/bin/python ]; then
  log "venv + torch"
  uv venv -q -p 3.12 /content/venv --seed
  if nvidia-smi --query-gpu=name --format=csv,noheader | grep -qi "V100"; then
    uv pip install -q -p /content/venv/bin/python "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124
  else
    uv pip install -q -p /content/venv/bin/python torch --index-url https://download.pytorch.org/whl/cu128
  fi
  uv pip install -q -p /content/venv/bin/python numpy
fi
grep -q "/content/venv/bin" ~/.bashrc || cat >> ~/.bashrc <<'EOF'
export PATH="/content/venv/bin:/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
EOF
/content/venv/bin/python -c "import torch;print(torch.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).total_memory//2**30, 'GB')"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
log "OVH_SETUP_DONE"
