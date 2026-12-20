#!/usr/bin/env bash
set -euo pipefail

# M2X OMEGA v7.1 — Cloud Data Factory + Full 144-Scenario GPU Baseline on Colab Pro+
# Runs completely on Colab High-RAM VM (51 GB RAM, 8 vCPU, T4/L4 GPU) & syncs to Google Drive.

WORK_DIR="/content/m2x_omega_v7"
DRIVE_OUT="/content/drive/MyDrive/M2X/omega_v7_data"
DRIVE_BACKUP="/content/drive/MyDrive/M2X/ovh_s3_backup"
REPO_URL="https://github.com/noan-hbt/m2x.git"

echo "=== [OMEGA v7.1 COLAB DATAGEN] Starting at $(date -u) ==="
uname -a
nproc
free -h
nvidia-smi || true

mkdir -p "$WORK_DIR"
if [ -f "$WORK_DIR/omega_v7/demo.py" ]; then
  echo "[OK] Using uploaded workspace at $WORK_DIR"
elif [ -d "$WORK_DIR/.git" ]; then
  git -C "$WORK_DIR" fetch origin main
  git -C "$WORK_DIR" reset --hard origin/main
else
  git clone --depth 1 "$REPO_URL" "$WORK_DIR"
fi
cd "$WORK_DIR"

echo "=== [1/6] Installing Node 20+, Rust, maturin & Python deps ==="
if ! command -v node >/dev/null 2>&1 || [ "$(node -v | sed 's/v//' | cut -d. -f1)" -lt 18 ]; then
  curl -fsSL https://deb.nodesource.com/setup_20.x | bash -
  apt-get install -y nodejs >/dev/null
fi
npm ci --no-audit --no-fund >/dev/null 2>&1 || npm install --no-audit --no-fund >/dev/null 2>&1

if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y >/dev/null
  export PATH="$HOME/.cargo/bin:$PATH"
fi
export PATH="$HOME/.cargo/bin:$PATH"

pip install -q --upgrade pip maturin datasets huggingface_hub pyarrow requests

echo "=== [2/6] Building Rust simulator m2x_sim ==="
cd "$WORK_DIR/sim"
maturin build --release -i "$(which python3)"
pip install -q --force-reinstall --no-deps target/wheels/*.whl
cd "$WORK_DIR"
python3 -B omega_v7/demo.py >/dev/null
echo "[OK] Rust m2x_sim + Python + Node JS parity verified!"

mkdir -p "$WORK_DIR/data/omega_v7"
if [ -d "/content/drive/MyDrive" ]; then
  mkdir -p "$DRIVE_OUT"
fi

sync_to_drive() {
  if [ -d "$DRIVE_OUT" ]; then
    echo "[SYNC] Syncing data/omega_v7 -> $DRIVE_OUT ..."
    rsync -ah --exclude='.cache/' --exclude='*.tmp' "$WORK_DIR/data/omega_v7/" "$DRIVE_OUT/" || cp -ru "$WORK_DIR/data/omega_v7/"* "$DRIVE_OUT/" || true
  fi
}

echo "=== [3/6] External 1.21.11 Truth + Exact Arith (24k) + OASST1 (12k) + GSM8K (6k) ==="
python3 -B omega_v7/collect_external_data.py \
  --max-arith 24000 --max-oasst 12000 --max-gsm8k 6000 \
  --out-dir "$WORK_DIR/data/omega_v7/external"
sync_to_drive

echo "=== [4/6] Rust 100% Counterfactual + TTF + 22-62t Compaction (45,000 episodes, ~36M tokens) ==="
CORES=$(nproc)
RUST_WORKERS=$(( CORES > 8 ? 8 : CORES ))
python3 -B omega_v7/datagen_counterfactual_rust.py \
  --workers "$RUST_WORKERS" \
  --episodes 45000 \
  --seed-base 100000 \
  --out-dir "$WORK_DIR/data/omega_v7/rust_cf_45k"
sync_to_drive

echo "=== [5/6] Real Human Pro Minecraft Gameplay (OpenAI VPT 6,000 .jsonl RAM-streamed + HF) ==="
python3 -B omega_v7/collect_pro_human_minecraft.py \
  --out-dir "$WORK_DIR/data/omega_v7/pro_human_cloud" \
  --vpt-limit 6000 \
  --skill-limit 5000 \
  --met-limit 200 \
  --vla-limit 10000 \
  --workers 16 \
  --variants-per-vpt 3
sync_to_drive

echo "=== [6/6] Running Full OMEGA BENCH v2 Sim (144 scenarios, GPU llama-server) on v6 ULTRA-RL ==="
V6_GGUF=$(find "$DRIVE_BACKUP" -name "*v6_ultra_rl*Q5_K_M*.gguf" -o -name "*v5_pro*Q5_K_M*.gguf" 2>/dev/null | head -n 1 || true)
if [ -n "$V6_GGUF" ] && command -v nvidia-smi >/dev/null 2>&1; then
  echo "[GPU BENCH] Found GGUF: $V6_GGUF"
  if [ ! -x "/content/llama.cpp/build/bin/llama-server" ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /content/llama.cpp >/dev/null 2>&1 || true
    cmake -S /content/llama.cpp -B /content/llama.cpp/build -DGGML_CUDA=ON -DLLAMA_CURL=OFF >/dev/null
    cmake --build /content/llama.cpp/build --target llama-server -j"$CORES" >/dev/null
  fi
  /content/llama.cpp/build/bin/llama-server \
    -m "$V6_GGUF" --host 127.0.0.1 --port 8090 \
    -ngl 99 -c 16384 --parallel 4 -ctk q8_0 -ctv q8_0 -fa on --no-webui \
    >/content/llama_server.log 2>&1 &
  LLAMA_PID=$!
  for i in $(seq 1 45); do
    if curl -sf http://127.0.0.1:8090/health >/dev/null; then break; fi
    sleep 1
  done
  mkdir -p "$WORK_DIR/runs/bench_cloud"
  python3 -B bench_omega/run_omega_sim_bench.py \
    --url http://127.0.0.1:8090 --model-name v6_ultra_rl_q5_legacy \
    --pilot legacy --subset all --workers 4 \
    --out-json "$WORK_DIR/runs/bench_cloud/omega_v2_144_legacy.json" \
    --out-md "$WORK_DIR/runs/bench_cloud/omega_v2_144_legacy.md" || true
  python3 -B bench_omega/run_omega_sim_bench.py \
    --url http://127.0.0.1:8090 --model-name v6_ultra_rl_q5_omega \
    --pilot omega --subset all --workers 4 \
    --out-json "$WORK_DIR/runs/bench_cloud/omega_v2_144_omega.json" \
    --out-md "$WORK_DIR/runs/bench_cloud/omega_v2_144_omega.md" || true
  kill "$LLAMA_PID" 2>/dev/null || true
  if [ -d "$DRIVE_OUT" ]; then
    mkdir -p "$DRIVE_OUT/bench_cloud"
    cp -f "$WORK_DIR/runs/bench_cloud/"* "$DRIVE_OUT/bench_cloud/" || true
  fi
fi

echo "=== [DONE] All Colab OMEGA v7.1 Datagen & GPU Bench completed at $(date -u) ==="
date -u > "$WORK_DIR/data/omega_v7/COLAB_DATAGEN_DONE.txt"
sync_to_drive
