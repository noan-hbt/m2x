#!/usr/bin/env bash
# Set up a fresh Ubuntu machine (vast.ai CUDA image) for M2X. Idempotent: re-run safely.
#   bash setup_vast.sh                 # everything
#   SKIP_LLAMA=1 bash setup_vast.sh    # skip the llama.cpp CUDA build
#   M2X_ACCEPT_EULA=1 bash setup_vast.sh   # write eula=true for the Minecraft server (the user accepted Mojang's EULA)
#   K2_GGUF_URL=https://... bash setup_vast.sh   # override the K2 baseline GGUF source (default: Hugging Face)
# Then: source ~/.m2x_env
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
log() { printf '\n=== %s\n' "$*"; }

log "apt packages"
$SUDO apt-get update -qq
$SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential cmake git curl wget tmux pkg-config \
  libssl-dev ca-certificates unzip htop python3 python3-venv >/dev/null

log "Java 21 (Minecraft server)"
if ! java -version 2>&1 | grep -q 'version "2[1-9]'; then
  $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openjdk-21-jre-headless >/dev/null 2>&1 || {
    mkdir -p "$HOME/opt" && cd "$HOME/opt"
    curl -fsSL -o jre21.tar.gz "https://api.adoptium.net/v3/binary/latest/21/ga/linux/x64/jre/hotspot/normal/eclipse"
    tar xzf jre21.tar.gz && rm jre21.tar.gz
    JDIR="$(ls -d "$HOME"/opt/jdk-21*-jre | head -1)"
    $SUDO ln -sf "$JDIR/bin/java" /usr/local/bin/java
    cd "$ROOT"
  }
fi
java -version 2>&1 | head -1

log "Node 22 (mineflayer, dsl/parse.js)"
if ! node -v 2>/dev/null | grep -qE '^v(2[0-9])'; then
  curl -fsSL https://deb.nodesource.com/setup_22.x | $SUDO bash - >/dev/null
  $SUDO apt-get install -y -qq nodejs >/dev/null
fi
node -v
(cd "$ROOT" && npm ci --silent)

log "uv + Rust"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -x "$HOME/.cargo/bin/cargo" ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
cargo --version

log "sim/ (Rust + Python module) and tests"
cd "$ROOT/sim"
[ -d .venv ] || uv venv .venv -p 3.12 -q
uv pip install -q -p .venv maturin httpx
.venv/bin/maturin develop --release -q
.venv/bin/python test_sim.py | tail -1
.venv/bin/python bench.py

log "dsl/ tests"
cd "$ROOT/dsl"
python3 test_golden.py | tail -1
node test_golden.js | tail -1
python3 test_gbnf.py | tail -1

log "Minecraft server 1.21.11 (port 25570, offline)"
mkdir -p "$ROOT/server" && cd "$ROOT/server"
if [ ! -f server.jar ]; then
  URL="$(python3 - <<'EOF'
import json, urllib.request
m = json.load(urllib.request.urlopen("https://piston-meta.mojang.com/mc/game/version_manifest_v2.json"))
v = next(x for x in m["versions"] if x["id"] == "1.21.11")
print(json.load(urllib.request.urlopen(v["url"]))["downloads"]["server"]["url"])
EOF
)"
  curl -fsSL -o server.jar "$URL"
fi
[ -f server.properties ] || cp "$ROOT/server_config/server.properties" .
[ -f ops.json ] || cp "$ROOT/server_config/ops.json" .
if [ "${M2X_ACCEPT_EULA:-0}" = "1" ]; then echo "eula=true" > eula.txt; fi
[ -f eula.txt ] && grep -q true eula.txt || echo "!! EULA not accepted: run with M2X_ACCEPT_EULA=1 (Mojang EULA) before starting the server"

if [ "${SKIP_LLAMA:-0}" != "1" ]; then
  log "llama.cpp (CUDA) -> ~/llama.cpp/build/bin/llama-server"
  if command -v nvcc >/dev/null || [ -x /usr/local/cuda/bin/nvcc ]; then
    export PATH="/usr/local/cuda/bin:$PATH"
    [ -d "$HOME/llama.cpp" ] || git clone -q --depth 1 https://github.com/ggml-org/llama.cpp "$HOME/llama.cpp"
    cd "$HOME/llama.cpp"
    cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release >/dev/null
    cmake --build build --target llama-server -j"$(nproc)" >/dev/null
    ls -la build/bin/llama-server
  else
    echo "!! nvcc not found: pick a vast.ai image with the CUDA toolkit (devel), or set SKIP_LLAMA=1"
  fi
fi

mkdir -p "$HOME/models/compare"
K2="$HOME/models/compare/K2-Horizon-4B-Q4_K_M.gguf"
K2_SHA=07773aed93890d4f5d08b421430000d5c8d73cefc74fbdc32e67d820f23207b2
if [ ! -f "$K2" ]; then
  log "K2 baseline GGUF (Hugging Face IFM/K2-Horizon-3.7B-GGUF)"
  curl -fsSL -o "$K2" "${K2_GGUF_URL:-https://huggingface.co/IFM/K2-Horizon-3.7B-GGUF/resolve/main/K2-Horizon-4B-Q4_K_M.gguf}"
fi
echo "$K2_SHA  $K2" | sha256sum -c --quiet || echo "!! K2 GGUF sha256 mismatch (file differs from the one used for the baseline)"

cat > "$HOME/.m2x_env" <<EOF
export PATH="\$HOME/.local/bin:\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH"
export LLAMA_SERVER="\$HOME/llama.cpp/build/bin/llama-server"
export M2X_MODELS="\$HOME/models"
EOF
log "done. Next: source ~/.m2x_env ; tmux ; read HANDOFF.md"
