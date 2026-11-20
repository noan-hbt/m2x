#!/usr/bin/env bash
# MoE candidates vs K2 on the M2X bench (prompted, typed GBNF), on a Colab GPU VM.
# Driven from the PC with the Colab CLI (see colab/README_cli.md):
#   upload m2x.tgz -> /content/m2x.tgz, then: nohup bash /content/m2x/colab/moe_bench.sh > /content/moe.log 2>&1 &
# Results: /content/m2x/results/bench_<tag>.txt|jsonl, /content/m2x/results/<tag>_speed.md
# Quality is comparable across models (same GPU); speed must be re-measured on the RTX 4070 (8 GB target).
set -uo pipefail
ROOT=/content/m2x; cd $ROOT
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
log() { printf '\n=== %s %s\n' "$(date +%T)" "$*"; }

if [ ! -x sim/.venv/bin/python ]; then
  log "uv + rust + sim"
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  [ -x "$HOME/.cargo/bin/cargo" ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  (cd sim && uv venv .venv -p 3.12 -q && uv pip install -q -p .venv maturin httpx && .venv/bin/maturin develop --release -q)
fi
if [ ! -x /content/llama.cpp/build/bin/llama-server ]; then
  log "llama.cpp CUDA build"
  [ -d /content/llama.cpp ] || git clone -q --depth 1 https://github.com/ggml-org/llama.cpp /content/llama.cpp
  (cd /content/llama.cpp && cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF >/dev/null \
    && cmake --build build --target llama-server llama-bench -j"$(nproc)" >/dev/null)
fi
L=/content/llama.cpp/build/bin; M=/content/models; mkdir -p $M results
log "llama.cpp $(cd /content/llama.cpp && git rev-parse --short HEAD)"

run() { tag=$1; url=$2; f=$M/$(basename "$url")
  [ -f results/bench_${tag}.txt ] && { log "skip $tag (done)"; return; }
  log "download $tag"; [ -f "$f" ] || curl -fsSL -o "$f" "$url" || { log "FAIL download $tag"; return; }
  $L/llama-bench -m "$f" -ngl 99 -fa 1 -p 512 -n 128 -r 2 -o md > results/${tag}_speed.md 2>&1
  $L/llama-server -m "$f" --host 127.0.0.1 --port 8090 -ngl 99 -fa on -c 16384 -np 1 --jinja \
    --reasoning-format deepseek --reasoning off --spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 16 \
    > results/${tag}_server.log 2>&1 &
  pid=$!; ok=0
  for i in $(seq 100); do curl -s -m 2 http://127.0.0.1:8090/health | grep -q ok && { ok=1; break; }; kill -0 $pid 2>/dev/null || break; sleep 3; done
  if [ $ok = 1 ]; then
    log "bench $tag"
    sim/.venv/bin/python bench/run.py --brain llama --suites tasks,reflex,pro --judge no --tag $tag > results/${tag}_run.log 2>&1
    head -8 results/bench_${tag}.txt
  else log "FAIL server $tag"; tail -5 results/${tag}_server.log; fi
  kill $pid 2>/dev/null; wait $pid 2>/dev/null; rm -f "$f"
}
HF=https://huggingface.co
run k2_l4            $HF/IFM/K2-Horizon-3.7B-GGUF/resolve/main/K2-Horizon-4B-Q4_K_M.gguf
run lfm25_8b         $HF/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/main/LFM2.5-8B-A1B-Q4_K_M.gguf
run lfm25_hermes     $HF/DuoNeural/LFM2.5-8B-A1B-Hermes-Agentic-Coder-Abliterated-v3-GGUF/resolve/main/LFM2.5-8B-A1B-Hermes-Agentic-Coder-Abliterated-v3-Q4_K_M.gguf
run granite4_tiny    $HF/ibm-granite/granite-4.0-h-tiny-GGUF/resolve/main/granite-4.0-h-tiny-Q4_K_M.gguf
run olala_mini       $HF/OVHaiLLM/Olala-v1.0-mini-7A1B-GGUF/resolve/main/Olala-v1.0-mini-7A1B-q5_k_m.gguf
run ling3_tiny       $HF/bartowski/Ling-3.0-tiny-GGUF/resolve/main/Ling-3.0-tiny-Q4_K_M.gguf
run moonbeam         $HF/tablinum/Moon-Beam-8B-A1B-GGUF-Preview/resolve/main/Moon-Beam-8B-A1B-Q4_K_M.gguf
run ling_mini2_iq3   $HF/bartowski/inclusionAI_Ling-mini-2.0-GGUF/resolve/main/inclusionAI_Ling-mini-2.0-IQ3_M.gguf
log MOE_DONE
