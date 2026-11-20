#!/usr/bin/env bash
# Mini-SFT A/B of the Large base candidates: K2-Horizon-3.7B vs Granite-4.0-H-Tiny vs Ling-3.0-tiny, same data
# (data/sft/mini: 11.5k samples, ~6M tokens), same LoRA recipe, then merge -> GGUF Q4_K_M -> M2X bench (m2x brain).
# Colab A100, driven from the PC with the Colab CLI:
#   upload m2x.tgz -> /content/m2x.tgz, tar xzf, then: nohup bash /content/m2x/colab/mini_sft.sh > /content/mini.log 2>&1 &
# Per model: runs/mini_<tag>/log.jsonl (val_lm, val_bpc), runs/mini_<tag>/lora, results/bench_mini_<tag>.txt
# ONLY="ling" bash colab/mini_sft.sh  -> one model (rerun after a fix); finished steps are skipped.
set -uo pipefail
ROOT=/content/m2x; cd $ROOT
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH" HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false
log() { printf '\n=== %s %s\n' "$(date +%T)" "$*"; }
L=/content/llama.cpp; M=/content/models; mkdir -p $M results runs

# ---------------------------------------------------------------- setup
if [ ! -f /content/.py_ok ]; then
  log "python deps"
  pip install -q "transformers==5.23.0" "peft==0.21.3" accelerate safetensors einops fla-core sentencepiece liger-kernel \
    && touch /content/.py_ok
  python -c "import torch,transformers,peft;print(torch.__version__,transformers.__version__,peft.__version__,torch.cuda.get_device_name())"
fi
pip uninstall -y -q torchao 2>/dev/null     # Colab's torchao 0.10 breaks peft's import ("only versions above 0.16.0")
# Ling-3's remote code targets transformers 4.5x (is_torch_fx_available, rope "default"...): own venv on top of the
# system packages (torch, fla-core = kernels only: the full flash-linear-attention package imports transformers 5
# model classes), with transformers 4.57 / peft 0.18 shadowing the 5.x ones.
if [ ! -x /content/venv_ling/bin/python ]; then
  log "Ling venv (transformers 4.57)"
  uv venv -q --system-site-packages -p "$(which python3)" /content/venv_ling     && uv pip install -q -p /content/venv_ling/bin/python "transformers>=4.57,<4.58" "peft>=0.17,<0.19"
  /content/venv_ling/bin/python -c "import transformers,peft;print('ling venv',transformers.__version__,peft.__version__)"
fi
# Mamba kernels for Granite (torch fallback is slow): prebuilt wheel if one matches, else source build; in background.
if [ ! -f /content/.mamba_tried ]; then
  touch /content/.mamba_tried
  (pip install -q causal-conv1d mamba-ssm --no-build-isolation > /content/mamba_pip.log 2>&1; echo "exit $?" >> /content/mamba_pip.log) &
  MAMBA_PID=$!
else MAMBA_PID=; fi
if [ ! -x sim/.venv/bin/python ]; then
  log "uv + rust + sim"
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  [ -x "$HOME/.cargo/bin/cargo" ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  (cd sim && uv venv .venv -p 3.12 -q && uv pip install -q -p .venv maturin httpx && .venv/bin/maturin develop --release -q)
fi
# llama.cpp is only needed for GGUF + bench: build it in the background while the first model trains.
build_llama() {
  [ -d $L ] || git clone -q --depth 1 https://github.com/ggml-org/llama.cpp $L
  cd $L && cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF      -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF >/dev/null     && cmake --build build --target llama-server llama-quantize -j"$(nproc)" >/dev/null
}
LLAMA_PID=
if [ ! -x $L/build/bin/llama-server ] && ! pgrep -f "cmake --build" >/dev/null; then
  log "llama.cpp CUDA build (background)"
  (build_llama > /content/llama_build.log 2>&1; echo "exit $?" >> /content/llama_build.log) &
  LLAMA_PID=$!
fi
wait_llama() {
  [ -x $L/build/bin/llama-server ] && ! pgrep -f "cmake --build" >/dev/null && return 0
  log "wait llama.cpp build"; while pgrep -f "cmake --build" >/dev/null; do sleep 15; done
  tail -1 /content/llama_build.log; log "llama.cpp $(cd $L && git rev-parse --short HEAD)"
}

declare -A MODEL=( [k2]=IFM/K2-Horizon-3.7B [granite]=ibm-granite/granite-4.0-h-tiny [ling]=inclusionAI/Ling-3.0-tiny )
declare -A PY=( [k2]=python [granite]=python [ling]=/content/venv_ling/bin/python )
TRAIN_ARGS="--data data/sft/mini --bf16 --max-len 8192 --tok-budget 16384 --bucket-pool 4096 --accum 2 --epochs 1
  --val-limit 256 --eval-every 50 --save-every 50 --resume"

smoke() { tag=$1
  [ -f runs/smoke_$tag/ok ] && return 0
  log "smoke $tag"
  ${PY[$tag]} sft/train.py --data data/sft/mini --out runs/smoke_$tag --model ${MODEL[$tag]} --bf16 --limit 32 --val-limit 16 \
    --max-steps 2 --accum 1 --eval-every 2 > runs/smoke_$tag.log 2>&1 \
    && touch runs/smoke_$tag/ok && grep -E '"ev": "(lora|eval|train)"' runs/smoke_$tag.log | cut -c1-240 \
    || { log "FAIL smoke $tag"; tail -25 runs/smoke_$tag.log; return 1; }
}

full() { tag=$1; o=runs/mini_$tag
  if [ ! -f $o/lora/adapter_model.safetensors ]; then
    log "train $tag"
    extra=; [ $tag = k2 ] && extra=--liger      # fused RMSNorm/SwiGLU/RoPE, K2 only (sft/liger_check.py)
    ${PY[$tag]} sft/train.py --out $o --model ${MODEL[$tag]} $TRAIN_ARGS $extra > $o.log 2>&1 \
      || { log "FAIL train $tag"; tail -25 $o.log; return 1; }
  fi
  grep '"ev": "eval"' $o/log.jsonl | tail -1 | cut -c1-200
  wait_llama
  if [ ! -f $M/mini_$tag-Q4_K_M.gguf ]; then
    log "merge + gguf $tag"
    ${PY[$tag]} sft/merge_lora.py --model ${MODEL[$tag]} --lora $o/lora --out $M/mini_$tag-hf > $o.merge.log 2>&1 \
      && python $L/convert_hf_to_gguf.py $M/mini_$tag-hf --outtype bf16 --outfile $M/mini_$tag-bf16.gguf >> $o.merge.log 2>&1 \
      && $L/build/bin/llama-quantize $M/mini_$tag-bf16.gguf $M/mini_$tag-Q4_K_M.gguf Q4_K_M >> $o.merge.log 2>&1 \
      || { log "FAIL gguf $tag"; tail -25 $o.merge.log; return 1; }
    rm -rf $M/mini_$tag-hf $M/mini_$tag-bf16.gguf
  fi
  [ -f results/bench_mini_$tag.txt ] && return 0
  $L/build/bin/llama-server -m $M/mini_$tag-Q4_K_M.gguf --host 127.0.0.1 --port 8090 -ngl 99 -fa on -c 16384 -np 1 \
    --spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 16 > results/mini_${tag}_server.log 2>&1 &
  pid=$!; ok=0
  for i in $(seq 100); do curl -s -m 2 http://127.0.0.1:8090/health | grep -q ok && { ok=1; break; }; kill -0 $pid 2>/dev/null || break; sleep 3; done
  if [ $ok = 1 ]; then
    log "bench $tag"
    sim/.venv/bin/python bench/run.py --brain m2x --suites tasks,reflex,pro --judge no --tag mini_$tag > results/mini_${tag}_run.log 2>&1
    head -8 results/bench_mini_$tag.txt
  else log "FAIL server $tag"; tail -5 results/mini_${tag}_server.log; fi
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
}

TAGS=${ONLY:-k2 granite ling}
for t in $TAGS; do [ $t = granite ] && continue; smoke $t; done      # fail fast (Ling remote code, fla)
for t in $TAGS; do
  if [ $t = granite ] && pgrep -f "causal-conv1d mamba-ssm" >/dev/null; then
    log "wait mamba kernels"; while pgrep -f "causal-conv1d mamba-ssm" >/dev/null; do sleep 15; done; tail -2 /content/mamba_pip.log; fi
  [ $t = granite ] && smoke granite
  [ -f runs/smoke_$t/ok ] && full $t
done
log MINI_DONE
