#!/usr/bin/env bash
# Mini-SFT of K2-Horizon-3.7B only, tuned for speed on a big Colab GPU (H100/A100), with crash-safe syncing.
# Same data/recipe as colab/mini_sft.sh (results comparable), but:
#   - no smoke test / Ling venv / mamba kernels; model download, llama.cpp and sim builds run in the background;
#   - micro-batch 32k tokens x accum 1 (same tokens per step as 16k x 2);
#   - gradient checkpointing switched off on as many layers as the VRAM allows (--gc-skip, measured by a 2-run probe);
#   - every 10 min /content/sync/k2.tgz = log + last checkpoint (the PC pulls it; resume: untar + rerun).
# Launch: nohup bash /content/m2x/colab/k2_fast.sh > /content/k2.log 2>&1 &
set -uo pipefail
ROOT=/content/m2x; cd $ROOT
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log() { printf '\n=== %s %s\n' "$(date +%T)" "$*"; }
L=/content/llama.cpp; M=/content/models; O=runs/mini_k2; MODEL=IFM/K2-Horizon-3.7B
mkdir -p $M results runs /content/sync

[ -f /content/k2_resume.tgz ] && [ ! -d $O ] && { log "restore checkpoint"; tar xzf /content/k2_resume.tgz; }

# ---------------------------------------------------------------- setup (heavy parts in background)
log "python deps"
pip install -q "transformers==5.23.0" "peft==0.21.3" accelerate safetensors sentencepiece liger-kernel hf_transfer
pip uninstall -y -q torchao 2>/dev/null
python -c "import torch,transformers,peft;print(torch.__version__,transformers.__version__,peft.__version__,torch.cuda.get_device_name())"
(HF_HUB_ENABLE_HF_TRANSFER=1 python -c "from huggingface_hub import snapshot_download as s;s('$MODEL')" > /content/dl.log 2>&1) &
DL=$!
(
  [ -d $L ] || git clone -q --depth 1 https://github.com/ggml-org/llama.cpp $L
  cd $L && cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="80;90" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF >/dev/null && cmake --build build --target llama-server llama-quantize -j"$(nproc)" >/dev/null
  echo "exit $?"
) > /content/llama_build.log 2>&1 &
LB=$!
(
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  [ -x "$HOME/.cargo/bin/cargo" ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  cd sim && uv venv .venv -p 3.12 -q && uv pip install -q -p .venv maturin httpx && .venv/bin/maturin develop --release -q
  echo "exit $?"
) > /content/sim_build.log 2>&1 &
SB=$!
wait $DL; tail -1 /content/dl.log

# ---------------------------------------------------------------- sync loop
(
  while true; do
    if [ -d $O ]; then
      tar czf /content/sync/k2.tmp.tgz $O/log.jsonl $O/ckpt $O/lora $O/wake_head.pt 2>/dev/null
      mv /content/sync/k2.tmp.tgz /content/sync/k2.tgz
    fi
    sleep 600
  done
) &
SYNC=$!

# ---------------------------------------------------------------- probe: VRAM cost of un-checkpointed layers
BASE="--data data/sft/mini --model $MODEL --bf16 --liger --max-len 8192 --tok-budget 32768 --bucket-pool 4096"
GC_SKIP=${GC_SKIP:-}
if [ -z "$GC_SKIP" ]; then
  log "probe VRAM"
  peak() {  # peak GB after 3 micro-batches with --gc-skip $1 (micro-batches are packed to ~32k padded tokens)
    python sft/train.py $BASE --out runs/probe_$1 --limit 96 --val-limit 4 --max-steps 3 --accum 1 --eval-every 1000 \
      --log-mb --gc-skip $1 2>&1 | grep -o '"vram_peak_gb": [0-9.]*' | tail -1 | grep -o '[0-9.]*$'
  }
  P0=$(peak 0); P4=$(peak 4)
  TOT=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  GC_SKIP=$(python -c "
p0,p4,tot=float('${P0:-0}' or 0),float('${P4:-0}' or 0),$TOT/1024
per=max((p4-p0)/4,0.1)
print(max(0,min(64,int((0.80*tot-p0)/per))) if p0 and p4 else 0)")
  echo "peak gc0=$P0 GB gc4=$P4 GB total=$TOT MiB -> gc-skip $GC_SKIP"
  rm -rf runs/probe_*
fi

# ---------------------------------------------------------------- train
if [ ! -f $O/lora/adapter_model.safetensors ]; then
  log "train k2 (gc-skip $GC_SKIP)"
  python sft/train.py $BASE --out $O --accum 1 --epochs 1 --val-limit 256 --eval-every 100 --save-every 25 --resume \
    --gc-skip $GC_SKIP > $O.log 2>&1
  if [ $? -ne 0 ] && grep -q "OutOfMemory" $O.log; then
    log "OOM -> retry gc-skip $((GC_SKIP / 2))"
    python sft/train.py $BASE --out $O --accum 1 --epochs 1 --val-limit 256 --eval-every 100 --save-every 25 --resume \
      --gc-skip $((GC_SKIP / 2)) >> $O.log 2>&1 || { log "FAIL train"; tail -25 $O.log; }
  fi
fi
grep '"ev": "eval"' $O/log.jsonl | tail -1 | cut -c1-200
tar czf /content/sync/k2.tgz $O/log.jsonl $O/lora $O/wake_head.pt 2>/dev/null

# ---------------------------------------------------------------- merge -> GGUF -> bench
log "wait llama.cpp build"; wait $LB; tail -1 /content/llama_build.log
if [ ! -f $M/mini_k2-Q4_K_M.gguf ]; then
  log "merge + gguf"
  python sft/merge_lora.py --model $MODEL --lora $O/lora --out $M/mini_k2-hf > $O.merge.log 2>&1 \
    && python $L/convert_hf_to_gguf.py $M/mini_k2-hf --outtype bf16 --outfile $M/mini_k2-bf16.gguf >> $O.merge.log 2>&1 \
    && $L/build/bin/llama-quantize $M/mini_k2-bf16.gguf $M/mini_k2-Q4_K_M.gguf Q4_K_M >> $O.merge.log 2>&1 \
    || { log "FAIL gguf"; tail -25 $O.merge.log; }
  rm -rf $M/mini_k2-hf $M/mini_k2-bf16.gguf
fi
cp $M/mini_k2-Q4_K_M.gguf /content/sync/ 2>/dev/null
wait $SB
$L/build/bin/llama-server -m $M/mini_k2-Q4_K_M.gguf --host 127.0.0.1 --port 8090 -ngl 99 -fa on -c 16384 -np 1 \
  --spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 16 > results/mini_k2_server.log 2>&1 &
SP=$!; ok=0
for i in $(seq 100); do curl -s -m 2 http://127.0.0.1:8090/health | grep -q ok && { ok=1; break; }; sleep 3; done
if [ $ok = 1 ]; then
  log "bench"
  sim/.venv/bin/python bench/run.py --brain m2x --suites tasks,reflex,pro --judge no --tag mini_k2 > results/mini_k2_run.log 2>&1
  head -8 results/bench_mini_k2.txt
else log "FAIL server"; tail -5 results/mini_k2_server.log; fi
kill $SP $SYNC 2>/dev/null
cp results/bench_mini_k2.txt results/mini_k2_run.log /content/sync/ 2>/dev/null
log K2_DONE
