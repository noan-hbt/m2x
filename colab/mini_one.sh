#!/usr/bin/env bash
# Mini-SFT of ONE Large base candidate per Colab VM (run k2 / granite / ling in parallel on 3 A100 sessions).
# Same data + LoRA recipe for every model (data/sft/mini), then merge -> GGUF Q4_K_M -> M2X bench (m2x brain).
# Crash-safe: every 10 min /content/sync/<tag>.tgz = log + last checkpoint (+ results at the end); the PC pulls it.
# Resume on a fresh VM: upload that tgz as /content/<tag>_resume.tgz, untar m2x.tgz, rerun the script.
#   nohup bash /content/m2x/colab/mini_one.sh k2|granite|ling > /content/<tag>.log 2>&1 &
# Outputs: runs/mini_<tag>/log.jsonl (val_lm, val_bpc), results/bench_mini_<tag>.txt, /content/sync/mini_<tag>-Q4_K_M.gguf
set -uo pipefail
TAG=${1:?tag k2|granite|ling|ministral}
ROOT=/content/m2x; cd $ROOT
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log() { printf '\n=== %s %s\n' "$(date +%T)" "$*"; }
L=/content/llama.cpp; M=/content/models; S=/content/sync
mkdir -p $M results runs $S
RUN=${RUN:-mini}           # run name: runs/<RUN>_<tag>, results/bench_<RUN>_<tag>.txt
O=runs/${RUN}_$TAG
DATA=${DATA:-data/sft/mini}
SUITES=${SUITES:-tasks,reflex,pro}
declare -A MODEL=( [k2]=IFM/K2-Horizon-3.7B [granite]=ibm-granite/granite-4.0-h-tiny [ling]=inclusionAI/Ling-3.0-tiny
  [ministral]=mistralai/Ministral-3-8B-Base-2512 )
MID=${MODEL_ID:-${MODEL[$TAG]}}

[ -f /content/${TAG}_resume.tgz ] && [ ! -f $O/log.jsonl ] && { log "restore checkpoint"; tar xzf /content/${TAG}_resume.tgz; }

# ---------------------------------------------------------------- setup (heavy parts in background)
log "python deps"
pip install -q "transformers==5.23.0" "peft==0.21.3" accelerate safetensors einops sentencepiece liger-kernel hf_transfer fla-core
pip uninstall -y -q torchao 2>/dev/null     # Colab's torchao breaks peft's import
python -c "import torch,transformers,peft;print(torch.__version__,transformers.__version__,peft.__version__,torch.cuda.get_device_name())"
PY=python
if [ $TAG = ling ]; then    # Ling-3 remote code targets transformers 4.5x: own venv shadowing the 5.x packages
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  [ -x /content/venv_ling/bin/python ] || { uv venv -q --system-site-packages -p "$(which python3)" /content/venv_ling \
    && uv pip install -q -p /content/venv_ling/bin/python "transformers>=4.57,<4.58" "peft>=0.17,<0.19"; }
  PY=/content/venv_ling/bin/python
fi
(HF_HUB_ENABLE_HF_TRANSFER=1 python -c "from huggingface_hub import snapshot_download as s;s('$MID',ignore_patterns=['consolidated*','*.pth'])" > /content/dl.log 2>&1) &
DL=$!
MB=
if [ $TAG = granite ]; then  # Mamba2 kernels (the torch fallback is very slow)
  (pip install -q causal-conv1d mamba-ssm --no-build-isolation > /content/mamba_pip.log 2>&1; echo "exit $?" >> /content/mamba_pip.log) &
  MB=$!
fi
(
  [ -d $L ] || git clone -q --depth 1 https://github.com/ggml-org/llama.cpp $L
  cd $L && cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="80;89;90" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF \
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
if [ $TAG = ministral ]; then   # Mistral 3 = vision-language checkpoint: keep the text causal LM only
  T=$M/ministral-text
  [ -f $T/config.json ] || python sft/extract_text.py --model $MID --out $T 2>&1 | grep -v Warning | tail -3
  MID=$T
fi
[ -n "$MB" ] && { log "wait mamba kernels"; wait $MB; tail -2 /content/mamba_pip.log; }

# ---------------------------------------------------------------- sync loop
sync_now() { tar czf $S/$TAG.tmp.tgz $O/log.jsonl $O/ckpt $O/lora $O/wake_head.pt results/*${RUN}_$TAG* 2>/dev/null; mv $S/$TAG.tmp.tgz $S/$TAG.tgz; }
( while true; do [ -d $O ] && sync_now; sleep 600; done ) &
SYNC=$!

# ---------------------------------------------------------------- train (same tokens per step for every model)
LIGER=; [ $TAG = k2 ] && LIGER=--liger
BASE="--data $DATA --model $MID --bf16 $LIGER --max-len 8192 --bucket-pool 4096"
if [ ! -f $O/lora/adapter_model.safetensors ]; then
  log "smoke $TAG"
  $PY sft/train.py $BASE --out runs/smoke_$TAG --tok-budget 16384 --limit 32 --val-limit 8 --max-steps 2 --accum 1 \
    --eval-every 2 > runs/smoke_$TAG.log 2>&1 || { log "FAIL smoke"; tail -30 runs/smoke_$TAG.log; cp runs/smoke_$TAG.log $S/; kill $SYNC; exit 1; }
  grep -E '"ev": "(lora|eval|train)"' runs/smoke_$TAG.log | cut -c1-240
  rm -rf runs/smoke_$TAG
  log "train $TAG"
  run() { $PY sft/train.py $BASE --out $O --tok-budget $1 --accum $2 --epochs 1 --val-limit 256 --eval-every 100 \
    --save-every 25 --resume >> $O.log 2>&1; }
  oom() { grep -q "OutOfMemory\|out of memory" $O.log; }
  run 32768 1 || { oom && { log "OOM -> 16k x 2"; run 16384 2; } \
    || { oom && { log "OOM -> 8k x 4"; run 8192 4; }; } || { log "FAIL train"; tail -30 $O.log; }; }
fi
grep '"ev": "eval"' $O/log.jsonl | tail -1 | cut -c1-240
cp $O.log $S/ 2>/dev/null; sync_now

# ---------------------------------------------------------------- merge -> GGUF -> bench
log "wait llama.cpp build"; wait $LB; tail -1 /content/llama_build.log
G=$M/${RUN}_$TAG-Q4_K_M.gguf
if [ ! -f $G ]; then
  log "merge + gguf"
  $PY sft/merge_lora.py --model $MID --lora $O/lora --out $M/${RUN}_$TAG-hf > $O.merge.log 2>&1 \
    && python $L/convert_hf_to_gguf.py $M/${RUN}_$TAG-hf --outtype bf16 --outfile $M/${RUN}_$TAG-bf16.gguf >> $O.merge.log 2>&1 \
    && $L/build/bin/llama-quantize $M/${RUN}_$TAG-bf16.gguf $G Q4_K_M >> $O.merge.log 2>&1 \
    || { log "FAIL gguf"; tail -25 $O.merge.log; cp $O.merge.log $S/; }
  rm -rf $M/${RUN}_$TAG-hf $M/${RUN}_$TAG-bf16.gguf
fi
cp $G $S/ 2>/dev/null
wait $SB; tail -1 /content/sim_build.log
$L/build/bin/llama-server -m $G --host 127.0.0.1 --port 8090 -ngl 99 -fa on -c 16384 -np 1 \
  --spec-type ngram-simple --spec-ngram-simple-size-n 3 --spec-ngram-simple-size-m 16 > results/${RUN}_${TAG}_server.log 2>&1 &
SP=$!; ok=0
for i in $(seq 100); do curl -s -m 2 http://127.0.0.1:8090/health | grep -q ok && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 3; done
if [ $ok = 1 ]; then
  log "bench"
  sim/.venv/bin/python bench/run.py --brain m2x --suites $SUITES --judge no --tag ${RUN}_$TAG > results/${RUN}_${TAG}_run.log 2>&1
  head -12 results/bench_${RUN}_$TAG.txt
  if [ -n "${DIAG:-1}" ] && [ -f bench/diag.py ]; then
    log "diag"
    sim/.venv/bin/python bench/diag.py --brain m2x --tag ${RUN}_$TAG > results/diag_${RUN}_${TAG}_run.log 2>&1
    head -20 results/diag_${RUN}_$TAG.md
  fi
else log "FAIL server"; tail -5 results/${RUN}_${TAG}_server.log; fi
kill $SP 2>/dev/null
kill $SYNC 2>/dev/null; sync_now
log ${TAG}_DONE
