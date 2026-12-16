#!/usr/bin/env bash
# M2X GENESIS v3 — Ultra-Fast OVH Pipeline (Replay 70% + Counterfactual + Frontier 30%, native format)
# Compatible with V100S 32GB (torch 2.6.0+cu124) AND L40S/A100/H100 (cu128).
set -euo pipefail

export PATH="/content/venv/bin:/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
PY="${PY:-/content/venv/bin/python}"
[ -x "${PY}" ] || PY="python3"

BASE_MODEL="/content/models/full_ministral_sft"
OUT_DIR="/content/runs/genesis_v3"
GGUF_OUT="/content/models/full_ministral_genesis_v3-Q4_K_M.gguf"
LLAMA_CPP="/content/llama.cpp"

mkdir -p "${OUT_DIR}" "$(dirname "${GGUF_OUT}")"

echo "=== [0/3] Deps, llama-quantize & Clean Base Copy ==="
if ! "${PY}" -c "import transformers, peft, accelerate, safetensors" >/dev/null 2>&1; then
  "${PY}" -m pip install -q transformers peft accelerate safetensors sentencepiece protobuf mistral-common huggingface_hub
fi
"${PY}" -m pip uninstall -y kernels >/dev/null 2>&1 || true

# Ensure V100S Volta sm_70 keeps torch==2.6.0+cu124
if nvidia-smi --query-gpu=name --format=csv,noheader | grep -qi "V100"; then
  if ! "${PY}" -c "import torch; assert torch.__version__.startswith('2.6.0')" >/dev/null 2>&1; then
    "${PY}" -m pip install -q "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124
  fi
fi

if [ ! -d "${LLAMA_CPP}" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "${LLAMA_CPP}"
fi
if [ ! -x "${LLAMA_CPP}/build/bin/llama-quantize" ]; then
  cmake -S "${LLAMA_CPP}" -B "${LLAMA_CPP}/build" -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
  cmake --build "${LLAMA_CPP}/build" --target llama-quantize -j "$(nproc)"
fi

if [ ! -d "${BASE_MODEL}" ]; then
  if [ ! -d /content/models/ministral_3b_text ]; then
    "${PY}" sft/extract_text.py --model mistralai/Ministral-3-3B-Base-2512 --out /content/models/ministral_3b_text
  fi
  "${PY}" sft/merge_lora.py --model /content/models/ministral_3b_text --lora runs/full_ministral/lora --out "${BASE_MODEL}"
fi

echo "=== [1/3] M2X Genesis v3 Fast Multi-Turn SFT (Replay 70% + Genesis 30%, lr=2.5e-5, bs=4x8) ==="
"${PY}" -u sft/train_genesis_v3_fast.py \
  --model "${BASE_MODEL}" \
  --train data/genesis_v3/train.jsonl \
  --val data/genesis_v3/val.jsonl \
  --out-lora "${OUT_DIR}/lora" \
  --out-merged "${OUT_DIR}/merged_hf" \
  --epochs 1 \
  --lr 2.5e-5 \
  --batch-size 4 \
  --grad-accum 8 \
  --max-seq-len 1536 \
  --lora-r 16

echo "=== [2/3] Convert HF -> F16 GGUF -> Q4_K_M ==="
"${PY}" "${LLAMA_CPP}/convert_hf_to_gguf.py" \
  "${OUT_DIR}/merged_hf" \
  --outfile "${OUT_DIR}/v3_f16.gguf" \
  --outtype f16

"${LLAMA_CPP}/build/bin/llama-quantize" \
  "${OUT_DIR}/v3_f16.gguf" \
  "${GGUF_OUT}" \
  Q4_K_M

rm -f "${OUT_DIR}/v3_f16.gguf"

echo "=== [3/3] DONE: ${GGUF_OUT} ==="
ls -lh "${GGUF_OUT}"
sha256sum "${GGUF_OUT}"
cat "${OUT_DIR}/lora/genesis_v3_report.json"
