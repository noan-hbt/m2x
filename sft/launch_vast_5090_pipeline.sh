#!/usr/bin/env bash
# M2X GENESIS + M2X-R0.1 — One-Command Vast.ai 2x / 4x RTX 5090 (Blackwell) Pipeline
# Chains:
#   [0/4] Install deps + build llama-quantize (64 vCPU -> ~8s!) + prepare clean base
#   [1/4] Genesis 20M Multi-Turn SFT DDP (34,548 examples, 16.2M tokens, 0.94% no-act, bf16 + SDPA)
#   [2/4] Soft Anti-Collapse Cached RPO/DPO (lr=1e-5, max_margin=3.0 early-stop, cache_ref=True)
#   [3/4] M2X-R0.1 Joint 5-Head + Action Decoder + Pointer Network training (frozen backbone)
#   [4/4] Export Q4_K_M GGUF (`full_ministral_genesis_20m-Q4_K_M.gguf`) + SHA256
set -euo pipefail

NUM_GPUS="${NUM_GPUS:-$(nvidia-smi -L | wc -l)}"
DATA_DIR="${DATA_DIR:-data/genesis_mega_35m}"
BASE_MODEL="${BASE_MODEL:-/workspace/models/full_ministral_sft}"
OUT_DIR="${OUT_DIR:-/workspace/runs/genesis_mega_v4}"
GGUF_OUT="${GGUF_OUT:-/workspace/models/full_ministral_genesis_mega_v4-Q4_K_M.gguf}"
LLAMA_CPP="${LLAMA_CPP:-/workspace/llama.cpp}"
MODE="${MODE:-from_sft}" # "from_sft" (lr=2.5e-5) | "from_base" (lr=1.0e-4)
export HF_HUB_ENABLE_HF_TRANSFER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "${OUT_DIR}" "$(dirname "${GGUF_OUT}")"

echo "=== [0/4] Vast.ai ${NUM_GPUS}x GPU Setup ==="
pip install -q "transformers>=4.51" peft accelerate safetensors sentencepiece protobuf mistral-common huggingface_hub hf_transfer gguf
pip uninstall -y kernels >/dev/null 2>&1 || true

if [ ! -d "${LLAMA_CPP}" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "${LLAMA_CPP}"
fi
if [ ! -x "${LLAMA_CPP}/build/bin/llama-quantize" ]; then
  cmake -S "${LLAMA_CPP}" -B "${LLAMA_CPP}/build" -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
  cmake --build "${LLAMA_CPP}/build" --target llama-quantize -j "$(nproc)"
fi

if [ "${MODE}" = "from_base" ]; then
  if [ ! -d /workspace/models/ministral_3b_text ]; then
    python3 sft/extract_text.py --model mistralai/Ministral-3-3B-Base-2512 --out /workspace/models/ministral_3b_text
  fi
  START_MODEL="/workspace/models/ministral_3b_text"
  SFT_LR="1.0e-4"
else
  if [ ! -d "${BASE_MODEL}" ]; then
    [ -d /workspace/models/ministral_3b_text ] || python3 sft/extract_text.py --model mistralai/Ministral-3-3B-Base-2512 --out /workspace/models/ministral_3b_text
    python3 sft/merge_lora.py --model /workspace/models/ministral_3b_text --lora runs/full_ministral/lora --out "${BASE_MODEL}"
  fi
  START_MODEL="${BASE_MODEL}"
  SFT_LR="2.5e-5"
fi

echo "=== [1/4] Genesis Mega 35M Multi-Turn SFT DDP (${NUM_GPUS} GPUs, mode=${MODE}, lr=${SFT_LR}) ==="
PYTHONPATH=. torchrun --nproc_per_node="${NUM_GPUS}" sft/train_genesis_ddp.py \
  --model "${START_MODEL}" \
  --train "${DATA_DIR}/train.jsonl" \
  --val "${DATA_DIR}/val.jsonl" \
  --out-lora "${OUT_DIR}/sft_lora" \
  --out-merged "${OUT_DIR}/sft_merged_hf" \
  --epochs 1 \
  --lr "${SFT_LR}" \
  --batch-size 4 \
  --grad-accum 4 \
  --max-seq-len 2048 \
  --lora-r 32

echo "=== [2/4] M2X-R0.1 Joint 5-Head + Action Decoder + Pointer Network (Frozen Backbone) ==="
PYTHONPATH=. python3 -u sft/train_r01_heads_and_action_decoder.py \
  --model "${OUT_DIR}/sft_merged_hf" \
  --aux-data data/genesis_v2/genesis_v2_aux_train.jsonl \
  --out-dir "${OUT_DIR}/r01_heads" \
  --epochs 10

echo "=== [3/4] Convert HF -> F16 GGUF -> Q4_K_M ==="
python3 "${LLAMA_CPP}/convert_hf_to_gguf.py" \
  "${OUT_DIR}/sft_merged_hf" \
  --outfile "${OUT_DIR}/gen20m_f16.gguf" \
  --outtype f16

"${LLAMA_CPP}/build/bin/llama-quantize" \
  "${OUT_DIR}/gen20m_f16.gguf" \
  "${GGUF_OUT}" \
  Q4_K_M

rm -f "${OUT_DIR}/gen20m_f16.gguf"

echo "=== [4/4] DONE: ${GGUF_OUT} ==="
ls -lh "${GGUF_OUT}"
sha256sum "${GGUF_OUT}"
cat "${OUT_DIR}/sft_lora/genesis_ddp_report.json"
cat "${OUT_DIR}/r01_heads/r01_train_report.json"
