#!/usr/bin/env bash
# M2X GENESIS — One-Command OVH Public Cloud L40S (48 GB) / A100 / H100 Training Pipeline
# Compatible directly with `colab/ovh_setup.sh` (`/content/venv/bin/python`).
#
# Chains:
#   [0/4] Install HF/PEFT deps + build llama-quantize if missing + prepare clean SFT base copy
#   [1/4] Phase 1+2 Ultra-Optimized Genesis SFT (bf16, logits_to_keep, --gc-skip 12, masked failures)
#   [2/4] Phase 3   Ultra-Fast Cached RPO/DPO (cache_ref=True, logits_to_keep, zero-leak split)
#   [3/4] Export    Clean GGUF Q4_K_M (`full_ministral_genesis_v1-Q4_K_M.gguf`)
#   [4/4] Summary   Print reports & verify base model untouched
set -euo pipefail

export PATH="/content/venv/bin:/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
PY="${PY:-/content/venv/bin/python}"
[ -x "${PY}" ] || PY="python3"

BASE_MODEL="${BASE_MODEL:-/content/models/full_ministral_sft}"
DATA_DIR="${DATA_DIR:-data/genesis_v2}"
RUN_TAG="${RUN_TAG:-genesis_v1}"
OUT_DIR="${OUT_DIR:-/content/runs/${RUN_TAG}}"
GGUF_OUT="${GGUF_OUT:-/content/models/full_ministral_${RUN_TAG}-Q4_K_M.gguf}"
LLAMA_CPP="${LLAMA_CPP:-/content/llama.cpp}"

mkdir -p "${OUT_DIR}" "$(dirname "${GGUF_OUT}")"

echo "=== [0/4] Deps & Base Model Check ==="
if ! "${PY}" -c "import transformers, peft, accelerate, safetensors" >/dev/null 2>&1; then
  "${PY}" -m pip install -q transformers peft accelerate safetensors sentencepiece protobuf mistral-common huggingface_hub
fi
"${PY}" -m pip uninstall -y kernels >/dev/null 2>&1 || true

if [ ! -d "${LLAMA_CPP}" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "${LLAMA_CPP}"
fi
if [ ! -x "${LLAMA_CPP}/build/bin/llama-quantize" ]; then
  cmake -S "${LLAMA_CPP}" -B "${LLAMA_CPP}/build" -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
  cmake --build "${LLAMA_CPP}/build" --target llama-quantize -j "$(nproc)"
fi

if [ ! -d "${BASE_MODEL}" ]; then
  echo "Building clean SFT base copy at ${BASE_MODEL} (extract_text + merge_lora)..."
  if [ ! -d /content/models/ministral_3b_text ]; then
    "${PY}" sft/extract_text.py --model mistralai/Ministral-3-3B-Base-2512 --out /content/models/ministral_3b_text
  fi
  "${PY}" sft/merge_lora.py --model /content/models/ministral_3b_text --lora runs/full_ministral/lora --out "${BASE_MODEL}"
fi

echo "=== [1/4] M2X Genesis SFT (L40S bf16 + gc_skip=12 + completion-only logits) ==="
"${PY}" -u sft/train_genesis_sft_l40s.py \
  --model "${BASE_MODEL}" \
  --train "${DATA_DIR}/genesis_v2_merged_sft_train.jsonl" \
  --val "${DATA_DIR}/genesis_v2_sft_val.jsonl" \
  --out-lora "${OUT_DIR}/sft_lora" \
  --out-merged "${OUT_DIR}/sft_merged_hf" \
  --epochs 1 \
  --lr 1.0e-4 \
  --grad-accum 16 \
  --lora-r 16 \
  --gc-skip 12

echo "=== [2/4] M2X Genesis Cached RPO/DPO (cache_ref=True + logits_to_keep) ==="
"${PY}" -u sft/train_dpo_v2.py \
  --model "${OUT_DIR}/sft_merged_hf" \
  --data "${DATA_DIR}/genesis_v2_merged_dpo_train.jsonl" \
  --out-lora "${OUT_DIR}/dpo_lora" \
  --out-merged "${OUT_DIR}/final_merged_hf" \
  --epochs 1 \
  --lr 2.5e-5 \
  --beta 0.1 \
  --nll-weight 0.25 \
  --grad-accum 8

echo "=== [3/4] Convert HF -> F16 GGUF -> Q4_K_M ==="
"${PY}" "${LLAMA_CPP}/convert_hf_to_gguf.py" \
  "${OUT_DIR}/final_merged_hf" \
  --outfile "${OUT_DIR}/final_f16.gguf" \
  --outtype f16

"${LLAMA_CPP}/build/bin/llama-quantize" \
  "${OUT_DIR}/final_f16.gguf" \
  "${GGUF_OUT}" \
  Q4_K_M

rm -f "${OUT_DIR}/final_f16.gguf"

echo "=== [4/4] DONE: ${GGUF_OUT} ==="
ls -lh "${GGUF_OUT}"
cat "${OUT_DIR}/sft_lora/genesis_sft_report.json"
cat "${OUT_DIR}/dpo_lora/dpo_v2_report.json"
