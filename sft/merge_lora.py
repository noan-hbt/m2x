"""Merge a `sft/train.py` LoRA into its base and save a full HF checkpoint (bf16), ready for convert_hf_to_gguf.py.

    python sft/merge_lora.py --model ibm-granite/granite-4.0-h-tiny --lora runs/mini_granite/lora --out runs/mini_granite/merged

Merging (instead of a GGUF LoRA adapter) works for every architecture llama.cpp can convert, including LoRA on Mamba
or KDA projections and on fused expert tensors, which llama.cpp adapters may not support.
"""
import argparse

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    dt = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True, dtype=dt,
                                                 device_map={"": 0}, use_kernels=False)
    model = PeftModel.from_pretrained(model, args.lora).merge_and_unload()
    model.save_pretrained(args.out, safe_serialization=True)
    tok.save_pretrained(args.out)
    print("merged ->", args.out)


if __name__ == "__main__":
    main()
