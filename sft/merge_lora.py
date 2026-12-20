"""Merge a `sft/train.py` LoRA into its base and save a full HF checkpoint (bf16), ready for convert_hf_to_gguf.py.

    python sft/merge_lora.py --model ibm-granite/granite-4.0-h-tiny --lora runs/mini_granite/lora --out runs/mini_granite/merged

Merging (instead of a GGUF LoRA adapter) works for every architecture llama.cpp can convert, including LoRA on Mamba
or KDA projections and on fused expert tensors, which llama.cpp adapters may not support.
"""
import argparse
import os
from pathlib import Path

import torch


def _safe_save_tokenizer(tok, out_dir: Path) -> None:
    for fname in ("tekken.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        p = out_dir / fname
        if p.exists():
            try:
                os.chmod(p, 0o644)
            except OSError:
                pass
    tok.save_pretrained(str(out_dir))
    for fname in ("tekken.json", "tokenizer.json"):
        p = out_dir / fname
        if p.exists():
            try:
                os.chmod(p, 0o644)
            except OSError:
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu"])
    args = ap.parse_args()
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    use_cpu = args.device == "cpu" or not torch.cuda.is_available()
    try:
        bf16_ok = bool(not use_cpu and torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        bf16_ok = bool(not use_cpu and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported())
    dt = torch.bfloat16 if bf16_ok else torch.float16
    dev_map = {"": "cpu"} if use_cpu else {"": 0}
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True, dtype=dt,
                                                 device_map=dev_map, use_kernels=False)
    model = PeftModel.from_pretrained(model, args.lora).merge_and_unload()
    out_path = Path(args.out)
    out_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_path), safe_serialization=True)
    _safe_save_tokenizer(tok, out_path)
    print("merged ->", args.out)


if __name__ == "__main__":
    main()
