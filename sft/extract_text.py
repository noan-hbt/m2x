"""Extract the text-only causal LM from a Mistral 3 vision-language checkpoint (Ministral 3 3B/8B/14B).

    python sft/extract_text.py --model mistralai/Ministral-3-3B-Base-2512 --out /content/models/ministral-text

The HF checkpoints are `Mistral3ForConditionalGeneration` (Pixtral vision tower + projector + `ministral3` text
model). M2X only reads text: the result is a plain `Ministral3ForCausalLM` (same weights, same yarn RoPE config) that
`sft/train.py`, `sft/merge_lora.py` and llama.cpp's `convert_hf_to_gguf.py` load like any causal LM.
"""
import argparse

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from transformers import AutoTokenizer, Mistral3ForConditionalGeneration, Ministral3ForCausalLM
    vl = Mistral3ForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": "cpu"}, use_kernels=False)
    cfg = vl.config.text_config
    cfg.architectures = ["Ministral3ForCausalLM"]
    # 3B ties lm_head to the embeddings (text_config.tie_word_embeddings), 8B/14B do not: keep the text config value
    if getattr(vl.config, "tie_word_embeddings", None) is not None and getattr(cfg, "tie_word_embeddings", None) is None:
        cfg.tie_word_embeddings = vl.config.tie_word_embeddings
    lm = Ministral3ForCausalLM._from_config(cfg, dtype=torch.bfloat16)
    lang = vl.model.language_model
    lm.model.load_state_dict(lang.state_dict(), strict=True)
    lm.lm_head.load_state_dict(vl.lm_head.state_dict())
    # sanity: same next-token logits as the full VL model on a short text
    tok = AutoTokenizer.from_pretrained(args.model)
    ids = tok("Salut, on va miner du fer ce soir ?", return_tensors="pt").input_ids
    with torch.no_grad():
        a = vl(input_ids=ids).logits[0, -1].float()
        b = lm(input_ids=ids).logits[0, -1].float()
    print("max |dlogit|", (a - b).abs().max().item(), "argmax", a.argmax().item(), b.argmax().item())
    assert torch.allclose(a, b, atol=1e-2), "text-only model diverges from the VL model"
    lm.save_pretrained(args.out, safe_serialization=True)
    tok.save_pretrained(args.out)
    print("text model ->", args.out, sum(p.numel() for p in lm.parameters()) / 1e9, "B params")


if __name__ == "__main__":
    main()
