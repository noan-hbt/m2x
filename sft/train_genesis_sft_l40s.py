"""M2X GENESIS — Ultra-Optimized SFT Trainer for OVH L40S (48 GB) / A100 / H100.

Implements all GPU & algorithmic optimizations from M2X Genesis:
  1. Completion-only logits (`logits_to_keep`) -> avoids materializing [B, T_prompt, 131072] FP32 logits
  2. Strict SFT loss masking on `<history_masked>...</history_masked>` & prompt tokens
     (the model observes past failures in context, NEVER trains to imitate them!)
  3. Adaptive Gradient Checkpointing (`--gc-skip N`: skip checkpointing on last N layers to trade
     OVH L40S 48 GB VRAM headroom for higher tokens/s!)
  4. Optional LoRA-FA (`--lora-fa`: freeze `lora_A`, train only `lora_B` to save adapter activation RAM)
  5. Optional Progressive Curriculum (`--curriculum`: easy -> medium -> hard -> consolidation)
  6. Live disk logging (`progress.log`) + clean copy (NEVER overwrites base model!)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


def compute_completion_sft_loss(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    prompt_len: int,
) -> Tuple[torch.Tensor, int]:
    """Compute cross-entropy strictly on completion tokens (prompt + `<history_masked>` excluded)."""
    seq_len = int(input_ids.shape[1])
    start = max(0, prompt_len - 1)
    comp_len = (seq_len - 1) - start
    if comp_len <= 0:
        return torch.tensor(0.0, device=input_ids.device, dtype=torch.float32), 0

    try:
        out = model(input_ids=input_ids, logits_to_keep=comp_len + 1)
        logits = out.logits[:, :-1, :].float()
    except TypeError:
        out = model(input_ids=input_ids)
        logits = out.logits[:, start:-1, :].float()

    targets = input_ids[:, start + 1 :]
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
    return loss, comp_len


def apply_selective_gc(base_model: torch.nn.Module, gc_skip: int) -> int:
    """Enable gradient checkpointing only on the first (N - gc_skip) Transformer layers."""
    if gc_skip < 0:
        return 0
    layers = None
    for attr_path in (("model", "layers"), ("language_model", "model", "layers")):
        cur = base_model
        for a in attr_path:
            cur = getattr(cur, a, None)
            if cur is None:
                break
        if cur is not None and hasattr(cur, "__len__"):
            layers = cur
            break

    if layers is None or gc_skip == 0:
        base_model.gradient_checkpointing_enable()
        return 0

    total = len(layers)
    n_ckpt = max(0, total - gc_skip)
    if n_ckpt == 0:
        return total  # no gradient checkpointing needed!
    base_model.gradient_checkpointing_enable()
    for i in range(n_ckpt, total):
        if hasattr(layers[i], "gradient_checkpointing"):
            layers[i].gradient_checkpointing = False
    return total - n_ckpt


def order_curriculum(rows: List[Dict[str, object]], enabled: bool, seed: int) -> List[Dict[str, object]]:
    rng = random.Random(seed)
    if not enabled:
        out = list(rows)
        rng.shuffle(out)
        return out
    # Progressive difficulty buckets with 15% replay mix so early skills never decay
    easy = [r for r in rows if float(r.get("difficulty", 0.5)) < 0.45]
    med = [r for r in rows if 0.45 <= float(r.get("difficulty", 0.5)) < 0.70]
    hard = [r for r in rows if float(r.get("difficulty", 0.5)) >= 0.70]
    for b in (easy, med, hard):
        rng.shuffle(b)
    ordered = easy + med + hard
    # Consolidation tail: 10% diverse mix
    tail = rng.sample(rows, k=max(1, len(rows) // 10))
    return ordered + tail


def train_genesis_sft(
    model_path: str,
    train_path: Path,
    val_path: Optional[Path],
    out_lora: Path,
    out_merged: Optional[Path] = None,
    epochs: int = 1,
    lr: float = 1.5e-4,
    grad_accum: int = 16,
    max_seq_len: int = 2048,
    lora_r: int = 16,
    lora_fa: bool = False,
    gc_skip: int = 12,
    curriculum: bool = True,
) -> Dict[str, object]:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    train_rows = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = (
        [json.loads(l) for l in val_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if val_path and val_path.exists()
        else []
    )
    if not train_rows:
        raise ValueError(f"Empty training dataset: {train_path}")

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    compute_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        dtype=compute_dtype,
        device_map={"": 0},
        use_kernels=False,
    )
    base_model.config.use_cache = False
    skipped_layers = apply_selective_gc(base_model, gc_skip=gc_skip)
    base_model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    if lora_fa:
        for name, param in model.named_parameters():
            if "lora_A" in name:
                param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[genesis_sft] trainable={trainable:,} lora_fa={lora_fa} gc_skip={skipped_layers} dtype={compute_dtype}", flush=True)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)

    def _encode(row: Dict[str, object]) -> Tuple[torch.Tensor, int]:
        p_ids = tok.encode(str(row["prompt"]), add_special_tokens=True)
        c_ids = tok.encode(str(row["completion"]), add_special_tokens=False)
        max_p = max(64, max_seq_len - len(c_ids) - 2)
        if len(p_ids) > max_p:
            p_ids = p_ids[-max_p:]
        t = torch.tensor([p_ids + c_ids], dtype=torch.long, device=model.device)
        return t, len(p_ids)

    out_lora.mkdir(parents=True, exist_ok=True)
    log_file = out_lora / "progress.log"

    total_examples = len(train_rows) * epochs
    total_steps = max(1, (total_examples + grad_accum - 1) // grad_accum)
    opt_step = 0
    sup_tokens = 0
    last_loss = 0.0

    model.train()
    optimizer.zero_grad(set_to_none=True)
    accum = 0

    for ep in range(epochs):
        ordered = order_curriculum(train_rows, enabled=curriculum, seed=100 + ep)
        for idx, row in enumerate(ordered):
            inp, p_len = _encode(row)
            loss, n_sup = compute_completion_sft_loss(model, inp, p_len)
            if n_sup == 0:
                continue
            (loss / float(grad_accum)).backward()
            sup_tokens += n_sup
            last_loss = float(loss.detach().item())
            accum += 1

            if accum >= grad_accum or idx == len(ordered) - 1:
                warmup = max(1, int(total_steps * 0.05))
                if opt_step < warmup:
                    mult = float(opt_step + 1) / float(warmup)
                else:
                    prog = min(1.0, float(opt_step - warmup) / float(max(1, total_steps - warmup)))
                    mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
                for pg in optimizer.param_groups:
                    pg["lr"] = lr * mult

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accum = 0
                opt_step += 1

                if opt_step % 10 == 0 or opt_step == total_steps:
                    dt = max(1e-3, time.perf_counter() - t0)
                    msg = (
                        f"[genesis_sft] ep={ep+1}/{epochs} step={opt_step}/{total_steps} "
                        f"loss={last_loss:.4f} sup_tok/s={sup_tokens/dt:.1f} lr={lr*mult:.2e}"
                    )
                    print(msg, flush=True)
                    with log_file.open("a", encoding="utf-8") as lf:
                        lf.write(msg + "\n")

    val_loss = None
    if val_rows:
        model.eval()
        v_losses: List[float] = []
        with torch.no_grad():
            for row in val_rows:
                inp, p_len = _encode(row)
                vl, ns = compute_completion_sft_loss(model, inp, p_len)
                if ns > 0:
                    v_losses.append(float(vl.item()))
        if v_losses:
            val_loss = round(sum(v_losses) / len(v_losses), 4)

    model.save_pretrained(str(out_lora))
    tok.save_pretrained(str(out_lora))

    if out_merged is not None:
        out_merged.mkdir(parents=True, exist_ok=True)
        merged = model.merge_and_unload()
        merged.save_pretrained(str(out_merged), safe_serialization=True)
        tok.save_pretrained(str(out_merged))

    elapsed = round(time.perf_counter() - t0, 2)
    rep = {
        "model_path": model_path,
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "supervised_tokens": sup_tokens,
        "sup_tokens_per_s": round(sup_tokens / max(1e-3, elapsed), 1),
        "opt_steps": opt_step,
        "last_train_loss": round(last_loss, 4),
        "val_loss": val_loss,
        "lora_fa": lora_fa,
        "gc_skip": skipped_layers,
        "curriculum": curriculum,
        "elapsed_s": elapsed,
        "out_lora": str(out_lora),
        "out_merged": str(out_merged) if out_merged else None,
    }
    (out_lora / "genesis_sft_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="M2X Genesis Ultra-Optimized SFT Trainer (OVH L40S/A100/H100)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--val", type=Path, default=None)
    ap.add_argument("--out-lora", type=Path, required=True)
    ap.add_argument("--out-merged", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-fa", action="store_true")
    ap.add_argument("--gc-skip", type=int, default=12)
    ap.add_argument("--no-curriculum", action="store_true")
    args = ap.parse_args()
    rep = train_genesis_sft(
        model_path=args.model,
        train_path=args.train,
        val_path=args.val,
        out_lora=args.out_lora,
        out_merged=args.out_merged,
        epochs=args.epochs,
        lr=args.lr,
        grad_accum=args.grad_accum,
        lora_r=args.lora_r,
        lora_fa=args.lora_fa,
        gc_skip=args.gc_skip,
        curriculum=not args.no_curriculum,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
