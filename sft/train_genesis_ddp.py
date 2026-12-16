"""M2X GENESIS DDP — Multi-GPU (`torchrun --nproc_per_node=4`) Trainer for 4x RTX 4090 / H100.

Launch example on Vast.ai 4x RTX 4090:
  torchrun --nproc_per_node=4 sft/train_genesis_ddp.py \
      --model /workspace/models/full_ministral_sft \
      --train data/genesis_20m/train.jsonl \
      --val data/genesis_20m/val.jsonl \
      --out-lora /workspace/runs/genesis_20m/lora \
      --out-merged /workspace/runs/genesis_20m/merged_hf \
      --lr 2.5e-5 --batch-size 4 --grad-accum 4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from sft.train_genesis_v3_fast import (
    collate_batch,
    compute_sliced_ce_loss,
    make_length_batches,
    tokenize_with_span_mask,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="M2X Genesis Multi-GPU DDP Trainer (4x4090 / H100)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--val", type=Path, default=None)
    ap.add_argument("--out-lora", type=Path, required=True)
    ap.add_argument("--out-merged", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--lora-r", type=int, default=16)
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = rank == 0

    if world_size > 1:
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id or 0

    train_raw = [json.loads(l) for l in args.train.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Deterministic shard per rank
    my_raw = train_raw[rank::world_size]
    my_enc = []
    for r in my_raw:
        ids, lbl = tokenize_with_span_mask(tok, r["text"], r["targets"], max_seq_len=args.max_seq_len)
        if any(x != -100 for x in lbl[1:]):
            my_enc.append((ids, lbl))

    cc_major = torch.cuda.get_device_capability(local_rank)[0]
    dtype = torch.bfloat16 if (cc_major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    vram_gb = torch.cuda.get_device_properties(local_rank).total_memory / (1024 ** 3)
    use_gc = vram_gb < 65.0

    base = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        dtype=dtype,
        device_map={"": local_rank},
        attn_implementation="sdpa",
        use_kernels=False,
    )
    base.config.use_cache = False
    if use_gc:
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    peft_model = get_peft_model(base, lora_cfg)
    model = peft_model
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    # Broadcast initial LoRA weights from rank 0 so all ranks start bit-identical
    if world_size > 1:
        for p in trainable_params:
            dist.broadcast(p.data, src=0)

    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01, fused=True)
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))

    # Synchronize exact batch count across all ranks so all_reduce never deadlocks
    raw_batches = make_length_batches(my_enc, batch_size=args.batch_size, seed=2026 + rank)
    if world_size > 1:
        nb_t = torch.tensor([len(raw_batches)], device=device, dtype=torch.long)
        dist.all_reduce(nb_t, op=dist.ReduceOp.MIN)
        n_batches_sync = int(nb_t.item())
    else:
        n_batches_sync = len(raw_batches)

    total_steps = max(1, (n_batches_sync * args.epochs + args.grad_accum - 1) // args.grad_accum)
    opt_step = 0
    local_tokens = 0
    t_train = time.perf_counter()

    if is_main:
        args.out_lora.mkdir(parents=True, exist_ok=True)
        print(f"[genesis_ddp] world_size={world_size} dtype={dtype} gc={use_gc} bs={args.batch_size}x{args.grad_accum} batches/rank={n_batches_sync} steps={total_steps}", flush=True)

    model.train()
    opt.zero_grad(set_to_none=True)
    accum = 0
    last_loss = 0.0

    for ep in range(args.epochs):
        batches = make_length_batches(my_enc, batch_size=args.batch_size, seed=2026 + ep + rank)[:n_batches_sync]
        for b_idx, batch in enumerate(batches):
            inp, mask, lbl = collate_batch(batch, tok.pad_token_id, device)
            with torch.amp.autocast("cuda", dtype=dtype):
                loss, n_sup = compute_sliced_ce_loss(model, inp, mask, lbl)
            if n_sup > 0:
                scaler.scale(loss / float(args.grad_accum)).backward()
                local_tokens += int(mask.sum().item())
                last_loss = float(loss.detach().item())
            accum += 1

            if accum >= args.grad_accum or b_idx == len(batches) - 1:
                if world_size > 1:
                    for p in trainable_params:
                        if p.grad is not None:
                            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                            p.grad.div_(float(world_size))
                warmup = max(1, int(total_steps * 0.05))
                if opt_step < warmup:
                    mult = float(opt_step + 1) / float(warmup)
                else:
                    prog = min(1.0, float(opt_step - warmup) / float(max(1, total_steps - warmup)))
                    mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = args.lr * mult
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                accum = 0
                opt_step += 1

                if is_main and (opt_step % 5 == 0 or opt_step == total_steps):
                    dt = max(1e-3, time.perf_counter() - t_train)
                    global_tok_s = (local_tokens * world_size) / dt
                    eta_m = ((dt / opt_step) * (total_steps - opt_step)) / 60.0
                    pct = 100.0 * opt_step / total_steps
                    msg = f"[genesis_ddp] step={opt_step}/{total_steps} ({pct:.1f}%) loss={last_loss:.4f} global_tok/s={global_tok_s:.0f} eta={eta_m:.1f}m"
                    print(msg, flush=True)
                    with (args.out_lora / "progress.log").open("a", encoding="utf-8") as lf:
                        lf.write(msg + "\n")
                    (args.out_lora / "status.json").write_text(json.dumps({
                        "stage": "training", "world_size": world_size, "step": opt_step,
                        "total_steps": total_steps, "pct": round(pct, 1),
                        "loss": round(last_loss, 4), "global_tok_per_s": round(global_tok_s, 1),
                        "eta_min": round(eta_m, 2),
                    }, indent=2), encoding="utf-8")

    if world_size > 1:
        dist.barrier()

    if is_main:
        peft_model.save_pretrained(str(args.out_lora))
        tok.save_pretrained(str(args.out_lora))
        if args.out_merged is not None:
            args.out_merged.mkdir(parents=True, exist_ok=True)
            merged = peft_model.merge_and_unload()
            merged.save_pretrained(str(args.out_merged), safe_serialization=True)
            tok.save_pretrained(str(args.out_merged))
        rep = {
            "world_size": world_size, "steps": opt_step, "last_loss": round(last_loss, 4),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "out_lora": str(args.out_lora), "out_merged": str(args.out_merged) if args.out_merged else None,
        }
        (args.out_lora / "genesis_ddp_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2), flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
