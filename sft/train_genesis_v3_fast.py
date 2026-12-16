"""M2X GENESIS v3 — Ultra-Fast Multi-Turn SFT Trainer for Colab Ultra H100 / A100 (40-80 GB).

Speed & Quality Optimizations:
  1. Native `{text, targets}` multi-turn character-span supervision (100% aligned with v3c & bench/run.py).
  2. Hidden-state slicing BEFORE `lm_head`: projects ONLY supervised target tokens through the 131,072
     vocab (cuts lm_head + CE memory/compute by ~3-5x on long multi-turn Minecraft episodes!).
  3. True length-grouped mini-batching (`batch_size=4` on A100/H100 + SDPA FlashAttention + bf16).
  4. Adaptive gradient checkpointing: disabled automatically on 70+ GB GPUs (H100/A100-80GB) for
     maximum tokens/s, enabled selectively on <=48 GB GPUs.
  5. Gentle corrective LR (`2.5e-5` default) on clean `full_ministral_sft` so v1 skills never regress.
  6. Real-time live progress (`progress.log` + `status.json` with exact step/total, loss, tok/s, ETA).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


def tokenize_with_span_mask(
    tok: Any,
    text: str,
    targets: List[List[int]],
    max_seq_len: int = 2048,
) -> Tuple[List[int], List[int]]:
    """Tokenize `text` by exact character-span chunks (works on Tekken/MistralCommonBackend without offset_mapping)."""
    spans = sorted((max(0, int(s)), min(len(text), int(e))) for s, e in targets if e > s)
    ids: List[int] = []
    labels: List[int] = []
    if tok.bos_token_id is not None:
        ids.append(int(tok.bos_token_id))
        labels.append(-100)

    cursor = 0
    for ts, te in spans:
        if ts < cursor:
            ts = cursor
        if ts > cursor:
            pre = tok.encode(text[cursor:ts], add_special_tokens=False)
            ids.extend(pre)
            labels.extend([-100] * len(pre))
        if te > ts:
            tgt = tok.encode(text[ts:te], add_special_tokens=False)
            ids.extend(tgt)
            labels.extend(tgt)
        cursor = max(cursor, te)
        if len(ids) >= max_seq_len:
            break

    if cursor < len(text) and len(ids) < max_seq_len:
        tail = tok.encode(text[cursor:], add_special_tokens=False)
        ids.extend(tail)
        labels.extend([-100] * len(tail))

    return ids[:max_seq_len], labels[:max_seq_len]


def compute_sliced_ce_loss(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
) -> Tuple[torch.Tensor, int]:
    """Project ONLY supervised target positions through `lm_head` (massive 131k-vocab speedup)."""
    # Shift labels by 1 for causal LM next-token prediction
    shift_labels = labels[:, 1:]  # [B, T-1]
    sup_mask = shift_labels != -100
    n_sup = int(sup_mask.sum().item())
    if n_sup == 0:
        return input_ids.new_tensor(0.0, dtype=torch.float32), 0

    # Extract backbone hidden states without materializing full [B, T, 131072] logits
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(inner, "model", None) or getattr(getattr(inner, "language_model", None), "model", None)
    lm_head = getattr(inner, "lm_head", None)

    if backbone is not None and lm_head is not None:
        out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        h = out.last_hidden_state[:, :-1, :]  # [B, T-1, D]
        h_sup = h[sup_mask]                   # [N_sup, D]
        y_sup = shift_labels[sup_mask]        # [N_sup]
        # Chunked lm_head projection (512 tokens/chunk) to keep peak VRAM tiny even at batch_size=8
        total_loss = h.new_tensor(0.0, dtype=torch.float32)
        chunk = 512
        for i in range(0, n_sup, chunk):
            logits_c = lm_head(h_sup[i : i + chunk]).float()
            total_loss = total_loss + F.cross_entropy(logits_c, y_sup[i : i + chunk], reduction="sum")
        return total_loss / float(n_sup), n_sup

    # Fallback if architecture differs
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = out.logits[:, :-1, :][sup_mask].float()
    return F.cross_entropy(logits, shift_labels[sup_mask]), n_sup


def make_length_batches(
    encoded: List[Tuple[List[int], List[int]]],
    batch_size: int,
    seed: int,
) -> List[List[Tuple[List[int], List[int]]]]:
    """Sort by length with mild noise so batches have minimal padding overhead."""
    rng = random.Random(seed)
    noisy = [(len(ids) + rng.randint(-64, 64), (ids, lbl)) for ids, lbl in encoded]
    noisy.sort(key=lambda x: x[0])
    batches = [
        [item for _, item in noisy[i : i + batch_size]]
        for i in range(0, len(noisy), batch_size)
    ]
    rng.shuffle(batches)
    return batches


def collate_batch(
    batch: List[Tuple[List[int], List[int]]],
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(ids) for ids, _ in batch)
    # Pad to multiple of 8 for Tensor Core efficiency
    max_len = ((max_len + 7) // 8) * 8
    bsz = len(batch)
    inp = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, max_len), dtype=torch.long)
    lbl = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i, (ids, l) in enumerate(batch):
        n = len(ids)
        inp[i, :n] = torch.tensor(ids, dtype=torch.long)
        mask[i, :n] = 1
        lbl[i, :n] = torch.tensor(l, dtype=torch.long)
    return inp.to(device, non_blocking=True), mask.to(device, non_blocking=True), lbl.to(device, non_blocking=True)


def train_genesis_v3(
    model_path: str,
    train_path: Path,
    val_path: Optional[Path],
    out_lora: Path,
    out_merged: Optional[Path] = None,
    epochs: int = 1,
    lr: float = 2.5e-5,
    batch_size: int = 4,
    grad_accum: int = 8,
    max_seq_len: int = 2048,
    lora_r: int = 16,
) -> Dict[str, Any]:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id or 0

    print("[genesis_v3] Pre-tokenizing train & val datasets...", flush=True)
    train_raw = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_enc = []
    for r in train_raw:
        ids, lbl = tokenize_with_span_mask(tok, r["text"], r["targets"], max_seq_len=max_seq_len)
        if any(x != -100 for x in lbl[1:]):
            train_enc.append((ids, lbl))

    val_enc = []
    if val_path and val_path.exists():
        val_raw = [json.loads(l) for l in val_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in val_raw:
            ids, lbl = tokenize_with_span_mask(tok, r["text"], r["targets"], max_seq_len=max_seq_len)
            if any(x != -100 for x in lbl[1:]):
                val_enc.append((ids, lbl))

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    cc_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
    # True hardware BF16 Tensor Cores only exist on Ampere (sm_80) and newer; Volta/Turing use native FP16 Tensor Cores!
    use_bf16 = torch.cuda.is_available() and (cc_major >= 8) and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = torch.cuda.is_available() and (dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    # Auto-tune batch size & checkpointing for H100/A100 80GB vs V100S 32GB / T4 16GB
    use_gc = vram_gb < 65.0
    if vram_gb >= 70.0 and batch_size < 4:
        batch_size = 4

    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        dtype=dtype,
        device_map={"": 0},
        attn_implementation="sdpa",
        use_kernels=False,
    )
    base_model.config.use_cache = False
    if use_gc:
        base_model.gradient_checkpointing_enable()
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
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[genesis_v3] GPU={vram_gb:.1f}GB dtype={dtype} gc={use_gc} bs={batch_size} accum={grad_accum} "
        f"train={len(train_enc)} val={len(val_enc)} trainable={trainable:,}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
        fused=torch.cuda.is_available(),
    )

    out_lora.mkdir(parents=True, exist_ok=True)
    log_path = out_lora / "progress.log"
    status_path = out_lora / "status.json"

    batches_per_ep = (len(train_enc) + batch_size - 1) // batch_size
    total_steps = max(1, (batches_per_ep * epochs + grad_accum - 1) // grad_accum)
    opt_step = 0
    sup_tokens = 0
    total_tokens = 0
    last_loss = 0.0
    t_train = time.perf_counter()

    model.train()
    optimizer.zero_grad(set_to_none=True)
    accum = 0

    for ep in range(epochs):
        batches = make_length_batches(train_enc, batch_size=batch_size, seed=2026 + ep)
        for b_idx, batch in enumerate(batches):
            inp, mask, lbl = collate_batch(batch, tok.pad_token_id, model.device)
            with torch.amp.autocast("cuda", dtype=dtype, enabled=torch.cuda.is_available()):
                loss, n_sup = compute_sliced_ce_loss(model, inp, mask, lbl)
            if n_sup == 0:
                continue
            scaler.scale(loss / float(grad_accum)).backward()
            sup_tokens += n_sup
            total_tokens += int(mask.sum().item())
            last_loss = float(loss.detach().item())
            accum += 1

            if accum >= grad_accum or b_idx == len(batches) - 1:
                warmup = max(1, int(total_steps * 0.06))
                if opt_step < warmup:
                    mult = float(opt_step + 1) / float(warmup)
                else:
                    prog = min(1.0, float(opt_step - warmup) / float(max(1, total_steps - warmup)))
                    mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
                for pg in optimizer.param_groups:
                    pg["lr"] = lr * mult

                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                accum = 0
                opt_step += 1

                if opt_step % 5 == 0 or opt_step == total_steps:
                    dt = max(1e-3, time.perf_counter() - t_train)
                    eta_s = (dt / opt_step) * (total_steps - opt_step)
                    pct = 100.0 * opt_step / total_steps
                    msg = (
                        f"[genesis_v3] step={opt_step}/{total_steps} ({pct:.1f}%) "
                        f"loss={last_loss:.4f} tok/s={total_tokens/dt:.0f} sup_tok/s={sup_tokens/dt:.0f} "
                        f"eta={eta_s/60:.1f}m lr={lr*mult:.2e}"
                    )
                    print(msg, flush=True)
                    with log_path.open("a", encoding="utf-8") as lf:
                        lf.write(msg + "\n")
                    status_path.write_text(json.dumps({
                        "stage": "training",
                        "step": opt_step,
                        "total_steps": total_steps,
                        "pct": round(pct, 1),
                        "loss": round(last_loss, 4),
                        "tok_per_s": round(total_tokens / dt, 1),
                        "sup_tok_per_s": round(sup_tokens / dt, 1),
                        "eta_min": round(eta_s / 60.0, 2),
                    }, indent=2), encoding="utf-8")

    # Validation
    val_loss = None
    if val_enc:
        model.eval()
        v_losses: List[float] = []
        with torch.no_grad():
            for batch in make_length_batches(val_enc, batch_size=batch_size, seed=0):
                inp, mask, lbl = collate_batch(batch, tok.pad_token_id, model.device)
                vl, ns = compute_sliced_ce_loss(model, inp, mask, lbl)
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
        "train_examples": len(train_enc),
        "val_examples": len(val_enc),
        "total_tokens": total_tokens,
        "supervised_tokens": sup_tokens,
        "tok_per_s": round(total_tokens / max(1e-3, time.perf_counter() - t_train), 1),
        "sup_tok_per_s": round(sup_tokens / max(1e-3, time.perf_counter() - t_train), 1),
        "opt_steps": opt_step,
        "last_train_loss": round(last_loss, 4),
        "val_loss": val_loss,
        "lr": lr,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "elapsed_s": elapsed,
        "out_lora": str(out_lora),
        "out_merged": str(out_merged) if out_merged else None,
    }
    (out_lora / "genesis_v3_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    status_path.write_text(json.dumps({"stage": "done", **rep}, indent=2), encoding="utf-8")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="M2X Genesis v3 Ultra-Fast Trainer (H100/A100)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--val", type=Path, default=None)
    ap.add_argument("--out-lora", type=Path, required=True)
    ap.add_argument("--out-merged", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--lora-r", type=int, default=16)
    args = ap.parse_args()
    rep = train_genesis_v3(
        model_path=args.model,
        train_path=args.train,
        val_path=args.val,
        out_lora=args.out_lora,
        out_merged=args.out_merged,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_seq_len=args.max_seq_len,
        lora_r=args.lora_r,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
