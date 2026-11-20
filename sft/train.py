"""SFT on K2-Horizon-3.7B or a MoE base (Granite-4.0-H, Ling-3.0): (Q)LoRA, loss only on the model's own lines, wake
head trained jointly.

Reads `sft/build.py` output (train/val.jsonl + manifest.json). Built for an 8 GB GPU (RTX 4070 Laptop):
- base in 4-bit NF4 (bitsandbytes), bf16 compute, LoRA on every projection, gradient checkpointing;
- the 250k-vocab head is only applied to **target** positions, in chunks (full logits of 4k tokens = 4 GB);
- length-bucketed batches with padding (no packing: no attention across unrelated episodes);
- samples longer than `--max-len` are cut into consecutive chunks (pilot only; long windows ~10k tokens).

Wake head: MLP(hidden -> 256 -> 4) on the last hidden state at the end of each labelled code line, weighted
cross-entropy with `manifest.wake_class_weights`, loss = LM + `--wake-w` * wake.

    sft/.venv/Scripts/python sft/train.py --data data/sft/test --out runs/sft_pilot [--max-steps 50]

Other bases: `--model ibm-granite/granite-4.0-h-tiny` / `inclusionAI/Ling-3.0-tiny` (needs `fla` = Linux). LoRA targets
are found per architecture (`--lora-targets auto`: every Linear except lm_head, routers and routed experts; routed
experts with `--lora-experts`). Val loss is also reported in bits per target character (`val_bpc`), the only number
comparable across tokenizers. `--layers N` keeps the first N layers (smoke test of a model too big for the GPU).
"""
import argparse
import json
import math
import os
import random
import shutil
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

MODEL = "IFM/K2-Horizon-3.7B"
WAKE_Y = ["none", "think", "act", "say"]
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]   # K2 (dense)
LOOSE_SDPA = {"granitemoehybrid", "bailing_hybrid", "bailing_moe_v3"}   # own attention paths: no SDPA kernel forcing


# ================================================================ data
def load_jsonl(path, limit=None):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    return rows[:limit] if limit else rows


def encode(tok, s, max_len):
    """Sample -> list of chunks {ids, labels, wake_pos, wake_y}. Token is a target if it starts inside a span."""
    enc = tok(s["text"], return_offsets_mapping=True, add_special_tokens=False)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    spans = s["targets"]
    labels, tch, j = [], [], 0
    for (a, b), t in zip(offs, ids):
        while j < len(spans) and spans[j][1] <= a:
            j += 1
        on = j < len(spans) and spans[j][0] <= a < spans[j][1]
        labels.append(t if on else -100)
        tch.append(b - a if on else 0)
    # wake label at the token that ends the labelled line (last token with start < pos)
    ends = [b for _, b in offs]
    wake = []
    k = 0
    for pos, y in s["wake"]:
        while k + 1 < len(offs) and offs[k + 1][0] < pos:
            k += 1
        if k < len(offs) and ends[k] >= pos - 1:
            wake.append((k, WAKE_Y.index(y)))
    # prefix = what the tokenizer itself adds (K2: BOS; Granite/Ling: nothing), as llama-server does at inference
    a, b = tok("x")["input_ids"], tok("x", add_special_tokens=False)["input_ids"]
    bos = a[:len(a) - len(b)] if a[len(a) - len(b):] == b else []
    out = []
    n = max_len - len(bos)
    for c in range(0, len(ids), n):
        ch_ids = bos + ids[c:c + n]
        ch_lab = [-100] * len(bos) + labels[c:c + n]
        ch_w = [(p - c + len(bos), y) for p, y in wake if c <= p < c + n]
        if any(l != -100 for l in ch_lab) or ch_w:
            # chars of the targets that get a loss (without BOS the first token of a chunk is never predicted)
            ch_c = sum(tch[c:c + n]) if bos else sum(tch[c + 1:c + n])
            out.append(dict(ids=ch_ids, labels=ch_lab, wake=ch_w, chars=ch_c))
    return out


def batches(chunks, tok_budget, rng, shuffle=True, pool_size=256):
    """Length-bucketed batches: sort by length in shuffled pools, cut at `tok_budget` padded tokens.

    Batches are shuffled again afterwards, so a bigger pool only cuts padding (v1 data: 256 -> 17.9 % padded
    tokens, 4096 -> 2.1 %), the training order stays random."""
    idx = list(range(len(chunks)))
    if shuffle:
        rng.shuffle(idx)
    out = []
    for p in range(0, len(idx), pool_size):
        pool = sorted(idx[p:p + pool_size], key=lambda i: len(chunks[i]["ids"]))
        cur = []
        for i in pool:
            L = len(chunks[i]["ids"])
            if cur and max(L, max(len(chunks[x]["ids"]) for x in cur)) * (len(cur) + 1) > tok_budget:
                out.append(cur)
                cur = []
            cur.append(i)
        if cur:
            out.append(cur)
    if shuffle:
        rng.shuffle(out)
    return out


def collate(chunks, b, pad_id, device):
    L = max(len(chunks[i]["ids"]) for i in b)
    ids = torch.full((len(b), L), pad_id, dtype=torch.long)
    lab = torch.full((len(b), L), -100, dtype=torch.long)
    att = torch.zeros((len(b), L), dtype=torch.long)
    wb, wp, wy = [], [], []
    for r, i in enumerate(b):
        c = chunks[i]
        n = len(c["ids"])
        ids[r, :n] = torch.tensor(c["ids"])
        lab[r, :n] = torch.tensor(c["labels"])
        att[r, :n] = 1
        for p, y in c["wake"]:
            wb.append(r)
            wp.append(p)
            wy.append(y)
    t = lambda x: torch.tensor(x, dtype=torch.long, device=device)
    return ids.to(device), lab.to(device), att.to(device), (t(wb), t(wp), t(wy))


# ================================================================ model
class WakeHead(nn.Module):
    def __init__(self, d, h=256, n=len(WAKE_Y)):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, n))

    def forward(self, x):
        return self.net(x.float())


def lora_targets(model, args):
    """LoRA target module names. `auto`: every Linear (bnb Linear4bit included) except the LM head, MoE routers
    (gate/router layers whose output is the expert count) and, unless `--lora-experts`, routed experts.
    Granite's routed experts are fused 3D parameters (not Linear): `--lora-experts` adds them as target_parameters."""
    if args.lora_targets != "auto":
        return args.lora_targets.split(","), []
    n_exp = {getattr(model.config, k, None) for k in ("num_experts", "num_local_experts", "n_routed_experts")} - {None}
    mods, params = set(), set()
    for name, m in model.named_modules():
        if not isinstance(m, nn.Linear) and type(m).__name__ not in ("Linear4bit", "Linear8bitLt"):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf == "lm_head" or "router" in name or (m.out_features in n_exp and "gate" in name):
            continue
        if ".experts." in name and not args.lora_experts:
            continue
        mods.add(leaf)
    if args.lora_experts:
        for name, p in model.named_parameters():
            if p.dim() == 3 and ".experts." in name:
                params.add(name.rsplit(".", 1)[-1])
    # a leaf name shared by a routed expert and a kept module (Ling: shared_experts.gate_proj vs experts.N.gate_proj)
    # would also hit the experts: use full-path regex instead
    if not args.lora_experts:
        clash = {n.rsplit(".", 1)[-1] for n, _ in model.named_modules() if ".experts." in n} & mods
        if clash:
            alt = "|".join(sorted(mods))
            return rf"^(?!.*\.experts\.\d+\.).*\.({alt})$", sorted(params)
    return sorted(mods), sorted(params)


def load_model(args):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    q = None if args.bf16 else BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True, llm_int8_skip_modules=["lm_head"])
    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    if args.layers:
        cfg.num_hidden_layers = args.layers
        for k in ("layer_types", "layers_block_type"):
            if isinstance(getattr(cfg, k, None), list):
                setattr(cfg, k, getattr(cfg, k)[:args.layers])
    model = AutoModelForCausalLM.from_pretrained(args.model, config=cfg, trust_remote_code=True, quantization_config=q,
                                                 dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    model.config.use_cache = False
    # No flash SDPA on Windows builds, and the memory-efficient kernel rejects `enable_gqa`: transformers would then
    # silently use the math kernel (full L x L fp32 scores, 2 GB per layer at 4k -> OOM). Repeat K/V heads instead;
    # step_loss forces the memory-efficient kernel so a fallback errors out instead of crawling.
    import transformers.integrations.sdpa_attention as sa
    sa.use_gqa_in_sdpa = lambda *a, **k: False
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    k2 = args.lora_targets == "auto" and "K2" in args.model
    mods, params = (LORA_TARGETS, []) if k2 else lora_targets(model, args)
    lc = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0 if params else 0.05,
                    target_modules=mods, target_parameters=params or None, task_type="CAUSAL_LM")
    model = get_peft_model(model, lc)
    if args.gc_skip:        # big GPU: no recompute on the last N decoder layers (faster, more activation memory)
        layers = [m for m in model.modules()
                  if hasattr(m, "gradient_checkpointing") and not callable(m.gradient_checkpointing)]
        for m in layers[-args.gc_skip:]:
            m.gradient_checkpointing = False
    model.m2x_targets = dict(modules=mods, parameters=params)
    return tok, model


def apply_liger(model):
    """Swap K2's RMSNorm (1 group), SwiGLU and RoPE for Liger's fused Triton kernels (Linux only). Same math;
    check with `sft/liger_check.py` (loss equal to ~1e-3, speed)."""
    import sys
    from liger_kernel.transformers.functional import liger_rms_norm, liger_rope, liger_swiglu
    n = {"rms": 0, "mlp": 0}
    for m in model.modules():
        cn = type(m).__name__
        if cn.endswith("RMSNorm") and getattr(m, "n_groups", 1) == 1:
            m.forward = (lambda x, m=m: liger_rms_norm(x, m.weight, m.variance_epsilon, 0.0, "gemma", False))
            n["rms"] += 1
        elif cn.endswith("MLP") and hasattr(m, "gate_proj") and m.config.hidden_act == "silu":
            m.forward = (lambda x, m=m: m.down_proj(liger_swiglu(m.gate_proj(x), m.up_proj(x))))
            n["mlp"] += 1
    mod = sys.modules[type(model.get_base_model() if hasattr(model, "get_base_model") else model).__module__]
    mod.apply_rotary_pos_emb = lambda q, k, cos, sin, position_ids=None, unsqueeze_dim=1: liger_rope(q, k, cos, sin)
    return n


def set_gc(model, on):
    """Toggle per-layer gradient checkpointing (transformers GradientCheckpointingLayer flag) without re-wrapping."""
    for m in model.modules():
        if hasattr(m, "gradient_checkpointing") and not callable(m.gradient_checkpointing):
            m.gradient_checkpointing = on


def _chunk_ce(w, h, y, scale=1.0):
    return F.cross_entropy(F.linear(h, w).float() * scale, y, reduction="sum")


def lm_loss(lm_head, hidden, labels, chunk=512, scale=1.0):
    """Next-token CE on target positions only, the vocab projection done in chunks.

    Each chunk is checkpointed: its 250k-wide logits are recomputed in backward instead of kept, so only one
    chunk of logits (~0.5 GB fp32 at 512) is alive at a time (8 GB GPU)."""
    h = hidden[:, :-1]
    y = labels[:, 1:]
    sel = y != -100
    h, y = h[sel], y[sel]
    if y.numel() == 0:
        return hidden.sum() * 0, 0
    tot = 0.0
    for c in range(0, y.numel(), chunk):
        hc, yc = h[c:c + chunk], y[c:c + chunk]
        if torch.is_grad_enabled():
            tot = tot + checkpoint(_chunk_ce, lm_head.weight, hc, yc, scale, use_reentrant=False)
        else:
            tot = tot + _chunk_ce(lm_head.weight, hc, yc, scale)
    return tot / y.numel(), y.numel()


def step_loss(model, head, batch, wake_w, class_w):
    ids, lab, att, (wb, wp, wy) = batch
    base = model.get_base_model()
    # Right padding + causal attention: real tokens never attend to pads and pads carry no target, so no padding
    # mask is needed. Passing one makes SDPA fall back to the math kernel (full L x L scores: OOM at 4k on 8 GB).
    if base.config.model_type in LOOSE_SDPA:
        out = base.get_decoder()(input_ids=ids)
    else:
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            out = base.get_decoder()(input_ids=ids)
    hid = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    scale = 1.0 / (getattr(base.config, "logits_scaling", None) or 1.0)     # Granite divides its logits
    lm, ntok = lm_loss(base.get_output_embeddings(), hid, lab, scale=scale)
    wl, nw, pred = torch.zeros((), device=ids.device), 0, None
    if wy.numel():
        logits = head(hid[wb, wp])
        wl = F.cross_entropy(logits, wy, weight=class_w)
        nw = wy.numel()
        pred = logits.argmax(-1)
    return lm + wake_w * wl, lm, wl, ntok, nw, pred


@torch.no_grad()
def evaluate(model, head, chunks, args, class_w, device, pad_id):
    model.eval()
    head.eval()
    tot_lm, tot_tok, tot_w, tot_nw, hits = 0.0, 0, 0.0, 0, 0
    chars = sum(c["chars"] for c in chunks)
    conf = [[0] * 4 for _ in range(4)]
    for b in batches(chunks, args.tok_budget, random.Random(0), shuffle=False):
        batch = collate(chunks, b, pad_id, device)
        _, lm, wl, ntok, nw, pred = step_loss(model, head, batch, args.wake_w, class_w)
        tot_lm += float(lm) * ntok
        tot_tok += ntok
        if nw:
            wy = batch[3][2]
            for a, p in zip(wy.tolist(), pred.tolist()):
                conf[a][p] += 1
            hits += (pred == wy).sum().item()
            tot_nw += nw
    model.train()
    head.train()
    rec = {y: round(conf[i][i] / max(1, sum(conf[i])), 3) for i, y in enumerate(WAKE_Y)}
    return dict(val_lm=round(tot_lm / max(1, tot_tok), 4), val_bpc=round(tot_lm / max(1, chars) / math.log(2), 4),
                val_tok=tot_tok, wake_acc=round(hits / max(1, tot_nw), 3),
                wake_recall=rec, wake_n=tot_nw)


# ================================================================ checkpoints (resume)
def save_ckpt(args, model, head, opt, sched, st):
    """Full training state in out/ckpt, written to ckpt.tmp then swapped in: a crash (Colab disconnect) mid-save
    leaves the previous checkpoint intact."""
    d = os.path.join(args.out, "ckpt")
    tmp, old = d + ".tmp", d + ".old"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(os.path.join(tmp, "lora"))
    torch.save(head.state_dict(), os.path.join(tmp, "wake_head.pt"))
    torch.save(dict(opt=opt.state_dict(), sched=sched.state_dict(), torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(), **st), os.path.join(tmp, "state.pt"))
    shutil.rmtree(old, ignore_errors=True)
    if os.path.isdir(d):
        os.rename(d, old)
    os.rename(tmp, d)
    shutil.rmtree(old, ignore_errors=True)


def load_ckpt(args, model, head, opt, sched):
    """Restore out/ckpt (or ckpt.old if the swap was interrupted). Returns the saved loop state or None."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    for d in (os.path.join(args.out, "ckpt"), os.path.join(args.out, "ckpt.old")):
        if os.path.exists(os.path.join(d, "state.pt")):
            break
    else:
        return None
    set_peft_model_state_dict(model, load_file(os.path.join(d, "lora", "adapter_model.safetensors")))
    head.load_state_dict(torch.load(os.path.join(d, "wake_head.pt"), map_location="cuda"))
    st = torch.load(os.path.join(d, "state.pt"), map_location="cpu", weights_only=False)
    opt.load_state_dict(st.pop("opt"))
    sched.load_state_dict(st.pop("sched"))
    torch.set_rng_state(st.pop("torch_rng"))
    torch.cuda.set_rng_state(st.pop("cuda_rng"))
    return st


# ================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="output dir of sft/build.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--tok-budget", type=int, default=4096, help="padded tokens per micro-batch")
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--wake-w", type=float, default=0.5)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=0, help="save the full training state every N steps (out/ckpt)")
    ap.add_argument("--resume", action="store_true", help="continue from out/ckpt if present (same data and args)")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--val-limit", type=int, default=64, help="val samples, drawn at random (seeded) over all sources")
    ap.add_argument("--bucket-pool", type=int, default=256, help="length-sorting pool size (4096: ~2 %% padding)")
    ap.add_argument("--limit", type=int, default=0, help="first N train samples (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-mb", action="store_true", help="log every micro-batch (time, shape, peak VRAM)")
    ap.add_argument("--liger", action="store_true", help="Liger fused RMSNorm/SwiGLU/RoPE kernels (Linux + triton)")
    ap.add_argument("--bf16", action="store_true", help="bf16 base instead of 4-bit NF4 (big GPU, no bitsandbytes)")
    ap.add_argument("--lora-targets", default="auto", help="auto (per architecture) or comma-separated module names")
    ap.add_argument("--lora-experts", action="store_true", help="also LoRA the routed MoE experts (slower)")
    ap.add_argument("--gc-skip", type=int, default=0, help="no gradient checkpointing on the last N layers (big GPU)")
    ap.add_argument("--layers", type=int, default=0, help="keep only the first N layers (smoke test)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    log = open(os.path.join(args.out, "log.jsonl"), "a", encoding="utf-8")

    def say(d):
        print(json.dumps(d, ensure_ascii=False), flush=True)
        log.write(json.dumps(d, ensure_ascii=False) + "\n")
        log.flush()

    t0 = time.time()
    tok, model = load_model(args)
    if args.liger:
        say(dict(ev="liger", **apply_liger(model)))
    device = torch.device("cuda")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    man = json.load(open(os.path.join(args.data, "manifest.json"), encoding="utf-8"))
    cw = man.get("wake_class_weights") or {}
    class_w = torch.tensor([cw.get(y, 1.0) for y in WAKE_Y], device=device)
    train = [c for s in load_jsonl(os.path.join(args.data, "train.jsonl"), args.limit or None) for c in encode(tok, s, args.max_len)]
    val_rows = load_jsonl(os.path.join(args.data, "val.jsonl"))
    if args.val_limit and args.val_limit < len(val_rows):
        val_rows = random.Random(args.seed + 1).sample(val_rows, args.val_limit)   # first N = one source only (no wake)
    val = [c for s in val_rows for c in encode(tok, s, args.max_len)]
    head = WakeHead(model.config.hidden_size).to(device)
    n_tok = sum(len(c["ids"]) for c in train)
    n_tgt = sum(sum(l != -100 for l in c["labels"]) for c in train)
    say(dict(ev="lora", trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
             **{k: v if isinstance(v, str) else list(v) for k, v in model.m2x_targets.items()}))
    say(dict(ev="data", train_chunks=len(train), train_tok=n_tok, target_tok=n_tgt, val_chunks=len(val),
             wake=sum(len(c["wake"]) for c in train), load_s=round(time.time() - t0, 1),
             vram_gb=round(torch.cuda.memory_allocated() / 2**30, 2)))

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": params, "lr": args.lr}, {"params": head.parameters(), "lr": args.head_lr}],
                            weight_decay=0.0)
    epoch_b = batches(train, args.tok_budget, rng, pool_size=args.bucket_pool)
    total = args.max_steps or math.ceil(len(epoch_b) * args.epochs / args.accum)
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))
    step, mb, pos = 0, 0, 0
    st = load_ckpt(args, model, head, opt, sched) if args.resume else None
    if st:
        step, mb, pos, epoch_b = st["step"], st["mb"], st["pos"], st["epoch_b"]
        rng.setstate(st["rng"])
        say(dict(ev="resume", step=step, mb=mb, pos=pos))
    say(dict(ev="start", steps=total, micro_batches_per_epoch=len(epoch_b), **{k: v for k, v in vars(args).items()}))
    if not st:
        say(dict(ev="eval", step=0, **evaluate(model, head, val, args, class_w, device, pad_id)))

    model.train()
    agg = dict(lm=0.0, tok=0, wl=0.0, nw=0, t=time.time(), seen=0)
    while step < total:
        if pos >= len(epoch_b):
            epoch_b = batches(train, args.tok_budget, rng, pool_size=args.bucket_pool)
            pos = 0
        b = epoch_b[pos]
        pos += 1
        batch = collate(train, b, pad_id, device)
        loss, lm, wl, ntok, nw, _ = step_loss(model, head, batch, args.wake_w, class_w)
        (loss / args.accum).backward()
        agg["lm"] += lm.item() * ntok
        agg["tok"] += ntok
        agg["wl"] += wl.item() * nw
        agg["nw"] += nw
        agg["seen"] += batch[0].numel()
        mb += 1
        if args.log_mb:
            torch.cuda.synchronize()
            say(dict(ev="mb", mb=mb, shape=list(batch[0].shape), tgt=ntok, s=round(time.time() - agg["t"], 1),
                     vram_peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2)))
        if mb % args.accum:
            continue
        torch.nn.utils.clip_grad_norm_(params + list(head.parameters()), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 5 == 0 or step == total:
            dt = time.time() - agg["t"]
            say(dict(ev="train", step=step, lm=round(agg["lm"] / max(1, agg["tok"]), 4),
                     wake=round(agg["wl"] / max(1, agg["nw"]), 4), lr=sched.get_last_lr()[0],
                     tok_s=round(agg["seen"] / dt), vram_peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2)))
            agg = dict(lm=0.0, tok=0, wl=0.0, nw=0, t=time.time(), seen=0)
        if step % args.eval_every == 0 or step == total:
            say(dict(ev="eval", step=step, **evaluate(model, head, val, args, class_w, device, pad_id)))
        if args.save_every and step % args.save_every == 0 and step < total:
            save_ckpt(args, model, head, opt, sched, dict(step=step, mb=mb, pos=pos, epoch_b=epoch_b, rng=rng.getstate()))
            say(dict(ev="ckpt", step=step))
    model.save_pretrained(os.path.join(args.out, "lora"))
    torch.save(head.state_dict(), os.path.join(args.out, "wake_head.pt"))
    say(dict(ev="done", steps=step, wall_min=round((time.time() - t0) / 60, 1)))


if __name__ == "__main__":
    main()
