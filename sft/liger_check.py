"""Liger kernels: same loss as the reference path? how much faster? (run on the Linux training box)

    python sft/liger_check.py --data data/sft/v1
"""
import argparse, os, random, sys, time, types
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--n", type=int, default=12, help="micro-batches timed")
a = ap.parse_args()
args = types.SimpleNamespace(model=T.MODEL, bf16=True, lora_r=16)
tok, model = T.load_model(args)
head = T.WakeHead(model.config.hidden_size).cuda()
cw = torch.ones(4, device="cuda")
rows = T.load_jsonl(os.path.join(a.data, "val.jsonl"))
rows = random.Random(0).sample(rows, 64)
ch = [c for s in rows for c in T.encode(tok, s, 16384)]
bs = T.batches(ch, 16384, random.Random(0), pool_size=4096)[: a.n]
pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
model.train()


def run():
    torch.manual_seed(0)
    losses, tok_n = [], 0
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.time()
    for b in bs:
        batch = T.collate(ch, b, pad, "cuda")
        loss, lm, *_ = T.step_loss(model, head, batch, 0.5, cw)
        loss.backward()
        model.zero_grad(set_to_none=True); head.zero_grad(set_to_none=True)
        losses.append(lm.item()); tok_n += batch[0].numel()
    torch.cuda.synchronize()
    return losses, tok_n / (time.time() - t), torch.cuda.max_memory_allocated() / 2**30


for m in model.modules():                      # dropout off so both paths see the same function
    if isinstance(m, torch.nn.Dropout):
        m.p = 0.0
run()                                          # warm-up
ref, v0, m0 = run()
print("liger patched:", T.apply_liger(model))
run()                                          # triton compile
lig, v1, m1 = run()
d = max(abs(x - y) for x, y in zip(ref, lig))
print(f"ref   {v0:,.0f} tok/s  peak {m0:.1f} GB")
print(f"liger {v1:,.0f} tok/s  peak {m1:.1f} GB  -> x{v1 / v0:.2f}")
print(f"max |loss diff| {d:.4f}  (ref losses {[round(x, 3) for x in ref[:4]]} / liger {[round(x, 3) for x in lig[:4]]})")
