"""Surgery step 0b: which K2 layers can go (M2X_DESIGN.md §2.1.2, 36 -> ~28).

Two measures per decoder layer, on our own stream data (loss on the model's lines only) and on general text:
- Block Influence (ShortGPT): BI_i = 1 - mean cos(h_in, h_out) over tokens. Low BI = the layer barely moves the state.
- Ablation: remove layer i alone, measure the loss increase (stream targets / general text).
Then joint candidates of `--drop` layers are evaluated (lowest BI, lowest ablation, greedy, best contiguous block),
because removing several layers is not additive.

Runs on the 8 GB RTX 4070 Laptop (K2 in 4-bit NF4, ~25 min with the defaults):

    sft/.venv/Scripts/python surgery/layers.py --stream "data/clean_v3/fam_*.jsonl" "data/clean_v3/long_*.jsonl" \
        --general data/general/txt360_v1.jsonl --out results/surgery_layers
"""
import argparse
import glob
import json
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL = "IFM/K2-Horizon-3.7B"


def read_samples(patterns, n, rng, need_targets):
    rows = []
    for p in patterns:
        for path in sorted(glob.glob(p)):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    r = json.loads(line)
                    if isinstance(r, dict) and r.get("text") and (r.get("targets") or not need_targets):
                        rows.append(r)
    rng.shuffle(rows)
    return rows[:n]


def encode(tok, r, max_len, targets_only):
    enc = tok(r["text"], return_offsets_mapping=True, add_special_tokens=False)
    ids, offs = enc["input_ids"][:max_len - 1], enc["offset_mapping"][:max_len - 1]
    if targets_only:
        spans, j, lab = r["targets"], 0, []
        for (a, _), t in zip(offs, ids):
            while j < len(spans) and spans[j][1] <= a:
                j += 1
            lab.append(t if j < len(spans) and spans[j][0] <= a < spans[j][1] else -100)
    else:
        lab = list(ids)
    ids, lab = [tok.bos_token_id] + ids, [-100] + lab
    if sum(1 for x in lab if x != -100) < 8:
        return None
    return torch.tensor([ids]), torch.tensor([lab])


class Probe:
    """Hooks on every layer: accumulates 1 - cos(in, out) when `on`."""

    def __init__(self, layers):
        self.on, self.sum, self.cnt = False, torch.zeros(len(layers)), 0
        self.hs = [l.register_forward_hook(self.mk(i), with_kwargs=True) for i, l in enumerate(layers)]

    def mk(self, i):
        def hook(mod, args, kwargs, out):
            if self.on:
                h_in = (args[0] if args else kwargs["hidden_states"]).float()
                h_out = (out[0] if isinstance(out, tuple) else out).float()
                c = F.cosine_similarity(h_in[0], h_out[0], dim=-1)
                self.sum[i] += (1 - c).sum().item()
                if i == 0:
                    self.cnt += c.numel()
        return hook


@torch.no_grad()
def loss_of(model, batches, keep=None):
    """Mean token loss with only the layers in `keep` (None = all)."""
    inner = model.model
    full = inner.layers
    if keep is not None:
        inner.layers = nn.ModuleList([full[i] for i in keep])
        inner.config.num_hidden_layers = len(keep)
    tot, n = 0.0, 0
    try:
        for ids, lab in batches:
            ids, lab = ids.cuda(), lab.cuda()
            h = inner(input_ids=ids, use_cache=False).last_hidden_state[0, :-1]
            y = lab[0, 1:]
            m = y != -100
            logits = model.lm_head(h[m]).float()
            tot += F.cross_entropy(logits, y[m], reduction="sum").item()
            n += int(m.sum())
    finally:
        inner.layers = full
        inner.config.num_hidden_layers = len(full)
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", nargs="+", default=["data/clean_v3/fam_*.jsonl", "data/clean_v3/long_*.jsonl",
                                                    "data/clean_v3/expert_*.jsonl"])
    ap.add_argument("--general", nargs="+", default=["data/general/txt360_v1.jsonl"])
    ap.add_argument("--n-stream", type=int, default=48)
    ap.add_argument("--n-general", type=int, default=24)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--drop", type=int, default=8)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/surgery_layers")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                           llm_int8_skip_modules=["lm_head"])
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True, quantization_config=q,
                                                 dtype=torch.bfloat16, device_map={"": 0})
    model.eval()
    L = len(model.model.layers)

    sets = {}
    for name, pats, n, tgt in (("stream", args.stream, args.n_stream, True),
                               ("general", args.general, args.n_general, False)):
        rows = read_samples(pats, n * 3, rng, tgt)
        enc = [e for e in (encode(tok, r, args.max_len, tgt) for r in rows) if e is not None][:n]
        sets[name] = enc
        print(f"{name}: {len(enc)} samples, {sum(e[0].shape[1] for e in enc)} tokens", flush=True)
    sets = {k: v for k, v in sets.items() if v}
    assert sets, "no data"

    t0 = time.time()
    probe = Probe(model.model.layers)
    bi, base = {}, {}
    for k, b in sets.items():
        probe.sum.zero_(); probe.cnt = 0; probe.on = True
        base[k] = loss_of(model, b)
        probe.on = False
        bi[k] = (probe.sum / max(probe.cnt, 1)).tolist()
        print(f"base {k}: loss {base[k]:.4f} ({time.time() - t0:.0f}s)", flush=True)
    for h in probe.hs:
        h.remove()

    abl = {k: [] for k in sets}
    for i in range(L):
        keep = [j for j in range(L) if j != i]
        for k, b in sets.items():
            abl[k].append(loss_of(model, b, keep) - base[k])
        print(f"layer {i:2d}: BI " + " ".join(f"{k} {bi[k][i]:.4f}" for k in sets) + " | dloss "
              + " ".join(f"{k} {abl[k][i]:+.4f}" for k in sets) + f" ({time.time() - t0:.0f}s)", flush=True)

    # combined score: stream matters most (what M2X does), general keeps reasoning alive
    w = {"stream": 0.7, "general": 0.3}
    score = [sum(w.get(k, 0.5) * abl[k][i] / max(base[k], 1e-6) for k in sets) for i in range(L)]
    bis = [sum(w.get(k, 0.5) * bi[k][i] for k in sets) for i in range(L)]
    D = args.drop
    cands = {
        "lowest_BI": sorted(range(L), key=lambda i: bis[i])[:D],
        "lowest_ablation": sorted(range(L), key=lambda i: score[i])[:D],
    }
    best_blk = min(range(1, L - D), key=lambda s: sum(score[s:s + D]))  # never layer 0 / last
    cands["contiguous_block"] = list(range(best_blk, best_blk + D))
    # greedy: drop one at a time, re-measuring among the 16 cheapest single-layer ablations
    pool, dropped = sorted(range(L), key=lambda i: score[i])[:2 * D], []
    for step in range(D):
        best, bv = None, None
        for i in pool:
            if i in dropped:
                continue
            keep = [j for j in range(L) if j not in dropped + [i]]
            v = sum(w.get(k, 0.5) * (loss_of(model, b, keep) - base[k]) / base[k] for k, b in sets.items())
            if bv is None or v < bv:
                best, bv = i, v
        dropped.append(best)
        print(f"greedy {step + 1}: +{best} -> rel {bv:+.4f} ({time.time() - t0:.0f}s)", flush=True)
    cands["greedy"] = dropped

    joint = {}
    for name, drop in cands.items():
        keep = [j for j in range(L) if j not in drop]
        joint[name] = {"drop": sorted(drop),
                       **{f"loss_{k}": loss_of(model, b, keep) for k, b in sets.items()}}
        print(name, joint[name], flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    res = {"base": base, "bi": bi, "ablation": abl, "score": score, "candidates": joint,
           "n": {k: len(v) for k, v in sets.items()}, "max_len": args.max_len, "model": args.model}
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write(f"# Importance des couches de K2 ({args.model}, 4 bits NF4)\n\n")
        f.write("Pertes de base : " + ", ".join(f"{k} {v:.4f}" for k, v in base.items()) + "\n\n")
        f.write("| couche | " + " | ".join(f"BI {k}" for k in sets) + " | "
                + " | ".join(f"Δperte {k}" for k in sets) + " | score |\n")
        f.write("|---" * (1 + 2 * len(sets) + 1) + "|\n")
        for i in range(L):
            f.write(f"| {i} | " + " | ".join(f"{bi[k][i]:.4f}" for k in sets) + " | "
                    + " | ".join(f"{abl[k][i]:+.4f}" for k in sets) + f" | {score[i]:+.4f} |\n")
        f.write(f"\n## Retrait conjoint de {D} couches\n\n| méthode | couches retirées | "
                + " | ".join(f"perte {k} (base {base[k]:.3f})" for k in sets) + " |\n")
        f.write("|---" * (2 + len(sets)) + "|\n")
        for name, r in joint.items():
            f.write(f"| {name} | {r['drop']} | " + " | ".join(f"{r[f'loss_{k}']:.4f}" for k in sets) + " |\n")
    print("wrote", args.out + ".md")


if __name__ == "__main__":
    main()
