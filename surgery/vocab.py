"""Surgery step 0a: how small can K2's vocabulary get (M2X_DESIGN.md §2.1.1, 250k -> ~48k)?

K2's tokenizer is byte-level BPE (250 000 merges-built tokens + 626 added/special, no byte fallback). Pruning BPE is
only safe if every kept token keeps both of its merge parents (otherwise the merge that builds it never fires), so
the kept set is closed under "parents". Text stays encodable whatever we drop (the 256 byte tokens are always kept);
dropping tokens only makes sequences longer. This script measures exactly that:

1. token counts on our corpus (stream data, knowledge, general text replay, Odyssey QA), per source;
2. keep set = the 256 bytes + all added/special tokens + tokens seen >= `--min-count` (sources weighted like the SFT
   mix), grown/shrunk to `--target` by frequency, then closed under merge parents;
3. builds the pruned tokenizer (same pre-tokenizer, filtered vocab + merges, ids remapped) and re-tokenizes a held-out
   slice of every source: tokens/char before vs after = the real cost of the pruning;
4. game tokens (DSL verbs, stream markers, `$b0..$b63`, `$e0..$e31`, item/block ids): current token count each,
   to size the ~2 000 new tokens.

    sft/.venv/Scripts/python surgery/vocab.py --target 46000 --out results/surgery_vocab
"""
import argparse
import collections
import glob
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL = "IFM/K2-Horizon-3.7B"

SOURCES = {   # name: (glob, weight in the count, text getter)
    "stream": ("data/clean_v3/*.jsonl", 1.0, "text"),
    "wake": ("data/wake/wake_v2.jsonl", 0.3, "text"),
    "general": ("data/general/txt360_v1.jsonl", 1.0, "text"),
    "knowledge": ("data/know/mc_*.jsonl", 1.0, "text"),
    "odyssey": ("data/ext/odyssey/rules_keep.jsonl", 0.5, "qa"),
}


def texts(pattern, field, limit_chars, rng):
    rows = []
    for path in sorted(glob.glob(os.path.join(ROOT, pattern))):
        if "general" not in pattern and os.path.basename(path).startswith("txt360"):
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                t = (r.get("q", "") + "\n" + r.get("a", "")) if field == "qa" else r.get(field)
                if isinstance(t, str) and t:
                    rows.append(t)
    rng.shuffle(rows)
    out, n = [], 0
    for t in rows:
        out.append(t)
        n += len(t)
        if n >= limit_chars:
            break
    return out


def game_strings():
    mc = json.load(open(os.path.join(ROOT, "sim", "data", "mc.json"), encoding="utf-8"))
    names = sorted({x["name"] if isinstance(x, dict) else x for x in mc["items"]} |
                   {x["name"] if isinstance(x, dict) else x for x in mc["blocks"]})
    cat = json.load(open(os.path.join(ROOT, "dsl", "catalog.json"), encoding="utf-8"))
    verbs = sorted(k for k, v in cat.items() if isinstance(v, dict) and "seg" in v)
    markers = ["<obs>", "</obs>", "<world>", "</world>", "<think>", "<act>", "<say>", "<q>", "<meta>", "<mood", "<res>",
               "<ev>", "<d>", "<chat", "<eot>", "expect:"]
    refs = [f"$b{i}" for i in range(64)] + [f"$e{i}" for i in range(32)]
    return {"verbs": verbs, "markers": markers, "refs": refs, "names": names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=46000, help="kept BPE tokens before game tokens")
    ap.add_argument("--chars", type=float, default=40e6, help="max characters read per source")
    ap.add_argument("--heldout", type=float, default=0.1)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "surgery_vocab"))
    args = ap.parse_args()
    rng = random.Random(args.seed)

    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    tj_path = hf_hub_download(args.model, "tokenizer.json")
    tok = Tokenizer.from_file(tj_path)
    tj = json.load(open(tj_path, encoding="utf-8"))
    vocab = tj["model"]["vocab"]                       # token string -> id
    inv = {i: t for t, i in vocab.items()}
    merges = [tuple(m.split(" ", 1)) if isinstance(m, str) else tuple(m) for m in tj["model"]["merges"]]
    parents = {a + b: (a, b) for a, b in merges}
    added = {a["id"] for a in tj["added_tokens"]}
    base = {t for t in vocab if t not in parents}       # byte alphabet (+ any token not built by a merge)
    print(f"vocab {len(vocab)}, merges {len(merges)}, added {len(added)}, base {len(base)}")

    data = {}
    for name, (pat, w, field) in SOURCES.items():
        rows = texts(pat, field, args.chars, rng)
        k = int(len(rows) * args.heldout)
        data[name] = (rows[k:], rows[:k], w)
        print(f"{name}: {len(rows)} docs, {sum(map(len, rows)) / 1e6:.1f} M chars", flush=True)

    counts, per_src = collections.Counter(), {}
    for name, (train, _, w) in data.items():
        c = collections.Counter()
        for i in range(0, len(train), 256):
            for e in tok.encode_batch(train[i:i + 256], add_special_tokens=False):
                c.update(e.ids)
        per_src[name] = c
        tot = sum(c.values())
        for t, n in c.items():
            counts[t] += w * n / max(tot, 1) * 1e6         # per-million, so each source counts by its weight
        print(f"{name}: {tot / 1e6:.2f} M tokens, {len(c)} distinct ids", flush=True)

    # coverage curves per source (how many ids cover X % of that source's tokens)
    cov = {}
    for name, c in per_src.items():
        tot, run, marks, out = sum(c.values()), 0, [0.99, 0.999, 0.9999, 1.0], {}
        for j, (_, n) in enumerate(c.most_common(), 1):
            run += n
            while marks and run >= marks[0] * tot:
                out[str(marks.pop(0))] = j
        cov[name] = out

    def closure(keep_strs):
        keep, stack = set(keep_strs), list(keep_strs)
        while stack:
            t = stack.pop()
            if t in parents:
                for p in parents[t]:
                    if p not in keep:
                        keep.add(p)
                        stack.append(p)
        return keep

    must = set(base) | {inv[i] for i in added if i in inv}
    ranked = [inv[i] for i, _ in sorted(counts.items(), key=lambda x: -x[1]) if i in inv and i not in added]
    lo, hi = 0, len(ranked)
    while lo < hi:                                      # largest prefix whose closure fits the target
        mid = (lo + hi + 1) // 2
        if len(closure(must | set(ranked[:mid]))) <= args.target:
            lo = mid
        else:
            hi = mid - 1
    keep = closure(must | set(ranked[:lo]))
    print(f"keep {len(keep)} tokens (top {lo} by weighted frequency + closure)", flush=True)

    # pruned tokenizer: same pipeline, filtered vocab/merges, new dense ids (added tokens keep their content)
    new_vocab, nid = {}, 0
    for t, i in sorted(vocab.items(), key=lambda x: x[1]):
        if t in keep:
            new_vocab[t] = nid
            nid += 1
    tj2 = json.loads(json.dumps(tj))
    tj2["model"]["vocab"] = new_vocab
    tj2["model"]["merges"] = [m for m, (a, b) in zip(tj["model"]["merges"], merges) if a in keep and b in keep and a + b in keep]
    for a in tj2["added_tokens"]:
        if a["content"] in new_vocab:
            a["id"] = new_vocab[a["content"]]
        else:
            a["id"] = nid
            nid += 1
    tok2 = Tokenizer.from_str(json.dumps(tj2))

    comp = {}
    for name, (_, held, _) in data.items():
        a = sum(len(e.ids) for e in tok.encode_batch(held, add_special_tokens=False))
        b = sum(len(e.ids) for e in tok2.encode_batch(held, add_special_tokens=False))
        ch = sum(map(len, held))
        ok = all(tok2.decode(e.ids, skip_special_tokens=False) == t
                 for e, t in zip(tok2.encode_batch(held[:50], add_special_tokens=False), held[:50]))
        comp[name] = dict(chars=ch, tokens_k2=a, tokens_pruned=b, ratio=b / max(a, 1), roundtrip_ok=ok)
        print(f"{name}: {a} -> {b} tokens (x{b / max(a, 1):.3f}), round-trip {'ok' if ok else 'FAILED'}", flush=True)

    games = game_strings()
    gstats = {}
    for grp, xs in games.items():
        lens = [len(tok.encode(x, add_special_tokens=False).ids) for x in xs]
        lens2 = [len(tok2.encode(x, add_special_tokens=False).ids) for x in xs]
        gstats[grp] = dict(n=len(xs), mean_k2=sum(lens) / max(len(lens), 1), mean_pruned=sum(lens2) / max(len(lens2), 1),
                           multi=sum(1 for l in lens if l > 1))
    n_game = sum(g["multi"] for g in gstats.values())

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out + "_keep.json", "w", encoding="utf-8") as f:
        json.dump(sorted(keep, key=lambda t: vocab[t]), f, ensure_ascii=False)
    with open(args.out + "_tokenizer.json", "w", encoding="utf-8") as f:
        json.dump(tj2, f, ensure_ascii=False)
    res = dict(target=args.target, kept=len(keep), added=len(added), coverage=cov, compression=comp, game=gstats,
               game_new_tokens=n_game, distinct={k: len(v) for k, v in per_src.items()})
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write(f"# Vocabulaire de M2X (analyse, cible {args.target})\n\n")
        f.write(f"K2 : {len(vocab)} tokens + {len(added)} ajoutés. Gardés : **{len(keep)}** (fermés par parents de fusion).\n\n")
        f.write("## Couverture (nombre d'ids pour X % des tokens de la source)\n\n| source | ids distincts | 99 % | 99,9 % | 99,99 % | 100 % |\n|---|---|---|---|---|---|\n")
        for k, c in cov.items():
            f.write(f"| {k} | {len(per_src[k])} | " + " | ".join(str(c.get(m, '-')) for m in ['0.99', '0.999', '0.9999', '1.0']) + " |\n")
        f.write("\n## Coût de l'élagage (textes mis de côté)\n\n| source | tokens K2 | tokens élagué | rapport | aller-retour |\n|---|---|---|---|---|\n")
        for k, c in comp.items():
            f.write(f"| {k} | {c['tokens_k2']} | {c['tokens_pruned']} | x{c['ratio']:.3f} | {'ok' if c['roundtrip_ok'] else 'ÉCHEC'} |\n")
        f.write(f"\n## Tokens du jeu\n\n{n_game} chaînes du jeu font plus d'un token aujourd'hui (candidates aux nouveaux tokens).\n\n"
                "| groupe | n | tokens moyens K2 | après élagage | > 1 token |\n|---|---|---|---|---|\n")
        for k, g in gstats.items():
            f.write(f"| {k} | {g['n']} | {g['mean_k2']:.2f} | {g['mean_pruned']:.2f} | {g['multi']} |\n")
    print("wrote", args.out + ".md")


if __name__ == "__main__":
    main()
