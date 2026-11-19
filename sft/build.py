"""SFT dataset builder: data-engine pools -> one token-budgeted, mixed, masked training set.

Reads the JSONL pools written by the data engine (short episodes `stream`, long episodes `windows`, wake-head
labels `lines`/`labels`, plain text), turns every record into training samples, filters, deduplicates, splits
train/val by seed, and mixes the sources by **token share** (config `sft/mix.json`), with a group cap on long
episodes (nights + sessions, `memory/data-focus.md`).

A sample is one context the model sees in a row:
    {"id", "src", "family", "seed", "text", "targets": [[start, end], ...], "wake": [[pos, label], ...],
     "tok", "tok_tgt", "key"}
- `targets`: char spans of what the model writes (`<think>`, `<act>`, `<q>`, `<meta>`, `<say…>`, `<eot>` lines of a
  turn, with their newline) -> loss only there. Not targets: code-written lines, background `<act>` imposed by the
  scenario (`pre_do`: never followed by `<eot>`), and lines replayed before the fresh `<obs>` of a compacted window.
- `wake`: wake-head labels {none, think, act, say} on the char position of the end of a code-written line.
- `tok`: token estimate (chars / ratio of the source, ratios from `calibrate`; the real vocabulary only exists
  after the surgery, so only the shares matter).

    sim/.venv/Scripts/python sft/build.py build --out data/sft/v0 [--tokens 50e6] [--config sft/mix.json]
    sim/.venv/Scripts/python sft/build.py stats  --config sft/mix.json        # pools only, no output
    sim/.venv/Scripts/python sft/build.py calibrate --config sft/mix.json     # chars/token per source (K2 tokenizer)
    sim/.venv/Scripts/python sft/build.py show data/sft/v0/train.jsonl [N]    # targets in [[ ]], wake labels in {}
"""
import argparse
import glob
import hashlib
import json
import os
import random
import re
import statistics
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

MODEL_TAGS = ("<think>", "<act>", "<q>", "<meta>", "<say", "<eot>")
BENCH_SEEDS = range(900000, 1000000)
BENCH_NAMES = {"Lina", "Tomy", "Sam", "Kev"}
DEFAULT_RATIO = 2.4           # chars per token, K2 tokenizer on the stream (measured 2.34 on a short episode)
WAKE_Y = ("none", "think", "act", "say")


def norm(text):
    text = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text).split())


def bench_orders():
    """Order formulations of the frozen bench (memory/bench-frozen.md). Empty if the bench cannot be imported."""
    sys.path.insert(0, os.path.join(ROOT, "bench"))
    cache = os.path.join(HERE, "bench_orders.json")   # for machines without the simulator (Colab)
    try:
        from scenarios import ALL
    except Exception:  # noqa: BLE001 — stats still work without the bench
        return set(json.load(open(cache, encoding="utf-8"))) if os.path.exists(cache) else set()
    orders = {norm(l.split(">", 1)[1]) for sc in ALL for l in sc.get("prompt", []) if l.startswith("<chat")}
    try:
        json.dump(sorted(orders), open(cache, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    except OSError:
        pass
    return orders


# ================================================================ record -> samples
def mask_lines(lines, ctx_until=0):
    """Text + target spans from stream lines. Lines before index `ctx_until` are context only."""
    out, spans, pos = [], [], 0
    for i, l in enumerate(lines):
        n = len(l) + 1
        if i >= ctx_until and l.startswith(MODEL_TAGS):
            bg = l.startswith("<act>") and not (i + 1 < len(lines) and lines[i + 1] == "<eot>")
            if not bg:
                if spans and spans[-1][1] == pos:
                    spans[-1][1] = pos + n            # merge consecutive target lines
                else:
                    spans.append([pos, pos + n])
        out.append(l)
        pos += n
    return "\n".join(out) + "\n", spans


def fresh_obs(lines):
    """Index after the first `</obs>` of a compacted window (lines before it were already trained on)."""
    return next((i + 1 for i, l in enumerate(lines) if l.startswith("</obs>")), 0)


def task_key(family, task):
    """Coarse task identity, for the per-key cap inside a source (e.g. HER `diamond -> iron_pickaxe`)."""
    if task.get("her_from"):
        return f"her:{task['her_from'].get('item')}->{task.get('item')}"
    sub = task.get("kind") or task.get("item") or task.get("mode") or ""
    return f"{family}:{sub}"


def who_of(task):
    names = set()
    for k in ("who", "players"):
        v = task.get(k)
        if isinstance(v, str):
            names.add(v)
        elif isinstance(v, list):
            names.update(x if isinstance(x, str) else x.get("name", "") for x in v)
    return names


def samples_of(rec, src, kind):
    """One pool record -> list of samples (without token counts). Raises nothing; bad records give []."""
    task = rec.get("task") or {}
    fam = rec.get("family") or task.get("family") or ("her" if rec.get("her") else src)
    seed = task.get("seed", rec.get("seed"))
    base = dict(src=src, family=fam, seed=seed, key=task_key(fam, task), who=sorted(who_of(task)))
    out = []
    if kind == "short":
        text, spans = mask_lines(rec["stream"].rstrip("\n").split("\n"))
        out.append(dict(base, text=text, targets=spans, wake=[]))
    elif kind == "long":
        for k, win in enumerate(rec.get("windows") or []):
            if not win.strip():            # window rejected by datagen/quality.py (index kept for masking)
                continue
            lines = win.rstrip("\n").split("\n")
            text, spans = mask_lines(lines, fresh_obs(lines) if k else 0)
            out.append(dict(base, text=text, targets=spans, wake=[], part=k))
    elif kind == "wake":
        lines, labels = rec["lines"], rec["labels"]
        text, spans = mask_lines(lines)
        wake, pos = [], 0
        for l, y in zip(lines, labels):
            pos += len(l)
            if y:
                wake.append([pos, y["y"]])
            pos += 1
        out.append(dict(base, text=text, targets=spans, wake=wake))
    elif kind == "text":
        t = rec["text"]
        out.append(dict(base, text=t, targets=[[0, len(t)]], wake=[]))
    return out


def loops(text, loop_max=3):
    """(longest run, char position where the first run longer than `loop_max` starts its 2nd turn, or None).
    A run = the same `<act>` getting the same `<res>` back without any item gained (thinks between may vary):
    a stuck expert. Training on it would teach the loops K2 already does (bench: thousands of turns on `retreat`).
    Repeats that gain items (`mine stone n=16` -> `+cobblestone 16`) are progress, not loops."""
    best, run, last, cut, start2 = 0, 0, None, None, None
    lines = text.split("\n")
    offs, p = [], 0
    for l in lines:
        offs.append(p)
        p += len(l) + 1
    turn_start = 0                          # first model line of the current turn
    for i, l in enumerate(lines):
        if not l.startswith(MODEL_TAGS):
            turn_start = i + 1
            continue
        if not l.startswith("<act>"):
            continue
        res = next((x for x in lines[i + 1:i + 4] if x.startswith("<res")), "")
        res = re.sub(r"\d+(s|m|h)\b", "T", res)             # same outcome, any duration
        cur = (l, res)
        if cur == last and " +" not in res and "| +" not in res:
            run += 1
            if run == 2:
                start2 = offs[turn_start]
        else:
            run = 1
        last = cur
        best = max(best, run)
        if run > loop_max and cut is None:
            cut = start2
    return best, cut


def cut_at(s, pos):
    """Keep the sample up to `pos` (a line start): the stuck state is seen once, the repeats are not learned."""
    s["text"] = s["text"][:pos]
    s["targets"] = [[b, min(e, pos)] for b, e in s["targets"] if b < pos]
    s["wake"] = [[p, y] for p, y in s["wake"] if p < pos]
    s["cut"] = True
    return s


def reject(s, orders, loop_max=3):
    """Reason to drop a sample, or None."""
    if s["seed"] is not None and s["seed"] in BENCH_SEEDS:
        return "bench_seed"
    if set(s["who"]) & BENCH_NAMES or re.search(r"<chat (Lina|Tomy|Sam|Kev)>", s["text"]):
        return "bench_name"
    if "<res> invalid" in s["text"]:
        return "invalid"
    if loop_max:
        _, cut = loops(s["text"], loop_max)
        if cut is not None:
            cut_at(s, cut)
    if not s["targets"]:
        return "loop" if s.get("cut") else "no_target"
    if s.get("cut") and sum(e - b for b, e in s["targets"]) < 200:
        return "loop"                                     # almost nothing left before the loop
    if orders:
        for m in re.finditer(r"^<chat \w+> (.*)$", s["text"], re.M):
            if norm(m[1]) in orders:
                return "bench_order"
    return None


# ================================================================ pools
def load_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    ratios = {}
    rp = os.path.join(ROOT, cfg.get("ratios", "sft/token_ratio.json"))
    if os.path.exists(rp):
        with open(rp, encoding="utf-8") as f:
            ratios = json.load(f)
    cfg["_ratios"] = ratios
    return cfg


def files_of(src):
    pats = src["path"] if isinstance(src["path"], list) else [src["path"]]
    return sorted({f for p in pats for f in glob.glob(os.path.join(ROOT, p))})


def read_pool(src, cfg, orders, limit=None):
    """All samples of one source + drop counters."""
    ratio = cfg["_ratios"].get(src["name"], DEFAULT_RATIO)
    max_tok = cfg.get("max_seq_tokens", 16384)
    keep, drops, seen = [], Counter(), set()
    for fn in files_of(src):
        with open(fn, encoding="utf-8") as f:
            for line in f:
                if limit and len(keep) >= limit:
                    return keep, drops
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    drops["bad_json"] += 1
                    continue
                if src.get("ok_only", True) and rec.get("ok") is False:
                    drops["not_ok"] += 1
                    continue
                if (rec.get("metrics") or {}).get("broken"):
                    drops["broken"] += 1
                    continue
                for s in samples_of(rec, src["name"], src["kind"]):
                    n0 = len(s["text"])
                    why = reject(s, orders, cfg.get("loop_max", 3))
                    if why:
                        drops[why] += 1
                        continue
                    if s.get("cut"):
                        drops["loop_cut"] += 1
                        drops["loop_cut_tok"] += round((n0 - len(s["text"])) / ratio)
                    h = hashlib.sha1(s["text"].encode()).hexdigest()
                    if h in seen:
                        drops["duplicate"] += 1
                        continue
                    seen.add(h)
                    s["tok"] = round(len(s["text"]) / ratio)
                    s["tok_tgt"] = round(sum(e - b for b, e in s["targets"]) / ratio)
                    if s["tok"] > max_tok:
                        drops["too_long"] += 1
                        continue
                    s["id"] = f"{src['name']}:{s['seed']}:{s.get('part', 0)}:{h[:8]}"
                    s.pop("who")
                    keep.append(s)
    return keep, drops


def is_val(s, frac):
    """Held-out by (source, seed): all windows of a night land on the same side."""
    h = int(hashlib.sha1(f"{s['src']}:{s['seed']}".encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < frac


def cap_keys(pool, share, rng):
    """No single task key above `share` of the pool's tokens (drops the excess at random)."""
    if not share:
        return pool, 0
    total = sum(s["tok"] for s in pool)
    by = defaultdict(list)
    for s in pool:
        by[s["key"]].append(s)
    out, cut = [], 0
    for k, ss in by.items():
        rng.shuffle(ss)
        t = 0
        for s in ss:
            if t + s["tok"] > share * total and t > 0:
                cut += s["tok"]
                continue
            t += s["tok"]
            out.append(s)
    return out, cut


# ================================================================ mix
def shares(cfg, avail):
    """Target token share per available source: config weights renormalized over available sources, with the
    group caps (e.g. long episodes <= 28 %) enforced by pushing the excess onto the uncapped sources."""
    srcs = [s for s in cfg["sources"] if avail.get(s["name"])]
    w = {s["name"]: float(s["weight"]) for s in srcs}
    tot = sum(w.values()) or 1
    w = {k: v / tot for k, v in w.items()}
    for g, cap in (cfg.get("group_caps") or {}).items():
        members = [s["name"] for s in srcs if s.get("group") == g]
        gw = sum(w[m] for m in members)
        if gw > cap:
            others = [k for k in w if k not in members]
            ow = sum(w[k] for k in others)
            for m in members:
                w[m] *= cap / gw
            for k in others:
                w[k] += (gw - cap) * w[k] / ow if ow else 0
    return w


def mix(pools, w, total, max_repeat, rng):
    """Pick samples so source k gets ~w[k]*total tokens; repeats a short pool at most `max_repeat` times."""
    out, plan = [], {}
    for k, share in w.items():
        pool = pools[k]
        want = share * total
        have = sum(s["tok"] for s in pool)
        got, reps = [], 0
        while sum(s["tok"] for s in got) < want and reps < max_repeat and pool:
            order = pool[:]
            rng.shuffle(order)
            t = sum(s["tok"] for s in got)
            for s in order:
                if t >= want:
                    break
                got.append(s if reps == 0 else dict(s, id=f"{s['id']}#r{reps}"))
                t += s["tok"]
            reps += 1
        plan[k] = dict(share=round(share, 4), want=round(want), have=have, took=sum(s["tok"] for s in got),
                       samples=len(got), epochs=round(sum(s["tok"] for s in got) / have, 2) if have else 0,
                       deficit=max(0, round(want - sum(s["tok"] for s in got))))
        out += got
    rng.shuffle(out)
    return out, plan


def auto_total(w, pools, max_repeat):
    """Largest total such that every source fills its share within `max_repeat` passes."""
    return min(max_repeat * sum(s["tok"] for s in pools[k]) / w[k] for k in w if w[k] > 0)


# ================================================================ reports
def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1)))] if xs else 0


def pool_table(pools, drops):
    rows = ["| source | échantillons | tokens | cibles | tok/éch. méd / p95 / max | rejets |", "|---|---|---|---|---|---|"]
    for k, p in pools.items():
        t = [s["tok"] for s in p]
        rows.append(f"| {k} | {len(p)} | {sum(t):,} | {sum(s['tok_tgt'] for s in p) / max(1, sum(t)):.0%} | "
                    f"{pct(t, .5)} / {pct(t, .95)} / {max(t, default=0)} | "
                    f"{', '.join(f'{a} {b}' for a, b in drops[k].most_common()) or '-'} |")
    return rows


def wake_counts(samples):
    c = Counter(y for s in samples for _, y in s["wake"])
    n = sum(c.values())
    # inverse-frequency class weights for the wake head loss, capped at 10 (`say` is rare: ~1 %)
    wts = {y: round(min(10.0, n / (len(c) * c[y])), 3) for y in c} if n else {}
    return dict(c), wts


# ================================================================ commands
def cmd_stats(args):
    cfg = load_config(args.config)
    orders = bench_orders()
    pools, drops = {}, {}
    for src in cfg["sources"]:
        pools[src["name"]], drops[src["name"]] = read_pool(src, cfg, orders)
    print("\n".join(pool_table(pools, drops)))
    w = shares(cfg, {k: bool(v) for k, v in pools.items()})
    print("\nparts visées :", {k: f"{v:.1%}" for k, v in w.items()})
    if w:
        print(f"total max sans répéter plus de {cfg.get('max_repeat', 2)}× : {auto_total(w, pools, cfg.get('max_repeat', 2)):,.0f} tokens")


def cmd_build(args):
    cfg = load_config(args.config)
    rng = random.Random(cfg.get("seed", 0))
    orders = bench_orders()
    if not orders:
        print("ATTENTION : ordres du banc non chargés (bench/scenarios.py), filtre bench_order inactif")
    pools, val, drops, cut = {}, [], {}, {}
    for src in cfg["sources"]:
        p, d = read_pool(src, cfg, orders)
        v = [s for s in p if is_val(s, cfg.get("val_frac", 0.02))]
        p = [s for s in p if not is_val(s, cfg.get("val_frac", 0.02))]
        p, cut[src["name"]] = cap_keys(p, src.get("key_cap"), rng)
        pools[src["name"]], drops[src["name"]] = p, d
        val += v
    w = shares(cfg, {k: bool(v) for k, v in pools.items()})
    if not w:
        sys.exit("aucune source disponible")
    max_repeat = cfg.get("max_repeat", 2)
    total = float(args.tokens) if args.tokens else auto_total(w, pools, max_repeat)
    train, plan = mix(pools, w, total, max_repeat, rng)
    os.makedirs(args.out, exist_ok=True)
    for name, ss in (("train", train), ("val", val)):
        with open(os.path.join(args.out, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for s in ss:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
    wc, wts = wake_counts(train)
    got = sum(s["tok"] for s in train)
    fam = Counter()
    for s in train:
        fam[s["family"]] += s["tok"]
    man = dict(config=args.config, total_target=round(total), train_tokens=got, train_samples=len(train),
               val_tokens=sum(s["tok"] for s in val), val_samples=len(val), plan=plan, key_cap_cut=cut,
               families={k: round(v / got, 4) for k, v in fam.most_common()}, wake=wc, wake_class_weights=wts,
               ratios=cfg["_ratios"] or f"default {DEFAULT_RATIO}")
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    rep = [f"# Jeu SFT `{args.out}`", "", f"train {len(train):,} échantillons / {got:,} tokens (cible {total:,.0f}) ; "
           f"val {len(val):,} / {man['val_tokens']:,} tokens", "", "## Sources (après filtres, avant mélange)", ""]
    rep += pool_table(pools, drops)
    rep += ["", "## Mélange", "", "| source | part | tokens pris | époques | manque |", "|---|---|---|---|---|"]
    for k, p in plan.items():
        rep.append(f"| {k} | {p['share']:.1%} | {p['took']:,} | {p['epochs']} | {p['deficit']:,} |")
    rep += ["", "## Familles (part des tokens)", ""] + [f"- {k} : {v:.1%}" for k, v in man["families"].items()]
    rep += ["", f"## Tête de réveil : {wc} ; poids de classe {wts}"]
    with open(os.path.join(args.out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(rep) + "\n")
    print("\n".join(rep))


def cmd_calibrate(args):
    """chars/token per source with the K2 tokenizer (llama-tokenize), written to the ratios file."""
    cfg = load_config(args.config)
    exe, model = os.environ.get("M2X_TOKENIZE", args.exe), os.environ.get("M2X_K2_GGUF", args.model)
    rng = random.Random(0)
    ratios = dict(cfg["_ratios"])
    for src in cfg["sources"]:
        p, _ = read_pool(src, cfg, set(), limit=2000)
        if not p:
            continue
        pick = rng.sample(p, min(args.n, len(p)))
        text = "\n".join(s["text"] for s in pick)
        r = subprocess.run([exe, "-m", model, "--stdin", "--show-count", "--log-disable", "--ids"], input=text.encode(),
                           capture_output=True, timeout=600)
        m = re.search(rb"Total number of tokens: (\d+)", r.stdout + r.stderr)
        if not m:
            print(f"{src['name']}: échec du tokenizer\n{(r.stderr or r.stdout)[-500:]!r}")
            continue
        ratios[src["name"]] = round(len(text) / int(m[1]), 3)
        print(f"{src['name']}: {len(pick)} échantillons, {len(text):,} car. / {int(m[1]):,} tokens = {ratios[src['name']]}")
    rp = os.path.join(ROOT, cfg.get("ratios", "sft/token_ratio.json"))
    with open(rp, "w", encoding="utf-8") as f:
        json.dump(ratios, f, indent=1)
    print(f"-> {rp}")


def cmd_show(args):
    with open(args.file, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    for s in random.Random(args.seed).sample(rows, min(args.n, len(rows))):
        t, marks = s["text"], []
        for b, e in s["targets"]:
            marks += [(b, "[["), (e, "]]")]
        marks += [(p, "{" + y + "}") for p, y in s["wake"]]
        for p, m in sorted(marks, reverse=True):
            t = t[:p] + m + t[p:]
        print(f"===== {s['id']} ({s['family']}, {s['tok']} tok, cibles {s['tok_tgt']})\n{t}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--config", default=os.path.join(HERE, "mix.json"))
    b.add_argument("--out", required=True)
    b.add_argument("--tokens", default=None, help="total train tokens (default: max reachable within max_repeat)")
    s = sub.add_parser("stats")
    s.add_argument("--config", default=os.path.join(HERE, "mix.json"))
    c = sub.add_parser("calibrate")
    c.add_argument("--config", default=os.path.join(HERE, "mix.json"))
    c.add_argument("--n", type=int, default=30)
    c.add_argument("--exe", default=r"C:\Users\noanh\Desktop\Dev\localai\llama.cpp\llama-tokenize.exe")
    c.add_argument("--model", default=r"C:\Users\noanh\Desktop\Dev\localai\models\compare\K2-Horizon-4B-Q4_K_M.gguf")
    sh = sub.add_parser("show")
    sh.add_argument("file")
    sh.add_argument("n", nargs="?", type=int, default=2)
    sh.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"build": cmd_build, "stats": cmd_stats, "calibrate": cmd_calibrate, "show": cmd_show}[args.cmd](args)


if __name__ == "__main__":
    main()
