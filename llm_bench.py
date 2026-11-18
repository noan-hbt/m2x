"""Quick bench: small local LLMs (GGUF via llama-server) as a Minecraft brain.

Three suites, all answered in free text (the model may reason briefly, then gives a final line):
  - decide : 20 game states + order -> pick an action (cases in bench_cases.py, answer "ACTION: <key>")
  - yesno  : 12 yes/no questions on game states (danger, order done, hungry...)
  - know   : 18 pure Minecraft knowledge questions (recipes, tools, mobs)
Metrics per model: accuracy per suite, invalid answers, mean latency, tokens, tok/s.

    python llm_bench.py                      # all models
    python llm_bench.py --models bonsai,spark --reasoning on
Writes results/llm_bench_<tag>.jsonl and prints a table.
"""
import argparse
import os
import json
import random
import re
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

from bench_cases import CHOICE_CASES, NOUL_CASES

# Windows PC: models/binary borrowed from Desktop/Dev/localai. Linux (vast.ai): set LLAMA_SERVER and M2X_MODELS
# (setup_vast.sh builds ~/llama.cpp and expects GGUFs in ~/models with the same sub-paths).
ROOT = Path(r"C:\Users\noanh\Desktop\Dev\localai")
SERVER = Path(os.environ.get("LLAMA_SERVER", ROOT / "llama.cpp" / "llama-server.exe"))
M = Path(os.environ.get("M2X_MODELS", ROOT / "models"))
MODELS = {
    "bonsai2b": M / "compare/Ternary-Bonsai-2-2B-Q2_0.gguf",
    "lfm3": M / "LFM3-1.7B-QAD-Q4_0.gguf",
    "lfm3unc": M / "compare/LFM3-1.7B-Uncensored-AD-Q4_K_M.gguf",
    "spark4b": M / "compare/Spark-X2.6-4B-Q4_K_M.gguf",
    "sharp4b": M / "compare/Sharp-Spark-X2.6-4B-Q4_K_XL.gguf",
    "k2_4b": M / "compare/K2-Horizon-4B-Q4_K_M.gguf",
    "nemotron4b": M / "compare/NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf",
}
PORT = 8090
URL = f"http://127.0.0.1:{PORT}"
OUT = Path(__file__).parent / "results"

SYSTEM = ("You are the brain of a Minecraft survival player. Be brief: at most two short sentences of reasoning, "
          "then the final answer line exactly in the requested format.")
# answer styles: system prompt, max_tokens, grammar mode (None | "direct" = only the answer line | "short" = <=1 short line then answer)
STYLES = {
    "full": (SYSTEM, None, None),
    "short": ("You are the brain of a Minecraft survival player. Reply with ONE reason of at most 8 words on the first line, "
              "then the final answer line exactly in the requested format. Nothing else.", 40, None),
    "direct": ("You are the brain of a Minecraft survival player. Reply ONLY with the final answer line in the requested format. "
               "No reasoning.", 16, None),
    "gbnf": ("You are the brain of a Minecraft survival player. Reply ONLY with the final answer line in the requested format. "
             "No reasoning.", 24, "direct"),
    "gbnf_short": ("You are the brain of a Minecraft survival player. Reply with ONE reason of at most 8 words on the first line, "
                   "then the final answer line exactly in the requested format. Nothing else.", 48, "short"),
    "gbnf_120": ("You are the brain of a Minecraft survival player. Reply with ONE short reason on the first line "
                 "(do not restate the state, name the deciding fact), then the final answer line exactly in the requested format.", 64, "short120"),
    "gbnf_struct": ("You are the brain of a Minecraft survival player. Reply in exactly this format:\n"
                    "Threat: <the most urgent danger, or none>\nPriority: <what matters most right now, few words>\n"
                    "then the final answer line exactly in the requested format.", 64, "struct"),
}
STYLE = "full"


def gbnf(prefix, answers, mode):
    alts = " | ".join(json.dumps(a) for a in answers)
    if mode == "short120":
        return f'root ::= reason "\\n" "{prefix}" ans\nreason ::= [^\\n]{{1,120}}\nans ::= {alts}\n'
    if mode == "struct":
        return (f'root ::= "Threat: " f "\\nPriority: " f "\\n{prefix}" ans\nf ::= [^\\n]{{1,40}}\nans ::= {alts}\n')
    if mode == "short":
        return f'root ::= reason "\\n" "{prefix}" ans\nreason ::= [^\\n]{{1,60}}\nans ::= {alts}\n'
    return f'root ::= "{prefix}" ans\nans ::= {alts}\n'

KNOW = [  # (question, regex the short answer must match)
    ("How many planks do you get from crafting one oak log?", r"\b4\b|four"),
    ("How many sticks do you get from crafting two planks?", r"\b4\b|four"),
    ("How many planks are needed to craft a crafting table?", r"\b4\b|four"),
    ("What is the weakest pickaxe that can mine iron ore?", r"stone"),
    ("What is the weakest pickaxe that can mine diamond ore?", r"iron"),
    ("What block do you get when you mine stone with a normal pickaxe?", r"cobble"),
    ("What do you get by smelting raw iron in a furnace?", r"iron ingot"),
    ("A furnace is crafted from 8 of which block?", r"cobble"),
    ("Which common hostile mob hisses and then explodes?", r"creeper"),
    ("Is a cow hostile to the player? Answer yes or no.", r"\bno\b"),
    ("What is the maximum stack size of most blocks, like dirt?", r"\b64\b"),
    ("What is the maximum stack size of ender pearls?", r"\b16\b"),
    ("A torch is crafted from a stick and which other item?", r"coal|charcoal"),
    ("Which block forms when flowing water touches a lava source block?", r"obsidian"),
    ("Which of these burns in sunlight: zombie, creeper or spider?", r"zombie"),
    ("How many wool blocks are needed to craft a bed?", r"\b3\b|three"),
    ("Which tool lets you collect wool from a sheep without killing it?", r"shears"),
    ("In which dimension do blazes (source of blaze rods) live?", r"nether"),
]


def chat(user, max_tokens, answers=None, prefix="ACTION: "):
    system, mt, gmode = STYLES[STYLE]
    body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": min(max_tokens, mt) if mt else max_tokens, "temperature": 0.1, "top_k": 40, "cache_prompt": True}
    if gmode and answers:
        body["grammar"] = gbnf(prefix, answers, gmode)
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        j = json.load(r)
    ms = (time.perf_counter() - t0) * 1000
    msg = j["choices"][0]["message"]
    text = (msg.get("content") or "").strip()
    return text, ms, j["usage"]["completion_tokens"], j.get("timings", {}).get("predicted_per_second")


def last_match(pat, text):
    m = re.findall(pat, text, re.I | re.M)
    return m[-1].strip() if m else None


# distractors in the agent.js key style, to test precision with a long option list (~40 keys)
DISTRACT = {f"{v}:{t}": f"{d} the {t.replace('_', ' ')}" for v, d, ts in [
    ("goto_block", "Walk / go to", ["gold_block", "chest", "furnace", "grass_block", "gravel", "sand", "water"]),
    ("break", "Break / mine / destroy", ["grass_block", "dirt", "gravel", "sand", "glass", "oak_leaves", "chest"]),
    ("use_block", "Use / open", ["chest", "furnace", "lever", "oak_door", "barrel"]),
    ("place", "Place a cobblestone block on top of", ["dirt", "grass_block", "sand", "gravel"]),
    ("equip", "Equip / hold", ["torch", "bucket", "shield", "bow"]),
    ("toss", "Throw away all the", ["dirt", "gravel", "rotten_flesh"]),
    ("goto_entity", "Walk / go to", ["cow", "pig", "sheep", "chicken"]),
] for t in ts}


def decide_case(cname, state, cands, exp, seed, args, extra=None):
    opts_d = dict(cands)
    if extra:
        opts_d.update(extra)
    keys = list(opts_d); random.Random(f"{seed}:{cname}").shuffle(keys)
    opts = "\n".join(f"- {k}: {opts_d[k]}" for k in keys)
    u = f"Game state (JSON): {state}\n\nPossible actions:\n{opts}\n\nWhich action should the player take right now? " \
        f"End with a line 'ACTION: <key>' using one key from the list."
    text, ms, tok, tps = chat(u, args.max_tokens, keys)
    got = last_match(r"ACTION:\s*`?([\w:]+)", text)
    return {"case": cname, "expected": exp, "got": got, "valid": got in opts_d, "ok": got == exp,
            "ms": ms, "tokens": tok, "tps": tps, "text": text, "seed": seed, "n_opts": len(opts_d)}


def run_extra(name, args):
    rows = []
    for _, cname, state, cands, exp in CHOICE_CASES:   # same cases, 2 more option orders
        for seed in (1, 2):
            rows.append({"suite": "shuffle", **decide_case(cname, state, cands, exp, seed, args)})
    for _, cname, state, cands, exp in CHOICE_CASES:   # ~40 options
        rows.append({"suite": "long", **decide_case(cname, state, cands, exp, 0, args, DISTRACT)})
    for r in rows:
        r["model"] = name
    return rows


def run_model(name, args):
    if args.suites == "extra":
        return run_extra(name, args)
    rows = []
    rng = random.Random(0)
    for cat, cname, state, cands, exp in CHOICE_CASES:
        keys = list(cands); rng.shuffle(keys)
        opts = "\n".join(f"- {k}: {cands[k]}" for k in keys)
        u = f"Game state (JSON): {state}\n\nPossible actions:\n{opts}\n\nWhich action should the player take right now? " \
            f"End with a line 'ACTION: <key>' using one key from the list."
        text, ms, tok, tps = chat(u, args.max_tokens, keys)
        got = last_match(r"ACTION:\s*`?(\w+)", text)
        rows.append({"suite": "decide", "case": cname, "expected": exp, "got": got, "valid": got in cands,
                     "ok": got == exp, "ms": ms, "tokens": tok, "tps": tps, "text": text})
    for cname, q, yes_state, no_state in NOUL_CASES:
        for st, exp in ((yes_state, "yes"), (no_state, "no")):
            text, ms, tok, tps = chat(f"Game state (JSON): {st}\n\nQuestion: {q}\nEnd with a line 'ANSWER: yes' or 'ANSWER: no'.", args.max_tokens,
                                         ["yes", "no"], "ANSWER: ")
            got = last_match(r"ANSWER:\s*\**\s*(yes|no)\b", text)
            got = got.lower() if got else None
            rows.append({"suite": "yesno", "case": f"{cname}_{exp}", "expected": exp, "got": got, "valid": got is not None,
                         "ok": got == exp, "ms": ms, "tokens": tok, "tps": tps, "text": text})
    for q, pat in KNOW:
        text, ms, tok, tps = chat(f"{q}\nEnd with a line 'ANSWER: <short answer>'.", args.max_tokens)
        got = last_match(r"ANSWER:\s*(.+)$", text)
        rows.append({"suite": "know", "case": q, "expected": pat, "got": got, "valid": got is not None,
                     "ok": bool(got and re.search(pat, got, re.I)), "ms": ms, "tokens": tok, "tps": tps, "text": text})
    for r in rows:
        r["model"] = name
    return rows


def wait_health(proc, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(URL + "/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False


def summary(rows):
    if any(r["suite"] in ("shuffle", "long") for r in rows):
        print(f"\n{'model':18} {'decide':>6} {'yesno':>6} {'shuf':>6} {'stable':>7} {'long':>6} {'inval':>5} {'msDec':>6} {'p90':>6} {'tok':>5}")
        for name in dict.fromkeys(r["model"] for r in rows):
            rs = [r for r in rows if r["model"] == name]
            acc = lambda s: f"{sum(r['ok'] for r in rs if r['suite'] == s)}/{sum(1 for r in rs if r['suite'] == s)}"
            by = {}
            for r in rs:
                if r["suite"] in ("decide", "shuffle"):
                    by.setdefault(r["case"], []).append(r["ok"])
            stable = f"{sum(all(v) for v in by.values())}/{len(by)}"
            dec = sorted(r["ms"] for r in rs if r["suite"] in ("decide", "shuffle", "long"))
            print(f"{name:18} {acc('decide'):>6} {acc('yesno'):>6} {acc('shuffle'):>6} {stable:>7} {acc('long'):>6} "
                  f"{sum(not r['valid'] for r in rs if r['suite'] != 'know'):>5} {statistics.median(dec):>6.0f} "
                  f"{dec[int(.9 * len(dec))]:>6.0f} {statistics.mean(r['tokens'] for r in rs if r['suite'] != 'know'):>5.0f}")
        return
    print(f"\n{'model':12} {'decide':>7} {'yesno':>7} {'know':>7} {'total':>7} {'invalid':>8} {'ms/q':>7} {'tok/q':>6} {'tok/s':>6}")
    for name in dict.fromkeys(r["model"] for r in rows):
        rs = [r for r in rows if r["model"] == name]
        acc = lambda s: f"{sum(r['ok'] for r in rs if r['suite'] == s)}/{sum(1 for r in rs if r['suite'] == s)}"
        tps = [r["tps"] for r in rs if r["tps"]]
        print(f"{name:12} {acc('decide'):>7} {acc('yesno'):>7} {acc('know'):>7} {sum(r['ok'] for r in rs):>3}/{len(rs):<3} "
              f"{sum(not r['valid'] for r in rs):>8} {statistics.median(r['ms'] for r in rs):>7.0f} "
              f"{statistics.mean(r['tokens'] for r in rs):>6.0f} {statistics.median(tps) if tps else 0:>6.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--reasoning", default="off", choices=["off", "on"])
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--suites", default="base", choices=["base", "extra", "both"])
    ap.add_argument("--styles", default="full", help="comma list of " + ",".join(STYLES))
    args = ap.parse_args()
    tag = args.tag or f"r{args.reasoning}_{time.strftime('%Y%m%d-%H%M')}"
    OUT.mkdir(exist_ok=True)
    out = OUT / f"llm_bench_{tag}.jsonl"
    all_rows = []
    for name in args.models.split(","):
        cmd = [str(SERVER), "-m", str(MODELS[name]), "--host", "127.0.0.1", "--port", str(PORT), "-ngl", "99", "-fa", "on",
               "-c", "4096", "-np", "1", "--load-mode", "none", "--jinja", "--reasoning-format", "deepseek", "--reasoning", args.reasoning]
        if args.reasoning == "on":
            cmd += ["--reasoning-budget", "256"]
        log = open(OUT / f"llm_bench_{name}_server.log", "w")
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            if not wait_health(proc):
                print(f"{name}: server failed to start (see results/llm_bench_{name}_server.log)", flush=True)
                continue
            chat("Say OK.", 4)  # warmup
            global STYLE
            for style in args.styles.split(","):
                STYLE = style
                for suites in (["base", "extra"] if args.suites == "both" else [args.suites]):
                    t0 = time.time()
                    rows = run_model(name, argparse.Namespace(**{**vars(args), "suites": suites}))
                    for r in rows:
                        r["style"] = style
                        r["model"] = f"{name}/{style}"
                    print(f"{name}/{style}/{suites}: {sum(r['ok'] for r in rows)}/{len(rows)} in {time.time() - t0:.0f}s", flush=True)
                    with out.open("a", encoding="utf-8") as f:
                        for r in rows:
                            f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    all_rows += rows
        except Exception as e:
            print(f"{name}: error {e}", flush=True)
        finally:
            proc.kill(); proc.wait(); log.close()
            time.sleep(2)
    summary(all_rows)
    print(f"\nrows: {out}")


if __name__ == "__main__":
    main()
