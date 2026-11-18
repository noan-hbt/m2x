"""Suites "general" and "decide" (M2X bench v0).

general: 75 fixed items to check that surgery / fine-tuning did not kill general reasoning — 25 GSM8K (test, MIT),
25 ARC-Challenge (test, CC-BY-SA), 25 MGSM French (test, CC-BY-SA), sampled once with seeds 900000-900002
(bench/data/general.jsonl). Free reasoning, final line "ANSWER: x".
decide: the pre-M2X short-decision suites of llm_bench.py (decide 20, yesno 12, know 18), unchanged, so the K2
baseline numbers stay comparable.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ITEMS = [json.loads(l) for l in open(os.path.join(HERE, "data", "general.jsonl"), encoding="utf-8")]
SYS = "Solve the problem. Think step by step briefly, then end with a final line 'ANSWER: <answer>' (a number, or the letter of the choice)."


def norm_num(s):
    s = re.sub(r"(\d),(\d{1,2})\b(?!\d)", r"\1.\2", s.strip())     # French decimal comma
    s = s.replace(",", "").replace(" ", "").replace("\u202f", "").replace("$", "").rstrip(".")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    v = float(m[0])
    return str(int(v)) if v == int(v) else str(v)


def run(brain, args, out):
    if not hasattr(brain, "chat"):
        print("  (brain without chat: skipped)")
        return []
    rows = []
    for it in ITEMS:
        t = brain.chat([{"role": "system", "content": SYS}, {"role": "user", "content": it["q"]}], max_tokens=768)
        m = re.findall(r"(?:ANSWER|R[ÉE]PONSE(?: FINALE)?)\s*\**\s*:\s*\**\s*([^\n*]+)", t.text, re.I)
        got = m[-1].strip() if m else None
        if it["kind"] == "num":
            ok = got is not None and norm_num(got) == norm_num(it["a"])
        else:
            ok = got is not None and re.match(r"\(?([A-E1-5])\b", got) is not None and re.match(r"\(?([A-E1-5])\b", got)[1] == it["a"]
        r = {"suite": "general", "set": it["id"], "n": it["n"], "ok": ok, "got": got, "expected": it["a"],
             "ms": round(t.ms), "tokens": t.tokens, "text": t.text}
        rows.append(r)
        out.write(json.dumps(r, ensure_ascii=False) + "\n")
    for s in ("gsm8k", "arc_c", "mgsm_fr"):
        rs = [r for r in rows if r["set"] == s]
        print(f"  {s:8} {sum(r['ok'] for r in rs)}/{len(rs)}", flush=True)
    return rows


def run_decide(brain, args, out):
    if not hasattr(brain, "url"):
        print("  (decide needs an OpenAI-compatible server: skipped)")
        return []
    sys.path.insert(0, ROOT)
    import argparse
    import llm_bench
    llm_bench.URL = brain.url
    llm_bench.STYLE = "full"
    rows = llm_bench.run_model(brain.name, argparse.Namespace(max_tokens=256, suites="base"))
    res = []
    for r in rows:
        r = {**r, "sub": r["suite"], "suite": "decide"}
        res.append(r)
        out.write(json.dumps(r, ensure_ascii=False) + "\n")
    for s in ("decide", "yesno", "know"):
        rs = [r for r in res if r["sub"] == s]
        print(f"  {s:7} {sum(r['ok'] for r in rs)}/{len(rs)}", flush=True)
    return res
