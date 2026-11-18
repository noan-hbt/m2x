"""Differential test: random mutations of the golden sources, parse.py vs parse.js must agree exactly.
    python fuzz_parity.py [N=5000] [seed=0]
"""
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from parse import lex, parse_cond, parse_expect, parse_segment, parse_stmt, parse_turn, DslError  # noqa: E402

FNS = {"stmt": parse_stmt, "cond": parse_cond, "expect": parse_expect, "segment": parse_segment, "turn": parse_turn}
JUNK = [" ", "(", ")", "[", "]", "{", "}", ",", ";", "=", "~", "+", "-", "!", "&", "|", "<", ">", "\"", "$b", "$e9",
        "@", "#", "tag:", "until(", "expect:", " in ", "1", "2.5", "30s", "seq[", "if(", "else", "x", "Z", "é", "\\",
        "stone", "oak_planks", "#zombie", "@home", "$c0", "night", "hp<3"]


def mutate(src, rnd):
    s = src
    for _ in range(rnd.randint(1, 3)):
        op = rnd.random()
        i = rnd.randint(0, len(s))
        if op < 0.35 and s:
            j = min(len(s), i + rnd.randint(1, 6))
            s = s[:i] + s[j:]
        elif op < 0.7:
            s = s[:i] + rnd.choice(JUNK) + s[i:]
        else:
            try:
                toks = [t for t in lex(s) if t[0] != "EOF"]
            except DslError:
                toks = []
            if len(toks) >= 2:
                a, b = sorted(rnd.sample(range(len(toks)), 2))
                ta, tb = toks[a], toks[b]
                s = s[:ta[2]] + tb[1] + s[ta[2] + len(ta[1]):tb[2]] + ta[1] + s[tb[2] + len(tb[1]):]
    return s


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    rnd = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    lines = open(os.path.join(HERE, "golden", "dsl.jsonl"), encoding="utf-8").read().splitlines()
    ctx = json.loads(lines[0])["ctx"]
    cases = [json.loads(x) for x in lines[1:]]
    reqs = []
    for _ in range(n):
        c = rnd.choice(cases)
        reqs.append({"kind": c["kind"], "src": mutate(c["src"], rnd), "ctx": ctx if rnd.random() < 0.8 else None})
    inp = "\n".join(json.dumps(r, ensure_ascii=False) for r in reqs) + "\n"
    out = subprocess.run(["node", os.path.join(HERE, "parse.js")], input=inp.encode("utf-8"),
                         capture_output=True, check=True).stdout.decode("utf-8").splitlines()
    assert len(out) == len(reqs), (len(out), len(reqs))
    diffs = 0
    oks = 0
    for req, js in zip(reqs, out):
        try:
            py = FNS[req["kind"]](req["src"], req["ctx"])
        except Exception as e:  # a crash is a bug too
            py = {"crash": repr(e)}
        js = json.loads(js)
        oks += bool(py.get("ok"))
        if py != js:
            diffs += 1
            if diffs <= 10:
                print(f"DIFF {req['kind']}: {req['src']!r}\n  py {py}\n  js {js}")
    print(f"{n} mutated inputs ({oks} still valid): {diffs} differences")
    sys.exit(1 if diffs else 0)


if __name__ == "__main__":
    main()
