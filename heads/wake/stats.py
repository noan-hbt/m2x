"""Label balance of a wake JSONL: by label, by source, and for counterfactual points by trigger kind.
    sim/.venv/Scripts/python heads/wake/stats.py data/wake/wake_v0.jsonl"""
import json
import re
import sys
from collections import Counter, defaultdict


def trigger(line):
    if line.startswith("<chat"):
        return "chat"
    if line.startswith("<ev> hurt"):
        return "hurt"
    if line.startswith("<ev>"):
        return "ev:" + line.split()[1]
    if re.search(r"(^|; |<d> )\$e\d+ \w+ [1-4]m", line):
        return "near<=4"
    if re.search(r"(^|; |<d> )\$e\d+ \w+ \d+m", line):
        return "closer"
    if "+$e" in line:
        return "appears"
    if re.search(r"<d> hp \d+$", line):
        return "hp"
    if "-$e" in line:
        return "gone"
    return "other"


by = defaultdict(Counter)
lab, src = Counter(), Counter()
eps = 0
for row in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(row)
    eps += 1
    for l, y in zip(r["lines"], r["labels"]):
        if not y:
            continue
        lab[y["y"]] += 1
        src[y["src"]] += 1
        if y["src"] == "cf":
            by[trigger(l)][y["y"]] += 1
tot = sum(lab.values()) or 1
print(f"{eps} episodes, {tot} labels: " + ", ".join(f"{k} {v} ({100 * v / tot:.0f}%)" for k, v in lab.most_common()))
print("sources:", dict(src))
print("counterfactual points by trigger:")
for k, c in sorted(by.items(), key=lambda x: -sum(x[1].values())):
    n = sum(c.values())
    print(f"  {k:10} {n:5}  wake {100 * (n - c['none']) / n:3.0f}%  " + ", ".join(f"{a} {b}" for a, b in c.most_common()))
