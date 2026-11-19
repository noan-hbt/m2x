"""Print labelled wake streams: `show.py FILE [N] [--family F] [--cf]` (label in brackets after each labelled line;
--cf: only episodes with a counterfactual wake)."""
import json
import sys

args = [a for a in sys.argv[1:] if not a.startswith("--")]
fam = next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--family"), None)
only_cf = "--cf" in sys.argv
n = int(args[1]) if len(args) > 1 else 1
shown = 0
for row in open(args[0], encoding="utf-8"):
    r = json.loads(row)
    if fam and r["task"].get("family") != fam:
        continue
    if only_cf and not any(y and y["src"] == "cf" and y["y"] != "none" for y in r["labels"]):
        continue
    print(f"===== {r['task'].get('family')} seed {r['task']['seed']} {r['result']}")
    in_obs = False
    for l, y in zip(r["lines"], r["labels"]):
        if l.startswith("<obs>"):
            in_obs = True
        if not in_obs:
            tag = ""
            if y:
                tag = f"    [{y['y']}/{y['src']}"
                if y.get("kind") == "chat":
                    tag += f" A delay {y['A']['delay']}s"
                elif y["src"] == "cf":
                    a, b = y["A"], y["B"]
                    tag += f" A d{a['deaths']} hp{a['hp']} ok{int(a['ok'])} | B d{b['deaths']} hp{b['hp']} ok{int(b['ok'])}"
                tag += "]"
            print(l + tag)
        if l.startswith("</obs>"):
            in_obs = False
    shown += 1
    if shown >= n:
        break
