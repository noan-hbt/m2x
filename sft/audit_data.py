"""Audit new datagen batches: kinds, names, parse errors, text diversity, mood, leaks."""
import collections
import json
import re
import sys

sys.path.insert(0, "dsl")
from parse import parse_segment, DslError  # noqa: E402

FILES = sys.argv[1:]
TAG = re.compile(r"^<(\w+)(?: ([^>]*))?>\s?(.*)$")
BENCH = {"Lina", "Tomy", "Sam", "Kev"}

for f in FILES:
    kinds, names, tags = collections.Counter(), collections.Counter(), collections.Counter()
    texts = collections.defaultdict(collections.Counter)
    perr, perr_ex, n, ok, seeds, streams, dup = 0, [], 0, 0, [], set(), 0
    moods = collections.Counter()
    verbs = collections.Counter()
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        n += 1
        ok += bool(r.get("ok"))
        t = r.get("task") or {}
        kinds[f"{r.get('family')}:{t.get('kind', '')}"] += 1
        if t.get("seed") is not None:
            seeds.append(t["seed"])
        for k in ("who",):
            if isinstance(t.get(k), str):
                names[t[k]] += 1
        for p in t.get("players") or []:
            names[p] += 1
        s = r.get("stream") or r.get("text") or ""
        h = hash(s)
        dup += h in streams
        streams.add(h)
        for ln in s.split("\n"):
            m = TAG.match(ln.strip())
            if not m:
                continue
            tag = m.group(1)
            tags[tag] += 1
            for nm in re.findall(r"<chat (\w+)>", ln):
                names[nm] += 1
            if tag in ("think", "say"):
                texts[tag][m.group(3).strip()] += 1
            if tag == "mood":
                moods[(m.group(2) or "").split()[0] if m.group(2) else "?"] += 1
            if tag in ("act", "q", "meta"):
                try:
                    parse_segment(ln.strip())
                    if tag == "act":
                        v = m.group(3).split()
                        if v:
                            verbs[v[0]] += 1
                except DslError as e:
                    perr += 1
                    if len(perr_ex) < 3:
                        perr_ex.append(f"{ln.strip()[:100]} -> {str(e)[:80]}")
                except Exception as e:  # noqa: BLE001
                    perr += 1
                    if len(perr_ex) < 3:
                        perr_ex.append(f"{ln.strip()[:100]} -> {type(e).__name__} {str(e)[:60]}")
    print(f"\n=== {f}: {n} records, ok {ok}, dup streams {dup}")
    print("  kinds:", dict(kinds.most_common(14)))
    if seeds:
        print(f"  seeds {min(seeds)}-{max(seeds)}, bench seeds: {sum(900000 <= x < 1000000 for x in seeds)}")
    print("  names:", dict(names.most_common(12)), "BENCH:", {k: names[k] for k in BENCH if names[k]})
    print("  tags:", dict(tags.most_common()))
    print("  parse errors:", perr, perr_ex)
    for k, c in texts.items():
        tot = sum(c.values())
        print(f"  {k}: {tot} lines, {len(c)} distinct ({len(c) / max(1, tot):.0%}); top: {[x for x, _ in c.most_common(3)]}")
    if moods:
        print("  moods:", dict(moods.most_common()))
    if verbs:
        print(f"  verbs ({len(verbs)}):", dict(verbs.most_common(20)))
