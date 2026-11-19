"""Smoke test of the data engine families: every family plays, keeps a high success rate, writes only valid lines.

    sim/.venv/bin/python datagen/test_families.py          # ~10 s on 4 cores
"""
import os
import sys
from collections import Counter
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import random  # noqa: E402

from families import FAMILIES  # noqa: E402
from gen import BENCH_SEEDS, run_one, sample_task  # noqa: E402

N = 40
MIN_OK = {"combat": 0.75, "get_danger": 0.8, "danger_seen": 0.75}


def main():
    rng = random.Random(123)
    tasks = [sample_task(rng, 500000 + i) for i in range(N)]
    for f, (_, sample, _, _) in FAMILIES.items():
        tasks += [sample(rng, 500000 + len(tasks) + i) for i in range(N)]
    assert not any(t["seed"] in BENCH_SEEDS for t in tasks)
    ok, bad = Counter(), []
    with Pool(max(1, (os.cpu_count() or 2))) as pool:
        for t, (r, text) in zip(tasks, pool.imap(run_one, tasks)):
            fam = t.get("family", "get")
            ok[fam, r["ok"]] += 1
            for l in text.split("\n"):
                if l.startswith("<res> invalid"):
                    bad.append((fam, l))
    fails = []
    for fam in ["get"] + list(FAMILIES):
        n_ok, n = ok[fam, True], ok[fam, True] + ok[fam, False]
        rate = n_ok / max(1, n)
        print(f"{fam:12} {n_ok}/{n}")
        if rate < MIN_OK.get(fam, 0.85):
            fails.append(fam)
    print(f"invalid lines: {len(bad)} {bad[:5]}")
    assert not bad, "invalid DSL lines in expert streams"
    assert not fails, f"success rate too low: {fails}"
    print("OK")


if __name__ == "__main__":
    main()
