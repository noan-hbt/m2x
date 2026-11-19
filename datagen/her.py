"""Hindsight relabeling (HER) of failed expert episodes, verified by replay in the simulator.

    sim/.venv/bin/python datagen/her.py --n 20000 --start 0 --jobs 24 --out data/gen/her_v0.jsonl

For each procedural task (same sampler as gen.py) the expert plays the original goal. When it fails, we look at
what it really obtained on the way (e.g. a stone pickaxe, 6 coal and 3 raw iron while hunting diamonds), pick a
relabeled goal "get N' of X" among those, rewrite the order (and the goal name inside <think>), then REPLAY the
expert's own turns in a fresh world with the same seed until X >= N'. The kept stream is the one the replay
produced, so every relabeled episode is a verified success in the exact stream format. Its last turn is a <say>.
"""
import argparse
import io
import json
import os
import random
import re
import sys
import time
from collections import Counter
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "bench"))
sys.path.insert(0, os.path.join(ROOT, "sim"))
from brains import Brain, Turn  # noqa: E402
from episode import run_task  # noqa: E402
from expert import SAY_DONE, THINK_DESCEND, Expert, canon, canon_inv  # noqa: E402
from gen import BENCH_SEEDS, GOALS, ORDERS, ORDERS_N, sample_task, scenario  # noqa: E402
from m2x import World  # noqa: E402

# goals that only make sense as relabels (raw materials picked up on the way)
EXTRA = {
    "oak_log": ((2, 16), [("du bois", "bûches"), ("des bûches", "bûches"), ("des logs", "logs")]),
    "raw_iron": ((1, 8), [("du fer brut", "fer brut"), ("du minerai de fer", "minerais de fer")]),
    "raw_copper": ((2, 16), [("du cuivre", "cuivres bruts")]),
    "sand": ((2, 16), [("du sable", "blocs de sable")]),
    "redstone": ((2, 16), [("de la redstone", "redstone")]),
    "lapis_lazuli": ((2, 16), [("du lapis", "lapis")]),
    "raw_gold": ((1, 8), [("de l'or brut", "ors bruts")]),
}
RELABEL = {k: (v[1], v[2]) for k, v in GOALS.items()}
RELABEL.update(EXTRA)
# a relabel must not reveal the original goal: words that would betray it inside the kept prefix
DIAMOND_WORDS = re.compile(r"diam|y -54|vers le fond|en bas")


def count(inv, item):
    return canon_inv(inv).get(canon(item), 0) if canon(item) != item else inv.get(item, 0)


def order_for(rng, item, n):
    (lo, hi), names = RELABEL[item]
    one, many = rng.choice(names)
    if n > 1:
        return rng.choice(ORDERS_N).format(n=n, x=many), f"{n} {many}"
    return rng.choice(ORDERS).format(x=one), one


class Recorder:
    """Inventory after each brain turn, filled while the expert plays (no extra sim work)."""

    def __init__(self, world, brain):
        self.w, self.b, self.invs = world, brain, []
        inner = brain.turn

        def turn(stream, ctx, mode="any", scenario=None):
            self.invs.append(dict(self.w.state()["inv"]))   # inventory BEFORE this turn = after the previous one
            return inner(stream, ctx, mode=mode, scenario=scenario)
        brain.turn = turn


class Replay(Brain):
    """Plays back recorded turn texts (with the goal label rewritten); says done once the relabeled goal holds."""
    name = "replay"

    def __init__(self, world, item, n, turns, label, rng):
        self.w, self.item, self.n, self.turns, self.label, self.rng = world, item, n, turns, label, rng
        self.reset()

    def reset(self):
        self.i = 0

    def turn(self, stream, ctx, mode="any", scenario=None):
        if count(self.w.state()["inv"], self.item) >= self.n:
            return Turn(f"<say> {self.rng.choice(SAY_DONE).format(goal=self.label)}\n<eot>", 0.0)
        if self.i >= len(self.turns):
            return Turn("<eot>", 0.0)
        t = self.turns[self.i]
        self.i += 1
        return Turn(t, 0.0)


def candidates(task, invs):
    """(item, n, cut) relabels: item reached n at turn `cut` (exclusive), more than the starting kit had."""
    start = invs[0]
    out = []
    for item in RELABEL:
        if canon(item) == canon(task["item"]):
            continue
        have0 = count(start, item)
        best = None
        for i, inv in enumerate(invs[1:], 1):
            c = count(inv, item)
            if c > have0 and (best is None or c > best[1]):
                best = (i, c)
        if best:
            (lo, hi), _ = RELABEL[item]
            n = min(best[1], hi)
            cut = next(i for i, inv in enumerate(invs) if count(inv, item) >= n)
            if n >= lo:
                out.append((item, n, cut))
    return out


def run_one(task):
    assert task["seed"] not in BENCH_SEEDS
    w = World(task["seed"])
    rng = random.Random(task["seed"] * 7 + 1)
    ex = Expert(w, task["item"], task["n"], rng=random.Random(task["seed"]), label=task.get("label"))
    rec = Recorder(w, ex)
    try:
        r, ep = run_task(w, ex, scenario(task), log=io.StringIO())
    except Exception as e:
        return dict(status="crash", why=f"{type(e).__name__}: {e}")
    if r["ok"]:
        return dict(status="orig_ok")
    rec.invs.append(dict(w.state()["inv"]))
    turns = [t["text"] for t in ep.m["trace"]]
    cands = candidates(task, rec.invs)
    rng.shuffle(cands)
    cands.sort(key=lambda c: -c[2])          # prefer the goal reached last (longest, most informative prefix)
    for item, n, cut in cands:
        prefix = turns[:cut]
        order, label = order_for(rng, item, n)
        old = task.get("label") or ""
        prefix = [t.replace(old, label) if old else t for t in prefix]
        thinks = " ".join(l for t in prefix for l in t.splitlines() if l.startswith("<think>"))
        if canon(item) != "diamond" and (DIAMOND_WORDS.search(thinks) or any(d in thinks for d in THINK_DESCEND)):
            continue
        new = dict(task, item=item, n=n, order=order, label=label, her_from=dict(item=task["item"], n=task["n"]))
        w2 = World(task["seed"])
        log = io.StringIO()
        try:
            r2, _ = run_task(w2, Replay(w2, item, n, prefix, label, rng), scenario(new), log=log)
        except Exception as e:
            return dict(status="crash", why=f"replay {type(e).__name__}: {e}")
        if r2["ok"] and r2.get("stopped") is not False:
            return dict(status="her_ok", task=new, r=r2, stream=log.getvalue())
        return dict(status="replay_diverged", why=f"{item} {n} {r2['end']}")
    return dict(status="no_relabel")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "gen", "her_v0.jsonl"))
    ap.add_argument("--only", default="", help="comma list of original goal items (e.g. diamond,glass)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rng = random.Random(args.start)
    only = args.only.split(",") if args.only else None
    tasks = [sample_task(rng, args.start + i, rng.choice(only) if only else None) for i in range(args.n)]
    st, relab, why = Counter(), Counter(), Counter()
    t0 = time.time()
    with open(args.out, "a", encoding="utf-8") as f, Pool(args.jobs) as pool:
        for task, res in zip(tasks, pool.imap(run_one, tasks)):
            st[res["status"]] += 1
            if res.get("why"):
                why[res["why"].split(" ")[0] + " " + res["why"].split(" ")[-1]] += 1
            if res["status"] == "her_ok":
                t, r = res["task"], res["r"]
                relab[f"{t['her_from']['item']} -> {t['item']}"] += 1
                f.write(json.dumps(dict(task=t, ok=True, end=r["end"], sim_s=r.get("sim_s"), turns=r.get("turns"),
                                        acts=r.get("acts"), act_ok=r.get("act_ok"), deaths=r.get("deaths"), her=True,
                                        stream=res["stream"]), ensure_ascii=False) + "\n")
    print(f"{args.n} tasks in {time.time() - t0:.0f}s -> {args.out}")
    for k, v in st.most_common():
        print(f"  {k:16} {v}")
    for k, v in relab.most_common(20):
        print(f"  HER {v:5}  {k}")
    for k, v in why.most_common(8):
        print(f"  why x{v} {k}")


if __name__ == "__main__":
    main()
