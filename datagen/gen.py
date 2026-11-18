"""Data engine v0: procedural "get N ITEM" episodes played by the exact expert in the simulator.

    sim/.venv/bin/python datagen/gen.py --n 200 --start 0 --out data/gen/expert_v0.jsonl

Each episode = the same stream the bench uses (<obs>, <chat NAME> order, turns, <res>/<ev>/<d>), so a kept
episode is directly a training example. Only verified successes are kept by default (--keep-fail to keep all).
Seeds 900000-999999 and the bench player names are reserved for the bench (memory/bench-frozen.md).
"""
import argparse
import io
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "bench"))
sys.path.insert(0, os.path.join(ROOT, "sim"))
from episode import run_task  # noqa: E402
from expert import Expert, canon, canon_inv  # noqa: E402
from m2x import World  # noqa: E402

BENCH_SEEDS = range(900000, 1000000)
BENCH_NAMES = {"Lina", "Tomy", "Sam", "Kev"}
NAMES = ["Nolan", "Jade", "Raph", "Ines", "Yanis", "Lou", "Matteo", "Chloe", "Enzo", "Lea", "Theo", "Manon", "Hugo",
         "Zoe", "Noah", "Ambre", "Sacha", "Mila", "Nael", "Emma", "xX_Dark_Xx", "pepito", "Bubu", "Frost", "Kaio",
         "Lyna", "Axel", "Nina", "Tim", "Mael"]
assert not BENCH_NAMES & set(NAMES)

# goal item -> (weight, n range, FR names)
# goal item -> (weight, n range, [(phrase for 1, noun for N)])
GOALS = {
    "crafting_table": (3, (1, 1), [("une table de craft", "tables de craft"), ("un établi", "établis")]),
    "stick": (2, (4, 16), [("des bâtons", "bâtons"), ("des sticks", "sticks")]),
    "wooden_pickaxe": (6, (1, 1), [("une pioche en bois", "pioches en bois")]),
    "stone_pickaxe": (8, (1, 1), [("une pioche en pierre", "pioches en pierre"), ("une pioche en stone", "pioches en stone")]),
    "iron_pickaxe": (10, (1, 1), [("une pioche en fer", "pioches en fer"), ("une pioche en iron", "pioches en iron")]),
    "stone_sword": (3, (1, 1), [("une épée en pierre", "épées en pierre")]),
    "iron_sword": (4, (1, 1), [("une épée en fer", "épées en fer")]),
    "furnace": (4, (1, 1), [("un four", "fours"), ("un furnace", "furnaces")]),
    "chest": (4, (1, 2), [("un coffre", "coffres")]),
    "torch": (5, (4, 16), [("des torches", "torches")]),
    "iron_ingot": (5, (2, 8), [("du fer", "lingots de fer"), ("des lingots de fer", "lingots de fer")]),
    "coal": (3, (2, 8), [("du charbon", "charbons"), ("du coal", "coal")]),
    "cobblestone": (3, (8, 32), [("de la cobble", "cobble"), ("de la pierre", "blocs de pierre")]),
    "glass": (2, (2, 8), [("du verre", "blocs de verre")]),
    "bucket": (3, (1, 1), [("un seau", "seaux")]),
    "shield": (2, (1, 1), [("un bouclier", "boucliers")]),
    "diamond": (5, (1, 2), [("des diamants", "diamants"), ("des diams", "diams")]),
    "stone_axe": (2, (1, 1), [("une hache en pierre", "haches en pierre")]),
    "iron_shovel": (1, (1, 1), [("une pelle en fer", "pelles en fer")]),
}
ORDERS = ["fais {x}", "tu peux me faire {x} ?", "go {x}", "ramène {x} stp", "il me faut {x}", "fabrique {x}",
          "trouve {x}", "{x} stp", "tu me fais {x} ?", "va chercher {x}", "file moi {x}", "jveux {x}"]
ORDERS_N = ["fais {n} {x}", "il me faut {n} {x}", "ramène {n} {x}", "jai besoin de {n} {x} stp", "{n} {x} stp",
            "tu peux me faire {n} {x} ?"]
# starter kits (part of the variety: the expert must skip what it already has)
KITS = [{}, {}, {}, {"oak_log": 4}, {"birch_log": 6}, {"oak_planks": 8, "stick": 4}, {"wooden_pickaxe": 1},
        {"stone_pickaxe": 1, "oak_log": 3}, {"stone_pickaxe": 1, "coal": 4, "crafting_table": 1},
        {"iron_pickaxe": 1, "bread": 4}, {"cobblestone": 16, "oak_log": 2}, {"bread": 6, "torch": 8}]
NATURAL = [dict(cmd="time", t=1000), dict(cmd="peaceful", on=True), dict(cmd="spawning", on=False)]


def sample_task(rng, seed, item=None):
    items = list(GOALS)
    item = item or rng.choices(items, [GOALS[i][0] for i in items])[0]
    w, (lo, hi), names = GOALS[item]
    n = rng.randint(lo, hi)
    kit = dict(rng.choice(KITS))
    who = rng.choice(NAMES)
    one, many = rng.choice(names)
    if n > 1 and (lo > 1 or rng.random() < 0.7):
        order, label = rng.choice(ORDERS_N).format(n=n, x=many), f"{n} {many}"
    else:
        order, label = rng.choice(ORDERS).format(x=one), one
    return dict(seed=seed, item=item, n=n, kit=kit, who=who, order=order, label=label)


def scenario(task, max_turns=60):
    item, n = task["item"], task["n"]

    def check(s, s0, ep):
        inv = s["inv"]
        return (canon_inv(inv).get(canon(item), 0) if canon(item) != item else inv.get(item, 0)) >= n

    setup = NATURAL + [dict(cmd="give", item=k, n=v) for k, v in task["kit"].items()]
    return dict(name=f"{item}_{task['seed']}", seed=task["seed"], setup=setup, prompt=[f"<chat {task['who']}> {task['order']}"],
                check=check, max_turns=max_turns if item != "diamond" else 100,
                max_sim_s=3600 if item != "diamond" else 7200, max_wall_s=120, max_idle=2)


def run_one(task):
    assert task["seed"] not in BENCH_SEEDS
    w = World(task["seed"])
    brain = Expert(w, task["item"], task["n"], rng=random.Random(task["seed"]), label=task.get("label"))
    log = io.StringIO()
    try:
        r, ep = run_task(w, brain, scenario(task), log=log)
    except Exception as e:          # a crash is a failed episode, counted and reported
        return dict(ok=False, end=f"crash {type(e).__name__}: {e}"), log.getvalue()
    return r, log.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--start", type=int, default=0, help="first seed (0-899999)")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "gen", "expert_v0.jsonl"))
    ap.add_argument("--keep-fail", action="store_true")
    ap.add_argument("--only", default="", help="comma list of goal items")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rng = random.Random(args.start)
    stats = defaultdict(Counter)
    fails = Counter()
    t0 = time.time()
    tasks = []
    only = args.only.split(",") if args.only else None
    for i in range(args.n):
        tasks.append(sample_task(rng, args.start + i, rng.choice(only) if only else None))
    with open(args.out, "a", encoding="utf-8") as f, Pool(args.jobs) as pool:
        for task, (r, text) in zip(tasks, pool.imap(run_one, tasks)):
            stats[task["item"]]["ok" if r["ok"] else "fail"] += 1
            if not r["ok"]:
                fails[f"{task['item']}: {r['end']}"] += 1
            if r["ok"] or args.keep_fail:
                f.write(json.dumps(dict(task=task, ok=r["ok"], end=r["end"], sim_s=r.get("sim_s"), turns=r.get("turns"),
                                        acts=r.get("acts"), act_ok=r.get("act_ok"), deaths=r.get("deaths"), stream=text),
                                   ensure_ascii=False) + "\n")
    ok = sum(c["ok"] for c in stats.values())
    print(f"{ok}/{args.n} ok in {time.time() - t0:.0f}s -> {args.out}")
    for it, c in sorted(stats.items()):
        print(f"  {it:16} {c['ok']}/{c['ok'] + c['fail']}")
    for k, v in fails.most_common(15):
        print(f"  FAIL x{v} {k}")


if __name__ == "__main__":
    main()
