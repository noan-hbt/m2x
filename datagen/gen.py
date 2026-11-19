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
import re
import sys
import unicodedata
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
         "Axel", "Nina", "Tim", "Mael"]
assert not BENCH_NAMES & set(NAMES)


def norm(text):
    text = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text).split())


def bench_orders():
    """Order formulations of the frozen bench (memory/bench-frozen.md): never reused verbatim in the data."""
    from scenarios import ALL
    return {norm(l.split(">", 1)[1]) for sc in ALL for l in sc.get("prompt", []) if l.startswith("<chat")}


BENCH_ORDERS = bench_orders()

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


def sample_task(rng, seed, item=None, catalog="v2"):
    if catalog == "v2":           # every plannable item (datagen/goals.py), progression-stage kits
        import goals as G
        if item:
            n = rng.randint(*G.GOALS[item][1]) if item in G.GOALS else 1
        else:
            item, n = G.sample_goal(rng)
        order, label = G.order_for(rng, item, n)
        return dict(seed=seed, item=item, n=n, kit=G.sample_kit(rng, item), who=rng.choice(NAMES), order=order,
                    label=label)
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


class BenchOrder(Exception):
    pass


def run_one(task):
    assert task["seed"] not in BENCH_SEEDS
    assert task.get("who") not in BENCH_NAMES
    w = World(task["seed"])
    fam = task.get("family", "get")
    if fam == "get":
        brain = Expert(w, task["item"], task["n"], rng=random.Random(task["seed"]), label=task.get("label"))
        sc = scenario(task)
    else:
        from families import FAMILIES
        _, _, make_sc, make_brain = FAMILIES[fam]
        brain = make_brain(w, task, random.Random(task["seed"]))
        sc = make_sc(task)
    if sc.get("inject"):
        inner = sc["inject"]

        def inject(ep, world):
            lines = inner(ep, world)
            if any(l.startswith("<chat") and norm(l.split(">", 1)[1]) in BENCH_ORDERS for l in lines):
                raise BenchOrder()
            return lines
        sc["inject"] = inject
    if any(l.startswith("<chat") and norm(l.split(">", 1)[1]) in BENCH_ORDERS for l in sc.get("prompt", [])):
        return dict(ok=False, end="bench_order"), ""
    log = io.StringIO()
    try:
        r, ep = run_task(w, brain, sc, log=log)
    except BenchOrder:
        return dict(ok=False, end="bench_order"), ""
    except Exception as e:          # a crash is a failed episode, counted and reported
        return dict(ok=False, end=f"crash {type(e).__name__}: {e}"), log.getvalue()
    if r["ok"] and r.get("deaths"):          # died in the turn after success: not an example to imitate
        r["ok"], r["end"] = False, "died_after"
    return r, log.getvalue()


def task_key(task):
    fam = task.get("family", "get")
    if fam in ("get", "get_danger"):
        return f"{fam}:{task['item']}"
    return f"{fam}:{task['kind']}" if "kind" in task else fam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--start", type=int, default=0, help="first seed (0-899999)")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "gen", "expert_v0.jsonl"))
    ap.add_argument("--keep-fail", action="store_true")
    ap.add_argument("--only", default="", help="comma list of goal items (family get)")
    ap.add_argument("--catalog", default="v2", help="get goals: v2 (datagen/goals.py, all recipes) | v1 (19 items)")
    ap.add_argument("--family", default="get", help="get (v0) | all | comma list of families (datagen/families.py)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rng = random.Random(args.start)
    stats = defaultdict(Counter)
    fails = Counter()
    t0 = time.time()
    tasks = []
    only = args.only.split(",") if args.only else None
    from families import FAMILIES
    fams = list(FAMILIES) if args.family == "all" else args.family.split(",")
    for i in range(args.n):
        fam = rng.choices(fams, [FAMILIES[f][0] if f in FAMILIES else 3 for f in fams])[0]
        if fam == "get":
            tasks.append(sample_task(rng, args.start + i, rng.choice(only) if only else None, args.catalog))
        else:
            tasks.append(FAMILIES[fam][1](rng, args.start + i))
    with open(args.out, "a", encoding="utf-8") as f, Pool(args.jobs) as pool:
        for task, (r, text) in zip(tasks, pool.imap(run_one, tasks)):
            key = task_key(task)
            stats[key]["ok" if r["ok"] else "fail"] += 1
            if not r["ok"]:
                fails[f"{key}: {r['end']}"] += 1
            if r["ok"] or args.keep_fail:
                f.write(json.dumps(dict(family=task.get("family", "get"), task=task, ok=r["ok"], end=r["end"], sim_s=r.get("sim_s"), turns=r.get("turns"),
                                        acts=r.get("acts"), act_ok=r.get("act_ok"), deaths=r.get("deaths"), stream=text),
                                   ensure_ascii=False) + "\n")
    ok = sum(c["ok"] for c in stats.values())
    print(f"{ok}/{args.n} ok in {time.time() - t0:.0f}s -> {args.out}")
    for it, c in sorted(stats.items()):
        print(f"  {it:28} {c['ok']}/{c['ok'] + c['fail']}")
    for k, v in fails.most_common(25):
        print(f"  FAIL x{v} {k}")


if __name__ == "__main__":
    main()
