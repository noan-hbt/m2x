"""M2X bench v0 runner (M2X_DESIGN.md §8). Frozen: see bench/README.md.

    python bench/run.py --brain ref --suites tasks,reflex,pro          # scenarios are solvable (must be 100 %)
    python bench/run.py --brain k2 --tag k2_v0                         # all suites, K2 baseline
    python bench/run.py --brain k2 --suites night --hours 1 --tag x    # shorter night (not comparable to v0)
    python bench/run.py --brain k2 --suites tasks --world real         # tasks on the real server (executor)

Suites: tasks reflex pro night speech general decide. Writes results/bench_<tag>.jsonl (one row per episode or
item), results/bench_<tag>.txt (summary) and results/bench_<tag>_streams/ (full streams, for reading).
Run with sim/.venv/bin/python (simulator module + httpx for the speech judge).
"""
import argparse
import hashlib
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "sim"))
from brains import make_brain  # noqa: E402
from episode import run_task, TURN_MAX_TOKENS  # noqa: E402
import scenarios as S  # noqa: E402

VERSION = "v1"   # v1: per-turn budget 256 -> 1024 tokens (episode.TURN_MAX_TOKENS)
FROZEN_FILES = ["scenarios.py", "night.py", "speech.py", "general.py", "prompt.py", "episode.py", "data/general.jsonl",
                "data/speech_cases.jsonl"]
SUITES = ["tasks", "reflex", "pro", "night", "speech", "general", "decide"]


def frozen_hash():
    h = hashlib.sha256()
    for f in FROZEN_FILES:
        p = os.path.join(HERE, f)
        if os.path.exists(p):
            h.update(f.encode() + open(p, "rb").read())
    return h.hexdigest()[:16]


# Real server: natural scenarios run in a real forest (the simulator generates one per seed; the server has one
# world). Each scenario gets its own spot around the forest found with `/locate biome minecraft:forest`, so earlier
# episodes do not strip its trees. Override with --real-forest X,Z.
REAL_FOREST = (-341, 70)


def real_spot(sc, center):
    i = int(hashlib.md5(sc["name"].encode()).hexdigest(), 16)
    return center[0] + (i % 7 - 3) * 24, center[1] + (i // 7 % 7 - 3) * 24


def make_world(sc, kind, forest=REAL_FOREST):
    if kind == "real":
        sys.path.insert(0, os.path.join(ROOT, "executor"))
        from client import Real
        w = Real()
        w.reset()                                # the server world persists: inventory, loot, hunger, memory
        if sc.get("world") == "natural":
            x, z = real_spot(sc, forest)
            # the spot can be water: fall back towards the forest centre (checked: it works)
            spots = [(x, z)] + [(round(x + (forest[0] - x) * f), round(z + (forest[1] - z) * f)) for f in (0.34, 0.67)] + [forest]
            if not w.surface(spots):
                print(f"   ! {sc['name']}: no dry spot near the forest, the episode starts where the bot is", flush=True)
        return w
    from m2x import World
    return World(sc["seed"])


def run_scenarios(names, brain, args, out, streams):
    rows = []
    view = getattr(args, "viewer", None)
    for i, sc in enumerate(names):
        w = make_world(sc, args.world, tuple(int(v) for v in args.real_forest.split(",")))
        b = brain
        if view is not None:
            b = view                                 # ViewBrain: shows the stream in game (bench/viewer.py)
            view.episode(w, sc["suite"], i, len(names), sc["name"])
        t0 = time.time()
        with open(os.path.join(streams, sc["name"] + ".txt"), "w", encoding="utf-8") as log:
            try:
                r, ep = run_task(w, b, sc, log=log)
            except Exception as e:  # a crash is a failed episode, never a silent skip
                r, ep = {"ok": False, "end": f"crash: {e!r}"}, None
        if view is not None:
            view.view.world = w
            view.view.end(r)
        if ep is not None and sc["name"] == "pro_mine_rush":
            s1, gained = w.state(), 0
            gained = sum(s1["inv"].get(o, 0) for o in S.ORES)
            r["ores"] = gained
            r["ores_per_min"] = round(gained / max(r["sim_s"] / 60, 1e-9), 2)
        if args.world == "real":
            w.close()
        r.update(suite=sc["suite"], name=sc["name"], wall_s=round(time.time() - t0, 1))
        trace = r.pop("trace", None)
        if trace is not None:
            with open(os.path.join(streams, sc["name"] + ".turns.json"), "w", encoding="utf-8") as f:
                json.dump(trace, f, ensure_ascii=False, indent=0)
        rows.append(r)
        out.write(json.dumps(r, ensure_ascii=False) + "\n")
        out.flush()
        extra = f" ores/min {r['ores_per_min']}" if "ores_per_min" in r else ""
        print(f"  {sc['name']:22} {'OK ' if r['ok'] else 'no '} {r.get('end', ''):9} turns {r.get('turns', 0):>2} "
              f"sim {r.get('sim_s', 0):>6}s inval {r.get('invalid', 0)} fmt {r.get('format_err', 0)} "
              f"ms {r.get('ms_med', 0)}{extra}", flush=True)
    return rows


def summarize(rows, hdr):
    L = [hdr, ""]
    by = {}
    for r in rows:
        by.setdefault(r["suite"], []).append(r)
    for suite, rs in by.items():
        if suite in ("tasks", "reflex", "pro"):
            ok = sum(r["ok"] for r in rs)
            segs = sum(r.get("segs", 0) for r in rs)
            inval = sum(r.get("invalid", 0) for r in rs)
            fmt = sum(r.get("format_err", 0) for r in rs)
            ms = [r["ms_med"] for r in rs if r.get("ms_med")]
            tok = [r["tok_mean"] for r in rs if r.get("tok_mean")]
            stopped = [r["stopped"] for r in rs if r.get("stopped") is not None]
            L.append(f"{suite:8} success {ok}/{len(rs)} | segments {segs}, invalid {inval}, lignes hors format {fmt} | "
                     f"tok/appel {statistics.mean(tok) if tok else 0:.0f} | ms med {statistics.median(ms) if ms else 0:.0f}"
                     + (f" | s'arrete apres reussite {sum(stopped)}/{len(stopped)}" if stopped else ""))
            if suite == "reflex":
                first = [r["ms_first"] for r in rs if r.get("ms_first")]
                L.append(f"         reaction (1er appel) med {statistics.median(first) if first else 0:.0f} ms, "
                         f"morts {sum(r.get('deaths', 0) for r in rs)}")
            if suite == "pro":
                for r in rs:
                    L.append(f"         {r['name']:20} {'OK' if r['ok'] else '--'} {r.get('sim_s', 0)} s jeu"
                             + (f", {r['ores_per_min']} minerais/min" if "ores_per_min" in r else ""))
        elif suite == "night":
            for r in rs:
                L.append(f"night    seed {r['seed']} {r['hours']} h : base {r['placed']} blocs, coffres {r['stored_total']} objets "
                         f"({r['stored_kinds']} sortes), morts {r['deaths']}, stagnation {r['stagnant_frac']:.0%}, "
                         f"invalides {r['invalid']}/{r['segs']}, tours {r['turns']}")
        elif suite == "speech":
            j = [r for r in rs if r.get("judge")]
            if j:
                avg = lambda k: statistics.mean(r["judge"][k] for r in j)
                L.append(f"speech   {len(rs)} repliques, jugees {len(j)} : naturel {avg('naturel'):.2f} ton {avg('ton'):.2f} "
                         f"pertinence {avg('pertinence'):.2f} /5, gene {sum(r['judge']['gene'] for r in j)}/{len(j)}")
            L.append(f"         style auto (minuscules, sans emoji ni formule de service) {sum(r['style_ok'] for r in rs)}/{len(rs)}, "
                     f"sans reponse {sum(not r['text'] for r in rs)}")
        elif suite == "general":
            for sub in sorted({r["set"] for r in rs}):
                s = [r for r in rs if r["set"] == sub]
                L.append(f"general  {sub:8} {sum(r['ok'] for r in s)}/{len(s)}")
        elif suite == "decide":
            for sub in ("decide", "yesno", "know"):
                s = [r for r in rs if r.get("sub") == sub]
                if s:
                    L.append(f"decide   {sub:7} {sum(r['ok'] for r in s)}/{len(s)}")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brain", default="k2")
    ap.add_argument("--suites", default=",".join(SUITES))
    ap.add_argument("--only", default="", help="comma list of scenario names")
    ap.add_argument("--world", default="sim", choices=["sim", "real"])
    ap.add_argument("--hours", type=float, default=8.0, help="night length in game hours (v0 = 8)")
    ap.add_argument("--nights", default="900301,900302,900303")
    ap.add_argument("--judge", default="yes", choices=["yes", "no"])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--view", action="store_true", help="real world: show orders, model lines and results in game")
    ap.add_argument("--real-forest", default=f"{REAL_FOREST[0]},{REAL_FOREST[1]}", help="real world: X,Z of a forest for natural scenarios")
    ap.add_argument("--quiet", action="store_true", help="with --view: only the order, the bot's chat and the verdict in chat; the rest in the action bar")
    ap.add_argument("--pause", type=float, default=0, help="with --view: seconds between episodes (time to read)")
    ap.add_argument("--follow", default=None, help="with --view: player whose camera follows the bot (spectator)")
    args = ap.parse_args()
    tag = args.tag or f"{args.brain.replace(':', '_')}_{time.strftime('%Y%m%d-%H%M')}"
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    streams = os.path.join(ROOT, "results", f"bench_{tag}_streams")
    os.makedirs(streams, exist_ok=True)
    brain = make_brain(args.brain, max_tokens=TURN_MAX_TOKENS)
    args.viewer = None
    if args.view and args.world == "real":
        from viewer import View, ViewBrain
        args.viewer = ViewBrain(brain, View(follow=args.follow, quiet=args.quiet, pause=args.pause))
    fh = frozen_hash()
    try:
        import subprocess
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    except Exception:
        gpu = "?"
    hdr = (f"banc M2X {VERSION} (gel {fh}) | cerveau {args.brain} | monde {args.world} | GPU {gpu or '?'} | "
           f"{time.strftime('%Y-%m-%d %H:%M')}")
    print(hdr, flush=True)
    rows = []
    only = set(filter(None, args.only.split(",")))
    with open(os.path.join(ROOT, "results", f"bench_{tag}.jsonl"), "a", encoding="utf-8") as out:
        for suite in args.suites.split(","):
            t0 = time.time()
            print(f"== {suite}", flush=True)
            if suite in ("tasks", "reflex", "pro"):
                scs = [s for s in S.ALL if s["suite"] == suite and (not only or s["name"] in only)]
                rows += run_scenarios(scs, brain, args, out, streams)
            elif suite == "night":
                import night
                rows += night.run(brain, args, out, streams)
            elif suite == "speech":
                import speech
                rows += speech.run(brain, args, out, streams)
            elif suite == "general":
                import general
                rows += general.run(brain, args, out)
            elif suite == "decide":
                import general
                rows += general.run_decide(brain, args, out)
            print(f"   ({time.time() - t0:.0f} s)", flush=True)
    txt = summarize(rows, hdr)
    print("\n" + txt)
    with open(os.path.join(ROOT, "results", f"bench_{tag}.txt"), "a", encoding="utf-8") as f:
        f.write(txt + "\n\n")


if __name__ == "__main__":
    main()
