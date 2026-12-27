#!/usr/bin/env python
"""DiamondBench v1 command line: offline witness self-test, llama-server evaluation and reports.

    python -B diamondbench_v1/run_diamondbench_v1.py --witness --out-html diamondbench_v1/witness_report.html
    python -B diamondbench_v1/run_diamondbench_v1.py --gguf base=base.gguf --gguf tuned=tuned.gguf \
        --llama-server llama-server --reps 3 --workers 4
    python -B diamondbench_v1/run_diamondbench_v1.py --url mine=http://127.0.0.1:8080 --axes D07,D11 --tier L3 L4

--witness never starts or contacts a server. Exit code: 0 ok, 1 witness failure, 2 every model
episode failed on infrastructure (and argparse usage errors).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from diamondbench_v1 import BENCH_VERSION  # noqa: E402
from diamondbench_v1 import report as reporting  # noqa: E402
from diamondbench_v1.core import AXES, TIERS  # noqa: E402
from diamondbench_v1.engine import (  # noqa: E402
    JSParser, LLMClient, safe_episode, start_llama_server, witness_policy,
)
from diamondbench_v1.scenarios_diamond import build_scenarios  # noqa: E402


def build_parser():
    parser = argparse.ArgumentParser(description=BENCH_VERSION, formatter_class=argparse.RawTextHelpFormatter,
                                     epilog=__doc__)
    who = parser.add_argument_group("what to evaluate")
    who.add_argument("--witness", action="store_true", help="run the scripted witnesses (offline, no model)")
    who.add_argument("--gguf", action="append", default=[], metavar="NAME=PATH",
                     help="start a local llama-server on this model (repeatable)")
    who.add_argument("--url", action="append", default=[], metavar="NAME=URL",
                     help="evaluate an already running server (repeatable)")
    pick = parser.add_argument_group("scenario filters (comma or space separated)")
    pick.add_argument("--axes", "--families", nargs="+", metavar="Dxx", help="axes D01..D12")
    pick.add_argument("--tier", "--tiers", nargs="+", metavar="Lx", help="difficulty tiers L1..L4")
    pick.add_argument("--subset", nargs="+", metavar="ID", help="scenario ids such as dd_d01_s01")
    gen = parser.add_argument_group("generation")
    gen.add_argument("--reps", type=int, help="repetitions per scenario (default 3, 1 with --witness)")
    gen.add_argument("--workers", type=int, default=4, help="parallel episodes (default 4)")
    gen.add_argument("--temp", type=float, default=0.0, help="sampling temperature (default 0)")
    gen.add_argument("--gbnf", action="store_true", help="constrain output with the DSL turn grammar")
    gen.add_argument("--n-predict", type=int, default=768)
    gen.add_argument("--openai-api", action="store_true", help="use /v1/completions")
    srv = parser.add_argument_group("llama-server (with --gguf)")
    srv.add_argument("--llama-server", help="binary (default: llama-server on PATH)")
    srv.add_argument("--port", type=int, default=8097)
    srv.add_argument("--ngl", type=int, default=99)
    srv.add_argument("--ctx-per-slot", type=int, default=8192)
    out = parser.add_argument_group("reports")
    out.add_argument("--out-json", type=Path)
    out.add_argument("--out-md", type=Path)
    out.add_argument("--out-html", type=Path)
    out.add_argument("--compare-json", type=Path, action="append", default=[],
                     help="add the models of an earlier --out-json report (repeatable)")
    out.add_argument("--baseline", help="model the paired deltas are measured against")
    out.add_argument("--n-boot", type=int, default=2000)
    out.add_argument("--boot-seed", type=int, default=890000)
    return parser


def _split(values):
    return {part.strip() for value in values or () for part in value.split(",") if part.strip()}


def select(scenarios, axes=None, tiers=None, subset=None):
    """Filter scenarios; unknown axis, tier or id raises ValueError."""
    axes = {a.upper() for a in _split(axes)}
    tiers = {t.upper() for t in _split(tiers)}
    ids = {i.lower() for i in _split(subset)}
    for label, wanted, known in (("axis", axes, set(AXES)), ("tier", tiers, set(TIERS)),
                                 ("scenario id", ids, {s.id for s in scenarios})):
        if wanted - known:
            raise ValueError(f"unknown {label}: {', '.join(sorted(wanted - known))}")
    return [s for s in scenarios
            if (not axes or s.axis in axes) and (not tiers or s.tier in tiers) and (not ids or s.id in ids)]


def run_model(scenarios, policy_for_rep, *, reps=1, workers=4, progress=False):
    """Every scenario `reps` times; episodes sorted by (scenario, repetition)."""
    episodes = []
    with JSParser() as js, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(safe_episode, sc, policy_for_rep(rep), js, rep)
                   for rep in range(reps) for sc in scenarios]
        for future in concurrent.futures.as_completed(futures):
            ep = future.result()
            episodes.append(ep)
            if progress:
                print(f"[{len(episodes)}/{len(futures)}] {ep['scenario_id']} r{ep['rep']} "
                      f"{'PASS' if ep['strict_ok'] else 'FAIL ' + ep['reason']}", flush=True)
    episodes.sort(key=lambda e: (e["scenario_id"], e["rep"]))
    return episodes


def llm_policy(client):
    def for_rep(rep):
        def policy(w, ep, ctx):
            return client.generate_turn(ep.stream, ctx, seed=ep.scenario.seed + 100 * rep + ep.turn)
        return policy
    return for_rep


def _named(specs, fallback):
    for spec in specs:
        name, sep, value = spec.partition("=")
        if not sep or "://" in name or "/" in name or "\\" in name:
            yield fallback(spec), spec
        else:
            yield name, value


def print_summary(name, episodes, summary):
    print(f"== {name} ==")
    for ax, row in summary["per_axis"].items():
        mine = [e for e in episodes if e["axis"] == ax]
        print(f"{ax} {row['name']}: {sum(e['strict_ok'] for e in mine)}/{len(mine)} strict")
    for tier, row in summary["per_tier"].items():
        mine = [e for e in episodes if e["tier"] == tier]
        print(f"{tier}: {sum(e['strict_ok'] for e in mine)}/{len(mine)} strict")
    for label, fn in reporting.HEADLINE:
        print(f"{label}: {fn(summary)}")
    for ep in episodes:
        if not ep["strict_ok"]:
            print(f"FAIL {ep['scenario_id']} r{ep['rep']}: {ep['reason']}")
    print(f"STRICT {summary['strict_passed']}/{summary['episodes']}")
    print(f"JS parse errors: {summary['js_parse_errors']}", flush=True)


def _serve(args, binary, name, model, scenarios, reps):
    with socket.socket() as probe:
        probe.settimeout(1.0)
        if probe.connect_ex(("127.0.0.1", args.port)) == 0:
            raise RuntimeError(f"port {args.port} already answers; choose --port or use --url")
    process = start_llama_server(binary, model, port=args.port, parallel=args.workers, ngl=args.ngl,
                                 ctx_per_slot=args.ctx_per_slot)
    try:
        return _evaluate_url(args, name, f"http://127.0.0.1:{args.port}", scenarios, reps)
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _evaluate_url(args, name, url, scenarios, reps):
    client = LLMClient(url, use_gbnf=args.gbnf, n_predict=args.n_predict, temp=args.temp,
                       openai_api=args.openai_api, model_id=name)
    return run_model(scenarios, llm_policy(client), reps=reps, workers=args.workers, progress=True)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)
    if not (args.witness or args.gguf or args.url):
        parser.error("provide --witness, --gguf or --url")
    if args.witness and (args.gguf or args.url):
        parser.error("--witness is offline: do not combine it with --gguf or --url")
    reps = args.reps if args.reps is not None else (1 if args.witness else 3)
    if min(reps, args.workers, args.n_predict) < 1 or args.n_boot < 0:
        parser.error("--reps, --workers and --n-predict must be positive, --n-boot not negative")

    ggufs = list(_named(args.gguf, lambda s: Path(s).stem))
    urls = list(_named(args.url, lambda s: "model"))
    names = [name for name, _ in ggufs + urls]
    if len(names) != len(set(names)) or "witness" in names:
        parser.error("model names must be unique and different from 'witness'")
    binary = None
    if ggufs:
        binary = args.llama_server or shutil.which("llama-server")
        if not binary:
            parser.error("llama-server not found; pass --llama-server or use --url")
        for _, filename in ggufs:
            if not Path(filename).is_file():
                parser.error(f"GGUF file does not exist: {filename}")
    try:
        scenarios = select(build_scenarios(), args.axes, args.tier, args.subset)
        imported = {}
        for path in args.compare_json:  # read before the run: a bad file must not cost an evaluation
            for name, entry in reporting.load_compare(path).items():
                imported[name if name not in imported else f"{name} ({path.stem})"] = entry
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    if not scenarios:
        parser.error("no scenario matches the filters")

    runs = {}
    if args.witness:
        runs["witness"] = run_model(scenarios, lambda rep: witness_policy, reps=reps, workers=args.workers)
    for name, filename in ggufs:
        runs[name] = _serve(args, binary, name, Path(filename), scenarios, reps)
    for name, url in urls:
        runs[name] = _evaluate_url(args, name, url, scenarios, reps)

    config = {"scenarios": len(scenarios), "reps": reps}
    if not args.witness:
        config.update(temp=args.temp, gbnf=args.gbnf)
    for key, value in (("axes", args.axes), ("tier", args.tier), ("subset", args.subset)):
        if value:
            config[key] = ",".join(sorted(_split(value)))
    report = reporting.build_report(
        reporting.scenario_rows(scenarios), runs, config=config, baseline=args.baseline,
        n_boot=args.n_boot, boot_seed=args.boot_seed, imported=imported,
    )
    for name, episodes in runs.items():
        print_summary(name, episodes, report["models"][name]["summary"])
    for name, delta in report["comparison"]["deltas"].items():
        if delta:
            print(f"{name} vs {report['comparison']['baseline']}: {100 * delta['delta_strict']:+.1f} strict points "
                  f"on {delta['n_shared']} shared scenarios")

    paths = {"out_json": args.out_json, "out_md": args.out_md, "out_html": args.out_html}
    if not args.witness and not any(paths.values()):
        stem = "diamondbench_v1_" + re.sub(r"[^\w.-]+", "_", "_".join(runs))[:80]
        paths = {f"out_{ext}": HERE / "results" / f"{stem}.{ext}" for ext in ("json", "md", "html")}
    for written in reporting.write_reports(report, **paths):
        print(f"Saved {written}")

    episodes = [e for rows in runs.values() for e in rows]
    if args.witness:
        return int(any(not e["strict_ok"] or e["js_parse_errors"] or e["py_parse_errors"] for e in episodes))
    return 2 if all(set(e["critical_violations"]) & set(reporting.INFRA) for e in episodes) else 0


if __name__ == "__main__":
    raise SystemExit(main())
