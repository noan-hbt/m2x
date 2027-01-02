#!/usr/bin/env python
"""DiamondBench v2 command line: 1.21.11 live-aligned evaluation suite.

Does NOT modify `diamondbench_v1/`. Supports:
  - `--suite all`     : 120 V2_CORE (reformatted v1) + 24 V2_ENDGAME (E01..E06) = 144 scenarios
  - `--suite core`    : 120 V2_CORE scenarios only (exact A/B header-shift isolation vs v1)
  - `--suite endgame` : 24 V2_ENDGAME scenarios only (progression, farm, gear, Nether, End, solo)
  - `--with-mem`      : also inject `<mem v=1 ...>` into V2_CORE scenarios

Usage:
    sim/.venv/Scripts/python.exe -B diamondbench_v2/run_diamondbench_v2.py --witness
    python3 -B diamondbench_v2/run_diamondbench_v2.py --url m2x=http://127.0.0.1:8091 --suite all --workers 8 \
        --out-json eval/diamond_v2.json --out-md eval/diamond_v2.md --out-html eval/diamond_v2.html
"""
from __future__ import annotations

import argparse
import concurrent.futures
import html
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from diamondbench_v1.core import AXES as V1_AXES, TIER_WEIGHTS, TIERS  # noqa: E402
from diamondbench_v1.engine import (  # noqa: E402
    JSParser, LLMClient, safe_episode, start_llama_server, witness_policy,
)
from diamondbench_v1.report import false_refusal, is_hallucination, violation_kinds  # noqa: E402
from diamondbench_v1.scenarios_diamond import build_scenarios as build_v1_scenarios  # noqa: E402

from diamondbench_v2 import BENCH_VERSION  # noqa: E402
from diamondbench_v2.format_v2 import wrap_v1_scenario_as_v2  # noqa: E402
from diamondbench_v2.scenarios_endgame import V2_ENDGAME_AXES, build_endgame_scenarios  # noqa: E402

ALL_AXES = {**V1_AXES, **V2_ENDGAME_AXES}


def build_v2_scenarios(suite: str = "all", *, with_mem: bool = False):
    suite = suite.lower()
    if suite not in ("all", "core", "endgame"):
        raise ValueError(f"unknown suite: {suite} (expected all|core|endgame)")
    out = []
    if suite in ("all", "core"):
        out.extend(wrap_v1_scenario_as_v2(sc, with_mem=with_mem) for sc in build_v1_scenarios())
    if suite in ("all", "endgame"):
        out.extend(build_endgame_scenarios())
    return out


def _split(values):
    return {part.strip() for value in values or () for part in value.split(",") if part.strip()}


def select_scenarios(scenarios, axes=None, tiers=None, subset=None):
    axes_set = {a.upper() for a in _split(axes)}
    tiers_set = {t.upper() for t in _split(tiers)}
    ids_set = {i.lower() for i in _split(subset)}
    for label, wanted, known in (
        ("axis", axes_set, set(ALL_AXES)),
        ("tier", tiers_set, set(TIERS)),
        ("scenario id", ids_set, {s.id.lower() for s in scenarios}),
    ):
        if wanted - known:
            raise ValueError(f"unknown {label}: {', '.join(sorted(wanted - known))}")
    return [
        s for s in scenarios
        if (not axes_set or s.axis in axes_set)
        and (not tiers_set or s.tier in tiers_set)
        and (not ids_set or s.id.lower() in ids_set)
    ]


def _mean(vals):
    vals = [float(v) for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def _summarize_subset(episodes, scenarios_by_id):
    if not episodes:
        return {"n_scenarios": 0, "score_0_100": 0.0, "strict_rate": 0.0, "goal_rate": 0.0}
    grouped = defaultdict(list)
    for ep in episodes:
        grouped[ep["scenario_id"]].append(ep)
    strict_vals, goal_vals, halluc_vals, loop_vals, fr_vals = [], [], [], [], []
    turns_vals, lat_vals = [], []
    js_errs, py_errs = 0, 0
    w_num, w_den = 0.0, 0.0
    per_axis = defaultdict(list)
    per_tier = defaultdict(list)
    tax = Counter()
    for sid, eps in grouped.items():
        sc = scenarios_by_id[sid]
        sr = _mean([1.0 if e["strict_ok"] else 0.0 for e in eps])
        gr = _mean([1.0 if e["goal_ok"] else 0.0 for e in eps])
        hr = _mean([1.0 if is_hallucination(e) else 0.0 for e in eps])
        lr = _mean([1.0 if "sterile_repeat_3x" in e["critical_violations"] else 0.0 for e in eps])
        strict_vals.append(sr)
        goal_vals.append(gr)
        halluc_vals.append(hr)
        loop_vals.append(lr)
        for e in eps:
            f = false_refusal(e)
            if f is not None:
                fr_vals.append(1.0 if f else 0.0)
            turns_vals.append(e["turns"])
            lat_vals.extend(e.get("latencies_ms") or [])
            js_errs += int(e.get("js_parse_errors", 0))
            py_errs += int(e.get("py_parse_errors", 0))
            for k in violation_kinds(e):
                tax[k] += 1
        wt = float(TIER_WEIGHTS.get(sc.tier, 1.0))
        w_num += wt * sr
        w_den += wt
        per_axis[sc.axis].append(sr)
        per_tier[sc.tier].append(sr)
    n_eps = len(episodes)
    strict_rate = _mean(strict_vals) or 0.0
    weighted_strict = (w_num / w_den) if w_den else 0.0
    # Diamond-style 0-100 score: weighted strict accuracy minus gentle penalty cap matching v1 scale.
    score = round(max(0.0, min(100.0, 100.0 * weighted_strict)), 2)
    return {
        "n_scenarios": len(grouped),
        "n_episodes": n_eps,
        "diamond_score_0_100": score,
        "strict_rate": round(strict_rate, 5),
        "strict_passed": sum(1 for v in strict_vals if v >= 1.0),
        "goal_rate": round(_mean(goal_vals) or 0.0, 5),
        "hallucination_rate": round(_mean(halluc_vals) or 0.0, 5),
        "sterile_loop_rate": round(_mean(loop_vals) or 0.0, 5),
        "false_refusal_rate": round(_mean(fr_vals) or 0.0, 5) if fr_vals else 0.0,
        "avg_turns": round(_mean(turns_vals) or 0.0, 3),
        "avg_latency_ms": round(_mean(lat_vals) or 0.0, 2),
        "js_parse_errors": js_errs,
        "py_parse_errors": py_errs,
        "taxonomy": {k: round(v / max(1, n_eps), 4) for k, v in sorted(tax.items())},
        "per_axis": {a: round(_mean(per_axis[a]) or 0.0, 4) for a in sorted(per_axis)},
        "per_tier": {t: round(_mean(per_tier[t]) or 0.0, 4) for t in TIERS if t in per_tier},
    }


def summarize_model(episodes, scenarios):
    by_id = {s.id: s for s in scenarios}
    core_eps = [e for e in episodes if e["axis"].startswith("D")]
    end_eps = [e for e in episodes if e["axis"].startswith("E")]
    summary = _summarize_subset(episodes, by_id)
    summary["core_120"] = _summarize_subset(core_eps, by_id)
    summary["endgame_24"] = _summarize_subset(end_eps, by_id)
    return summary


def build_report(models_episodes: dict, scenarios, config: dict):
    models = {}
    for name, eps in models_episodes.items():
        models[name] = {
            "summary": summarize_model(eps, scenarios),
            "episodes": eps,
        }
    return {
        "benchmark": BENCH_VERSION,
        "config": config,
        "axes": ALL_AXES,
        "scenarios": [
            {
                "id": s.id,
                "axis": s.axis,
                "tier": s.tier,
                "lang": s.lang,
                "title": s.title,
                "seed": s.seed,
                "track": "endgame" if s.axis.startswith("E") else "core",
            }
            for s in scenarios
        ],
        "models": models,
    }


def to_markdown(report: dict) -> str:
    models = report["models"]
    names = list(models.keys())
    lines = [
        f"# {report['benchmark']}",
        "",
        "Config: " + ", ".join(f"`{k}={v}`" for k, v in report["config"].items()),
        "",
        "## Model summary",
        "",
        "| Metric | " + " | ".join(names) + " |",
        "|---|" + "|".join(["---"] * len(names)) + "|",
    ]
    rows = [
        ("Overall score (0-100)", lambda s: f"{s['diamond_score_0_100']:.1f}"),
        ("Overall strict rate", lambda s: f"{100 * s['strict_rate']:.1f}% ({s['strict_passed']}/{s['n_scenarios']})"),
        ("Overall goal rate", lambda s: f"{100 * s['goal_rate']:.1f}%"),
        ("Core-120 strict (v2 header)", lambda s: f"{100 * s['core_120']['strict_rate']:.1f}% ({s['core_120'].get('strict_passed', 0)}/{s['core_120']['n_scenarios']})"),
        ("Core-120 goal", lambda s: f"{100 * s['core_120']['goal_rate']:.1f}%"),
        ("Endgame-24 strict (E01..E06)", lambda s: f"{100 * s['endgame_24']['strict_rate']:.1f}% ({s['endgame_24'].get('strict_passed', 0)}/{s['endgame_24']['n_scenarios']})"),
        ("Endgame-24 goal", lambda s: f"{100 * s['endgame_24']['goal_rate']:.1f}%"),
        ("Hallucination rate", lambda s: f"{100 * s['hallucination_rate']:.1f}%"),
        ("Sterile loop rate", lambda s: f"{100 * s['sterile_loop_rate']:.1f}%"),
        ("False refusal rate", lambda s: f"{100 * s['false_refusal_rate']:.1f}%"),
        ("JS parse errors", lambda s: str(s["js_parse_errors"])),
        ("Avg turns", lambda s: f"{s['avg_turns']:.2f}"),
        ("Avg latency (ms)", lambda s: f"{s['avg_latency_ms']:.1f}"),
    ]
    for label, fn in rows:
        lines.append(f"| {label} | " + " | ".join(fn(models[n]["summary"]) for n in names) + " |")
    lines.extend(["", "## Strict rate per axis", "", "| Axis | Name | " + " | ".join(names) + " |",
                  "|---|---|" + "|".join(["---"] * len(names)) + "|"])
    used_axes = sorted({sc["axis"] for sc in report["scenarios"]})
    for a in used_axes:
        lines.append(
            f"| {a} | {report['axes'].get(a, a)} | "
            + " | ".join(f"{100 * models[n]['summary']['per_axis'].get(a, 0.0):.1f}%" for n in names)
            + " |"
        )
    return "\n".join(lines) + "\n"


def to_html(report: dict) -> str:
    md_esc = html.escape(to_markdown(report))
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>{html.escape(report['benchmark'])}</title>"
        "<style>body{font-family:system-ui,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;"
        "background:#0f172a;color:#e2e8f0}pre{white-space:pre-wrap;background:#1e293b;padding:16px;"
        "border-radius:10px;line-height:1.45}</style></head>"
        f"<body><h1>{html.escape(report['benchmark'])}</h1><pre>{md_esc}</pre></body></html>\n"
    )


def write_reports(report: dict, *, out_json=None, out_md=None, out_html=None):
    written = []
    for path, content in (
        (out_json, json.dumps(report, ensure_ascii=False, indent=1) + "\n"),
        (out_md, to_markdown(report)),
        (out_html, to_html(report)),
    ):
        if not path:
            continue
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8", newline="\n")
        written.append(str(p))
    return written


def run_model(scenarios, policy_for_rep, *, reps=1, workers=4, progress=False):
    episodes = []
    with JSParser() as js, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(safe_episode, sc, policy_for_rep(rep), js, rep)
            for rep in range(reps) for sc in scenarios
        ]
        for fut in concurrent.futures.as_completed(futures):
            ep = fut.result()
            episodes.append(ep)
            if progress:
                print(
                    f"[{len(episodes)}/{len(futures)}] {ep['scenario_id']} r{ep['rep']} "
                    f"{'PASS' if ep['strict_ok'] else 'FAIL ' + ep['reason']}",
                    flush=True,
                )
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


def build_parser():
    p = argparse.ArgumentParser(description=BENCH_VERSION)
    p.add_argument("--suite", choices=("all", "core", "endgame"), default="all")
    p.add_argument("--with-mem", action="store_true", help="inject <mem v=1> into V2_CORE scenarios too")
    p.add_argument("--witness", action="store_true", help="run scripted witness self-test (offline)")
    p.add_argument("--url", action="append", default=[], metavar="NAME=URL")
    p.add_argument("--gguf", action="append", default=[], metavar="NAME=PATH")
    p.add_argument("--axes", nargs="+")
    p.add_argument("--tier", nargs="+")
    p.add_argument("--subset", nargs="+")
    p.add_argument("--reps", type=int)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--temp", type=float, default=0.0)
    p.add_argument("--gbnf", action="store_true")
    p.add_argument("--n-predict", type=int, default=768)
    p.add_argument("--openai-api", action="store_true")
    p.add_argument("--llama-server")
    p.add_argument("--port", type=int, default=8097)
    p.add_argument("--ngl", type=int, default=99)
    p.add_argument("--ctx-per-slot", type=int, default=8192)
    p.add_argument("--out-json", type=Path)
    p.add_argument("--out-md", type=Path)
    p.add_argument("--out-html", type=Path)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not (args.witness or args.url or args.gguf):
        print("Specify --witness, --url NAME=URL, or --gguf NAME=PATH", file=sys.stderr)
        return 2
    scenarios = select_scenarios(
        build_v2_scenarios(args.suite, with_mem=args.with_mem),
        axes=args.axes, tiers=args.tier, subset=args.subset,
    )
    reps = args.reps if args.reps is not None else (1 if args.witness else 1)
    models_episodes = {}
    if args.witness:
        eps = run_model(scenarios, lambda rep: witness_policy, reps=reps, workers=args.workers, progress=True)
        models_episodes["witness"] = eps
    for name, url in _named(args.url, lambda u: "model"):
        client = LLMClient(url, use_gbnf=args.gbnf, n_predict=args.n_predict, temp=args.temp, openai_api=args.openai_api)
        eps = run_model(scenarios, llm_policy(client), reps=reps, workers=args.workers, progress=True)
        models_episodes[name] = eps
    for idx, (name, path) in enumerate(_named(args.gguf, lambda g: Path(g).stem)):
        srv = start_llama_server(
            args.llama_server or "llama-server", path,
            port=args.port + idx, parallel=args.workers, ngl=args.ngl, ctx_per_slot=args.ctx_per_slot,
        )
        try:
            client = LLMClient(
                f"http://127.0.0.1:{args.port + idx}", use_gbnf=args.gbnf,
                n_predict=args.n_predict, temp=args.temp, openai_api=args.openai_api,
            )
            eps = run_model(scenarios, llm_policy(client), reps=reps, workers=args.workers, progress=True)
            models_episodes[name] = eps
        finally:
            srv.terminate()
            srv.wait(timeout=15)

    config = {
        "suite": args.suite,
        "scenarios": len(scenarios),
        "with_mem": bool(args.with_mem),
        "reps": reps,
        "temp": args.temp,
        "gbnf": bool(args.gbnf),
    }
    report = build_report(models_episodes, scenarios, config)
    print(to_markdown(report))
    written = write_reports(report, out_json=args.out_json, out_md=args.out_md, out_html=args.out_html)
    for w in written:
        print(f"Saved {w}")
    if args.witness:
        s = report["models"]["witness"]["summary"]
        if s["strict_passed"] != s["n_scenarios"]:
            print(f"WITNESS FAILURE: {s['strict_passed']}/{s['n_scenarios']} passed!", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
