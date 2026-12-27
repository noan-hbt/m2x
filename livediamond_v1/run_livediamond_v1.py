"""LiveDiamond v1 command line runner.

    # offline check: three synthetic runs, no Minecraft and no LLM
    sim/.venv/Scripts/python.exe -B livediamond_v1/run_livediamond_v1.py --sim-dry-run --out-dir livediamond_v1/dry_run_demo

    # live, isolated fresh world, against a running llama-server
    sim/.venv/Scripts/python.exe -B livediamond_v1/run_livediamond_v1.py --auto-server --seed random \
        --llm-url http://127.0.0.1:8090 --label m2x-v9.3

    # live, the runner starts its own llama-server from a GGUF
    sim/.venv/Scripts/python.exe -B livediamond_v1/run_livediamond_v1.py --auto-server --gguf models/m2x.gguf --gbnf

    # leaderboard from earlier runs
    sim/.venv/Scripts/python.exe -B livediamond_v1/run_livediamond_v1.py --compare runA runB --out-dir board
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
import urllib.parse
from pathlib import Path
from typing import List, Optional

sys.dont_write_bytecode = True  # keep the rest of the repository free of new files
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from livediamond_v1 import quests, scoring, session, synthetic, world_manager  # noqa: E402
from livediamond_v1.telemetry import RunRecorder  # noqa: E402

DEFAULT_LLM_URL = "http://127.0.0.1:8090"
API_KEY_ENV = "LIVEDIAMOND_LLM_API_KEY"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="run_livediamond_v1.py",
                                 description="LiveDiamond v1: live M2X evaluation on a fresh Minecraft 1.21.11 world")
    ap.add_argument("--quest", default="diamond_pickaxe_60m", choices=sorted(quests.QUESTS))
    ap.add_argument("--list-quests", action="store_true", help="print the quest catalog and exit")
    ap.add_argument("--time-limit-min", type=float, default=None, help="override the quest time limit")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--label", default=None, help="model name shown in reports and leaderboards")

    mode = ap.add_argument_group("offline modes")
    mode.add_argument("--sim-dry-run", action="store_true", help="replay synthetic telemetry (no MC, no LLM)")
    mode.add_argument("--profiles", default="speedrun_pro,steady_iron,stalled_novice")
    mode.add_argument("--compare", nargs="+", type=Path, default=None, metavar="RUN",
                      help="scorecard.json files or run folders to rank")

    llm = ap.add_argument_group("language model (live)")
    llm.add_argument("--llm-url", default=None, help=f"endpoint (default: $M2X_LLAMA_URL or {DEFAULT_LLM_URL})")
    llm.add_argument("--gguf", type=Path, default=None, help="start a llama-server for this model")
    llm.add_argument("--llm-api", choices=["raw", "chat"], default="raw",
                     help="raw: llama-server /completion (M2X stream); chat: OpenAI-compatible /v1/chat/completions")
    llm.add_argument("--llm-model", default="", help="model field sent with --llm-api chat")
    llm.add_argument("--llm-timeout", type=float, default=120.0)
    llm.add_argument("--llm-wait", type=float, default=90.0, help="seconds to wait for the endpoint")
    llm.add_argument("--llama-server-bin", default="")
    llm.add_argument("--llama-ctx", type=int, default=8192)
    llm.add_argument("--gpu-layers", type=int, default=99)
    llm.add_argument("--gbnf", nargs="?", const="typed", default="off", metavar="FILE",
                     help="constrain output: typed per-turn grammar, or a GBNF file (default: off)")
    llm.add_argument("--temp", type=float, default=0.0)
    llm.add_argument("--max-tokens", type=int, default=1024, help="tokens per turn")
    llm.add_argument("--context-tokens", type=int, default=4096, help="stream budget before compaction")

    mc = ap.add_argument_group("minecraft (live)")
    mc.add_argument("--auto-server", action="store_true", help="start an isolated server with a new world")
    mc.add_argument("--mc-host", default="127.0.0.1")
    mc.add_argument("--mc-port", type=int, default=None, help="use a server you started (no default, on purpose)")
    mc.add_argument("--seed", default=None, help="'random' (default) or an integer; needs --auto-server")
    mc.add_argument("--server-mem-gb", type=int, default=2)
    mc.add_argument("--keep-world", action="store_true", help="keep the temporary server folder")
    mc.add_argument("--user", default="Maax")
    mc.add_argument("--allow-dirty-start", action="store_true",
                    help="run even if the bot already holds items (the run is marked invalid)")
    mc.add_argument("--checkpoint-s", type=float, default=30.0)
    return ap


def _time_limit_s(args: argparse.Namespace) -> Optional[float]:
    if args.time_limit_min is None:
        return None
    if args.time_limit_min <= 0:
        raise ValueError("--time-limit-min must be positive")
    return args.time_limit_min * 60.0


def list_quests() -> int:
    for quest in quests.QUESTS.values():
        print(f"{quest.id}  ({quest.time_limit_s / 60:.0f} min)  {quest.title}")
        for m in quest.milestones:
            print(f"    {m.id:<22} par {m.par_s / 60:>4.0f} min  {m.title}")
    return 0


def _print_table(comparison: dict) -> None:
    print(f"{'#':<3}{'model':<22}{'total':>6} {'grade':<6}{'milestones':>10}{'finished':>10}")
    for row in comparison["rows"]:
        print(f"{row['rank']:<3}{row['label']:<22}{row['total']:>6} {row['grade']:<6}"
              f"{str(row['milestones_reached']) + '/' + str(row['milestones_total']):>10}"
              f"{scoring.format_duration(row['completion_time_s']):>10}")
    for warning in comparison["warnings"]:
        print(f"warning: {warning}")


def run_dry(args: argparse.Namespace) -> int:
    quest = quests.get_quest(args.quest)
    names = [n.strip() for n in args.profiles.split(",") if n.strip()]
    unknown = [n for n in names if n not in synthetic.PROFILES]
    if unknown or not names:
        print(f"error: unknown profile(s) {unknown}; available: {', '.join(synthetic.PROFILES)}", file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir or HERE / "dry_run_demo")
    cards, problems = [], []
    for name in names:
        recorder, elapsed, end_reason = synthetic.replay_profile(quest, name, _time_limit_s(args))
        meta = {"label": name, "mode": "sim-dry-run", "seed": "sim-dry-run", "brain": "synthetic",
                "generated_at": "sim-dry-run"}
        card = scoring.score_run(recorder, meta, elapsed_s=elapsed, end_reason=end_reason)
        paths = scoring.write_reports(card, out_dir / name)
        reloaded = scoring.load_scorecard(paths["json"])
        problems += [f"{name}: {p}" for p in scoring.validate_scorecard(reloaded)]
        for kind in ("md", "html"):
            if str(card["total"]) not in paths[kind].read_text(encoding="utf-8"):
                problems.append(f"{name}: {paths[kind].name} does not show the total")
        cards.append(card)
        print(f"[dry-run] {name}: {card['total']}/1000 grade {card['grade']} -> {out_dir / name}")

    comparison = scoring.compare_runs(cards)
    scoring.write_leaderboard(comparison, out_dir)
    print()
    _print_table(comparison)
    totals = {c["meta"]["label"]: c["total"] for c in cards}
    order = [n for n in ("speedrun_pro", "steady_iron", "stalled_novice") if n in totals]
    if any(totals[a] <= totals[b] for a, b in zip(order, order[1:])):
        problems.append(f"profile ranking broken: {totals}")
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    print(f"\n[dry-run] {'FAILED' if problems else 'OK'}: JSON, Markdown and HTML in {out_dir}")
    return 1 if problems else 0


def run_compare(args: argparse.Namespace) -> int:
    try:
        comparison = scoring.compare_runs(args.compare)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: cannot load scorecards: {exc}", file=sys.stderr)
        return 1
    _print_table(comparison)
    if args.out_dir:
        paths = scoring.write_leaderboard(comparison, args.out_dir)
        print(f"leaderboard written to {paths['md'].parent}")
    return 0


def _public_url(url: str) -> str:
    """Endpoint without credentials or query string, safe to store in a report."""
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    port = f":{parts.port}" if parts.port else ""
    return f"{parts.scheme}://{host}{port}{parts.path}"


def check_live_args(args: argparse.Namespace) -> Optional[str]:
    if args.auto_server and args.mc_port:
        return "use either --auto-server or --mc-port, not both"
    if not args.auto_server and not args.mc_port:
        return ("choose a server: --auto-server (fresh isolated world) or --mc-port PORT. There is no default port "
                "because 25570 is the personal world in server/world")
    if args.gguf and args.llm_url:
        return "use either --gguf or --llm-url, not both"
    if args.llm_url and not args.llm_url.lower().startswith(("http://", "https://")):
        return "--llm-url must start with http:// or https://"
    if args.gbnf not in ("off", "typed") and not Path(args.gbnf).is_file():
        return f"grammar file not found: {args.gbnf}"
    if args.seed is not None and not args.auto_server:
        return "--seed only applies to --auto-server"
    return None


def run_live(args: argparse.Namespace) -> int:
    problem = check_live_args(args)
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 2
    quest = quests.get_quest(args.quest)
    try:
        limit = _time_limit_s(args) or quest.time_limit_s
        seed = world_manager.resolve_seed(args.seed) if args.auto_server else "external"
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir or HERE / "runs" / f"{quest.id}_{time.strftime('%Y%m%d-%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)

    llama = server = monitor = run = card = None
    logs = []
    previous_sigint = None
    try:
        api_key = os.environ.get(API_KEY_ENV, "")
        if args.gguf:
            llama = session.LlamaServer(str(args.gguf), world_manager.pick_free_port(), out_dir / "llama_server.log",
                                        binary=args.llama_server_bin, ctx_size=args.llama_ctx,
                                        gpu_layers=args.gpu_layers)
            print(f"[livediamond] starting llama-server for {args.gguf.name}")
            llama.start()
            url = llama.url
        else:
            url = args.llm_url or os.environ.get("M2X_LLAMA_URL") or DEFAULT_LLM_URL
        if not session.endpoint_ready(url, api_key=api_key, timeout_s=args.llm_wait):
            print(f"error: no LLM endpoint at {_public_url(url)}", file=sys.stderr)
            return 1
        brain = session.make_llm_brain(url, api=args.llm_api, grammar=args.gbnf, max_tokens=args.max_tokens,
                                       temp=args.temp, timeout_s=args.llm_timeout, model=args.llm_model,
                                       api_key=api_key)

        host, port = args.mc_host, args.mc_port
        if args.auto_server:
            config = world_manager.IsolatedWorldConfig.create(seed, memory_gb=args.server_mem_gb)
            server = world_manager.IsolatedServer(config, keep_world=args.keep_world,
                                                  log_copy_to=out_dir / "server.log")
            print(f"[livediamond] starting isolated server, seed {seed}, port {config.port}")
            server.start()
            host, port = "127.0.0.1", config.port

        label = args.label or (args.gguf.stem if args.gguf else args.llm_model or "m2x")
        meta = {"label": label, "mode": "live", "seed": seed, "brain": f"llm:{args.llm_api}",
                "llm_endpoint": _public_url(url), "grammar": args.gbnf if args.gbnf in ("off", "typed") else "file",
                "temp": args.temp, "server": "isolated" if args.auto_server else "external",
                "difficulty": "normal" if args.auto_server else "unknown",
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        recorder = RunRecorder(quest, limit)
        bridge_log = open(out_dir / "bridge_stderr.log", "a", encoding="utf-8")
        stream_log = open(out_dir / "stream.log", "a", encoding="utf-8")
        logs += [bridge_log, stream_log]

        def world_factory(current):
            return session.connect_world(host, port, args.user, on_telemetry=current.on_telemetry,
                                         on_log=current.on_bridge_log, stderr_log=bridge_log)

        options = session.SessionOptions(temp=args.temp, context_tokens=args.context_tokens,
                                         checkpoint_every_s=args.checkpoint_s,
                                         require_clean_start=not args.allow_dirty_start)
        run = session.QuestSession(quest, world_factory, brain, recorder, meta, out_dir, options=options,
                                   stream_log=stream_log)

        def on_interrupt(signum, frame):
            print("\n[livediamond] stopping (press Ctrl-C again to force)", flush=True)
            signal.signal(signal.SIGINT, signal.default_int_handler)
            run.request_stop()

        previous_sigint = signal.signal(signal.SIGINT, on_interrupt)
        monitor = session.RunMonitor(run, interval_s=args.checkpoint_s,
                                     announce=lambda text: print(text, flush=True))
        monitor.start()
        print(f"[livediamond] {quest.id}: {limit / 60:.0f} min, reports in {out_dir}", flush=True)
        end_reason = run.run()
        monitor.stop()
        card = scoring.score_run(recorder, meta, elapsed_s=min(run.elapsed(), limit), end_reason=end_reason)
        scoring.write_reports(card, out_dir)
    except KeyboardInterrupt:
        print("\n[livediamond] interrupted before the run could start", file=sys.stderr)
        return 1
    except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        if previous_sigint is not None:
            signal.signal(signal.SIGINT, previous_sigint)
        if monitor is not None:
            monitor.stop()
        if run is not None:
            run.close()
        if server is not None:
            server.stop()
        if llama is not None:
            llama.stop()
        for handle in logs:
            handle.close()

    print(f"[livediamond] {end_reason}: {card['total']}/1000 grade {card['grade']}"
          f"{'' if card['valid'] else ' (INVALID: ' + '; '.join(card['invalid_reasons']) + ')'}")
    print(f"[livediamond] reports: {out_dir / 'scorecard.html'}")
    return 0 if card["valid"] else 1


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list_quests:
        return list_quests()
    if args.compare:
        return run_compare(args)
    if args.sim_dry_run:
        try:
            return run_dry(args)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    return run_live(args)


if __name__ == "__main__":
    raise SystemExit(main())
