"""Offline command-line entry point for M2X Frontier Board."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
from datetime import datetime, timezone
import json

from frontier_board import demo, export, loader, render_html

BOARD_DIR = Path(__file__).resolve().parent


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise loader.BoardError(message)


def input_paths(explicit, directories, *, live, warnings, outputs=frozenset()):
    """Expand directory inputs without making scanned files strict inputs.

    Requested outputs are skipped while scanning, so a rebuild can write next to its inputs.
    """
    paths = [Path(p).resolve() for p in explicit]
    strict = set(paths)
    for directory in directories:
        directory = Path(directory)
        if not directory.is_dir():
            warnings.append(f"Directory not found: {directory.name}")
            continue
        paths.extend(sorted(
            resolved for resolved in (p.resolve() for p in directory.rglob("*.json")
                                      if not live or p.name in {"scorecard.json",
                                                                "leaderboard.json"})
            if resolved not in outputs
        ))
    return list(dict.fromkeys(paths)), strict


def holds_benchmark_data(path):
    """True for an existing DiamondBench report or LiveDiamond file, never to be overwritten."""
    if path.suffix.lower() != ".json" or not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and "benchmark" in data


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = Parser(description=__doc__)
    for flag in ("diamond", "diamond-dir", "live", "live-dir"):
        parser.add_argument("--" + flag, nargs="+", action="extend", default=[])
    for flag in ("meta", "out-html", "out-json", "out-md"):
        parser.add_argument("--" + flag)
    parser.add_argument("--title", default="M2X Frontier Board")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--n-boot", type=int, default=2000)
    try:
        args = parser.parse_args(argv)
        has_inputs = any((args.diamond, args.diamond_dir, args.live, args.live_dir))
        if args.demo and (has_inputs or args.meta):
            parser.error("--demo cannot be combined with data inputs or --meta")
        if not args.demo and not has_inputs:
            parser.error("provide --diamond/--live inputs or --demo")
        if args.n_boot < 0:
            parser.error("--n-boot must be non-negative")
        warnings = []
        requested_paths = frozenset(
            Path(p).resolve() for p in (args.out_html, args.out_json, args.out_md) if p
        )
        if args.demo:
            witness = ROOT / "diamondbench_v1" / "witness_report.json"
            diamond_paths, diamond_strict = [witness], {witness}
            live_paths, live_strict = input_paths(
                [], [ROOT / "livediamond_v1" / "dry_run_demo"],
                live=True, warnings=warnings,
            )
        else:
            diamond_paths, diamond_strict = input_paths(
                args.diamond, args.diamond_dir, live=False, warnings=warnings,
                outputs=requested_paths,
            )
            live_paths, live_strict = input_paths(
                args.live, args.live_dir, live=True, warnings=warnings,
                outputs=requested_paths,
            )
        entries, scenarios = loader.load_diamond(
            diamond_paths, warnings, strict_paths=diamond_strict,
        )
        runs = loader.load_live(live_paths, warnings, strict_paths=live_strict)
        metadata = loader.load_meta(args.meta) if args.meta else {}
        if args.demo:
            extra_entries, extra_runs, metadata = demo.demo_inputs(scenarios)
            entries.extend(extra_entries)
            runs.extend(extra_runs)
        snapshot = loader.build_snapshot(
            entries, scenarios, runs, metadata, title=args.title, demo=args.demo,
            generated_at="demo" if args.demo else datetime.now(timezone.utc)
            .isoformat(timespec="seconds"),
            n_boot=args.n_boot, warnings=warnings,
        )
        requested = [(args.out_html, render_html.render_html),
                     (args.out_json, export.to_json), (args.out_md, export.to_markdown)]
        if not any(path for path, _ in requested):
            name = "demo_board.html" if args.demo else "frontier_board.html"
            requested[0] = (str(BOARD_DIR / name), render_html.render_html)
        inputs = set(diamond_strict) | set(live_strict)
        if args.meta:
            inputs.add(Path(args.meta).resolve())
        outputs = []
        for path, renderer in requested:
            if not path:
                continue
            target = Path(path).resolve()
            if target in inputs or holds_benchmark_data(target):
                raise loader.BoardError(f"refusing to overwrite an input: {target.name}")
            if any(target == existing for existing, _ in outputs):
                raise loader.BoardError("output paths must be distinct")
            outputs.append((target, renderer(snapshot)))
        for path, text in outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
            print(path, file=sys.stderr)
        print(f"{len(snapshot['models'])} models; "
              f"{len(snapshot['live']['runs'])} runs", file=sys.stderr)
        for warning in snapshot["warnings"]:
            print(f"Warning: {warning}", file=sys.stderr)
        return 0
    except (loader.BoardError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
