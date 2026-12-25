"""M2X OMEGA v9 Wave 3 — Full DSL Verb/Query/Meta/Primitive Coverage Auditor.

Parses EVERY symbol in `dsl/catalog.json` (79 verbs: 65 act, 8 meta, 6 q + 14 primitives)
and counts exact occurrences across Wave 1 (`data/omega_v9`), Wave 2 (`data/omega_v9_w2`),
and Wave 3 (`data/omega_v9_w3`, when present).

Writes: `data/omega_v9_w3/p10/dsl_coverage_w12.json`
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "dsl") not in sys.path:
    sys.path.insert(0, str(ROOT / "dsl"))

import parse as dsl_parse  # noqa: E402

CATALOG_PATH = ROOT / "dsl" / "catalog.json"
DEFAULT_OUT = ROOT / "data" / "omega_v9_w3" / "p10" / "dsl_coverage_w12.json"

_SEG_LINE_RE = re.compile(r"^\s*(<(?:act|q|meta)>[^\n\r]+)", re.MULTILINE)


def load_catalog_symbols(catalog_path: Path = CATALOG_PATH) -> Dict[str, Dict[str, str]]:
    """Return `{name: {"seg": "act"|"q"|"meta"|"prim", "family": str}}` for every symbol."""
    cat = json.loads(catalog_path.read_text(encoding="utf-8"))
    symbols: Dict[str, Dict[str, str]] = {}
    for name, spec in (cat.get("verbs") or {}).items():
        symbols[name] = {
            "seg": str(spec.get("seg", "act")),
            "family": str(spec.get("family", "")),
            "deprecated": bool(spec.get("deprecated", False)),
        }
    for name, spec in (cat.get("prims") or {}).items():
        symbols[name] = {
            "seg": "prim",
            "family": "blueprint_prim",
            "deprecated": False,
        }
    return symbols


def _walk_ast_verbs(node: Any, verb_counts: Counter[str], prim_counts: Counter[str]) -> None:
    if isinstance(node, list):
        for x in node:
            _walk_ast_verbs(x, verb_counts, prim_counts)
        return
    if not isinstance(node, dict):
        return
    op = node.get("op")
    if op == "call" and node.get("verb"):
        verb_counts[str(node["verb"])] += 1
    elif op == "prim" and node.get("verb"):
        prim_counts[str(node["verb"])] += 1
    elif op == "blueprint":
        _walk_ast_verbs(node.get("body"), verb_counts, prim_counts)
        return
    for key in ("stmt", "body", "then", "else"):
        if key in node:
            _walk_ast_verbs(node[key], verb_counts, prim_counts)
    # Also scan nested stmt inside save_routine args
    args = node.get("args")
    if isinstance(args, dict) and "body" in args:
        _walk_ast_verbs(args["body"], verb_counts, prim_counts)


def _extract_record_text(rec: Dict[str, Any]) -> str:
    parts: List[str] = []
    if isinstance(rec.get("stream"), list):
        parts.extend(str(x) for x in rec["stream"])
    elif isinstance(rec.get("stream"), str):
        parts.append(rec["stream"])
    for k in ("text", "chosen", "completion"):
        val = rec.get(k)
        if isinstance(val, str) and val:
            parts.append(val)
    return "\n".join(parts)


def _iter_wave_files(wave_dir: Path) -> List[Path]:
    if not wave_dir.exists():
        return []
    files: List[Path] = []
    for p in sorted(wave_dir.rglob("*.jsonl")):
        # Skip mixed duplicates so we count primary pillar shards once + any mix/ fallback
        files.append(p)
    # Prefer pillar shards (exclude mix/ if non-mix files exist to avoid double-counting)
    non_mix = [p for p in files if "mix" not in p.parts]
    return non_mix if non_mix else files


def scan_wave(
    wave_dir: Path,
    symbols: Dict[str, Dict[str, str]],
) -> Dict[str, Any]:
    files = _iter_wave_files(wave_dir)
    verb_counts: Counter[str] = Counter()
    prim_counts: Counter[str] = Counter()
    rows = 0
    lines_parsed = 0
    lines_invalid = 0
    parse_cache: Dict[str, Optional[Dict[str, Any]]] = {}

    for path in files:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                s = raw.strip()
                if not s:
                    continue
                rows += 1
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue
                txt = _extract_record_text(rec)
                for m in _SEG_LINE_RE.finditer(txt):
                    seg_line = m.group(1).strip()
                    if seg_line in parse_cache:
                        ast = parse_cache[seg_line]
                    else:
                        res = dsl_parse.parse_segment(seg_line, None)
                        ast = res.get("ast") if res.get("ok") else None
                        if len(parse_cache) < 50000:
                            parse_cache[seg_line] = ast
                    if ast is None:
                        lines_invalid += 1
                        continue
                    lines_parsed += 1
                    _walk_ast_verbs(ast, verb_counts, prim_counts)

    merged: Counter[str] = Counter()
    merged.update(verb_counts)
    merged.update(prim_counts)
    return {
        "wave_dir": str(wave_dir),
        "files_scanned": len(files),
        "rows_scanned": rows,
        "lines_parsed": lines_parsed,
        "lines_invalid": lines_invalid,
        "counts": {k: int(merged.get(k, 0)) for k in sorted(symbols.keys())},
    }


def build_coverage_report(wave_dirs: Sequence[Tuple[str, Path]]) -> Dict[str, Any]:
    symbols = load_catalog_symbols()
    waves: Dict[str, Any] = {}
    totals: Counter[str] = Counter()
    for label, wdir in wave_dirs:
        if not wdir.exists():
            continue
        res = scan_wave(wdir, symbols)
        waves[label] = res
        for k, v in res["counts"].items():
            totals[k] += int(v)

    by_seg_zero: Dict[str, List[str]] = {"act": [], "q": [], "meta": [], "prim": []}
    by_seg_low: Dict[str, List[Dict[str, Any]]] = {"act": [], "q": [], "meta": [], "prim": []}
    by_seg_covered: Dict[str, int] = {"act": 0, "q": 0, "meta": 0, "prim": 0}
    by_seg_total: Dict[str, int] = {"act": 0, "q": 0, "meta": 0, "prim": 0}

    for name, info in sorted(symbols.items()):
        seg = info["seg"]
        cnt = int(totals.get(name, 0))
        by_seg_total[seg] += 1
        if cnt == 0:
            by_seg_zero[seg].append(name)
        else:
            by_seg_covered[seg] += 1
            if cnt < 25:
                by_seg_low[seg].append({"symbol": name, "count": cnt, "family": info["family"]})

    total_syms = len(symbols)
    covered_syms = sum(by_seg_covered.values())
    return {
        "catalog_path": str(CATALOG_PATH),
        "total_symbols": total_syms,
        "covered_symbols": covered_syms,
        "coverage_pct": round(100.0 * covered_syms / max(1, total_syms), 2),
        "summary_by_seg": {
            seg: {
                "covered": by_seg_covered[seg],
                "total": by_seg_total[seg],
                "zero_count": len(by_seg_zero[seg]),
                "zero_symbols": by_seg_zero[seg],
                "low_lt25": sorted(by_seg_low[seg], key=lambda x: x["count"]),
            }
            for seg in ("act", "q", "meta", "prim")
        },
        "total_counts": {k: int(totals.get(k, 0)) for k in sorted(symbols.keys())},
        "waves": {
            lbl: {k: v for k, v in wdata.items() if k != "counts"}
            for lbl, wdata in waves.items()
        },
        "wave_counts": {lbl: wdata["counts"] for lbl, wdata in waves.items()},
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Audit DSL symbol coverage across OMEGA v9 waves")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--include-w3", action="store_true", default=True)
    args = ap.parse_args(argv)

    wave_dirs: List[Tuple[str, Path]] = [
        ("w1", ROOT / "data" / "omega_v9"),
        ("w2", ROOT / "data" / "omega_v9_w2"),
    ]
    if args.include_w3:
        w3 = ROOT / "data" / "omega_v9_w3"
        if w3.exists():
            wave_dirs.append(("w3", w3))

    report = build_coverage_report(wave_dirs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        json.dumps(
            {
                "out": str(args.out),
                "total_symbols": report["total_symbols"],
                "covered_symbols": report["covered_symbols"],
                "coverage_pct": report["coverage_pct"],
                "zero_by_seg": {k: v["zero_symbols"] for k, v in report["summary_by_seg"].items()},
                "waves": report["waves"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
