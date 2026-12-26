"""M2X OMEGA v9.3 — Pre-Colab Scientific Audit Gate, Leakage Shield & Score Progression Tracker.

Deterministically audits any candidate `(sft_jsonl, dpo_jsonl, imatrix_txt, rl_jsonl)` before
spending Colab Ultra CU (`H100`/`A100`):
  1. `DecontaminationIndex` (46+ banned names + auto-discovers `bench_omega_v5/` when present)
  2. `v9_2_replay_balancer` family & replay floor compliance
     (`F07>=10%, F11>=8%, F12>=8%, F13>=12%, F04>=10%, F01>=8%, F08>=8%, F09>=8%, replay>=30%`)
  3. Zero-shortcut DPO check (`c_longer_frac`, `think_parity_gap`, exact duplicates)
  4. `93/93` DSL symbol coverage check (via `dsl/catalog.json`)
  5. Score progression collector aggregating `results/omega_v8*/` + S3-pulled
     `omega_v9_final_h200/bench/*_v3.json` into `data/omega_v9_3/p10/score_progression.json` + `.md`.

CLI:
  sim/.venv/Scripts/python.exe -B omega_v7/v9_3_pretrain_gate.py --collect-scores-only
  sim/.venv/Scripts/python.exe -B omega_v7/v9_3_pretrain_gate.py --sft ... --dpo ... --imatrix ... --rl ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse as dsl_parse  # noqa: E402
from omega_v7.audit_v9_w3_dsl_coverage import (  # noqa: E402
    _SEG_LINE_RE,
    _extract_record_text,
    _walk_ast_verbs,
    load_catalog_symbols,
)
from omega_v7.decontamination import DecontaminationIndex  # noqa: E402
from omega_v7.v9_2_replay_balancer import (  # noqa: E402
    DEFAULT_FAMILY_FLOORS,
    DEFAULT_REPLAY_FLOOR,
    _REPLAY_TAGS,
    classify_family,
)

DEFAULT_OUT_DIR = ROOT / "data" / "omega_v9_3" / "p10"
DEFAULT_S3_BENCH_DIR = DEFAULT_OUT_DIR / "s3_bench"


def _iter_jsonl(path: Optional[Path]) -> List[Dict[str, Any]]:
    if path is None or not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _is_replay(rec: Dict[str, Any]) -> bool:
    if rec.get("is_replay") is True:
        return True
    blob = " ".join(str(rec.get(k) or "") for k in ("source", "origin", "split", "category", "id")).lower()
    return any(tag in blob for tag in _REPLAY_TAGS)


def build_decontam_index(root: Path = ROOT) -> Tuple[DecontaminationIndex, bool]:
    """Build `DecontaminationIndex` (natively indexes `bench_omega_v5/` when present)."""
    v5_dir = root / "bench_omega_v5"
    has_v5 = v5_dir.exists() and v5_dir.is_dir()
    idx = DecontaminationIndex(root=root, extra_bench_dirs=[])
    return idx, has_v5


def check_decontamination(
    *,
    sft_rows: Sequence[Dict[str, Any]],
    dpo_rows: Sequence[Dict[str, Any]],
    rl_rows: Sequence[Dict[str, Any]],
    imatrix_path: Optional[Path],
    root: Path = ROOT,
) -> Dict[str, Any]:
    idx, has_v5 = build_decontam_index(root=root)
    reason_counts: Counter[str] = Counter()
    leak_samples: List[Dict[str, Any]] = []
    checked = 0

    for split_name, rows in (("sft", sft_rows), ("dpo", dpo_rows), ("rl", rl_rows)):
        for i, rec in enumerate(rows):
            checked += 1
            res = idx.check_record(rec)
            if not res["ok"]:
                for r in res["reasons"]:
                    reason_counts[r.split(":", 1)[0]] += 1
                if len(leak_samples) < 15:
                    leak_samples.append({"split": split_name, "id": rec.get("id", i), "reasons": res["reasons"]})

    if imatrix_path is not None and imatrix_path.exists():
        raw_txt = imatrix_path.read_text(encoding="utf-8", errors="replace")
        for chunk_idx, chunk in enumerate(c for c in raw_txt.split("\n\n") if c.strip()):
            checked += 1
            res = idx.check_record({"id": f"imatrix_{chunk_idx}", "text": chunk})
            if not res["ok"]:
                for r in res["reasons"]:
                    reason_counts[r.split(":", 1)[0]] += 1
                if len(leak_samples) < 15:
                    leak_samples.append({"split": "imatrix", "id": f"chunk_{chunk_idx}", "reasons": res["reasons"]})

    total_leaks = sum(reason_counts.values())
    return {
        "ok": total_leaks == 0,
        "bench_omega_v5_indexed": has_v5,
        "reserved_player_names_count": idx.summary()["reserved_player_names_count"],
        "records_checked": checked,
        "total_leaks": total_leaks,
        "reason_counts": dict(reason_counts.most_common()),
        "leak_samples": leak_samples,
    }


def check_family_floors(
    rows: Sequence[Dict[str, Any]],
    *,
    family_floors: Dict[str, float] = DEFAULT_FAMILY_FLOORS,
    replay_floor: float = DEFAULT_REPLAY_FLOOR,
) -> Dict[str, Any]:
    total = len(rows)
    if total == 0:
        return {"ok": False, "reason": "empty_dataset", "total": 0, "shares": {}, "replay_share": 0.0, "violations": ["empty_dataset"]}
    fam_counts: Counter[str] = Counter()
    replay_count = 0
    for rec in rows:
        fam_counts[classify_family(rec)] += 1
        if _is_replay(rec):
            replay_count += 1
    shares = {fam: round(fam_counts.get(fam, 0) / total, 4) for fam in sorted(fam_counts.keys())}
    replay_share = round(replay_count / total, 4)
    violations: List[str] = []
    for fam, min_share in sorted(family_floors.items()):
        actual = fam_counts.get(fam, 0) / total
        if actual + 1e-9 < min_share:
            violations.append(f"{fam}: {actual:.3f} < floor {min_share:.3f}")
    if replay_share + 1e-9 < replay_floor:
        violations.append(f"replay: {replay_share:.3f} < floor {replay_floor:.3f}")
    return {
        "ok": len(violations) == 0,
        "total": total,
        "shares": shares,
        "replay_share": replay_share,
        "violations": violations,
    }


def check_dpo_shortcuts(
    dpo_rows: Sequence[Dict[str, Any]],
    *,
    max_len_bias: float = 0.60,
    min_len_bias: float = 0.40,
    max_think_parity_gap: float = 0.15,
) -> Dict[str, Any]:
    total = len(dpo_rows)
    if total == 0:
        return {
            "ok": True,
            "total": 0,
            "c_longer_frac": 0.0,
            "think_parity_gap": 0.0,
            "exact_duplicates": 0,
            "violations": [],
        }
    c_longer = 0
    think_mismatch = 0
    seen_hashes = set()
    dups = 0
    for r in dpo_rows:
        p = str(r.get("prompt") or "")
        c = str(r.get("chosen") or "")
        rej = str(r.get("rejected") or "")
        if len(c) > len(rej):
            c_longer += 1
        elif len(c) == len(rej):
            c_longer += 0.5
        if ("<think>" in c) != ("<think>" in rej):
            think_mismatch += 1
        h = hashlib.sha256((p + "\x00" + c + "\x00" + rej).encode("utf-8")).hexdigest()
        if h in seen_hashes:
            dups += 1
        else:
            seen_hashes.add(h)
    c_longer_frac = round(c_longer / total, 4)
    think_gap = round(think_mismatch / total, 4)
    violations: List[str] = []
    if c_longer_frac > max_len_bias or c_longer_frac < min_len_bias:
        violations.append(f"c_longer_frac={c_longer_frac} outside [{min_len_bias}, {max_len_bias}]")
    if think_gap > max_think_parity_gap:
        violations.append(f"think_parity_gap={think_gap} > {max_think_parity_gap}")
    if dups > 0:
        violations.append(f"exact_duplicates={dups} > 0")
    return {
        "ok": len(violations) == 0,
        "total": total,
        "c_longer_frac": c_longer_frac,
        "think_parity_gap": think_gap,
        "exact_duplicates": dups,
        "violations": violations,
    }


_SAY_TAG_RE = re.compile(r"^<say(?:\s@[^>]+)?>", re.MULTILINE)


def check_dsl_coverage(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    symbols = load_catalog_symbols()
    verb_counts: Counter[str] = Counter()
    prim_counts: Counter[str] = Counter()
    parse_cache: Dict[str, Optional[Dict[str, Any]]] = {}
    for rec in rows:
        txt = _extract_record_text(rec)
        say_hits = len(_SAY_TAG_RE.findall(txt))
        if say_hits:
            verb_counts["say"] += say_hits
        for m in _SEG_LINE_RE.finditer(txt):
            seg_line = m.group(1).strip()
            if seg_line in parse_cache:
                ast = parse_cache[seg_line]
            else:
                res = dsl_parse.parse_segment(seg_line, None)
                ast = res.get("ast") if res.get("ok") else None
                if len(parse_cache) < 50000:
                    parse_cache[seg_line] = ast
            if ast is not None:
                _walk_ast_verbs(ast, verb_counts, prim_counts)
    merged: Counter[str] = Counter()
    merged.update(verb_counts)
    merged.update(prim_counts)
    missing = sorted(name for name in symbols if merged.get(name, 0) == 0)
    total = len(symbols)
    covered = total - len(missing)
    return {
        "ok": len(missing) == 0,
        "covered": covered,
        "total": total,
        "coverage_pct": round(100.0 * covered / max(1, total), 2),
        "missing_symbols": missing,
    }


def _extract_v3_metrics(path: Path, label: str, source_tag: str) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    r0 = data["reports"][0] if isinstance(data.get("reports"), list) and data["reports"] else data
    if "S_sim_mean" not in r0:
        return None
    f_rates: Dict[str, float] = {}
    if isinstance(r0.get("episodes"), list) and r0["episodes"]:
        f_ok: Counter[str] = Counter()
        f_tot: Counter[str] = Counter()
        for ep in r0["episodes"]:
            if isinstance(ep, dict) and ep.get("family"):
                fk = str(ep["family"]).split("_", 1)[0]
                f_tot[fk] += 1
                if ep.get("strict_ok"):
                    f_ok[fk] += 1
        for fk, tot in sorted(f_tot.items()):
            f_rates[fk] = round(100.0 * f_ok[fk] / max(1, tot), 1)
    else:
        for fname, fval in sorted((r0.get("families") or {}).items()):
            fk = fname.split("_", 1)[0]
            if isinstance(fval, dict):
                rate = fval.get("pass_rate") or fval.get("strict_rate") or fval.get("S_sim")
                if rate is not None:
                    f_rates[fk] = round(float(rate), 1)
    return {
        "label": label,
        "source": source_tag,
        "path": str(path),
        "S_sim_mean": round(float(r0["S_sim_mean"]), 2),
        "CI95": r0.get("CI95"),
        "F13_recovery_rate": round(float(r0["F13_recovery_rate"]), 2) if r0.get("F13_recovery_rate") is not None else None,
        "state_groundedness": round(float(r0["state_groundedness"]), 4) if r0.get("state_groundedness") is not None else None,
        "critical_violation_counts": r0.get("critical_violation_counts") or {},
        "families": f_rates,
    }


def collect_score_progression(
    *,
    root: Path = ROOT,
    s3_bench_dir: Path = DEFAULT_S3_BENCH_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> Dict[str, Any]:
    """Aggregate all local `results/omega_v8*/` + S3-pulled `*_v3.json` reports."""
    candidates: List[Tuple[str, Path, str]] = [
        ("sft_v8_base", root / "results" / "omega_v81" / "sft_v8_base_v3.json", "local_v81"),
        ("sft_v81", root / "results" / "omega_v81" / "sft_v81_v3.json", "local_v81"),
        ("dpo_v81_local", root / "results" / "omega_v81" / "dpo_v81_v3.json", "local_v81"),
        ("rl_v81", root / "results" / "omega_v81" / "rl_v81_v3.json", "local_v81"),
        ("soup_v81", root / "results" / "omega_v81" / "soup_v81_v3.json", "local_v81"),
        ("dpo_v81_s3_ref", s3_bench_dir / "dpo_v81_v3.json", "s3_v9_h200"),
        ("sft_v9_w3", s3_bench_dir / "sft_v9_w3_v3.json", "s3_v9_h200"),
        ("orpo_w3", s3_bench_dir / "orpo_w3_v3.json", "s3_v9_h200"),
        ("rpo_v2_w3", s3_bench_dir / "rpo_v2_w3_v3.json", "s3_v9_h200"),
        ("ipo_w3", s3_bench_dir / "ipo_w3_v3.json", "s3_v9_h200"),
        ("rl_w3_r1", s3_bench_dir / "rl_w3_r1_v3.json", "s3_v9_h200"),
    ]
    rows: List[Dict[str, Any]] = []
    for label, p, src in candidates:
        m = _extract_v3_metrics(p, label, src)
        if m is not None:
            rows.append(m)

    # Include v8.2 ablation summary entries if present
    v82_ab = root / "results" / "omega_v82" / "ablation_v3_summary.json"
    if v82_ab.exists():
        try:
            d82 = json.loads(v82_ab.read_text(encoding="utf-8"))
            if isinstance(d82, dict):
                for entry in d82.get("models") or d82.get("reports") or []:
                    if isinstance(entry, dict) and "S_sim_mean" in entry:
                        rows.append({
                            "label": str(entry.get("name") or entry.get("model_name") or "v82_entry"),
                            "source": "local_v82_summary",
                            "path": str(v82_ab),
                            "S_sim_mean": round(float(entry["S_sim_mean"]), 2),
                            "CI95": entry.get("CI95"),
                            "F13_recovery_rate": entry.get("F13_recovery_rate"),
                            "state_groundedness": entry.get("state_groundedness"),
                            "critical_violation_counts": entry.get("critical_violation_counts") or {},
                            "families": {},
                        })
        except Exception:
            pass

    best = max(rows, key=lambda r: r["S_sim_mean"]) if rows else None
    payload = {
        "benchmark": "bench_omega_v3 (F01..F13, 160x3=480 eps)",
        "models_count": len(rows),
        "best_model": best["label"] if best else None,
        "best_S_sim_mean": best["S_sim_mean"] if best else None,
        "progression": rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "score_progression.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# M2X OMEGA Score Progression (`bench_omega_v3`, F01..F13, 160x3=480 eps)",
        "",
        f"**Best model**: `{payload['best_model']}` (**{payload['best_S_sim_mean']}%**)",
        "",
        "| Model | Source | S_sim_mean | CI95 | F13 | Groundedness | F04 | F07 | F09 | F12 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        f = r.get("families") or {}
        ci = f"[{r['CI95'][0]}, {r['CI95'][1]}]" if isinstance(r.get("CI95"), list) and len(r["CI95"]) == 2 else "-"
        md_lines.append(
            f"| `{r['label']}` | {r['source']} | **{r['S_sim_mean']:.2f}%** | {ci} | "
            f"{r['F13_recovery_rate'] if r['F13_recovery_rate'] is not None else '-'} | "
            f"{r['state_groundedness'] if r['state_groundedness'] is not None else '-'} | "
            f"{f.get('F04', '-')} | {f.get('F07', '-')} | {f.get('F09', '-')} | {f.get('F12', '-')} |"
        )
    (out_dir / "score_progression.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return payload


def run_pretrain_gate(
    *,
    sft_path: Optional[Path] = None,
    dpo_path: Optional[Path] = None,
    imatrix_path: Optional[Path] = None,
    rl_path: Optional[Path] = None,
    root: Path = ROOT,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> Dict[str, Any]:
    sft_rows = _iter_jsonl(sft_path)
    dpo_rows = _iter_jsonl(dpo_path)
    rl_rows = _iter_jsonl(rl_path)

    decontam = check_decontamination(
        sft_rows=sft_rows, dpo_rows=dpo_rows, rl_rows=rl_rows, imatrix_path=imatrix_path, root=root
    )
    floors = check_family_floors(sft_rows) if sft_rows else {"ok": True, "skipped": True}
    shortcuts = check_dpo_shortcuts(dpo_rows) if dpo_rows else {"ok": True, "skipped": True}
    coverage = check_dsl_coverage(list(sft_rows) + list(dpo_rows) + list(rl_rows)) if (sft_rows or dpo_rows or rl_rows) else {"ok": True, "skipped": True}
    all_ok = bool(decontam["ok"] and floors["ok"] and shortcuts["ok"] and coverage["ok"])

    report = {
        "gate_passed": all_ok,
        "decontamination": decontam,
        "family_floors": floors,
        "dpo_shortcuts": shortcuts,
        "dsl_coverage": coverage,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pretrain_gate_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="M2X OMEGA v9.3 Pre-Colab Scientific Audit Gate")
    ap.add_argument("--sft", type=Path, default=None)
    ap.add_argument("--dpo", type=Path, default=None)
    ap.add_argument("--imatrix", type=Path, default=None)
    ap.add_argument("--rl", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--s3-bench-dir", type=Path, default=DEFAULT_S3_BENCH_DIR)
    ap.add_argument("--collect-scores-only", action="store_true")
    args = ap.parse_args(argv)

    prog = collect_score_progression(s3_bench_dir=args.s3_bench_dir, out_dir=args.out_dir)
    if args.collect_scores_only:
        print(json.dumps({"models_count": prog["models_count"], "best_model": prog["best_model"], "best_S_sim_mean": prog["best_S_sim_mean"]}, indent=2))
        return 0

    rep = run_pretrain_gate(
        sft_path=args.sft,
        dpo_path=args.dpo,
        imatrix_path=args.imatrix,
        rl_path=args.rl,
        out_dir=args.out_dir,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
