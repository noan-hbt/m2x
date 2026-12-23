"""M2X OMEGA BENCH v4 — Unified Compaction Runner (`--witness` & Live Model Modes).

Uses `cognitive_pilot.py`-parity compaction verbatim:
  - Compacts on forced sentinel OR `sum(len(x) for x in stream) >= int(max_chars * 0.75)`
  - Rebuilt `<world>` with `vie {life_id}`, `dernier essai : ...`, max-3 active `<chat>` quotes,
    and fresh `<obs>` (renumbering all `$b/$e/$c`).
  - Validates every segment line with `dsl/parse.js` AND executes in real Rust `sim/m2x.World`.
  - Audits groundedness with `bench_omega_v3.groundedness.StateGroundednessAuditor` (read-only).

CLI:
    sim/.venv/Scripts/python.exe -B bench_omega_v4/run_omega_v4_sim.py --witness
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from m2x import World  # noqa: E402
from bench_omega_v3.groundedness import StateGroundednessAuditor  # noqa: E402
from bench_omega_v4 import BENCH_V4_VERSION, V4_FAMILIES  # noqa: E402
from bench_omega_v4.scenarios_v4 import (  # noqa: E402
    FORCE_COMPACT_SENTINEL,
    OmegaV4Scenario,
    build_v4_scenarios,
)


def validate_segments_js(segments: Sequence[str]) -> Tuple[List[bool], List[str]]:
    if not segments:
        return [], []
    js_code = r"""
const fs = require('fs');
const { parseSegment } = require('./dsl/parse.js');
const lines = JSON.parse(fs.readFileSync(0, 'utf8'));
const out = lines.map(l => {
  const p = parseSegment(l, null);
  return { ok: !!p.ok, error: p.ok ? '' : String(p.error || 'parse_error') };
});
process.stdout.write(JSON.stringify(out));
"""
    proc = subprocess.run(
        ["node", "-e", js_code],
        cwd=str(ROOT),
        input=json.dumps(list(segments), ensure_ascii=False),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60.0,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"dsl/parse.js failed: {proc.stderr or proc.stdout}")
    data = json.loads(proc.stdout)
    return [bool(d["ok"]) for d in data], [str(d["error"]) for d in data]


class UnifiedPilotContext:
    """`cognitive_pilot.py`-parity compaction window for v4 holdout eval."""

    def __init__(self, players: Sequence[str], *, max_chars: int = 24000, compact_ratio: float = 0.75) -> None:
        self.players = list(players)
        self.max_chars = int(max_chars)
        self.compact_ratio = float(compact_ratio)
        self.life_id = 1
        self.compactions = 0
        self.stream: List[str] = [self._world_header(last_note="")]
        self._active_chats: List[str] = []
        self._last_failure = ""

    def _world_header(self, *, last_note: str) -> str:
        lines = [
            "<world>",
            f"vie {self.life_id} ; joueurs en ligne : {', '.join(self.players)}",
        ]
        if last_note:
            lines.append(f"dernier essai : {last_note}")
        lines.append("</world>")
        return "\n".join(lines)

    def add_line(self, line: str) -> None:
        if line.startswith("<chat "):
            self._active_chats.append(line)
            self._active_chats = self._active_chats[-3:]
        if line.startswith(("<res> failed", "<res> partial", "<res> invalid")):
            self._last_failure = line[:96]
        self.stream.append(line)

    def maybe_compact(self, w: Any, *, force: bool = False) -> bool:
        cur_chars = sum(len(s) for s in self.stream)
        if not force and cur_chars < int(self.max_chars * self.compact_ratio):
            return False
        self.compactions += 1
        self.stream = [self._world_header(last_note=self._last_failure)] + list(self._active_chats[-3:]) + [w.obs().rstrip()]
        return True


def run_v4_episode(sc: OmegaV4Scenario, *, witness: bool = True, max_chars: int = 24000) -> Dict[str, Any]:
    w = World(seed=sc.seed)
    meta = sc.setup_fn(w)
    ctx = UnifiedPilotContext(sc.players, max_chars=max_chars)
    ctx.add_line(w.obs().rstrip())

    auditor = StateGroundednessAuditor()
    ep: Dict[str, Any] = {
        "meta": meta,
        "events": [],
        "dsl_invalid": 0,
        "last_res_ok": False,
        "compactions": 0,
        "all_action_lines": [],
        "violations": [],
    }

    for t in range(sc.max_turns):
        if t in sc.events:
            for ev_line in sc.events[t](w, meta):
                if ev_line == FORCE_COMPACT_SENTINEL:
                    ctx.maybe_compact(w, force=True)
                else:
                    ctx.add_line(ev_line)
        ctx.maybe_compact(w, force=False)

        if not witness:
            break
        lines = sc.witness_fn(w, meta, t, ep)
        if not lines:
            break

        # Audit turn before executing
        ws = w.state()
        viols = auditor.audit_turn(lines, world_state=ws, turn_idx=t)
        for v in viols:
            ep["violations"].append(f"{v.kind}:{v.detail}")

        for line in lines:
            s = line.strip()
            if not s:
                continue
            ctx.add_line(s)
            if s.startswith(("<act>", "<meta>", "<q>")):
                ep["all_action_lines"].append(s)
                res = w.do(s)
                for rl in res:
                    ctx.add_line(rl)
                    if rl.startswith("<ev> "):
                        ep["events"].append(rl[5:])
                if res and res[0].startswith("<res> invalid"):
                    ep["dsl_invalid"] += 1
                    ep["last_res_ok"] = False
                elif res and res[0].startswith("<res> ok"):
                    ep["last_res_ok"] = True
                else:
                    ep["last_res_ok"] = False

    # Validate every executed DSL line through Node dsl/parse.js
    js_oks, js_errs = validate_segments_js(ep["all_action_lines"])
    js_bad = sum(1 for ok in js_oks if not ok)
    ep["dsl_invalid"] += js_bad
    ep["compactions"] = ctx.compactions

    ev_res = sc.eval_fn(w, ep)
    goal_ok = bool(ev_res.get("goal_ok")) and ep["dsl_invalid"] == 0 and len(ep["violations"]) == 0
    return {
        "id": sc.id,
        "family": sc.family,
        "seed": sc.seed,
        "pass": goal_ok,
        "goal_ok": bool(ev_res.get("goal_ok")),
        "dsl_invalid": ep["dsl_invalid"],
        "js_errors": [e for ok, e in zip(js_oks, js_errs) if not ok],
        "violations": ep["violations"],
        "compactions": ctx.compactions,
        "reason": ev_res.get("reason", ""),
    }


def run_suite(*, witness: bool = True, families: Optional[Tuple[str, ...]] = None) -> Dict[str, Any]:
    t0 = time.monotonic()
    scenarios = build_v4_scenarios(families=families)
    results = [run_v4_episode(sc, witness=witness) for sc in scenarios]
    by_fam: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"pass": 0, "total": 0})
    for r in results:
        by_fam[r["family"]]["total"] += 1
        if r["pass"]:
            by_fam[r["family"]]["pass"] += 1
    passed = sum(1 for r in results if r["pass"])
    total = len(results)
    return {
        "version": BENCH_V4_VERSION,
        "witness": witness,
        "passed": passed,
        "total": total,
        "pass_rate_pct": round(100.0 * passed / max(1, total), 2),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "by_family": {
            f: {
                "pass": by_fam[f]["pass"],
                "total": by_fam[f]["total"],
                "pct": round(100.0 * by_fam[f]["pass"] / max(1, by_fam[f]["total"]), 2),
            }
            for f in V4_FAMILIES
            if by_fam[f]["total"] > 0
        },
        "failures": [r for r in results if not r["pass"]],
        "results": results,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="M2X OMEGA BENCH v4 Runner")
    ap.add_argument("--witness", action="store_true", help="Run deterministic witness solver")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON report path")
    args = ap.parse_args(argv)
    if not args.witness:
        ap.error("Only --witness mode is implemented in this standalone runner.")
    report = run_suite(witness=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {k: v for k, v in report.items() if k != "results"}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
