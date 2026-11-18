"""Batch runner: JSONL of requests -> JSONL of responses. Resumable (lines already in the output are skipped).

Input line = Req fields, e.g. {"id": "x1", "model": "gpt-6-luna", "system": "...", "user": "...", "effort": "high"}
("id" goes into meta; any extra keys too). Output line = Resp.row() + {"id", "error"}.

  python teacher/run.py in.jsonl out.jsonl [--budget 2.0] [--conc chatgpt=4,openrouter=16] [--model M --provider P]
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import BudgetError, Req, Teacher  # noqa: E402

FIELDS = {f.name for f in dataclasses.fields(Req)}


def to_req(d: dict, defaults: dict) -> Req:
    d = {**defaults, **d}
    meta = {k: v for k, v in d.items() if k not in FIELDS}
    return Req(**{k: v for k, v in d.items() if k in FIELDS and k != "meta"}, meta={**d.get("meta", {}), **meta})


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--budget", type=float, default=None, help="stop new paid calls past this many USD")
    ap.add_argument("--conc", default="", help="per-provider concurrency, e.g. chatgpt=4,openrouter=16")
    ap.add_argument("--model")
    ap.add_argument("--provider")
    ap.add_argument("--effort")
    a = ap.parse_args()
    defaults = {k: v for k, v in {"model": a.model, "provider": a.provider, "effort": a.effort}.items() if v}
    conc = {k: int(v) for k, v in (p.split("=") for p in a.conc.split(",") if p)}

    rows = [json.loads(l) for l in open(a.inp, encoding="utf-8") if l.strip()]
    for i, r in enumerate(rows):
        r.setdefault("id", str(i))
    done = set()
    if Path(a.out).exists():
        done = {json.loads(l)["id"] for l in open(a.out, encoding="utf-8") if l.strip()}
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows)} requests, {len(done)} already done, {len(todo)} to run", file=sys.stderr)

    out = open(a.out, "a", encoding="utf-8")
    t0, n = time.monotonic(), 0
    async with Teacher(concurrency=conc, budget_usd=a.budget) as t:
        def on_done(req: Req, res) -> None:
            nonlocal n
            n += 1
            row = {"id": req.meta.get("id")}
            if isinstance(res, Exception):
                row["error"] = f"{type(res).__name__}: {res}"
                if isinstance(res, BudgetError):
                    return  # not written: rerun later with a bigger budget
            else:
                row.update(res.row())
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            if n % 10 == 0 or n == len(todo):
                s = t.stats
                print(f"[{n}/{len(todo)}] {time.monotonic() - t0:.0f}s calls={s['calls']} cached={s['cached']} "
                      f"err={s['errors']} cost={s['cost_usd']:.4f}$ tok={s['in_tok']}/{s['out_tok']}", file=sys.stderr)

        await t.ask_many([to_req(r, defaults) for r in todo], on_done)
        print(json.dumps({"stats": t.stats, "quota": t.quota}), file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(main())
