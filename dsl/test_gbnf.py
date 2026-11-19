"""The turn grammar must accept the canonical text (fmt.py) of every valid golden case, and reject some invalid
outputs that only a typed grammar can catch.   python test_gbnf.py"""
import json
import re
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fmt import fmt_cond, fmt_expect, fmt_segment, fmt_stmt, fmt_turn  # noqa: E402
from gbnf import turn_grammar  # noqa: E402
from gbnf_check import accepts  # noqa: E402


def wrap(kind, ast):
    if kind == "turn":
        return fmt_turn(ast)
    if kind == "segment":
        return fmt_segment(ast) + ("\n<eot>" if ast["seg"] != "eot" else "")
    if kind == "stmt":
        return f"<act> {fmt_stmt(ast)} expect: ok in 5s\n<eot>"
    if kind == "cond":
        return f"<act> wait 5s expect: {fmt_cond(ast)} in 5s\n<eot>"
    if kind == "expect":
        return f"<act> wait 5s {fmt_expect(ast)}\n<eot>"
    raise ValueError(kind)


REJECT = [
    "<act> mine $b9 expect: ok in 5s\n<eot>",                 # ref not on the sheet (4 blocks)
    "<act> fight $e2 expect: ok in 5s\n<eot>",                # 2 entities
    "<act> mine oak_plank expect: ok in 5s\n<eot>",           # unknown block
    "<act> mine iron_ore\n<eot>",                             # missing expect
    "<act> craft oak_planks n=4 n=8 expect: ok in 5s\n<eot>",  # option twice
    "<act> mine $e0 expect: ok in 5s\n<eot>",                 # wrong ref kind
    "<act> recall \"x\" expect: ok in 5s\n<eot>",             # query in <act>
    "<q> goto @home\n<eot>",                                  # action in <q>
    "<act> give #player.Bob bread expect: ok in 5s\n<eot>",   # unknown player
    "<say> a\n<think> b\n<eot>",                              # order
    "<act> wait 5s expect: ok in 5s\n<act> wait 5s expect: ok in 5s\n<eot>",  # two acts
    "<act> craft oak_planks n=two expect: ok in 5s\n<eot>",
    "<act> goto @home",                                       # no <eot>
]


def main():
    lines = open(os.path.join(HERE, "golden", "dsl.jsonl"), encoding="utf-8").read().splitlines()
    ctx = json.loads(lines[0])["ctx"]
    g = turn_grammar(ctx)
    with open(os.path.join(HERE, "golden", "turn_ctx.gbnf"), "w", encoding="utf-8") as f:
        f.write(g)
    fails = n = 0
    t0 = time.time()
    for ln in lines[1:]:
        c = json.loads(ln)
        if not c["ok"]:
            continue
        txt = wrap(c["kind"], c["ast"])
        n += 1
        if re.search(r"\bchop\b", txt):            # deprecated verb (2026-11-19): parsed, but the model may not write it
            if accepts(g, txt):
                fails += 1
                print(f"WRONGLY ACCEPTED (deprecated): {txt!r}")
            continue
        if not accepts(g, txt):
            fails += 1
            print(f"NOT ACCEPTED: {txt!r}")
    for txt in REJECT:
        n += 1
        if accepts(g, txt):
            fails += 1
            print(f"WRONGLY ACCEPTED: {txt!r}")
    print(f"{n - fails}/{n} grammar checks pass ({len(g) // 1024} KB grammar, {g.count(chr(10))} rules, "
          f"{time.time() - t0:.1f}s)")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
