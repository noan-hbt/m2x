"""Golden tests for parse.py + round trip through fmt.py.   python test_golden.py"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fmt import fmt_cond, fmt_expect, fmt_segment, fmt_stmt, fmt_turn  # noqa: E402
from parse import parse_cond, parse_expect, parse_segment, parse_stmt, parse_turn  # noqa: E402

FNS = {"stmt": parse_stmt, "cond": parse_cond, "expect": parse_expect, "segment": parse_segment, "turn": parse_turn}
FMTS = {"stmt": fmt_stmt, "cond": fmt_cond, "expect": lambda e: fmt_expect(e)[len("expect: "):],
        "segment": fmt_segment, "turn": fmt_turn}


def main():
    lines = open(os.path.join(HERE, "golden", "dsl.jsonl"), encoding="utf-8").read().splitlines()
    ctx = json.loads(lines[0])["ctx"]
    fails = 0
    n = 0
    for ln in lines[1:]:
        case = json.loads(ln)
        n += 1
        r = FNS[case["kind"]](case["src"], ctx)
        want = {k: case[k] for k in ("ok", "ast", "error", "at", "line") if k in case}
        if r != want:
            fails += 1
            print(f"FAIL {case['src']}\n  want {want}\n  got  {r}")
            continue
        if case["ok"]:
            # turns: a meta defined earlier in the turn must stay known when re-parsed, same as the original
            txt = FMTS[case["kind"]](case["ast"])
            r2 = FNS[case["kind"]](txt, ctx)
            if not r2["ok"] or r2["ast"] != case["ast"]:
                fails += 1
                print(f"ROUNDTRIP FAIL {case['src']}\n  fmt  {txt}\n  got  {r2}")
    print(f"{n - fails}/{n} golden cases pass (parse + fmt round trip)")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
