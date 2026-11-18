"""AST -> canonical DSL text (inverse of parse.py). parse(fmt(ast)) == ast for every valid ast.

Canonical form: positionals in catalog order, then options in catalog order, then timeout/max;
`seq[a; b]`, `if(c) a else b`, `repeat(3) a`, `until(c)` after the statement, conditions without spaces
except around & and |, durations in the largest exact unit.
"""
import json

from parse import ACTION_KW, PRIMS, VERBS


def fmt_dur(s):
    if s % 3600 == 0:
        return f"{s // 3600}h"
    if s % 60 == 0:
        return f"{s // 60}m"
    return f"{s}s"


def fmt_text(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def fmt_num(x):
    if isinstance(x, bool):
        raise ValueError("bool is not a DSL number")
    if isinstance(x, float):
        r = repr(x)
        return r if "." in r else r + ".0"
    return str(x)


def fmt_pos(p):
    return "(" + ",".join(str(c) for c in p["pos"]) + ")"


def fmt_value(v):
    if isinstance(v, (int, float)):
        return fmt_num(v)
    if "name" in v and len(v) == 1:
        return v["name"]
    if "tag" in v:
        return "tag:" + v["tag"]
    if "ref" in v and "i" in v:
        return f"${v['ref']}{v['i']}"
    if "place" in v:
        return "@" + v["place"]
    if "entity" in v:
        return "#" + v["entity"] + ("." + v["ref"] if v.get("ref") else "")
    if "dur" in v:
        return fmt_dur(v["dur"])
    if "text" in v:
        return fmt_text(v["text"])
    if "pos" in v:
        return fmt_pos(v)
    if "box" in v:
        return "(" + fmt_pos(v["box"][0]) + "," + fmt_pos(v["box"][1]) + ")"
    if "list" in v:
        return "[" + ", ".join(fmt_value(x) for x in v["list"]) + "]"
    raise ValueError(f"unknown value {v!r}")


def fmt_cond(c, parent=None):
    if "or" in c:
        s = " | ".join(fmt_cond(x, "or") for x in c["or"])
        return f"({s})" if parent in ("and", "not") else s
    if "and" in c:
        s = " & ".join(fmt_cond(x, "and") for x in c["and"])
        return f"({s})" if parent == "not" else s
    if "not" in c:
        return "!" + fmt_cond(c["not"], "not")
    if "flag" in c:
        return c["flag"]
    m = c["metric"]
    if "arg" in c:
        m += "(" + fmt_value(c["arg"]) + ")"
    val = c["value"]
    if c.get("rel"):
        if val >= 0:
            num = "+" + fmt_num(val)
        elif isinstance(val, int):
            num = "~" + fmt_num(val)
        else:
            raise ValueError("a negative relative value must be an integer (~-4)")
    else:
        num = fmt_num(val)
    return f"{m}{c['cmp']}{num}"


def fmt_expect(e):
    return "expect: " + ", ".join(fmt_cond(c) for c in e["conds"]) + " in " + fmt_dur(e["within"])


def _arg(spec_type, v):
    if spec_type == "stmt":
        return fmt_stmt(v)
    if spec_type == "cond":
        return fmt_cond(v)
    if isinstance(spec_type, dict):
        return v["name"]
    return fmt_value(v)


def fmt_call(node):
    v = node["verb"]
    table = PRIMS if node["op"] == "prim" else VERBS
    spec = table[v]
    args = dict(node["args"])
    out = [v]
    if v == "palette":
        return "palette " + " ".join(f"{k}={fmt_value(b)}" for k, b in args.items())
    if "sub" in spec:
        cmd = args.pop("cmd")
        out.append(cmd)
        spec = spec["sub"][cmd]
    for a in spec["args"]:
        out.append(_arg(a["type"], args.pop(a["name"])))
    kws = dict(spec["kw"])
    if node["op"] == "call" and spec.get("seg", "act") == "act":
        kws.update(ACTION_KW)
    for k, t in kws.items():
        if k in args:
            out.append(f"{k}={_arg(t, args.pop(k))}")
    if args:
        raise ValueError(f"unknown args for {v}: {list(args)}")
    return " ".join(out)


def fmt_stmt(s):
    op = s["op"]
    if op in ("call", "prim"):
        txt = fmt_call(s)
    elif op == "seq":
        txt = "seq[" + "; ".join(fmt_stmt(x) for x in s["body"]) + "]"
    elif op == "if":
        txt = f"if({fmt_cond(s['cond'])}) {fmt_stmt(s['then'])}"
        if "else" in s:
            txt += f" else {fmt_stmt(s['else'])}"
        return txt
    elif op == "repeat":
        return f"repeat({s['n']}) {fmt_stmt(s['body'])}"
    elif op == "routine":
        return f"routine {s['name']}"
    elif op == "blueprint":
        sx, sy, sz = s["size"]
        return f"blueprint {s['name']} size=({sx},{sy},{sz}) {{ " + " ; ".join(fmt_stmt(p) for p in s["body"]) + " }"
    else:
        raise ValueError(f"unknown op {op}")
    if "until" in s:
        txt += f" until({fmt_cond(s['until'])})"
    return txt


def fmt_segment(g):
    seg = g["seg"]
    if seg == "act":
        return f"<act> {fmt_stmt(g['stmt'])} {fmt_expect(g['expect'])}"
    if seg in ("q", "meta"):
        return f"<{seg}> {fmt_stmt(g['stmt'])}"
    if seg == "think":
        return f"<think> {g['text']}"
    if seg == "say":
        return (f"<say @{g['to']}> " if g.get("to") else "<say> ") + g["text"]
    if seg == "eot":
        return "<eot>"
    raise ValueError(f"unknown segment {seg}")


def fmt_turn(segs):
    return "\n".join(fmt_segment(g) for g in segs)


if __name__ == "__main__":
    import sys
    for line in sys.stdin:
        if line.strip():
            print(fmt_segment(json.loads(line)))
