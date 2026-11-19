"""GBNF grammar (llama.cpp constrained decoding) for a model turn, generated from catalog.json + the current sheet.

Unlike the v2 grammar (format only), this one is TYPED: every verb has its own rule with its argument types,
ids are restricted to minecraft-data names (prefix-factored tries, so llama.cpp keeps few parse stacks), $b/$e/$c
refs to those on the sheet, players to the known ones. It accepts the canonical form written by fmt.py
(positionals, then options in catalog order, single spaces). Places, routines and blueprints stay free names
(a turn may define one in <meta> and use it in <act>); parse.py still validates them.

    python gbnf.py [ctx.json] > turn.gbnf
    from gbnf import turn_grammar; turn_grammar(ctx, mode="any"|"act"|"say"|"think")
"""
import json
import sys

from parse import ACTION_KW, CATALOG, NAMES, PRIMS, REF_CAPS, VERBS

lit = json.dumps


def alt(xs):
    xs = sorted(set(xs), key=lambda s: (-len(s), s))
    return "(" + " | ".join(lit(x) for x in xs) + ")"


def trie_expr(words):
    """Prefix-factored alternation of literal words."""
    root = {}
    for w in sorted(set(words)):
        node = root
        for ch in w:
            node = node.setdefault(ch, {})
        node[""] = {}

    def emit(node):
        end = "" in node
        kids = sorted(k for k in node if k)
        parts = []
        for k in kids:
            s = k
            child = node[k]
            while len(child) == 1 and "" not in child:  # collapse single chains
                (c2, child), = child.items()
                s += c2
            sub = emit(child)
            parts.append(lit(s) + (" " + sub if sub else ""))
        if not parts:
            return ""
        body = parts[0] if len(parts) == 1 else "(" + " | ".join(parts) + ")"
        if end:
            return ("(" + body + ")?") if len(parts) == 1 else body + "?"
        return body

    return emit(root)


def ref_alt(kind, n):
    n = min(n, REF_CAPS[kind])
    if n <= 0:
        return None
    return alt([f"${kind}{i}" for i in range(n)])


def turn_grammar(ctx=None, mode="any", max_think=2, text_max=200):
    ctx = ctx or {}
    refs = ctx.get("refs", REF_CAPS)
    players = ctx.get("players")
    R = []

    def rule(name, expr):
        R.append(f"{name} ::= {expr}")

    # ---------- turn ----------
    tail = {
        "any": f'think{{0,{max_think}}} side{{0,4}} (act | q)? "<eot>"',
        "act": f'think{{0,{max_think}}} side{{0,4}} act "<eot>"',
        "say": 'say "<eot>"',
        "think": f'think{{1,{max_think}}} side{{0,4}} (act | q)? "<eot>"',
    }[mode]
    rule("root", tail)
    rule("side", "meta | say")
    rule("think", f'"<think> " line "\\n"')
    if players:
        rule("say", f'("<say> " | "<say @" {alt(players)} "> ") line "\\n"')
    else:
        rule("say", '("<say> " | "<say @" [A-Za-z0-9_]{1,16} "> ") line "\\n"')
    rule("line", f"[^\\n<]{{1,{text_max}}}")  # no "<": a tag cannot appear inside a text line
    rule("act", '"<act> " stmt " expect: " cond (", " cond)* " in " dur "\\n"')
    rule("q", '"<q> " qcall "\\n"')
    rule("meta", '"<meta> " (metacall | blueprint) "\\n"')

    # ---------- statements ----------
    act_verbs = [v for v, s in VERBS.items() if s["seg"] == "act" and not s.get("deprecated")]
    q_verbs = [v for v, s in VERBS.items() if s["seg"] == "q" and not s.get("deprecated")]
    meta_verbs = [v for v, s in VERBS.items() if s["seg"] == "meta" and not s.get("deprecated")]
    rule("stmt", '(call | "seq[" stmt ("; " stmt)* "]") until? | "if(" cond ") " stmt (" else " stmt)? '
                 '| "repeat(" [1-9] [0-9]{0,2} ") " stmt | "routine " name')
    rule("until", '" until(" cond ")"')
    rule("call", " | ".join(f"v-{v.replace('_', '-')}" for v in act_verbs))
    rule("qcall", " | ".join(f"v-{v.replace('_', '-')}" for v in q_verbs))
    rule("metacall", " | ".join(f"v-{v.replace('_', '-')}" for v in meta_verbs))

    def type_rule(t):
        if isinstance(t, dict):
            return alt(t["enum"])
        return "t-" + t.replace("_", "-")

    def args_expr(spec, extra_kw=None):
        parts = []
        for a in spec["args"]:
            parts.append(f'" " {type_rule(a["type"])}')
        kws = dict(spec["kw"])
        if extra_kw:
            kws.update(extra_kw)
        for k, t in kws.items():
            parts.append(f'(" {k}=" {type_rule(t)})?')
        return " ".join(parts)

    for v in act_verbs + q_verbs + meta_verbs:
        spec = VERBS[v]
        rn = f"v-{v.replace('_', '-')}"
        if "sub" in spec:
            alts = []
            for cmd, sub in spec["sub"].items():
                alts.append(f'{lit(v + " " + cmd)} {args_expr(sub)}'.rstrip())
            rule(rn, " | ".join(f"({a})" for a in alts))
        else:
            rule(rn, f'{lit(v)} {args_expr(spec, ACTION_KW if spec["seg"] == "act" else None)}'.rstrip())

    # blueprint
    rule("blueprint", '"blueprint " name " size=(" sz "," sz "," sz ") { " prim (" ; " prim)* " }"')
    rule("sz", "[1-9] | [1-5] [0-9] | \"6\" [0-4]")
    rule("prim", " | ".join(f"p-{p}" for p in PRIMS))
    rule("p-palette", '"palette" (" " [a-z] "=" t-block)+')
    for p, spec in PRIMS.items():
        if p == "palette":
            continue
        rule(f"p-{p}", f'{lit(p)} {args_expr(spec)}'.rstrip())

    # ---------- conditions ----------
    am = CATALOG["arg_metrics"]
    rule("cond", 'cand (" | " cand)*')
    rule("cand", 'cun (" & " cun)*')
    rule("cun", '"!" cun | "(" cond ")" | ' + alt(CATALOG["flags"]) + " | " + alt(CATALOG["metrics"]) + " cmp num-c"
         + "".join(f' | "{m}(" {type_rule(t)} ")" cmp num-c' for m, t in am.items()))
    rule("cmp", alt(CATALOG["cmps"]))
    rule("num-c", '("+" | "~-")? uint | "-" uint')
    rule("uint", '[0-9]{1,6} ("." [0-9]{1,3})?')

    # ---------- values ----------
    bref, eref, cref = ref_alt("b", refs.get("b", 0)), ref_alt("e", refs.get("e", 0)), ref_alt("c", refs.get("c", 0))
    anyref = " | ".join(x for x in (bref, eref, cref) if x) or None

    def opt(*xs):
        return " | ".join(x for x in xs if x)

    rule("n-item", trie_expr(NAMES["items"]))
    rule("n-block", trie_expr(NAMES["blocks"]))
    rule("n-mob", trie_expr(NAMES["mobs"]))
    rule("n-entity", trie_expr(NAMES["entities"]))
    rule("n-itag", trie_expr(NAMES["item_tags"]))
    rule("n-btag", trie_expr(NAMES["block_tags"]))
    rule("n-target", trie_expr(set(NAMES["blocks"]) | set(NAMES["items"]) | set(NAMES["mobs"]) | set(CATALOG["spots"])))
    rule("n-prefer", trie_expr(set(NAMES["biomes"]) | set(NAMES["blocks"]) | {"unexplored"}))
    rule("t-item", 'n-item | "tag:" n-itag')
    rule("t-block", 'n-block | "tag:" n-btag')
    rule("t-blockref", opt("t-block", bref))
    rule("t-pblock", "t-block | [a-z]")
    rule("t-entity", opt('"#player." player', '"#" n-entity ("." [0-9]{1,9})?', eref))
    rule("player", alt(players) if players else "[A-Za-z0-9_]{1,16}")
    rule("t-mob", "n-mob | t-entity")
    rule("t-chest", opt(cref, bref, "t-place", "t-pos"))
    rule("t-place", '"@" name')
    rule("t-target", opt("t-pos", "t-place", "t-entity", anyref, 'n-target | "tag:" (n-btag | n-itag)'))
    rule("coord", '"-"? [0-9]{1,5} | "~" ("-"? [1-9] [0-9]{0,4})?')
    rule("t-pos", '"(" coord "," coord "," coord ")"')
    rule("t-box", '"(" t-pos "," t-pos ")"')
    rule("t-posset", opt("t-pos", "t-box", '"[" t-pos (", " t-pos)* "]"', bref, alt(CATALOG["spots"])))
    rule("t-dir", alt(CATALOG["dirs"]))
    rule("t-axis", '"x" | "z"')
    rule("t-roofstyle", '"flat" | "gable" | "hip"')
    rule("t-int", '"-"? [0-9]{1,6}')
    rule("t-num", 't-int ("." [0-9]{1,3})?')
    rule("dur", '[1-9] [0-9]{0,3} [smh]')
    rule("t-duration", "dur")
    rule("t-text", '"\\"" ([^"\\\\\\n] | "\\\\" ["\\\\]){0,' + str(text_max) + '} "\\""')
    rule("t-query", "t-text | name")
    rule("name", "[a-z_] [a-z0-9_]{0,31}")
    rule("t-name", "name")
    rule("t-plan", "name")
    rule("t-prefer", 'n-prefer | "tag:" n-btag')
    rule("t-item-list", 't-item | "[" t-item (", " t-item)* "]"')
    rule("t-rows", '"[" row (", " row)* "]"')
    rule("row", '"\\"" [a-z._]{1,64} "\\""')
    rule("t-cond", "cond")
    rule("t-stmt", "stmt")
    return "\n".join(R) + "\n"


if __name__ == "__main__":
    ctx = json.load(open(sys.argv[1], encoding="utf-8")) if len(sys.argv) > 1 else None
    sys.stdout.write(turn_grammar(ctx))
