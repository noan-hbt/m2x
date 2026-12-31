"""M2X DSL v3 parser + validator (reference implementation). Spec: SPEC.md, catalog.json, names.json.

parse_stmt(src, ctx=None)        -> {"ok": True, "ast": STMT}      (an <act> body without expect)
parse_cond(src, ctx=None)        -> {"ok": True, "ast": COND}
parse_expect(src, ctx=None)      -> {"ok": True, "ast": EXPECT}
parse_segment(line, ctx=None)    -> {"ok": True, "ast": SEGMENT}  (one stream line: <act> ..., <q> ..., ...)
parse_turn(text, ctx=None)       -> {"ok": True, "ast": [SEGMENT, ...]}  (model turn, checks segment order)
Errors: {"ok": False, "error": "<message for the model>", "at": <column>}  (parse_turn adds "line")

ctx (all optional): {"refs": {"b": 12, "e": 3, "c": 1}, "places": [...], "routines": [...],
                     "blueprints": [...], "players": [...]}
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "catalog.json"), encoding="utf-8") as _f:
    CATALOG = json.load(_f)
with open(os.path.join(HERE, "names.json"), encoding="utf-8") as _f:
    NAMES = json.load(_f)

VERBS = CATALOG["verbs"]
PRIMS = CATALOG["prims"]
FLAGS = CATALOG["flags"]
METRICS = CATALOG["metrics"]
ARG_METRICS = CATALOG["arg_metrics"]
CMPS = CATALOG["cmps"]
DIRS = CATALOG["dirs"]
SPOTS = CATALOG["spots"]
REF_CAPS = CATALOG["ref_caps"]
ACTION_KW = CATALOG["action_kw"]

SETS = {
    "item": set(NAMES["items"]), "block": set(NAMES["blocks"]), "mob": set(NAMES["mobs"]) | {"end_crystal"},
    "entity": set(NAMES["entities"]), "biome": set(NAMES["biomes"]),
    "item_tag": set(NAMES["item_tags"]), "block_tag": set(NAMES["block_tags"]),
}
STMT_KW = {"seq", "if", "repeat", "routine", "blueprint"}
DUR_MULT = {"s": 1, "m": 60, "h": 3600}


class DslError(Exception):
    def __init__(self, msg, at):
        super().__init__(msg)
        self.msg = msg
        self.at = at


# ---------------- lexer ----------------
TOKEN_RES = [
    ("STRING", re.compile(r'"(?:[^"\\]|\\.)*"')),
    ("EXPECT", re.compile(r"expect:")),
    ("REF", re.compile(r"\$[a-z]\d+")),
    ("PLACE", re.compile(r"@[a-z0-9_]+")),
    ("ENTITY", re.compile(r"#[a-z_][a-z0-9_]*(?:\.[A-Za-z0-9_]+)?")),
    ("DUR", re.compile(r"\d+[smh](?![a-z0-9_])")),
    ("FLOAT", re.compile(r"-?\d+\.\d+")),
    ("INT", re.compile(r"-?\d+")),
    ("REL", re.compile(r"~(?:-?\d+)?")),
    ("TAG", re.compile(r"tag:[a-z0-9_/]+")),
    ("NAME", re.compile(r"[a-z_][a-z0-9_]*")),
    ("P", re.compile(r"<=|>=|==|!=|[()\[\]{},;=&|!<>+]")),
]
_WS = re.compile(r"\s+")


def lex(src):
    toks = []
    i = 0
    n = len(src)
    while i < n:
        m = _WS.match(src, i)
        if m:
            i = m.end()
            continue
        hit = None
        for typ, rx in TOKEN_RES:
            m = rx.match(src, i)
            if m:
                hit = (typ, m.group(0), i)
                break
        if hit is None:
            bad = re.match(r"\S+", src[i:]).group(0)
            hint = " (ids are lowercase; player names go in #player.Name)" if re.search(r"[A-Z]", bad) else ""
            raise DslError(f"unexpected '{bad}'{hint}", i)
        toks.append(hit)
        i += len(hit[1])
    toks.append(("EOF", "", n))
    return toks


def unquote(v, at):
    out = []
    i = 1
    while i < len(v) - 1:
        ch = v[i]
        if ch == "\\":
            nx = v[i + 1]
            if nx not in ('"', "\\"):
                raise DslError('only \\" and \\\\ escapes are allowed in strings', at + i)
            out.append(nx)
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


# ---------------- suggestions ----------------
def lev(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            t = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = t
    return d[len(b)]


def suggest(word, pool, k=3):
    mx = max(2, len(word) // 3)
    scored = []
    for w in pool:
        if abs(len(w) - len(word)) > mx + 3:
            continue
        d = lev(word, w)
        if word in w or w in word:
            d = min(d, 1 + abs(len(w) - len(word)) // 4)
        if d <= mx:
            scored.append((d, len(w), w))
    scored.sort()
    return [w for _, _, w in scored[:k]]


def unknown(kind, word, pool, at):
    s = suggest(word, pool)
    hint = f" (did you mean {', '.join(s)}?)" if s else ""
    return DslError(f"unknown {kind} '{word}'{hint}", at)


# ---------------- parser ----------------
class Parser:
    def __init__(self, src, ctx=None):
        self.src = src
        self.toks = lex(src)
        self.i = 0
        self.ctx = ctx or {}
        self.palette = None  # dict key->block while inside a blueprint
        self.size = None

    # token helpers
    def peek(self, k=0):
        return self.toks[min(self.i + k, len(self.toks) - 1)]

    def next(self):
        t = self.toks[self.i]
        self.i += 1
        return t

    def is_p(self, v, k=0):
        t = self.peek(k)
        return t[0] == "P" and t[1] == v

    def is_name(self, v, k=0):
        t = self.peek(k)
        return t[0] == "NAME" and t[1] == v

    def expect_p(self, v):
        t = self.next()
        if t[0] != "P" or t[1] != v:
            raise DslError(f"expected '{v}' but got '{t[1] or 'end'}'", t[2])
        return t

    def expect_type(self, typ, what):
        t = self.next()
        if t[0] != typ:
            raise DslError(f"expected {what} but got '{t[1] or 'end'}'", t[2])
        return t

    def at_end(self):
        return self.peek()[0] == "EOF"

    def stop_here(self):
        t = self.peek()
        if t[0] in ("EOF", "EXPECT"):
            return True
        if t[0] == "P" and t[1] in (";", "]", "}", ")"):
            return True
        if t[0] == "NAME" and (t[1] == "else" or (t[1] == "until" and self.is_p("(", 1))):
            return True
        return False

    def done(self):
        t = self.peek()
        if t[0] != "EOF":
            raise DslError(f"unexpected '{t[1]}' after the end of the statement", t[2])

    # -------- statements --------
    def stmt(self, seg="act"):
        t = self.peek()
        if t[0] != "NAME":
            raise DslError(f"expected a verb but got '{t[1] or 'end'}'", t[2])
        v = t[1]
        if v == "seq" and self.is_p("[", 1):
            if seg != "act":
                raise DslError("seq[...] is only allowed in <act> or a routine body", t[2])
            self.next()
            self.next()
            body = [self.stmt(seg)]
            while self.is_p(";"):
                self.next()
                body.append(self.stmt(seg))
            self.expect_p("]")
            node = {"op": "seq", "body": body}
            return self.until(node)
        if v == "if" and self.is_p("(", 1):
            if seg != "act":
                raise DslError("if(...) is only allowed in <act> or a routine body", t[2])
            self.next()
            self.next()
            c = self.cond()
            self.expect_p(")")
            then = self.stmt(seg)
            node = {"op": "if", "cond": c, "then": then}
            if self.is_name("else"):
                self.next()
                node["else"] = self.stmt(seg)
            return node
        if v == "repeat" and self.is_p("(", 1):
            if seg != "act":
                raise DslError("repeat(...) is only allowed in <act> or a routine body", t[2])
            self.next()
            self.next()
            nt = self.expect_type("INT", "a repeat count")
            n = int(nt[1])
            if n < 1 or n > 1000:
                raise DslError("repeat count must be 1..1000", nt[2])
            self.expect_p(")")
            return {"op": "repeat", "n": n, "body": self.stmt(seg)}
        if v == "routine":
            if seg != "act":
                raise DslError("routine is only allowed in <act> or a routine body", t[2])
            self.next()
            nt = self.expect_type("NAME", "a routine name")
            self.check_known("routines", "routine", nt)
            return {"op": "routine", "name": nt[1]}
        if v == "blueprint":
            if seg != "meta":
                raise DslError("blueprint definitions go in <meta>", t[2])
            return self.blueprint()
        node = self.call(seg)
        if seg == "act":
            node = self.until(node)
        return node

    def until(self, node):
        if self.is_name("until") and self.is_p("(", 1):
            self.next()
            self.next()
            node["until"] = self.cond()
            self.expect_p(")")
        return node

    def call(self, seg):
        t = self.next()
        v = t[1]
        table = PRIMS if seg == "prim" else VERBS
        if v not in table:
            if seg == "prim" and v in VERBS:
                raise DslError(f"'{v}' is not a blueprint primitive", t[2])
            if seg != "prim" and v in PRIMS and v not in VERBS:
                raise DslError(f"'{v}' is a blueprint primitive: use it inside blueprint NAME size=(x,y,z) {{ ... }}", t[2])
            pool = list(PRIMS) if seg == "prim" else [k for k, s in VERBS.items() if s["seg"] == seg]
            raise unknown("primitive" if seg == "prim" else "verb", v, pool, t[2])
        spec = table[v]
        if seg != "prim" and spec["seg"] != seg:
            where = {"act": "<act>", "q": "<q>", "meta": "<meta>"}[spec["seg"]]
            kind = {"act": "an action", "q": "a query", "meta": "a meta statement"}[spec["seg"]]
            raise DslError(f"'{v}' is {kind}: write it in {where}", t[2])
        args = {}
        if "sub" in spec:
            st = self.next()
            if st[0] != "NAME" or st[1] not in spec["sub"]:
                raise DslError(f"'{v}' needs one of: {', '.join(spec['sub'])}", st[2])
            args["cmd"] = st[1]
            spec = spec["sub"][st[1]]
        if v == "palette":
            return self.palette_call(t)
        pos_specs = spec["args"]
        kw_specs = dict(spec["kw"])
        if seg == "act":
            kw_specs.update(ACTION_KW)
        k = 0
        while not self.stop_here():
            tk = self.peek()
            if tk[0] == "NAME" and self.is_p("=", 1):
                key = tk[1]
                if key not in kw_specs:
                    opts = ", ".join(kw_specs) or "none"
                    raise DslError(f"'{v}' has no option '{key}' (options: {opts})", tk[2])
                if key in args:
                    raise DslError(f"option '{key}' given twice", tk[2])
                self.next()
                self.next()
                args[key] = self.typed(kw_specs[key], v, key)
                continue
            if k >= len(pos_specs):
                raise DslError(f"too many arguments for '{v}' at '{tk[1]}'", tk[2])
            a = pos_specs[k]
            if a["name"] in args:
                raise DslError(f"'{a['name']}' given twice", tk[2])
            args[a["name"]] = self.typed(a["type"], v, a["name"])
            k += 1
        missing = [a for a in pos_specs if a["name"] not in args]
        if missing:
            a = missing[0]
            raise DslError(f"'{v}' is missing <{a['name']}> ({a['type']})", self.peek()[2])
        for key in spec.get("req_kw", []):
            if key not in args:
                raise DslError(f"'{v}' needs {key}=", self.peek()[2])
        node = {"op": "prim" if seg == "prim" else "call", "verb": v, "args": args}
        if seg == "prim":
            self.check_prim(node, t)
        return node

    def palette_call(self, t):
        args = {}
        while not self.stop_here():
            kt = self.expect_type("NAME", "KEY=block")
            if not re.fullmatch(r"[a-z]", kt[1]):
                raise DslError(f"palette keys are single letters a-z, got '{kt[1]}'", kt[2])
            self.expect_p("=")
            if kt[1] in args:
                raise DslError(f"palette key '{kt[1]}' given twice", kt[2])
            args[kt[1]] = self.typed("block", "palette", kt[1])
            self.palette[kt[1]] = args[kt[1]]
        if not args:
            raise DslError("palette needs KEY=block pairs", t[2])
        return {"op": "prim", "verb": "palette", "args": args}

    def blueprint(self):
        self.next()
        nt = self.expect_type("NAME", "a blueprint name")
        st = self.peek()
        if not (self.is_name("size") and self.is_p("=", 1)):
            raise DslError("blueprint needs size=(x,y,z) after the name", st[2])
        self.next()
        self.next()
        size = self.value()
        if not isinstance(size, dict) or "pos" not in size or any(not isinstance(c, int) or c < 1 or c > 64 for c in size["pos"]):
            raise DslError("size must be (x,y,z) with integers 1..64", st[2])
        self.size = size["pos"]
        self.palette = {}
        self.expect_p("{")
        body = [self.call("prim")]
        while self.is_p(";"):
            self.next()
            body.append(self.call("prim"))
        self.expect_p("}")
        self.palette = None
        sz = self.size
        self.size = None
        return {"op": "blueprint", "name": nt[1], "size": sz, "body": body}

    def check_prim(self, node, t):
        sx, sy, sz = self.size
        a = node["args"]

        def inside(p, at):
            for c, m, ax in zip(p, (sx, sy, sz), "xyz"):
                if not isinstance(c, int):
                    raise DslError("blueprint coordinates are local integers (no ~)", at)
                if c < 0 or c >= m:
                    raise DslError(f"{ax}={c} is outside the blueprint size {sx}x{sy}x{sz}", at)

        for key, val in a.items():
            if isinstance(val, dict) and "pos" in val:
                inside(val["pos"], t[2])
            if isinstance(val, dict) and "box" in val:
                for p in val["box"]:
                    inside(p["pos"], t[2])
        if node["verb"] == "floor":
            b = a["box"]["box"]
            if b[0]["pos"][1] != b[1]["pos"][1]:
                raise DslError("floor needs a box of a single height (same y)", t[2])
        if node["verb"] == "layer":
            y = a["y"]
            if y < 0 or y >= sy:
                raise DslError(f"layer y={y} is outside the blueprint height {sy}", t[2])
            rows = a["rows"]["list"]
            if len(rows) != sz:
                raise DslError(f"layer needs {sz} rows (z size), got {len(rows)}", t[2])
            for r in rows:
                s = r["text"]
                if len(s) != sx:
                    raise DslError(f"layer row '{s}' must be {sx} chars (x size)", t[2])
                for ch in s:
                    if ch not in "._" and ch not in self.palette:
                        raise DslError(f"layer char '{ch}' is not a palette key (use . for air, _ to keep)", t[2])
        if node["verb"] == "wall" and a["from"]["pos"][1] != a["to"]["pos"][1]:
            raise DslError("wall: from and to must have the same y (h gives the height)", t[2])
        if node["verb"] in ("wall", "pillar") and a["h"] < 1:
            raise DslError("h must be >= 1", t[2])

    # -------- values --------
    def value(self):
        t = self.next()
        typ, v, at = t
        if typ == "STRING":
            return {"text": unquote(v, at)}
        if typ == "REF":
            kind, i = v[1], int(v[2:])
            if kind not in REF_CAPS:
                raise DslError(f"unknown reference '{v}' (refs are $b blocks, $e entities, $c chests)", at)
            limit = (self.ctx.get("refs") or {}).get(kind) if "refs" in self.ctx else REF_CAPS[kind]
            limit = limit or 0
            if i >= min(limit, REF_CAPS[kind]):
                have = f"${kind}0..${kind}{limit - 1}" if limit else f"no ${kind} refs"
                raise DslError(f"'{v}' is not on the sheet ({have})", at)
            return {"ref": kind, "i": i}
        if typ == "PLACE":
            self.check_known("places", "place", (typ, v[1:], at), shown=v)
            return {"place": v[1:]}
        if typ == "ENTITY":
            body = v[1:]
            kind, _, ref = body.partition(".")
            if kind != "player" and kind not in SETS["entity"]:
                raise unknown("entity", kind, SETS["entity"] | {"player"}, at)
            if kind == "player" and not ref:
                raise DslError("#player needs a name: #player.Name", at)
            if kind == "player" and "players" in self.ctx and ref not in self.ctx["players"]:
                raise unknown("player", ref, self.ctx["players"], at)
            return {"entity": kind, "ref": ref} if ref else {"entity": kind}
        if typ == "INT":
            return int(v)
        if typ == "FLOAT":
            return float(v)
        if typ == "DUR":
            return {"dur": int(v[:-1]) * DUR_MULT[v[-1]]}
        if typ == "TAG":
            return {"tag": v[4:]}
        if typ == "NAME":
            return {"name": v}
        if typ == "P" and v == "(":
            if self.is_p("("):
                p1 = self.pos_after_open(self.next())
                self.expect_p(",")
                p2 = self.pos_after_open(self.expect_p("("))
                self.expect_p(")")
                return {"box": [p1, p2]}
            return self.pos_after_open(t)
        if typ == "P" and v == "[":
            items = [self.value()]
            while self.is_p(","):
                self.next()
                items.append(self.value())
            self.expect_p("]")
            return {"list": items}
        raise DslError(f"expected a value but got '{v or 'end'}'", at)

    def pos_after_open(self, t):
        cs = []
        for k in range(3):
            if k:
                self.expect_p(",")
            ct = self.next()
            if ct[0] == "INT":
                cs.append(int(ct[1]))
            elif ct[0] == "REL":
                cs.append(ct[1])
            else:
                raise DslError(f"expected a coordinate (integer or ~) but got '{ct[1] or 'end'}'", ct[2])
        self.expect_p(")")
        return {"pos": cs}

    def check_known(self, key, kind, t, shown=None):
        if key in self.ctx and t[1] not in self.ctx[key]:
            s = suggest(t[1], self.ctx[key])
            hint = f" (known: {', '.join(s)})" if s else (f" (known: {', '.join(list(self.ctx[key])[:5])})" if self.ctx[key] else f" (no {key} yet)")
            raise DslError(f"unknown {kind} '{shown or t[1]}'{hint}", t[2])

    def typed(self, typ, verb, argname):
        t = self.peek()
        at = t[2]
        if typ == "stmt":
            return self.stmt("act")
        if typ == "cond":
            return self.cond()
        if isinstance(typ, dict):
            nt = self.next()
            if nt[0] != "NAME" or nt[1] not in typ["enum"]:
                raise DslError(f"{argname} must be one of: {', '.join(typ['enum'])}", at)
            return {"name": nt[1]}
        val = self.value()
        bad = lambda: DslError(f"{verb} <{argname}> must be {typ} ({CATALOG['types'][typ]}), got '{t[1]}'", at)

        def is_name(x):
            return isinstance(x, dict) and "name" in x and len(x) == 1

        def check_item(x):
            if is_name(x):
                if x["name"] not in SETS["item"]:
                    raise unknown("item", x["name"], SETS["item"], at)
                return True
            if isinstance(x, dict) and "tag" in x:
                if x["tag"] not in SETS["item_tag"]:
                    raise unknown("item tag", x["tag"], SETS["item_tag"], at)
                return True
            return False

        def check_block(x):
            if is_name(x):
                if x["name"] not in SETS["block"]:
                    raise unknown("block", x["name"], SETS["block"], at)
                return True
            if isinstance(x, dict) and "tag" in x:
                if x["tag"] not in SETS["block_tag"]:
                    raise unknown("block tag", x["tag"], SETS["block_tag"], at)
                return True
            return False

        def is_ref(x, kinds):
            return isinstance(x, dict) and "ref" in x and "i" in x and x["ref"] in kinds

        def is_entity(x):
            return isinstance(x, dict) and "entity" in x

        if typ == "item":
            if check_item(val):
                return val
        elif typ == "block":
            if check_block(val):
                return val
        elif typ == "blockref":
            if is_ref(val, "b") or check_block(val):
                return val
        elif typ == "pblock":
            if is_name(val) and self.palette is not None and val["name"] in self.palette:
                return val
            if check_block(val):
                return val
        elif typ == "mob":
            if is_name(val):
                if val["name"] not in SETS["mob"]:
                    raise unknown("mob", val["name"], SETS["mob"], at)
                return val
            if is_entity(val) or is_ref(val, "e"):
                return val
        elif typ == "entity":
            if is_entity(val) or is_ref(val, "e"):
                return val
        elif typ == "chest":
            if is_ref(val, "cb") or (isinstance(val, dict) and ("place" in val or "pos" in val)):
                return val
        elif typ == "target":
            if isinstance(val, dict) and ("pos" in val or "place" in val or "entity" in val or "ref" in val):
                return val
            if is_name(val):
                n = val["name"]
                if n in SETS["block"] or n in SETS["item"] or n in SETS["mob"] or n in SPOTS:
                    return val
                raise unknown("target", n, SETS["block"] | SETS["item"] | SETS["mob"] | set(SPOTS), at)
            if isinstance(val, dict) and "tag" in val:
                if val["tag"] in SETS["block_tag"] or val["tag"] in SETS["item_tag"]:
                    return val
                raise unknown("tag", val["tag"], SETS["block_tag"] | SETS["item_tag"], at)
        elif typ == "pos":
            if isinstance(val, dict) and "pos" in val:
                return val
        elif typ == "box":
            if isinstance(val, dict) and "box" in val:
                return val
        elif typ == "posset":
            if isinstance(val, dict) and ("pos" in val or "box" in val or is_ref(val, "b")):
                return val
            if is_name(val) and val["name"] in SPOTS:
                return val
            if isinstance(val, dict) and "list" in val and all(isinstance(x, dict) and "pos" in x for x in val["list"]):
                return val
        elif typ == "dir":
            if is_name(val) and val["name"] in DIRS:
                return val
        elif typ == "axis":
            if is_name(val) and val["name"] in ("x", "z"):
                return val
        elif typ == "roofstyle":
            if is_name(val) and val["name"] in ("flat", "gable", "hip"):
                return val
        elif typ == "int":
            if isinstance(val, int):
                return val
        elif typ == "num":
            if isinstance(val, (int, float)):
                return val
        elif typ == "duration":
            if isinstance(val, dict) and "dur" in val:
                return val
        elif typ == "text":
            if isinstance(val, dict) and "text" in val:
                return val
        elif typ == "query":
            if isinstance(val, dict) and ("text" in val or is_name(val)):
                return val
        elif typ == "name":
            if is_name(val):
                return val
        elif typ == "plan":
            if is_name(val):
                self.check_known("blueprints", "blueprint", (None, val["name"], at))
                return val
        elif typ == "prefer":
            if is_name(val) and (val["name"] == "unexplored" or val["name"] in SETS["biome"] or val["name"] in SETS["block"]):
                return val
            if isinstance(val, dict) and "tag" in val and val["tag"] in SETS["block_tag"]:
                return val
            if is_name(val):
                raise unknown("biome or block", val["name"], SETS["biome"] | SETS["block"] | {"unexplored"}, at)
        elif typ == "item_list":
            if isinstance(val, dict) and "list" in val:
                for x in val["list"]:
                    if not check_item(x):
                        raise bad()
                return val
            if check_item(val):
                return val
        elif typ == "rows":
            if isinstance(val, dict) and "list" in val and all(isinstance(x, dict) and "text" in x for x in val["list"]):
                return val
        else:
            raise DslError(f"internal: unknown type {typ}", at)
        raise bad()

    # -------- conditions --------
    def cond(self):
        parts = [self.cond_and()]
        while self.is_p("|"):
            self.next()
            parts.append(self.cond_and())
        return parts[0] if len(parts) == 1 else {"or": parts}

    def cond_and(self):
        parts = [self.cond_unary()]
        while self.is_p("&"):
            self.next()
            parts.append(self.cond_unary())
        return parts[0] if len(parts) == 1 else {"and": parts}

    def cond_unary(self):
        t = self.peek()
        if self.is_p("!"):
            self.next()
            return {"not": self.cond_unary()}
        if self.is_p("("):
            self.next()
            c = self.cond()
            self.expect_p(")")
            return c
        if t[0] != "NAME":
            raise DslError(f"expected a condition but got '{t[1] or 'end'}'", t[2])
        self.next()
        n = t[1]
        if n in FLAGS:
            return {"flag": n}
        if n in METRICS:
            node = {"metric": n}
        elif n in ARG_METRICS:
            self.expect_p("(")
            node = {"metric": n, "arg": self.typed(ARG_METRICS[n], n, "arg")}
            self.expect_p(")")
        else:
            raise unknown("condition", n, FLAGS + METRICS + list(ARG_METRICS), t[2])
        ct = self.next()
        if ct[0] != "P" or ct[1] not in CMPS:
            raise DslError(f"expected a comparison (< <= > >= == !=) after '{n}' but got '{ct[1] or 'end'}'", ct[2])
        node["cmp"] = ct[1]
        rel = False
        vt = self.next()
        if vt[0] == "P" and vt[1] == "+":
            rel = True
            vt = self.next()
            if vt[0] not in ("INT", "FLOAT") or vt[1].startswith("-"):
                raise DslError(f"expected a number after '+' but got '{vt[1] or 'end'}'", vt[2])
        if vt[0] == "REL":
            rel = True
            if vt[1] == "~":
                raise DslError("'~' needs a number here (~-4 = at most 4 less than at the start)", vt[2])
            num = int(vt[1][1:])
        elif vt[0] == "INT":
            num = int(vt[1])
        elif vt[0] == "FLOAT":
            num = float(vt[1])
        else:
            raise DslError(f"expected a number after '{ct[1]}' but got '{vt[1] or 'end'}'", vt[2])
        node["value"] = num
        if rel:
            node["rel"] = True
        return node

    def expectation(self):
        conds = [self.cond()]
        while self.is_p(","):
            self.next()
            conds.append(self.cond())
        t = self.next()
        if t[0] != "NAME" or t[1] != "in":
            raise DslError(f"expected ', <condition>' or 'in <duration>' but got '{t[1] or 'end'}'", t[2])
        d = self.expect_type("DUR", "a duration (30s, 2m)")
        return {"conds": conds, "within": int(d[1][:-1]) * DUR_MULT[d[1][-1]]}


# ---------------- entry points ----------------
def _run(fn, src, ctx):
    try:
        p = Parser(src, ctx)
        ast = fn(p)
        p.done()
        return {"ok": True, "ast": ast}
    except DslError as e:
        return {"ok": False, "error": e.msg, "at": e.at}


def parse_stmt(src, ctx=None, seg="act"):
    return _run(lambda p: p.stmt(seg), src, ctx)


def parse_cond(src, ctx=None):
    return _run(lambda p: p.cond(), src, ctx)


def parse_expect(src, ctx=None):
    return _run(lambda p: p.expectation(), src, ctx)


def _act(p):
    stmt = p.stmt("act")
    t = p.peek()
    if t[0] != "EXPECT":
        if t[0] == "EOF":
            raise DslError("missing 'expect: <cond>, ... in <duration>' (every <act> needs one)", t[2])
        raise DslError(f"unexpected '{t[1]}' (statements end before 'expect:')", t[2])
    p.next()
    return {"seg": "act", "stmt": stmt, "expect": p.expectation()}


SEG_RE = re.compile(r"^(<think>|<act>|<q>|<meta>|<say>|<say @([A-Za-z0-9_]{1,16})>|<eot>)(.*)$", re.S)


def parse_segment(line, ctx=None):
    line = line.rstrip("\r\n")
    m = SEG_RE.match(line)
    if not m:
        return {"ok": False, "error": "a line must start with <think>, <act>, <q>, <meta>, <say> or <eot>", "at": 0}
    tag, who, rest = m.group(1), m.group(2), m.group(3)
    off = len(tag)
    if tag == "<eot>":
        if rest.strip():
            return {"ok": False, "error": "nothing may follow <eot>", "at": off}
        return {"ok": True, "ast": {"seg": "eot"}}
    if tag == "<think>" or tag.startswith("<say"):
        text = rest.strip()
        if not text:
            return {"ok": False, "error": f"{tag} needs text", "at": off}
        if tag == "<think>":
            return {"ok": True, "ast": {"seg": "think", "text": text}}
        if who and "players" in ctx_or_empty(ctx) and who not in ctx["players"]:
            return {"ok": False, "error": f"unknown player '{who}'", "at": 5}
        ast = {"seg": "say", "text": text}
        if who:
            ast["to"] = who
        return {"ok": True, "ast": ast}
    if tag == "<act>":
        r = _run(_act, rest, ctx)
    elif tag == "<q>":
        r = _run(lambda p: {"seg": "q", "stmt": p.call("q")}, rest, ctx)
    else:
        r = _run(lambda p: {"seg": "meta", "stmt": p.stmt("meta")}, rest, ctx)
    if not r["ok"]:
        r["at"] += off
    return r


def ctx_or_empty(ctx):
    return ctx or {}


def apply_meta(ctx, stmt):
    """Update a validation context with what a <meta> statement defines (blueprint, mark, save_routine)."""
    if stmt.get("op") == "blueprint":
        ctx.setdefault("blueprints", [])
        if stmt["name"] not in ctx["blueprints"]:
            ctx["blueprints"] = list(ctx["blueprints"]) + [stmt["name"]]
    elif stmt.get("verb") in ("mark", "save_routine"):
        key = "places" if stmt["verb"] == "mark" else "routines"
        name = stmt["args"]["name"]["name"]
        if key in ctx and name not in ctx[key]:
            ctx[key] = list(ctx[key]) + [name]


TURN_ORDER = {"think": 0, "meta": 1, "say": 1, "act": 2, "q": 2, "eot": 3}


def parse_turn(text, ctx=None):
    """A model turn: think{0,2} (meta|say){0,4} (act|q)? eot. Lines are segments."""
    ctx = json.loads(json.dumps(ctx or {}))
    out = []
    counts = {"think": 0, "ms": 0, "aq": 0}
    stage = 0
    lines = [ln for ln in text.split("\n") if ln.strip()]
    for li, ln in enumerate(lines):
        r = parse_segment(ln, ctx)
        if not r["ok"]:
            r["line"] = li
            return r
        seg = r["ast"]["seg"]
        st = TURN_ORDER[seg]
        if st < stage:
            return {"ok": False, "error": f"<{seg}> cannot come after <{out[-1]['seg']}> (order: think, meta/say, act/q, eot)", "at": 0, "line": li}
        stage = st
        if seg == "think":
            counts["think"] += 1
            if counts["think"] > 2:
                return {"ok": False, "error": "at most 2 <think> lines", "at": 0, "line": li}
        elif seg in ("meta", "say"):
            counts["ms"] += 1
            if counts["ms"] > 4:
                return {"ok": False, "error": "at most 4 <meta>/<say> lines", "at": 0, "line": li}
            if seg == "meta":
                apply_meta(ctx, r["ast"]["stmt"])
        elif seg in ("act", "q"):
            counts["aq"] += 1
            if counts["aq"] > 1:
                return {"ok": False, "error": "one <act> or <q> per turn", "at": 0, "line": li}
        out.append(r["ast"])
        if seg == "eot":
            if li != len(lines) - 1:
                return {"ok": False, "error": "nothing may follow <eot>", "at": 0, "line": li + 1}
            return {"ok": True, "ast": out}
    return {"ok": False, "error": "a turn must end with <eot>", "at": 0, "line": len(lines)}


if __name__ == "__main__":
    # JSONL in/out: {"kind":"stmt|cond|expect|segment|turn","src":...,"ctx":{...}?}
    import sys
    fns = {"stmt": parse_stmt, "cond": parse_cond, "expect": parse_expect, "segment": parse_segment, "turn": parse_turn}
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        print(json.dumps(fns[req.get("kind", "stmt")](req["src"], req.get("ctx")), ensure_ascii=False), flush=True)
