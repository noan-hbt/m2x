"""Tiny GBNF recognizer (the subset gbnf.py writes) to test grammars without llama.cpp.
accepts(grammar_text, s) -> bool.  Supports: literals, [classes] with ^ and ranges, ( | ), ?, *, +, {m,n}, rules.
"""
import functools
import json
import re
import sys

sys.setrecursionlimit(20000)


def _parse_grammar(text):
    rules = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        name, _, body = line.partition(" ::= ")
        rules[name.strip()] = _Expr(body).parse()
    return rules


class _Expr:
    def __init__(self, s):
        self.s = s
        self.i = 0

    def ws(self):
        while self.i < len(self.s) and self.s[self.i] == " ":
            self.i += 1

    def parse(self):
        e = self.alt()
        self.ws()
        assert self.i == len(self.s), f"trailing: {self.s[self.i:]!r}"
        return e

    def alt(self):
        opts = [self.seq()]
        self.ws()
        while self.i < len(self.s) and self.s[self.i] == "|":
            self.i += 1
            opts.append(self.seq())
            self.ws()
        return ("alt", opts) if len(opts) > 1 else opts[0]

    def seq(self):
        items = []
        while True:
            self.ws()
            if self.i >= len(self.s) or self.s[self.i] in "|)":
                break
            items.append(self.postfix(self.atom()))
        return ("seq", items)

    def atom(self):
        c = self.s[self.i]
        if c == '"':
            m = re.compile(r'"(?:[^"\\]|\\.)*"').match(self.s, self.i)
            self.i = m.end()
            return ("lit", json.loads(m.group(0)))
        if c == "[":
            j = self.i + 1
            while self.s[j] != "]" or self.s[j - 1] == "\\" and self.s[j - 2] != "\\":
                j += 1
            body = self.s[self.i + 1:j]
            self.i = j + 1
            neg = body.startswith("^")
            if neg:
                body = body[1:]
            chars = json.loads('"' + body.replace('"', '\\"').replace('\\\\"', '\\"') + '"') if "\\" in body else body
            ranges = []
            k = 0
            while k < len(chars):
                if k + 2 < len(chars) and chars[k + 1] == "-":
                    ranges.append((chars[k], chars[k + 2]))
                    k += 3
                else:
                    ranges.append((chars[k], chars[k]))
                    k += 1
            return ("cls", neg, tuple(ranges))
        if c == "(":
            self.i += 1
            e = self.alt()
            self.ws()
            assert self.s[self.i] == ")"
            self.i += 1
            return e
        m = re.compile(r"[a-zA-Z0-9-]+").match(self.s, self.i)
        assert m, f"bad atom at {self.s[self.i:self.i + 20]!r}"
        self.i = m.end()
        return ("ref", m.group(0))

    def postfix(self, a):
        if self.i < len(self.s):
            c = self.s[self.i]
            if c in "?*+":
                self.i += 1
                return ("rep", a, {"?": (0, 1), "*": (0, None), "+": (1, None)}[c])
            if c == "{":
                j = self.s.index("}", self.i)
                lo, _, hi = self.s[self.i + 1:j].partition(",")
                self.i = j + 1
                lo = int(lo)
                hi = lo if not _ else (int(hi) if hi else None)
                return ("rep", a, (lo, hi))
        return a


def accepts(grammar_text, s, root="root"):
    rules = _parse_grammar(grammar_text)

    @functools.lru_cache(maxsize=None)
    def rule_ends(name, pos):
        return frozenset(ends(rules[name], pos))

    def ends(e, pos):
        k = e[0]
        if k == "lit":
            return {pos + len(e[1])} if s.startswith(e[1], pos) else set()
        if k == "cls":
            if pos >= len(s):
                return set()
            ch = s[pos]
            hit = any(a <= ch <= b for a, b in e[2])
            return {pos + 1} if hit != e[1] else set()
        if k == "ref":
            return rule_ends(e[1], pos)
        if k == "alt":
            out = set()
            for o in e[1]:
                out |= ends(o, pos)
            return out
        if k == "seq":
            cur = {pos}
            for it in e[1]:
                nxt = set()
                for p in cur:
                    nxt |= ends(it, p)
                cur = nxt
                if not cur:
                    break
            return cur
        if k == "rep":
            lo, hi = e[2]
            out = {pos} if lo == 0 else set()
            cur = {pos}
            n = 0
            while cur and (hi is None or n < hi):
                nxt = set()
                for p in cur:
                    nxt |= {q for q in ends(e[1], p) if q != p}
                n += 1
                if n >= lo:
                    out |= nxt
                cur = nxt
            return out
        raise ValueError(k)

    return len(s) in ends(("ref", root), 0)
