"""Brains for the M2X bench: something that reads the stream and writes one turn.

    b = make_brain("k2")              # K2-Horizon-4B via llama-server :8090 (prompted baseline, typed GBNF)
    b = make_brain("k2:nogbnf")       # same, free text (format errors count)
    b = make_brain("m2x")             # SFT model (base GGUF + LoRA) via llama-server :8090, raw stream, typed GBNF
    b = make_brain("ref")            # scripted reference solutions (checks that scenarios are solvable)
    t = b.turn(stream_lines, ctx, mode="any")   # -> Turn(text, ms, tokens, prompt_tokens)

A brain only sees the stream (list of lines) and the validation context (refs on the sheet, players, places).
M2X will plug in here with its raw stream (no system prompt), K2 gets prompt.SYSTEM.
"""
import json
import os
import sys
import time
import urllib.request
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "dsl"))
import gbnf  # noqa: E402
from prompt import SYSTEM, user_message  # noqa: E402

LLAMA_URL = os.environ.get("M2X_LLAMA_URL", "http://127.0.0.1:8090")


@dataclass
class Turn:
    text: str
    ms: float
    tokens: int = 0
    prompt_tokens: int = 0


class Brain:
    name = "brain"

    def reset(self):
        pass

    def turn(self, stream, ctx, mode="any", scenario=None):
        raise NotImplementedError


class LlamaBrain(Brain):
    """Prompted baseline through llama-server's OpenAI-compatible API (greedy, deterministic)."""

    def __init__(self, name="k2", url=LLAMA_URL, grammar=True, max_tokens=1024, system=SYSTEM):
        self.name, self.url, self.grammar, self.max_tokens, self.system = name, url, grammar, max_tokens, system
        self._gcache = {}

    def _grammar(self, ctx, mode):
        key = json.dumps([ctx, mode], sort_keys=True)
        if key not in self._gcache:
            self._gcache[key] = gbnf.turn_grammar(ctx, mode=mode)
        return self._gcache[key]

    def chat(self, messages, max_tokens=None, grammar=None, temperature=0.0):
        body = {"messages": messages, "max_tokens": max_tokens or self.max_tokens, "temperature": temperature,
                "top_k": 1, "seed": 0, "cache_prompt": True}
        if grammar:
            body["grammar"] = grammar
        req = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"content-type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=600) as r:
            j = json.load(r)
        ms = (time.perf_counter() - t0) * 1000
        text = (j["choices"][0]["message"].get("content") or "").strip()
        u = j.get("usage", {})
        return Turn(text, ms, u.get("completion_tokens", 0), u.get("prompt_tokens", 0))

    def turn(self, stream, ctx, mode="any", scenario=None):
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": user_message(stream)}]
        return self.chat(msgs, grammar=self._grammar(ctx, mode) if self.grammar else None)


class M2XBrain(LlamaBrain):
    """SFT model through llama-server's raw /completion: the stream as-is (no system prompt, no chat template),
    exactly the text layout seen in training (BOS + lines joined by '\\n'). Greedy, optional typed GBNF.
    `chat()` (general suite) still goes through the chat template, like K2."""

    def turn(self, stream, ctx, mode="any", scenario=None):
        temp = getattr(self, "temp", 0.0)      # live play may sample (greedy: same stream -> same loop)
        body = {"prompt": "\n".join(stream) + "\n", "n_predict": self.max_tokens, "temperature": temp,
                "top_k": 1 if temp <= 0 else 40, "seed": 0 if temp <= 0 else -1, "cache_prompt": True,
                "stop": ["<eot>"]}
        if self.grammar:
            body["grammar"] = self._grammar(ctx, mode)
        req = urllib.request.Request(self.url + "/completion", json.dumps(body).encode(),
                                     {"content-type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=600) as r:
            j = json.load(r)
        ms = (time.perf_counter() - t0) * 1000
        text = j.get("content") or ""
        if j.get("stop_type") == "word" or j.get("stopping_word") == "<eot>":
            text = text.rstrip("\n") + "\n<eot>"
        return Turn(text.strip(), ms, j.get("tokens_predicted", 0), j.get("tokens_evaluated", 0))


class RefBrain(Brain):
    """Plays the scenario's reference turns in order (scenario['ref']), then yields. Wall time is not measured."""
    name = "ref"

    def __init__(self):
        self.i = {}

    def reset(self):
        self.i = {}

    def turn(self, stream, ctx, mode="any", scenario=None):
        refs = (scenario or {}).get("ref") or []
        k = id(scenario)
        i = self.i.get(k, 0)
        self.i[k] = i + 1
        if i >= len(refs):
            return Turn("<eot>", 0.0)
        t = refs[i]
        return Turn(t if t.rstrip().endswith("<eot>") else t + "\n<eot>", 0.0)


def make_brain(spec, max_tokens=1024):
    name, _, opt = spec.partition(":")
    if name == "ref":
        return RefBrain()
    if name in ("k2", "llama"):
        return LlamaBrain(name=spec, grammar=(opt != "nogbnf"), max_tokens=max_tokens)
    if name == "m2x":
        return M2XBrain(name=spec, grammar=(opt != "nogbnf"), max_tokens=max_tokens)
    raise ValueError(f"unknown brain {spec}")
