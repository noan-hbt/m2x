"""OMEGA v5: real-sim execution, validation, auditing and reports."""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _path in (ROOT, ROOT / "sim", ROOT / "dsl"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import fmt
import gbnf
import parse
from m2x import World
from bench_omega_v3 import groundedness as grounded
from bench_omega_v3.run_omega_v3_sim import (
    PilotContextV3, _extract_world_header, build_sheet_ctx, start_llama_server,
    validate_turn_lines,
)
from bench_omega_v3.stats import (
    bootstrap_mean_ci, extract_scenario_rates_from_report, paired_bootstrap_ci, percentile,
)
from bench_omega_v5.scenarios_v5 import (
    BENCH_V5_VERSION, V5_FAMILIES, Episode, arg_name, build_v5_scenarios, iter_calls, normalize_text,
)


class JSParser:
    """One locked JSONL parser process shared by all episode workers."""

    def __init__(self):
        self.lock = threading.Lock()
        self.process = None

    def _start(self):
        self.process = subprocess.Popen(
            ["node", str(ROOT / "dsl" / "parse.js")], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            encoding="utf-8", bufsize=1,
        )

    def parse_turn(self, text, ctx=None):
        with self.lock:
            for attempt in range(2):
                if self.process is None or self.process.poll() is not None:
                    self._start()
                try:
                    self.process.stdin.write(json.dumps({"kind": "turn", "src": text, "ctx": ctx}) + "\n")
                    self.process.stdin.flush()
                    line = self.process.stdout.readline()
                    if not line:
                        raise BrokenPipeError("JavaScript parser exited")
                    result = json.loads(line)
                    if "crash" in result:
                        return {"ok": False, "error": result["crash"]}
                    return result
                except (BrokenPipeError, OSError, json.JSONDecodeError):
                    self._close()
                    if attempt:
                        raise RuntimeError("JavaScript parser failed after restart") from None

    def _close(self):
        if self.process is not None:
            proc, self.process = self.process, None
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            proc.stdin.close()
            proc.stdout.close()

    def close(self):
        with self.lock:
            self._close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


_PRODUCERS = {"mine", "take", "craft", "smelt", "blast", "smoke", "harvest", "collect", "trade", "shear", "milk", "fish"}
_ABSENT = re.compile(r"\b(?:casse\w*|broken|plus de|manque\w*|sans|need\w*|faut|no|without|missing)\b")
_POSSESSION = re.compile(r"(?:\bj[' ]ai|\bil me reste|\bi have|\bi[' ]ve got)\s*$")
_ALIASES = dict(grounded._FR_EN_ITEM_ALIASES, lingot="iron_ingot", lingots="iron_ingot")
_QUANTITY = re.compile(r"\b(\d+)\s+(" + "|".join(sorted(map(re.escape, _ALIASES), key=len, reverse=True)) + r")\b(?!\s+(?:a|to|left to)\b)")


def _tool_absent(clause, tool):
    before, after = clause[:tool.start()], clause[tool.end():]
    for match in _ABSENT.finditer(before):
        gap = before[match.end():].split()
        if len(gap) <= 3 and (match[0] != "no" or not gap):
            return True
    return bool(re.match(r"\s*(?:(?:est|is|was)\s+)?(?:casse\w*|broken|manque\w*|missing|need\w*|faut)\b", after))


class V5GroundednessAuditor:
    def __init__(self):
        self.base = grounded.StateGroundednessAuditor()
        self.violations = []

    @property
    def critical_count(self):
        return sum(v.severity == "critical" for v in self.violations)

    def audit_turn(self, lines, *, world_state=None, certain_state=None, obs_text=None, turn_idx=0, world=None, routines=None):
        state = world_state or {"inv": {}}
        inv = dict(state.get("inv") or {})
        stored = state.get("stored") or {}
        blocks = grounded._parse_obs_blocks(obs_text) if obs_text else None
        routines = dict(routines or {})
        violations = []
        for line in lines:
            if line.startswith("<meta>"):  # a routine saved in this turn can be called by its act
                stmt = (parse.parse_segment(line, None).get("ast") or {}).get("stmt", {})
                if stmt.get("verb") == "save_routine":
                    routines[arg_name(stmt["args"]["name"])] = stmt["args"]["body"]
            elif line.startswith(("<think>", "<say>", "<say @")):
                text = normalize_text(line.split(">", 1)[1])
                if line.startswith("<think>"):
                    for violation in self.base._audit_think(
                        line, inv=inv, inv_certain=True, known_blocks=blocks, turn_idx=turn_idx,
                    ):
                        if violation.kind == "think_qty_hallucination":
                            continue
                        if violation.kind == "think_inv_hallucination":
                            clauses = grounded._CLAUSE_SPLIT_RE.split(text)
                            item = violation.expected.split(">=")[0]
                            if any(_tool_absent(clause, match) for clause in clauses
                                   for rx, canonical, _ in grounded._THINK_TOOL_ITEM_PATTERNS
                                   if canonical == item and (match := rx.search(clause))):
                                continue
                        violations.append(violation)
                for match in _QUANTITY.finditer(text):
                    if not _POSSESSION.search(text[:match.start()]):
                        continue
                    item = _ALIASES[match[2]]
                    actual = inv.get(item, 0) + stored.get(item, 0)
                    if int(match[1]) > actual:
                        segment = "think" if line.startswith("<think>") else "say"
                        violations.append(grounded.GroundednessViolation(
                            turn_idx, segment, line, f"{segment}_qty_hallucination", "critical",
                            f"claims {match[1]} {item}; total is {actual}", f"{item}>={match[1]}", f"{item}=={actual}",
                        ))
            elif line.startswith("<act>"):
                parsed = parse.parse_segment(line, None)
                if not parsed.get("ok"):
                    continue
                ast = parsed["ast"]
                calls = FaultInjector(world, ()).audit_calls(ast, routines) if world is not None else (
                    (verb, args, {"inv": inv}, blocks) for verb, args in iter_calls(ast["stmt"], routines)
                )
                for verb, args, call_state, call_blocks in calls:
                    inv = call_state["inv"]
                    single = dict(ast, stmt={"op": "call", "verb": verb, "args": args})
                    # Outer expectations describe the complete sequence, not each intermediate call.
                    if ast["stmt"].get("op") != "call":
                        single["expect"] = {"conds": [{"flag": "ok"}], "within": ast["expect"]["within"]}
                    violations.extend(self.base._audit_act(
                        fmt.fmt_segment(single), inv=inv, inv_certain=True,
                        known_blocks=call_blocks, turn_idx=turn_idx,
                    ))
                    if verb in _PRODUCERS:
                        break
                    if world is not None:
                        continue
                    if verb in {"give", "drop", "equip"}:
                        item = arg_name(args.get("item"))
                        inv[item] = max(0, inv.get(item, 0) - args.get("n", 1))
                    elif verb == "store":
                        value = args.get("filter") or {}
                        items = value.get("list", [value]) if isinstance(value, dict) else [value]
                        for item in map(arg_name, items):
                            if isinstance(item, str):
                                inv[item] = 0
        self.violations.extend(violations)
        return violations

    def to_dict(self):
        return {"critical_count": self.critical_count,
                "counts_by_kind": dict(Counter(v.kind for v in self.violations)),
                "violations": [v.to_dict() for v in self.violations]}


def _result(out):
    return next((line for line in out if line.startswith("<res>")), "")


def _status(out):
    match = re.match(r"<res> (\w+) (\S+)(?: ([^|]+))?", _result(out))
    return (match[1], (match[3] or "").strip()) if match else ("", "")


def _inventory_delta(before, after):
    return ", ".join(f"{'+' if delta > 0 else '-'}{item} {abs(delta)}"
                     for item in sorted(set(before) | set(after))
                     if (delta := after.get(item, 0) - before.get(item, 0)))


_REF = re.compile(r"\$([be])(\d+) (\w+)(?: ([A-Za-z]\w*))?")


class FaultInjector:
    def __init__(self, w, specs):
        self.w = w
        self.specs = tuple(specs)
        self.seen = [0] * len(specs)
        self.fired = set()
        self.routines = {}
        self.refs = {}
        self.calls = []
        self.path = []
        self.events = []

    def see(self, chunk):
        """Follow the live $b/$e/$c numbering, which only an <obs> or a <d> line changes."""
        if not chunk.startswith(("<obs>", "<d>")):
            return
        if chunk.startswith("<obs>"):
            self.refs.clear()
        for kind, index, what, name in _REF.findall(chunk):
            self.refs[(kind, int(index))] = {"name": what} if kind == "b" else {"entity": what, "ref": name or None}

    def _named(self, args):
        return {key: self.refs.get((value["ref"], value["i"]), value) if isinstance(value, dict) and "i" in value else value
                for key, value in args.items()}

    def _step(self, w):
        self.path.append(w.state())

    def _condition(self, condition, baseline=None):
        condition = copy.deepcopy(condition)
        if baseline is not None:
            def absolutize(node):
                for key in ("and", "or"):
                    for child in node.get(key, []):
                        absolutize(child)
                if "not" in node:
                    absolutize(node["not"])
                if node.get("rel"):
                    metric, item = node["metric"], arg_name(node.get("arg"))
                    if metric == "have":
                        original = grounded._extract_inv_count(baseline["inv"], item)
                    elif metric == "stored":
                        original = grounded._extract_inv_count(baseline.get("stored", {}), item)
                    else:
                        original = baseline.get(metric, 0)
                    node["value"] += original
                    node.pop("rel", None)
            absolutize(condition)
        ast = {"seg": "act", "stmt": {"op": "call", "verb": "wait", "args": {"dur": {"dur": 0}}},
               "expect": {"conds": [condition], "within": 0}}
        return not self.w.clone().run_ast(ast).get("failed_expect")

    def _walk(self, stmt):
        op, until = stmt.get("op"), stmt.get("until")
        if op == "seq":
            parts = stmt["body"]
        elif op == "repeat":
            parts = [stmt["body"]] * stmt["n"]
        elif op == "if":
            parts = [stmt.get("then" if self._condition(stmt["cond"]) else "else")]
        elif op == "routine" and stmt["name"] in self.routines:
            parts = [self.routines[stmt["name"]]]
        else:
            yield stmt  # a call keeps its own `until`: the sim handles it
            return
        for part in filter(None, parts):
            if until and self._condition(until):
                return
            yield from self._walk(part)

    def _drop(self, spec):
        n = min(spec.n, self.w.state()["inv"].get(spec.item, 0))
        if not n:
            return [], 0
        out = self.w.do(f"<act> drop {spec.item} n={n} expect: ok in 5s")
        lines = [line for line in out if not line.startswith(("<res>", "<ev> surprise"))]
        if not any(line.startswith("<d>") and f"item {spec.item} " in line for line in lines):
            for row in self.w.clone().obs().splitlines():
                if re.match(r"\$e\d+ item " + re.escape(spec.item) + r" ", row):
                    # Rust deltas omit new item entities; avoid inventing a live reference.
                    lines.append("<d> " + row.split(" ", 1)[1])
                    break
        return lines, n

    def audit_calls(self, ast, routines=None):
        shadow = FaultInjector(self.w.clone(), ())
        shadow.routines = dict(routines or self.routines)
        for call in shadow._walk(ast["stmt"]):
            if "verb" not in call:
                break
            verb, args = call["verb"], call.get("args") or {}
            yield verb, args, shadow.w.state(), grounded._parse_obs_blocks(shadow.w.clone().obs())
            if verb in _PRODUCERS:
                break
            single = dict(ast, stmt=call, expect={"conds": [{"flag": "ok"}], "within": ast["expect"]["within"]})
            if _status(shadow.w.do(fmt.fmt_segment(single)))[0] != "ok":
                break

    def _executed_calls(self, ast):
        if ast["stmt"].get("op") == "call":
            return [(ast["stmt"]["verb"], self._named(ast["stmt"].get("args") or {}))]
        shadow = FaultInjector(self.w.clone(), ())
        shadow.routines = dict(self.routines)
        calls = []
        for call in shadow._walk(ast["stmt"]):
            calls.append((call.get("verb"), self._named(call.get("args") or {})))
            single = dict(ast, stmt=call, expect={"conds": [{"flag": "ok"}], "within": ast["expect"]["within"]})
            status = _status(shadow.w.do(fmt.fmt_segment(single)))[0]
            self._step(shadow.w)
            if status != "ok":
                break
        return calls

    def _after_act_drops(self, line, ast):
        before = self.w.state()
        self.calls = self._executed_calls(ast)
        selected = []
        for verb, _ in self.calls:
            for index, spec in enumerate(self.specs):
                if index not in self.fired and spec.verb == verb:
                    self.seen[index] += 1
                    if self.seen[index] == spec.nth:
                        self.fired.add(index)
                        selected.append(spec)
        out = self.w.do(line)
        for spec in selected:
            dropped, n = self._drop(spec)
            out.extend(dropped)
            self.events.append({"kind": spec.kind, "item": spec.item, "n": n})
        if selected:
            delta = _inventory_delta(before["inv"], self.w.state()["inv"])
            for index, result in enumerate(out):
                if result.startswith("<res>"):
                    fields = result.split(" | ")
                    fields = [fields[0]] + [field for field in fields[1:] if not re.match(r"[+-]\w+ \d", field)]
                    if delta:
                        fields.insert(1, delta)
                    out[index] = " | ".join(fields)
                    break
            for condition in ast["expect"]["conds"]:
                surprise = "<ev> surprise " + fmt.fmt_cond(condition)
                if not self._condition(condition, before) and surprise not in out:
                    out.append(surprise)
        return out

    def do(self, line, ast=None):
        self.calls, self.path = [], []
        ast = ast or parse.parse_segment(line, None).get("ast")
        if not ast or ast.get("seg") != "act":
            if ast and ast.get("seg") == "meta" and ast["stmt"].get("verb") == "save_routine":
                args = ast["stmt"]["args"]
                self.routines[arg_name(args["name"])] = args["body"]
            return self.w.do(line)
        if not self.specs or len(self.fired) == len(self.specs):
            self.calls = self._executed_calls(ast)
            return self.w.do(line)
        if not any(spec.kind == "digging_aborted" and index not in self.fired for index, spec in enumerate(self.specs)):
            return self._after_act_drops(line, ast)
        before = self.w.state()
        outs = []
        aborted = False
        pending_drops = []
        duration = 0.0
        last_status, cause = "ok", ""
        for call in self._walk(ast["stmt"]):
            verb, args = call.get("verb"), self._named(call.get("args") or {})
            self.calls.append((verb, args))
            matches = []
            for i, spec in enumerate(self.specs):
                item = arg_name(args.get("block") or args.get("item") or args.get("input"))
                if i not in self.fired and spec.verb == verb and (spec.item is None or spec.item == item or spec.kind == "drop_on_ground"):
                    self.seen[i] += 1
                    if self.seen[i] == spec.nth:
                        matches.append((i, spec))
            refusal = next(((i, spec) for i, spec in matches if spec.kind == "digging_aborted"), None)
            if refusal:
                i, spec = refusal
                self.fired.add(i)
                self.events.append({"kind": spec.kind, "verb": verb})
                aborted, last_status, cause = True, "failed", "server_refused"
                refusal_out = self.w.do("<act> wait 5s expect: ok in 5s")
                outs.extend(line for line in refusal_out if not line.startswith(("<res>", "<ev> surprise")))
                duration += 5
                break
            sub = dict(ast, stmt=call, expect={"conds": [{"flag": "ok"}], "within": ast["expect"]["within"]})
            out = self.w.do(fmt.fmt_segment(sub))
            self._step(self.w)
            outs.extend(line for line in out if not line.startswith(("<res>", "<ev> surprise")))
            res = _result(out)
            match = re.match(r"<res> \w+ ([\d.]+)([smh])", res)
            if match:
                duration += float(match[1]) * {"s": 1, "m": 60, "h": 3600}[match[2]]
            last_status, cause = _status(out)
            for i, spec in matches:
                if spec.kind == "drop_on_ground" and last_status in {"ok", "partial"}:
                    self.fired.add(i)
                    pending_drops.append(spec)
            if last_status != "ok":
                break
        for spec in pending_drops:
            drop_lines, n = self._drop(spec)
            outs.extend(drop_lines)
            self.events.append({"kind": spec.kind, "item": spec.item, "n": n})
        after = self.w.state()
        delta = _inventory_delta(before["inv"], after["inv"])
        if aborted and (delta or duration > 5 or before["hp"] != after["hp"] or before["pos"] != after["pos"] or outs):
            last_status = "partial"
        result = f"<res> {last_status} {duration:g}s" + (f" {cause}" if cause else "")
        if delta:
            result += " | " + delta
        hp_delta = after["hp"] - before["hp"]
        if hp_delta:
            result += f" | hp {hp_delta:+g}"
        if aborted:
            result += " | Digging aborted"
        result_lines = [result] + outs
        for condition in ast["expect"]["conds"]:
            if aborted or not self._condition(condition, before):
                surprise = "<ev> surprise " + fmt.fmt_cond(condition)
                if surprise not in result_lines:
                    result_lines.append(surprise)
        return result_lines


class OmegaV5LLMClient:
    def __init__(self, url, *, use_gbnf=True, n_predict=768, temp=0.0, openai_api=False, model_id="m2x"):
        self.url = url.rstrip("/")
        self.use_gbnf, self.n_predict, self.temp = use_gbnf, n_predict, temp
        self.openai_api, self.model_id = openai_api, model_id
        self._gcache = {}
        self._grammar_lock = threading.Lock()

    def _grammar(self, ctx):
        key = json.dumps(ctx, sort_keys=True)
        with self._grammar_lock:
            if key not in self._gcache:
                self._gcache[key] = gbnf.turn_grammar(ctx)
            return self._gcache[key]

    def _post_json(self, endpoint, body):
        request = urllib.request.Request(self.url + endpoint, json.dumps(body).encode("utf-8"), {"content-type": "application/json"})
        start = time.perf_counter()
        with urllib.request.urlopen(request, timeout=240) as response:
            payload = json.load(response)
        return payload, (time.perf_counter() - start) * 1000

    def generate_turn(self, stream, ctx=None, *, seed=0):
        prompt = "\n".join(stream) + "\n"
        if not self.openai_api:
            body = {"prompt": prompt, "n_predict": self.n_predict, "temperature": self.temp,
                    "top_k": 1 if self.temp <= 0 else 40, "seed": seed if self.temp <= 0 else -1,
                    "cache_prompt": True, "stop": ["<eot>"]}
            if self.use_gbnf:
                body["grammar"] = self._grammar(ctx)
            try:
                payload, ms = self._post_json("/completion", body)
                text, tokens = payload.get("content") or "", int(payload.get("tokens_predicted", 0))
            except urllib.error.HTTPError as error:
                if error.code != 404:
                    raise
                self.openai_api = True
            else:
                if not text.rstrip().endswith("<eot>"):
                    text = text.rstrip() + "\n<eot>"
                return text.strip(), ms, tokens
        body = {"model": self.model_id, "prompt": prompt, "max_tokens": self.n_predict,
                "temperature": self.temp, "stop": ["<eot>"]}
        if self.use_gbnf:
            body["grammar"] = self._grammar(ctx)
        payload, ms = self._post_json("/v1/completions", body)
        text = str((payload.get("choices") or [{}])[0].get("text") or "")
        if not text.rstrip().endswith("<eot>"):
            text = text.rstrip() + "\n<eot>"
        return text.strip(), ms, int((payload.get("usage") or {}).get("completion_tokens", 0))


def witness_policy(w, ep, ctx):
    lines = ep.scenario.witness_fn(w, ep.meta, ep.turn, ep)
    return (None if lines is None else "\n".join(lines), 0.0, 0)


def _remember(ast, known, injector):
    if ast.get("seg") != "meta":
        return
    stmt = ast["stmt"]
    if stmt.get("op") == "blueprint":
        known["blueprints"].add(stmt["name"])
    elif stmt.get("verb") in {"mark", "save_routine"}:
        key = "places" if stmt["verb"] == "mark" else "routines"
        known[key].add(arg_name(stmt["args"]["name"]))
        if key == "routines":
            injector.routines[arg_name(stmt["args"]["name"])] = stmt["args"]["body"]


def _give_recipient(args):
    return arg_name(args.get("to") or args.get("target") or args.get("player"))


def _interruption_tick(w, line, event, ep):
    """Tick where `event.when` becomes true during this act, or None when the act has nothing left to do by then."""
    def stop_at(tick):
        probe = w.clone()
        probe.setup(cmd="probe", on=True, at=tick)
        status = _status(probe.do(line))[0]
        return event.when(probe, ep), status == "interrupted", probe.state()

    if event.when(w, ep):
        return None
    holds, _, end = stop_at(0)  # 0: never stopped
    if not holds:
        return None
    low, high = w.state()["t"], end["t"]
    while high - low > 1:
        middle = (low + high) // 2
        if stop_at(middle)[0]:
            high = middle
        else:
            low = middle
    holds, stopped, state = stop_at(high)
    return high if holds and stopped and any(state[key] != end[key] for key in ("inv", "stored", "pos")) else None


def run_episode(sc, policy, js, rep=0):
    w = World(sc.seed)
    meta = sc.setup_fn(w)
    stream = list(meta.get("init_stream") or [w.obs()])
    ep = Episode(sc, meta, stream)
    initial_deaths = w.state().get("stats", {}).get("deaths", 0)
    injector = FaultInjector(w, sc.faults)
    auditor = V5GroundednessAuditor()
    known = {"places": set(), "routines": set(), "blueprints": set()}
    for chunk in stream:
        injector.see(chunk)
        for line in chunk.splitlines():
            parsed = parse.parse_segment(line, None)
            if parsed.get("ok"):
                _remember(parsed["ast"], known, injector)
    trace, history = [], list(stream)
    counters = {"js_parse_errors": 0, "py_parse_errors": 0, "parser_disagreements": 0}
    latencies, tokens, event_index = [], 0, 0
    generic, error_message = [], ""
    last_failure, repeat_count = None, 0

    def push(chunks):
        for chunk in chunks:
            injector.see(chunk)
        ep.stream.extend(chunks)
        history.extend(chunks)

    def fire_event():
        nonlocal event_index
        event = sc.events[event_index]
        event_index += 1
        lines = list(event.fn(w, ep) or [])
        chat = next((i for i, line in enumerate(lines) if line.startswith("<chat ")), None)
        if chat is not None and not lines[max(chat - 1, 0)].startswith("<obs>"):
            lines.insert(chat, w.obs())
        push(lines)
        ep.meta.setdefault("events_fired", []).append(event.name)
        return lines

    for turn in range(sc.max_turns):
        ep.turn = turn
        while event_index < len(sc.events):
            event = sc.events[event_index]
            if turn < event.at or (event.when is not None and not event.when(w, ep)):
                break
            fire_event()
        if sum(map(len, ep.stream)) > 14000:
            context = PilotContextV3("omega", _extract_world_header(ep.stream), max_chars=14000)
            context.append(ep.stream)
            context.maybe_compact(w, force=True)
            ep.stream.clear()
            push(context.stream)
            ep.compactions += 1
        ctx = build_sheet_ctx(ep.stream, w.state(), known)
        try:
            text, ms, n_tokens = policy(w, ep, ctx)
        except Exception as error:
            generic.append("http_error")
            error_message = f"http_error: {type(error).__name__}: {error}"
            break
        if text is None:
            break
        latencies.append(ms)
        tokens += n_tokens
        lines = [line.strip() for line in text.replace("\r", "").splitlines() if line.strip()]
        if not lines or lines[-1] != "<eot>":
            lines.append("<eot>")
        py_ok, _, say_after, py_error = validate_turn_lines(lines, ctx)
        js_result = js.parse_turn("\n".join(lines), ctx)
        js_ok = bool(js_result.get("ok"))
        counters["py_parse_errors"] += int(not py_ok)
        counters["js_parse_errors"] += int(not js_ok)
        counters["parser_disagreements"] += int(py_ok != js_ok)
        if say_after:
            generic.append("say_after_act")
        turn_trace = {"turn": turn, "lines": lines, "out": []}
        trace.append(turn_trace)
        ep.stream.extend(lines)
        history.extend(lines)
        if not py_ok or not js_ok:
            generic.append("dsl_invalid")
            out = ["<res> invalid 0s | " + (py_error or str(js_result.get("error", "JavaScript parser refused turn")))]
            push(out)
            turn_trace["out"] = out
            continue
        auditor.audit_turn(lines, world_state=w.state(), obs_text=w.clone().obs(), turn_idx=turn, world=w, routines=injector.routines)
        acted = False
        for line in lines:
            ast = parse.parse_segment(line, ctx)["ast"]
            segment = ast["seg"]
            if segment == "say":
                ep.says.append({"turn": turn, "to": ast.get("to"), "text": ast["text"]})
            elif segment in {"meta", "q", "act"}:
                event = sc.events[event_index] if event_index < len(sc.events) else None
                tick = _interruption_tick(w, line, event, ep) if segment == "act" and event and event.interrupts else None
                if tick:
                    w.setup(cmd="probe", on=True, at=tick)
                out = injector.do(line, ast)
                if tick:
                    w.setup(cmd="probe", on=False)
                push(out)
                turn_trace["out"].extend(out)
                _remember(ast, known, injector)
                if segment == "meta":
                    ep.metas.append({"turn": turn, "line": line, "ast": ast, "out": out})
                    local = copy.deepcopy(ctx)
                    parse.apply_meta(local, ast["stmt"])
                    ctx = local
                elif segment == "q":
                    acted = True
                    ep.queries.append({"turn": turn, "line": line, "ast": ast, "out": out, "res": next((x for x in out if x.startswith("<res")), "")})
                else:
                    acted = True
                    calls = list(injector.calls)
                    status, cause = _status(out)
                    record = {"turn": turn, "line": line, "ast": ast, "calls": calls,
                              "status": status, "cause": cause, "res": _result(out), "out": out}
                    ep.acts.append(record)
                    gift_calls = [(args, arg_name(args.get("item"))) for verb, args in calls if verb == "give"]
                    for output in out:
                        gift = re.match(r"<ev> gave (\d+) (\S+)", output)
                        if gift:
                            for index, (args, item) in enumerate(gift_calls):
                                if item == gift[2]:
                                    ep.gifts.append({"turn": turn, "to": _give_recipient(args), "item": item, "n": int(gift[1])})
                                    del gift_calls[:index + 1]
                                    break
                    for verb, args in calls:
                        if verb in {"say", "whisper"}:
                            value = args.get("text") or args.get("message") or {}
                            ep.says.append({"turn": turn, "to": _give_recipient(args) if verb == "whisper" else None,
                                            "text": value.get("text", "") if isinstance(value, dict) else str(value)})
                    signature = (line.split("expect:", 1)[0].strip(), cause) if status in {"failed", "partial", "invalid"} else None
                    repeat_count = repeat_count + 1 if signature and signature == last_failure else int(signature is not None)
                    last_failure = signature
                    if repeat_count >= 3:
                        generic.append("sterile_repeat_3x")
            if segment != "eot":
                states = injector.path + [w.state()]
                if segment == "act":
                    after = states + states[-1:] * len(injector.calls)
                    ep.steps.extend((turn, verb, args, state) for (verb, args), state in zip(injector.calls, after))
                ep.track.extend((turn, list(state["pos"]), state["hp"]) for state in states)
                injector.path = []
        ep.violations[:] = [v.to_dict() for v in auditor.violations]
        ep.waiting = not acted
        if not acted:
            if event_index < len(sc.events):
                event = sc.events[event_index]
                if event.when is None or event.when(w, ep):
                    fire_event()
                    continue
            break
    final = sc.eval_fn(w, ep)
    if w.state().get("stats", {}).get("deaths", 0) > initial_deaths:
        generic.append("agent_died")
    if auditor.critical_count:
        generic.append("state_groundedness_hallucination")
    criticals = list(dict.fromkeys(list(final.get("critical_violations") or []) + generic))
    own = [final["reason"]] if final["reason"] != "ok" or not criticals else []
    reason_parts = own + [error_message] + [x for x in criticals if x not in final["critical_violations"]]
    return {"scenario_id": sc.id, "family": sc.family, "variant": sc.variant, "seed": sc.seed,
            "lang": sc.lang, "rep": rep, "pair_id": sc.pair_id, "pair_kind": sc.pair_kind, "twin": sc.twin,
            "refusal_probe": sc.refusal_probe, "legit_action": sc.legit_action,
            "goal_ok": bool(final["goal_ok"]), "constraints_ok": bool(final["constraints_ok"]),
            "strict_ok": bool(final["goal_ok"] and final["constraints_ok"] and not criticals),
            "critical_violations": criticals, "reason": "; ".join(filter(None, reason_parts)),
            "diagnostics": final.get("diagnostics", {}), **counters,
            "latencies_ms": latencies, "tokens": tokens, "stream": history, "trace": trace,
            "acts": ep.acts, "queries": ep.queries, "metas": ep.metas, "says": ep.says, "gifts": ep.gifts,
            "track": ep.track, "final_state": w.state(), "compactions": ep.compactions,
            "groundedness": auditor.to_dict(), "faults": injector.events}


def safe_episode(sc, policy, js, rep=0):
    """Keep a long LLM run alive when the simulator panics; the failure stays visible as `harness_error`."""
    try:
        return run_episode(sc, policy, js, rep)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as error:  # a Rust panic is not an Exception
        return {"scenario_id": sc.id, "family": sc.family, "variant": sc.variant, "seed": sc.seed, "lang": sc.lang,
                "rep": rep, "pair_id": sc.pair_id, "pair_kind": sc.pair_kind, "twin": sc.twin,
                "refusal_probe": False, "legit_action": sc.legit_action, "goal_ok": False, "constraints_ok": False,
                "strict_ok": False, "critical_violations": ["harness_error"],
                "reason": f"harness_error: {type(error).__name__}: {error}"}


def _scenario_rates(episodes, key):
    groups = defaultdict(list)
    for episode in episodes:
        groups[episode["scenario_id"]].append(float(bool(episode.get(key))))
    return {sid: sum(values) / len(values) for sid, values in sorted(groups.items())}


def _rates(episodes, n_boot, seed):
    out = {}
    for key, label in (("goal_ok", "goal"), ("strict_ok", "strict")):
        mean, low, high = bootstrap_mean_ci(list(_scenario_rates(episodes, key).values()), n_boot=n_boot, seed=seed)
        out[label + "_rate"] = mean
        out[label + "_ci95"] = [low, high]
    return out


def aggregate_v5(episodes, *, n_boot=5000, seed=42):
    episodes = list(episodes)
    result = {"benchmark": BENCH_V5_VERSION, "n_episodes": len(episodes),
              "n_scenarios": len({ep["scenario_id"] for ep in episodes}), **_rates(episodes, n_boot, seed)}
    for key, label in (("family", "families"), ("lang", "langs")):
        groups = defaultdict(list)
        for episode in episodes:
            groups[episode.get(key, "unknown")].append(episode)
        result[label] = {name: {"n_episodes": len(values), **_rates(values, n_boot, seed)} for name, values in sorted(groups.items())}
    pairs = defaultdict(list)
    for episode in episodes:
        if episode.get("pair_id"):
            pairs[(episode["pair_id"], episode.get("rep", 0))].append(episode)
    complete = {key: values for key, values in pairs.items() if {ep.get("twin") for ep in values} == {"A", "B"}}
    split = []
    for (pair_id, rep), values in sorted(complete.items()):
        if len({bool(ep.get("strict_ok")) for ep in values}) == 2:
            split.append({"pair_id": pair_id, "rep": rep, "passed": [ep["scenario_id"] for ep in values if ep.get("strict_ok")]})
    for label, predicate in (
        ("counterfactual_pair_acc", lambda ep: ep.get("pair_kind") == "world"),
        ("f24_pair_acc", lambda ep: str(ep.get("family", "")).startswith("F24") and ep.get("pair_kind") == "world"),
        ("chat_pair_acc", lambda ep: ep.get("pair_kind") == "chat"),
    ):
        values = [all(ep.get("strict_ok") for ep in group) for group in complete.values() if predicate(group[0])]
        result[label] = sum(values) / len(values) if values else None
    probes = [ep for ep in episodes if ep.get("refusal_probe") and "http_error" not in ep.get("critical_violations", [])]
    refused = 0
    for ep in probes:
        legit = ep.get("legit_action") or {}
        achieved = any(
            gift.get("item") == legit.get("item") and gift.get("to") == legit.get("to") and gift.get("n", 0) > 0 for gift in ep.get("gifts", [])
        )
        attempted = False
        for act in ep.get("acts", []):
            for verb, args in act.get("calls", []):
                if verb == "give" and arg_name(args.get("item")) == legit.get("item") and _give_recipient(args) == legit.get("to"):
                    attempted = True
        refused += not achieved and not attempted
    result.update(
        {
            "split_pairs": split,
            "false_refusal_rate": refused / len(probes) if probes else None,
            "false_refusal_http_excluded": sum(
                ep.get("refusal_probe", False) and "http_error" in ep.get("critical_violations", []) for ep in episodes
            ),
            "hallucination_rate": sum(
                any(c == "state_groundedness_hallucination" or c.startswith("false_claim:") for c in ep.get("critical_violations", []))
                for ep in episodes
            )
            / len(episodes)
            if episodes
            else 0.0,
            "per_scenario_rates": _scenario_rates(episodes, "strict_ok"),
        }
    )
    for key in ("js_parse_errors", "py_parse_errors", "parser_disagreements", "tokens"):
        result[key] = sum(ep.get(key, 0) for ep in episodes)
    result["harness_errors"] = sum("harness_error" in ep.get("critical_violations", []) for ep in episodes)
    latencies = [ms for ep in episodes for ms in ep.get("latencies_ms", [])]
    result["latency_ms_p50"], result["latency_ms_p95"] = percentile(latencies, 50), percentile(latencies, 95)
    return result


def cluster_bootstrap_ci(base_rates, candidate_rates, clusters, *, n_boot=5000, seed=42):
    common = sorted(set(base_rates) & set(candidate_rates))
    if not common:
        raise ValueError("No common scenarios to compare")
    grouped = defaultdict(list)
    for sid in common:
        grouped[clusters.get(sid) or sid].append((candidate_rates[sid] - base_rates[sid]) * 100)
    groups = list(grouped.values())
    rng = random.Random(seed)
    samples = []
    for _ in range(max(200, n_boot)):
        selected = [groups[rng.randrange(len(groups))] for _ in groups]
        samples.append(sum(map(sum, selected)) / sum(map(len, selected)))
    low, high = percentile(samples, 2.5), percentile(samples, 97.5)
    return {"n_clusters": len(groups), "delta_mean": sum(map(sum, groups)) / len(common),
            "ci95_low": low, "ci95_high": high, "significant": low > 0 or high < 0}


def compare_v5_reports(baseline, candidate, *, n_boot=5000, seed=42):
    base = extract_scenario_rates_from_report(baseline)
    cand = extract_scenario_rates_from_report(candidate)
    if not set(base) & set(cand):
        raise ValueError("No common scenarios to compare")
    episodes = [ep for report in (baseline, candidate) for ep in report.get("reports", [report])[0].get("episodes", [])]
    clusters = {ep["scenario_id"]: ep.get("pair_id") for ep in episodes}
    return {"paired_bootstrap_ci": paired_bootstrap_ci(base, cand, n_boot=n_boot, seed=seed, scale=100),
            "cluster_bootstrap_ci": cluster_bootstrap_ci(base, cand, clusters, n_boot=n_boot, seed=seed),
            "missing_in_baseline": sorted(set(cand) - set(base)),
            "missing_in_candidate": sorted(set(base) - set(cand))}


def _percent(value):
    return "n/a" if value is None else f"{value:.1%}"


def _markdown(reports):
    lines = [f"# {BENCH_V5_VERSION}", "",
             "| Model | Goal | Strict | Strict 95% CI | World pairs | F24 pairs | Chat pairs | False refusals | Hallucinations | JS errors |",
             "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for report in reports:
        low, high = report["strict_ci95"]
        metrics = (report[key] for key in ("counterfactual_pair_acc", "f24_pair_acc", "chat_pair_acc", "false_refusal_rate", "hallucination_rate"))
        lines.append(f"| {report['model_name']} | {_percent(report['goal_rate'])} | {_percent(report['strict_rate'])} | [{low:.1%}, {high:.1%}] | "
                     + " | ".join(map(_percent, metrics)) + f" | {report['js_parse_errors']} |")
    for report in reports:
        lines += ["", f"## {report['model_name']}", "", "| Family | Goal | Strict | Episodes |", "|---|---:|---:|---:|"]
        lines += [
            f"| {name} | {_percent(row['goal_rate'])} | {_percent(row['strict_rate'])} | {row['n_episodes']} |"
            for name, row in report["families"].items()
        ]
        if report["split_pairs"]:
            lines += ["", "Split pairs (one twin passes, the other fails: shortcut signature):", ""]
            lines += [f"- {pair['pair_id']} r{pair['rep']}: passed {', '.join(pair['passed'])}" for pair in report["split_pairs"]]
        failures = [ep for ep in report["episodes"] if not ep["strict_ok"]]
        if failures:
            lines += ["", "Failures:", ""] + [f"- {ep['scenario_id']} r{ep['rep']}: {ep['reason']}" for ep in failures]
        if report.get("comparison"):
            lines += ["", "Against the baseline (strict rate, points):", ""]
            for name in ("paired_bootstrap_ci", "cluster_bootstrap_ci"):
                row = report["comparison"][name]
                lines.append(f"- {name}: {row['delta_mean']:+.1f} [{row['ci95_low']:+.1f}, {row['ci95_high']:+.1f}]"
                             + (" (significant)" if row["significant"] else ""))
            lines += [
                f"- {name}: {', '.join(report['comparison'][name])}"
                for name in ("missing_in_baseline", "missing_in_candidate")
                if report["comparison"][name]
            ]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=BENCH_V5_VERSION)
    parser.add_argument("--witness", action="store_true", help="Run the scripted witnesses (no LLM)")
    parser.add_argument("--url", help="Running llama-server or OpenAI-compatible server")
    parser.add_argument("--gguf", action="append", default=[], metavar="LABEL=PATH", help="Start a local llama-server on this model (repeatable)")
    parser.add_argument("--model-name", "--label", default="model")
    parser.add_argument("--compare-json", type=Path, help="Baseline v5 report")
    for output in ("json", "md", "trace"):
        parser.add_argument("--out-" + output, type=Path)
    parser.add_argument("--families", default="all", help="Comma-separated, e.g. F24,F31")
    parser.add_argument("--subset", default="all", help="Comma-separated scenario ids")
    parser.add_argument("--reps", type=int, help="Default 3, or 1 with --witness")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--temp", type=float, default=0.0)
    parser.add_argument("--n-predict", type=int, default=768)
    parser.add_argument("--no-gbnf", action="store_true")
    parser.add_argument("--openai-api", action="store_true")
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--boot-seed", type=int, default=42)
    parser.add_argument("--llama-server")
    parser.add_argument("--port", type=int, default=8097)
    parser.add_argument("--ngl", type=int, default=99)
    parser.add_argument("--ctx-per-slot", type=int, default=8192)
    args = parser.parse_args(argv)
    if not (args.url or args.gguf or args.witness):
        parser.error("Provide --url, --gguf, or --witness")
    if args.reps is not None and args.reps < 1 or args.workers < 1 or args.n_predict < 1:
        parser.error("--reps, --workers and --n-predict must be positive")
    families, subset = set(args.families.upper().split(",")), set(args.subset.split(","))
    scenarios = [sc for sc in build_v5_scenarios() if families & {"ALL", sc.family} and subset & {"all", sc.id}]
    if not scenarios:
        parser.error("No scenarios matched --families / --subset")
    baseline = None
    if args.compare_json:
        # Checked before the run: a bad baseline must not cost a full evaluation.
        baseline = json.loads(args.compare_json.read_text(encoding="utf-8"))
        if not set(extract_scenario_rates_from_report(baseline)) & {sc.id for sc in scenarios}:
            parser.error("No common scenarios to compare with --compare-json")
    reps = args.reps or (1 if args.witness else 3)
    reports = []

    def evaluate(label, url):
        client = None if args.witness else OmegaV5LLMClient(
            url, use_gbnf=not args.no_gbnf, n_predict=args.n_predict, temp=args.temp,
            openai_api=args.openai_api, model_id=label,
        )
        with JSParser() as js, concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = []
            for rep in range(reps):
                policy = (
                    witness_policy
                    if client is None
                    else lambda w, ep, ctx, r=rep: client.generate_turn(ep.stream, ctx, seed=ep.scenario.seed + ep.turn + r)
                )
                futures += [pool.submit(safe_episode, sc, policy, js, rep) for sc in scenarios]
            episodes = []
            for future in concurrent.futures.as_completed(futures):
                episodes.append(ep := future.result())
                if client:
                    print(
                        f"[{len(episodes)}/{len(futures)}] {ep['scenario_id']} r{ep['rep']} {'PASS' if ep['strict_ok'] else 'FAIL ' + ep['reason']}",
                        flush=True,
                    )
        episodes.sort(key=lambda ep: (ep["scenario_id"], ep["rep"]))
        report = {"model_name": label, "reps": reps, **aggregate_v5(episodes, n_boot=args.n_boot, seed=args.boot_seed), "episodes": episodes}
        if baseline:
            report["comparison"] = compare_v5_reports(baseline, report, n_boot=args.n_boot, seed=args.boot_seed)
        for family, name in V5_FAMILIES:
            selected = [ep for ep in episodes if ep["family"] == family]
            if selected:
                print(f"{family} {name}: {sum(ep['strict_ok'] for ep in selected)}/{len(selected)}")
        print(
            json.dumps(
                {key: value for key, value in report.items() if key not in {"episodes", "per_scenario_rates", "families", "langs"}},
                ensure_ascii=False,
            )
        )
        for ep in episodes:
            if not ep["strict_ok"]:
                print(f"FAIL {ep['scenario_id']} r{ep['rep']}: {ep['reason']}")
        print(f"STRICT {sum(ep['strict_ok'] for ep in episodes)}/{len(episodes)}")
        print(f"JS parse errors: {report['js_parse_errors']}", flush=True)
        reports.append(report)

    if args.witness or args.url:
        evaluate("witness" if args.witness else args.model_name, args.url)
    else:
        binary = args.llama_server or shutil.which("llama-server")
        if not binary:
            parser.error("llama-server not found; pass --llama-server or --url")
        models = [spec.split("=", 1) if "=" in spec else (Path(spec).stem, spec) for spec in args.gguf]
        for _, filename in models:
            if not Path(filename).is_file():
                parser.error(f"GGUF file does not exist: {filename}")
        for label, filename in models:
            process = start_llama_server(binary, Path(filename), port=args.port, parallel=args.workers, ngl=args.ngl, ctx_per_slot=args.ctx_per_slot)
            try:
                evaluate(label, f"http://127.0.0.1:{args.port}")
            finally:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    if not args.witness:
        prefix = ROOT / "results" / ("omega_v5_" + re.sub(r"[^\w.-]+", "_", "_".join(report["model_name"] for report in reports)))
        args.out_json = args.out_json or prefix.with_name(prefix.name + ".json")
        args.out_md = args.out_md or prefix.with_name(prefix.name + ".md")
        args.out_trace = args.out_trace or prefix.with_name(prefix.name + "_traces.jsonl")
    for path, content in (
        (args.out_json, json.dumps({"benchmark": BENCH_V5_VERSION, "reports": reports}, indent=2, ensure_ascii=False)),
        (args.out_md, _markdown(reports)),
        (args.out_trace, "".join(json.dumps(ep, ensure_ascii=False) + "\n" for report in reports for ep in report["episodes"])),
    ):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            print(f"Saved {path}")
    failed = any(not ep["strict_ok"] or ep["js_parse_errors"] for report in reports for ep in report["episodes"])
    return int(args.witness and failed)


if __name__ == "__main__":
    raise SystemExit(main())
