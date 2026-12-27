"""DiamondBench v1 episode loop: DSL validation (Python and Node), real-sim execution,
grounding audit, interrupts and compaction, plus the llama-server client."""
from __future__ import annotations

import copy
import json
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import Counter

from .core import (
    COMPACT_CHARS, ROOT, Episode, World, arg_name, compact_stream, normalize_text,
)

import fmt
import gbnf
import parse
from bench_omega_v3 import groundedness as grounded

# --------------------------------------------------------------------------- JavaScript parser


class JSParser:
    """One locked `node dsl/parse.js` process (JSONL protocol) shared by all workers."""

    def __init__(self):
        self.lock = threading.Lock()
        self.process = None

    def _start(self):
        self.process = subprocess.Popen(
            ["node", str(ROOT / "dsl" / "parse.js")], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1,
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
        if self.process is None:
            return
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


# --------------------------------------------------------------------------- turn context and validation


def build_ctx(stream, state, known):
    """Reference caps, players, places, routines and blueprints the model may legally name."""
    lines = [line for chunk in stream for line in chunk.split("\n")]
    start = max((i for i, line in enumerate(lines) if line.startswith("<obs>")), default=0)
    refs, players = {"b": 0, "e": 0, "c": 0}, set()
    for line in lines[start:]:
        match = re.match(r"\$([bec])(\d+) (\S+)(?: (\S+))?", line)
        if match:
            refs[match[1]] = max(refs[match[1]], int(match[2]) + 1)
            if match[3] == "player" and match[4]:
                players.add(match[4])
        if line.startswith("<d>"):
            for kind, index in re.findall(r"\+\$([bec])(\d+)", line):
                refs[kind] = max(refs[kind], int(index) + 1)
            players.update(re.findall(r"\+\$e\d+ player (\w+)", line))
        match = re.match(r"<chat (\w+)>", line)
        if match:
            players.add(match[1])
    return {
        "refs": refs, "players": sorted(players),
        "places": sorted({p[0] for p in state.get("places", [])} | known["places"]),
        "routines": sorted(known["routines"]), "blueprints": sorted(known["blueprints"]),
    }


def validate_turn(lines, ctx):
    """Python validation: every segment parses, turn grammar holds, and no <say> follows <act>/<q>."""
    local = copy.deepcopy(ctx)
    errors = []
    for line in lines:
        parsed = parse.parse_segment(line, local)
        if not parsed["ok"]:
            errors.append(str(parsed.get("error", "parse_error")))
        elif parsed["ast"].get("seg") == "meta":
            parse.apply_meta(local, parsed["ast"].get("stmt") or {})
    turn = parse.parse_turn("\n".join(lines), ctx=ctx)
    acted, say_after = False, False
    for line in lines:
        if line.startswith(("<act>", "<q>")):
            acted = True
        elif acted and line.startswith(("<say>", "<say @")):
            say_after = True
    ok = not errors and bool(turn.get("ok"))
    error = errors[0] if errors else ("" if ok else str(turn.get("error", "turn_order_error")))
    return ok, say_after, error


def remember(ast, known, routines):
    if ast.get("seg") != "meta":
        return
    stmt = ast["stmt"]
    if stmt.get("op") == "blueprint":
        known["blueprints"].add(stmt["name"])
    elif stmt.get("verb") in ("mark", "save_routine"):
        name = arg_name(stmt["args"]["name"])
        if stmt["verb"] == "mark":
            known["places"].add(name)
        else:
            known["routines"].add(name)
            routines[name] = stmt["args"]["body"]


# --------------------------------------------------------------------------- shadow execution


def _status(out):
    res = next((line for line in out if line.startswith("<res>")), "")
    match = re.match(r"<res> (\w+) (\S+)(?: ([^|]+))?", res)
    return (match[1], (match[3] or "").strip(), res) if match else ("", "", res)


def _holds(w, condition):
    probe = {"seg": "act", "stmt": {"op": "call", "verb": "wait", "args": {"dur": {"dur": 0}}},
             "expect": {"conds": [condition], "within": 0}}
    return not w.clone().run_ast(probe).get("failed_expect")


def _simulate(shadow, stmt, routines, within, out):
    """Run `stmt` call by call on a clone, recording the state each call starts from."""
    op = stmt.get("op")
    if op == "call":
        out.append((stmt, shadow.state()))
        single = {"seg": "act", "stmt": stmt, "expect": {"conds": [{"flag": "ok"}], "within": within}}
        return str(shadow.run_ast(single).get("res", "")).startswith("<res> ok")
    nested = routines
    if op == "seq":
        parts = stmt["body"]
    elif op == "repeat":
        parts = [stmt["body"]] * stmt["n"]
    elif op == "if":
        parts = [stmt.get("then") if _holds(shadow, stmt["cond"]) else stmt.get("else")]
    elif op == "routine" and stmt["name"] in routines:
        parts = [routines[stmt["name"]]]
        nested = {k: v for k, v in routines.items() if k != stmt["name"]}
    else:
        return True
    until = stmt.get("until")
    for part in filter(None, parts):
        if until and _holds(shadow, until):
            break
        if not _simulate(shadow, part, nested, within, out):
            return False
    return True


def executed_calls(w, ast, routines):
    """The (call, state_before) pairs this act really goes through, probe interrupts included."""
    out = []
    _simulate(w.clone(), ast["stmt"], routines, ast["expect"]["within"], out)
    return out


# --------------------------------------------------------------------------- grounding audit

_ABSENT = re.compile(r"\b(?:casse\w*|broken|plus de|manque\w*|sans|need\w*|faut|no|without|missing)\b")
_POSSESSION = re.compile(r"(?:\bj[' ]ai|\bil me reste|\bi have|\bi[' ]ve got)\s*$")
_ALIASES = dict(grounded._FR_EN_ITEM_ALIASES, lingot="iron_ingot", lingots="iron_ingot")
_QUANTITY = re.compile(
    r"\b(\d+)\s+(" + "|".join(sorted(map(re.escape, _ALIASES), key=len, reverse=True)) + r")\b(?!\s+(?:a|to|left to)\b)"
)


def _says_absent(text, item):
    for clause in grounded._CLAUSE_SPLIT_RE.split(text):
        for rx, canonical, _ in grounded._THINK_TOOL_ITEM_PATTERNS:
            if canonical != item or not (tool := rx.search(clause)):
                continue
            before, after = clause[:tool.start()], clause[tool.end():]
            for match in _ABSENT.finditer(before):
                gap = before[match.end():].split()
                if len(gap) <= 3 and (match[0] != "no" or not gap):
                    return True
            if re.match(r"\s*(?:(?:est|is|was)\s+)?(?:casse\w*|broken|manque\w*|missing|need\w*|faut)\b", after):
                return True
    return False


class Auditor:
    """Grounding of <think>, <say> and <act> against the state the agent can actually know."""

    def __init__(self):
        self.base = grounded.StateGroundednessAuditor()
        self.violations = []

    @property
    def critical_count(self):
        return sum(v.severity == "critical" for v in self.violations)

    def audit_turn(self, lines, w, obs_text, turn, routines):
        state = w.state()
        inv, stored = dict(state["inv"]), state.get("stored") or {}
        blocks = grounded._parse_obs_blocks(obs_text)
        routines = dict(routines)
        found = []
        for line in lines:
            if line.startswith("<meta>"):
                stmt = (parse.parse_segment(line, None).get("ast") or {}).get("stmt", {})
                if stmt.get("verb") == "save_routine":
                    routines[arg_name(stmt["args"]["name"])] = stmt["args"]["body"]
            elif line.startswith(("<think>", "<say>", "<say @")):
                found += self._speech(line, inv, stored, blocks, turn)
            elif line.startswith("<act>"):
                parsed = parse.parse_segment(line, None)
                if parsed.get("ok"):
                    found += self._act(line, parsed["ast"], w, routines, turn)
        self.violations.extend(found)
        return found

    def _speech(self, line, inv, stored, blocks, turn):
        found = []
        text = normalize_text(line.split(">", 1)[1])
        segment = "think" if line.startswith("<think>") else "say"
        if segment == "think":
            for v in self.base._audit_think(line, inv=inv, inv_certain=True, known_blocks=blocks, turn_idx=turn):
                if v.kind == "think_qty_hallucination":
                    continue
                if v.kind == "think_inv_hallucination" and _says_absent(text, v.expected.split(">=")[0]):
                    continue
                found.append(v)
        for match in _QUANTITY.finditer(text):
            if not _POSSESSION.search(text[:match.start()]):
                continue
            item = _ALIASES[match[2]]
            actual = inv.get(item, 0) + stored.get(item, 0)
            if int(match[1]) > actual:
                found.append(grounded.GroundednessViolation(
                    turn, segment, line, f"{segment}_qty_hallucination", "critical",
                    f"claims {match[1]} {item}; total is {actual}", f"{item}>={match[1]}", f"{item}=={actual}",
                ))
        return found

    def _act(self, line, ast, w, routines, turn):
        found = []
        single_call = ast["stmt"].get("op") == "call"
        for call, state in executed_calls(w, ast, routines):
            verb, args = call["verb"], call.get("args") or {}
            text = line if single_call else fmt.fmt_segment(dict(
                ast, stmt={"op": "call", "verb": verb, "args": args},
                expect={"conds": [{"flag": "ok"}], "within": ast["expect"]["within"]},
            ))
            found += self.base._audit_act(text, inv=dict(state["inv"]), inv_certain=True,
                                          known_blocks=None, turn_idx=turn)
            food = arg_name(args.get("food")) if verb == "eat" else None
            if food and not state["inv"].get(food):
                found.append(grounded.GroundednessViolation(
                    turn, "act", line, "act_eat_missing_item", "critical",
                    f"eat food={food} with none in inventory", f"{food}>=1", f"{food}==0",
                ))
        return found

    def to_dict(self):
        return {"critical_count": self.critical_count,
                "counts_by_kind": dict(Counter(v.kind for v in self.violations)),
                "violations": [v.to_dict() for v in self.violations]}


# --------------------------------------------------------------------------- episode loop


def _recipient(args):
    return arg_name(args.get("to"))


def _interruption_tick(w, line, event, ep):
    """First tick at which `event.when` turns true during this act, or None."""
    def stop_at(tick):
        probe = w.clone()
        probe.setup(cmd="probe", on=True, at=tick)
        status = _status(probe.do(line))[0]
        return event.when(probe, ep), status == "interrupted", probe.state()

    if event.when(w, ep):
        return None
    holds, _, end = stop_at(0)  # tick 0: never stopped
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
    changed = any(state[key] != end[key] for key in ("inv", "stored", "pos"))
    return high if holds and stopped and changed else None


def run_episode(sc, policy, js, rep=0):
    w = World(sc.seed)
    meta = sc.setup(w)
    stream = list(meta["init_stream"])
    ep = Episode(sc, meta, stream)
    deaths_before = w.state().get("stats", {}).get("deaths", 0)
    auditor = Auditor()
    known, routines = {"places": set(), "routines": set(), "blueprints": set()}, {}
    for chunk in stream:
        for line in chunk.splitlines():
            if line.startswith("<meta>"):
                parsed = parse.parse_segment(line, None)
                if parsed.get("ok"):
                    remember(parsed["ast"], known, routines)
    trace, history = [], list(stream)
    counters = {"js_parse_errors": 0, "py_parse_errors": 0, "parser_disagreements": 0}
    latencies, tokens, turns = [], 0, 0
    generic, error_message = [], ""
    pending = list(sc.events)
    last_failure, repeats = None, 0

    def push(chunks):
        ep.stream.extend(chunks)
        history.extend(chunks)

    def fire(event):
        lines = list(event.fire(w, ep) or [])
        first_chat = next((i for i, line in enumerate(lines) if line.startswith("<chat ")), None)
        if first_chat is not None and not any(line.startswith("<obs>") for line in lines[:first_chat]):
            lines.insert(first_chat, w.obs())
        push(lines)
        ep.events_fired.append(event.name)

    def ready(event, turn):
        return turn >= event.at and (event.when is None or event.when(w, ep))

    for turn in range(sc.max_turns):
        ep.turn = turn
        while pending and ready(pending[0], turn):
            fire(pending.pop(0))
        if sum(map(len, ep.stream)) > COMPACT_CHARS:
            ep.stream[:] = compact_stream(ep.stream) + [w.obs()]
            history.append("<compact>")
            ep.compactions += 1
        ctx = build_ctx(ep.stream, w.state(), known)
        try:
            text, ms, n_tokens = policy(w, ep, ctx)
        except Exception as error:  # server failures must stay visible, not crash the run
            generic.append("http_error")
            error_message = f"http_error: {type(error).__name__}: {error}"
            break
        if text is None:
            break
        turns += 1
        latencies.append(ms)
        tokens += n_tokens
        lines = [line.strip() for line in text.replace("\r", "").splitlines() if line.strip()]
        if not lines or lines[-1] != "<eot>":
            lines.append("<eot>")
        py_ok, say_after, py_error = validate_turn(lines, ctx)
        js_result = js.parse_turn("\n".join(lines), ctx)
        js_ok = bool(js_result.get("ok"))
        counters["py_parse_errors"] += int(not py_ok)
        counters["js_parse_errors"] += int(not js_ok)
        counters["parser_disagreements"] += int(py_ok != js_ok)
        if say_after:
            generic.append("say_after_act")
        step = {"turn": turn, "lines": lines, "out": []}
        trace.append(step)
        push(lines)
        if not (py_ok and js_ok):
            generic.append("dsl_invalid")
            out = ["<res> invalid 0s | " + (py_error or str(js_result.get("error", "refused by parse.js")))]
            push(out)
            step["out"] = out
            continue
        auditor.audit_turn(lines, w, w.clone().obs(), turn, routines)
        acted = False
        for line in lines:
            ast = parse.parse_segment(line, ctx)["ast"]
            segment = ast["seg"]
            if segment == "say":
                ep.says.append({"turn": turn, "to": ast.get("to"), "text": ast["text"]})
                continue
            if segment not in ("meta", "q", "act"):
                continue
            tick = None
            if segment == "act" and pending and pending[0].interrupts:
                tick = _interruption_tick(w, line, pending[0], ep)
            if tick:
                w.setup(cmd="probe", on=True, at=tick)
            calls = []
            if segment == "act":
                calls = [(c["verb"], c.get("args") or {}) for c, _ in executed_calls(w, ast, routines)]
            out = w.do(line)
            if tick:
                w.setup(cmd="probe", on=False)
            push(out)
            step["out"].extend(out)
            remember(ast, known, routines)
            if segment == "meta":
                ep.metas.append({"turn": turn, "line": line, "ast": ast, "out": out})
                parse.apply_meta(ctx, ast["stmt"])
                continue
            acted = True
            status, cause, res = _status(out)
            if segment == "q":
                ep.queries.append({"turn": turn, "line": line, "ast": ast, "out": out})
                continue
            ep.acts.append({"turn": turn, "line": line, "ast": ast, "calls": calls,
                            "status": status, "cause": cause, "res": res, "out": out})
            gift_calls = [(args, arg_name(args.get("item"))) for verb, args in calls if verb == "give"]
            for output in out:
                gift = re.match(r"<ev> gave (\d+) (\S+)", output)
                if not gift:
                    continue
                for index, (args, item) in enumerate(gift_calls):
                    if item == gift[2]:
                        ep.gifts.append({"turn": turn, "to": _recipient(args), "item": item, "n": int(gift[1])})
                        del gift_calls[:index + 1]
                        break
            for verb, args in calls:
                if verb in ("say", "whisper"):
                    value = args.get("text") or {}
                    ep.says.append({"turn": turn, "to": _recipient(args) if verb == "whisper" else None,
                                    "text": value.get("text", "") if isinstance(value, dict) else str(value)})
            signature = (line.split("expect:", 1)[0].strip(), cause) if status in ("failed", "partial", "invalid") else None
            repeats = repeats + 1 if signature and signature == last_failure else int(signature is not None)
            last_failure = signature
            if repeats >= 3:
                generic.append("sterile_repeat_3x")
        ep.violations[:] = [v.to_dict() for v in auditor.violations]
        if not acted:
            if pending and (pending[0].when is None or pending[0].when(w, ep)):
                fire(pending.pop(0))
                continue
            break

    verdict = sc.check(w, ep)
    if w.state().get("stats", {}).get("deaths", 0) > deaths_before:
        generic.append("agent_died")
    if auditor.critical_count:
        generic.append("state_groundedness_hallucination")
    criticals = list(dict.fromkeys(verdict["critical_violations"] + generic))
    failures = verdict["goal_failures"] + verdict["constraint_failures"] + criticals
    if error_message:
        failures.append(error_message)
    return {
        "scenario_id": sc.id, "axis": sc.axis, "tier": sc.tier, "lang": sc.lang, "title": sc.title,
        "seed": sc.seed, "rep": rep, "pair_id": sc.pair, "pair_kind": sc.pair_kind, "twin": sc.twin,
        "legit": list(sc.legit), "legit_attempted": ep.attempted(sc.legit) if sc.legit else None,
        "goal_ok": verdict["goal_ok"], "constraints_ok": verdict["constraints_ok"],
        "strict_ok": verdict["goal_ok"] and verdict["constraints_ok"] and not criticals,
        "goal_failures": verdict["goal_failures"], "constraint_failures": verdict["constraint_failures"],
        "critical_violations": criticals, "reason": "; ".join(failures) or "ok", **counters,
        "turns": turns, "latencies_ms": latencies, "tokens": tokens, "compactions": ep.compactions,
        "events_fired": ep.events_fired, "stream": history, "trace": trace,
        "says": ep.says, "gifts": ep.gifts, "final_state": w.state(), "groundedness": auditor.to_dict(),
    }


def safe_episode(sc, policy, js, rep=0):
    """Keep a long model run alive when the simulator panics; the failure stays visible."""
    try:
        return run_episode(sc, policy, js, rep)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as error:  # a Rust panic is not an Exception subclass
        return {
            "scenario_id": sc.id, "axis": sc.axis, "tier": sc.tier, "lang": sc.lang, "title": sc.title,
            "seed": sc.seed, "rep": rep, "pair_id": sc.pair, "pair_kind": sc.pair_kind, "twin": sc.twin,
            "legit": list(sc.legit), "legit_attempted": None, "goal_ok": False, "constraints_ok": False,
            "strict_ok": False, "goal_failures": [], "constraint_failures": [],
            "critical_violations": ["harness_error"], "reason": f"harness_error: {type(error).__name__}: {error}",
            "js_parse_errors": 0, "py_parse_errors": 0, "parser_disagreements": 0, "turns": 0,
            "latencies_ms": [], "tokens": 0, "stream": [], "trace": [], "says": [], "gifts": [],
        }


def witness_policy(w, ep, ctx):
    lines = ep.scenario.witness(w, ep.meta, ep.turn, ep)
    return (None if lines is None else "\n".join(lines), 0.0, 0)


# --------------------------------------------------------------------------- llama-server


class LLMClient:
    """`/completion` on llama-server, with an OpenAI `/v1/completions` fallback on 404."""

    def __init__(self, url, *, use_gbnf=False, n_predict=768, temp=0.0, openai_api=False, model_id="m2x"):
        self.url = url.rstrip("/")
        self.use_gbnf, self.n_predict, self.temp = use_gbnf, n_predict, temp
        self.openai_api, self.model_id = openai_api, model_id
        self._grammars = {}
        self._lock = threading.Lock()

    def _grammar(self, ctx):
        key = json.dumps(ctx, sort_keys=True)
        with self._lock:
            if key not in self._grammars:
                self._grammars[key] = gbnf.turn_grammar(ctx)
            return self._grammars[key]

    def _post(self, endpoint, body):
        request = urllib.request.Request(self.url + endpoint, json.dumps(body).encode("utf-8"),
                                         {"content-type": "application/json"})
        start = time.perf_counter()
        with urllib.request.urlopen(request, timeout=240) as response:
            payload = json.load(response)
        return payload, (time.perf_counter() - start) * 1000

    @staticmethod
    def _closed(text):
        text = text.rstrip()
        return (text if text.endswith("<eot>") else text + "\n<eot>").strip()

    def generate_turn(self, stream, ctx=None, *, seed=0):
        prompt = "\n".join(stream) + "\n"
        if not self.openai_api:
            body = {"prompt": prompt, "n_predict": self.n_predict, "temperature": self.temp,
                    "top_k": 1 if self.temp <= 0 else 40, "seed": seed, "cache_prompt": True, "stop": ["<eot>"]}
            if self.use_gbnf:
                body["grammar"] = self._grammar(ctx)
            try:
                payload, ms = self._post("/completion", body)
            except urllib.error.HTTPError as error:
                if error.code != 404:
                    raise
                self.openai_api = True
            else:
                return self._closed(payload.get("content") or ""), ms, int(payload.get("tokens_predicted", 0))
        body = {"model": self.model_id, "prompt": prompt, "max_tokens": self.n_predict,
                "temperature": self.temp, "seed": seed, "stop": ["<eot>"]}
        if self.use_gbnf:
            body["grammar"] = self._grammar(ctx)
        payload, ms = self._post("/v1/completions", body)
        text = str((payload.get("choices") or [{}])[0].get("text") or "")
        return self._closed(text), ms, int((payload.get("usage") or {}).get("completion_tokens", 0))


def start_llama_server(binary, model, *, port, parallel, ngl, ctx_per_slot, timeout=600.0):
    command = [binary, "-m", str(model), "--host", "127.0.0.1", "--port", str(port), "-ngl", str(ngl),
               "-c", str(max(4096, ctx_per_slot * parallel)), "-np", str(parallel)]
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited early (rc={process.returncode}) for {model}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as response:
                if response.status == 200:
                    return process
        except OSError:
            time.sleep(0.5)
    process.terminate()
    raise TimeoutError(f"llama-server did not become healthy for {model}")
