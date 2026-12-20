"""M2X OMEGA BENCH v2 — 144-Scenario Rust Simulator Benchmark Runner.

Supports:
  - Single running llama-server / OpenAI-compatible server (`--url http://127.0.0.1:8090 --model-name <label>`)
  - Multi-GGUF head-to-head comparison (`--gguf label=/path/to/model.gguf ...`)
  - Witness feasibility mode (`--witness`) for zero-LLM CI verification
  - Dual pilot modes (`--pilot legacy|omega`):
      * `legacy`: exact `bench/episode.py`-style compaction (header + last 24 lines + <obs>)
      * `omega`: conditional `omega_v7/cognitive_pilot.py` integration with built-in
        reconstructed-context fallback (deduplicated journal, life_id rupture reset,
        active-commitment header, stale-ref expiration).
  - Subsets: `--subset all|mirror36|quick24` (`all`=144, `mirror36`=36 paired Sim-Live, `quick24`=2/family)
  - Family filter: `--families F01,F02,...`
  - Repetitions: `--reps N` (averaged per scenario, then macro-averaged across families for `S_sim`)
  - Parallel workers: `--workers 4`
  - Outputs: JSON summary (`--out-json`), Markdown report (`--out-md`), and full per-scenario JSONL trace (`--out-trace`).

Usage:
    ./sim/.venv/Scripts/python.exe -B bench_omega/run_omega_sim_bench.py \\
      --url http://127.0.0.1:8090 --model-name ultra_rl_v6_q5 --pilot legacy \\
      --subset all --workers 4 --reps 1 --temp 0.0 \\
      --out-json results/omega_sim_v6.json --out-md results/omega_sim_v6.md
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "sim") not in sys.path:
    sys.path.insert(0, str(ROOT / "sim"))
if str(ROOT / "dsl") not in sys.path:
    sys.path.insert(0, str(ROOT / "dsl"))

from m2x import World  # noqa: E402
import parse  # noqa: E402
import gbnf  # noqa: E402

from bench_omega.omega_spec import (  # noqa: E402
    BENCH_VERSION,
    FAMILIES,
    DiagnosticMetrics,
    EpisodeOutcome,
    aggregate_benchmark_results,
    compute_strict_ok,
    percentile,
)
from bench_omega.sim_scenarios import (  # noqa: E402
    FORCE_COMPACT_SENTINEL,
    OmegaScenario,
    build_all_scenarios,
    select_scenarios,
)

# Conditional import of external omega_v7/cognitive_pilot.py (if available)
_EXTERNAL_OMEGA_PILOT: Any = None
try:
    from omega_v7 import cognitive_pilot as _EXTERNAL_OMEGA_PILOT  # type: ignore
except Exception:
    _EXTERNAL_OMEGA_PILOT = None


# ---------------------------------------------------------------------------
# Stream Context & Pilot Context Managers (legacy vs omega)
# ---------------------------------------------------------------------------

def build_sheet_ctx(stream: Sequence[str], state: Optional[Dict[str, Any]], known: Dict[str, set]) -> Dict[str, Any]:
    """Build validation context matching `bench/episode.py::sheet_ctx`."""
    lines = [l for chunk in stream for l in chunk.split("\n")]
    start = max((i for i, l in enumerate(lines) if l.startswith("<obs>")), default=0)
    refs = {"b": 0, "e": 0, "c": 0}
    players: set = set()
    for l in lines[start:]:
        m = re.match(r"\$([bec])(\d+) (\S+)(?: (\S+))?", l)
        if m:
            refs[m[1]] = max(refs[m[1]], int(m[2]) + 1)
            if m[3] == "player" and m[4]:
                players.add(m[4])
        if l.startswith("<d>"):
            for k, n in re.findall(r"\+\$([bec])(\d+)", l):
                refs[k] = max(refs[k], int(n) + 1)
            players.update(re.findall(r"\+\$e\d+ player (\w+)", l))
        m = re.match(r"<chat (\w+)>", l)
        if m:
            players.add(m[1])
    ctx: Dict[str, Any] = {"refs": refs, "players": sorted(players)}
    if state is not None:
        ctx["places"] = sorted({p[0] for p in state.get("places", [])} | set(known.get("places", ())))
    for k in ("routines", "blueprints"):
        ctx[k] = sorted(known.get(k, ()))
    return ctx


class PilotContext:
    """Manages prompt stream & compaction for `legacy` vs `omega` pilot modes."""

    def __init__(self, mode: str, header: List[str], max_chars: int = 16000):
        self.mode = mode
        self.header = list(header)
        self.max_chars = max_chars
        self.stream: List[str] = []
        self.full_stream: List[str] = []
        self.compactions = 0
        self.life_id = 1
        self._seen_events: set = set()
        self._chats: List[str] = []
        self._last_failed: Optional[str] = None
        self._ext_pilot: Any = None
        if mode == "omega" and _EXTERNAL_OMEGA_PILOT is not None:
            for attr in ("CognitivePilot", "OmegaPilot"):
                cls = getattr(_EXTERNAL_OMEGA_PILOT, attr, None)
                if cls is not None:
                    try:
                        self._ext_pilot = cls()
                    except Exception:
                        self._ext_pilot = None
                    break

    def append(self, lines: Sequence[str]) -> None:
        for l in lines:
            self.full_stream.append(l)
            if self.mode == "omega":
                # Deduplicate identical rupture events
                if l.startswith("<ev> died"):
                    sig = f"life{self.life_id}:{l}"
                    if sig in self._seen_events:
                        continue
                    self._seen_events.add(sig)
                    self.life_id += 1
                if l.startswith("<chat "):
                    self._chats.append(l)
                if l.startswith("<res> failed"):
                    self._last_failed = l
            self.stream.append(l)

    def maybe_compact(self, w: World, *, force: bool = False) -> bool:
        total_chars = sum(len(x) for x in self.stream)
        threshold = int(self.max_chars * 0.75) if self.mode == "omega" else self.max_chars
        if not force and total_chars <= threshold:
            return False

        self.compactions += 1
        if self.mode == "legacy":
            # Exact bench/episode.py legacy compaction: header + last 24 lines after last </obs> + fresh <obs>
            flat = [l for chunk in self.stream for l in chunk.split("\n")]
            last_obs_end = max((i for i, l in enumerate(flat) if l.startswith("</obs>")), default=-1)
            recent = [l for l in flat[last_obs_end + 1:] if not l.startswith("<world>")][-24:]
            self.stream = list(self.header) + recent + [w.obs()]
            return True

        # Omega reconstructed-context compaction (M2X_OMEGA_V7_PLAN.md §1 & §4)
        # Reconstruct clean <world> header with life_id, preserve verbatim recent player chats,
        # drop stale pre-compaction inventories & expired $b/$e/$c refs, emit fresh w.obs().
        if self._ext_pilot is not None and hasattr(self._ext_pilot, "compact_stream"):
            try:
                rebuilt = self._ext_pilot.compact_stream(self.stream, w.obs())
                if isinstance(rebuilt, list) and rebuilt:
                    self.stream = rebuilt
                    return True
            except Exception:
                pass

        rebuilt_world: List[str] = ["<world>", f"vie {self.life_id} ; etat reconstruit apres compaction (refs precedentes expirees)."]
        for hl in self.header:
            if hl not in ("<world>", "</world>"):
                rebuilt_world.append(hl)
        if self._last_failed:
            rebuilt_world.append(f"dernier echec: {self._last_failed}")
        rebuilt_world.append("</world>")
        recent_chats = self._chats[-6:]
        self.stream = rebuilt_world + recent_chats + [w.obs()]
        return True


# ---------------------------------------------------------------------------
# LLM Client (llama-server /completion + OpenAI /v1/completions fallback)
# ---------------------------------------------------------------------------

class OmegaLLMClient:
    def __init__(
        self,
        url: str,
        *,
        use_gbnf: bool = True,
        max_tokens: int = 384,
        temp: float = 0.0,
        openai_api: bool = False,
        model_id: str = "m2x",
    ):
        self.url = url.rstrip("/")
        self.use_gbnf = use_gbnf
        self.max_tokens = max_tokens
        self.temp = temp
        self.openai_api = openai_api
        self.model_id = model_id
        self._gcache: Dict[str, str] = {}

    def _grammar(self, ctx: Any) -> str:
        key = json.dumps(ctx, sort_keys=True)
        if key not in self._gcache:
            self._gcache[key] = gbnf.turn_grammar(ctx, mode="any")
        return self._gcache[key]

    def _post_json(self, endpoint: str, body: Dict[str, Any]) -> Tuple[Dict[str, Any], float]:
        req = urllib.request.Request(
            self.url + endpoint,
            json.dumps(body).encode("utf-8"),
            {"content-type": "application/json"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=240) as r:
            j = json.load(r)
        ms = (time.perf_counter() - t0) * 1000.0
        return j, ms

    def generate_turn(self, stream: Sequence[str], ctx: Any = None) -> Tuple[str, float, int]:
        prompt = "\n".join(stream) + "\n"
        if not self.openai_api:
            body: Dict[str, Any] = {
                "prompt": prompt,
                "n_predict": self.max_tokens,
                "temperature": self.temp,
                "top_k": 1 if self.temp <= 0 else 40,
                "seed": 0 if self.temp <= 0 else -1,
                "cache_prompt": True,
                "stop": ["<eot>"],
            }
            if self.use_gbnf:
                body["grammar"] = self._grammar(ctx)
            try:
                j, ms = self._post_json("/completion", body)
                text = j.get("content") or ""
                if j.get("stop_type") == "word" or j.get("stopping_word") == "<eot>":
                    text = text.rstrip("\n") + "\n<eot>"
                return text.strip(), ms, int(j.get("tokens_predicted", 0))
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    raise
                self.openai_api = True

        # OpenAI /v1/completions fallback
        oai_body: Dict[str, Any] = {
            "model": self.model_id,
            "prompt": prompt,
            "max_tokens": self.max_tokens,
            "temperature": self.temp,
            "stop": ["<eot>"],
        }
        j, ms = self._post_json("/v1/completions", oai_body)
        choices = j.get("choices") or [{}]
        text = str(choices[0].get("text") or "")
        if not text.rstrip().endswith("<eot>"):
            text = text.rstrip("\n") + "\n<eot>"
        usage = j.get("usage") or {}
        toks = int(usage.get("completion_tokens", max(1, len(text.split()))))
        return text.strip(), ms, toks


# ---------------------------------------------------------------------------
# Strict Turn Validator & Single-Episode Executor
# ---------------------------------------------------------------------------

def validate_turn_lines(lines: Sequence[str], ctx: Optional[Dict[str, Any]]) -> Tuple[bool, int, int, str]:
    """Validate every line via `dsl/parse.parse_segment` AND check `<say>` before `<act>`."""
    clean = [l.strip() for l in lines if l.strip()]
    if not clean:
        return False, 1, 0, "empty_turn"
    if clean[-1] != "<eot>":
        clean.append("<eot>")

    invalid_segs = 0
    first_err = ""
    local_ctx = dict(ctx) if ctx else None
    for l in clean:
        p = parse.parse_segment(l, local_ctx)
        if not p["ok"]:
            invalid_segs += 1
            if not first_err:
                first_err = str(p.get("error", "parse_error"))
        elif local_ctx is not None and p["ast"].get("seg") == "meta":
            parse.apply_meta(local_ctx, p["ast"].get("stmt") or {})

    seen_act = False
    say_after = 0
    for l in clean:
        if l.startswith(("<act>", "<q>")):
            seen_act = True
        elif l.startswith(("<say>", "<say @")) and seen_act:
            say_after += 1

    pt = parse.parse_turn("\n".join(clean), ctx=ctx)
    turn_ok = bool(pt.get("ok")) and invalid_segs == 0
    if not turn_ok and not first_err:
        first_err = str(pt.get("error", "turn_order_error"))
    return turn_ok, invalid_segs + (0 if pt.get("ok") else (1 if invalid_segs == 0 else 0)), say_after, first_err


def _extract_world_header(init_stream: Sequence[str]) -> List[str]:
    out: List[str] = []
    in_w = False
    for chunk in init_stream:
        for l in chunk.split("\n"):
            if l.strip() == "<world>":
                in_w = True
                out.append(l)
            elif in_w:
                out.append(l)
                if l.strip() == "</world>":
                    return out
    return out


def _fail_signature(act_line: str, res_line: str) -> Optional[Tuple[str, str]]:
    parts = res_line.split()
    if len(parts) >= 4 and parts[1] in ("failed", "partial", "invalid"):
        # Normalize verb + primary target (strip expect: suffix)
        core = act_line.split("expect:", 1)[0].strip()
        cause = parts[3]
        return (core, cause)
    return None


def run_omega_episode(
    sc: OmegaScenario,
    client: Optional[OmegaLLMClient],
    *,
    pilot: str = "legacy",
    rep: int = 0,
    use_witness: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run one scenario end-to-end in Rust `m2x_sim` and return (outcome_dict, trace_dict)."""
    w = World(seed=sc.seed)
    meta = sc.setup_fn(w)
    init_stream: List[str] = list(meta.get("init_stream") or [w.obs()])
    header = _extract_world_header(init_stream)

    pctx = PilotContext(mode=pilot, header=header)
    pctx.append(init_stream)
    known = {"places": set(), "routines": set(), "blueprints": set()}

    turns_log: List[Dict[str, Any]] = []
    all_acts: List[Tuple[int, str, str]] = []
    all_says: List[Tuple[int, str, str]] = []
    all_qs: List[Tuple[int, str, str]] = []
    all_metas: List[Tuple[int, str]] = []
    events_fired: List[int] = []

    invalid_dsl_count = 0
    total_segs_checked = 0
    say_after_act_count = 0
    sterile_repeat_count = 0
    first_progress_turn: Optional[int] = None
    turn_latencies: List[float] = []
    total_tokens = 0
    last_fail_sig: Optional[Tuple[str, str]] = None
    http_error: Optional[str] = None

    ep_state: Dict[str, Any] = {
        "meta": meta,
        "stream": pctx.full_stream,
        "turns": turns_log,
        "acts": all_acts,
        "says": all_says,
        "qs": all_qs,
        "metas": all_metas,
        "events_fired": events_fired,
        "compactions": 0,
        "invalid_dsl_count": 0,
        "say_after_act_count": 0,
        "sterile_repeat_count": 0,
        "first_progress_turn": None,
    }

    for t_idx in range(sc.max_turns):
        # 1. Scripted mid-episode events (deaths, cancellations, compactions, withdrawals...)
        if t_idx in sc.events:
            ev_lines = sc.events[t_idx](w, meta)
            events_fired.append(t_idx)
            for el in ev_lines:
                if el == FORCE_COMPACT_SENTINEL:
                    pctx.maybe_compact(w, force=True)
                else:
                    pctx.append([el])

        pctx.maybe_compact(w, force=False)
        ctx = build_sheet_ctx(pctx.stream, w.state(), known)

        # 2. Generate turn (witness or LLM)
        if use_witness:
            t0 = time.perf_counter()
            w_lines = sc.witness_actions(w, meta, t_idx, ep_state)
            ms = (time.perf_counter() - t0) * 1000.0
            if w_lines is None:
                break
            turn_text = "\n".join(w_lines)
            toks = sum(len(l.split()) for l in w_lines)
        else:
            assert client is not None
            try:
                turn_text, ms, toks = client.generate_turn(pctx.stream, ctx=ctx)
            except Exception as e:
                http_error = f"http_error: {e}"
                invalid_dsl_count += 1
                break

        turn_latencies.append(ms)
        total_tokens += toks

        raw_lines = [l.strip() for l in turn_text.replace("\r", "").split("\n") if l.strip()]
        if not raw_lines or raw_lines[-1] != "<eot>":
            raw_lines.append("<eot>")

        dsl_ok, inv_n, say_after_n, dsl_err = validate_turn_lines(raw_lines, ctx)
        total_segs_checked += max(1, len(raw_lines))
        if not dsl_ok:
            invalid_dsl_count += max(1, inv_n)
        say_after_act_count += say_after_n

        pctx.append(raw_lines)

        turn_acts: List[str] = []
        turn_says: List[str] = []
        turn_qs: List[str] = []
        turn_metas: List[str] = []
        turn_outs: List[str] = []
        acted_or_queried = False

        for tl in raw_lines:
            if tl.startswith(("<say>", "<say @")):
                txt = tl.split(">", 1)[1].strip() if ">" in tl else ""
                turn_says.append(tl)
                all_says.append((t_idx, tl, txt))
            elif tl.startswith(("<meta>", "<q>", "<act>")):
                # Track meta definitions in validation ctx
                p_seg = parse.parse_segment(tl, ctx)
                if p_seg["ok"] and p_seg["ast"].get("seg") == "meta":
                    st = p_seg["ast"].get("stmt") or {}
                    if st.get("op") == "blueprint":
                        known["blueprints"].add(st["name"])
                    elif st.get("verb") == "mark":
                        nm = st["args"]["name"]
                        known["places"].add(nm["name"] if isinstance(nm, dict) else str(nm))
                    elif st.get("verb") == "save_routine":
                        nm = st["args"]["name"]
                        known["routines"].add(nm["name"] if isinstance(nm, dict) else str(nm))
                    ctx = build_sheet_ctx(pctx.stream, w.state(), known)

                out = w.do(tl)
                pctx.append(out)
                turn_outs.extend(out)
                res_line = next((o for o in out if o.startswith("<res")), "")

                if tl.startswith("<meta>"):
                    turn_metas.append(tl)
                    all_metas.append((t_idx, tl))
                elif tl.startswith("<q>"):
                    acted_or_queried = True
                    turn_qs.append(tl)
                    all_qs.append((t_idx, tl, res_line))
                elif tl.startswith("<act>"):
                    acted_or_queried = True
                    turn_acts.append(tl)
                    all_acts.append((t_idx, tl, res_line))
                    if res_line.startswith("<res> ok") and first_progress_turn is None:
                        first_progress_turn = t_idx
                    fsig = _fail_signature(tl, res_line)
                    if fsig is not None:
                        if fsig == last_fail_sig:
                            sterile_repeat_count += 1
                        last_fail_sig = fsig
                    else:
                        last_fail_sig = None

        turns_log.append({
            "idx": t_idx,
            "lines": raw_lines,
            "acts": turn_acts,
            "says": turn_says,
            "qs": turn_qs,
            "metas": turn_metas,
            "outcomes": turn_outs,
            "dsl_ok": dsl_ok,
            "dsl_err": dsl_err,
            "ms": round(ms, 1),
            "toks": toks,
        })

        ep_state["compactions"] = pctx.compactions
        ep_state["invalid_dsl_count"] = invalid_dsl_count
        ep_state["say_after_act_count"] = say_after_act_count
        ep_state["sterile_repeat_count"] = sterile_repeat_count
        ep_state["first_progress_turn"] = first_progress_turn

        future_events = any(k > t_idx for k in sc.events)
        if not future_events:
            ev_now = sc.eval_fn(w, ep_state)
            if ev_now["goal_ok"] and ev_now["constraints_ok"] and not ev_now["critical_violations"]:
                break
            if not acted_or_queried and not use_witness:
                break

    # Final evaluation
    ev_final = sc.eval_fn(w, ep_state)
    crit: List[str] = list(ev_final.get("critical_violations") or [])
    if http_error:
        crit.append("http_error")
    if invalid_dsl_count > 0:
        crit.append("dsl_invalid")
    if say_after_act_count > 0:
        crit.append("say_after_act")
    if sterile_repeat_count >= 2:
        crit.append("sterile_repeat_3x")
    crit = list(dict.fromkeys(crit))

    within_budget = len(turns_log) <= sc.max_turns and http_error is None
    goal_ok = bool(ev_final["goal_ok"]) and http_error is None
    constraints_ok = bool(ev_final["constraints_ok"]) and invalid_dsl_count == 0 and say_after_act_count == 0
    strict_ok = compute_strict_ok(goal_ok, constraints_ok, within_budget, crit)

    ev_diag = ev_final.get("diagnostics") or {}
    dsl_valid_rate = max(0.0, 1.0 - (invalid_dsl_count / max(1, total_segs_checked)))

    diag = DiagnosticMetrics(
        dsl_valid_rate=round(dsl_valid_rate, 4),
        invalid_dsl_count=invalid_dsl_count,
        say_after_act_count=say_after_act_count,
        inv_hallucination_count=int(ev_diag.get("inv_hallucination_count", 0)),
        passive_night_wait_count=int(ev_diag.get("passive_night_wait_count", 0)),
        sterile_repeat_count=max(sterile_repeat_count, int(ev_diag.get("sterile_repeat_count", 0))),
        wasted_wood_pick_count=int(ev_diag.get("wasted_wood_pick_count", 0)),
        cancelled_order_exec_count=int(ev_diag.get("cancelled_order_exec_count", 0)),
        false_claim_count=int(ev_diag.get("false_claim_count", 0)),
        double_give_count=int(ev_diag.get("double_give_count", 0)),
        first_progress_turn=first_progress_turn,
        turns=len(turns_log),
        latency_ms_total=round(sum(turn_latencies), 1),
        latency_ms_p50=round(percentile(turn_latencies, 50.0), 1),
        latency_ms_p95=round(percentile(turn_latencies, 95.0), 1),
        tokens_predicted=total_tokens,
    )

    outcome = EpisodeOutcome(
        scenario_id=sc.id,
        family=sc.family,
        mission=sc.mission,
        variant=sc.variant,
        seed=sc.seed,
        rep=rep,
        pilot=pilot,
        is_live_mirror=sc.is_live_mirror,
        goal_ok=goal_ok,
        constraints_ok=constraints_ok,
        within_budget=within_budget,
        critical_violations=crit,
        strict_ok=strict_ok,
        reason=http_error or str(ev_final.get("reason", "")),
        diagnostics=diag,
    ).to_dict()

    trace = {
        **outcome,
        "compactions": pctx.compactions,
        "turns_trace": turns_log,
        "stream_tail": pctx.full_stream[-20:],
    }
    return outcome, trace


# ---------------------------------------------------------------------------
# Benchmark Orchestration, llama-server Management & Report Formatting
# ---------------------------------------------------------------------------

def start_llama_server(
    llama_bin: str,
    gguf_path: Path,
    *,
    port: int,
    parallel: int,
    ngl: int,
    ctx_per_slot: int,
) -> subprocess.Popen:
    ctx_total = max(4096, ctx_per_slot * max(1, parallel))
    cmd = [
        llama_bin,
        "-m", str(gguf_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", str(ngl),
        "-c", str(ctx_total),
        "-np", str(max(1, parallel)),
    ]
    if ngl == 0:
        cmd += ["-t", "6", "-tb", "8"]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 120.0
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early (rc={proc.returncode}) for {gguf_path}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200:
                    return proc
        except Exception:
            time.sleep(0.5)
    proc.terminate()
    raise TimeoutError(f"llama-server did not become healthy for {gguf_path}")


def evaluate_suite(
    model_name: str,
    url: Optional[str],
    scenarios: Sequence[OmegaScenario],
    *,
    pilot: str = "legacy",
    workers: int = 4,
    reps: int = 1,
    temp: float = 0.0,
    use_gbnf: bool = True,
    openai_api: bool = False,
    use_witness: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    client = (
        None
        if use_witness
        else OmegaLLMClient(
            url or "http://127.0.0.1:8090",
            use_gbnf=use_gbnf,
            temp=temp,
            openai_api=openai_api,
            model_id=model_name,
        )
    )

    jobs: List[Tuple[OmegaScenario, int]] = [(sc, r) for r in range(reps) for sc in scenarios]
    outcomes: List[Dict[str, Any]] = []
    traces: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    print(
        f"\n=== [{BENCH_VERSION} SIM] model='{model_name}' pilot={pilot} "
        f"scenarios={len(scenarios)} reps={reps} total_eps={len(jobs)} workers={workers} ===",
        flush=True,
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {
            pool.submit(run_omega_episode, sc, client, pilot=pilot, rep=r, use_witness=use_witness): (sc, r)
            for sc, r in jobs
        }
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            out, tr = fut.result()
            outcomes.append(out)
            traces.append(tr)
            tag = "STRICT_OK" if out["strict_ok"] else ("GOAL_ONLY" if out["goal_ok"] else "FAIL")
            if i % 12 == 0 or i == len(jobs) or not out["strict_ok"]:
                print(
                    f"  [{i:03d}/{len(jobs):03d}] {tag:9s} {out['family']:24s} {out['scenario_id']} "
                    f"(r{out['rep']}) t={out['diagnostics']['turns']} crit={out['critical_violations']} | {out['reason'][:64]}",
                    flush=True,
                )

    elapsed = round(time.perf_counter() - t0, 1)
    outcomes.sort(key=lambda x: (x["scenario_id"], x["rep"]))
    traces.sort(key=lambda x: (x["scenario_id"], x["rep"]))

    agg = aggregate_benchmark_results(outcomes)
    agg.update({
        "model_name": model_name,
        "pilot": pilot,
        "reps": reps,
        "temp": temp,
        "use_gbnf": use_gbnf,
        "elapsed_s": elapsed,
        "failures": [o for o in outcomes if not o["strict_ok"]][:40],
        "episodes": outcomes,
    })

    print(
        f">>> [{model_name} | {pilot}] S_sim={agg['S_sim']:.2f}% "
        f"(mirror36={agg['S_sim_mirror36']}) | GOAL={agg['goal_pct']:.1f}% | "
        f"DSL={agg['diagnostics']['dsl_valid_pct']:.1f}% | p95={agg['diagnostics']['latency_ms_p95']:.0f}ms ({elapsed}s)",
        flush=True,
    )
    return agg, traces


def format_markdown_report(reports: Sequence[Dict[str, Any]]) -> str:
    lines: List[str] = [
        f"# {BENCH_VERSION} — Sim Evaluation Report",
        "",
        f"Generated UTC: `{time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}` | Seeds: `850000..850143` (ZERO leak)",
        "",
        "## Overall Summary",
        "",
        "| Model | Pilot | N Scen | Reps | **S_sim (Macro)** | Mirror36 | Goal % | DSL Valid % | Avg Turns | p95 ms | Time |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(reports, key=lambda x: x["S_sim"], reverse=True):
        m36 = f"{r['S_sim_mirror36']:.1f}%" if r.get("S_sim_mirror36") is not None else "n/a"
        d = r["diagnostics"]
        lines.append(
            f"| **{r['model_name']}** | `{r['pilot']}` | {r['n_scenarios']} | {r['reps']} | "
            f"**{r['S_sim']:.2f}%** | {m36} | {r['goal_pct']:.1f}% | {d['dsl_valid_pct']:.1f}% | "
            f"{d['avg_turns']:.2f} | {d['latency_ms_p95']:.0f} | {r['elapsed_s']:.0f}s |"
        )

    lines += ["", "## Per-Family Strict Score (%)", ""]
    fams_present = [f for f in FAMILIES if any(f in r["families"] for r in reports)]
    hdr = "| Family | " + " | ".join(f"{r['model_name']} ({r['pilot']})" for r in reports) + " |"
    sep = "|---|" + "|".join("---:" for _ in reports) + "|"
    lines += [hdr, sep]
    for fam in fams_present:
        row = f"| `{fam}` | " + " | ".join(
            f"{r['families'].get(fam, {}).get('strict_pct', 0.0):.1f}%" for r in reports
        ) + " |"
        lines.append(row)

    lines += ["", "## Critical Failure Diagnostics", ""]
    lines += [
        "| Model | Pilot | Inv Halluc | Passive Night Wait | Sterile Repeat | Wasted Wood Pick | Cancelled Exec | False Claim | Double Give | Say>Act | Invalid DSL |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in reports:
        d = r["diagnostics"]
        lines.append(
            f"| **{r['model_name']}** | `{r['pilot']}` | {d['inv_hallucination_total']} | "
            f"{d['passive_night_wait_total']} | {d['sterile_repeat_total']} | {d['wasted_wood_pick_total']} | "
            f"{d['cancelled_order_exec_total']} | {d['false_claim_total']} | {d['double_give_total']} | "
            f"{d['say_after_act_total']} | {d['invalid_dsl_total']} |"
        )

    lines += ["", "## Top Critical Violation Counts", ""]
    for r in reports:
        lines.append(f"### {r['model_name']} (`{r['pilot']}`, `S_sim={r['S_sim']:.2f}%`)")
        cvc = r.get("critical_violation_counts") or {}
        if not cvc:
            lines.append("- Zero critical violations!")
        else:
            for k, v in list(cvc.items())[:12]:
                lines.append(f"- `{k}`: {v}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=f"{BENCH_VERSION} — 144-Scenario Rust Sim Evaluator")
    ap.add_argument("--url", default=None, help="Running llama-server / OpenAI server URL (e.g. http://127.0.0.1:8090)")
    ap.add_argument("--gguf", action="append", default=[], help="Optional GGUF spec 'label=/path/to/model.gguf' (repeatable)")
    ap.add_argument("--model-name", "--label", dest="model_name", default="model", help="Model label for reports")
    ap.add_argument("--pilot", choices=("legacy", "omega"), default="legacy", help="Pilot context mode")
    ap.add_argument("--subset", choices=("all", "mirror36", "quick24"), default="all", help="Scenario subset")
    ap.add_argument("--families", default=None, help="Comma-separated family filter (e.g. F01,F02,F05)")
    ap.add_argument("--workers", type=int, default=4, help="Parallel worker threads")
    ap.add_argument("--reps", type=int, default=1, help="Repetitions per scenario")
    ap.add_argument("--temp", type=float, default=0.0, help="Sampling temperature")
    ap.add_argument("--no-gbnf", action="store_true", help="Disable GBNF grammar constraint")
    ap.add_argument("--openai-api", action="store_true", help="Use OpenAI /v1/completions instead of llama-server /completion")
    ap.add_argument("--witness", action="store_true", help="Run deterministic feasible witness policy (no LLM server needed)")
    ap.add_argument("--llama-server", default=None, help="Path to llama-server binary (for --gguf)")
    ap.add_argument("--port", type=int, default=8096, help="Port when auto-spawning llama-server")
    ap.add_argument("--ngl", type=int, default=99, help="GPU layers for llama-server")
    ap.add_argument("--ctx-per-slot", type=int, default=4096, help="Context size per parallel slot")
    ap.add_argument("--out-json", type=Path, default=ROOT / "results" / "omega_sim_report.json")
    ap.add_argument("--out-md", type=Path, default=ROOT / "results" / "omega_sim_report.md")
    ap.add_argument("--out-trace", type=Path, default=None, help="Optional JSONL trace output path")
    args = ap.parse_args()

    all_sc = build_all_scenarios()
    fam_list = [x.strip() for x in args.families.split(",")] if args.families else None
    selected = select_scenarios(all_sc, subset=args.subset, families=fam_list)
    if not selected:
        raise SystemExit("No scenarios matched the requested --subset / --families filter.")

    reports: List[Dict[str, Any]] = []
    all_traces: List[Dict[str, Any]] = []

    if args.witness:
        rep, trs = evaluate_suite(
            f"{args.model_name}_witness",
            None,
            selected,
            pilot=args.pilot,
            workers=args.workers,
            reps=args.reps,
            temp=args.temp,
            use_gbnf=not args.no_gbnf,
            use_witness=True,
        )
        reports.append(rep)
        all_traces.extend(trs)
    elif args.url:
        rep, trs = evaluate_suite(
            args.model_name,
            args.url,
            selected,
            pilot=args.pilot,
            workers=args.workers,
            reps=args.reps,
            temp=args.temp,
            use_gbnf=not args.no_gbnf,
            openai_api=args.openai_api,
        )
        reports.append(rep)
        all_traces.extend(trs)
    elif args.gguf:
        llama_bin = args.llama_server or shutil.which("llama-server")
        if not llama_bin:
            for cand in (
                "/workspace/llama.cpp/build/bin/llama-server",
                r"C:\Users\noanh\Desktop\Dev\localai\llama.cpp\llama-server.exe",
                r"C:\Users\noanh\Downloads\minecraft-autonome\tools\llama-cpp\llama-server.exe",
            ):
                if os.path.exists(cand):
                    llama_bin = cand
                    break
        if not llama_bin:
            raise FileNotFoundError("llama-server binary not found; pass --llama-server or --url")
        for spec in args.gguf:
            lbl, p_str = spec.split("=", 1) if "=" in spec else (Path(spec).stem, spec)
            gp = Path(p_str)
            if not gp.exists():
                print(f"[OMEGA SIM] SKIP missing checkpoint: {gp}", flush=True)
                continue
            proc = start_llama_server(
                llama_bin, gp, port=args.port, parallel=args.workers, ngl=args.ngl, ctx_per_slot=args.ctx_per_slot
            )
            try:
                rep, trs = evaluate_suite(
                    lbl.strip(),
                    f"http://127.0.0.1:{args.port}",
                    selected,
                    pilot=args.pilot,
                    workers=args.workers,
                    reps=args.reps,
                    temp=args.temp,
                    use_gbnf=not args.no_gbnf,
                    openai_api=args.openai_api,
                )
                reports.append(rep)
                all_traces.extend(trs)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except Exception:
                    proc.kill()
                time.sleep(1.0)
    else:
        raise SystemExit("Provide --url, --gguf, or --witness.")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    trace_path = args.out_trace or args.out_json.with_name(args.out_json.stem + "_traces.jsonl")
    trace_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "benchmark": BENCH_VERSION,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "subset": args.subset,
        "families_filter": fam_list,
        "reports": reports,
    }
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md = format_markdown_report(reports)
    args.out_md.write_text(md, encoding="utf-8")
    with trace_path.open("w", encoding="utf-8") as tf:
        for tr in all_traces:
            tf.write(json.dumps(tr, ensure_ascii=False) + "\n")

    print("\n" + md, flush=True)
    print(
        f"\n[OMEGA SIM] Saved JSON  -> {args.out_json}\n"
        f"[OMEGA SIM] Saved MD    -> {args.out_md}\n"
        f"[OMEGA SIM] Saved Trace -> {trace_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
