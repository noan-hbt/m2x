"""Mode 1 — Live Minecraft 1.21.11 Teacher Proxy (`GPT-6.2-Sol` via Codex CLI).

Exposes a local OpenAI-compatible + `/completion` HTTP server so `bench/live.py`
can play on the real Minecraft 1.21.11 server with `gpt-6.2-sol` as Maax's brain,
validating every single turn with `dsl/parse.py` and logging traces automatically.

Usage (Live Play):
    # Terminal 1: start the GPT-6.2-Sol teacher proxy
    sim/.venv/Scripts/python.exe datagen/teacher_live_proxy.py --port 8095 --model gpt-6.2-sol --effort low

    # Terminal 2: launch bench/live.py pointing at the proxy (ZERO edits to frozen bench/)
    $env:M2X_LLAMA_URL = "http://127.0.0.1:8095"
    sim/.venv/Scripts/python.exe bench/live.py --brain k2:nogbnf --view --near ZeiK_0 --dash 8766

Usage (Convert any recorded live_*.txt log into v5_gate-clean SFT JSONL):
    sim/.venv/Scripts/python.exe datagen/teacher_live_proxy.py --convert-log results/live_YYYYMMDD-HHMMSS.txt --out data/teacher_v6/live_sft_gpt62.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "datagen"))
sys.path.insert(0, str(ROOT / "dsl"))

import parse  # noqa: E402
from teacher_codex_core import (  # noqa: E402
    FORBIDDEN_PREFIXES,
    MODEL_PREFIXES,
    TEACHER_SYSTEM,
    find_codex_bin,
    generate_teacher_turn,
)

FORBIDDEN_NAMES_RE = re.compile(
    r"\b(?:Lina|Tomy|Sam|Kev|Camille|Remy|Eva|Lucas|Clara|Paul|Emma|Alice|Bob)\b"
)


def _extract_stream_from_chat(messages: List[Dict[str, Any]]) -> Tuple[str, List[str]]:
    """Extract M2X stream lines from OpenAI chat messages sent by bench/brains.py."""
    sys_parts: List[str] = []
    user_parts: List[str] = []
    for m in messages:
        role = m.get("role", "")
        content = str(m.get("content") or "")
        if role == "system":
            sys_parts.append(content)
        elif role == "user":
            user_parts.append(content)
    raw_user = "\n".join(user_parts).strip()
    if raw_user.endswith("(ton tour)"):
        raw_user = raw_user[: -len("(ton tour)")].rstrip()
    lines = [l for l in raw_user.split("\n") if l.strip()]
    return ("\n".join(sys_parts).strip(), lines)


def _extract_stream_from_prompt(prompt: str) -> List[str]:
    return [l for l in prompt.replace("\r\n", "\n").split("\n") if l.strip()]


class TeacherProxyState:
    def __init__(self, model: str, effort: str, max_retries: int, trace_path: Path):
        self.model = model
        self.effort = effort
        self.max_retries = max_retries
        self.trace_path = trace_path
        self.codex_bin = find_codex_bin()
        self.lock = threading.Lock()
        self.turn_count = 0
        self.ok_count = 0
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)

    def handle_stream(self, stream_lines: List[str], endpoint: str) -> Dict[str, Any]:
        res = generate_teacher_turn(
            stream_lines,
            ctx=None,
            system_prompt=TEACHER_SYSTEM,
            model=self.model,
            effort=self.effort,
            max_retries=self.max_retries,
            codex_bin=self.codex_bin,
        )
        with self.lock:
            self.turn_count += 1
            if res.ok:
                self.ok_count += 1
            rec = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "turn_idx": self.turn_count,
                "endpoint": endpoint,
                "model": self.model,
                "effort": self.effort,
                "ok": res.ok,
                "retries": res.retries,
                "ms": round(res.ms, 1),
                "error": res.error,
                "stream_tail": stream_lines[-30:],
                "turn": res.text,
            }
            with open(self.trace_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            first_act = next((l for l in res.text.split("\n") if l.startswith(("<act>", "<q>", "<say>"))), "<eot>")
            print(
                f"[teacher-live #{self.turn_count}] ok={res.ok} retries={res.retries} "
                f"{res.ms/1000:.2f}s | {first_act[:110]}",
                flush=True,
            )
        return {
            "text": res.text,
            "ok": res.ok,
            "ms": res.ms,
            "retries": res.retries,
            "error": res.error,
        }


def make_handler(state: TeacherProxyState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return  # silence default stderr HTTP access spam

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.startswith("/health"):
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": state.model,
                        "effort": state.effort,
                        "turns": state.turn_count,
                        "ok_turns": state.ok_count,
                    },
                )
            elif self.path.startswith("/v1/models"):
                self._send_json(
                    200,
                    {"object": "list", "data": [{"id": state.model, "object": "model"}]},
                )
            else:
                self._send_json(404, {"error": f"unknown path {self.path}"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            body_raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(body_raw.decode("utf-8", errors="replace"))
            except Exception as e:
                self._send_json(400, {"error": f"invalid json: {e}"})
                return

            if self.path.startswith("/v1/chat/completions"):
                _, stream_lines = _extract_stream_from_chat(body.get("messages") or [])
                out = state.handle_stream(stream_lines, "/v1/chat/completions")
                text = out["text"]
                resp = {
                    "id": f"chatcmpl-m2x-teacher-{int(time.time()*1000)}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": state.model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": sum(len(l) // 4 + 1 for l in stream_lines),
                        "completion_tokens": max(1, len(text) // 4),
                        "total_tokens": sum(len(l) // 4 + 1 for l in stream_lines) + max(1, len(text) // 4),
                    },
                }
                self._send_json(200, resp)
                return

            if self.path.startswith("/completion"):
                stream_lines = _extract_stream_from_prompt(str(body.get("prompt") or ""))
                out = state.handle_stream(stream_lines, "/completion")
                text = out["text"]
                # bench/brains.py M2XBrain appends `<eot>` if stopping_word == "<eot>"
                content = text
                if content.rstrip().endswith("<eot>"):
                    content = content.rstrip()[: -len("<eot>")].rstrip("\n")
                resp = {
                    "content": content,
                    "stop": True,
                    "stop_type": "word",
                    "stopping_word": "<eot>",
                    "tokens_predicted": max(1, len(text) // 4),
                    "tokens_evaluated": sum(len(l) // 4 + 1 for l in stream_lines),
                }
                self._send_json(200, resp)
                return

            self._send_json(404, {"error": f"unknown endpoint {self.path}"})

    return Handler


def convert_live_log_to_v6(
    log_path: Path,
    out_path: Path,
    *,
    family: str = "teacher_gpt62_live",
    max_window_chars: int = 12000,
) -> Dict[str, Any]:
    """Convert a real `results/live_*.txt` teacher session into v5_gate-clean SFT JSONL.

    Splits on `<world>` blocks (or size windows), verifies every DSL line with `dsl/parse.py`,
    drops consecutive same-action failure loops and `<res> invalid` turns, and replaces any
    accidental forbidden bench player names.
    """
    raw_lines = [l.rstrip("\r\n") for l in open(log_path, encoding="utf-8", errors="replace")]
    # Split into <world> chunks (live.py emits <world> on compaction too)
    episodes: List[List[str]] = []
    cur: List[str] = []
    for line in raw_lines:
        if line.strip() == "<world>" and cur:
            episodes.append(cur)
            cur = [line]
        else:
            cur.append(line)
    if cur:
        episodes.append(cur)

    kept_records: List[Dict[str, Any]] = []
    dropped_turns = 0
    total_turns = 0

    for ep_idx, ep_lines in enumerate(episodes):
        # Scrub any forbidden bench names if a human player happened to type one
        clean_ep: List[str] = []
        in_obs = False
        cur_turn: List[str] = []
        last_failed_act: Optional[Tuple[str, str]] = None
        masked_turn_indices: List[int] = []
        turn_idx_in_ep = 0

        def flush_turn(t_lines: List[str], next_res: Optional[str]) -> bool:
            nonlocal dropped_turns, total_turns, last_failed_act, turn_idx_in_ep
            if not t_lines:
                return False
            total_turns += 1
            if t_lines[-1] != "<eot>":
                t_lines = t_lines + ["<eot>"]
            pt = parse.parse_turn("\n".join(t_lines), ctx=None)
            if not pt.get("ok"):
                dropped_turns += 1
                return False
            # Enforce no <say> after <act>/<q>
            seen_act = False
            act_line = ""
            for tl in t_lines:
                if tl.startswith(("<act>", "<q>")):
                    seen_act = True
                    if tl.startswith("<act>"):
                        act_line = tl
                elif tl.startswith(("<say>", "<say @")) and seen_act:
                    dropped_turns += 1
                    return False
            # Filter `<res> invalid` or repeated identical failed <act>
            if next_res:
                if next_res.startswith("<res> invalid"):
                    dropped_turns += 1
                    return False
                parts = next_res.split()
                if len(parts) >= 4 and parts[1] in ("failed", "partial", "interrupted") and act_line:
                    sig = (act_line, parts[3])
                    if last_failed_act == sig:
                        dropped_turns += 1
                        return False
                    last_failed_act = sig
                    # Mask failed turn so SFT only learns recovery, not the mistake!
                    masked_turn_indices.append(turn_idx_in_ep)
                else:
                    last_failed_act = None
            clean_ep.extend(t_lines)
            turn_idx_in_ep += 1
            return True

        i = 0
        while i < len(ep_lines):
            line = FORBIDDEN_NAMES_RE.sub("Noan", ep_lines[i])
            s = line.strip()
            if s == "<obs>":
                if cur_turn:
                    flush_turn(cur_turn, None)
                    cur_turn = []
                in_obs = True
                clean_ep.append(line)
                i += 1
                continue
            if s == "</obs>":
                in_obs = False
                clean_ep.append(line)
                i += 1
                continue
            if in_obs:
                clean_ep.append(line)
                i += 1
                continue
            if s.startswith(MODEL_PREFIXES):
                cur_turn.append(s)
                if s == "<eot>":
                    next_res = ep_lines[i + 1].strip() if (i + 1 < len(ep_lines) and ep_lines[i + 1].strip().startswith("<res>")) else None
                    ok = flush_turn(cur_turn, next_res)
                    cur_turn = []
                    if not ok and next_res:
                        # Skip the rejected turn's <res> and immediate <ev> surprise
                        i += 2
                        while i < len(ep_lines) and ep_lines[i].strip().startswith("<ev> surprise"):
                            i += 1
                        continue
                i += 1
                continue
            if cur_turn:
                flush_turn(cur_turn, None)
                cur_turn = []
            if not s.startswith("<res> invalid"):
                clean_ep.append(line)
            i += 1

        if cur_turn:
            flush_turn(cur_turn, None)

        text = "\n".join(clean_ep).strip()
        if "<obs>" in text and "<act>" in text and len(text) >= 200:
            # Cap oversized episodes cleanly on <eot> boundaries if needed
            if len(text) > max_window_chars:
                text = text[:max_window_chars]
                cut = text.rfind("\n<eot>")
                if cut > 200:
                    text = text[: cut + len("\n<eot>")]
            rec: Dict[str, Any] = {
                "text": text,
                "family": family,
                "source_log": log_path.name,
                "episode_idx": ep_idx,
            }
            if masked_turn_indices:
                rec["masked_turn_indices"] = masked_turn_indices
            kept_records.append(rec)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as f:
        for r in kept_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "log": str(log_path),
        "out": str(out_path),
        "episodes_written": len(kept_records),
        "total_turns": total_turns,
        "dropped_turns": dropped_turns,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="GPT-6.2-Sol Live Minecraft Teacher Proxy & Log Converter")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--trace-out", type=Path, default=None)
    ap.add_argument("--convert-log", type=Path, default=None, help="Convert a live_*.txt log to v6 SFT JSONL and exit")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "teacher_v6" / "live_sft_gpt62.jsonl")
    args = ap.parse_args()

    if args.convert_log:
        stats = convert_live_log_to_v6(args.convert_log, args.out)
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return

    trace_path = args.trace_out or (
        ROOT / "data" / "teacher_v6" / f"live_turns_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    )
    state = TeacherProxyState(
        model=args.model,
        effort=args.effort,
        max_retries=args.max_retries,
        trace_path=trace_path,
    )
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"[M2X Teacher Live Proxy] http://{args.host}:{args.port} | model={args.model} effort={args.effort}", flush=True)
    print(f"[M2X Teacher Live Proxy] Trace JSONL -> {trace_path}", flush=True)
    print(
        f"[M2X Teacher Live Proxy] Lance ensuite :\n"
        f'  $env:M2X_LLAMA_URL="http://{args.host}:{args.port}"; '
        f".\\sim\\.venv\\Scripts\\python.exe bench\\live.py --brain k2:nogbnf --view --near ZeiK_0 --dash 8766",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[M2X Teacher Live Proxy] Arrete proprement.", flush=True)


if __name__ == "__main__":
    main()
