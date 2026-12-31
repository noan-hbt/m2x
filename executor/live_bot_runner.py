"""Multi-instance Live Minecraft 1.21.11 Bot Runner (drives `executor/serve.js`).

Connects one M2X bot (e.g. `Maax_v11`, `Maax_R1`, `Maax_R2`, `Maax_MoE`) to a live
Minecraft 1.21.11 server and queries ANY `/completion` HTTP endpoint (`llama-server`,
`lumen_hf_server.py`, `lumen_hf_pool.py`, or `moe_upcycle.py`).

Usage:
    python3 -B -u executor/live_bot_runner.py \
        --user Maax_v11 --server http://127.0.0.1:8081 \
        --mc-host 127.0.0.1 --mc-port 25570 \
        --use-gbnf --max-turns 0
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dsl"))

import gbnf as static_gbnf  # noqa: E402
import parse as dsl_parse  # noqa: E402

try:
    from lumen.dynamic_gbnf import build_dynamic_gbnf
    HAS_DYNAMIC_GBNF = True
except Exception:
    HAS_DYNAMIC_GBNF = False


class _Bridge:
    def __init__(self, mc_host: str, mc_port: int, user: str) -> None:
        self.proc = subprocess.Popen(
            ["node", str(ROOT / "executor" / "serve.js"), "--host", mc_host, "--port", str(mc_port), "--user", user],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            cwd=str(ROOT),
        )
        self._id = 0
        line = self.proc.stdout.readline() if self.proc.stdout else ""
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"serve.js exited before ready: {err[:400]}")
        msg = json.loads(line)
        if not msg.get("ready"):
            raise RuntimeError(f"Unexpected ready message: {msg}")

    def call(self, op: str, **kw: Any) -> Dict[str, Any]:
        self._id += 1
        req = {"id": self._id, "op": op, **kw}
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        raw = self.proc.stdout.readline()
        if not raw:
            raise RuntimeError("serve.js closed stdout")
        return json.loads(raw)

    def close(self) -> None:
        try:
            self.call("quit")
        except Exception:
            pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=3)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def _post_completion(url: str, prompt: str, *, n_predict: int, temp: float, grammar: Optional[str]) -> str:
    payload: Dict[str, Any] = {
        "prompt": prompt,
        "n_predict": int(n_predict),
        "temperature": float(temp),
        "top_k": 1 if temp <= 0.0 else 40,
        "cache_prompt": True,
        "stop": ["<eot>"],
    }
    if grammar:
        payload["grammar"] = grammar
    req = urllib.request.Request(
        url.rstrip("/") + "/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    txt = str(body.get("content") or "").rstrip()
    if not txt.endswith("<eot>"):
        txt = txt + "\n<eot>"
    return txt.strip()


def _build_grammar(state: Dict[str, Any], players: List[str], *, dynamic: bool) -> Optional[str]:
    if dynamic and HAS_DYNAMIC_GBNF:
        try:
            inv = state.get("inventory") or state.get("inv") or {}
            owned = [k for k, v in inv.items() if int(v or 0) > 0] if isinstance(inv, dict) else []
            g_state = {
                "owned_items": owned,
                "nearby_players": players,
                "authorized_players": [],
                "refs": {"b": 8, "e": 8, "c": 4},
                "places": [],
                "routines": [],
                "blueprints": [],
            }
            return build_dynamic_gbnf(g_state).grammar
        except Exception:
            pass
    try:
        return static_gbnf.turn_grammar({
            "refs": {"b": 8, "e": 8, "c": 4},
            "players": players,
            "places": [],
            "routines": [],
            "blueprints": [],
        })
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--server", required=True)
    ap.add_argument("--mc-host", default="127.0.0.1")
    ap.add_argument("--mc-port", type=int, default=25570)
    ap.add_argument("--temp", type=float, default=0.2)
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--use-gbnf", action="store_true")
    ap.add_argument("--dynamic-gbnf", action="store_true")
    ap.add_argument("--sleep-s", type=float, default=1.5)
    ap.add_argument("--history-lines", type=int, default=80)
    ap.add_argument(
        "--goal",
        default="Recolte du bois, craft une crafting_table, fabrique une pioche en bois puis en pierre, mine du charbon et du fer, trouve a manger et construis un abri.",
    )
    args = ap.parse_args()

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] [{args.user}] {msg}", flush=True)

    while True:
        br: Optional[_Bridge] = None
        try:
            log(f"connecting to MC {args.mc_host}:{args.mc_port} -> LLM {args.server}")
            br = _Bridge(args.mc_host, args.mc_port, args.user)
            log("spawned and ready!")
            history: List[str] = [
                f"<world> mode=survival ; bot={args.user} ; server=mc_1_21_11 ; players=online",
                f"<chat Player> {args.goal}",
            ]
            last_reply = ""
            idle_streak = 0
            while True:
                obs_r = br.call("obs")
                evs_r = br.call("events")
                heard_r = br.call("heard")
                players_r = br.call("players")
                st_r = br.call("state")

                obs_line = str(obs_r.get("obs") or "").strip()
                players = list(players_r.get("players") or [])
                heard = list(heard_r.get("lines") or [])
                events = list(evs_r.get("events") or [])
                state = st_r.get("state") or {}

                for e in events:
                    history.append(str(e))
                for h in heard:
                    history.append(str(h))
                if obs_line:
                    history.append(obs_line)
                if idle_streak >= 2:
                    history.append(f"<chat Player> {args.user}, passe a l'action maintenant : commence par chercher du bois ou explorer autour de toi.")
                    idle_streak = 0
                if len(history) > args.history_lines:
                    history = history[:2] + history[-(args.history_lines - 2):]

                prompt = "\n".join(history) + "\n"
                gram = _build_grammar(state, players, dynamic=bool(args.dynamic_gbnf)) if (args.use_gbnf or args.dynamic_gbnf) else None

                t0 = time.perf_counter()
                reply = _post_completion(args.server, prompt, n_predict=args.n_predict, temp=args.temp, grammar=gram)
                ms = (time.perf_counter() - t0) * 1000.0
                log(f"({ms:.0f}ms) {reply.replace(chr(10), ' | ')}")

                has_act = any(ln.strip().startswith("<act>") for ln in reply.splitlines())
                if (not has_act) or (reply == last_reply):
                    idle_streak += 1
                else:
                    idle_streak = 0
                last_reply = reply

                for ln in reply.splitlines():
                    s = ln.strip()
                    if not s:
                        continue
                    history.append(s)
                    if s.startswith(("<say", "<act>", "<q>", "<meta>")):
                        res = br.call("do", line=s)
                        out_lines = res.get("out") or []
                        if isinstance(out_lines, list):
                            for ol in out_lines:
                                ol_s = str(ol).strip()
                                if ol_s:
                                    history.append(ol_s)
                                    if ol_s.startswith("<res>"):
                                        log(f"  -> {ol_s}")
                        elif out_lines:
                            history.append(str(out_lines))
                time.sleep(max(0.2, args.sleep_s))
        except KeyboardInterrupt:
            if br:
                br.close()
            return 0
        except Exception as exc:
            log(f"ERR: {exc} (reconnecting in 5s)")
            if br:
                br.close()
            time.sleep(5.0)


if __name__ == "__main__":
    raise SystemExit(main())
