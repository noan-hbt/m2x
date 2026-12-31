"""Multi-process load-balanced HTTP pool for `lumen/lumen_hf_server.py`.

Spawns `N` independent `lumen_hf_server.py` processes on consecutive loopback
ports (`port+1 .. port+N`) so DiamondBench v1 (`--workers N`) and Phase 3.5 RL
rollout collection (`--workers N`) utilize the full 96 GB Blackwell GPU with
zero Python GIL / CUDA lock contention.

Usage:
    python3 -B -u lumen/lumen_hf_pool.py \
        --num-workers 4 --host 127.0.0.1 --port 8098 \
        --model /content/workspace/models/v11_rl_r2_hf \
        --adapters .../lumen_adapters.pt \
        --lumen-config .../lumen_config.json \
        --max-loops 4 --dtype bf16 \
        --gbnf-vocab-gguf .../m2x_lumen_v11_RL-Q8_0.gguf
"""
from __future__ import annotations

import argparse
import atexit
import json
import pathlib
import queue
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Sequence

HERE = pathlib.Path(__file__).resolve().parent
SERVER_SCRIPT = HERE / "lumen_hf_server.py"


class _WorkerPool:
    def __init__(
        self,
        *,
        host: str,
        base_port: int,
        num_workers: int,
        forward_args: List[str],
        startup_timeout: float = 180.0,
    ) -> None:
        self.host = host
        self.base_port = int(base_port)
        self.num_workers = max(1, int(num_workers))
        self.forward_args = list(forward_args)
        self.startup_timeout = float(startup_timeout)
        self.procs: List[subprocess.Popen[bytes]] = []
        self.log_files: List[Any] = []
        self.worker_urls: List[str] = []
        self.idle_q: queue.Queue[str] = queue.Queue()
        self.sample_health: Dict[str, Any] = {}
        self._closed = False

    def start(self) -> None:
        atexit.register(self.stop)
        for idx in range(self.num_workers):
            w_port = self.base_port + 1 + idx
            w_url = f"http://{self.host}:{w_port}"
            log_path = pathlib.Path(f"/tmp/lumen_pool_w{idx}_{w_port}.log")
            lf = open(log_path, "wb")
            self.log_files.append(lf)
            cmd = [
                sys.executable,
                "-B",
                "-u",
                str(SERVER_SCRIPT),
                "--host",
                self.host,
                "--port",
                str(w_port),
                *self.forward_args,
            ]
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
            self.procs.append(proc)
            self.worker_urls.append(w_url)
            print(
                f"[lumen_hf_pool] spawned worker {idx}/{self.num_workers} pid={proc.pid} url={w_url} log={log_path}",
                flush=True,
            )
            if idx + 1 < self.num_workers:
                time.sleep(1.0)

        t0 = time.perf_counter()
        ready: set[int] = set()
        while len(ready) < self.num_workers:
            if time.perf_counter() - t0 > self.startup_timeout:
                self.stop()
                raise TimeoutError(
                    f"Timed out after {self.startup_timeout:.0f}s waiting for {self.num_workers} workers"
                )
            for idx, (proc, w_url) in enumerate(zip(self.procs, self.worker_urls)):
                if idx in ready:
                    continue
                rc = proc.poll()
                if rc is not None:
                    self.stop()
                    log_p = pathlib.Path(f"/tmp/lumen_pool_w{idx}_{self.base_port + 1 + idx}.log")
                    tail = ""
                    if log_p.is_file():
                        tail = "\n".join(
                            log_p.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
                        )
                    raise RuntimeError(
                        f"Worker {idx} ({w_url}) exited early with rc={rc}.\n{tail}"
                    )
                try:
                    with urllib.request.urlopen(f"{w_url}/health", timeout=1.5) as resp:
                        if resp.status == 200:
                            health = json.loads(resp.read().decode("utf-8"))
                            if not self.sample_health:
                                self.sample_health = health
                            ready.add(idx)
                            self.idle_q.put(w_url)
                except Exception:
                    pass
            if len(ready) < self.num_workers:
                time.sleep(0.5)

        elapsed = time.perf_counter() - t0
        print(
            f"[lumen_hf_pool] all {self.num_workers} workers READY in {elapsed:.1f}s "
            f"gbnf_ready={self.sample_health.get('gbnf_ready', False)}",
            flush=True,
        )

    def stop(self) -> None:
        if self._closed:
            return
        self._closed = True
        for proc in self.procs:
            if proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
        deadline = time.time() + 5.0
        for proc in self.procs:
            remaining = max(0.05, deadline - time.time())
            if proc.poll() is None:
                try:
                    proc.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                        proc.wait(timeout=2.0)
                    except Exception:
                        pass
        for lf in self.log_files:
            try:
                lf.close()
            except Exception:
                pass
        print(f"[lumen_hf_pool] stopped {len(self.procs)} workers", flush=True)


def make_pool_handler(pool: _WorkerPool):
    class _PoolHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path.rstrip("/") in ("/health", "/v1/models", ""):
                self._send_json(200, {
                    "status": "ok",
                    "model": pool.sample_health.get("model", "lumen_retro_looped_v2"),
                    "pool_workers": pool.num_workers,
                    "idle_workers": pool.idle_q.qsize(),
                    "max_loops": pool.sample_health.get("max_loops"),
                    "diff_attn_version": pool.sample_health.get("diff_attn_version"),
                    "use_uploop_gates": pool.sample_health.get("use_uploop_gates"),
                    "slots_enabled": pool.sample_health.get("slots_enabled"),
                    "gbnf_ready": pool.sample_health.get("gbnf_ready", False),
                    "worker_health": pool.sample_health,
                })
                return
            self._send_json(404, {"error": f"unknown path: {self.path}"})

        def do_POST(self) -> None:
            if not (self.path.startswith("/completion") or self.path.startswith("/v1/completions")):
                self._send_json(404, {"error": f"unknown endpoint: {self.path}"})
                return
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            w_url = pool.idle_q.get()
            try:
                req = urllib.request.Request(
                    f"{w_url}{self.path}",
                    data=raw_body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=300) as resp:
                        resp_body = resp.read()
                        status = resp.status
                except urllib.error.HTTPError as he:
                    resp_body = he.read()
                    status = he.code
                except Exception as exc:
                    self._send_json(502, {"error": f"worker {w_url} failed: {exc}"})
                    return
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(resp_body)))
                self.end_headers()
                self.wfile.write(resp_body)
            finally:
                pool.idle_q.put(w_url)

    return _PoolHandler


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Multi-process pool proxy for lumen_hf_server.py")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--startup-timeout", type=float, default=180.0)
    args, forward_args = ap.parse_known_args(argv)

    pool = _WorkerPool(
        host=args.host,
        base_port=int(args.port),
        num_workers=int(args.num_workers),
        forward_args=list(forward_args),
        startup_timeout=float(args.startup_timeout),
    )

    def _handle_sig(_signum: int, _frame: Any) -> None:
        pool.stop()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    pool.start()
    srv = ThreadingHTTPServer((args.host, int(args.port)), make_pool_handler(pool))
    print(
        f"[lumen_hf_pool] proxy listening on http://{args.host}:{args.port} "
        f"(workers={pool.num_workers})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        srv.server_close()
        pool.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
