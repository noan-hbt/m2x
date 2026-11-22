"""Live training dashboard for rl/ppo.py runs (read-only).

    sft/.venv/Scripts/python rl/dash.py            # http://127.0.0.1:8790 , all runs in rl/runs/

Serves rl/dash.html; the page polls /api/log?run=X every few seconds (log.jsonl rows) and /api/best?run=X
(the latest best episode from episodes.jsonl: seed + action/result history).
"""
import argparse, json, os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")


def read_jsonl(path):
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # line being written
    return rows


def last_best(path):
    best = None
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if '"best": true' in line:
                    best = line
    return json.loads(best) if best else None


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, body, ctype="application/json"):
        b = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(200)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        run = os.path.basename(q.get("run", ""))
        if u.path == "/":
            with open(os.path.join(HERE, "dash.html"), "rb") as f:
                return self._send(f.read(), "text/html")
        if u.path == "/api/runs":
            runs = sorted((d for d in os.listdir(RUNS) if os.path.exists(os.path.join(RUNS, d, "log.jsonl"))),
                          key=lambda d: -os.path.getmtime(os.path.join(RUNS, d, "log.jsonl"))) if os.path.isdir(RUNS) else []
            return self._send(json.dumps(runs))
        if u.path == "/api/log":
            rows = read_jsonl(os.path.join(RUNS, run, "log.jsonl"))
            # keep the latest row per step count (resumes can rewrite a range)
            # after a resume the moving averages restart from a few episodes: hide those warm-up rows
            by, prev_el, warm = {}, -1.0, False
            for r in rows:
                el = r.get("elapsed_min", 0)
                if el < prev_el:
                    warm = True  # old logs without n_ep: elapsed restarted at the resume
                prev_el = el
                if warm and el >= 1.5:
                    warm = False
                if warm or r.get("n_ep", 500) < 200:
                    continue
                by[r["steps"]] = r
            return self._send(json.dumps([by[k] for k in sorted(by)]))
        if u.path == "/api/best":
            return self._send(json.dumps(last_best(os.path.join(RUNS, run, "episodes.jsonl"))))
        self.send_error(404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    print(f"dashboard on http://{a.host}:{a.port}", flush=True)
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()


if __name__ == "__main__":
    main()
