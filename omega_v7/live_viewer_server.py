"""Unified HTTP proxy serving omega_v7/live_viewer.html (port 8766):
  GET /       -> live_viewer.html
  GET /world  -> http://127.0.0.1:8767/world (viewer_serve.js voxel & entity snapshot)
  GET /ev     -> http://127.0.0.1:8765/ev    (dash.py long-poll event stream)
  POST /chat  -> http://127.0.0.1:8767/say   (send player message directly to Maax)
"""
from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
HTML_PATH = HERE / "live_viewer.html"


def make_handler(dash_url: str, tap_url: str):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("content-type", ctype)
            self.send_header("cache-control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                return self._send(200, HTML_PATH.read_bytes(), "text/html; charset=utf-8")
            if self.path.startswith("/world"):
                try:
                    with urllib.request.urlopen(f"{tap_url}/world", timeout=4) as r:
                        return self._send(200, r.read(), "application/json")
                except Exception as exc:
                    return self._send(503, json.dumps({"ready": False, "error": str(exc)}).encode(), "application/json")
            if self.path.startswith("/ev"):
                try:
                    with urllib.request.urlopen(f"{dash_url}{self.path}", timeout=20) as r:
                        return self._send(200, r.read(), "application/json")
                except Exception as exc:
                    return self._send(503, json.dumps({"ev": [], "next": 0, "error": str(exc)}).encode(), "application/json")
            return self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path.startswith("/chat"):
                n = min(int(self.headers.get("content-length", "0") or "0"), 4096)
                raw = self.rfile.read(n) if n > 0 else b"{}"
                req = urllib.request.Request(
                    f"{tap_url}/say",
                    data=raw,
                    headers={"content-type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=5) as r:
                        return self._send(r.status, r.read(), "application/json")
                except urllib.error.HTTPError as e:
                    return self._send(e.code, e.read(), "application/json")
                except Exception as exc:
                    return self._send(503, json.dumps({"ok": False, "error": str(exc)}).encode(), "application/json")
            return self._send(404, b"not found", "text/plain")

    return H


def main() -> None:
    ap = argparse.ArgumentParser(description="M2X Live 3D World + Reflections Web Viewer")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--dash-url", default="http://127.0.0.1:8765")
    ap.add_argument("--tap-url", default="http://127.0.0.1:8767")
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(args.dash_url.rstrip("/"), args.tap_url.rstrip("/")))
    print(f"M2X Live Viewer serving on http://{args.host}:{args.port}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
