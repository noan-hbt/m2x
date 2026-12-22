"""M2X OMEGA v7.1 — One-Command Live Minecraft 1.21.11 Test Harness (OVH DE1 API).

Opens an encrypted SSH tunnel (`127.0.0.1:8090 -> DE1_VM:127.0.0.1:8080`), waits
for `llama-server` `/health`, optionally starts the local MC `1.21.11` server
(`server/server.jar`) if not already running, and runs `omega_v7/live_pilot.py`
with `--brain m2x --view --dash 8765` (default `M2X_LLAMA_URL=http://127.0.0.1:8090`).

Usage:
  sim\\.venv\\Scripts\\python.exe omega_v7/run_v71_live_harness.py
  sim\\.venv\\Scripts\\python.exe omega_v7/run_v71_live_harness.py --near TonPseudo --temp 0.2
  sim\\.venv\\Scripts\\python.exe omega_v7/run_v71_live_harness.py --api-only   # just open SSH tunnel + healthcheck
  sim\\.venv\\Scripts\\python.exe omega_v7/run_v71_live_harness.py --no-server  # reuse running MC server
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent


def _port_open(host: str, port: int, timeout: float = 0.8) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _read_mc_port() -> int:
    props = ROOT / "server" / "server.properties"
    if props.is_file():
        for line in props.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("server-port="):
                try:
                    return int(line.split("=", 1)[1].strip())
                except ValueError:
                    pass
    return 25570


def _detect_vm_ip(override: str) -> str:
    if override:
        return override.strip()
    meta_p = ROOT / "runs" / "ovh_v71_api_de1.json"
    if meta_p.is_file():
        d = json.loads(meta_p.read_text(encoding="utf-8"))
        for ip in d.get("ipAddresses") or []:
            if ip.get("version") == 4 and ip.get("type") == "public":
                return str(ip["ip"])
    raise SystemExit("ERROR: Missing VM IP. Pass --vm-ip <IP> or ensure runs/ovh_v71_api_de1.json contains public IPv4.")


def _wait_health(url: str, timeout_s: float = 90.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=4) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1.5)
    return False


def _find_python() -> str:
    venv_py = ROOT / "sim" / ".venv" / "Scripts" / "python.exe"
    if venv_py.is_file():
        return str(venv_py)
    return sys.executable


def _find_java() -> str:
    import shutil
    candidates = [
        ROOT / "server" / "jre21" / "bin" / "java.exe",
        ROOT / "server" / "jre21" / "bin" / "java",
        ROOT / "jre21" / "bin" / "java.exe",
        ROOT / "jre21" / "bin" / "java",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Packages" / "Microsoft.4297127D64EC6_8wekyb3d8bbwe" / "LocalCache" / "Local" / "runtime" / "java-runtime-delta" / "windows-x64" / "java-runtime-delta" / "bin" / "java.exe",
    ]
    for p in candidates:
        if p.is_file():
            return str(p)
    found = shutil.which("java")
    if found:
        return found
    raise SystemExit("ERROR: Java 21 not found. Install Java 21 or place under m2x/jre21/bin/java.exe.")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="M2X OMEGA v7.1 Live Test Harness (OVH DE1 SSH tunnel + MC 1.21.11)")
    ap.add_argument("--vm-ip", default="", help="OVH DE1 API VM public IPv4 (auto-read from runs/ovh_v71_api_de1.json)")
    ap.add_argument("--ssh-user", default="ubuntu")
    ap.add_argument("--ssh-key", default=str(Path.home() / ".ssh" / "id_ed25519"))
    ap.add_argument("--local-api-port", type=int, default=8090)
    ap.add_argument("--remote-api-port", type=int, default=8080)
    ap.add_argument("--mc-host", default="127.0.0.1")
    ap.add_argument("--mc-port", type=int, default=0, help="0 = auto from server/server.properties")
    ap.add_argument("--user", default="Maax")
    ap.add_argument("--near", default="", help="TP bot next to your Minecraft username on join")
    ap.add_argument("--profile", default="default")
    ap.add_argument("--temp", type=float, default=0.15)
    ap.add_argument("--dash", type=int, default=8765)
    ap.add_argument("--no-gbnf", action="store_true")
    ap.add_argument("--no-server", action="store_true", help="Do not launch local server/server.jar")
    ap.add_argument("--api-only", action="store_true", help="Keep SSH tunnel open without launching MC bot")
    ap.add_argument("--journal", default="", help="Optional JSON path to save live episode")
    args = ap.parse_args(argv)

    vm_ip = _detect_vm_ip(args.vm_ip)
    mc_port = args.mc_port or _read_mc_port()
    api_url = f"http://127.0.0.1:{args.local_api_port}"

    procs: list[subprocess.Popen] = []
    try:
        # 1. Start SSH tunnel (127.0.0.1:8090 -> VM:127.0.0.1:8080) if not already forwarded
        if _port_open("127.0.0.1", args.local_api_port):
            print(f"[tunnel] Port {args.local_api_port} already open; reusing existing endpoint.", flush=True)
        else:
            ssh_cmd = [
                "ssh",
                "-N",
                "-o", "StrictHostKeyChecking=accept-new",
                "-o", "ServerAliveInterval=30",
                "-o", "ServerAliveCountMax=3",
                "-o", "ExitOnForwardFailure=yes",
                "-i", args.ssh_key,
                "-L", f"127.0.0.1:{args.local_api_port}:127.0.0.1:{args.remote_api_port}",
                f"{args.ssh_user}@{vm_ip}",
            ]
            print(f"[tunnel] Connecting {api_url} -> {args.ssh_user}@{vm_ip}:127.0.0.1:{args.remote_api_port} ...", flush=True)
            procs.append(subprocess.Popen(ssh_cmd))

        if not _wait_health(api_url, timeout_s=90.0):
            raise SystemExit(f"ERROR: API {api_url}/health did not respond within 90s.")
        print(f"[api] OK {api_url} healthy (m2x-omega on OVH DE1)!", flush=True)

        if args.api_only:
            print(f"[api-only] Tunnel live on {api_url} (OpenAI: {api_url}/v1/chat/completions, raw: {api_url}/completion). Ctrl+C to stop.", flush=True)
            while True:
                time.sleep(5)

        # 2. Ensure local Minecraft 1.21.11 server is up
        if not args.no_server and not _port_open(args.mc_host, mc_port):
            srv_dir = ROOT / "server"
            jar = srv_dir / "server.jar"
            if not jar.is_file():
                raise SystemExit(f"ERROR: Missing {jar}")
            java_bin = _find_java()
            print(f"[mc] Starting local Minecraft 1.21.11 server ({java_bin}) on {args.mc_host}:{mc_port} ...", flush=True)
            procs.append(subprocess.Popen([java_bin, "-Xmx2G", "-Xms1G", "-jar", "server.jar", "nogui"], cwd=str(srv_dir)))
            deadline = time.monotonic() + 120.0
            while time.monotonic() < deadline and not _port_open(args.mc_host, mc_port):
                time.sleep(1.5)
            if not _port_open(args.mc_host, mc_port):
                raise SystemExit(f"ERROR: Minecraft server did not open {args.mc_host}:{mc_port} within 120s.")
            print(f"[mc] Server ready! Join localhost:{mc_port} in Minecraft 1.21.11.", flush=True)
        else:
            print(f"[mc] Using server at {args.mc_host}:{mc_port}", flush=True)

        # 3. Launch OMEGA v7 Live Pilot (spawns executor/serve.js internally via Real)
        env = os.environ.copy()
        env["M2X_LLAMA_URL"] = api_url
        env["PYTHONIOENCODING"] = "utf-8"
        py = _find_python()
        brain_spec = "m2x:nogbnf" if args.no_gbnf else "m2x"
        cmd = [
            py,
            "-u",
            str(ROOT / "omega_v7" / "live_pilot.py"),
            "--brain", brain_spec,
            "--host", args.mc_host,
            "--port", str(mc_port),
            "--user", args.user,
            "--profile", args.profile,
            "--temp", str(args.temp),
            "--dash", str(args.dash),
            "--view",
        ]
        if args.near:
            cmd.extend(["--near", args.near])
        if args.journal:
            cmd.extend(["--journal", args.journal])
        print(f"[pilot] Launching: {' '.join(cmd)}", flush=True)
        env["PYTHONUNBUFFERED"] = "1"
        popen_kw: dict = {"cwd": str(ROOT), "env": env, "stdin": subprocess.DEVNULL}
        if sys.platform == "win32":
            popen_kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kw["close_fds"] = True
        rc = subprocess.call(cmd, **popen_kw)
        return int(rc)
    except KeyboardInterrupt:
        print("\n[harness] Interrupted by user; closing cleanly.", flush=True)
        return 0
    finally:
        for p in reversed(procs):
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()


if __name__ == "__main__":
    raise SystemExit(main())
