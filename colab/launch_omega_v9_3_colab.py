#!/usr/bin/env python3
"""M2X OMEGA v9.3 — 1-Command Cloud-Autonomous Colab Ultra Launcher (H100 / A100).

Runs `$HOME/.local/bin/colab` natively inside WSL2 (`wsl -d Ubuntu-24.04`)
adapted from `colab/launch_genesis_v5_colab.py`.

Core guarantees:
  1. Single-pass GPU allocation: `H100 -> A100 (--high-mem)` (zero sniping,
     `COLAB_CLI_ASSIGN_RETRIES=0`, 45s timeout).
  2. Explicitly verifies `sim/data/mc.json` is inside the upload tarball while
     stripping secrets (`ovh_s3_creds.json`, `.ovh.conf`) and giant weights.
  3. Mounts Google Drive -> `/content/drive/MyDrive/M2X/omega_v9_3/`, launches
     `colab/run_colab_omega_v9_3_ultra.sh` in detached `tmux` (`m2x_v9_3`), and
     attaches a BUSY Jupyter kernel watcher cell calling
     `google.colab.runtime.unassign()` after `DONE` + Drive sync (0 CU wasted!).

Usage:
  python colab/launch_omega_v9_3_colab.py --check-auth
  python colab/launch_omega_v9_3_colab.py --bundle-only
  python colab/launch_omega_v9_3_colab.py --launch
  python colab/launch_omega_v9_3_colab.py --status
  python colab/launch_omega_v9_3_colab.py --pull
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WSL_DISTRO = "Ubuntu-24.04"
DEFAULT_COLAB_BIN = os.environ.get("COLAB_BIN", "colab")
DEFAULT_BUNDLE_PATH = ROOT / "runs" / "m2x_v9_3_bundle.tar.gz"
SESSION_STATE_FILE = ROOT / "runs" / "omega_v9_3_session.json"
DRIVE_ROOT = "/content/drive/MyDrive/M2X/omega_v9_3"
TMUX_SESSION = "m2x_v9_3"
REQUIRED_TAR_MEMBER = "sim/data/mc.json"

# Single-pass best-first order: H100 -> A100 High-Mem (zero sniping!)
GPU_TIERS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("H100", ()),
    ("A100", ("--high-mem",)),
)
ALLOC_TIMEOUT_SEC = 45
MAX_BUNDLE_MB = 60.0

EXCLUDED_TOP_DIRS = {
    ".commandcode",
    "models",
    "node_modules",
    "server",
    "runs",
    "results",
    "datapack",
    ".git",
    ".venv",
    "venv",
    "out",
    "dist",
    "build",
    "__pycache__",
}
EXCLUDED_SUBPATHS = {
    "sim/target",
    "sim/.venv",
}
EXCLUDED_DIR_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    ".git",
    ".opencode_runner",
}
EXCLUDED_EXTENSIONS = {
    ".gguf",
    ".safetensors",
    ".pt",
    ".pth",
    ".ckpt",
    ".bin",
    ".pyc",
    ".pyo",
    ".tar",
    ".gz",
    ".tgz",
    ".zip",
    ".jar",
    ".mca",
    ".log",
}
EXCLUDED_FILE_NAMES = {
    ".DS_Store",
    "Thumbs.db",
    "package-lock.json",
    "ovh_s3_creds.json",
    ".ovh_s3_creds.json",
    ".ovh.conf",
}


def win_to_wsl_path(path: Path) -> str:
    resolved = path.resolve()
    s = str(resolved)
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:].replace(chr(92), '/')}"
    return s.replace("\\", "/")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_wsl_colab(
    colab_args: Sequence[str],
    *,
    distro: str = DEFAULT_WSL_DISTRO,
    colab_bin: str = DEFAULT_COLAB_BIN,
    env_extra: Optional[Dict[str, str]] = None,
    timeout: Optional[int] = None,
    interactive: bool = False,
) -> subprocess.CompletedProcess[str]:
    env_assigns = [f"{k}={v}" for k, v in (env_extra or {}).items()]
    cmd: List[str] = [
        "wsl", "-d", distro, "--", "bash", "-lc",
        'export PATH="$HOME/.local/bin:$PATH"; exec env "$@"',
        "_",
        *env_assigns,
        colab_bin,
        *colab_args,
    ]
    if interactive:
        return subprocess.run(cmd, timeout=timeout, text=True)
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def colab_ssh(
    session: str,
    remote_bash: str,
    *,
    distro: str = DEFAULT_WSL_DISTRO,
    colab_bin: str = DEFAULT_COLAB_BIN,
    timeout: int = 120,
) -> subprocess.CompletedProcess[str]:
    return run_wsl_colab(
        ["ssh", "-s", session, "--", "bash", "-lc", remote_bash],
        distro=distro,
        colab_bin=colab_bin,
        timeout=timeout,
    )


def _is_excluded(rel_posix: str, is_dir: bool = False) -> bool:
    parts = [p for p in rel_posix.split("/") if p]
    if not parts:
        return False
    if parts[0] in EXCLUDED_TOP_DIRS:
        return True
    if any(p in EXCLUDED_DIR_NAMES or p.startswith(".opencode_runner") for p in parts):
        return True
    for sub in EXCLUDED_SUBPATHS:
        if rel_posix == sub or rel_posix.startswith(sub + "/"):
            return True
    if not is_dir:
        name = parts[-1]
        if name in EXCLUDED_FILE_NAMES or name.endswith(".tar.gz"):
            return True
        if Path(name).suffix.lower() in EXCLUDED_EXTENSIONS:
            return True
        # Keep bundle lean: skip giant raw data JSONLs (pulled separately via Drive/S3)
        if parts[0] == "data" and name.endswith(".jsonl"):
            return True
    return False


def build_bundle(bundle_path: Path = DEFAULT_BUNDLE_PATH) -> Dict[str, object]:
    """Build & verify lean `m2x_v9_3_bundle.tar.gz` (MUST contain `sim/data/mc.json`)."""
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = bundle_path.with_suffix(bundle_path.suffix + ".tmp")

    top_counts: Dict[str, int] = {}
    with tarfile.open(tmp_path, mode="w:gz", compresslevel=6) as tf:
        for dirpath, dirnames, filenames in os.walk(ROOT):
            rel_dir = Path(dirpath).relative_to(ROOT).as_posix()
            if rel_dir == ".":
                rel_dir = ""
            dirnames[:] = sorted(
                d for d in dirnames
                if not _is_excluded(f"{rel_dir}/{d}" if rel_dir else d, is_dir=True)
            )
            for fname in sorted(filenames):
                rel_f = f"{rel_dir}/{fname}" if rel_dir else fname
                if _is_excluded(rel_f, is_dir=False):
                    continue
                full_f = Path(dirpath) / fname
                if not full_f.is_file():
                    continue
                if full_f.suffix.lower() == ".sh":
                    raw = full_f.read_bytes().replace(b"\r\n", b"\n")
                    ti = tarfile.TarInfo(name=rel_f)
                    ti.size = len(raw)
                    ti.mode = 0o755
                    ti.mtime = int(full_f.stat().st_mtime)
                    tf.addfile(ti, io.BytesIO(raw))
                else:
                    ti = tf.gettarinfo(str(full_f), arcname=rel_f)
                    ti.mode = 0o644
                    with full_f.open("rb") as fh:
                        tf.addfile(ti, fh)
                top = rel_f.split("/", 1)[0]
                top_counts[top] = top_counts.get(top, 0) + 1

    os.replace(tmp_path, bundle_path)

    member_names: List[str] = []
    forbidden_hits: List[str] = []
    with tarfile.open(bundle_path, mode="r:gz") as tf:
        for m in tf.getmembers():
            member_names.append(m.name)
            if _is_excluded(m.name, is_dir=m.isdir()):
                forbidden_hits.append(m.name)

    if forbidden_hits:
        raise RuntimeError(f"Forbidden entries in bundle: {forbidden_hits[:10]}")
    if REQUIRED_TAR_MEMBER not in member_names:
        raise RuntimeError(f"Missing required member {REQUIRED_TAR_MEMBER!r} in {bundle_path}")
    if "colab/run_colab_omega_v9_3_ultra.sh" not in member_names:
        raise RuntimeError("Missing colab/run_colab_omega_v9_3_ultra.sh in bundle")

    size_bytes = bundle_path.stat().st_size
    size_mb = size_bytes / (1024.0 * 1024.0)
    if size_mb >= MAX_BUNDLE_MB:
        raise RuntimeError(f"Bundle too large: {size_mb:.2f} MB >= {MAX_BUNDLE_MB:.1f} MB")

    return {
        "bundle_path": str(bundle_path),
        "wsl_bundle_path": win_to_wsl_path(bundle_path),
        "files": len(member_names),
        "size_bytes": size_bytes,
        "size_mb": round(size_mb, 3),
        "sha256": sha256_file(bundle_path),
        "has_mc_json": REQUIRED_TAR_MEMBER in member_names,
        "top_dirs": dict(sorted(top_counts.items())),
    }


def make_keepalive_script(
    tmux_session: str = TMUX_SESSION,
    drive_root: str = DRIVE_ROOT,
    max_hours: float = 23.85,
) -> str:
    """BUSY Jupyter kernel watcher auto-unassigning runtime on DONE (0 CU wasted!)."""
    return f'''# M2X OMEGA v9.3 — Busy Kernel Watcher & Auto-Unassign on DONE
import datetime, json, os, subprocess, time
from pathlib import Path

TMUX_SESSION = {tmux_session!r}
DRIVE_ROOT = Path({drive_root!r})
WORK_DONE = Path("/content/runs/omega_v9_3/DONE")
DRIVE_DONE = DRIVE_ROOT / "DONE"
HEARTBEAT = DRIVE_ROOT / "keepalive_heartbeat.json"
MAX_SECONDS = int({max_hours!r} * 3600)
START = time.monotonic()

def tmux_alive() -> bool:
    return subprocess.run(["tmux", "has-session", "-t", TMUX_SESSION], capture_output=True).returncode == 0

def write_heartbeat(state: str, elapsed_h: float) -> None:
    try:
        DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
        tmp = HEARTBEAT.with_suffix(".tmp")
        tmp.write_text(json.dumps({{
            "state": state,
            "tmux_session": TMUX_SESSION,
            "elapsed_hours": round(elapsed_h, 3),
            "work_done": WORK_DONE.exists(),
            "drive_done": DRIVE_DONE.exists(),
            "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }}, indent=2), encoding="utf-8")
        os.replace(tmp, HEARTBEAT)
    except Exception:
        pass

print(f"[keepalive] BUSY watcher attached to tmux:{{TMUX_SESSION}}", flush=True)
write_heartbeat("watching", 0.0)
tick = 0
while True:
    time.sleep(60)
    tick += 1
    elapsed_h = (time.monotonic() - START) / 3600.0
    alive = tmux_alive()
    if tick % 5 == 0:
        write_heartbeat("watching" if alive else "finishing", elapsed_h)
    if (not alive) or WORK_DONE.exists() or DRIVE_DONE.exists() or (time.monotonic() - START) >= MAX_SECONDS:
        break

time.sleep(15)
try:
    os.sync()
except Exception:
    pass
write_heartbeat("unassigning", (time.monotonic() - START) / 3600.0)
print(f"[keepalive] DONE/exit detected (drive_done={{DRIVE_DONE.exists()}}). Calling runtime.unassign()...", flush=True)
try:
    from google.colab import runtime
    runtime.unassign()
except Exception as exc:
    print(f"[keepalive] runtime.unassign() error: {{exc}}", flush=True)
'''


def allocate_gpu_single_pass(*, distro: str, colab_bin: str, session_prefix: str) -> Tuple[str, str, str]:
    alloc_env = {"COLAB_CLI_ASSIGN_RETRIES": "0", "COLAB_CLI_RETRY_BACKOFF": "1"}
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%m%d%H%M")
    print("=== [allocate] Single-pass H100 -> A100 (--high-mem) (no sniping) ===", flush=True)
    for gpu, extra in GPU_TIERS:
        sname = f"{session_prefix}-{gpu.lower()}-{stamp}"
        print(f"  -> Trying {gpu} {' '.join(extra)} (session={sname})...".strip(), flush=True)
        try:
            r = run_wsl_colab(
                ["new", "-s", sname, "--gpu", gpu, *extra],
                distro=distro,
                colab_bin=colab_bin,
                env_extra=alloc_env,
                timeout=ALLOC_TIMEOUT_SEC,
            )
        except subprocess.TimeoutExpired:
            print(f"     [skip] {gpu} timed out after {ALLOC_TIMEOUT_SEC}s.", flush=True)
            continue
        if r.returncode == 0:
            chk = colab_ssh(
                sname,
                "nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader",
                distro=distro,
                colab_bin=colab_bin,
                timeout=45,
            )
            gpu_info = chk.stdout.strip() if chk.returncode == 0 else gpu
            print(f"     [ALLOCATED] session={sname} tier={gpu} gpu_info={gpu_info}", flush=True)
            return sname, gpu, gpu_info
        msg = (r.stderr or r.stdout or "").strip().splitlines()
        print(f"     [unavailable] {gpu}: {msg[-1][:160] if msg else r.returncode}", flush=True)
    raise RuntimeError("Neither H100 nor A100 (--high-mem) was available (single-pass policy).")


def cmd_check_auth(distro: str, colab_bin: str) -> int:
    rc_all = 0
    for sub in (["usage"], ["sessions"]):
        r = run_wsl_colab(sub, distro=distro, colab_bin=colab_bin, timeout=30)
        if r.stdout.strip():
            print(r.stdout.rstrip(), flush=True)
        if r.returncode != 0:
            rc_all = r.returncode
    return rc_all


def cmd_bundle_only(bundle_path: Path) -> int:
    info = build_bundle(bundle_path)
    print(json.dumps(info, indent=2, ensure_ascii=False), flush=True)
    return 0


def cmd_launch(args: argparse.Namespace) -> int:
    distro = args.wsl_distro
    colab_bin = args.colab_bin
    binfo = build_bundle(Path(args.bundle_path))
    print(f"[1/6] Bundle ready: {binfo['size_mb']:.3f} MB ({binfo['files']} files, mc.json={binfo['has_mc_json']})", flush=True)

    if args.reuse_session and args.session:
        session = args.session
        chk = colab_ssh(session, "nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader", distro=distro, colab_bin=colab_bin, timeout=45)
        gpu_info = chk.stdout.strip() if chk.returncode == 0 else "reused"
        gpu_tier = gpu_info.split(",")[0].strip()
    else:
        session, gpu_tier, gpu_info = allocate_gpu_single_pass(distro=distro, colab_bin=colab_bin, session_prefix=args.session or "m2x-v93")

    if not args.skip_drivemount:
        dm = run_wsl_colab(["drivemount", "-s", session, "/content/drive"], distro=distro, colab_bin=colab_bin, interactive=True, timeout=300)
        if dm.returncode != 0:
            raise RuntimeError(f"drivemount failed rc={dm.returncode}")
        chk_d = colab_ssh(session, f"test -d /content/drive/MyDrive && mkdir -p {shlex.quote(DRIVE_ROOT)} && echo DRIVE_OK", distro=distro, colab_bin=colab_bin, timeout=30)
        if "DRIVE_OK" not in chk_d.stdout:
            raise RuntimeError("Drive mount check failed")

    up = run_wsl_colab(["upload", "-s", session, str(binfo["wsl_bundle_path"]), "/content/m2x_v9_3_bundle.tar.gz"], distro=distro, colab_bin=colab_bin, timeout=300)
    if up.returncode != 0:
        raise RuntimeError(f"upload failed: {up.stderr or up.stdout}")

    expected_sha = str(binfo["sha256"])
    unpack_cmd = (
        "set -euo pipefail; "
        "REM_SHA=$(sha256sum /content/m2x_v9_3_bundle.tar.gz | awk '{print $1}'); "
        f"[ \"$REM_SHA\" = {shlex.quote(expected_sha)} ] || {{ echo SHA_MISMATCH >&2; exit 2; }}; "
        "rm -rf /content/m2x && mkdir -p /content/m2x && "
        "tar -xzf /content/m2x_v9_3_bundle.tar.gz -C /content/m2x && "
        "test -f /content/m2x/sim/data/mc.json && "
        "chmod +x /content/m2x/colab/run_colab_omega_v9_3_ultra.sh && "
        "rm -f /content/m2x_v9_3_bundle.tar.gz && "
        "command -v tmux >/dev/null 2>&1 || (apt-get -qq update && apt-get -qq install -y tmux >/dev/null); "
        "echo UNPACK_OK"
    )
    unp = colab_ssh(session, unpack_cmd, distro=distro, colab_bin=colab_bin, timeout=180)
    if unp.returncode != 0 or "UNPACK_OK" not in unp.stdout:
        raise RuntimeError(f"remote unpack failed: {unp.stdout}\n{unp.stderr}")

    start_tmux = (
        "set -euo pipefail; mkdir -p /content/runs/omega_v9_3; "
        f"tmux has-session -t {shlex.quote(TMUX_SESSION)} 2>/dev/null && tmux kill-session -t {shlex.quote(TMUX_SESSION)} || true; "
        f"tmux new-session -d -s {shlex.quote(TMUX_SESSION)} "
        f"{shlex.quote(f'cd /content/m2x && DRIVE_ROOT={DRIVE_ROOT} bash /content/m2x/colab/run_colab_omega_v9_3_ultra.sh')}; "
        f"sleep 2; tmux has-session -t {shlex.quote(TMUX_SESSION)} && echo TMUX_RUNNING"
    )
    tmx = colab_ssh(session, start_tmux, distro=distro, colab_bin=colab_bin, timeout=60)
    if tmx.returncode != 0 or "TMUX_RUNNING" not in tmx.stdout:
        raise RuntimeError(f"tmux launch failed: {tmx.stdout}\n{tmx.stderr}")

    with tempfile.NamedTemporaryFile("w", suffix="_v93_ka.py", delete=False, encoding="utf-8", dir=str(ROOT / "runs")) as tf:
        tf.write(make_keepalive_script())
        ka_path = Path(tf.name)
    try:
        run_wsl_colab(["exec", "-s", session, "--timeout", "12", "-f", win_to_wsl_path(ka_path)], distro=distro, colab_bin=colab_bin, timeout=45)
    except subprocess.TimeoutExpired:
        pass
    finally:
        ka_path.unlink(missing_ok=True)

    url_r = run_wsl_colab(["url", "-s", session], distro=distro, colab_bin=colab_bin, timeout=30)
    meta = {
        "session": session,
        "gpu_tier": gpu_tier,
        "gpu_info": gpu_info,
        "tmux_session": TMUX_SESSION,
        "drive_root": DRIVE_ROOT,
        "colab_url": url_r.stdout.strip().splitlines()[-1] if url_r.stdout.strip() else "",
        "bundle_sha256": expected_sha,
        "launched_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    SESSION_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    SESSION_STATE_FILE.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)
    return 0


def _resolve_session(explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    if SESSION_STATE_FILE.is_file():
        return str(json.loads(SESSION_STATE_FILE.read_text(encoding="utf-8")).get("session", "")).strip()
    raise RuntimeError(f"No session provided and {SESSION_STATE_FILE} missing.")


def cmd_status(args: argparse.Namespace) -> int:
    session = _resolve_session(args.session)
    for sub in (["status", "-s", session], ["usage"]):
        r = run_wsl_colab(sub, distro=args.wsl_distro, colab_bin=args.colab_bin, timeout=30)
        print((r.stdout or r.stderr).rstrip(), flush=True)
    probe = (
        f"tmux has-session -t {shlex.quote(TMUX_SESSION)} 2>/dev/null && echo 'm2x_v9_3: RUNNING' || echo 'm2x_v9_3: STOPPED'; "
        f"cat {shlex.quote(DRIVE_ROOT)}/status.json 2>/dev/null || cat /content/runs/omega_v9_3/status.json 2>/dev/null || true; "
        f"tail -n 20 /content/runs/omega_v9_3/pipeline_v9_3.log 2>/dev/null || true; "
        f"cat {shlex.quote(DRIVE_ROOT)}/DONE 2>/dev/null || echo '(in progress)'"
    )
    sr = colab_ssh(session, probe, distro=args.wsl_distro, colab_bin=args.colab_bin, timeout=60)
    print(sr.stdout.rstrip() if sr.returncode == 0 else f"SSH unavailable: {(sr.stderr or sr.stdout)[:200]}", flush=True)
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    session = _resolve_session(args.session)
    runs_dir = Path(args.runs_dir)
    models_dir = Path(args.models_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    for rel in (
        "DONE", "status.json", "pipeline_v9_3.log",
        "bench/ablation_v9_3_summary.json",
        "models/m2x_omega_v9_3-Q4_K_M_sens_Q6K.gguf.sha256",
        "models/m2x_omega_v9_3-Q8_0.gguf.sha256",
    ):
        remote_p = f"{DRIVE_ROOT}/{rel}"
        local_p = runs_dir / Path(rel).name
        ex = colab_ssh(session, f"test -f {shlex.quote(remote_p)} && echo YES", distro=args.wsl_distro, colab_bin=args.colab_bin, timeout=20)
        if "YES" in ex.stdout:
            run_wsl_colab(["download", "-s", session, remote_p, win_to_wsl_path(local_p)], distro=args.wsl_distro, colab_bin=args.colab_bin, timeout=120)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="M2X OMEGA v9.3 — 1-Command Colab Ultra Launcher")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-auth", action="store_true")
    mode.add_argument("--bundle-only", action="store_true")
    mode.add_argument("--launch", action="store_true")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--pull", action="store_true")

    ap.add_argument("--session", default=None)
    ap.add_argument("--reuse-session", action="store_true")
    ap.add_argument("--skip-drivemount", action="store_true")
    ap.add_argument("--bundle-path", default=str(DEFAULT_BUNDLE_PATH))
    ap.add_argument("--models-dir", default=str(ROOT / "models" / "omega_v9_3"))
    ap.add_argument("--runs-dir", default=str(ROOT / "runs" / "omega_v9_3"))
    ap.add_argument("--wsl-distro", default=DEFAULT_WSL_DISTRO)
    ap.add_argument("--colab-bin", default=DEFAULT_COLAB_BIN)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.check_auth:
        return cmd_check_auth(args.wsl_distro, args.colab_bin)
    if args.bundle_only:
        return cmd_bundle_only(Path(args.bundle_path))
    if args.launch:
        return cmd_launch(args)
    if args.status:
        return cmd_status(args)
    if args.pull:
        return cmd_pull(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
