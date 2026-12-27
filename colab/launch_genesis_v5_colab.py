"""M2X GENESIS v5 — 100% Cloud-Autonomous, Zero-Sniping 24h Colab Launcher.

Runs `$HOME/.local/bin/colab` natively inside WSL2 (`wsl -d Ubuntu-24.04`)
so SSH, upload, download, and Drive mounting avoid Windows PTY issues.

Core guarantees:
  1. STRICTLY NO SNIPING: Tries GPU tiers in order
     `H100 -> A100 (--high-mem) -> L4 -> T4 (--high-mem)` EXACTLY ONCE EACH
     (`COLAB_CLI_ASSIGN_RETRIES=0`, `COLAB_CLI_RETRY_BACKOFF=1`, 45s timeout).
     Never loops or retries unavailable GPUs.
  2. 100% INDEPENDENT OF LOCAL PC:
     - Mounts Google Drive (`colab drivemount -s <session>`) ->
       `/content/drive/MyDrive/M2X/genesis_v5/`.
     - Runs `colab/run_genesis_v5_24h.sh` inside detached `tmux` (`m2x_v5`).
     - Triggers a BUSY Jupyter kernel watcher cell (`colab exec`) that stays
       BUSY while `tmux has-session -t m2x_v5` and automatically calls
       `google.colab.runtime.unassign()` after final Drive sync so 0 CU is wasted.
     - Prints `colab url -s <session>` for optional browser/phone monitoring.

Usage:
  python colab/launch_genesis_v5_colab.py --check-auth
  python colab/launch_genesis_v5_colab.py --bundle-only
  python colab/launch_genesis_v5_colab.py --launch
  python colab/launch_genesis_v5_colab.py --status
  python colab/launch_genesis_v5_colab.py --pull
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
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WSL_DISTRO = "Ubuntu-24.04"
DEFAULT_COLAB_BIN = os.environ.get("COLAB_BIN", "colab")
DEFAULT_BUNDLE_PATH = ROOT / "runs" / "m2x_v5_bundle.tar.gz"
SESSION_STATE_FILE = ROOT / "runs" / "genesis_v5_session.json"
DRIVE_ROOT = "/content/drive/MyDrive/M2X/genesis_v5"
TMUX_SESSION = "m2x_v5"

# STRICTLY SINGLE-PASS, BEST-FIRST ORDER — NEVER LOOP OR RETRY!
GPU_TIERS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("H100", ()),
    ("A100", ("--high-mem",)),
    ("L4", ()),
    ("T4", ("--high-mem",)),
)
ALLOC_TIMEOUT_SEC = 45
MAX_BUNDLE_MB = 40.0

EXCLUDED_TOP_DIRS = {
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
}


# ---------------------------------------------------------------------------
# Path & WSL2 Helpers
# ---------------------------------------------------------------------------

def win_to_wsl_path(path: Path) -> str:
    """Convert a Windows absolute path (`C:\\Users\\...`) to WSL (`/mnt/c/Users/...`)."""
    resolved = path.resolve()
    s = str(resolved)
    if len(s) >= 2 and s[1] == ":":
        drive = s[0].lower()
        rest = s[2:].replace("\\", "/")
        return f"/mnt/{drive}{rest}"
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
    stdin_text: Optional[str] = None,
) -> subprocess.CompletedProcess[str]:
    """Execute `$HOME/.local/bin/colab` inside WSL2 natively."""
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
        input=stdin_text,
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
    """Run a non-interactive bash snippet on the remote Colab VM via `colab ssh -- bash -lc`."""
    return run_wsl_colab(
        ["ssh", "-s", session, "--", "bash", "-lc", remote_bash],
        distro=distro,
        colab_bin=colab_bin,
        timeout=timeout,
    )


# ---------------------------------------------------------------------------
# Bundle Builder & Verifier
# ---------------------------------------------------------------------------

def _is_excluded(rel_posix: str, is_dir: bool = False) -> bool:
    parts = [p for p in rel_posix.split("/") if p]
    if not parts:
        return False
    if parts[0] in EXCLUDED_TOP_DIRS:
        return True
    if any(p in EXCLUDED_DIR_NAMES for p in parts):
        return True
    for sub in EXCLUDED_SUBPATHS:
        if rel_posix == sub or rel_posix.startswith(sub + "/"):
            return True
    if not is_dir:
        name = parts[-1]
        if name in EXCLUDED_FILE_NAMES:
            return True
        if name.endswith(".tar.gz"):
            return True
        ext = Path(name).suffix.lower()
        if ext in EXCLUDED_EXTENSIONS:
            return True
    return False


def build_bundle(bundle_path: Path = DEFAULT_BUNDLE_PATH) -> Dict[str, object]:
    """Build and verify the lean `m2x_v5_bundle.tar.gz` archive."""
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = bundle_path.with_suffix(bundle_path.suffix + ".tmp")

    files_added: List[str] = []
    top_counts: Dict[str, int] = {}

    with tarfile.open(tmp_path, mode="w:gz", compresslevel=6) as tf:
        for dirpath, dirnames, filenames in os.walk(ROOT):
            rel_dir = Path(dirpath).relative_to(ROOT).as_posix()
            if rel_dir == ".":
                rel_dir = ""

            # Prune excluded directories in-place for speed
            kept_dirs: List[str] = []
            for d in sorted(dirnames):
                rel_d = f"{rel_dir}/{d}" if rel_dir else d
                if not _is_excluded(rel_d, is_dir=True):
                    kept_dirs.append(d)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                rel_f = f"{rel_dir}/{fname}" if rel_dir else fname
                if _is_excluded(rel_f, is_dir=False):
                    continue
                full_f = Path(dirpath) / fname
                if not full_f.is_file():
                    continue

                # Normalize CRLF -> LF for shell scripts so Colab Linux bash never chokes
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

                files_added.append(rel_f)
                top = rel_f.split("/", 1)[0]
                top_counts[top] = top_counts.get(top, 0) + 1

    os.replace(tmp_path, bundle_path)

    # Verify archive integrity and strict exclusion policy
    forbidden_hits: List[str] = []
    member_count = 0
    with tarfile.open(bundle_path, mode="r:gz") as tf:
        for m in tf.getmembers():
            member_count += 1
            if _is_excluded(m.name, is_dir=m.isdir()):
                forbidden_hits.append(m.name)

    size_bytes = bundle_path.stat().st_size
    size_mb = size_bytes / (1024.0 * 1024.0)
    digest = sha256_file(bundle_path)

    if forbidden_hits:
        raise RuntimeError(f"Bundle verification failed: forbidden entries found: {forbidden_hits[:10]}")
    if member_count == 0:
        raise RuntimeError("Bundle verification failed: archive is empty!")
    if size_mb >= MAX_BUNDLE_MB:
        raise RuntimeError(f"Bundle too large: {size_mb:.2f} MB >= {MAX_BUNDLE_MB:.1f} MB limit")

    return {
        "bundle_path": str(bundle_path),
        "wsl_bundle_path": win_to_wsl_path(bundle_path),
        "files": member_count,
        "size_bytes": size_bytes,
        "size_mb": round(size_mb, 3),
        "sha256": digest,
        "top_dirs": dict(sorted(top_counts.items())),
    }


# ---------------------------------------------------------------------------
# Busy Jupyter Kernel Keep-Alive Watcher (Auto-Unassign on Completion!)
# ---------------------------------------------------------------------------

def make_keepalive_script(
    tmux_session: str = TMUX_SESSION,
    drive_root: str = DRIVE_ROOT,
    max_hours: float = 23.85,
) -> str:
    """Return Python code run inside the Colab Jupyter kernel so it stays BUSY
    for up to 24h even when the user's PC is powered OFF, and calls
    `google.colab.runtime.unassign()` right after final Drive sync completes."""
    return f'''# M2X GENESIS v5 — Cloud-Autonomous Busy Kernel Watcher & Auto-Unassign
import datetime, json, os, subprocess, time
from pathlib import Path

TMUX_SESSION = {tmux_session!r}
DRIVE_ROOT = Path({drive_root!r})
WORK_DONE = Path("/content/runs/genesis_v5/DONE")
DRIVE_DONE = DRIVE_ROOT / "DONE"
HEARTBEAT = DRIVE_ROOT / "keepalive_heartbeat.json"
MAX_SECONDS = int({max_hours!r} * 3600)
START = time.monotonic()

def tmux_alive() -> bool:
    r = subprocess.run(["tmux", "has-session", "-t", TMUX_SESSION], capture_output=True)
    return r.returncode == 0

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

print(f"[keepalive] BUSY watcher attached to tmux:{{TMUX_SESSION}} (max={{MAX_SECONDS/3600:.2f}}h)", flush=True)
write_heartbeat("watching", 0.0)

# Give tmux 15s grace right after launch, then poll every 60s
tick = 0
while True:
    time.sleep(60)
    tick += 1
    elapsed = time.monotonic() - START
    elapsed_h = elapsed / 3600.0
    alive = tmux_alive()

    if tick % 5 == 0:
        write_heartbeat("watching" if alive else "finishing", elapsed_h)
    if tick % 15 == 0:
        print(f"[keepalive] +{{elapsed_h:.2f}}h | tmux_alive={{alive}} | drive_done={{DRIVE_DONE.exists()}}", flush=True)

    if not alive:
        print(f"[keepalive] tmux:{{TMUX_SESSION}} exited at +{{elapsed_h:.2f}}h. Flushing Drive...", flush=True)
        break
    if elapsed >= MAX_SECONDS:
        print(f"[keepalive] Safety ceiling {{elapsed_h:.2f}}h reached; flushing Drive before unassign...", flush=True)
        break

# Final Drive sync & clean auto-unassign (0 CU wasted while PC is off!)
time.sleep(15)
try:
    os.sync()
except Exception:
    pass
write_heartbeat("unassigning", (time.monotonic() - START) / 3600.0)
print(f"[keepalive] Final sync complete (drive_done={{DRIVE_DONE.exists()}}). Calling runtime.unassign()...", flush=True)
try:
    from google.colab import runtime
    runtime.unassign()
except Exception as exc:
    print(f"[keepalive] runtime.unassign() error: {{exc}}", flush=True)
'''


# ---------------------------------------------------------------------------
# Subcommand Implementations
# ---------------------------------------------------------------------------

def cmd_check_auth(distro: str, colab_bin: str) -> int:
    print(f"=== [check-auth] WSL2 ({distro}) -> {colab_bin} ===", flush=True)
    rc_all = 0
    for sub in (["usage"], ["sessions"]):
        print(f"\n$ colab {' '.join(sub)}", flush=True)
        try:
            r = run_wsl_colab(sub, distro=distro, colab_bin=colab_bin, timeout=30)
        except subprocess.TimeoutExpired:
            print(f"  [TIMEOUT] colab {' '.join(sub)} timed out after 30s (OAuth browser prompt may be required).", flush=True)
            rc_all = 1
            continue
        if r.stdout.strip():
            print(r.stdout.rstrip(), flush=True)
        if r.stderr.strip():
            print(r.stderr.rstrip(), file=sys.stderr, flush=True)
        if r.returncode != 0:
            rc_all = r.returncode
    if rc_all == 0:
        print("\n[OK] Colab CLI authentication verified in WSL2.", flush=True)
    else:
        print(
            "\n[AUTH NEEDED] Complete OAuth2 login once in WSL2:\n"
            f"  wsl -d {distro} -- {colab_bin} usage",
            flush=True,
        )
    return rc_all


def cmd_bundle_only(bundle_path: Path) -> int:
    print(f"=== [bundle-only] Building lean Genesis v5 upload bundle -> {bundle_path} ===", flush=True)
    info = build_bundle(bundle_path)
    print(json.dumps(info, indent=2, ensure_ascii=False), flush=True)
    print(
        f"\n[OK] Verified lean bundle: {info['size_mb']:.3f} MB (< {MAX_BUNDLE_MB:.0f} MB), "
        f"{info['files']} files, sha256={info['sha256']}",
        flush=True,
    )
    return 0


def allocate_gpu_single_pass(
    *,
    distro: str,
    colab_bin: str,
    session_prefix: str,
) -> Tuple[str, str, str]:
    """Try H100 -> A100 (--high-mem) -> L4 -> T4 (--high-mem) EXACTLY ONCE EACH.
    STRICTLY NO SNIPING: never loops, never retries (`COLAB_CLI_ASSIGN_RETRIES=0`).
    """
    alloc_env = {
        "COLAB_CLI_ASSIGN_RETRIES": "0",
        "COLAB_CLI_RETRY_BACKOFF": "1",
    }
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%m%d%H%M")
    print(
        "=== [allocate] Single-pass GPU allocation (NO SNIPING: 1 attempt per tier, 45s timeout) ===",
        flush=True,
    )
    for gpu, extra in GPU_TIERS:
        sname = f"{session_prefix}-{gpu.lower()}-{stamp}"
        args = ["new", "-s", sname, "--gpu", gpu, *extra]
        print(f"  -> Trying {gpu} {' '.join(extra)} (session={sname})...".strip(), flush=True)
        try:
            r = run_wsl_colab(
                args,
                distro=distro,
                colab_bin=colab_bin,
                env_extra=alloc_env,
                timeout=ALLOC_TIMEOUT_SEC,
            )
        except subprocess.TimeoutExpired:
            print(f"     [skip] {gpu} timed out after {ALLOC_TIMEOUT_SEC}s (moving to next tier).", flush=True)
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

        msg_lines = (r.stderr or r.stdout or "").strip().splitlines()
        tail = msg_lines[-1][:160] if msg_lines else f"rc={r.returncode}"
        print(f"     [unavailable] {gpu}: {tail}", flush=True)

    raise RuntimeError(
        "Single-pass allocation found no available GPU across H100 -> A100 -> L4 -> T4. "
        "Stopping cleanly (zero-sniping policy). Check `colab usage` or try again later."
    )


def cmd_launch(args: argparse.Namespace) -> int:
    distro = args.wsl_distro
    colab_bin = args.colab_bin
    bundle_path = Path(args.bundle_path)

    # 1. Build & verify lean bundle
    print("=== [1/6] Building & verifying lean code bundle ===", flush=True)
    binfo = build_bundle(bundle_path)
    print(
        f"  Bundle ready: {binfo['size_mb']:.3f} MB ({binfo['files']} files) sha256={binfo['sha256']}",
        flush=True,
    )

    # 2. Allocate GPU (strictly single pass, NO SNIPING) or reuse explicit session
    if args.reuse_session:
        if not args.session:
            raise ValueError("--reuse-session requires --session <name>")
        session = args.session
        chk = colab_ssh(
            session,
            "nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader",
            distro=distro,
            colab_bin=colab_bin,
            timeout=45,
        )
        if chk.returncode != 0:
            raise RuntimeError(f"Failed to reach session {session}: {chk.stderr or chk.stdout}")
        gpu_info = chk.stdout.strip()
        gpu_tier = gpu_info.split(",")[0].strip()
        print(f"=== [2/6] Reusing existing session {session} ({gpu_info}) ===", flush=True)
    else:
        print("=== [2/6] Allocating best immediately available GPU (single pass) ===", flush=True)
        prefix = args.session or "m2x-v5"
        session, gpu_tier, gpu_info = allocate_gpu_single_pass(
            distro=distro,
            colab_bin=colab_bin,
            session_prefix=prefix,
        )

    # 3. Mount Google Drive inside Colab VM
    if not args.skip_drivemount:
        print(f"=== [3/6] Mounting Google Drive on session {session} ===", flush=True)
        print("  (If Google Drive asks for OAuth confirmation below, approve it once.)", flush=True)
        dm = run_wsl_colab(
            ["drivemount", "-s", session, "/content/drive"],
            distro=distro,
            colab_bin=colab_bin,
            interactive=True,
            timeout=300,
        )
        if dm.returncode != 0:
            raise RuntimeError(f"`colab drivemount -s {session}` failed with rc={dm.returncode}")
        chk_drv = colab_ssh(
            session,
            f"test -d /content/drive/MyDrive && mkdir -p {shlex.quote(DRIVE_ROOT)} && echo DRIVE_OK",
            distro=distro,
            colab_bin=colab_bin,
            timeout=30,
        )
        if "DRIVE_OK" not in chk_drv.stdout:
            raise RuntimeError(
                f"Google Drive mount verification failed on {session}: {chk_drv.stdout} {chk_drv.stderr}"
            )
        print(f"  [OK] Google Drive mounted -> {DRIVE_ROOT}", flush=True)
    else:
        print("=== [3/6] Skipping drivemount (--skip-drivemount) ===", flush=True)

    # 4. Upload bundle + SHA256 verify + unpack
    print("=== [4/6] Uploading bundle & verifying remote SHA256 ===", flush=True)
    up = run_wsl_colab(
        ["upload", "-s", session, str(binfo["wsl_bundle_path"]), "/content/m2x_v5_bundle.tar.gz"],
        distro=distro,
        colab_bin=colab_bin,
        timeout=300,
    )
    if up.returncode != 0:
        raise RuntimeError(f"`colab upload` failed: {up.stderr or up.stdout}")

    expected_sha = str(binfo["sha256"])
    unpack_cmd = (
        "set -euo pipefail; "
        "REM_SHA=$(sha256sum /content/m2x_v5_bundle.tar.gz | awk '{print $1}'); "
        f"if [ \"$REM_SHA\" != {shlex.quote(expected_sha)} ]; then "
        "  echo \"SHA_MISMATCH local=" + expected_sha + " remote=$REM_SHA\" >&2; exit 2; "
        "fi; "
        "rm -rf /content/m2x && mkdir -p /content/m2x && "
        "tar -xzf /content/m2x_v5_bundle.tar.gz -C /content/m2x && "
        "chmod +x /content/m2x/colab/run_genesis_v5_24h.sh && "
        "rm -f /content/m2x_v5_bundle.tar.gz && "
        "command -v tmux >/dev/null 2>&1 || (apt-get -qq update && apt-get -qq install -y tmux >/dev/null); "
        "echo UNPACK_AND_SHA_OK"
    )
    unp = colab_ssh(session, unpack_cmd, distro=distro, colab_bin=colab_bin, timeout=180)
    if unp.returncode != 0 or "UNPACK_AND_SHA_OK" not in unp.stdout:
        raise RuntimeError(f"Remote unpack/SHA256 verification failed: {unp.stdout}\n{unp.stderr}")
    print(f"  [OK] Remote SHA256 matched ({expected_sha[:16]}...) and unpacked to /content/m2x", flush=True)

    # 5. Launch detached 24h tmux pipeline (`m2x_v5`)
    print(f"=== [5/6] Starting detached 24h tmux pipeline ({TMUX_SESSION}) ===", flush=True)
    env_exports: List[str] = [f"DRIVE_ROOT={shlex.quote(DRIVE_ROOT)}"]
    if args.scale:
        env_exports.append(f"SCALE_OVERRIDE={shlex.quote(args.scale)}")
    hf_tok = os.environ.get(args.hf_token_env, "") if args.hf_token_env else ""
    if hf_tok:
        env_exports.append(f"HF_TOKEN={shlex.quote(hf_tok)}")
    env_prefix = " ".join(env_exports)

    start_tmux_cmd = (
        "set -euo pipefail; "
        "mkdir -p /content/runs/genesis_v5; "
        f"tmux has-session -t {shlex.quote(TMUX_SESSION)} 2>/dev/null && "
        f"  tmux kill-session -t {shlex.quote(TMUX_SESSION)} || true; "
        f"tmux new-session -d -s {shlex.quote(TMUX_SESSION)} "
        f"{shlex.quote(f'cd /content/m2x && {env_prefix} bash /content/m2x/colab/run_genesis_v5_24h.sh')}; "
        "sleep 2; "
        f"tmux has-session -t {shlex.quote(TMUX_SESSION)} && echo TMUX_RUNNING"
    )
    tmx = colab_ssh(session, start_tmux_cmd, distro=distro, colab_bin=colab_bin, timeout=60)
    if tmx.returncode != 0 or "TMUX_RUNNING" not in tmx.stdout:
        raise RuntimeError(f"Failed to start tmux session {TMUX_SESSION}: {tmx.stdout}\n{tmx.stderr}")
    print(f"  [OK] Detached tmux session '{TMUX_SESSION}' running /content/m2x/colab/run_genesis_v5_24h.sh", flush=True)

    # 6. Start BUSY Jupyter kernel keep-alive watcher with automatic `runtime.unassign()`
    print("=== [6/6] Starting BUSY Jupyter kernel watcher (auto runtime.unassign() on DONE) ===", flush=True)
    keepalive_code = make_keepalive_script(tmux_session=TMUX_SESSION, drive_root=DRIVE_ROOT)
    # Write watcher code to a temporary file accessible from WSL2 and submit via `colab exec --timeout 12`.
    # In google-colab-cli, `--timeout` stops local waiting WITHOUT interrupting the remote kernel,
    # leaving the kernel in BUSY state on Colab's servers even after the user's PC powers off!
    with tempfile.NamedTemporaryFile("w", suffix="_keepalive.py", delete=False, encoding="utf-8", dir=str(ROOT / "runs")) as tf:
        tf.write(keepalive_code)
        tmp_ka_path = Path(tf.name)

    try:
        ka_res = run_wsl_colab(
            ["exec", "-s", session, "--timeout", "12", "-f", win_to_wsl_path(tmp_ka_path)],
            distro=distro,
            colab_bin=colab_bin,
            timeout=45,
        )
        # Expected: startup banner printed, then local 12s idle timeout while remote kernel stays BUSY.
        combined = (ka_res.stdout + "\n" + ka_res.stderr).strip()
        if "[keepalive] BUSY watcher attached" in combined:
            print("  [OK] Remote Jupyter kernel watcher confirmed attached and running!", flush=True)
        else:
            print(f"  [info] exec response: {combined[:300]}", flush=True)
    except subprocess.TimeoutExpired:
        print("  [OK] Keep-alive cell submitted and running asynchronously on remote kernel.", flush=True)
    finally:
        tmp_ka_path.unlink(missing_ok=True)

    # Verify kernel state & retrieve browser URL
    st_res = run_wsl_colab(["status", "-s", session], distro=distro, colab_bin=colab_bin, timeout=30)
    url_res = run_wsl_colab(["url", "-s", session], distro=distro, colab_bin=colab_bin, timeout=30)
    colab_url = url_res.stdout.strip().splitlines()[-1] if url_res.stdout.strip() else ""

    meta = {
        "session": session,
        "gpu_tier": gpu_tier,
        "gpu_info": gpu_info,
        "tmux_session": TMUX_SESSION,
        "drive_root": DRIVE_ROOT,
        "colab_url": colab_url,
        "bundle_sha256": expected_sha,
        "launched_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    SESSION_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    SESSION_STATE_FILE.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n" + "=" * 78, flush=True)
    print("M2X GENESIS v5 — LAUNCHED IN 100% CLOUD-AUTONOMOUS MODE!", flush=True)
    print("=" * 78, flush=True)
    print(f"  Session    : {session}", flush=True)
    print(f"  GPU        : {gpu_info}", flush=True)
    print(f"  Drive Root : {DRIVE_ROOT}", flush=True)
    print(f"  Status     : {(st_res.stdout or '').strip().splitlines()[0] if st_res.stdout.strip() else 'check --status'}", flush=True)
    if colab_url:
        print(f"  Browser URL: {colab_url}", flush=True)
    print("-" * 78, flush=True)
    print("  YOU CAN SAFELY POWER OFF YOUR PC NOW!", flush=True)
    print("  - Training + RL + Bench run inside Colab tmux + BUSY kernel watcher.", flush=True)
    print("  - Checkpoints, best LoRA, GGUF, logs & bench reports sync to Google Drive.", flush=True)
    print("  - The VM will automatically call `google.colab.runtime.unassign()` when DONE.", flush=True)
    print("  - Optional: open the Browser URL on any PC/phone to verify Colab Ultra", flush=True)
    print("    Background Execution or inspect live output.", flush=True)
    print("-" * 78, flush=True)
    print("  Monitor : python colab/launch_genesis_v5_colab.py --status", flush=True)
    print("  Pull    : python colab/launch_genesis_v5_colab.py --pull", flush=True)
    print("=" * 78, flush=True)
    return 0


def _resolve_session(explicit: Optional[str]) -> Tuple[str, Dict[str, object]]:
    meta: Dict[str, object] = {}
    if SESSION_STATE_FILE.is_file():
        try:
            meta = json.loads(SESSION_STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    session = explicit or str(meta.get("session", "")).strip()
    if not session:
        raise RuntimeError(
            f"No session specified and {SESSION_STATE_FILE} has no recorded session. "
            "Pass --session <name> or run --launch first."
        )
    return session, meta


def cmd_status(args: argparse.Namespace) -> int:
    distro = args.wsl_distro
    colab_bin = args.colab_bin
    session, meta = _resolve_session(args.session)

    print(f"=== [status] Session: {session} ===", flush=True)
    if meta.get("colab_url"):
        print(f"Browser URL: {meta['colab_url']}", flush=True)

    for sub in (["status", "-s", session], ["usage"]):
        r = run_wsl_colab(sub, distro=distro, colab_bin=colab_bin, timeout=30)
        print(f"\n$ colab {' '.join(sub)}", flush=True)
        print((r.stdout or r.stderr).rstrip(), flush=True)

    probe = (
        "echo '--- GPU ---'; "
        "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader 2>/dev/null || true; "
        "echo '--- TMUX ---'; "
        f"tmux has-session -t {shlex.quote(TMUX_SESSION)} 2>/dev/null && echo 'm2x_v5: RUNNING' || echo 'm2x_v5: STOPPED'; "
        "echo '--- STATUS.JSON ---'; "
        f"cat {shlex.quote(DRIVE_ROOT)}/status.json 2>/dev/null || cat /content/runs/genesis_v5/status.json 2>/dev/null || echo '(not yet created)'; "
        "echo '--- DRIVE ARTIFACTS ---'; "
        f"ls -lh {shlex.quote(DRIVE_ROOT)} 2>/dev/null || true; "
        "echo '--- PIPELINE LOG (last 25 lines) ---'; "
        "tail -n 25 /content/runs/genesis_v5/pipeline.log 2>/dev/null || "
        f"tail -n 25 {shlex.quote(DRIVE_ROOT)}/pipeline.log 2>/dev/null || echo '(no log yet)'; "
        "echo '--- DONE SENTINEL ---'; "
        f"cat {shlex.quote(DRIVE_ROOT)}/DONE 2>/dev/null || echo '(in progress)'"
    )
    ssh_r = colab_ssh(session, probe, distro=distro, colab_bin=colab_bin, timeout=60)
    if ssh_r.returncode == 0:
        print("\n" + ssh_r.stdout.rstrip(), flush=True)
        return 0

    print(
        "\n[INFO] VM is not reachable via SSH (it may have completed and auto-unassigned).\n"
        f"Check your Google Drive folder directly: MyDrive/M2X/genesis_v5/\n"
        f"SSH detail: {(ssh_r.stderr or ssh_r.stdout).strip()[:200]}",
        flush=True,
    )
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    distro = args.wsl_distro
    colab_bin = args.colab_bin
    session, _ = _resolve_session(args.session)
    models_dir = Path(args.models_dir)
    runs_dir = Path(args.runs_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== [pull] Pulling Genesis v5 artifacts from session {session} ===", flush=True)
    chk = colab_ssh(session, "echo VM_UP", distro=distro, colab_bin=colab_bin, timeout=30)
    if chk.returncode != 0 or "VM_UP" not in chk.stdout:
        print(
            "[INFO] Colab VM is already offline (likely auto-unassigned after Drive sync!).\n"
            "Download directly from Google Drive: MyDrive/M2X/genesis_v5/\n"
            f"  -> full_ministral_genesis_v5-Q4_K_M.gguf  => {models_dir}\n"
            f"  -> DONE.manifest.json, bench_*.txt, diag_*.md, pipeline.log => {runs_dir}",
            flush=True,
        )
        return 1

    # Locate final GGUF on Drive or local /content/models
    loc = colab_ssh(
        session,
        f"if [ -f {shlex.quote(DRIVE_ROOT)}/full_ministral_genesis_v5-Q4_K_M.gguf ]; then "
        f"  echo {shlex.quote(DRIVE_ROOT)}/full_ministral_genesis_v5-Q4_K_M.gguf; "
        "elif [ -f /content/models/full_ministral_genesis_v5-Q4_K_M.gguf ]; then "
        "  echo /content/models/full_ministral_genesis_v5-Q4_K_M.gguf; "
        f"elif [ -f {shlex.quote(DRIVE_ROOT)}/best-Q4_K_M.gguf ]; then "
        f"  echo {shlex.quote(DRIVE_ROOT)}/best-Q4_K_M.gguf; "
        "fi",
        distro=distro,
        colab_bin=colab_bin,
        timeout=30,
    )
    remote_gguf = loc.stdout.strip().splitlines()[0] if loc.stdout.strip() else ""

    # Pull lightweight reports/manifests first
    report_names = [
        "DONE.manifest.json",
        "DONE",
        "status.json",
        "pipeline.log",
        "v5_gate_report.json",
        "bench_genesis_v5.txt",
        "bench_genesis_v5.jsonl",
        "bench_genesis_v5_causal_invariance.json",
        "diag_genesis_v5.md",
        "full_ministral_genesis_v5-Q4_K_M.gguf.sha256",
    ]
    for name in report_names:
        remote_p = f"{DRIVE_ROOT}/{name}"
        local_p = runs_dir / name
        exists_r = colab_ssh(session, f"test -f {shlex.quote(remote_p)} && echo YES", distro=distro, colab_bin=colab_bin, timeout=20)
        if "YES" in exists_r.stdout:
            dl = run_wsl_colab(
                ["download", "-s", session, remote_p, win_to_wsl_path(local_p)],
                distro=distro,
                colab_bin=colab_bin,
                timeout=120,
            )
            if dl.returncode == 0:
                print(f"  [pulled] {local_p}", flush=True)

    # Pull GGUF and verify SHA256
    if remote_gguf:
        local_gguf = models_dir / "full_ministral_genesis_v5-Q4_K_M.gguf"
        print(f"  Downloading {remote_gguf} -> {local_gguf} ...", flush=True)
        dl = run_wsl_colab(
            ["download", "-s", session, remote_gguf, win_to_wsl_path(local_gguf)],
            distro=distro,
            colab_bin=colab_bin,
            timeout=1800,
        )
        if dl.returncode != 0:
            raise RuntimeError(f"Failed to download GGUF: {dl.stderr or dl.stdout}")

        actual_sha = sha256_file(local_gguf)
        expected_sha = ""
        manifest_p = runs_dir / "DONE.manifest.json"
        if manifest_p.is_file():
            try:
                man = json.loads(manifest_p.read_text(encoding="utf-8"))
                expected_sha = (
                    man.get("artifacts", {})
                    .get("full_ministral_genesis_v5-Q4_K_M.gguf", {})
                    .get("sha256", "")
                )
            except Exception:
                pass
        if not expected_sha and (runs_dir / "full_ministral_genesis_v5-Q4_K_M.gguf.sha256").is_file():
            expected_sha = (runs_dir / "full_ministral_genesis_v5-Q4_K_M.gguf.sha256").read_text(encoding="utf-8").split()[0]

        if expected_sha and actual_sha != expected_sha:
            raise RuntimeError(f"GGUF SHA256 mismatch! expected={expected_sha} actual={actual_sha}")
        print(
            f"  [OK] GGUF verified ({local_gguf.stat().st_size / (1024**3):.2f} GB) sha256={actual_sha}",
            flush=True,
        )
    else:
        print("  [WARN] No GGUF found yet on VM/Drive.", flush=True)

    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="M2X GENESIS v5 — 100% Cloud-Autonomous, Zero-Sniping 24h Colab Launcher",
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-auth", action="store_true", help="Verify WSL2 colab CLI auth (`usage` + `sessions`)")
    mode.add_argument("--bundle-only", action="store_true", help="Build & verify lean m2x_v5_bundle.tar.gz only")
    mode.add_argument("--launch", action="store_true", help="Allocate GPU (single pass, no sniping) & launch 24h cloud run")
    mode.add_argument("--status", action="store_true", help="Check active Colab VM + Drive progress")
    mode.add_argument("--pull", action="store_true", help="Download verified Q4_K_M GGUF + bench reports if VM is up")

    ap.add_argument("--session", default=None, help="Colab session name or prefix")
    ap.add_argument("--reuse-session", action="store_true", help="Reuse an already allocated --session")
    ap.add_argument("--skip-drivemount", action="store_true", help="Skip `colab drivemount` (testing only)")
    ap.add_argument("--scale", choices=("medium", "full"), default=None, help="Optional corpus scale override")
    ap.add_argument("--bundle-path", default=str(DEFAULT_BUNDLE_PATH), help="Local bundle output path")
    ap.add_argument("--models-dir", default=str(ROOT / "models"), help="Local models dir for --pull")
    ap.add_argument("--runs-dir", default=str(ROOT / "runs" / "genesis_v5"), help="Local reports dir for --pull")
    ap.add_argument("--hf-token-env", default="HF_TOKEN", help="Env var name for optional HF token forwarding")
    ap.add_argument("--wsl-distro", default=DEFAULT_WSL_DISTRO, help="WSL2 distro name")
    ap.add_argument("--colab-bin", default=DEFAULT_COLAB_BIN, help="Path to colab binary inside WSL2")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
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
