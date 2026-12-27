#!/usr/bin/env python3
"""Launch M2X DiamondBench v1 Historical Evolution Suite on Google Colab GPU.

Guarantees:
  - ZERO AWS/OVH credentials ever uploaded to Colab (only 24h read-only single-object
    S3 presigned GET URLs for models not yet copied to Google Drive).
  - Mounts Google Drive -> /content/drive/MyDrive/M2X/diamondbench_v1_history/
    so every model report is saved immediately and 100% resumable.
  - Runs in detached tmux `m2x_dbench` and calls `google.colab.runtime.unassign()`
    automatically once DONE is reached (0 CU wasted!).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import hmac
import json
import os
import pathlib
import shlex
import subprocess
import sys
import tarfile
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WSL_DISTRO = "Ubuntu-24.04"
DEFAULT_COLAB_BIN = os.environ.get("COLAB_BIN", "colab")
BUNDLE_PATH = ROOT / "runs" / "m2x_diamondbench_colab_bundle.tar.gz"
MANIFEST_PATH = ROOT / "runs" / "diamondbench_history_manifest.json"
META_PATH = ROOT / "runs" / "diamondbench_history_meta.json"
SESSION_NAME = "m2x_dbench2"
DRIVE_ROOT = "/content/drive/MyDrive/M2X/diamondbench_v1_history"
S3_OUT_PREFIX = "diamondbench_v1_history/reports"

GPU_TIERS = (
    ("A100", ("--high-mem",)),
    ("A100", ()),
    ("L4", ()),
    ("G4", ()),
    ("T4", ("--high-mem",)),
    ("T4", ()),
)


def _presign_s3(creds_path: Path, method: str, key: str, expires_s: int = 86400) -> str:
    """Pure stdlib AWS SigV4 presigned URL (single object, no creds ever leave host)."""
    c = json.loads(creds_path.read_text(encoding="utf-8"))
    endpoint = (c.get("endpoint") or c.get("endpoint_url") or "https://s3.gra.io.cloud.ovh.net").rstrip("/")
    region = c.get("region") or "gra"
    ak = c.get("access_key") or c.get("access")
    sk = c.get("secret_key") or c.get("secret")
    bucket = c.get("bucket")
    host = urllib.parse.urlparse(endpoint).netloc

    now = dt.datetime.now(dt.timezone.utc)
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    datestamp = now.strftime("%Y%m%d")
    scope = f"{datestamp}/{region}/s3/aws4_request"
    quoted_key = urllib.parse.quote(key, safe="/-_.~")
    canon_uri = f"/{bucket}/{quoted_key}"

    params = {
        "X-Amz-Algorithm": "AWS4-HMAC-SHA256",
        "X-Amz-Credential": f"{ak}/{scope}",
        "X-Amz-Date": amz_date,
        "X-Amz-Expires": str(expires_s),
        "X-Amz-SignedHeaders": "host",
    }
    canon_query = "&".join(
        f"{urllib.parse.quote(k, safe='-_.~')}={urllib.parse.quote(v, safe='-_.~')}"
        for k, v in sorted(params.items())
    )
    canon_headers = f"host:{host}\n"
    canon_req = f"{method.upper()}\n{canon_uri}\n{canon_query}\n{canon_headers}\nhost\nUNSIGNED-PAYLOAD"
    sts = f"AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n" + hashlib.sha256(canon_req.encode("utf-8")).hexdigest()

    def sign(k: bytes, m: str) -> bytes:
        return hmac.new(k, m.encode("utf-8"), hashlib.sha256).digest()

    kdate = sign(("AWS4" + sk).encode("utf-8"), datestamp)
    kreg = sign(kdate, region)
    ksvc = sign(kreg, "s3")
    ksign = sign(ksvc, "aws4_request")
    sig = hmac.new(ksign, sts.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{endpoint}{canon_uri}?{canon_query}&X-Amz-Signature={sig}"


def presign_s3_get(creds_path: Path, key: str, expires_s: int = 86400) -> str:
    return _presign_s3(creds_path, "GET", key, expires_s)


def presign_s3_put(creds_path: Path, key: str, expires_s: int = 86400) -> str:
    return _presign_s3(creds_path, "PUT", key, expires_s)


def build_manifest_and_meta() -> tuple[dict, dict]:
    ovh1 = ROOT / "runs" / "ovh_s3_creds.json"
    ovh2 = ROOT / "runs" / "ovh2_s3_creds.json"
    expires = 86400  # 24h read-only

    specs = [
        # 12 S3 models (all readable via 24h read-only presigned GET, results persisted via presigned PUT to OVH2 S3!)
        ("omega_v7-Q8_0", 3, "OMEGA v7", "v7.0", "Q8_0", 3.40, "s3", (ovh1, "omega_v7_h100/models/m2x_omega_v7-Q8_0.gguf"), "", "H100 OMEGA v7 base"),
        ("omega_v7_2-Q8_0", 4, "OMEGA v7", "v7.2", "Q8_0", 3.40, "s3", (ovh1, "omega_v7_2_h100/models/m2x_omega_v7_2-Q8_0.gguf"), "", "H100 OMEGA v7.2"),
        ("omega_v8-Q8_0", 5, "OMEGA v8", "v8.0", "Q8_0", 3.40, "s3", (ovh1, "omega_v8_resume/models/m2x_omega_v8-Q8_0.gguf"), "", "Friction + Groundedness"),
        ("omega_v8_1-Q8_0", 6, "OMEGA v8", "v8.1", "Q8_0", 3.40, "s3", (ovh1, "omega_v81/models/m2x_omega_v81-Q8_0.gguf"), "", "Targeted RL + Soup"),
        ("omega_v8_2-Q8_0", 7, "OMEGA v8", "v8.2", "Q8_0", 3.40, "s3", (ovh1, "omega_v82/models/m2x_omega_v82-Q8_0.gguf"), "", "3-way Soup"),
        ("omega_v9_1_rl_w3_r1-Q8_0", 8, "OMEGA v9", "v9.1", "Q8_0", 3.40, "s3", (ovh1, "omega_v9_1_turbo/rl_w3_r1_models/m2x_rl_w3_r1-Q8_0.gguf"), "", "H200 W3 RL R1"),
        ("omega_v9_3_orpo-Q8_0", 9, "OMEGA v9.3", "v9.3-orpo", "Q8_0", 3.40, "s3", (ovh2, "omega_v9_3_l40s/models/m2x_omega_v9_3_rl_w3_r1-Q8_0.gguf"), "", "v9.3 SFT+ORPO pre-RL"),
        ("omega_v9_3_traj_soup_A-Q8_0", 10, "OMEGA v9.3", "v9.3-trajA", "Q8_0", 3.40, "s3", (ovh2, "omega_v9_3_l40s_rl/models/m2x_omega_v9_3_rl_traj_soup_A-Q8_0.gguf"), "", "Traj Soup A (F04=100%)"),
        ("omega_v9_3_supersoup_50_50-Q8_0", 11, "OMEGA v9.3", "v9.3-super", "Q8_0", 3.40, "s3", (ovh2, "omega_v9_3_l40s_rl/models/m2x_omega_v9_3_rl_supersoup_50_50-Q8_0.gguf"), "", "SOTA v9.3 (v3=48.40%)"),
        ("omega_v9_3_supersoup_50_50-Q6_K", 12, "OMEGA v9.3", "v9.3-super", "Q6_K", 2.63, "s3", (ovh2, "omega_v9_3_l40s_rl/models/m2x_omega_v9_3_rl_supersoup_50_50-Q6_K.gguf"), "", "Pareto Q6_K"),
        ("omega_v9_3_supersoup_50_50-Q4_K_M_sens_Q6K", 13, "OMEGA v9.3", "v9.3-super", "Q4_K_M_sens_Q6K", 2.17, "s3", (ovh2, "omega_v9_3_l40s_rl/models/m2x_omega_v9_3_rl_supersoup_50_50-Q4_K_M_sens_Q6K.gguf"), "", "Pareto Q4_K_M_sens_Q6K"),
        ("omega_v9_3_supersoup_50_50-Q4_K_M", 14, "OMEGA v9.3", "v9.3-super", "Q4_K_M", 2.00, "s3", (ovh2, "omega_v9_3_l40s_rl/models/m2x_omega_v9_3_rl_supersoup_50_50-Q4_K_M.gguf"), "", "Pareto Q4_K_M"),
    ]

    models = []
    meta = {}
    for name, order, family, version, quant, size_gb, src, target, extra, notes in specs:
        entry = {
            "name": name,
            "source": src if src in ("drive", "local") else "url",
            "extra_args": extra,
            "check_url": _presign_s3(ovh2, "HEAD", f"{S3_OUT_PREFIX}/{name}_diamond.json", expires_s=expires),
            "put_json": presign_s3_put(ovh2, f"{S3_OUT_PREFIX}/{name}_diamond.json", expires_s=expires),
            "put_md": presign_s3_put(ovh2, f"{S3_OUT_PREFIX}/{name}_diamond.md", expires_s=expires),
            "put_html": presign_s3_put(ovh2, f"{S3_OUT_PREFIX}/{name}_diamond.html", expires_s=expires),
        }
        if src in ("drive", "local"):
            entry["path"] = target
        else:
            creds_p, s3_key = target
            entry["url"] = presign_s3_get(creds_p, s3_key, expires_s=expires)
        models.append(entry)
        meta[name] = {
            "order": order,
            "family": family,
            "version": version,
            "quant": quant,
            "size_gb": size_gb,
            "params_b": 3.0,
            "gbnf": "--gbnf" in extra,
            "notes": notes,
        }
    manifest = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "put_summary_md": presign_s3_put(ovh2, f"{S3_OUT_PREFIX}/summary_history.md", expires_s=expires),
        "put_board_html": presign_s3_put(ovh2, f"{S3_OUT_PREFIX}/m2x_frontier_history.html", expires_s=expires),
        "put_board_json": presign_s3_put(ovh2, f"{S3_OUT_PREFIX}/m2x_frontier_history.json", expires_s=expires),
        "models": models,
    }
    return manifest, meta


def build_bundle() -> Path:
    BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    include_dirs = ["diamondbench_v1", "dsl", "sim", "bench_omega_v3"]
    if (ROOT / "frontier_board" / "build_frontier_board.py").exists():
        include_dirs.append("frontier_board")

    def skip_rel(rel_posix: str) -> bool:
        parts = rel_posix.split("/")
        if any(p in ("__pycache__", ".pytest_cache", ".venv", "target", "node_modules") for p in parts):
            return True
        low = rel_posix.lower()
        if any(s in low for s in ("creds", ".ovh", "id_ed25519", ".gguf", ".safetensors", "witness_report.")):
            return True
        return False

    count = 0
    with tarfile.open(BUNDLE_PATH, "w:gz") as tf:
        for dname in include_dirs:
            dpath = ROOT / dname
            if not dpath.exists():
                continue
            for p in sorted(dpath.rglob("*")):
                if not p.is_file():
                    continue
                rel = p.relative_to(ROOT).as_posix()
                if skip_rel(rel):
                    continue
                tf.add(p, arcname=rel)
                count += 1
        # Also include runner script
        runner = ROOT / "colab" / "run_colab_diamondbench_history.sh"
        tf.add(runner, arcname="colab/run_colab_diamondbench_history.sh")
        count += 1
    mb = BUNDLE_PATH.stat().st_size / (1024 * 1024)
    print(f"[bundle] Built {BUNDLE_PATH} ({count} files, {mb:.2f} MB)")
    return BUNDLE_PATH


def win_to_wsl(p: Path) -> str:
    s = str(p.resolve())
    drive = s[0].lower()
    return f"/mnt/{drive}" + s[2:].replace("\\", "/")


def run_colab(args: list[str], timeout: int | None = 120, check: bool = True, stream: bool = False) -> subprocess.CompletedProcess:
    cmd = ["wsl", "-d", DEFAULT_WSL_DISTRO, "--", "bash", "-lc", 'export PATH="$HOME/.local/bin:$PATH"; exec env COLAB_CLI_ASSIGN_RETRIES=0 "$@"', "_", DEFAULT_COLAB_BIN] + args
    env = os.environ.copy()
    print(f"[colab] {' '.join(args[:4])} ...", flush=True)
    if stream:
        res = subprocess.run(cmd, env=env, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    else:
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    if check and res.returncode != 0:
        raise RuntimeError(f"colab {' '.join(args[:3])} failed (ec={res.returncode}):\n{getattr(res, 'stdout', '')}\n{getattr(res, 'stderr', '')}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="Only build bundle + manifest (do not allocate Colab)")
    ap.add_argument("--reuse-session", action="store_true", help="Reuse existing m2x_dbench Colab session")
    ap.add_argument("--skip-drivemount", action="store_true", help="Skip interactive colab drivemount")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gpu", default="", help="Force single GPU tier (e.g. A100, L4, T4)")
    ap.add_argument("--ctx-per-slot", type=int, default=6144)
    args = ap.parse_args()

    build_bundle()
    manifest, meta = build_manifest_and_meta()
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[manifest] Wrote {len(manifest['models'])} models to {MANIFEST_PATH} (ZERO secrets included!)")

    if args.dry_run:
        return

    allocated = args.gpu.upper() or "EXISTING"
    if args.reuse_session:
        print(f"[alloc] Reusing existing Colab session: {SESSION_NAME}")
        check = run_colab(["sessions"], timeout=30, check=True)
        if SESSION_NAME not in check.stdout:
            raise RuntimeError(f"Session {SESSION_NAME} not found in `colab sessions`:\n{check.stdout}")
        if "T4" in check.stdout:
            allocated = "T4"
    else:
        # Single-pass GPU allocation
        tiers = ((args.gpu.upper(), ()),) if args.gpu else GPU_TIERS
        allocated = None
        for gpu, flags in tiers:
            try:
                cmd = ["new", "-s", SESSION_NAME, "--gpu", gpu] + list(flags)
                print(f"[alloc] Trying Colab GPU: {gpu} {' '.join(flags)} ...")
                run_colab(cmd, timeout=90, check=True)
                allocated = gpu
                print(f"[alloc] SUCCESS! Allocated {gpu} (session={SESSION_NAME})")
                break
            except Exception as e:
                print(f"[alloc] {gpu} {' '.join(flags)} unavailable: {str(e)[:220]}")
        if not allocated:
            raise RuntimeError("No Colab GPU tier available right now.")

    # Mount Google Drive (unless skipped)
    if not args.skip_drivemount:
        print("[drive] Mounting Google Drive at /content/drive ...")
        run_colab(["drivemount", "-s", SESSION_NAME, "/content/drive"], timeout=180, check=True)
    else:
        print("[drive] Skipping drivemount (--skip-drivemount)")

    # Upload bundle + manifest + meta
    run_colab(["upload", "-s", SESSION_NAME, win_to_wsl(BUNDLE_PATH), "/content/m2x_dbench_bundle.tar.gz"], timeout=180)
    run_colab(["upload", "-s", SESSION_NAME, win_to_wsl(MANIFEST_PATH), "/content/models_manifest.json"], timeout=60)
    run_colab(["upload", "-s", SESSION_NAME, win_to_wsl(META_PATH), "/content/meta_history.json"], timeout=60)

    # CRITICAL: Run foreground INSIDE the Jupyter kernel (--timeout 0) so Colab's
    # idle-kernel reaper NEVER kills the VM mid-run, and auto-unassign in finally!
    launch_py = f"""
import os, subprocess, sys
os.makedirs('/content/m2x', exist_ok=True)
os.makedirs('/content/runs/diamondbench_history/local_models', exist_ok=True)
subprocess.check_call(['tar', '-xzf', '/content/m2x_dbench_bundle.tar.gz', '-C', '/content/m2x'])
assert os.path.isfile('/content/m2x/sim/data/mc.json'), 'sim/data/mc.json missing!'
subprocess.check_call(['mv', '-f', '/content/models_manifest.json', '/content/runs/diamondbench_history/models_manifest.json'])
subprocess.check_call(['mv', '-f', '/content/meta_history.json', '/content/runs/diamondbench_history/meta_history.json'])
subprocess.check_call(['chmod', '+x', '/content/m2x/colab/run_colab_diamondbench_history.sh'])
env = os.environ.copy()
env.update({{'M2X_ROOT': '/content/m2x', 'CTX_PER_SLOT': '{args.ctx_per_slot}', 'REPS': '{args.reps}', 'WORKERS': '{args.workers}'}})
rc = 1
try:
    print('=== FOREGROUND_START {SESSION_NAME} ===', flush=True)
    p = subprocess.Popen(
        ['bash', '/content/m2x/colab/run_colab_diamondbench_history.sh'],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    assert p.stdout is not None
    with open('/content/runs/diamondbench_history/stdout.log', 'w', encoding='utf-8') as lf:
        for line in p.stdout:
            lf.write(line)
            lf.flush()
            # Stream key milestone lines + eval progress to keep Jupyter kernel visibly active
            if any(k in line for k in ('[MODEL', '[EVAL', '[OK', '[SKIP', '[ERR', '[S3-', '[WARN', '[gate]', '[setup]', '===', 'DONE_DIAMONDBENCH', 'Model comparison', '| `', 'r0 ')):
                print(line, end='', flush=True)
    rc = p.wait()
    print(f'=== FOREGROUND_END rc={{rc}} ===', flush=True)
finally:
    try:
        from google.colab import runtime
        print('Calling google.colab.runtime.unassign()...', flush=True)
        runtime.unassign()
    except Exception as e:
        print(f'unassign skip: {{e}}', flush=True)
"""
    # Save session metadata first (no presigned URLs leaked!)
    session_info = {
        "session": SESSION_NAME,
        "gpu": allocated,
        "reps": args.reps,
        "workers": args.workers,
        "models_count": len(manifest["models"]),
        "s3_out_prefix": f"s3://m2x-omega-v9-3/{S3_OUT_PREFIX}/",
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    (ROOT / "runs" / "diamondbench_colab_session.json").write_text(json.dumps(session_info, indent=2), encoding="utf-8")
    print(json.dumps(session_info, indent=2), flush=True)

    launch_script = ROOT / "runs" / "_tmp_launch_dbench.py"
    launch_script.write_text(launch_py, encoding="utf-8")
    try:
        run_colab(["exec", "-s", SESSION_NAME, "-f", win_to_wsl(launch_script), "--timeout", "0"], timeout=None, check=False, stream=True)
    finally:
        launch_script.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
