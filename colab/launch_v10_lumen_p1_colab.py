#!/usr/bin/env python3
"""Launch M2X OMEGA v10 DiamondBench v1 + M2X-LUMEN Phase 1 TTC Ablation on Colab GPU.

Guarantees:
  - ZERO AWS/OVH credentials ever uploaded to Colab (only 24h read-only single-object
    S3 presigned GET URLs + 24h single-object presigned PUT/HEAD URLs on OVH2 S3).
  - Runs foreground inside `colab exec --timeout 0` to defeat Colab's idle-kernel reaper.
  - Always calls `google.colab.runtime.unassign()` inside `finally:` (0 CU wasted!).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import hmac
import json
import os
import subprocess
import tarfile
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WSL_DISTRO = "Ubuntu-24.04"
DEFAULT_COLAB_BIN = os.environ.get("COLAB_BIN", "colab")
BUNDLE_PATH = ROOT / "runs" / "m2x_v10_lumen_p1_colab_bundle.tar.gz"
MANIFEST_PATH = ROOT / "runs" / "v10_lumen_p1_manifest.json"
SESSION_NAME = "m2x_v10_lumen_p1"
S3_OUT_PREFIX = "diamondbench_v1_history/reports"

GPU_TIERS = (
    ("A100", ("--high-mem",)),
    ("A100", ()),
    ("L4", ()),
    ("T4", ("--high-mem",)),
    ("T4", ()),
)


def _presign_s3(creds_path: Path, method: str, key: str, expires_s: int = 86400) -> str:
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


def build_manifest() -> dict:
    ovh2 = ROOT / "runs" / "ovh2_s3_creds.json"
    expires = 86400
    specs = [
        ("omega_v10_rlA_r2-Q4_K_M", "omega_v10_ovh2/models/m2x_omega_v10_rlA_r2_QAT-Q4_K_M.gguf", False),
        ("omega_v10_rlA_r2-Q4_K_M_sens_Q6K", "omega_v10_ovh2/models/m2x_omega_v10_rlA_r2_QAT-Q4_K_M_sens_Q6K.gguf", False),
        ("omega_v10_rlA_r2-Q6_K", "omega_v10_ovh2/models/m2x_omega_v10_rlA_r2_QAT-Q6_K.gguf", False),
        ("omega_v10_rlA_r2-Q8_0", "omega_v10_ovh2/models/m2x_omega_v10_rlA_r2_QAT-Q8_0.gguf", True),
    ]
    models = []
    for name, s3_key, keep in specs:
        models.append(
            {
                "name": name,
                "url": _presign_s3(ovh2, "GET", s3_key, expires),
                "keep_for_lumen": keep,
                "check_url": _presign_s3(ovh2, "HEAD", f"{S3_OUT_PREFIX}/{name}_diamond.json", expires),
                "put_json": _presign_s3(ovh2, "PUT", f"{S3_OUT_PREFIX}/{name}_diamond.json", expires),
                "put_md": _presign_s3(ovh2, "PUT", f"{S3_OUT_PREFIX}/{name}_diamond.md", expires),
                "put_html": _presign_s3(ovh2, "PUT", f"{S3_OUT_PREFIX}/{name}_diamond.html", expires),
            }
        )
    return {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "models": models,
        "lumen_p1": {
            "check_url": _presign_s3(ovh2, "HEAD", f"{S3_OUT_PREFIX}/lumen_p1_v10_board.json", expires),
            "put_json": _presign_s3(ovh2, "PUT", f"{S3_OUT_PREFIX}/lumen_p1_v10_ablation.json", expires),
            "put_md": _presign_s3(ovh2, "PUT", f"{S3_OUT_PREFIX}/lumen_p1_v10_ablation.md", expires),
            "put_board_json": _presign_s3(ovh2, "PUT", f"{S3_OUT_PREFIX}/lumen_p1_v10_board.json", expires),
            "put_board_meta": _presign_s3(ovh2, "PUT", f"{S3_OUT_PREFIX}/lumen_p1_v10_board_meta.json", expires),
        },
    }


def build_bundle() -> Path:
    BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    include_dirs = ["diamondbench_v1", "dsl", "sim", "bench_omega_v3", "frontier_board", "lumen"]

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
        runner = ROOT / "colab" / "run_colab_v10_lumen_p1.sh"
        tf.add(runner, arcname="colab/run_colab_v10_lumen_p1.sh")
        count += 1
    mb = BUNDLE_PATH.stat().st_size / (1024 * 1024)
    print(f"[bundle] Built {BUNDLE_PATH} ({count} files, {mb:.2f} MB)", flush=True)
    return BUNDLE_PATH


def win_to_wsl(p: Path) -> str:
    s = str(p.resolve())
    drive = s[0].lower()
    return f"/mnt/{drive}" + s[2:].replace("\\", "/")


def run_colab(args: list[str], timeout: int | None = 120, check: bool = True, stream: bool = False) -> subprocess.CompletedProcess:
    cmd = ["wsl", "-d", DEFAULT_WSL_DISTRO, "--", "bash", "-lc", 'export PATH="$HOME/.local/bin:$PATH"; exec env COLAB_CLI_ASSIGN_RETRIES=0 "$@"', "_", DEFAULT_COLAB_BIN] + args
    print(f"[colab] {' '.join(args[:4])} ...", flush=True)
    if stream:
        res = subprocess.run(cmd, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    else:
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    if check and res.returncode != 0:
        raise RuntimeError(
            f"colab {' '.join(args[:3])} failed (ec={res.returncode}):\n"
            f"{getattr(res, 'stdout', '')}\n{getattr(res, 'stderr', '')}"
        )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-drivemount", action="store_true")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--workers", type=int, default=0, help="0 = auto (8 on L4/A100, 4 on T4)")
    ap.add_argument("--gpu", default="")
    ap.add_argument("--ctx-per-slot", type=int, default=6144)
    args = ap.parse_args()

    build_bundle()
    manifest = build_manifest()
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[manifest] Wrote {len(manifest['models'])} v10 models + lumen_p1 to {MANIFEST_PATH} (ZERO secrets!)", flush=True)

    if args.dry_run:
        return

    tiers = ((args.gpu.upper(), ()),) if args.gpu else GPU_TIERS
    allocated = None
    for gpu, flags in tiers:
        try:
            cmd = ["new", "-s", SESSION_NAME, "--gpu", gpu] + list(flags)
            print(f"[alloc] Trying Colab GPU: {gpu} {' '.join(flags)} ...", flush=True)
            run_colab(cmd, timeout=90, check=True)
            allocated = gpu
            print(f"[alloc] SUCCESS! Allocated {gpu} (session={SESSION_NAME})", flush=True)
            break
        except Exception as exc:
            print(f"[alloc] {gpu} {' '.join(flags)} unavailable: {str(exc)[:220]}", flush=True)
    if not allocated:
        raise RuntimeError("No Colab GPU tier available right now.")

    try:
        run_colab(["upload", "-s", SESSION_NAME, win_to_wsl(BUNDLE_PATH), "/content/m2x_v10_lumen_p1_bundle.tar.gz"], timeout=180)
        run_colab(["upload", "-s", SESSION_NAME, win_to_wsl(MANIFEST_PATH), "/content/v10_lumen_p1_manifest.json"], timeout=60)

        workers_env = f"'WORKERS_OVERRIDE': '{args.workers}'," if args.workers > 0 else ""
        launch_py = f"""
import os, subprocess
os.makedirs('/content/m2x', exist_ok=True)
os.makedirs('/content/runs/v10_lumen_p1', exist_ok=True)
subprocess.check_call(['tar', '-xzf', '/content/m2x_v10_lumen_p1_bundle.tar.gz', '-C', '/content/m2x'])
assert os.path.isfile('/content/m2x/sim/data/mc.json'), 'sim/data/mc.json missing!'
assert os.path.isfile('/content/m2x/lumen/eval_lumen_ablation.py'), 'lumen/eval_lumen_ablation.py missing!'
subprocess.check_call(['mv', '-f', '/content/v10_lumen_p1_manifest.json', '/content/runs/v10_lumen_p1/v10_lumen_p1_manifest.json'])
subprocess.check_call(['chmod', '+x', '/content/m2x/colab/run_colab_v10_lumen_p1.sh'])
env = os.environ.copy()
env.update({{'M2X_ROOT': '/content/m2x', 'CTX_PER_SLOT': '{args.ctx_per_slot}', 'REPS': '{args.reps}', {workers_env}}})
rc = 1
try:
    print('=== FOREGROUND_START {SESSION_NAME} ===', flush=True)
    p = subprocess.Popen(
        ['bash', '/content/m2x/colab/run_colab_v10_lumen_p1.sh'],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    assert p.stdout is not None
    with open('/content/runs/v10_lumen_p1/stdout.log', 'w', encoding='utf-8') as lf:
        for line in p.stdout:
            lf.write(line)
            lf.flush()
            if any(k in line for k in ('[MODEL', '[EVAL', '[OK', '[SKIP', '[ERR', '[S3-', '[WARN', '[gate]', '[setup]', '[LUMEN]', '===', 'DONE_V10_LUMEN_P1', '| Bo1', '| DynamicGBNF', '| DreamBo4', '| LUMEN', '| Mode', '| ---')):
                print(line, end='', flush=True)
    rc = p.wait()
    print(f'=== FOREGROUND_EXIT rc={{rc}} ===', flush=True)
finally:
    print('=== AUTO_UNASSIGN {SESSION_NAME} ===', flush=True)
    try:
        from google.colab import runtime
        runtime.unassign()
    except Exception as exc:
        print(f'unassign error: {{exc}}', flush=True)
if rc != 0:
    raise SystemExit(rc)
"""
        launch_script = ROOT / "runs" / "_tmp_launch_v10_lumen_p1.py"
        launch_script.write_text(launch_py, encoding="utf-8")
        try:
            run_colab(["exec", "-s", SESSION_NAME, "-f", win_to_wsl(launch_script), "--timeout", "0"], timeout=None, check=True, stream=True)
        finally:
            launch_script.unlink(missing_ok=True)
    finally:
        # Belt-and-suspenders check to guarantee 0 CU/hr even on local crash/interrupt
        try:
            run_colab(["stop", "-s", SESSION_NAME], timeout=60, check=False)
        except Exception:
            pass


if __name__ == "__main__":
    main()
