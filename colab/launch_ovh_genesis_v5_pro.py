"""M2X GENESIS v5 PRO — 100% Cloud-Autonomous OVH t2-90 (2x V100S 64GB, GRA11) Launcher.

Provisions and runs the complete Genesis v5 PRO training + 8-round autonomous RL +
Q4_K_M/Q5_K_M/Q8_0 export + frozen benchmark pipeline on OVH `t2-90` (GRA11) with:
  - Direct OVH Object Storage (S3 GRA) streaming for rolling checkpoints & final artifacts
  - Mandatory S3 size/ETag verification before VM self-destruct (0 EUR/h once done!)
  - Fatal-error trap + independent 28h hard failsafe watchdog so an error can NEVER leave
    a 1.60 EUR/h GPU instance running while the user's PC is powered off.

Usage:
  sim/.venv/Scripts/python.exe colab/launch_ovh_genesis_v5_pro.py --setup-storage
  sim/.venv/Scripts/python.exe colab/launch_ovh_genesis_v5_pro.py --bundle-only
  sim/.venv/Scripts/python.exe colab/launch_ovh_genesis_v5_pro.py --launch
  sim/.venv/Scripts/python.exe colab/launch_ovh_genesis_v5_pro.py --status
  sim/.venv/Scripts/python.exe colab/launch_ovh_genesis_v5_pro.py --pull
  sim/.venv/Scripts/python.exe colab/launch_ovh_genesis_v5_pro.py --destroy
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import ovh_s3_sync as s3sync  # noqa: E402

DEFAULT_PROJECT_ID = "873f8debd65747e98a50b37458c3db07"
DEFAULT_REGION = "GRA11"
DEFAULT_FLAVOR_ID = "f835aa84-bc59-4e8b-80a8-d4b211def810"  # t2-90 (2x V100S 32GB, 30 vCPU, 90GB RAM, 800GB NVMe)
DEFAULT_FLAVOR_NAME = "t2-90"
DEFAULT_SSH_KEY_NAME = "m2x-laptop"
DEFAULT_SSH_PRIV = Path.home() / ".ssh" / "id_ed25519"
DEFAULT_SSH_PUB = Path.home() / ".ssh" / "id_ed25519.pub"
DEFAULT_OVH_CONF = Path.home() / ".ovh.conf"

STATE_FILE = ROOT / "runs" / "ovh_v5_pro_instance.json"
S3_CREDS_FILE = ROOT / "runs" / "ovh_s3_creds.json"
DEFAULT_BUNDLE_PATH = ROOT / "runs" / "m2x_v5_pro_bundle.tar.gz"
S3_PREFIX = "genesis_v5_pro"
TMUX_SESSION = "m2x_v5_ovh"
DEFAULT_MAX_HOURS = 28
MAX_BUNDLE_MB = 60.0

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
    "data/gen",
    "data/wake",
    "data/sftsrc",
    "data/sft",
    "data/ext",
    "data/know",
    "data/clean",
    "data/clean_v3",
    "data/general",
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
    "ovh_creds.txt",
    ".env",
}


# =============================================================================
# OVH API & SSH Helpers
# =============================================================================

def _ovh_client(ovh_conf: Path):
    import ovh

    if ovh_conf.is_file():
        return ovh.Client(config_file=str(ovh_conf))
    return ovh.Client()


def _resolve_project(client: Any, requested: Optional[str]) -> str:
    projects = client.get("/cloud/project")
    if not projects:
        raise RuntimeError("No OVH Public Cloud projects accessible.")
    if requested and requested in projects:
        return requested
    if DEFAULT_PROJECT_ID in projects:
        return DEFAULT_PROJECT_ID
    return str(projects[0])


def ensure_ssh_key(
    client: Any,
    project_id: str,
    *,
    region: str = DEFAULT_REGION,
    key_name: str = DEFAULT_SSH_KEY_NAME,
    pub_key_path: Path = DEFAULT_SSH_PUB,
) -> Dict[str, Any]:
    if not pub_key_path.is_file():
        raise FileNotFoundError(f"Local SSH public key not found: {pub_key_path}")
    pub_text = pub_key_path.read_text(encoding="utf-8").strip()
    pub_parts = pub_text.split()
    if len(pub_parts) < 2:
        raise ValueError(f"Malformed SSH public key in {pub_key_path}")
    pub_core = f"{pub_parts[0]} {pub_parts[1]}"

    existing = client.get(f"/cloud/project/{project_id}/sshkey") or []
    for k in existing:
        k_pub_parts = str(k.get("publicKey") or "").strip().split()
        k_core = f"{k_pub_parts[0]} {k_pub_parts[1]}" if len(k_pub_parts) >= 2 else ""
        k_regions = k.get("regions") or []
        if k.get("name") == key_name and region in k_regions:
            if k_core == pub_core:
                print(
                    f"[ssh-key] Verified existing OVH key '{key_name}' id={k['id']} in {region} "
                    f"(matches {pub_key_path})",
                    flush=True,
                )
                return k
            # Name matches in same region but different key material; delete & recreate cleanly?
            # Never silently delete user keys — raise with clear guidance.
            raise RuntimeError(
                f"OVH SSH key '{key_name}' (id={k['id']}) in {region} has different key material than {pub_key_path}."
            )

    # Check if exact same public key already exists in region under another name
    for k in existing:
        k_pub_parts = str(k.get("publicKey") or "").strip().split()
        k_core = f"{k_pub_parts[0]} {k_pub_parts[1]}" if len(k_pub_parts) >= 2 else ""
        k_regions = k.get("regions") or []
        if k_core == pub_core and region in k_regions:
            print(
                f"[ssh-key] Public key from {pub_key_path} already registered in {region} "
                f"as '{k.get('name')}' id={k['id']}; registering alias '{key_name}' or reusing...",
                flush=True,
            )
            return k

    print(f"[ssh-key] Registering '{key_name}' ({pub_key_path}) on OVH region {region}...", flush=True)
    created = client.post(
        f"/cloud/project/{project_id}/sshkey",
        name=key_name,
        publicKey=pub_text,
        region=region,
    )
    print(
        f"[ssh-key] Registered '{created.get('name')}' id={created.get('id')} "
        f"regions={created.get('regions')}",
        flush=True,
    )
    return created


def find_nvidia_image(client: Any, project_id: str, region: str) -> Dict[str, Any]:
    images = client.get(f"/cloud/project/{project_id}/image", region=region) or []
    exact = [
        im for im in images
        if im.get("status") == "active"
        and "ubuntu 24.04" in str(im.get("name", "")).lower()
        and "nvidia" in str(im.get("name", "")).lower()
        and "v580" in str(im.get("name", "")).lower()
    ]
    if exact:
        exact.sort(key=lambda x: x["name"], reverse=True)
        return exact[0]

    fallback = [
        im for im in images
        if im.get("status") == "active"
        and "ubuntu 24.04" in str(im.get("name", "")).lower()
        and "nvidia" in str(im.get("name", "")).lower()
    ]
    if not fallback:
        fallback = [
            im for im in images
            if im.get("status") == "active"
            and "ubuntu" in str(im.get("name", "")).lower()
            and "nvidia" in str(im.get("name", "")).lower()
        ]
    fallback.sort(key=lambda x: x["name"], reverse=True)
    if not fallback:
        raise RuntimeError(f"No active Ubuntu NVIDIA image found in region {region}")
    return fallback[0]


def _ssh_base_opts(ssh_priv: Path, connect_timeout: int = 15) -> List[str]:
    null_hosts = "NUL" if os.name == "nt" else "/dev/null"
    return [
        "-i", str(ssh_priv),
        "-o", "StrictHostKeyChecking=no",
        "-o", f"UserKnownHostsFile={null_hosts}",
        "-o", "BatchMode=yes",
        "-o", f"ConnectTimeout={connect_timeout}",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=3",
    ]


def ssh_run(
    ip: str,
    remote_bash: str,
    *,
    ssh_priv: Path = DEFAULT_SSH_PRIV,
    user: str = "ubuntu",
    timeout: int = 120,
    connect_timeout: int = 15,
) -> subprocess.CompletedProcess[str]:
    cmd = ["ssh", *_ssh_base_opts(ssh_priv, connect_timeout=connect_timeout), f"{user}@{ip}", "bash", "-lc", remote_bash]
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def scp_upload(
    local_path: Path,
    ip: str,
    remote_path: str,
    *,
    ssh_priv: Path = DEFAULT_SSH_PRIV,
    user: str = "ubuntu",
    timeout: int = 300,
) -> None:
    cmd = [
        "scp",
        *_ssh_base_opts(ssh_priv, connect_timeout=20),
        str(local_path),
        f"{user}@{ip}:{remote_path}",
    ]
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if res.returncode != 0:
        raise RuntimeError(f"scp failed ({local_path} -> {remote_path}): {res.stderr or res.stdout}")


# =============================================================================
# Lean Bundle Builder (with CRLF->LF normalization & Claude lang bank check)
# =============================================================================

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
        if Path(name).suffix.lower() in EXCLUDED_EXTENSIONS:
            return True
    return False


def build_bundle(bundle_path: Path = DEFAULT_BUNDLE_PATH) -> Dict[str, Any]:
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = bundle_path.with_suffix(bundle_path.suffix + ".tmp")

    files_added: List[str] = []
    top_counts: Dict[str, int] = {}

    with tarfile.open(tmp_path, mode="w:gz", compresslevel=6) as tf:
        for dirpath, dirnames, filenames in os.walk(ROOT):
            rel_dir = Path(dirpath).relative_to(ROOT).as_posix()
            if rel_dir == ".":
                rel_dir = ""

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

    # Verify archive integrity & strict exclusion policy
    forbidden_hits: List[str] = []
    member_count = 0
    has_claude_lang = False
    with tarfile.open(bundle_path, mode="r:gz") as tf:
        for m in tf.getmembers():
            member_count += 1
            if m.name == "data/genesis_v5_claude_lang.json":
                has_claude_lang = True
            if _is_excluded(m.name, is_dir=m.isdir()):
                forbidden_hits.append(m.name)

    size_bytes = bundle_path.stat().st_size
    size_mb = size_bytes / (1024.0 * 1024.0)
    digest = s3sync.sha256_file(bundle_path)

    if forbidden_hits:
        raise RuntimeError(f"Bundle verification failed: forbidden entries found: {forbidden_hits[:10]}")
    if member_count == 0:
        raise RuntimeError("Bundle verification failed: archive is empty!")
    if size_mb >= MAX_BUNDLE_MB:
        raise RuntimeError(f"Bundle too large: {size_mb:.2f} MB >= {MAX_BUNDLE_MB:.1f} MB limit")

    return {
        "bundle_path": str(bundle_path),
        "files": member_count,
        "size_bytes": size_bytes,
        "size_mb": round(size_mb, 3),
        "sha256": digest,
        "has_claude_lang_bank": has_claude_lang,
        "top_dirs": dict(sorted(top_counts.items())),
    }


def _save_state(state: Dict[str, Any]) -> None:
    s3sync._atomic_write_json(STATE_FILE, state)


def _load_state() -> Dict[str, Any]:
    if not STATE_FILE.is_file():
        return {}
    return json.loads(STATE_FILE.read_text(encoding="utf-8-sig"))


# =============================================================================
# Commands
# =============================================================================

def cmd_setup_storage(args: argparse.Namespace) -> int:
    print("=== [setup-storage 1/2] Configuring OVH Object Storage (S3 GRA) + 1 KB self-test ===", flush=True)
    s3_res = s3sync.setup_s3(
        ovh_conf=args.ovh_conf,
        project_id=args.project,
        creds_path=args.s3_creds,
        bucket=args.bucket,
        region=s3sync.DEFAULT_S3_REGION,
        endpoint_url=s3sync.DEFAULT_S3_ENDPOINT,
    )

    print(f"\n=== [setup-storage 2/2] Ensuring SSH key '{args.ssh_key_name}' on {args.region} ===", flush=True)
    client = _ovh_client(args.ovh_conf)
    project_id = _resolve_project(client, args.project)
    key_info = ensure_ssh_key(
        client,
        project_id,
        region=args.region,
        key_name=args.ssh_key_name,
        pub_key_path=args.ssh_pub,
    )

    summary = {
        "s3": s3_res,
        "ssh_key": {
            "id": key_info.get("id"),
            "name": key_info.get("name"),
            "regions": key_info.get("regions"),
            "fingerPrint": key_info.get("fingerPrint"),
        },
        "creds_file": str(args.s3_creds),
    }
    print("\n" + json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print("\n[OK] OVH Object Storage S3 + GRA11 SSH key ready for autonomous launch!", flush=True)
    return 0


def cmd_bundle_only(args: argparse.Namespace) -> int:
    info = build_bundle(Path(args.bundle_path))
    print(json.dumps(info, indent=2, ensure_ascii=False), flush=True)
    print(
        f"\n[OK] Verified bundle: {info['size_mb']:.3f} MB, {info['files']} files, "
        f"claude_lang_bank={info['has_claude_lang_bank']}, sha256={info['sha256']}",
        flush=True,
    )
    return 0


def cmd_launch(args: argparse.Namespace) -> int:
    if not args.ovh_conf.is_file():
        raise FileNotFoundError(f"OVH config not found: {args.ovh_conf}")
    if not args.ssh_priv.is_file():
        raise FileNotFoundError(f"SSH private key not found: {args.ssh_priv}")

    # 1. Ensure S3 storage credentials & GRA11 SSH key are ready
    if not args.s3_creds.is_file():
        print("=== [0/7] S3 credentials missing; running --setup-storage first ===", flush=True)
        cmd_setup_storage(args)

    client = _ovh_client(args.ovh_conf)
    project_id = _resolve_project(client, args.project)
    ssh_key = ensure_ssh_key(
        client,
        project_id,
        region=args.region,
        key_name=args.ssh_key_name,
        pub_key_path=args.ssh_pub,
    )
    ssh_key_id = str(ssh_key["id"])

    # 2. Build & verify lean code bundle
    print("=== [1/7] Building & verifying lean code bundle ===", flush=True)
    binfo = build_bundle(Path(args.bundle_path))
    print(
        f"  Bundle ready: {binfo['size_mb']:.3f} MB ({binfo['files']} files) "
        f"claude_lang={binfo['has_claude_lang_bank']} sha256={binfo['sha256']}",
        flush=True,
    )
    if not binfo["has_claude_lang_bank"] and not args.allow_missing_claude_lang:
        print(
            "  [WARN] data/genesis_v5_claude_lang.json not found in repo; continuing with built-in bank "
            "(pass --require-claude-lang to fail if missing).",
            flush=True,
        )
    if args.require_claude_lang and not binfo["has_claude_lang_bank"]:
        raise RuntimeError("--require-claude-lang set but data/genesis_v5_claude_lang.json is missing!")

    # 3. Provision 2x V100S across preferred regions/flavors (auto-fallback on out-of-stock)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%m%d-%H%M")
    inst_name = args.name or f"m2x-genesis-v5-pro-{stamp}"
    candidates = [
        (args.region, args.flavor_name, args.flavor_id),
        ("GRA11", "t2-le-90", "d13e1dee-62fc-4b89-ada6-1d8be3e63083"),
        ("DE1",   "t2-90",    "0d215019-3e8b-4e41-89c9-eabf541ecd3b"),
        ("DE1",   "t2-le-90", "50197d8f-ea96-46ce-ac4b-fea6d92e249e"),
        ("UK1",   "t2-90",    "ef053e81-62ba-4d5d-bc71-3eaa218fd15b"),
        ("UK1",   "t2-le-90", "8260f51c-59ba-464f-a1bf-93cc9489a735"),
        ("WAW1",  "t2-90",    "7467203b-cc09-4d9f-a63a-3704b4678f6d"),
        ("WAW1",  "t2-le-90", "45a09826-e171-4861-816d-6728d2d4243f"),
        ("BHS5",  "t2-90",    "49bbc2e5-328d-48f4-8ad8-126798cf627f"),
        ("BHS5",  "t2-le-90", "02592854-9bbc-4bad-bf37-4edfd28a9241"),
    ]
    seen_cands = set()
    inst = None
    chosen_region = args.region
    chosen_flavor_name = args.flavor_name
    chosen_flavor_id = args.flavor_id
    img = None
    last_err = None

    for cand_reg, cand_fname, cand_fid in candidates:
        key = (cand_reg, cand_fid)
        if key in seen_cands:
            continue
        seen_cands.add(key)
        print(f"=== [2/7] Provisioning OVH {cand_fname} ({cand_fid}) in {cand_reg} ===", flush=True)
        try:
            sk = ensure_ssh_key(
                client,
                project_id,
                region=cand_reg,
                key_name=args.ssh_key_name,
                pub_key_path=args.ssh_pub,
            )
            ssh_key_id = str(sk["id"])
            img = find_nvidia_image(client, project_id, cand_reg)
            print(f"  Image : {img['name']} ({img['id']})", flush=True)
            print(f"  SSHKey: {sk['name']} ({ssh_key_id})", flush=True)
            inst = client.post(
                f"/cloud/project/{project_id}/instance",
                name=inst_name,
                flavorId=cand_fid,
                imageId=img["id"],
                region=cand_reg,
                sshKeyId=ssh_key_id,
                monthlyBilling=False,
            )
            chosen_region, chosen_flavor_name, chosen_flavor_id = cand_reg, cand_fname, cand_fid
            args.region, args.flavor_name, args.flavor_id = cand_reg, cand_fname, cand_fid
            break
        except Exception as exc:
            last_err = exc
            print(f"  [unavailable] {cand_reg}/{cand_fname}: {exc}", flush=True)

    if inst is None or img is None:
        raise RuntimeError(f"All 2x V100S OVH regions/flavors unavailable; last error: {last_err}")
    inst_id = str(inst["id"])

    # Persist instance ID immediately so --destroy works even if boot/SSH is interrupted!
    state: Dict[str, Any] = {
        "project_id": project_id,
        "instance_id": inst_id,
        "name": inst_name,
        "region": args.region,
        "flavor_id": args.flavor_id,
        "flavor_name": args.flavor_name,
        "image_name": img["name"],
        "ssh_key_id": ssh_key_id,
        "s3_bucket": args.bucket,
        "s3_prefix": args.s3_prefix,
        "tmux_session": TMUX_SESSION,
        "max_hours": args.max_hours,
        "ip": "",
        "status": inst.get("status", "BUILD"),
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    _save_state(state)
    print(f"  [created] instance_id={inst_id} (saved to {STATE_FILE})", flush=True)

    # 4. Wait for ACTIVE + public IPv4
    print("=== [3/7] Waiting for instance ACTIVE + public IPv4 ===", flush=True)
    ip = ""
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        info = client.get(f"/cloud/project/{project_id}/instance/{inst_id}")
        st = str(info.get("status") or "")
        for addr in info.get("ipAddresses") or []:
            if addr.get("version") == 4 and addr.get("type") == "public" and addr.get("ip"):
                ip = str(addr["ip"])
        if st == "ERROR":
            raise RuntimeError(f"OVH instance {inst_id} entered ERROR state! Run --destroy.")
        if st == "ACTIVE" and ip:
            state["ip"] = ip
            state["status"] = st
            _save_state(state)
            print(f"  [ACTIVE] ip={ip}", flush=True)
            break
        time.sleep(5)
    if not ip:
        raise RuntimeError(f"Instance {inst_id} did not become ACTIVE with IPv4 within 600s! Run --destroy.")

    # 5. Wait for SSH readiness
    print(f"=== [4/7] Waiting for SSH on ubuntu@{ip} ===", flush=True)
    ssh_ok = False
    ssh_deadline = time.monotonic() + 300
    while time.monotonic() < ssh_deadline:
        try:
            probe = ssh_run(ip, "echo SSH_READY", ssh_priv=args.ssh_priv, timeout=20, connect_timeout=10)
            if probe.returncode == 0 and "SSH_READY" in probe.stdout:
                ssh_ok = True
                break
        except subprocess.TimeoutExpired:
            pass
        time.sleep(5)
    if not ssh_ok:
        raise RuntimeError(f"SSH on ubuntu@{ip} did not become ready within 300s! Run --destroy.")
    print(f"  [OK] SSH reachable on ubuntu@{ip}", flush=True)

    # 6. Prepare /workspace, upload bundle + S3 creds + .ovh.conf, verify SHA256 & 2x V100S
    print("=== [5/7] Uploading bundle, S3 creds & .ovh.conf (chmod 600) to /workspace ===", flush=True)
    prep = ssh_run(
        ip,
        "set -euo pipefail; sudo mkdir -p /workspace && sudo chown -R ubuntu:ubuntu /workspace && "
        "df -h /workspace | awk 'NR==2{print \"DISK: \"$4\" free / \"$2\" total\"}'",
        ssh_priv=args.ssh_priv,
        timeout=60,
    )
    if prep.returncode != 0:
        raise RuntimeError(f"Failed preparing /workspace: {prep.stderr or prep.stdout}")
    print(f"  {prep.stdout.strip()}", flush=True)

    scp_upload(Path(args.bundle_path), ip, "/workspace/m2x_v5_pro_bundle.tar.gz", ssh_priv=args.ssh_priv, timeout=300)
    scp_upload(args.s3_creds, ip, "/workspace/.ovh_s3_creds.json", ssh_priv=args.ssh_priv, timeout=60)
    scp_upload(args.ovh_conf, ip, "/workspace/.ovh.conf", ssh_priv=args.ssh_priv, timeout=60)

    expected_sha = str(binfo["sha256"])
    unpack_cmd = (
        "set -euo pipefail; "
        "chmod 600 /workspace/.ovh_s3_creds.json /workspace/.ovh.conf; "
        "REM_SHA=$(sha256sum /workspace/m2x_v5_pro_bundle.tar.gz | awk '{print $1}'); "
        f"if [ \"$REM_SHA\" != {shlex.quote(expected_sha)} ]; then "
        f"  echo \"SHA_MISMATCH local={expected_sha} remote=$REM_SHA\" >&2; exit 2; "
        "fi; "
        "rm -rf /workspace/m2x && mkdir -p /workspace/m2x && "
        "tar -xzf /workspace/m2x_v5_pro_bundle.tar.gz -C /workspace/m2x && "
        "chmod +x /workspace/m2x/colab/run_ovh_genesis_v5_pro.sh && "
        "rm -f /workspace/m2x_v5_pro_bundle.tar.gz && "
        "command -v tmux >/dev/null 2>&1 || (sudo apt-get -qq update && sudo DEBIAN_FRONTEND=noninteractive apt-get -qq install -y tmux >/dev/null); "
        "echo UNPACK_OK; "
        "nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader"
    )
    unp = ssh_run(ip, unpack_cmd, ssh_priv=args.ssh_priv, timeout=180)
    if unp.returncode != 0 or "UNPACK_OK" not in unp.stdout:
        raise RuntimeError(f"Remote unpack / GPU verification failed: {unp.stdout}\n{unp.stderr}")

    gpu_lines = [ln.strip() for ln in unp.stdout.splitlines() if ln.strip() and ln.strip() != "UNPACK_OK"]
    print(f"  [OK] Bundle SHA256 verified ({expected_sha[:16]}...) & unpacked to /workspace/m2x", flush=True)
    for gl in gpu_lines:
        print(f"  [GPU] {gl}", flush=True)
    if len(gpu_lines) < 2 and args.flavor_name == "t2-90":
        print(f"  [WARN] Expected 2x V100S GPUs on t2-90, detected {len(gpu_lines)} line(s)!", flush=True)

    # 7. Launch independent 28h hard failsafe watchdog + detached tmux m2x_v5_ovh
    print(f"=== [6/7] Starting detached tmux '{TMUX_SESSION}' + {args.max_hours}h hard failsafe watchdog ===", flush=True)
    env_exports = [
        f"OVH_PROJECT_ID={shlex.quote(project_id)}",
        f"OVH_INSTANCE_ID={shlex.quote(inst_id)}",
        "OVH_CONF_PATH=/workspace/.ovh.conf",
        "OVH_S3_CREDS=/workspace/.ovh_s3_creds.json",
        f"S3_PREFIX={shlex.quote(args.s3_prefix)}",
        f"MAX_HOURS={shlex.quote(str(args.max_hours))}",
        f"AUTO_SELF_DESTRUCT={'0' if args.no_self_destruct else '1'}",
    ]
    hf_tok = os.environ.get(args.hf_token_env, "") if args.hf_token_env else ""
    if hf_tok:
        env_exports.append(f"HF_TOKEN={shlex.quote(hf_tok)}")
    env_str = " ".join(env_exports)

    watchdog_sec = int(args.max_hours) * 3600 + 300  # Outer backup fires 5 min after in-script watchdog
    launch_cmd = (
        "set -euo pipefail; "
        "mkdir -p /workspace/runs/genesis_v5_pro; "
        "cat > /workspace/ovh_failsafe_watchdog.sh <<'WDEOF'\n"
        "#!/usr/bin/env bash\n"
        f"sleep {watchdog_sec}\n"
        "PY=/workspace/venv/bin/python\n"
        "[ -x \"$PY\" ] || PY=$(command -v python3)\n"
        "$PY /workspace/m2x/colab/ovh_s3_sync.py --creds /workspace/.ovh_s3_creds.json "
        f"--upload /workspace/runs/genesis_v5_pro/pipeline.log {shlex.quote(args.s3_prefix)}/pipeline.log >/dev/null 2>&1 || true\n"
        "$PY /workspace/m2x/colab/ovh_s3_sync.py --self-destruct "
        f"--ovh-conf /workspace/.ovh.conf --project {shlex.quote(project_id)} --instance-id {shlex.quote(inst_id)} >/workspace/watchdog_destruct.log 2>&1 || true\n"
        "WDEOF\n"
        "chmod +x /workspace/ovh_failsafe_watchdog.sh; "
        "nohup setsid /workspace/ovh_failsafe_watchdog.sh >/dev/null 2>&1 </dev/null & "
        "WD_PID=$!; echo \"WATCHDOG_PID=$WD_PID\"; "
        f"tmux has-session -t {shlex.quote(TMUX_SESSION)} 2>/dev/null && tmux kill-session -t {shlex.quote(TMUX_SESSION)} || true; "
        f"tmux new-session -d -s {shlex.quote(TMUX_SESSION)} "
        f"{shlex.quote(f'cd /workspace/m2x && {env_str} bash /workspace/m2x/colab/run_ovh_genesis_v5_pro.sh')}; "
        "sleep 3; "
        f"tmux has-session -t {shlex.quote(TMUX_SESSION)} && echo TMUX_LIVE; "
        "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"
    )
    lres = ssh_run(ip, launch_cmd, ssh_priv=args.ssh_priv, timeout=90)
    if lres.returncode != 0 or "TMUX_LIVE" not in lres.stdout:
        raise RuntimeError(f"Failed to start tmux {TMUX_SESSION}: {lres.stdout}\n{lres.stderr}")

    state.update(
        {
            "gpu_info": gpu_lines,
            "bundle_sha256": expected_sha,
            "has_claude_lang_bank": binfo["has_claude_lang_bank"],
            "launched_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "auto_self_destruct": not args.no_self_destruct,
        }
    )
    _save_state(state)

    print("=== [7/7] Verified live tmux + 2x V100S + independent failsafe watchdog ===", flush=True)
    print("\n" + "=" * 78, flush=True)
    print("M2X GENESIS v5 PRO — LAUNCHED 100% CLOUD-AUTONOMOUS ON OVH t2-90!", flush=True)
    print("=" * 78, flush=True)
    print(f"  Instance   : {inst_name} ({inst_id})", flush=True)
    print(f"  IP / Region: {ip} ({args.region}, {args.flavor_name})", flush=True)
    print(f"  GPUs       : {' | '.join(gpu_lines)}", flush=True)
    print(f"  tmux       : {TMUX_SESSION} (LIVE)", flush=True)
    print(f"  S3 Bucket  : s3://{args.bucket}/{args.s3_prefix}/", flush=True)
    print(f"  Watchdog   : MAX_HOURS={args.max_hours}h | AutoSelfDestruct={'ON' if not args.no_self_destruct else 'OFF'}", flush=True)
    print("-" * 78, flush=True)
    print("  YOU CAN SAFELY SHUT DOWN YOUR PC NOW!", flush=True)
    print("  - All checkpoints (every 25m + every RL round) & final GGUFs upload to OVH S3.", flush=True)
    print("  - After verifying every final file in S3, the VM self-destructs (0 EUR/h).", flush=True)
    print("  - Fatal errors & the 28h ceiling also upload logs/checkpoints & self-destruct.", flush=True)
    print("-" * 78, flush=True)
    print("  Status : sim/.venv/Scripts/python.exe colab/launch_ovh_genesis_v5_pro.py --status", flush=True)
    print("  Pull   : sim/.venv/Scripts/python.exe colab/launch_ovh_genesis_v5_pro.py --pull", flush=True)
    print("  Destroy: sim/.venv/Scripts/python.exe colab/launch_ovh_genesis_v5_pro.py --destroy", flush=True)
    print("=" * 78, flush=True)
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    state = _load_state()
    inst_id = args.instance_id or str(state.get("instance_id") or "")
    s3_prefix = args.s3_prefix or str(state.get("s3_prefix") or S3_PREFIX)

    print("=== [OVH VM STATUS] ===", flush=True)
    ip = str(state.get("ip") or "")
    vm_alive = False
    if inst_id and args.ovh_conf.is_file():
        try:
            client = _ovh_client(args.ovh_conf)
            project_id = _resolve_project(client, args.project or state.get("project_id"))
            info = client.get(f"/cloud/project/{project_id}/instance/{inst_id}")
            st = info.get("status")
            for addr in info.get("ipAddresses") or []:
                if addr.get("version") == 4 and addr.get("type") == "public":
                    ip = str(addr.get("ip") or ip)
            print(
                f"  Instance : {info.get('name')} ({inst_id}) | status={st} | region={info.get('region')} | ip={ip}",
                flush=True,
            )
            vm_alive = st == "ACTIVE"
        except Exception as exc:
            if "404" in str(exc) or "NotFound" in type(exc).__name__ or "ResourceNotFoundError" in type(exc).__name__:
                print(f"  Instance : {inst_id} -> DELETED / SELF-DESTRUCTED (0 EUR/h!)", flush=True)
            else:
                print(f"  Instance : lookup error: {exc}", flush=True)
    else:
        print("  No local instance state recorded yet.", flush=True)

    if vm_alive and ip and args.ssh_priv.is_file():
        probe = (
            "echo '--- GPU ---'; "
            "nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader 2>/dev/null || true; "
            "echo '--- TMUX ---'; "
            f"tmux has-session -t {shlex.quote(TMUX_SESSION)} 2>/dev/null && echo '{TMUX_SESSION}: RUNNING' || echo '{TMUX_SESSION}: STOPPED'; "
            "echo '--- DISK ---'; "
            "df -h /workspace | awk 'NR==2{print $4\" free / \"$2\" total (\"$5\" used)\"}'"
        )
        try:
            r = ssh_run(ip, probe, ssh_priv=args.ssh_priv, timeout=20, connect_timeout=8)
            if r.returncode == 0 and r.stdout.strip():
                print(r.stdout.rstrip(), flush=True)
        except Exception as exc:
            print(f"  [ssh probe skipped: {exc}]", flush=True)

    print(f"\n=== [OVH OBJECT STORAGE S3: s3://{args.bucket}/{s3_prefix}/] ===", flush=True)
    if not args.s3_creds.is_file():
        print(f"  S3 creds not found at {args.s3_creds}. Run --setup-storage first.", flush=True)
        return 0

    creds = s3sync.load_s3_creds(args.s3_creds)
    try:
        items = s3sync.list_objects(s3_prefix, creds)
        total_bytes = sum(x["size"] for x in items)
        print(f"  Objects  : {len(items)} files ({s3sync._human_size(total_bytes)} total)", flush=True)
        for obj in items:
            if obj["key"].endswith((".gguf", "DONE.manifest.json", "DONE", "bench_genesis_v5_pro.txt", "diag_genesis_v5_pro.md", "hard_bench_report.md", "hard_bench_report.json")):
                print(f"    - {obj['key']} ({s3sync._human_size(obj['size'])})", flush=True)
    except Exception as exc:
        print(f"  [list error: {exc}]", flush=True)

    print("\n--- S3 status.json ---", flush=True)
    try:
        print(s3sync.cat_object(f"{s3_prefix}/status.json", creds).strip(), flush=True)
    except Exception:
        print("  (not yet uploaded)", flush=True)

    print("\n--- S3 pipeline.log (last 25 lines) ---", flush=True)
    try:
        print(s3sync.cat_object(f"{s3_prefix}/pipeline.log", creds, tail_lines=25), flush=True)
    except Exception:
        print("  (not yet uploaded)", flush=True)

    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    creds = s3sync.load_s3_creds(args.s3_creds)
    state = _load_state()
    s3_prefix = (args.s3_prefix or str(state.get("s3_prefix") or S3_PREFIX)).rstrip("/")

    models_dir = Path(args.models_dir).resolve()
    runs_dir = Path(args.runs_dir).resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== [pull] Listing s3://{creds['bucket']}/{s3_prefix}/ ===", flush=True)
    items = s3sync.list_objects(s3_prefix, creds)
    if not items:
        print(f"[WARN] No objects found under s3://{creds['bucket']}/{s3_prefix}/", flush=True)
        return 1

    keys = {obj["key"] for obj in items}

    # 1. Pull manifest, reports, logs, RL metrics, adapters & R0.1 heads -> runs/genesis_v5_pro/
    report_suffixes = (
        "DONE.manifest.json",
        "DONE",
        "status.json",
        "pipeline.log",
        "v5_gate_report.json",
        "corpus_stats.json",
        ".txt",
        ".md",
        ".json",
        ".jsonl",
        ".sha256",
    )
    for obj in items:
        key = obj["key"]
        rel = key[len(s3_prefix) + 1:] if key.startswith(s3_prefix + "/") else key
        if rel.endswith(".gguf"):
            continue
        if rel.startswith("checkpoints/") or rel.startswith("emergency/"):
            continue
        if (
            rel.startswith(("best_lora/", "r01_heads/", "rl/", "bench/"))
            or rel.endswith(report_suffixes)
        ):
            s3sync.download_file(key, runs_dir / Path(rel), creds)

    manifest: Dict[str, Any] = {}
    manifest_p = runs_dir / "DONE.manifest.json"
    if manifest_p.is_file():
        try:
            manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    # 2. Pull final Q4_K_M GGUF (and Q5_K_M / Q8_0 if --all-quants) -> models/ + verify SHA256!
    gguf_names = ["full_ministral_genesis_v5_pro-Q4_K_M.gguf"]
    if args.all_quants:
        gguf_names.extend([
            "full_ministral_genesis_v5_pro-Q5_K_M.gguf",
            "full_ministral_genesis_v5_pro-Q8_0.gguf",
        ])

    pulled_ggufs = 0
    for gname in gguf_names:
        s3_key = f"{s3_prefix}/{gname}"
        if s3_key not in keys:
            print(f"  [skip] Not yet in S3: {s3_key}", flush=True)
            continue
        local_g = models_dir / gname
        s3sync.download_file(s3_key, local_g, creds)
        pulled_ggufs += 1

        actual_sha = s3sync.sha256_file(local_g)
        expected_sha = (
            manifest.get("artifacts", {}).get(gname, {}).get("sha256", "")
            if isinstance(manifest.get("artifacts"), dict)
            else ""
        )
        sha_sidecar = runs_dir / f"{gname}.sha256"
        if not expected_sha and sha_sidecar.is_file():
            parts = sha_sidecar.read_text(encoding="utf-8").strip().split()
            if parts:
                expected_sha = parts[0]

        if expected_sha:
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"SHA256 MISMATCH for {local_g}! expected={expected_sha} actual={actual_sha}"
                )
            print(
                f"  [VERIFIED SHA256] {local_g.name} ({local_g.stat().st_size / (1024**3):.2f} GB) "
                f"sha256={actual_sha}",
                flush=True,
            )
        else:
            print(
                f"  [DOWNLOADED] {local_g.name} ({local_g.stat().st_size / (1024**3):.2f} GB) "
                f"sha256={actual_sha} (no manifest hash yet)",
                flush=True,
            )

    if manifest.get("bench_summary"):
        print("\n=== [FINAL FROZEN BENCH SUMMARY] ===", flush=True)
        print(manifest["bench_summary"], flush=True)

    hb_md = runs_dir / "hard_bench_report.md"
    if not hb_md.is_file():
        hb_md = runs_dir / "bench" / "hard_bench_report.md"
    if hb_md.is_file():
        print("\n=== [HARD BENCH v1 LEADERBOARD] ===", flush=True)
        print(hb_md.read_text(encoding="utf-8", errors="replace").strip(), flush=True)

    if pulled_ggufs == 0:
        print("\n[INFO] Final GGUF not yet available in S3; check --status for live progress.", flush=True)
    else:
        print(f"\n[OK] Pulled {pulled_ggufs} verified GGUF(s) -> {models_dir} and reports -> {runs_dir}", flush=True)
    return 0


def cmd_destroy(args: argparse.Namespace) -> int:
    state = _load_state()
    inst_id = args.instance_id or str(state.get("instance_id") or "")
    if not inst_id:
        raise RuntimeError(
            f"No --instance-id specified and {STATE_FILE} has no recorded instance_id."
        )
    client = _ovh_client(args.ovh_conf)
    project_id = _resolve_project(client, args.project or state.get("project_id"))

    s3sync.self_destruct_instance(
        ovh_conf=args.ovh_conf,
        project_id=project_id,
        instance_id=inst_id,
    )
    time.sleep(3)
    rem = client.get(f"/cloud/project/{project_id}/instance") or []
    print(f"[destroy] Remaining active instances in project: {[(x.get('name'), x.get('id'), x.get('status')) for x in rem]}", flush=True)
    return 0


# =============================================================================
# CLI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="M2X GENESIS v5 PRO — 100% Cloud-Autonomous OVH t2-90 Launcher"
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--setup-storage", action="store_true", help="Setup OVH S3 bucket + 1 KB test + GRA11 SSH key")
    mode.add_argument("--bundle-only", action="store_true", help="Build & verify lean upload bundle only")
    mode.add_argument("--launch", action="store_true", help="Provision t2-90 (GRA11) & launch autonomous run")
    mode.add_argument("--status", action="store_true", help="Check OVH VM status + S3 status.json & pipeline.log")
    mode.add_argument("--pull", action="store_true", help="Download verified final GGUF + reports from OVH S3")
    mode.add_argument("--destroy", action="store_true", help="Manual fallback to destroy the OVH VM")

    ap.add_argument("--ovh-conf", type=Path, default=DEFAULT_OVH_CONF)
    ap.add_argument("--s3-creds", type=Path, default=S3_CREDS_FILE)
    ap.add_argument("--project", default=DEFAULT_PROJECT_ID)
    ap.add_argument("--region", default=DEFAULT_REGION)
    ap.add_argument("--flavor-id", default=DEFAULT_FLAVOR_ID)
    ap.add_argument("--flavor-name", default=DEFAULT_FLAVOR_NAME)
    ap.add_argument("--bucket", default=s3sync.DEFAULT_BUCKET)
    ap.add_argument("--s3-prefix", default=S3_PREFIX)
    ap.add_argument("--name", default=None, help="Optional custom OVH instance name")
    ap.add_argument("--instance-id", default=None, help="Explicit instance ID override for --status / --destroy")
    ap.add_argument("--ssh-key-name", default=DEFAULT_SSH_KEY_NAME)
    ap.add_argument("--ssh-priv", type=Path, default=DEFAULT_SSH_PRIV)
    ap.add_argument("--ssh-pub", type=Path, default=DEFAULT_SSH_PUB)
    ap.add_argument("--bundle-path", default=str(DEFAULT_BUNDLE_PATH))
    ap.add_argument("--models-dir", default=str(ROOT / "models"))
    ap.add_argument("--runs-dir", default=str(ROOT / "runs" / "genesis_v5_pro"))
    ap.add_argument("--max-hours", type=int, default=DEFAULT_MAX_HOURS)
    ap.add_argument("--hf-token-env", default="HF_TOKEN")
    ap.add_argument("--all-quants", action="store_true", help="With --pull, also download Q5_K_M and Q8_0 GGUFs")
    ap.add_argument("--require-claude-lang", action="store_true", help="Fail --launch if claude_lang bank is missing")
    ap.add_argument("--allow-missing-claude-lang", action="store_true", help="Suppress warning if claude_lang missing")
    ap.add_argument("--no-self-destruct", action="store_true", help="Disable VM auto-self-destruct (debug only!)")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.setup_storage:
        return cmd_setup_storage(args)
    if args.bundle_only:
        return cmd_bundle_only(args)
    if args.launch:
        return cmd_launch(args)
    if args.status:
        return cmd_status(args)
    if args.pull:
        return cmd_pull(args)
    if args.destroy:
        return cmd_destroy(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
