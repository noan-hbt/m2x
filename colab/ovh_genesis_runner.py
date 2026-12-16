"""M2X GENESIS — Automated OVH Public Cloud L40S Runner (`colab/ovh_genesis_runner.py`).

Uses `ovh` Python client (`~/.ovh.conf`) and `~/.ssh/ovh_m2x` key to:
  - `create`  : launch `l40s-90` (GRA11, hourly, Ubuntu 24.04 NVIDIA), save ID+IP to `runs/ovh_genesis_instance.json`
  - `status`  : check instance status, GPU utilization, and live `progress.log`
  - `destroy` : delete the OVH VM immediately (`c.delete(...)`) and verify 0 active instances
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import ovh

ROOT = Path(__file__).resolve().parent.parent
STATE_FILE = ROOT / "runs" / "ovh_genesis_instance.json"
SSH_KEY = Path.home() / ".ssh" / "ovh_m2x"
REGION = "GRA11"
FLAVOR_ID = "3f9e48c6-dee9-468f-9265-067fa39fc5ce"  # l40s-90 (GRA11, 15 vCPU, 90 GB RAM, L40S 48 GB)
SSH_KEY_ID = "62544a34"  # m2x


def _client_and_project():
    c = ovh.Client()
    p = c.get("/cloud/project")[0]
    return c, p


def _find_nvidia_image(c, p: str) -> str:
    imgs = [
        im for im in c.get(f"/cloud/project/{p}/image", region=REGION)
        if "ubuntu 24.04" in im["name"].lower() and "nvidia" in im["name"].lower()
    ]
    if not imgs:
        imgs = [
            im for im in c.get(f"/cloud/project/{p}/image", region=REGION)
            if "ubuntu" in im["name"].lower() and "nvidia" in im["name"].lower()
        ]
    imgs.sort(key=lambda x: x["name"], reverse=True)
    if not imgs:
        raise RuntimeError(f"No Ubuntu NVIDIA image found in {REGION}")
    return imgs[0]["id"]


def cmd_create(name: str, flavor_id: str = FLAVOR_ID) -> None:
    c, p = _client_and_project()
    img_id = _find_nvidia_image(c, p)
    print(f"[ovh] Creating {name} (flavor={flavor_id}, {REGION}, image={img_id})...", flush=True)
    inst = c.post(
        f"/cloud/project/{p}/instance",
        name=name,
        flavorId=flavor_id,
        imageId=img_id,
        region=REGION,
        sshKeyId=SSH_KEY_ID,
        monthlyBilling=False,
    )
    inst_id = inst["id"]
    print(f"[ovh] Created id={inst_id}, waiting for ACTIVE + IPv4...", flush=True)
    ip = None
    for _ in range(60):
        info = c.get(f"/cloud/project/{p}/instance/{inst_id}")
        status = info.get("status")
        for addr in info.get("ipAddresses", []):
            if addr.get("version") == 4 and addr.get("type") == "public":
                ip = addr.get("ip")
        if status == "ACTIVE" and ip:
            break
        time.sleep(5)
    if not ip:
        raise RuntimeError(f"Instance {inst_id} did not become ACTIVE with IPv4 in time")

    state = {"project": p, "id": inst_id, "name": name, "region": REGION, "ip": ip}
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    (ROOT / "runs" / "ovh_instance.txt").write_text(inst_id, encoding="utf-8")
    print(json.dumps(state, indent=2), flush=True)


def cmd_destroy() -> None:
    c, p = _client_and_project()
    if STATE_FILE.exists():
        st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        inst_id = st["id"]
    else:
        inst_id = (ROOT / "runs" / "ovh_instance.txt").read_text(encoding="utf-8").strip()
    print(f"[ovh] Destroying instance {inst_id}...", flush=True)
    c.delete(f"/cloud/project/{p}/instance/{inst_id}")
    time.sleep(3)
    rem = c.get(f"/cloud/project/{p}/instance")
    print(f"[ovh] Remaining instances: {[(x['name'], x['status']) for x in rem]}", flush=True)


def cmd_status() -> None:
    st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    ip = st["ip"]
    cmd = [
        "ssh",
        "-i", str(SSH_KEY),
        "-o", "StrictHostKeyChecking=no",
        "-o", "ConnectTimeout=10",
        f"ubuntu@{ip}",
        "nvidia-smi --query-gpu=utilization.gpu,power.draw,memory.used --format=csv,noheader; "
        "tail -n 12 /content/genesis_ovh.log 2>/dev/null; "
        "ls -lh /content/models/ 2>/dev/null",
    ]
    proc = subprocess.run(cmd, text=True, capture_output=True)
    print(proc.stdout)
    if proc.stderr.strip():
        print(proc.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description="OVH L40S Genesis Lifecycle Manager")
    ap.add_argument("action", choices=("create", "status", "destroy"))
    ap.add_argument("--name", default="m2x-genesis-l40s")
    ap.add_argument("--flavor-id", default=FLAVOR_ID)
    args = ap.parse_args()
    if args.action == "create":
        cmd_create(args.name, flavor_id=args.flavor_id)
    elif args.action == "status":
        cmd_status()
    else:
        cmd_destroy()


if __name__ == "__main__":
    main()
