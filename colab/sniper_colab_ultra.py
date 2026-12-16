"""Polite background allocator for Colab Ultra high-end GPUs (H100 > A100 > G4).

Cycles H100 -> A100 (--high-mem) -> G4 every 45s until one succeeds, then prints
the allocated session name, verifies `nvidia-smi`, and exits cleanly so the agent
is immediately notified and can launch training on it.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

COLAB = r"C:\Users\noanh\AppData\Roaming\Python\Python313\Scripts\colab.exe"
TARGETS = (
    ("H100", []),
    ("A100", ["--high-mem"]),
    ("G4", []),
)


def main() -> None:
    env = dict(os.environ)
    env["COLAB_CLI_RETRY_BACKOFF"] = "1"
    round_idx = 0

    while True:
        round_idx += 1
        for gpu, extra in TARGETS:
            sname = f"m2x-ultra-{gpu.lower()}"
            cmd = [COLAB, "new", "-s", sname, "--gpu", gpu] + extra
            print(f"[sniper #{round_idx}] Trying {gpu} ({sname})...", flush=True)
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=40, env=env)
                if r.returncode == 0:
                    print(f"SNIPED_SUCCESS session={sname} gpu={gpu}", flush=True)
                    # Verify GPU via ssh & print specs
                    chk = subprocess.run(
                        [COLAB, "ssh", "-s", sname, "--", "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    print(f"GPU_INFO: {chk.stdout.strip()}", flush=True)
                    Path(r"C:\Users\noanh\Desktop\realtimeai\m2x\runs\colab_ultra_session.txt").write_text(
                        f"{sname}\n{gpu}\n{chk.stdout.strip()}\n", encoding="utf-8"
                    )
                    return
                else:
                    msg = (r.stderr or r.stdout).strip().splitlines()
                    tail = msg[-1] if msg else f"rc={r.returncode}"
                    print(f"  -> {gpu} unavailable: {tail[:120]}", flush=True)
            except subprocess.TimeoutExpired:
                print(f"  -> {gpu} timeout (40s)", flush=True)
        print(f"[sniper #{round_idx}] Sleeping 45s before next round...", flush=True)
        time.sleep(45)


if __name__ == "__main__":
    main()
