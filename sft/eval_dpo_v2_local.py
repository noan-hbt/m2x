"""M2X v2 · Comparateur automatisé du banc figé (`full_ministral` v1 vs `full_ministral_v2_dpo` sur RTX 4070)."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from launch_m2x_v2 import find_llama_server, wait_llama_ready  # noqa: E402


def eval_gguf_on_m2x_bench(gguf_path: Path, tag: str, suites: str = "tasks,reflex,pro", run_diag: bool = True) -> None:
    llama_exe = find_llama_server()
    sim_py = str(ROOT / "sim" / ".venv" / "Scripts" / "python.exe")

    print(f"=== Évaluation {tag} ({gguf_path.name}) ===", flush=True)
    proc = subprocess.Popen(
        [
            str(llama_exe),
            "-m",
            str(gguf_path),
            "--host",
            "127.0.0.1",
            "--port",
            "8090",
            "-ngl",
            "99",
            "-fa",
            "on",
            "-c",
            "16384",
            "-np",
            "1",
            "--spec-type",
            "ngram-simple",
            "--spec-ngram-simple-size-n",
            "3",
            "--spec-ngram-simple-size-m",
            "16",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_llama_ready(8090, timeout_s=60.0)
        subprocess.run(
            [sim_py, "-u", "bench/run.py", "--brain", "m2x", "--suites", suites, "--judge", "no", "--tag", tag],
            cwd=str(ROOT),
            check=True,
        )
        if run_diag:
            subprocess.run(
                [sim_py, "-u", "bench/diag.py", "--brain", "m2x", "--tag", tag],
                cwd=str(ROOT),
                check=True,
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


def main() -> None:
    ap = argparse.ArgumentParser(description="Évalue un GGUF M2X v2 sur le banc figé + diag local RTX 4070")
    ap.add_argument("--gguf", type=Path, default=ROOT / "models" / "full_ministral_v2_dpo-Q4_K_M.gguf")
    ap.add_argument("--tag", default="full_ministral_v2_dpo")
    ap.add_argument("--suites", default="tasks,reflex,pro")
    ap.add_argument("--no-diag", action="store_true")
    args = ap.parse_args()
    eval_gguf_on_m2x_bench(args.gguf, tag=args.tag, suites=args.suites, run_diag=not args.no_diag)


if __name__ == "__main__":
    main()
