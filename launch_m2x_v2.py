"""Lanceur 1-commande M2X v2 (`launch_m2x_v2.py`).

Démarre proprement en local sur Windows :
1. `llama-server.exe` sur `127.0.0.1:8090` avec le meilleur modèle disponible
   (`models/full_ministral_v2_dpo-Q4_K_M.gguf` en priorité, sinon `models/full_ministral-Q4_K_M.gguf`
   en lecture seule — jamais modifié).
2. `bench/live.py --brain m2x --view --near ZeiK_0 --surface` avec tous les garde-fous M2X v2
   (`M2` anti-boucle, `M4` graphe typé + `F13`, `B2` journal durable SQLite WAL, `S1`, `F10` / `MAP-Elites`,
   `ResourceAudit`) + tableau de bord web `http://127.0.0.1:8765`.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Optional


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from profiles_low_hw import build_llama_server_args, build_profile, detect_hardware_profile  # noqa: E402


def resolve_gguf_model(models_dir: Path = ROOT / "models", prefer_v2: bool = True) -> Path:
    priorities = [
        "full_ministral_genesis_v5_pro-Q5_K_M.gguf",
        "full_ministral_genesis_v5_pro-Q4_K_M.gguf",
        "full_ministral_genesis_v5_pro-Q8_0.gguf",
        "full_ministral_genesis_mega_v4-Q4_K_M.gguf",
        "full_ministral_genesis_v3-Q4_K_M.gguf",
        "full_ministral_v2_dpo-Q4_K_M.gguf",
    ]
    if prefer_v2:
        for name in priorities:
            cand = models_dir / name
            if cand.exists() and cand.stat().st_size > 100_000_000:
                return cand
    v1 = models_dir / "full_ministral-Q4_K_M.gguf"
    if v1.exists():
        return v1
    ggufs = sorted(models_dir.glob("*.gguf"), key=lambda p: p.stat().st_mtime, reverse=True)
    if ggufs:
        return ggufs[0]
    raise FileNotFoundError(f"Aucun modèle GGUF trouvé dans {models_dir}")


def find_llama_server() -> Path:
    in_path = shutil.which("llama-server")
    if in_path:
        return Path(in_path)
    candidates = [
        Path(r"C:\Users\noanh\Desktop\Dev\localai\llama.cpp\llama-server.exe"),
        Path(r"C:\Users\noanh\Downloads\minecraft-autonome\tools\llama-cpp\llama-server.exe"),
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"llama-server.exe introuvable dans PATH ni parmi {candidates}")


def wait_llama_ready(port: int = 8090, timeout_s: float = 60.0) -> None:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(f"llama-server sur :{port} n'a pas répondu en {timeout_s}s")


def main() -> None:
    ap = argparse.ArgumentParser(description="Lanceur 1-commande M2X v2 (llama-server + live.py + garde-fous v2)")
    ap.add_argument("--model", type=Path, default=None, help="Chemin GGUF explicite (défaut: auto v2 DPO puis v1)")
    ap.add_argument("--llama-port", type=int, default=8090)
    ap.add_argument("--mc-port", type=int, default=25570)
    ap.add_argument("--near", default="ZeiK_0")
    ap.add_argument("--clear", action="store_true")
    ap.add_argument("--no-surface", action="store_true")
    ap.add_argument("--no-guards", action="store_true")
    ap.add_argument("--dash", type=int, default=8765)
    ap.add_argument("--no-chat-halt", action="store_true")
    ap.add_argument("--no-gbnf", action="store_true", help="Désactive le masque GBNF (131k vocab) pour ~35% de vitesse en plus sur CPU")
    ap.add_argument("--idle-wake", type=float, default=12.0, help="Secondes avant réveil autonome si le bot yield (défaut 12s)")
    ap.add_argument("--temp", type=float, default=0.15, help="Température sampling live (défaut 0.15 anti-boucle greedy)")
    ap.add_argument(
        "--hw-profile",
        default="auto",
        choices=["auto", "gpu_8gb", "gpu_4gb", "iris_xe", "cpu_16gb", "cpu_low_8gb"],
        help="Profil matériel (auto détecte RTX 8Go / petit GPU 4Go / Iris Xe / CPU sans GPU)",
    )
    args = ap.parse_args()

    gguf = args.model or resolve_gguf_model()
    llama_exe = find_llama_server()
    sim_py = ROOT / "sim" / ".venv" / "Scripts" / "python.exe"
    py_exe = str(sim_py) if sim_py.exists() else sys.executable
    profile = detect_hardware_profile() if args.hw_profile == "auto" else build_profile(args.hw_profile)

    print(f"[M2X v2/v3] Modèle : {gguf.name} ({gguf.stat().st_size / (1024**3):.2f} Gio)")
    print(f"[M2X v2/v3] Profil : {profile.name} ({profile.notes_fr})")
    print(f"[M2X v2/v3] Démarrage llama-server sur :{args.llama_port} (ngl={profile.n_gpu_layers}, ctx={profile.ctx_size}, kv={profile.kv_cache_type})...")

    llama_log_path = ROOT / "results" / "llama_server.log"
    llama_log_path.parent.mkdir(parents=True, exist_ok=True)
    llama_log = open(llama_log_path, "w", encoding="utf-8")
    llama_proc = subprocess.Popen(
        build_llama_server_args(llama_exe, gguf, profile, port=args.llama_port),
        stdout=llama_log,
        stderr=subprocess.STDOUT,
    )

    try:
        wait_llama_ready(args.llama_port, timeout_s=60.0)
        print(f"[M2X v2] Cortex prêt sur http://127.0.0.1:{args.llama_port}")
        brain_spec = "m2x:nogbnf" if args.no_gbnf else "m2x"
        live_cmd = [
            py_exe,
            "-u",
            str(ROOT / "bench" / "live.py"),
            "--brain",
            brain_spec,
            "--port",
            str(args.mc_port),
            "--view",
            "--near",
            args.near,
            "--max-chars",
            str(profile.max_stream_chars),
            "--dash",
            str(args.dash),
            "--idle-wake",
            str(args.idle_wake),
            "--temp",
            str(args.temp),
        ]
        if args.no_chat_halt:
            live_cmd.append("--no-chat-halt")
        if args.clear:
            live_cmd.append("--clear")
        if not args.no_surface:
            live_cmd.append("--surface")
        if args.no_guards:
            live_cmd.append("--no-guards")

        subprocess.run(live_cmd, cwd=str(ROOT), check=False)
    except KeyboardInterrupt:
        print("\n[M2X v2] Arrêt demandé (Ctrl+C).")
    finally:
        llama_proc.terminate()
        try:
            llama_proc.wait(timeout=5)
        except Exception:
            llama_proc.kill()
        print("[M2X v2] llama-server arrêté.")


if __name__ == "__main__":
    main()
