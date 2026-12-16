"""M2X v3 · Profils d'exécution optimisés pour petits GPU (4 Go) et machines sans GPU / CPU-only.

Détecte automatiquement le matériel disponible (`detect_hardware_profile()`) et génère la ligne
de commande optimale pour `llama-server.exe` + les budgets de contexte `<mem>` / `wake_head` :
- **`gpu_8gb`**      : RTX 4070 / 3060 Ti (8 Go VRAM) -> `Q4_K_M`, `-ngl 99`, `-c 16384`, KV `q8_0`, `Best-of-N=3`
- **`gpu_4gb`**      : GTX 1650 / RTX 3050 (4 Go VRAM) -> `IQ3_XS`/`Q3_K_M` (ou `Q4_K_M` partiel `-ngl 20`),
                       `-c 4096`, KV `q8_0` (`-ctk q8_0 -ctv q8_0`), `<mem>` court, `wake_head` ON
- **`cpu_16gb`**     : Sans GPU / Intel Iris Xe (16 Go RAM) -> `-ngl 0`, `-t <cœurs physiques>`, `-c 2048`,
                       KV `q8_0`, spéculation `ngram-simple`, `<mem>` top-4, `wake_head` ON (-60 % d'appels)
- **`cpu_low_8gb`**  : PC modeste 8 Go RAM sans GPU -> modèle léger (`M2X-Nano` / `Q2_K` / `IQ3_XS`),
                       `-ngl 0`, `-c 1536`, `<mem>` top-3, `wake_head` ON
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    vram_mib: int
    cpu_threads: int
    n_gpu_layers: int
    ctx_size: int
    kv_cache_type: str  # "f16" | "q8_0" | "q4_0"
    flash_attn: bool
    use_ngram_spec: bool
    mem_top_k: int
    max_stream_chars: int
    best_of_n: int
    recommended_quant: str
    notes_fr: str


def query_nvidia_vram_mib() -> int:
    """Retourne la VRAM totale NVIDIA en Mio (0 si aucun GPU NVIDIA détecté)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=3.0,
        ).decode("utf-8", errors="ignore").strip()
        first = out.splitlines()[0].strip()
        return int(first)
    except Exception:
        return 0


def build_profile(name: str, vram_mib: int = 0, cpu_count: Optional[int] = None) -> HardwareProfile:
    cores = max(2, (cpu_count or os.cpu_count() or 4) // 2)
    if name == "gpu_8gb":
        return HardwareProfile(
            name="gpu_8gb",
            vram_mib=max(vram_mib, 8192),
            cpu_threads=min(12, cores),
            n_gpu_layers=99,
            ctx_size=16384,
            kv_cache_type="q8_0",
            flash_attn=True,
            use_ngram_spec=True,
            mem_top_k=5,
            max_stream_chars=24000,
            best_of_n=3,
            recommended_quant="Q4_K_M",
            notes_fr="RTX 4070 / 8 Go+ : plein débit GPU (~120–160 ms), KV q8_0, Best-of-N=3.",
        )
    if name == "gpu_4gb":
        return HardwareProfile(
            name="gpu_4gb",
            vram_mib=max(vram_mib, 4096),
            cpu_threads=min(8, cores),
            n_gpu_layers=99,  # tient en entier en IQ3_XS/Q3_K_M (~1,5 Go) + KV q8_0 (~0,3 Go)
            ctx_size=4096,
            kv_cache_type="q8_0",
            flash_attn=True,
            use_ngram_spec=True,
            mem_top_k=4,
            max_stream_chars=10000,
            best_of_n=2,
            recommended_quant="IQ3_XS / Q3_K_M",
            notes_fr="Petit GPU 4 Go : modèle IQ3_XS/Q3_K_M + KV q8_0 + contexte 4k + <mem> M4.",
        )
    if name == "cpu_low_8gb":
        return HardwareProfile(
            name="cpu_low_8gb",
            vram_mib=0,
            cpu_threads=min(6, cores),
            n_gpu_layers=0,
            ctx_size=1536,
            kv_cache_type="q8_0",
            flash_attn=False,
            use_ngram_spec=True,
            mem_top_k=3,
            max_stream_chars=4500,
            best_of_n=1,
            recommended_quant="M2X-Nano Q4_K_M ou Ministral Q2_K",
            notes_fr="PC 8 Go RAM sans GPU : contexte court 1,5k, wake_head (-60 % appels), spéculation ngram.",
        )
    # cpu_16gb (défaut sans GPU)
    return HardwareProfile(
        name="cpu_16gb",
        vram_mib=0,
        cpu_threads=min(12, cores),
        n_gpu_layers=0,
        ctx_size=2048,
        kv_cache_type="q8_0",
        flash_attn=False,
        use_ngram_spec=True,
        mem_top_k=4,
        max_stream_chars=6000,
        best_of_n=1,
        recommended_quant="IQ3_XS / Q3_K_M (ou M2X-Nano 1B-1.7B)",
        notes_fr="Sans GPU / Iris Xe : CPU multi-threads + KV q8_0 + spéculation ngram + wake_head.",
    )


def detect_hardware_profile() -> HardwareProfile:
    vram = query_nvidia_vram_mib()
    if vram >= 7000:
        return build_profile("gpu_8gb", vram_mib=vram)
    if vram >= 3500:
        return build_profile("gpu_4gb", vram_mib=vram)
    return build_profile("cpu_16gb", vram_mib=0)


def build_llama_server_args(
    llama_exe: Path,
    gguf_path: Path,
    profile: HardwareProfile,
    port: int = 8090,
) -> List[str]:
    """Construit les arguments optimisés `llama-server` adaptés au profil matériel (GPU 8 Go / 4 Go / CPU)."""
    cmd = [
        str(llama_exe),
        "-m", str(gguf_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", str(profile.n_gpu_layers),
        "-t", str(profile.cpu_threads),
        "-c", str(profile.ctx_size),
        "-np", "1",
        "-ctk", profile.kv_cache_type,
        "-ctv", profile.kv_cache_type,
    ]
    if profile.flash_attn:
        cmd.extend(["-fa", "on"])
    if profile.use_ngram_spec:
        cmd.extend(["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "3", "--spec-ngram-simple-size-m", "16"])
    return cmd
