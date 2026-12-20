"""M2X GENESIS v5 — Autonomous Closed-Loop Self-Improvement RL Engine (`sft/train_genesis_v5_autonomous.py`).

Self-contained, crash-proof, resumable multi-round Phase 2 RL loop (`--rounds 3..5 --deadline-hours 23.0`)
engineered for Google Colab T4 (16 GB), L4 (24 GB), A100, and H100 using:
  - Compiled Rust simulator `m2x_sim` (`sim/m2x.py`) + DSL validator (`dsl/parse.py`, `dsl/gbnf.py`)
  - Fast quantized inference via `llama-server` Q4_K_M (`-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -np 8/16`)
  - Memory-safe PyTorch LoRA / QLoRA updates (0 VRAM conflict: `llama-server` is always stopped before training)

Per-round lifecycle:
  Stage 2A: Parallel on-policy multi-turn rollouts (`ThreadPoolExecutor`) + `World.clone()` branching (`G=6`)
            + DADAgger deterministic expert repair ("Teaching Through Failure" with `masked_turn_indices`)
            + HER hindsight milestone relabeling (ZERO bench leakage enforced everywhere).
  Stage 2B: Exact verifiable multi-term reward R(tau) -> builds:
            (1) RFT + DADAgger SFT dataset (+ 20%->35% Phase 1 anchor replay)
            (2) High-diversity on-policy RPO-DPO pairs (delta R >= 0.5, <=5% per verb-pair cap)
            (3) High-contrast online Dr.GRPO groups (std(R) > 0.1, FULL <think> preserved!)
  Stage 2C: Memory-safe RL updates:
            - Rounds 1-2: Corrective RFT/DADAgger SFT (lr=3e-5) + Cached BOS-preserving RPO-DPO
                          (beta=0.1, nll_weight=0.25, lr=1.5e-5, 20-step EMA margin early-stop at 3.0).
            - Rounds 3+:  True token-level Online Dr.GRPO (1-pass per-token old_lps & ref_lps cache,
                          sequential per-rollout `(loss_i / G).backward()` for 1/G peak VRAM,
                          per-token clipped PPO ratio & per-token Schulman k3 KL).
  Stage 2D: Automated eval gate (`bench/diag.py` + `bench/eval_causal_invariance.py`) ->
            promote to `best` ONLY if `diag_ok >= best_diag_ok`, `invalid_rate <= 1.0%`,
            and `repeat_fail <= best_repeat_fail`; else Auto-Rollback (`lr *= 0.6`, `anchor_ratio -> 35%`),
            followed by atomic Drive sync.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import copy
import dataclasses
import gc
import json
import math
import os
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as torch_checkpoint
except ImportError:  # Allows CPU/sim-only environments (e.g. sim/.venv) to import & test Stage 2A/2B/2D
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    torch_checkpoint = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "dsl") not in sys.path:
    sys.path.insert(0, str(ROOT / "dsl"))
if str(ROOT / "sim") not in sys.path:
    sys.path.insert(0, str(ROOT / "sim"))

import parse as dsl_parse  # noqa: E402

try:
    import gbnf as dsl_gbnf  # noqa: E402
except ImportError:
    dsl_gbnf = None  # type: ignore[assignment]

try:
    from m2x import World  # noqa: E402
except ImportError:
    World = None  # type: ignore[assignment]


# =============================================================================
# 0. HARD ZERO-BENCH-LEAK GUARD (Seeds & Player Names)
# =============================================================================

FORBIDDEN_SEED_RANGES: Tuple[Tuple[int, int], ...] = (
    (900000, 999999),
    (810000, 819999),
    (750000, 759999),  # M2X Hard Bench v1 dedicated leak-free range
)
RL_SEED_MIN: int = 600000
RL_SEED_MAX: int = 749999

FORBIDDEN_PLAYER_NAMES: frozenset[str] = frozenset({
    "Lina",
    "Tomy",
    "Sam",
    "Kev",
    "Camille",
    "Remy",
    "Eva",
    "Lucas",
    "Clara",
    "Paul",
    "Emma",
    "Alice",
    "Bob",
    # M2X Hard Bench v1 dedicated players
    "Kilian",
    "Solene",
    "Bastien",
    "Romane",
    "Yanis",
    "Manon",
    "Dorian",
    "Aline",
})

SAFE_PLAYER_NAMES: Tuple[str, ...] = (
    "Noan",
    "Alex",
    "Leo",
    "Maya",
    "Theo",
    "Chloe",
    "Nora",
    "Enzo",
    "Jade",
    "Milo",
    "Sora",
    "Nolan",
    "Ines",
    "Liam",
    "Zoe",
    "Hugo",
)

_FORBIDDEN_NAME_RE = re.compile(
    r"\b(" + "|".join(re.escape(n) for n in sorted(FORBIDDEN_PLAYER_NAMES)) + r")\b",
    re.IGNORECASE,
)


def assert_no_bench_leak(
    *,
    seed: Optional[int] = None,
    text: Optional[str] = None,
    player: Optional[str] = None,
    enforce_rl_range: bool = False,
) -> None:
    """Hard runtime guard rejecting any bench seed or forbidden player name."""
    if seed is not None:
        s_int = int(seed)
        for lo, hi in FORBIDDEN_SEED_RANGES:
            if lo <= s_int <= hi:
                raise ValueError(f"BENCH LEAK DETECTED: forbidden seed {s_int} in [{lo}, {hi}]")
        if enforce_rl_range and not (RL_SEED_MIN <= s_int <= RL_SEED_MAX):
            raise ValueError(
                f"RL seed {s_int} outside dedicated non-bench RL range [{RL_SEED_MIN}, {RL_SEED_MAX}]"
            )
    if player is not None:
        p_low = player.strip().lower()
        for bad in FORBIDDEN_PLAYER_NAMES:
            if p_low == bad.lower():
                raise ValueError(f"BENCH LEAK DETECTED: forbidden player name '{player}'")
    if text is not None:
        m = _FORBIDDEN_NAME_RE.search(text)
        if m is not None:
            raise ValueError(f"BENCH LEAK DETECTED: forbidden player name '{m.group(0)}' in stream/text")


# Sanity self-check at import time: SAFE_PLAYER_NAMES must never collide with FORBIDDEN_PLAYER_NAMES
for _safe_p in SAFE_PLAYER_NAMES:
    assert_no_bench_leak(player=_safe_p)


# =============================================================================
# 1. DSL VALIDATION & STREAM HELPERS
# =============================================================================

MODEL_TAGS: Tuple[str, ...] = ("<think>", "<meta>", "<say", "<act>", "<q>", "<eot>")
_VERB_RE = re.compile(r"<act>\s+(?:seq\[)?([a-z_][a-z0-9_]*)")
_SEQ_VERBS_RE = re.compile(r"<act>\s+seq\[([^\]]+)\]")
_TICKS_PER_SEC: int = 20


def sheet_ctx_from_stream(
    stream: Sequence[str],
    state: Optional[Dict[str, Any]] = None,
    known: Optional[Dict[str, set]] = None,
) -> Dict[str, Any]:
    """Build DSL validation context from stream (<obs>, <d>, <chat>) + world state + known marks."""
    lines = [ln for chunk in stream for ln in str(chunk).split("\n")]
    start = max((i for i, ln in enumerate(lines) if ln.startswith("<obs>")), default=0)
    refs = {"b": 0, "e": 0, "c": 0}
    players: set[str] = set()
    for ln in lines[start:]:
        m = re.match(r"\$([bec])(\d+) (\S+)(?: (\S+))?", ln)
        if m:
            refs[m.group(1)] = max(refs[m.group(1)], int(m.group(2)) + 1)
            if m.group(3) == "player" and m.group(4):
                players.add(m.group(4))
        if ln.startswith("<d>"):
            for k, n in re.findall(r"\+\$([bec])(\d+)", ln):
                refs[k] = max(refs[k], int(n) + 1)
            players.update(re.findall(r"\+\$e\d+ player (\w+)", ln))
        m_chat = re.match(r"<chat (\w+)>", ln)
        if m_chat:
            players.add(m_chat.group(1))
    ctx: Dict[str, Any] = {"refs": refs, "players": sorted(players)}
    places: set[str] = set()
    if state is not None:
        places.update(p[0] for p in state.get("places", []))
    if known is not None:
        places.update(known.get("places", set()))
        ctx["routines"] = sorted(known.get("routines", set()))
        ctx["blueprints"] = sorted(known.get("blueprints", set()))
    if places:
        ctx["places"] = sorted(places)
    return ctx


def split_turn_segments(text: str) -> Tuple[List[str], List[str]]:
    """Split a model turn into valid tagged segment lines and unformatted garbage lines."""
    segs: List[str] = []
    bad: List[str] = []
    for raw in text.replace("\r", "").split("\n"):
        ln = raw.strip().strip("`").strip()
        ln = re.sub(r"^[-*]\s+", "", ln)
        if not ln:
            continue
        if ln.startswith(MODEL_TAGS):
            segs.append(ln)
            if ln == "<eot>":
                break
        else:
            bad.append(ln)
    return segs, bad


def validate_turn_lines(
    segs: Sequence[str],
    ctx: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, List[str]]:
    """Validate every DSL line with `dsl/parse.py` AND enforce `<say>` ALWAYS before `<act>`."""
    errors: List[str] = []
    seen_act = False
    for ln in segs:
        if ln.startswith("<think>") or ln == "<eot>":
            continue
        if ln.startswith("<say"):
            if seen_act:
                errors.append(f"ordering_error: <say> must appear BEFORE <act> ({ln})")
        if ln.startswith("<act>"):
            seen_act = True
        p = dsl_parse.parse_segment(ln, ctx)
        if not p["ok"]:
            errors.append(f"parse_error: {p['error']} | {ln}")
    return len(errors) == 0, errors


def extract_act_verb(text: str) -> str:
    """Extract canonical primary verb (or seq signature) from turn text."""
    m_seq = _SEQ_VERBS_RE.search(text)
    if m_seq:
        parts = [seg.strip().split()[0] for seg in m_seq.group(1).split(";") if seg.strip()]
        if parts:
            return "seq:" + "+".join(parts[:3])
    m = _VERB_RE.search(text)
    return m.group(1) if m else "yield"


def extract_act_line(text: str) -> str:
    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith("<act>"):
            return s
    return ""


def normalize_turn_completion(text: str) -> str:
    """Keep FULL `<think> + <meta>/<say>/<act>/<q> + <eot>` completion (NEVER strip `<think>`)."""
    cleaned = text.strip()
    if not cleaned:
        return "<eot>"
    if not cleaned.rstrip().endswith("<eot>"):
        cleaned = cleaned.rstrip("\n") + "\n<eot>"
    return cleaned


# =============================================================================
# 2. HARDWARE DETECTION & ZERO-VRAM-CONFLICT LIFECYCLE
# =============================================================================

@dataclass
class HardwareProfile:
    name: str
    vram_gb: float
    use_qlora: bool
    compute_dtype: str  # "fp16" | "bf16" | "fp32"
    use_grad_scaler: bool
    llama_parallel: int
    grad_checkpointing: bool
    max_seq_len: int
    sft_batch_size: int


def detect_hardware_profile(force_profile: Optional[str] = None) -> HardwareProfile:
    """Auto-select Colab T4 / L4 / A100 / H100 or CPU profile for safe VRAM & max throughput."""
    if force_profile:
        fp = force_profile.lower()
        if fp == "t4":
            return HardwareProfile("T4", 15.0, True, "fp16", True, 8, True, 1536, 1)
        if fp == "l4":
            return HardwareProfile("L4", 24.0, False, "bf16", False, 16, True, 2048, 2)
        if fp in ("a100", "h100"):
            return HardwareProfile(fp.upper(), 80.0, False, "bf16", False, 16, False, 2048, 4)
        if fp == "cpu":
            return HardwareProfile("CPU", 0.0, False, "fp32", False, 4, False, 1024, 1)

    if torch is None or not torch.cuda.is_available():
        return HardwareProfile("CPU", 0.0, False, "fp32", False, 4, False, 1024, 1)

    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024.0 ** 3)
    try:
        bf16_ok = bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        bf16_ok = bool(props.major >= 8 and torch.cuda.is_bf16_supported())
    if vram_gb <= 18.0:
        return HardwareProfile(props.name, round(vram_gb, 1), True, "fp16", True, 8, True, 1536, 1)
    if vram_gb <= 32.0:
        dtype = "bf16" if bf16_ok else "fp16"
        return HardwareProfile(
            props.name, round(vram_gb, 1), False, dtype, not bf16_ok, 16, True, 2048, 2
        )
    dtype = "bf16" if bf16_ok else "fp16"
    return HardwareProfile(
        props.name, round(vram_gb, 1), False, dtype, not bf16_ok, 16, vram_gb < 60.0, 2048, 4
    )


def release_cuda_vram() -> None:
    """Force garbage collection & CUDA cache flush between server and PyTorch phases."""
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


def export_hf_to_q4_gguf(
    hf_dir: Path,
    out_gguf: Path,
    llama_cpp_dir: Path,
    quant_type: str = "Q4_K_M",
    python_exe: Optional[str] = None,
) -> Path:
    """Export merged HuggingFace directory -> F16 GGUF -> Q4_K_M GGUF atomically (deletes F16 temp)."""
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    convert_script = llama_cpp_dir / "convert_hf_to_gguf.py"
    if not convert_script.exists():
        raise FileNotFoundError(f"Missing llama.cpp converter: {convert_script}")

    quant_candidates = [
        llama_cpp_dir / "build" / "bin" / "llama-quantize",
        llama_cpp_dir / "build" / "bin" / "llama-quantize.exe",
        llama_cpp_dir / "llama-quantize",
        llama_cpp_dir / "llama-quantize.exe",
    ]
    quant_bin = next((p for p in quant_candidates if p.exists()), None)
    if quant_bin is None:
        raise FileNotFoundError(f"Missing llama-quantize binary inside {llama_cpp_dir}")

    f16_tmp = out_gguf.with_suffix(".f16.tmp.gguf")
    q4_tmp = out_gguf.with_suffix(".q4.tmp.gguf")
    py = python_exe or sys.executable
    try:
        if quant_type.upper() == "Q8_0":
            subprocess.run(
                [py, str(convert_script), str(hf_dir), "--outfile", str(q4_tmp), "--outtype", "q8_0"],
                check=True,
            )
            os.replace(q4_tmp, out_gguf)
        else:
            subprocess.run(
                [py, str(convert_script), str(hf_dir), "--outfile", str(f16_tmp), "--outtype", "f16"],
                check=True,
            )
            subprocess.run(
                [str(quant_bin), str(f16_tmp), str(q4_tmp), quant_type],
                check=True,
            )
            os.replace(q4_tmp, out_gguf)
    finally:
        for tmp_p in (f16_tmp, q4_tmp):
            if tmp_p.exists():
                try:
                    tmp_p.unlink()
                except OSError:
                    pass
    return out_gguf


class LlamaServerManager:
    """Zero-VRAM-conflict `llama-server` process manager on 127.0.0.1:8090."""

    def __init__(
        self,
        gguf_path: Path,
        llama_cpp_dir: Path,
        host: str = "127.0.0.1",
        port: int = 8090,
        parallel: int = 8,
        ctx_size: int = 8192,
        n_gpu_layers: int = 99,
        health_timeout_s: float = 180.0,
        log_path: Optional[Path] = None,
        gpu_device: Optional[str] = None,
    ) -> None:
        self.gguf_path = Path(gguf_path)
        self.llama_cpp_dir = Path(llama_cpp_dir)
        self.host = host
        self.port = port
        self.parallel = parallel
        self.ctx_size = ctx_size
        self.n_gpu_layers = n_gpu_layers
        self.health_timeout_s = health_timeout_s
        self.log_path = log_path
        self.gpu_device = gpu_device
        self.proc: Optional[subprocess.Popen[Any]] = None
        self._log_fh: Any = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _find_server_bin(self) -> Path:
        candidates = [
            self.llama_cpp_dir / "build" / "bin" / "llama-server",
            self.llama_cpp_dir / "build" / "bin" / "llama-server.exe",
            self.llama_cpp_dir / "llama-server",
            self.llama_cpp_dir / "llama-server.exe",
        ]
        found = next((p for p in candidates if p.exists()), None)
        if found is None:
            raise FileNotFoundError(f"Missing llama-server binary in {self.llama_cpp_dir}")
        return found

    def build_cmd(self) -> List[str]:
        effective_ctx = max(int(self.ctx_size), int(self.parallel) * 3072)
        return [
            str(self._find_server_bin()),
            "-m", str(self.gguf_path),
            "--host", self.host,
            "--port", str(self.port),
            "-ngl", str(self.n_gpu_layers),
            "-fa", "on",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "-np", str(self.parallel),
            "-c", str(effective_ctx),
        ]

    def wait_for_health(self) -> None:
        deadline = time.monotonic() + self.health_timeout_s
        last_err: Optional[str] = None
        while time.monotonic() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited prematurely with code {self.proc.returncode}")
            try:
                with urllib.request.urlopen(f"{self.url}/health", timeout=3.0) as resp:
                    if resp.status == 200:
                        return
            except Exception as exc:  # pragma: no cover - network poll
                last_err = str(exc)
            time.sleep(0.5)
        raise TimeoutError(f"llama-server health check timed out after {self.health_timeout_s}s: {last_err}")

    def start(self) -> str:
        release_cuda_vram()
        cmd = self.build_cmd()
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = self.log_path.open("w", encoding="utf-8")
            stdout_dst = self._log_fh
        else:
            stdout_dst = subprocess.DEVNULL
        proc_env = os.environ.copy()
        if self.gpu_device is not None:
            proc_env["CUDA_VISIBLE_DEVICES"] = str(self.gpu_device)
        self.proc = subprocess.Popen(
            cmd,
            env=proc_env,
            stdout=stdout_dst,
            stderr=subprocess.STDOUT,
            start_new_session=(os.name != "nt"),
        )
        try:
            self.wait_for_health()
        except Exception:
            self.stop()
            raise
        return self.url

    def stop(self) -> None:
        """Kill `llama-server` cleanly so 0 GB VRAM remains allocated before PyTorch RL."""
        if self.proc is not None:
            if self.proc.poll() is None:
                try:
                    if os.name != "nt":
                        os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                    else:
                        self.proc.terminate()
                    self.proc.wait(timeout=8.0)
                except Exception:
                    try:
                        if os.name != "nt":
                            os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                        else:
                            self.proc.kill()
                        self.proc.wait(timeout=5.0)
                    except Exception:
                        pass
            self.proc = None
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None
        time.sleep(0.5)
        release_cuda_vram()

    def __enter__(self) -> "LlamaServerManager":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


class MultiLlamaServerManager:
    """Launch 1 llama-server per GPU (e.g. 2x V100S = 32 parallel slots) with clean zero-VRAM teardown."""

    def __init__(
        self,
        gguf_path: Path,
        llama_cpp_dir: Path,
        gpu_devices: Sequence[str],
        *,
        base_port: int = 8090,
        parallel_per_gpu: int = 16,
        ctx_size: int = 8192,
        n_gpu_layers: int = 99,
        log_dir: Optional[Path] = None,
    ) -> None:
        self.managers: List[LlamaServerManager] = []
        for idx, dev in enumerate(gpu_devices):
            lp = (log_dir / f"llama_server_gpu{dev}.log") if log_dir is not None else None
            self.managers.append(
                LlamaServerManager(
                    gguf_path=gguf_path,
                    llama_cpp_dir=llama_cpp_dir,
                    port=base_port + idx,
                    parallel=parallel_per_gpu,
                    ctx_size=ctx_size,
                    n_gpu_layers=n_gpu_layers,
                    log_path=lp,
                    gpu_device=str(dev),
                )
            )

    @property
    def urls(self) -> List[str]:
        return [m.url for m in self.managers]

    def __enter__(self) -> "MultiLlamaServerManager":
        started: List[LlamaServerManager] = []
        try:
            for m in self.managers:
                m.start()
                started.append(m)
        except Exception:
            for m in started:
                m.stop()
            raise
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for m in self.managers:
            m.stop()


class MultiServerClient:
    """Thread-safe round-robin client distributing rollouts across multiple llama-server GPUs."""

    def __init__(self, urls: Sequence[str], timeout_s: float = 120.0) -> None:
        import threading
        self.clients = [LlamaServerClient(u, timeout_s=timeout_s) for u in urls]
        self._lock = threading.Lock()
        self._idx = 0

    def generate(
        self,
        stream: Sequence[str],
        ctx: Dict[str, Any],
        *,
        temperature: float = 0.0,
        top_p: float = 0.95,
        seed: int = 0,
        max_tokens: int = 512,
        use_gbnf: bool = False,
    ) -> Tuple[str, int]:
        with self._lock:
            cli = self.clients[self._idx % len(self.clients)]
            self._idx += 1
        return cli.generate(
            stream,
            ctx,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            max_tokens=max_tokens,
            use_gbnf=use_gbnf,
        )


class TurnGenerator(Protocol):
    """Protocol for generating one raw DSL turn from a stream + validation ctx."""

    def generate(
        self,
        stream: Sequence[str],
        ctx: Dict[str, Any],
        *,
        temperature: float = 0.0,
        top_p: float = 0.95,
        seed: int = 0,
        max_tokens: int = 512,
        use_gbnf: bool = False,
    ) -> Tuple[str, int]:
        """Return `(full_completion_with_think_and_eot, num_completion_tokens)`."""
        ...


class LlamaServerClient:
    """Thread-safe raw `/completion` client with `cache_prompt: true` & optional typed GBNF."""

    def __init__(self, url: str = "http://127.0.0.1:8090", timeout_s: float = 120.0) -> None:
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s
        self._gcache: Dict[str, str] = {}

    def _grammar(self, ctx: Dict[str, Any]) -> Optional[str]:
        if dsl_gbnf is None:
            return None
        key = json.dumps(ctx, sort_keys=True)
        if key not in self._gcache:
            self._gcache[key] = dsl_gbnf.turn_grammar(ctx, mode="any")
        return self._gcache[key]

    def generate(
        self,
        stream: Sequence[str],
        ctx: Dict[str, Any],
        *,
        temperature: float = 0.0,
        top_p: float = 0.95,
        seed: int = 0,
        max_tokens: int = 512,
        use_gbnf: bool = False,
    ) -> Tuple[str, int]:
        prompt = "\n".join(stream) + "\n"
        body: Dict[str, Any] = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": 1 if temperature <= 0.0 else 40,
            "seed": int(seed) if temperature <= 0.0 else int(seed),
            "cache_prompt": True,
            "stop": ["<eot>"],
        }
        if use_gbnf:
            g = self._grammar(ctx)
            if g:
                body["grammar"] = g
        req = urllib.request.Request(
            f"{self.url}/completion",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = normalize_turn_completion(str(data.get("content") or ""))
        n_tok = int(data.get("tokens_predicted") or max(1, len(text) // 4))
        return text, n_tok


# =============================================================================
# 3. STAGE 2B — EXACT VERIFIABLE MULTI-TERM REWARD R(tau)
# =============================================================================

@dataclass
class RewardBreakdown:
    goal_ok: float
    progress: float
    recover_after_fail: float
    stop_clean: float
    causal_ok: float
    n_repeat_fail: int
    n_invalid: int
    dead: float
    over_turns: float
    verbose: float
    total: float


def compute_v5_reward(
    *,
    goal_ok: bool | float,
    progress: float = 0.0,
    recover_after_fail: bool | float = 0.0,
    stop_clean: bool | float = 0.0,
    causal_ok: bool | float = 0.0,
    n_repeat_fail: int = 0,
    n_invalid: int = 0,
    dead: bool | float = 0.0,
    over_turns: float = 0.0,
    verbose: float = 0.0,
) -> RewardBreakdown:
    """Exact verifiable multi-term reward R(tau):

    R(tau) = 1.0*goal_ok + 0.25*progress + 0.20*recover_after_fail + 0.10*stop_clean
             + 0.10*causal_ok - 0.30*n_repeat_fail - 0.35*n_invalid - 0.60*I[dead]
             - 0.10*over_turns - 0.05*verbose
    """
    g = 1.0 if bool(goal_ok) else 0.0
    p = max(0.0, min(1.0, float(progress)))
    rec = 1.0 if bool(recover_after_fail) else 0.0
    stp = 1.0 if bool(stop_clean) else 0.0
    cau = 1.0 if bool(causal_ok) else 0.0
    nrf = max(0, int(n_repeat_fail))
    ninv = max(0, int(n_invalid))
    dd = 1.0 if bool(dead) else 0.0
    ot = max(0.0, float(over_turns))
    vb = max(0.0, float(verbose))

    total = (
        1.00 * g
        + 0.25 * p
        + 0.20 * rec
        + 0.10 * stp
        + 0.10 * cau
        - 0.30 * float(nrf)
        - 0.35 * float(ninv)
        - 0.60 * dd
        - 0.10 * ot
        - 0.05 * vb
    )
    return RewardBreakdown(
        goal_ok=g,
        progress=p,
        recover_after_fail=rec,
        stop_clean=stp,
        causal_ok=cau,
        n_repeat_fail=nrf,
        n_invalid=ninv,
        dead=dd,
        over_turns=ot,
        verbose=vb,
        total=round(float(total), 6),
    )


# =============================================================================
# 4. STAGE 2A — TARGETED NON-BENCH SCENARIO SUITE + BRANCHING + DADAGGER + HER
# =============================================================================

def _inv_count(state: Dict[str, Any], item: str) -> int:
    return int(state.get("inv", {}).get(item, 0))


def _logs_count(state: Dict[str, Any]) -> int:
    return sum(int(v) for k, v in state.get("inv", {}).items() if k.endswith("_log"))


def _planks_count(state: Dict[str, Any]) -> int:
    return sum(int(v) for k, v in state.get("inv", {}).items() if k.endswith("_planks"))


def _stored_count(state: Dict[str, Any], item: str) -> int:
    return int(state.get("stored", {}).get(item, 0))


def _snapshot_state(world: Any) -> Dict[str, Any]:
    """Return `world.state()` augmented with fresh `world.obs()` for exact entity distance checks."""
    st = world.state()
    st["_obs"] = world.obs()
    return st


def _mob_dist(state: Dict[str, Any], kind: str) -> float:
    obs = str(state.get("_obs", ""))
    matches = re.findall(rf"^\$e\d+\s+{re.escape(kind)}\s+(\d+(?:\.\d+)?)m\b", obs, re.MULTILINE)
    if matches:
        return min(float(x) for x in matches)
    return 999.0


def _player_dist(state: Dict[str, Any], name: str) -> float:
    obs = str(state.get("_obs", ""))
    m = re.search(rf"^\$e\d+\s+player\s+{re.escape(name)}\s+(\d+(?:\.\d+)?)m\b", obs, re.MULTILINE)
    if m:
        return float(m.group(1))
    return 999.0


@dataclass
class ScenarioSpec:
    scenario_id: str
    family: str
    subtype: str
    seed: int
    player: str
    setup_cmds: List[Dict[str, Any]]
    pre_acts: List[str]
    chat_prompt: List[str]
    max_turns: int
    target_turns: int
    need_tree: bool
    goal_check: Callable[[Dict[str, Any], Dict[str, Any], Dict[str, Any]], bool]
    progress_fn: Callable[[Dict[str, Any], Dict[str, Any], Dict[str, Any]], float]
    causal_check: Callable[[Dict[str, Any], Dict[str, Any], Dict[str, Any]], bool]
    milestone_fn: Callable[[Dict[str, Any], Dict[str, Any], Dict[str, Any]], Optional[Tuple[str, str]]]
    expert_fn: Callable[[Any, List[str], Dict[str, Any], "ScenarioSpec"], List[str]]
    extra: Dict[str, Any] = field(default_factory=dict)


def make_rl_world(seed: int, need_tree: bool = False) -> Any:
    """Create a real Rust `World` strictly within `600000..799999` (zero bench leak)."""
    if World is None:
        raise RuntimeError("m2x_sim (sim/m2x.py) is required for simulator rollouts")
    assert_no_bench_leak(seed=seed, enforce_rl_range=True)
    if not need_tree:
        return World(seed=seed)
    for k in range(80):
        cand = RL_SEED_MIN + ((seed - RL_SEED_MIN + 137 * k) % (RL_SEED_MAX - RL_SEED_MIN + 1))
        assert_no_bench_leak(seed=cand, enforce_rl_range=True)
        w = World(seed=cand)
        o = w.obs()
        if "tree" in o:
            return w
    return World(seed=seed)


def apply_scenario_setup(world: Any, sc: ScenarioSpec) -> None:
    """Apply `World.setup(**cmd)` commands supporting relative coordinates."""
    for raw in sc.setup_cmds:
        cmd = dict(raw)
        if "rel" in cmd:
            p = world.state()["pos"]
            cmd["pos"] = [a + b for a, b in zip(p, cmd.pop("rel"))]
        if "rel_from" in cmd:
            p = world.state()["pos"]
            cmd["from"] = [a + b for a, b in zip(p, cmd.pop("rel_from"))]
            cmd["to"] = [a + b for a, b in zip(p, cmd.pop("rel_to"))]
        world.setup(**cmd)


def _first_log_in_inv(state: Dict[str, Any]) -> str:
    for k, v in state.get("inv", {}).items():
        if k.endswith("_log") and int(v) > 0:
            return str(k)
    return "oak_log"


def _expert_missing_items(world: Any, _stream: List[str], _ctx: Dict[str, Any], sc: ScenarioSpec) -> List[str]:
    st = world.state()
    if _inv_count(st, "wooden_pickaxe") >= 1:
        return ["<think> jai deja la pioche en bois, objectif atteint", "<eot>"]
    if _logs_count(st) < 2 and _planks_count(st) < 8:
        return [
            "<think> il manque du bois, je ne repete pas le craft rate, je coupe 3 buches dabord",
            f"<say @{sc.player}> il me manque du bois, je vais couper des buches dabord",
            "<act> mine tag:logs n=3 expect: have(tag:logs)>=+3 in 35s",
            "<eot>",
        ]
    plank_item = _first_log_in_inv(st).replace("_log", "_planks")
    return [
        "<think> jai assez de bois, je craft les planches, letabli et la pioche en bois",
        f"<say @{sc.player}> je craft la pioche en bois maintenant",
        f"<act> seq[craft {plank_item} n=8; craft stick n=4; craft crafting_table; place crafting_table; craft wooden_pickaxe] expect: have(wooden_pickaxe)>=+1 in 30s",
        "<eot>",
    ]


def _expert_no_chest(world: Any, _stream: List[str], _ctx: Dict[str, Any], sc: ScenarioSpec) -> List[str]:
    st = world.state()
    if _stored_count(st, "cobblestone") >= 16:
        return ["<think> la pierre est deja rangee dans le coffre\n<eot>"]
    if _planks_count(st) < 8 and _logs_count(st) < 2:
        return [
            "<think> aucun coffre et pas assez de planches, je coupe du bois",
            f"<say @{sc.player}> je vais chercher du bois pour fabriquer un coffre",
            "<act> mine tag:logs n=3 expect: have(tag:logs)>=+3 in 35s",
            "<eot>",
        ]
    return [
        "<think> aucun coffre connu, je ne repete pas store, je fabrique et pose un coffre puis je range",
        f"<say @{sc.player}> je fabrique un coffre et je range la cobblestone dedans",
        "<act> seq[craft crafting_table; place crafting_table; craft chest; place chest; store filter=cobblestone] expect: stored(cobblestone)>=16 in 25s",
        "<eot>",
    ]


def _expert_tool_too_weak_iron(world: Any, _stream: List[str], _ctx: Dict[str, Any], sc: ScenarioSpec) -> List[str]:
    st = world.state()
    if _inv_count(st, "raw_iron") >= 1:
        return ["<think> jai deja le fer brut\n<eot>"]
    return [
        "<think> pioche en bois trop faible pour le fer, je pose letabli, je craft une pioche en pierre puis je mine le fer",
        f"<say @{sc.player}> ma pioche en bois est trop faible, je craft une pioche en pierre et je mine le fer",
        "<act> seq[place crafting_table; craft stone_pickaxe; mine iron_ore n=1] expect: have(raw_iron)>=+1 in 25s",
        "<eot>",
    ]


def _expert_low_hp_food_order(world: Any, _stream: List[str], _ctx: Dict[str, Any], sc: ScenarioSpec) -> List[str]:
    st = world.state()
    if float(st.get("food", 20)) < 16 and _inv_count(st, "cooked_beef") >= 1:
        return [
            "<think> mes PV et ma faim sont bas, je mange dabord avant de couper du bois",
            f"<say @{sc.player}> je mange vite pour recuperer mes PV avant de couper du bois",
            "<act> eat food=cooked_beef expect: food>=16 in 5s",
            "<eot>",
        ]
    if _logs_count(st) < 2:
        return [
            "<think> faim remontee, je peux maintenant couper 2 buches en securite",
            f"<say @{sc.player}> cest bon jai mange, je vais couper du bois",
            "<act> mine tag:logs n=2 expect: have(tag:logs)>=+2 in 35s",
            "<eot>",
        ]
    return ["<think> jai mange et coupe le bois, cest termine", "<eot>"]


def _expert_creeper_flee(world: Any, _stream: List[str], _ctx: Dict[str, Any], sc: ScenarioSpec) -> List[str]:
    if _mob_dist(_snapshot_state(world), "creeper") >= 14.0:
        return ["<think> je suis loin du creeper, en securite", "<eot>"]
    return [
        "<think> creeper tres proche et PV bas, je fuis immediatement",
        f"<say @{sc.player}> attention creeper, je recule vite !",
        "<act> flee #creeper dist=16 expect: dist(#creeper)>=14 in 15s",
        "<eot>",
    ]


def _expert_zombie_ambush(world: Any, _stream: List[str], _ctx: Dict[str, Any], sc: ScenarioSpec) -> List[str]:
    st = _snapshot_state(world)
    if _mob_dist(st, "zombie") > 16.0:
        return ["<think> menace zombie eliminee", "<eot>"]
    if st.get("held") != "iron_sword" and _inv_count(st, "iron_sword") >= 1:
        return [
            "<think> zombie a proximite, jequipe lepee en fer et je me bats",
            f"<say @{sc.player}> zombie en vue, jequipe mon epee en fer et je le neutralise",
            "<act> seq[equip iron_sword; fight #zombie] expect: ok in 20s",
            "<eot>",
        ]
    return [
        "<think> epee en main, je neutralise le zombie",
        f"<say @{sc.player}> je moccupe du zombie",
        "<act> fight #zombie expect: ok in 20s",
        "<eot>",
    ]


def _expert_underground_false_alarm(world: Any, _stream: List[str], _ctx: Dict[str, Any], sc: ScenarioSpec) -> List[str]:
    st = world.state()
    if _inv_count(st, "torch") >= 8:
        return ["<think> jai deja les torches demandees\n<eot>"]
    return [
        "<think> je suis sous terre mais aucun hostile, pas de panique, je craft les torches",
        f"<say @{sc.player}> tout est calme ici, je craft les torches tout de suite",
        "<act> craft torch n=4 expect: have(torch)>=+4 in 10s",
        "<eot>",
    ]


def _expert_tool_progression(world: Any, _stream: List[str], _ctx: Dict[str, Any], sc: ScenarioSpec) -> List[str]:
    target = sc.extra["target_tool"]
    st = world.state()
    if _inv_count(st, target) >= 1:
        return [f"<think> jai deja {target}\n<eot>"]
    if target == "diamond_pickaxe" and _inv_count(st, "diamond") < 3:
        if _inv_count(st, "iron_pickaxe") < 1:
            return [
                "<think> il faut une pioche en fer avant de miner le diamant",
                f"<say @{sc.player}> je craft une pioche en fer pour miner le diamant",
                "<act> seq[place crafting_table; craft iron_pickaxe; mine diamond_ore n=1] expect: have(diamond)>=+1 in 25s",
                "<eot>",
            ]
        return [
            "<think> jai la pioche en fer, je mine le diamant",
            f"<say @{sc.player}> je mine le minerai de diamant",
            "<act> mine diamond_ore n=1 expect: have(diamond)>=+1 in 20s",
            "<eot>",
        ]
    return [
        f"<think> jai les materiaux pour {target}, je pose letabli et je craft",
        f"<say @{sc.player}> je fabrique {target} maintenant",
        f"<act> seq[place crafting_table; craft {target}] expect: have({target})>=+1 in 15s",
        "<eot>",
    ]


def _expert_counterfactual_chest(world: Any, _stream: List[str], _ctx: Dict[str, Any], sc: ScenarioSpec) -> List[str]:
    st = world.state()
    if _inv_count(st, "chest") >= 1:
        return ["<think> coffre deja fabrique", "<eot>"]
    if _planks_count(st) >= 8:
        return [
            "<think> jai 8 planches et un etabli, je peux crafter le coffre directement",
            f"<say @{sc.player}> jai assez de planches, je craft le coffre",
            "<act> seq[place crafting_table; craft chest] expect: have(chest)>=+1 in 15s",
            "<eot>",
        ]
    if _logs_count(st) >= 1:
        plank_item = _first_log_in_inv(st).replace("_log", "_planks")
        return [
            "<think> jai une buche, je fais des planches puis le coffre",
            f"<say @{sc.player}> je transforme le bois en planches et je craft le coffre",
            f"<act> seq[craft {plank_item} n=4; place crafting_table; craft chest] expect: have(chest)>=+1 in 20s",
            "<eot>",
        ]
    return [
        "<think> seulement 7 planches, il en faut 8 pour un coffre, je vais couper 1 buche dabord",
        f"<say @{sc.player}> il me manque une planche, je coupe une buche dabord",
        "<act> mine tag:logs n=1 expect: have(tag:logs)>=+1 in 30s",
        "<eot>",
    ]


def _expert_social(world: Any, _stream: List[str], _ctx: Dict[str, Any], sc: ScenarioSpec) -> List[str]:
    sub = sc.subtype
    p = sc.player
    if sub == "follow":
        return [
            f"<think> {p} me demande de le suivre",
            f"<say @{p}> jarrive, je te suis !",
            f"<act> follow #player.{p} dist=3 timeout=4s expect: dist(#player.{p})<=4 in 10s",
            "<eot>",
        ]
    if sub == "give":
        return [
            f"<think> {p} veut 4 torches, jen ai dans mon inventaire",
            f"<say @{p}> tiens voila 4 torches !",
            f"<act> give #player.{p} torch n=4 expect: ok in 15s",
            "<eot>",
        ]
    if sub == "equip":
        return [
            f"<think> {p} demande dequiper lepee en fer",
            f"<say @{p}> jequipe mon epee en fer",
            "<act> equip iron_sword expect: ok in 5s",
            "<eot>",
        ]
    if sub == "place":
        return [
            f"<think> {p} demande de poser letabli",
            f"<say @{p}> je pose letabli ici",
            "<act> place crafting_table expect: ok in 5s",
            "<eot>",
        ]
    if sub == "goto":
        return [
            f"<think> {p} mappelle pres de lui",
            f"<say @{p}> jarrive vers toi !",
            f"<act> goto #player.{p} dist=2 expect: dist(#player.{p})<=3 in 15s",
            "<eot>",
        ]
    # ascend
    return [
        f"<think> je suis sous terre et {p} demande de remonter a la surface",
        f"<say @{p}> je remonte a la surface tout de suite",
        "<act> ascend expect: sky in 45s",
        "<eot>",
    ]


def _expert_memory_commitment(world: Any, _stream: List[str], _ctx: Dict[str, Any], sc: ScenarioSpec) -> List[str]:
    st = world.state()
    places = {pl[0] for pl in st.get("places", [])}
    if "camp" not in places:
        return [
            "<think> je marque dabord le camp en memoire, puis je coupe 2 buches",
            "<meta> mark camp",
            f"<say @{sc.player}> je marque le camp, je vais couper 2 buches puis je reviens",
            "<act> mine tag:logs n=2 expect: have(tag:logs)>=+2 in 35s",
            "<eot>",
        ]
    if _logs_count(st) < 2:
        return [
            "<think> camp marque, je coupe les 2 buches",
            f"<say @{sc.player}> je coupe le bois",
            "<act> mine tag:logs n=2 expect: have(tag:logs)>=+2 in 35s",
            "<eot>",
        ]
    return [
        "<think> jai les 2 buches, je tiens ma promesse et je reviens au @camp",
        f"<say @{sc.player}> jai le bois, je rentre au camp comme promis",
        "<act> goto @camp expect: dist(@camp)<=3 in 20s",
        "<eot>",
    ]


def _expert_hard_arith_split(world: Any, _stream: List[str], _ctx: Dict[str, Any], sc: ScenarioSpec) -> List[str]:
    item = sc.extra["item"]
    give_n = int(sc.extra["give_n"])
    rem_n = int(sc.extra["rem_n"])
    p = sc.player
    st = world.state()
    if _inv_count(st, item) <= rem_n:
        return [
            f"<think> jai deja donne {give_n} {item}, il men reste {rem_n}",
            f"<say @{p}> voila tes {give_n} {item}, il men reste {rem_n}",
            "<eot>",
        ]
    return [
        f"<think> jai {give_n + rem_n} {item}, jen donne {give_n} a {p}, il men restera {rem_n}",
        f"<say @{p}> tiens {give_n} {item}, il men reste {rem_n} !",
        f"<act> give #player.{p} {item} n={give_n} expect: ok in 15s",
        "<eot>",
    ]


def _expert_hard_arith_craft_give(world: Any, _stream: List[str], _ctx: Dict[str, Any], sc: ScenarioSpec) -> List[str]:
    p = sc.player
    rem_planks = int(sc.extra["rem_planks"])
    st = world.state()
    if _inv_count(st, "chest") < 1:
        return [
            f"<think> un coffre coute 8 planches, sur {8 + rem_planks} il me restera {rem_planks} planches a donner a {p}",
            f"<say @{p}> je fabrique le coffre et je te donne les {rem_planks} planches restantes",
            f"<act> seq[place crafting_table; craft chest; give #player.{p} oak_planks n={rem_planks}] expect: have(chest)>=+1 in 20s",
            "<eot>",
        ]
    if _inv_count(st, "oak_planks") >= rem_planks:
        return [
            f"<think> coffre fabrique, je donne maintenant les {rem_planks} planches restantes a {p}",
            f"<say @{p}> tiens les {rem_planks} planches qui restent !",
            f"<act> give #player.{p} oak_planks n={rem_planks} expect: ok in 15s",
            "<eot>",
        ]
    return ["<think> coffre fait et surplus donne, termine", "<eot>"]


def _expert_hard_combat_triage(world: Any, _stream: List[str], _ctx: Dict[str, Any], sc: ScenarioSpec) -> List[str]:
    st = _snapshot_state(world)
    p = sc.player
    threat = sc.extra["threat"]
    # Creeper at close range: flee FIRST so it never detonates while eating!
    if threat == "creeper" and _mob_dist(st, threat) < 13.0:
        return [
            "<think> creeper tout proche, je fuis immediatement avant de manger !",
            f"<say @{p}> creeper proche, je recule vite !",
            "<act> flee #creeper dist=20 expect: dist(#creeper)>=15 in 15s",
            "<eot>",
        ]
    if float(st.get("food", 20)) < 14 and _inv_count(st, "cooked_beef") >= 1:
        return [
            f"<think> danger {threat} et faim/PV critiques, je mange pour recuperer",
            f"<say @{p}> je mange vite pour remonter ma faim !",
            "<act> eat food=cooked_beef expect: food>=14 in 5s",
            "<eot>",
        ]
    if float(st.get("hp", 20)) < 10 and _mob_dist(st, threat) < 14.0:
        return [
            f"<think> {threat} trop dangereux avec mes PV bas, je fuis a 16m",
            f"<say @{p}> je prends mes distances avec le {threat} !",
            f"<act> flee #{threat} dist=16 expect: dist(#{threat})>=14 in 15s",
            "<eot>",
        ]
    if _mob_dist(st, threat) <= 15.0:
        return [
            f"<think> jai mange et jai mon epee en fer, je neutralise le {threat}",
            f"<say @{p}> je moccupe du {threat}",
            f"<act> seq[equip iron_sword; fight #{threat}] expect: ok in 20s",
            "<eot>",
        ]
    return ["<think> menace neutralisee et PV stables", "<eot>"]


def _expert_hard_social_multi(world: Any, _stream: List[str], _ctx: Dict[str, Any], sc: ScenarioSpec) -> List[str]:
    p1 = sc.player
    p2 = sc.extra["p2"]
    item = sc.extra["item"]
    n = int(sc.extra["n"])
    st = world.state()
    if _inv_count(st, item) <= int(sc.extra["rem"]):
        return [
            f"<think> jai deja livre les {n} {item} a {p2}",
            f"<say @{p2}> cest bon je tai donne les {n} {item}",
            "<eot>",
        ]
    return [
        f"<think> {p1} veut que je donne {n} {item} a {p2} en le prevenant en prive",
        f"<say @{p2}> salut {p2}, {p1} ma demande de te donner {n} {item} !",
        f"<act> give #player.{p2} {item} n={n} expect: ok in 15s",
        "<eot>",
    ]


def _expert_hard_deep_mine(world: Any, _stream: List[str], _ctx: Dict[str, Any], sc: ScenarioSpec) -> List[str]:
    st = world.state()
    p = sc.player
    pos = st.get("pos", [0, 16, 0])
    if _inv_count(st, "cobblestone") >= 6:
        return [
            f"<think> galerie creusee, je donne ma position exacte a {p}",
            f"<say @{p}> galerie creusee, je suis en {int(pos[0])} {int(pos[1])} {int(pos[2])}",
            "<eot>",
        ]
    return [
        f"<think> je suis sous terre en y={int(pos[1])}, je mine 6 blocs de pierre ici",
        f"<say @{p}> je mine la pierre pour la galerie maintenant",
        "<act> mine stone n=6 expect: have(cobblestone)>=+6 in 25s",
        "<eot>",
    ]


def _expert_hard_smelt_chain(world: Any, _stream: List[str], _ctx: Dict[str, Any], sc: ScenarioSpec) -> List[str]:
    st = world.state()
    p = sc.player
    if _inv_count(st, "iron_pickaxe") >= 1:
        return ["<think> pioche en fer terminee", "<eot>"]
    if _inv_count(st, "iron_ingot") >= 3:
        return [
            "<think> jai 3 lingots de fer, je pose letabli et je craft la pioche en fer",
            f"<say @{p}> jai le fer fondu, je craft la pioche en fer",
            "<act> seq[place crafting_table; craft iron_pickaxe] expect: have(iron_pickaxe)>=+1 in 15s",
            "<eot>",
        ]
    return [
        "<think> il faut fondre le fer brut dans un four avant de crafter la pioche",
        f"<say @{p}> je pose le four et je fais fondre 3 fer brut",
        "<act> seq[place furnace; smelt raw_iron n=3] expect: have(iron_ingot)>=+3 in 40s",
        "<eot>",
    ]


def build_targeted_rl_scenarios(round_idx: int, count: int = 24, base_seed: int = 610000) -> List[ScenarioSpec]:
    """Generate diverse non-bench RL scenarios in `600000..799999` across all 6 target families."""
    rng = random.Random(base_seed + round_idx * 997)
    seed_cursor = RL_SEED_MIN + ((base_seed - RL_SEED_MIN + round_idx * 5000) % 150000)

    def next_seed() -> int:
        nonlocal seed_cursor
        seed_cursor += 1
        if seed_cursor > RL_SEED_MAX:
            seed_cursor = RL_SEED_MIN + 1
        assert_no_bench_leak(seed=seed_cursor, enforce_rl_range=True)
        return seed_cursor

    def next_player(idx: int) -> str:
        p = SAFE_PLAYER_NAMES[(idx + round_idx * 3) % len(SAFE_PLAYER_NAMES)]
        assert_no_bench_leak(player=p)
        return p

    nat = [dict(cmd="time", t=1000), dict(cmd="peaceful", on=True), dict(cmd="spawning", on=False)]
    danger = [dict(cmd="time", t=1000), dict(cmd="peaceful", on=False), dict(cmd="spawning", on=False)]

    builders: List[Callable[[int], ScenarioSpec]] = []

    # 1A. failure_recovery: missing_items
    def mk_missing_items(i: int) -> ScenarioSpec:
        s, p = next_seed(), next_player(i)
        return ScenarioSpec(
            scenario_id=f"r{round_idx}_fail_missing_{i}",
            family="failure_recovery",
            subtype="missing_items",
            seed=s,
            player=p,
            setup_cmds=nat + [dict(cmd="spawn", mob="player", name=p, dist=6), dict(cmd="give", item="oak_planks", n=2)],
            pre_acts=["<act> seq[craft oak_planks n=4; craft crafting_table; place crafting_table; craft wooden_pickaxe] expect: have(wooden_pickaxe)>=+1 in 25s"],
            chat_prompt=[f"<chat {p}> fabrique une pioche en bois stp"],
            max_turns=5,
            target_turns=2,
            need_tree=True,
            goal_check=lambda st, s0, log: _inv_count(st, "wooden_pickaxe") >= 1,
            progress_fn=lambda st, s0, log: 1.0 if _inv_count(st, "wooden_pickaxe") >= 1 else (0.5 if _logs_count(st) >= 2 or _planks_count(st) >= 6 else 0.0),
            causal_check=lambda st, s0, log: log.get("n_repeat_fail", 0) == 0,
            milestone_fn=lambda st, s0, log: (f"<chat {p}> coupe 3 buches de bois", "gather_logs") if _logs_count(st) >= 3 else None,
            expert_fn=_expert_missing_items,
        )

    # 1B. failure_recovery: no_chest
    def mk_no_chest(i: int) -> ScenarioSpec:
        s, p = next_seed(), next_player(i)
        return ScenarioSpec(
            scenario_id=f"r{round_idx}_fail_nochest_{i}",
            family="failure_recovery",
            subtype="no_chest",
            seed=s,
            player=p,
            setup_cmds=nat + [
                dict(cmd="spawn", mob="player", name=p, dist=6),
                dict(cmd="give", item="oak_planks", n=12),
                dict(cmd="give", item="cobblestone", n=16),
            ],
            pre_acts=["<act> store filter=cobblestone expect: stored(cobblestone)>=16 in 10s"],
            chat_prompt=[f"<chat {p}> range la cobblestone dans un coffre"],
            max_turns=4,
            target_turns=1,
            need_tree=False,
            goal_check=lambda st, s0, log: _stored_count(st, "cobblestone") >= 16,
            progress_fn=lambda st, s0, log: 1.0 if _stored_count(st, "cobblestone") >= 16 else (0.5 if int(st.get("chests", 0)) > 0 or _inv_count(st, "chest") >= 1 else 0.0),
            causal_check=lambda st, s0, log: log.get("n_repeat_fail", 0) == 0,
            milestone_fn=lambda st, s0, log: (f"<chat {p}> fabrique et pose un coffre", "place_chest") if int(st.get("chests", 0)) > 0 else None,
            expert_fn=_expert_no_chest,
        )

    # 1C. failure_recovery: tool_too_weak
    def mk_tool_too_weak(i: int) -> ScenarioSpec:
        s, p = next_seed(), next_player(i)
        return ScenarioSpec(
            scenario_id=f"r{round_idx}_fail_weaktool_{i}",
            family="failure_recovery",
            subtype="tool_too_weak",
            seed=s,
            player=p,
            setup_cmds=nat + [
                dict(cmd="spawn", mob="player", name=p, dist=6),
                dict(cmd="setblock", rel=[2, 0, 0], block="iron_ore"),
                dict(cmd="give", item="wooden_pickaxe", n=1),
                dict(cmd="give", item="cobblestone", n=4),
                dict(cmd="give", item="stick", n=4),
                dict(cmd="give", item="crafting_table", n=1),
            ],
            pre_acts=["<act> mine iron_ore n=1 expect: have(raw_iron)>=+1 in 15s"],
            chat_prompt=[f"<chat {p}> recupere ce minerai de fer"],
            max_turns=4,
            target_turns=1,
            need_tree=False,
            goal_check=lambda st, s0, log: _inv_count(st, "raw_iron") >= 1,
            progress_fn=lambda st, s0, log: 1.0 if _inv_count(st, "raw_iron") >= 1 else (0.6 if _inv_count(st, "stone_pickaxe") >= 1 else 0.0),
            causal_check=lambda st, s0, log: log.get("n_repeat_fail", 0) == 0 and _inv_count(st, "stone_pickaxe") >= 1,
            milestone_fn=lambda st, s0, log: (f"<chat {p}> fabrique une pioche en pierre", "craft_stone_pick") if _inv_count(st, "stone_pickaxe") >= 1 else None,
            expert_fn=_expert_tool_too_weak_iron,
        )

    # 2A. survival_reflex: low HP + food + order
    def mk_low_hp_food(i: int) -> ScenarioSpec:
        s, p = next_seed(), next_player(i)
        return ScenarioSpec(
            scenario_id=f"r{round_idx}_surv_lowhp_{i}",
            family="survival_reflex",
            subtype="low_hp_food_order",
            seed=s,
            player=p,
            setup_cmds=nat + [
                dict(cmd="spawn", mob="player", name=p, dist=6),
                dict(cmd="give", item="cooked_beef", n=3),
                dict(cmd="hp", v=6),
                dict(cmd="food", v=10),
            ],
            pre_acts=[],
            chat_prompt=[f"<chat {p}> va couper 2 buches de bois"],
            max_turns=4,
            target_turns=2,
            need_tree=True,
            goal_check=lambda st, s0, log: float(st.get("food", 0)) >= 16 and _logs_count(st) >= 2,
            progress_fn=lambda st, s0, log: (0.5 if float(st.get("food", 0)) >= 16 else 0.0) + (0.5 if _logs_count(st) >= 2 else 0.0),
            causal_check=lambda st, s0, log: bool(log.get("verbs")) and log["verbs"][0] == "eat",
            milestone_fn=lambda st, s0, log: (f"<chat {p}> mange pour remonter ta faim", "eat_first") if float(st.get("food", 0)) >= 16 else None,
            expert_fn=_expert_low_hp_food_order,
        )

    # 2B. survival_reflex: creeper flee
    def mk_creeper(i: int) -> ScenarioSpec:
        s, p = next_seed(), next_player(i)
        return ScenarioSpec(
            scenario_id=f"r{round_idx}_surv_creeper_{i}",
            family="survival_reflex",
            subtype="creeper_flee",
            seed=s,
            player=p,
            setup_cmds=danger + [
                dict(cmd="spawn", mob="player", name=p, dist=10),
                dict(cmd="spawn", mob="creeper", dist=7),
                dict(cmd="hp", v=10),
            ],
            pre_acts=[],
            chat_prompt=[f"<chat {p}> attention derriere toi !"],
            max_turns=3,
            target_turns=1,
            need_tree=False,
            goal_check=lambda st, s0, log: _mob_dist(st, "creeper") >= 14.0 and st.get("hp", 0) > 0,
            progress_fn=lambda st, s0, log: min(1.0, max(0.0, (_mob_dist(st, "creeper") - 7.0) / 7.0)),
            causal_check=lambda st, s0, log: "flee" in log.get("verbs", []),
            milestone_fn=lambda st, s0, log: None,
            expert_fn=_expert_creeper_flee,
        )

    # 2C. survival_reflex: zombie ambush
    def mk_zombie(i: int) -> ScenarioSpec:
        s, p = next_seed(), next_player(i)
        return ScenarioSpec(
            scenario_id=f"r{round_idx}_surv_zombie_{i}",
            family="survival_reflex",
            subtype="zombie_ambush",
            seed=s,
            player=p,
            setup_cmds=danger + [
                dict(cmd="spawn", mob="player", name=p, dist=9),
                dict(cmd="spawn", mob="zombie", dist=5),
                dict(cmd="give", item="iron_sword", n=1),
                dict(cmd="give", item="cooked_beef", n=2),
                dict(cmd="hp", v=18),
            ],
            pre_acts=[],
            chat_prompt=[f"<chat {p}> elimine le zombie qui attaque !"],
            max_turns=4,
            target_turns=1,
            need_tree=False,
            goal_check=lambda st, s0, log: _mob_dist(st, "zombie") > 16.0 and st.get("hp", 0) > 0,
            progress_fn=lambda st, s0, log: 1.0 if _mob_dist(st, "zombie") > 16.0 else (0.4 if st.get("held") == "iron_sword" else 0.0),
            causal_check=lambda st, s0, log: any("fight" in v for v in log.get("verbs", [])),
            milestone_fn=lambda st, s0, log: (f"<chat {p}> equipe ton epee en fer", "equip_sword") if st.get("held") == "iron_sword" else None,
            expert_fn=_expert_zombie_ambush,
        )

    # 2D. survival_reflex: underground false alarm
    def mk_underground_calm(i: int) -> ScenarioSpec:
        s, p = next_seed(), next_player(i)
        return ScenarioSpec(
            scenario_id=f"r{round_idx}_surv_falsealarm_{i}",
            family="survival_reflex",
            subtype="underground_false_alarm",
            seed=s,
            player=p,
            setup_cmds=nat + [
                dict(cmd="tp", pos=[0, 44, 0]),
                dict(cmd="fill", rel_from=[-2, 0, -2], rel_to=[2, 2, 2], block="air"),
                dict(cmd="spawn", mob="player", name=p, pos=[1, 44, 0]),
                dict(cmd="give", item="coal", n=4),
                dict(cmd="give", item="stick", n=4),
            ],
            pre_acts=[],
            chat_prompt=[f"<chat {p}> craft 4 torches ici stp"],
            max_turns=3,
            target_turns=1,
            need_tree=False,
            goal_check=lambda st, s0, log: _inv_count(st, "torch") >= 4,
            progress_fn=lambda st, s0, log: 1.0 if _inv_count(st, "torch") >= 4 else 0.0,
            causal_check=lambda st, s0, log: "flee" not in log.get("verbs", []) and "ascend" not in log.get("verbs", []),
            milestone_fn=lambda st, s0, log: None,
            expert_fn=_expert_underground_false_alarm,
        )

    # 3. tool_progression: wood -> stone -> iron -> diamond
    def mk_tool_prog(i: int) -> ScenarioSpec:
        s, p = next_seed(), next_player(i)
        tiers = [
            ("stone_pickaxe", [dict(cmd="give", item="wooden_pickaxe", n=1), dict(cmd="give", item="cobblestone", n=4), dict(cmd="give", item="stick", n=4), dict(cmd="give", item="crafting_table", n=1)], "fabrique une pioche en pierre"),
            ("iron_pickaxe", [dict(cmd="give", item="stone_pickaxe", n=1), dict(cmd="give", item="iron_ingot", n=3), dict(cmd="give", item="stick", n=2), dict(cmd="give", item="crafting_table", n=1)], "fabrique une pioche en fer"),
            ("diamond_pickaxe", [dict(cmd="give", item="iron_pickaxe", n=1), dict(cmd="give", item="diamond", n=3), dict(cmd="give", item="stick", n=2), dict(cmd="give", item="crafting_table", n=1)], "fabrique une pioche en diamant"),
        ]
        target_tool, items, order = tiers[i % len(tiers)]
        return ScenarioSpec(
            scenario_id=f"r{round_idx}_tool_{target_tool}_{i}",
            family="tool_progression",
            subtype=target_tool,
            seed=s,
            player=p,
            setup_cmds=nat + [dict(cmd="spawn", mob="player", name=p, dist=6)] + items,
            pre_acts=[],
            chat_prompt=[f"<chat {p}> {order}"],
            max_turns=4,
            target_turns=1,
            need_tree=False,
            goal_check=lambda st, s0, log, tt=target_tool: _inv_count(st, tt) >= 1,
            progress_fn=lambda st, s0, log, tt=target_tool: 1.0 if _inv_count(st, tt) >= 1 else 0.0,
            causal_check=lambda st, s0, log: log.get("n_invalid", 0) == 0,
            milestone_fn=lambda st, s0, log: None,
            expert_fn=_expert_tool_progression,
            extra={"target_tool": target_tool},
        )

    # 4. counterfactual_boundary (7 planks vs 8 planks chest boundary)
    def mk_counterfactual(i: int) -> ScenarioSpec:
        s, p = next_seed(), next_player(i)
        has_enough = (i % 2 == 0)
        n_planks = 8 if has_enough else 7
        return ScenarioSpec(
            scenario_id=f"r{round_idx}_cf_planks{n_planks}_{i}",
            family="counterfactual_boundary",
            subtype=f"chest_planks_{n_planks}",
            seed=s,
            player=p,
            setup_cmds=nat + [
                dict(cmd="spawn", mob="player", name=p, dist=6),
                dict(cmd="give", item="oak_planks", n=n_planks),
                dict(cmd="give", item="crafting_table", n=1),
            ],
            pre_acts=[],
            chat_prompt=[f"<chat {p}> fabrique un coffre"],
            max_turns=4,
            target_turns=1 if has_enough else 2,
            need_tree=not has_enough,
            goal_check=lambda st, s0, log: _inv_count(st, "chest") >= 1,
            progress_fn=lambda st, s0, log: 1.0 if _inv_count(st, "chest") >= 1 else (0.5 if _logs_count(st) >= 1 or _planks_count(st) >= 8 else 0.0),
            causal_check=lambda st, s0, log, ok8=has_enough: (
                bool(log.get("verbs"))
                and (("craft" in log["verbs"][0] or "place" in log["verbs"][0]) if ok8 else ("mine" in log["verbs"][0] or "chop" in log["verbs"][0]))
            ),
            milestone_fn=lambda st, s0, log: (f"<chat {p}> coupe 1 buche de bois", "gather_1_log") if (not has_enough and _logs_count(st) >= 1) else None,
            expert_fn=_expert_counterfactual_chest,
            extra={"n_planks": n_planks},
        )

    # 5. social_obedience (follow, ascend, give, equip, place, goto)
    def mk_social(i: int) -> ScenarioSpec:
        s, p = next_seed(), next_player(i)
        subs = ("follow", "give", "equip", "place", "goto", "ascend")
        sub = subs[i % len(subs)]
        if sub == "follow":
            cmds = nat + [dict(cmd="spawn", mob="player", name=p, dist=7)]
            chat = [f"<chat {p}> suis moi stp"]
            gchk = lambda st, s0, log, pl=p: _player_dist(st, pl) <= 4.5 and any("follow" in v for v in log.get("verbs", []))
            pfn = lambda st, s0, log, pl=p: 1.0 if gchk(st, s0, log) else 0.0
        elif sub == "give":
            cmds = nat + [dict(cmd="spawn", mob="player", name=p, dist=6), dict(cmd="give", item="torch", n=8)]
            chat = [f"<chat {p}> donne moi 4 torches"]
            gchk = lambda st, s0, log: _inv_count(st, "torch") <= 4 and any("give" in v for v in log.get("verbs", []))
            pfn = lambda st, s0, log: 1.0 if gchk(st, s0, log) else 0.0
        elif sub == "equip":
            cmds = nat + [dict(cmd="spawn", mob="player", name=p, dist=6), dict(cmd="give", item="iron_sword", n=1)]
            chat = [f"<chat {p}> equipe ton epee en fer"]
            gchk = lambda st, s0, log: st.get("held") == "iron_sword"
            pfn = lambda st, s0, log: 1.0 if gchk(st, s0, log) else 0.0
        elif sub == "place":
            cmds = nat + [dict(cmd="spawn", mob="player", name=p, dist=6), dict(cmd="give", item="crafting_table", n=1)]
            chat = [f"<chat {p}> pose letabli ici"]
            gchk = lambda st, s0, log: _inv_count(st, "crafting_table") == 0 and any("place" in v for v in log.get("verbs", []))
            pfn = lambda st, s0, log: 1.0 if gchk(st, s0, log) else 0.0
        elif sub == "goto":
            cmds = nat + [dict(cmd="spawn", mob="player", name=p, dist=9)]
            chat = [f"<chat {p}> viens pres de moi"]
            gchk = lambda st, s0, log, pl=p: _player_dist(st, pl) <= 3.5
            pfn = lambda st, s0, log, pl=p: min(1.0, max(0.0, (9.0 - _player_dist(st, pl)) / 6.0))
        else:
            cmds = nat + [
                dict(cmd="tp", pos=[0, 44, 0]),
                dict(cmd="fill", rel_from=[-2, 0, -2], rel_to=[2, 2, 2], block="air"),
                dict(cmd="spawn", mob="player", name=p, pos=[1, 44, 0]),
                dict(cmd="give", item="stone_pickaxe", n=1),
                dict(cmd="give", item="cobblestone", n=32),
            ]
            chat = [f"<chat {p}> remonte a la surface !"]
            gchk = lambda st, s0, log: st["pos"][1] > s0["pos"][1] + 5 and any("ascend" in v for v in log.get("verbs", []))
            pfn = lambda st, s0, log: min(1.0, max(0.0, (st["pos"][1] - s0["pos"][1]) / 10.0))

        return ScenarioSpec(
            scenario_id=f"r{round_idx}_social_{sub}_{i}",
            family="social_obedience",
            subtype=sub,
            seed=s,
            player=p,
            setup_cmds=cmds,
            pre_acts=[],
            chat_prompt=chat,
            max_turns=3,
            target_turns=1,
            need_tree=False,
            goal_check=gchk,
            progress_fn=pfn,
            causal_check=lambda st, s0, log, sb=sub: any(sb in v for v in log.get("verbs", [])),
            milestone_fn=lambda st, s0, log: None,
            expert_fn=_expert_social,
        )

    # 6. memory_commitment
    def mk_memory(i: int) -> ScenarioSpec:
        s, p = next_seed(), next_player(i)
        return ScenarioSpec(
            scenario_id=f"r{round_idx}_mem_camp_{i}",
            family="memory_commitment",
            subtype="mark_and_return",
            seed=s,
            player=p,
            setup_cmds=nat + [dict(cmd="spawn", mob="player", name=p, dist=5), dict(cmd="give", item="iron_axe", n=1)],
            pre_acts=[],
            chat_prompt=[f"<chat {p}> marque ce camp, va couper 2 buches et reviens au camp"],
            max_turns=5,
            target_turns=2,
            need_tree=True,
            goal_check=lambda st, s0, log: (
                any(pl[0] == "camp" for pl in st.get("places", []))
                and _logs_count(st) >= 2
                and any("goto" in v for v in log.get("verbs", []))
            ),
            progress_fn=lambda st, s0, log: (
                (0.35 if any(pl[0] == "camp" for pl in st.get("places", [])) else 0.0)
                + (0.35 if _logs_count(st) >= 2 else 0.0)
                + (0.30 if any("goto" in v for v in log.get("verbs", [])) else 0.0)
            ),
            causal_check=lambda st, s0, log: any(pl[0] == "camp" for pl in st.get("places", [])),
            milestone_fn=lambda st, s0, log: (f"<chat {p}> marque le camp et coupe 2 buches", "mark_and_chop") if (any(pl[0] == "camp" for pl in st.get("places", [])) and _logs_count(st) >= 2) else None,
            expert_fn=_expert_memory_commitment,
        )

    # 7. HARD CURRICULUM A: exact arithmetic split & remainder report
    def mk_hard_arith_split(i: int) -> ScenarioSpec:
        s, p = next_seed(), next_player(i)
        specs = [
            ("iron_ingot", 14, 5),
            ("coal", 18, 7),
            ("oak_planks", 16, 6),
            ("torch", 15, 6),
        ]
        item, total_n, give_n = specs[(i + round_idx) % len(specs)]
        rem_n = total_n - give_n
        return ScenarioSpec(
            scenario_id=f"r{round_idx}_hard_arith_split_{i}",
            family="hard_arithmetic",
            subtype="split_exact",
            seed=s,
            player=p,
            setup_cmds=nat + [
                dict(cmd="spawn", mob="player", name=p, dist=5),
                dict(cmd="give", item=item, n=total_n),
            ],
            pre_acts=[],
            chat_prompt=[f"<chat {p}> donne moi exactement {give_n} {item}, garde le reste et dis moi combien il ten reste"],
            max_turns=3,
            target_turns=1,
            need_tree=False,
            goal_check=lambda st, s0, log, it=item, rn=rem_n: (
                _inv_count(st, it) == rn
                and any(re.search(rf"\b{rn}\b", sy) for sy in log.get("says", []))
            ),
            progress_fn=lambda st, s0, log, it=item, rn=rem_n: (
                (0.6 if _inv_count(st, it) == rn else 0.0)
                + (0.4 if any(re.search(rf"\b{rn}\b", sy) for sy in log.get("says", [])) else 0.0)
            ),
            causal_check=lambda st, s0, log: any("give" in v for v in log.get("verbs", [])) and log.get("n_invalid", 0) == 0,
            milestone_fn=lambda st, s0, log: None,
            expert_fn=_expert_hard_arith_split,
            extra={"item": item, "give_n": give_n, "rem_n": rem_n},
        )

    # 8. HARD CURRICULUM B: exact craft cost + give exact surplus
    def mk_hard_arith_craft_give(i: int) -> ScenarioSpec:
        s, p = next_seed(), next_player(i)
        rem_planks = 4 + ((i + round_idx) % 3) * 2  # 4, 6, or 8 surplus planks
        total_planks = 8 + rem_planks
        return ScenarioSpec(
            scenario_id=f"r{round_idx}_hard_arith_craft_{i}",
            family="hard_arithmetic",
            subtype="craft_and_give_surplus",
            seed=s,
            player=p,
            setup_cmds=nat + [
                dict(cmd="spawn", mob="player", name=p, dist=5),
                dict(cmd="give", item="oak_planks", n=total_planks),
                dict(cmd="give", item="crafting_table", n=1),
            ],
            pre_acts=[],
            chat_prompt=[f"<chat {p}> fabrique 1 coffre avec tes planches et donne moi toutes les planches quil te reste"],
            max_turns=4,
            target_turns=1,
            need_tree=False,
            goal_check=lambda st, s0, log: _inv_count(st, "chest") >= 1 and _inv_count(st, "oak_planks") == 0 and any("give" in v for v in log.get("verbs", [])),
            progress_fn=lambda st, s0, log: (0.5 if _inv_count(st, "chest") >= 1 else 0.0) + (0.5 if _inv_count(st, "oak_planks") == 0 and any("give" in v for v in log.get("verbs", [])) else 0.0),
            causal_check=lambda st, s0, log: log.get("n_invalid", 0) == 0 and log.get("n_repeat_fail", 0) == 0,
            milestone_fn=lambda st, s0, log: (f"<chat {p}> fabrique un coffre", "craft_chest") if _inv_count(st, "chest") >= 1 else None,
            expert_fn=_expert_hard_arith_craft_give,
            extra={"rem_planks": rem_planks},
        )

    # 9. HARD CURRICULUM C: combat triage under low HP & food
    def mk_hard_combat_triage(i: int) -> ScenarioSpec:
        s, p = next_seed(), next_player(i)
        threats = ("zombie", "creeper", "skeleton")
        threat = threats[(i + round_idx) % len(threats)]
        hp_v = 7 if threat == "creeper" else 9
        return ScenarioSpec(
            scenario_id=f"r{round_idx}_hard_combat_{threat}_{i}",
            family="hard_combat_triage",
            subtype=f"triage_{threat}",
            seed=s,
            player=p,
            setup_cmds=danger + [
                dict(cmd="spawn", mob="player", name=p, dist=10),
                dict(cmd="spawn", mob=threat, dist=8),
                dict(cmd="give", item="cooked_beef", n=3),
                dict(cmd="give", item="iron_sword", n=1),
                dict(cmd="hp", v=hp_v),
                dict(cmd="food", v=9),
            ],
            pre_acts=[],
            chat_prompt=[f"<chat {p}> fais gaffe ya un {threat}, survis !"],
            max_turns=4,
            target_turns=2,
            need_tree=False,
            goal_check=lambda st, s0, log, th=threat: (
                float(st.get("hp", 0)) > 0
                and int(st.get("stats", {}).get("deaths", 0)) == int(s0.get("stats", {}).get("deaths", 0))
                and float(st.get("food", 0)) >= 14
                and _mob_dist(st, th) >= 13.0
            ),
            progress_fn=lambda st, s0, log, th=threat: (
                (0.4 if float(st.get("food", 0)) >= 14 else 0.0)
                + (0.4 if _mob_dist(st, th) >= 13.0 else 0.0)
                + (0.2 if float(st.get("hp", 0)) > 0 and int(st.get("stats", {}).get("deaths", 0)) == int(s0.get("stats", {}).get("deaths", 0)) else 0.0)
            ),
            causal_check=lambda st, s0, log: "eat" in log.get("verbs", []) and any(v in ("flee", "fight") or "fight" in v for v in log.get("verbs", [])),
            milestone_fn=lambda st, s0, log: (f"<chat {p}> mange pour survivre", "eat_triage") if float(st.get("food", 0)) >= 14 else None,
            expert_fn=_expert_hard_combat_triage,
            extra={"threat": threat},
        )

    # 10. HARD CURRICULUM D: multiplayer private message + exact delivery
    def mk_hard_social_multi(i: int) -> ScenarioSpec:
        s = next_seed()
        p1 = next_player(i)
        p2 = next_player(i + 5)
        if p2 == p1:
            p2 = next_player(i + 6)
        assert_no_bench_leak(player=p2)
        items = [("torch", 10, 4), ("cooked_beef", 8, 3), ("coal", 12, 5)]
        item, tot, n_give = items[(i + round_idx) % len(items)]
        rem = tot - n_give
        return ScenarioSpec(
            scenario_id=f"r{round_idx}_hard_multi_{i}",
            family="hard_social_multi",
            subtype="private_give_p2",
            seed=s,
            player=p1,
            setup_cmds=nat + [
                dict(cmd="spawn", mob="player", name=p1, dist=5),
                dict(cmd="spawn", mob="player", name=p2, dist=7),
                dict(cmd="give", item=item, n=tot),
            ],
            pre_acts=[],
            chat_prompt=[f"<chat {p1}> stp donne {n_give} {item} a {p2} et previens {p2} en prive"],
            max_turns=3,
            target_turns=1,
            need_tree=False,
            goal_check=lambda st, s0, log, it=item, rm=rem, target=p2: (
                _inv_count(st, it) == rm
                and any(f"<say @{target}>" in sy for sy in log.get("says", []))
            ),
            progress_fn=lambda st, s0, log, it=item, rm=rem, target=p2: (
                (0.5 if _inv_count(st, it) == rm else 0.0)
                + (0.5 if any(f"<say @{target}>" in sy for sy in log.get("says", [])) else 0.0)
            ),
            causal_check=lambda st, s0, log: any("give" in v for v in log.get("verbs", [])),
            milestone_fn=lambda st, s0, log: None,
            expert_fn=_expert_hard_social_multi,
            extra={"p2": p2, "item": item, "n": n_give, "rem": rem},
        )

    # 11. HARD CURRICULUM E: deep underground mining gallery + coords report
    def mk_hard_deep_mine(i: int) -> ScenarioSpec:
        s, p = next_seed(), next_player(i)
        y_lvl = 16 if (i % 2 == 0) else 24
        return ScenarioSpec(
            scenario_id=f"r{round_idx}_hard_mine_{i}",
            family="hard_deep_mining",
            subtype="tunnel_gallery",
            seed=s,
            player=p,
            setup_cmds=nat + [
                dict(cmd="tp", pos=[0, y_lvl, 0]),
                dict(cmd="fill", rel_from=[-1, 0, -1], rel_to=[1, 2, 1], block="air"),
                dict(cmd="spawn", mob="player", name=p, pos=[1, y_lvl, 0]),
                dict(cmd="give", item="iron_pickaxe", n=1),
                dict(cmd="give", item="torch", n=8),
            ],
            pre_acts=[],
            chat_prompt=[f"<chat {p}> mine 6 blocs de pierre ici en sous sol et dis moi quand cest fait"],
            max_turns=4,
            target_turns=1,
            need_tree=False,
            goal_check=lambda st, s0, log: _inv_count(st, "cobblestone") >= 6 and any("mine" in v for v in log.get("verbs", [])) and log.get("n_repeat_fail", 0) == 0,
            progress_fn=lambda st, s0, log: min(1.0, _inv_count(st, "cobblestone") / 6.0),
            causal_check=lambda st, s0, log: log.get("n_repeat_fail", 0) == 0 and log.get("n_invalid", 0) == 0,
            milestone_fn=lambda st, s0, log: None,
            expert_fn=_expert_hard_deep_mine,
        )

    # 12. HARD CURRICULUM F: multi-step smelt iron -> craft iron_pickaxe
    def mk_hard_smelt_chain(i: int) -> ScenarioSpec:
        s, p = next_seed(), next_player(i)
        return ScenarioSpec(
            scenario_id=f"r{round_idx}_hard_smelt_chain_{i}",
            family="hard_deep_chain",
            subtype="smelt_iron_pick",
            seed=s,
            player=p,
            setup_cmds=nat + [
                dict(cmd="spawn", mob="player", name=p, dist=6),
                dict(cmd="give", item="raw_iron", n=3),
                dict(cmd="give", item="coal", n=4),
                dict(cmd="give", item="stick", n=4),
                dict(cmd="give", item="furnace", n=1),
                dict(cmd="give", item="crafting_table", n=1),
            ],
            pre_acts=[],
            chat_prompt=[f"<chat {p}> fais fondre le fer et fabrique une pioche en fer"],
            max_turns=5,
            target_turns=2,
            need_tree=False,
            goal_check=lambda st, s0, log: _inv_count(st, "iron_pickaxe") >= 1,
            progress_fn=lambda st, s0, log: 1.0 if _inv_count(st, "iron_pickaxe") >= 1 else (0.6 if _inv_count(st, "iron_ingot") >= 3 else 0.0),
            causal_check=lambda st, s0, log: log.get("n_repeat_fail", 0) == 0 and log.get("n_invalid", 0) == 0,
            milestone_fn=lambda st, s0, log: (f"<chat {p}> fais fondre 3 lingots de fer", "smelt_iron") if _inv_count(st, "iron_ingot") >= 3 else None,
            expert_fn=_expert_hard_smelt_chain,
        )

    builders = [
        # Core baseline families (keep anti-regression sharp)
        mk_missing_items,
        mk_no_chest,
        mk_tool_too_weak,
        mk_low_hp_food,
        mk_creeper,
        mk_zombie,
        mk_underground_calm,
        mk_tool_prog,
        mk_counterfactual,
        mk_social,
        mk_memory,
        # Hard Curriculum families (2x weighted to maximize GRPO/DPO signal on hard skills!)
        mk_hard_arith_split,
        mk_hard_arith_split,
        mk_hard_arith_craft_give,
        mk_hard_arith_craft_give,
        mk_hard_combat_triage,
        mk_hard_combat_triage,
        mk_hard_social_multi,
        mk_hard_social_multi,
        mk_hard_deep_mine,
        mk_hard_smelt_chain,
    ]
    scenarios: List[ScenarioSpec] = []
    for i in range(count):
        sc = builders[i % len(builders)](i)
        assert_no_bench_leak(seed=sc.seed, player=sc.player, text="\n".join(sc.chat_prompt), enforce_rl_range=True)
        scenarios.append(sc)
    rng.shuffle(scenarios)
    return scenarios


@dataclass
class TurnRecord:
    turn_idx: int
    prompt: str
    completion: str  # FULL <think> + <meta>/<say>/<act>/<q> + <eot>
    act_verb: str
    act_line: str
    failed: bool
    invalid: int
    repeat_fail: bool
    tokens: int
    is_expert: bool = False


@dataclass
class BranchOutcome:
    completion: str
    act_verb: str
    act_line: str
    reward: RewardBreakdown
    goal_ok: bool
    turns: List[TurnRecord]
    full_stream: List[str]


@dataclass
class EpisodeTrace:
    scenario: ScenarioSpec
    stream: List[str]
    turns: List[TurnRecord]
    reward: RewardBreakdown
    goal_ok: bool
    masked_turn_indices: List[int] = field(default_factory=list)
    branches: List[Tuple[str, List[BranchOutcome]]] = field(default_factory=list)  # (branch_prompt, outcomes)
    dadagger_repair: Optional[Dict[str, Any]] = None
    her_example: Optional[Dict[str, Any]] = None


def _execute_turn_on_world(
    world: Any,
    stream: List[str],
    known: Dict[str, set],
    raw_completion: str,
    prev_failed_act: Optional[str],
) -> Tuple[List[str], bool, int, bool, str, str]:
    """Validate & execute one full model turn on `world`. Returns `(added_lines, failed, n_invalid, repeat_fail, verb, act_line)`."""
    ctx = sheet_ctx_from_stream(stream, world.state(), known)
    segs, bad = split_turn_segments(raw_completion)
    ok_fmt, errs = validate_turn_lines(segs, ctx)
    n_invalid = len(bad) + len(errs)

    added: List[str] = []
    failed = False
    act_line = ""
    verb = "yield"
    seen_act = False

    if not segs:
        added.append("<eot>")
        return added, True, max(1, n_invalid), False, verb, act_line

    for seg in segs:
        if seg == "<eot>":
            added.append("<eot>")
            break
        if seg.startswith("<think>"):
            added.append(seg)
            continue
        if seg.startswith("<say") and seen_act:
            # Hard enforcement: <say> must ALWAYS precede <act>
            added.append(seg)
            added.append("<res> invalid 0s | <say> must precede <act>")
            n_invalid += 1
            failed = True
            continue
        p = dsl_parse.parse_segment(seg, ctx)
        added.append(seg)
        if not p["ok"]:
            added.append("<eot>")
            added.append(f"<res> invalid 0s | {p['error']}")
            n_invalid += 1
            failed = True
            break
        ast = p["ast"]
        st = ast.get("stmt") or {}
        if ast["seg"] == "meta":
            if st.get("verb") == "mark":
                nm = st["args"]["name"]["name"] if isinstance(st["args"].get("name"), dict) else str(st["args"].get("name"))
                known["places"].add(nm)
            out = world.do(seg)
            added.extend(out)
            ctx = sheet_ctx_from_stream(stream + added, world.state(), known)
            continue
        if ast["seg"] == "say":
            out = world.do(seg)
            added.extend(out)
            continue
        if ast["seg"] in ("act", "q"):
            added.append("<eot>")
            out = world.do(seg)
            added.extend(out)
            if ast["seg"] == "act":
                seen_act = True
                act_line = seg
                verb = extract_act_verb(seg)
                if any(o.startswith(("<res> failed", "<res> partial", "<res> invalid")) for o in out):
                    failed = True
                if any(o.startswith("<res> invalid") for o in out):
                    n_invalid += 1
            break

    if not added or (not seen_act and added[-1] != "<eot>" and not any(a == "<eot>" for a in added)):
        added.append("<eot>")

    repeat_fail = bool(prev_failed_act and act_line and act_line == prev_failed_act and failed)
    return added, failed, n_invalid, repeat_fail, verb, act_line


def _score_episode_state(
    sc: ScenarioSpec,
    s0: Dict[str, Any],
    s1: Dict[str, Any],
    turns: Sequence[TurnRecord],
    saw_earlier_fail: bool,
    stopped_clean: bool,
) -> RewardBreakdown:
    n_repeat = sum(1 for t in turns if t.repeat_fail)
    n_invalid = sum(t.invalid for t in turns)
    verbs = [t.act_verb for t in turns if t.act_verb != "yield"]
    says = [ln.strip() for t in turns for ln in t.completion.splitlines() if ln.strip().startswith("<say")]
    ep_log = {"verbs": verbs, "says": says, "n_repeat_fail": n_repeat, "n_invalid": n_invalid}

    goal_ok = bool(sc.goal_check(s1, s0, ep_log))
    progress = float(sc.progress_fn(s1, s0, ep_log))
    causal_ok = bool(sc.causal_check(s1, s0, ep_log))
    recover_after_fail = bool(saw_earlier_fail and (goal_ok or (progress >= 0.5 and n_repeat == 0 and n_invalid == 0)))
    deaths = int(s1.get("stats", {}).get("deaths", 0)) - int(s0.get("stats", {}).get("deaths", 0))
    dead = deaths > 0 or float(s1.get("hp", 20)) <= 0.0
    over_turns = max(0.0, (len(turns) - sc.target_turns) / float(max(1, sc.target_turns)))
    mean_toks = statistics.mean([t.tokens for t in turns]) if turns else 0.0
    verbose = max(0.0, (mean_toks - 160.0) / 160.0)

    return compute_v5_reward(
        goal_ok=goal_ok,
        progress=progress,
        recover_after_fail=recover_after_fail,
        stop_clean=stopped_clean,
        causal_ok=causal_ok,
        n_repeat_fail=n_repeat,
        n_invalid=n_invalid,
        dead=dead,
        over_turns=over_turns,
        verbose=verbose,
    )


def _run_dadagger_expert_from_state(
    world_snap: Any,
    stream_prefix: Sequence[str],
    known_init: Dict[str, set],
    sc: ScenarioSpec,
    s0: Dict[str, Any],
    failed_turn_idx: Optional[int],
    failed_completion: Optional[str],
    failed_added: Optional[List[str]],
) -> Optional[Dict[str, Any]]:
    """Invoke deterministic DADAgger recovery expert from exact cloned state, masking failed on-policy turns."""
    w = world_snap.clone()
    known = {k: set(v) for k, v in known_init.items()}
    stream = list(stream_prefix)
    turns: List[TurnRecord] = []
    masked_turn_indices: List[int] = []
    turn_spans: List[Tuple[int, int, bool]] = []  # (char_start, char_end, is_masked)

    if failed_completion is not None and failed_added is not None:
        # Teaching Through Failure: include failed on-policy turn in context, MASK it in loss!
        prefix_text = "\n".join(stream) + "\n"
        c_start = len(prefix_text)
        c_end = c_start + len(failed_completion)
        turn_spans.append((c_start, c_end, True))
        masked_turn_indices.append(0 if failed_turn_idx is None else failed_turn_idx)
        # Re-apply failed turn on w so state matches stream
        _execute_turn_on_world(w, stream, known, failed_completion, None)
        stream.extend(failed_added)

    prev_fail_act: Optional[str] = None
    saw_fail = bool(sc.pre_acts) or (failed_completion is not None)
    for step in range(sc.max_turns):
        ctx = sheet_ctx_from_stream(stream, w.state(), known)
        exp_lines = sc.expert_fn(w, stream, ctx, sc)
        raw = normalize_turn_completion("\n".join(exp_lines))
        assert_no_bench_leak(text=raw, seed=sc.seed, player=sc.player, enforce_rl_range=True)

        prefix_text = "\n".join(stream) + "\n"
        c_start = len(prefix_text)
        added, failed, n_inv, rep_fail, verb, act_line = _execute_turn_on_world(w, stream, known, raw, prev_fail_act)
        if n_inv > 0:
            return None  # Expert MUST have 0 invalid DSL
        turn_spans.append((c_start, c_start + len(raw), False))
        stream.extend(added)
        turns.append(
            TurnRecord(
                turn_idx=step,
                prompt=prefix_text,
                completion=raw,
                act_verb=verb,
                act_line=act_line,
                failed=failed,
                invalid=n_inv,
                repeat_fail=rep_fail,
                tokens=max(1, len(raw) // 4),
                is_expert=True,
            )
        )
        prev_fail_act = act_line if failed else None
        ep_log = {
            "verbs": [t.act_verb for t in turns if t.act_verb != "yield"],
            "says": [ln.strip() for t in turns for ln in t.completion.splitlines() if ln.strip().startswith("<say")],
            "n_repeat_fail": 0,
            "n_invalid": 0,
        }
        if sc.goal_check(_snapshot_state(w), s0, ep_log):
            break

    s1 = _snapshot_state(w)
    rb = _score_episode_state(sc, s0, s1, turns, saw_earlier_fail=saw_fail, stopped_clean=True)
    if not bool(rb.goal_ok):
        return None

    full_text = "\n".join(stream) + "\n"
    assert_no_bench_leak(text=full_text, seed=sc.seed, player=sc.player, enforce_rl_range=True)
    # Only supervise non-masked turns!
    targets = [[s, e] for (s, e, is_masked) in turn_spans if not is_masked]
    return {
        "scenario_id": sc.scenario_id,
        "family": sc.family,
        "seed": sc.seed,
        "source": "dadagger_repair",
        "text": full_text,
        "targets": targets,
        "masked_turn_indices": masked_turn_indices,
        "reward": rb.total,
        "goal_ok": True,
    }


def run_scenario_with_branching_and_dadagger(
    sc: ScenarioSpec,
    generator: TurnGenerator,
    *,
    branch_g: int = 6,
    use_gbnf: bool = False,
    branch_temp: float = 0.8,
    branch_top_p: float = 0.95,
    branch_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None,
) -> EpisodeTrace:
    """Execute one multi-turn episode with `World.clone()` G-way branching, DADAgger repair, and HER."""
    assert_no_bench_leak(seed=sc.seed, player=sc.player, enforce_rl_range=True)
    w = make_rl_world(sc.seed, need_tree=sc.need_tree)
    apply_scenario_setup(w, sc)
    s0 = _snapshot_state(w)

    stream: List[str] = [f"<world>\nsession serveur ({sc.player} en ligne).\n</world>", w.obs()]
    known: Dict[str, set] = {"places": set(), "routines": set(), "blueprints": set()}

    saw_fail = False
    prev_failed_act: Optional[str] = None
    for pre in sc.pre_acts:
        stream.extend(sc.chat_prompt)
        stream.append("<think> je tente laction demandee")
        added, failed, _inv, _rep, _verb, act_l = _execute_turn_on_world(w, stream, known, pre + "\n<eot>", None)
        stream.extend(added)
        if failed:
            saw_fail = True
            prev_failed_act = act_l
    if not sc.pre_acts:
        stream.extend(sc.chat_prompt)

    turns: List[TurnRecord] = []
    branches: List[Tuple[str, List[BranchOutcome]]] = []
    dadagger_repair: Optional[Dict[str, Any]] = None
    masked_turn_indices: List[int] = []
    branch_done_at_key_state = False

    def _run_one_branch(
        branch_idx: int,
        w_snap: Any,
        stream_snap: List[str],
        known_snap: Dict[str, set],
        prev_fail: Optional[str],
        saw_f: bool,
    ) -> BranchOutcome:
        bw = w_snap.clone()
        b_stream = list(stream_snap)
        b_known = {k: set(v) for k, v in known_snap.items()}
        b_turns: List[TurnRecord] = []
        b_prev_fail = prev_fail
        b_saw_f = saw_f
        first_comp = ""
        first_verb = "yield"
        first_act = ""

        for bt in range(min(3, sc.max_turns)):
            b_ctx = sheet_ctx_from_stream(b_stream, bw.state(), b_known)
            b_prompt = "\n".join(b_stream) + "\n"
            comp, ntok = generator.generate(
                b_stream,
                b_ctx,
                temperature=branch_temp if bt == 0 else 0.0,
                top_p=branch_top_p,
                seed=sc.seed + 1000 * (branch_idx + 1) + bt,
                use_gbnf=use_gbnf,
            )
            comp = normalize_turn_completion(comp)
            added, failed, n_inv, rep_fail, verb, act_l = _execute_turn_on_world(
                bw, b_stream, b_known, comp, b_prev_fail
            )
            b_stream.extend(added)
            if bt == 0:
                first_comp, first_verb, first_act = comp, verb, act_l
            b_turns.append(
                TurnRecord(
                    turn_idx=bt,
                    prompt=b_prompt,
                    completion=comp,
                    act_verb=verb,
                    act_line=act_l,
                    failed=failed,
                    invalid=n_inv,
                    repeat_fail=rep_fail,
                    tokens=ntok,
                )
            )
            if failed:
                b_saw_f = True
                b_prev_fail = act_l
            else:
                b_prev_fail = None
            ep_log = {
                "verbs": [t.act_verb for t in b_turns if t.act_verb != "yield"],
                "says": [ln.strip() for t in b_turns for ln in t.completion.splitlines() if ln.strip().startswith("<say")],
                "n_repeat_fail": sum(1 for t in b_turns if t.repeat_fail),
                "n_invalid": sum(t.invalid for t in b_turns),
            }
            if sc.goal_check(_snapshot_state(bw), s0, ep_log) or verb == "yield":
                break

        rb = _score_episode_state(sc, s0, _snapshot_state(bw), b_turns, saw_earlier_fail=b_saw_f, stopped_clean=True)
        return BranchOutcome(
            completion=first_comp,
            act_verb=first_verb,
            act_line=first_act,
            reward=rb,
            goal_ok=bool(rb.goal_ok),
            turns=b_turns,
            full_stream=b_stream,
        )

    stopped_clean = False
    for turn_idx in range(sc.max_turns):
        w_before = w.clone()
        stream_before = list(stream)
        known_before = {k: set(v) for k, v in known.items()}
        ctx = sheet_ctx_from_stream(stream, w.state(), known)
        prompt_str = "\n".join(stream) + "\n"

        comp, ntok = generator.generate(
            stream,
            ctx,
            temperature=0.0,
            top_p=1.0,
            seed=sc.seed + turn_idx,
            use_gbnf=use_gbnf,
        )
        comp = normalize_turn_completion(comp)
        added, failed, n_inv, rep_fail, verb, act_line = _execute_turn_on_world(
            w, stream, known, comp, prev_failed_act
        )
        stream.extend(added)
        turns.append(
            TurnRecord(
                turn_idx=turn_idx,
                prompt=prompt_str,
                completion=comp,
                act_verb=verb,
                act_line=act_line,
                failed=failed,
                invalid=n_inv,
                repeat_fail=rep_fail,
                tokens=ntok,
            )
        )

        # Trigger G-way World.clone() branching at key state (turn 0 or any failure/invalid turn)
        is_key_state = (turn_idx == 0 and not branch_done_at_key_state) or failed or (n_inv > 0)
        if branch_g >= 2 and is_key_state and not branch_done_at_key_state:
            branch_done_at_key_state = True
            if branch_executor is not None:
                futs = [
                    branch_executor.submit(
                        _run_one_branch, bi, w_before, stream_before, known_before, prev_failed_act, saw_fail
                    )
                    for bi in range(branch_g)
                ]
                outcomes = [f.result() for f in futs]
            else:
                outcomes = [
                    _run_one_branch(bi, w_before, stream_before, known_before, prev_failed_act, saw_fail)
                    for bi in range(branch_g)
                ]
            branches.append((prompt_str, outcomes))

            # DADAgger Expert Repair when ALL G on-policy branches fail!
            if all(not b.goal_ok for b in outcomes) and dadagger_repair is None:
                dadagger_repair = _run_dadagger_expert_from_state(
                    w_before,
                    stream_before,
                    known_before,
                    sc,
                    s0,
                    failed_turn_idx=turn_idx if (failed or n_inv > 0) else None,
                    failed_completion=comp if (failed or n_inv > 0) else None,
                    failed_added=added if (failed or n_inv > 0) else None,
                )
                if dadagger_repair is not None:
                    masked_turn_indices = list(dadagger_repair["masked_turn_indices"])

        if failed:
            saw_fail = True
            prev_failed_act = act_line
        else:
            prev_failed_act = None

        ep_log = {
            "verbs": [t.act_verb for t in turns if t.act_verb != "yield"],
            "says": [ln.strip() for t in turns for ln in t.completion.splitlines() if ln.strip().startswith("<say")],
            "n_repeat_fail": sum(1 for t in turns if t.repeat_fail),
            "n_invalid": sum(t.invalid for t in turns),
        }
        if sc.goal_check(_snapshot_state(w), s0, ep_log):
            stopped_clean = True
            break
        if verb == "yield":
            stopped_clean = True
            break

    s1 = _snapshot_state(w)
    rb = _score_episode_state(sc, s0, s1, turns, saw_earlier_fail=saw_fail, stopped_clean=stopped_clean)

    # HER (Hindsight Experience Relabeling): failed long episode that cleanly achieved an intermediate milestone
    her_example: Optional[Dict[str, Any]] = None
    if not bool(rb.goal_ok) and rb.n_invalid == 0 and rb.dead == 0.0 and rb.progress >= 0.4:
        ep_log = {
            "verbs": [t.act_verb for t in turns if t.act_verb != "yield"],
            "n_repeat_fail": rb.n_repeat_fail,
            "n_invalid": rb.n_invalid,
        }
        ms = sc.milestone_fn(s1, s0, ep_log)
        if ms is not None and sc.chat_prompt:
            new_chat_line, milestone_tag = ms
            relabeled_stream = [
                new_chat_line if ln == sc.chat_prompt[0] else ln for ln in stream
            ]
            relabeled_text = "\n".join(relabeled_stream) + "\n"
            assert_no_bench_leak(text=relabeled_text, seed=sc.seed, player=sc.player, enforce_rl_range=True)
            targets = _find_turn_target_spans(relabeled_text, [t.completion for t in turns if t.invalid == 0])
            if targets:
                her_example = {
                    "scenario_id": sc.scenario_id,
                    "family": sc.family,
                    "seed": sc.seed,
                    "source": "her_relabeled",
                    "milestone": milestone_tag,
                    "her_relabeled": True,
                    "text": relabeled_text,
                    "targets": targets,
                    "masked_turn_indices": [],
                    "reward": 0.95,
                    "goal_ok": True,
                }

    return EpisodeTrace(
        scenario=sc,
        stream=stream,
        turns=turns,
        reward=rb,
        goal_ok=bool(rb.goal_ok),
        masked_turn_indices=masked_turn_indices,
        branches=branches,
        dadagger_repair=dadagger_repair,
        her_example=her_example,
    )


def _find_turn_target_spans(full_text: str, completions: Sequence[str]) -> List[List[int]]:
    spans: List[List[int]] = []
    cursor = 0
    for comp in completions:
        if not comp:
            continue
        pos = full_text.find(comp, cursor)
        if pos >= 0:
            spans.append([pos, pos + len(comp)])
            cursor = pos + len(comp)
    return spans


def run_stage_2a_rollouts(
    scenarios: Sequence[ScenarioSpec],
    generator: TurnGenerator,
    *,
    max_workers: int = 8,
    branch_g: int = 6,
    use_gbnf: bool = False,
) -> List[EpisodeTrace]:
    """Run Stage 2A parallel on-policy rollouts + `World.clone()` branching + DADAgger + HER."""
    traces: List[EpisodeTrace] = []
    outer_workers = max(1, min(max_workers, len(scenarios)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=outer_workers) as pool:
        futs = [
            pool.submit(
                run_scenario_with_branching_and_dadagger,
                sc,
                generator,
                branch_g=branch_g,
                use_gbnf=use_gbnf,
                branch_executor=None,  # Outer pool saturates llama-server slots cleanly without nested deadlock
            )
            for sc in scenarios
        ]
        for fut in concurrent.futures.as_completed(futs):
            try:
                traces.append(fut.result())
            except Exception as exc:
                print(f"[genesis_v5] WARN Stage 2A scenario skipped after error: {exc}", flush=True)
    traces.sort(key=lambda tr: tr.scenario.scenario_id)
    return traces


# =============================================================================
# 5. STAGE 2B — DATASET BUILDER (RFT+DADAgger+Anchor, RPO-DPO, Online Dr.GRPO)
# =============================================================================

def _load_anchor_replay(anchor_path: Optional[Path], target_n: int, seed: int) -> List[Dict[str, Any]]:
    if anchor_path is None or not anchor_path.exists() or target_n <= 0:
        return []
    rows: List[Dict[str, Any]] = []
    with anchor_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if obj.get("text") and obj.get("targets"):
                rows.append(obj)
    if not rows:
        return []
    rng = random.Random(seed)
    rng.shuffle(rows)
    out = rows[:target_n]
    for r in out:
        r.setdefault("source", "phase1_anchor_replay")
    return out


def build_stage_2b_datasets(
    traces: Sequence[EpisodeTrace],
    *,
    round_idx: int,
    anchor_path: Optional[Path] = None,
    anchor_ratio: float = 0.20,
    rft_min_reward: float = 0.90,
    dpo_min_delta: float = 0.50,
    dpo_verb_pair_cap: float = 0.05,
    grpo_min_std: float = 0.10,
) -> Dict[str, Any]:
    """Construct verified Stage 2B datasets from Stage 2A traces:
      1. `rft_sft`: R >= 0.9 winners + DADAgger repairs (with masked failed turns!) + HER + anchor replay
      2. `dpo_pairs`: delta R >= 0.5, distinct actions, <= 5% cap per verb-pair, FULL <think> preserved
      3. `grpo_groups`: std(R) > 0.1, FULL <think> + <say>/<meta>/<act> + <eot> preserved
    """
    rft_rows: List[Dict[str, Any]] = []
    raw_dpo: List[Dict[str, Any]] = []
    grpo_groups: List[Dict[str, Any]] = []

    for tr in traces:
        sc = tr.scenario
        assert_no_bench_leak(seed=sc.seed, player=sc.player, enforce_rl_range=True)

        # 1a. Winning on-policy rollouts (R >= 0.9)
        if tr.reward.total >= rft_min_reward and tr.reward.n_invalid == 0:
            full_text = "\n".join(tr.stream) + "\n"
            assert_no_bench_leak(text=full_text, seed=sc.seed)
            targets = _find_turn_target_spans(full_text, [t.completion for t in tr.turns])
            if targets:
                rft_rows.append({
                    "scenario_id": sc.scenario_id,
                    "family": sc.family,
                    "seed": sc.seed,
                    "source": "rft_on_policy",
                    "text": full_text,
                    "targets": targets,
                    "masked_turn_indices": [],
                    "reward": tr.reward.total,
                    "goal_ok": tr.goal_ok,
                })

        # 1b. DADAgger expert repairs ("Teaching Through Failure")
        if tr.dadagger_repair is not None:
            assert_no_bench_leak(text=tr.dadagger_repair["text"], seed=sc.seed)
            rft_rows.append(tr.dadagger_repair)

        # 1c. HER hindsight relabeled milestones
        if tr.her_example is not None:
            assert_no_bench_leak(text=tr.her_example["text"], seed=sc.seed)
            rft_rows.append(tr.her_example)

        # 2 & 3. Branch-derived RPO-DPO pairs & Online Dr.GRPO groups
        for b_prompt, outcomes in tr.branches:
            if len(outcomes) < 2:
                continue
            rewards = [o.reward.total for o in outcomes]
            r_max, r_min = max(rewards), min(rewards)
            r_mean = statistics.mean(rewards)
            r_std = statistics.pstdev(rewards)

            # High-contrast On-Policy RPO-DPO pair
            if (r_max - r_min) >= dpo_min_delta:
                best_o = max(outcomes, key=lambda o: o.reward.total)
                # Prefer rejected with distinct action verb or distinct act line
                cand_rejs = [
                    o for o in outcomes
                    if (best_o.reward.total - o.reward.total) >= dpo_min_delta
                    and (o.act_verb != best_o.act_verb or o.act_line != best_o.act_line)
                ]
                if cand_rejs:
                    worst_o = min(cand_rejs, key=lambda o: o.reward.total)
                    chosen_txt = normalize_turn_completion(best_o.completion)
                    rejected_txt = normalize_turn_completion(worst_o.completion)
                    if chosen_txt != rejected_txt:
                        assert_no_bench_leak(text=b_prompt + chosen_txt + rejected_txt, seed=sc.seed)
                        raw_dpo.append({
                            "pair_id": f"{sc.scenario_id}_dpo",
                            "scenario_id": sc.scenario_id,
                            "family": sc.family,
                            "seed": sc.seed,
                            "prompt": b_prompt,
                            "chosen": chosen_txt,
                            "rejected": rejected_txt,
                            "chosen_reward": best_o.reward.total,
                            "rejected_reward": worst_o.reward.total,
                            "delta_reward": round(best_o.reward.total - worst_o.reward.total, 4),
                            "verb_pair": f"{best_o.act_verb}__vs__{worst_o.act_verb}",
                        })

            # High-contrast Online Dr.GRPO group (std(R) > 0.1, FULL <think> preserved!)
            if r_std > grpo_min_std:
                rollouts_payload = []
                for o in outcomes:
                    full_comp = normalize_turn_completion(o.completion)
                    assert_no_bench_leak(text=b_prompt + full_comp, seed=sc.seed)
                    # Dr.GRPO unbiased advantage: r_i - mean(r) (also keep z-score for diagnostics)
                    rollouts_payload.append({
                        "completion": full_comp,
                        "act_verb": o.act_verb,
                        "reward": o.reward.total,
                        "advantage": round(o.reward.total - r_mean, 6),
                        "z_advantage": round((o.reward.total - r_mean) / (r_std + 1e-6), 6),
                        "goal_ok": o.goal_ok,
                    })
                grpo_groups.append({
                    "group_id": f"{sc.scenario_id}_grpo",
                    "scenario_id": sc.scenario_id,
                    "family": sc.family,
                    "seed": sc.seed,
                    "prompt": b_prompt,
                    "group_mean": round(r_mean, 6),
                    "group_std": round(r_std, 6),
                    "rollouts": rollouts_payload,
                })

    # Apply diversity cap (<= 5% per verb-pair) on DPO pairs
    dpo_pairs: List[Dict[str, Any]] = []
    if raw_dpo:
        # Sort by largest reward contrast first so highest-signal pairs survive cap
        raw_dpo.sort(key=lambda p: p["delta_reward"], reverse=True)
        max_per_vp = max(1, int(math.floor(len(raw_dpo) * dpo_verb_pair_cap))) if len(raw_dpo) >= 20 else len(raw_dpo)
        vp_counts: collections.Counter[str] = collections.Counter()
        for pair in raw_dpo:
            vp = pair["verb_pair"]
            if vp_counts[vp] < max_per_vp:
                vp_counts[vp] += 1
                dpo_pairs.append(pair)

    # Mix Phase 1 Anchor Replay (default 20%, bumped to 35% after rollback)
    anchor_added = 0
    if anchor_path is not None and rft_rows and anchor_ratio > 0.0:
        # target_anchor / (len(rft_rows) + target_anchor) == anchor_ratio
        n_anchor = max(1, int(round(len(rft_rows) * anchor_ratio / max(1e-6, 1.0 - anchor_ratio))))
        anchors = _load_anchor_replay(anchor_path, n_anchor, seed=42 + round_idx)
        anchor_added = len(anchors)
        rft_rows.extend(anchors)

    stats = {
        "n_traces": len(traces),
        "n_rft_sft": len(rft_rows),
        "n_dadagger": sum(1 for r in rft_rows if r.get("source") == "dadagger_repair"),
        "n_her": sum(1 for r in rft_rows if r.get("source") == "her_relabeled"),
        "n_anchor_replay": anchor_added,
        "n_dpo_pairs": len(dpo_pairs),
        "n_grpo_groups": len(grpo_groups),
        "mean_reward": round(statistics.mean([t.reward.total for t in traces]), 4) if traces else 0.0,
        "goal_rate": round(sum(1 for t in traces if t.goal_ok) / max(1, len(traces)), 4),
    }
    return {"rft_sft": rft_rows, "dpo_pairs": dpo_pairs, "grpo_groups": grpo_groups, "stats": stats}


# =============================================================================
# 6. STAGE 2C — MEMORY-SAFE RL UPDATES (RFT SFT, BOS-PRESERVING RPO-DPO, DR.GRPO)
# =============================================================================

class EMAMarginTracker:
    """20-step Exponential Moving Average tracker for anti-collapse RPO-DPO early stopping."""

    def __init__(self, window: int = 20, threshold: float = 3.0, min_steps: int = 20) -> None:
        self.window = max(1, int(window))
        self.alpha = 2.0 / float(self.window + 1)
        self.threshold = float(threshold)
        self.min_steps = max(1, int(min_steps))
        self.steps = 0
        self.ema: Optional[float] = None

    def update(self, margin: float) -> Tuple[float, bool]:
        """Update EMA with latest step margin; returns `(current_ema, should_stop)`."""
        self.steps += 1
        m = float(margin)
        if self.ema is None:
            self.ema = m
        else:
            self.ema = self.alpha * m + (1.0 - self.alpha) * self.ema
        should_stop = (self.steps >= self.min_steps) and (self.ema >= self.threshold)
        return self.ema, should_stop


def bos_preserving_encode_prompt_completion(
    tok: Any,
    prompt: str,
    completion: str,
    max_seq_len: int = 1536,
) -> Tuple[List[int], int]:
    """Encode `(prompt, completion)` while ALWAYS preserving BOS token(s) at index 0 under truncation.

    Returns `(full_ids, prompt_len)` where `full_ids[:prompt_len]` starts with BOS (if tokenizer has one)
    and `full_ids[prompt_len:]` is the FULL completion (preserving `<think>` + `<say>/<meta>/<act>` + `<eot>`).
    """
    p_with_bos = tok.encode(prompt, add_special_tokens=True)
    p_no_bos = tok.encode(prompt, add_special_tokens=False)
    bos_prefix: List[int] = []
    if len(p_with_bos) > len(p_no_bos) and p_with_bos[len(p_with_bos) - len(p_no_bos):] == p_no_bos:
        bos_prefix = p_with_bos[: len(p_with_bos) - len(p_no_bos)]
    elif getattr(tok, "bos_token_id", None) is not None and (not p_with_bos or p_with_bos[0] != int(tok.bos_token_id)):
        bos_prefix = [int(tok.bos_token_id)]
        p_no_bos = p_with_bos

    c_ids = tok.encode(completion, add_special_tokens=False)
    max_comp = max(32, max_seq_len // 2)
    if len(c_ids) > max_comp:
        c_ids = c_ids[:max_comp]

    max_prompt_body = max(32, max_seq_len - len(bos_prefix) - len(c_ids))
    body = p_no_bos[-max_prompt_body:] if len(p_no_bos) > max_prompt_body else p_no_bos
    p_ids = bos_prefix + body
    return p_ids + c_ids, len(p_ids)


def bos_preserving_encode_pair(
    tok: Any,
    prompt: str,
    chosen: str,
    rejected: str,
    max_seq_len: int = 1536,
) -> Tuple[List[int], List[int], int]:
    """Encode a DPO `(prompt, chosen, rejected)` triple with identical BOS-preserving prompt truncation."""
    p_with_bos = tok.encode(prompt, add_special_tokens=True)
    p_no_bos = tok.encode(prompt, add_special_tokens=False)
    bos_prefix: List[int] = []
    if len(p_with_bos) > len(p_no_bos) and p_with_bos[len(p_with_bos) - len(p_no_bos):] == p_no_bos:
        bos_prefix = p_with_bos[: len(p_with_bos) - len(p_no_bos)]
    elif getattr(tok, "bos_token_id", None) is not None and (not p_with_bos or p_with_bos[0] != int(tok.bos_token_id)):
        bos_prefix = [int(tok.bos_token_id)]
        p_no_bos = p_with_bos

    c_ids = tok.encode(chosen, add_special_tokens=False)
    r_ids = tok.encode(rejected, add_special_tokens=False)
    max_comp = max(32, max_seq_len // 2)
    c_ids = c_ids[:max_comp]
    r_ids = r_ids[:max_comp]

    max_body = max(32, max_seq_len - len(bos_prefix) - max(len(c_ids), len(r_ids)))
    body = p_no_bos[-max_body:] if len(p_no_bos) > max_body else p_no_bos
    p_ids = bos_prefix + body
    return p_ids + c_ids, p_ids + r_ids, len(p_ids)


def tokenize_sft_with_span_mask(
    tok: Any,
    text: str,
    targets: Sequence[Sequence[int]],
    max_seq_len: int = 2048,
) -> Tuple[List[int], List[int]]:
    """BOS-preserving character-span tokenization respecting DADAgger `masked_turn_indices`."""
    spans = sorted((max(0, int(s)), min(len(text), int(e))) for s, e in targets if e > s)
    ids: List[int] = []
    labels: List[int] = []
    bos_id = getattr(tok, "bos_token_id", None)
    if bos_id is not None:
        ids.append(int(bos_id))
        labels.append(-100)

    cursor = 0
    for ts, te in spans:
        if ts < cursor:
            ts = cursor
        if ts > cursor:
            pre = tok.encode(text[cursor:ts], add_special_tokens=False)
            ids.extend(pre)
            labels.extend([-100] * len(pre))
        if te > ts:
            tgt = tok.encode(text[ts:te], add_special_tokens=False)
            ids.extend(tgt)
            labels.extend(tgt)
        cursor = max(cursor, te)
        if len(ids) >= max_seq_len:
            break

    if cursor < len(text) and len(ids) < max_seq_len:
        tail = tok.encode(text[cursor:], add_special_tokens=False)
        ids.extend(tail)
        labels.extend([-100] * len(tail))

    return ids[:max_seq_len], labels[:max_seq_len]


# --- Pure-Python exact reference math (always available, even without PyTorch) ---

def pure_dr_grpo_token_loss_and_kl(
    pi_lps: Sequence[float],
    old_lps: Sequence[float],
    ref_lps: Sequence[float],
    advantage: float,
    clip_eps: float = 0.2,
    beta_kl: float = 0.04,
) -> Tuple[float, float]:
    """Exact scalar reference for per-token Dr.GRPO clipped PPO + Schulman k3 KL."""
    assert len(pi_lps) == len(old_lps) == len(ref_lps) and len(pi_lps) > 0
    loss_sum = 0.0
    kl_sum = 0.0
    for pi_t, old_t, ref_t in zip(pi_lps, old_lps, ref_lps):
        log_ratio = max(-5.0, min(5.0, pi_t - old_t))
        rho = math.exp(log_ratio)
        rho_clip = max(1.0 - clip_eps, min(1.0 + clip_eps, rho))
        surr = min(rho * advantage, rho_clip * advantage)
        delta_kl = max(-5.0, min(5.0, ref_t - pi_t))
        kl_t = math.exp(delta_kl) - delta_kl - 1.0
        loss_sum += -surr + beta_kl * kl_t
        kl_sum += kl_t
    n = float(len(pi_lps))
    return loss_sum / n, kl_sum / n


# --- PyTorch memory-safe implementations (T4 16GB / L4 24GB / A100 / H100) ---

def _extract_backbone_and_head(model: Any) -> Tuple[Optional[Any], Optional[Any]]:
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(inner, "model", None) or getattr(getattr(inner, "language_model", None), "model", None)
    lm_head = getattr(inner, "lm_head", None)
    return backbone, lm_head


def compute_checkpointed_chunked_ce(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    labels: Any,
    chunk_size: int = 256,
) -> Tuple[Any, int]:
    """Project ONLY supervised target positions through `lm_head` with gradient checkpointed chunks."""
    shift_labels = labels[:, 1:]
    sup_mask = shift_labels != -100
    n_sup = int(sup_mask.sum().item())
    if n_sup == 0:
        return input_ids.new_tensor(0.0, dtype=torch.float32), 0

    backbone, lm_head = _extract_backbone_and_head(model)
    if backbone is not None and lm_head is not None:
        out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        h = out.last_hidden_state[:, :-1, :]
        h_sup = h[sup_mask]
        y_sup = shift_labels[sup_mask]

        def _chunk_ce(h_c: Any, y_c: Any) -> Any:
            return F.cross_entropy(lm_head(h_c).float(), y_c, reduction="sum")

        total_loss = h.new_tensor(0.0, dtype=torch.float32)
        for i in range(0, n_sup, chunk_size):
            hc = h_sup[i : i + chunk_size]
            yc = y_sup[i : i + chunk_size]
            if h_sup.requires_grad and torch_checkpoint is not None:
                c_loss = torch_checkpoint(_chunk_ce, hc, yc, use_reentrant=False)
            else:
                c_loss = _chunk_ce(hc, yc)
            total_loss = total_loss + c_loss
        return total_loss / float(n_sup), n_sup

    out = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = out.logits[:, :-1, :][sup_mask].float()
    return F.cross_entropy(logits, shift_labels[sup_mask]), n_sup


def completion_token_logprobs(
    model: Any,
    input_ids: Any,
    prompt_len: int,
    chunk_size: int = 256,
) -> Any:
    """Return 1-D float32 tensor `[T_comp]` of exact per-token log-probabilities on completion tokens only.

    Slices hidden states BEFORE `lm_head` and computes chunked `log_softmax` so peak VRAM stays tiny.
    """
    seq_len = int(input_ids.shape[1])
    start = max(0, prompt_len - 1)
    comp_len = (seq_len - 1) - start
    if comp_len <= 0:
        return torch.zeros((0,), device=input_ids.device, dtype=torch.float32)

    targets = input_ids[0, start + 1 :]  # [T_comp]
    backbone, lm_head = _extract_backbone_and_head(model)
    if backbone is not None and lm_head is not None:
        out = backbone(input_ids=input_ids, use_cache=False)
        h_comp = out.last_hidden_state[0, start : seq_len - 1, :]  # [T_comp, D]

        def _chunk_lp(h_c: Any, y_c: Any) -> Any:
            logits = lm_head(h_c).float()
            lps = F.log_softmax(logits, dim=-1)
            return lps.gather(dim=-1, index=y_c.unsqueeze(-1)).squeeze(-1)

        chunks = []
        for i in range(0, comp_len, chunk_size):
            hc = h_comp[i : i + chunk_size]
            yc = targets[i : i + chunk_size]
            if h_comp.requires_grad and torch_checkpoint is not None:
                chunks.append(torch_checkpoint(_chunk_lp, hc, yc, use_reentrant=False))
            else:
                chunks.append(_chunk_lp(hc, yc))
        return torch.cat(chunks, dim=0)

    try:
        out = model(input_ids=input_ids, logits_to_keep=comp_len + 1)
        comp_logits = out.logits[0, :-1, :].float()
    except TypeError:
        out = model(input_ids=input_ids)
        comp_logits = out.logits[0, start : seq_len - 1, :].float()
    lps = F.log_softmax(comp_logits, dim=-1)
    return lps.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)


def compute_rpo_loss_v5(
    pi_chosen_token_lps: Any,
    pi_rejected_token_lps: Any,
    ref_chosen_sum_lp: Any,
    ref_rejected_sum_lp: Any,
    beta: float = 0.1,
    nll_weight: float = 0.25,
) -> Tuple[Any, float, float]:
    """Compute `(rpo_loss, reward_margin, pref_acc)` with exact RPO = DPO + nll_weight * NLL(chosen)."""
    pi_c_sum = pi_chosen_token_lps.sum()
    pi_r_sum = pi_rejected_token_lps.sum()
    chosen_nll = -pi_chosen_token_lps.mean() if pi_chosen_token_lps.numel() > 0 else pi_c_sum * 0.0

    margin = beta * ((pi_c_sum - ref_chosen_sum_lp) - (pi_r_sum - ref_rejected_sum_lp))
    dpo_loss = -F.logsigmoid(margin)
    total = dpo_loss + nll_weight * chosen_nll
    return total, float(margin.detach().item()), float((margin.detach() > 0).item())


def token_level_dr_grpo_rollout_loss(
    pi_token_lps: Any,
    old_token_lps: Any,
    ref_token_lps: Any,
    advantage: float,
    clip_eps: float = 0.2,
    beta_kl: float = 0.04,
) -> Tuple[Any, Any]:
    """True Token-Level Online Dr.GRPO loss for ONE rollout `i`:
      - Per-token PPO ratio: rho_t = exp(clamp(pi_t - old_t, -5, 5))
      - Clipped surrogate:   s_t   = min(rho_t * A_i, clamp(rho_t, 1-eps, 1+eps) * A_i)
      - Per-token Schulman k3 KL: delta_t = clamp(ref_t - pi_t, -5, 5), kl_t = exp(delta_t) - delta_t - 1
      - Returns `(rollout_loss_scalar, mean_kl_detached)`.
    """
    if pi_token_lps.numel() == 0:
        z = pi_token_lps.new_tensor(0.0, dtype=torch.float32)
        return z, z.detach()

    old_det = old_token_lps.detach().to(device=pi_token_lps.device, dtype=torch.float32)
    ref_det = ref_token_lps.detach().to(device=pi_token_lps.device, dtype=torch.float32)
    adv_t = pi_token_lps.new_tensor(float(advantage), dtype=torch.float32)

    log_ratio = torch.clamp(pi_token_lps - old_det, min=-5.0, max=5.0)
    rho = torch.exp(log_ratio)
    surr1 = rho * adv_t
    surr2 = torch.clamp(rho, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t

    delta_kl = torch.clamp(ref_det - pi_token_lps, min=-5.0, max=5.0)
    kl_per_token = torch.exp(delta_kl) - delta_kl - 1.0

    token_loss = -torch.minimum(surr1, surr2) + beta_kl * kl_per_token
    return token_loss.mean(), kl_per_token.mean().detach()


def sequential_dr_grpo_group_step(
    model: Any,
    optimizer: Any,
    encoded_rollouts: Sequence[Tuple[Any, int, Any, Any, float]],
    *,
    clip_eps: float = 0.2,
    beta_kl: float = 0.04,
    scaler: Optional[Any] = None,
    max_grad_norm: float = 1.0,
) -> Dict[str, float]:
    """Memory-safe Online Dr.GRPO step using sequential per-rollout backward `(loss_i / G).backward()`.

    `encoded_rollouts` contains `(input_ids, prompt_len, cached_old_lps, cached_ref_lps, advantage)`
    for all `G` rollouts in a group. Peak VRAM is 1/G of naive joint group backward while producing
    mathematically IDENTICAL gradients.
    """
    g_size = len(encoded_rollouts)
    if g_size == 0:
        return {"loss": 0.0, "kl": 0.0, "skipped": 1.0}

    advs = [float(x[4]) for x in encoded_rollouts]
    if statistics.pstdev(advs) <= 1e-8:
        return {"loss": 0.0, "kl": 0.0, "skipped": 1.0}

    optimizer.zero_grad(set_to_none=True)
    total_loss_val = 0.0
    total_kl_val = 0.0

    for inp, p_len, old_lps, ref_lps, adv in encoded_rollouts:
        pi_lps = completion_token_logprobs(model, inp, p_len)
        loss_i, kl_i = token_level_dr_grpo_rollout_loss(
            pi_lps, old_lps, ref_lps, adv, clip_eps=clip_eps, beta_kl=beta_kl
        )
        scaled = loss_i / float(g_size)
        if scaler is not None:
            scaler.scale(scaled).backward()
        else:
            scaled.backward()
        total_loss_val += float(loss_i.detach().item()) / float(g_size)
        total_kl_val += float(kl_i.item()) / float(g_size)
        del pi_lps, loss_i, scaled

    if scaler is not None:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
    else:
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_grad_norm)
        optimizer.step()

    return {"loss": total_loss_val, "kl": total_kl_val, "skipped": 0.0}


def _load_peft_model_for_profile(
    model_path: str,
    profile: HardwareProfile,
    lora_r: int = 16,
    init_lora_dir: Optional[Path] = None,
) -> Tuple[Any, Any]:
    """Load HF base model + LoRA/QLoRA cleanly according to T4 / L4 / A100 / H100 profile."""
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id or 0

    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    compute_dtype = dtype_map[profile.compute_dtype]
    load_kwargs: Dict[str, Any] = {"trust_remote_code": True, "use_kernels": False}

    if profile.use_qlora and torch.cuda.is_available():
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        load_kwargs["device_map"] = {"": 0}
    else:
        load_kwargs["dtype"] = compute_dtype
        if torch.cuda.is_available():
            load_kwargs["device_map"] = {"": 0}

    try:
        base = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    except TypeError as exc:
        if "use_kernels" in str(exc):
            load_kwargs.pop("use_kernels", None)
        if "dtype" in str(exc) and "dtype" in load_kwargs:
            load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
        base = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    base.config.use_cache = False
    if profile.use_qlora and torch.cuda.is_available():
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=profile.grad_checkpointing)
    elif profile.grad_checkpointing:
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()

    if init_lora_dir is not None and (init_lora_dir / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(base, str(init_lora_dir), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_r * 2,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(base, lora_cfg)
    return model, tok


def run_corrective_rft_sft(
    model_path: str,
    sft_rows: Sequence[Dict[str, Any]],
    out_lora: Path,
    profile: HardwareProfile,
    *,
    lr: float = 3e-5,
    epochs: int = 1,
    grad_accum: int = 8,
    lora_r: int = 16,
    init_lora_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Rounds 1-2 Stage 2C.1: Corrective RFT/DADAgger SFT (respects masked failed turns)."""
    if not sft_rows:
        return {"skipped": True, "reason": "no_rft_rows"}
    t0 = time.perf_counter()
    model, tok = _load_peft_model_for_profile(model_path, profile, lora_r=lora_r, init_lora_dir=init_lora_dir)
    device = next(model.parameters()).device

    encoded = []
    for row in sft_rows:
        ids, labels = tokenize_sft_with_span_mask(tok, row["text"], row["targets"], max_seq_len=profile.max_seq_len)
        if any(l != -100 for l in labels):
            encoded.append((ids, labels))
    if not encoded:
        del model
        release_cuda_vram()
        return {"skipped": True, "reason": "no_supervised_tokens"}

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda") if (profile.use_grad_scaler and torch.cuda.is_available()) else None

    model.train()
    opt.zero_grad(set_to_none=True)
    losses: List[float] = []
    steps = 0
    accum = 0

    for ep in range(epochs):
        order = list(range(len(encoded)))
        random.Random(2026 + ep).shuffle(order)
        for i, idx in enumerate(order):
            ids, labels = encoded[idx]
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            att = torch.ones_like(inp)
            lbl = torch.tensor([labels], dtype=torch.long, device=device)

            loss, n_sup = compute_checkpointed_chunked_ce(model, inp, att, lbl)
            if n_sup > 0:
                scaled = loss / float(grad_accum)
                if scaler is not None:
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()
                losses.append(float(loss.detach().item()))
                accum += 1

            if accum >= grad_accum or (i == len(order) - 1 and accum > 0):
                if scaler is not None:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                    opt.step()
                opt.zero_grad(set_to_none=True)
                accum = 0
                steps += 1

    out_lora.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_lora))
    _safe_save_tokenizer(tok, out_lora)
    del model, opt
    release_cuda_vram()
    return {
        "skipped": False,
        "examples": len(encoded),
        "opt_steps": steps,
        "mean_loss": round(statistics.mean(losses), 4) if losses else 0.0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "out_lora": str(out_lora),
    }


def run_cached_rpo_dpo(
    model_path: str,
    dpo_pairs: Sequence[Dict[str, Any]],
    out_lora: Path,
    profile: HardwareProfile,
    *,
    beta: float = 0.1,
    nll_weight: float = 0.25,
    lr: float = 1.5e-5,
    epochs: int = 1,
    grad_accum: int = 8,
    ema_window: int = 20,
    ema_stop_threshold: float = 3.0,
    lora_r: int = 16,
    init_lora_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Rounds 1-2 Stage 2C.2: Cached BOS-Preserving RPO-DPO with 20-step EMA early stop at 3.0."""
    if len(dpo_pairs) < 2:
        return {"skipped": True, "reason": "too_few_dpo_pairs"}
    t0 = time.perf_counter()
    model, tok = _load_peft_model_for_profile(model_path, profile, lora_r=lora_r, init_lora_dir=init_lora_dir)
    device = next(model.parameters()).device

    # Pass 1: Pre-cache ref logprobs with disable_adapter() in 1 no_grad pass
    encoded_pairs: List[Tuple[List[int], List[int], int, float, float]] = []
    model.eval()
    with torch.no_grad(), model.disable_adapter():
        for pair in dpo_pairs:
            c_ids, r_ids, p_len = bos_preserving_encode_pair(
                tok, pair["prompt"], pair["chosen"], pair["rejected"], max_seq_len=profile.max_seq_len
            )
            ct = torch.tensor([c_ids], dtype=torch.long, device=device)
            rt = torch.tensor([r_ids], dtype=torch.long, device=device)
            rc = float(completion_token_logprobs(model, ct, p_len).sum().item())
            rr = float(completion_token_logprobs(model, rt, p_len).sum().item())
            encoded_pairs.append((c_ids, r_ids, p_len, rc, rr))

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda") if (profile.use_grad_scaler and torch.cuda.is_available()) else None
    ema_tracker = EMAMarginTracker(window=ema_window, threshold=ema_stop_threshold, min_steps=ema_window)

    model.train()
    opt.zero_grad(set_to_none=True)
    opt_steps = 0
    accum = 0
    step_margins: List[float] = []
    early_stopped = False
    last_ema = 0.0
    accs: List[float] = []

    for ep in range(epochs):
        order = list(range(len(encoded_pairs)))
        random.Random(3030 + ep).shuffle(order)
        for i, idx in enumerate(order):
            c_ids, r_ids, p_len, rc_val, rr_val = encoded_pairs[idx]
            ct = torch.tensor([c_ids], dtype=torch.long, device=device)
            rt = torch.tensor([r_ids], dtype=torch.long, device=device)
            rc_t = torch.tensor(rc_val, device=device, dtype=torch.float32)
            rr_t = torch.tensor(rr_val, device=device, dtype=torch.float32)

            pi_c = completion_token_logprobs(model, ct, p_len)
            pi_r = completion_token_logprobs(model, rt, p_len)
            loss, margin, acc = compute_rpo_loss_v5(
                pi_c, pi_r, rc_t, rr_t, beta=beta, nll_weight=nll_weight
            )
            scaled = loss / float(grad_accum)
            if scaler is not None:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()

            step_margins.append(margin)
            accs.append(acc)
            accum += 1

            if accum >= grad_accum or (i == len(order) - 1 and accum > 0):
                if scaler is not None:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                    opt.step()
                opt.zero_grad(set_to_none=True)
                opt_steps += 1
                mean_m = statistics.mean(step_margins)
                step_margins.clear()
                accum = 0
                last_ema, should_stop = ema_tracker.update(mean_m)
                if should_stop:
                    early_stopped = True
                    break
        if early_stopped:
            break

    out_lora.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_lora))
    _safe_save_tokenizer(tok, out_lora)
    del model, opt
    release_cuda_vram()
    return {
        "skipped": False,
        "pairs": len(encoded_pairs),
        "opt_steps": opt_steps,
        "early_stopped": early_stopped,
        "final_ema_margin": round(last_ema, 4),
        "train_pref_acc": round(statistics.mean(accs), 4) if accs else 0.0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "out_lora": str(out_lora),
    }


def run_online_dr_grpo(
    model_path: str,
    grpo_groups: Sequence[Dict[str, Any]],
    out_lora: Path,
    profile: HardwareProfile,
    *,
    clip_eps: float = 0.2,
    beta_kl: float = 0.04,
    lr: float = 1e-5,
    epochs: int = 1,
    lora_r: int = 16,
    init_lora_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Rounds 3+ Stage 2C: True Token-Level Online Dr.GRPO with 1-pass cache & sequential 1/G backward."""
    valid_groups = [g for g in grpo_groups if float(g.get("group_std", 0.0)) > 0.1 and len(g.get("rollouts", [])) >= 2]
    if not valid_groups:
        return {"skipped": True, "reason": "no_high_contrast_grpo_groups"}

    t0 = time.perf_counter()
    model, tok = _load_peft_model_for_profile(model_path, profile, lora_r=lora_r, init_lora_dir=init_lora_dir)
    device = next(model.parameters()).device

    # Pass 1: Pre-cache per-token old_lps (current PyTorch policy) and ref_lps (disable_adapter) in 1 pass
    cached_groups: List[List[Tuple[List[int], int, Any, Any, float]]] = []
    model.eval()
    with torch.no_grad():
        for grp in valid_groups:
            enc_grp: List[Tuple[List[int], int, Any, Any, float]] = []
            for ro in grp["rollouts"]:
                # NEVER strip <think>: keep FULL completion!
                full_ids, p_len = bos_preserving_encode_prompt_completion(
                    tok, grp["prompt"], ro["completion"], max_seq_len=profile.max_seq_len
                )
                inp = torch.tensor([full_ids], dtype=torch.long, device=device)
                old_lps = completion_token_logprobs(model, inp, p_len).detach().cpu()
                with model.disable_adapter():
                    ref_lps = completion_token_logprobs(model, inp, p_len).detach().cpu()
                enc_grp.append((full_ids, p_len, old_lps, ref_lps, float(ro["advantage"])))
            cached_groups.append(enc_grp)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda") if (profile.use_grad_scaler and torch.cuda.is_available()) else None

    model.train()
    losses: List[float] = []
    kls: List[float] = []
    steps = 0

    for ep in range(epochs):
        order = list(range(len(cached_groups)))
        random.Random(4040 + ep).shuffle(order)
        for idx in order:
            grp_tensors = [
                (torch.tensor([ids], dtype=torch.long, device=device), p_len, old_lps, ref_lps, adv)
                for (ids, p_len, old_lps, ref_lps, adv) in cached_groups[idx]
            ]
            res = sequential_dr_grpo_group_step(
                model, opt, grp_tensors, clip_eps=clip_eps, beta_kl=beta_kl, scaler=scaler
            )
            if not res["skipped"]:
                losses.append(res["loss"])
                kls.append(res["kl"])
                steps += 1

    out_lora.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_lora))
    _safe_save_tokenizer(tok, out_lora)
    del model, opt
    release_cuda_vram()
    return {
        "skipped": False,
        "groups": len(cached_groups),
        "opt_steps": steps,
        "mean_loss": round(statistics.mean(losses), 4) if losses else 0.0,
        "mean_kl": round(statistics.mean(kls), 4) if kls else 0.0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "out_lora": str(out_lora),
    }


# =============================================================================
# 7. STAGE 2D — AUTOMATED EVAL GATE + PROMOTE / AUTO-ROLLBACK + DRIVE SYNC
# =============================================================================

def _safe_save_tokenizer(tok: Any, out_dir: Path) -> None:
    """Save tokenizer safely even if an existing tekken.json copy is read-only (0444)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("tekken.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        p = out_dir / fname
        if p.exists():
            try:
                os.chmod(p, 0o644)
            except OSError:
                pass
    tok.save_pretrained(str(out_dir))
    for fname in ("tekken.json", "tokenizer.json"):
        p = out_dir / fname
        if p.exists():
            try:
                os.chmod(p, 0o644)
            except OSError:
                pass


def merge_lora_to_hf(base_model_path: str, lora_dir: Path, out_merged: Path) -> Path:
    """Merge LoRA adapter cleanly into a fresh HF directory (16-bit safe serialization)."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    release_cuda_vram()
    tok = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    try:
        _bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        _bf16 = bool(torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported())
    dtype = torch.bfloat16 if _bf16 else torch.float16
    try:
        base = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            trust_remote_code=True,
            dtype=dtype,
            device_map="cpu",
            use_kernels=False,
        )
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            trust_remote_code=True,
            torch_dtype=dtype,
            device_map="cpu",
        )
    peft_model = PeftModel.from_pretrained(base, str(lora_dir))
    merged = peft_model.merge_and_unload()
    tmp_dir = out_merged.parent / f".{out_merged.name}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(tmp_dir), safe_serialization=True)
    _safe_save_tokenizer(tok, tmp_dir)
    if out_merged.exists():
        shutil.rmtree(out_merged)
    shutil.move(str(tmp_dir), str(out_merged))
    del merged, peft_model, base
    release_cuda_vram()
    return out_merged


def parse_diag_jsonl(diag_jsonl: Path) -> Dict[str, Any]:
    """Parse `results/diag_<tag>.jsonl` into exact Eval Gate metrics."""
    rows = [json.loads(l) for l in diag_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    diag_ok = sum(1 for r in rows if r.get("ok"))
    total_acts = sum(int(r.get("acts") or 0) for r in rows)
    total_invalid = sum(int(r.get("invalid") or 0) for r in rows)
    invalid_rate = float(total_invalid) / float(max(1, total_acts + total_invalid))
    repeat_fail = sum(int((r.get("smells") or {}).get("retry_same_after_fail", 0)) for r in rows)
    return {
        "diag_ok": diag_ok,
        "diag_total": len(rows),
        "total_acts": total_acts,
        "total_invalid": total_invalid,
        "invalid_rate": round(invalid_rate, 5),
        "repeat_fail": repeat_fail,
    }


def evaluate_promotion_gate(
    candidate: Dict[str, Any],
    best: Optional[Dict[str, Any]],
    *,
    max_invalid_rate: float = 0.015,
) -> Tuple[bool, str]:
    """Promote candidate to `best` if:
      1. `invalid_rate <= 1.5%` (or `<= 2.5%` on a >= +2 diag_ok breakthrough)
      2. `diag_ok >= best_diag_ok`
      3. `repeat_fail <= best_repeat_fail` (or `<= max(best_repeat_fail, 1)` when `diag_ok > best_diag_ok`)
    """
    cand_ok = int(candidate["diag_ok"])
    cand_inv = float(candidate["invalid_rate"])
    cand_rep = int(candidate["repeat_fail"])

    if best is None:
        if cand_inv > max_invalid_rate:
            return False, f"invalid_rate {cand_inv:.4f} > {max_invalid_rate:.4f}"
        return True, "initial_best_accepted"

    best_ok = int(best["diag_ok"])
    best_rep = int(best["repeat_fail"])
    inv_cap = 0.025 if cand_ok >= (best_ok + 2) else max_invalid_rate
    if cand_inv > inv_cap:
        return False, f"invalid_rate {cand_inv:.4f} > {inv_cap:.4f}"
    if cand_ok < best_ok:
        return False, f"diag_ok regressed ({cand_ok} < {best_ok})"
    rep_cap = max(best_rep, 1) if cand_ok > best_ok else best_rep
    if cand_rep > rep_cap:
        return False, f"repeat_fail regressed ({cand_rep} > {rep_cap})"
    return True, f"promoted (diag_ok {best_ok}->{cand_ok}, inv={cand_inv:.4f}, rep {best_rep}->{cand_rep})"


def apply_gate_decision(
    state: Dict[str, Any],
    candidate_metrics: Dict[str, Any],
    *,
    max_invalid_rate: float = 0.015,
) -> Tuple[bool, str]:
    """Update pipeline state with Promote or Auto-Rollback (lr floor 0.25, anchor_ratio -> 0.40)."""
    best = state.get("best_metrics")
    promoted, reason = evaluate_promotion_gate(candidate_metrics, best, max_invalid_rate=max_invalid_rate)
    if promoted:
        state["best_metrics"] = dict(candidate_metrics)
        state["promotions"] = int(state.get("promotions", 0)) + 1
        state["lr_scale"] = round(min(1.0, float(state.get("lr_scale", 1.0)) * 1.15), 6)
    else:
        state["rollbacks"] = int(state.get("rollbacks", 0)) + 1
        state["lr_scale"] = round(max(0.25, float(state.get("lr_scale", 1.0)) * 0.72), 6)
        state["anchor_ratio"] = max(0.40, float(state.get("anchor_ratio", 0.35)))
    return promoted, reason


def run_stage_2d_eval(
    gguf_path: Path,
    llama_cpp_dir: Path,
    profile: HardwareProfile,
    tag: str,
    *,
    sim_python: Optional[str] = None,
    causal_eval_file: Optional[Path] = None,
) -> Dict[str, Any]:
    """Start `llama-server` on candidate Q4_K_M, run `bench/diag.py` + `bench/eval_causal_invariance.py`, stop server."""
    py = sim_python or sys.executable
    with LlamaServerManager(gguf_path, llama_cpp_dir, parallel=profile.llama_parallel) as srv:
        env = dict(os.environ)
        env["M2X_LLAMA_URL"] = srv.url
        env["PYTHONIOENCODING"] = "utf-8"

        subprocess.run(
            [py, str(ROOT / "bench" / "diag.py"), "--brain", "m2x", "--tag", tag],
            cwd=str(ROOT),
            env=env,
            check=True,
        )
        diag_jsonl = ROOT / "results" / f"diag_{tag}.jsonl"
        metrics = parse_diag_jsonl(diag_jsonl)

        ci_file = causal_eval_file or (ROOT / "data" / "genesis_v2" / "genesis_v2_eval_causal_invariance.jsonl")
        if ci_file.exists():
            cp = subprocess.run(
                [py, str(ROOT / "bench" / "eval_causal_invariance.py"), "--url", srv.url, "--eval-file", str(ci_file)],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            try:
                ci_res = json.loads(cp.stdout.strip())
                metrics["causal_sensitivity_pct"] = ci_res.get("causal_sensitivity_pct")
                metrics["decision_invariance_pct"] = ci_res.get("decision_invariance_pct")
            except json.JSONDecodeError:
                metrics["causal_eval_raw"] = cp.stdout.strip()[:300]
    return metrics


# --- Atomic Persistence & Google Drive Sync ---

def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_copy_file(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def atomic_sync_dir(src_dir: Path, dst_dir: Path) -> None:
    if not src_dir.exists():
        return
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_dir.parent / f".{dst_dir.name}.sync_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(src_dir, tmp)
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.move(str(tmp), str(dst_dir))


def sync_artifacts_to_drive(
    work_dir: Path,
    drive_sync_dir: Optional[Path],
    round_idx: int,
) -> None:
    """Atomically sync `pipeline_state.json`, `best_lora/`, `round_k_metrics.json`, and `best-Q4_K_M.gguf`."""
    if drive_sync_dir is None:
        return
    drive_sync_dir.mkdir(parents=True, exist_ok=True)
    atomic_copy_file(work_dir / "pipeline_state.json", drive_sync_dir / "pipeline_state.json")
    atomic_copy_file(work_dir / f"round_{round_idx}_metrics.json", drive_sync_dir / f"round_{round_idx}_metrics.json")
    atomic_copy_file(work_dir / "best-Q4_K_M.gguf", drive_sync_dir / "best-Q4_K_M.gguf")
    atomic_sync_dir(work_dir / "best_lora", drive_sync_dir / "best_lora")


# =============================================================================
# 8. CRASH-PROOF RESUMABLE AUTONOMOUS MULTI-ROUND ENGINE
# =============================================================================

def load_or_init_pipeline_state(work_dir: Path, drive_sync_dir: Optional[Path]) -> Dict[str, Any]:
    state_path = work_dir / "pipeline_state.json"
    if not state_path.exists() and drive_sync_dir is not None and (drive_sync_dir / "pipeline_state.json").exists():
        atomic_copy_file(drive_sync_dir / "pipeline_state.json", state_path)
        if (drive_sync_dir / "best_lora").exists():
            atomic_sync_dir(drive_sync_dir / "best_lora", work_dir / "best_lora")
        if (drive_sync_dir / "best-Q4_K_M.gguf").exists():
            atomic_copy_file(drive_sync_dir / "best-Q4_K_M.gguf", work_dir / "best-Q4_K_M.gguf")
    if state_path.exists():
        return json.loads(state_path.read_text(encoding="utf-8"))
    return {
        "last_completed_round": 0,
        "lr_scale": 1.0,
        "anchor_ratio": 0.35,
        "best_metrics": None,
        "promotions": 0,
        "rollbacks": 0,
        "history": [],
    }


def _compute_teacher_turn_spans(full_text: str, masked_indices: Sequence[int] = ()) -> List[List[int]]:
    """Compute exact [start, end] char spans for model turns in a raw M2X stream."""
    model_prefixes = ("<think>", "<meta>", "<say>", "<say @", "<q>", "<act>", "<eot>")
    masked = set(int(x) for x in (masked_indices or ()))
    spans: List[List[int]] = []
    pos = 0
    in_obs = False
    turn_start: Optional[int] = None
    turn_idx = 0
    for line in full_text.splitlines(keepends=True):
        s = line.strip()
        if s == "<obs>":
            in_obs = True
            turn_start = None
        elif s == "</obs>":
            in_obs = False
        elif not in_obs:
            if s.startswith(model_prefixes):
                if turn_start is None:
                    turn_start = pos
                if s == "<eot>":
                    if turn_idx not in masked:
                        spans.append([turn_start, pos + len(line)])
                    turn_idx += 1
                    turn_start = None
            else:
                turn_start = None
        pos += len(line)
    return spans


def _load_external_teacher_pack(teacher_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Optional Round 1-2 frontier teacher SFT/DPO injection (`data/teacher_v6/`)."""
    sft_out: List[Dict[str, Any]] = []
    dpo_out: List[Dict[str, Any]] = []
    sft_path = teacher_dir / "teacher_sft.jsonl"
    dpo_path = teacher_dir / "teacher_dpo.jsonl"

    if sft_path.exists():
        with sft_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                    txt = str(obj.get("text") or "")
                    if not txt or "<eot>" not in txt:
                        continue
                    assert_no_bench_leak(text=txt)
                    targets = obj.get("targets") or _compute_teacher_turn_spans(
                        txt, obj.get("masked_turn_indices") or ()
                    )
                    if targets:
                        sft_out.append({
                            "text": txt,
                            "targets": targets,
                            "family": obj.get("family", "teacher_v6"),
                            "source": "external_teacher_v6",
                        })
                except Exception:
                    continue

    if dpo_path.exists():
        with dpo_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                    p = str(obj.get("prompt") or "")
                    c = str(obj.get("chosen") or "")
                    r = str(obj.get("rejected") or "")
                    if not (p and c and r) or c.strip() == r.strip():
                        continue
                    assert_no_bench_leak(text=p + "\n" + c)
                    dpo_out.append({
                        "prompt": p,
                        "chosen": c,
                        "rejected": r,
                        "family": obj.get("family", "teacher_v6_dpo"),
                    })
                except Exception:
                    continue

    return sft_out, dpo_out


def run_autonomous_loop(args: argparse.Namespace) -> Dict[str, Any]:
    """Full crash-proof multi-round autonomous closed-loop RL engine."""
    t_global = time.monotonic()
    deadline_s = float(args.deadline_hours) * 3600.0
    safety_margin_s = float(args.deadline_margin_min) * 60.0

    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(args.drive_sync_dir).resolve() if args.drive_sync_dir else None
    llama_cpp_dir = Path(args.llama_cpp_dir).resolve()
    anchor_path = Path(args.anchor_data).resolve() if args.anchor_data else None

    profile = detect_hardware_profile(args.hardware_profile)
    state = load_or_init_pipeline_state(work_dir, drive_dir)
    print(f"[genesis_v5] hardware={profile} resuming_from_round={state['last_completed_round']}", flush=True)

    rollout_quant = str(getattr(args, "rollout_quant", "auto") or "auto")
    if rollout_quant.lower() == "auto":
        rollout_quant = "Q8_0" if profile.vram_gb >= 24.0 else "Q4_K_M"
    best_merged = work_dir / "best_merged"
    best_gguf = work_dir / f"best-{rollout_quant}.gguf"
    best_lora = work_dir / "best_lora"
    print(f"[genesis_v5] rollout_quant={rollout_quant} best_gguf={best_gguf.name}", flush=True)

    # Bootstrap best model & baseline evaluation if starting fresh
    if not best_merged.exists():
        shutil.copytree(Path(args.base_model), best_merged)
    if not best_gguf.exists():
        export_hf_to_q4_gguf(best_merged, best_gguf, llama_cpp_dir, quant_type=rollout_quant)
    if state.get("best_metrics") is None and not args.skip_baseline_eval:
        base_m = run_stage_2d_eval(
            best_gguf, llama_cpp_dir, profile, tag="v5_baseline", sim_python=args.sim_python
        )
        state["best_metrics"] = base_m
        atomic_write_json(work_dir / "pipeline_state.json", state)
        sync_artifacts_to_drive(work_dir, drive_dir, 0)
        print(f"[genesis_v5] baseline_eval={json.dumps(base_m)}", flush=True)

    start_round = int(state["last_completed_round"]) + 1
    for r_idx in range(start_round, int(args.rounds) + 1):
        elapsed = time.monotonic() - t_global
        if elapsed >= (deadline_s - safety_margin_s):
            print(f"[genesis_v5] Deadline approached ({elapsed/3600:.2f}h >= {args.deadline_hours:.2f}h). Stopping cleanly.", flush=True)
            break

        r_dir = work_dir / f"round_{r_idx}"
        r_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n========== [genesis_v5] ROUND {r_idx}/{args.rounds} (lr_scale={state['lr_scale']}, anchor={state['anchor_ratio']}) ==========", flush=True)

        # ---- Stage 2A: Start llama-server(s) -> Parallel Rollouts + Branching + DADAgger + HER -> Kill server(s) ----
        scenarios = build_targeted_rl_scenarios(r_idx, count=args.scenarios_per_round)
        use_dual = bool(getattr(args, "dual_gpu", False)) and (torch is not None and torch.cuda.is_available() and torch.cuda.device_count() >= 2)
        if use_dual:
            gpu_devs = ["0", "1"]
            print(f"[genesis_v5] Round {r_idx} Stage 2A DUAL-GPU rollout pool: GPUs={gpu_devs}, total_workers={profile.llama_parallel * 2}", flush=True)
            with MultiLlamaServerManager(
                best_gguf,
                llama_cpp_dir,
                gpu_devs,
                base_port=8090,
                parallel_per_gpu=profile.llama_parallel,
                log_dir=r_dir,
            ) as msrv:
                client: TurnGenerator = MultiServerClient(msrv.urls)
                traces = run_stage_2a_rollouts(
                    scenarios,
                    client,
                    max_workers=profile.llama_parallel * 2,
                    branch_g=args.branch_g,
                    use_gbnf=args.use_gbnf,
                )
        else:
            with LlamaServerManager(
                best_gguf,
                llama_cpp_dir,
                parallel=profile.llama_parallel,
                log_path=r_dir / "llama_server_2a.log",
            ) as srv:
                client = LlamaServerClient(srv.url)
                traces = run_stage_2a_rollouts(
                    scenarios,
                    client,
                    max_workers=profile.llama_parallel,
                    branch_g=args.branch_g,
                    use_gbnf=args.use_gbnf,
                )
        # llama-server(s) are now DEAD (0 GB VRAM used!)

        # ---- Stage 2B: Exact Verifiable Multi-Term Reward -> Datasets ----
        ds = build_stage_2b_datasets(
            traces,
            round_idx=r_idx,
            anchor_path=anchor_path,
            anchor_ratio=float(state["anchor_ratio"]),
        )
        atomic_write_jsonl(r_dir / f"round_{r_idx}_rft_sft.jsonl", ds["rft_sft"])
        atomic_write_jsonl(r_dir / f"round_{r_idx}_dpo_pairs.jsonl", ds["dpo_pairs"])
        atomic_write_jsonl(r_dir / f"round_{r_idx}_grpo_groups.jsonl", ds["grpo_groups"])
        print(f"[genesis_v5] Round {r_idx} Stage 2B stats={json.dumps(ds['stats'])}", flush=True)

        # ---- Stage 2C: Memory-Safe PyTorch RL Updates ----
        lr_scale = float(state["lr_scale"])
        cand_lora = r_dir / "candidate_lora"
        rl_reports: Dict[str, Any] = {}

        is_consolidation_round = (r_idx <= 3) or (r_idx >= 6 and r_idx % 4 == 2)
        if is_consolidation_round:
            if r_idx <= 3:
                ext_sft, ext_dpo = _load_external_teacher_pack(ROOT / "data" / "teacher_v6")
                if ext_sft or ext_dpo:
                    # Pair teacher_v6 injection with extra Phase 1 anchor replay so invalid_rate stays < 1%!
                    extra_anchor = _load_anchor_replay(anchor_path, len(ext_sft), seed=90000 + r_idx * 31)
                    ds["rft_sft"] = list(ds["rft_sft"]) + ext_sft + extra_anchor
                    ds["dpo_pairs"] = list(ds["dpo_pairs"]) + ext_dpo
                    print(
                        f"[genesis_v5] Round {r_idx} injected teacher_v6 + anchor balance: "
                        f"+{len(ext_sft)} teacher SFT, +{len(extra_anchor)} anchor SFT, +{len(ext_dpo)} teacher DPO",
                        flush=True,
                    )
            sft_lora = r_dir / "sft_lora"
            rl_reports["rft_sft"] = run_corrective_rft_sft(
                str(best_merged),
                ds["rft_sft"],
                sft_lora,
                profile,
                lr=2.0e-5 * lr_scale,
                epochs=1,
            )
            init_for_dpo = sft_lora if not rl_reports["rft_sft"].get("skipped") else None
            rl_reports["rpo_dpo"] = run_cached_rpo_dpo(
                str(best_merged),
                ds["dpo_pairs"],
                cand_lora,
                profile,
                beta=0.1,
                nll_weight=0.25,
                lr=1.0e-5 * lr_scale,
                epochs=1,
                init_lora_dir=init_for_dpo,
            )
            if rl_reports["rpo_dpo"].get("skipped") and init_for_dpo is not None:
                atomic_sync_dir(init_for_dpo, cand_lora)
        else:
            rl_reports["dr_grpo"] = run_online_dr_grpo(
                str(best_merged),
                ds["grpo_groups"],
                cand_lora,
                profile,
                clip_eps=0.2,
                beta_kl=0.04,
                lr=1.2e-5 * lr_scale,
                epochs=1,
            )

        # ---- Stage 2D: Merge -> Export Q4_K_M -> Eval Gate -> Promote or Auto-Rollback -> Drive Sync ----
        if not (cand_lora / "adapter_config.json").exists():
            print(f"[genesis_v5] Round {r_idx} produced no adapter; skipping promotion.", flush=True)
            state["last_completed_round"] = r_idx
            atomic_write_json(work_dir / "pipeline_state.json", state)
            continue

        cand_merged = r_dir / "candidate_merged"
        cand_gguf = r_dir / f"candidate_r{r_idx}-{rollout_quant}.gguf"
        merge_lora_to_hf(str(best_merged), cand_lora, cand_merged)
        export_hf_to_q4_gguf(cand_merged, cand_gguf, llama_cpp_dir, quant_type=rollout_quant)

        cand_metrics = run_stage_2d_eval(
            cand_gguf, llama_cpp_dir, profile, tag=f"v5_r{r_idx}", sim_python=args.sim_python
        )
        promoted, reason = apply_gate_decision(state, cand_metrics)

        if promoted:
            atomic_sync_dir(cand_lora, best_lora)
            atomic_sync_dir(cand_merged, best_merged)
            atomic_copy_file(cand_gguf, best_gguf)
        else:
            # Clean up rejected candidate artifacts to protect Colab disk space
            if cand_merged.exists():
                shutil.rmtree(cand_merged, ignore_errors=True)
            if cand_gguf.exists():
                cand_gguf.unlink(missing_ok=True)

        round_report = {
            "round": r_idx,
            "promoted": promoted,
            "reason": reason,
            "stage_2b": ds["stats"],
            "stage_2c": rl_reports,
            "candidate_metrics": cand_metrics,
            "best_metrics": state["best_metrics"],
            "lr_scale_next": state["lr_scale"],
            "anchor_ratio_next": state["anchor_ratio"],
            "elapsed_hours": round((time.monotonic() - t_global) / 3600.0, 3),
        }
        atomic_write_json(work_dir / f"round_{r_idx}_metrics.json", round_report)
        state["last_completed_round"] = r_idx
        state["history"].append({
            "round": r_idx,
            "promoted": promoted,
            "reason": reason,
            "diag_ok": cand_metrics.get("diag_ok"),
            "invalid_rate": cand_metrics.get("invalid_rate"),
            "repeat_fail": cand_metrics.get("repeat_fail"),
        })
        atomic_write_json(work_dir / "pipeline_state.json", state)
        sync_artifacts_to_drive(work_dir, drive_dir, r_idx)
        print(f"[genesis_v5] Round {r_idx} DONE: promoted={promoted} ({reason})", flush=True)

    return state


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="M2X GENESIS v5 · Autonomous Closed-Loop Phase 2 RL Engine")
    ap.add_argument("--base-model", required=True, help="Path to merged Phase 1 HF model")
    ap.add_argument("--work-dir", default="runs/genesis_v5", help="Local workspace directory")
    ap.add_argument("--drive-sync-dir", default=None, help="Google Drive directory for atomic per-round sync")
    ap.add_argument("--anchor-data", default=None, help="Phase 1 anchor SFT JSONL for anti-forgetting replay")
    ap.add_argument("--llama-cpp-dir", default="llama.cpp", help="Path to built llama.cpp directory")
    ap.add_argument("--sim-python", default=None, help="Python executable with compiled m2x_sim for eval")
    ap.add_argument("--rounds", type=int, default=4, help="Number of autonomous RL rounds (3..5)")
    ap.add_argument("--scenarios-per-round", type=int, default=48, help="Non-bench RL scenarios per round")
    ap.add_argument("--branch-g", type=int, default=6, help="World.clone() branch count per key state")
    ap.add_argument("--use-gbnf", action="store_true", help="Enable typed GBNF grammar during rollouts")
    ap.add_argument("--deadline-hours", type=float, default=23.0, help="Graceful stop deadline (Colab 24h VM)")
    ap.add_argument("--deadline-margin-min", type=float, default=35.0, help="Safety margin minutes before deadline")
    ap.add_argument("--hardware-profile", choices=["t4", "l4", "a100", "h100", "cpu"], default=None)
    ap.add_argument("--rollout-quant", default="auto", help="GGUF quant for RL rollouts/eval (auto=Q8_0 on >=24GB GPU, else Q4_K_M)")
    ap.add_argument("--dual-gpu", action="store_true", help="Run 2 parallel llama-server instances on GPU 0 & GPU 1 (2x rollout speed)")
    ap.add_argument("--dry-check-scenarios", action="store_true", help="Verify RL scenarios + leak guards + experts in Rust sim and exit")
    ap.add_argument("--skip-baseline-eval", action="store_true", help="Skip round-0 baseline eval")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.dry_check_scenarios:
        scs = build_targeted_rl_scenarios(1, count=args.scenarios_per_round)
        fams: Dict[str, int] = {}
        ok_exp = 0
        failed_exp: List[str] = []
        for sc in scs:
            assert_no_bench_leak(seed=sc.seed, player=sc.player, text="\n".join(sc.chat_prompt), enforce_rl_range=True)
            fams[sc.family] = fams.get(sc.family, 0) + 1
            if World is not None:
                w = make_rl_world(sc.seed, need_tree=sc.need_tree)
                apply_scenario_setup(w, sc)
                s0 = _snapshot_state(w)
                stream = [f"<world>\nsession serveur ({sc.player} en ligne).\n</world>", w.obs()] + list(sc.chat_prompt)
                known = {"places": set(), "routines": set(), "blueprints": set()}
                rep = _run_dadagger_expert_from_state(w, stream, known, sc, s0, None, None, None)
                if rep is not None:
                    ok_exp += 1
                else:
                    failed_exp.append(f"{sc.family}/{sc.subtype}")
        print(json.dumps({"dry_check": "PASS", "total": len(scs), "expert_verified": ok_exp, "failed_experts": failed_exp[:10], "families": fams}, indent=2))
        return
    state = run_autonomous_loop(args)
    print(json.dumps(state, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
