"""M2X OMEGA v7.1 — Unified Multi-Day (H0–H168) Adaptive OVH Cloud Trainer & GGUF Exporter.

Builds on `sft/train_genesis_v5_sft.py` and `sft/train_genesis_v5_autonomous.py` with:
  1. Auto-Hardware Strategy (`detect_gpu_strategy()`):
       - 2x V100S 32GB : FP16 + GradScaler + SDPA EFFICIENT + GC + LoRA r=32/64 DDP, ctx 4096
       - 2x A100 40GB  : BF16 + Flash/Efficient SDPA + LoRA r=64 alpha=128 DDP, ctx 4096
       - 2x A100/H100 80GB: BF16 Full-Weight FSDP (`FULL_SHARD`) or high-rank LoRA + chunked CE, ctx 4096/8192
       - Backbones: `ministral-3-3b` (`mistralai/Ministral-3-3B-Base-2512`, text-only) &
                    optional `qwen3-4b` (`Qwen/Qwen3-4B-Base`) for the 8M-token head-to-head pilot.
  2. Differential Weighted Cross-Entropy (`compute_weighted_ce_loss()`):
       - Consumes `weighted_spans` from `omega_v7/serialize_omega.py` (Tekken-safe without
         `return_offsets_mapping`, with exact token-ID parity verification vs full-text encode).
       - Computes `L = sum(w_i * CE_i) / sum(w_i)` normalized across DDP ranks and grad_accum windows.
       - Logs per-segment loss/gradient share (`think`, `say`, `meta`, `act`, `eot`, `corrective`).
       - Guarantees EXACT zero gradient on context, replayed, padding, and masked/failed tokens.
  3. Complete Adaptive Multi-Stage Pipeline (`--phase`):
       - `smoke`    (H0–H4)  : parity check, 64-example overfit, zero-context-grad assert, tok/s & ETA
       - `midtrain` (H4–H8)  : conditional 12M-token MC 1.21.11 facts + exact arithmetic (auto-skip >= 90%)
       - `sft`      (H8–H26) : 3-stage Curricular SFT (`stage1_foundations` -> `stage2_cf_pro_human_ttf`
                               -> `stage3_live_living_mind`), cosine 3% warmup to 20% floor, clip 1.0,
                               atomic checkpoints every 250 steps or 90 min
       - `dpo`      (H26–H36): Same-State Verified DPO (`beta=0.1`, frozen SFT ref logprobs, `lr=5e-6`,
                               10% SFT anchor batches, optional `--simpo` ablation)
       - `rl`       (H36–H58 + optional R3 H72–H120): Logprob-Parity-Verified Dr.GRPO
                               - Zero-leak RL seeds `600000..749999` (hard guard vs bench/bench_hard/bench_omega)
                               - Pre-update 128-rollout parity check (`p99 |delta_logp| < 0.02`, else RFT/DPO fallback)
                               - Bounded multi-term reward with <= 0 cap on false delivery / severe violation
                               - Group-mean advantage `A_i = R_i - mean(R)` (NO std division)
                               - Clipped PPO `[0.8, 1.2]`, fixed-length norm `G * L_fix`, `beta_kl=0.02`, 10% SFT anchor
                               - Auto-rollback & LR/2 on 2 consecutive `KL > 0.08` or >= 3pt dev regression
       - `export`   (H58–H72+): clean merge, llama.cpp build if needed, IMatrix on `imatrix_calibration_512.txt`,
                               quantizes `Q8_0`, `Q5_K_M`, `Q5_K_M_io6` (Q6_K embd/out), `Q4_K_M` + integrity check.
  4. Adaptive Gate Controller (`should_continue_to_h168()` + `MilestoneLedger`):
       - Evaluates milestones on `bench_omega/run_omega_sim_bench.py --subset quick24 --pilot omega`
       - Writes atomic `milestone_ledger.json` and decides advance / rollback / stop_h72 / extend_h168.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import importlib.util
import inspect
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "dsl") not in sys.path:
    sys.path.insert(0, str(ROOT / "dsl"))
if str(ROOT / "sim") not in sys.path:
    sys.path.insert(0, str(ROOT / "sim"))

# Optional PyTorch import so CPU/sim-only environments (e.g. sim/.venv) can import, test math,
# run zero-leak checks, gate controllers, and GGUF orchestration without GPU or torch installed.
try:
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as torch_checkpoint

    HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised in sim/.venv without torch
    torch = None  # type: ignore[assignment]
    dist = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    torch_checkpoint = None  # type: ignore[assignment]
    HAS_TORCH = False

from omega_v7.decontamination import (  # noqa: E402
    RESERVED_PLAYER_NAMES,
    RESERVED_SEED_RANGES,
    SAFE_TRAIN_PLAYERS,
    TRAIN_RL_SEED_RANGE,
    TRAIN_SFT_EXTENDED_SEED_RANGE,
    TRAIN_SFT_SEED_RANGE,
    find_reserved_player_names,
    find_reserved_seeds_in_text,
    is_reserved_seed,
    is_valid_train_seed,
)

try:  # Optional integration with Wave 3 sibling serializer
    from omega_v7 import serialize_omega as _SERIALIZE_OMEGA  # type: ignore
except Exception:
    _SERIALIZE_OMEGA = None

try:  # Optional exact MC 1.21.11 catalog names for highlight_act_critical_spans
    _NAMES_JSON_PATH = ROOT / "dsl" / "names.json"
    if _NAMES_JSON_PATH.is_file():
        _DSL_NAMES_DATA = json.loads(_NAMES_JSON_PATH.read_text(encoding="utf-8"))
        _ACT_CATALOG_NAMES: Set[str] = (
            set(_DSL_NAMES_DATA.get("items", ()))
            | set(_DSL_NAMES_DATA.get("blocks", ()))
            | set(_DSL_NAMES_DATA.get("mobs", ()))
            | set(_DSL_NAMES_DATA.get("entities", ()))
        )
    else:
        _ACT_CATALOG_NAMES = set()
except Exception:
    _ACT_CATALOG_NAMES = set()

try:
    _CATALOG_JSON_PATH = ROOT / "dsl" / "catalog.json"
    if _CATALOG_JSON_PATH.is_file():
        _ACT_CATALOG_VERBS: Set[str] = set(json.loads(_CATALOG_JSON_PATH.read_text(encoding="utf-8")).get("verbs", ()))
    else:
        _ACT_CATALOG_VERBS = set()
except Exception:
    _ACT_CATALOG_VERBS = set()


# =============================================================================
# 0. Constants, Backbone Registry & Hard Zero-Leak Guards
# =============================================================================

BACKBONE_REGISTRY: Dict[str, Dict[str, Any]] = {
    "ministral-3-3b": {
        "hf_id": "mistralai/Ministral-3-3B-Base-2512",
        "text_only_extract": True,
        "layers": 26,
        "kv_heads": 8,
        "head_dim": 128,
        "kv_mib_4k_fp16": 416.0,
        "default_lora_targets": [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    },
    "qwen3-4b": {
        "hf_id": "Qwen/Qwen3-4B-Base",
        "text_only_extract": False,
        "layers": 36,
        "kv_heads": 8,
        "head_dim": 128,
        "kv_mib_4k_fp16": 576.0,
        "default_lora_targets": [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    },
    # Deferred v10 stub (verify layers/kv_heads/head_dim against downloaded HF config.json before training).
    "ministral-3-8b": {
        "hf_id": "mistralai/Ministral-3-8B-Base-2512",
        "text_only_extract": True,
        "layers": 34,
        "kv_heads": 8,
        "head_dim": 128,
        "kv_mib_4k_fp16": 544.0,
        "default_lora_targets": [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    },
}

DEFAULT_LORA_TARGETS: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

# Plan §4 Differential Segment Weights (exact table)
SEGMENT_WEIGHTS: Dict[str, float] = {
    "context": 0.0,
    "world": 0.0,
    "obs": 0.0,
    "chat": 0.0,
    "res": 0.0,
    "mood": 0.0,
    "ev": 0.0,
    "replayed": 0.0,
    "padding": 0.0,
    "failed": 0.0,
    "masked": 0.0,
    "think": 0.45,
    "say": 0.80,
    "say_critical": 1.20,
    "meta": 1.10,
    "q": 1.10,
    "project": 1.10,
    "task": 1.10,
    "act": 1.40,
    "eot": 1.00,
}

CORRECTIVE_TURN_MULTIPLIER: float = 1.25
CORRECTIVE_WEIGHT_CAP: float = 1.75
CORRECTIVE_EXTRA_MULT_CAP: float = 1.25

# Canonical primary tag buckets (orthogonal to `is_corrective` flag)
PRIMARY_TAG_BUCKETS: Tuple[str, ...] = (
    "think",
    "say",
    "meta",
    "act",
    "eot",
)

# Default target CE-loss shares for `--loss-balance ema_loss` (sums to 1.0)
EMA_LOSS_TARGET_SHARES: Dict[str, float] = {
    "act": 0.45,
    "meta": 0.15,
    "think": 0.20,
    "say": 0.15,
    "eot": 0.05,
}

# Canonical logging buckets for segment loss & gradient shares (retains legacy "corrective")
TRACKED_SEGMENT_BUCKETS: Tuple[str, ...] = (
    "think",
    "say",
    "meta",
    "act",
    "eot",
    "corrective",
)

MODEL_LINE_PREFIXES: Tuple[str, ...] = (
    "<think>",
    "<act>",
    "<q>",
    "<meta>",
    "<say>",
    "<say @",
    "<eot>",
)
ENV_BLOCK_OPEN_TO_CLOSE: Tuple[Tuple[str, str], ...] = (
    ("<obs>", "</obs>"),
    ("<world>", "</world>"),
    ("<mem>", "</mem>"),
)

# Plan §5 Curricular SFT 3-stage breakdown (48M / 68M / 36M = 152M total, live 2M / 5M / 11M)
CURRICULAR_SFT_STAGES: Tuple[Dict[str, Any], ...] = (
    {
        "name": "stage1_foundations",
        "target_tokens_m": 48.0,
        "live_tokens_m": 2.0,
        "lr_scale": 1.0,
        "max_seq_len": 2048,
        "description": "Foundations, MC 1.21.11 recipes/arithmetic, basic DSL & 2M live",
    },
    {
        "name": "stage2_cf_pro_human_ttf",
        "target_tokens_m": 68.0,
        "live_tokens_m": 5.0,
        "lr_scale": 0.70,
        "max_seq_len": 4096,
        "description": "Counterfactual twins, Pro-Human VPT/CraftJarvis traces, TTF errors & 5M live",
    },
    {
        "name": "stage3_live_living_mind",
        "target_tokens_m": 36.0,
        "live_tokens_m": 11.0,
        "lr_scale": 0.40,
        "max_seq_len": 4096,
        "description": "Live-first transfer (11M live), Living Mind persona/emotions/autonomy, long horizons",
    },
)

CRITICAL_NEGOTIATION_RE = re.compile(
    r"\b(impossible|manque|bloque|bloqué|annul|priorit|stop|danger|repli|compromis|"
    r"cannot|can't|missing|blocked|cancel|priority|retreat|instead)\b",
    re.IGNORECASE,
)


def assert_rl_seed_clean(
    seed: int,
    *,
    player: Optional[str] = None,
    text: Optional[str] = None,
) -> None:
    """Hard zero-leak assertion for RL rollouts against bench/, bench_hard/, bench_omega/, and demo.py."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"RL seed must be an integer, got {type(seed).__name__}: {seed!r}")
    if is_reserved_seed(seed):
        raise ValueError(
            f"ZERO-LEAK VIOLATION: RL seed {seed} falls inside RESERVED_SEED_RANGES {RESERVED_SEED_RANGES}"
        )
    lo, hi = TRAIN_RL_SEED_RANGE
    if not (lo <= seed <= hi):
        raise ValueError(
            f"ZERO-LEAK VIOLATION: RL seed {seed} outside TRAIN_RL_SEED_RANGE [{lo}, {hi}]"
        )
    if not is_valid_train_seed(seed, split="rl"):
        raise ValueError(f"ZERO-LEAK VIOLATION: seed {seed} rejected by is_valid_train_seed(split='rl')")

    if player is not None:
        bad_p = find_reserved_player_names(player)
        if bad_p:
            raise ValueError(f"ZERO-LEAK VIOLATION: reserved player name(s) {bad_p} in player={player!r}")
    if text is not None:
        bad_names = find_reserved_player_names(text)
        if bad_names:
            raise ValueError(f"ZERO-LEAK VIOLATION: reserved player name(s) {bad_names} found in RL text")
        bad_seeds = find_reserved_seeds_in_text(text)
        if bad_seeds:
            raise ValueError(f"ZERO-LEAK VIOLATION: reserved seed(s) {bad_seeds} found in RL text")


def assert_sft_record_clean(record: Dict[str, Any]) -> None:
    """Fast zero-leak sanity guard for SFT/Midtrain/DPO records."""
    seed = record.get("seed")
    if seed is not None and is_reserved_seed(seed):
        raise ValueError(f"ZERO-LEAK VIOLATION: reserved seed {seed} in SFT/DPO record")
    for field_name in ("text", "prompt", "chosen", "rejected"):
        val = record.get(field_name)
        if isinstance(val, str) and val:
            bad_names = find_reserved_player_names(val)
            if bad_names:
                raise ValueError(f"ZERO-LEAK VIOLATION: reserved player(s) {bad_names} in '{field_name}'")
            bad_seeds = find_reserved_seeds_in_text(val)
            if bad_seeds:
                raise ValueError(f"ZERO-LEAK VIOLATION: reserved seed(s) {bad_seeds} in '{field_name}'")


# =============================================================================
# 1. Native PyTorch Distributed Context (DDP / FSDP)
# =============================================================================

@dataclass(frozen=True)
class DistContext:
    world_size: int = 1
    rank: int = 0
    local_rank: int = 0
    is_distributed: bool = False

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def init_distributed() -> DistContext:
    world_size = max(1, int(os.environ.get("WORLD_SIZE", "1")))
    rank = max(0, int(os.environ.get("RANK", "0")))
    local_rank = max(0, int(os.environ.get("LOCAL_RANK", "0")))
    if world_size <= 1 or not HAS_TORCH:
        return DistContext(world_size=1, rank=0, local_rank=0, is_distributed=False)
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(local_rank)
    if dist.is_available() and not dist.is_initialized():
        dist.init_process_group(backend="nccl" if use_cuda else "gloo")
    return DistContext(world_size=world_size, rank=rank, local_rank=local_rank, is_distributed=True)


def dist_barrier(dctx: DistContext) -> None:
    if HAS_TORCH and dctx.is_distributed and dist.is_available() and dist.is_initialized():
        dist.barrier()


def cleanup_distributed(dctx: DistContext) -> None:
    if HAS_TORCH and dctx.is_distributed and dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def compute_ddp_weight_denom(global_weight_sum: float, world_size: int = 1) -> float:
    """Per-rank weighted-CE divisor so DDP's `1/world_size` grad average equals exact `/ global_weight_sum`."""
    return float(max(1e-12, float(global_weight_sum))) / float(max(1, int(world_size)))


def shard_batches_for_rank(
    batches: Sequence[List[int]],
    rank: int = 0,
    world_size: int = 1,
) -> Tuple[List[List[int]], List[List[int]]]:
    ws = max(1, int(world_size))
    if ws <= 1:
        all_b = list(batches)
        return all_b, all_b
    usable = (len(batches) // ws) * ws
    trunc = list(batches[:usable])
    return trunc, trunc[int(rank)::ws]


# =============================================================================
# 2. Auto-Hardware Strategy (`detect_gpu_strategy()`)
# =============================================================================

@dataclass
class GPUStrategy:
    name: str
    gpu_count: int
    vram_gb_per_gpu: float
    cc_major: int
    cc_minor: int
    backbone_key: str
    backbone_hf_id: str
    precision: str                  # "fp16" | "bf16" | "fp32"
    use_grad_scaler: bool
    sdpa_backends: Tuple[str, ...]
    disable_gqa_in_sdpa: bool
    use_flash_attn: bool
    use_grad_checkpointing: bool
    gc_skip_layers: int
    training_mode: str              # "lora_ddp" | "full_fsdp" | "lora_single"
    fsdp_sharding: str              # "NONE" | "FULL_SHARD"
    use_chunked_ce: bool
    ce_chunk_size: int
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    lora_targets: Tuple[str, ...]
    max_seq_len: int
    micro_batch_tokens: int
    global_batch_tokens: int
    grad_accum: int
    sft_lr: float
    dpo_lr: float
    rl_lr: float
    optimizer_name: str             # "adamw" | "adamw_fused" | "paged_adamw_8bit"
    load_in_4bit: bool = False

    @property
    def torch_dtype(self) -> Any:
        if not HAS_TORCH:
            return self.precision
        return {
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "fp32": torch.float32,
        }[self.precision]


def resolve_backbone(backbone: str = "ministral-3-3b") -> Tuple[str, Dict[str, Any]]:
    key = backbone.lower().strip()
    aliases = {
        "ministral": "ministral-3-3b",
        "ministral3": "ministral-3-3b",
        "ministral-3-3b": "ministral-3-3b",
        "ministral-3-3b-base": "ministral-3-3b",
        "qwen3": "qwen3-4b",
        "qwen3-4b": "qwen3-4b",
        "qwen3-4b-base": "qwen3-4b",
    }
    norm = aliases.get(key, key)
    if norm not in BACKBONE_REGISTRY:
        raise ValueError(f"Unsupported backbone {backbone!r}. Choose from {sorted(BACKBONE_REGISTRY)}")
    return norm, BACKBONE_REGISTRY[norm]


def _has_bitsandbytes() -> bool:
    try:
        return importlib.util.find_spec("bitsandbytes") is not None
    except Exception:
        return False


def _unwrap_model(model: Any) -> Any:
    """Unwrap DDP/FSDP (`.module`) and `torch.compile` (`._orig_mod`) wrappers cleanly."""
    cur = model
    for _ in range(4):
        nxt = getattr(cur, "module", None)
        if nxt is None:
            nxt = getattr(cur, "_orig_mod", None)
        if nxt is None or nxt is cur:
            break
        cur = nxt
    return cur


def _maybe_torch_compile(model: Any, *, enabled: bool = False) -> Any:
    """Optionally compile model/backbone safely without crashing on unsupported platforms or CPU."""
    if not enabled or not HAS_TORCH or not hasattr(torch, "compile"):
        return model
    if not torch.cuda.is_available():
        return model
    try:
        backbone, lm_head, _ = resolve_backbone_and_head(model)
        if backbone is not None and lm_head is not None and hasattr(model, "model"):
            # Compile inner backbone only so Python chunked CE / logging stays graph-break-free
            compiled_bb = torch.compile(backbone, dynamic=True)
            if hasattr(model, "get_base_model"):
                inner = model.get_base_model()
            else:
                inner = model
            if getattr(inner, "model", None) is backbone:
                inner.model = compiled_bb
                return model
            if getattr(getattr(inner, "model", None), "language_model", None) is backbone:
                inner.model.language_model = compiled_bb
                return model
        return torch.compile(model, dynamic=True)
    except Exception as exc:
        print(f"[warn] torch.compile disabled due to error: {type(exc).__name__}: {exc}", flush=True)
        return model


def detect_gpu_strategy(
    override: str = "auto",
    *,
    gpu_name: Optional[str] = None,
    vram_gb: Optional[float] = None,
    cc_major: Optional[int] = None,
    cc_minor: Optional[int] = None,
    gpu_count: Optional[int] = None,
    backbone: str = "ministral-3-3b",
    full_weight: Optional[bool] = None,
    full_ft_single: bool = False,
    use_grad_checkpointing: Optional[bool] = None,
    micro_batch_tokens: Optional[int] = None,
    max_seq_len: Optional[int] = None,
    lora_r: Optional[int] = None,
    lora_alpha: Optional[int] = None,
) -> GPUStrategy:
    """Auto-profile GPU hardware and choose the exact Plan §5 training strategy.

    Supports:
      - `2x V100S 32GB`: FP16 + GradScaler + SDPA efficient + GC + LoRA r=32/64 alpha=64/128 + DDP, ctx 4096
      - `2x A100 40GB` : BF16 + LoRA r=64 alpha=128 DDP, ctx 4096
      - `2x A100 80GB` / `2x H100 80GB`: BF16 Full-Weight FSDP (`FULL_SHARD`) or high-rank LoRA + chunked CE, ctx 4096/8192
    """
    bb_key, bb_meta = resolve_backbone(backbone)
    bb_hf_id = str(bb_meta["hf_id"])
    targets = tuple(bb_meta["default_lora_targets"])

    # Query CUDA runtime when parameters are not explicitly injected (e.g. unit tests)
    if HAS_TORCH and torch.cuda.is_available():
        if gpu_count is None:
            gpu_count = max(1, int(torch.cuda.device_count()))
        dev_idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(dev_idx)
        if gpu_name is None:
            gpu_name = str(props.name)
        if cc_major is None:
            cc_major = int(props.major)
        if cc_minor is None:
            cc_minor = int(props.minor)
        if vram_gb is None:
            vram_gb = float(props.total_memory) / float(1024 ** 3)
    else:
        gpu_count = 1 if gpu_count is None else max(1, int(gpu_count))
        gpu_name = gpu_name or "CPU"
        cc_major = 0 if cc_major is None else int(cc_major)
        cc_minor = 0 if cc_minor is None else int(cc_minor)
        vram_gb = 0.0 if vram_gb is None else float(vram_gb)

    ov = override.lower().strip()
    name_low = (gpu_name or "").lower()

    # Classify hardware tier
    if ov != "auto":
        tier_aliases = {
            "v100": "v100s_32",
            "v100s": "v100s_32",
            "v100s_32": "v100s_32",
            "v100s-32": "v100s_32",
            "a100_40": "a100_40",
            "a100-40": "a100_40",
            "a100_40g": "a100_40",
            "a100_80": "a100_80",
            "a100-80": "a100_80",
            "a100_80g": "a100_80",
            "h100": "h100_80",
            "h100_80": "h100_80",
            "h100-80": "h100_80",
            "l4": "l4_24",
            "t4": "t4_16",
            "cpu": "cpu",
        }
        if ov not in tier_aliases:
            raise ValueError(f"Unknown GPU strategy override: {override!r}")
        tier = tier_aliases[ov]
    else:
        if cc_major == 0 and vram_gb <= 0.0:
            tier = "cpu"
        elif "h100" in name_low or (cc_major >= 9 and vram_gb >= 64.0):
            tier = "h100_80"
        elif cc_major >= 8 and vram_gb >= 64.0:
            tier = "a100_80"
        elif cc_major >= 8 and vram_gb >= 32.0:
            tier = "a100_40"
        elif cc_major == 7 and vram_gb >= 24.0:
            tier = "v100s_32"
        elif cc_major >= 8 and vram_gb >= 20.0:
            tier = "l4_24"
        else:
            tier = "t4_16"

    global_batch_tokens = 65536
    is_multi = gpu_count >= 2

    if tier == "v100s_32":
        r_val = int(lora_r) if lora_r is not None else 32
        a_val = int(lora_alpha) if lora_alpha is not None else (r_val * 2)
        seq_val = int(max_seq_len) if max_seq_len is not None else 4096
        mb_tok = int(micro_batch_tokens) if (micro_batch_tokens and micro_batch_tokens > 0) else (8192 if bb_key == "ministral-3-3b" else 4096)
        grad_accum = max(1, round(global_batch_tokens / float(mb_tok * gpu_count)))
        gc_on = True if use_grad_checkpointing is None else bool(use_grad_checkpointing)
        return GPUStrategy(
            name="v100s_32",
            gpu_count=gpu_count,
            vram_gb_per_gpu=round(vram_gb or 32.0, 1),
            cc_major=cc_major or 7,
            cc_minor=cc_minor,
            backbone_key=bb_key,
            backbone_hf_id=bb_hf_id,
            precision="fp16",
            use_grad_scaler=True,
            sdpa_backends=("EFFICIENT_ATTENTION",),
            disable_gqa_in_sdpa=True,
            use_flash_attn=False,
            use_grad_checkpointing=gc_on,
            gc_skip_layers=4 if gc_on else 0,
            training_mode="lora_ddp" if is_multi else "lora_single",
            fsdp_sharding="NONE",
            use_chunked_ce=True,
            ce_chunk_size=512,
            lora_r=r_val,
            lora_alpha=a_val,
            lora_dropout=0.05,
            lora_targets=targets,
            max_seq_len=seq_val,
            micro_batch_tokens=mb_tok,
            global_batch_tokens=global_batch_tokens,
            grad_accum=grad_accum,
            sft_lr=1.0e-4,
            dpo_lr=5.0e-6,
            rl_lr=2.0e-6,
            optimizer_name="adamw",
            load_in_4bit=False,
        )

    if tier == "a100_40":
        r_val = int(lora_r) if lora_r is not None else 64
        a_val = int(lora_alpha) if lora_alpha is not None else (r_val * 2)
        seq_val = int(max_seq_len) if max_seq_len is not None else 4096
        mb_tok = int(micro_batch_tokens) if (micro_batch_tokens and micro_batch_tokens > 0) else 8192
        grad_accum = max(1, round(global_batch_tokens / float(mb_tok * gpu_count)))
        gc_on = True if use_grad_checkpointing is None else bool(use_grad_checkpointing)
        return GPUStrategy(
            name="a100_40",
            gpu_count=gpu_count,
            vram_gb_per_gpu=round(vram_gb or 40.0, 1),
            cc_major=cc_major or 8,
            cc_minor=cc_minor,
            backbone_key=bb_key,
            backbone_hf_id=bb_hf_id,
            precision="bf16",
            use_grad_scaler=False,
            sdpa_backends=("FLASH_ATTENTION", "EFFICIENT_ATTENTION"),
            disable_gqa_in_sdpa=False,
            use_flash_attn=True,
            use_grad_checkpointing=gc_on,
            gc_skip_layers=10 if gc_on else 0,
            training_mode="lora_ddp" if is_multi else "lora_single",
            fsdp_sharding="NONE",
            use_chunked_ce=True,
            ce_chunk_size=512,
            lora_r=r_val,
            lora_alpha=a_val,
            lora_dropout=0.05,
            lora_targets=targets,
            max_seq_len=seq_val,
            micro_batch_tokens=mb_tok,
            global_batch_tokens=global_batch_tokens,
            grad_accum=grad_accum,
            sft_lr=1.0e-4,
            dpo_lr=5.0e-6,
            rl_lr=2.0e-6,
            optimizer_name="adamw_fused",
            load_in_4bit=False,
        )

    if tier in ("a100_80", "h100_80"):
        use_full_single = bool(full_ft_single) and not is_multi
        use_fsdp = (not use_full_single) and ((full_weight is True) or (full_weight is None and is_multi))
        is_full_ft = use_fsdp or use_full_single
        r_val = int(lora_r) if lora_r is not None else 64
        a_val = int(lora_alpha) if lora_alpha is not None else (r_val * 2)
        default_seq = 8192 if tier == "h100_80" else 4096
        seq_val = int(max_seq_len) if max_seq_len is not None else default_seq
        default_mb = 16384 if (tier == "h100_80" and (is_multi or not is_full_ft)) else 8192
        mb_tok = int(micro_batch_tokens) if (micro_batch_tokens and micro_batch_tokens > 0) else default_mb
        grad_accum = max(1, round(global_batch_tokens / float(mb_tok * gpu_count)))
        if use_grad_checkpointing is not None:
            gc_on = bool(use_grad_checkpointing)
        elif tier == "h100_80" and not is_full_ft:
            gc_on = False
        else:
            gc_on = True
        if use_full_single:
            t_mode = "full_single"
            opt_name = "adamw_8bit" if _has_bitsandbytes() else "adamw_fused"
        elif use_fsdp:
            t_mode = "full_fsdp"
            opt_name = "adamw_fused"
        elif is_multi:
            t_mode = "lora_ddp"
            opt_name = "adamw_fused"
        else:
            t_mode = "lora_single"
            opt_name = "adamw_fused"
        return GPUStrategy(
            name=tier,
            gpu_count=gpu_count,
            vram_gb_per_gpu=round(vram_gb or 80.0, 1),
            cc_major=cc_major or (9 if tier == "h100_80" else 8),
            cc_minor=cc_minor,
            backbone_key=bb_key,
            backbone_hf_id=bb_hf_id,
            precision="bf16",
            use_grad_scaler=False,
            sdpa_backends=("FLASH_ATTENTION", "EFFICIENT_ATTENTION"),
            disable_gqa_in_sdpa=False,
            use_flash_attn=True,
            use_grad_checkpointing=gc_on,
            gc_skip_layers=0,
            training_mode=t_mode,
            fsdp_sharding="FULL_SHARD" if use_fsdp else "NONE",
            use_chunked_ce=True,
            ce_chunk_size=1024,
            lora_r=0 if is_full_ft else r_val,
            lora_alpha=0 if is_full_ft else a_val,
            lora_dropout=0.0 if is_full_ft else 0.05,
            lora_targets=targets,
            max_seq_len=seq_val,
            micro_batch_tokens=mb_tok,
            global_batch_tokens=global_batch_tokens,
            grad_accum=grad_accum,
            sft_lr=8.0e-6 if is_full_ft else 1.0e-4,
            dpo_lr=2.0e-6 if is_full_ft else 5.0e-6,
            rl_lr=1.0e-6 if is_full_ft else 2.0e-6,
            optimizer_name=opt_name,
            load_in_4bit=False,
        )

    if tier == "l4_24":
        r_val = int(lora_r) if lora_r is not None else 32
        a_val = int(lora_alpha) if lora_alpha is not None else (r_val * 2)
        seq_val = int(max_seq_len) if max_seq_len is not None else 4096
        mb_tok = int(micro_batch_tokens) if (micro_batch_tokens and micro_batch_tokens > 0) else 4096
        gc_on = True if use_grad_checkpointing is None else bool(use_grad_checkpointing)
        return GPUStrategy(
            name="l4_24",
            gpu_count=gpu_count,
            vram_gb_per_gpu=round(vram_gb or 24.0, 1),
            cc_major=cc_major or 8,
            cc_minor=cc_minor,
            backbone_key=bb_key,
            backbone_hf_id=bb_hf_id,
            precision="bf16",
            use_grad_scaler=False,
            sdpa_backends=("FLASH_ATTENTION", "EFFICIENT_ATTENTION"),
            disable_gqa_in_sdpa=False,
            use_flash_attn=True,
            use_grad_checkpointing=gc_on,
            gc_skip_layers=4 if gc_on else 0,
            training_mode="lora_ddp" if is_multi else "lora_single",
            fsdp_sharding="NONE",
            use_chunked_ce=True,
            ce_chunk_size=512,
            lora_r=r_val,
            lora_alpha=a_val,
            lora_dropout=0.05,
            lora_targets=targets,
            max_seq_len=seq_val,
            micro_batch_tokens=mb_tok,
            global_batch_tokens=global_batch_tokens,
            grad_accum=max(1, round(global_batch_tokens / float(mb_tok * gpu_count))),
            sft_lr=1.0e-4,
            dpo_lr=5.0e-6,
            rl_lr=2.0e-6,
            optimizer_name="adamw_fused",
            load_in_4bit=False,
        )

    if tier == "t4_16":
        r_val = int(lora_r) if lora_r is not None else 16
        a_val = int(lora_alpha) if lora_alpha is not None else (r_val * 2)
        seq_val = int(max_seq_len) if max_seq_len is not None else 3072
        mb_tok = int(micro_batch_tokens) if (micro_batch_tokens and micro_batch_tokens > 0) else 4096
        gc_on = True if use_grad_checkpointing is None else bool(use_grad_checkpointing)
        return GPUStrategy(
            name="t4_16",
            gpu_count=gpu_count,
            vram_gb_per_gpu=round(vram_gb or 16.0, 1),
            cc_major=cc_major or 7,
            cc_minor=cc_minor or 5,
            backbone_key=bb_key,
            backbone_hf_id=bb_hf_id,
            precision="fp16",
            use_grad_scaler=True,
            sdpa_backends=("EFFICIENT_ATTENTION",),
            disable_gqa_in_sdpa=True,
            use_flash_attn=False,
            use_grad_checkpointing=gc_on,
            gc_skip_layers=0,
            training_mode="lora_ddp" if is_multi else "lora_single",
            fsdp_sharding="NONE",
            use_chunked_ce=True,
            ce_chunk_size=256,
            lora_r=r_val,
            lora_alpha=a_val,
            lora_dropout=0.05,
            lora_targets=targets,
            max_seq_len=seq_val,
            micro_batch_tokens=mb_tok,
            global_batch_tokens=global_batch_tokens,
            grad_accum=max(1, round(global_batch_tokens / float(mb_tok * gpu_count))),
            sft_lr=1.0e-4,
            dpo_lr=5.0e-6,
            rl_lr=2.0e-6,
            optimizer_name="paged_adamw_8bit",
            load_in_4bit=True,
        )

    # CPU fallback (unit tests / dry-run)
    r_val = int(lora_r) if lora_r is not None else 16
    a_val = int(lora_alpha) if lora_alpha is not None else (r_val * 2)
    seq_val = int(max_seq_len) if max_seq_len is not None else 2048
    mb_tok = int(micro_batch_tokens) if (micro_batch_tokens and micro_batch_tokens > 0) else 2048
    return GPUStrategy(
        name="cpu",
        gpu_count=1,
        vram_gb_per_gpu=0.0,
        cc_major=0,
        cc_minor=0,
        backbone_key=bb_key,
        backbone_hf_id=bb_hf_id,
        precision="fp32",
        use_grad_scaler=False,
        sdpa_backends=(),
        disable_gqa_in_sdpa=False,
        use_flash_attn=False,
        use_grad_checkpointing=False if use_grad_checkpointing is None else bool(use_grad_checkpointing),
        gc_skip_layers=0,
        training_mode="lora_single",
        fsdp_sharding="NONE",
        use_chunked_ce=True,
        ce_chunk_size=256,
        lora_r=r_val,
        lora_alpha=a_val,
        lora_dropout=0.0,
        lora_targets=targets,
        max_seq_len=seq_val,
        micro_batch_tokens=mb_tok,
        global_batch_tokens=8192,
        grad_accum=max(1, round(8192 / float(mb_tok))),
        sft_lr=1.0e-4,
        dpo_lr=5.0e-6,
        rl_lr=2.0e-6,
        optimizer_name="adamw",
        load_in_4bit=False,
    )


# =============================================================================
# 3. Tekken-Safe Differential Weighted Span Tokenization & Parity Check
# =============================================================================

@dataclass(frozen=True)
class WeightedSpan:
    start: int
    end: int
    weight: float
    segment: str
    is_corrective: bool = False


def _canonical_bucket(
    segment: str,
    is_corrective: bool = False,
    *,
    orthogonal_tags: bool = False,
) -> str:
    if is_corrective and not orthogonal_tags:
        return "corrective"
    low = (segment or "context").lower().strip()
    if low in ("think",):
        return "think"
    if low in ("say", "say_critical", "dialogue", "negotiation"):
        return "say"
    if low in ("meta", "q", "query", "project", "task"):
        return "meta"
    if low in ("act", "action"):
        return "act"
    if low in ("eot",):
        return "eot"
    if low in ("corrective",):
        return "act" if orthogonal_tags else "corrective"
    return "context"


def _classify_model_line(line: str) -> Tuple[str, float]:
    """Map a single model-emitted DSL line to `(segment_name, base_weight)` per Plan §4."""
    if line.startswith("<think>"):
        return "think", SEGMENT_WEIGHTS["think"]
    if line.startswith("<say>") or line.startswith("<say @"):
        if CRITICAL_NEGOTIATION_RE.search(line):
            return "say_critical", SEGMENT_WEIGHTS["say_critical"]
        return "say", SEGMENT_WEIGHTS["say"]
    if line.startswith("<meta>") or line.startswith("<q>"):
        seg = "meta" if line.startswith("<meta>") else "q"
        return seg, SEGMENT_WEIGHTS[seg]
    if line.startswith("<act>"):
        return "act", SEGMENT_WEIGHTS["act"]
    if line.strip() == "<eot>":
        return "eot", SEGMENT_WEIGHTS["eot"]
    return "context", 0.0


def _coerce_weighted_span(raw: Any, text_len: int, text: str = "") -> Optional[WeightedSpan]:
    """Normalize a weighted span from `omega_v7/serialize_omega.py` (dict, 3-list, or dataclass)."""
    if isinstance(raw, WeightedSpan):
        s, e, w, seg, corr = raw.start, raw.end, raw.weight, raw.segment, raw.is_corrective
    elif isinstance(raw, dict):
        s = int(raw.get("start", raw.get("s", 0)))
        e = int(raw.get("end", raw.get("e", 0)))
        seg = str(raw.get("segment", raw.get("kind", raw.get("tag", ""))))
        w = float(raw.get("weight", raw.get("w", SEGMENT_WEIGHTS.get(seg, 1.0))))
        corr = bool(raw.get("is_corrective", raw.get("corrective", False)))
    elif isinstance(raw, (list, tuple)) and len(raw) >= 3:
        s = int(raw[0])
        e = int(raw[1])
        w = float(raw[2])
        seg = str(raw[3]) if len(raw) >= 4 else ""
        corr = bool(raw[4]) if len(raw) >= 5 else False
    else:
        return None

    s = max(0, min(text_len, s))
    e = max(0, min(text_len, e))
    if e <= s:
        return None
    w = max(0.0, min(CORRECTIVE_WEIGHT_CAP, float(w)))
    if not seg:
        if w <= 0.0:
            seg = "context"
        elif text:
            snippet = text[s:e].lstrip()
            inferred_seg, base_w = _classify_model_line(snippet)
            seg = inferred_seg if inferred_seg != "context" else "act"
            if base_w > 0.0 and w > base_w + 1e-4:
                corr = True
                w = min(w, base_w * CORRECTIVE_EXTRA_MULT_CAP)
        else:
            seg = "act"
    elif corr:
        base_w = float(SEGMENT_WEIGHTS.get(seg, 0.0))
        if base_w > 0.0:
            w = min(w, base_w * CORRECTIVE_EXTRA_MULT_CAP)
    return WeightedSpan(start=s, end=e, weight=w, segment=seg, is_corrective=corr)


def derive_weighted_spans_from_lines(
    lines: Sequence[str],
    *,
    masked_turn_indices: Optional[Iterable[int]] = None,
    corrective_turn_indices: Optional[Iterable[int]] = None,
    ctx_until: int = 0,
    replayed_line_indices: Optional[Iterable[int]] = None,
) -> Tuple[str, List[WeightedSpan]]:
    """Build exact Plan §4 weighted character spans from raw DSL lines.

    Rules:
      - Context (`<obs>...</obs>`, `<world>...</world>`, `<mem>...</mem>`, `<d>`, `<res>`, `<ev>`,
        `<chat ...>`), background `pre_do` `<act>` (not followed by `<eot>`), lines before
        `ctx_until`, `replayed_line_indices`, and `masked_turn_indices` get weight `0.0`.
      - Model-emitted lines get Plan §4 weights:
          think=0.45, say=0.80 (critical=1.20), meta/q=1.10, act=1.40, eot=1.00.
      - First verified corrective turn after a masked failure (or listed in `corrective_turn_indices`)
        gets `x 1.25` capped at `1.75`.
    """
    masked_turns: Set[int] = {int(t) for t in (masked_turn_indices or ())}
    corrective_turns: Set[int] = {int(t) for t in (corrective_turn_indices or ())}
    replayed_lines: Set[int] = {int(i) for i in (replayed_line_indices or ())}

    # Automatically mark the first non-masked turn right after a masked failed turn as corrective
    for mt in sorted(masked_turns):
        if (mt + 1) not in masked_turns:
            corrective_turns.add(mt + 1)

    clean_lines = [str(ln).rstrip("\r\n") for ln in lines]
    spans: List[WeightedSpan] = []
    pos = 0
    n_lines = len(clean_lines)

    in_env_close: Optional[str] = None
    in_turn = False
    turn_counter = 0
    cur_turn_idx = -1

    for i, ln in enumerate(clean_lines):
        line_len = len(ln) + 1  # trailing '\n'
        span_start = pos
        span_end = pos + line_len
        pos = span_end

        if in_env_close is not None:
            if in_env_close in ln:
                in_env_close = None
            if in_turn:
                in_turn = False
                turn_counter += 1
            spans.append(WeightedSpan(span_start, span_end, 0.0, "context", False))
            continue

        opened_env = False
        for open_tag, close_tag in ENV_BLOCK_OPEN_TO_CLOSE:
            if ln.startswith(open_tag):
                opened_env = True
                if close_tag not in ln[len(open_tag):]:
                    in_env_close = close_tag
                break
        if opened_env:
            if in_turn:
                in_turn = False
                turn_counter += 1
            spans.append(WeightedSpan(span_start, span_end, 0.0, "context", False))
            continue

        is_model = ln.startswith(MODEL_LINE_PREFIXES)
        if is_model and ln.startswith("<act>"):
            # Background pre_do <act> is never followed by <eot> -> never supervised
            next_is_eot = (i + 1 < n_lines) and (clean_lines[i + 1].strip() == "<eot>")
            if not next_is_eot:
                is_model = False

        if not is_model:
            if in_turn:
                in_turn = False
                turn_counter += 1
            seg_tag = "replayed" if (i < ctx_until or i in replayed_lines) else "context"
            spans.append(WeightedSpan(span_start, span_end, 0.0, seg_tag, False))
            continue

        if not in_turn:
            in_turn = True
            cur_turn_idx = turn_counter

        if i < ctx_until or i in replayed_lines:
            spans.append(WeightedSpan(span_start, span_end, 0.0, "replayed", False))
        elif cur_turn_idx in masked_turns:
            spans.append(WeightedSpan(span_start, span_end, 0.0, "failed", False))
        else:
            seg_name, base_w = _classify_model_line(ln)
            is_corr = cur_turn_idx in corrective_turns
            eff_w = min(CORRECTIVE_WEIGHT_CAP, base_w * CORRECTIVE_TURN_MULTIPLIER) if is_corr else base_w
            spans.append(WeightedSpan(span_start, span_end, round(eff_w, 6), seg_name, is_corr))

        if ln.strip() == "<eot>":
            in_turn = False
            turn_counter += 1

    text = ("\n".join(clean_lines) + "\n") if clean_lines else ""
    return text, spans


def extract_text_and_weighted_spans(record: Dict[str, Any]) -> Tuple[str, List[WeightedSpan]]:
    """Consume `weighted_spans` from `omega_v7/serialize_omega.py`, or derive them cleanly."""
    if "text" in record and isinstance(record.get("weighted_spans"), list):
        text = str(record["text"])
        parsed = [
            ws
            for raw in record["weighted_spans"]
            if (ws := _coerce_weighted_span(raw, len(text), text=text)) is not None
        ]
        parsed.sort(key=lambda sp: (sp.start, sp.end))
        return text, parsed

    if _SERIALIZE_OMEGA is not None and hasattr(_SERIALIZE_OMEGA, "serialize_record"):
        try:
            ser = _SERIALIZE_OMEGA.serialize_record(record)
            if isinstance(ser, dict) and "text" in ser and isinstance(ser.get("weighted_spans"), list):
                text = str(ser["text"])
                parsed = [
                    ws
                    for raw in ser["weighted_spans"]
                    if (ws := _coerce_weighted_span(raw, len(text), text=text)) is not None
                ]
                parsed.sort(key=lambda sp: (sp.start, sp.end))
                return text, parsed
        except Exception:
            pass

    masked = record.get("masked_turn_indices")
    corrective = record.get("corrective_turn_indices")
    ctx_until = int(record.get("ctx_until", 0) or 0)
    replayed = record.get("replayed_line_indices")

    if "stream" in record and record["stream"] is not None:
        raw_s = record["stream"]
        lines = [str(x) for x in raw_s] if isinstance(raw_s, list) else str(raw_s).rstrip("\n").split("\n")
        return derive_weighted_spans_from_lines(
            lines,
            masked_turn_indices=masked,
            corrective_turn_indices=corrective,
            ctx_until=ctx_until,
            replayed_line_indices=replayed,
        )

    if "text" in record and record["text"] is not None:
        raw_t = str(record["text"])
        if not raw_t:
            return "", []
        lines = raw_t.rstrip("\n").split("\n")
        return derive_weighted_spans_from_lines(
            lines,
            masked_turn_indices=masked,
            corrective_turn_indices=corrective,
            ctx_until=ctx_until,
            replayed_line_indices=replayed,
        )

    raise KeyError("Record must provide 'text' (with optional 'weighted_spans') or 'stream'")


def tokenize_weighted_spans_no_bos(
    tok: Any,
    text: str,
    weighted_spans: Sequence[WeightedSpan],
    *,
    orthogonal_tags: bool = False,
    return_corr_mask: bool = False,
) -> Any:
    """Tekken-safe span tokenization (NEVER uses `return_offsets_mapping=True`).

    Merges adjacent spans with identical `(weight, segment, is_corrective)` so tokenization
    happens at exact semantic boundaries, assigning `label = -100` & `weight = 0.0` to all
    context/replayed/failed/masked regions.
    When `orthogonal_tags=True`, corrective spans retain their primary tag (`think|say|meta|act|eot`).
    When `return_corr_mask=True`, returns a 5-tuple `(ids, labels, weights, seg_names, corr_flags)`.
    """
    ordered = sorted(
        (sp for sp in weighted_spans if sp.end > sp.start),
        key=lambda sp: (sp.start, sp.end),
    )

    # Partition [0, len(text)) into non-overlapping contiguous segments
    segments: List[Tuple[int, int, float, str, bool]] = []
    cursor = 0
    for sp in ordered:
        s = max(cursor, min(len(text), sp.start))
        e = max(s, min(len(text), sp.end))
        if s > cursor:
            segments.append((cursor, s, 0.0, "context", False))
        if e > s:
            segments.append((s, e, float(sp.weight), sp.segment, sp.is_corrective))
            cursor = e
    if cursor < len(text):
        segments.append((cursor, len(text), 0.0, "context", False))

    # Coalesce adjacent zero-weight or identical-attribute spans to minimize artificial BPE boundary splits
    merged: List[Tuple[int, int, float, str, bool]] = []
    for s, e, w, seg, corr in segments:
        bucket = "context" if w <= 0.0 else _canonical_bucket(seg, corr, orthogonal_tags=orthogonal_tags)
        eff_corr = bool(corr) if w > 0.0 else False
        if merged and merged[-1][1] == s and merged[-1][2] == w and merged[-1][3] == bucket and merged[-1][4] == eff_corr:
            prev = merged[-1]
            merged[-1] = (prev[0], e, w, bucket, eff_corr)
        else:
            merged.append((s, e, w, bucket, eff_corr))

    ids: List[int] = []
    labels: List[int] = []
    weights: List[float] = []
    seg_names: List[str] = []
    corr_flags: List[int] = []

    for s, e, w, bucket, is_corr in merged:
        chunk = text[s:e]
        if not chunk:
            continue
        piece_ids = tok.encode(chunk, add_special_tokens=False)
        ids.extend(piece_ids)
        if w > 0.0:
            labels.extend(piece_ids)
            weights.extend([float(w)] * len(piece_ids))
            seg_names.extend([bucket] * len(piece_ids))
            corr_flags.extend([1 if is_corr else 0] * len(piece_ids))
        else:
            labels.extend([-100] * len(piece_ids))
            weights.extend([0.0] * len(piece_ids))
            seg_names.extend(["context"] * len(piece_ids))
            corr_flags.extend([0] * len(piece_ids))

    if return_corr_mask:
        return ids, labels, weights, seg_names, corr_flags
    return ids, labels, weights, seg_names


def verify_weighted_span_token_parity(
    tok: Any,
    records: Sequence[Dict[str, Any]],
    *,
    sample_size: int = 64,
    strict: bool = False,
) -> Dict[str, Any]:
    """Verify exact token-ID parity between Tekken-safe weighted span tokenization and full-text encode."""
    checked = 0
    exact_matches = 0
    max_len_diff = 0
    total_abs_diff = 0
    total_full_tokens = 0

    for rec in records[:sample_size]:
        text, wspans = extract_text_and_weighted_spans(rec)
        if not text:
            continue
        span_ids, _, _, _ = tokenize_weighted_spans_no_bos(tok, text, wspans)
        full_ids = tok.encode(text, add_special_tokens=False)
        checked += 1
        total_full_tokens += len(full_ids)
        if span_ids == full_ids:
            exact_matches += 1
        diff = abs(len(span_ids) - len(full_ids))
        max_len_diff = max(max_len_diff, diff)
        total_abs_diff += diff

    exact_rate = exact_matches / float(max(1, checked))
    drift_pct = (100.0 * total_abs_diff / float(max(1, total_full_tokens))) if checked else 0.0
    report = {
        "checked": checked,
        "exact_matches": exact_matches,
        "exact_match_rate": round(exact_rate, 6),
        "max_len_diff": max_len_diff,
        "token_drift_pct": round(drift_pct, 6),
        "ok": (checked == 0) or (exact_matches == checked),
    }
    if strict and checked > 0 and exact_matches < checked:
        raise AssertionError(
            f"Tekken span-vs-full tokenization parity FAILED: {exact_matches}/{checked} exact "
            f"(max_len_diff={max_len_diff}, drift={drift_pct:.4f}%)"
        )
    return report


def build_weighted_sliding_windows(
    body_ids: Sequence[int],
    body_labels: Sequence[int],
    body_weights: Sequence[float],
    body_segments: Sequence[str],
    *,
    body_corr_mask: Optional[Sequence[int]] = None,
    bos_id: int,
    max_seq_len: int,
    overlap_tokens: int = 256,
) -> List[Dict[str, Any]]:
    """Build BOS-prefixed sliding windows where overlap tokens have weight 0.0 and label -100."""
    if max_seq_len < 2:
        raise ValueError(f"max_seq_len must be >= 2, got {max_seq_len}")
    L = len(body_ids)
    if L == 0:
        return []
    b_corr = list(body_corr_mask) if body_corr_mask is not None else [0] * L
    cap = max_seq_len - 1
    overlap = max(0, min(int(overlap_tokens), cap - 1))
    windows: List[Dict[str, Any]] = []

    prev_end = 0
    while prev_end < L:
        if prev_end == 0:
            start = 0
            end = min(L, cap)
            w_ids = [bos_id] + list(body_ids[start:end])
            w_labels = [-100] + list(body_labels[start:end])
            w_weights = [0.0] + list(body_weights[start:end])
            w_segs = ["context"] + list(body_segments[start:end])
            w_corr = [0] + list(b_corr[start:end])
        else:
            start = max(0, prev_end - overlap)
            end = min(L, start + cap)
            prefix_len = prev_end - start
            w_ids = [bos_id] + list(body_ids[start:end])
            w_labels = [-100] + ([-100] * prefix_len) + list(body_labels[prev_end:end])
            w_weights = [0.0] + ([0.0] * prefix_len) + list(body_weights[prev_end:end])
            w_segs = ["context"] + (["context"] * prefix_len) + list(body_segments[prev_end:end])
            w_corr = [0] + ([0] * prefix_len) + list(b_corr[prev_end:end])

        # Shift-aligned weight sum (positions 1..L-1 are prediction targets)
        w_sum = sum(w for lbl, w in zip(w_labels[1:], w_weights[1:]) if lbl != -100 and w > 0.0)
        n_sup = sum(1 for lbl, w in zip(w_labels[1:], w_weights[1:]) if lbl != -100 and w > 0.0)
        if n_sup > 0 and w_sum > 0.0:
            windows.append({
                "ids": w_ids,
                "labels": w_labels,
                "weights": w_weights,
                "segments": w_segs,
                "corr_mask": w_corr,
                "n_sup": n_sup,
                "weight_sum": round(w_sum, 6),
            })
        if end >= L:
            break
        prev_end = end
    return windows


_ACT_SPECIAL_RE = re.compile(r"expect:|n=\d+|\$[bec]\d+|@[a-z0-9_]+|tag:[a-z0-9_/]+")
_ACT_IDENT_RE = re.compile(r"[a-z_][a-z0-9_]*")
_ACT_CONTROL_KW: Set[str] = {
    "seq", "if", "then", "else", "repeat", "routine", "blueprint", "do",
    "true", "false", "in", "and", "or", "not", "at", "to", "from", "with",
}


def highlight_act_critical_spans(
    text: str,
    weighted_spans: Sequence[WeightedSpan],
    *,
    boost_factor: float = 1.25,
    weight_cap: float = 2.25,
) -> List[WeightedSpan]:
    """Boost verb, item/block/blueprint name, `n=K`, `$b/$e/$c/@`, and `expect:` tokens inside `<act>`.

    Preserves exact character coverage `[0, len(text))` and leaves non-`<act>` or zero-weight
    spans untouched so Tekken-safe span tokenization parity remains exact.
    """
    bf = max(1.0, float(boost_factor))
    cap = max(float(weight_cap), 0.0)
    if bf <= 1.0 + 1e-9:
        return list(weighted_spans)

    out: List[WeightedSpan] = []
    for sp in weighted_spans:
        s, e, w, seg, corr = sp.start, sp.end, float(sp.weight), sp.segment, sp.is_corrective
        if w <= 0.0 or e <= s or _canonical_bucket(seg, False) != "act":
            out.append(sp)
            continue
        snippet = text[s:e]
        prefix_m = re.match(r"^\s*<act>\s*", snippet)
        if not prefix_m:
            out.append(sp)
            continue

        body_start = prefix_m.end()
        intervals: List[Tuple[int, int]] = []

        # 1. Explicit structural tokens: expect:, n=K, $b/$e/$c refs, @place, tag:...
        for m in _ACT_SPECIAL_RE.finditer(snippet, body_start):
            intervals.append((m.start(), m.end()))

        # 2. Verbs, blueprint/item/block names after `<act>` (and after `;` / `{` / `then` / `do`)
        expect_pos = snippet.find("expect:", body_start)
        stmt_end = expect_pos if expect_pos >= 0 else len(snippet)
        stmt_text = snippet[body_start:stmt_end]

        awaiting_verb = True
        awaiting_arg_name = False
        awaiting_bp_name = False
        for m in re.finditer(r"expect:|bp=|[a-z_][a-z0-9_]*|[;{}]", stmt_text):
            tok_txt = m.group(0)
            ms = body_start + m.start()
            me = body_start + m.end()
            if tok_txt in (";", "{", "}"):
                awaiting_verb = True
                awaiting_arg_name = False
                awaiting_bp_name = False
                continue
            if tok_txt == "bp=":
                awaiting_bp_name = True
                continue
            if awaiting_bp_name:
                intervals.append((ms, me))
                awaiting_bp_name = False
                continue
            if awaiting_verb:
                if tok_txt in ("seq", "if", "repeat", "routine", "do", "then", "else"):
                    continue
                if tok_txt == "blueprint":
                    intervals.append((ms, me))
                    awaiting_bp_name = True
                    awaiting_verb = False
                    continue
                if (not _ACT_CATALOG_VERBS) or (tok_txt in _ACT_CATALOG_VERBS):
                    intervals.append((ms, me))
                    awaiting_verb = False
                    awaiting_arg_name = True
                    continue
            if awaiting_arg_name:
                if tok_txt not in _ACT_CONTROL_KW:
                    # Skip key=value prefixes like `dir=...` handled separately
                    if me < len(snippet) and snippet[me : me + 1] == "=":
                        awaiting_arg_name = True
                    else:
                        intervals.append((ms, me))
                        awaiting_arg_name = False
                continue
            if tok_txt in _ACT_CATALOG_NAMES:
                intervals.append((ms, me))

        # 3. Also highlight MC item/block/mob names inside `expect:` metrics (e.g. have(oak_log))
        if expect_pos >= 0:
            for m in _ACT_IDENT_RE.finditer(snippet, expect_pos + len("expect:")):
                tok_txt = m.group(0)
                if tok_txt in _ACT_CATALOG_NAMES or ("_" in tok_txt and tok_txt not in _ACT_CONTROL_KW):
                    intervals.append((m.start(), m.end()))

        if not intervals:
            out.append(sp)
            continue

        # Merge overlapping/adjacent critical intervals
        intervals.sort()
        merged_iv: List[Tuple[int, int]] = []
        for a, b in intervals:
            a = max(0, min(len(snippet), a))
            b = max(a, min(len(snippet), b))
            if b <= a:
                continue
            if merged_iv and a <= merged_iv[-1][1]:
                merged_iv[-1] = (merged_iv[-1][0], max(merged_iv[-1][1], b))
            else:
                merged_iv.append((a, b))

        boosted_w = round(min(cap, max(w, w * bf)), 6)
        cursor = 0
        for a, b in merged_iv:
            if a > cursor:
                out.append(WeightedSpan(s + cursor, s + a, w, seg, corr))
            out.append(WeightedSpan(s + a, s + b, boosted_w, seg, corr))
            cursor = b
        if cursor < len(snippet):
            out.append(WeightedSpan(s + cursor, e, w, seg, corr))
    return out


def encode_weighted_record(
    tok: Any,
    record: Dict[str, Any],
    *,
    max_seq_len: int = 4096,
    overlap_tokens: int = 256,
    boost_act_critical: bool = False,
    orthogonal_tags: bool = False,
) -> List[Dict[str, Any]]:
    text, wspans = extract_text_and_weighted_spans(record)
    if not text or not wspans:
        return []
    if boost_act_critical:
        wspans = highlight_act_critical_spans(text, wspans)
    bos_id = int(tok.bos_token_id) if getattr(tok, "bos_token_id", None) is not None else 1
    b_ids, b_lbl, b_w, b_seg, b_corr = tokenize_weighted_spans_no_bos(
        tok,
        text,
        wspans,
        orthogonal_tags=orthogonal_tags,
        return_corr_mask=True,
    )
    return build_weighted_sliding_windows(
        b_ids,
        b_lbl,
        b_w,
        b_seg,
        body_corr_mask=b_corr,
        bos_id=bos_id,
        max_seq_len=max_seq_len,
        overlap_tokens=overlap_tokens,
    )


# =============================================================================
# 4. Differential Weighted Cross-Entropy Loss (`compute_weighted_ce_loss`)
# =============================================================================

SEG_NAME_TO_ID: Dict[str, int] = {
    "context": 0,
    "think": 1,
    "say": 2,
    "meta": 3,
    "act": 4,
    "eot": 5,
    "corrective": 6,
}
ID_TO_SEG_NAME: Dict[int, str] = {v: k for k, v in SEG_NAME_TO_ID.items()}


def compute_bucket_weight_multipliers(
    bucket_weights: Dict[str, float],
    *,
    corrective_max_share: float = 0.20,
    act_min_share: float = 0.35,
) -> Dict[str, float]:
    """Compute per-bucket scalar multipliers preserving total weight while enforcing share bounds.

    Guarantees (whenever >= 2 tracked buckets are present with positive weight):
      - `corrective` share <= `corrective_max_share` (hard cap, default 0.20)
      - `act` share >= `act_min_share` (default 0.35) whenever `act` is present (and feasible
        with `corrective_max_share`; if only `act` + `corrective` exist, `corrective` stays
        capped and `act` gets the remainder `1 - c_max`).
      - Missing buckets are skipped cleanly with zero NaN/Inf.
      - Total active weight sum is preserved exactly so effective LR scale stays invariant.
    """
    present = {
        b: float(v)
        for b in TRACKED_SEGMENT_BUCKETS
        if (v := float(bucket_weights.get(b, 0.0))) > 0.0 and math.isfinite(v)
    }
    if len(present) <= 1:
        return {b: 1.0 for b in TRACKED_SEGMENT_BUCKETS}

    total_w = sum(present.values())
    if total_w <= 0.0 or not math.isfinite(total_w):
        return {b: 1.0 for b in TRACKED_SEGMENT_BUCKETS}

    c_max = max(0.0, min(0.999999, float(corrective_max_share)))
    a_min = max(0.0, min(1.0, float(act_min_share)))

    shares = {b: w / total_w for b, w in present.items()}

    def _cap_corrective(cur: Dict[str, float], fixed_keys: Set[str]) -> None:
        if "corrective" not in cur or cur["corrective"] <= c_max:
            return
        others = [k for k in cur if k != "corrective" and k not in fixed_keys]
        if not others:
            return
        other_sum = sum(cur[k] for k in others)
        fixed_sum = sum(cur[k] for k in fixed_keys)
        rem = max(0.0, 1.0 - fixed_sum - c_max)
        cur["corrective"] = c_max
        fixed_keys.add("corrective")
        if other_sum > 0.0:
            for k in others:
                cur[k] = rem * (cur[k] / other_sum)
        else:
            for k in others:
                cur[k] = rem / float(len(others))

    fixed: Set[str] = set()
    # Step 1: cap corrective first so it cannot dominate remaining redistribution
    _cap_corrective(shares, fixed)

    # Step 2: floor act share >= act_min_share
    if "act" in shares and shares["act"] < a_min:
        if "corrective" in fixed:
            others = [k for k in shares if k not in ("act", "corrective")]
            a_target = min(a_min, max(0.0, 1.0 - shares["corrective"]))
            if not others:
                shares["act"] = max(0.0, 1.0 - shares["corrective"])
            else:
                other_sum = sum(shares[k] for k in others)
                rem = max(0.0, 1.0 - shares["corrective"] - a_target)
                shares["act"] = a_target
                if other_sum > 0.0:
                    for k in others:
                        shares[k] = rem * (shares[k] / other_sum)
                else:
                    for k in others:
                        shares[k] = rem / float(len(others))
            fixed.add("act")
        else:
            others = [k for k in shares if k != "act"]
            other_sum = sum(shares[k] for k in others)
            rem = max(0.0, 1.0 - a_min)
            shares["act"] = a_min
            fixed.add("act")
            if other_sum > 0.0:
                for k in others:
                    shares[k] = rem * (shares[k] / other_sum)
            else:
                for k in others:
                    shares[k] = rem / float(len(others))
            # Re-check corrective in case scaling non-act up pushed corrective above c_max
            _cap_corrective(shares, fixed)

    # Step 3: re-normalize shares to sum to exact 1.0 (handles rounding edge cases)
    s_tot = sum(shares.values())
    if s_tot <= 0.0 or not math.isfinite(s_tot):
        return {b: 1.0 for b in TRACKED_SEGMENT_BUCKETS}

    out: Dict[str, float] = {}
    for b in TRACKED_SEGMENT_BUCKETS:
        if b in present:
            target_w = (shares[b] / s_tot) * total_w
            mult = target_w / present[b]
            out[b] = mult if math.isfinite(mult) and mult >= 0.0 else 1.0
        else:
            out[b] = 1.0
    return out


def rebalance_bucket_weights_pure(
    weights: Sequence[float],
    segments: Sequence[str],
    labels: Optional[Sequence[int]] = None,
    *,
    corrective_max_share: float = 0.20,
    act_min_share: float = 0.35,
) -> List[float]:
    """Pure-Python bucket-balanced token weight rebalancer (zero NaN/Inf, preserves weight sum)."""
    n = len(weights)
    assert len(segments) == n
    if labels is not None:
        assert len(labels) == n
    b_totals: Dict[str, float] = {b: 0.0 for b in TRACKED_SEGMENT_BUCKETS}
    buckets: List[str] = []
    for i in range(n):
        w = float(weights[i])
        lbl = int(labels[i]) if labels is not None else 0
        b = segments[i] if segments[i] in b_totals else _canonical_bucket(segments[i])
        buckets.append(b)
        if lbl != -100 and w > 0.0 and b in b_totals:
            b_totals[b] += w

    mults = compute_bucket_weight_multipliers(
        b_totals,
        corrective_max_share=corrective_max_share,
        act_min_share=act_min_share,
    )
    out: List[float] = []
    for i in range(n):
        w = float(weights[i])
        lbl = int(labels[i]) if labels is not None else 0
        if lbl == -100 or w <= 0.0:
            out.append(0.0)
        else:
            out.append(w * mults.get(buckets[i], 1.0))
    return out


def rebalance_bucket_weights_torch(
    w_sup: Any,
    seg_sup: Any,
    *,
    corrective_max_share: float = 0.20,
    act_min_share: float = 0.35,
) -> Tuple[Any, Dict[str, float]]:
    """Rebalance supervised 1D token weights tensor `[N_sup]` by bucket IDs `[N_sup]`."""
    if not HAS_TORCH or seg_sup is None or int(w_sup.numel()) == 0:
        return w_sup, {b: 1.0 for b in TRACKED_SEGMENT_BUCKETS}
    w_f = w_sup.float()
    b_sum_t = torch.zeros((len(SEG_NAME_TO_ID),), dtype=torch.float64, device=w_f.device)
    valid = (seg_sup >= 0) & (seg_sup < len(SEG_NAME_TO_ID))
    idx = torch.where(valid, seg_sup.long(), torch.zeros_like(seg_sup, dtype=torch.long))
    vals = torch.where(valid, w_f.double(), torch.zeros_like(w_f, dtype=torch.float64))
    b_sum_t.scatter_add_(0, idx, vals)
    b_sums_cpu = b_sum_t.detach().cpu().tolist()
    b_totals = {b: float(b_sums_cpu[SEG_NAME_TO_ID[b]]) for b in TRACKED_SEGMENT_BUCKETS}
    mults = compute_bucket_weight_multipliers(
        b_totals,
        corrective_max_share=corrective_max_share,
        act_min_share=act_min_share,
    )
    lut = torch.ones((len(SEG_NAME_TO_ID),), dtype=w_f.dtype, device=w_f.device)
    for b, m in mults.items():
        lut[SEG_NAME_TO_ID[b]] = float(m)
    return w_f * lut[idx], mults


class EMALossShareBalancer:
    """Adaptive EMA CE-loss-share balancer with exact total-weight invariance & corrective CE cap.

    Tracks the raw *unweighted* mean token CE $\\hat{\\ell}_b$ for each primary tag bucket
    (`think|say|meta|act|eot`) and computes per-bucket multipliers $m_b \\in [m_{\\min}, m_{\\max}]$
    so expected weighted CE shares match `targets` (default: `act=0.45, meta=0.15, think=0.20,
    say=0.15, eot=0.05`) while keeping $\\sum_b W_b m_b = \\sum_b W_b$.
    Also computes a smooth corrective damping multiplier `corr_mult` so corrective tokens never
    exceed `corrective_max_ce_share` (default `0.25`) of total weighted CE.
    """

    def __init__(
        self,
        targets: Optional[Dict[str, float]] = None,
        *,
        ema_decay: float = 0.95,
        ce_floor: float = 1e-3,
        mult_min: float = 0.25,
        mult_max: float = 4.0,
        corrective_max_ce_share: float = 0.25,
        corr_mult_min: float = 0.10,
    ) -> None:
        raw_t = dict(targets) if targets is not None else dict(EMA_LOSS_TARGET_SHARES)
        self.targets: Dict[str, float] = {
            b: max(0.0, float(raw_t.get(b, 0.0))) for b in PRIMARY_TAG_BUCKETS
        }
        self.ema_decay = max(0.0, min(0.999, float(ema_decay)))
        self.ce_floor = max(1e-6, float(ce_floor))
        self.mult_min = max(1e-4, float(mult_min))
        self.mult_max = max(self.mult_min, float(mult_max))
        self.corrective_max_ce_share = max(0.01, min(0.99, float(corrective_max_ce_share)))
        self.corr_mult_min = max(1e-3, min(1.0, float(corr_mult_min)))
        self.ema_ce: Dict[str, float] = {}
        self.ema_corr_ce: Optional[float] = None
        self.ema_noncorr_ce: Optional[float] = None
        self.updates: int = 0

    def _ema_step(self, prev: Optional[float], val: float) -> float:
        v = max(self.ce_floor, float(val))
        if prev is None or not math.isfinite(prev):
            return v
        return self.ema_decay * prev + (1.0 - self.ema_decay) * v

    def update(
        self,
        raw_ce_sum_by_bucket: Dict[str, float],
        tok_count_by_bucket: Dict[str, float],
        *,
        corr_raw_ce_sum: float = 0.0,
        corr_tok_count: float = 0.0,
        noncorr_raw_ce_sum: float = 0.0,
        noncorr_tok_count: float = 0.0,
    ) -> None:
        for b in PRIMARY_TAG_BUCKETS:
            cnt = float(tok_count_by_bucket.get(b, 0.0))
            ce_s = float(raw_ce_sum_by_bucket.get(b, 0.0))
            if cnt > 0.0 and math.isfinite(ce_s):
                self.ema_ce[b] = self._ema_step(self.ema_ce.get(b), max(0.0, ce_s) / cnt)
        if corr_tok_count > 0.0 and math.isfinite(corr_raw_ce_sum):
            self.ema_corr_ce = self._ema_step(self.ema_corr_ce, max(0.0, corr_raw_ce_sum) / float(corr_tok_count))
        if noncorr_tok_count > 0.0 and math.isfinite(noncorr_raw_ce_sum):
            self.ema_noncorr_ce = self._ema_step(
                self.ema_noncorr_ce, max(0.0, noncorr_raw_ce_sum) / float(noncorr_tok_count)
            )
        self.updates += 1

    def compute_multipliers(
        self,
        bucket_weights: Dict[str, float],
        *,
        corrective_weight_by_bucket: Optional[Dict[str, float]] = None,
    ) -> Tuple[Dict[str, float], float]:
        """Return `(bucket_mults, corr_mult)` preserving exact total active weight sum."""
        present = {
            b: float(bucket_weights.get(b, 0.0))
            for b in PRIMARY_TAG_BUCKETS
            if float(bucket_weights.get(b, 0.0)) > 0.0 and math.isfinite(float(bucket_weights.get(b, 0.0)))
        }
        out: Dict[str, float] = {b: 1.0 for b in TRACKED_SEGMENT_BUCKETS}
        if len(present) <= 1:
            return out, 1.0

        total_w = sum(present.values())
        t_sum = sum(self.targets.get(b, 0.0) for b in present)
        if total_w <= 0.0 or t_sum <= 0.0:
            return out, 1.0

        raw_desired: Dict[str, float] = {}
        for b, wb in present.items():
            t_norm = self.targets.get(b, 0.0) / t_sum
            l_hat = max(self.ce_floor, self.ema_ce.get(b, 1.0))
            raw_desired[b] = t_norm / l_hat

        z_des = sum(raw_desired.values())
        if z_des <= 0.0 or not math.isfinite(z_des):
            return out, 1.0

        # Waterfilling clip + exact sum-invariance renormalization
        mults: Dict[str, float] = {
            b: max(self.mult_min, min(self.mult_max, ((raw_desired[b] / z_des) * total_w) / present[b]))
            for b in present
        }
        for _ in range(6):
            eff_tot = sum(present[b] * mults[b] for b in present)
            if eff_tot <= 0.0:
                break
            scale = total_w / eff_tot
            if abs(scale - 1.0) < 1e-9:
                break
            free = [
                b for b in present
                if (scale > 1.0 and mults[b] < self.mult_max - 1e-12)
                or (scale < 1.0 and mults[b] > self.mult_min + 1e-12)
            ]
            if not free:
                # Bounds cannot exactly hit total_w; do final exact renorm for invariance
                for b in present:
                    mults[b] *= scale
                break
            fixed_w = sum(present[b] * mults[b] for b in present if b not in free)
            free_w = sum(present[b] * mults[b] for b in free)
            rem = max(0.0, total_w - fixed_w)
            if free_w <= 0.0:
                break
            f_scale = rem / free_w
            for b in free:
                mults[b] = max(self.mult_min, min(self.mult_max, mults[b] * f_scale))

        # Final exact sum normalization (guaranteed sum W_b * m_b == total_w)
        eff_tot = sum(present[b] * mults[b] for b in present)
        if eff_tot > 0.0 and math.isfinite(eff_tot):
            fin_scale = total_w / eff_tot
            for b in present:
                mults[b] *= fin_scale

        # Smooth per-bucket corrective CE-share damping (immune to cross-bucket CE skew)
        corr_mult = 1.0
        if corrective_weight_by_bucket:
            est_c = 0.0
            est_n = 0.0
            for b, wb in present.items():
                cw = min(wb, max(0.0, float(corrective_weight_by_bucket.get(b, 0.0))))
                nw = max(0.0, wb - cw)
                m_b = mults.get(b, 1.0)
                lb = max(self.ce_floor, self.ema_ce.get(b, 1.0))
                est_c += cw * m_b * lb
                est_n += nw * m_b * lb
            if est_c > 0.0 and est_n > 0.0:
                est_share = est_c / (est_c + est_n)
                c_max = self.corrective_max_ce_share
                if est_share > c_max:
                    raw_cm = (c_max / (1.0 - c_max)) * (est_n / est_c)
                    corr_mult = max(self.corr_mult_min, min(1.0, raw_cm))

        for b in present:
            out[b] = mults[b] if math.isfinite(mults[b]) and mults[b] >= 0.0 else 1.0
        return out, corr_mult

    def rebalance_pure(
        self,
        weights: Sequence[float],
        segments: Sequence[str],
        labels: Optional[Sequence[int]] = None,
        corr_mask: Optional[Sequence[int]] = None,
    ) -> List[float]:
        """Apply EMA loss-share multipliers + corrective CE damping with exact total-weight invariance."""
        n = len(weights)
        b_totals: Dict[str, float] = {b: 0.0 for b in PRIMARY_TAG_BUCKETS}
        c_totals: Dict[str, float] = {b: 0.0 for b in PRIMARY_TAG_BUCKETS}
        buckets: List[str] = []
        raw_sum = 0.0
        for i in range(n):
            w = float(weights[i])
            lbl = int(labels[i]) if labels is not None else 0
            is_c = bool(corr_mask[i]) if corr_mask is not None else (segments[i] == "corrective")
            b = _canonical_bucket(segments[i], False, orthogonal_tags=True)
            buckets.append(b)
            if lbl != -100 and w > 0.0 and b in b_totals:
                b_totals[b] += w
                raw_sum += w
                if is_c:
                    c_totals[b] += w
        if raw_sum <= 0.0:
            return [0.0] * n
        mults, corr_mult = self.compute_multipliers(b_totals, corrective_weight_by_bucket=c_totals)
        out: List[float] = []
        eff_sum = 0.0
        for i in range(n):
            w = float(weights[i])
            lbl = int(labels[i]) if labels is not None else 0
            if lbl == -100 or w <= 0.0:
                out.append(0.0)
                continue
            is_c = bool(corr_mask[i]) if corr_mask is not None else (segments[i] == "corrective")
            nw = w * mults.get(buckets[i], 1.0) * (corr_mult if is_c else 1.0)
            out.append(nw)
            eff_sum += nw
        if eff_sum > 0.0 and abs(eff_sum - raw_sum) > 1e-12:
            sc = raw_sum / eff_sum
            out = [x * sc for x in out]
        return out

    def state_dict(self) -> Dict[str, Any]:
        return {
            "targets": dict(self.targets),
            "ema_decay": self.ema_decay,
            "ce_floor": self.ce_floor,
            "mult_min": self.mult_min,
            "mult_max": self.mult_max,
            "corrective_max_ce_share": self.corrective_max_ce_share,
            "ema_ce": {k: round(v, 6) for k, v in self.ema_ce.items()},
            "ema_corr_ce": round(self.ema_corr_ce, 6) if self.ema_corr_ce is not None else None,
            "ema_noncorr_ce": round(self.ema_noncorr_ce, 6) if self.ema_noncorr_ce is not None else None,
            "updates": self.updates,
        }


class SegmentMetricsAccumulator:
    """True window/epoch accumulator for weighted loss shares & unweighted per-bucket CE."""

    def __init__(self, buckets: Sequence[str] = TRACKED_SEGMENT_BUCKETS) -> None:
        self.buckets: Tuple[str, ...] = tuple(buckets)
        self.reset()

    def reset(self) -> None:
        self.wce_sum: Dict[str, float] = {b: 0.0 for b in self.buckets}
        self.w_sum: Dict[str, float] = {b: 0.0 for b in self.buckets}
        self.raw_ce_sum: Dict[str, float] = {b: 0.0 for b in self.buckets}
        self.tok_count: Dict[str, float] = {b: 0.0 for b in self.buckets}
        self.corr_wce_sum: float = 0.0
        self.corr_raw_ce_sum: float = 0.0
        self.corr_w_sum: float = 0.0
        self.corr_tok_count: float = 0.0
        self.total_wce: float = 0.0
        self.total_w: float = 0.0
        self.total_raw_ce: float = 0.0
        self.total_toks: float = 0.0

    def add(
        self,
        *,
        wce_by_bucket: Dict[str, float],
        w_by_bucket: Dict[str, float],
        raw_ce_by_bucket: Optional[Dict[str, float]] = None,
        tok_by_bucket: Optional[Dict[str, float]] = None,
        corr_stats: Optional[Dict[str, float]] = None,
        total_wce: Optional[float] = None,
        total_w: Optional[float] = None,
        total_raw_ce: Optional[float] = None,
        total_toks: Optional[float] = None,
    ) -> None:
        for b in self.buckets:
            self.wce_sum[b] += float(wce_by_bucket.get(b, 0.0))
            self.w_sum[b] += float(w_by_bucket.get(b, 0.0))
            if raw_ce_by_bucket is not None:
                self.raw_ce_sum[b] += float(raw_ce_by_bucket.get(b, 0.0))
            if tok_by_bucket is not None:
                self.tok_count[b] += float(tok_by_bucket.get(b, 0.0))
        if corr_stats is not None:
            self.corr_wce_sum += float(corr_stats.get("wce_sum", 0.0))
            self.corr_raw_ce_sum += float(corr_stats.get("raw_ce_sum", 0.0))
            self.corr_w_sum += float(corr_stats.get("w_sum", 0.0))
            self.corr_tok_count += float(corr_stats.get("tok_count", 0.0))
        self.total_wce += float(total_wce) if total_wce is not None else sum(float(wce_by_bucket.get(b, 0.0)) for b in self.buckets)
        self.total_w += float(total_w) if total_w is not None else sum(float(w_by_bucket.get(b, 0.0)) for b in self.buckets)
        if total_raw_ce is not None:
            self.total_raw_ce += float(total_raw_ce)
        elif raw_ce_by_bucket is not None:
            self.total_raw_ce += sum(float(raw_ce_by_bucket.get(b, 0.0)) for b in self.buckets)
        if total_toks is not None:
            self.total_toks += float(total_toks)
        elif tok_by_bucket is not None:
            self.total_toks += sum(float(tok_by_bucket.get(b, 0.0)) for b in self.buckets)

    def loss_shares(self) -> Dict[str, float]:
        denom = self.total_wce
        return {
            b: round(self.wce_sum[b] / denom, 6) if denom > 0.0 else 0.0
            for b in self.buckets
        }

    def weight_shares(self) -> Dict[str, float]:
        denom = self.total_w
        return {
            b: round(self.w_sum[b] / denom, 6) if denom > 0.0 else 0.0
            for b in self.buckets
        }

    def raw_ce_by_bucket(self) -> Dict[str, float]:
        return {
            b: round(self.raw_ce_sum[b] / self.tok_count[b], 6) if self.tok_count[b] > 0.0 else 0.0
            for b in self.buckets
        }

    def raw_ce_mean(self) -> float:
        return round(self.total_raw_ce / self.total_toks, 6) if self.total_toks > 0.0 else 0.0

    def corrective_ce_share(self) -> float:
        return round(self.corr_wce_sum / self.total_wce, 6) if self.total_wce > 0.0 else 0.0

    def corrective_tok_share(self) -> float:
        return round(self.corr_tok_count / self.total_toks, 6) if self.total_toks > 0.0 else 0.0

    def noncorr_raw_ce_sum(self) -> float:
        return max(0.0, self.total_raw_ce - self.corr_raw_ce_sum)

    def noncorr_tok_count(self) -> float:
        return max(0.0, self.total_toks - self.corr_tok_count)


def pure_k3_kl_penalty(
    pi_lps: Sequence[float],
    ref_lps: Sequence[float],
    *,
    clamp_val: float = 10.0,
) -> Tuple[float, List[float]]:
    """Pure-Python Schulman k3 KL estimator: `mean(exp(ref - pi) - (ref - pi) - 1)`.

    Guarantees exact `0.0` loss and `0.0` gradient whenever `pi_lps == ref_lps` (step 0).
    """
    n = min(len(pi_lps), len(ref_lps))
    if n == 0:
        return 0.0, []
    c = max(1.0, float(clamp_val))
    total = 0.0
    grads: List[float] = []
    for p, r in zip(pi_lps[:n], ref_lps[:n]):
        d = float(r) - float(p)
        if d > c:
            ex = math.exp(c)
            total += ex - c - 1.0
            grads.append(0.0)
        elif d < -c:
            ex = math.exp(-c)
            total += ex + c - 1.0
            grads.append(0.0)
        else:
            ex = math.exp(d)
            total += ex - d - 1.0
            grads.append((1.0 - ex) / float(n))
    return total / float(n), grads


def compute_k3_kl_penalty_torch(
    pi_lps: Any,
    ref_lps: Any,
    *,
    clamp_val: float = 10.0,
) -> Any:
    """PyTorch Schulman k3 KL estimator (exact `0.0` at step 0 when `pi_lps == ref_lps`)."""
    diff = (ref_lps.float() - pi_lps.float()).clamp(-float(clamp_val), float(clamp_val))
    return (torch.exp(diff) - diff - 1.0).mean()


def pure_weighted_ce_loss(
    logits_per_pos: Sequence[Sequence[float]],
    shift_labels: Sequence[int],
    shift_weights: Sequence[float],
    shift_segments: Optional[Sequence[str]] = None,
    *,
    shift_corr_mask: Optional[Sequence[int]] = None,
    denom: Optional[float] = None,
    loss_balance: str = "token",
    corrective_max_share: float = 0.20,
    act_min_share: float = 0.35,
    ema_balancer: Optional[EMALossShareBalancer] = None,
) -> Dict[str, Any]:
    """Exact pure-Python reference for `L = sum(w_i * CE_i) / sum(w_i)` + per-segment stats.

    Guarantees zero contribution whenever `label == -100` or `weight <= 0.0`.
    """
    n = len(shift_labels)
    assert len(logits_per_pos) == n and len(shift_weights) == n
    segs = list(shift_segments) if shift_segments is not None else ["act"] * n
    corr_flags = list(shift_corr_mask) if shift_corr_mask is not None else [1 if s == "corrective" else 0 for s in segs]
    eff_weights: Sequence[float] = shift_weights
    ortho = loss_balance == "ema_loss"
    if loss_balance == "bucket":
        eff_weights = rebalance_bucket_weights_pure(
            shift_weights,
            segs,
            shift_labels,
            corrective_max_share=corrective_max_share,
            act_min_share=act_min_share,
        )
    elif loss_balance == "ema_loss":
        bal = ema_balancer if ema_balancer is not None else EMALossShareBalancer()
        eff_weights = bal.rebalance_pure(shift_weights, segs, shift_labels, corr_flags)
    elif loss_balance != "token":
        raise ValueError(f"Unknown loss_balance {loss_balance!r}; expected 'token', 'bucket', or 'ema_loss'")

    weighted_ce_sum = 0.0
    raw_ce_total = 0.0
    total_w = 0.0
    n_sup = 0
    seg_w_ce: Dict[str, float] = {k: 0.0 for k in TRACKED_SEGMENT_BUCKETS}
    seg_w_sum: Dict[str, float] = {k: 0.0 for k in TRACKED_SEGMENT_BUCKETS}
    seg_raw_ce: Dict[str, float] = {k: 0.0 for k in TRACKED_SEGMENT_BUCKETS}
    seg_tok_cnt: Dict[str, float] = {k: 0.0 for k in TRACKED_SEGMENT_BUCKETS}
    corr_wce_sum = 0.0
    corr_raw_ce_sum = 0.0
    corr_w_sum = 0.0
    corr_tok_cnt = 0.0
    dloss_dlogits: List[List[float]] = []

    active_total_w = sum(
        float(w) for lbl, w in zip(shift_labels, eff_weights) if int(lbl) != -100 and float(w) > 0.0
    )
    divisor = float(denom) if (denom is not None and denom > 0.0) else max(1e-12, active_total_w)

    for logits, lbl, w, seg, is_c in zip(logits_per_pos, shift_labels, eff_weights, segs, corr_flags):
        v = len(logits)
        if int(lbl) == -100 or float(w) <= 0.0:
            dloss_dlogits.append([0.0] * v)
            continue
        m = max(logits)
        exps = [math.exp(x - m) for x in logits]
        z = sum(exps)
        probs = [e / z for e in exps]
        ce_i = -math.log(max(probs[int(lbl)], 1e-30))
        wf = float(w)
        weighted_ce_sum += wf * ce_i
        raw_ce_total += ce_i
        total_w += wf
        n_sup += 1
        b = _canonical_bucket(seg, False, orthogonal_tags=True) if ortho else (seg if seg in seg_w_ce else _canonical_bucket(seg))
        if b in seg_w_ce:
            seg_w_ce[b] += wf * ce_i
            seg_w_sum[b] += wf
            seg_raw_ce[b] += ce_i
            seg_tok_cnt[b] += 1.0
        if is_c:
            corr_wce_sum += wf * ce_i
            corr_raw_ce_sum += ce_i
            corr_w_sum += wf
            corr_tok_cnt += 1.0
        scale = wf / divisor
        grad = [scale * (p - (1.0 if j == int(lbl) else 0.0)) for j, p in enumerate(probs)]
        dloss_dlogits.append(grad)

    loss = weighted_ce_sum / divisor if total_w > 0.0 else 0.0
    seg_loss_share = {
        k: round(seg_w_ce[k] / weighted_ce_sum, 6) if weighted_ce_sum > 0.0 else 0.0
        for k in TRACKED_SEGMENT_BUCKETS
    }
    seg_weight_share = {
        k: round(seg_w_sum[k] / total_w, 6) if total_w > 0.0 else 0.0
        for k in TRACKED_SEGMENT_BUCKETS
    }
    return {
        "loss": loss,
        "weighted_ce_sum": weighted_ce_sum,
        "raw_ce_sum": raw_ce_total,
        "weight_sum": total_w,
        "n_sup": n_sup,
        "segment_loss_share": seg_loss_share,
        "segment_weight_share": seg_weight_share,
        "segment_wce_sum": seg_w_ce,
        "segment_weight_sum": seg_w_sum,
        "segment_raw_ce_sum": seg_raw_ce,
        "segment_tok_count": seg_tok_cnt,
        "corr_stats": {
            "wce_sum": corr_wce_sum,
            "raw_ce_sum": corr_raw_ce_sum,
            "w_sum": corr_w_sum,
            "tok_count": corr_tok_cnt,
        },
        "dloss_dlogits": dloss_dlogits,
    }


def resolve_backbone_and_head(model: Any) -> Tuple[Optional[Any], Optional[Any], float]:
    """Locate causal backbone and lm_head across DDP / FSDP / compile / PEFT / HF / custom modules."""
    inner = _unwrap_model(model)
    for _ in range(3):
        if hasattr(inner, "get_base_model"):
            nxt = inner.get_base_model()
            if nxt is None or nxt is inner:
                break
            inner = _unwrap_model(nxt)
        else:
            break
    backbone: Optional[Any] = None
    if hasattr(inner, "model") and inner.model is not None:
        if hasattr(inner.model, "language_model") and inner.model.language_model is not None:
            backbone = inner.model.language_model
        else:
            backbone = inner.model
    elif hasattr(inner, "language_model") and hasattr(inner.language_model, "model"):
        backbone = inner.language_model.model
    elif hasattr(inner, "get_decoder"):
        backbone = inner.get_decoder()

    lm_head = getattr(inner, "lm_head", None)
    if lm_head is None and hasattr(inner, "get_output_embeddings"):
        lm_head = inner.get_output_embeddings()

    cfg = getattr(inner, "config", None)
    logits_scaling = getattr(cfg, "logits_scaling", None) if cfg is not None else None
    scale = (1.0 / float(logits_scaling)) if logits_scaling else 1.0
    return backbone, lm_head, scale


def _sdpa_context(device: Any, backend_names: Sequence[str]):
    if not HAS_TORCH or device.type != "cuda" or not backend_names:
        return nullcontext()
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        names = list(backend_names)
        if "MATH" not in names:
            names.append("MATH")
        backends = [getattr(SDPBackend, name) for name in names if hasattr(SDPBackend, name)]
        if backends:
            return sdpa_kernel(backends)
    except Exception:
        pass
    return nullcontext()


_LIGER_WARNED: bool = False


def has_flash_attn_varlen() -> bool:
    """Return True if `flash_attn.flash_attn_varlen_func` is importable in this runtime."""
    try:
        return importlib.util.find_spec("flash_attn") is not None
    except Exception:
        return False


def _backbone_uses_flash_attn2(backbone: Any) -> bool:
    if backbone is None:
        return False
    cfg = getattr(backbone, "config", None)
    impl = getattr(cfg, "_attn_implementation", None) or getattr(cfg, "attn_implementation", None)
    return isinstance(impl, str) and "flash_attention" in impl.lower()


def resolve_fused_ce_mode(mode: str = "chunked", *, scale: float = 1.0) -> Tuple[str, Optional[Any]]:
    """Resolve `--fused-ce auto|liger|chunked` safely for weighted per-token CE.

    Uses `liger_kernel.transformers.LigerFusedLinearCrossEntropyLoss` only when explicitly
    requested or available in `auto`, `scale == 1.0`, and `reduction="none"` is supported.
    Falls back seamlessly to `"chunked"` otherwise.
    """
    global _LIGER_WARNED
    norm = str(mode or "chunked").lower().strip()
    if norm not in ("auto", "liger", "chunked"):
        raise ValueError(f"Unsupported fused_ce mode {mode!r}; expected auto|liger|chunked")
    if norm == "chunked" or not HAS_TORCH:
        return "chunked", None
    if abs(float(scale) - 1.0) > 1e-9:
        if norm == "liger" and not _LIGER_WARNED:
            print(f"[warn] fused-ce=liger incompatible with logits scale={scale}; falling back to chunked CE", flush=True)
            _LIGER_WARNED = True
        return "chunked", None
    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss  # type: ignore

        sig = inspect.signature(LigerFusedLinearCrossEntropyLoss.__init__)
        if "reduction" not in sig.parameters:
            raise TypeError("LigerFusedLinearCrossEntropyLoss lacks reduction='none' support")
        fn = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction="none")
        return "liger", fn
    except Exception as exc:
        if norm == "liger" and not _LIGER_WARNED:
            print(f"[warn] fused-ce=liger unavailable ({type(exc).__name__}: {exc}); falling back to chunked CE", flush=True)
            _LIGER_WARNED = True
        return "chunked", None


def build_packed_block_causal_mask_py(doc_ids: Sequence[int]) -> List[List[bool]]:
    """Pure-Python `[L, L]` block-causal attention mask for packed rows.

    - Real token `q` (`doc_ids[q] >= 0`) attends ONLY to `k <= q` with `doc_ids[k] == doc_ids[q]`.
    - Padding token `q` (`doc_ids[q] < 0`) attends ONLY to itself (`k == q`) to prevent all-masked
      softmax NaNs in SDPA while leaking zero signal to any real token.
    """
    seq_len = len(doc_ids)
    mask: List[List[bool]] = []
    for q in range(seq_len):
        dq = int(doc_ids[q])
        if dq < 0:
            row = [k == q for k in range(seq_len)]
        else:
            row = [(int(doc_ids[k]) == dq and k <= q) for k in range(seq_len)]
        mask.append(row)
    return mask


def build_packed_block_causal_mask(doc_ids: Any, *, dtype: Any = None, as_bool: bool = False) -> Any:
    """Build `[B, 1, L, L]` block-causal mask tensor preventing cross-doc & pad attention leaks."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch required for build_packed_block_causal_mask")
    if doc_ids.ndim == 1:
        doc_ids = doc_ids.unsqueeze(0)
    bsz, seq_len = int(doc_ids.shape[0]), int(doc_ids.shape[1])
    device = doc_ids.device
    dq = doc_ids.unsqueeze(2)  # [B, L, 1]
    dk = doc_ids.unsqueeze(1)  # [B, 1, L]
    pos = torch.arange(seq_len, device=device)
    causal = pos.unsqueeze(0) <= pos.unsqueeze(1)  # [L, L] where k <= q
    eye = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0)
    real_allow = (dq >= 0) & (dq == dk) & causal.unsqueeze(0)
    pad_self = (dq < 0) & eye
    allow = (real_allow | pad_self).unsqueeze(1)  # [B, 1, L, L]
    if as_bool:
        return allow
    m_dtype = dtype if dtype is not None else torch.float32
    min_val = torch.finfo(m_dtype).min
    mask = torch.full((bsz, 1, seq_len, seq_len), min_val, dtype=m_dtype, device=device)
    mask = mask.masked_fill(allow, 0.0)
    return mask


def _accumulate_seg_stats_tensors(
    per_tok_wce_det: Any,
    wc_det: Any,
    sc: Any,
    seg_w_ce_t: Any,
    seg_w_sum_t: Any,
    *,
    per_tok_ce_det: Optional[Any] = None,
    seg_raw_ce_t: Optional[Any] = None,
    seg_tok_cnt_t: Optional[Any] = None,
    corr_chunk: Optional[Any] = None,
    corr_stats_t: Optional[Any] = None,
) -> None:
    """Zero-sync accumulation of per-bucket weighted/unweighted CE, weights & corrective stats."""
    valid = (sc >= 0) & (sc < seg_w_ce_t.shape[0])
    idx = torch.where(valid, sc.long(), torch.zeros_like(sc, dtype=torch.long))
    wce_v = torch.where(valid, per_tok_wce_det.float(), torch.zeros_like(per_tok_wce_det, dtype=torch.float32))
    w_v = torch.where(valid, wc_det.float(), torch.zeros_like(wc_det, dtype=torch.float32))
    seg_w_ce_t.scatter_add_(0, idx, wce_v)
    seg_w_sum_t.scatter_add_(0, idx, w_v)
    if per_tok_ce_det is not None and seg_raw_ce_t is not None and seg_tok_cnt_t is not None:
        raw_v = torch.where(valid, per_tok_ce_det.float(), torch.zeros_like(per_tok_ce_det, dtype=torch.float32))
        cnt_v = valid.float()
        seg_raw_ce_t.scatter_add_(0, idx, raw_v)
        seg_tok_cnt_t.scatter_add_(0, idx, cnt_v)
    if corr_chunk is not None and corr_stats_t is not None:
        cm = (corr_chunk > 0).float()
        corr_stats_t[0] += (per_tok_wce_det.float() * cm).sum()
        if per_tok_ce_det is not None:
            corr_stats_t[1] += (per_tok_ce_det.float() * cm).sum()
        corr_stats_t[2] += (wc_det.float() * cm).sum()
        corr_stats_t[3] += cm.sum()


def _chunk_weighted_ce(
    h_chunk: Any,
    y_chunk: Any,
    w_chunk: Any,
    weight: Any,
    bias: Optional[Any],
    scale: float,
    *,
    seg_chunk: Optional[Any] = None,
    seg_w_ce_t: Optional[Any] = None,
    seg_w_sum_t: Optional[Any] = None,
    seg_raw_ce_t: Optional[Any] = None,
    seg_tok_cnt_t: Optional[Any] = None,
    corr_chunk: Optional[Any] = None,
    corr_stats_t: Optional[Any] = None,
    stats_slot: Optional[Dict[str, bool]] = None,
) -> Any:
    """Single-pass chunked `lm_head` projection + weighted CE + optional zero-sync segment stats.

    When run inside `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`, `stats_slot`
    ensures segment stats are captured ONCE during the forward pass from the exact same `logits`
    tensor — completely eliminating any duplicate `F.linear` projection over `vocab ~131k`.
    """
    w_proj = weight if weight.dtype == h_chunk.dtype else weight.to(h_chunk.dtype)
    if bias is None:
        logits = F.linear(h_chunk, w_proj).float()
    else:
        b_proj = bias if bias.dtype == h_chunk.dtype else bias.to(h_chunk.dtype)
        logits = F.linear(h_chunk, w_proj, b_proj).float()
    if scale != 1.0:
        logits = logits * scale
    per_tok_ce = F.cross_entropy(logits, y_chunk, reduction="none")
    per_tok_wce = per_tok_ce * w_chunk.float()
    if (
        seg_chunk is not None
        and seg_w_ce_t is not None
        and seg_w_sum_t is not None
        and (stats_slot is None or not stats_slot.get("filled", False))
    ):
        with torch.no_grad():
            _accumulate_seg_stats_tensors(
                per_tok_wce.detach(),
                w_chunk.detach().float(),
                seg_chunk,
                seg_w_ce_t,
                seg_w_sum_t,
                per_tok_ce_det=per_tok_ce.detach(),
                seg_raw_ce_t=seg_raw_ce_t,
                seg_tok_cnt_t=seg_tok_cnt_t,
                corr_chunk=corr_chunk,
                corr_stats_t=corr_stats_t,
            )
        if stats_slot is not None:
            stats_slot["filled"] = True
    return per_tok_wce.sum()


def _call_mod_compat(mod: Any, extra_kwargs: Dict[str, Any]) -> Any:
    """Invoke HF/PEFT/custom module forward passing only kwargs accepted by its signature."""
    sig = None
    try:
        sig = inspect.signature(mod.forward)
    except Exception:
        sig = None
    if sig is not None:
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if not accepts_var_kw:
            kw = {k: v for k, v in extra_kwargs.items() if k in sig.parameters}
            return mod(**kw)
    kw = dict(extra_kwargs)
    for drop_key in (None, "cu_seqlens", "max_seqlen", "position_ids", "use_cache", "attention_mask"):
        if drop_key is not None:
            if drop_key not in kw:
                continue
            kw.pop(drop_key, None)
        try:
            return mod(**kw)
        except TypeError:
            continue
    return mod(input_ids=extra_kwargs["input_ids"])


def compute_weighted_ce_loss(
    model: Any,
    input_ids: Any,
    labels: Any,
    token_weights: Any,
    *,
    segment_ids: Optional[Any] = None,
    corr_mask: Optional[Any] = None,
    position_ids: Optional[Any] = None,
    doc_ids: Optional[Any] = None,
    attention_mask: Optional[Any] = None,
    cu_seqlens: Optional[Any] = None,
    max_seqlen: Optional[int] = None,
    chunk_size: int = 512,
    denom: Optional[float] = None,
    sdpa_backends: Sequence[str] = (),
    fused_ce: str = "chunked",
    loss_balance: str = "token",
    corrective_max_share: float = 0.20,
    act_min_share: float = 0.35,
) -> Tuple[Any, Dict[str, Any]]:
    """Compute differential weighted CE loss `L = sum(w_i * CE_i) / sum(w_i)`.

    Features:
      - Strictly selects `sup_mask = (shift_labels != -100) & (shift_weights > 0.0)` so
        context, replayed, padding, and failed/masked tokens receive EXACTLY zero loss & gradient.
      - Single-pass `segment_loss_share` captured inside the SAME chunked `lm_head` forward pass
        (eliminating the duplicate `torch.no_grad()` `F.linear` projection over `131k` vocab!).
      - Optional fused CE (`fused_ce="auto"|"liger"|"chunked"`) via `liger_kernel` when compatible.
      - Optional bucket-balanced loss weighting (`loss_balance="bucket"`) capping `corrective`
        and flooring `act` share without NaN/Inf.
      - Sequence packing support via `position_ids` + `doc_ids` (block-causal 4D mask fallback for
        SDPA or `cu_seqlens` hook when FlashAttention varlen is active).
      - Normalizes by `denom` (defaults to local `weight_sum`, or `global_weight_sum / world_size`
        for exact DDP + grad_accum equivalence).

    Returns:
      `(scaled_loss_tensor, metrics_dict)`
    """
    global _LIGER_WARNED
    if not HAS_TORCH:
        raise RuntimeError("compute_weighted_ce_loss requires PyTorch; use pure_weighted_ce_loss on CPU-only env")

    shift_labels = labels[:, 1:]
    shift_weights = token_weights[:, 1:].float()
    sup_mask = (shift_labels != -100) & (shift_weights > 0.0)
    n_sup = int(sup_mask.sum().item())

    empty_shares = {k: 0.0 for k in TRACKED_SEGMENT_BUCKETS}
    if n_sup == 0:
        zero = input_ids.new_tensor(0.0, dtype=torch.float32)
        return zero, {
            "weighted_ce_sum": 0.0,
            "raw_ce_sum": 0.0,
            "weight_sum": 0.0,
            "n_sup": 0,
            "segment_loss_share": dict(empty_shares),
            "segment_weight_share": dict(empty_shares),
            "segment_wce_sum": dict(empty_shares),
            "segment_weight_sum": dict(empty_shares),
            "segment_raw_ce_sum": dict(empty_shares),
            "segment_tok_count": dict(empty_shares),
            "corr_stats": {"wce_sum": 0.0, "raw_ce_sum": 0.0, "w_sum": 0.0, "tok_count": 0.0},
            "fused_ce_used": "none",
        }

    seg_sup = segment_ids[:, 1:][sup_mask] if segment_ids is not None else None
    corr_sup = corr_mask[:, 1:][sup_mask] if corr_mask is not None else None
    w_sup = shift_weights[sup_mask]
    if loss_balance == "bucket" and seg_sup is not None:
        w_sup, _ = rebalance_bucket_weights_torch(
            w_sup,
            seg_sup,
            corrective_max_share=corrective_max_share,
            act_min_share=act_min_share,
        )
    elif loss_balance not in ("token", "bucket", "ema_loss"):
        raise ValueError(f"Unknown loss_balance {loss_balance!r}; expected 'token', 'bucket', or 'ema_loss'")

    local_weight_sum = float(w_sup.sum().detach().item())
    divisor = float(denom) if (denom is not None and denom > 0.0) else max(1e-12, local_weight_sum)

    backbone, lm_head, scale = resolve_backbone_and_head(model)
    seg_w_ce_t = torch.zeros((len(SEG_NAME_TO_ID),), dtype=torch.float32, device=input_ids.device)
    seg_w_sum_t = torch.zeros((len(SEG_NAME_TO_ID),), dtype=torch.float32, device=input_ids.device)
    seg_raw_ce_t = torch.zeros((len(SEG_NAME_TO_ID),), dtype=torch.float32, device=input_ids.device)
    seg_tok_cnt_t = torch.zeros((len(SEG_NAME_TO_ID),), dtype=torch.float32, device=input_ids.device)
    corr_stats_t = torch.zeros((4,), dtype=torch.float32, device=input_ids.device)

    eff_attn_mask = attention_mask
    use_fa_varlen = False
    if doc_ids is not None and eff_attn_mask is None:
        if has_flash_attn_varlen() and _backbone_uses_flash_attn2(backbone) and cu_seqlens is not None:
            use_fa_varlen = True
        else:
            m_dtype = None
            if torch.is_autocast_enabled():
                m_dtype = (
                    torch.get_autocast_gpu_dtype()
                    if input_ids.device.type == "cuda" and hasattr(torch, "get_autocast_gpu_dtype")
                    else getattr(torch, "get_autocast_cpu_dtype", lambda: torch.float32)()
                )
            elif backbone is not None:
                try:
                    m_dtype = next(backbone.parameters()).dtype
                except StopIteration:
                    m_dtype = None
            if m_dtype is not None and not m_dtype.is_floating_point:
                m_dtype = torch.float32
            eff_attn_mask = build_packed_block_causal_mask(doc_ids, dtype=m_dtype)

    def _finalize_stats(wce_total: float) -> Dict[str, Any]:
        ce_cpu = seg_w_ce_t.detach().cpu().tolist()
        ws_cpu = seg_w_sum_t.detach().cpu().tolist()
        raw_cpu = seg_raw_ce_t.detach().cpu().tolist()
        cnt_cpu = seg_tok_cnt_t.detach().cpu().tolist()
        cs_cpu = corr_stats_t.detach().cpu().tolist()
        return {
            "segment_loss_share": {
                k: round(float(ce_cpu[SEG_NAME_TO_ID[k]]) / wce_total, 6) if wce_total > 0.0 else 0.0
                for k in TRACKED_SEGMENT_BUCKETS
            },
            "segment_weight_share": {
                k: round(float(ws_cpu[SEG_NAME_TO_ID[k]]) / local_weight_sum, 6) if local_weight_sum > 0.0 else 0.0
                for k in TRACKED_SEGMENT_BUCKETS
            },
            "segment_wce_sum": {k: float(ce_cpu[SEG_NAME_TO_ID[k]]) for k in TRACKED_SEGMENT_BUCKETS},
            "segment_weight_sum": {k: float(ws_cpu[SEG_NAME_TO_ID[k]]) for k in TRACKED_SEGMENT_BUCKETS},
            "segment_raw_ce_sum": {k: float(raw_cpu[SEG_NAME_TO_ID[k]]) for k in TRACKED_SEGMENT_BUCKETS},
            "segment_tok_count": {k: float(cnt_cpu[SEG_NAME_TO_ID[k]]) for k in TRACKED_SEGMENT_BUCKETS},
            "raw_ce_sum": float(sum(raw_cpu)),
            "corr_stats": {
                "wce_sum": float(cs_cpu[0]),
                "raw_ce_sum": float(cs_cpu[1]),
                "w_sum": float(cs_cpu[2]),
                "tok_count": float(cs_cpu[3]),
            },
        }

    if backbone is not None and lm_head is not None and hasattr(lm_head, "weight"):
        bb_kw: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": eff_attn_mask,
            "use_cache": False,
        }
        if position_ids is not None:
            bb_kw["position_ids"] = position_ids
        if use_fa_varlen and cu_seqlens is not None:
            bb_kw["cu_seqlens"] = cu_seqlens
            if max_seqlen is not None:
                bb_kw["max_seqlen"] = int(max_seqlen)

        with _sdpa_context(input_ids.device, sdpa_backends):
            out = _call_mod_compat(backbone, bb_kw)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        h_sup = hidden[:, :-1, :][sup_mask]
        y_sup = shift_labels[sup_mask]
        weight = lm_head.weight
        bias = getattr(lm_head, "bias", None)
        use_ckpt = torch.is_grad_enabled() and (h_sup.requires_grad or weight.requires_grad)

        ce_backend, liger_fn = resolve_fused_ce_mode(fused_ce, scale=scale)
        fused_used = ce_backend
        scaled_loss = h_sup.new_tensor(0.0, dtype=torch.float32)
        weighted_ce_total = 0.0
        step = max(1, int(chunk_size))

        for start in range(0, n_sup, step):
            hc = h_sup[start : start + step]
            yc = y_sup[start : start + step]
            wc = w_sup[start : start + step]
            sc = seg_sup[start : start + step] if seg_sup is not None else None
            cc = corr_sup[start : start + step] if corr_sup is not None else None

            if ce_backend == "liger" and liger_fn is not None:
                try:
                    w_proj = weight if weight.dtype == hc.dtype else weight.to(hc.dtype)
                    b_proj = (bias if bias.dtype == hc.dtype else bias.to(hc.dtype)) if bias is not None else None
                    per_tok_ce = liger_fn(w_proj, hc, yc, b_proj).float()
                    if per_tok_ce.shape != yc.shape:
                        raise ValueError(f"Liger returned shape {tuple(per_tok_ce.shape)}, expected {tuple(yc.shape)}")
                    per_tok_wce = per_tok_ce * wc.float()
                    if sc is not None:
                        with torch.no_grad():
                            _accumulate_seg_stats_tensors(
                                per_tok_wce.detach(),
                                wc.detach().float(),
                                sc,
                                seg_w_ce_t,
                                seg_w_sum_t,
                                per_tok_ce_det=per_tok_ce.detach(),
                                seg_raw_ce_t=seg_raw_ce_t,
                                seg_tok_cnt_t=seg_tok_cnt_t,
                                corr_chunk=cc,
                                corr_stats_t=corr_stats_t,
                            )
                    ce_w_sum = per_tok_wce.sum()
                except Exception as exc:
                    if not _LIGER_WARNED:
                        print(f"[warn] liger fused CE runtime fallback ({type(exc).__name__}: {exc})", flush=True)
                        _LIGER_WARNED = True
                    ce_backend = "chunked"
                    liger_fn = None
                    fused_used = "chunked"

            if ce_backend != "liger":
                if use_ckpt and torch_checkpoint is not None:
                    slot: Dict[str, bool] = {}
                    ce_w_sum = torch_checkpoint(
                        lambda h_, y_, w_, wt_, b_, s_, sc_=sc, cc_=cc, swce_=seg_w_ce_t, sws_=seg_w_sum_t, srce_=seg_raw_ce_t, stc_=seg_tok_cnt_t, cst_=corr_stats_t, sl_=slot: _chunk_weighted_ce(
                            h_, y_, w_, wt_, b_, s_,
                            seg_chunk=sc_, seg_w_ce_t=swce_, seg_w_sum_t=sws_,
                            seg_raw_ce_t=srce_, seg_tok_cnt_t=stc_,
                            corr_chunk=cc_, corr_stats_t=cst_, stats_slot=sl_,
                        ),
                        hc,
                        yc,
                        wc,
                        weight,
                        bias,
                        scale,
                        use_reentrant=False,
                    )
                else:
                    ce_w_sum = _chunk_weighted_ce(
                        hc,
                        yc,
                        wc,
                        weight,
                        bias,
                        scale,
                        seg_chunk=sc,
                        seg_w_ce_t=seg_w_ce_t,
                        seg_w_sum_t=seg_w_sum_t,
                        seg_raw_ce_t=seg_raw_ce_t,
                        seg_tok_cnt_t=seg_tok_cnt_t,
                        corr_chunk=cc,
                        corr_stats_t=corr_stats_t,
                    )
            weighted_ce_total += float(ce_w_sum.detach().item())
            scaled_loss = scaled_loss + (ce_w_sum / divisor)

        stats = _finalize_stats(weighted_ce_total)
        stats.update({
            "weighted_ce_sum": weighted_ce_total,
            "weight_sum": local_weight_sum,
            "n_sup": n_sup,
            "fused_ce_used": fused_used,
        })
        return scaled_loss, stats

    # Generic fallback for arbitrary nn.Module models returning logits
    mod_kw: Dict[str, Any] = {"input_ids": input_ids}
    if eff_attn_mask is not None:
        mod_kw["attention_mask"] = eff_attn_mask
    if position_ids is not None:
        mod_kw["position_ids"] = position_ids
    with _sdpa_context(input_ids.device, sdpa_backends):
        out = _call_mod_compat(model, mod_kw)
    logits_all = out.logits if hasattr(out, "logits") else out
    logits_sup = logits_all[:, :-1, :][sup_mask].float()
    if scale != 1.0:
        logits_sup = logits_sup * scale
    per_tok_ce = F.cross_entropy(logits_sup, shift_labels[sup_mask], reduction="none")
    per_tok_wce = per_tok_ce * w_sup
    weighted_ce_sum = per_tok_wce.sum()
    weighted_ce_total = float(weighted_ce_sum.detach().item())

    if seg_sup is not None:
        with torch.no_grad():
            _accumulate_seg_stats_tensors(
                per_tok_wce.detach(),
                w_sup.detach().float(),
                seg_sup,
                seg_w_ce_t,
                seg_w_sum_t,
                per_tok_ce_det=per_tok_ce.detach(),
                seg_raw_ce_t=seg_raw_ce_t,
                seg_tok_cnt_t=seg_tok_cnt_t,
                corr_chunk=corr_sup,
                corr_stats_t=corr_stats_t,
            )

    stats = _finalize_stats(weighted_ce_total)
    stats.update({
        "weighted_ce_sum": weighted_ce_total,
        "weight_sum": local_weight_sum,
        "n_sup": n_sup,
        "fused_ce_used": "full_logits",
    })
    return weighted_ce_sum / divisor, stats


def assert_zero_context_gradient_torch(
    model: Any,
    input_ids: Any,
    labels: Any,
    token_weights: Any,
    *,
    context_only_token_ids: Sequence[int],
) -> Dict[str, Any]:
    """Assert that tokens appearing ONLY in zero-weight/masked positions receive EXACTLY 0.0 gradient."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch required for assert_zero_context_gradient_torch")
    # Disable dropout (e.g. lora_dropout=0.05) so two backward passes compare deterministically.
    was_training = bool(getattr(model, "training", False))
    if hasattr(model, "eval"):
        model.eval()
    try:
        model.zero_grad(set_to_none=True)
        # Build a synthetic sequence where ALL tokens are masked (weight=0) -> loss must be 0 & grads None/0
        zero_w = torch.zeros_like(token_weights)
        loss_zero, info_zero = compute_weighted_ce_loss(model, input_ids, labels, zero_w)
        if float(loss_zero.detach().item()) != 0.0 or info_zero["n_sup"] != 0:
            raise AssertionError(f"All-masked batch produced non-zero loss: {loss_zero.item()} ({info_zero})")

        # Verify changing masked target labels NEVER changes the loss or any parameter gradient
        model.zero_grad(set_to_none=True)
        loss1, _ = compute_weighted_ce_loss(model, input_ids, labels, token_weights)
        loss1.backward()
        grads1 = {
            name: p.grad.detach().clone()
            for name, p in model.named_parameters()
            if p.requires_grad and p.grad is not None
        }

        # Measure hardware backward repeat noise (e.g. BF16 Flash/SDPA atomic-add order)
        model.zero_grad(set_to_none=True)
        loss1_rep, _ = compute_weighted_ce_loss(model, input_ids, labels, token_weights)
        loss1_rep.backward()
        repeat_max_diff = 0.0
        for name, p in model.named_parameters():
            if p.requires_grad and p.grad is not None and name in grads1:
                d = float((p.grad.detach() - grads1[name]).abs().max().item())
                repeat_max_diff = max(repeat_max_diff, d)

        perturbed_labels = labels.clone()
        masked_pos = token_weights <= 0.0
        if bool(masked_pos.any().item()):
            perturbed_labels[masked_pos] = int(context_only_token_ids[0]) if context_only_token_ids else 3
        model.zero_grad(set_to_none=True)
        loss2, _ = compute_weighted_ce_loss(model, input_ids, perturbed_labels, token_weights)
        loss2.backward()

        max_diff = 0.0
        for name, p in model.named_parameters():
            if p.requires_grad and p.grad is not None and name in grads1:
                d = float((p.grad.detach() - grads1[name]).abs().max().item())
                max_diff = max(max_diff, d)
        loss_diff = abs(float(loss2.detach().item()) - float(loss1.detach().item()))
        # Pass if loss is exact and grad diff stays within measured GPU repeat non-determinism
        allowed_grad_diff = max(1e-5, repeat_max_diff * 4.0 + 1e-4)
        if max_diff > allowed_grad_diff or loss_diff > 1e-6:
            raise AssertionError(
                f"Zero-context-gradient assertion FAILED: max grad diff={max_diff}, "
                f"repeat noise={repeat_max_diff}, allowed={allowed_grad_diff}, loss diff={loss_diff}"
            )
        model.zero_grad(set_to_none=True)
        return {
            "ok": True,
            "max_grad_diff_on_masked_perturbation": max_diff,
            "repeat_noise_floor": repeat_max_diff,
            "loss_diff": loss_diff,
        }
    finally:
        if was_training and hasattr(model, "train"):
            model.train()


# =============================================================================
# 5. DPO & Optional SimPO Loss Math (Plan §5 H26–H36)
# =============================================================================

def pure_dpo_loss(
    pi_chosen_sum_lp: float,
    pi_rejected_sum_lp: float,
    ref_chosen_sum_lp: float,
    ref_rejected_sum_lp: float,
    *,
    beta: float = 0.1,
) -> Dict[str, float]:
    """Exact scalar reference for Same-State Verified DPO (`beta=0.1`)."""
    margin = float(beta) * ((pi_chosen_sum_lp - ref_chosen_sum_lp) - (pi_rejected_sum_lp - ref_rejected_sum_lp))
    # -log(sigmoid(margin)) = log(1 + exp(-margin)) numerically stable
    if margin >= 0.0:
        loss = math.log1p(math.exp(-margin))
    else:
        loss = -margin + math.log1p(math.exp(margin))
    return {
        "loss": loss,
        "margin": margin,
        "pref_acc": 1.0 if margin > 0.0 else 0.0,
    }


def pure_simpo_loss(
    pi_chosen_mean_lp: float,
    pi_rejected_mean_lp: float,
    *,
    beta: float = 2.0,
    gamma: float = 0.5,
) -> Dict[str, float]:
    """Optional SimPO ablation: length-normalized reward margin without a reference model."""
    margin = float(beta) * (pi_chosen_mean_lp - pi_rejected_mean_lp) - float(gamma)
    if margin >= 0.0:
        loss = math.log1p(math.exp(-margin))
    else:
        loss = -margin + math.log1p(math.exp(margin))
    return {
        "loss": loss,
        "margin": margin,
        "pref_acc": 1.0 if (pi_chosen_mean_lp > pi_rejected_mean_lp) else 0.0,
    }


def compute_dpo_loss_torch(
    pi_chosen_lps: Any,
    pi_rejected_lps: Any,
    ref_chosen_sum_lp: Any,
    ref_rejected_sum_lp: Any,
    *,
    beta: float = 0.1,
    simpo: bool = False,
    simpo_beta: float = 2.0,
    simpo_gamma: float = 0.5,
) -> Tuple[Any, Dict[str, float]]:
    if simpo:
        c_mean = pi_chosen_lps.mean() if pi_chosen_lps.numel() > 0 else pi_chosen_lps.sum()
        r_mean = pi_rejected_lps.mean() if pi_rejected_lps.numel() > 0 else pi_rejected_lps.sum()
        margin = float(simpo_beta) * (c_mean - r_mean) - float(simpo_gamma)
        loss = -F.logsigmoid(margin)
        return loss, {
            "loss": float(loss.detach().item()),
            "margin": float(margin.detach().item()),
            "pref_acc": float((c_mean.detach() > r_mean.detach()).item()),
        }
    pi_c = pi_chosen_lps.sum()
    pi_r = pi_rejected_lps.sum()
    margin = float(beta) * ((pi_c - ref_chosen_sum_lp) - (pi_r - ref_rejected_sum_lp))
    loss = -F.logsigmoid(margin)
    return loss, {
        "loss": float(loss.detach().item()),
        "margin": float(margin.detach().item()),
        "pref_acc": float((margin.detach() > 0.0).item()),
    }


# =============================================================================
# 6. Logprob-Parity-Verified Dr.GRPO Engine (Plan §5 H36–H58 / R3 H72–H120)
# =============================================================================

@dataclass(frozen=True)
class OmegaRewardBreakdown:
    success: float
    net_progress: float
    commitments: float
    recovery: float
    loop: float
    avoidable_death: float
    impossible_act: float
    rel_cost: float
    capped_to_zero: bool
    raw_total: float
    total: float


def compute_omega_rl_reward(
    *,
    success: bool | float = 0.0,
    net_progress: float = 0.0,
    commitments: float = 0.0,
    recovery: bool | float = 0.0,
    loop: float = 0.0,
    avoidable_death: bool | float = 0.0,
    imposed_death: bool = False,
    impossible_act: float = 0.0,
    rel_cost: float = 0.0,
    false_delivery_claim: bool = False,
    severe_violation: bool = False,
    forbidden_destruction: bool = False,
) -> OmegaRewardBreakdown:
    """Exact Plan §5 bounded multi-term utility:

    R = 1.0*success + 0.30*net_progress + 0.15*commitments + 0.10*recovery
        - 0.40*loop - 0.60*avoidable_death - 0.25*impossible_act - 0.10*rel_cost

    Rules:
      - All terms are strictly bounded (`net_progress in [-1, 1]`, others in `[0, 1]`).
      - Scenario-imposed deaths are excluded (`imposed_death=True` forces `avoidable_death=0`).
      - Hard cap `total <= 0.0` on `false_delivery_claim`, `severe_violation`, or `forbidden_destruction`.
    """
    s = 1.0 if bool(success) else 0.0
    np_v = max(-1.0, min(1.0, float(net_progress)))
    cm = max(0.0, min(1.0, float(commitments)))
    rc = max(0.0, min(1.0, 1.0 if isinstance(recovery, bool) and recovery else float(recovery)))
    lp = max(0.0, min(1.0, float(loop)))
    ad = 0.0 if imposed_death else (1.0 if bool(avoidable_death) else 0.0)
    ia = max(0.0, min(1.0, float(impossible_act)))
    cost = max(0.0, min(1.0, float(rel_cost)))

    raw = (
        1.00 * s
        + 0.30 * np_v
        + 0.15 * cm
        + 0.10 * rc
        - 0.40 * lp
        - 0.60 * ad
        - 0.25 * ia
        - 0.10 * cost
    )
    must_cap = bool(false_delivery_claim or severe_violation or forbidden_destruction)
    final = min(0.0, raw) if must_cap else raw
    return OmegaRewardBreakdown(
        success=s,
        net_progress=np_v,
        commitments=cm,
        recovery=rc,
        loop=lp,
        avoidable_death=ad,
        impossible_act=ia,
        rel_cost=cost,
        capped_to_zero=must_cap,
        raw_total=round(raw, 6),
        total=round(final, 6),
    )


def compute_dr_grpo_advantages(
    rewards: Sequence[float],
    *,
    min_spread: float = 1e-8,
) -> Tuple[List[float], bool]:
    """Unbiased Dr.GRPO group-mean advantage: `A_i = R_i - mean(R)` (STRICTLY NO std division!).

    Returns `(advantages, is_constant_group)`.
    """
    if not rewards:
        return [], True
    vals = [float(r) for r in rewards]
    if (max(vals) - min(vals)) <= min_spread:
        return [0.0 for _ in vals], True
    mean_r = sum(vals) / float(len(vals))
    return [r - mean_r for r in vals], False


def verify_logprob_parity(
    sampler_logprobs: Sequence[float],
    policy_logprobs: Sequence[float],
    *,
    p99_threshold: float = 0.02,
    min_tokens: int = 1,
) -> Dict[str, Any]:
    """Pre-update logprob parity check across 128 rollouts (`p99 |delta_logp| < 0.02 nat/tok`).

    If parity fails, the trainer MUST fall back to verified RFT/DPO instead of Dr.GRPO.
    """
    if len(sampler_logprobs) != len(policy_logprobs):
        raise ValueError(
            f"Length mismatch in logprob parity check: sampler={len(sampler_logprobs)} vs policy={len(policy_logprobs)}"
        )
    n = len(sampler_logprobs)
    if n < min_tokens:
        return {
            "ok": False,
            "n_tokens": n,
            "p50_abs_delta": float("inf"),
            "p95_abs_delta": float("inf"),
            "p99_abs_delta": float("inf"),
            "max_abs_delta": float("inf"),
            "mean_ratio": 0.0,
            "threshold": float(p99_threshold),
            "fallback_mode": "rft_dpo",
        }

    abs_deltas = sorted(abs(float(p) - float(s)) for s, p in zip(sampler_logprobs, policy_logprobs))
    ratios = [math.exp(max(-5.0, min(5.0, float(p) - float(s)))) for s, p in zip(sampler_logprobs, policy_logprobs)]

    def _pct(sorted_vals: Sequence[float], q: float) -> float:
        idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(q * len(sorted_vals))) - 1))
        return float(sorted_vals[idx])

    p50 = _pct(abs_deltas, 0.50)
    p95 = _pct(abs_deltas, 0.95)
    p99 = _pct(abs_deltas, 0.99)
    mx = float(abs_deltas[-1])
    mean_ratio = sum(ratios) / float(len(ratios))
    passed = p99 < float(p99_threshold)

    return {
        "ok": passed,
        "n_tokens": n,
        "p50_abs_delta": round(p50, 6),
        "p95_abs_delta": round(p95, 6),
        "p99_abs_delta": round(p99, 6),
        "max_abs_delta": round(mx, 6),
        "mean_ratio": round(mean_ratio, 6),
        "threshold": float(p99_threshold),
        "fallback_mode": None if passed else "rft_dpo",
    }


def pure_dr_grpo_group_loss(
    group_pi_lps: Sequence[Sequence[float]],
    group_old_lps: Sequence[Sequence[float]],
    group_ref_lps: Sequence[Sequence[float]],
    rewards: Sequence[float],
    *,
    l_fix: int = 288,
    clip_eps: float = 0.2,
    beta_kl: float = 0.02,
) -> Dict[str, Any]:
    """Exact Plan §5 Dr.GRPO group objective with fixed-length normalization `G * L_fix`.

    Minimizes:
        sum_{i=1..G} sum_{t=1..T_i} [ -min(rho_{i,t} A_i, clip(rho_{i,t}, 0.8, 1.2) A_i) + beta_kl * KL_{i,t} ]
        / (G * L_fix)

    Notice: NO per-completion `/ T_i` normalization and NO std division in `A_i = R_i - mean(R)`.
    """
    g_size = len(group_pi_lps)
    assert g_size == len(group_old_lps) == len(group_ref_lps) == len(rewards)
    advs, is_const = compute_dr_grpo_advantages(rewards)
    if is_const or g_size == 0:
        return {
            "loss": 0.0,
            "mean_kl": 0.0,
            "clipped_frac": 0.0,
            "is_constant_group": True,
            "advantages": advs,
            "total_agent_tokens": 0,
        }

    denom = float(g_size * max(1, int(l_fix)))
    total_obj = 0.0
    total_kl = 0.0
    total_toks = 0
    clipped_toks = 0

    for pi_seq, old_seq, ref_seq, adv in zip(group_pi_lps, group_old_lps, group_ref_lps, advs):
        assert len(pi_seq) == len(old_seq) == len(ref_seq)
        for pi_t, old_t, ref_t in zip(pi_seq, old_seq, ref_seq):
            log_ratio = max(-5.0, min(5.0, float(pi_t) - float(old_t)))
            rho = math.exp(log_ratio)
            rho_clip = max(1.0 - clip_eps, min(1.0 + clip_eps, rho))
            if abs(rho - rho_clip) > 1e-12:
                clipped_toks += 1
            surr = min(rho * adv, rho_clip * adv)
            delta_kl = max(-5.0, min(5.0, float(ref_t) - float(pi_t)))
            kl_t = math.exp(delta_kl) - delta_kl - 1.0
            total_obj += -surr + float(beta_kl) * kl_t
            total_kl += kl_t
            total_toks += 1

    return {
        "loss": total_obj / denom,
        "mean_kl": (total_kl / float(max(1, total_toks))),
        "clipped_frac": (clipped_toks / float(max(1, total_toks))),
        "is_constant_group": False,
        "advantages": advs,
        "total_agent_tokens": total_toks,
        "denom_g_lfix": denom,
    }


def compute_dr_grpo_rollout_loss_torch(
    pi_token_lps: Any,
    old_token_lps: Any,
    ref_token_lps: Any,
    advantage: float,
    *,
    group_size: int,
    l_fix: int = 288,
    clip_eps: float = 0.2,
    beta_kl: float = 0.02,
) -> Tuple[Any, float, int]:
    """PyTorch Dr.GRPO single-rollout loss contribution scaled by exact `1 / (G * L_fix)`.

    Summing over `i = 1..G` yields exact `sum_i sum_t (-surr + beta*KL) / (G * L_fix)` while
    enabling sequential per-rollout `.backward()` at 1/G peak VRAM.
    """
    if not HAS_TORCH:
        raise RuntimeError("PyTorch required for compute_dr_grpo_rollout_loss_torch")
    n_tok = int(pi_token_lps.numel())
    if n_tok == 0:
        return pi_token_lps.new_tensor(0.0, dtype=torch.float32), 0.0, 0

    old_det = old_token_lps.detach().to(device=pi_token_lps.device, dtype=torch.float32)
    ref_det = ref_token_lps.detach().to(device=pi_token_lps.device, dtype=torch.float32)
    adv_t = pi_token_lps.new_tensor(float(advantage), dtype=torch.float32)

    log_ratio = torch.clamp(pi_token_lps.float() - old_det, min=-5.0, max=5.0)
    rho = torch.exp(log_ratio)
    surr1 = rho * adv_t
    surr2 = torch.clamp(rho, 1.0 - float(clip_eps), 1.0 + float(clip_eps)) * adv_t

    delta_kl = torch.clamp(ref_det - pi_token_lps.float(), min=-5.0, max=5.0)
    kl_per_tok = torch.exp(delta_kl) - delta_kl - 1.0

    tok_loss = -torch.minimum(surr1, surr2) + float(beta_kl) * kl_per_tok
    denom = float(max(1, int(group_size)) * max(1, int(l_fix)))
    return tok_loss.sum() / denom, float(kl_per_tok.mean().detach().item()), n_tok


class RLSafetyMonitor:
    """Monitors KL drift & milestone dev regression to trigger auto-rollback and LR halving.

    Exact Plan §5 rules:
      - If empirical KL > 0.08 nat/tok for TWO consecutive measurements -> rollback + LR /= 2.
      - If milestone dev regresses >= 3.0 pts vs best incumbent -> rollback + LR /= 2.
      - Tracks constant-group rate (warns if > 70%).
    """

    def __init__(
        self,
        initial_lr: float = 2.0e-6,
        *,
        kl_threshold: float = 0.08,
        kl_consecutive_limit: int = 2,
        dev_regress_limit_pts: float = 3.0,
        lr_floor: float = 1.25e-7,
    ) -> None:
        self.lr = float(initial_lr)
        self.kl_threshold = float(kl_threshold)
        self.kl_consecutive_limit = int(kl_consecutive_limit)
        self.dev_regress_limit_pts = float(dev_regress_limit_pts)
        self.lr_floor = float(lr_floor)
        self.consecutive_high_kl = 0
        self.rollbacks = 0
        self.best_dev_score: Optional[float] = None
        self.history: List[Dict[str, Any]] = []

    def record_kl(self, kl_nat_per_tok: float) -> Dict[str, Any]:
        kl = float(kl_nat_per_tok)
        if kl > self.kl_threshold:
            self.consecutive_high_kl += 1
        else:
            self.consecutive_high_kl = 0

        rollback = self.consecutive_high_kl >= self.kl_consecutive_limit
        reason = "ok"
        if rollback:
            self.rollbacks += 1
            self.lr = max(self.lr_floor, self.lr * 0.5)
            self.consecutive_high_kl = 0
            reason = f"kl_exceeded_{self.kl_threshold}_twice"

        event = {
            "kind": "kl_check",
            "kl": round(kl, 6),
            "consecutive_high_kl": self.consecutive_high_kl,
            "rollback": rollback,
            "new_lr": self.lr,
            "reason": reason,
        }
        self.history.append(event)
        return event

    def record_milestone_dev(self, dev_score_pct: float) -> Dict[str, Any]:
        score = float(dev_score_pct)
        if self.best_dev_score is None:
            self.best_dev_score = score
            ev = {
                "kind": "dev_milestone",
                "score_pct": round(score, 3),
                "best_score_pct": round(self.best_dev_score, 3),
                "rollback": False,
                "new_lr": self.lr,
                "reason": "initial_baseline",
            }
            self.history.append(ev)
            return ev

        drop = self.best_dev_score - score
        if drop >= self.dev_regress_limit_pts:
            self.rollbacks += 1
            self.lr = max(self.lr_floor, self.lr * 0.5)
            ev = {
                "kind": "dev_milestone",
                "score_pct": round(score, 3),
                "best_score_pct": round(self.best_dev_score, 3),
                "drop_pts": round(drop, 3),
                "rollback": True,
                "new_lr": self.lr,
                "reason": f"dev_regressed_{drop:.2f}pts",
            }
            self.history.append(ev)
            return ev

        if score > self.best_dev_score:
            self.best_dev_score = score
        ev = {
            "kind": "dev_milestone",
            "score_pct": round(score, 3),
            "best_score_pct": round(self.best_dev_score, 3),
            "drop_pts": round(max(0.0, drop), 3),
            "rollback": False,
            "new_lr": self.lr,
            "reason": "accepted",
        }
        self.history.append(ev)
        return ev


# =============================================================================
# 7. Conditional Mid-Training & Adaptive H72 -> H168 Gate Controller
# =============================================================================

def should_run_midtrain(
    dev_factual_score_pct: float,
    *,
    pilot_gain_pts: Optional[float] = None,
    fr_dsl_loss_pts: float = 0.0,
) -> Dict[str, Any]:
    """Plan §5 H4–H8 rule: skip mid-training automatically if dev factual >= 90%."""
    if float(dev_factual_score_pct) >= 90.0:
        return {
            "run": False,
            "reason": f"dev_factual_score {dev_factual_score_pct:.2f}% >= 90.0% (auto-skip)",
        }
    if pilot_gain_pts is not None:
        if float(pilot_gain_pts) < 3.0:
            return {
                "run": False,
                "reason": f"midtrain pilot gain {pilot_gain_pts:.2f}pts < 3.0pts threshold",
            }
        if float(fr_dsl_loss_pts) > 2.0:
            return {
                "run": False,
                "reason": f"midtrain FR/DSL degradation {fr_dsl_loss_pts:.2f}pts > 2.0pts",
            }
    return {
        "run": True,
        "reason": f"dev_factual_score {dev_factual_score_pct:.2f}% < 90.0% -> run 12M midtrain",
    }


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class MilestoneLedger:
    """Persistent atomic `milestone_ledger.json` tracking every checkpoint evaluation."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.entries: List[Dict[str, Any]] = []
        if self.path.is_file():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("milestones"), list):
                    self.entries = list(data["milestones"])
                elif isinstance(data, list):
                    self.entries = list(data)
            except Exception:
                self.entries = []

    def append(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        enriched = dict(entry)
        enriched.setdefault("timestamp_utc", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        self.entries.append(enriched)
        self.save()
        return enriched

    def save(self) -> None:
        payload = {
            "version": "omega_v7.1",
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "count": len(self.entries),
            "milestones": self.entries,
        }
        _atomic_write_json(self.path, payload)


def should_continue_to_h168(
    ledger_entries: Sequence[Dict[str, Any]],
    *,
    elapsed_hours: float,
    max_hours: float = 168.0,
    min_gain_pts: float = 3.0,
    max_regress_pts: float = 3.0,
    max_latency_overhead_pct: float = 15.0,
    recoverable_families: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Adaptive Gate Controller deciding `advance` / `rollback` / `stop_h72` / `extend_h168`.

    Plan §5 promotion & extension rules:
      - Rollback if latest milestone regresses >= 3.0 pts vs best incumbent.
      - Stop at H72 if 2 consecutive post-SFT milestones fail to improve by >= 3.0 pts
        (and no >= 25% targeted defect reduction), OR decision latency inflates > 15%
        without functional gain, OR time budget exhausted.
      - Extend from H72 to H168 when progress continues OR a recoverable family bottleneck
        is identified and remaining budget >= 12h.
    """
    if not ledger_entries:
        return {
            "continue_to_h168": False,
            "action": "advance",
            "reason": "no_milestones_yet",
            "elapsed_hours": round(float(elapsed_hours), 2),
        }

    latest = ledger_entries[-1]
    latest_score = float(latest.get("strict_score_pct", 0.0))
    prior = list(ledger_entries[:-1])
    best_prior_score = max((float(e.get("strict_score_pct", 0.0)) for e in prior), default=latest_score)

    # 1. Hard regression check -> rollback immediately
    if prior and (best_prior_score - latest_score) >= float(max_regress_pts):
        return {
            "continue_to_h168": False,
            "action": "rollback",
            "reason": f"regression_{best_prior_score - latest_score:.2f}pts_vs_best_{best_prior_score:.2f}",
            "latest_score_pct": round(latest_score, 3),
            "best_prior_score_pct": round(best_prior_score, 3),
        }

    # 2. Latency bloat without functional gain (> 15% slower decision time)
    base_lat = float(ledger_entries[0].get("p95_latency_s", 0.0) or 0.0)
    cur_lat = float(latest.get("p95_latency_s", 0.0) or 0.0)
    if base_lat > 0.0 and cur_lat > 0.0:
        lat_inc_pct = 100.0 * (cur_lat - base_lat) / base_lat
        gain_vs_prior = latest_score - best_prior_score
        if lat_inc_pct > float(max_latency_overhead_pct) and gain_vs_prior < float(min_gain_pts):
            return {
                "continue_to_h168": False,
                "action": "stop_h72",
                "reason": f"latency_bloat_{lat_inc_pct:.1f}%_without_gain",
                "latest_score_pct": round(latest_score, 3),
            }

    # 3. Budget ceiling check
    remaining_h = float(max_hours) - float(elapsed_hours)
    if remaining_h < 12.0:
        return {
            "continue_to_h168": False,
            "action": "stop_h72",
            "reason": f"budget_ceiling_reached_remaining_{remaining_h:.1f}h",
            "latest_score_pct": round(latest_score, 3),
        }

    # 4. Two consecutive stagnant rounds stop extension
    if len(ledger_entries) >= 3:
        s_prev2 = float(ledger_entries[-3].get("strict_score_pct", 0.0))
        s_prev1 = float(ledger_entries[-2].get("strict_score_pct", 0.0))
        g1 = s_prev1 - s_prev2
        g2 = latest_score - s_prev1
        defect_drop_1 = float(ledger_entries[-2].get("defect_rel_drop_pct", 0.0) or 0.0)
        defect_drop_2 = float(latest.get("defect_rel_drop_pct", 0.0) or 0.0)
        stagnant_1 = (g1 < float(min_gain_pts)) and (defect_drop_1 < 25.0)
        stagnant_2 = (g2 < float(min_gain_pts)) and (defect_drop_2 < 25.0)
        if stagnant_1 and stagnant_2:
            return {
                "continue_to_h168": False,
                "action": "stop_h72",
                "reason": f"two_stagnant_rounds_gains_{g1:+.2f}_{g2:+.2f}pts",
                "latest_score_pct": round(latest_score, 3),
            }

    # 5. Before H72, keep advancing through scheduled phases
    if float(elapsed_hours) < 58.0:
        return {
            "continue_to_h168": True,
            "action": "advance",
            "reason": f"within_h72_window_score_{latest_score:.2f}%",
            "latest_score_pct": round(latest_score, 3),
        }

    # 6. H72 -> H168 extension gate: positive gain OR explicit recoverable families
    recent_gain = (latest_score - best_prior_score) if prior else latest_score
    defect_drop = float(latest.get("defect_rel_drop_pct", 0.0) or 0.0)
    rec_fams = list(recoverable_families or latest.get("recoverable_families") or [])
    if recent_gain >= float(min_gain_pts) or defect_drop >= 25.0 or len(rec_fams) > 0:
        return {
            "continue_to_h168": True,
            "action": "extend_h168",
            "reason": (
                f"extend_h168_gain={recent_gain:+.2f}pts_defect_drop={defect_drop:.1f}%_"
                f"recoverable={len(rec_fams)}"
            ),
            "latest_score_pct": round(latest_score, 3),
            "recoverable_families": rec_fams,
        }

    return {
        "continue_to_h168": False,
        "action": "stop_h72",
        "reason": f"no_extension_trigger_gain_{recent_gain:+.2f}pts",
        "latest_score_pct": round(latest_score, 3),
    }


def run_milestone_eval(
    gguf_path: Path,
    llama_cpp_dir: Path,
    out_dir: Path,
    tag: str,
    *,
    subset: str = "quick24",
    pilot: str = "omega",
    workers: int = 4,
    port: int = 8095,
    python_exe: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate a milestone checkpoint using `bench_omega/run_omega_sim_bench.py --subset quick24 --pilot omega`."""
    py = python_exe or sys.executable
    bench_script = ROOT / "bench_omega" / "run_omega_sim_bench.py"
    if not bench_script.is_file():
        return {"tag": tag, "skipped": True, "reason": "bench_omega_missing", "strict_score_pct": 0.0}

    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"milestone_{tag}_{subset}_{pilot}.json"
    out_md = out_dir / f"milestone_{tag}_{subset}_{pilot}.md"
    llama_srv = next(
        (
            p
            for p in (
                llama_cpp_dir / "build" / "bin" / "llama-server",
                llama_cpp_dir / "build" / "bin" / "llama-server.exe",
                llama_cpp_dir / "llama-server",
            )
            if p.exists()
        ),
        llama_cpp_dir / "build" / "bin" / "llama-server",
    )

    cmd = [
        py,
        "-u",
        str(bench_script),
        "--gguf",
        f"{tag}={gguf_path}",
        "--llama-server",
        str(llama_srv),
        "--pilot",
        pilot,
        "--subset",
        subset,
        "--workers",
        str(workers),
        "--reps",
        "1",
        "--temp",
        "0.0",
        "--port",
        str(port),
        "--out-json",
        str(out_json),
        "--out-md",
        str(out_md),
    ]
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    data = json.loads(out_json.read_text(encoding="utf-8"))
    # Normalize strict S_sim score across possible report layouts
    strict_pct = 0.0
    p95_lat = 0.0
    recoverable: List[str] = []
    models_block = data.get("models") if isinstance(data, dict) else None
    reports_block = data.get("reports") if isinstance(data, dict) else None
    entry = None
    if isinstance(reports_block, list) and reports_block:
        entry = next(
            (r for r in reports_block if isinstance(r, dict) and str(r.get("model_name", "")) == tag),
            reports_block[0],
        )
    elif isinstance(models_block, dict) and tag in models_block:
        entry = models_block[tag]
    elif isinstance(models_block, list) and models_block:
        entry = models_block[0]
    elif isinstance(data, dict):
        entry = data
    if isinstance(entry, dict):
        s_sim = entry.get("S_sim", entry.get("strict_rate", 0.0))
        s_sim_f = float(s_sim)
        if "S_sim" in entry and s_sim_f > 1.0:
            strict_pct = s_sim_f
        elif "strict_rate" in entry and s_sim_f <= 1.0:
            strict_pct = s_sim_f * 100.0
        else:
            strict_pct = s_sim_f * 100.0 if 0.0 < s_sim_f <= 1.0 else s_sim_f
        diag = entry.get("diagnostics") if isinstance(entry.get("diagnostics"), dict) else {}
        if "p95_latency_s" in entry:
            p95_lat = float(entry.get("p95_latency_s") or 0.0)
        elif "latency_ms_p95" in diag:
            p95_lat = float(diag.get("latency_ms_p95") or 0.0) / 1000.0
        by_fam = entry.get("families") or entry.get("by_family") or {}
        if isinstance(by_fam, dict):
            for fam, fval in by_fam.items():
                if isinstance(fval, dict):
                    if "strict_pct" in fval:
                        rate = float(fval["strict_pct"]) / 100.0
                    else:
                        rate = float(fval.get("strict_rate", 0.0))
                else:
                    rate = float(fval)
                if rate < 0.65:
                    recoverable.append(str(fam))
    return {
        "tag": tag,
        "subset": subset,
        "pilot": pilot,
        "strict_score_pct": round(strict_pct, 3),
        "p95_latency_s": round(p95_lat, 4),
        "recoverable_families": sorted(recoverable),
        "report_json": str(out_json),
        "report_md": str(out_md),
    }


# =============================================================================
# 8. GGUF Export, IMatrix Calibration & Integrity Verification (Plan §5)
# =============================================================================

EXPORT_QUANT_SPECS: Tuple[Dict[str, Any], ...] = (
    {"label": "Q8_0", "quant_type": "Q8_0", "use_imatrix": False, "io_q6k": False},
    {"label": "Q6_K", "quant_type": "Q6_K", "use_imatrix": True, "io_q6k": False},
    {"label": "Q5_K_M", "quant_type": "Q5_K_M", "use_imatrix": True, "io_q6k": False},
    {"label": "Q4_K_M", "quant_type": "Q4_K_M", "use_imatrix": True, "io_q6k": False},
    {"label": "IQ4_XS", "quant_type": "IQ4_XS", "use_imatrix": True, "io_q6k": False},
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_gguf_file(path: Path, *, min_bytes: int = 16) -> Dict[str, Any]:
    """Verify GGUF binary magic header (`b'GGUF'`), version, minimum byte size & SHA256."""
    if not path.is_file():
        return {"ok": False, "path": str(path), "reason": "file_missing"}
    size = path.stat().st_size
    if size < min_bytes:
        return {"ok": False, "path": str(path), "bytes": size, "reason": f"size_{size}_below_{min_bytes}"}
    with path.open("rb") as fh:
        header = fh.read(8)
    if len(header) < 8 or header[:4] != b"GGUF":
        return {"ok": False, "path": str(path), "bytes": size, "reason": f"bad_magic_{header[:4]!r}"}
    version = int.from_bytes(header[4:8], byteorder="little", signed=False)
    if version not in (1, 2, 3):
        return {"ok": False, "path": str(path), "bytes": size, "reason": f"unsupported_gguf_version_{version}"}
    return {
        "ok": True,
        "path": str(path),
        "bytes": size,
        "gguf_version": version,
        "sha256": sha256_file(path),
    }


def verify_export_suite(
    gguf_map: Dict[str, Path],
    *,
    min_bytes: int = 16,
) -> Dict[str, Any]:
    """Verify OMEGA v7/v9 GGUFs (`Q8_0`, `Q5_K_M`, `Q4_K_M`, plus optional `Q6_K`, `IQ4_XS`, `*_io6`) & size ordering."""
    results: Dict[str, Any] = {}
    all_ok = True
    for label in ("Q8_0", "Q5_K_M", "Q4_K_M"):
        p = gguf_map.get(label)
        if p is None:
            results[label] = {"ok": False, "reason": "missing_label"}
            all_ok = False
            continue
        chk = verify_gguf_file(Path(p), min_bytes=min_bytes)
        results[label] = chk
        if not chk["ok"]:
            all_ok = False
    for extra_label in ("Q6_K", "IQ4_XS", "Q5_K_M_io6", "Q4_K_M_io6"):
        if extra_label in gguf_map:
            chk = verify_gguf_file(Path(gguf_map[extra_label]), min_bytes=min_bytes)
            results[extra_label] = chk
            if not chk["ok"]:
                all_ok = False

    ordering_ok = False
    if all_ok:
        s_q4 = results["Q4_K_M"]["bytes"]
        s_q5 = results["Q5_K_M"]["bytes"]
        s_q8 = results["Q8_0"]["bytes"]
        ordering_ok = (s_q4 < s_q5 < s_q8)
        if ordering_ok and "IQ4_XS" in results:
            ordering_ok = results["IQ4_XS"]["bytes"] < s_q4
        if ordering_ok and "Q6_K" in results:
            ordering_ok = s_q5 < results["Q6_K"]["bytes"] < s_q8
        if ordering_ok and "Q5_K_M_io6" in results:
            ordering_ok = s_q5 <= results["Q5_K_M_io6"]["bytes"] < s_q8
        if not ordering_ok:
            all_ok = False

    return {
        "ok": all_ok,
        "ordering_ok": ordering_ok,
        "artifacts": results,
    }


def build_quantize_command(
    quant_bin: Path,
    f16_gguf: Path,
    out_gguf: Path,
    *,
    quant_type: str,
    imatrix_path: Optional[Path] = None,
    io_q6k: bool = False,
) -> List[str]:
    """Build exact `llama-quantize` command matching Plan §5 (`--token-embedding-type Q6_K --output-tensor-type Q6_K`)."""
    cmd: List[str] = [str(quant_bin)]
    if imatrix_path is not None:
        cmd.extend(["--imatrix", str(imatrix_path)])
    if io_q6k:
        cmd.extend(["--token-embedding-type", "Q6_K", "--output-tensor-type", "Q6_K"])
    cmd.extend([str(f16_gguf), str(out_gguf), quant_type])
    return cmd


def ensure_llama_cpp_built(llama_cpp_dir: Path, *, cc_arch: str = "70") -> Dict[str, Path]:
    """Ensure `llama-server`, `llama-quantize`, and `llama-imatrix` exist (building via cmake if needed)."""
    if not llama_cpp_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", str(llama_cpp_dir)],
            check=True,
        )

    def _find(name: str) -> Optional[Path]:
        for cand in (
            llama_cpp_dir / "build" / "bin" / name,
            llama_cpp_dir / "build" / "bin" / f"{name}.exe",
            llama_cpp_dir / name,
            llama_cpp_dir / f"{name}.exe",
        ):
            if cand.exists():
                return cand
        return None

    bins = {k: _find(k) for k in ("llama-server", "llama-quantize", "llama-imatrix")}
    if any(v is None for v in bins.values()):
        cmake_cmd = [
            "cmake",
            "-S",
            str(llama_cpp_dir),
            "-B",
            str(llama_cpp_dir / "build"),
            "-DGGML_CUDA=ON",
            f"-DCMAKE_CUDA_ARCHITECTURES={cc_arch}",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DLLAMA_CURL=OFF",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
        ]
        subprocess.run(cmake_cmd, check=True)
        subprocess.run(
            [
                "cmake",
                "--build",
                str(llama_cpp_dir / "build"),
                "--target",
                "llama-server",
                "llama-quantize",
                "llama-imatrix",
                "-j",
                str(os.cpu_count() or 4),
            ],
            check=True,
        )
        bins = {k: _find(k) for k in ("llama-server", "llama-quantize", "llama-imatrix")}

    missing = [k for k, v in bins.items() if v is None]
    if missing:
        raise FileNotFoundError(f"Missing llama.cpp binaries after build: {missing} in {llama_cpp_dir}")
    return {k: v for k, v in bins.items() if v is not None}


def build_imatrix_calibration_file(
    train_jsonl: Path,
    out_txt: Path,
    *,
    num_sequences: int = 512,
    seed: int = 20261220,
) -> Path:
    """Build leak-free `imatrix_calibration_512.txt` from train JSONL if not already supplied."""
    if out_txt.is_file() and out_txt.stat().st_size > 1024:
        return out_txt
    if not train_jsonl.is_file():
        raise FileNotFoundError(f"Cannot build calibration file; missing {train_jsonl}")
    candidates: List[str] = []
    with train_jsonl.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                txt = str(obj.get("text") or "")
                if not txt and isinstance(obj.get("stream"), list):
                    txt = "\n".join(str(x) for x in obj["stream"]) + "\n"
                if 200 <= len(txt) <= 6000:
                    # Hard zero-leak guard on calibration sequences!
                    if not find_reserved_player_names(txt) and not find_reserved_seeds_in_text(txt):
                        candidates.append(txt.strip())
            except Exception:
                continue
    rng = random.Random(seed)
    rng.shuffle(candidates)
    chosen = candidates[:num_sequences]
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n\n".join(chosen) + "\n", encoding="utf-8")
    return out_txt


def export_omega_gguf_suite(
    merged_hf_dir: Path,
    out_models_dir: Path,
    llama_cpp_dir: Path,
    *,
    model_prefix: str = "m2x_omega_v7",
    calibration_txt: Optional[Path] = None,
    fallback_train_jsonl: Optional[Path] = None,
    cc_arch: str = "70",
    python_exe: Optional[str] = None,
    min_gguf_bytes: int = 100 * 1024 * 1024,
) -> Dict[str, Any]:
    """Convert merged HF checkpoint -> F16 GGUF -> IMatrix -> Q8_0, Q5_K_M, Q5_K_M_io6, Q4_K_M + verify."""
    out_models_dir.mkdir(parents=True, exist_ok=True)
    bins = ensure_llama_cpp_built(llama_cpp_dir, cc_arch=cc_arch)
    convert_py = llama_cpp_dir / "convert_hf_to_gguf.py"
    if not convert_py.is_file():
        raise FileNotFoundError(f"Missing {convert_py}")

    py = python_exe or sys.executable
    f16_gguf = out_models_dir / f"{model_prefix}-F16.tmp.gguf"
    imatrix_file = out_models_dir / f"{model_prefix}.imatrix.gguf"

    calib_path = calibration_txt or (out_models_dir / "imatrix_calibration_512.txt")
    if not calib_path.is_file() and fallback_train_jsonl is not None:
        calib_path = build_imatrix_calibration_file(fallback_train_jsonl, calib_path)
    if not calib_path.is_file():
        raise FileNotFoundError(
            f"Missing IMatrix calibration file {calib_path} (provide --calibration-txt or --train)"
        )

    gguf_map: Dict[str, Path] = {}
    try:
        subprocess.run(
            [py, "-u", str(convert_py), str(merged_hf_dir), "--outfile", str(f16_gguf), "--outtype", "f16"],
            check=True,
        )
        subprocess.run(
            [
                str(bins["llama-imatrix"]),
                "-m",
                str(f16_gguf),
                "-f",
                str(calib_path),
                "-o",
                str(imatrix_file),
                "-ngl",
                "99",
                "-c",
                "1024",
                "--chunks",
                "512",
                "-b",
                "512",
            ],
            check=True,
        )

        for spec in EXPORT_QUANT_SPECS:
            lbl = str(spec["label"])
            out_gguf = out_models_dir / f"{model_prefix}-{lbl}.gguf"
            cmd = build_quantize_command(
                bins["llama-quantize"],
                f16_gguf,
                out_gguf,
                quant_type=str(spec["quant_type"]),
                imatrix_path=imatrix_file if spec["use_imatrix"] else None,
                io_q6k=bool(spec["io_q6k"]),
            )
            subprocess.run(cmd, check=True)
            gguf_map[lbl] = out_gguf
            sha = sha256_file(out_gguf)
            (out_gguf.with_suffix(".gguf.sha256")).write_text(f"{sha}  {out_gguf.name}\n", encoding="utf-8")
    finally:
        if f16_gguf.exists():
            try:
                f16_gguf.unlink()
            except OSError:
                pass

    report = verify_export_suite(gguf_map, min_bytes=min_gguf_bytes)
    report["imatrix_path"] = str(imatrix_file)
    report["calibration_txt"] = str(calib_path)
    _atomic_write_json(out_models_dir / f"{model_prefix}_export_manifest.json", report)
    if not report["ok"]:
        raise RuntimeError(f"GGUF export integrity check FAILED: {json.dumps(report, indent=2)}")
    return report


# =============================================================================
# 9. Batching, Packing, LR Schedules, Merging & Atomic Checkpointing
# =============================================================================

def _pad_to_8(n: int) -> int:
    return ((n + 7) // 8) * 8


def _chunk_bucket_weight_totals(
    chunk: Dict[str, Any],
    *,
    orthogonal_tags: bool = False,
) -> Dict[str, float]:
    """Compute shift-aligned per-bucket active weight totals for a chunk or packed row."""
    totals = {b: 0.0 for b in TRACKED_SEGMENT_BUCKETS}
    labels = chunk.get("labels", ())
    weights = chunk.get("weights", ())
    segs = chunk.get("segments", ())
    for lbl, w, seg in zip(labels[1:], weights[1:], segs[1:]):
        if int(lbl) != -100 and float(w) > 0.0:
            if orthogonal_tags:
                b = _canonical_bucket(seg, False, orthogonal_tags=True)
            else:
                b = seg if seg in totals else _canonical_bucket(seg)
            if b in totals:
                totals[b] += float(w)
    return totals


def _chunk_corr_bucket_weight_totals(chunk: Dict[str, Any]) -> Dict[str, float]:
    """Compute shift-aligned corrective-only per-primary-bucket active weight totals."""
    totals = {b: 0.0 for b in PRIMARY_TAG_BUCKETS}
    labels = chunk.get("labels", ())
    weights = chunk.get("weights", ())
    segs = chunk.get("segments", ())
    corr = chunk.get("corr_mask")
    if not corr:
        return totals
    for lbl, w, seg, is_c in zip(labels[1:], weights[1:], segs[1:], corr[1:]):
        if int(lbl) != -100 and float(w) > 0.0 and int(is_c) > 0:
            b = _canonical_bucket(seg, False, orthogonal_tags=True)
            if b in totals:
                totals[b] += float(w)
    return totals


def pack_weighted_chunks(
    chunks: Sequence[Dict[str, Any]],
    max_seq_len: int,
    pad_id: int = 0,
    *,
    pad_to_max: bool = False,
    bin_window: int = 256,
) -> List[Dict[str, Any]]:
    """Pack multiple weighted chunks into rows up to `max_seq_len` with zero cross-doc leak.

    Guarantees:
      - `position_ids` reset to `0` at every document boundary.
      - `doc_ids` assign distinct `0, 1, 2, ...` IDs per real chunk and `-1` for padding.
      - `cu_seqlens` record exact cumulative real-token document boundaries (FlashAttn varlen hook).
      - The first token of every appended doc (`k >= 1`) is strictly masked (`label=-100`, `weight=0.0`)
        so the final token of doc `k-1` can NEVER predict doc `k`'s first token.
      - Recomputes `n_sup` and `weight_sum` exactly from shift-aligned `labels[1:]` / `weights[1:]`.
    """
    cap = int(max_seq_len)
    if cap < 2:
        raise ValueError(f"max_seq_len must be >= 2, got {max_seq_len}")
    if not chunks:
        return []

    bins: List[List[Dict[str, Any]]] = []
    bin_lens: List[int] = []
    win = max(1, int(bin_window))

    for ch in chunks:
        ids = ch["ids"]
        n = len(ids)
        if n == 0:
            continue
        if n > cap:
            raise ValueError(f"Chunk length {n} exceeds pack max_seq_len {cap}")
        # Greedy best-fit over the most recent `win` open bins (fast O(N * win), high packing density)
        best_idx = -1
        best_rem = cap + 1
        start_bi = max(0, len(bins) - win)
        for bi in range(start_bi, len(bins)):
            rem = cap - bin_lens[bi]
            if n <= rem and rem < best_rem:
                best_rem = rem
                best_idx = bi
                if rem == n:
                    break
        if best_idx >= 0:
            bins[best_idx].append(ch)
            bin_lens[best_idx] += n
        else:
            bins.append([ch])
            bin_lens.append(n)

    packed_rows: List[Dict[str, Any]] = []
    for group in bins:
        p_ids: List[int] = []
        p_lbl: List[int] = []
        p_wts: List[float] = []
        p_seg: List[str] = []
        p_corr: List[int] = []
        p_pos: List[int] = []
        p_doc: List[int] = []
        cu: List[int] = [0]
        max_doc_len = 0
        for doc_idx, ch in enumerate(group):
            c_ids = list(ch["ids"])
            c_lbl = list(ch["labels"])
            c_wts = [float(x) for x in ch["weights"]]
            c_seg = list(ch["segments"])
            n = len(c_ids)
            c_corr = list(ch.get("corr_mask") or ([0] * n))
            if len(c_corr) != n:
                c_corr = (c_corr + [0] * n)[:n]
            if doc_idx > 0 and n > 0:
                # Guarantee zero cross-doc causal shift target prediction at document boundary
                c_lbl[0] = -100
                c_wts[0] = 0.0
                c_seg[0] = "context"
                c_corr[0] = 0
            p_ids.extend(c_ids)
            p_lbl.extend(c_lbl)
            p_wts.extend(c_wts)
            p_seg.extend(c_seg)
            p_corr.extend(c_corr)
            p_pos.extend(range(n))
            p_doc.extend([doc_idx] * n)
            cu.append(cu[-1] + n)
            if n > max_doc_len:
                max_doc_len = n

        n_real = len(p_ids)
        if pad_to_max and n_real < cap:
            pad_n = cap - n_real
            p_ids.extend([int(pad_id)] * pad_n)
            p_lbl.extend([-100] * pad_n)
            p_wts.extend([0.0] * pad_n)
            p_seg.extend(["context"] * pad_n)
            p_corr.extend([0] * pad_n)
            p_pos.extend([0] * pad_n)
            p_doc.extend([-1] * pad_n)

        w_sum = sum(w for lbl, w in zip(p_lbl[1:], p_wts[1:]) if int(lbl) != -100 and w > 0.0)
        n_sup = sum(1 for lbl, w in zip(p_lbl[1:], p_wts[1:]) if int(lbl) != -100 and w > 0.0)
        if n_sup > 0 and w_sum > 0.0:
            packed_rows.append({
                "ids": p_ids,
                "labels": p_lbl,
                "weights": p_wts,
                "segments": p_seg,
                "corr_mask": p_corr,
                "position_ids": p_pos,
                "doc_ids": p_doc,
                "cu_seqlens": cu,
                "max_seqlen": max_doc_len,
                "n_docs": len(group),
                "n_real": n_real,
                "n_sup": n_sup,
                "weight_sum": round(w_sum, 6),
            })
    return packed_rows


def collate_corr_mask(
    chunks: Sequence[Dict[str, Any]],
    batch_indices: Sequence[int],
    max_len: int,
    device: Any,
) -> Any:
    """Build padded `[B, max_len]` uint8 corrective mask aligned with `collate_*_batch`."""
    bsz = len(batch_indices)
    cm = torch.zeros((bsz, int(max_len)), dtype=torch.uint8)
    for row, idx in enumerate(batch_indices):
        c = chunks[idx]
        c_corr = c.get("corr_mask")
        if c_corr:
            n = min(int(max_len), len(c_corr))
            cm[row, :n] = torch.tensor(c_corr[:n], dtype=torch.uint8)
    nb = getattr(device, "type", "cpu") == "cuda"
    return cm.to(device, non_blocking=nb)


def collate_packed_batch(
    packed_rows: Sequence[Dict[str, Any]],
    batch_indices: Sequence[int],
    pad_id: int,
    device: Any,
    *,
    bucket_multipliers: Optional[Dict[str, float]] = None,
    corr_mult: float = 1.0,
    weight_global_scale: float = 1.0,
) -> Tuple[Any, Any, Any, Any, Any, Any, Any, int, int, float]:
    """Collate packed rows into padded tensors including `position_ids`, `doc_ids`, and `cu_seqlens`.

    Returns `(input_ids, labels, weights, segment_ids, position_ids, doc_ids, cu_seqlens, max_seqlen, n_real_tokens, local_weight_sum)`.
    """
    max_len = _pad_to_8(max(len(packed_rows[i]["ids"]) for i in batch_indices))
    bsz = len(batch_indices)
    inp = torch.full((bsz, max_len), int(pad_id), dtype=torch.long)
    lab = torch.full((bsz, max_len), -100, dtype=torch.long)
    wts = torch.zeros((bsz, max_len), dtype=torch.float32)
    sids = torch.zeros((bsz, max_len), dtype=torch.long)
    pos_ids = torch.zeros((bsz, max_len), dtype=torch.long)
    doc_ids = torch.full((bsz, max_len), -1, dtype=torch.long)
    cu_flat: List[int] = [0]
    max_seqlen = 0
    n_real = 0
    w_sum = 0.0

    for row, idx in enumerate(batch_indices):
        r = packed_rows[idx]
        n = len(r["ids"])
        inp[row, :n] = torch.tensor(r["ids"], dtype=torch.long)
        lab[row, :n] = torch.tensor(r["labels"], dtype=torch.long)
        r_wts = r["weights"]
        r_segs = r["segments"]
        if bucket_multipliers or corr_mult != 1.0 or weight_global_scale != 1.0:
            r_corr = r.get("corr_mask") or [0] * n
            bm = bucket_multipliers or {}
            cm_f = float(corr_mult)
            gs_f = float(weight_global_scale)
            scaled_w = [
                float(w)
                * float(bm.get(s if s in bm else _canonical_bucket(s), 1.0))
                * (cm_f if int(is_c) > 0 else 1.0)
                * gs_f
                if (int(l) != -100 and float(w) > 0.0) else 0.0
                for l, w, s, is_c in zip(r["labels"], r_wts, r_segs, r_corr)
            ]
            wts[row, :n] = torch.tensor(scaled_w, dtype=torch.float32)
            w_sum += sum(scaled_w[1:])
        else:
            wts[row, :n] = torch.tensor(r_wts, dtype=torch.float32)
            w_sum += float(r["weight_sum"])
        sids[row, :n] = torch.tensor([SEG_NAME_TO_ID.get(s, 0) for s in r_segs], dtype=torch.long)
        pos_ids[row, :n] = torch.tensor(r["position_ids"], dtype=torch.long)
        doc_ids[row, :n] = torch.tensor(r["doc_ids"], dtype=torch.long)
        row_cu = r.get("cu_seqlens") or [0, int(r.get("n_real", n))]
        row_off = row * max_len
        for c_pos in row_cu[1:]:
            cu_flat.append(row_off + int(c_pos))
        max_seqlen = max(max_seqlen, int(r.get("max_seqlen", n)))
        n_real += int(r.get("n_real", n))

    cu_t = torch.tensor(cu_flat, dtype=torch.int32)
    nb = getattr(device, "type", "cpu") == "cuda"
    return (
        inp.to(device, non_blocking=nb),
        lab.to(device, non_blocking=nb),
        wts.to(device, non_blocking=nb),
        sids.to(device, non_blocking=nb),
        pos_ids.to(device, non_blocking=nb),
        doc_ids.to(device, non_blocking=nb),
        cu_t.to(device, non_blocking=nb),
        max_seqlen,
        n_real,
        w_sum,
    )


def make_token_budget_batches(
    chunks: Sequence[Dict[str, Any]],
    tok_budget: int,
    rng: random.Random,
    *,
    shuffle: bool = True,
    pool_size: int = 256,
) -> List[List[int]]:
    idx = list(range(len(chunks)))
    if shuffle:
        rng.shuffle(idx)
    out: List[List[int]] = []
    ps = max(1, int(pool_size))
    for p in range(0, len(idx), ps):
        pool_raw = idx[p : p + ps]
        # Only length-sort when lengths actually vary significantly; otherwise keep shuffled
        # order so equal-length packed rows don't cluster by family/density inside micro-batches.
        lens = [len(chunks[i]["ids"]) for i in pool_raw]
        if shuffle and lens and (max(lens) - min(lens) <= 64):
            pool = pool_raw
        else:
            pool = sorted(pool_raw, key=lambda i: len(chunks[i]["ids"]))
        cur: List[int] = []
        cur_max = 0
        for i in pool:
            l8 = _pad_to_8(len(chunks[i]["ids"]))
            nm = l8 if l8 > cur_max else cur_max
            if cur and nm * (len(cur) + 1) > tok_budget:
                out.append(cur)
                cur = [i]
                cur_max = l8
            else:
                cur.append(i)
                cur_max = nm
        if cur:
            out.append(cur)
    if shuffle:
        # Deterministically shuffle BOTH item order within each micro-batch and batch order
        for batch in out:
            rng.shuffle(batch)
        rng.shuffle(out)
    return out


def collate_weighted_batch(
    chunks: Sequence[Dict[str, Any]],
    batch_indices: Sequence[int],
    pad_id: int,
    device: Any,
    *,
    bucket_multipliers: Optional[Dict[str, float]] = None,
    corr_mult: float = 1.0,
    weight_global_scale: float = 1.0,
) -> Tuple[Any, Any, Any, Any, int, float]:
    """Right-pad weighted micro-batch to multiple of 8.

    Returns `(input_ids, labels, weights, segment_ids, n_real_tokens, local_weight_sum)`.
    """
    max_len = _pad_to_8(max(len(chunks[i]["ids"]) for i in batch_indices))
    bsz = len(batch_indices)
    inp = torch.full((bsz, max_len), int(pad_id), dtype=torch.long)
    lab = torch.full((bsz, max_len), -100, dtype=torch.long)
    wts = torch.zeros((bsz, max_len), dtype=torch.float32)
    sids = torch.zeros((bsz, max_len), dtype=torch.long)
    n_real = 0
    w_sum = 0.0
    for row, idx in enumerate(batch_indices):
        c = chunks[idx]
        n = len(c["ids"])
        inp[row, :n] = torch.tensor(c["ids"], dtype=torch.long)
        lab[row, :n] = torch.tensor(c["labels"], dtype=torch.long)
        c_wts = c["weights"]
        c_segs = c["segments"]
        if bucket_multipliers or corr_mult != 1.0 or weight_global_scale != 1.0:
            c_corr = c.get("corr_mask") or [0] * n
            bm = bucket_multipliers or {}
            cm_f = float(corr_mult)
            gs_f = float(weight_global_scale)
            scaled_w = [
                float(w)
                * float(bm.get(s if s in bm else _canonical_bucket(s), 1.0))
                * (cm_f if int(is_c) > 0 else 1.0)
                * gs_f
                if (int(l) != -100 and float(w) > 0.0) else 0.0
                for l, w, s, is_c in zip(c["labels"], c_wts, c_segs, c_corr)
            ]
            wts[row, :n] = torch.tensor(scaled_w, dtype=torch.float32)
            w_sum += sum(scaled_w[1:])
        else:
            wts[row, :n] = torch.tensor(c_wts, dtype=torch.float32)
            w_sum += float(c["weight_sum"])
        sids[row, :n] = torch.tensor(
            [SEG_NAME_TO_ID.get(s, 0) for s in c_segs],
            dtype=torch.long,
        )
        n_real += n
    nb = getattr(device, "type", "cpu") == "cuda"
    return (
        inp.to(device, non_blocking=nb),
        lab.to(device, non_blocking=nb),
        wts.to(device, non_blocking=nb),
        sids.to(device, non_blocking=nb),
        n_real,
        w_sum,
    )


def get_wsd_decay_start_step(
    total_steps: int,
    *,
    warmup_ratio: float = 0.03,
    wsd_decay_ratio: float = 0.15,
) -> int:
    """Return exact 0-based step index where WSD decay begins (plateau ends before this step)."""
    total = max(1, int(total_steps))
    if total <= 1:
        return total
    warmup = max(1, min(total - 1, int(round(total * float(warmup_ratio)))))
    d_ratio = max(0.0, min(0.95, float(wsd_decay_ratio)))
    if d_ratio <= 0.0 or total <= warmup:
        return total
    decay_steps = max(1, min(total - warmup, int(round(total * d_ratio))))
    return total - decay_steps


def compute_lr_multiplier(
    step: int,
    total_steps: int,
    *,
    schedule: str = "cosine",
    warmup_ratio: float = 0.03,
    min_lr_ratio: float = 0.20,
    wsd_decay_ratio: float = 0.15,
    wsd_decay_type: str = "cosine",
) -> float:
    """Pure-Python LR multiplier for `cosine` or `wsd` (Warmup-Stable-Decay) schedules."""
    sched = str(schedule or "cosine").lower().strip()
    if sched not in ("cosine", "wsd"):
        raise ValueError(f"Unsupported lr_schedule {schedule!r}; expected cosine|wsd")
    total = max(1, int(total_steps))
    st = max(0, int(step))
    floor = max(0.0, min(1.0, float(min_lr_ratio)))
    warmup = max(1, int(round(total * float(warmup_ratio)))) if total > 1 else 1
    if total > 1:
        warmup = min(warmup, total - 1) if sched == "wsd" else warmup

    if st < warmup:
        return float(st + 1) / float(warmup)
    if total <= warmup:
        return 1.0

    if sched == "wsd":
        decay_start = get_wsd_decay_start_step(total, warmup_ratio=warmup_ratio, wsd_decay_ratio=wsd_decay_ratio)
        if st < decay_start:
            return 1.0
        decay_steps = max(1, total - decay_start)
        prog = min(1.0, float(st - decay_start + 1) / float(decay_steps))
        if wsd_decay_type == "linear":
            return 1.0 - (1.0 - floor) * prog
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * prog))

    prog = min(1.0, float(st - warmup) / float(total - warmup))
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * prog))


def build_lr_schedule(
    optimizer: Any,
    total_steps: int,
    *,
    schedule: str = "cosine",
    warmup_ratio: float = 0.03,
    min_lr_ratio: float = 0.20,
    wsd_decay_ratio: float = 0.15,
    wsd_decay_type: str = "cosine",
) -> Any:
    """Build PyTorch LambdaLR supporting `cosine` and `wsd` schedules."""
    def lr_lambda(step: int) -> float:
        return compute_lr_multiplier(
            step,
            total_steps,
            schedule=schedule,
            warmup_ratio=warmup_ratio,
            min_lr_ratio=min_lr_ratio,
            wsd_decay_ratio=wsd_decay_ratio,
            wsd_decay_type=wsd_decay_type,
        )

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def build_cosine_schedule_with_floor(
    optimizer: Any,
    total_steps: int,
    *,
    warmup_ratio: float = 0.03,
    min_lr_ratio: float = 0.20,
) -> Any:
    """Plan §5 cosine schedule: 3% linear warmup decaying to 20% LR floor."""
    return build_lr_schedule(
        optimizer,
        total_steps,
        schedule="cosine",
        warmup_ratio=warmup_ratio,
        min_lr_ratio=min_lr_ratio,
    )


def _build_optimizer(
    trainable_params: Sequence[Any],
    lr: float,
    optimizer_name: str,
    device: Any,
    *,
    weight_decay: float = 0.01,
) -> Any:
    """Construct AdamW / fused AdamW / bitsandbytes AdamW8bit with graceful fallbacks."""
    name = str(optimizer_name or "adamw").lower().strip()
    if name in ("adamw_8bit", "paged_adamw_8bit") and getattr(device, "type", "cpu") == "cuda":
        try:
            import bitsandbytes as bnb  # type: ignore

            cls = bnb.optim.PagedAdamW8bit if name == "paged_adamw_8bit" else bnb.optim.AdamW8bit
            return cls(trainable_params, lr=lr, weight_decay=weight_decay)
        except Exception:
            pass
    if name in ("adamw_fused", "adamw_8bit", "paged_adamw_8bit") and getattr(device, "type", "cpu") == "cuda":
        try:
            return torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay, fused=True)
        except Exception:
            pass
    return torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)


def load_jsonl(path: Path, limit: int = 0) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))
            if limit > 0 and len(rows) >= limit:
                break
    return rows


def _safe_save_tokenizer(tok: Any, out_dir: Path) -> None:
    if tok is None or not hasattr(tok, "save_pretrained"):
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("tekken.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        p = out_dir / fname
        if p.exists():
            try:
                os.chmod(p, 0o644)
            except OSError:
                pass
    tok.save_pretrained(str(out_dir))


def _from_pretrained_compat(model_cls: Any, model_path: str, **kwargs: Any) -> Any:
    sig = inspect.signature(model_cls.from_pretrained)
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    filtered = dict(kwargs)
    if not accepts_var_kw:
        if "dtype" in filtered and "dtype" not in sig.parameters and "torch_dtype" in sig.parameters:
            filtered["torch_dtype"] = filtered.pop("dtype")
        if "use_kernels" in filtered and "use_kernels" not in sig.parameters:
            filtered.pop("use_kernels")
    try:
        return model_cls.from_pretrained(model_path, **filtered)
    except TypeError as exc:
        msg = str(exc)
        if "use_kernels" in msg and "use_kernels" in filtered:
            filtered.pop("use_kernels")
            return model_cls.from_pretrained(model_path, **filtered)
        if "dtype" in msg and "dtype" in filtered:
            filtered["torch_dtype"] = filtered.pop("dtype")
            return model_cls.from_pretrained(model_path, **filtered)
        raise


def load_model_for_strategy(
    model_path: str,
    strategy: GPUStrategy,
    *,
    local_rank: int = 0,
    init_lora_dir: Optional[Path] = None,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Load tokenizer + HF causal LM configured according to `GPUStrategy` (LoRA DDP or Full-Weight FSDP)."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required to load HF models")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    if strategy.disable_gqa_in_sdpa:
        try:
            import transformers.integrations.sdpa_attention as sa

            sa.use_gqa_in_sdpa = lambda *a, **k: False
        except Exception:
            pass

    quant_cfg = None
    if strategy.load_in_4bit:
        from transformers import BitsAndBytesConfig

        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=strategy.torch_dtype,
            llm_int8_skip_modules=["lm_head"],
        )

    device_map = {"": int(local_rank)} if torch.cuda.is_available() else {"": "cpu"}
    base = _from_pretrained_compat(
        AutoModelForCausalLM,
        model_path,
        trust_remote_code=True,
        quantization_config=quant_cfg,
        dtype=strategy.torch_dtype,
        device_map=device_map,
        attn_implementation="sdpa",
        use_kernels=False,
    )
    base.config.use_cache = False

    if strategy.use_grad_checkpointing:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(base, "enable_input_require_grads"):
            base.enable_input_require_grads()
        if strategy.gc_skip_layers > 0:
            layers = [
                m
                for m in base.modules()
                if hasattr(m, "gradient_checkpointing") and not callable(m.gradient_checkpointing)
            ]
            for m in layers[-min(strategy.gc_skip_layers, len(layers)) :]:
                m.gradient_checkpointing = False

    if strategy.training_mode in ("full_fsdp", "full_single"):
        for p in base.parameters():
            p.requires_grad_(True)
        model = base
        if strategy.training_mode == "full_fsdp" and dist.is_available() and dist.is_initialized():
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy

            model = FSDP(
                base,
                sharding_strategy=ShardingStrategy.FULL_SHARD,
                device_id=torch.cuda.current_device() if torch.cuda.is_available() else None,
            )
    else:
        from peft import LoraConfig, PeftModel, get_peft_model

        for p in base.parameters():
            p.requires_grad_(False)
        if init_lora_dir is not None and (init_lora_dir / "adapter_config.json").is_file():
            model = PeftModel.from_pretrained(base, str(init_lora_dir), is_trainable=True)
        else:
            lora_cfg = LoraConfig(
                r=int(strategy.lora_r),
                lora_alpha=int(strategy.lora_alpha),
                lora_dropout=float(strategy.lora_dropout),
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=list(strategy.lora_targets),
            )
            model = get_peft_model(base, lora_cfg)
        if strategy.use_grad_scaler:
            for p in model.parameters():
                if p.requires_grad and p.dtype != torch.float32:
                    p.data = p.data.float()

    info = {
        "strategy": strategy.name,
        "backbone": strategy.backbone_key,
        "training_mode": strategy.training_mode,
        "precision": strategy.precision,
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    return tok, model, info


def save_atomic_checkpoint(
    ckpt_dir: Path,
    model: Any,
    tok: Any,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    state: Dict[str, Any],
    py_rng: random.Random,
) -> None:
    """Atomically write checkpoint (`ckpt.tmp` -> swap -> `ckpt`) preserving optimizer/RNG/manifest."""
    ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_dir.with_name(ckpt_dir.name + ".tmp")
    old = ckpt_dir.with_name(ckpt_dir.name + ".old")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)

    raw = _unwrap_model(model)
    if hasattr(raw, "peft_config") and hasattr(raw, "save_pretrained"):
        raw.save_pretrained(str(tmp / "lora"))
    elif hasattr(raw, "save_pretrained"):
        raw.save_pretrained(str(tmp / "hf"), safe_serialization=True)
    else:
        torch.save(raw.state_dict(), tmp / "model.pt")
    _safe_save_tokenizer(tok, tmp / ("lora" if hasattr(raw, "peft_config") else "hf"))

    payload = dict(state)
    payload["optimizer"] = optimizer.state_dict()
    payload["scheduler"] = scheduler.state_dict() if scheduler is not None else None
    payload["scaler"] = scaler.state_dict() if scaler is not None else None
    payload["torch_rng"] = torch.get_rng_state()
    payload["cuda_rng"] = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
    payload["py_rng"] = py_rng.getstate()
    torch.save(payload, tmp / "state.pt")
    _atomic_write_json(tmp / "meta.json", {k: v for k, v in state.items() if isinstance(v, (int, float, str, bool, dict, list))})

    shutil.rmtree(old, ignore_errors=True)
    if ckpt_dir.exists():
        os.rename(ckpt_dir, old)
    os.rename(tmp, ckpt_dir)
    shutil.rmtree(old, ignore_errors=True)


def load_atomic_checkpoint(
    ckpt_dir: Path,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    py_rng: random.Random,
    device: Any,
) -> Optional[Dict[str, Any]]:
    chosen: Optional[Path] = None
    for cand in (ckpt_dir, ckpt_dir.with_name(ckpt_dir.name + ".old")):
        if (cand / "state.pt").is_file():
            chosen = cand
            break
    if chosen is None:
        return None
    raw = _unwrap_model(model)
    if hasattr(raw, "peft_config") and (chosen / "lora").is_dir():
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        sf = chosen / "lora" / "adapter_model.safetensors"
        adapters = load_file(str(sf), device=str(device)) if sf.is_file() else torch.load(chosen / "lora" / "adapter_model.bin", map_location=device, weights_only=True)
        set_peft_model_state_dict(raw, adapters)
    elif (chosen / "hf" / "model.safetensors").is_file():
        from safetensors.torch import load_file

        raw.load_state_dict(load_file(str(chosen / "hf" / "model.safetensors"), device=str(device)), strict=False)
    elif (chosen / "hf" / "model.safetensors.index.json").is_file():
        from safetensors.torch import load_file

        idx_data = json.loads((chosen / "hf" / "model.safetensors.index.json").read_text(encoding="utf-8"))
        for shard_name in sorted(set(idx_data.get("weight_map", {}).values())):
            shard_sd = load_file(str(chosen / "hf" / shard_name), device=str(device))
            raw.load_state_dict(shard_sd, strict=False)
    elif (chosen / "model.pt").is_file():
        raw.load_state_dict(torch.load(chosen / "model.pt", map_location=device, weights_only=True))

    st = torch.load(chosen / "state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(st.pop("optimizer"))
    if scheduler is not None and st.get("scheduler") is not None:
        scheduler.load_state_dict(st.pop("scheduler"))
    if scaler is not None and st.get("scaler") is not None:
        scaler.load_state_dict(st.pop("scaler"))
    if st.get("torch_rng") is not None:
        torch.set_rng_state(st.pop("torch_rng"))
    if st.get("cuda_rng") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(st.pop("cuda_rng"))
    if st.get("py_rng") is not None:
        py_rng.setstate(st.pop("py_rng"))
    return st


def normalize_merge_weights(weights: Optional[Sequence[float]], n_models: int) -> List[float]:
    """Normalize non-negative finite linear soup weights to sum to exact 1.0."""
    n = int(n_models)
    if n <= 0:
        raise ValueError("Need at least 1 model to merge")
    if weights is None or len(weights) == 0:
        return [1.0 / float(n)] * n
    if len(weights) != n:
        raise ValueError(f"merge weights count {len(weights)} does not match model count {n}")
    vals = [float(w) for w in weights]
    for w in vals:
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(f"Merge weights must be finite and >= 0, got {vals}")
    total = sum(vals)
    if total <= 0.0:
        raise ValueError(f"Sum of merge weights must be > 0, got {vals}")
    return [w / total for w in vals]


def validate_merge_compatibility(key_shapes_list: Sequence[Dict[str, Tuple[int, ...]]]) -> None:
    """Validate that all checkpoints/adapters share identical key sets and tensor shapes."""
    if not key_shapes_list:
        raise ValueError("Cannot merge empty list of state dicts")
    ref = key_shapes_list[0]
    ref_keys = set(ref.keys())
    for idx, ks in enumerate(key_shapes_list[1:], start=1):
        cur_keys = set(ks.keys())
        if cur_keys != ref_keys:
            missing = sorted(ref_keys - cur_keys)[:8]
            extra = sorted(cur_keys - ref_keys)[:8]
            raise ValueError(
                f"Merge key mismatch at model[{idx}]: missing={missing}, extra={extra}"
            )
        for k in sorted(ref_keys):
            if tuple(ks[k]) != tuple(ref[k]):
                raise ValueError(
                    f"Merge shape mismatch for key {k!r} at model[{idx}]: {tuple(ks[k])} != {tuple(ref[k])}"
                )


def linear_merge_state_dicts_pure(
    state_dicts: Sequence[Dict[str, Sequence[float]]],
    weights: Optional[Sequence[float]] = None,
) -> Tuple[Dict[str, List[float]], List[float]]:
    """Pure-Python weighted linear average of flat float state dicts (used for tests & validation)."""
    norm_w = normalize_merge_weights(weights, len(state_dicts))
    key_shapes = [{k: (len(v),) for k, v in sd.items()} for sd in state_dicts]
    validate_merge_compatibility(key_shapes)
    merged: Dict[str, List[float]] = {}
    for k in state_dicts[0]:
        length = len(state_dicts[0][k])
        acc = [0.0] * length
        for sd, w in zip(state_dicts, norm_w):
            vec = sd[k]
            for i in range(length):
                acc[i] += w * float(vec[i])
        merged[k] = acc
    return merged, norm_w


def linear_merge_state_dicts_torch(
    state_dicts: Sequence[Dict[str, Any]],
    weights: Optional[Sequence[float]] = None,
) -> Tuple[Dict[str, Any], List[float]]:
    """FP32-accumulated linear weighted average of PyTorch tensor state dicts."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch required for linear_merge_state_dicts_torch")
    norm_w = normalize_merge_weights(weights, len(state_dicts))
    key_shapes = [{k: tuple(v.shape) for k, v in sd.items()} for sd in state_dicts]
    validate_merge_compatibility(key_shapes)
    merged: Dict[str, Any] = {}
    for k, ref_t in state_dicts[0].items():
        if ref_t.is_floating_point():
            acc = ref_t.float() * norm_w[0]
            for sd, w in zip(state_dicts[1:], norm_w[1:]):
                acc.add_(sd[k].float(), alpha=w)
            merged[k] = acc.to(dtype=ref_t.dtype)
        else:
            merged[k] = ref_t.clone()
    return merged, norm_w


def _load_single_tensor_file(path: Path) -> Dict[str, Any]:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path), device="cpu")
    return torch.load(str(path), map_location="cpu", weights_only=True)


def _save_single_tensor_file(state_dict: Dict[str, Any], path: Path) -> None:
    if path.suffix == ".safetensors":
        from safetensors.torch import save_file

        save_file(state_dict, str(path))
    else:
        torch.save(state_dict, str(path))


def _copy_aux_files(src_dir: Path, dst_dir: Path, skip_names: Set[str]) -> None:
    for item in src_dir.iterdir():
        if item.is_file() and item.name not in skip_names:
            if item.suffix in (".json", ".txt", ".model", ".jinja", ".md"):
                shutil.copy2(item, dst_dir / item.name)


def merge_model_soup(
    model_paths: Sequence[Path],
    out_dir: Path,
    weights: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Linearly average compatible LoRA adapters OR full HF checkpoints into `out_dir` atomically."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for merge_model_soup")
    paths = [Path(p) for p in model_paths]
    if not paths:
        raise ValueError("merge_model_soup requires at least one model path")
    for p in paths:
        if not p.is_dir():
            raise FileNotFoundError(f"Merge source directory not found: {p}")

    norm_w = normalize_merge_weights(weights, len(paths))
    is_lora = [(p / "adapter_config.json").is_file() for p in paths]
    is_hf = [(p / "config.json").is_file() for p in paths]

    if all(is_lora):
        mode = "lora_soup"
    elif all(is_hf) and not any(is_lora):
        mode = "hf_soup"
    else:
        raise ValueError(
            "All merge sources must either be LoRA adapters (adapter_config.json) "
            "or full HF checkpoints (config.json) sharing the same trunk"
        )

    out_dir = Path(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir.parent / f".{out_dir.name}.tmp.{os.getpid()}"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        if mode == "lora_soup":
            cfgs = [json.loads((p / "adapter_config.json").read_text(encoding="utf-8")) for p in paths]
            ref_cfg = cfgs[0]
            for idx, cfg in enumerate(cfgs[1:], start=1):
                for key in ("r", "lora_alpha", "target_modules"):
                    v_cur, v_ref = cfg.get(key), ref_cfg.get(key)
                    if key == "target_modules" and isinstance(v_cur, (list, tuple, set)) and isinstance(v_ref, (list, tuple, set)):
                        v_cur, v_ref = sorted(str(x) for x in v_cur), sorted(str(x) for x in v_ref)
                    if v_cur != v_ref:
                        raise ValueError(
                            f"Incompatible LoRA adapter config key {key!r} at {paths[idx]}: "
                            f"{cfg.get(key)!r} != {ref_cfg.get(key)!r}"
                        )
            sds: List[Dict[str, Any]] = []
            for p in paths:
                sf = p / "adapter_model.safetensors"
                bn = p / "adapter_model.bin"
                if sf.is_file():
                    sds.append(_load_single_tensor_file(sf))
                elif bn.is_file():
                    sds.append(_load_single_tensor_file(bn))
                else:
                    raise FileNotFoundError(f"Missing adapter_model.(safetensors|bin) in {p}")
            merged_sd, _ = linear_merge_state_dicts_torch(sds, norm_w)
            use_sf = True
            try:
                import safetensors.torch  # noqa: F401
            except ImportError:
                use_sf = False
            out_name = "adapter_model.safetensors" if use_sf else "adapter_model.bin"
            _save_single_tensor_file(merged_sd, tmp_dir / out_name)
            _copy_aux_files(paths[0], tmp_dir, {"adapter_model.safetensors", "adapter_model.bin", "merge_manifest.json"})
            n_keys = len(merged_sd)
        else:
            # Full HF checkpoint soup (supports single-file or sharded safetensors / bin)
            has_idx = [(p / "model.safetensors.index.json").is_file() for p in paths]
            if any(has_idx):
                if not all(has_idx):
                    raise ValueError("Cannot mix sharded and unsharded HF checkpoints in merge_model_soup")
                indices = [json.loads((p / "model.safetensors.index.json").read_text(encoding="utf-8")) for p in paths]
                ref_wm = indices[0]["weight_map"]
                ref_keys = set(ref_wm.keys())
                for idx_i, ind in enumerate(indices[1:], start=1):
                    if set(ind["weight_map"].keys()) != ref_keys:
                        raise ValueError(f"Sharded HF key mismatch at {paths[idx_i]}")
                # Group keys by first model's shard files to keep peak RAM low
                shards_to_keys: Dict[str, List[str]] = {}
                for k, shard_f in ref_wm.items():
                    shards_to_keys.setdefault(shard_f, []).append(k)
                loaded_caches: List[Dict[str, Dict[str, Any]]] = [{} for _ in paths]

                def _get_tensor(m_idx: int, k: str) -> Any:
                    sf_name = indices[m_idx]["weight_map"][k]
                    cache = loaded_caches[m_idx]
                    if sf_name not in cache:
                        # Keep cache bounded to current shard
                        cache.clear()
                        cache[sf_name] = _load_single_tensor_file(paths[m_idx] / sf_name)
                    return cache[sf_name][k]

                for shard_f, s_keys in sorted(shards_to_keys.items()):
                    shard_out: Dict[str, Any] = {}
                    for k in s_keys:
                        ts = [_get_tensor(i, k) for i in range(len(paths))]
                        merged_k, _ = linear_merge_state_dicts_torch([{k: t} for t in ts], norm_w)
                        shard_out[k] = merged_k[k]
                    _save_single_tensor_file(shard_out, tmp_dir / shard_f)
                shutil.copy2(paths[0] / "model.safetensors.index.json", tmp_dir / "model.safetensors.index.json")
                _copy_aux_files(paths[0], tmp_dir, {"model.safetensors", "pytorch_model.bin", "model.safetensors.index.json", "merge_manifest.json"})
                n_keys = len(ref_keys)
            else:
                sds = []
                for p in paths:
                    sf = p / "model.safetensors"
                    bn = p / "pytorch_model.bin"
                    if sf.is_file():
                        sds.append(_load_single_tensor_file(sf))
                    elif bn.is_file():
                        sds.append(_load_single_tensor_file(bn))
                    else:
                        raise FileNotFoundError(f"Missing model.safetensors or pytorch_model.bin in {p}")
                merged_sd, _ = linear_merge_state_dicts_torch(sds, norm_w)
                use_sf = True
                try:
                    import safetensors.torch  # noqa: F401
                except ImportError:
                    use_sf = False
                out_name = "model.safetensors" if use_sf else "pytorch_model.bin"
                _save_single_tensor_file(merged_sd, tmp_dir / out_name)
                _copy_aux_files(paths[0], tmp_dir, {"model.safetensors", "pytorch_model.bin", "merge_manifest.json"})
                n_keys = len(merged_sd)

        manifest = {
            "mode": mode,
            "models": [str(p) for p in paths],
            "normalized_weights": [round(w, 8) for w in norm_w],
            "num_tensors": n_keys,
            "out_dir": str(out_dir),
        }
        _atomic_write_json(tmp_dir / "merge_manifest.json", manifest)
        shutil.rmtree(out_dir, ignore_errors=True)
        os.rename(tmp_dir, out_dir)
        return manifest
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def merge_adapter_clean(
    base_model_path: str,
    lora_dir: Path,
    out_merged: Path,
    strategy: GPUStrategy,
) -> Path:
    """Merge LoRA adapter cleanly into a 16-bit HF checkpoint ready for GGUF export."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tok = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    dtype = torch.bfloat16 if strategy.precision == "bf16" else (torch.float16 if torch.cuda.is_available() else torch.float32)
    base = _from_pretrained_compat(
        AutoModelForCausalLM,
        base_model_path,
        trust_remote_code=True,
        dtype=dtype,
        device_map={"": "cpu"},
        use_kernels=False,
    )
    merged = PeftModel.from_pretrained(base, str(lora_dir)).merge_and_unload()
    tmp_dir = out_merged.parent / f".{out_merged.name}.tmp"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(tmp_dir), safe_serialization=True)
    _safe_save_tokenizer(tok, tmp_dir)
    shutil.rmtree(out_merged, ignore_errors=True)
    os.rename(tmp_dir, out_merged)
    del merged, base
    gc.collect()
    return out_merged


# =============================================================================
# 10. Core Training Loops (Smoke, Midtrain, 3-Stage SFT, DPO/SimPO, Dr.GRPO)
# =============================================================================

def _collect_chunk_kl_positions(
    chunk: Dict[str, Any],
    *,
    prefer_tags: Tuple[str, ...] = ("act", "meta"),
) -> List[int]:
    """Return shift-aligned input positions predicting supervised tokens (preferring `act`/`meta`)."""
    labels = chunk.get("labels", ())
    weights = chunk.get("weights", ())
    segs = chunk.get("segments", ())
    preferred: List[int] = []
    fallback: List[int] = []
    for t in range(max(0, len(labels) - 1)):
        if int(labels[t + 1]) != -100 and float(weights[t + 1]) > 0.0:
            fallback.append(t)
            b = _canonical_bucket(segs[t + 1] if t + 1 < len(segs) else "", False, orthogonal_tags=True)
            if b in prefer_tags:
                preferred.append(t)
    return preferred if preferred else fallback


def _chunk_selected_token_lps(
    model: Any,
    chunk: Dict[str, Any],
    pos_idxs: Sequence[int],
    device: Any,
    *,
    chunk_size: int = 512,
    sdpa_backends: Sequence[str] = (),
) -> Any:
    """Compute logprobs at exact input positions `pos_idxs` predicting `ids[t+1]` using chunked `lm_head`."""
    ids = chunk["ids"]
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    pt = torch.tensor(list(pos_idxs), dtype=torch.long, device=device)
    targets = torch.tensor([int(ids[t + 1]) for t in pos_idxs], dtype=torch.long, device=device)
    extra_kw: Dict[str, Any] = {}
    if chunk.get("position_ids") is not None:
        extra_kw["position_ids"] = torch.tensor([chunk["position_ids"]], dtype=torch.long, device=device)
    if chunk.get("doc_ids") is not None:
        doc_t = torch.tensor([chunk["doc_ids"]], dtype=torch.long, device=device)
        m_dtype = torch.get_autocast_gpu_dtype() if (device.type == "cuda" and torch.is_autocast_enabled() and hasattr(torch, "get_autocast_gpu_dtype")) else torch.float32
        extra_kw["attention_mask"] = build_packed_block_causal_mask(doc_t, dtype=m_dtype)

    backbone, lm_head, scale = resolve_backbone_and_head(model)
    if backbone is not None and lm_head is not None and callable(lm_head):
        bb_kw = {"input_ids": inp, "use_cache": False, **extra_kw}
        if "attention_mask" not in bb_kw:
            bb_kw["attention_mask"] = None
        with _sdpa_context(device, sdpa_backends):
            out = _call_mod_compat(backbone, bb_kw)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        h_sel = hidden[0, pt, :]
        return _project_hidden_to_token_lps(lm_head, h_sel, targets, scale=scale, chunk_size=chunk_size)

    mod_kw = {"input_ids": inp, **extra_kw}
    with _sdpa_context(device, sdpa_backends):
        out = _call_mod_compat(model, mod_kw)
    logits = (out.logits if hasattr(out, "logits") else out)[0, pt, :].float()
    if scale != 1.0:
        logits = logits * scale
    return -F.cross_entropy(logits, targets, reduction="none")


def _eval_unweighted_val_chunks(
    model: Any,
    val_chunks: Sequence[Dict[str, Any]],
    pad_id: int,
    device: Any,
    strategy: GPUStrategy,
    *,
    fused_ce: str = "chunked",
    orthogonal_tags: bool = False,
) -> Dict[str, Any]:
    """Evaluate unweighted per-bucket & overall raw CE on held-out `val_chunks`."""
    was_training = bool(getattr(model, "training", False))
    if hasattr(model, "eval"):
        model.eval()
    acc = SegmentMetricsAccumulator()
    use_amp = device.type == "cuda" and strategy.precision in ("fp16", "bf16")
    try:
        with torch.no_grad():
            for ch in val_chunks:
                raw_w = [1.0 if (int(l) != -100 and float(w) > 0.0) else 0.0 for l, w in zip(ch["labels"], ch["weights"])]
                eval_ch = dict(ch)
                eval_ch["weights"] = raw_w
                eval_ch["weight_sum"] = float(sum(raw_w[1:]))
                if eval_ch["weight_sum"] <= 0.0:
                    continue
                if orthogonal_tags:
                    eval_ch["segments"] = [
                        _canonical_bucket(s, False, orthogonal_tags=True) if float(w) > 0.0 else "context"
                        for s, w in zip(ch["segments"], raw_w)
                    ]
                inp, lab, wts, sids, _, _ = collate_weighted_batch([eval_ch], [0], pad_id, device)
                cm = collate_corr_mask([eval_ch], [0], int(inp.shape[1]), device)
                amp_ctx = torch.amp.autocast("cuda", dtype=strategy.torch_dtype, enabled=True) if use_amp else nullcontext()
                with amp_ctx:
                    _, info = compute_weighted_ce_loss(
                        model,
                        inp,
                        lab,
                        wts,
                        segment_ids=sids,
                        corr_mask=cm,
                        chunk_size=strategy.ce_chunk_size,
                        sdpa_backends=strategy.sdpa_backends,
                        fused_ce=fused_ce,
                        loss_balance="token",
                    )
                if info["n_sup"] > 0:
                    acc.add(
                        wce_by_bucket=info["segment_wce_sum"],
                        w_by_bucket=info["segment_weight_sum"],
                        raw_ce_by_bucket=info["segment_raw_ce_sum"],
                        tok_by_bucket=info["segment_tok_count"],
                        corr_stats=info["corr_stats"],
                        total_wce=info["weighted_ce_sum"],
                        total_w=info["weight_sum"],
                        total_raw_ce=info["raw_ce_sum"],
                        total_toks=float(info["n_sup"]),
                    )
    finally:
        if was_training and hasattr(model, "train"):
            model.train()
    return {
        "val_raw_ce": acc.raw_ce_mean(),
        "val_ce_by_bucket": acc.raw_ce_by_bucket(),
        "val_n_sup": int(round(acc.total_toks)),
        "val_corr_ce_share": acc.corrective_ce_share(),
    }


def _all_reduce_trainable_grads_avg(trainable_params: Sequence[Any], world_size: int) -> None:
    """Explicitly average gradients across DDP ranks when bypassed forward skipped DDP reducer."""
    ws = max(1, int(world_size))
    if ws <= 1 or not (dist.is_available() and dist.is_initialized()):
        return
    for p in trainable_params:
        if p.grad is None:
            continue
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad.div_(float(ws))


def compute_neftune_magnitude(alpha: float, seq_len: int, hidden_dim: int) -> float:
    """Compute NEFTune uniform noise bound: `mag = alpha / sqrt(L * d)` (Jain et al., ICLR 2024)."""
    a = float(alpha)
    L = int(seq_len)
    d = int(hidden_dim)
    if a <= 0.0 or L <= 0 or d <= 0 or not math.isfinite(a):
        return 0.0
    return a / math.sqrt(float(L * d))


def resolve_input_embeddings(model: Any) -> Optional[Any]:
    """Locate the input token embedding module across DDP / compile / PEFT / HF / custom models."""
    backbone, _, _ = resolve_backbone_and_head(model)
    for cand in (backbone, _unwrap_model(model)):
        if cand is None:
            continue
        if hasattr(cand, "get_input_embeddings"):
            try:
                emb = cand.get_input_embeddings()
                if emb is not None:
                    return emb
            except Exception:
                pass
        for attr in ("embed_tokens", "wte", "emb"):
            emb = getattr(cand, attr, None)
            if emb is not None:
                return emb
    return None


class NEFTuneHookHandle:
    """Removable forward-hook handle applying NEFTune noise ONLY during training forward passes."""

    def __init__(self, hook_handle: Any, state: Dict[str, Any], alpha: float) -> None:
        self._hook_handle = hook_handle
        self._state = state
        self.alpha = float(alpha)
        self.removed = False

    @property
    def enabled(self) -> bool:
        return bool(self._state.get("enabled", False)) and not self.removed

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self._state["enabled"] = bool(value)

    @property
    def calls_noised(self) -> int:
        return int(self._state.get("calls_noised", 0))

    @property
    def last_mag(self) -> float:
        return float(self._state.get("last_mag", 0.0))

    def remove(self) -> None:
        if not self.removed:
            self._state["enabled"] = False
            if self._hook_handle is not None and hasattr(self._hook_handle, "remove"):
                self._hook_handle.remove()
            self.removed = True


def install_neftune_hook(model: Any, alpha: float) -> Optional[NEFTuneHookHandle]:
    """Register a removable NEFTune forward hook on `model`'s input embeddings.

    Adds uniform noise `U(-mag, +mag)` with `mag = alpha / sqrt(L * d)` strictly when
    `module.training` is True and `state['enabled']` is True. Returns `None` if `alpha <= 0`.
    """
    a = float(alpha)
    if a <= 0.0 or not math.isfinite(a):
        return None
    emb = resolve_input_embeddings(model)
    if emb is None or not hasattr(emb, "register_forward_hook"):
        raise ValueError("Cannot install NEFTune hook: input embedding module not found")
    state: Dict[str, Any] = {"enabled": True, "calls_noised": 0, "last_mag": 0.0}

    def _neftune_hook(module: Any, _inputs: Any, output: Any) -> Any:
        if not state.get("enabled", False) or not bool(getattr(module, "training", False)):
            return output
        if output is None or getattr(output, "ndim", 0) < 2:
            return output
        if hasattr(output, "is_floating_point") and not output.is_floating_point():
            return output
        seq_len = int(output.shape[-2])
        hidden_dim = int(output.shape[-1])
        mag = compute_neftune_magnitude(a, seq_len, hidden_dim)
        if mag <= 0.0:
            return output
        state["calls_noised"] = int(state["calls_noised"]) + 1
        state["last_mag"] = mag
        noise = torch.empty_like(output).uniform_(-mag, mag)
        return output + noise

    h = emb.register_forward_hook(_neftune_hook)
    return NEFTuneHookHandle(h, state, a)


def score_chunk_difficulty(chunk: Dict[str, Any]) -> float:
    """Deterministic `[0.0, 1.0]` episode/chunk difficulty score for curriculum packing.

    Low scores = short, clean, single-turn foundational episodes.
    High scores = long, multi-turn, corrective/friction, meta/planning-heavy episodes.
    """
    explicit = chunk.get("difficulty")
    if explicit is not None:
        try:
            v = float(explicit)
            if math.isfinite(v):
                return max(0.0, min(1.0, v))
        except Exception:
            pass
    ids = chunk.get("ids") or ()
    labels = chunk.get("labels") or ()
    weights = chunk.get("weights") or ()
    segs = chunk.get("segments") or ()
    corr = chunk.get("corr_mask") or ()

    length_term = min(1.0, float(len(ids)) / 4096.0)
    n_sup = 0
    n_eot = 0
    n_corr = 0
    n_meta = 0
    for idx in range(1, len(labels)):
        lbl = int(labels[idx]) if idx < len(labels) else -100
        wt = float(weights[idx]) if idx < len(weights) else 0.0
        if lbl == -100 or wt <= 0.0:
            continue
        n_sup += 1
        sg = str(segs[idx]).lower() if idx < len(segs) else ""
        if sg == "eot":
            n_eot += 1
        elif sg == "meta":
            n_meta += 1
        if (idx < len(corr) and int(corr[idx]) > 0) or sg == "corrective":
            n_corr += 1

    denom = float(max(1, n_sup))
    turn_term = min(1.0, float(n_eot) / 6.0)
    corr_term = min(1.0, float(n_corr) / denom)
    meta_term = min(1.0, float(n_meta) / denom)
    return round(0.35 * length_term + 0.25 * turn_term + 0.30 * corr_term + 0.10 * meta_term, 6)


def order_curriculum_batches(
    batches: Sequence[List[int]],
    chunks: Sequence[Dict[str, Any]],
    *,
    mode: str = "balanced",
    epoch: int = 0,
    seed: int = 2026,
) -> List[List[int]]:
    """Order micro-batches / packed bins by dynamic multi-stage curriculum.

    - `balanced` (or `epoch >= 1`): deterministic shuffled order (preserves full mixing).
    - `easy_to_hard` (during `epoch == 0`): sorts batches into 3 tiers (easy 33%, medium 33%,
      hard 34%) by mean `score_chunk_difficulty` and deterministically shuffles *within* each
      tier so tag buckets stay diverse while progressing foundational -> friction/multi-turn.
    """
    m = str(mode or "balanced").lower().strip()
    if m not in ("balanced", "easy_to_hard"):
        raise ValueError(f"Unsupported sft_curriculum mode {mode!r}; expected balanced|easy_to_hard")
    out = [list(b) for b in batches]
    if len(out) <= 1 or m == "balanced" or int(epoch) >= 1:
        if m == "easy_to_hard" and int(epoch) >= 1:
            random.Random(int(seed) + 1009 * int(epoch)).shuffle(out)
        return out

    rng = random.Random(int(seed) + 1009 * int(epoch))
    scored: List[Tuple[float, int, List[int]]] = []
    for bi, b in enumerate(out):
        if b:
            d_mean = sum(score_chunk_difficulty(chunks[i]) for i in b) / float(len(b))
        else:
            d_mean = 0.0
        scored.append((d_mean, bi, b))
    scored.sort(key=lambda t: (t[0], t[1]))

    n = len(scored)
    cut1 = max(1, n // 3)
    cut2 = max(cut1, (2 * n) // 3)
    tier_easy = [t[2] for t in scored[:cut1]]
    tier_med = [t[2] for t in scored[cut1:cut2]]
    tier_hard = [t[2] for t in scored[cut2:]]
    for tier in (tier_easy, tier_med, tier_hard):
        rng.shuffle(tier)
    return tier_easy + tier_med + tier_hard


VALID_QAT_MODES: Tuple[str, ...] = ("none", "q4_k", "q5_k")
VALID_DPO_LOSS_MODES: Tuple[str, ...] = ("", "dpo", "rpo", "ipo", "simpo", "cdpo", "rpo_v2", "kto", "orpo")


def validate_qat_config(qat_mode: str = "none", qat_start_frac: float = 0.20) -> Tuple[str, float]:
    """Validate optional QAT-LoRA configuration (`none|q4_k|q5_k`, `qat_start_frac in [0, 1)`)."""
    m = str(qat_mode or "none").lower().strip()
    if m not in VALID_QAT_MODES:
        raise ValueError(f"Unsupported qat_mode {qat_mode!r}; expected one of {VALID_QAT_MODES}")
    sf = float(qat_start_frac)
    if not (0.0 <= sf < 1.0) or not math.isfinite(sf):
        raise ValueError(f"qat_start_frac must be in [0, 1), got {qat_start_frac!r}")
    return m, sf


class QATScheduleHandle:
    """Removable QAT fake-quant schedule handle wrapping linear projections safely."""

    def __init__(
        self,
        originals: Sequence[Tuple[Any, Any]],
        state: Dict[str, Any],
        scheme: str,
        qat_start_frac: float,
        ramp_frac: float = 0.50,
    ) -> None:
        self._originals = list(originals)
        self._state = state
        self.scheme = str(scheme)
        self.qat_start_frac = float(qat_start_frac)
        self.ramp_frac = float(ramp_frac)
        self.removed = False

    @property
    def num_wrapped_layers(self) -> int:
        return len(self._originals)

    @property
    def alpha(self) -> float:
        return float(self._state.get("alpha", 0.0))

    def set_progress(self, step: int, total_steps: int, *, mode: str = "cosine") -> float:
        try:
            from omega_v7.v9_w2_qat_lora import qat_blend_factor

            a = qat_blend_factor(
                int(step),
                max(1, int(total_steps)),
                qat_start_frac=self.qat_start_frac,
                ramp_frac=self.ramp_frac,
                mode=mode,
            )
        except ImportError:
            tot = max(1, int(total_steps))
            frac = max(0.0, min(1.0, float(step) / float(tot)))
            if frac <= self.qat_start_frac:
                a = 0.0
            elif self.ramp_frac <= 0.0:
                a = 1.0
            else:
                t = min(1.0, (frac - self.qat_start_frac) / self.ramp_frac)
                a = float(t) if mode == "linear" else float(0.5 * (1.0 - math.cos(math.pi * t)))
        self._state["alpha"] = float(a)
        return float(a)

    def remove(self) -> None:
        if self.removed:
            return
        self._state["alpha"] = 0.0
        for mod, orig_fwd in self._originals:
            try:
                mod.forward = orig_fwd
            except Exception:
                pass
        self._originals.clear()
        self.removed = True


def install_qat_lora_hooks(
    model: Any,
    qat_mode: str = "none",
    *,
    qat_start_frac: float = 0.20,
    ramp_frac: float = 0.50,
    target_names: Sequence[str] = DEFAULT_LORA_TARGETS,
) -> Optional[QATScheduleHandle]:
    """Attach optional STE fake-quant wrappers (`q4_k|q5_k`) to linear projections.

    Returns `None` immediately (zero overhead) when `qat_mode == "none"`.
    Skips `embed_tokens` and `lm_head` (kept Q6_K/Q8_0 on export).
    """
    scheme, start_f = validate_qat_config(qat_mode, qat_start_frac)
    if scheme == "none":
        return None
    if not HAS_TORCH:
        raise RuntimeError(f"QAT mode {scheme!r} requires PyTorch")
    from omega_v7.v9_w2_qat_lora import QATFakeQuantFunction

    state: Dict[str, Any] = {"alpha": 0.0}
    target_set = {str(t) for t in target_names}
    originals: List[Tuple[Any, Any]] = []
    root = _unwrap_model(model)
    for name, mod in root.named_modules():
        low = name.lower()
        if "embed" in low or "lm_head" in low:
            continue
        leaf = name.rsplit(".", 1)[-1]
        is_target = (leaf in target_set) or (leaf == "base_layer" and any(t in name for t in target_set))
        if not is_target:
            continue
        if not (hasattr(mod, "weight") and getattr(mod, "weight", None) is not None and isinstance(mod.weight, nn.Parameter)):
            continue
        if not callable(getattr(mod, "forward", None)):
            continue
        orig_fwd = mod.forward
        bias_attr = getattr(mod, "bias", None)

        def _make_wrapped(_m=mod, _orig=orig_fwd, _b=bias_attr):
            def _qat_fwd(x: Any) -> Any:
                a = float(state["alpha"])
                if a <= 0.0 or not bool(getattr(_m, "training", False)):
                    return _orig(x)
                w_eff = QATFakeQuantFunction.apply(_m.weight, scheme, a)
                return F.linear(x, w_eff, _b)

            return _qat_fwd

        mod.forward = _make_wrapped()
        originals.append((mod, orig_fwd))
    return QATScheduleHandle(originals, state, scheme, start_f, ramp_frac=ramp_frac)


def run_weighted_sft_loop(
    model: Any,
    tok: Any,
    train_chunks: Sequence[Dict[str, Any]],
    strategy: GPUStrategy,
    out_dir: Path,
    *,
    lr: float,
    max_steps: int = 0,
    epochs: int = 1,
    save_every_steps: int = 250,
    save_every_mins: float = 90.0,
    resume: bool = False,
    seed: int = 2026,
    stage_name: str = "sft",
    dctx: Optional[DistContext] = None,
    pack_sequences: bool = False,
    pack_max_seq_len: Optional[int] = None,
    fused_ce: str = "chunked",
    loss_balance: str = "token",
    corrective_max_share: float = 0.20,
    corrective_max_ce_share: float = 0.25,
    act_min_share: float = 0.35,
    act_loss_mult: float = 1.0,
    orthogonal_tags: bool = False,
    ema_targets: Optional[Dict[str, float]] = None,
    sft_kl_beta: float = 0.0,
    sft_kl_max_chunks: int = 256,
    neftune_alpha: float = 0.0,
    sft_curriculum: str = "balanced",
    qat_mode: str = "none",
    qat_start_frac: float = 0.20,
    val_chunks: Optional[Sequence[Dict[str, Any]]] = None,
    eval_every_steps: int = 0,
    lr_schedule: str = "cosine",
    wsd_decay_ratio: float = 0.15,
    save_stable_ckpt: bool = False,
    torch_compile: bool = False,
) -> Dict[str, Any]:
    """Run DDP/FSDP-aware differential weighted CE training with atomic checkpoints & segment logging."""
    if not train_chunks:
        raise ValueError(f"Empty train_chunks for stage {stage_name!r}")
    if loss_balance not in ("token", "bucket", "ema_loss"):
        raise ValueError(f"Unsupported loss_balance {loss_balance!r}; expected token|bucket|ema_loss")
    if sft_curriculum not in ("balanced", "easy_to_hard"):
        raise ValueError(f"Unsupported sft_curriculum {sft_curriculum!r}; expected balanced|easy_to_hard")
    dctx = dctx or DistContext()
    device = next(model.parameters()).device
    pad_id = int(tok.pad_token_id) if getattr(tok, "pad_token_id", None) is not None else 0
    use_ortho = bool(orthogonal_tags or loss_balance == "ema_loss")

    if loss_balance == "ema_loss" and act_loss_mult != 1.0 and dctx.is_main:
        print(
            f"[{stage_name}] note: ignoring post-hoc act_loss_mult={act_loss_mult} under loss_balance='ema_loss' "
            "(target shares & sum-invariance are enforced automatically)",
            flush=True,
        )

    if torch_compile:
        model = _maybe_torch_compile(model, enabled=True)

    active_chunks: Sequence[Dict[str, Any]] = train_chunks
    is_packed = False
    if pack_sequences:
        p_cap = int(pack_max_seq_len) if (pack_max_seq_len and pack_max_seq_len > 0) else int(strategy.max_seq_len)
        active_chunks = pack_weighted_chunks(train_chunks, p_cap, pad_id=pad_id)
        is_packed = True
        if not active_chunks:
            raise ValueError(f"Sequence packing produced 0 rows for stage {stage_name!r}")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = _build_optimizer(trainable_params, lr=lr, optimizer_name=strategy.optimizer_name, device=device, weight_decay=0.01)

    py_rng = random.Random(seed)
    probe = make_token_budget_batches(active_chunks, strategy.micro_batch_tokens, random.Random(seed), shuffle=True)
    _, my_probe = shard_batches_for_rank(probe, dctx.rank, dctx.world_size)
    est_steps = max(1, math.ceil(len(my_probe) / float(max(1, strategy.grad_accum)))) * max(1, int(epochs))
    total_steps = int(max_steps) if max_steps > 0 else est_steps
    scheduler = build_lr_schedule(
        optimizer,
        total_steps,
        schedule=lr_schedule,
        warmup_ratio=0.03,
        min_lr_ratio=0.20,
        wsd_decay_ratio=wsd_decay_ratio,
    )
    decay_start_step = (
        get_wsd_decay_start_step(total_steps, warmup_ratio=0.03, wsd_decay_ratio=wsd_decay_ratio)
        if lr_schedule == "wsd"
        else total_steps
    )
    use_amp = device.type == "cuda" and strategy.precision in ("fp16", "bf16")
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and strategy.use_grad_scaler)) if device.type == "cuda" else None

    ckpt_dir = out_dir / "ckpt"
    stable_ckpt_dir = out_dir / "stable_plateau"
    stable_saved = (stable_ckpt_dir / "state.pt").is_file()
    opt_step = 0
    seen_tokens = 0
    seen_sup_tokens = 0
    start_epoch = 0
    if resume:
        st = load_atomic_checkpoint(ckpt_dir, model, optimizer, scheduler, scaler, py_rng, device)
        if st is not None:
            opt_step = int(st.get("opt_step", 0))
            seen_tokens = int(st.get("seen_tokens", 0))
            seen_sup_tokens = int(st.get("seen_sup_tokens", 0))
            start_epoch = int(st.get("epoch", 0))
            if (stable_ckpt_dir / "state.pt").is_file():
                stable_saved = True
        dist_barrier(dctx)

    chunk_b_totals: Optional[List[Dict[str, float]]] = None
    chunk_c_totals: Optional[List[Dict[str, float]]] = None
    ema_balancer: Optional[EMALossShareBalancer] = None
    if loss_balance in ("bucket", "ema_loss"):
        chunk_b_totals = [_chunk_bucket_weight_totals(ch, orthogonal_tags=use_ortho) for ch in active_chunks]
    if loss_balance == "ema_loss":
        chunk_c_totals = [_chunk_corr_bucket_weight_totals(ch) for ch in active_chunks]
        ema_balancer = EMALossShareBalancer(
            targets=ema_targets,
            corrective_max_ce_share=corrective_max_ce_share,
        )

    # Optional CPU-cached incumbent ref logprobs for `--sft-kl-beta > 0` (step-0 KL == 0.0!)
    kl_beta = max(0.0, float(sft_kl_beta))
    kl_cache: List[Tuple[int, List[int], List[float]]] = []
    kl_history: List[float] = []
    kl_step0: float = 0.0
    if kl_beta > 0.0:
        was_training = bool(getattr(model, "training", False))
        if hasattr(model, "eval"):
            model.eval()
        kl_candidates = list(range(len(active_chunks)))
        kl_cap = max(1, min(int(sft_kl_max_chunks), len(kl_candidates)))
        # Prioritize chunks containing act/meta tokens
        kl_candidates.sort(
            key=lambda ci: len(_collect_chunk_kl_positions(active_chunks[ci])),
            reverse=True,
        )
        kl_selected = kl_candidates[:kl_cap]
        with torch.no_grad():
            for ci in kl_selected:
                pos_idxs = _collect_chunk_kl_positions(active_chunks[ci])
                if not pos_idxs:
                    continue
                amp_ctx = torch.amp.autocast("cuda", dtype=strategy.torch_dtype, enabled=True) if use_amp else nullcontext()
                with amp_ctx:
                    ref_lps_t = _chunk_selected_token_lps(
                        model,
                        active_chunks[ci],
                        pos_idxs,
                        device,
                        chunk_size=strategy.ce_chunk_size,
                        sdpa_backends=strategy.sdpa_backends,
                    )
                kl_cache.append((ci, pos_idxs, [float(x) for x in ref_lps_t.detach().cpu().tolist()]))
            if kl_cache:
                ci0, p0, r0 = kl_cache[0]
                amp_ctx = torch.amp.autocast("cuda", dtype=strategy.torch_dtype, enabled=True) if use_amp else nullcontext()
                with amp_ctx:
                    pi0 = _chunk_selected_token_lps(
                        model,
                        active_chunks[ci0],
                        p0,
                        device,
                        chunk_size=strategy.ce_chunk_size,
                        sdpa_backends=strategy.sdpa_backends,
                    )
                r0_t = torch.tensor(r0, dtype=torch.float32, device=device)
                kl_step0 = float(compute_k3_kl_penalty_torch(pi0, r0_t).detach().item())
        if was_training and hasattr(model, "train"):
            model.train()
        if dctx.is_main:
            print(
                f"[{stage_name}] sft_kl_beta={kl_beta} cached_ref_chunks={len(kl_cache)} step0_kl={kl_step0:.8f}",
                flush=True,
            )

    t_start = time.monotonic()
    last_save_t = t_start
    losses: List[float] = []
    epoch_acc = SegmentMetricsAccumulator()
    last_win_shares: Dict[str, float] = {k: 0.0 for k in TRACKED_SEGMENT_BUCKETS}
    val_history: List[Dict[str, Any]] = []
    last_fused_used = fused_ce
    is_ddp = hasattr(nn, "parallel") and isinstance(model, nn.parallel.DistributedDataParallel)
    # Chunked/Liger CE bypasses DDP.forward(), so we sync grads explicitly via all_reduce
    bb_chk, lm_chk, _ = resolve_backbone_and_head(model)
    ddp_explicit_sync = is_ddp and (bb_chk is not None and lm_chk is not None and hasattr(lm_chk, "weight"))

    neftune_handle: Optional[NEFTuneHookHandle] = None
    if float(neftune_alpha) > 0.0:
        neftune_handle = install_neftune_hook(model, float(neftune_alpha))
        if dctx.is_main and neftune_handle is not None:
            print(f"[{stage_name}] installed NEFTune embedding hook (alpha={float(neftune_alpha):.2f})", flush=True)

    qat_mode_n, qat_start_n = validate_qat_config(qat_mode, qat_start_frac)
    qat_handle: Optional[QATScheduleHandle] = None
    if qat_mode_n != "none":
        qat_handle = install_qat_lora_hooks(model, qat_mode_n, qat_start_frac=qat_start_n)
        if dctx.is_main and qat_handle is not None:
            print(
                f"[{stage_name}] installed QAT-LoRA fake-quant ({qat_mode_n}, start={qat_start_n:.2f}, "
                f"layers={qat_handle.num_wrapped_layers})",
                flush=True,
            )

    try:
        model.train()
        for ep in range(start_epoch, max(1, int(epochs))):
            if max_steps > 0 and opt_step >= max_steps:
                break
            all_b = make_token_budget_batches(active_chunks, strategy.micro_batch_tokens, py_rng, shuffle=True)
            all_b = order_curriculum_batches(all_b, active_chunks, mode=sft_curriculum, epoch=ep, seed=seed)
            _, my_b = shard_batches_for_rank(all_b, dctx.rank, dctx.world_size)
            cur = 0
            while cur < len(my_b):
                if max_steps > 0 and opt_step >= max_steps:
                    break
                win = my_b[cur : cur + max(1, strategy.grad_accum)]
                cur += len(win)
                if qat_handle is not None:
                    qat_handle.set_progress(opt_step, total_steps)

                win_mults: Optional[Dict[str, float]] = None
                win_corr_mult: float = 1.0
                win_global_scale: float = 1.0
                if loss_balance in ("bucket", "ema_loss") and chunk_b_totals is not None:
                    win_b_totals = {b: 0.0 for b in TRACKED_SEGMENT_BUCKETS}
                    win_c_totals = {b: 0.0 for b in PRIMARY_TAG_BUCKETS}
                    for b in win:
                        for i in b:
                            bt = chunk_b_totals[i]
                            for bname in TRACKED_SEGMENT_BUCKETS:
                                win_b_totals[bname] += bt[bname]
                            if chunk_c_totals is not None:
                                ct = chunk_c_totals[i]
                                for bname in PRIMARY_TAG_BUCKETS:
                                    win_c_totals[bname] += ct[bname]
                    if dctx.is_distributed and dist.is_available() and dist.is_initialized():
                        vec_vals = [win_b_totals[bname] for bname in TRACKED_SEGMENT_BUCKETS]
                        if chunk_c_totals is not None:
                            vec_vals.extend(win_c_totals[bname] for bname in PRIMARY_TAG_BUCKETS)
                        vec = torch.tensor(vec_vals, dtype=torch.float64, device=device)
                        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
                        vals = vec.cpu().tolist()
                        n_tb = len(TRACKED_SEGMENT_BUCKETS)
                        win_b_totals = {bname: float(v) for bname, v in zip(TRACKED_SEGMENT_BUCKETS, vals[:n_tb])}
                        if chunk_c_totals is not None:
                            win_c_totals = {bname: float(v) for bname, v in zip(PRIMARY_TAG_BUCKETS, vals[n_tb:])}

                    if loss_balance == "ema_loss" and ema_balancer is not None:
                        raw_win_total = sum(win_b_totals[bname] for bname in PRIMARY_TAG_BUCKETS)
                        win_mults, win_corr_mult = ema_balancer.compute_multipliers(
                            win_b_totals,
                            corrective_weight_by_bucket=win_c_totals,
                        )
                        eff_win_total = 0.0
                        for bname in PRIMARY_TAG_BUCKETS:
                            m_b = win_mults[bname]
                            cw = win_c_totals[bname]
                            nw = max(0.0, win_b_totals[bname] - cw)
                            eff_win_total += nw * m_b + cw * m_b * win_corr_mult
                        if eff_win_total > 0.0 and raw_win_total > 0.0:
                            win_global_scale = raw_win_total / eff_win_total
                        global_w_sum = raw_win_total
                    else:
                        win_mults = compute_bucket_weight_multipliers(
                            win_b_totals,
                            corrective_max_share=corrective_max_share,
                            act_min_share=act_min_share,
                        )
                        if act_loss_mult > 0.0 and act_loss_mult != 1.0:
                            win_mults["act"] = float(win_mults.get("act", 1.0)) * float(act_loss_mult)
                        global_w_sum = sum(
                            win_b_totals[bname] * win_mults[bname] for bname in TRACKED_SEGMENT_BUCKETS
                        )
                else:
                    local_w_sum = sum(float(active_chunks[i]["weight_sum"]) for b in win for i in b)
                    if dctx.is_distributed and dist.is_available() and dist.is_initialized():
                        wt = torch.tensor([local_w_sum], dtype=torch.float64, device=device)
                        dist.all_reduce(wt, op=dist.ReduceOp.SUM)
                        global_w_sum = float(wt.item())
                    else:
                        global_w_sum = local_w_sum
                if global_w_sum <= 0.0:
                    continue

                mb_denom = compute_ddp_weight_denom(global_w_sum, dctx.world_size)
                optimizer.zero_grad(set_to_none=True)
                win_wce = 0.0
                win_w = 0.0
                win_real = 0
                win_sup = 0
                win_acc = SegmentMetricsAccumulator()

                for mb_i, b in enumerate(win):
                    use_no_sync = is_ddp and (ddp_explicit_sync or mb_i < len(win) - 1)
                    sync_ctx = model.no_sync() if use_no_sync else nullcontext()
                    amp_ctx = torch.amp.autocast("cuda", dtype=strategy.torch_dtype, enabled=True) if use_amp else nullcontext()
                    if is_packed:
                        inp, lab, wts, sids, pos_ids, doc_ids, cu_seq, max_sl, n_real, _ = collate_packed_batch(
                            active_chunks,
                            b,
                            pad_id,
                            device,
                            bucket_multipliers=win_mults,
                            corr_mult=win_corr_mult,
                            weight_global_scale=win_global_scale,
                        )
                        cm = collate_corr_mask(active_chunks, b, int(inp.shape[1]), device)
                        ce_kw: Dict[str, Any] = {
                            "position_ids": pos_ids,
                            "doc_ids": doc_ids,
                            "cu_seqlens": cu_seq,
                            "max_seqlen": max_sl,
                        }
                    else:
                        inp, lab, wts, sids, n_real, _ = collate_weighted_batch(
                            active_chunks,
                            b,
                            pad_id,
                            device,
                            bucket_multipliers=win_mults,
                            corr_mult=win_corr_mult,
                            weight_global_scale=win_global_scale,
                        )
                        cm = collate_corr_mask(active_chunks, b, int(inp.shape[1]), device)
                        ce_kw = {}
                    with sync_ctx, amp_ctx:
                        loss_t, info = compute_weighted_ce_loss(
                            model,
                            inp,
                            lab,
                            wts,
                            segment_ids=sids,
                            corr_mask=cm,
                            chunk_size=strategy.ce_chunk_size,
                            denom=mb_denom,
                            sdpa_backends=strategy.sdpa_backends,
                            fused_ce=fused_ce,
                            loss_balance="token",
                            **ce_kw,
                        )
                    if info["n_sup"] > 0:
                        if scaler is not None and scaler.is_enabled():
                            scaler.scale(loss_t).backward()
                        else:
                            loss_t.backward()
                        win_wce += float(info["weighted_ce_sum"])
                        win_w += float(info["weight_sum"])
                        win_real += n_real
                        win_sup += int(info["n_sup"])
                        win_acc.add(
                            wce_by_bucket=info["segment_wce_sum"],
                            w_by_bucket=info["segment_weight_sum"],
                            raw_ce_by_bucket=info["segment_raw_ce_sum"],
                            tok_by_bucket=info["segment_tok_count"],
                            corr_stats=info["corr_stats"],
                            total_wce=info["weighted_ce_sum"],
                            total_w=info["weight_sum"],
                            total_raw_ce=info["raw_ce_sum"],
                            total_toks=float(info["n_sup"]),
                        )
                        last_fused_used = str(info.get("fused_ce_used", fused_ce))

                # Optional KL-to-incumbent penalty on 1 CPU-cached replay chunk per step
                if kl_beta > 0.0 and kl_cache:
                    ci_k, pos_k, ref_k = kl_cache[opt_step % len(kl_cache)]
                    sync_ctx_k = model.no_sync() if (is_ddp and ddp_explicit_sync) else nullcontext()
                    amp_ctx_k = torch.amp.autocast("cuda", dtype=strategy.torch_dtype, enabled=True) if use_amp else nullcontext()
                    prev_nef = neftune_handle.enabled if neftune_handle is not None else False
                    if neftune_handle is not None:
                        neftune_handle.enabled = False
                    try:
                        with sync_ctx_k, amp_ctx_k:
                            pi_k = _chunk_selected_token_lps(
                                model,
                                active_chunks[ci_k],
                                pos_k,
                                device,
                                chunk_size=strategy.ce_chunk_size,
                                sdpa_backends=strategy.sdpa_backends,
                            )
                            ref_k_t = torch.tensor(ref_k, dtype=torch.float32, device=device)
                            kl_t = compute_k3_kl_penalty_torch(pi_k, ref_k_t)
                            kl_scaled = (kl_beta / float(max(1, dctx.world_size))) * kl_t
                        if scaler is not None and scaler.is_enabled():
                            scaler.scale(kl_scaled).backward()
                        else:
                            kl_scaled.backward()
                    finally:
                        if neftune_handle is not None:
                            neftune_handle.enabled = prev_nef
                    kl_history.append(float(kl_t.detach().item()))

                if win_w <= 0.0:
                    continue

                if ddp_explicit_sync:
                    _all_reduce_trainable_grads_avg(trainable_params, dctx.world_size)

                # All-reduce true window stats across DDP ranks so EMA balancer & logs reflect global window
                win_wce_b = dict(win_acc.wce_sum)
                win_w_b = dict(win_acc.w_sum)
                win_raw_b = dict(win_acc.raw_ce_sum)
                win_tok_b = dict(win_acc.tok_count)
                win_corr_d = {
                    "wce_sum": win_acc.corr_wce_sum,
                    "raw_ce_sum": win_acc.corr_raw_ce_sum,
                    "w_sum": win_acc.corr_w_sum,
                    "tok_count": win_acc.corr_tok_count,
                }
                if dctx.is_distributed and dist.is_available() and dist.is_initialized():
                    tb = TRACKED_SEGMENT_BUCKETS
                    pack = (
                        [win_wce_b[k] for k in tb]
                        + [win_w_b[k] for k in tb]
                        + [win_raw_b[k] for k in tb]
                        + [win_tok_b[k] for k in tb]
                        + [win_corr_d["wce_sum"], win_corr_d["raw_ce_sum"], win_corr_d["w_sum"], win_corr_d["tok_count"]]
                    )
                    pt_vec = torch.tensor(pack, dtype=torch.float64, device=device)
                    dist.all_reduce(pt_vec, op=dist.ReduceOp.SUM)
                    pv = pt_vec.cpu().tolist()
                    nt = len(tb)
                    win_wce_b = {k: float(v) for k, v in zip(tb, pv[0:nt])}
                    win_w_b = {k: float(v) for k, v in zip(tb, pv[nt : 2 * nt])}
                    win_raw_b = {k: float(v) for k, v in zip(tb, pv[2 * nt : 3 * nt])}
                    win_tok_b = {k: float(v) for k, v in zip(tb, pv[3 * nt : 4 * nt])}
                    win_corr_d = {
                        "wce_sum": float(pv[4 * nt]),
                        "raw_ce_sum": float(pv[4 * nt + 1]),
                        "w_sum": float(pv[4 * nt + 2]),
                        "tok_count": float(pv[4 * nt + 3]),
                    }
                    win_acc_global = SegmentMetricsAccumulator()
                    win_acc_global.add(
                        wce_by_bucket=win_wce_b,
                        w_by_bucket=win_w_b,
                        raw_ce_by_bucket=win_raw_b,
                        tok_by_bucket=win_tok_b,
                        corr_stats=win_corr_d,
                    )
                else:
                    win_acc_global = win_acc

                epoch_acc.add(
                    wce_by_bucket=win_wce_b,
                    w_by_bucket=win_w_b,
                    raw_ce_by_bucket=win_raw_b,
                    tok_by_bucket=win_tok_b,
                    corr_stats=win_corr_d,
                )
                last_win_shares = win_acc_global.loss_shares()
                if ema_balancer is not None:
                    ema_balancer.update(
                        win_raw_b,
                        win_tok_b,
                        corr_raw_ce_sum=win_corr_d["raw_ce_sum"],
                        corr_tok_count=win_corr_d["tok_count"],
                        noncorr_raw_ce_sum=win_acc_global.noncorr_raw_ce_sum(),
                        noncorr_tok_count=win_acc_global.noncorr_tok_count(),
                    )

                if scaler is not None and scaler.is_enabled():
                    scale_before = scaler.get_scale()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= scale_before:
                        scheduler.step()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                opt_step += 1
                seen_tokens += win_real * dctx.world_size
                seen_sup_tokens += win_sup * dctx.world_size
                step_loss = win_wce / max(1e-12, win_w)
                losses.append(step_loss)

                if eval_every_steps > 0 and val_chunks and (opt_step % eval_every_steps == 0) and dctx.is_main:
                    v_ev = _eval_unweighted_val_chunks(
                        model,
                        val_chunks,
                        pad_id,
                        device,
                        strategy,
                        fused_ce=fused_ce,
                        orthogonal_tags=use_ortho,
                    )
                    v_ev["opt_step"] = opt_step
                    val_history.append(v_ev)
                    print(
                        f"[{stage_name}] val@{opt_step}: raw_ce={v_ev['val_raw_ce']:.4f} "
                        f"corr_share={v_ev['val_corr_ce_share']:.3f} by_bucket={v_ev['val_ce_by_bucket']}",
                        flush=True,
                    )

                # Save clean WSD stable-plateau snapshot right before the decay branch begins
                if (
                    save_stable_ckpt
                    and lr_schedule == "wsd"
                    and (not stable_saved)
                    and decay_start_step > 0
                    and opt_step >= decay_start_step
                ):
                    if dctx.is_main:
                        save_atomic_checkpoint(
                            stable_ckpt_dir,
                            model,
                            tok,
                            optimizer,
                            scheduler,
                            scaler,
                            {
                                "stage": stage_name,
                                "is_stable_plateau": True,
                                "epoch": ep,
                                "opt_step": opt_step,
                                "total_steps": total_steps,
                                "decay_start_step": decay_start_step,
                                "seen_tokens": seen_tokens,
                                "seen_sup_tokens": seen_sup_tokens,
                                "last_loss": round(step_loss, 6),
                                "segment_loss_share": epoch_acc.loss_shares(),
                                "raw_ce_by_bucket": epoch_acc.raw_ce_by_bucket(),
                            },
                            py_rng,
                        )
                        print(f"[{stage_name}] saved stable_plateau snapshot at step {opt_step}/{total_steps}", flush=True)
                    dist_barrier(dctx)
                    stable_saved = True

                now = time.monotonic()
                need_save = (
                    (save_every_steps > 0 and opt_step % save_every_steps == 0)
                    or (save_every_mins > 0 and (now - last_save_t) >= save_every_mins * 60.0)
                )
                if need_save:
                    if dctx.is_main:
                        save_atomic_checkpoint(
                            ckpt_dir,
                            model,
                            tok,
                            optimizer,
                            scheduler,
                            scaler,
                            {
                                "stage": stage_name,
                                "epoch": ep,
                                "opt_step": opt_step,
                                "seen_tokens": seen_tokens,
                                "seen_sup_tokens": seen_sup_tokens,
                                "last_loss": round(step_loss, 6),
                                "segment_loss_share": epoch_acc.loss_shares(),
                                "raw_ce_by_bucket": epoch_acc.raw_ce_by_bucket(),
                            },
                            py_rng,
                        )
                    dist_barrier(dctx)
                    last_save_t = now
    finally:
        if neftune_handle is not None:
            neftune_handle.remove()
        if qat_handle is not None:
            qat_handle.remove()

    elapsed_s = max(1e-6, time.monotonic() - t_start)
    tok_per_s = seen_tokens / elapsed_s
    sup_tok_per_s = seen_sup_tokens / elapsed_s
    epoch_loss_shares = epoch_acc.loss_shares()
    epoch_weight_shares = epoch_acc.weight_shares()
    epoch_raw_ce_b = epoch_acc.raw_ce_by_bucket()
    epoch_raw_ce_mean = epoch_acc.raw_ce_mean()
    if dctx.is_main:
        save_atomic_checkpoint(
            ckpt_dir,
            model,
            tok,
            optimizer,
            scheduler,
            scaler,
            {
                "stage": stage_name,
                "epoch": epochs,
                "opt_step": opt_step,
                "seen_tokens": seen_tokens,
                "seen_sup_tokens": seen_sup_tokens,
                "final_loss": round(losses[-1], 6) if losses else 0.0,
                "segment_loss_share": epoch_loss_shares,
                "raw_ce_by_bucket": epoch_raw_ce_b,
                "tok_per_s": round(tok_per_s, 2),
            },
            py_rng,
        )
        raw = _unwrap_model(model)
        out_dir.mkdir(parents=True, exist_ok=True)
        if hasattr(raw, "save_pretrained"):
            raw.save_pretrained(str(out_dir / "latest"))
            _safe_save_tokenizer(tok, out_dir / "latest")
    dist_barrier(dctx)

    report: Dict[str, Any] = {
        "stage": stage_name,
        "opt_steps": opt_step,
        "seen_tokens": seen_tokens,
        "seen_sup_tokens": seen_sup_tokens,
        "initial_loss": round(losses[0], 6) if losses else 0.0,
        "final_loss": round(losses[-1], 6) if losses else 0.0,
        "tok_per_s": round(tok_per_s, 2),
        "sup_tok_per_s": round(sup_tok_per_s, 2),
        "elapsed_s": round(elapsed_s, 2),
        "segment_loss_share": epoch_loss_shares,
        "segment_weight_share": epoch_weight_shares,
        "last_window_segment_loss_share": last_win_shares,
        "raw_ce_by_bucket": epoch_raw_ce_b,
        "raw_ce_mean": epoch_raw_ce_mean,
        "corrective_ce_share": epoch_acc.corrective_ce_share(),
        "corrective_tok_share": epoch_acc.corrective_tok_share(),
        "orthogonal_tags": use_ortho,
        "pack_sequences": is_packed,
        "packed_rows": len(active_chunks) if is_packed else 0,
        "loss_balance": loss_balance,
        "sft_curriculum": sft_curriculum,
        "neftune_alpha": float(neftune_alpha),
        "qat_mode": qat_mode_n,
        "lr_schedule": lr_schedule,
        "fused_ce_used": last_fused_used,
    }
    if neftune_handle is not None:
        report["neftune_calls_noised"] = neftune_handle.calls_noised
    if qat_handle is not None:
        report["qat_start_frac"] = qat_start_n
        report["qat_wrapped_layers"] = qat_handle.num_wrapped_layers
    if ema_balancer is not None:
        report["ema_balancer_state"] = ema_balancer.state_dict()
    if kl_beta > 0.0:
        report["sft_kl_beta"] = kl_beta
        report["sft_kl_step0"] = round(kl_step0, 8)
        report["sft_kl_mean"] = round(statistics.mean(kl_history), 6) if kl_history else 0.0
        report["sft_kl_max"] = round(max(kl_history), 6) if kl_history else 0.0
        report["sft_kl_cached_chunks"] = len(kl_cache)
    if val_history:
        report["val_history"] = val_history
    if save_stable_ckpt and lr_schedule == "wsd" and stable_saved:
        report["stable_plateau_dir"] = str(stable_ckpt_dir)
    return report


def estimate_eta_hours(remaining_tokens: float, global_tok_per_s: float) -> float:
    """Plan §5 ETA formula: `hours = remaining_tokens / global_tok_s / 3600`."""
    if global_tok_per_s <= 0.0:
        return float("inf")
    return float(remaining_tokens) / float(global_tok_per_s) / 3600.0


def run_phase_smoke(args: argparse.Namespace, strategy: GPUStrategy, dctx: DistContext) -> Dict[str, Any]:
    """H0–H4: Tekken parity check, zero-context-grad assert, 64-example overfit & throughput ETA."""
    out_dir = Path(args.work_dir) / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    records = load_jsonl(Path(args.train), limit=64)
    for rec in records:
        assert_sft_record_clean(rec)

    tok, model, model_info = load_model_for_strategy(args.model, strategy, local_rank=dctx.local_rank)
    parity = verify_weighted_span_token_parity(tok, records, sample_size=64, strict=False)
    chunks: List[Dict[str, Any]] = []
    boost_act = bool(getattr(args, "boost_act_critical", False))
    for rec in records:
        chunks.extend(
            encode_weighted_record(
                tok,
                rec,
                max_seq_len=min(2048, strategy.max_seq_len),
                boost_act_critical=boost_act,
            )
        )

    # Zero-context-grad verification on first batch
    device = next(model.parameters()).device
    pad_id = int(tok.pad_token_id) if getattr(tok, "pad_token_id", None) is not None else 0
    inp, lab, wts, _, _, _ = collate_weighted_batch(chunks, [0], pad_id, device)
    zgrad = assert_zero_context_gradient_torch(model, inp, lab, wts, context_only_token_ids=[pad_id])

    # 64-example overfit check (20 steps) + throughput benchmark
    overfit = run_weighted_sft_loop(
        model,
        tok,
        chunks,
        strategy,
        out_dir,
        lr=strategy.sft_lr,
        max_steps=int(args.smoke_steps),
        epochs=10,
        save_every_steps=100,
        save_every_mins=60.0,
        stage_name="smoke_overfit64",
        dctx=dctx,
        pack_sequences=bool(getattr(args, "pack_sequences", False)),
        pack_max_seq_len=min(2048, strategy.max_seq_len),
        fused_ce=str(getattr(args, "fused_ce", "auto")),
        loss_balance=str(getattr(args, "loss_balance", "token")),
        corrective_max_share=float(getattr(args, "corrective_max_share", 0.20)),
        act_min_share=float(getattr(args, "act_min_share", 0.35)),
        lr_schedule=str(getattr(args, "lr_schedule", "cosine")),
        wsd_decay_ratio=float(getattr(args, "wsd_decay_ratio", 0.15)),
        save_stable_ckpt=bool(getattr(args, "save_stable_ckpt", False)),
        torch_compile=bool(getattr(args, "torch_compile", False)),
    )
    overfit_ok = overfit["final_loss"] < overfit["initial_loss"]
    eta_152m_h = estimate_eta_hours(152_000_000.0, overfit["tok_per_s"])
    report = {
        "phase": "smoke",
        "strategy": asdict(strategy),
        "model_info": model_info,
        "token_parity": parity,
        "zero_context_grad": zgrad,
        "overfit_64": overfit,
        "overfit_improved": overfit_ok,
        "eta_152m_sft_hours": round(eta_152m_h, 2),
    }
    if dctx.is_main:
        _atomic_write_json(out_dir / "smoke_report.json", report)
    return report


def run_phase_midtrain(args: argparse.Namespace, strategy: GPUStrategy, dctx: DistContext) -> Dict[str, Any]:
    """H4–H8: Conditional 12M-token MC 1.21.11 facts + exact arithmetic (skipped if dev >= 90%)."""
    out_dir = Path(args.work_dir) / "midtrain"
    out_dir.mkdir(parents=True, exist_ok=True)
    gate = should_run_midtrain(
        float(args.dev_factual_score),
        pilot_gain_pts=args.midtrain_pilot_gain,
        fr_dsl_loss_pts=float(args.midtrain_fr_loss),
    )
    if not gate["run"]:
        report = {"phase": "midtrain", "skipped": True, **gate}
        if dctx.is_main:
            _atomic_write_json(out_dir / "midtrain_report.json", report)
        return report

    mid_path = Path(args.midtrain_data) if args.midtrain_data else Path(args.train)
    records = load_jsonl(mid_path)
    for rec in records[:256]:
        assert_sft_record_clean(rec)
    tok, model, _ = load_model_for_strategy(args.model, strategy, local_rank=dctx.local_rank)
    chunks: List[Dict[str, Any]] = []
    boost_act = bool(getattr(args, "boost_act_critical", False))
    for rec in records:
        chunks.extend(
            encode_weighted_record(
                tok,
                rec,
                max_seq_len=min(2048, strategy.max_seq_len),
                boost_act_critical=boost_act,
            )
        )
    res = run_weighted_sft_loop(
        model,
        tok,
        chunks,
        strategy,
        out_dir,
        lr=strategy.sft_lr * 0.5,
        max_steps=int(args.max_steps),
        epochs=1,
        resume=bool(args.resume),
        stage_name="midtrain_12m",
        dctx=dctx,
        pack_sequences=bool(getattr(args, "pack_sequences", False)),
        pack_max_seq_len=min(2048, strategy.max_seq_len),
        fused_ce=str(getattr(args, "fused_ce", "auto")),
        loss_balance=str(getattr(args, "loss_balance", "token")),
        corrective_max_share=float(getattr(args, "corrective_max_share", 0.20)),
        act_min_share=float(getattr(args, "act_min_share", 0.35)),
        lr_schedule=str(getattr(args, "lr_schedule", "cosine")),
        wsd_decay_ratio=float(getattr(args, "wsd_decay_ratio", 0.15)),
        save_stable_ckpt=bool(getattr(args, "save_stable_ckpt", False)),
        torch_compile=bool(getattr(args, "torch_compile", False)),
    )
    report = {"phase": "midtrain", "skipped": False, "gate": gate, "result": res}
    if dctx.is_main:
        _atomic_write_json(out_dir / "midtrain_report.json", report)
    return report


def run_phase_sft(args: argparse.Namespace, strategy: GPUStrategy, dctx: DistContext) -> Dict[str, Any]:
    """H8–H26: 3-stage Curricular SFT (`stage1_foundations` -> `stage2_cf_pro_human_ttf` -> `stage3_live_living_mind`)."""
    out_dir = Path(args.work_dir) / "sft"
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_files = {
        "stage1_foundations": Path(args.stage1_data) if args.stage1_data else Path(args.train),
        "stage2_cf_pro_human_ttf": Path(args.stage2_data) if args.stage2_data else Path(args.train),
        "stage3_live_living_mind": Path(args.stage3_data) if args.stage3_data else Path(args.train),
    }

    init_lora = Path(args.init_lora) if args.init_lora else None
    tok, model, model_info = load_model_for_strategy(
        args.model,
        strategy,
        local_rank=dctx.local_rank,
        init_lora_dir=init_lora,
    )
    if dctx.is_distributed and strategy.training_mode == "lora_ddp":
        model = nn.parallel.DistributedDataParallel(
            model,
            device_ids=[dctx.local_rank] if torch.cuda.is_available() else None,
            find_unused_parameters=False,
        )

    allowed_stages = {
        s.strip() for s in str(getattr(args, "stages", "") or "").split(",") if s.strip()
    }
    base_sft_lr = float(getattr(args, "sft_lr", 0.0) or 0.0) or strategy.sft_lr
    stage_reports: List[Dict[str, Any]] = []
    for st in CURRICULAR_SFT_STAGES:
        st_name = str(st["name"])
        if allowed_stages and st_name not in allowed_stages:
            continue
        st_dir = out_dir / st_name
        done_marker = st_dir / ".done"
        if args.resume and done_marker.is_file():
            stage_reports.append({"stage": st_name, "resumed_skipped": True})
            continue
        data_p = stage_files[st_name]
        recs = load_jsonl(data_p)
        for r in recs[:128]:
            assert_sft_record_clean(r)
        verify_weighted_span_token_parity(tok, recs, sample_size=32, strict=False)
        seq_cap = min(strategy.max_seq_len, int(st["max_seq_len"]))
        loss_bal = str(getattr(args, "loss_balance", "token"))
        use_ortho = bool(getattr(args, "orthogonal_corrective", False) or loss_bal == "ema_loss")
        chunks: List[Dict[str, Any]] = []
        boost_act = bool(getattr(args, "boost_act_critical", False))
        for r in recs:
            chunks.extend(
                encode_weighted_record(
                    tok,
                    r,
                    max_seq_len=seq_cap,
                    boost_act_critical=boost_act,
                    orthogonal_tags=use_ortho,
                )
            )
        val_chunks: Optional[List[Dict[str, Any]]] = None
        val_data_p = str(getattr(args, "val_data", "") or "").strip()
        eval_every = int(getattr(args, "eval_every_steps", 0) or 0)
        if eval_every > 0 and val_data_p:
            val_recs = load_jsonl(Path(val_data_p))
            val_chunks = []
            for vr in val_recs:
                val_chunks.extend(
                    encode_weighted_record(
                        tok,
                        vr,
                        max_seq_len=seq_cap,
                        boost_act_critical=False,
                        orthogonal_tags=use_ortho,
                    )
                )
        res = run_weighted_sft_loop(
            model,
            tok,
            chunks,
            strategy,
            st_dir,
            lr=base_sft_lr * (1.0 if (getattr(args, "sft_lr", 0.0) or 0.0) > 0.0 else float(st["lr_scale"])),
            max_steps=int(args.max_steps),
            epochs=1,
            save_every_steps=250,
            save_every_mins=90.0,
            resume=bool(args.resume),
            stage_name=st_name,
            dctx=dctx,
            pack_sequences=bool(getattr(args, "pack_sequences", False)),
            pack_max_seq_len=seq_cap,
            fused_ce=str(getattr(args, "fused_ce", "auto")),
            loss_balance=loss_bal,
            corrective_max_share=float(getattr(args, "corrective_max_share", 0.20)),
            corrective_max_ce_share=float(getattr(args, "corrective_max_ce_share", 0.25)),
            act_min_share=float(getattr(args, "act_min_share", 0.35)),
            act_loss_mult=float(getattr(args, "act_loss_mult", 1.0)),
            orthogonal_tags=use_ortho,
            sft_kl_beta=float(getattr(args, "sft_kl_beta", 0.0)),
            sft_kl_max_chunks=int(getattr(args, "sft_kl_max_chunks", 256)),
            neftune_alpha=float(getattr(args, "neftune_alpha", 0.0)),
            sft_curriculum=str(getattr(args, "sft_curriculum", "balanced")),
            qat_mode=str(getattr(args, "qat_mode", "none")),
            qat_start_frac=float(getattr(args, "qat_start_frac", 0.20)),
            val_chunks=val_chunks,
            eval_every_steps=eval_every,
            lr_schedule=str(getattr(args, "lr_schedule", "cosine")),
            wsd_decay_ratio=float(getattr(args, "wsd_decay_ratio", 0.15)),
            save_stable_ckpt=bool(getattr(args, "save_stable_ckpt", False)),
            torch_compile=bool(getattr(args, "torch_compile", False)),
        )
        if dctx.is_main:
            done_marker.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        dist_barrier(dctx)
        stage_reports.append(res)

    # Save pre_rl snapshot cleanly
    if dctx.is_main:
        raw = _unwrap_model(model)
        pre_rl_dir = Path(args.work_dir) / "pre_rl_sft"
        if hasattr(raw, "save_pretrained"):
            raw.save_pretrained(str(pre_rl_dir))
            _safe_save_tokenizer(tok, pre_rl_dir)
        _atomic_write_json(
            out_dir / "sft_report.json",
            {"phase": "sft", "model_info": model_info, "stages": stage_reports},
        )
    dist_barrier(dctx)
    return {"phase": "sft", "stages": stage_reports}


def _project_hidden_to_token_lps(
    lm_head: Any,
    h_comp: Any,
    targets: Any,
    scale: float = 1.0,
    chunk_size: int = 1024,
) -> Any:
    """Apply `lm_head` ONLY on gathered completion hidden states (chunked for low peak VRAM)."""
    n_tok = int(h_comp.shape[0])
    if n_tok == 0:
        return h_comp.new_tensor([], dtype=torch.float32)
    step = max(1, int(chunk_size))
    head_w = getattr(lm_head, "weight", None)
    chunks_out: List[Any] = []
    for start in range(0, n_tok, step):
        hc = h_comp[start : start + step]
        tc = targets[start : start + step]
        if (
            not torch.is_autocast_enabled()
            and head_w is not None
            and head_w.is_floating_point()
            and hc.dtype != head_w.dtype
            and not hasattr(lm_head, "lora_A")
        ):
            hc_in = hc.to(head_w.dtype)
        else:
            hc_in = hc
        lg = lm_head(hc_in).float()
        if scale != 1.0:
            lg = lg * scale
        chunks_out.append(-F.cross_entropy(lg, tc, reduction="none"))
    return chunks_out[0] if len(chunks_out) == 1 else torch.cat(chunks_out, dim=0)


def _completion_token_lps(model: Any, input_ids: Any, prompt_len: int) -> Any:
    seq_len = int(input_ids.shape[1])
    start = max(0, int(prompt_len) - 1)
    if (seq_len - 1) <= start:
        return torch.zeros((0,), device=input_ids.device, dtype=torch.float32)
    targets = input_ids[0, start + 1 :]
    backbone, lm_head, scale = resolve_backbone_and_head(model)
    if backbone is not None and lm_head is not None and callable(lm_head):
        out = _call_mod_compat(backbone, {"input_ids": input_ids, "attention_mask": None, "use_cache": False})
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        h_comp = hidden[0, start : seq_len - 1, :]
        return _project_hidden_to_token_lps(lm_head, h_comp, targets, scale=scale)
    out = model(input_ids=input_ids)
    logits = out.logits[0, start : seq_len - 1, :].float()
    if scale != 1.0:
        logits = logits * scale
    return -F.cross_entropy(logits, targets, reduction="none")


def _batched_completion_forward(
    model: Any,
    seqs: Sequence[List[int]],
    prompt_lens: Sequence[int],
    pad_id: int,
    device: Any,
    *,
    return_per_seq: bool = False,
    lm_head_chunk_size: int = 1024,
) -> Tuple[Any, Any]:
    """Completion-only `lm_head` batched causal LM logprob computation.

    Runs `backbone(...)` once, gathers ONLY `hidden[b_idx, p_idx]` on real completion positions,
    and invokes `lm_head(...)` ONLY on those tokens (avoiding full `[B, L, V]` logits over 131k
    vocab!). Falls back gracefully for dummy/mock models without exposed `backbone + lm_head`.
    """
    n_seqs = len(seqs)
    if n_seqs == 0:
        z = torch.zeros((0,), device=device, dtype=torch.float32)
        return ([] if return_per_seq else z), z
    max_len = max(max(1, len(s)) for s in seqs)
    inp = torch.full((n_seqs, max_len), int(pad_id), dtype=torch.long, device=device)
    attn = torch.zeros((n_seqs, max_len), dtype=torch.long, device=device)
    b_idx: List[int] = []
    p_idx: List[int] = []
    targets: List[int] = []
    counts_list: List[int] = []
    for i, (seq, p_len) in enumerate(zip(seqs, prompt_lens)):
        slen = len(seq)
        if slen > 0:
            inp[i, :slen] = torch.tensor(seq, dtype=torch.long, device=device)
            attn[i, :slen] = 1
        start = max(0, int(p_len) - 1)
        if (slen - 1) > start:
            n_comp = (slen - 1) - start
            b_idx.extend([i] * n_comp)
            p_idx.extend(range(start, slen - 1))
            targets.extend(seq[start + 1 : slen])
            counts_list.append(int(n_comp))
        else:
            counts_list.append(0)

    counts = torch.tensor([float(c) for c in counts_list], device=device, dtype=torch.float32)
    backbone, lm_head, scale = resolve_backbone_and_head(model)
    use_comp_only = backbone is not None and lm_head is not None and callable(lm_head)

    if use_comp_only:
        out = _call_mod_compat(backbone, {"input_ids": inp, "attention_mask": attn, "use_cache": False})
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        if b_idx:
            bt = torch.tensor(b_idx, dtype=torch.long, device=device)
            pt = torch.tensor(p_idx, dtype=torch.long, device=device)
            tt = torch.tensor(targets, dtype=torch.long, device=device)
            h_comp = hidden[bt, pt, :]
            tok_lps = _project_hidden_to_token_lps(lm_head, h_comp, tt, scale=scale, chunk_size=lm_head_chunk_size)
        else:
            bt = None
            tok_lps = hidden.sum().float() * 0.0
    else:
        out = _call_mod_compat(model, {"input_ids": inp, "attention_mask": attn, "use_cache": False})
        logits = out.logits
        if b_idx:
            bt = torch.tensor(b_idx, dtype=torch.long, device=device)
            pt = torch.tensor(p_idx, dtype=torch.long, device=device)
            tt = torch.tensor(targets, dtype=torch.long, device=device)
            comp_logits = logits[bt, pt, :].float()
            if scale != 1.0:
                comp_logits = comp_logits * scale
            tok_lps = -F.cross_entropy(comp_logits, tt, reduction="none")
        else:
            bt = None
            tok_lps = logits.sum().float() * 0.0

    if return_per_seq:
        per_seq: List[Any] = []
        cursor = 0
        for c in counts_list:
            if c > 0:
                per_seq.append(tok_lps[cursor : cursor + c])
                cursor += c
            else:
                per_seq.append(torch.zeros((0,), device=device, dtype=torch.float32))
        return per_seq, counts

    sum_lps = torch.zeros((n_seqs,), device=device, dtype=torch.float32)
    if bt is not None:
        sum_lps = sum_lps.scatter_add(0, bt, tok_lps)
    else:
        sum_lps = sum_lps + tok_lps
    return sum_lps, counts


def _batched_completion_token_lps(
    model: Any,
    seqs: Sequence[List[int]],
    prompt_lens: Sequence[int],
    pad_id: int,
    device: Any,
    *,
    lm_head_chunk_size: int = 1024,
) -> Tuple[List[Any], Any]:
    """Return per-sequence 1D completion logprob tensors using completion-only `lm_head`."""
    return _batched_completion_forward(
        model, seqs, prompt_lens, pad_id, device, return_per_seq=True, lm_head_chunk_size=lm_head_chunk_size
    )


def _batched_completion_lp_stats(
    model: Any,
    seqs: Sequence[List[int]],
    prompt_lens: Sequence[int],
    pad_id: int,
    device: Any,
) -> Tuple[Any, Any]:
    """Right-padded batched causal LM completion logprob sums & lengths (completion-only `lm_head`)."""
    return _batched_completion_forward(
        model, seqs, prompt_lens, pad_id, device, return_per_seq=False
    )


def _disable_grad_checkpointing_for_short_dpo(model: Any) -> bool:
    """Disable activation checkpointing on >=40GB GPUs for short DPO batches to maximize H100 util."""
    disabled = False
    for m in model.modules():
        if hasattr(m, "gradient_checkpointing") and not callable(m.gradient_checkpointing):
            if getattr(m, "gradient_checkpointing", False):
                m.gradient_checkpointing = False
                disabled = True
        if hasattr(m, "is_gradient_checkpointing") and getattr(m, "is_gradient_checkpointing", False):
            try:
                m.gradient_checkpointing_disable()
                disabled = True
            except Exception:
                pass
    return disabled


def compute_pref_loss_w2_dispatch(
    pi_c_sum: Any,
    pi_r_sum: Any,
    ref_c_sum: Any,
    ref_r_sum: Any,
    n_c: Any,
    n_r: Any,
    *,
    mode: str,
    beta: float = 0.10,
    len_norm_alpha: float = 1.0,
    nll_alpha: Optional[float] = None,
    orpo_lambda: float = 0.50,
) -> Tuple[Any, Dict[str, float]]:
    """Dispatch Wave-2 paired preference modes (`rpo_v2`, `orpo`) via `v9_w2_pref_ops`."""
    from omega_v7.v9_w2_pref_ops import compute_orpo_loss, compute_rpo_v2_loss

    m = str(mode or "").lower().strip()
    if m == "rpo_v2":
        eff_nll = 0.50 if nll_alpha is None else float(nll_alpha)
        vl, met = compute_rpo_v2_loss(
            pi_c_sum, pi_r_sum, ref_c_sum, ref_r_sum, n_c, n_r,
            beta=beta, len_norm_alpha=len_norm_alpha, nll_alpha=eff_nll,
        )
        met.setdefault("mean_margin", met.get("margin", 0.0))
        return vl, met
    if m == "orpo":
        vl, met = compute_orpo_loss(
            pi_c_sum, pi_r_sum, n_c, n_r, lambda_or=float(orpo_lambda),
        )
        met.setdefault("abs_kl_est", 0.0)
        met.setdefault("chosen_kl", 0.0)
        met.setdefault("mean_margin", met.get("log_or", 0.0))
        return vl, met
    raise ValueError(f"Unsupported Wave-2 paired preference mode {mode!r}; expected 'rpo_v2' or 'orpo'")


def _run_phase_kto(args: argparse.Namespace, strategy: GPUStrategy, dctx: DistContext) -> Dict[str, Any]:
    """Unpaired Kahneman-Tversky Optimization (`--dpo-loss kto`) consuming `--kto-data` or `--dpo-data`."""
    from omega_v7.v9_w2_pref_ops import compute_adaptive_beta, compute_kto_loss

    t0 = time.monotonic()
    out_dir = Path(args.work_dir) / "dpo"
    out_dir.mkdir(parents=True, exist_ok=True)
    kto_path = str(getattr(args, "kto_data", "") or "").strip()
    rows: List[Dict[str, Any]] = []
    if kto_path:
        raw_rows = load_jsonl(Path(kto_path))
        for r in raw_rows:
            assert_sft_record_clean(r)
            des = r.get("is_desirable")
            if des is None:
                des = r.get("desirable")
            if des is None:
                lbl = r.get("label")
                des = bool(lbl) if isinstance(lbl, bool) else (float(lbl) > 0.0 if lbl is not None else True)
            rows.append({
                "prompt": str(r["prompt"]),
                "completion": str(r["completion"]),
                "is_desirable": bool(des),
            })
    elif getattr(args, "dpo_data", ""):
        pairs = load_jsonl(Path(args.dpo_data))
        for p in pairs:
            assert_sft_record_clean(p)
            rows.append({"prompt": str(p["prompt"]), "completion": str(p["chosen"]), "is_desirable": True})
            rows.append({"prompt": str(p["prompt"]), "completion": str(p["rejected"]), "is_desirable": False})
    else:
        raise ValueError("--dpo-loss kto requires --kto-data (or --dpo-data fallback)")

    dpo_max_pairs = int(getattr(args, "dpo_max_pairs", 0) or 0)
    if dpo_max_pairs > 0 and len(rows) > dpo_max_pairs:
        rng_sub = random.Random(2026)
        rng_sub.shuffle(rows)
        rows = rows[:dpo_max_pairs]

    init_lora = Path(args.init_lora) if args.init_lora else (Path(args.work_dir) / "pre_rl_sft")
    tok, model, _ = load_model_for_strategy(
        args.model,
        strategy,
        local_rank=dctx.local_rank,
        init_lora_dir=init_lora if init_lora.is_dir() else None,
    )
    device = next(model.parameters()).device
    bos_id = int(tok.bos_token_id) if getattr(tok, "bos_token_id", None) is not None else 1
    pad_id = int(tok.pad_token_id) if getattr(tok, "pad_token_id", None) is not None else 0
    use_amp = device.type == "cuda" and strategy.precision in ("fp16", "bf16")
    grad_accum = max(1, int(args.dpo_grad_accum))
    req_bs = int(getattr(args, "dpo_batch_pairs", 0) or 0)
    req_rbs = int(getattr(args, "dpo_ref_batch_pairs", 0) or 0)
    bs = max(1, req_bs if req_bs > 0 else 4)
    rbs = max(1, req_rbs if req_rbs > 0 else 16)

    tok_items: List[Tuple[List[int], int, bool]] = []
    for r in rows:
        p_ids = [bos_id] + tok.encode(r["prompt"], add_special_tokens=False)
        c_ids = tok.encode(r["completion"], add_special_tokens=False)
        max_p = max(64, strategy.max_seq_len - len(c_ids) - 4)
        if len(p_ids) > max_p:
            p_ids = [bos_id] + p_ids[-(max_p - 1) :]
        tok_items.append((p_ids + c_ids, len(p_ids), bool(r["is_desirable"])))

    ref_sums = [0.0] * len(tok_items)
    if tok_items:
        model.eval()
        with torch.no_grad():
            for st in range(0, len(tok_items), rbs):
                chunk = tok_items[st : st + rbs]
                amp_ctx = torch.amp.autocast("cuda", dtype=strategy.torch_dtype, enabled=True) if use_amp else nullcontext()
                with amp_ctx:
                    sums, _ = _batched_completion_lp_stats(
                        model, [x[0] for x in chunk], [x[1] for x in chunk], pad_id, device
                    )
                for j, val in enumerate(sums.detach().cpu().tolist()):
                    ref_sums[st + j] = float(val)

    cached = [(s, pl, d, rf) for (s, pl, d), rf in zip(tok_items, ref_sums)]
    rng = random.Random(2026)
    rng.shuffle(cached)
    mbs = [cached[i : i + bs] for i in range(0, len(cached), bs)]
    total_opt_steps = max(1, math.ceil(len(cached) / float(grad_accum)))
    max_steps = int(getattr(args, "dpo_max_steps", 0) or 0)
    beta_val = float(args.dpo_beta)
    adaptive_beta = bool(getattr(args, "dpo_adaptive_beta", False))
    beta_history: List[float] = [round(beta_val, 6)]
    lambda_d = float(getattr(args, "kto_lambda_d", 1.0))
    lambda_u = float(getattr(args, "kto_lambda_u", 1.33))
    len_norm_alpha = float(getattr(args, "dpo_len_norm_alpha", 1.0) or 1.0)
    nll_alpha = float(getattr(args, "dpo_nll_alpha", None) or 0.0)
    log_every = max(1, int(getattr(args, "dpo_log_every", 10) or 10))
    qat_mode_n, qat_start_n = validate_qat_config(
        str(getattr(args, "qat_mode", "none")),
        float(getattr(args, "qat_start_frac", 0.20)),
    )
    qat_handle = install_qat_lora_hooks(model, qat_mode_n, qat_start_frac=qat_start_n) if qat_mode_n != "none" else None

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = _build_optimizer(
        trainable,
        lr=float(args.dpo_lr or strategy.dpo_lr),
        optimizer_name=strategy.optimizer_name,
        device=device,
        weight_decay=0.01,
    )
    losses: List[float] = []
    accs: List[float] = []
    kls: List[float] = []
    opt_steps = 0
    seen = 0
    accum = 0
    opt.zero_grad(set_to_none=True)

    try:
        model.train()
        for mb_idx, mb in enumerate(mbs):
            if qat_handle is not None:
                qat_handle.set_progress(opt_steps, min(total_opt_steps, max_steps) if max_steps > 0 else total_opt_steps)
            amp_ctx = torch.amp.autocast("cuda", dtype=strategy.torch_dtype, enabled=True) if use_amp else nullcontext()
            with amp_ctx:
                pi_sums, cnts = _batched_completion_lp_stats(
                    model, [x[0] for x in mb], [x[1] for x in mb], pad_id, device
                )
            ref_t = torch.tensor([x[3] for x in mb], device=device, dtype=torch.float32)
            y_t = torch.tensor([1.0 if x[2] else 0.0 for x in mb], device=device, dtype=torch.float32)
            vec_l, met = compute_kto_loss(
                pi_sums, ref_t, cnts, y_t,
                beta=beta_val, len_norm_alpha=len_norm_alpha,
                lambda_d=lambda_d, lambda_u=lambda_u, nll_alpha=nll_alpha,
            )
            (vec_l.sum() / float(grad_accum)).backward()
            losses.extend(vec_l.detach().cpu().tolist())
            accs.extend([float(met["kto_acc"])] * len(mb))
            kls.extend([float(met["abs_kl_est"])] * len(mb))
            seen += len(mb)
            accum += len(mb)
            if accum >= grad_accum or mb_idx == len(mbs) - 1:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                accum = 0
                opt_steps += 1
                if opt_steps == 1 or opt_steps % log_every == 0 or mb_idx == len(mbs) - 1:
                    r_kl = statistics.mean(kls[-min(len(kls), 256):]) if kls else 0.0
                    if adaptive_beta and opt_steps > 1:
                        beta_val = compute_adaptive_beta(beta_val, r_kl, target_kl=min(0.05, float(getattr(args, "dpo_stop_kl", 0.06))))
                        beta_history.append(round(beta_val, 6))
                    print(
                        f"[dpo:kto] step {opt_steps}/{total_opt_steps} rows={seen}/{len(cached)} "
                        f"loss={statistics.mean(losses[-256:]):.4f} acc={statistics.mean(accs[-256:]):.3f} "
                        f"kl={r_kl:.4f} beta={beta_val:.4f}",
                        flush=True,
                    )
                if max_steps > 0 and opt_steps >= max_steps:
                    break
    finally:
        if qat_handle is not None:
            qat_handle.remove()

    elapsed_s = time.monotonic() - t0
    if dctx.is_main:
        raw = _unwrap_model(model)
        if hasattr(raw, "save_pretrained"):
            raw.save_pretrained(str(out_dir / "latest"))
            _safe_save_tokenizer(tok, out_dir / "latest")
        report: Dict[str, Any] = {
            "phase": "dpo",
            "mode": "kto",
            "kto_rows": len(cached),
            "kto_data": kto_path or str(getattr(args, "dpo_data", "")),
            "opt_steps": opt_steps,
            "final_beta": round(beta_val, 6),
            "adaptive_beta": adaptive_beta,
            "beta_history": beta_history,
            "qat_mode": qat_mode_n,
            "mean_loss": round(statistics.mean(losses), 6) if losses else 0.0,
            "mean_pref_acc": round(statistics.mean(accs), 4) if accs else 0.0,
            "final_abs_kl_est": round(statistics.mean(kls[-min(len(kls), 128):]), 6) if kls else 0.0,
            "elapsed_s": round(elapsed_s, 2),
        }
        _atomic_write_json(out_dir / "dpo_report.json", report)
        return report
    return {"phase": "dpo", "mode": "kto", "rank": dctx.rank}


def run_phase_dpo(args: argparse.Namespace, strategy: GPUStrategy, dctx: DistContext) -> Dict[str, Any]:
    """H26–H36: Batched preference tuning (`dpo/rpo/ipo/cdpo/simpo/rpo_v2/orpo/kto`) with adaptive beta & QAT-LoRA."""
    use_dpo_loss = str(getattr(args, "dpo_loss", "") or ("simpo" if args.simpo else "dpo")).lower().strip()
    if use_dpo_loss == "kto":
        return _run_phase_kto(args, strategy, dctx)
    t0 = time.monotonic()
    out_dir = Path(args.work_dir) / "dpo"
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = load_jsonl(Path(args.dpo_data))
    dpo_max_pairs = int(getattr(args, "dpo_max_pairs", 0) or 0)
    if dpo_max_pairs > 0 and len(pairs) > dpo_max_pairs:
        rng_sub = random.Random(2026)
        rng_sub.shuffle(pairs)
        pairs = pairs[:dpo_max_pairs]
    for p in pairs[:256]:
        assert_sft_record_clean(p)

    anchor_rows = load_jsonl(Path(args.anchor_data), limit=max(64, len(pairs) // 5)) if args.anchor_data else []
    init_lora = Path(args.init_lora) if args.init_lora else (Path(args.work_dir) / "pre_rl_sft")
    tok, model, _ = load_model_for_strategy(
        args.model,
        strategy,
        local_rank=dctx.local_rank,
        init_lora_dir=init_lora if init_lora.is_dir() else None,
    )
    device = next(model.parameters()).device
    bos_id = int(tok.bos_token_id) if getattr(tok, "bos_token_id", None) is not None else 1
    pad_id = int(tok.pad_token_id) if getattr(tok, "pad_token_id", None) is not None else 0

    grad_accum = max(1, int(args.dpo_grad_accum))
    vram_gb = float(getattr(strategy, "vram_gb_per_gpu", 0.0))
    auto_big_gpu = torch.cuda.is_available() and vram_gb >= 40.0
    req_batch_pairs = int(getattr(args, "dpo_batch_pairs", 0) or 0)
    req_ref_pairs = int(getattr(args, "dpo_ref_batch_pairs", 0) or 0)
    default_bp = (4 if vram_gb >= 100.0 else 2) if auto_big_gpu else 1
    default_rbp = (32 if vram_gb >= 100.0 else 16) if auto_big_gpu else 1
    batch_pairs = req_batch_pairs if req_batch_pairs > 0 else default_bp
    ref_batch_pairs = req_ref_pairs if req_ref_pairs > 0 else default_rbp
    dpo_epochs = float(getattr(args, "dpo_epochs", 1.0) or 1.0)
    if dpo_epochs <= 0.0:
        raise ValueError(f"--dpo-epochs must be > 0, got {dpo_epochs}")
    use_amp = device.type == "cuda" and strategy.precision in ("fp16", "bf16")

    # Pre-tokenize pairs once
    tokenized_pairs: List[Tuple[List[int], List[int], int]] = []
    for pair in pairs:
        p_ids = [bos_id] + tok.encode(str(pair["prompt"]), add_special_tokens=False)
        c_ids = tok.encode(str(pair["chosen"]), add_special_tokens=False)
        r_ids = tok.encode(str(pair["rejected"]), add_special_tokens=False)
        max_p = max(64, strategy.max_seq_len - max(len(c_ids), len(r_ids)) - 4)
        if len(p_ids) > max_p:
            p_ids = [bos_id] + p_ids[-(max_p - 1) :]
        tokenized_pairs.append((p_ids + c_ids, p_ids + r_ids, len(p_ids)))

    # Fractional epoch `< 1.0` subsamples deterministically BEFORE ref pass (cuts ref compute too!)
    if 0.0 < dpo_epochs < 1.0 and tokenized_pairs:
        rng_ep = random.Random(202607)
        rng_ep.shuffle(tokenized_pairs)
        keep_n = max(1, int(round(len(tokenized_pairs) * dpo_epochs)))
        tokenized_pairs = tokenized_pairs[:keep_n]
        eff_full_epochs = 1
        eff_rem_frac = 0.0
    else:
        eff_full_epochs = int(math.floor(dpo_epochs))
        eff_rem_frac = max(0.0, dpo_epochs - float(eff_full_epochs))

    max_pair_len = max((max(len(c), len(r)) for c, r, _ in tokenized_pairs), default=0)
    gc_disabled = False
    if auto_big_gpu and max_pair_len <= 2048:
        gc_disabled = _disable_grad_checkpointing_for_short_dpo(model)

    print(
        f"[dpo] start pairs={len(tokenized_pairs)} dpo_epochs={dpo_epochs} max_pair_len={max_pair_len} "
        f"ref_bs_pairs={ref_batch_pairs} train_bs_pairs={batch_pairs} grad_accum={grad_accum} "
        f"simpo={bool(args.simpo)} gc_disabled={gc_disabled}",
        flush=True,
    )

    # Pass 1: Optional deterministic val split + Precompute frozen SFT reference logprobs
    val_frac = float(getattr(args, "dpo_val_frac", 0.10) or 0.0)
    use_dpo_loss = str(getattr(args, "dpo_loss", "") or ("simpo" if args.simpo else "dpo")).lower().strip()
    from omega_v7.v9_dpo_ops import (
        PrefEarlyStopMonitor,
        compute_pref_loss_v9,
    )
    from omega_v7.v9_w2_pref_ops import compute_adaptive_beta

    use_w2_paired = use_dpo_loss in ("rpo_v2", "orpo")
    use_v9_pref = use_w2_paired or use_dpo_loss in ("rpo", "ipo", "cdpo") or (
        float(getattr(args, "dpo_len_norm_alpha", 0.0) or 0.0) > 0.0
    ) or (float(getattr(args, "dpo_max_steps", 0) or 0) > 0) or (val_frac > 0.0)
    len_norm_alpha = float(getattr(args, "dpo_len_norm_alpha", 1.0 if use_v9_pref and use_dpo_loss != "dpo" else 0.0))
    nll_alpha_arg = getattr(args, "dpo_nll_alpha", None)
    orpo_lambda = float(getattr(args, "orpo_lambda", 0.50))
    label_smoothing = float(getattr(args, "dpo_label_smoothing", 0.1))
    simpo_beta = float(getattr(args, "simpo_beta", 2.0))
    simpo_gamma = float(getattr(args, "simpo_gamma", 0.5))
    dpo_stop_acc = float(getattr(args, "dpo_stop_acc", 0.88))
    dpo_stop_train_acc = float(getattr(args, "dpo_stop_train_acc", 0.90))
    dpo_stop_kl = float(getattr(args, "dpo_stop_kl", 0.06))
    dpo_max_steps = int(getattr(args, "dpo_max_steps", 0) or 0)
    dpo_log_every = max(1, int(getattr(args, "dpo_log_every", 10) or 10))
    adaptive_beta = bool(getattr(args, "dpo_adaptive_beta", False))
    use_simpo = bool(args.simpo) or (use_dpo_loss == "simpo")
    is_ref_free = use_simpo or (use_dpo_loss == "orpo")

    ref_c = [0.0] * len(tokenized_pairs)
    ref_r = [0.0] * len(tokenized_pairs)
    if not is_ref_free and tokenized_pairs:
        t_ref = time.monotonic()
        order = sorted(range(len(tokenized_pairs)), key=lambda i: max(len(tokenized_pairs[i][0]), len(tokenized_pairs[i][1])))
        model.eval()
        done_ref = 0
        with torch.no_grad():
            for start in range(0, len(order), ref_batch_pairs):
                idxs = order[start : start + ref_batch_pairs]
                seqs = [tokenized_pairs[i][0] for i in idxs] + [tokenized_pairs[i][1] for i in idxs]
                plens = [tokenized_pairs[i][2] for i in idxs] + [tokenized_pairs[i][2] for i in idxs]
                amp_ctx = torch.amp.autocast("cuda", dtype=strategy.torch_dtype, enabled=True) if use_amp else nullcontext()
                with amp_ctx:
                    sums, _ = _batched_completion_lp_stats(model, seqs, plens, pad_id, device)
                half = len(idxs)
                c_vals = sums[:half].detach().cpu().tolist()
                r_vals = sums[half:].detach().cpu().tolist()
                for i, cv, rv in zip(idxs, c_vals, r_vals):
                    ref_c[i] = float(cv)
                    ref_r[i] = float(rv)
                done_ref += half
                if done_ref == len(order) or ((start // ref_batch_pairs) % 40 == 0 and done_ref > 0):
                    dt = max(1e-3, time.monotonic() - t_ref)
                    rate = done_ref / dt
                    eta = (len(order) - done_ref) / max(1e-3, rate)
                    print(f"[dpo-ref] {done_ref}/{len(order)} ({rate:.1f} pairs/s, ETA {eta:.0f}s)", flush=True)

    all_cached_pairs: List[Tuple[List[int], List[int], int, float, float]] = [
        (c_full, r_full, p_len, ref_c[i], ref_r[i])
        for i, (c_full, r_full, p_len) in enumerate(tokenized_pairs)
    ]
    val_pairs: List[Tuple[List[int], List[int], int, float, float]] = []
    cached_pairs = all_cached_pairs
    if val_frac > 0.0 and len(all_cached_pairs) >= 20:
        rng_val = random.Random(202609)
        idxs_all = list(range(len(all_cached_pairs)))
        rng_val.shuffle(idxs_all)
        n_val = max(4, min(len(all_cached_pairs) // 5, int(round(len(all_cached_pairs) * val_frac))))
        val_set = set(idxs_all[:n_val])
        val_pairs = [all_cached_pairs[i] for i in idxs_all[:n_val]]
        cached_pairs = [p for i, p in enumerate(all_cached_pairs) if i not in val_set]

    anchor_chunks: List[Dict[str, Any]] = []
    for ar in anchor_rows:
        anchor_chunks.extend(encode_weighted_record(tok, ar, max_seq_len=min(2048, strategy.max_seq_len)))

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = _build_optimizer(
        trainable,
        lr=float(args.dpo_lr or strategy.dpo_lr),
        optimizer_name=strategy.optimizer_name,
        device=device,
        weight_decay=0.01,
    )
    model.train()
    rng = random.Random(2026)

    # Build length-bucketed microbatches across full + optional fractional epoch remainder
    epoch_slices: List[List[Tuple[List[int], List[int], int, float, float]]] = []
    for _ in range(eff_full_epochs):
        epoch_slices.append(list(cached_pairs))
    if eff_rem_frac > 1e-6 and cached_pairs:
        rem_pool = list(cached_pairs)
        rng.shuffle(rem_pool)
        epoch_slices.append(rem_pool[: max(1, int(round(len(rem_pool) * eff_rem_frac)))])

    microbatches: List[List[Tuple[List[int], List[int], int, float, float]]] = []
    for ep_items in epoch_slices:
        if batch_pairs > 1:
            sorted_pairs = sorted(ep_items, key=lambda x: max(len(x[0]), len(x[1])))
            ep_mbs = [sorted_pairs[i : i + batch_pairs] for i in range(0, len(sorted_pairs), batch_pairs)]
            rng.shuffle(ep_mbs)
            microbatches.extend(ep_mbs)
        else:
            rng.shuffle(ep_items)
            microbatches.extend([[item] for item in ep_items])
    total_train_pairs = sum(len(mb) for mb in microbatches)

    opt.zero_grad(set_to_none=True)
    losses: List[float] = []
    accs: List[float] = []
    kls_dpo: List[float] = []
    margins_dpo: List[float] = []
    chosen_kls_dpo: List[float] = []
    anchor_steps = 0
    seen_pairs = 0
    accum_pairs = 0
    opt_steps = 0
    total_opt_steps = max(1, math.ceil(total_train_pairs / float(grad_accum)))
    t_train = time.monotonic()
    beta_val = float(args.dpo_beta)
    beta_history: List[float] = [round(beta_val, 6)]
    fused_ce_arg = str(getattr(args, "fused_ce", "chunked"))
    qat_mode_n, qat_start_n = validate_qat_config(
        str(getattr(args, "qat_mode", "none")),
        float(getattr(args, "qat_start_frac", 0.20)),
    )
    qat_handle = install_qat_lora_hooks(model, qat_mode_n, qat_start_frac=qat_start_n) if qat_mode_n != "none" else None
    monitor = PrefEarlyStopMonitor(
        stop_val_acc=dpo_stop_acc,
        stop_train_acc=dpo_stop_train_acc,
        stop_kl=dpo_stop_kl,
        max_steps=(dpo_max_steps if dpo_max_steps > 0 else total_opt_steps + 1),
    )
    stopped_reason = ""
    best_saved = False

    def _eval_dpo_val() -> Tuple[Optional[float], Optional[float], Optional[float]]:
        if not val_pairs:
            return None, None, None
        model.eval()
        v_losses: List[float] = []
        v_accs: List[float] = []
        v_kls: List[float] = []
        with torch.no_grad():
            for vs in range(0, len(val_pairs), batch_pairs):
                vmb = val_pairs[vs : vs + batch_pairs]
                vseqs = [x[0] for x in vmb] + [x[1] for x in vmb]
                vplens = [x[2] for x in vmb] + [x[2] for x in vmb]
                amp_ctx = torch.amp.autocast("cuda", dtype=strategy.torch_dtype, enabled=True) if use_amp else nullcontext()
                with amp_ctx:
                    vsums, vcnts = _batched_completion_lp_stats(model, vseqs, vplens, pad_id, device)
                vh = len(vmb)
                vrc = torch.tensor([x[3] for x in vmb], device=device, dtype=torch.float32)
                vrr = torch.tensor([x[4] for x in vmb], device=device, dtype=torch.float32)
                if use_w2_paired:
                    vl, vm = compute_pref_loss_w2_dispatch(
                        vsums[:vh], vsums[vh:], vrc, vrr, vcnts[:vh], vcnts[vh:],
                        mode=use_dpo_loss, beta=beta_val, len_norm_alpha=len_norm_alpha,
                        nll_alpha=nll_alpha_arg, orpo_lambda=orpo_lambda,
                    )
                else:
                    vl, vm = compute_pref_loss_v9(
                        vsums[:vh], vsums[vh:], vrc, vrr, vcnts[:vh], vcnts[vh:],
                        mode=use_dpo_loss, beta=beta_val, len_norm_alpha=len_norm_alpha,
                        nll_alpha=nll_alpha_arg, label_smoothing=label_smoothing,
                        simpo_beta=simpo_beta, simpo_gamma=simpo_gamma,
                    )
                v_losses.extend(vl.detach().cpu().tolist())
                v_accs.extend([float(vm["pref_acc"])] * vh)
                v_kls.extend([float(vm["abs_kl_est"])] * vh)
        model.train()
        return (
            statistics.mean(v_losses) if v_losses else None,
            statistics.mean(v_accs) if v_accs else None,
            statistics.mean(v_kls) if v_kls else None,
        )

    try:
      for mb_idx, mb in enumerate(microbatches):
        if qat_handle is not None:
            qat_handle.set_progress(opt_steps, min(total_opt_steps, dpo_max_steps) if dpo_max_steps > 0 else total_opt_steps)
        seqs = [x[0] for x in mb] + [x[1] for x in mb]
        plens = [x[2] for x in mb] + [x[2] for x in mb]
        amp_ctx = torch.amp.autocast("cuda", dtype=strategy.torch_dtype, enabled=True) if use_amp else nullcontext()
        with amp_ctx:
            sums, counts = _batched_completion_lp_stats(model, seqs, plens, pad_id, device)
        half = len(mb)
        pi_c_sum = sums[:half]
        pi_r_sum = sums[half:]
        rc_t = torch.tensor([x[3] for x in mb], device=device, dtype=torch.float32)
        rr_t = torch.tensor([x[4] for x in mb], device=device, dtype=torch.float32)
        if use_w2_paired:
            vec_losses, p_metrics = compute_pref_loss_w2_dispatch(
                pi_c_sum, pi_r_sum, rc_t, rr_t,
                counts[:half], counts[half:],
                mode=use_dpo_loss, beta=beta_val, len_norm_alpha=len_norm_alpha,
                nll_alpha=nll_alpha_arg, orpo_lambda=orpo_lambda,
            )
            acc_val = float(p_metrics.get("pref_acc", 0.0))
            accs.extend([acc_val] * half)
            kls_dpo.extend([float(p_metrics.get("abs_kl_est", 0.0))] * half)
            margins_dpo.extend([float(p_metrics.get("mean_margin", 0.0))] * half)
            chosen_kls_dpo.extend([float(p_metrics.get("chosen_kl", 0.0))] * half)
        elif use_v9_pref:
            vec_losses, p_metrics = compute_pref_loss_v9(
                pi_c_sum, pi_r_sum, rc_t, rr_t,
                counts[:half], counts[half:],
                mode=use_dpo_loss,
                beta=beta_val,
                len_norm_alpha=len_norm_alpha,
                nll_alpha=nll_alpha_arg,
                label_smoothing=label_smoothing,
                simpo_beta=simpo_beta,
                simpo_gamma=simpo_gamma,
            )
            acc_val = float(p_metrics.get("pref_acc", 0.0))
            accs.extend([acc_val] * half)
            kls_dpo.extend([float(p_metrics.get("abs_kl_est", 0.0))] * half)
            margins_dpo.extend([float(p_metrics.get("mean_margin", 0.0))] * half)
            chosen_kls_dpo.extend([float(p_metrics.get("chosen_kl", 0.0))] * half)
        elif use_simpo:
            c_mean = pi_c_sum / counts[:half].clamp(min=1.0)
            r_mean = pi_r_sum / counts[half:].clamp(min=1.0)
            margins = simpo_beta * (c_mean - r_mean) - simpo_gamma
            vec_losses = -F.logsigmoid(margins)
            vec_accs = (c_mean.detach() > r_mean.detach()).float()
            accs.extend(vec_accs.cpu().tolist())
        else:
            margins = beta_val * ((pi_c_sum - rc_t) - (pi_r_sum - rr_t))
            vec_losses = -F.logsigmoid(margins)
            vec_accs = (margins.detach() > 0.0).float()
            accs.extend(vec_accs.cpu().tolist())

        mb_loss_sum = vec_losses.sum()
        (mb_loss_sum / float(grad_accum)).backward()
        losses.extend(vec_losses.detach().cpu().tolist())

        prev_seen = seen_pairs
        seen_pairs += half
        accum_pairs += half

        # Preserve SFT anchor interleaving (skip extra when chosen-NLL/SFT already built into objective)
        if anchor_chunks and use_dpo_loss not in ("rpo", "rpo_v2", "orpo"):
            n_anc = (seen_pairs // 10) - (prev_seen // 10)
            for _ in range(n_anc):
                ach = anchor_chunks[anchor_steps % len(anchor_chunks)]
                ainp, alab, awts, _, _, _ = collate_weighted_batch([ach], [0], pad_id, device)
                with amp_ctx:
                    aloss, ainfo = compute_weighted_ce_loss(model, ainp, alab, awts, fused_ce=fused_ce_arg)
                if ainfo["n_sup"] > 0:
                    (float(getattr(args, "dpo_anchor_weight", 0.10)) * aloss / float(grad_accum)).backward()
                    anchor_steps += 1

        if accum_pairs >= grad_accum or mb_idx == len(microbatches) - 1:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            accum_pairs = 0
            opt_steps += 1
            if opt_steps == 1 or opt_steps % dpo_log_every == 0 or mb_idx == len(microbatches) - 1:
                dt = max(1e-3, time.monotonic() - t_train)
                rate = seen_pairs / dt
                eta = (total_train_pairs - seen_pairs) / max(1e-3, rate)
                recent_loss = statistics.mean(losses[-min(len(losses), 256) :])
                recent_acc = statistics.mean(accs[-min(len(accs), 256) :])
                recent_kl = statistics.mean(kls_dpo[-min(len(kls_dpo), 256) :]) if kls_dpo else 0.0
                recent_margin = statistics.mean(margins_dpo[-min(len(margins_dpo), 256) :]) if margins_dpo else 0.0
                recent_ckl = statistics.mean(chosen_kls_dpo[-min(len(chosen_kls_dpo), 256) :]) if chosen_kls_dpo else 0.0
                v_loss, v_acc, v_kl = _eval_dpo_val() if (use_v9_pref and val_pairs and (opt_steps % dpo_log_every == 0 or mb_idx == len(microbatches) - 1)) else (None, None, None)
                if adaptive_beta and use_dpo_loss != "orpo" and opt_steps > 1:
                    obs_kl = v_kl if v_kl is not None else recent_kl
                    beta_val = compute_adaptive_beta(beta_val, obs_kl, target_kl=min(0.05, dpo_stop_kl))
                    beta_history.append(round(beta_val, 6))
                v_str = f" val_loss={v_loss:.4f} val_acc={v_acc:.3f} val_kl={v_kl:.4f}" if v_loss is not None else ""
                print(
                    f"[dpo:{use_dpo_loss}] step {opt_steps}/{total_opt_steps} pairs={seen_pairs}/{total_train_pairs} "
                    f"loss={recent_loss:.4f} acc={recent_acc:.3f} kl={recent_kl:.4f} beta={beta_val:.4f}{v_str} ({rate:.1f} pairs/s, ETA {eta:.0f}s)",
                    flush=True,
                )
                if use_v9_pref and opt_steps > 1:
                    decision = monitor.update(
                        opt_steps,
                        train_loss=recent_loss, train_pref_acc=recent_acc,
                        abs_kl_est=recent_kl, val_loss=v_loss,
                        val_pref_acc=v_acc, val_kl=v_kl,
                        mean_margin=recent_margin, chosen_kl=recent_ckl,
                    )
                    if decision.get("save_best") and dctx.is_main:
                        raw_b = _unwrap_model(model)
                        if hasattr(raw_b, "save_pretrained"):
                            raw_b.save_pretrained(str(out_dir / "best"))
                            _safe_save_tokenizer(tok, out_dir / "best")
                            best_saved = True
                    if decision.get("should_stop"):
                        stopped_reason = str(decision.get("stop_reason") or "early_stop")
                        print(f"[dpo-stop] step={opt_steps} reason={stopped_reason}", flush=True)
                        break
    finally:
        if qat_handle is not None:
            qat_handle.remove()

    elapsed_s = time.monotonic() - t0
    if dctx.is_main:
        raw = _unwrap_model(model)
        if hasattr(raw, "save_pretrained"):
            raw.save_pretrained(str(out_dir / "latest"))
            _safe_save_tokenizer(tok, out_dir / "latest")
        report = {
            "phase": "dpo",
            "mode": use_dpo_loss,
            "len_norm_alpha": len_norm_alpha,
            "pairs": len(cached_pairs),
            "val_pairs": len(val_pairs),
            "total_train_pairs": total_train_pairs,
            "dpo_epochs": dpo_epochs,
            "opt_steps": opt_steps,
            "stopped_reason": stopped_reason or "completed",
            "best_saved": best_saved,
            "best_step": monitor.best_step,
            "best_val_loss": round(monitor.best_val_loss, 6) if monitor.best_val_loss is not None else None,
            "ref_free": is_ref_free,
            "adaptive_beta": adaptive_beta,
            "final_beta": round(beta_val, 6),
            "beta_history": beta_history,
            "qat_mode": qat_mode_n,
            "batch_pairs": batch_pairs,
            "ref_batch_pairs": ref_batch_pairs,
            "gc_disabled": gc_disabled,
            "anchor_batches": anchor_steps,
            "mean_loss": round(statistics.mean(losses), 6) if losses else 0.0,
            "mean_pref_acc": round(statistics.mean(accs), 4) if accs else 0.0,
            "final_abs_kl_est": round(statistics.mean(kls_dpo[-min(len(kls_dpo), 128):]), 6) if kls_dpo else 0.0,
            "elapsed_s": round(elapsed_s, 2),
            "pairs_per_s": round(seen_pairs / max(1e-3, elapsed_s), 2),
        }
        _atomic_write_json(out_dir / "dpo_report.json", report)
        return report
    return {"phase": "dpo", "rank": dctx.rank}


def extract_rl_rollout_turns(
    grp: Dict[str, Any],
    ro: Dict[str, Any],
    tok: Any,
    bos_id: int,
    *,
    use_pytorch_old_lps: bool = False,
) -> List[Dict[str, Any]]:
    """Expand an RL rollout into per-turn `(seq, prompt_len, sampler_lps, turn_reward)` items.

    Uses Pillar 8's interleaved `ro["turns"]` schema whenever present so `<obs>/<res>` tokens
    stay strictly in the unmasked prompt and ONLY assistant completion tokens enter policy loss/KL.
    Falls back seamlessly to legacy single-sequence `(grp["prompt"], ro["completion"])`.
    """
    raw_turns = ro.get("turns")
    out: List[Dict[str, Any]] = []
    if isinstance(raw_turns, list) and raw_turns:
        for t in raw_turns:
            if not isinstance(t, dict):
                continue
            comp = str(t.get("completion", ""))
            if not comp:
                continue
            t_prompt = str(t.get("prompt", grp.get("prompt", "")))
            p_ids = [bos_id] + list(tok.encode(t_prompt, add_special_tokens=False))
            c_ids = list(t.get("token_ids") or tok.encode(comp, add_special_tokens=False))
            if not c_ids:
                continue
            raw_lps = t.get("sampler_logprobs")
            s_lps = None if use_pytorch_old_lps else ([float(x) for x in raw_lps] if raw_lps else None)
            out.append({
                "seq": p_ids + c_ids,
                "prompt_len": len(p_ids),
                "sampler_logprobs": s_lps,
                "turn_reward": float(t.get("turn_reward", 0.0) or 0.0),
                "interleaved": True,
            })
        if out:
            return out

    p_ids = [bos_id] + list(tok.encode(str(grp.get("prompt", "")), add_special_tokens=False))
    c_ids = list(ro.get("token_ids") or tok.encode(str(ro.get("completion", "")), add_special_tokens=False))
    raw_lps = ro.get("sampler_logprobs")
    s_lps = None if use_pytorch_old_lps else ([float(x) for x in raw_lps] if raw_lps else None)
    return [{
        "seq": p_ids + c_ids,
        "prompt_len": len(p_ids),
        "sampler_logprobs": s_lps,
        "turn_reward": float(ro.get("reward", 0.0) or 0.0),
        "interleaved": False,
    }]


def run_phase_rl(args: argparse.Namespace, strategy: GPUStrategy, dctx: DistContext) -> Dict[str, Any]:
    """H36–H58 (+ v9 interleaved multi-turn Dr.GRPO): Logprob-Parity-Verified Dr.GRPO with zero-leak RL seeds."""
    out_dir = Path(args.work_dir) / "rl"
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = load_jsonl(Path(args.rl_groups)) if args.rl_groups else []

    # 1. Hard zero-leak verification of EVERY RL group seed, player & turn
    for grp in groups:
        seed = int(grp["seed"])
        assert_rl_seed_clean(seed, player=grp.get("player"), text=str(grp.get("prompt", "")))
        for ro in grp.get("rollouts", []):
            assert_rl_seed_clean(seed, text=str(ro.get("completion", "")))
            for t in (ro.get("turns") or []):
                if isinstance(t, dict):
                    assert_rl_seed_clean(seed, text=str(t.get("prompt", "")) + "\n" + str(t.get("completion", "")))

    init_lora = Path(args.init_lora) if args.init_lora else (Path(args.work_dir) / "dpo" / "latest")
    if not init_lora.is_dir():
        init_lora = Path(args.work_dir) / "pre_rl_sft"
    tok, model, _ = load_model_for_strategy(
        args.model,
        strategy,
        local_rank=dctx.local_rank,
        init_lora_dir=init_lora if init_lora.is_dir() else None,
    )
    if strategy.use_grad_checkpointing:
        gc_enabled_layers = 0
        for m in model.modules():
            if hasattr(m, "gradient_checkpointing") and not callable(m.gradient_checkpointing):
                if getattr(m, "_gradient_checkpointing_func", None) is not None or hasattr(m, "layers"):
                    m.gradient_checkpointing = True
                    gc_enabled_layers += 1
        print(f"[rl] full_gc_enforced layers={gc_enabled_layers}", flush=True)
    device = next(model.parameters()).device
    bos_id = int(tok.bos_token_id) if getattr(tok, "bos_token_id", None) is not None else 1
    pad_id = int(tok.pad_token_id) if getattr(tok, "pad_token_id", None) is not None else 0
    auto_big_gpu = torch.cuda.is_available() and float(getattr(strategy, "vram_gb_per_gpu", 0.0)) >= 40.0
    req_rl_bs = int(getattr(args, "rl_batch_size", 0) or 0)
    rl_batch_size = max(1, req_rl_bs if req_rl_bs > 0 else (16 if auto_big_gpu else 4))
    no_grad_bs = max(rl_batch_size, 12)
    use_amp = device.type == "cuda" and strategy.precision in ("fp16", "bf16")

    # 2. Pre-update 128-turn logprob parity check (`p99 |delta_logp| < 0.02 nat/tok`), batched
    parity_items: List[Tuple[List[int], int, List[float]]] = []
    for grp in groups:
        if len(parity_items) >= 128:
            break
        for ro in grp.get("rollouts", []):
            if len(parity_items) >= 128:
                break
            for turn in extract_rl_rollout_turns(grp, ro, tok, bos_id, use_pytorch_old_lps=False):
                if len(parity_items) >= 128:
                    break
                s_lps = turn["sampler_logprobs"]
                if not s_lps:
                    continue
                parity_items.append((turn["seq"], turn["prompt_len"], s_lps))

    sampler_lps_all: List[float] = []
    policy_lps_all: List[float] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(parity_items), no_grad_bs):
            chunk = parity_items[start : start + no_grad_bs]
            seqs = [x[0] for x in chunk]
            plens = [x[1] for x in chunk]
            amp_ctx = torch.amp.autocast("cuda", dtype=strategy.torch_dtype, enabled=True) if use_amp else nullcontext()
            with amp_ctx:
                per_seq_lps, _ = _batched_completion_token_lps(model, seqs, plens, pad_id, device)
            for (_, _, s_lps), p_t in zip(chunk, per_seq_lps):
                p_lps = p_t.detach().cpu().tolist()
                n_cmp = min(len(s_lps), len(p_lps))
                sampler_lps_all.extend(s_lps[:n_cmp])
                policy_lps_all.extend(float(x) for x in p_lps[:n_cmp])

    parity = verify_logprob_parity(
        sampler_lps_all,
        policy_lps_all,
        p99_threshold=0.02,
        min_tokens=1 if sampler_lps_all else 0,
    )
    use_pytorch_old_lps = False
    rl_mode_label = "dr_grpo"
    if sampler_lps_all and not parity["ok"]:
        # Quantized GGUF rollouts (e.g. Q8_0) naturally diverge from bf16 PyTorch by >0.02 nat/tok;
        # recompute exact bf16 old_lps instead of silently discarding all mixed groups!
        print(
            f"[rl] parity p99={parity['p99_abs_delta']:.4f} >= 0.02 (likely Q8_0 sampler vs bf16); "
            "recomputing exact bf16 old_lps for Dr.GRPO updates",
            flush=True,
        )
        use_pytorch_old_lps = True
        rl_mode_label = "dr_grpo_recomputed_old_lps"

    # 3. Pre-tokenize active (non-constant) groups with interleaved per-turn masking
    active_groups: List[Tuple[int, int, List[float], List[Tuple[int, List[int], int, Optional[List[float]], float]]]] = []
    flat_items: List[Tuple[int, int, int, List[int], int]] = []
    const_groups = 0
    interleaved_turn_count = 0
    legacy_turn_count = 0
    for g_idx, grp in enumerate(groups):
        rollouts = grp.get("rollouts", [])
        rewards = [float(r["reward"]) for r in rollouts]
        advs, is_const = compute_dr_grpo_advantages(rewards)
        if is_const:
            const_groups += 1
            continue
        turn_entries: List[Tuple[int, List[int], int, Optional[List[float]], float]] = []
        ag_idx = len(active_groups)
        for r_idx, ro in enumerate(rollouts):
            expanded = extract_rl_rollout_turns(grp, ro, tok, bos_id, use_pytorch_old_lps=use_pytorch_old_lps)
            for t_idx, turn in enumerate(expanded):
                if turn["interleaved"]:
                    interleaved_turn_count += 1
                else:
                    legacy_turn_count += 1
                turn_entries.append((r_idx, turn["seq"], turn["prompt_len"], turn["sampler_logprobs"], float(turn["turn_reward"])))
                flat_items.append((ag_idx, r_idx, t_idx, turn["seq"], turn["prompt_len"]))
        active_groups.append((g_idx, len(rollouts), advs, turn_entries))

    rl_ref_mode = str(getattr(args, "rl_ref_mode", "init_lora") or "init_lora")
    ref_cache: Dict[Tuple[int, int, int], List[float]] = {}
    old_cache: Dict[Tuple[int, int, int], List[float]] = {}
    if flat_items:
        model.eval()
        order = sorted(range(len(flat_items)), key=lambda i: len(flat_items[i][3]))
        item_s_lps: Dict[Tuple[int, int, int], Optional[List[float]]] = {}
        for ag_i, (_, _, _, t_entries) in enumerate(active_groups):
            t_counter: Dict[int, int] = {}
            for r_i, _, _, s_lps, _ in t_entries:
                t_i = t_counter.get(r_i, 0)
                t_counter[r_i] = t_i + 1
                item_s_lps[(ag_i, r_i, t_i)] = s_lps
        need_old = [i for i in order if item_s_lps.get((flat_items[i][0], flat_items[i][1], flat_items[i][2])) is None]
        with torch.no_grad():
            if need_old:
                for start in range(0, len(need_old), no_grad_bs):
                    idxs = need_old[start : start + no_grad_bs]
                    seqs = [flat_items[i][3] for i in idxs]
                    plens = [flat_items[i][4] for i in idxs]
                    amp_ctx = torch.amp.autocast("cuda", dtype=strategy.torch_dtype, enabled=True) if use_amp else nullcontext()
                    with amp_ctx:
                        per_seq, _ = _batched_completion_token_lps(model, seqs, plens, pad_id, device)
                    for i, t_lp in zip(idxs, per_seq):
                        ag_i, r_i, t_i, _, _ = flat_items[i]
                        old_cache[(ag_i, r_i, t_i)] = [float(v) for v in t_lp.detach().cpu().tolist()]
            if rl_ref_mode == "init_lora":
                # Keep active init_lora adapter as pi_ref so step-0 KL == 0!
                need_ref = [i for i in order if (flat_items[i][0], flat_items[i][1], flat_items[i][2]) not in old_cache]
                for i in order:
                    key = (flat_items[i][0], flat_items[i][1], flat_items[i][2])
                    if key in old_cache:
                        ref_cache[key] = old_cache[key]
                for start in range(0, len(need_ref), no_grad_bs):
                    idxs = need_ref[start : start + no_grad_bs]
                    seqs = [flat_items[i][3] for i in idxs]
                    plens = [flat_items[i][4] for i in idxs]
                    amp_ctx = torch.amp.autocast("cuda", dtype=strategy.torch_dtype, enabled=True) if use_amp else nullcontext()
                    with amp_ctx:
                        per_seq, _ = _batched_completion_token_lps(model, seqs, plens, pad_id, device)
                    for i, t_lp in zip(idxs, per_seq):
                        ag_i, r_i, t_i, _, _ = flat_items[i]
                        ref_cache[(ag_i, r_i, t_i)] = [float(v) for v in t_lp.detach().cpu().tolist()]
            elif hasattr(model, "disable_adapter"):
                with model.disable_adapter():
                    for start in range(0, len(order), no_grad_bs):
                        idxs = order[start : start + no_grad_bs]
                        seqs = [flat_items[i][3] for i in idxs]
                        plens = [flat_items[i][4] for i in idxs]
                        amp_ctx = torch.amp.autocast("cuda", dtype=strategy.torch_dtype, enabled=True) if use_amp else nullcontext()
                        with amp_ctx:
                            per_seq, _ = _batched_completion_token_lps(model, seqs, plens, pad_id, device)
                        for i, t_lp in zip(idxs, per_seq):
                            ag_i, r_i, t_i, _, _ = flat_items[i]
                            ref_cache[(ag_i, r_i, t_i)] = [float(v) for v in t_lp.detach().cpu().tolist()]

    # 4. Dr.GRPO updates with batched per-turn policy forward, fixed-length norm `G * L_fix`, 10% SFT anchor & KL rollback
    safety = RLSafetyMonitor(initial_lr=float(args.rl_lr or strategy.rl_lr))
    trainable_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    trainable = [p for _, p in trainable_named]
    opt = _build_optimizer(trainable, lr=safety.lr, optimizer_name=strategy.optimizer_name, device=device, weight_decay=0.01)
    anchor_rows = load_jsonl(Path(args.anchor_data), limit=max(64, len(groups))) if args.anchor_data else []
    anchor_chunks: List[Dict[str, Any]] = []
    for ar in anchor_rows:
        anchor_chunks.extend(encode_weighted_record(tok, ar, max_seq_len=min(2048, strategy.max_seq_len)))

    def _snapshot_trainable() -> Dict[str, Any]:
        return {n: p.detach().to("cpu", copy=True) for n, p in trainable_named}

    def _restore_trainable(snap: Dict[str, Any]) -> None:
        with torch.no_grad():
            for n, p in trainable_named:
                if n in snap:
                    p.copy_(snap[n].to(device=p.device, dtype=p.dtype))

    last_safe_snap = _snapshot_trainable()
    updated_groups = 0
    kls: List[float] = []
    l_fix = int(args.rl_l_fix)
    beta_kl = float(args.rl_beta_kl)
    rl_snap_every = max(1, int(getattr(args, "rl_snap_every", 25) or 25))
    rl_kl_pid_on = bool(getattr(args, "rl_kl_pid", False))
    rl_target_kl = float(getattr(args, "rl_target_kl", 0.025))
    kl_pid: Optional[Any] = None
    if rl_kl_pid_on:
        from omega_v7.v9_w2_prm_and_rft import AdaptiveKLPID

        kl_pid = AdaptiveKLPID(target_kl=rl_target_kl, beta_kl=beta_kl)
    clip_eps = 0.2
    fused_ce_arg = str(getattr(args, "fused_ce", "chunked"))
    prm_w = float(getattr(args, "rl_turn_prm_weight", 0.0) or 0.0)
    print(
        f"[rl] start ref_mode={rl_ref_mode} active_groups={len(active_groups)} const_dropped={const_groups} "
        f"interleaved_turns={interleaved_turn_count} legacy_turns={legacy_turn_count} "
        f"lr={safety.lr:.2e} beta_kl={beta_kl} rl_bs={rl_batch_size} prm_w={prm_w} mode={rl_mode_label}",
        flush=True,
    )

    model.train()
    for ag_idx, (g_idx, g_size, advs, turn_entries) in enumerate(active_groups):
        opt.zero_grad(set_to_none=True)
        grp_kls: List[float] = []
        # Precompute per-turn index inside each rollout `(ag_idx, r_idx, t_idx)`
        t_counter: Dict[int, int] = {}
        keyed_turns: List[Tuple[int, int, List[int], int, Optional[List[float]], float]] = []
        for r_i, seq, plen, s_lps, t_rew in turn_entries:
            t_i = t_counter.get(r_i, 0)
            t_counter[r_i] = t_i + 1
            keyed_turns.append((r_i, t_i, seq, plen, s_lps, t_rew))
        t_rews = [x[5] for x in keyed_turns]
        t_mean = statistics.mean(t_rews) if (prm_w > 0.0 and len(t_rews) >= 2) else 0.0
        keyed_turns.sort(key=lambda x: len(x[2]))

        for start in range(0, len(keyed_turns), rl_batch_size):
            chunk = keyed_turns[start : start + rl_batch_size]
            seqs = [x[2] for x in chunk]
            plens = [x[3] for x in chunk]
            amp_ctx = torch.amp.autocast("cuda", dtype=strategy.torch_dtype, enabled=True) if use_amp else nullcontext()
            with amp_ctx:
                pi_seq_lps, _ = _batched_completion_token_lps(model, seqs, plens, pad_id, device)
            mb_loss = torch.zeros((), device=device, dtype=torch.float32)
            for (r_i, t_i, _, _, s_lps, t_rew), pi_lps in zip(chunk, pi_seq_lps):
                key = (ag_idx, r_i, t_i)
                old_list = s_lps if s_lps is not None else old_cache[key]
                ref_list = ref_cache.get(key, old_list)
                old_lps = torch.tensor(old_list, dtype=torch.float32, device=device)
                ref_lps = torch.tensor(ref_list, dtype=torch.float32, device=device)
                n_t = min(int(pi_lps.numel()), int(old_lps.numel()), int(ref_lps.numel()))
                eff_adv = float(advs[r_i]) + (prm_w * (float(t_rew) - t_mean) if prm_w > 0.0 else 0.0)
                loss_i, kl_i, _ = compute_dr_grpo_rollout_loss_torch(
                    pi_lps[:n_t],
                    old_lps[:n_t],
                    ref_lps[:n_t],
                    eff_adv,
                    group_size=g_size,
                    l_fix=l_fix,
                    clip_eps=clip_eps,
                    beta_kl=beta_kl,
                )
                mb_loss = mb_loss + loss_i
                grp_kls.append(kl_i)
            if mb_loss.requires_grad:
                mb_loss.backward()

        # 10% SFT anchor step (uses updated_groups, NOT pre-filter g_idx!)
        if anchor_chunks and ((updated_groups + 1) % 10 == 0):
            ach = anchor_chunks[updated_groups % len(anchor_chunks)]
            ainp, alab, awts, _, _, _ = collate_weighted_batch([ach], [0], pad_id, device)
            amp_ctx = torch.amp.autocast("cuda", dtype=strategy.torch_dtype, enabled=True) if use_amp else nullcontext()
            with amp_ctx:
                aloss, ainfo = compute_weighted_ce_loss(model, ainp, alab, awts, fused_ce=fused_ce_arg)
            if ainfo["n_sup"] > 0:
                (0.10 * aloss).backward()

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        updated_groups += 1

        mean_kl = statistics.mean(grp_kls) if grp_kls else 0.0
        kls.append(mean_kl)
        if kl_pid is not None:
            beta_kl = kl_pid.update(mean_kl)
        kl_ev = safety.record_kl(mean_kl)
        if kl_ev["rollback"]:
            print(f"[rl-rollback] grp={updated_groups} kl={mean_kl:.4f} -> restore last safe snapshot, lr={safety.lr:.2e}", flush=True)
            _restore_trainable(last_safe_snap)
            opt.state.clear()
            for pg in opt.param_groups:
                pg["lr"] = safety.lr
        elif mean_kl <= safety.kl_threshold and (updated_groups % rl_snap_every == 0 or updated_groups == len(active_groups)):
            last_safe_snap = _snapshot_trainable()
        if updated_groups == 1 or updated_groups % 10 == 0 or updated_groups == len(active_groups):
            peak_gb = (torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if torch.cuda.is_available() else 0.0
            print(
                f"[rl] grp={updated_groups}/{len(active_groups)} kl={mean_kl:.5f} beta={beta_kl:.5f} "
                f"lr={safety.lr:.2e} rollbacks={safety.rollbacks} peak_vram_gb={peak_gb:.2f}",
                flush=True,
            )

    if dctx.is_main:
        raw = _unwrap_model(model)
        if hasattr(raw, "save_pretrained"):
            raw.save_pretrained(str(out_dir / "latest"))
            _safe_save_tokenizer(tok, out_dir / "latest")
        const_rate = const_groups / float(max(1, len(groups)))
        report = {
            "phase": "rl",
            "mode": rl_mode_label,
            "ref_mode": rl_ref_mode,
            "parity": parity,
            "total_groups": len(groups),
            "updated_groups": updated_groups,
            "interleaved_turns": interleaved_turn_count,
            "legacy_turns": legacy_turn_count,
            "prm_weight": prm_w,
            "constant_group_rate": round(const_rate, 4),
            "rl_batch_size": rl_batch_size,
            "step0_kl": round(kls[0], 6) if kls else 0.0,
            "p50_kl": round(statistics.median(kls), 6) if kls else 0.0,
            "max_kl": round(max(kls), 6) if kls else 0.0,
            "mean_kl": round(statistics.mean(kls), 6) if kls else 0.0,
            "final_beta_kl": round(beta_kl, 6),
            "kl_pid_enabled": rl_kl_pid_on,
            "rollbacks": safety.rollbacks,
            "final_lr": safety.lr,
        }
        if kl_pid is not None:
            report["kl_pid_state"] = kl_pid.to_dict()
        _atomic_write_json(out_dir / "rl_report.json", report)
        return report
    return {"phase": "rl", "rank": dctx.rank}


def _parse_csv_paths(spec: str) -> List[Path]:
    return [Path(item.strip()) for item in str(spec or "").split(",") if item.strip()]


def _parse_csv_floats(spec: str) -> Optional[List[float]]:
    parts = [item.strip() for item in str(spec or "").split(",") if item.strip()]
    return [float(x) for x in parts] if parts else None


def run_phase_merge(args: argparse.Namespace) -> Dict[str, Any]:
    """Linear Model Soup / Merging across compatible LoRA adapters or full HF checkpoints."""
    model_paths = _parse_csv_paths(getattr(args, "merge_models", ""))
    if not model_paths:
        raise ValueError("--phase merge requires --merge-models p1,p2,...")
    out_merged = str(getattr(args, "out_merged", "") or "").strip()
    if not out_merged:
        out_merged = str(Path(args.work_dir) / "merged_soup")
    weights = _parse_csv_floats(getattr(args, "merge_weights", ""))
    return merge_model_soup(model_paths, Path(out_merged), weights=weights)


def run_phase_export(args: argparse.Namespace, strategy: GPUStrategy) -> Dict[str, Any]:
    """Merge adapter cleanly -> F16 -> IMatrix (`imatrix_calibration_512.txt`) -> 4 GGUF quants + verify."""
    work_dir = Path(args.work_dir)
    models_dir = Path(args.out_models_dir) if args.out_models_dir else (work_dir / "models")
    merged_dir = Path(args.merged_dir) if args.merged_dir else (work_dir / "final_merged_hf")

    if not (merged_dir / "config.json").is_file():
        lora_src = Path(args.init_lora) if args.init_lora else (work_dir / "rl" / "latest")
        if not (lora_src / "adapter_config.json").is_file():
            lora_src = work_dir / "dpo" / "latest"
        if not (lora_src / "adapter_config.json").is_file():
            lora_src = work_dir / "pre_rl_sft"
        if (lora_src / "adapter_config.json").is_file():
            merge_adapter_clean(args.model, lora_src, merged_dir, strategy)
        else:
            merged_dir = Path(args.model)

    cc_arch = f"{strategy.cc_major}{strategy.cc_minor}" if strategy.cc_major > 0 else "70"
    return export_omega_gguf_suite(
        merged_dir,
        models_dir,
        Path(args.llama_cpp_dir),
        model_prefix=args.model_prefix,
        calibration_txt=Path(args.calibration_txt) if args.calibration_txt else None,
        fallback_train_jsonl=Path(args.train) if args.train else None,
        cc_arch=cc_arch,
    )


# =============================================================================
# 11. CLI Entrypoint
# =============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="M2X OMEGA v7.1 Multi-Day Adaptive OVH Trainer & GGUF Exporter")
    p.add_argument(
        "--phase",
        required=True,
        choices=("smoke", "midtrain", "sft", "dpo", "rl", "export", "gate", "merge"),
        help="Pipeline phase to execute",
    )
    p.add_argument("--backbone", default="ministral-3-3b", choices=("ministral-3-3b", "qwen3-4b"))
    p.add_argument("--model", default="", help="Local HF model directory (defaults to backbone HF ID)")
    p.add_argument("--work-dir", default="runs/omega_v7")
    p.add_argument("--gpu-profile", default="auto", help="auto|v100s_32|a100_40|a100_80|h100_80|l4|t4|cpu")
    p.add_argument("--full-weight", action="store_true", default=None)
    p.add_argument("--lora-only", dest="full_weight", action="store_false")
    p.add_argument("--full-ft-single", action="store_true", help="Enable single-GPU bf16 Full-FT without FSDP (uses AdamW8bit if available else fused AdamW)")
    p.add_argument("--no-gc", action="store_true", help="Disable gradient checkpointing for higher throughput on high-VRAM GPUs")
    p.add_argument("--micro-batch-tokens", type=int, default=0, help="Override micro_batch_tokens (0=strategy default)")
    p.add_argument("--torch-compile", action="store_true", help="Optionally wrap backbone with torch.compile (safe fallback on unsupported setups)")
    p.add_argument("--lora-r", type=int, default=None)
    p.add_argument("--lora-alpha", type=int, default=None)
    p.add_argument("--max-seq-len", type=int, default=None)
    p.add_argument("--init-lora", default="")
    p.add_argument("--resume", action="store_true")

    # Throughput / Objective / Schedule upgrades
    p.add_argument("--fused-ce", default="auto", choices=("auto", "liger", "chunked"), help="Fused linear CE backend (falls back to single-pass chunked CE)")
    p.add_argument("--pack-sequences", action="store_true", help="Pack multiple chunks into rows with position_ids reset & block-causal masking")
    p.add_argument("--loss-balance", default="token", choices=("token", "bucket", "ema_loss"), help="Token-level, bucket-balanced, or adaptive EMA CE-loss-share weighting")
    p.add_argument("--corrective-max-share", type=float, default=0.20, help="Max bucket share allowed for corrective tokens when --loss-balance=bucket")
    p.add_argument("--corrective-max-ce-share", type=float, default=0.25, help="Max weighted CE share allowed for corrective tokens when --loss-balance=ema_loss")
    p.add_argument("--orthogonal-corrective", action="store_true", help="Keep corrective turns inside their primary tag bucket (act/think/meta/say/eot) via separate corr_mask")
    p.add_argument("--act-min-share", type=float, default=0.35, help="Target minimum bucket share for <act> tokens when --loss-balance=bucket")
    p.add_argument("--act-loss-mult", type=float, default=1.0, help="Direct extra CE weight multiplier for <act> tokens (compensates low DSL CE vs think/say)")
    p.add_argument("--sft-kl-beta", type=float, default=0.0, help="Optional k3 KL-to-incumbent penalty weight during continual SFT (0=disabled, CPU-cached ref lps)")
    p.add_argument("--sft-kl-max-chunks", type=int, default=256, help="Max replay chunks cached on CPU for --sft-kl-beta")
    p.add_argument("--neftune-alpha", type=float, default=0.0, help="NEFTune uniform embedding noise alpha during SFT train forwards (0=disabled, e.g. 5.0)")
    p.add_argument("--sft-curriculum", default="balanced", choices=("balanced", "easy_to_hard"), help="Epoch-0 batch/bin curriculum ordering")
    p.add_argument("--eval-every-steps", type=int, default=0, help="Run unweighted val CE evaluation every N opt steps (0=disabled)")
    p.add_argument("--val-data", default="", help="Optional held-out JSONL for --eval-every-steps")
    p.add_argument("--boost-act-critical", action="store_true", help="Boost verb/item/block/blueprint/n=K/ref/@/expect: tokens inside <act>")
    p.add_argument("--lr-schedule", default="cosine", choices=("cosine", "wsd"), help="LR schedule: cosine or WSD (Warmup-Stable-Decay)")
    p.add_argument("--wsd-decay-ratio", type=float, default=0.15, help="Final decay fraction of total steps when --lr-schedule=wsd")
    p.add_argument("--save-stable-ckpt", action="store_true", help="Save <out_dir>/stable_plateau/ right before WSD decay begins")

    # Data inputs
    p.add_argument("--train", default="")
    p.add_argument("--midtrain-data", default="")
    p.add_argument("--stage1-data", default="")
    p.add_argument("--stage2-data", default="")
    p.add_argument("--stage3-data", default="")
    p.add_argument("--dpo-data", default="")
    p.add_argument("--rl-groups", default="")
    p.add_argument("--anchor-data", default="")

    # Phase controls
    p.add_argument("--smoke-steps", type=int, default=20)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--sft-lr", type=float, default=0.0, help="Explicit SFT LR override (0=strategy default)")
    p.add_argument("--stages", default="", help="Comma-separated SFT stage filter (empty=all 3)")
    p.add_argument("--dev-factual-score", type=float, default=85.0)
    p.add_argument("--midtrain-pilot-gain", type=float, default=None)
    p.add_argument("--midtrain-fr-loss", type=float, default=0.0)
    p.add_argument("--dpo-beta", type=float, default=0.1)
    p.add_argument("--dpo-lr", type=float, default=0.0)
    p.add_argument("--dpo-grad-accum", type=int, default=8)
    p.add_argument("--dpo-batch-pairs", type=int, default=0, help="0=auto (8 on >=40GB GPU else 1)")
    p.add_argument("--dpo-ref-batch-pairs", type=int, default=0, help="0=auto (32 on >=40GB GPU else 1)")
    p.add_argument("--dpo-max-pairs", type=int, default=0, help="0=all pairs, else deterministic subsample")
    p.add_argument("--dpo-epochs", type=float, default=1.0, help="DPO epochs (supports fractional e.g. 0.5 for anti-saturation)")
    p.add_argument("--dpo-anchor-weight", type=float, default=0.10, help="SFT anchor CE weight mixed into DPO updates")
    p.add_argument("--dpo-loss", default="", choices=VALID_DPO_LOSS_MODES, help="v9 preference objective (empty=legacy dpo/simpo; supports rpo/ipo/cdpo/rpo_v2/kto/orpo)")
    p.add_argument("--dpo-adaptive-beta", action="store_true", help="Smoothly adapt preference beta from rolling val KL via v9_w2_pref_ops.compute_adaptive_beta")
    p.add_argument("--kto-data", default="", help="Unpaired desirable/undesirable JSONL for --dpo-loss kto (falls back to --dpo-data if empty)")
    p.add_argument("--orpo-lambda", type=float, default=0.50, help="ORPO odds-ratio loss weight")
    p.add_argument("--kto-lambda-d", type=float, default=1.0, help="KTO desirable utility weight")
    p.add_argument("--kto-lambda-u", type=float, default=1.33, help="KTO undesirable utility weight")
    p.add_argument("--qat-mode", default="none", choices=VALID_QAT_MODES, help="Optional STE fake-quant mode during SFT/DPO (none|q4_k|q5_k)")
    p.add_argument("--qat-start-frac", type=float, default=0.20, help="Fraction of steps before ramping QAT fake-quant alpha 0->1")
    p.add_argument("--dpo-len-norm-alpha", type=float, default=0.0, help="Length normalization exponent alpha (1.0 recommended for v9 RPO/IPO)")
    p.add_argument("--dpo-nll-alpha", type=float, default=None, help="RPO chosen-NLL weight (None -> 0.5 for rpo, 0.0 otherwise)")
    p.add_argument("--dpo-label-smoothing", type=float, default=0.1, help="cDPO label smoothing epsilon")
    p.add_argument("--simpo-beta", type=float, default=2.0, help="SimPO beta")
    p.add_argument("--simpo-gamma", type=float, default=0.5, help="SimPO target margin gamma")
    p.add_argument("--dpo-val-frac", type=float, default=0.0, help="Held-out val fraction for anti-saturation early stop (0.10 recommended in v9)")
    p.add_argument("--dpo-log-every", type=int, default=10, help="Log/eval interval in opt steps for v9 DPO")
    p.add_argument("--dpo-stop-acc", type=float, default=0.88, help="Val pref_acc early-stop ceiling")
    p.add_argument("--dpo-stop-train-acc", type=float, default=0.90, help="Train pref_acc early-stop ceiling")
    p.add_argument("--dpo-stop-kl", type=float, default=0.06, help="KL early-stop ceiling")
    p.add_argument("--dpo-max-steps", type=int, default=0, help="Hard cap on DPO opt steps (0=no cap; 150 recommended in v9)")
    p.add_argument("--simpo", action="store_true", help="Enable optional SimPO ablation during DPO phase")
    p.add_argument("--rl-lr", type=float, default=0.0)
    p.add_argument("--rl-beta-kl", type=float, default=0.02)
    p.add_argument("--rl-kl-pid", action="store_true", help="Enable AdaptiveKLPID controller from v9_w2_prm_and_rft.py during Dr.GRPO")
    p.add_argument("--rl-target-kl", type=float, default=0.025, help="Target KL setpoint for --rl-kl-pid")
    p.add_argument("--rl-l-fix", type=int, default=288)
    p.add_argument("--rl-batch-size", type=int, default=0, help="0=auto (16 on >=40GB GPU else 4)")
    p.add_argument("--rl-ref-mode", default="init_lora", choices=("init_lora", "base"), help="Reference policy for KL in Dr.GRPO (init_lora prevents KL blow-up after SFT/DPO)")
    p.add_argument("--rl-turn-prm-weight", type=float, default=0.0, help="Optional turn-level PRM advantage blend weight when interleaved turns carry turn_reward")
    p.add_argument("--rl-snap-every", type=int, default=25, help="CPU safe-snapshot interval in RL groups (avoids copying 6.8GB full weights every group)")

    # Model soup merging controls
    p.add_argument("--merge-models", default="", help="Comma-separated paths of LoRA adapters or full HF checkpoints to merge")
    p.add_argument("--merge-weights", default="", help="Optional comma-separated merge weights (normalized to sum=1)")
    p.add_argument("--out-merged", default="", help="Output directory for --phase merge")

    # Export & Gate controls
    p.add_argument("--llama-cpp-dir", default="/workspace/llama.cpp")
    p.add_argument("--out-models-dir", default="")
    p.add_argument("--merged-dir", default="")
    p.add_argument("--model-prefix", default="m2x_omega_v7")
    p.add_argument("--calibration-txt", default="")
    p.add_argument("--gate-gguf", default="")
    p.add_argument("--gate-tag", default="milestone")
    p.add_argument("--elapsed-hours", type=float, default=0.0)
    p.add_argument("--max-hours", type=float, default=168.0)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    dctx = init_distributed()
    try:
        strategy = detect_gpu_strategy(
            override=args.gpu_profile,
            backbone=args.backbone,
            full_weight=args.full_weight,
            full_ft_single=bool(getattr(args, "full_ft_single", False)),
            use_grad_checkpointing=(False if getattr(args, "no_gc", False) else None),
            micro_batch_tokens=(int(args.micro_batch_tokens) if int(getattr(args, "micro_batch_tokens", 0) or 0) > 0 else None),
            max_seq_len=args.max_seq_len,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
        )
        if not args.model:
            args.model = strategy.backbone_hf_id

        if args.phase == "smoke":
            res = run_phase_smoke(args, strategy, dctx)
        elif args.phase == "midtrain":
            res = run_phase_midtrain(args, strategy, dctx)
        elif args.phase == "sft":
            res = run_phase_sft(args, strategy, dctx)
        elif args.phase == "dpo":
            res = run_phase_dpo(args, strategy, dctx)
        elif args.phase == "rl":
            res = run_phase_rl(args, strategy, dctx)
        elif args.phase == "merge":
            res = run_phase_merge(args)
        elif args.phase == "export":
            res = run_phase_export(args, strategy)
        elif args.phase == "gate":
            work_dir = Path(args.work_dir)
            ledger = MilestoneLedger(work_dir / "milestone_ledger.json")
            if args.gate_gguf:
                ev = run_milestone_eval(
                    Path(args.gate_gguf),
                    Path(args.llama_cpp_dir),
                    work_dir / "milestones",
                    args.gate_tag,
                )
                ledger.append(ev)
            res = should_continue_to_h168(
                ledger.entries,
                elapsed_hours=float(args.elapsed_hours),
                max_hours=float(args.max_hours),
            )
            _atomic_write_json(work_dir / "gate_decision.json", res)
        else:
            raise ValueError(f"Unknown phase: {args.phase}")

        if dctx.is_main:
            print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
        return 0
    finally:
        cleanup_distributed(dctx)


if __name__ == "__main__":
    raise SystemExit(main())
