#!/usr/bin/env python3
"""M2X-LUMEN export and manifest utility (Squad S5 / Fixer F1).

Supports three deterministic, zero-secret export modes WITHOUT requiring PyTorch
at import time (Phase 1 runs torch-free; ``import torch`` is strictly lazy inside
the checkpoint inspection helper):
  1. ``standard_gguf``: HF -> GGUF manifest + 5-quant SHA-256 verification helper
     (``Q8_0``, ``Q6_K``, ``Q5_K_M``, ``Q4_K_M``, ``Q4_K_M_sens_Q6K``).
  2. ``coconut``: Packs COCONUT latent-step config + metadata
     (``coconut_latent_steps``, ``stop_token_id``) into
     ``lumen_export_manifest.json`` (zero C++ patch required).
  3. ``ggml_looped``: Serializes ``RetroLoopedConfig`` (and optional real
     ``lumen_adapters.pt`` / ``lumen_config.json`` checkpoints) into a
     deterministic GGUF metadata dictionary (``lumen.*`` keys) matching
     ``arch_retro_looped.py``, ``arch_state_slots.py``, ``arch_mtp4.py``, and
     ``GGML_LOOPED_PATCH_SPEC.md``, and verifies byte-identical round-trip
     consistency.

No credentials, API keys, tokens, or ``ovh*_s3_creds`` paths/contents are ever
allowed inside a manifest.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import pathlib
import re
import sys
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

MANIFEST_SCHEMA_VERSION = "lumen.export_manifest.v1"
GGML_LOOPED_ARCH_VERSION = "lumen.retro_looped.v1"
DEFAULT_MANIFEST_NAME = "lumen_export_manifest.json"
DEFAULT_ADAPTER_FILENAME = "lumen_adapters.pt"
DEFAULT_CONFIG_FILENAME = "lumen_config.json"

EXPORT_MODES: tuple[str, ...] = ("standard_gguf", "coconut", "ggml_looped")
STANDARD_QUANTS: tuple[str, ...] = (
    "Q8_0",
    "Q6_K",
    "Q5_K_M",
    "Q4_K_M",
    "Q4_K_M_sens_Q6K",
)

# Canonical GGUF metadata keys consumed by llama.cpp patch (see GGML_LOOPED_PATCH_SPEC.md).
GGUF_KEY_ARCH_VERSION = "lumen.arch_version"
GGUF_KEY_NUM_LAYERS = "lumen.num_layers"
GGUF_KEY_PRELUDE_END = "lumen.prelude_end"
GGUF_KEY_CORE_END = "lumen.core_end"
GGUF_KEY_MAX_LOOPS = "lumen.max_loops"
GGUF_KEY_D_MODEL = "lumen.d_model"
GGUF_KEY_LORA_R = "lumen.lora_r"
GGUF_KEY_LORA_ALPHA = "lumen.lora_alpha"
GGUF_KEY_SLOT_COUNT = "lumen.slot_count"
GGUF_KEY_SLOT_DIM = "lumen.slot_dim"
GGUF_KEY_SLOT_NUM_HEADS = "lumen.slot_num_heads"
GGUF_KEY_DIFF_NUM_HEADS = "lumen.diff_num_heads"
GGUF_KEY_DIFF_LAMBDA_INIT = "lumen.diff_lambda_init"
GGUF_KEY_MTP_STEPS = "lumen.mtp_steps"
GGUF_KEY_HALT_THRESHOLD = "lumen.halt_threshold"
GGUF_KEY_HALTING_PRIOR_P = "lumen.halting_prior_p"
GGUF_KEY_ALPHA_R = "lumen.alpha_r"
GGUF_KEY_STEP_EMBEDDINGS = "lumen.step_embeddings"
GGUF_KEY_LORA_TENSOR_MAP = "lumen.lora_tensor_map"
GGUF_KEY_TENSOR_MANIFEST = "lumen.tensor_manifest"
GGUF_KEY_ENABLE_COCONUT = "lumen.enable_coconut"
GGUF_KEY_USE_LOOP_LORA = "lumen.use_loop_lora"
GGUF_KEY_USE_STATE_SLOTS = "lumen.use_state_slots"
GGUF_KEY_USE_DIFF_ATTN = "lumen.use_diff_attn"
GGUF_KEY_USE_MTP = "lumen.use_mtp"
GGUF_KEY_TIE_MTP_LM_HEAD = "lumen.tie_mtp_lm_head"

REQUIRED_GGUF_LOOPED_KEYS: tuple[str, ...] = (
    GGUF_KEY_ARCH_VERSION,
    GGUF_KEY_NUM_LAYERS,
    GGUF_KEY_PRELUDE_END,
    GGUF_KEY_CORE_END,
    GGUF_KEY_MAX_LOOPS,
    GGUF_KEY_D_MODEL,
    GGUF_KEY_LORA_R,
    GGUF_KEY_SLOT_COUNT,
    GGUF_KEY_SLOT_DIM,
    GGUF_KEY_MTP_STEPS,
    GGUF_KEY_HALT_THRESHOLD,
    GGUF_KEY_ALPHA_R,
    GGUF_KEY_STEP_EMBEDDINGS,
    GGUF_KEY_LORA_TENSOR_MAP,
    GGUF_KEY_TENSOR_MANIFEST,
)

# Secret-scanning rules (defense-in-depth: manifests must stay strictly secret-free).
_SECRET_KEY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(^|[_\-.])secret([_\-.]|$)", re.IGNORECASE),
    re.compile(r"(^|[_\-.])(api_?key|access_?key|private_?key|secret_?key)([_\-.]|$)", re.IGNORECASE),
    re.compile(r"(^|[_\-.])(pass(word|wd)|bearer|authorization)([_\-.]|$)", re.IGNORECASE),
    re.compile(r"(^|[_\-.])(auth|access|refresh|hf|s3|aws|oauth|session)_?token([_\-.]|$)", re.IGNORECASE),
    re.compile(r"(^|[_\-.])(cred|creds|credential|credentials)([_\-.]|$)", re.IGNORECASE),
    re.compile(r"ovh[0-9a-z_]*s3_creds", re.IGNORECASE),
    re.compile(r"(^|[_\-.])ssh_?key([_\-.]|$)", re.IGNORECASE),
    re.compile(r"(^|[_\-.])aws_?secret", re.IGNORECASE),
)

_SECRET_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"\bhf_[A-Za-z0-9]{16,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}"),
    re.compile(r"ovh[0-9]*(_read)?_s3_creds\.json", re.IGNORECASE),
    re.compile(r"\bOVH[0-9]*_S3_CREDS(_B64)?\b"),
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
NUM_SLOT_BANDS = 5


@dataclasses.dataclass(frozen=True)
class CoconutConfig:
    """COCONUT latent-step inference config (requires zero C++ patch)."""

    coconut_latent_steps: int = 4
    stop_token_id: int = 2
    latent_start_token_id: int | None = None
    latent_end_token_id: int | None = None
    projection_mode: str = "last_hidden_feedback"
    requires_cpp_patch: bool = False

    def validate(self) -> None:
        if not isinstance(self.coconut_latent_steps, int) or self.coconut_latent_steps < 1:
            raise ValueError(f"coconut_latent_steps must be int >= 1, got {self.coconut_latent_steps!r}")
        if not isinstance(self.stop_token_id, int) or self.stop_token_id < 0:
            raise ValueError(f"stop_token_id must be int >= 0, got {self.stop_token_id!r}")
        if self.latent_start_token_id is not None and self.latent_start_token_id < 0:
            raise ValueError(f"latent_start_token_id must be >= 0, got {self.latent_start_token_id!r}")
        if self.latent_end_token_id is not None and self.latent_end_token_id < 0:
            raise ValueError(f"latent_end_token_id must be >= 0, got {self.latent_end_token_id!r}")
        if self.requires_cpp_patch:
            raise ValueError("COCONUT export mode must have requires_cpp_patch=False")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "coconut_latent_steps": int(self.coconut_latent_steps),
            "stop_token_id": int(self.stop_token_id),
            "latent_start_token_id": self.latent_start_token_id,
            "latent_end_token_id": self.latent_end_token_id,
            "projection_mode": str(self.projection_mode),
            "requires_cpp_patch": False,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CoconutConfig":
        cfg = cls(
            coconut_latent_steps=int(data["coconut_latent_steps"]),
            stop_token_id=int(data["stop_token_id"]),
            latent_start_token_id=(
                None if data.get("latent_start_token_id") is None else int(data["latent_start_token_id"])
            ),
            latent_end_token_id=(
                None if data.get("latent_end_token_id") is None else int(data["latent_end_token_id"])
            ),
            projection_mode=str(data.get("projection_mode", "last_hidden_feedback")),
            requires_cpp_patch=bool(data.get("requires_cpp_patch", False)),
        )
        cfg.validate()
        return cfg


@dataclasses.dataclass(frozen=True)
class RetroLoopedSpec:
    """Contract-matched Retro-Looped configuration (mirrors S1 RetroLoopedConfig 1:1)."""

    num_layers: int = 26
    prelude_end: int = 6
    core_end: int = 20
    max_loops: int = 4
    d_model: int = 3072
    lora_r: int = 16
    slot_count: int = 32
    slot_dim: int = 32
    mtp_steps: int = 3
    halt_threshold: float = 0.85

    # Extended fields aligned with arch_retro_looped.RetroLoopedConfig.
    lora_alpha: float = 16.0
    slot_num_heads: int = 8
    diff_num_heads: int = 8
    diff_lambda_init: float = 0.2
    halting_prior_p: float = 0.5
    alpha_init: float = 0.5
    use_loop_lora: bool = True
    use_state_slots: bool = True
    use_diff_attn: bool = True
    diff_attn_version: int = 1
    use_uploop_gates: bool = False
    use_mtp: bool = True
    tie_mtp_lm_head: bool = True
    enable_coconut: bool = False

    def validate(self) -> None:
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if not (0 <= self.prelude_end < self.core_end <= self.num_layers):
            raise ValueError(
                f"Invalid layer partition: num_layers={self.num_layers}, "
                f"prelude_end={self.prelude_end}, core_end={self.core_end}"
            )
        if not isinstance(self.max_loops, int) or self.max_loops < 1:
            raise ValueError(f"max_loops must be int >= 1, got {self.max_loops!r}")
        if self.d_model < 2 or self.lora_r < 0:
            raise ValueError(f"Invalid d_model={self.d_model} or lora_r={self.lora_r}")
        if self.slot_count < 0 or self.slot_dim < 0:
            raise ValueError(f"Invalid slot_count={self.slot_count} or slot_dim={self.slot_dim}")
        if self.slot_num_heads < 1 or self.diff_num_heads < 1:
            raise ValueError(
                f"Invalid slot_num_heads={self.slot_num_heads} or diff_num_heads={self.diff_num_heads}"
            )
        if self.use_diff_attn:
            if self.d_model % self.diff_num_heads != 0:
                raise ValueError(
                    f"d_model ({self.d_model}) must be divisible by diff_num_heads ({self.diff_num_heads})"
                )
            diff_head_dim = self.d_model // self.diff_num_heads
            if diff_head_dim < 2 or diff_head_dim % 2 != 0:
                raise ValueError(
                    f"DifferentialAttention requires even head_dim >= 2, got {diff_head_dim}"
                )
        if self.diff_attn_version not in (1, 2):
            raise ValueError(f"diff_attn_version must be 1 or 2, got {self.diff_attn_version!r}")
        if self.mtp_steps < 0:
            raise ValueError(f"Invalid mtp_steps={self.mtp_steps}")
        if not (math.isfinite(self.halt_threshold) and 0.0 < self.halt_threshold <= 1.0):
            raise ValueError(f"halt_threshold must be in (0, 1], got {self.halt_threshold!r}")
        if not (math.isfinite(self.halting_prior_p) and 0.0 < self.halting_prior_p < 1.0):
            raise ValueError(f"halting_prior_p must be in (0, 1), got {self.halting_prior_p!r}")
        if not math.isfinite(self.alpha_init):
            raise ValueError(f"alpha_init must be finite, got {self.alpha_init!r}")


_SPEC_FIELD_NAMES: tuple[str, ...] = tuple(f.name for f in dataclasses.fields(RetroLoopedSpec))


def _extract_retro_spec(cfg: Any | None) -> RetroLoopedSpec:
    """Accepts S1 RetroLoopedConfig dataclass, dict, or None (defaults)."""
    if cfg is None:
        spec = RetroLoopedSpec()
        spec.validate()
        return spec
    if isinstance(cfg, RetroLoopedSpec):
        cfg.validate()
        return cfg
    if dataclasses.is_dataclass(cfg) and not isinstance(cfg, type):
        raw: Mapping[str, Any] = dataclasses.asdict(cfg)
    elif isinstance(cfg, Mapping):
        raw = cfg
    else:
        raw = {name: getattr(cfg, name) for name in _SPEC_FIELD_NAMES if hasattr(cfg, name)}

    d_model = int(raw.get("d_model", 3072))
    default_heads = 8 if d_model % 16 == 0 else (4 if d_model % 8 == 0 else (2 if d_model % 4 == 0 else 1))
    slot_heads = int(raw.get("slot_num_heads", default_heads))
    diff_heads = int(raw.get("diff_num_heads", default_heads))
    coconut_steps = int(raw.get("coconut_latent_steps", 0))
    enable_coconut = bool(raw.get("enable_coconut", False)) or (coconut_steps > 0)

    spec = RetroLoopedSpec(
        num_layers=int(raw.get("num_layers", 26)),
        prelude_end=int(raw.get("prelude_end", 6)),
        core_end=int(raw.get("core_end", 20)),
        max_loops=int(raw.get("max_loops", 4)),
        d_model=d_model,
        lora_r=int(raw.get("lora_r", 16)),
        slot_count=int(raw.get("slot_count", 32)),
        slot_dim=int(raw.get("slot_dim", 32)),
        mtp_steps=int(raw.get("mtp_steps", 3)),
        halt_threshold=float(raw.get("halt_threshold", 0.85)),
        lora_alpha=float(raw.get("lora_alpha", 16.0)),
        slot_num_heads=slot_heads,
        diff_num_heads=diff_heads,
        diff_lambda_init=float(raw.get("diff_lambda_init", 0.2)),
        halting_prior_p=float(raw.get("halting_prior_p", 0.5)),
        alpha_init=float(raw.get("alpha_init", 0.5)),
        use_loop_lora=bool(raw.get("use_loop_lora", True)),
        use_state_slots=bool(raw.get("use_state_slots", True)),
        use_diff_attn=bool(raw.get("use_diff_attn", True)),
        diff_attn_version=int(raw.get("diff_attn_version", 1)),
        use_uploop_gates=bool(raw.get("use_uploop_gates", False)),
        use_mtp=bool(raw.get("use_mtp", True)),
        tie_mtp_lm_head=bool(raw.get("tie_mtp_lm_head", True)),
        enable_coconut=enable_coconut,
    )
    spec.validate()
    return spec


# ---------------------------------------------------------------------------
# Secret-safety checks
# ---------------------------------------------------------------------------


def find_secret_leaks(obj: Any, *, _path: str = "$") -> list[str]:
    """Return a list of JSON paths containing suspected secret keys or values."""
    hits: list[str] = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            k_str = str(k)
            child_path = f"{_path}.{k_str}"
            for pat in _SECRET_KEY_PATTERNS:
                if pat.search(k_str):
                    hits.append(f"secret_key:{child_path}")
                    break
            hits.extend(find_secret_leaks(v, _path=child_path))
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            hits.extend(find_secret_leaks(item, _path=f"{_path}[{i}]"))
    elif isinstance(obj, str):
        for pat in _SECRET_VALUE_PATTERNS:
            if pat.search(obj):
                hits.append(f"secret_value:{_path}")
                break
    return hits


def assert_no_secrets_in_manifest(manifest: Mapping[str, Any]) -> None:
    """Raise ValueError if any suspected secret key or value appears in manifest."""
    hits = find_secret_leaks(manifest)
    if hits:
        raise ValueError(f"Secret leak detected in export manifest: {', '.join(hits[:8])}")


# ---------------------------------------------------------------------------
# SHA-256 helpers for standard_gguf mode
# ---------------------------------------------------------------------------


def compute_file_sha256(path: str | pathlib.Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Stream-compute lowercase hex SHA-256 digest of a file."""
    p = pathlib.Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def parse_sha256_sidecar(sidecar_path: str | pathlib.Path) -> str:
    """Parse a sha256sum sidecar file (``<hex>  <filename>`` or raw ``<hex>``)."""
    text = pathlib.Path(sidecar_path).read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Empty SHA-256 sidecar: {sidecar_path}")
    first = text.splitlines()[0].strip().split()[0].lower()
    if not _SHA256_RE.match(first):
        raise ValueError(f"Invalid SHA-256 digest in {sidecar_path}: {first!r}")
    return first


def write_sha256_sidecar(
    file_path: str | pathlib.Path,
    sidecar_path: str | pathlib.Path | None = None,
) -> tuple[pathlib.Path, str]:
    """Compute SHA-256 of ``file_path`` and write standard ``sha256sum`` sidecar."""
    fp = pathlib.Path(file_path)
    digest = compute_file_sha256(fp)
    sp = pathlib.Path(sidecar_path) if sidecar_path is not None else fp.with_name(f"{fp.name}.sha256")
    sp.write_text(f"{digest}  {fp.name}\n", encoding="utf-8")
    return sp, digest


def verify_quant_sha256(
    models_dir: str | pathlib.Path,
    model_prefix: str,
    *,
    quants: Sequence[str] = STANDARD_QUANTS,
    expected_hashes: Mapping[str, str] | None = None,
    require_all: bool = True,
) -> dict[str, Any]:
    """Verify GGUF quant files against sidecars and/or an explicit hash map.

    Returns a structured verification report containing per-quant ``ok``,
    ``sha256``, ``expected_sha256``, ``size_bytes``, and ``reason``.
    """
    base = pathlib.Path(models_dir)
    results: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    mismatched: list[str] = []

    for q in quants:
        filename = f"{model_prefix}-{q}.gguf"
        fp = base / filename
        sidecar = base / f"{filename}.sha256"
        if not fp.is_file():
            missing.append(q)
            results[q] = {
                "filename": filename,
                "exists": False,
                "ok": False,
                "sha256": None,
                "expected_sha256": None,
                "size_bytes": 0,
                "reason": "missing_file",
            }
            continue

        actual = compute_file_sha256(fp)
        size_bytes = fp.stat().st_size
        expected: str | None = None
        source = "none"
        if expected_hashes and q in expected_hashes:
            expected = str(expected_hashes[q]).strip().lower()
            source = "expected_hashes"
        elif sidecar.is_file():
            expected = parse_sha256_sidecar(sidecar)
            source = "sidecar"

        if expected is None:
            ok = not require_all
            reason = "missing_sidecar" if require_all else "computed_only"
            if require_all:
                mismatched.append(q)
        elif not _SHA256_RE.match(expected):
            ok = False
            reason = "invalid_expected_digest"
            mismatched.append(q)
        elif actual != expected:
            ok = False
            reason = "sha256_mismatch"
            mismatched.append(q)
        else:
            ok = True
            reason = "ok"

        results[q] = {
            "filename": filename,
            "exists": True,
            "ok": ok,
            "sha256": actual,
            "expected_sha256": expected,
            "expected_source": source,
            "size_bytes": size_bytes,
            "reason": reason,
        }

    overall_ok = (not mismatched) and (not missing if require_all else True)
    return {
        "model_prefix": model_prefix,
        "quants_checked": list(quants),
        "all_ok": overall_ok,
        "missing": missing,
        "mismatched": mismatched,
        "results": results,
    }


# ---------------------------------------------------------------------------
# Real LUMEN checkpoint inspection (lazy `import torch` inside helper ONLY!)
# ---------------------------------------------------------------------------


def _pytorch_to_gguf_tensor_name(pt_name: str) -> str:
    """Map a PyTorch `RetroLoopedWrapper` parameter key to its canonical GGUF `lumen.*` name."""
    static_map = {
        "inject_norm.weight": "lumen.inject_norm.weight",
        "alpha_r": "lumen.alpha_r",
        "step_embeddings": "lumen.step_embed.weight",
        "loop_lora.lora_A": "lumen.loop_lora.lora_a",
        "loop_lora.lora_B": "lumen.loop_lora.lora_b",
        "slot_cross_attn.projector.in_proj.weight": "lumen.slot_xattn.proj.in.weight",
        "slot_cross_attn.projector.in_proj.bias": "lumen.slot_xattn.proj.in.bias",
        "slot_cross_attn.projector.out_proj.weight": "lumen.slot_xattn.proj.out.weight",
        "slot_cross_attn.projector.out_proj.bias": "lumen.slot_xattn.proj.out.bias",
        "slot_cross_attn.projector.band_embed.weight": "lumen.slot_xattn.proj.band_embed.weight",
        "slot_cross_attn.projector.slot_pos_embed.weight": "lumen.slot_xattn.proj.slot_pos_embed.weight",
        "slot_cross_attn.projector.norm.weight": "lumen.slot_xattn.proj.norm.weight",
        "slot_cross_attn.projector.band_ids": "lumen.slot_xattn.proj.band_ids",
        "slot_cross_attn.projector.slot_positions": "lumen.slot_xattn.proj.slot_positions",
        "slot_cross_attn.q_norm.weight": "lumen.slot_xattn.q_norm.weight",
        "slot_cross_attn.kv_norm.weight": "lumen.slot_xattn.kv_norm.weight",
        "slot_cross_attn.q_proj.weight": "lumen.slot_xattn.q_proj.weight",
        "slot_cross_attn.k_proj.weight": "lumen.slot_xattn.k_proj.weight",
        "slot_cross_attn.v_proj.weight": "lumen.slot_xattn.v_proj.weight",
        "slot_cross_attn.o_proj.weight": "lumen.slot_xattn.o_proj.weight",
        "slot_cross_attn.gamma": "lumen.slot_xattn.gamma",
        "diff_norm.weight": "lumen.diff_attn.norm.weight",
        "diff_attn.q_proj.weight": "lumen.diff_attn.q_proj.weight",
        "diff_attn.k_proj.weight": "lumen.diff_attn.k_proj.weight",
        "diff_attn.v_proj.weight": "lumen.diff_attn.v_proj.weight",
        "diff_attn.o_proj.weight": "lumen.diff_attn.o_proj.weight",
        "diff_attn.lambda_q1": "lumen.diff_attn.lambda_q1",
        "diff_attn.lambda_k1": "lumen.diff_attn.lambda_k1",
        "diff_attn.lambda_q2": "lumen.diff_attn.lambda_q2",
        "diff_attn.lambda_k2": "lumen.diff_attn.lambda_k2",
        "diff_attn.head_norm.weight": "lumen.diff_attn.head_norm.weight",
        "diff_attn.lambda_proj.weight": "lumen.diff_attn.lambda_proj.weight",
        "diff_attn.lambda_proj.bias": "lumen.diff_attn.lambda_proj.bias",
        "uploop_gates": "lumen.uploop.gates",
        "diff_gamma": "lumen.diff_attn.gamma",
        "halting_gate.norm.weight": "lumen.halt.norm.weight",
        "halting_gate.proj.weight": "lumen.halt.proj.weight",
        "halting_gate.proj.bias": "lumen.halt.proj.bias",
        "coconut_adapter.norm.weight": "lumen.coconut.norm.weight",
        "coconut_adapter.fc1.weight": "lumen.coconut.fc1.weight",
        "coconut_adapter.fc2.weight": "lumen.coconut.fc2.weight",
        "mtp_head.shared_lm_head.weight": "lumen.mtp.shared_lm_head.weight",
    }
    if pt_name in static_map:
        return static_map[pt_name]
    m_mtp = re.match(r"^mtp_head\.blocks\.(\d+)\.(norm|fc1|fc2|out_norm)\.weight$", pt_name)
    if m_mtp:
        return f"lumen.mtp.{m_mtp.group(1)}.{m_mtp.group(2)}.weight"
    m_sep = re.match(r"^mtp_head\.separate_lm_heads\.(\d+)\.weight$", pt_name)
    if m_sep:
        return f"lumen.mtp.{m_sep.group(1)}.lm_head.weight"
    return f"lumen.raw.{pt_name}"


def _torch_dtype_to_ggml(dtype_obj: Any) -> str:
    s = str(dtype_obj).replace("torch.", "").lower()
    mapping = {
        "float32": "F32",
        "float16": "F16",
        "bfloat16": "BF16",
        "float64": "F64",
        "int64": "I64",
        "int32": "I32",
        "int16": "I16",
        "int8": "I8",
        "uint8": "U8",
        "bool": "BOOL",
    }
    return mapping.get(s, s.upper())


def resolve_lumen_checkpoint_path(
    lumen_checkpoint: str | pathlib.Path | None = None,
    model_dir: str | pathlib.Path | None = None,
) -> tuple[pathlib.Path | None, pathlib.Path | None]:
    """Locate `(adapters_pt_path, config_json_path)` from explicit arg or `<model-dir>/lumen_adapters.pt`."""
    candidates: list[pathlib.Path] = []
    if lumen_checkpoint is not None:
        candidates.append(pathlib.Path(lumen_checkpoint))
    elif model_dir is not None:
        md = pathlib.Path(model_dir)
        if md.is_dir() and (md / DEFAULT_ADAPTER_FILENAME).is_file():
            candidates.append(md / DEFAULT_ADAPTER_FILENAME)

    if not candidates:
        return None, None

    target = candidates[0]
    if target.is_dir():
        pt_path = target / DEFAULT_ADAPTER_FILENAME
        cfg_path = target / DEFAULT_CONFIG_FILENAME
        if not pt_path.is_file():
            raise FileNotFoundError(
                f"Expected {DEFAULT_ADAPTER_FILENAME} inside checkpoint directory {target}"
            )
        return pt_path, (cfg_path if cfg_path.is_file() else None)

    if not target.is_file():
        raise FileNotFoundError(f"LUMEN checkpoint not found: {target}")
    sibling_cfg = target.parent / DEFAULT_CONFIG_FILENAME
    return target, (sibling_cfg if sibling_cfg.is_file() else None)


def inspect_lumen_checkpoint(
    checkpoint_path: str | pathlib.Path,
) -> dict[str, Any]:
    """Read real LUMEN adapter weights/shapes/alpha_r/SHA256 digests via lazy `import torch`."""
    pt_path, cfg_path = resolve_lumen_checkpoint_path(checkpoint_path)
    assert pt_path is not None

    import torch  # Strictly lazy import so Phase 1 / pure manifest mode runs without torch!

    try:
        raw_obj = torch.load(str(pt_path), map_location="cpu", weights_only=True)
    except Exception:
        raw_obj = torch.load(str(pt_path), map_location="cpu", weights_only=False)

    cfg_dict: dict[str, Any] | None = None
    if cfg_path is not None and cfg_path.is_file():
        loaded_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(loaded_cfg, dict):
            cfg_dict = loaded_cfg

    if isinstance(raw_obj, Mapping):
        if "config" in raw_obj and isinstance(raw_obj["config"], Mapping) and cfg_dict is None:
            cfg_dict = dict(raw_obj["config"])
        if "state_dict" in raw_obj and isinstance(raw_obj["state_dict"], Mapping):
            state_dict = raw_obj["state_dict"]
        elif "lumen_state_dict" in raw_obj and isinstance(raw_obj["lumen_state_dict"], Mapping):
            state_dict = raw_obj["lumen_state_dict"]
        else:
            state_dict = raw_obj
    else:
        raise ValueError(f"Unsupported checkpoint payload type in {pt_path}: {type(raw_obj).__name__}")

    def _tensor_sha256(t: Any) -> str:
        t_cpu = t.detach().cpu().contiguous().clone()
        nbytes = int(t_cpu.numel()) * int(t_cpu.element_size())
        raw_bytes = bytes(t_cpu.untyped_storage())[:nbytes]
        return hashlib.sha256(raw_bytes).hexdigest()

    tensors_info: dict[str, dict[str, Any]] = {}
    alpha_r_raw: list[float] | None = None
    step_emb_info: dict[str, Any] | None = None
    lora_a_info: dict[str, Any] | None = None
    lora_b_info: dict[str, Any] | None = None

    for k in sorted(state_dict.keys()):
        v = state_dict[k]
        if not isinstance(v, torch.Tensor):
            continue
        pt_name = str(k)
        # Skip backbone.* weights if caller saved full RetroLoopedWrapper.state_dict().
        if pt_name.startswith("backbone."):
            continue

        gguf_name = _pytorch_to_gguf_tensor_name(pt_name)
        t_for_export = v
        # Squeeze step_embeddings [max_loops, 1, 1, d_model] -> [max_loops, d_model] for GGUF.
        if pt_name == "step_embeddings" and v.ndim == 4 and v.shape[1] == 1 and v.shape[2] == 1:
            t_for_export = v.squeeze(1).squeeze(1)

        if pt_name == "alpha_r":
            alpha_r_raw = [float(x) for x in v.detach().cpu().to(torch.float32).flatten().tolist()]

        # Empty 0-element tensors (e.g. alpha_r with shape [0] when max_loops == 1) are invalid
        # in GGML/GGUF and must be omitted from the tensor manifest.
        if int(t_for_export.numel()) == 0:
            continue

        shape = [int(d) for d in t_for_export.shape]
        dtype_str = _torch_dtype_to_ggml(t_for_export.dtype)
        digest = _tensor_sha256(t_for_export)
        entry = {
            "gguf_name": gguf_name,
            "pytorch_name": pt_name,
            "shape": shape,
            "dtype": dtype_str,
            "numel": int(t_for_export.numel()),
            "sha256": digest,
        }
        tensors_info[gguf_name] = entry

        if pt_name == "step_embeddings":
            step_emb_info = {
                "tensor_name": "lumen.step_embed.weight",
                "shape": shape,
                "dtype": dtype_str,
                "init": "trained",
                "digest_sha256": digest,
            }
        elif pt_name == "loop_lora.lora_A":
            lora_a_info = entry
        elif pt_name == "loop_lora.lora_B":
            lora_b_info = entry

    return {
        "checkpoint_file": pt_path.name,
        "checkpoint_sha256": compute_file_sha256(pt_path),
        "config_file": cfg_path.name if cfg_path is not None else None,
        "config": cfg_dict,
        "tensor_count": len(tensors_info),
        "tensors": dict(sorted(tensors_info.items())),
        "alpha_r_raw": alpha_r_raw,
        "step_embeddings": step_emb_info,
        "lora_a": lora_a_info,
        "lora_b": lora_b_info,
    }


# ---------------------------------------------------------------------------
# ggml_looped serialization & round-trip validation
# ---------------------------------------------------------------------------


def default_alpha_r(max_loops: int, alpha_init: float = 0.5) -> list[float]:
    """Effective per-loop input-injection scalars: `r=0` is fixed `0.0`, `r>=1` is `alpha_init`."""
    if max_loops < 1:
        raise ValueError(f"max_loops must be >= 1, got {max_loops}")
    return [0.0] + [round(float(alpha_init), 8) for _ in range(max_loops - 1)]


def default_step_embeddings(max_loops: int, d_model: int) -> dict[str, Any]:
    """Deterministic descriptor for `[max_loops, d_model]` loop-step embeddings."""
    return {
        "tensor_name": "lumen.step_embed.weight",
        "shape": [max_loops, d_model],
        "dtype": "F32",
        "init": "zeros_step0_invariant",
        "digest_sha256": hashlib.sha256(
            f"step_embed:{max_loops}x{d_model}:zeros".encode("utf-8")
        ).hexdigest(),
    }


def build_default_lora_tensor_map(
    spec: RetroLoopedSpec,
    *,
    lora_a_info: Mapping[str, Any] | None = None,
    lora_b_info: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Deterministic post-core `LoopLoRA` tensor map (2 tensors total: `lora_A` & `lora_B`)."""
    if spec.lora_r == 0 or not spec.use_loop_lora:
        return {}
    entry: dict[str, Any] = {
        "placement": "post_core",
        "after_layer": spec.core_end - 1,
        "max_loops": spec.max_loops,
        "rank": spec.lora_r,
        "alpha": round(float(spec.lora_alpha), 8),
        "scaling": round(float(spec.lora_alpha) / float(spec.lora_r), 8),
        "lora_a": "lumen.loop_lora.lora_a",
        "lora_a_source": "loop_lora.lora_A",
        "lora_a_shape": list(lora_a_info["shape"]) if lora_a_info is not None else [spec.max_loops, spec.lora_r, spec.d_model],
        "lora_b": "lumen.loop_lora.lora_b",
        "lora_b_source": "loop_lora.lora_B",
        "lora_b_shape": list(lora_b_info["shape"]) if lora_b_info is not None else [spec.max_loops, spec.d_model, spec.lora_r],
        "dtype": str(lora_a_info["dtype"]) if lora_a_info is not None else "F16",
        "num_tensors": 2,
    }
    if lora_a_info is not None and "sha256" in lora_a_info:
        entry["lora_a_sha256"] = str(lora_a_info["sha256"])
    if lora_b_info is not None and "sha256" in lora_b_info:
        entry["lora_b_sha256"] = str(lora_b_info["sha256"])
    return {"post_core": entry}


def build_default_lumen_tensor_manifest(
    spec: RetroLoopedSpec,
    *,
    real_tensors: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build canonical GGUF tensor manifest matching `arch_retro_looped.py` / `GGML_LOOPED_PATCH_SPEC.md`."""
    d = spec.d_model
    expected: list[tuple[str, str, list[int], str, str]] = [
        ("lumen.inject_norm.weight", "inject_norm.weight", [d], "F32", "core_entry_r_ge_1"),
        ("lumen.step_embed.weight", "step_embeddings", [spec.max_loops, d], "F32", "core_entry_all_r"),
    ]
    # Omit empty [0] lumen.alpha_r tensor when max_loops == 1 (invalid in GGML/GGUF);
    # GGUF metadata key lumen.alpha_r still stores [0.0].
    if spec.max_loops > 1:
        expected.append(
            ("lumen.alpha_r", "alpha_r", [spec.max_loops - 1], "F32", "core_entry_r_ge_1")
        )
    if spec.use_loop_lora and spec.lora_r > 0:
        expected.extend([
            ("lumen.loop_lora.lora_a", "loop_lora.lora_A", [spec.max_loops, spec.lora_r, d], "F16", "post_core"),
            ("lumen.loop_lora.lora_b", "loop_lora.lora_B", [spec.max_loops, d, spec.lora_r], "F16", "post_core"),
        ])
    if spec.use_state_slots and spec.slot_count > 0:
        expected.extend([
            ("lumen.slot_xattn.proj.in.weight", "slot_cross_attn.projector.in_proj.weight", [d, spec.slot_dim], "F16", "slot_projector"),
            ("lumen.slot_xattn.proj.in.bias", "slot_cross_attn.projector.in_proj.bias", [d], "F32", "slot_projector"),
            ("lumen.slot_xattn.proj.out.weight", "slot_cross_attn.projector.out_proj.weight", [d, d], "F16", "slot_projector"),
            ("lumen.slot_xattn.proj.out.bias", "slot_cross_attn.projector.out_proj.bias", [d], "F32", "slot_projector"),
            ("lumen.slot_xattn.proj.band_embed.weight", "slot_cross_attn.projector.band_embed.weight", [NUM_SLOT_BANDS, d], "F16", "slot_projector"),
            ("lumen.slot_xattn.proj.slot_pos_embed.weight", "slot_cross_attn.projector.slot_pos_embed.weight", [spec.slot_count, d], "F16", "slot_projector"),
            ("lumen.slot_xattn.proj.norm.weight", "slot_cross_attn.projector.norm.weight", [d], "F32", "slot_projector"),
            ("lumen.slot_xattn.proj.band_ids", "slot_cross_attn.projector.band_ids", [spec.slot_count], "I64", "slot_projector"),
            ("lumen.slot_xattn.proj.slot_positions", "slot_cross_attn.projector.slot_positions", [spec.slot_count], "I64", "slot_projector"),
            ("lumen.slot_xattn.q_norm.weight", "slot_cross_attn.q_norm.weight", [d], "F32", "core_loop"),
            ("lumen.slot_xattn.kv_norm.weight", "slot_cross_attn.kv_norm.weight", [d], "F32", "core_loop"),
            ("lumen.slot_xattn.q_proj.weight", "slot_cross_attn.q_proj.weight", [d, d], "F16", "core_loop"),
            ("lumen.slot_xattn.k_proj.weight", "slot_cross_attn.k_proj.weight", [d, d], "F16", "core_loop"),
            ("lumen.slot_xattn.v_proj.weight", "slot_cross_attn.v_proj.weight", [d, d], "F16", "core_loop"),
            ("lumen.slot_xattn.o_proj.weight", "slot_cross_attn.o_proj.weight", [d, d], "F16", "core_loop"),
            ("lumen.slot_xattn.gamma", "slot_cross_attn.gamma", [1], "F32", "core_loop"),
        ])
    if spec.use_uploop_gates and spec.max_loops > 1:
        expected.append(("lumen.uploop.gates", "uploop_gates", [spec.max_loops - 1, d], "F32", "core_loop"))
    if spec.use_diff_attn:
        head_dim = d // spec.diff_num_heads
        sub_head_dim = head_dim // 2
        expected.extend([
            ("lumen.diff_attn.norm.weight", "diff_norm.weight", [d], "F32", "core_loop"),
            ("lumen.diff_attn.q_proj.weight", "diff_attn.q_proj.weight", [d, d], "F16", "core_loop"),
            ("lumen.diff_attn.k_proj.weight", "diff_attn.k_proj.weight", [d, d], "F16", "core_loop"),
            ("lumen.diff_attn.v_proj.weight", "diff_attn.v_proj.weight", [d, d], "F16", "core_loop"),
            ("lumen.diff_attn.o_proj.weight", "diff_attn.o_proj.weight", [d, d], "F16", "core_loop"),
        ])
        if spec.diff_attn_version == 2:
            expected.extend([
                ("lumen.diff_attn.lambda_proj.weight", "diff_attn.lambda_proj.weight", [spec.diff_num_heads, d], "F32", "core_loop"),
                ("lumen.diff_attn.lambda_proj.bias", "diff_attn.lambda_proj.bias", [spec.diff_num_heads], "F32", "core_loop"),
            ])
        else:
            expected.extend([
                ("lumen.diff_attn.lambda_q1", "diff_attn.lambda_q1", [sub_head_dim], "F32", "core_loop"),
                ("lumen.diff_attn.lambda_k1", "diff_attn.lambda_k1", [sub_head_dim], "F32", "core_loop"),
                ("lumen.diff_attn.lambda_q2", "diff_attn.lambda_q2", [sub_head_dim], "F32", "core_loop"),
                ("lumen.diff_attn.lambda_k2", "diff_attn.lambda_k2", [sub_head_dim], "F32", "core_loop"),
                ("lumen.diff_attn.head_norm.weight", "diff_attn.head_norm.weight", [head_dim], "F32", "core_loop"),
            ])
        expected.append(("lumen.diff_attn.gamma", "diff_gamma", [1], "F32", "core_loop"))
    expected.extend([
        ("lumen.halt.norm.weight", "halting_gate.norm.weight", [d], "F32", "post_loops"),
        ("lumen.halt.proj.weight", "halting_gate.proj.weight", [1, d], "F32", "post_loops"),
        ("lumen.halt.proj.bias", "halting_gate.proj.bias", [1], "F32", "post_loops"),
    ])
    if spec.use_mtp and spec.mtp_steps > 0:
        for k in range(spec.mtp_steps):
            expected.extend([
                (f"lumen.mtp.{k}.norm.weight", f"mtp_head.blocks.{k}.norm.weight", [d], "F32", "post_coda"),
                (f"lumen.mtp.{k}.fc1.weight", f"mtp_head.blocks.{k}.fc1.weight", [d, d], "F16", "post_coda"),
                (f"lumen.mtp.{k}.fc2.weight", f"mtp_head.blocks.{k}.fc2.weight", [d, d], "F16", "post_coda"),
                (f"lumen.mtp.{k}.out_norm.weight", f"mtp_head.blocks.{k}.out_norm.weight", [d], "F32", "post_coda"),
            ])
    if spec.enable_coconut:
        expected.extend([
            ("lumen.coconut.norm.weight", "coconut_adapter.norm.weight", [d], "F32", "coconut"),
            ("lumen.coconut.fc1.weight", "coconut_adapter.fc1.weight", [d, d], "F16", "coconut"),
            ("lumen.coconut.fc2.weight", "coconut_adapter.fc2.weight", [d, d], "F16", "coconut"),
        ])

    manifest_map: dict[str, dict[str, Any]] = {}
    for gguf_name, pt_name, shape, dtype_str, stage in expected:
        real = real_tensors.get(gguf_name) if real_tensors else None
        if real is not None:
            manifest_map[gguf_name] = {
                "pytorch_name": str(real.get("pytorch_name", pt_name)),
                "shape": [int(x) for x in real["shape"]],
                "dtype": str(real["dtype"]),
                "stage": stage,
                "sha256": str(real["sha256"]),
                "source": "checkpoint",
            }
        else:
            manifest_map[gguf_name] = {
                "pytorch_name": pt_name,
                "shape": shape,
                "dtype": dtype_str,
                "stage": stage,
                "source": "spec_default",
            }

    # Include any untied MTP head tensors present in real checkpoints (vocab_size comes from checkpoint).
    if real_tensors:
        for gguf_name in sorted(real_tensors.keys()):
            if gguf_name in manifest_map:
                continue
            if gguf_name == "lumen.mtp.shared_lm_head.weight" or re.match(
                r"^lumen\.mtp\.\d+\.lm_head\.weight$", gguf_name
            ):
                real = real_tensors[gguf_name]
                manifest_map[gguf_name] = {
                    "pytorch_name": str(real["pytorch_name"]),
                    "shape": [int(x) for x in real["shape"]],
                    "dtype": str(real["dtype"]),
                    "stage": "post_coda",
                    "sha256": str(real["sha256"]),
                    "source": "checkpoint",
                }
    return dict(sorted(manifest_map.items()))


def _canonical_alpha_r(
    alpha_r: Sequence[float] | None,
    max_loops: int,
    *,
    alpha_init: float = 0.5,
) -> list[float]:
    if alpha_r is None:
        return default_alpha_r(max_loops, alpha_init=alpha_init)
    vals = [float(x) for x in alpha_r]
    if len(vals) == max_loops - 1:
        # Parameterized active loops r >= 1; prepend fixed 0.0 for r == 0.
        vals = [0.0] + vals
    elif len(vals) != max_loops:
        raise ValueError(
            f"alpha_r length ({len(vals)}) must equal max_loops ({max_loops}) or max_loops-1 ({max_loops - 1})"
        )
    for i, x in enumerate(vals):
        if not math.isfinite(x):
            raise ValueError(f"alpha_r[{i}] is not finite: {x!r}")
    # Enforce step-0 identity invariant: r == 0 is always 0.0.
    vals[0] = 0.0
    return [round(x, 8) for x in vals]


def _canonical_step_embeddings(
    step_embeddings: Mapping[str, Any] | Sequence[Sequence[float]] | None,
    spec: RetroLoopedSpec,
) -> dict[str, Any]:
    if step_embeddings is None:
        return default_step_embeddings(spec.max_loops, spec.d_model)
    if isinstance(step_embeddings, Mapping):
        shape = [int(d) for d in step_embeddings["shape"]]
        if len(shape) != 2 or shape[0] != spec.max_loops or shape[1] != spec.d_model:
            raise ValueError(
                f"step_embeddings shape {shape} does not match [{spec.max_loops}, {spec.d_model}]"
            )
        digest = str(step_embeddings.get("digest_sha256", "")).lower()
        if not _SHA256_RE.match(digest):
            raise ValueError(f"step_embeddings digest_sha256 invalid: {digest!r}")
        out: dict[str, Any] = {
            "tensor_name": str(step_embeddings.get("tensor_name", "lumen.step_embed.weight")),
            "shape": shape,
            "dtype": str(step_embeddings.get("dtype", "F32")),
            "init": str(step_embeddings.get("init", "trained")),
            "digest_sha256": digest,
        }
        if "values" in step_embeddings:
            rows = [[round(float(v), 8) for v in row] for row in step_embeddings["values"]]
            if len(rows) != spec.max_loops or any(len(r) != spec.d_model for r in rows):
                raise ValueError("step_embeddings values shape mismatch")
            out["values"] = rows
        return out
    rows = [[round(float(v), 8) for v in row] for row in step_embeddings]
    if len(rows) != spec.max_loops or any(len(r) != spec.d_model for r in rows):
        raise ValueError(
            f"step_embeddings matrix shape must be [{spec.max_loops}, {spec.d_model}]"
        )
    for r in rows:
        for v in r:
            if not math.isfinite(v):
                raise ValueError("step_embeddings contains non-finite value")
    encoded = json.dumps(rows, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return {
        "tensor_name": "lumen.step_embed.weight",
        "shape": [spec.max_loops, spec.d_model],
        "dtype": "F32",
        "init": "explicit",
        "digest_sha256": hashlib.sha256(encoded).hexdigest(),
        "values": rows,
    }


def _canonical_lora_map(
    lora_tensor_map: Mapping[str, Mapping[str, Any]] | None,
    spec: RetroLoopedSpec,
) -> dict[str, dict[str, Any]]:
    src = build_default_lora_tensor_map(spec) if lora_tensor_map is None else lora_tensor_map
    out: dict[str, dict[str, Any]] = {}
    for k in sorted(src.keys()):
        entry = src[k]
        placement = str(entry.get("placement", "post_core"))
        rank = int(entry["rank"])
        if rank != spec.lora_r:
            raise ValueError(f"lora_tensor_map[{k!r}] rank={rank} != spec.lora_r={spec.lora_r}")
        if placement == "post_core":
            ml = int(entry.get("max_loops", spec.max_loops))
            if ml != spec.max_loops:
                raise ValueError(
                    f"lora_tensor_map[{k!r}] max_loops={ml} != spec.max_loops={spec.max_loops}"
                )
            a_shape = [int(x) for x in entry.get("lora_a_shape", [spec.max_loops, spec.lora_r, spec.d_model])]
            b_shape = [int(x) for x in entry.get("lora_b_shape", [spec.max_loops, spec.d_model, spec.lora_r])]
            if a_shape != [spec.max_loops, spec.lora_r, spec.d_model]:
                raise ValueError(f"lora_tensor_map[{k!r}] lora_a_shape={a_shape} invalid")
            if b_shape != [spec.max_loops, spec.d_model, spec.lora_r]:
                raise ValueError(f"lora_tensor_map[{k!r}] lora_b_shape={b_shape} invalid")
            norm_entry: dict[str, Any] = {
                "placement": "post_core",
                "after_layer": int(entry.get("after_layer", spec.core_end - 1)),
                "max_loops": ml,
                "rank": rank,
                "alpha": round(float(entry.get("alpha", spec.lora_alpha)), 8),
                "scaling": round(float(entry.get("scaling", spec.lora_alpha / max(1, spec.lora_r))), 8),
                "lora_a": str(entry["lora_a"]),
                "lora_a_source": str(entry.get("lora_a_source", "loop_lora.lora_A")),
                "lora_a_shape": a_shape,
                "lora_b": str(entry["lora_b"]),
                "lora_b_source": str(entry.get("lora_b_source", "loop_lora.lora_B")),
                "lora_b_shape": b_shape,
                "dtype": str(entry.get("dtype", "F16")),
                "num_tensors": int(entry.get("num_tensors", 2)),
            }
            if "lora_a_sha256" in entry:
                norm_entry["lora_a_sha256"] = str(entry["lora_a_sha256"]).lower()
            if "lora_b_sha256" in entry:
                norm_entry["lora_b_sha256"] = str(entry["lora_b_sha256"]).lower()
            out[str(k)] = norm_entry
        else:
            raise ValueError(
                f"Unsupported lora_tensor_map placement {placement!r}; expected 'post_core'"
            )
    return out


def _canonical_tensor_manifest(
    tensor_manifest: Mapping[str, Mapping[str, Any]] | None,
    spec: RetroLoopedSpec,
) -> dict[str, dict[str, Any]]:
    src = build_default_lumen_tensor_manifest(spec) if tensor_manifest is None else tensor_manifest
    out: dict[str, dict[str, Any]] = {}
    for k in sorted(src.keys()):
        entry = src[k]
        shape = [int(x) for x in entry["shape"]]
        if any(dim <= 0 for dim in shape):
            raise ValueError(
                f"Invalid non-positive tensor dimension in tensor_manifest[{k!r}]: shape={shape}"
            )
        rec: dict[str, Any] = {
            "pytorch_name": str(entry["pytorch_name"]),
            "shape": shape,
            "dtype": str(entry["dtype"]),
            "stage": str(entry.get("stage", "core_loop")),
            "source": str(entry.get("source", "spec_default")),
        }
        if "sha256" in entry and entry["sha256"] is not None:
            digest = str(entry["sha256"]).lower()
            if not _SHA256_RE.match(digest):
                raise ValueError(f"Invalid sha256 in tensor_manifest[{k!r}]: {digest!r}")
            rec["sha256"] = digest
        out[str(k)] = rec
    return out


def build_ggml_looped_metadata(
    retro_config: Any | None = None,
    *,
    alpha_r: Sequence[float] | None = None,
    step_embeddings: Mapping[str, Any] | Sequence[Sequence[float]] | None = None,
    lora_tensor_map: Mapping[str, Mapping[str, Any]] | None = None,
    tensor_manifest: Mapping[str, Mapping[str, Any]] | None = None,
    checkpoint_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize ``RetroLoopedConfig`` (and optional real checkpoint) into ``lumen.*`` GGUF metadata."""
    effective_cfg = retro_config
    if effective_cfg is None and checkpoint_info is not None and checkpoint_info.get("config"):
        effective_cfg = checkpoint_info["config"]
    spec = _extract_retro_spec(effective_cfg)

    if checkpoint_info is not None:
        if alpha_r is None and checkpoint_info.get("alpha_r_raw") is not None:
            alpha_r = checkpoint_info["alpha_r_raw"]
        if step_embeddings is None and checkpoint_info.get("step_embeddings") is not None:
            step_embeddings = checkpoint_info["step_embeddings"]
        if lora_tensor_map is None and (
            checkpoint_info.get("lora_a") is not None or checkpoint_info.get("lora_b") is not None
        ):
            lora_tensor_map = build_default_lora_tensor_map(
                spec,
                lora_a_info=checkpoint_info.get("lora_a"),
                lora_b_info=checkpoint_info.get("lora_b"),
            )
        if tensor_manifest is None and checkpoint_info.get("tensors") is not None:
            tensor_manifest = build_default_lumen_tensor_manifest(
                spec,
                real_tensors=checkpoint_info["tensors"],
            )

    alpha_list = _canonical_alpha_r(alpha_r, spec.max_loops, alpha_init=spec.alpha_init)
    step_emb = _canonical_step_embeddings(step_embeddings, spec)
    lora_map = _canonical_lora_map(lora_tensor_map, spec)
    t_manifest = _canonical_tensor_manifest(tensor_manifest, spec)

    meta: dict[str, Any] = {
        GGUF_KEY_ARCH_VERSION: GGML_LOOPED_ARCH_VERSION,
        GGUF_KEY_NUM_LAYERS: spec.num_layers,
        GGUF_KEY_PRELUDE_END: spec.prelude_end,
        GGUF_KEY_CORE_END: spec.core_end,
        GGUF_KEY_MAX_LOOPS: spec.max_loops,
        GGUF_KEY_D_MODEL: spec.d_model,
        GGUF_KEY_LORA_R: spec.lora_r,
        GGUF_KEY_LORA_ALPHA: round(float(spec.lora_alpha), 8),
        GGUF_KEY_SLOT_COUNT: spec.slot_count,
        GGUF_KEY_SLOT_DIM: spec.slot_dim,
        GGUF_KEY_SLOT_NUM_HEADS: spec.slot_num_heads,
        GGUF_KEY_DIFF_NUM_HEADS: spec.diff_num_heads,
        GGUF_KEY_DIFF_LAMBDA_INIT: round(float(spec.diff_lambda_init), 8),
        GGUF_KEY_MTP_STEPS: spec.mtp_steps,
        GGUF_KEY_HALT_THRESHOLD: round(float(spec.halt_threshold), 8),
        GGUF_KEY_HALTING_PRIOR_P: round(float(spec.halting_prior_p), 8),
        GGUF_KEY_ENABLE_COCONUT: bool(spec.enable_coconut),
        GGUF_KEY_USE_LOOP_LORA: bool(spec.use_loop_lora),
        GGUF_KEY_USE_STATE_SLOTS: bool(spec.use_state_slots),
        GGUF_KEY_USE_DIFF_ATTN: bool(spec.use_diff_attn),
        GGUF_KEY_USE_MTP: bool(spec.use_mtp),
        GGUF_KEY_TIE_MTP_LM_HEAD: bool(spec.tie_mtp_lm_head),
        GGUF_KEY_ALPHA_R: alpha_list,
        GGUF_KEY_STEP_EMBEDDINGS: step_emb,
        GGUF_KEY_LORA_TENSOR_MAP: lora_map,
        GGUF_KEY_TENSOR_MANIFEST: t_manifest,
    }
    if spec.diff_attn_version == 2:
        meta["lumen.diff_attn_version"] = 2
    if spec.use_uploop_gates:
        meta["lumen.use_uploop_gates"] = True
    return dict(sorted(meta.items()))


def parse_ggml_looped_metadata(meta: Mapping[str, Any]) -> dict[str, Any]:
    """Parse and validate a ``lumen.*`` GGUF metadata dictionary back to config fields."""
    missing = [k for k in REQUIRED_GGUF_LOOPED_KEYS if k not in meta]
    if missing:
        raise ValueError(f"Missing required GGUF looped metadata keys: {missing}")
    if meta[GGUF_KEY_ARCH_VERSION] != GGML_LOOPED_ARCH_VERSION:
        raise ValueError(
            f"Unsupported arch version: {meta[GGUF_KEY_ARCH_VERSION]!r} "
            f"(expected {GGML_LOOPED_ARCH_VERSION!r})"
        )
    d_model = int(meta[GGUF_KEY_D_MODEL])
    default_heads = 8 if d_model % 16 == 0 else (4 if d_model % 8 == 0 else (2 if d_model % 4 == 0 else 1))
    alpha_raw = meta[GGUF_KEY_ALPHA_R]
    inferred_alpha_init = float(alpha_raw[1]) if isinstance(alpha_raw, Sequence) and len(alpha_raw) > 1 else 0.5
    spec = RetroLoopedSpec(
        num_layers=int(meta[GGUF_KEY_NUM_LAYERS]),
        prelude_end=int(meta[GGUF_KEY_PRELUDE_END]),
        core_end=int(meta[GGUF_KEY_CORE_END]),
        max_loops=int(meta[GGUF_KEY_MAX_LOOPS]),
        d_model=d_model,
        lora_r=int(meta[GGUF_KEY_LORA_R]),
        lora_alpha=float(meta.get(GGUF_KEY_LORA_ALPHA, 16.0)),
        slot_count=int(meta[GGUF_KEY_SLOT_COUNT]),
        slot_dim=int(meta[GGUF_KEY_SLOT_DIM]),
        slot_num_heads=int(meta.get(GGUF_KEY_SLOT_NUM_HEADS, default_heads)),
        diff_num_heads=int(meta.get(GGUF_KEY_DIFF_NUM_HEADS, default_heads)),
        diff_lambda_init=float(meta.get(GGUF_KEY_DIFF_LAMBDA_INIT, 0.2)),
        mtp_steps=int(meta[GGUF_KEY_MTP_STEPS]),
        halt_threshold=float(meta[GGUF_KEY_HALT_THRESHOLD]),
        halting_prior_p=float(meta.get(GGUF_KEY_HALTING_PRIOR_P, 0.5)),
        alpha_init=inferred_alpha_init,
        use_loop_lora=bool(meta.get(GGUF_KEY_USE_LOOP_LORA, int(meta[GGUF_KEY_LORA_R]) > 0)),
        use_state_slots=bool(meta.get(GGUF_KEY_USE_STATE_SLOTS, int(meta[GGUF_KEY_SLOT_COUNT]) > 0)),
        use_diff_attn=bool(meta.get(GGUF_KEY_USE_DIFF_ATTN, True)),
        diff_attn_version=int(meta.get("lumen.diff_attn_version", 1)),
        use_uploop_gates=bool(meta.get("lumen.use_uploop_gates", False)),
        use_mtp=bool(meta.get(GGUF_KEY_USE_MTP, int(meta[GGUF_KEY_MTP_STEPS]) > 0)),
        tie_mtp_lm_head=bool(meta.get(GGUF_KEY_TIE_MTP_LM_HEAD, True)),
        enable_coconut=bool(meta.get(GGUF_KEY_ENABLE_COCONUT, False)),
    )
    spec.validate()
    alpha_list = _canonical_alpha_r(meta[GGUF_KEY_ALPHA_R], spec.max_loops, alpha_init=spec.alpha_init)
    step_emb = _canonical_step_embeddings(meta[GGUF_KEY_STEP_EMBEDDINGS], spec)
    lora_map = _canonical_lora_map(meta[GGUF_KEY_LORA_TENSOR_MAP], spec)
    t_manifest = _canonical_tensor_manifest(meta[GGUF_KEY_TENSOR_MANIFEST], spec)
    return {
        "config": dataclasses.asdict(spec),
        "alpha_r": alpha_list,
        "step_embeddings": step_emb,
        "lora_tensor_map": lora_map,
        "tensor_manifest": t_manifest,
    }


def validate_ggml_looped_roundtrip(
    expected_meta: Mapping[str, Any],
    candidate_meta: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify deterministic byte-identical round-trip consistency for ``ggml_looped``."""
    parsed_expected = parse_ggml_looped_metadata(expected_meta)
    parsed_candidate = parse_ggml_looped_metadata(candidate_meta)
    canon_expected = json.dumps(expected_meta, sort_keys=True, separators=(",", ":"))
    canon_candidate = json.dumps(candidate_meta, sort_keys=True, separators=(",", ":"))
    exp_hash = hashlib.sha256(canon_expected.encode("utf-8")).hexdigest()
    cand_hash = hashlib.sha256(canon_candidate.encode("utf-8")).hexdigest()
    if parsed_expected != parsed_candidate or exp_hash != cand_hash:
        raise ValueError(
            f"GGML looped metadata round-trip mismatch: expected={exp_hash} got={cand_hash}"
        )
    num_lora_tensors = sum(
        int(entry.get("num_tensors", 2))
        for entry in parsed_expected["lora_tensor_map"].values()
    )
    return {
        "ok": True,
        "metadata_sha256": exp_hash,
        "num_lora_tensors": num_lora_tensors,
        "num_lumen_tensors": len(parsed_expected["tensor_manifest"]),
        "max_loops": parsed_expected["config"]["max_loops"],
        "core_layers": parsed_expected["config"]["core_end"] - parsed_expected["config"]["prelude_end"],
    }


# ---------------------------------------------------------------------------
# Unified manifest builder / serializer
# ---------------------------------------------------------------------------


def _canonical_json_sha256(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_export_manifest(
    mode: str,
    *,
    model_name: str,
    source_model: str,
    quants: Sequence[str] = STANDARD_QUANTS,
    quant_verification: Mapping[str, Any] | None = None,
    coconut_config: CoconutConfig | Mapping[str, Any] | None = None,
    retro_config: Any | None = None,
    alpha_r: Sequence[float] | None = None,
    step_embeddings: Mapping[str, Any] | Sequence[Sequence[float]] | None = None,
    lora_tensor_map: Mapping[str, Mapping[str, Any]] | None = None,
    lumen_checkpoint: str | pathlib.Path | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
    created_at_utc: str | None = None,
) -> dict[str, Any]:
    """Build and validate a deterministic, zero-secret ``lumen_export_manifest.json`` dict."""
    if mode not in EXPORT_MODES:
        raise ValueError(f"Unsupported export mode {mode!r}; expected one of {EXPORT_MODES}")
    if not model_name or not source_model:
        raise ValueError("model_name and source_model must be non-empty strings")

    ckpt_info: dict[str, Any] | None = None
    if lumen_checkpoint is not None:
        ckpt_info = inspect_lumen_checkpoint(lumen_checkpoint)

    ts = created_at_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "mode": mode,
        "model_name": str(model_name),
        "source_model": str(source_model),
        "created_at_utc": ts,
        "primary_eval_gate": "diamondbench_v1",
        "quant_targets": list(quants),
        "metadata": dict(sorted((extra_metadata or {}).items())),
    }

    if ckpt_info is not None:
        manifest["lumen_checkpoint"] = {
            "checkpoint_file": ckpt_info["checkpoint_file"],
            "checkpoint_sha256": ckpt_info["checkpoint_sha256"],
            "config_file": ckpt_info["config_file"],
            "tensor_count": ckpt_info["tensor_count"],
            "tensors": ckpt_info["tensors"],
        }

    if mode == "standard_gguf":
        manifest["requires_cpp_patch"] = False
        manifest["standard_gguf"] = {
            "quants": list(quants),
            "verification": dict(quant_verification) if quant_verification is not None else None,
        }
    elif mode == "coconut":
        c_cfg = (
            coconut_config
            if isinstance(coconut_config, CoconutConfig)
            else CoconutConfig.from_dict(coconut_config)
            if coconut_config is not None
            else CoconutConfig()
        )
        manifest["requires_cpp_patch"] = False
        manifest["coconut"] = c_cfg.to_dict()
    elif mode == "ggml_looped":
        gguf_meta = build_ggml_looped_metadata(
            retro_config,
            alpha_r=alpha_r,
            step_embeddings=step_embeddings,
            lora_tensor_map=lora_tensor_map,
            checkpoint_info=ckpt_info,
        )
        roundtrip = validate_ggml_looped_roundtrip(gguf_meta, json.loads(json.dumps(gguf_meta)))
        manifest["requires_cpp_patch"] = True
        manifest["ggml_patch_spec"] = "lumen/GGML_LOOPED_PATCH_SPEC.md"
        manifest["ggml_looped"] = {
            "gguf_metadata": gguf_meta,
            "roundtrip_check": roundtrip,
        }

    # Check secrets before computing integrity hash.
    assert_no_secrets_in_manifest(manifest)
    manifest["manifest_sha256"] = _canonical_json_sha256(manifest)
    return manifest


def verify_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Validate manifest schema, zero-secret guarantee, integrity hash, and mode payload."""
    assert_no_secrets_in_manifest(manifest)
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError(f"Unsupported manifest schema_version: {manifest.get('schema_version')!r}")
    mode = manifest.get("mode")
    if mode not in EXPORT_MODES:
        raise ValueError(f"Unsupported manifest mode: {mode!r}")

    claimed_hash = manifest.get("manifest_sha256")
    if not isinstance(claimed_hash, str) or not _SHA256_RE.match(claimed_hash):
        raise ValueError(f"Missing or invalid manifest_sha256: {claimed_hash!r}")
    unsigned = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    recomputed = _canonical_json_sha256(unsigned)
    if claimed_hash != recomputed:
        raise ValueError(f"Manifest integrity mismatch: claimed={claimed_hash} recomputed={recomputed}")

    summary: dict[str, Any] = {
        "ok": True,
        "mode": mode,
        "manifest_sha256": recomputed,
    }
    if mode == "standard_gguf":
        if "standard_gguf" not in manifest or manifest.get("requires_cpp_patch") is not False:
            raise ValueError("Invalid standard_gguf manifest payload")
    elif mode == "coconut":
        c_dict = manifest.get("coconut")
        if not isinstance(c_dict, Mapping) or manifest.get("requires_cpp_patch") is not False:
            raise ValueError("Invalid coconut manifest payload")
        parsed_c = CoconutConfig.from_dict(c_dict)
        summary["coconut_latent_steps"] = parsed_c.coconut_latent_steps
        summary["stop_token_id"] = parsed_c.stop_token_id
    elif mode == "ggml_looped":
        gl = manifest.get("ggml_looped")
        if not isinstance(gl, Mapping) or "gguf_metadata" not in gl:
            raise ValueError("Invalid ggml_looped manifest payload")
        rt = validate_ggml_looped_roundtrip(gl["gguf_metadata"], json.loads(json.dumps(gl["gguf_metadata"])))
        if gl.get("roundtrip_check", {}).get("metadata_sha256") != rt["metadata_sha256"]:
            raise ValueError("ggml_looped roundtrip_check hash mismatch")
        summary["gguf_metadata_sha256"] = rt["metadata_sha256"]
        summary["num_lora_tensors"] = rt["num_lora_tensors"]
        summary["num_lumen_tensors"] = rt["num_lumen_tensors"]
    return summary


def write_manifest(manifest: Mapping[str, Any], out_path: str | pathlib.Path) -> pathlib.Path:
    """Validate and atomically write ``lumen_export_manifest.json``."""
    verify_manifest(manifest)
    p = pathlib.Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(p)
    return p


def load_and_verify_manifest(path: str | pathlib.Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read a manifest JSON file from disk and run full integrity + zero-secret verification."""
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Manifest must be a JSON object: {path}")
    result = verify_manifest(data)
    return data, result


def _load_retro_config_json(spec_arg: str) -> dict[str, Any]:
    """Load RetroLoopedConfig dict from either a JSON file path or an inline JSON string."""
    trimmed = spec_arg.strip()
    if trimmed.startswith("{"):
        data = json.loads(trimmed)
    else:
        p = pathlib.Path(spec_arg)
        if not p.is_file():
            raise FileNotFoundError(f"retro-config-json file not found: {spec_arg}")
        data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("retro-config-json must decode to a JSON object")
    return data


def _cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M2X-LUMEN export & manifest builder")
    parser.add_argument("--mode", choices=EXPORT_MODES, required=True)
    # Locked CLI contract flags + full backward-compatible aliases for run_ovh2_lumen.sh.
    parser.add_argument("--model-dir", dest="model_dir", help="HF / LUMEN model directory")
    parser.add_argument("--source-model", dest="source_model", help="Source model path or HF id")
    parser.add_argument("--model-name", dest="model_name", help="Model name / GGUF filename prefix")
    parser.add_argument(
        "--gguf-dir",
        "--models-dir",
        dest="gguf_dir",
        help="Optional directory containing GGUFs for SHA-256 verification",
    )
    parser.add_argument(
        "--out-manifest",
        "--out",
        dest="out_manifest",
        default=DEFAULT_MANIFEST_NAME,
        help="Output manifest JSON path",
    )
    parser.add_argument(
        "--retro-config-json",
        dest="retro_config_json",
        help="Optional path to RetroLoopedConfig JSON file or inline JSON string",
    )
    parser.add_argument(
        "--lumen-checkpoint",
        dest="lumen_checkpoint",
        help="Optional path to lumen_adapters.pt or directory containing it (auto-detected under --model-dir)",
    )
    parser.add_argument("--require-all-quants", action="store_true")
    parser.add_argument("--coconut-latent-steps", type=int, default=4)
    parser.add_argument("--stop-token-id", type=int, default=2)
    parser.add_argument("--prelude-end", type=int, default=None)
    parser.add_argument("--core-end", type=int, default=None)
    parser.add_argument("--max-loops", type=int, default=None)
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--lora-r", type=int, default=None)
    parser.add_argument("--slot-count", type=int, default=None)
    parser.add_argument("--slot-dim", type=int, default=None)
    parser.add_argument("--mtp-steps", type=int, default=None)
    parser.add_argument("--alpha-init", type=float, default=None)
    args = parser.parse_args(argv)

    source_model = args.source_model or args.model_dir
    if not source_model:
        parser.error("Provide --model-dir and/or --source-model")
    model_name = args.model_name or pathlib.Path(source_model).name
    if not model_name:
        parser.error("Unable to infer --model-name from --model-dir/--source-model")

    # Auto-detect <model-dir>/lumen_adapters.pt when --lumen-checkpoint is omitted.
    pt_path, auto_cfg_path = resolve_lumen_checkpoint_path(
        args.lumen_checkpoint,
        args.model_dir or args.source_model,
    )
    resolved_ckpt = str(pt_path) if pt_path is not None else None

    q_verify = None
    if args.gguf_dir and (args.mode == "standard_gguf" or args.require_all_quants):
        q_verify = verify_quant_sha256(
            args.gguf_dir,
            model_name,
            require_all=args.require_all_quants,
        )
        if args.require_all_quants and not q_verify["all_ok"]:
            print(json.dumps(q_verify, indent=2), file=sys.stderr)
            return 1

    coconut_cfg = None
    if args.mode == "coconut":
        coconut_cfg = CoconutConfig(
            coconut_latent_steps=args.coconut_latent_steps,
            stop_token_id=args.stop_token_id,
        )

    retro_spec: RetroLoopedSpec | None = None
    if args.mode == "ggml_looped":
        cfg_raw: dict[str, Any] = {}
        if auto_cfg_path is not None and auto_cfg_path.is_file():
            loaded_auto = json.loads(auto_cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded_auto, dict):
                cfg_raw.update(loaded_auto)
        if args.retro_config_json:
            cfg_raw.update(_load_retro_config_json(args.retro_config_json))
        cli_overrides = {
            "num_layers": args.num_layers,
            "prelude_end": args.prelude_end,
            "core_end": args.core_end,
            "max_loops": args.max_loops,
            "d_model": args.d_model,
            "lora_r": args.lora_r,
            "slot_count": args.slot_count,
            "slot_dim": args.slot_dim,
            "mtp_steps": args.mtp_steps,
            "alpha_init": args.alpha_init,
        }
        for k, v in cli_overrides.items():
            if v is not None:
                cfg_raw[k] = v
        retro_spec = _extract_retro_spec(cfg_raw if cfg_raw else None)

    manifest = build_export_manifest(
        args.mode,
        model_name=model_name,
        source_model=source_model,
        quant_verification=q_verify,
        coconut_config=coconut_cfg,
        retro_config=retro_spec,
        lumen_checkpoint=resolved_ckpt,
    )
    out_path = write_manifest(manifest, args.out_manifest)
    print(
        json.dumps(
            {
                "ok": True,
                "mode": args.mode,
                "out": str(out_path),
                "manifest_sha256": manifest["manifest_sha256"],
                "lumen_checkpoint_detected": resolved_ckpt is not None,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
