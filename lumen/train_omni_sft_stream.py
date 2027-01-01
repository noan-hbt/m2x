#!/usr/bin/env python3
"""M2X High-Throughput Streaming MMap SFT Trainer for Dense Ministral-3-3B 1x (Blackwell 96 GB).

Scales cleanly from 1B to 15B+ pre-tokenized tokens with ZERO RAM blowup and maximizes
NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM) throughput (target: 14,000-25,000 tok/s):
  - Zero-RAM-blowup MMap Sharded DataLoader (`shard_XXXXX.{ids.u32,wts.u8,pos.u16}` +
    `dataset_manifest.json`) with LRU shard handle cache (safe for 10,000+ shards)
  - O(1)-memory deterministic Cycle-Walking Feistel global chunk permutation
    (proven bijection over [0, N), zero duplicates even for 10M+ chunks = 20B+ tokens)
  - Seamless raw `.jsonl` streaming fallback (on-the-fly Tekken-safe char-span tokenization
    & rolling greedy packing with zero RAM blowup)
  - Async CPU prefetch thread with CUDA `pin_memory` + `non_blocking=True` H2D overlap
  - BF16 weights (`--no-master-fp32` default for SFT `lr=2e-5..5e-5`, optional `--master-fp32`)
  - Native causal FlashAttention/cuDNN SDPA (`attn_implementation="sdpa"`, `attention_mask=None`)
    with per-doc reset `position_ids` (`pos.u16`) + TF32 matmul enabled
  - Optional `--compile` (`torch.compile` on static-shape text backbone, graceful eager fallback)
  - Optional `--fp8` (Blackwell FP8 Tensor Cores via `torchao.float8.convert_to_float8_training`
    when installed, graceful BF16 fallback otherwise)
  - Fused chunked cross-entropy (`lm_head` + weighted CE ONLY on supervised `wts > 0` positions,
    3.0x on `wts == 3` `<think>` grounding tokens, `<eot>` CE loss monitor)
  - WSD (Warmup-Stable-Decay) token-based LR schedule (branch/cooldown at 500M, 1B, 1.5B, or 15B)
  - Exact resumable checkpointing (`save_pretrained` HF weights + `trainer_state.json` +
    `optimizer.pt`) every `--save-every-tokens` with exact `(epoch, shard_cursor)` `--resume`
    and `--stop-at-tokens` milestone support for zero-VRAM-collision checkpoint evals
  - `--bench-blackwell` auto-sweep over `(bs=4, 6, 8) x (eager, compile, fp8-if-avail)`

All core MMap shard reading, Feistel permutation, WSD LR schedule, and checkpoint cursor
state functions work in pure Python without PyTorch or NumPy so local CPU unit tests run anywhere.
"""

from __future__ import annotations

import argparse
import array
import bisect
import gc
import inspect
import json
import math
import mmap
import os
import queue
import random
import re
import shutil
import struct
import sys
import threading
import time
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "dsl"), str(ROOT / "sim")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:  # pragma: no cover - lightweight offline sim/.venv
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - lightweight offline sim/.venv
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

from lumen.train_omni_sft import (
    _detect_eot_token_id,
    _resolve_text_backbone_and_head,
    extract_episode_text_and_weighted_spans,
    load_ministral_model_and_tokenizer,
    slice_long_episode,
    tokenize_episode_with_weights,
)


# =============================================================================
# 1. O(1)-Memory Deterministic Cycle-Walking Feistel Permutation
# =============================================================================

_MASK64 = (1 << 64) - 1


def _splitmix64(x: int) -> int:
    """Fast 64-bit mixing function with strong avalanche properties."""
    z = (x + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


class FeistelPermutation:
    """O(1)-memory exact bijection over `[0, n)` via 6-round cycle-walking Feistel network.

    Mathematical guarantee:
      - Let `k = max(2, (n - 1).bit_length())`, `L_bits = k // 2`, `R_bits = k - L_bits`.
      - Alternating involution rounds on `(L, R)`:
          even r: L ^= F_r(R) & mask_L
          odd  r: R ^= F_r(L) & mask_R
      - Every round is an exact involution, so their composition `E` is an exact bijection
        on `[0, 2^k)` with `2^k < 2n` (for `n >= 4`).
      - Cycle-walking `x = E(x)` until `x < n` induces an exact bijection on `[0, n)`
        visiting every index `0 .. n-1` exactly once with zero duplicates and O(1) memory,
        even for `n = 10,000,000+` chunks (`20B+` tokens).
    """

    def __init__(self, n: int, seed: int = 42, num_rounds: int = 6) -> None:
        if n < 0:
            raise ValueError(f"FeistelPermutation size must be >= 0, got {n}")
        self.n = int(n)
        self.seed = int(seed)
        self.num_rounds = max(4, int(num_rounds) + (int(num_rounds) % 2))
        if self.n <= 1:
            self._l_bits = 1
            self._r_bits = 1
            self._l_mask = 1
            self._r_mask = 1
            self._round_keys: Tuple[int, ...] = ()
            return

        total_bits = max(2, (self.n - 1).bit_length())
        self._l_bits = max(1, total_bits // 2)
        self._r_bits = max(1, total_bits - self._l_bits)
        self._l_mask = (1 << self._l_bits) - 1
        self._r_mask = (1 << self._r_bits) - 1

        s = _splitmix64((self.seed & _MASK64) ^ (self.n * 0xD1B54A32D192ED03))
        keys: List[int] = []
        for r in range(self.num_rounds):
            s = _splitmix64(s ^ (r * 0x9E3779B97F4A7C15))
            keys.append(s)
        self._round_keys = tuple(keys)

    def _encrypt_power2(self, x: int) -> int:
        left = (x >> self._r_bits) & self._l_mask
        right = x & self._r_mask
        for r, rk in enumerate(self._round_keys):
            if (r & 1) == 0:
                left ^= _splitmix64(right ^ rk) & self._l_mask
            else:
                right ^= _splitmix64(left ^ rk) & self._r_mask
        return (left << self._r_bits) | right

    def _decrypt_power2(self, x: int) -> int:
        left = (x >> self._r_bits) & self._l_mask
        right = x & self._r_mask
        for r in range(self.num_rounds - 1, -1, -1):
            rk = self._round_keys[r]
            if (r & 1) == 0:
                left ^= _splitmix64(right ^ rk) & self._l_mask
            else:
                right ^= _splitmix64(left ^ rk) & self._r_mask
        return (left << self._r_bits) | right

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> int:
        if idx < 0:
            idx += self.n
        if idx < 0 or idx >= self.n:
            raise IndexError(f"Index {idx} out of range [0, {self.n})")
        if self.n <= 1:
            return 0
        x = self._encrypt_power2(idx)
        while x >= self.n:
            x = self._encrypt_power2(x)
        return x

    def inverse(self, val: int) -> int:
        if val < 0 or val >= self.n:
            raise IndexError(f"Value {val} out of range [0, {self.n})")
        if self.n <= 1:
            return 0
        x = self._decrypt_power2(val)
        while x >= self.n:
            x = self._decrypt_power2(x)
        return x

    def iter_range(self, start: int = 0, stop: Optional[int] = None) -> Iterator[int]:
        end = self.n if stop is None else min(self.n, int(stop))
        for i in range(max(0, int(start)), end):
            yield self[i]


def _epoch_seed(base_seed: int, epoch: int) -> int:
    return _splitmix64((int(base_seed) & _MASK64) ^ ((int(epoch) + 1) * 0x9E3779B97F4A7C15))


# =============================================================================
# 2. Zero-RAM-Blowup MMap Binary Shard Dataset (`ids.u32`, `wts.u8`, `pos.u16`)
# =============================================================================


@dataclass(frozen=True)
class ShardMeta:
    shard_id: int
    ids_path: Path
    wts_path: Path
    pos_path: Optional[Path]
    num_chunks: int
    seq_len: int
    ids_offset: int
    wts_offset: int
    pos_offset: int


def _detect_npy_data_offset(path: Path) -> Tuple[int, Optional[Tuple[int, ...]]]:
    """Return `(byte_offset, shape_or_none)` supporting both raw binary and `.npy` files."""
    with path.open("rb") as fh:
        magic = fh.read(6)
        if magic != b"\x93NUMPY":
            return 0, None
        ver = fh.read(2)
        if len(ver) < 2:
            raise ValueError(f"Corrupted .npy header in {path}")
        major = ver[0]
        if major == 1:
            hdr_len = struct.unpack("<H", fh.read(2))[0]
            offset = 10 + hdr_len
        elif major in (2, 3):
            hdr_len = struct.unpack("<I", fh.read(4))[0]
            offset = 12 + hdr_len
        else:
            raise ValueError(f"Unsupported .npy version {ver!r} in {path}")
        hdr_text = fh.read(hdr_len).decode("latin1")
        m_shape = re.search(r"'shape'\s*:\s*\(([^)]*)\)", hdr_text)
        shape: Optional[Tuple[int, ...]] = None
        if m_shape:
            parts = [p.strip() for p in m_shape.group(1).split(",") if p.strip()]
            shape = tuple(int(p) for p in parts)
        return offset, shape


def _resolve_shard_triplet_from_entry(
    shard_dir: Path, entry: Any
) -> Tuple[Path, Path, Optional[Path], Optional[int]]:
    """Parse one `dataset_manifest.json` shard entry (dict or string prefix)."""
    hint_chunks: Optional[int] = None
    if isinstance(entry, str):
        base = entry
        for suf in (".ids.u32", ".ids.npy", ".u32"):
            if base.endswith(suf):
                base = base[: -len(suf)]
                break
        ids_p = shard_dir / f"{base}.ids.u32"
        wts_p = shard_dir / f"{base}.wts.u8"
        pos_p = shard_dir / f"{base}.pos.u16"
        return ids_p, wts_p, (pos_p if pos_p.is_file() else None), None

    if isinstance(entry, Mapping):
        for k in ("num_chunks", "chunks", "n_chunks", "rows", "count"):
            if entry.get(k) is not None:
                hint_chunks = int(entry[k])
                break
        ids_name = entry.get("ids") or entry.get("ids_file") or entry.get("ids_path")
        wts_name = entry.get("wts") or entry.get("wts_file") or entry.get("wts_path")
        pos_name = entry.get("pos") or entry.get("pos_file") or entry.get("pos_path")
        if ids_name:
            ids_p = Path(ids_name)
            if not ids_p.is_absolute():
                ids_p = shard_dir / ids_p
            if wts_name:
                wts_p = Path(wts_name)
                if not wts_p.is_absolute():
                    wts_p = shard_dir / wts_p
            else:
                wts_p = Path(str(ids_p).replace(".ids.u32", ".wts.u8"))
            if pos_name:
                pos_p: Optional[Path] = Path(pos_name)
                if not pos_p.is_absolute():
                    pos_p = shard_dir / pos_p
            else:
                cand_pos = Path(str(ids_p).replace(".ids.u32", ".pos.u16"))
                pos_p = cand_pos if cand_pos.is_file() else None
            return ids_p, wts_p, (pos_p if (pos_p and pos_p.is_file()) else None), hint_chunks

        prefix = entry.get("prefix") or entry.get("name") or entry.get("shard") or entry.get("id")
        if prefix is not None:
            pstr = str(prefix)
            if pstr.isdigit():
                pstr = f"shard_{int(pstr):05d}"
            ids_p = shard_dir / f"{pstr}.ids.u32"
            wts_p = shard_dir / f"{pstr}.wts.u8"
            pos_p = shard_dir / f"{pstr}.pos.u16"
            return ids_p, wts_p, (pos_p if pos_p.is_file() else None), hint_chunks

    raise ValueError(f"Unrecognized shard entry in dataset_manifest.json: {entry!r}")


def discover_mmap_shards(
    shard_dirs: Sequence[Path],
    *,
    expected_seq_len: Optional[int] = None,
) -> Tuple[List[ShardMeta], int, Dict[str, Any]]:
    """Discover and validate all binary mmap shards across one or more shard directories."""
    metas: List[ShardMeta] = []
    resolved_seq_len = expected_seq_len
    manifests: List[Dict[str, Any]] = []

    for sdir in shard_dirs:
        if not sdir.is_dir():
            raise FileNotFoundError(f"Shard directory not found: {sdir}")

        manifest_path = sdir / "dataset_manifest.json"
        triplets: List[Tuple[Path, Path, Optional[Path], Optional[int]]] = []
        manifest_data: Dict[str, Any] = {}

        if manifest_path.is_file():
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifests.append(manifest_data)
            m_seq = manifest_data.get("seq_len")
            if m_seq is not None:
                m_seq_i = int(m_seq)
                if resolved_seq_len is None:
                    resolved_seq_len = m_seq_i
                elif resolved_seq_len != m_seq_i:
                    raise ValueError(
                        f"seq_len mismatch: expected {resolved_seq_len}, manifest {manifest_path} has {m_seq_i}"
                    )
            raw_shards = manifest_data.get("shards")
            if isinstance(raw_shards, list) and raw_shards:
                for entry in raw_shards:
                    triplets.append(_resolve_shard_triplet_from_entry(sdir, entry))

        if not triplets:
            # Auto-discover sorted `shard_*.ids.u32` files if manifest absent or empty
            for ids_p in sorted(sdir.glob("*.ids.u32")):
                base = ids_p.name[: -len(".ids.u32")]
                wts_p = sdir / f"{base}.wts.u8"
                pos_p = sdir / f"{base}.pos.u16"
                triplets.append((ids_p, wts_p, (pos_p if pos_p.is_file() else None), None))

        if not triplets:
            raise FileNotFoundError(f"No `*.ids.u32` shards found in {sdir}")

        for ids_p, wts_p, pos_p, hint_chunks in triplets:
            if not ids_p.is_file():
                raise FileNotFoundError(f"Missing shard ids file: {ids_p}")
            if not wts_p.is_file():
                raise FileNotFoundError(f"Missing shard wts file: {wts_p}")

            ids_off, ids_shape = _detect_npy_data_offset(ids_p)
            wts_off, _ = _detect_npy_data_offset(wts_p)
            pos_off = 0
            if pos_p is not None and pos_p.is_file():
                pos_off, _ = _detect_npy_data_offset(pos_p)

            if resolved_seq_len is None:
                if ids_shape and len(ids_shape) == 2:
                    resolved_seq_len = int(ids_shape[1])
                else:
                    resolved_seq_len = 2048

            ids_bytes = ids_p.stat().st_size - ids_off
            wts_bytes = wts_p.stat().st_size - wts_off
            if ids_bytes <= 0:
                continue
            if ids_bytes % (4 * resolved_seq_len) != 0:
                raise ValueError(
                    f"Shard {ids_p} payload ({ids_bytes} B) not divisible by 4 * seq_len ({4 * resolved_seq_len})"
                )
            n_chunks = ids_bytes // (4 * resolved_seq_len)
            if wts_bytes != n_chunks * resolved_seq_len:
                raise ValueError(
                    f"Shard {wts_p} payload ({wts_bytes} B) != {n_chunks} * {resolved_seq_len}"
                )
            if pos_p is not None and pos_p.is_file():
                pos_bytes = pos_p.stat().st_size - pos_off
                if pos_bytes != n_chunks * resolved_seq_len * 2:
                    raise ValueError(
                        f"Shard {pos_p} payload ({pos_bytes} B) != {n_chunks} * {resolved_seq_len} * 2"
                    )
            if hint_chunks is not None and hint_chunks != n_chunks:
                # Trust actual verified file size, but ensure non-empty
                pass

            metas.append(
                ShardMeta(
                    shard_id=len(metas),
                    ids_path=ids_p,
                    wts_path=wts_p,
                    pos_path=pos_p if (pos_p and pos_p.is_file()) else None,
                    num_chunks=n_chunks,
                    seq_len=resolved_seq_len,
                    ids_offset=ids_off,
                    wts_offset=wts_off,
                    pos_offset=pos_off,
                )
            )

    if not metas or resolved_seq_len is None:
        raise ValueError("No non-empty shards discovered")

    total_chunks = sum(m.num_chunks for m in metas)
    summary = {
        "num_shards": len(metas),
        "seq_len": resolved_seq_len,
        "total_chunks": total_chunks,
        "total_tokens": total_chunks * resolved_seq_len,
        "manifests_loaded": len(manifests),
    }
    return metas, resolved_seq_len, summary


class _OpenShardHandle:
    """Memory-mapped read-only view of one shard (`ids.u32`, `wts.u8`, `pos.u16`)."""

    def __init__(self, meta: ShardMeta) -> None:
        self.meta = meta
        self._files: List[Any] = []
        self._mmaps: List[Any] = []
        self._views: List[Any] = []
        self._use_numpy = HAS_NUMPY

        if self._use_numpy:
            shape = (meta.num_chunks, meta.seq_len)
            self.ids_arr = np.memmap(
                meta.ids_path, dtype="<u4", mode="r", offset=meta.ids_offset, shape=shape
            )
            self.wts_arr = np.memmap(
                meta.wts_path, dtype="u1", mode="r", offset=meta.wts_offset, shape=shape
            )
            if meta.pos_path is not None:
                self.pos_arr = np.memmap(
                    meta.pos_path, dtype="<u2", mode="r", offset=meta.pos_offset, shape=shape
                )
            else:
                self.pos_arr = None
        else:
            # Pure-Python mmap fallback (zero RAM blowup even without NumPy)
            f_ids = meta.ids_path.open("rb")
            mm_ids = mmap.mmap(f_ids.fileno(), 0, access=mmap.ACCESS_READ)
            self._files.append(f_ids)
            self._mmaps.append(mm_ids)
            self._mm_ids = mm_ids

            f_wts = meta.wts_path.open("rb")
            mm_wts = mmap.mmap(f_wts.fileno(), 0, access=mmap.ACCESS_READ)
            self._files.append(f_wts)
            self._mmaps.append(mm_wts)
            self._mm_wts = mm_wts

            if meta.pos_path is not None:
                f_pos = meta.pos_path.open("rb")
                mm_pos = mmap.mmap(f_pos.fileno(), 0, access=mmap.ACCESS_READ)
                self._files.append(f_pos)
                self._mmaps.append(mm_pos)
                self._mm_pos = mm_pos
            else:
                self._mm_pos = None

    def read_row_py(self, local_idx: int) -> Tuple[List[int], List[int], List[int]]:
        L = self.meta.seq_len
        if self._use_numpy:
            ids_l = self.ids_arr[local_idx].tolist()
            wts_l = self.wts_arr[local_idx].tolist()
            pos_l = self.pos_arr[local_idx].tolist() if self.pos_arr is not None else list(range(L))
            return ids_l, wts_l, pos_l

        i0 = self.meta.ids_offset + local_idx * L * 4
        ids_a = array.array("I")
        ids_a.frombytes(self._mm_ids[i0 : i0 + L * 4])
        if sys.byteorder != "little":
            ids_a.byteswap()

        w0 = self.meta.wts_offset + local_idx * L
        wts_l = list(self._mm_wts[w0 : w0 + L])

        if self._mm_pos is not None:
            p0 = self.meta.pos_offset + local_idx * L * 2
            pos_a = array.array("H")
            pos_a.frombytes(self._mm_pos[p0 : p0 + L * 2])
            if sys.byteorder != "little":
                pos_a.byteswap()
            pos_l = pos_a.tolist()
        else:
            pos_l = list(range(L))
        return ids_a.tolist(), wts_l, pos_l

    def read_row_np(self, local_idx: int) -> Tuple[Any, Any, Any]:
        if not self._use_numpy:
            raise RuntimeError("NumPy is not installed")
        ids_r = self.ids_arr[local_idx]
        wts_r = self.wts_arr[local_idx]
        pos_r = (
            self.pos_arr[local_idx]
            if self.pos_arr is not None
            else np.arange(self.meta.seq_len, dtype=np.uint16)
        )
        return ids_r, wts_r, pos_r

    def close(self) -> None:
        if self._use_numpy:
            for attr in ("ids_arr", "wts_arr", "pos_arr"):
                arr = getattr(self, attr, None)
                if arr is not None:
                    mm = getattr(arr, "_mmap", None)
                    if mm is not None:
                        try:
                            mm.close()
                        except Exception:
                            pass
                    setattr(self, attr, None)
        else:
            for mm in self._mmaps:
                try:
                    mm.close()
                except Exception:
                    pass
            for fh in self._files:
                try:
                    fh.close()
                except Exception:
                    pass
            self._mmaps.clear()
            self._files.clear()


class MMapShardDataset:
    """Zero-RAM-blowup memory-mapped sharded dataset with LRU handle cache."""

    def __init__(
        self,
        shard_dirs: Sequence[Union[str, Path]],
        *,
        expected_seq_len: Optional[int] = None,
        max_open_shards: int = 128,
    ) -> None:
        paths = [Path(p) for p in shard_dirs]
        self.metas, self.seq_len, self.summary = discover_mmap_shards(
            paths, expected_seq_len=expected_seq_len
        )
        self.max_open_shards = max(4, int(max_open_shards))
        self._offsets: List[int] = []
        acc = 0
        for m in self.metas:
            self._offsets.append(acc)
            acc += m.num_chunks
        self.total_chunks = acc
        self.total_tokens = acc * self.seq_len
        self._cache: "OrderedDict[int, _OpenShardHandle]" = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return self.total_chunks

    def locate(self, global_idx: int) -> Tuple[int, int]:
        if global_idx < 0 or global_idx >= self.total_chunks:
            raise IndexError(f"global_idx {global_idx} out of [0, {self.total_chunks})")
        shard_idx = bisect.bisect_right(self._offsets, global_idx) - 1
        local_idx = global_idx - self._offsets[shard_idx]
        return shard_idx, local_idx

    def _get_handle(self, shard_idx: int) -> _OpenShardHandle:
        with self._lock:
            h = self._cache.get(shard_idx)
            if h is not None:
                self._cache.move_to_end(shard_idx)
                return h
            while len(self._cache) >= self.max_open_shards:
                _, old = self._cache.popitem(last=False)
                old.close()
            h = _OpenShardHandle(self.metas[shard_idx])
            self._cache[shard_idx] = h
            return h

    def get_chunk_py(self, global_idx: int) -> Tuple[List[int], List[int], List[int]]:
        shard_idx, local_idx = self.locate(global_idx)
        return self._get_handle(shard_idx).read_row_py(local_idx)

    def get_batch_numpy(self, global_indices: Sequence[int]) -> Tuple[Any, Any, Any]:
        """Return contiguous NumPy arrays `(ids[B,L] u32, wts[B,L] u8, pos[B,L] u16)`."""
        if not HAS_NUMPY:
            raise RuntimeError("NumPy is required for get_batch_numpy")
        bsz = len(global_indices)
        L = self.seq_len
        ids_out = np.empty((bsz, L), dtype=np.uint32)
        wts_out = np.empty((bsz, L), dtype=np.uint8)
        pos_out = np.empty((bsz, L), dtype=np.uint16)
        for bi, gidx in enumerate(global_indices):
            shard_idx, local_idx = self.locate(int(gidx))
            r_ids, r_wts, r_pos = self._get_handle(shard_idx).read_row_np(local_idx)
            ids_out[bi] = r_ids
            wts_out[bi] = r_wts
            pos_out[bi] = r_pos
        return ids_out, wts_out, pos_out

    def close(self) -> None:
        with self._lock:
            for h in self._cache.values():
                h.close()
            self._cache.clear()


class MMapShardStream:
    """Resumable epoch-cycling chunk stream backed by `MMapShardDataset` + `FeistelPermutation`."""

    def __init__(
        self,
        dataset: MMapShardDataset,
        *,
        seed: int = 42,
        epoch: int = 0,
        shard_cursor: int = 0,
    ) -> None:
        self.dataset = dataset
        self.seed = int(seed)
        self.seq_len = dataset.seq_len
        self.total_chunks = len(dataset)
        if self.total_chunks <= 0:
            raise ValueError("MMapShardDataset has 0 chunks")
        self.epoch = max(0, int(epoch))
        self.shard_cursor = max(0, int(shard_cursor)) % self.total_chunks
        self._perm = FeistelPermutation(self.total_chunks, seed=_epoch_seed(self.seed, self.epoch))

    def seek(self, epoch: int, shard_cursor: int) -> None:
        self.epoch = max(0, int(epoch))
        self.shard_cursor = max(0, int(shard_cursor)) % self.total_chunks
        self._perm = FeistelPermutation(self.total_chunks, seed=_epoch_seed(self.seed, self.epoch))

    def next_indices(self, batch_size: int) -> Tuple[List[int], int, int]:
        """Return `(global_chunk_indices, epoch_after, shard_cursor_after)`."""
        indices: List[int] = []
        for _ in range(int(batch_size)):
            indices.append(self._perm[self.shard_cursor])
            self.shard_cursor += 1
            if self.shard_cursor >= self.total_chunks:
                self.shard_cursor = 0
                self.epoch += 1
                self._perm = FeistelPermutation(
                    self.total_chunks, seed=_epoch_seed(self.seed, self.epoch)
                )
        return indices, self.epoch, self.shard_cursor

    def next_batch_py(
        self, batch_size: int
    ) -> Tuple[List[List[int]], List[List[int]], List[List[int]], int, int]:
        idxs, ep_after, cur_after = self.next_indices(batch_size)
        ids_b: List[List[int]] = []
        wts_b: List[List[int]] = []
        pos_b: List[List[int]] = []
        for gi in idxs:
            i_r, w_r, p_r = self.dataset.get_chunk_py(gi)
            ids_b.append(i_r)
            wts_b.append(w_r)
            pos_b.append(p_r)
        return ids_b, wts_b, pos_b, ep_after, cur_after

    def next_batch_numpy(self, batch_size: int) -> Tuple[Any, Any, Any, int, int]:
        idxs, ep_after, cur_after = self.next_indices(batch_size)
        ids_a, wts_a, pos_a = self.dataset.get_batch_numpy(idxs)
        return ids_a, wts_a, pos_a, ep_after, cur_after

    def close(self) -> None:
        self.dataset.close()


# =============================================================================
# 3. Seamless Raw `.jsonl` Streaming Fallback (Zero RAM Blowup)
# =============================================================================


class StreamingJsonlPackedStream:
    """On-the-fly streaming JSONL -> Tekken-safe char-span tokenization -> packed `[B, seq_len]`.

    Never loads the full JSONL into memory; maintains only a tiny rolling pack buffer of
    1 chunk (`seq_len` tokens) and yields exact `(ids, wts_u8, pos_u16)` batches.
    """

    def __init__(
        self,
        jsonl_paths: Sequence[Union[str, Path]],
        tokenizer: Any,
        *,
        seq_len: int = 2048,
        overlap: int = 256,
        think_ground_weight: float = 3.0,
        skip_decontam: bool = False,
        seed: int = 42,
        epoch: int = 0,
        shard_cursor: int = 0,
    ) -> None:
        self.jsonl_paths = [Path(p) for p in jsonl_paths]
        for p in self.jsonl_paths:
            if not p.is_file():
                raise FileNotFoundError(f"JSONL file not found: {p}")
        self.tokenizer = tokenizer
        self.seq_len = int(seq_len)
        self.overlap = int(overlap)
        self.think_ground_weight = float(think_ground_weight)
        self.skip_decontam = bool(skip_decontam)
        self.seed = int(seed)
        self.epoch = max(0, int(epoch))
        self.shard_cursor = 0
        self.total_chunks = 0  # unknown a priori for streaming jsonl
        self._bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 1
        self._pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self._assert_zero_leak = None
        if not self.skip_decontam:
            from lumen.decontam_69 import assert_zero_leak

            self._assert_zero_leak = assert_zero_leak
        self._chunk_gen = self._iter_packed_chunks()
        if shard_cursor > 0:
            # Fast-forward to exact chunk cursor on resume
            for _ in range(int(shard_cursor)):
                next(self._chunk_gen)

    def _iter_episodes_forever(self) -> Iterator[Tuple[List[int], List[int], List[int]]]:
        while True:
            paths = list(self.jsonl_paths)
            rng = random.Random(_epoch_seed(self.seed, self.epoch))
            rng.shuffle(paths)
            yielded_any = False
            for path in paths:
                with path.open("r", encoding="utf-8") as fh:
                    for raw in fh:
                        line = raw.strip()
                        if not line:
                            continue
                        if self._assert_zero_leak is not None:
                            self._assert_zero_leak(line)
                        rec = json.loads(line)
                        if self._assert_zero_leak is not None:
                            self._assert_zero_leak(rec)
                        text, wspans = extract_episode_text_and_weighted_spans(
                            rec, think_ground_weight=self.think_ground_weight
                        )
                        if not text or not wspans:
                            continue
                        ids, lbls, wts = tokenize_episode_with_weights(
                            self.tokenizer, text, wspans, bos_id=self._bos_id
                        )
                        for w_ids, w_lbl, w_wts in slice_long_episode(
                            ids,
                            lbls,
                            wts,
                            max_seq_len=self.seq_len,
                            overlap=self.overlap,
                            bos_id=self._bos_id,
                        ):
                            if not any(lb != -100 for lb in w_lbl):
                                continue
                            # Enforce zero cross-doc prediction at position 0 of each doc
                            w_lbl[0] = -100
                            w_wts[0] = 0.0
                            wts_u8 = [
                                0 if (lb == -100 or w <= 0.0) else (3 if w > 1.5 else 1)
                                for lb, w in zip(w_lbl, w_wts)
                            ]
                            pos_u16 = list(range(len(w_ids)))
                            yielded_any = True
                            yield w_ids, wts_u8, pos_u16
            if not yielded_any:
                raise ValueError("No valid supervised episodes found in JSONL inputs")
            self.epoch += 1

    def _iter_packed_chunks(self) -> Iterator[Tuple[List[int], List[int], List[int]]]:
        L = self.seq_len
        cur_ids: List[int] = []
        cur_wts: List[int] = []
        cur_pos: List[int] = []

        for d_ids, d_wts, d_pos in self._iter_episodes_forever():
            d_len = len(d_ids)
            if cur_ids and len(cur_ids) + d_len > L:
                pad_n = L - len(cur_ids)
                if pad_n > 0:
                    cur_ids.extend([int(self._pad_id)] * pad_n)
                    cur_wts.extend([0] * pad_n)
                    cur_pos.extend([0] * pad_n)
                self.shard_cursor += 1
                yield cur_ids, cur_wts, cur_pos
                cur_ids, cur_wts, cur_pos = [], [], []
            cur_ids.extend(d_ids)
            cur_wts.extend(d_wts)
            cur_pos.extend(d_pos)
            if len(cur_ids) == L:
                self.shard_cursor += 1
                yield cur_ids, cur_wts, cur_pos
                cur_ids, cur_wts, cur_pos = [], [], []

    def next_batch_numpy(self, batch_size: int) -> Tuple[Any, Any, Any, int, int]:
        if not HAS_NUMPY:
            raise RuntimeError("NumPy is required for next_batch_numpy")
        L = self.seq_len
        ids_out = np.empty((batch_size, L), dtype=np.uint32)
        wts_out = np.empty((batch_size, L), dtype=np.uint8)
        pos_out = np.empty((batch_size, L), dtype=np.uint16)
        for bi in range(batch_size):
            c_ids, c_wts, c_pos = next(self._chunk_gen)
            ids_out[bi] = c_ids
            wts_out[bi] = c_wts
            pos_out[bi] = c_pos
        return ids_out, wts_out, pos_out, self.epoch, self.shard_cursor

    def close(self) -> None:
        if getattr(self, "_chunk_gen", None) is not None:
            try:
                self._chunk_gen.close()
            except Exception:
                pass


# =============================================================================
# 4. Async CPU Prefetch Pin-Memory Worker
# =============================================================================


class AsyncPinMemoryPrefetcher:
    """Background CPU prefetch worker producing pinned CUDA-ready batches with exact cursor tracking."""

    def __init__(
        self,
        stream: Union[MMapShardStream, StreamingJsonlPackedStream],
        *,
        batch_size: int,
        think_ground_weight: float = 3.0,
        pin_memory: bool = True,
        prefetch_batches: int = 4,
    ) -> None:
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required for AsyncPinMemoryPrefetcher")
        self.stream = stream
        self.batch_size = int(batch_size)
        self.think_ground_weight = float(think_ground_weight)
        self.pin_memory = bool(pin_memory and torch.cuda.is_available())
        self._q: "queue.Queue[Any]" = queue.Queue(maxsize=max(1, int(prefetch_batches)))
        self._stop = threading.Event()
        self._err: Optional[BaseException] = None
        self._thread = threading.Thread(
            target=self._worker_loop, name="m2x-mmap-prefetch", daemon=True
        )
        self._thread.start()

    def _build_tensors(
        self, ids_np: Any, wts_np: Any, pos_np: Any
    ) -> Tuple[Any, Any, Any, Any]:
        # `ids` is uint32 -> int64; `pos` is uint16 -> int64; `wts` is uint8 {0, 1, 3} -> float32
        ids_t = torch.from_numpy(ids_np.astype(np.int64, copy=False))
        pos_t = torch.from_numpy(pos_np.astype(np.int64, copy=False))
        wts_u8 = torch.from_numpy(wts_np)
        wts_f = wts_u8.to(torch.float32)
        if abs(self.think_ground_weight - 3.0) > 1e-6:
            wts_f = torch.where(wts_u8 == 3, torch.full_like(wts_f, self.think_ground_weight), wts_f)
        labels_t = torch.where(wts_u8 > 0, ids_t, torch.full_like(ids_t, -100))

        if self.pin_memory:
            ids_t = ids_t.pin_memory()
            labels_t = labels_t.pin_memory()
            wts_f = wts_f.pin_memory()
            pos_t = pos_t.pin_memory()
        return ids_t, labels_t, wts_f, pos_t

    def _worker_loop(self) -> None:
        try:
            while not self._stop.is_set():
                ids_np, wts_np, pos_np, ep_after, cur_after = self.stream.next_batch_numpy(
                    self.batch_size
                )
                tensors = self._build_tensors(ids_np, wts_np, pos_np)
                item = (tensors, ep_after, cur_after)
                while not self._stop.is_set():
                    try:
                        self._q.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:  # pragma: no cover
            self._err = exc
            try:
                self._q.put(None, timeout=0.5)
            except queue.Full:
                pass

    def next_batch(self, device: Any) -> Tuple[Any, Any, Any, Any, int, int]:
        item = self._q.get()
        if item is None or self._err is not None:
            raise RuntimeError(f"Prefetch worker failed: {self._err}") from self._err
        (ids_t, labels_t, wts_f, pos_t), ep_after, cur_after = item
        nb = bool(self.pin_memory and getattr(device, "type", "") == "cuda")
        return (
            ids_t.to(device, non_blocking=nb),
            labels_t.to(device, non_blocking=nb),
            wts_f.to(device, non_blocking=nb),
            pos_t.to(device, non_blocking=nb),
            ep_after,
            cur_after,
        )

    def close(self) -> None:
        self._stop.set()
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


# =============================================================================
# 5. WSD (Warmup-Stable-Decay) LR Schedule
# =============================================================================


def compute_wsd_lr(
    tokens_seen: int,
    *,
    total_tokens: int,
    warmup_tokens: int,
    decay_ratio: float = 0.15,
    peak_lr: float = 3e-5,
    min_lr: float = 3e-6,
) -> float:
    """Exact token-indexed Warmup-Stable-Decay (WSD) learning rate schedule.

    Phases:
      1. Warmup (`0 <= tokens_seen < warmup_tokens`): linear ramp `0 -> peak_lr`
      2. Stable (`warmup_tokens <= tokens_seen < decay_start`): flat plateau at `peak_lr`
      3. Decay  (`decay_start <= tokens_seen <= total_tokens`): cosine decay `peak_lr -> min_lr`
         where `decay_start = max(warmup_tokens, total_tokens - round(total_tokens * decay_ratio))`.
    """
    total = max(1, int(total_tokens))
    warmup = max(0, min(int(warmup_tokens), total))
    dr = max(0.0, min(1.0, float(decay_ratio)))
    decay_tokens = int(round(total * dr))
    decay_start = max(warmup, total - decay_tokens)

    t = max(0, int(tokens_seen))
    if warmup > 0 and t < warmup:
        return float(peak_lr) * (float(t) / float(warmup))
    if t < decay_start:
        return float(peak_lr)
    if t >= total or decay_start >= total:
        return float(min_lr)

    progress = float(t - decay_start) / float(max(1, total - decay_start))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr) + (float(peak_lr) - float(min_lr)) * cosine


# =============================================================================
# 6. Exact Resumable Checkpoint State (`trainer_state.json` + HF + Optimizer)
# =============================================================================


@dataclass
class TrainerState:
    version: int = 1
    tokens_seen: int = 0
    sup_tokens_seen: int = 0
    opt_step: int = 0
    micro_step: int = 0
    epoch: int = 0
    shard_cursor: int = 0
    total_chunks_per_epoch: int = 0
    seq_len: int = 2048
    seed: int = 42
    loss_ema: float = 0.0
    eot_loss_ema: float = 0.0
    last_lr: float = 0.0
    rng_state: Optional[Dict[str, Any]] = None
    wsd_config: Optional[Dict[str, Any]] = None
    timestamp_utc: str = ""


def _capture_python_rng_state() -> Dict[str, Any]:
    ver, internal, gauss = random.getstate()
    return {
        "python_version": int(ver),
        "python_internal": list(internal),
        "python_gauss": gauss,
    }


def _restore_python_rng_state(rng_dict: Optional[Mapping[str, Any]]) -> None:
    if not rng_dict:
        return
    if "python_internal" in rng_dict:
        state = (
            int(rng_dict.get("python_version", 3)),
            tuple(int(x) for x in rng_dict["python_internal"]),
            rng_dict.get("python_gauss"),
        )
        random.setstate(state)


def save_trainer_state(ckpt_dir: Union[str, Path], state: TrainerState) -> Path:
    """Atomically write `trainer_state.json` inside `ckpt_dir`."""
    cdir = Path(ckpt_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    payload = asdict(state)
    payload["timestamp_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if payload.get("rng_state") is None:
        payload["rng_state"] = _capture_python_rng_state()
    target = cdir / "trainer_state.json"
    tmp = cdir / "trainer_state.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return target


def load_trainer_state(ckpt_dir: Union[str, Path]) -> TrainerState:
    """Load `trainer_state.json` from a checkpoint directory."""
    cdir = resolve_resume_dir(ckpt_dir)
    state_path = cdir / "trainer_state.json"
    if not state_path.is_file():
        raise FileNotFoundError(f"trainer_state.json not found in {cdir}")
    raw = json.loads(state_path.read_text(encoding="utf-8"))
    return TrainerState(
        version=int(raw.get("version", 1)),
        tokens_seen=int(raw.get("tokens_seen", 0)),
        sup_tokens_seen=int(raw.get("sup_tokens_seen", 0)),
        opt_step=int(raw.get("opt_step", 0)),
        micro_step=int(raw.get("micro_step", 0)),
        epoch=int(raw.get("epoch", 0)),
        shard_cursor=int(raw.get("shard_cursor", 0)),
        total_chunks_per_epoch=int(raw.get("total_chunks_per_epoch", 0)),
        seq_len=int(raw.get("seq_len", 2048)),
        seed=int(raw.get("seed", 42)),
        loss_ema=float(raw.get("loss_ema", 0.0)),
        eot_loss_ema=float(raw.get("eot_loss_ema", 0.0)),
        last_lr=float(raw.get("last_lr", 0.0)),
        rng_state=raw.get("rng_state"),
        wsd_config=raw.get("wsd_config"),
        timestamp_utc=str(raw.get("timestamp_utc", "")),
    )


def resolve_resume_dir(path: Union[str, Path]) -> Path:
    """Resolve a direct checkpoint dir OR a run root containing `latest_checkpoint.json`."""
    p = Path(path)
    if (p / "trainer_state.json").is_file():
        return p
    latest_ptr = p / "latest_checkpoint.json"
    if latest_ptr.is_file():
        info = json.loads(latest_ptr.read_text(encoding="utf-8"))
        cdir = Path(info["checkpoint_dir"])
        if not cdir.is_absolute():
            cdir = p / cdir
        if cdir.is_dir():
            return cdir
    return p


def _unwrap_compiled_module(mod: Any) -> Any:
    while hasattr(mod, "_orig_mod"):
        mod = mod._orig_mod
    return mod


def _clean_state_dict_for_hf_save(model: Any, *, save_dtype: str = "bf16") -> Dict[str, Any]:
    """Extract clean HF state_dict (unwrapping `_orig_mod` & Float8/tensor subclasses)."""
    raw_model = _unwrap_compiled_module(model)
    out: Dict[str, Any] = {}
    for k, v in raw_model.state_dict().items():
        clean_k = k.replace("._orig_mod.", ".")
        t = v.detach()
        # Handle torchao / DTensor subclasses if present
        if hasattr(t, "to_local"):
            t = t.to_local()
        if hasattr(t, "dequantize") and not t.is_floating_point():
            t = t.dequantize()
        if save_dtype == "bf16" and t.is_floating_point():
            t = t.to(torch.bfloat16)
        elif save_dtype == "fp32" and t.is_floating_point():
            t = t.to(torch.float32)
        out[clean_k] = t.cpu()
    return out


def save_stream_checkpoint(
    model: Any,
    tokenizer: Any,
    optimizer: Any,
    state: TrainerState,
    ckpt_dir: Path,
    *,
    run_root: Optional[Path] = None,
    mode: str = "full",
    merge_lora: bool = False,
    save_dtype: str = "bf16",
    save_optimizer: bool = True,
) -> Path:
    """Save HF model weights + tokenizer + `trainer_state.json` + optional `optimizer.pt`."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_model = _unwrap_compiled_module(model)
    if mode == "lora" and merge_lora and hasattr(save_model, "merge_and_unload"):
        save_model = save_model.merge_and_unload()

    state_dict = _clean_state_dict_for_hf_save(save_model, save_dtype=save_dtype)
    save_model.save_pretrained(str(ckpt_dir), state_dict=state_dict, safe_serialization=True)
    del state_dict
    tokenizer.save_pretrained(str(ckpt_dir))

    state.rng_state = _capture_python_rng_state()
    save_trainer_state(ckpt_dir, state)

    if save_optimizer and optimizer is not None and HAS_TORCH:
        opt_payload: Dict[str, Any] = {
            "optimizer": optimizer.state_dict(),
            "torch_cpu_rng": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            opt_payload["torch_cuda_rng_all"] = torch.cuda.get_rng_state_all()
        tmp_opt = ckpt_dir / "optimizer.pt.tmp"
        torch.save(opt_payload, str(tmp_opt))
        os.replace(tmp_opt, ckpt_dir / "optimizer.pt")

    if run_root is not None:
        run_root.mkdir(parents=True, exist_ok=True)
        ptr = {
            "checkpoint_dir": str(ckpt_dir),
            "tokens_seen": state.tokens_seen,
            "opt_step": state.opt_step,
            "epoch": state.epoch,
            "shard_cursor": state.shard_cursor,
            "loss_ema": round(state.loss_ema, 6),
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        tmp_ptr = run_root / "latest_checkpoint.json.tmp"
        tmp_ptr.write_text(json.dumps(ptr, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_ptr, run_root / "latest_checkpoint.json")

    return ckpt_dir


# =============================================================================
# 7. Blackwell Optimizations (torchao FP8 + torch.compile + Chunked CE)
# =============================================================================


def check_torchao_fp8_available() -> Tuple[bool, str]:
    """Check whether `torchao.float8.convert_to_float8_training` is importable on CUDA."""
    if not HAS_TORCH or not torch.cuda.is_available():
        return False, "CUDA not available"
    try:
        from torchao.float8 import convert_to_float8_training  # noqa: F401

        return True, "torchao.float8 available"
    except Exception as exc:
        return False, f"torchao.float8 unavailable ({type(exc).__name__}: {exc})"


def apply_fp8_training(backbone: Any) -> Tuple[bool, str]:
    """Apply `torchao` FP8 linear training to Blackwell-compatible text backbone linears.

    Skips `lm_head`, embeddings, and any linear whose dimensions are not multiples of 16.
    Falls back cleanly to BF16 if `torchao` is missing or errors.
    """
    ok, msg = check_torchao_fp8_available()
    if not ok:
        print(f"[stream-sft] WARNING: --fp8 requested but {msg}; falling back to BF16.", flush=True)
        return False, msg

    try:
        from torchao.float8 import convert_to_float8_training

        cfg = None
        try:
            from torchao.float8 import Float8LinearConfig

            cfg = Float8LinearConfig.from_recipe_name("tensorwise")
        except Exception:
            try:
                from torchao.float8 import Float8LinearConfig

                cfg = Float8LinearConfig()
            except Exception:
                cfg = None

        def _module_filter(mod: Any, fqn: str) -> bool:
            if not isinstance(mod, nn.Linear):
                return False
            if "lm_head" in fqn or "embed" in fqn:
                return False
            return (mod.in_features % 16 == 0) and (mod.out_features % 16 == 0)

        if cfg is not None:
            try:
                convert_to_float8_training(
                    backbone, config=cfg, module_filter_fn=_module_filter
                )
            except TypeError:
                convert_to_float8_training(backbone, module_filter_fn=_module_filter)
        else:
            convert_to_float8_training(backbone, module_filter_fn=_module_filter)

        print("[stream-sft] Enabled Blackwell FP8 linear training via torchao.float8!", flush=True)
        return True, "fp8_enabled"
    except Exception as exc:
        warn = f"torchao FP8 conversion failed ({type(exc).__name__}: {exc}); falling back to BF16"
        print(f"[stream-sft] WARNING: {warn}", flush=True)
        return False, warn


def maybe_compile_backbone(
    backbone: Any,
    *,
    enable_compile: bool,
    compile_mode: str = "default",
) -> Tuple[Any, bool]:
    """Compile static-shape text backbone with `torch.compile`, gracefully falling back on error."""
    if not enable_compile or not HAS_TORCH or not hasattr(torch, "compile"):
        return backbone, False
    try:
        compiled = torch.compile(backbone, mode=compile_mode)
        print(f"[stream-sft] Compiled text backbone via torch.compile(mode={compile_mode!r})", flush=True)
        return compiled, True
    except Exception as exc:
        print(
            f"[stream-sft] WARNING: torch.compile failed ({type(exc).__name__}: {exc}); falling back to eager.",
            flush=True,
        )
        return backbone, False


def _chunked_lm_head_ce_core(
    lm_head: Any,
    h_c: Any,
    t_c: Any,
    w_c: Any,
    eot_token_id: int,
) -> Tuple[Any, Any, Any]:
    """Fused-friendly chunked `lm_head` + weighted CE + GPU-side `<eot>` stats (zero CPU sync)."""
    logits_c = lm_head(h_c).float()
    ce_c = F.cross_entropy(logits_c, t_c, reduction="none")
    w_ce = (ce_c * w_c).sum()
    if eot_token_id >= 0:
        eot_m = (t_c == eot_token_id)
        eot_cnt = eot_m.sum(dtype=torch.float32)
        eot_sum = torch.where(eot_m, ce_c.detach(), torch.zeros_like(ce_c)).sum()
    else:
        eot_cnt = torch.zeros((), dtype=torch.float32, device=h_c.device)
        eot_sum = torch.zeros((), dtype=torch.float32, device=h_c.device)
    return w_ce, eot_sum, eot_cnt


def maybe_compile_lm_head_ce(enable_compile: bool) -> Any:
    """Optionally torch.compile the chunked `lm_head` + CE core with `dynamic=True`."""
    if not enable_compile or not HAS_TORCH or not hasattr(torch, "compile"):
        return _chunked_lm_head_ce_core
    try:
        fn = torch.compile(_chunked_lm_head_ce_core, dynamic=True, mode="default")
        print("[stream-sft] Compiled chunked lm_head + weighted CE (dynamic=True)", flush=True)
        return fn
    except Exception as exc:
        print(
            f"[stream-sft] WARNING: chunked CE compile failed ({type(exc).__name__}: {exc}); using eager CE.",
            flush=True,
        )
        return _chunked_lm_head_ce_core


def resolve_liger_fused_ce(
    mode: str = "auto",
    *,
    lm_head: Optional[Any] = None,
    device: Optional[Any] = None,
) -> Tuple[str, Optional[Any]]:
    """Resolve `--fused-ce auto|liger|chunked` with a live CUDA smoke probe.

    Uses `liger_kernel.transformers.LigerFusedLinearCrossEntropyLoss(reduction='none')`
    on `lm_head` (131k vocab) to avoid materializing FP32 logits while preserving exact
    per-token `3x` `<think>` grounding weights & GPU-side `<eot>` loss monitoring.
    100% orthogonal to `torch.compile(backbone)` + `torchao.float8` (zero graph breaks).
    Falls back cleanly to compiled chunked CE on any incompatibility.
    """
    norm = str(mode or "auto").lower().strip()
    if norm not in ("auto", "liger", "chunked"):
        raise ValueError(f"Unsupported --fused-ce {mode!r}; expected auto|liger|chunked")
    if norm == "chunked" or not HAS_TORCH or not torch.cuda.is_available():
        return "chunked", None
    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss  # type: ignore

        sig = inspect.signature(LigerFusedLinearCrossEntropyLoss.__init__)
        if "reduction" not in sig.parameters:
            raise TypeError("LigerFusedLinearCrossEntropyLoss lacks reduction='none'")
        fn = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction="none")

        # Live 4-token forward+backward smoke probe on actual lm_head & GPU before training
        if lm_head is not None and hasattr(lm_head, "weight") and lm_head.weight is not None:
            w = lm_head.weight
            dev = device if device is not None else w.device
            h_probe = torch.zeros((4, int(w.shape[1])), device=dev, dtype=w.dtype, requires_grad=True)
            t_probe = torch.zeros((4,), device=dev, dtype=torch.long)
            wt_probe = torch.tensor([1.0, 3.0, 1.0, 1.0], device=dev, dtype=torch.float32)
            bias = getattr(lm_head, "bias", None)
            probe_amp = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if torch.cuda.is_bf16_supported()
                else nullcontext()
            )
            with probe_amp:
                ce_probe = fn(w, h_probe, t_probe, bias)
                if ce_probe.ndim != 1 or int(ce_probe.shape[0]) != 4:
                    raise RuntimeError(f"Expected per-token shape (4,), got {tuple(ce_probe.shape)}")
                probe_loss = (ce_probe.float() * wt_probe).sum() / wt_probe.sum()
            probe_loss.backward()
            w.grad = None
            if bias is not None:
                bias.grad = None
            del h_probe, t_probe, wt_probe, ce_probe, probe_loss

        print(
            "[stream-sft] Enabled Liger FusedLinearCrossEntropyLoss (reduction='none') on lm_head!",
            flush=True,
        )
        return "liger", fn
    except Exception as exc:
        if norm == "liger" or norm == "auto":
            print(
                f"[stream-sft] INFO: fused-ce={norm} -> Liger unavailable/incompatible "
                f"({type(exc).__name__}: {exc}); using compiled chunked CE.",
                flush=True,
            )
        return "chunked", None


def forward_stream_chunked_loss(
    model: Any,
    backbone: Optional[Any],
    lm_head: Optional[Any],
    input_ids: Any,
    labels: Any,
    weights: Any,
    position_ids: Any,
    *,
    eot_token_id: Optional[int] = None,
    ce_chunk_size: int = 2048,
    ce_core_fn: Optional[Any] = None,
    liger_ce_fn: Optional[Any] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Native causal SDPA forward + fused chunked weighted CE ONLY on supervised (`wts > 0`) tokens.

    Passing `attention_mask=None` dispatches directly to FlashAttention/cuDNN causal SDPA while
    `position_ids` resets RoPE cleanly at every packed document boundary.
    Returns GPU scalar tensors for `eot_sum_t` / `eot_cnt_t` to avoid mid-loop `.item()` syncs!
    """
    shift_labels = labels[:, 1:].contiguous()
    shift_weights = weights[:, 1:].contiguous()
    valid_mask = (shift_labels != -100) & (shift_weights > 0.0)

    valid_idx = valid_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    n_sup = int(valid_idx.numel())
    dev = input_ids.device
    if n_sup == 0:
        zero = torch.zeros((), dtype=torch.float32, device=dev, requires_grad=True)
        z0 = torch.zeros((), dtype=torch.float32, device=dev)
        return zero, {"sup_tokens": 0.0, "eot_sum_t": z0, "eot_cnt_t": z0, "eot_loss": 0.0, "eot_count": 0.0}

    flat_targets = shift_labels.reshape(-1).index_select(0, valid_idx)
    flat_weights = shift_weights.reshape(-1).index_select(0, valid_idx)
    weight_sum = flat_weights.sum().clamp_min(1e-8)
    eot_id_int = int(eot_token_id) if eot_token_id is not None else -1
    core = ce_core_fn if ce_core_fn is not None else _chunked_lm_head_ce_core

    if backbone is not None and lm_head is not None:
        out = backbone(
            input_ids=input_ids,
            attention_mask=None,
            position_ids=position_ids,
            use_cache=False,
        )
        hidden = out[0] if isinstance(out, tuple) else out.last_hidden_state
        shift_hidden = hidden[:, :-1, :].contiguous()
        flat_hidden = shift_hidden.reshape(-1, shift_hidden.shape[-1]).index_select(0, valid_idx)

        weighted_ce_sum = torch.zeros((), dtype=torch.float32, device=dev)
        eot_sum_t = torch.zeros((), dtype=torch.float32, device=dev)
        eot_cnt_t = torch.zeros((), dtype=torch.float32, device=dev)

        if liger_ce_fn is not None and hasattr(lm_head, "weight") and lm_head.weight is not None:
            w_head = lm_head.weight
            b_head = getattr(lm_head, "bias", None)
            ce_all = liger_ce_fn(
                w_head,
                flat_hidden.to(w_head.dtype).contiguous(),
                flat_targets,
                b_head,
            )
            weighted_ce_sum = (ce_all.float() * flat_weights).sum()
            if eot_id_int >= 0:
                eot_m = (flat_targets == eot_id_int)
                eot_cnt_t = eot_m.sum(dtype=torch.float32)
                ce_det = ce_all.detach().float()
                eot_sum_t = torch.where(eot_m, ce_det, torch.zeros_like(ce_det)).sum()
        else:
            chunk_sz = max(128, int(ce_chunk_size))
            for start in range(0, n_sup, chunk_sz):
                end = min(start + chunk_sz, n_sup)
                w_ce, e_sum, e_cnt = core(
                    lm_head,
                    flat_hidden[start:end],
                    flat_targets[start:end],
                    flat_weights[start:end],
                    eot_id_int,
                )
                weighted_ce_sum = weighted_ce_sum + w_ce
                eot_sum_t = eot_sum_t + e_sum
                eot_cnt_t = eot_cnt_t + e_cnt

        loss = weighted_ce_sum / weight_sum
    else:
        out = model(
            input_ids=input_ids,
            attention_mask=None,
            position_ids=position_ids,
            use_cache=False,
        )
        logits = out.logits[:, :-1, :].contiguous()
        flat_logits = logits.reshape(-1, logits.shape[-1]).index_select(0, valid_idx).float()
        ce = F.cross_entropy(flat_logits, flat_targets, reduction="none")
        loss = (ce * flat_weights).sum() / weight_sum

        if eot_id_int >= 0:
            eot_m = (flat_targets == eot_id_int)
            eot_cnt_t = eot_m.sum(dtype=torch.float32)
            eot_sum_t = torch.where(eot_m, ce.detach(), torch.zeros_like(ce)).sum()
        else:
            eot_cnt_t = torch.zeros((), dtype=torch.float32, device=dev)
            eot_sum_t = torch.zeros((), dtype=torch.float32, device=dev)

    return loss, {
        "sup_tokens": float(n_sup),
        "eot_sum_t": eot_sum_t,
        "eot_cnt_t": eot_cnt_t,
    }


def _build_fused_adamw(
    params: Sequence[Any],
    *,
    lr: float,
    weight_decay: float,
    device: Any,
) -> Any:
    kwargs: Dict[str, Any] = {
        "lr": float(lr),
        "betas": (0.9, 0.95),
        "eps": 1e-8,
        "weight_decay": float(weight_decay),
    }
    if getattr(device, "type", "") == "cuda":
        kwargs["fused"] = True
    try:
        return torch.optim.AdamW(params, **kwargs)
    except (TypeError, RuntimeError):
        kwargs.pop("fused", None)
        return torch.optim.AdamW(params, **kwargs)


# =============================================================================
# 8. `--bench-blackwell` Auto-Sweep Mode
# =============================================================================


def _make_synthetic_packed_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: Any,
    *,
    think_ground_weight: float = 3.0,
) -> Tuple[Any, Any, Any, Any]:
    """Build a realistic packed `[B, L]` batch (~55% supervised, ~15% 3x grounding, 4 docs/chunk)."""
    g = torch.Generator(device="cpu")
    g.manual_seed(1337)
    ids = torch.randint(10, max(100, min(vocab_size, 32000)), (batch_size, seq_len), generator=g, dtype=torch.long)

    # 4 packed documents per chunk with per-doc reset position_ids
    doc_len = max(1, seq_len // 4)
    pos_1d = torch.arange(seq_len, dtype=torch.long) % doc_len
    pos = pos_1d.unsqueeze(0).expand(batch_size, seq_len).contiguous()

    # ~45% env masked (0.0), ~40% assistant (1.0), ~15% <think> grounding (3.0)
    r = torch.rand((batch_size, seq_len), generator=g)
    wts = torch.zeros((batch_size, seq_len), dtype=torch.float32)
    wts[r > 0.45] = 1.0
    wts[r > 0.85] = float(think_ground_weight)
    # Mask position 0 of every packed document
    wts[:, pos_1d == 0] = 0.0
    labels = torch.where(wts > 0.0, ids, torch.full_like(ids, -100))
    return (
        ids.to(device, non_blocking=True),
        labels.to(device, non_blocking=True),
        wts.to(device, non_blocking=True),
        pos.to(device, non_blocking=True),
    )


def run_bench_blackwell(args: argparse.Namespace) -> Dict[str, Any]:
    """Sweep `(bs=4, 6, 8) x (eager, compile, fp8-if-avail)` for `--bench-steps` (default 10) steps."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for --bench-blackwell")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    batch_sizes = [int(x) for x in str(args.bench_batch_sizes).split(",") if x.strip()]
    if not batch_sizes:
        batch_sizes = [4, 6, 8]
    bench_steps = max(1, int(args.bench_steps))
    warmup_steps = 3
    seq_len = int(args.seq_len)

    fp8_avail, fp8_reason = check_torchao_fp8_available()
    modes: List[Tuple[str, bool, bool]] = [
        ("eager", False, False),
        ("compile", True, False),
    ]
    if fp8_avail:
        modes.append(("fp8_compile", True, True))
    else:
        print(f"[bench-blackwell] FP8 sweep skipped ({fp8_reason})", flush=True)

    amp_dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float32
    )
    amp_ctx_fn = (
        (lambda: torch.amp.autocast("cuda", dtype=amp_dtype))
        if (device.type == "cuda" and amp_dtype == torch.bfloat16)
        else (lambda: nullcontext())
    )

    results: List[Dict[str, Any]] = []
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(
        f"[bench-blackwell] Sweeping {len(modes)} modes x {batch_sizes} on {gpu_name} "
        f"(seq_len={seq_len}, steps={bench_steps}, master_fp32={args.master_fp32})...",
        flush=True,
    )

    for mode_name, use_compile, use_fp8 in modes:
        for bs in batch_sizes:
            cfg_name = f"{mode_name}_bs{bs}"
            print(f"[bench-blackwell] Testing {cfg_name}...", flush=True)
            model = None
            optimizer = None
            try:
                if device.type == "cuda":
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                if hasattr(torch, "_dynamo"):
                    try:
                        torch._dynamo.reset()
                    except Exception:
                        pass

                model, tokenizer = load_ministral_model_and_tokenizer(
                    args.model,
                    mode=args.mode,
                    master_fp32=args.master_fp32,
                    grad_checkpoint=args.grad_checkpoint,
                    lora_r=args.lora_r,
                    lora_alpha=args.lora_alpha,
                    device=device,
                )
                backbone, lm_head = _resolve_text_backbone_and_head(model)
                eot_id = _detect_eot_token_id(tokenizer)
                vocab_sz = int(getattr(tokenizer, "vocab_size", 32000) or 32000)

                fp8_active = False
                if use_fp8 and backbone is not None:
                    fp8_active, _ = apply_fp8_training(backbone)
                    if not fp8_active:
                        raise RuntimeError("FP8 conversion failed")

                compiled_active = False
                if use_compile and backbone is not None:
                    backbone, compiled_active = maybe_compile_backbone(
                        backbone, enable_compile=True, compile_mode=args.compile_mode
                    )

                trainable = [p for p in model.parameters() if p.requires_grad]
                optimizer = _build_fused_adamw(
                    trainable, lr=args.lr, weight_decay=args.weight_decay, device=device
                )
                input_ids, labels, weights, pos_ids = _make_synthetic_packed_batch(
                    bs, seq_len, vocab_sz, device, think_ground_weight=args.think_ground_weight
                )

                model.train()
                for _ in range(warmup_steps):
                    optimizer.zero_grad(set_to_none=True)
                    with amp_ctx_fn():
                        loss, _ = forward_stream_chunked_loss(
                            model,
                            backbone,
                            lm_head,
                            input_ids,
                            labels,
                            weights,
                            pos_ids,
                            eot_token_id=eot_id,
                            ce_chunk_size=args.ce_chunk_size,
                        )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
                    optimizer.step()

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                last_loss = 0.0
                for _ in range(bench_steps):
                    optimizer.zero_grad(set_to_none=True)
                    with amp_ctx_fn():
                        loss, _ = forward_stream_chunked_loss(
                            model,
                            backbone,
                            lm_head,
                            input_ids,
                            labels,
                            weights,
                            pos_ids,
                            eot_token_id=eot_id,
                            ce_chunk_size=args.ce_chunk_size,
                        )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
                    optimizer.step()
                    last_loss = float(loss.item())
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = max(time.perf_counter() - t0, 1e-6)
                tok_s = (bs * seq_len * bench_steps) / elapsed
                vram_gb = (
                    torch.cuda.max_memory_allocated() / (1024.0 ** 3)
                    if device.type == "cuda"
                    else 0.0
                )
                row = {
                    "config": cfg_name,
                    "batch_size": bs,
                    "compile": compiled_active,
                    "compile_mode": args.compile_mode if compiled_active else "",
                    "fp8": fp8_active,
                    "tok_per_s": round(tok_s, 1),
                    "step_ms": round(1000.0 * elapsed / bench_steps, 2),
                    "vram_gb": round(vram_gb, 2),
                    "last_loss": round(last_loss, 4),
                    "status": "ok",
                }
                print(
                    f"[bench-blackwell] {cfg_name:18s} | {tok_s:8.0f} tok/s | "
                    f"{row['step_ms']:6.1f} ms/step | VRAM {vram_gb:5.1f} GB",
                    flush=True,
                )
                results.append(row)
            except Exception as exc:
                is_oom = "out of memory" in str(exc).lower()
                status = "oom" if is_oom else "error"
                vram_gb = (
                    torch.cuda.max_memory_allocated() / (1024.0 ** 3)
                    if device.type == "cuda"
                    else 0.0
                )
                row = {
                    "config": cfg_name,
                    "batch_size": bs,
                    "compile": use_compile,
                    "compile_mode": args.compile_mode if use_compile else "",
                    "fp8": use_fp8,
                    "tok_per_s": 0.0,
                    "step_ms": 0.0,
                    "vram_gb": round(vram_gb, 2),
                    "status": status,
                    "error": f"{type(exc).__name__}: {str(exc)[:240]}",
                }
                print(
                    f"[bench-blackwell] {cfg_name:18s} | {status.upper()} | {row['error']}",
                    flush=True,
                )
                results.append(row)
            finally:
                del model, optimizer
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    ok_rows = [r for r in results if r["status"] == "ok"]
    best = max(ok_rows, key=lambda r: float(r["tok_per_s"])) if ok_rows else None
    summary = {
        "gpu": gpu_name,
        "seq_len": seq_len,
        "bench_steps": bench_steps,
        "master_fp32": bool(args.master_fp32),
        "fp8_available": fp8_avail,
        "fp8_note": fp8_reason,
        "results": results,
        "best": best,
    }

    print("\n================ BLACKWELL BENCHMARK SUMMARY ================", flush=True)
    for r in results:
        print(
            f"  {r['config']:18s}  status={r['status']:5s}  tok/s={r['tok_per_s']:8.1f}  "
            f"vram={r['vram_gb']:5.2f} GB  step_ms={r['step_ms']:6.1f}",
            flush=True,
        )
    if best is not None:
        print(
            f"  --> FASTEST ZERO-OOM: {best['config']} ({best['tok_per_s']:.0f} tok/s, "
            f"{best['vram_gb']:.2f} GB VRAM)",
            flush=True,
        )
    print("=============================================================\n", flush=True)

    if args.out_dir:
        out_p = Path(args.out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "bench_blackwell.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
    return summary


# =============================================================================
# 9. High-Throughput Streaming WSD SFT Training Loop
# =============================================================================


def _detect_input_kind(data_paths: Sequence[Path]) -> str:
    """Return `'mmap'` if paths are binary shard directories, else `'jsonl'`."""
    has_dir_shards = False
    has_jsonl = False
    for p in data_paths:
        if p.is_dir():
            if (p / "dataset_manifest.json").is_file() or any(p.glob("*.ids.u32")):
                has_dir_shards = True
            elif any(p.glob("*.jsonl")):
                has_jsonl = True
            else:
                raise FileNotFoundError(
                    f"Directory {p} contains neither `*.ids.u32` shards nor `*.jsonl` files"
                )
        elif p.is_file():
            if p.suffix.lower() == ".jsonl":
                has_jsonl = True
            elif p.name == "dataset_manifest.json" or p.name.endswith(".ids.u32"):
                has_dir_shards = True
            else:
                has_jsonl = True
        else:
            raise FileNotFoundError(f"Data path not found: {p}")
    if has_dir_shards and has_jsonl:
        raise ValueError("Cannot mix binary mmap shard dirs and raw .jsonl in a single --data call")
    return "mmap" if has_dir_shards else "jsonl"


def _expand_jsonl_paths(data_paths: Sequence[Path]) -> List[Path]:
    out: List[Path] = []
    for p in data_paths:
        if p.is_dir():
            out.extend(sorted(p.glob("*.jsonl")))
        else:
            out.append(p)
    return out


def _expand_shard_dirs(data_paths: Sequence[Path]) -> List[Path]:
    dirs: List[Path] = []
    seen = set()
    for p in data_paths:
        d = p if p.is_dir() else p.parent
        if d not in seen:
            seen.add(d)
            dirs.append(d)
    return dirs


def run_stream_sft(args: argparse.Namespace) -> Dict[str, Any]:
    """Full zero-RAM-blowup streaming SFT training loop with WSD schedule & exact resume."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for streaming SFT training")
    if not HAS_NUMPY:
        raise RuntimeError("NumPy is required for GPU streaming SFT training")
    if not args.data:
        raise ValueError("--data <shard_dir_or_jsonl> is required")
    if not args.out_dir:
        raise ValueError("--out-dir is required")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
        torch.cuda.reset_peak_memory_stats()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve optional resume checkpoint
    resume_dir: Optional[Path] = None
    resumed_state: Optional[TrainerState] = None
    if args.resume:
        cand = resolve_resume_dir(args.resume)
        if (cand / "trainer_state.json").is_file():
            resume_dir = cand
            resumed_state = load_trainer_state(resume_dir)
            print(
                f"[stream-sft] Resuming from {resume_dir} "
                f"(tokens_seen={resumed_state.tokens_seen:,}, opt_step={resumed_state.opt_step}, "
                f"epoch={resumed_state.epoch}, shard_cursor={resumed_state.shard_cursor})",
                flush=True,
            )
        else:
            print(
                f"[stream-sft] WARNING: --resume {args.resume} has no trainer_state.json; "
                f"starting fresh from --model {args.model}",
                flush=True,
            )

    model_load_path = str(resume_dir) if resume_dir is not None else str(args.model)

    seed = resumed_state.seed if resumed_state is not None else int(args.seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    t_start = time.perf_counter()
    print(
        f"[stream-sft] Loading {model_load_path} | mode={args.mode} | master_fp32={args.master_fp32} | "
        f"compile={args.compile} ({args.compile_mode}) | fp8={args.fp8} | "
        f"bs={args.batch_size}x{args.grad_accum} | seq_len={args.seq_len}",
        flush=True,
    )
    model, tokenizer = load_ministral_model_and_tokenizer(
        model_load_path,
        mode=args.mode,
        master_fp32=args.master_fp32,
        grad_checkpoint=args.grad_checkpoint,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        device=device,
    )
    eot_id = _detect_eot_token_id(tokenizer)
    raw_backbone, lm_head = _resolve_text_backbone_and_head(model)

    fp8_active = False
    if args.fp8 and raw_backbone is not None:
        fp8_active, _ = apply_fp8_training(raw_backbone)

    backbone = raw_backbone
    compile_active = False
    if args.compile and raw_backbone is not None:
        backbone, compile_active = maybe_compile_backbone(
            raw_backbone, enable_compile=True, compile_mode=args.compile_mode
        )
    fused_ce_backend, liger_ce_fn = resolve_liger_fused_ce(
        args.fused_ce, lm_head=lm_head, device=device
    )
    ce_core_fn = (
        _chunked_lm_head_ce_core
        if liger_ce_fn is not None
        else maybe_compile_lm_head_ce(enable_compile=bool(args.compile))
    )

    # Build zero-RAM streaming data source
    data_paths = [Path(p) for p in args.data]
    input_kind = _detect_input_kind(data_paths)
    init_epoch = resumed_state.epoch if resumed_state is not None else 0
    init_cursor = resumed_state.shard_cursor if resumed_state is not None else 0

    stream: Union[MMapShardStream, StreamingJsonlPackedStream]
    data_summary: Dict[str, Any]
    if input_kind == "mmap":
        shard_dirs = _expand_shard_dirs(data_paths)
        ds = MMapShardDataset(
            shard_dirs,
            expected_seq_len=args.seq_len if args.seq_len > 0 else None,
            max_open_shards=args.max_open_shards,
        )
        seq_len = ds.seq_len
        stream = MMapShardStream(ds, seed=seed, epoch=init_epoch, shard_cursor=init_cursor)
        data_summary = dict(ds.summary)
        data_summary["input_kind"] = "mmap"
        print(
            f"[stream-sft] Mounted MMap shards: {ds.summary['num_shards']} shards, "
            f"{ds.total_chunks:,} chunks, {ds.total_tokens:,} tokens (seq_len={seq_len})",
            flush=True,
        )
    else:
        jsonl_files = _expand_jsonl_paths(data_paths)
        seq_len = int(args.seq_len)
        stream = StreamingJsonlPackedStream(
            jsonl_files,
            tokenizer,
            seq_len=seq_len,
            overlap=args.overlap,
            think_ground_weight=args.think_ground_weight,
            skip_decontam=args.skip_decontam,
            seed=seed,
            epoch=init_epoch,
            shard_cursor=init_cursor,
        )
        data_summary = {
            "input_kind": "jsonl",
            "num_files": len(jsonl_files),
            "seq_len": seq_len,
        }
        print(
            f"[stream-sft] Mounted streaming JSONL fallback: {len(jsonl_files)} files (seq_len={seq_len})",
            flush=True,
        )

    bs = int(args.batch_size)
    ga = max(1, int(args.grad_accum))
    tokens_per_micro = bs * seq_len
    tokens_per_opt_step = tokens_per_micro * ga

    # Determine WSD token budget
    if args.total_tokens > 0:
        total_tokens = int(args.total_tokens)
    elif input_kind == "mmap":
        total_tokens = stream.total_chunks * seq_len * max(1, int(args.epochs))
    else:
        raise ValueError("Please specify --total-tokens when streaming from raw .jsonl")

    stop_at_tokens = int(args.stop_at_tokens) if args.stop_at_tokens > 0 else total_tokens
    stop_at_tokens = min(stop_at_tokens, total_tokens)

    if args.warmup_tokens > 0:
        warmup_tokens = int(args.warmup_tokens)
    else:
        warmup_tokens = max(tokens_per_opt_step, int(round(total_tokens * float(args.warmup_ratio))))

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    optimizer = _build_fused_adamw(
        trainable, lr=args.lr, weight_decay=args.weight_decay, device=device
    )

    # Restore optimizer & RNG state on resume
    if resume_dir is not None and resumed_state is not None:
        _restore_python_rng_state(resumed_state.rng_state)
        opt_pt = resume_dir / "optimizer.pt"
        if opt_pt.is_file():
            try:
                opt_payload = torch.load(str(opt_pt), map_location="cpu", weights_only=False)
                optimizer.load_state_dict(opt_payload["optimizer"])
                if "torch_cpu_rng" in opt_payload:
                    torch.set_rng_state(opt_payload["torch_cpu_rng"])
                if device.type == "cuda" and "torch_cuda_rng_all" in opt_payload:
                    try:
                        torch.cuda.set_rng_state_all(opt_payload["torch_cuda_rng_all"])
                    except Exception:
                        pass
                print(f"[stream-sft] Restored optimizer & RNG state from {opt_pt}", flush=True)
            except Exception as exc:
                print(
                    f"[stream-sft] WARNING: Failed to load optimizer.pt ({exc}); continuing with fresh AdamW state.",
                    flush=True,
                )

    tokens_seen = resumed_state.tokens_seen if resumed_state is not None else 0
    sup_tokens_seen = resumed_state.sup_tokens_seen if resumed_state is not None else 0
    opt_step = resumed_state.opt_step if resumed_state is not None else 0
    micro_step = resumed_state.micro_step if resumed_state is not None else 0
    cur_epoch = init_epoch
    cur_shard_cursor = init_cursor
    loss_ema = resumed_state.loss_ema if resumed_state is not None else 0.0
    eot_loss_ema = resumed_state.eot_loss_ema if resumed_state is not None else 0.0
    last_lr = resumed_state.last_lr if resumed_state is not None else 0.0

    save_every_tokens = max(0, int(args.save_every_tokens))
    next_save_tokens = (
        ((tokens_seen // save_every_tokens) + 1) * save_every_tokens
        if save_every_tokens > 0
        else 0
    )

    amp_dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float32
    )
    amp_ctx_factory = (
        (lambda: torch.amp.autocast("cuda", dtype=amp_dtype))
        if (device.type == "cuda" and amp_dtype == torch.bfloat16)
        else (lambda: nullcontext())
    )

    wsd_cfg = {
        "total_tokens": total_tokens,
        "warmup_tokens": warmup_tokens,
        "decay_ratio": float(args.decay_ratio),
        "peak_lr": float(args.lr),
        "min_lr": float(args.min_lr),
    }
    print(
        f"[stream-sft] WSD Schedule: total={total_tokens:,} tok | stop_at={stop_at_tokens:,} tok | "
        f"warmup={warmup_tokens:,} tok | decay_ratio={args.decay_ratio:.2f} | "
        f"lr={args.lr:.2e}->{args.min_lr:.2e} | step_tok={tokens_per_opt_step:,} | "
        f"save_every={save_every_tokens:,} tok | trainable={n_trainable:,}",
        flush=True,
    )

    prefetcher = AsyncPinMemoryPrefetcher(
        stream,
        batch_size=bs,
        think_ground_weight=args.think_ground_weight,
        pin_memory=(device.type == "cuda"),
        prefetch_batches=args.prefetch_batches,
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)

    t_train0 = time.perf_counter()
    t_log = t_train0
    tokens_at_start = tokens_seen
    log_tokens = 0
    log_sup_tokens = 0.0
    peak_tok_s = 0.0
    saved_ckpts: List[str] = []

    try:
        while tokens_seen < stop_at_tokens:
            if args.max_steps > 0 and opt_step >= args.max_steps:
                break

            step_loss_t = torch.zeros((), dtype=torch.float32, device=device)
            step_eot_sum_t = torch.zeros((), dtype=torch.float32, device=device)
            step_eot_cnt_t = torch.zeros((), dtype=torch.float32, device=device)
            step_sup_toks = 0.0
            micro_done = 0

            for _ in range(ga):
                input_ids, labels, weights, pos_ids, cur_epoch, cur_shard_cursor = (
                    prefetcher.next_batch(device)
                )
                try:
                    with amp_ctx_factory():
                        loss, m = forward_stream_chunked_loss(
                            model,
                            backbone,
                            lm_head,
                            input_ids,
                            labels,
                            weights,
                            pos_ids,
                            eot_token_id=eot_id,
                            ce_chunk_size=args.ce_chunk_size,
                            ce_core_fn=ce_core_fn,
                            liger_ce_fn=liger_ce_fn,
                        )
                except Exception as exc:
                    if liger_ce_fn is not None:
                        print(
                            f"[stream-sft] WARNING: Liger fused CE runtime error "
                            f"({type(exc).__name__}: {exc}); falling back to chunked CE.",
                            flush=True,
                        )
                        liger_ce_fn = None
                        fused_ce_backend = "chunked"
                        optimizer.zero_grad(set_to_none=True)
                        with amp_ctx_factory():
                            loss, m = forward_stream_chunked_loss(
                                model,
                                backbone,
                                lm_head,
                                input_ids,
                                labels,
                                weights,
                                pos_ids,
                                eot_token_id=eot_id,
                                ce_chunk_size=args.ce_chunk_size,
                                ce_core_fn=ce_core_fn,
                                liger_ce_fn=None,
                            )
                    elif compile_active and raw_backbone is not None:
                        print(
                            f"[stream-sft] WARNING: compiled backbone runtime error "
                            f"({type(exc).__name__}: {exc}); falling back to eager backbone.",
                            flush=True,
                        )
                        try:
                            torch._dynamo.reset()
                        except Exception:
                            pass
                        backbone = raw_backbone
                        ce_core_fn = _chunked_lm_head_ce_core
                        compile_active = False
                        optimizer.zero_grad(set_to_none=True)
                        with amp_ctx_factory():
                            loss, m = forward_stream_chunked_loss(
                                model,
                                backbone,
                                lm_head,
                                input_ids,
                                labels,
                                weights,
                                pos_ids,
                                eot_token_id=eot_id,
                                ce_chunk_size=args.ce_chunk_size,
                                ce_core_fn=ce_core_fn,
                            )
                    else:
                        raise

                (loss / float(ga)).backward()
                micro_step += 1
                micro_done += 1
                tokens_seen += tokens_per_micro
                log_tokens += tokens_per_micro
                sup_t = m["sup_tokens"]
                sup_tokens_seen += int(sup_t)
                step_sup_toks += sup_t
                log_sup_tokens += sup_t
                step_loss_t = step_loss_t + loss.detach()
                step_eot_sum_t = step_eot_sum_t + m["eot_sum_t"]
                step_eot_cnt_t = step_eot_cnt_t + m["eot_cnt_t"]

                if tokens_seen >= stop_at_tokens:
                    break

            step_loss_sum = float(step_loss_t.item())
            step_eot_sum = float(step_eot_sum_t.item())
            step_eot_cnt = float(step_eot_cnt_t.item())

            lr_now = compute_wsd_lr(
                tokens_seen,
                total_tokens=total_tokens,
                warmup_tokens=warmup_tokens,
                decay_ratio=args.decay_ratio,
                peak_lr=args.lr,
                min_lr=args.min_lr,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            last_lr = lr_now

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(trainable, float(args.grad_clip)).item()
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1

            step_loss = step_loss_sum / max(1, micro_done)
            loss_ema = step_loss if loss_ema == 0.0 else (0.95 * loss_ema + 0.05 * step_loss)
            if step_eot_cnt > 0:
                step_eot = step_eot_sum / step_eot_cnt
                eot_loss_ema = (
                    step_eot if eot_loss_ema == 0.0 else (0.95 * eot_loss_ema + 0.05 * step_eot)
                )

            if opt_step == 1 or (opt_step % int(args.log_every) == 0) or tokens_seen >= stop_at_tokens:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                now = time.perf_counter()
                dt = max(now - t_log, 1e-6)
                tok_s = log_tokens / dt
                sup_tok_s = log_sup_tokens / dt
                peak_tok_s = max(peak_tok_s, tok_s)
                vram_gb = (
                    torch.cuda.max_memory_allocated() / (1024.0 ** 3)
                    if device.type == "cuda"
                    else 0.0
                )
                rem_toks = max(0, stop_at_tokens - tokens_seen)
                avg_speed = max(1.0, (tokens_seen - tokens_at_start) / max(now - t_train0, 1e-6))
                eta_h = rem_toks / avg_speed / 3600.0
                pct = 100.0 * tokens_seen / max(1, total_tokens)
                print(
                    f"[stream-sft] tok={tokens_seen/1e6:7.2f}M/{total_tokens/1e6:.1f}M ({pct:5.1f}%) "
                    f"ep={cur_epoch} step={opt_step} loss={step_loss:.4f} (ema={loss_ema:.4f}) "
                    f"eot={eot_loss_ema:.4f} lr={lr_now:.2e} gnorm={grad_norm:.2f} "
                    f"tok/s={tok_s:6.0f} (sup={sup_tok_s:5.0f}) vram={vram_gb:4.1f}GB eta={eta_h:.2f}h",
                    flush=True,
                )
                log_tokens = 0
                log_sup_tokens = 0.0
                t_log = now

            if next_save_tokens > 0 and tokens_seen >= next_save_tokens and tokens_seen < stop_at_tokens:
                ckpt_tag = f"ckpt_tok_{tokens_seen // 1_000_000:05d}M"
                ckpt_path = out_dir / ckpt_tag
                st = TrainerState(
                    tokens_seen=tokens_seen,
                    sup_tokens_seen=sup_tokens_seen,
                    opt_step=opt_step,
                    micro_step=micro_step,
                    epoch=cur_epoch,
                    shard_cursor=cur_shard_cursor,
                    total_chunks_per_epoch=stream.total_chunks,
                    seq_len=seq_len,
                    seed=seed,
                    loss_ema=loss_ema,
                    eot_loss_ema=eot_loss_ema,
                    last_lr=last_lr,
                    wsd_config=wsd_cfg,
                )
                print(f"[stream-sft] Saving periodic checkpoint -> {ckpt_path} ...", flush=True)
                save_stream_checkpoint(
                    model,
                    tokenizer,
                    optimizer,
                    st,
                    ckpt_path,
                    run_root=out_dir,
                    mode=args.mode,
                    merge_lora=False,
                    save_dtype=args.save_dtype,
                    save_optimizer=args.save_optimizer,
                )
                saved_ckpts.append(str(ckpt_path))
                # Prune older rolling `ckpt_tok_*` dirs (keep last N) to prevent Colab disk ENOSPC.
                # Never touches `milestone_*`, the just-saved ckpt, or `--model` base dir.
                keep_n = int(getattr(args, "keep_last_ckpts", 2))
                if keep_n > 0:
                    model_ref = Path(args.model).resolve()
                    cur_ref = ckpt_path.resolve()
                    rolling = sorted(
                        p for p in out_dir.glob("ckpt_tok_*")
                        if p.is_dir() and (p / "trainer_state.json").is_file()
                    )
                    for old_p in rolling[:-keep_n]:
                        try:
                            if old_p.resolve() in (model_ref, cur_ref):
                                continue
                            shutil.rmtree(old_p)
                            print(f"[stream-sft] Pruned old rolling checkpoint -> {old_p.name}", flush=True)
                        except Exception as exc:
                            print(f"[stream-sft] WARN failed pruning {old_p.name}: {exc}", flush=True)
                while next_save_tokens <= tokens_seen:
                    next_save_tokens += save_every_tokens
    finally:
        prefetcher.close()
        stream.close()

    # Final / milestone checkpoint save
    elapsed_total = max(time.perf_counter() - t_start, 1e-6)
    elapsed_train = max(time.perf_counter() - t_train0, 1e-6)
    toks_this_run = max(0, tokens_seen - tokens_at_start)
    avg_tok_s = toks_this_run / elapsed_train
    vram_peak_gb = (
        torch.cuda.max_memory_allocated() / (1024.0 ** 3) if device.type == "cuda" else 0.0
    )

    final_ckpt_dir = Path(args.final_ckpt_dir) if args.final_ckpt_dir else out_dir
    final_state = TrainerState(
        tokens_seen=tokens_seen,
        sup_tokens_seen=sup_tokens_seen,
        opt_step=opt_step,
        micro_step=micro_step,
        epoch=cur_epoch,
        shard_cursor=cur_shard_cursor,
        total_chunks_per_epoch=stream.total_chunks,
        seq_len=seq_len,
        seed=seed,
        loss_ema=loss_ema,
        eot_loss_ema=eot_loss_ema,
        last_lr=last_lr,
        wsd_config=wsd_cfg,
    )
    print(f"[stream-sft] Saving checkpoint -> {final_ckpt_dir} (dtype={args.save_dtype})...", flush=True)
    save_stream_checkpoint(
        model,
        tokenizer,
        optimizer,
        final_state,
        final_ckpt_dir,
        run_root=out_dir,
        mode=args.mode,
        merge_lora=args.merge_lora,
        save_dtype=args.save_dtype,
        save_optimizer=args.save_optimizer,
    )
    saved_ckpts.append(str(final_ckpt_dir))

    metrics = {
        "model_loaded": model_load_path,
        "out_dir": str(out_dir),
        "final_ckpt_dir": str(final_ckpt_dir),
        "mode": args.mode,
        "master_fp32": bool(args.master_fp32),
        "compile_active": bool(compile_active),
        "compile_mode": args.compile_mode if compile_active else "",
        "fp8_active": bool(fp8_active),
        "grad_checkpoint": bool(args.grad_checkpoint),
        "trainable_params": n_trainable,
        "seq_len": seq_len,
        "batch_size": bs,
        "grad_accum": ga,
        "tokens_seen": tokens_seen,
        "tokens_this_run": toks_this_run,
        "sup_tokens_seen": sup_tokens_seen,
        "total_tokens": total_tokens,
        "stop_at_tokens": stop_at_tokens,
        "opt_step": opt_step,
        "epoch": cur_epoch,
        "shard_cursor": cur_shard_cursor,
        "loss_ema": round(loss_ema, 4),
        "eot_loss_ema": round(eot_loss_ema, 4),
        "last_lr": last_lr,
        "avg_tok_per_s": round(avg_tok_s, 1),
        "peak_tok_per_s": round(peak_tok_s, 1),
        "vram_peak_gb": round(vram_peak_gb, 2),
        "elapsed_train_s": round(elapsed_train, 2),
        "elapsed_total_s": round(elapsed_total, 2),
        "data_summary": data_summary,
        "saved_checkpoints": saved_ckpts,
    }
    (final_ckpt_dir / "train_stream_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[stream-sft] DONE: {json.dumps(metrics)}", flush=True)

    del model, optimizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics


# =============================================================================
# 10. CLI
# =============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="M2X High-Throughput Streaming MMap SFT Trainer (1B-15B tokens, Blackwell 96 GB)"
    )
    p.add_argument("--model", type=str, required=True, help="Base HF model path (e.g. v11_rl_r2_hf)")
    p.add_argument(
        "--data",
        type=str,
        nargs="*",
        default=[],
        help="Binary shard dir(s) (`shard_*.{ids.u32,wts.u8,pos.u16}`) OR raw `.jsonl` file(s)",
    )
    p.add_argument("--out-dir", type=str, default="", help="Run output directory")
    p.add_argument(
        "--final-ckpt-dir",
        type=str,
        default="",
        help="Optional explicit directory for the final/milestone checkpoint (defaults to --out-dir)",
    )
    p.add_argument(
        "--resume",
        type=str,
        default="",
        help="Resume from checkpoint dir (or run dir with latest_checkpoint.json)",
    )
    p.add_argument("--mode", choices=("full", "lora"), default="full")
    p.add_argument(
        "--master-fp32",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Keep FP32 master weights (default: False = BF16 weights for max Blackwell throughput)",
    )
    p.add_argument("--grad-checkpoint", action="store_true", default=False)
    p.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable torch.compile on static-shape text backbone (graceful eager fallback)",
    )
    p.add_argument(
        "--compile-mode",
        type=str,
        default="default",
        choices=("default", "reduce-overhead", "max-autotune-no-cudagraphs"),
    )
    p.add_argument(
        "--fp8",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable Blackwell FP8 linear training via torchao.float8 when installed (BF16 fallback)",
    )
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--overlap", type=int, default=256, help="JSONL fallback sliding-window overlap")
    p.add_argument("--batch-size", type=int, default=6, help="Micro-batch size (4..8 on Blackwell 96 GB)")
    p.add_argument("--grad-accum", type=int, default=16, help="Gradient accumulation steps")
    p.add_argument("--epochs", type=int, default=1, help="Default epochs if --total-tokens == 0")
    p.add_argument("--total-tokens", type=int, default=0, help="Total WSD token budget (e.g. 1200000000)")
    p.add_argument(
        "--stop-at-tokens",
        type=int,
        default=0,
        help="Stop cleanly & save checkpoint at this token milestone (0 = run to --total-tokens)",
    )
    p.add_argument("--warmup-tokens", type=int, default=0, help="WSD linear warmup tokens (0 = use --warmup-ratio)")
    p.add_argument("--warmup-ratio", type=float, default=0.02, help="Fallback warmup ratio if --warmup-tokens == 0")
    p.add_argument("--decay-ratio", type=float, default=0.15, help="WSD cosine cooldown fraction (default: 0.15)")
    p.add_argument("--lr", type=float, default=3e-5, help="Peak learning rate (default: 3e-5)")
    p.add_argument("--min-lr", type=float, default=3e-6, help="Final cooldown learning rate (default: 3e-6)")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--think-ground-weight", type=float, default=3.0)
    p.add_argument(
        "--fused-ce",
        choices=("auto", "liger", "chunked"),
        default="auto",
        help="lm_head weighted CE backend: auto (Liger FusedLinearCE if available else compiled chunked), liger, or chunked",
    )
    p.add_argument("--ce-chunk-size", type=int, default=2048)
    p.add_argument("--max-steps", type=int, default=0, help="Optional cap on optimizer steps (0 = unlimited)")
    p.add_argument(
        "--save-every-tokens",
        type=int,
        default=100_000_000,
        help="Save resumable HF + trainer_state checkpoint every N tokens (default: 100M)",
    )
    p.add_argument(
        "--keep-last-ckpts",
        type=int,
        default=2,
        help="Keep only the last N rolling `ckpt_tok_*` dirs on disk to avoid ENOSPC (0 = keep all, never deletes milestones)",
    )
    p.add_argument("--save-optimizer", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save-dtype", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--merge-lora", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--prefetch-batches", type=int, default=4)
    p.add_argument("--max-open-shards", type=int, default=128)
    p.add_argument("--skip-decontam", action="store_true", default=False)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--bench-blackwell",
        action="store_true",
        default=False,
        help="Sweep (bs=4, 6, 8) x (eager, compile, fp8-if-avail) and print fastest zero-OOM config",
    )
    p.add_argument("--bench-batch-sizes", type=str, default="4,6,8")
    p.add_argument("--bench-steps", type=int, default=10)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.bench_blackwell:
        run_bench_blackwell(args)
        return 0
    run_stream_sft(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
