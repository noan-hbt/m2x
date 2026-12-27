"""M2X-LUMEN Decontam-69 — Zero-Leak Name & Seed Guard (read-only over omega_v7).

Extends the legacy 58 reserved player names and 8 reserved seed ranges from
`omega_v7.decontamination` (imported strictly read-only) with the 11
DiamondBench v1 player names and seed range `(890000, 899999)`.

Public contract (`lumen/CONTRACTS.md`):
  - `DIAMONDBENCH_NAMES_11`
  - `RESERVED_NAMES_69` (69 unique lowercase names)
  - `RESERVED_SEED_RANGES_9` (9 non-overlapping inclusive ranges)
  - `SAFE_TRAIN_PLAYERS` (re-exported read-only from `omega_v7.decontamination`)
  - `VANILLA_MC_NAMES` (re-exported read-only from `omega_v7.decontamination`)
  - `find_leaks(text_or_record) -> dict`  # {"names": [...], "seeds": [...], "ok": bool}
  - `assert_zero_leak(text_or_record) -> None`
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any, Dict, List, Optional, Set, Tuple

from omega_v7 import decontamination as _legacy_decontam

# Read-only re-exports from legacy omega_v7/decontamination.py
RESERVED_PLAYER_NAMES: Tuple[str, ...] = _legacy_decontam.RESERVED_PLAYER_NAMES
RESERVED_SEED_RANGES: Tuple[Tuple[int, int], ...] = _legacy_decontam.RESERVED_SEED_RANGES
SAFE_TRAIN_PLAYERS: Tuple[str, ...] = _legacy_decontam.SAFE_TRAIN_PLAYERS
VANILLA_MC_NAMES: frozenset[str] = _legacy_decontam.VANILLA_MC_NAMES
normalize_text = _legacy_decontam.normalize_text

# ---------------------------------------------------------------------------
# DiamondBench v1 extension (+11 names, +1 seed range)
# ---------------------------------------------------------------------------

DIAMONDBENCH_NAMES_11: Tuple[str, ...] = (
    "Balthazar",
    "Diogene",
    "Eulalie",
    "Firmin",
    "Garance",
    "Hippolyte",
    "Isabeau",
    "Joffrey",
    "Leontine",
    "Melchior",
    "Nausicaa",
)

DIAMONDBENCH_SEED_RANGE: Tuple[int, int] = (890000, 899999)

RESERVED_NAMES_69: Tuple[str, ...] = tuple(
    normalize_text(name, fold_accents=True)
    for name in (RESERVED_PLAYER_NAMES + DIAMONDBENCH_NAMES_11)
)

RESERVED_SEED_RANGES_9: Tuple[Tuple[int, int], ...] = (
    RESERVED_SEED_RANGES + (DIAMONDBENCH_SEED_RANGE,)
)

PAIRED_SAFE_SEED_RANGE: Tuple[int, int] = (720000, 749999)


def _ranges_overlap(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def _verify_invariants() -> None:
    assert len(DIAMONDBENCH_NAMES_11) == 11, (
        f"Expected 11 DiamondBench names, got {len(DIAMONDBENCH_NAMES_11)}"
    )
    assert len(RESERVED_NAMES_69) == 69, (
        f"Expected 69 reserved names, got {len(RESERVED_NAMES_69)}"
    )
    assert len(set(RESERVED_NAMES_69)) == 69, "Duplicate names in RESERVED_NAMES_69"
    assert all(n == n.lower() and bool(n) for n in RESERVED_NAMES_69), (
        "All entries in RESERVED_NAMES_69 must be non-empty lowercase"
    )
    safe_lower = {normalize_text(n, fold_accents=True) for n in SAFE_TRAIN_PLAYERS}
    collision = safe_lower & set(RESERVED_NAMES_69)
    assert not collision, f"SAFE_TRAIN_PLAYERS collides with RESERVED_NAMES_69: {sorted(collision)}"

    assert len(RESERVED_SEED_RANGES_9) == 9, (
        f"Expected 9 reserved seed ranges, got {len(RESERVED_SEED_RANGES_9)}"
    )
    for i, r1 in enumerate(RESERVED_SEED_RANGES_9):
        assert r1[0] <= r1[1], f"Invalid seed range: {r1}"
        for r2 in RESERVED_SEED_RANGES_9[i + 1 :]:
            assert not _ranges_overlap(r1, r2), (
                f"Overlapping reserved seed ranges: {r1} vs {r2}"
            )
    for rr in RESERVED_SEED_RANGES_9:
        assert not _ranges_overlap(PAIRED_SAFE_SEED_RANGE, rr), (
            f"PAIRED_SAFE_SEED_RANGE {PAIRED_SAFE_SEED_RANGE} overlaps reserved range {rr}"
        )


_verify_invariants()

# ---------------------------------------------------------------------------
# Compiled matchers (NFKC + Cf-stripped + accent-folded + case-insensitive)
# ---------------------------------------------------------------------------

_RESERVED_NAME_SET: frozenset[str] = frozenset(RESERVED_NAMES_69)
_RESERVED_NAME_RE = re.compile(
    r"(?<![a-z])("
    + "|".join(sorted(RESERVED_NAMES_69, key=len, reverse=True))
    + r")(?![a-z])"
)
_PLAIN_SEED_RE = re.compile(r"(?<!\d)(?<!\d\.)(\d{6,10})(?!\d)")
_LABELED_SEED_RE = re.compile(
    r"(?:^|[^a-zA-Z0-9])(?:[a-zA-Z0-9_]*_)?seed(?:_[a-zA-Z0-9_]+)?['\"]?\s*[:=#]?\s*['\"]?"
    r"(0x[0-9a-fA-F]{5,8}\b|\d[\d_,\s]{5,13}\d)['\"]?",
    re.IGNORECASE,
)
_HEX_SEED_RE = re.compile(
    r"(?:^|[^a-zA-Z0-9])(?:[a-zA-Z0-9_]*_)?seed(?:_[a-zA-Z0-9_]+)?['\"]?\s*[:=#]?\s*['\"]?"
    r"0x([0-9a-fA-F]{5,8})\b['\"]?",
    re.IGNORECASE,
)
_SURROGATE_PAIR_RE = re.compile(
    r"\\+u([dD][89a-bA-B][0-9a-fA-F]{2})\\+u([dD][c-fC-F][0-9a-fA-F]{2})"
)
_UNICODE_ESCAPE_4_RE = re.compile(r"\\+u([0-9a-fA-F]{4})")
_UNICODE_ESCAPE_8_RE = re.compile(r"\\+U([0-9a-fA-F]{8})")


def _decode_unicode_escapes(text: str) -> str:
    """Decode single or multi-escaped JSON/Python unicode escapes (\\uXXXX, surrogate pairs, \\UXXXXXXXX)."""
    if not text or ("\\u" not in text and "\\U" not in text):
        return text

    def _repl_pair(m: re.Match[str]) -> str:
        hi = int(m.group(1), 16)
        lo = int(m.group(2), 16)
        cp = 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
        return chr(cp)

    def _repl_u4(m: re.Match[str]) -> str:
        cp = int(m.group(1), 16)
        if 0xD800 <= cp <= 0xDFFF:
            return m.group(0)
        return chr(cp)

    def _repl_u8(m: re.Match[str]) -> str:
        cp = int(m.group(1), 16)
        if cp > 0x10FFFF or (0xD800 <= cp <= 0xDFFF):
            return m.group(0)
        return chr(cp)

    out = text
    for _ in range(3):
        if "\\u" not in out and "\\U" not in out:
            break
        prev = out
        out = _SURROGATE_PAIR_RE.sub(_repl_pair, out)
        out = _UNICODE_ESCAPE_4_RE.sub(_repl_u4, out)
        out = _UNICODE_ESCAPE_8_RE.sub(_repl_u8, out)
        if out == prev:
            break
    return out


def _strip_cf(s: str) -> str:
    return "".join(ch for ch in s if unicodedata.category(ch) != "Cf")


def is_reserved_seed_9(seed: Any) -> bool:
    """Return True iff `seed` (int, integer-valued float, or numeric string) lies in any of the 9 reserved ranges."""
    if isinstance(seed, bool) or seed is None:
        return False
    val: Optional[int] = None
    if isinstance(seed, int):
        val = seed
    elif isinstance(seed, float):
        if math.isfinite(seed) and seed.is_integer():
            val = int(seed)
    elif isinstance(seed, str):
        decoded = _decode_unicode_escapes(seed)
        s = (
            _strip_cf(unicodedata.normalize("NFKC", decoded))
            .strip()
            .replace("_", "")
            .replace(",", "")
            .replace(" ", "")
        )
        if s.isdigit():
            val = int(s)
        elif s.lower().startswith("0x"):
            try:
                val = int(s, 16)
            except ValueError:
                return False
    if val is None:
        return False
    return any(lo <= val <= hi for lo, hi in RESERVED_SEED_RANGES_9)


def is_safe_train_seed(seed: int, *, seed_range: Tuple[int, int] = PAIRED_SAFE_SEED_RANGE) -> bool:
    """Return True iff `seed` is an int inside `seed_range` and disjoint from all 9 reserved ranges."""
    if not isinstance(seed, int) or isinstance(seed, bool):
        return False
    if is_reserved_seed_9(seed):
        return False
    return seed_range[0] <= seed <= seed_range[1]


def find_reserved_names(text: str) -> List[str]:
    """Find reserved names in `text` (unicode-escape decode + NFKC + Cf-strip + accent-fold + lowercase word boundaries).

    Vanilla Minecraft 1.21.11 item/block/entity/biome identifiers from
    `VANILLA_MC_NAMES` are explicitly protected from false positives.
    """
    if not text:
        return []
    decoded = _decode_unicode_escapes(str(text))
    norm = normalize_text(decoded, fold_accents=True)
    hits: Set[str] = set()
    n = len(norm)
    for m in _RESERVED_NAME_RE.finditer(norm):
        start, end = m.span(1)
        left = start
        while left > 0 and (norm[left - 1].isalnum() or norm[left - 1] in "_:"):
            left -= 1
        right = end
        while right < n and (norm[right].isalnum() or norm[right] in "_:"):
            right += 1
        enclosing = norm[left:right]
        bare = enclosing[10:] if enclosing.startswith("minecraft:") else enclosing
        if enclosing in VANILLA_MC_NAMES or bare in VANILLA_MC_NAMES:
            continue
        hits.add(m.group(1))
    return sorted(hits)


def find_reserved_seeds(text: str) -> List[int]:
    """Find decimal (or labeled formatted/hex) seeds in `RESERVED_SEED_RANGES_9` inside `text`."""
    if not text:
        return []
    decoded = _decode_unicode_escapes(str(text))
    norm = _strip_cf(unicodedata.normalize("NFKC", decoded))
    hits: Set[int] = set()

    for m in _PLAIN_SEED_RE.finditer(norm):
        val = int(m.group(1))
        if any(lo <= val <= hi for lo, hi in RESERVED_SEED_RANGES_9):
            hits.add(val)

    for m in _LABELED_SEED_RE.finditer(norm):
        raw_val = m.group(1).strip()
        if raw_val.lower().startswith("0x"):
            try:
                val = int(raw_val, 16)
            except ValueError:
                continue
            if any(lo <= val <= hi for lo, hi in RESERVED_SEED_RANGES_9):
                hits.add(val)
        else:
            digits = re.sub(r"[\s_,]+", "", raw_val)
            if digits.isdigit():
                val = int(digits)
                if any(lo <= val <= hi for lo, hi in RESERVED_SEED_RANGES_9):
                    hits.add(val)

    for m in _HEX_SEED_RE.finditer(norm):
        val = int(m.group(1), 16)
        if any(lo <= val <= hi for lo, hi in RESERVED_SEED_RANGES_9):
            hits.add(val)

    return sorted(hits)


def _walk_value(obj: Any, names: Set[str], seeds: Set[int]) -> None:
    """Iterative traversal with visited-container cycle guard (zero RecursionError)."""
    stack: List[Any] = [obj]
    visited: Set[int] = set()
    while stack:
        cur = stack.pop()
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if any(lo <= cur <= hi for lo, hi in RESERVED_SEED_RANGES_9):
                seeds.add(cur)
            continue
        if isinstance(cur, float):
            if math.isfinite(cur) and cur.is_integer():
                ival = int(cur)
                if any(lo <= ival <= hi for lo, hi in RESERVED_SEED_RANGES_9):
                    seeds.add(ival)
            continue
        if isinstance(cur, str):
            names.update(find_reserved_names(cur))
            seeds.update(find_reserved_seeds(cur))
            continue
        if isinstance(cur, dict):
            cid = id(cur)
            if cid in visited:
                continue
            visited.add(cid)
            for k, v in cur.items():
                stack.append(v)
                stack.append(k)
            continue
        if isinstance(cur, (list, tuple, set, frozenset)):
            cid = id(cur)
            if cid in visited:
                continue
            visited.add(cid)
            for item in cur:
                stack.append(item)


def find_leaks(text_or_record: Any) -> Dict[str, Any]:
    """Inspect a string, int, list, or nested record dict for reserved names or seeds.

    Returns:
      {"names": list[str], "seeds": list[int], "ok": bool}
    """
    names: Set[str] = set()
    seeds: Set[int] = set()
    _walk_value(text_or_record, names, seeds)
    sorted_names = sorted(names)
    sorted_seeds = sorted(seeds)
    return {
        "names": sorted_names,
        "seeds": sorted_seeds,
        "ok": (not sorted_names) and (not sorted_seeds),
    }


def assert_zero_leak(text_or_record: Any) -> None:
    """Raise ValueError if any of the 69 reserved names or 9 reserved seed ranges leak."""
    res = find_leaks(text_or_record)
    if not res["ok"]:
        raise ValueError(
            f"Decontam-69 leak detected: names={res['names']}, seeds={res['seeds']}"
        )


__all__ = [
    "DIAMONDBENCH_NAMES_11",
    "DIAMONDBENCH_SEED_RANGE",
    "PAIRED_SAFE_SEED_RANGE",
    "RESERVED_NAMES_69",
    "RESERVED_PLAYER_NAMES",
    "RESERVED_SEED_RANGES",
    "RESERVED_SEED_RANGES_9",
    "SAFE_TRAIN_PLAYERS",
    "VANILLA_MC_NAMES",
    "assert_zero_leak",
    "find_leaks",
    "find_reserved_names",
    "find_reserved_seeds",
    "is_reserved_seed_9",
    "is_safe_train_seed",
    "normalize_text",
]
