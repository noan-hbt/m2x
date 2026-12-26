"""M2X OMEGA v7 — Authoritative Zero-Leak Decontamination & Deduplication Engine.

Single source of truth for partition disjointness across all M2X OMEGA v7 pipelines
(SFT, mid-training, DPO, RL, live replay, GGUF imatrix calibration).

Enforces:
  1. Disjoint seed ranges (metadata + decimal seeds embedded in text, NFKC normalized).
  2. All 30 reserved benchmark/demo player names (NFKC + accent-folded + case-insensitive,
     with vanilla Minecraft 1.21.11 item/block/entity/biome name protection).
  3. Dynamic read-only indexing of frozen benchmarks:
       - sft/bench_orders.json
       - bench/ (scenarios.py, eval_m2x_comprehensive.py, night.py, data/*.jsonl)
       - bench_hard/ (run_hard_bench.py)
       - bench_omega/ (automatically indexed when present)
       - omega_v7/demo.py
  4. Exact & normalized/paraphrase matching against frozen benchmark orders.
  5. Canonical trajectory & scenario fingerprinting (with relative coordinates and
     canonicalized player slots).
  6. 128-permutation MinHash on 5-word shingles (after stripping DSL boilerplate) with
     exact Jaccard >= 0.80 or containment >= 0.90 against indexed benchmark fixtures AND
     intra-corpus deduplication preserving intentional counterfactual twins sharing
     `cluster_id`.

CLI usage:
    sim/.venv/Scripts/python.exe omega_v7/decontamination.py \\
        --input data/raw.jsonl --output data/clean.jsonl --report reports/decontam.json
"""

from __future__ import annotations

import argparse
import array
import ast
import hashlib
import json
import random
import time
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# 1. AUTHORITATIVE DISJOINT REGISTRIES (§8 of M2X_OMEGA_V7_PLAN.md)
# ---------------------------------------------------------------------------

RESERVED_SEED_RANGES: Tuple[Tuple[int, int], ...] = (
    (900000, 999999),          # frozen bench/
    (810000, 819999),          # bench/eval_m2x_comprehensive.py
    (750000, 759999),          # bench_hard/ (v1)
    (850000, 859999),          # bench_omega/ (v2 Sim + Live)
    (860000, 869999),          # bench_omega_v3/ (v3 Friction + Groundedness)
    (870000, 879999),          # bench_omega_v4/ (v4 Disjoint Holdout)
    (880000, 889999),          # bench_omega_v5/ (v5 Counterfactual Holdout)
    (3918172127, 3918172127),  # omega_v7/demo.py
)

TRAIN_SFT_SEED_RANGE: Tuple[int, int] = (100000, 599999)
TRAIN_SFT_EXTENDED_SEED_RANGE: Tuple[int, int] = (1000000, 1999999)
TRAIN_RL_SEED_RANGE: Tuple[int, int] = (600000, 749999)

RESERVED_PLAYER_NAMES_BY_SUITE: Dict[str, Tuple[str, ...]] = {
    "bench": ("Lina", "Tomy", "Sam", "Kev"),
    "eval_m2x_comprehensive": (
        "Camille", "Remy", "Eva", "Lucas", "Clara", "Paul", "Emma", "Alice", "Bob",
    ),
    "bench_hard": (
        "Kilian", "Solene", "Bastien", "Romane", "Yanis", "Manon", "Dorian", "Aline",
    ),
    "demo": ("Lou",),
    "bench_omega": (
        "Thibault", "Oceane", "Mathis", "Clemence", "Gabin", "Agathe", "Corentin", "Margot",
    ),
    "bench_omega_v3": (
        "Benoit", "Salome", "Valentin", "Capucine", "Florent", "Elise", "Maxime", "Helene",
    ),
    "bench_omega_v4": (
        "Adrien", "Brune", "Cedric", "Daphne", "Emilien", "Fantine", "Gaspard", "Hortense",
    ),
    "bench_omega_v5": (
        "Isaure", "Cyprien", "Maelys", "Titouan", "Zelie", "Wassim",
        "Perrine", "Ulysse", "Kenza", "Anatole", "Sixtine", "Gwenael",
    ),
}

RESERVED_PLAYER_NAMES: Tuple[str, ...] = tuple(
    name
    for suite_names in RESERVED_PLAYER_NAMES_BY_SUITE.values()
    for name in suite_names
)

SAFE_TRAIN_PLAYERS: Tuple[str, ...] = (
    "Noan", "Alex", "Leo", "Maya", "Theo", "Chloe", "Nora", "Enzo",
    "Jade", "Milo", "Sora", "Nolan", "Ines", "Liam", "Zoe", "Hugo",
)


def _ranges_overlap(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def _verify_registry_invariants() -> None:
    assert len(RESERVED_PLAYER_NAMES) == 58, f"Expected 58 reserved names, got {len(RESERVED_PLAYER_NAMES)}"
    lower_reserved = [n.lower() for n in RESERVED_PLAYER_NAMES]
    assert len(set(lower_reserved)) == 58, "Duplicate reserved player names detected"
    lower_safe = {n.lower() for n in SAFE_TRAIN_PLAYERS}
    collision = lower_safe & set(lower_reserved)
    assert not collision, f"Train/bench player collision: {collision}"

    train_ranges = (TRAIN_SFT_SEED_RANGE, TRAIN_SFT_EXTENDED_SEED_RANGE, TRAIN_RL_SEED_RANGE)
    for tr in train_ranges:
        for rr in RESERVED_SEED_RANGES:
            assert not _ranges_overlap(tr, rr), f"Seed range overlap: {tr} vs {rr}"
    for i, r1 in enumerate(RESERVED_SEED_RANGES):
        for r2 in RESERVED_SEED_RANGES[i + 1 :]:
            assert not _ranges_overlap(r1, r2), f"Reserved seed ranges overlap: {r1} vs {r2}"


_verify_registry_invariants()

# ---------------------------------------------------------------------------
# 2. VANILLA MINECRAFT 1.21.11 NAMES (NEVER BANNED AS PLAYER NAMES)
# ---------------------------------------------------------------------------


def _load_vanilla_mc_names(root: Path = ROOT) -> frozenset[str]:
    names: Set[str] = set()
    p = root / "dsl" / "names.json"
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            for v in data.values():
                if isinstance(v, list):
                    for item in v:
                        if isinstance(item, str):
                            low = item.lower()
                            names.add(low)
                            names.add(f"minecraft:{low}")
        except Exception:
            pass
    # Common vanilla identifiers / synthetic refs that may appear in streams
    names.update({"fishing_bobber", "area_effect_cloud", "minecraft:fishing_bobber", "minecraft:area_effect_cloud"})
    return frozenset(names)


VANILLA_MC_NAMES: frozenset[str] = _load_vanilla_mc_names(ROOT)

# ---------------------------------------------------------------------------
# 3. TEXT NORMALIZATION & TOKENIZATION
# ---------------------------------------------------------------------------

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WORD_RE = re.compile(r"[a-z0-9_]+")
_TYPO_TRANS = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201b": "'",
    "\u02bc": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u00a0": " ",
})


def _strip_cf(s: str) -> str:
    """Remove invisible Unicode format/zero-width characters (category Cf)."""
    return "".join(ch for ch in s if unicodedata.category(ch) != "Cf")


def _fold_accents(s: str) -> str:
    decomposed = unicodedata.normalize("NFD", s)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", stripped)


def normalize_text(s: str, *, fold_accents: bool = True) -> str:
    """Normalize text with NFKC, zero-width stripping, optional accent-folding, lowercase, collapsed whitespace."""
    if not s:
        return ""
    out = unicodedata.normalize("NFKC", str(s))
    out = _strip_cf(out).translate(_TYPO_TRANS)
    if fold_accents:
        out = _fold_accents(out)
    out = out.lower()
    out = _WS_RE.sub(" ", out).strip()
    return out


def normalize_order(s: str) -> str:
    """Normalize a chat/order utterance for exact & fuzzy matching against frozen bench orders."""
    base = normalize_text(s, fold_accents=True)
    # Replace punctuation/apostrophes/underscores with spaces so "t'as" == "t as"
    cleaned = _PUNCT_RE.sub(" ", base).replace("_", " ")
    return _WS_RE.sub(" ", cleaned).strip()


# ---------------------------------------------------------------------------
# 4. SEED & RESERVED PLAYER NAME DETECTION
# ---------------------------------------------------------------------------

_RESERVED_NAME_MAP: Dict[str, str] = {
    normalize_text(name, fold_accents=True): name for name in RESERVED_PLAYER_NAMES
}
_RESERVED_NAME_RE = re.compile(
    r"(?<![a-z])(" + "|".join(sorted(_RESERVED_NAME_MAP.keys(), key=len, reverse=True)) + r")(?![a-z])"
)
_IDENT_SPAN_RE = re.compile(r"[a-z0-9_:]+")

_PLAIN_SEED_RE = re.compile(r"(?<!\d)(\d{6,10})(?!\d)")
_LABELED_SEED_RE = re.compile(r"\bseed\s*[:=#]?\s*(\d[\d_,\s]{5,13}\d)", re.IGNORECASE)
_HEX_SEED_RE = re.compile(r"\bseed\s*[:=#]?\s*0x([0-9a-fA-F]{5,8})\b", re.IGNORECASE)

_TEXT_FIELD_KEYS = frozenset({
    "text", "stream", "windows", "prompt", "completion", "chosen", "rejected",
    "prompt_a", "prompt_b", "lines", "turns",
})


def is_reserved_seed(seed: Any) -> bool:
    """Return True iff `seed` (int or numeric string) falls in any reserved benchmark/demo seed range."""
    if isinstance(seed, bool) or seed is None:
        return False
    val: Optional[int] = None
    if isinstance(seed, int):
        val = seed
    elif isinstance(seed, str):
        s = _strip_cf(unicodedata.normalize("NFKC", seed)).strip().replace("_", "").replace(",", "").replace(" ", "")
        if s.isdigit():
            val = int(s)
        elif s.lower().startswith("0x"):
            try:
                val = int(s, 16)
            except ValueError:
                return False
    if val is None:
        return False
    return any(lo <= val <= hi for lo, hi in RESERVED_SEED_RANGES)


def is_valid_train_seed(seed: int, split: str = "sft") -> bool:
    """Return True if `seed` belongs to the authorized training seed range for `split` ('sft' or 'rl')."""
    if not isinstance(seed, int) or isinstance(seed, bool):
        return False
    if is_reserved_seed(seed):
        return False
    if split == "rl":
        return TRAIN_RL_SEED_RANGE[0] <= seed <= TRAIN_RL_SEED_RANGE[1]
    return (
        (TRAIN_SFT_SEED_RANGE[0] <= seed <= TRAIN_SFT_SEED_RANGE[1])
        or (TRAIN_SFT_EXTENDED_SEED_RANGE[0] <= seed <= TRAIN_SFT_EXTENDED_SEED_RANGE[1])
    )


def find_reserved_seeds_in_text(text: str) -> List[int]:
    """Scan text (NFKC normalized) for decimal (or labeled formatted/hex) seeds in RESERVED_SEED_RANGES."""
    if not text:
        return []
    norm = _strip_cf(unicodedata.normalize("NFKC", str(text)))
    found: Set[int] = set()

    for m in _PLAIN_SEED_RE.finditer(norm):
        val = int(m.group(1))
        if any(lo <= val <= hi for lo, hi in RESERVED_SEED_RANGES):
            found.add(val)

    for m in _LABELED_SEED_RE.finditer(norm):
        digits = re.sub(r"[\s_,]+", "", m.group(1))
        if digits.isdigit():
            val = int(digits)
            if any(lo <= val <= hi for lo, hi in RESERVED_SEED_RANGES):
                found.add(val)

    for m in _HEX_SEED_RE.finditer(norm):
        val = int(m.group(1), 16)
        if any(lo <= val <= hi for lo, hi in RESERVED_SEED_RANGES):
            found.add(val)

    return sorted(found)


def find_reserved_player_names(text: str) -> List[str]:
    """Find reserved player names in text (NFKC + accent-folded + case-insensitive), ignoring vanilla MC names."""
    if not text:
        return []
    norm = normalize_text(text, fold_accents=True)
    hits: Set[str] = set()
    n = len(norm)

    for m in _RESERVED_NAME_RE.finditer(norm):
        start, end = m.span(1)
        # Expand to enclosing identifier token (e.g., minecraft:fishing_bobber)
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
        hits.add(_RESERVED_NAME_MAP[m.group(1)])

    return sorted(hits)


def _extract_metadata_seeds(obj: Any, *, key_hint: str = "") -> List[int]:
    """Recursively scan metadata fields for reserved seeds (skipping raw stream text fields)."""
    hits: List[int] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in _TEXT_FIELD_KEYS:
                continue
            if "seed" in kl:
                if isinstance(v, (list, tuple)):
                    for item in v:
                        if is_reserved_seed(item):
                            hits.append(int(str(item).strip().replace("_", "").replace(",", ""), 0) if isinstance(item, str) else int(item))
                elif is_reserved_seed(v):
                    hits.append(int(str(v).strip().replace("_", "").replace(",", ""), 0) if isinstance(v, str) else int(v))
            elif isinstance(v, (dict, list)):
                hits.extend(_extract_metadata_seeds(v, key_hint=kl))
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                hits.extend(_extract_metadata_seeds(item, key_hint=key_hint))
            elif "seed" in key_hint and is_reserved_seed(item):
                hits.append(int(item) if isinstance(item, int) else int(str(item).strip()))
    return sorted(set(hits))


def _extract_metadata_strings(obj: Any) -> List[str]:
    """Recursively collect non-text metadata string values (actors, players, id, task, etc.)."""
    out: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in _TEXT_FIELD_KEYS or kl == "quarantine_reasons":
                continue
            out.extend(_extract_metadata_strings(v))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            out.extend(_extract_metadata_strings(item))
    elif isinstance(obj, str) and obj.strip():
        out.append(obj)
    return out


def extract_record_texts(record: Dict[str, Any]) -> List[str]:
    """Extract all stream/text blocks from any supported M2X JSONL record format."""
    texts: List[str] = []
    if isinstance(record.get("stream"), list):
        s = "\n".join(str(x) for x in record["stream"])
        if s.strip():
            texts.append(s)
    elif isinstance(record.get("stream"), str) and record["stream"].strip():
        texts.append(record["stream"])

    if isinstance(record.get("windows"), list):
        for w in record["windows"]:
            ws = str(w)
            if ws.strip():
                texts.append(ws)

    if "prompt" in record and ("completion" in record or "chosen" in record or "rejected" in record):
        prompt_s = str(record.get("prompt", "")).rstrip("\n")
        for key in ("completion", "chosen", "rejected"):
            if key in record and record[key] is not None:
                texts.append(prompt_s + "\n" + str(record[key]).rstrip("\n"))

    if isinstance(record.get("text"), str) and record["text"].strip():
        texts.append(record["text"])

    if isinstance(record.get("lines"), list):
        s = "\n".join(str(x) for x in record["lines"])
        if s.strip():
            texts.append(s)

    if isinstance(record.get("turns"), list):
        parts: List[str] = []
        for t in record["turns"]:
            if isinstance(t, list):
                parts.extend(str(x) for x in t)
            elif isinstance(t, str):
                parts.append(t)
        s = "\n".join(parts)
        if s.strip():
            texts.append(s)

    return texts


# ---------------------------------------------------------------------------
# 5. DSL BOILERPLATE STRIPPING, SHINGLING & MINHASH-128
# ---------------------------------------------------------------------------

_OBS_BLOCK_RE = re.compile(r"<obs>.*?</obs>", re.DOTALL)
_DSL_TAG_RE = re.compile(
    r"</?(?:obs|world|mem|eot|think|say|act|meta|q|res|ev|d|mood|tools|user|assistant|tool_call)\b[^>]*>"
    r"|<chat\b[^>]*>|<say\s+@[^\s>]+>",
    re.IGNORECASE,
)
_OBS_BOILERPLATE_LINE_RE = re.compile(
    r"^\s*(?:t\s+\d+d\s+.*|body\s+hp\s+.*|pos\s+\(.*|blocks|entities|chests|\$[bec]\d+\s+.*)$"
)
_EXPECT_BOILERPLATE_RE = re.compile(r"\bexpect:\s*ok\s+in\s+\d+[sm]\b", re.IGNORECASE)

_MINHASH_NUM_PERMS = 128
_MINHASH_PRIME = (1 << 61) - 1
_MINHASH_BANDS = 32
_MINHASH_ROWS = 4  # 32 * 4 = 128; P(hit at J=0.80) = 1 - (1 - 0.8^4)^32 = 0.99999995

def _build_minhash_params() -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    rng = random.Random(0x4D32585F5637)
    a = tuple(rng.randrange(1, _MINHASH_PRIME) for _ in range(_MINHASH_NUM_PERMS))
    b = tuple(rng.randrange(0, _MINHASH_PRIME) for _ in range(_MINHASH_NUM_PERMS))
    return a, b


_MH_A, _MH_B = _build_minhash_params()


def strip_dsl_boilerplate(text: str) -> str:
    """Strip repetitive DSL wrapper tags and <obs> header boilerplate while preserving semantic content."""
    if not text:
        return ""
    no_obs = _OBS_BLOCK_RE.sub("\n", text)
    cleaned = _DSL_TAG_RE.sub(" ", no_obs)
    cleaned = _EXPECT_BOILERPLATE_RE.sub(" ", cleaned)
    cleaned = normalize_text(cleaned, fold_accents=True)
    words = _WORD_RE.findall(cleaned)
    if len(words) >= 5:
        return " ".join(words)

    # Fallback for autonomous episodes with minimal non-obs content: keep inv + non-boilerplate lines
    kept_lines: List[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or _OBS_BOILERPLATE_LINE_RE.match(line):
            continue
        kept_lines.append(_DSL_TAG_RE.sub(" ", line))
    fallback = normalize_text(" ".join(kept_lines), fold_accents=True)
    return " ".join(_WORD_RE.findall(fallback))


def word_shingles(text: str, k: int = 5) -> Set[str]:
    """Compute k-word shingles (default k=5) after stripping DSL boilerplate."""
    stripped = strip_dsl_boilerplate(text)
    words = _WORD_RE.findall(stripped)
    if len(words) < k:
        return set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def _hash_shingle64(shingle: str) -> int:
    digest = hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % _MINHASH_PRIME


def minhash_signature(shingles: Set[str]) -> Tuple[int, ...]:
    """Compute a deterministic 128-permutation MinHash signature for a set of shingles."""
    if not shingles:
        return tuple(_MINHASH_PRIME for _ in range(_MINHASH_NUM_PERMS))
    hashed = [_hash_shingle64(s) for s in shingles]
    p = _MINHASH_PRIME
    return tuple(min((a * h + b) % p for h in hashed) for a, b in zip(_MH_A, _MH_B))


def exact_jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a) + len(b) - inter)


def exact_containment(a: Set[str], b: Set[str]) -> float:
    """Containment of the shorter shingle set in the longer: |A ∩ B| / min(|A|, |B|)."""
    if not a or not b:
        return 0.0
    denom = min(len(a), len(b))
    if denom == 0:
        return 0.0
    return len(a & b) / float(denom)


def _lsh_band_keys(sig: Tuple[int, ...]) -> List[Tuple[int, Tuple[int, ...]]]:
    return [
        (band_idx, sig[band_idx * _MINHASH_ROWS : (band_idx + 1) * _MINHASH_ROWS])
        for band_idx in range(_MINHASH_BANDS)
    ]


_U64_MASK = (1 << 64) - 1
_BAND_HASH_MASK = (1 << 56) - 1


def _hash_shingles_sorted(shingles: Set[str]) -> array.array:
    """Hash a shingle set to a sorted, deduplicated uint64 `array('Q')` (10-30x less RAM than Set[str])."""
    if not shingles:
        return array.array("Q")
    b2b = hashlib.blake2b
    from_b = int.from_bytes
    vals = {from_b(b2b(s.encode("utf-8"), digest_size=8).digest(), "little") for s in shingles}
    arr = array.array("Q", sorted(vals))
    return arr


def _opmh_lsh_band_hashes(hashed: array.array) -> List[int]:
    """Densified 128-bin One-Permutation MinHash -> 32 compact 61-bit LSH band keys.

    Single O(len(hashed)) pass (~35x faster than 128 pure-Python modular perms).
    """
    n_bins = _MINHASH_NUM_PERMS  # 128
    bins: List[int] = [-1] * n_bins
    for h in hashed:
        bi = (h >> 57) & 127
        cur = bins[bi]
        if cur == -1 or h < cur:
            bins[bi] = h

    # Densify any empty bins deterministically from next clockwise non-empty bin
    # (if two docs share that non-empty bin, they get the exact same densified value).
    first_nonempty = -1
    for i in range(n_bins):
        if bins[i] != -1:
            first_nonempty = i
            break
    if first_nonempty == -1:
        return []
    last_val = bins[first_nonempty]
    # Walk backwards so each empty slot copies the next clockwise non-empty slot
    for offset in range(n_bins - 1, -1, -1):
        i = (first_nonempty + offset) & 127
        v = bins[i]
        if v != -1:
            last_val = v
        else:
            bins[i] = (last_val ^ (((i + 1) * 0x9E3779B97F4A7C15) & _U64_MASK)) & _U64_MASK

    keys: List[int] = []
    mask56 = _BAND_HASH_MASK
    u64 = _U64_MASK
    for band in range(_MINHASH_BANDS):
        base = band * _MINHASH_ROWS
        x = bins[base]
        x = ((x ^ (bins[base + 1] * 0xBF58476D1CE4E5B9)) & u64)
        x = ((x ^ (x >> 30)) * 0x94D049BB133111EB) & u64
        x = ((x ^ (bins[base + 2] * 0x9E3779B97F4A7C15)) & u64)
        x = ((x ^ (x >> 27)) * 0xBF58476D1CE4E5B9) & u64
        x = ((x ^ (bins[base + 3] * 0x94D049BB133111EB)) & u64)
        x = (x ^ (x >> 31)) & mask56
        keys.append((band << 56) | x)
    return keys


def _sorted_jaccard_containment(a: array.array, b: array.array) -> Tuple[float, float]:
    """Exact Jaccard & containment between two sorted deduplicated `array('Q')` sets."""
    na = len(a)
    nb = len(b)
    if na == 0 or nb == 0:
        return 0.0, 0.0
    i = 0
    j = 0
    inter = 0
    while i < na and j < nb:
        va = a[i]
        vb = b[j]
        if va == vb:
            inter += 1
            i += 1
            j += 1
        elif va < vb:
            i += 1
        else:
            j += 1
    if inter == 0:
        return 0.0, 0.0
    denom_min = na if na < nb else nb
    return inter / float(na + nb - inter), inter / float(denom_min)


# ---------------------------------------------------------------------------
# 6. CANONICAL TRAJECTORY & SCENARIO FINGERPRINTING
# ---------------------------------------------------------------------------

_CHAT_PLAYER_RE = re.compile(r"<chat\s+([^>\s]+)>")
_SAY_AT_RE = re.compile(r"<say\s+@([^\s>]+)>")
_REF_PLAYER_RE = re.compile(r"#player\.([A-Za-z0-9_]+)")
_OBS_PLAYER_RE = re.compile(r"(\$e\d+\s+player\s+)([A-Za-z0-9_]+)")
_COORD_RE = re.compile(r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)")


def canonicalize_players_and_coords(text: str) -> str:
    """Rename players to canonical slots (<P0>, <P1>, ...) and relativize 3D coordinates."""
    player_map: Dict[str, str] = {}

    def _slot(name: str) -> str:
        key = normalize_text(name, fold_accents=True)
        if key not in player_map:
            player_map[key] = f"P{len(player_map)}"
        return player_map[key]

    out = _CHAT_PLAYER_RE.sub(lambda m: f"<chat {_slot(m.group(1))}>", text)
    out = _SAY_AT_RE.sub(lambda m: f"<say @{_slot(m.group(1))}>", out)
    out = _REF_PLAYER_RE.sub(lambda m: f"#player.{_slot(m.group(1))}", out)
    out = _OBS_PLAYER_RE.sub(lambda m: f"{m.group(1)}{_slot(m.group(2))}", out)

    origin: Optional[Tuple[int, int, int]] = None

    def _rel_coord(m: re.Match[str]) -> str:
        nonlocal origin
        x, y, z = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if origin is None:
            origin = (x, y, z)
            return "(0,0,0)"
        return f"({x - origin[0]:+d},{y - origin[1]:+d},{z - origin[2]:+d})"

    out = _COORD_RE.sub(_rel_coord, out)
    return out


def canonical_trajectory_fingerprint(record: Dict[str, Any]) -> Dict[str, str]:
    """Compute normalized text, canonical trajectory, and decision-free scenario SHA-256 hashes.

    Trajectory captures: (intent, preconditions, event_graph, goals_ast, effects) with
    canonicalized player slots and relative coordinates.
    """
    texts = extract_record_texts(record)
    joined = "\n".join(texts)
    norm_full = normalize_text(joined, fold_accents=True)
    text_sha = hashlib.sha256(norm_full.encode("utf-8")).hexdigest()

    canon = canonicalize_players_and_coords(joined)
    intent: List[str] = []
    preconditions: List[str] = []
    events: List[str] = []
    goals_ast: List[str] = []
    effects: List[str] = []

    in_obs = False
    first_obs_done = False
    in_world = False

    for raw in canon.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line == "<obs>":
            in_obs = True
            continue
        if line == "</obs>":
            in_obs = False
            first_obs_done = True
            continue
        if line == "<world>":
            in_world = True
            continue
        if line == "</world>":
            in_world = False
            continue
        if in_world:
            intent.append(normalize_text(line, fold_accents=True))
            continue
        if in_obs:
            if not first_obs_done:
                if line.startswith(("body ", "inv ")):
                    preconditions.append(normalize_text(line, fold_accents=True))
                elif line.startswith(("$b", "$e", "$c")):
                    parts = line.split()
                    if len(parts) >= 2:
                        preconditions.append(f"{parts[0][:2]}:{parts[1].lower()}")
            continue

        if line.startswith("<chat"):
            intent.append(normalize_text(line, fold_accents=True))
        elif line.startswith(("<ev>", "<d>")):
            events.append(normalize_text(line, fold_accents=True))
        elif line.startswith(("<act>", "<meta>", "<q>")):
            goals_ast.append(normalize_text(line, fold_accents=True))
        elif line.startswith("<res>"):
            effects.append(normalize_text(line, fold_accents=True))

    scenario_payload = json.dumps(
        {"intent": intent, "preconditions": preconditions, "events": events},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    trajectory_payload = json.dumps(
        {
            "intent": intent,
            "preconditions": preconditions,
            "events": events,
            "goals_ast": goals_ast,
            "effects": effects,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )

    # Only emit non-empty scenario_sha256 if the record actually has scenario structure
    has_scenario = bool(intent or preconditions or events)
    has_trajectory = bool(has_scenario or goals_ast or effects)

    return {
        "text_sha256": text_sha,
        "trajectory_sha256": (
            hashlib.sha256(trajectory_payload.encode("utf-8")).hexdigest() if has_trajectory else text_sha
        ),
        "scenario_sha256": (
            hashlib.sha256(scenario_payload.encode("utf-8")).hexdigest() if has_scenario else ""
        ),
    }


# ---------------------------------------------------------------------------
# 7. SHORT-ORDER PARAPHRASE & CHAT EXTRACTION HELPERS
# ---------------------------------------------------------------------------

_CHAT_LINE_RE = re.compile(r"<chat\s+[^>]+>\s*(.+)")

_ORDER_STOPWORDS: frozenset[str] = frozenset({
    # French conversational fillers / pronouns / prepositions
    "je", "tu", "il", "elle", "on", "nous", "vous", "ils", "elles",
    "me", "moi", "te", "toi", "se", "lui", "le", "la", "les", "l",
    "un", "une", "des", "du", "de", "d", "au", "aux", "a", "en",
    "sur", "dans", "pour", "par", "avec", "que", "qui", "quoi",
    "stp", "svp", "s", "plait", "sil", "te", "peux", "pourrais",
    "veux", "faut", "vas", "vsy", "y", "go", "genre", "t", "as",
    "est", "c", "ce", "ca", "cest", "ton", "ta", "tes", "mon", "ma", "mes",
    "hey", "yo", "salut", "bonjour", "vite", "maintenant",
    # English conversational fillers
    "can", "could", "would", "please", "you", "me", "some", "the", "a", "an",
    "to", "over", "like", "just", "now", "hey", "hi", "for",
})


def _content_stems(norm_order: str) -> Set[str]:
    stems: Set[str] = set()
    for tok in norm_order.split():
        if tok in _ORDER_STOPWORDS:
            continue
        if len(tok) >= 5:
            stems.add(tok[:5])
        else:
            stems.add(tok)
    return stems


def _char_ngrams(s: str, n: int = 4) -> Set[str]:
    compact = _WS_RE.sub(" ", s).strip()
    if len(compact) < n:
        return set()
    return {compact[i : i + n] for i in range(len(compact) - n + 1)}


def _extract_chat_utterances(texts: List[str]) -> List[str]:
    utts: List[str] = []
    for text in texts:
        for line in text.splitlines():
            m = _CHAT_LINE_RE.search(line)
            if m:
                u = m.group(1).strip()
                if u:
                    utts.append(u)
    return utts


# ---------------------------------------------------------------------------
# 8. READ-ONLY BENCHMARK INDEXER & ADMISSION ENGINE
# ---------------------------------------------------------------------------


def _ast_extract_python_bench_strings(py_path: Path) -> Tuple[List[str], List[str], List[str]]:
    """Statically parse a benchmark .py file (read-only) to extract orders, template patterns, and fixture texts."""
    orders: List[str] = []
    templates: List[str] = []
    fixtures: List[str] = []
    try:
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_path))
    except Exception:
        return orders, templates, fixtures

    def _fstr_to_template(node: ast.JoinedStr) -> str:
        parts: List[str] = []
        for val in node.values:
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                parts.append(val.value)
            else:
                parts.append("{VAR}")
        return "".join(parts)

    def _collect_string(raw: str) -> None:
        if "<chat" in raw:
            m = _CHAT_LINE_RE.search(raw)
            if m:
                utt = m.group(1).strip()
                if "{VAR}" in utt:
                    templates.append(utt)
                elif utt:
                    orders.append(utt)
        elif len(raw) >= 40 and ("<world>" in raw or "projet " in raw or "chantier " in raw):
            fixtures.append(raw)

    for node in ast.walk(tree):
        # 1) platform("name", "order", ...), natural("name", seed, "order", ...), pro("name", seed, "order", ...)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id
            order_idx = 1 if fn == "platform" else (2 if fn in ("natural", "pro") else -1)
            if order_idx >= 0 and len(node.args) > order_idx:
                arg = node.args[order_idx]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    orders.append(arg.value)
                elif isinstance(arg, ast.JoinedStr):
                    templates.append(_fstr_to_template(arg))
        # 2) Literal strings with <chat ...>
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            _collect_string(node.value)
        # 3) f-strings with <chat ...>
        elif isinstance(node, ast.JoinedStr):
            _collect_string(_fstr_to_template(node))

    return orders, templates, fixtures


class _BenchFixtureEntry:
    __slots__ = ("source", "label", "shingles", "signature", "text_sha256", "scenario_sha256")

    def __init__(
        self,
        source: str,
        label: str,
        shingles: Set[str],
        signature: Tuple[int, ...],
        text_sha256: str,
        scenario_sha256: str = "",
    ) -> None:
        self.source = source
        self.label = label
        self.shingles = shingles
        self.signature = signature
        self.text_sha256 = text_sha256
        self.scenario_sha256 = scenario_sha256


class DecontaminationIndex:
    """Read-only benchmark contamination index + intra-corpus deduplication admission engine."""

    def __init__(
        self,
        root: Path = ROOT,
        extra_bench_dirs: Sequence[Path] = (),
        jaccard_threshold: float = 0.80,
        containment_threshold: float = 0.90,
        min_shingles_for_match: int = 5,
    ) -> None:
        self.root = Path(root)
        self.jaccard_threshold = float(jaccard_threshold)
        self.containment_threshold = float(containment_threshold)
        self.min_shingles_for_match = int(min_shingles_for_match)

        # Curated frozen bench orders (sft/bench_orders.json + bench/scenarios.py) -> strictest matching
        self.curated_orders: Dict[str, str] = {}  # norm_order -> source
        self._curated_order_meta: List[Tuple[str, str, Set[str], Set[str], Set[str]]] = []
        # (norm_order, source, word_set, content_stems, char_4grams)

        # Dynamic benchmark orders (bench_hard, eval_m2x_comprehensive, speech_cases, demo, bench_omega)
        self.dynamic_orders: Dict[str, str] = {}  # norm_order -> source
        self._dynamic_order_meta: List[Tuple[str, str, Set[str], Set[str], Set[str]]] = []
        self.template_regexes: List[Tuple[re.Pattern[str], str, str]] = []  # (regex, raw_template, source)

        # Indexed benchmark fixtures for exact hash & MinHash-128 / exact Jaccard & containment
        self.fixtures: List[_BenchFixtureEntry] = []
        self.fixture_text_hashes: Dict[str, str] = {}      # text_sha256 -> source:label
        self.fixture_scenario_hashes: Dict[str, str] = {}  # scenario_sha256 -> source:label
        self._bench_lsh: Dict[Tuple[int, Tuple[int, ...]], List[int]] = defaultdict(list)
        self._bench_shingle_inv: Dict[str, List[int]] = defaultdict(list)

        self._indexed_sources: List[str] = []
        self._build_index(extra_bench_dirs)

    # ------------------------------------------------------------------
    # Indexing helpers (strictly read-only)
    # ------------------------------------------------------------------

    def _add_curated_order(self, raw_order: str, source: str) -> None:
        norm = normalize_order(raw_order)
        if not norm or len(norm) < 6:
            return
        if norm not in self.curated_orders:
            self.curated_orders[norm] = source
            words = set(norm.split())
            stems = _content_stems(norm)
            c4 = _char_ngrams(norm, 4)
            self._curated_order_meta.append((norm, source, words, stems, c4))

    def _add_dynamic_order(self, raw_order: str, source: str) -> None:
        norm = normalize_order(raw_order)
        words = norm.split()
        # Require at least 3 words and 12 chars for dynamically scraped orders to avoid noise like "maax"
        if len(words) < 3 or len(norm) < 12:
            return
        if norm in self.curated_orders or norm in self.dynamic_orders:
            return
        self.dynamic_orders[norm] = source
        self._dynamic_order_meta.append((norm, source, set(words), _content_stems(norm), _char_ngrams(norm, 4)))

    def _add_template_order(self, raw_template: str, source: str) -> None:
        # Split on {VAR} placeholders, normalize literal chunks
        chunks = raw_template.split("{VAR}")
        norm_chunks = [normalize_order(c) for c in chunks]
        literal_words = [w for c in norm_chunks for w in c.split()]
        if len(literal_words) < 5:
            return
        pattern = r"\s+[^\n]{1,40}\s+".join(re.escape(c) for c in norm_chunks if c)
        if not pattern:
            return
        try:
            rx = re.compile(r"\b" + pattern + r"\b")
            self.template_regexes.append((rx, raw_template, source))
        except re.error:
            pass

    def _add_fixture(self, text: str, source: str, label: str, *, include_scenario_hash: bool = False) -> None:
        if not text or not text.strip():
            return
        norm_full = normalize_text(text, fold_accents=True)
        if len(norm_full) < 20:
            return
        text_sha = hashlib.sha256(norm_full.encode("utf-8")).hexdigest()
        tag = f"{source}:{label}"
        self.fixture_text_hashes.setdefault(text_sha, tag)

        scenario_sha = ""
        if include_scenario_hash:
            fp = canonical_trajectory_fingerprint({"text": text})
            scenario_sha = fp["scenario_sha256"]
            if scenario_sha:
                self.fixture_scenario_hashes.setdefault(scenario_sha, tag)

        shingles = word_shingles(text, k=5)
        if len(shingles) < self.min_shingles_for_match:
            return
        sig = minhash_signature(shingles)
        idx = len(self.fixtures)
        entry = _BenchFixtureEntry(source, label, shingles, sig, text_sha, scenario_sha)
        self.fixtures.append(entry)
        for key in _lsh_band_keys(sig):
            self._bench_lsh[key].append(idx)
        for sh in shingles:
            self._bench_shingle_inv[sh].append(idx)

    def _index_jsonl_file(self, path: Path, source: str) -> None:
        if not path.exists():
            return
        self._indexed_sources.append(str(path.relative_to(self.root)) if path.is_relative_to(self.root) else str(path))
        try:
            with path.open("r", encoding="utf-8") as fh:
                for i, raw in enumerate(fh, start=1):
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        rec = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(rec, dict):
                        continue
                    label = str(rec.get("name") or rec.get("id") or rec.get("sid") or f"line_{i}")
                    # speech_cases.jsonl format
                    if isinstance(rec.get("lines"), list):
                        joined = "\n".join(str(x) for x in rec["lines"])
                        for u in _extract_chat_utterances([joined]):
                            self._add_dynamic_order(u, f"{source}:{label}")
                        self._add_fixture(joined, source, label, include_scenario_hash=True)
                    # general.jsonl format (GSM8K / ARC / MGSM)
                    if isinstance(rec.get("q"), str) and rec["q"].strip():
                        self._add_fixture(rec["q"], source, f"{label}_{rec.get('n', i)}", include_scenario_hash=False)
                    # Generic fixture / stream / order fields (e.g., bench_omega fixtures)
                    for key in ("order", "chat", "prompt_text", "instruction"):
                        val = rec.get(key)
                        if isinstance(val, str) and val.strip():
                            self._add_dynamic_order(val, f"{source}:{label}")
                    for txt in extract_record_texts(rec):
                        for u in _extract_chat_utterances([txt]):
                            self._add_dynamic_order(u, f"{source}:{label}")
                        self._add_fixture(txt, source, label, include_scenario_hash=True)
        except OSError:
            pass

    def _index_json_file(self, path: Path, source: str, *, curated: bool = False) -> None:
        if not path.exists():
            return
        self._indexed_sources.append(str(path.relative_to(self.root)) if path.is_relative_to(self.root) else str(path))
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        if isinstance(data, list):
            for i, item in enumerate(data):
                if isinstance(item, str):
                    if curated:
                        self._add_curated_order(item, source)
                    else:
                        self._add_dynamic_order(item, source)
                elif isinstance(item, dict):
                    label = str(item.get("name") or item.get("id") or item.get("sid") or f"item_{i}")
                    for key in ("order", "chat", "prompt_text", "instruction"):
                        val = item.get(key)
                        if isinstance(val, str) and val.strip():
                            self._add_dynamic_order(val, f"{source}:{label}")
                    for txt in extract_record_texts(item):
                        for u in _extract_chat_utterances([txt]):
                            self._add_dynamic_order(u, f"{source}:{label}")
                        self._add_fixture(txt, source, label, include_scenario_hash=True)
        elif isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, list):
                    for i, item in enumerate(v):
                        if isinstance(item, str):
                            self._add_dynamic_order(item, f"{source}:{k}")
                        elif isinstance(item, dict):
                            for txt in extract_record_texts(item):
                                self._add_fixture(txt, source, f"{k}_{i}", include_scenario_hash=True)

    def _index_py_file(self, path: Path, source: str, *, curated_orders: bool = False) -> None:
        if not path.exists():
            return
        self._indexed_sources.append(str(path.relative_to(self.root)) if path.is_relative_to(self.root) else str(path))
        orders, templates, fixtures = _ast_extract_python_bench_strings(path)
        for o in orders:
            if curated_orders:
                self._add_curated_order(o, source)
            else:
                self._add_dynamic_order(o, source)
        for t in templates:
            self._add_template_order(t, source)
        for i, fx in enumerate(fixtures):
            self._add_fixture(fx, source, f"fx_{i}", include_scenario_hash=False)

    def _index_directory(self, bench_dir: Path, source_prefix: str) -> None:
        if not bench_dir.exists() or not bench_dir.is_dir():
            return
        for p in sorted(bench_dir.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            rel = str(p.relative_to(bench_dir)).replace("\\", "/")
            src = f"{source_prefix}/{rel}"
            if p.suffix == ".jsonl":
                self._index_jsonl_file(p, src)
            elif p.suffix == ".json":
                self._index_json_file(p, src, curated=False)
            elif p.suffix == ".py":
                is_scenarios = (source_prefix == "bench" and p.name == "scenarios.py")
                self._index_py_file(p, src, curated_orders=is_scenarios)

    def _build_index(self, extra_bench_dirs: Sequence[Path]) -> None:
        # 1) sft/bench_orders.json (authoritative frozen orders)
        self._index_json_file(self.root / "sft" / "bench_orders.json", "sft/bench_orders.json", curated=True)
        # 2) Frozen bench/
        self._index_directory(self.root / "bench", "bench")
        # 3) bench_hard/
        self._index_directory(self.root / "bench_hard", "bench_hard")
        # 4) bench_omega/, bench_omega_v3/ & bench_omega_v4/ (when present)
        self._index_directory(self.root / "bench_omega", "bench_omega")
        self._index_directory(self.root / "bench_omega_v3", "bench_omega_v3")
        self._index_directory(self.root / "bench_omega_v4", "bench_omega_v4")
        self._index_directory(self.root / "bench_omega_v5", "bench_omega_v5")
        # 5) omega_v7/demo.py (out-of-corpus demonstration)
        self._index_py_file(self.root / "omega_v7" / "demo.py", "omega_v7/demo.py", curated_orders=False)
        # 6) Any extra benchmark directories provided by caller
        for d in extra_bench_dirs:
            p = Path(d)
            self._index_directory(p, p.name)

    def summary(self) -> Dict[str, Any]:
        return {
            "reserved_seed_ranges": [list(r) for r in RESERVED_SEED_RANGES],
            "reserved_player_names_count": len(RESERVED_PLAYER_NAMES),
            "curated_orders_count": len(self.curated_orders),
            "dynamic_orders_count": len(self.dynamic_orders),
            "template_regexes_count": len(self.template_regexes),
            "indexed_fixtures_count": len(self.fixtures),
            "indexed_sources_count": len(self._indexed_sources),
            "indexed_sources": list(self._indexed_sources),
            "jaccard_threshold": self.jaccard_threshold,
            "containment_threshold": self.containment_threshold,
        }

    # ------------------------------------------------------------------
    # Record-level contamination check
    # ------------------------------------------------------------------

    def _check_orders(self, texts: List[str]) -> List[str]:
        reasons: List[str] = []
        chat_utts = _extract_chat_utterances(texts)

        # 1) Check <chat ...> utterances against curated + dynamic orders (exact, substring, paraphrase)
        seen_reasons: Set[str] = set()

        def _add(reason: str) -> None:
            if reason not in seen_reasons:
                seen_reasons.add(reason)
                reasons.append(reason)

        for utt in chat_utts:
            norm_u = normalize_order(utt)
            if not norm_u:
                continue
            u_words = set(norm_u.split())
            u_stems = _content_stems(norm_u)
            u_c4 = _char_ngrams(norm_u, 4)
            padded_u = f" {norm_u} "

            # Exact curated match
            if norm_u in self.curated_orders:
                _add(f"bench_order_exact:{self.curated_orders[norm_u]}:{norm_u}")
                continue
            # Exact dynamic match
            if norm_u in self.dynamic_orders:
                _add(f"bench_order_exact:{self.dynamic_orders[norm_u]}:{norm_u}")
                continue

            # Template regex matches
            for rx, raw_tmpl, src in self.template_regexes:
                if rx.search(norm_u):
                    _add(f"bench_order_template:{src}:{raw_tmpl[:60]}")
                    break

            # Substring & paraphrase checks against curated frozen bench orders
            for order_norm, src, o_words, o_stems, o_c4 in self._curated_order_meta:
                if f" {order_norm} " in padded_u:
                    _add(f"bench_order_substring:{src}:{order_norm}")
                    break
                # Token containment + Jaccard paraphrase check (for orders >= 4 words)
                if len(o_words) >= 4 and u_words:
                    inter = len(o_words & u_words)
                    t_cont = inter / float(len(o_words))
                    t_jacc = inter / float(len(o_words | u_words))
                    min_cont = 0.85 if len(o_words) >= 6 else 0.90
                    min_jacc = 0.65 if len(o_words) >= 6 else 0.70
                    if t_cont >= min_cont and t_jacc >= min_jacc:
                        _add(f"bench_order_paraphrase_tok:{src}:{order_norm}")
                        break
                # Character 4-gram Jaccard paraphrase check (handles typos/inflections)
                if len(order_norm) >= 14 and o_c4 and u_c4:
                    c_jacc = exact_jaccard(o_c4, u_c4)
                    min_cj = 0.74 if len(order_norm) >= 24 else 0.80
                    if c_jacc >= min_cj:
                        _add(f"bench_order_paraphrase_char:{src}:{order_norm}")
                        break
                # Content-stem match (handles filler/politeness paraphrases like "stp" -> "s'il te plait")
                if len(o_stems) >= 3 and u_stems:
                    s_inter = len(o_stems & u_stems)
                    s_cont = s_inter / float(len(o_stems))
                    s_jacc = s_inter / float(len(o_stems | u_stems))
                    if s_cont >= 1.0 and s_jacc >= 0.75:
                        _add(f"bench_order_paraphrase_stem:{src}:{order_norm}")
                        break

            # Paraphrase check against longer dynamic orders (>= 6 words)
            for order_norm, src, o_words, o_stems, o_c4 in self._dynamic_order_meta:
                if len(o_words) < 6:
                    continue
                if f" {order_norm} " in padded_u:
                    _add(f"bench_order_substring:{src}:{order_norm[:60]}")
                    break
                if o_c4 and u_c4 and exact_jaccard(o_c4, u_c4) >= 0.82:
                    _add(f"bench_order_paraphrase_char:{src}:{order_norm[:60]}")
                    break

        # 2) Also check full non-obs text for verbatim curated frozen bench orders (even outside <chat>)
        for text in texts:
            no_obs = _OBS_BLOCK_RE.sub("\n", text)
            norm_no_obs = f" {normalize_order(no_obs)} "
            for order_norm, src, o_words, _, _ in self._curated_order_meta:
                if len(o_words) >= 3 and f" {order_norm} " in norm_no_obs:
                    _add(f"bench_order_in_text:{src}:{order_norm}")

        return reasons

    def _check_bench_minhash_and_fingerprints(
        self,
        record: Dict[str, Any],
        texts: List[str],
        *,
        precomputed_shingles: Optional[Set[str]] = None,
        precomputed_fp: Optional[Dict[str, str]] = None,
        skip_lsh_minhash: bool = False,
    ) -> List[str]:
        reasons: List[str] = []
        fp = precomputed_fp if precomputed_fp is not None else canonical_trajectory_fingerprint(record)

        if fp["text_sha256"] in self.fixture_text_hashes:
            reasons.append(f"bench_fixture_exact_text:{self.fixture_text_hashes[fp['text_sha256']]}")
        if fp["scenario_sha256"] and fp["scenario_sha256"] in self.fixture_scenario_hashes:
            reasons.append(f"bench_fixture_scenario_fp:{self.fixture_scenario_hashes[fp['scenario_sha256']]}")

        shingles = precomputed_shingles if precomputed_shingles is not None else word_shingles("\n".join(texts), k=5)
        if len(shingles) < self.min_shingles_for_match:
            return reasons

        # Exact inverted shingle overlap against ALL indexed benchmark fixtures (100% recall for Jaccard & containment!)
        overlap_counts: Counter[int] = Counter()
        inv = self._bench_shingle_inv
        for sh in shingles:
            fids = inv.get(sh)
            if fids:
                for fid in fids:
                    overlap_counts[fid] += 1

        cand_ids: Set[int] = set(overlap_counts.keys())
        if not skip_lsh_minhash:
            # Also check MinHash LSH buckets (verifies MinHash path consistency)
            sig = minhash_signature(shingles)
            for key in _lsh_band_keys(sig):
                fids = self._bench_lsh.get(key)
                if fids:
                    cand_ids.update(fids)

        n_rec = len(shingles)
        for fid in cand_ids:
            fx = self.fixtures[fid]
            inter = overlap_counts.get(fid, 0)
            if inter == 0:
                continue
            n_fx = len(fx.shingles)
            jacc = inter / float(n_rec + n_fx - inter)
            cont = inter / float(min(n_rec, n_fx))
            if jacc >= self.jaccard_threshold or cont >= self.containment_threshold:
                reasons.append(
                    f"bench_minhash_overlap:{fx.source}:{fx.label}:J={jacc:.3f}:C={cont:.3f}"
                )
                break

        return reasons

    def check_record(
        self,
        record: Dict[str, Any],
        *,
        _precomputed_texts: Optional[List[str]] = None,
        _precomputed_shingles: Optional[Set[str]] = None,
        _precomputed_fp: Optional[Dict[str, str]] = None,
        _skip_lsh_minhash: bool = False,
    ) -> Dict[str, Any]:
        """Check a single record against all benchmark contamination rules.

        Returns:
            {"ok": bool, "reasons": list[str]}
        """
        if not isinstance(record, dict):
            return {"ok": False, "reasons": ["invalid_record_type"]}

        reasons: List[str] = []
        texts = _precomputed_texts if _precomputed_texts is not None else extract_record_texts(record)

        # 1) Metadata seed check
        meta_seeds = _extract_metadata_seeds(record)
        for s in meta_seeds:
            reasons.append(f"reserved_seed_metadata:{s}")

        # 2) Text decimal seed check
        text_seeds: Set[int] = set()
        for t in texts:
            text_seeds.update(find_reserved_seeds_in_text(t))
        for s in sorted(text_seeds):
            reasons.append(f"reserved_seed_text:{s}")

        # 3) Reserved player names check (metadata + text, vanilla MC safe)
        meta_names: Set[str] = set()
        for ms in _extract_metadata_strings(record):
            meta_names.update(find_reserved_player_names(ms))
        for name in sorted(meta_names):
            reasons.append(f"reserved_player_metadata:{name}")

        text_names: Set[str] = set()
        for t in texts:
            text_names.update(find_reserved_player_names(t))
        for name in sorted(text_names):
            reasons.append(f"reserved_player_text:{name}")

        # 4) Frozen benchmark orders (exact, substring, template, paraphrase)
        reasons.extend(self._check_orders(texts))

        # 5) Benchmark fixture exact hash, canonical scenario fingerprint, and exact/MinHash shingle overlap
        reasons.extend(
            self._check_bench_minhash_and_fingerprints(
                record,
                texts,
                precomputed_shingles=_precomputed_shingles,
                precomputed_fp=_precomputed_fp,
                skip_lsh_minhash=_skip_lsh_minhash,
            )
        )

        return {"ok": len(reasons) == 0, "reasons": reasons}

    # ------------------------------------------------------------------
    # Full corpus admission & intra-corpus deduplication
    # ------------------------------------------------------------------

    def admit_corpus(
        self,
        records: Iterable[Dict[str, Any]],
        *,
        deduplicate: bool = True,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
        """Admit clean, non-duplicate records and quarantine contaminated or duplicate ones.

        Counterfactual twins sharing the same non-empty `cluster_id` with distinct
        normalized text are preserved during intra-corpus deduplication (NEVER bypassing
        benchmark contamination checks).

        Returns:
            (accepted, quarantined, report)
        """
        accepted: List[Dict[str, Any]] = []
        quarantined: List[Dict[str, Any]] = []
        reason_counts: Counter[str] = Counter()
        quarantine_samples: List[Dict[str, Any]] = []

        # Intra-corpus dedup state (compact uint64 arrays -> ~15-20x less RAM than Set[str])
        t0_admit = time.time()
        seen_text_hashes: Dict[bytes, int] = {}
        seen_traj_hashes: Dict[bytes, Tuple[int, Optional[str]]] = {}
        corpus_shingle_hashes: List[array.array] = []
        corpus_clusters: List[Optional[str]] = []
        corpus_lsh: Dict[int, array.array] = {}
        _max_bucket_scan = 256
        _max_cands_scan = 64

        total_input = 0
        twins_preserved = 0

        for rec in records:
            total_input += 1
            if total_input % 25000 == 0:
                import sys as _sys
                top_r = dict(reason_counts.most_common(3))
                print(
                    f"[decontam] {total_input} processed | accepted={len(accepted)} quarantined={len(quarantined)} top={top_r} elapsed={time.time()-t0_admit:.1f}s",
                    file=_sys.stderr,
                    flush=True,
                )

            texts = extract_record_texts(rec)
            fp = canonical_trajectory_fingerprint(rec)
            shingles = word_shingles("\n".join(texts), k=5) if texts else set()

            # Exact inverted-shingle bench check gives 100% recall without redundant 128-perm MinHash
            res = self.check_record(
                rec,
                _precomputed_texts=texts,
                _precomputed_shingles=shingles,
                _precomputed_fp=fp,
                _skip_lsh_minhash=True,
            )
            reasons = list(res["reasons"])

            # Benchmark leakage is an immediate hard quarantine (zero bypass for cluster_id!)
            if reasons:
                for r in reasons:
                    reason_counts[r.split(":", 1)[0]] += 1
                q_rec = dict(rec)
                q_rec["quarantine_reasons"] = reasons
                quarantined.append(q_rec)
                if len(quarantine_samples) < 25:
                    quarantine_samples.append({
                        "id": rec.get("id") or rec.get("root_id") or f"row_{total_input}",
                        "reasons": reasons,
                    })
                continue

            if deduplicate:
                cluster_id_raw = rec.get("cluster_id")
                cluster_id = str(cluster_id_raw).strip() if cluster_id_raw not in (None, "") else None
                t_sha_b = bytes.fromhex(fp["text_sha256"])
                traj_sha_b = bytes.fromhex(fp["trajectory_sha256"])

                # Exact text duplicate -> ALWAYS quarantine (even within same cluster_id)
                if t_sha_b in seen_text_hashes:
                    reasons.append("intra_corpus_exact_duplicate")

                # Canonical trajectory duplicate -> quarantine unless distinct twin in same cluster_id
                if not reasons and traj_sha_b in seen_traj_hashes:
                    _, prev_cluster = seen_traj_hashes[traj_sha_b]
                    if cluster_id is not None and cluster_id == prev_cluster:
                        twins_preserved += 1
                    else:
                        reasons.append("intra_corpus_trajectory_duplicate")

                # Densified 128-bin OPMH LSH near-duplicate / containment check (single fast pass)
                hashed: Optional[array.array] = None
                band_keys: Optional[List[int]] = None
                if not reasons and len(shingles) >= self.min_shingles_for_match:
                    hashed = _hash_shingles_sorted(shingles)
                    band_keys = _opmh_lsh_band_hashes(hashed)
                    # Multi-band LSH voting: at J=0.80, E[band hits] = 13.1/32, P(>=2 hits) = 99.99999%.
                    # Filtering out 1-band noise eliminates O(N) false candidate scans on repetitive macros.
                    cand_votes: Counter[int] = Counter()
                    for key in band_keys:
                        hits = corpus_lsh.get(key)
                        if hits is not None and len(hits) <= _max_bucket_scan:
                            for hid in hits:
                                cand_votes[hid] += 1
                    cands_list = [cid for cid, v in cand_votes.most_common(_max_cands_scan) if v >= 2]
                    if not cands_list and len(cand_votes) <= 8:
                        cands_list = list(cand_votes.keys())
                    twin_matched = False
                    for cid in cands_list:
                        other_h = corpus_shingle_hashes[cid]
                        jacc, cont = _sorted_jaccard_containment(hashed, other_h)
                        if jacc >= self.jaccard_threshold or cont >= self.containment_threshold:
                            other_cluster = corpus_clusters[cid]
                            if cluster_id is not None and cluster_id == other_cluster:
                                twin_matched = True
                                continue
                            reasons.append(f"intra_corpus_near_duplicate:J={jacc:.3f}:C={cont:.3f}")
                            break
                    if not reasons and twin_matched:
                        twins_preserved += 1

                if reasons:
                    for r in reasons:
                        reason_counts[r.split(":", 1)[0]] += 1
                    q_rec = dict(rec)
                    q_rec["quarantine_reasons"] = reasons
                    quarantined.append(q_rec)
                    if len(quarantine_samples) < 25:
                        quarantine_samples.append({
                            "id": rec.get("id") or rec.get("root_id") or f"row_{total_input}",
                            "reasons": reasons,
                        })
                    continue

                # Register accepted record in intra-corpus index
                acc_idx = len(accepted)
                seen_text_hashes[t_sha_b] = acc_idx
                seen_traj_hashes.setdefault(traj_sha_b, (acc_idx, cluster_id))
                if hashed is None:
                    hashed = _hash_shingles_sorted(shingles) if len(shingles) >= self.min_shingles_for_match else array.array("Q")
                corpus_shingle_hashes.append(hashed)
                corpus_clusters.append(cluster_id)
                if len(hashed) >= self.min_shingles_for_match:
                    if band_keys is None:
                        band_keys = _opmh_lsh_band_hashes(hashed)
                    for key in band_keys:
                        bucket = corpus_lsh.get(key)
                        if bucket is None:
                            arr_b = array.array("I")
                            arr_b.append(acc_idx)
                            corpus_lsh[key] = arr_b
                        elif len(bucket) <= _max_bucket_scan:
                            bucket.append(acc_idx)

            accepted.append(rec)

        report = {
            "total_input": total_input,
            "accepted_count": len(accepted),
            "quarantined_count": len(quarantined),
            "acceptance_rate_pct": round(100.0 * len(accepted) / max(1, total_input), 2),
            "counterfactual_twins_preserved": twins_preserved,
            "reason_counts": dict(reason_counts.most_common()),
            "quarantine_samples": quarantine_samples,
            "index_summary": self.summary(),
        }
        return accepted, quarantined, report


# ---------------------------------------------------------------------------
# 9. PARTITION DISJOINTNESS ASSERTION & MODULE-LEVEL CONVENIENCE API
# ---------------------------------------------------------------------------

_DEFAULT_INDEX: Optional[DecontaminationIndex] = None


def _get_default_index() -> DecontaminationIndex:
    global _DEFAULT_INDEX
    if _DEFAULT_INDEX is None:
        _DEFAULT_INDEX = DecontaminationIndex(ROOT)
    return _DEFAULT_INDEX


def check_record(record: Dict[str, Any], index: Optional[DecontaminationIndex] = None) -> Dict[str, Any]:
    """Check a single record for benchmark leakage. Returns {'ok': bool, 'reasons': list[str]}."""
    idx = index if index is not None else _get_default_index()
    return idx.check_record(record)


def assert_disjoint_partitions(
    part_a: Sequence[Dict[str, Any]],
    part_b: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Verify zero intersection between two partitions on seeds, roots/clusters, IDs, and fingerprints."""
    def _collect(part: Sequence[Dict[str, Any]]) -> Dict[str, Set[Any]]:
        seeds: Set[int] = set()
        roots: Set[str] = set()
        ids: Set[str] = set()
        text_fps: Set[str] = set()
        traj_fps: Set[str] = set()
        scen_fps: Set[str] = set()
        for r in part:
            for k in ("seed", "world_seed", "root_seed"):
                v = r.get(k)
                if isinstance(v, int) and not isinstance(v, bool):
                    seeds.add(v)
            if isinstance(r.get("task"), dict) and isinstance(r["task"].get("seed"), int):
                seeds.add(r["task"]["seed"])
            for k in ("root_id", "cluster_id"):
                if r.get(k):
                    roots.add(str(r[k]))
            if r.get("id"):
                ids.add(str(r["id"]))
            fp = canonical_trajectory_fingerprint(r)
            text_fps.add(fp["text_sha256"])
            traj_fps.add(fp["trajectory_sha256"])
            if fp["scenario_sha256"]:
                scen_fps.add(fp["scenario_sha256"])
        return {
            "seeds": seeds,
            "roots": roots,
            "ids": ids,
            "text_fps": text_fps,
            "traj_fps": traj_fps,
            "scen_fps": scen_fps,
        }

    a = _collect(part_a)
    b = _collect(part_b)
    collisions = {
        k: len(a[k] & b[k]) for k in ("seeds", "roots", "ids", "text_fps", "traj_fps", "scen_fps")
    }
    return {
        "disjoint": all(v == 0 for v in collisions.values()),
        "collisions": collisions,
    }


# ---------------------------------------------------------------------------
# 10. CLI ENTRYPOINT
# ---------------------------------------------------------------------------


def _iter_jsonl(paths: Sequence[Path]) -> Iterable[Dict[str, Any]]:
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Input JSONL not found: {p}")
        with p.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {p}:{line_no}: {exc}") from exc


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="M2X OMEGA v7 Zero-Leak Decontamination & Deduplication Gate"
    )
    ap.add_argument("--input", nargs="+", required=True, type=Path, help="Input JSONL file(s)")
    ap.add_argument("--output", required=True, type=Path, help="Output accepted JSONL file")
    ap.add_argument("--report", required=True, type=Path, help="Output JSON report path")
    ap.add_argument("--quarantine", type=Path, default=None, help="Optional JSONL path for quarantined records")
    ap.add_argument("--no-dedup", action="store_true", help="Disable intra-corpus deduplication (bench checks still run)")
    ap.add_argument("--extra-bench-dir", nargs="*", type=Path, default=(), help="Optional extra benchmark directories to index")
    ap.add_argument("--fail-on-leak", action="store_true", help="Exit 1 if any benchmark leak is found")
    args = ap.parse_args(argv)

    index = DecontaminationIndex(root=ROOT, extra_bench_dirs=args.extra_bench_dir)
    accepted, quarantined, report = index.admit_corpus(
        _iter_jsonl(args.input),
        deduplicate=not args.no_dedup,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for rec in accepted:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if args.quarantine is not None:
        args.quarantine.parent.mkdir(parents=True, exist_ok=True)
        with args.quarantine.open("w", encoding="utf-8") as fh:
            for rec in quarantined:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False))

    if args.fail_on_leak:
        bench_leaks = sum(
            cnt
            for reason, cnt in report["reason_counts"].items()
            if not reason.startswith("intra_corpus_")
        )
        if bench_leaks > 0:
            print(f"[DECONTAMINATION FAILED] Detected {bench_leaks} benchmark leaks.", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
