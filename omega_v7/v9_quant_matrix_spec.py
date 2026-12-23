#!/usr/bin/env python3
"""M2X OMEGA v9 — Pillar 9 Quantization Matrix Spec, GGUF Tensor Auditor & Promotion Gate.

Fixes v7/v8.1/v8.2 export bugs discovered in Pillar 9 Phase 1:
  1. `colab/run_ovh_omega_v81.sh:407` ran `llama-imatrix ... --chunks 64 || true` (1/16 of the file,
     default `-c 512`, silent fallback to no imatrix on failure).
  2. `EXPORT_QUANT_SPECS` omitted `Q6_K` and `IQ4_XS`.
  3. `Q5_K_M` and `Q5_K_M_io6` had IDENTICAL SHA256 (`a3b7047af2c9...`, 2,473,649,792 bytes) in
     `results/omega_v7_h100/m2x_omega_v7_export_manifest.json` (no-op io6 override on tied lm_head).
  4. Zero `bench_v3` evals existed for v8/v8.1/v8.2 `Q6_K` or `Q5_K_M`.

CLI:
  python omega_v7/v9_quant_matrix_spec.py --selftest
  python omega_v7/v9_quant_matrix_spec.py --print-matrix
  python omega_v7/v9_quant_matrix_spec.py --check-dir /path/to/ggufs --out report.json
  python omega_v7/v9_quant_matrix_spec.py --check-gate --baseline-json ... --candidate-json ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ggml_type enum values from ggml/include/ggml.h (stable across llama.cpp GGUF v2/v3)
GGML_TYPE_NAMES: Dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
}

# GGUF metadata value type IDs
_META_SCALAR_SIZES: Dict[int, int] = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}

# Controlled A/B matrix for Pillar 9 (Q8_0 baseline + old v7 vs v9_1024 imatrix across 4/5/6-bit).
# Note: `Q5_K_M_io6` is intentionally REMOVED (verified no-op duplicate SHA256 on tied Ministral-3-3B).
V9_IMATRIX_PROFILES: Dict[str, Dict[str, Any]] = {
    "none": {"file": None, "ctx": 0, "chunks": 0, "batch": 0},
    "v7_512_c1024": {
        "file": "data/omega_v7/serialized/imatrix_calibration_512.txt",
        "ctx": 1024,
        "chunks": 512,
        "batch": 512,
        "note": "Control: stale v7 file at train_omega_v7.py defaults (-c 1024 --chunks 512).",
    },
    "v7_512_c512_k64_bug": {
        "file": "data/omega_v7/serialized/imatrix_calibration_512.txt",
        "ctx": 512,
        "chunks": 64,
        "batch": 512,
        "note": "Optional exact reproduction of run_ovh_omega_v81.sh:407 bug (--chunks 64).",
    },
    "v9_1024_c2048": {
        "file": "data/omega_v9/imatrix_calibration_v9_1024.txt",
        "ctx": 2048,
        "chunks": 1024,
        "batch": 512,
        "note": "Candidate: stratified v9 calibration with <mem>/give/friction/F03/F04/FR.",
    },
}

V9_QUANT_MATRIX: Tuple[Dict[str, Any], ...] = (
    {
        "label": "Q8_0",
        "quant_type": "Q8_0",
        "imatrix_profile": "none",
        "extra_args": [],
        "target_vram_tier": "V100S_32GB_and_6GB_plus",
        "expected_gb_3b": 3.40,
    },
    {
        "label": "Q6_K_v7im",
        "quant_type": "Q6_K",
        "imatrix_profile": "v7_512_c1024",
        "extra_args": [],
        "target_vram_tier": "4GB_plus_high_fidelity",
        "expected_gb_3b": 2.63,
    },
    {
        "label": "Q6_K_v9im",
        "quant_type": "Q6_K",
        "imatrix_profile": "v9_1024_c2048",
        "extra_args": [],
        "target_vram_tier": "4GB_plus_high_fidelity",
        "expected_gb_3b": 2.63,
    },
    {
        "label": "Q5_K_M_v7im",
        "quant_type": "Q5_K_M",
        "imatrix_profile": "v7_512_c1024",
        "extra_args": [],
        "target_vram_tier": "4GB_balanced",
        "expected_gb_3b": 2.30,
    },
    {
        "label": "Q5_K_M_v9im",
        "quant_type": "Q5_K_M",
        "imatrix_profile": "v9_1024_c2048",
        "extra_args": [],
        "target_vram_tier": "4GB_balanced",
        "expected_gb_3b": 2.30,
    },
    {
        "label": "Q4_K_M_v7im",
        "quant_type": "Q4_K_M",
        "imatrix_profile": "v7_512_c1024",
        "extra_args": [],
        "target_vram_tier": "4GB_low_mem",
        "expected_gb_3b": 2.00,
    },
    {
        "label": "Q4_K_M_v9im",
        "quant_type": "Q4_K_M",
        "imatrix_profile": "v9_1024_c2048",
        "extra_args": [],
        "target_vram_tier": "4GB_low_mem",
        "expected_gb_3b": 2.00,
    },
    {
        "label": "Q4_K_M_io8_v9im",
        "quant_type": "Q4_K_M",
        "imatrix_profile": "v9_1024_c2048",
        "extra_args": ["--token-embedding-type", "Q8_0", "--output-tensor-type", "Q8_0"],
        "target_vram_tier": "4GB_low_mem_sharp_dsl",
        "expected_gb_3b": 2.15,
        "allow_skip_if_dup_dtype": False,
    },
    {
        "label": "IQ4_XS_v7im",
        "quant_type": "IQ4_XS",
        "imatrix_profile": "v7_512_c1024",
        "extra_args": [],
        "target_vram_tier": "3GB_stretch",
        "expected_gb_3b": 1.85,
    },
    {
        "label": "IQ4_XS_v9im",
        "quant_type": "IQ4_XS",
        "imatrix_profile": "v9_1024_c2048",
        "extra_args": [],
        "target_vram_tier": "3GB_stretch",
        "expected_gb_3b": 1.85,
    },
)

# Verified baselines (results/omega_v82/dpo_v81_v3.md & dpo_v81_Q4_K_M_v3.md)
BASELINES: Dict[str, Any] = {
    "dpo_v81_Q8_0": {
        "S_sim_mean": 45.46,
        "state_groundedness": 0.914,
        "F13_recovery_rate": 35.4,
        "F03_tool_economics": 41.7,
        "dsl_valid_pct": 99.9,
        "dsl_invalid": 6,
        "double_give": 11,
    },
    "dpo_v81_Q4_K_M_old_k64": {
        "S_sim_mean": 40.38,
        "delta_vs_q8_pp": -5.21,
        "state_groundedness": 0.897,
        "F13_recovery_rate": 25.0,
        "F03_tool_economics": 8.3,
        "dsl_valid_pct": 99.4,
        "dsl_invalid": 17,
        "double_give": 18,
    },
}

# Pillar 9 Promotion Rules
PROMOTION_GATES: Dict[str, Any] = {
    "replace_de1_q8_default": {
        "min_paired_delta_pp": -1.0,
        "min_ci95_low_pp": -3.0,
        "max_dsl_invalid": 8,
        "max_double_give": 12,
        "min_F03_pct": 35.0,
        "min_F13_pct": 30.0,
        "min_state_groundedness": 0.905,
    },
    "low_vram_quant_tier": {
        "min_gain_over_old_q4km_pp": 3.0,
        "min_S_sim_mean": 43.38,
        "require_unique_sha256": True,
        "require_unique_tensor_dtype_sig": True,
    },
}

# Known historical duplicate SHA256 bug to catch explicitly
KNOWN_NOOP_DUPLICATE_NOTES: Tuple[str, ...] = (
    "v7 Q5_K_M == Q5_K_M_io6 sha256=a3b7047af2c9f67b83962a99b6bbca84d796e3ae3eefb719f5d2f52d38865bcb (2,473,649,792 B)",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_u32(fh) -> int:
    b = fh.read(4)
    if len(b) < 4:
        raise EOFError("Truncated GGUF uint32")
    return struct.unpack("<I", b)[0]


def _read_u64(fh) -> int:
    b = fh.read(8)
    if len(b) < 8:
        raise EOFError("Truncated GGUF uint64")
    return struct.unpack("<Q", b)[0]


def _read_gguf_string(fh) -> str:
    n = _read_u64(fh)
    b = fh.read(n)
    if len(b) < n:
        raise EOFError(f"Truncated GGUF string (expected {n} bytes)")
    return b.decode("utf-8", errors="replace")


def _skip_meta_value(fh, vtype: int) -> None:
    if vtype == 8:  # STRING
        n = _read_u64(fh)
        fh.seek(n, 1)
    elif vtype == 9:  # ARRAY
        elem_type = _read_u32(fh)
        count = _read_u64(fh)
        if elem_type in _META_SCALAR_SIZES:
            fh.seek(count * _META_SCALAR_SIZES[elem_type], 1)
        else:
            for _ in range(count):
                _skip_meta_value(fh, elem_type)
    elif vtype in _META_SCALAR_SIZES:
        fh.seek(_META_SCALAR_SIZES[vtype], 1)
    else:
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def inspect_gguf_tensors(path: Path) -> Dict[str, Any]:
    """Pure-Python GGUF v2/v3 tensor table inspector (zero external deps)."""
    if not path.is_file():
        return {"ok": False, "path": str(path), "reason": "file_missing"}
    size = path.stat().st_size
    with path.open("rb") as fh:
        magic = fh.read(4)
        if magic != b"GGUF":
            return {"ok": False, "path": str(path), "bytes": size, "reason": f"bad_magic_{magic!r}"}
        version = _read_u32(fh)
        if version not in (2, 3):
            return {"ok": False, "path": str(path), "bytes": size, "reason": f"unsupported_version_{version}"}
        n_tensors = _read_u64(fh)
        n_kv = _read_u64(fh)
        for _ in range(n_kv):
            _read_gguf_string(fh)
            vtype = _read_u32(fh)
            _skip_meta_value(fh, vtype)

        tensors: List[Dict[str, Any]] = []
        dtype_hist: Counter[str] = Counter()
        key_tensors: Dict[str, str] = {}
        key_names = (
            "token_embd.weight",
            "output.weight",
            "output_norm.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_output.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
        )
        sig_hasher = hashlib.sha256()
        for _ in range(n_tensors):
            name = _read_gguf_string(fh)
            n_dims = _read_u32(fh)
            dims = [_read_u64(fh) for _ in range(n_dims)]
            t_id = _read_u32(fh)
            offset = _read_u64(fh)
            t_name = GGML_TYPE_NAMES.get(t_id, f"UNKNOWN_{t_id}")
            dtype_hist[t_name] += 1
            if name in key_names:
                key_tensors[name] = t_name
            sig_hasher.update(f"{name}:{t_name}:{dims}\n".encode("utf-8"))
            tensors.append({"name": name, "dims": dims, "dtype": t_name, "offset": offset})

    return {
        "ok": True,
        "path": str(path),
        "bytes": size,
        "gguf_version": version,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "dtype_histogram": dict(dtype_hist.most_common()),
        "key_tensor_dtypes": key_tensors,
        "tensor_dtype_sig_sha256": sig_hasher.hexdigest()[:16],
    }


def audit_export_dir(models_dir: Path, *, pattern: str = "*.gguf") -> Dict[str, Any]:
    """Audit all exported GGUFs for valid headers, unique SHA256, and unique tensor-dtype layouts."""
    files = sorted(
        p for p in models_dir.glob(pattern)
        if not p.name.endswith(".imatrix.gguf") and ".tmp." not in p.name and "-F16." not in p.name
    )
    if not files:
        return {"ok": False, "reason": "no_gguf_files_found", "models_dir": str(models_dir)}

    entries: List[Dict[str, Any]] = []
    sha_to_names: Dict[str, List[str]] = {}
    sig_to_names: Dict[str, List[str]] = {}
    all_ok = True

    for p in files:
        info = inspect_gguf_tensors(p)
        if not info["ok"]:
            all_ok = False
            entries.append(info)
            continue
        sha = sha256_file(p)
        info["sha256"] = sha
        info["name"] = p.name
        sha_to_names.setdefault(sha, []).append(p.name)
        sig = info["tensor_dtype_sig_sha256"]
        sig_to_names.setdefault(sig, []).append(p.name)
        entries.append(info)

    dup_sha = {k: v for k, v in sha_to_names.items() if len(v) > 1}
    dup_sig = {k: v for k, v in sig_to_names.items() if len(v) > 1}
    if dup_sha:
        all_ok = False
    if dup_sig:
        all_ok = False

    return {
        "ok": all_ok,
        "models_dir": str(models_dir),
        "count": len(entries),
        "duplicate_sha256": dup_sha,
        "duplicate_tensor_dtype_sig": dup_sig,
        "artifacts": entries,
    }


def _extract_violations(report: Dict[str, Any]) -> Dict[str, int]:
    reps = report.get("reports") or []
    counts: Counter[str] = Counter()
    for r in reps:
        top = (
            r.get("critical_violation_counts")
            or r.get("top_critical_violations")
            or r.get("critical_violations")
            or {}
        )
        if isinstance(top, dict):
            for k, v in top.items():
                counts[str(k)] += int(v)
    return dict(counts)


def evaluate_promotion_gate(candidate_report: Dict[str, Any], baseline_report: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Evaluate a candidate quant bench_v3 JSON against Pillar 9 promotion gates."""
    s_sim = float(candidate_report.get("S_sim_mean") or 0.0)
    grd = float(candidate_report.get("state_groundedness") or 0.0)
    f13 = float(candidate_report.get("F13_recovery_rate") or 0.0)
    cmp = candidate_report.get("comparison") or {}
    delta = cmp.get("delta_mean")
    ci_low = cmp.get("ci95_low")
    if delta is None and baseline_report is not None:
        delta = s_sim - float(baseline_report.get("S_sim_mean") or 0.0)

    vios = _extract_violations(candidate_report)
    dsl_inv = int(vios.get("dsl_invalid", 0))
    dbl_give = int(vios.get("double_give", 0))

    # Extract F03 from first report families/per_family dict
    f03 = None
    reps = candidate_report.get("reports") or []
    if reps:
        fams = reps[0].get("families") or reps[0].get("per_family") or {}
        if isinstance(fams, dict):
            fam = fams.get("F03_tool_economics")
            if isinstance(fam, dict):
                f03 = float(fam.get("strict_pct", fam.get("strict", 0.0)))

    g_de1 = PROMOTION_GATES["replace_de1_q8_default"]
    de1_checks = {
        "delta_ok": (delta is not None and float(delta) >= g_de1["min_paired_delta_pp"]),
        "ci_low_ok": (ci_low is None or float(ci_low) >= g_de1["min_ci95_low_pp"]),
        "dsl_invalid_ok": dsl_inv <= g_de1["max_dsl_invalid"],
        "double_give_ok": dbl_give <= g_de1["max_double_give"],
        "f13_ok": f13 >= g_de1["min_F13_pct"],
        "f03_ok": (f03 is None or f03 >= g_de1["min_F03_pct"]),
        "grd_ok": grd >= g_de1["min_state_groundedness"],
    }

    g_low = PROMOTION_GATES["low_vram_quant_tier"]
    low_ok = s_sim >= g_low["min_S_sim_mean"]

    return {
        "S_sim_mean": s_sim,
        "delta_pp": delta,
        "ci95_low_pp": ci_low,
        "state_groundedness": grd,
        "F13_recovery_rate": f13,
        "F03_tool_economics": f03,
        "dsl_invalid": dsl_inv,
        "double_give": dbl_give,
        "de1_default_gate_pass": all(de1_checks.values()),
        "de1_checks": de1_checks,
        "low_vram_tier_gate_pass": low_ok,
    }


def _write_synthetic_gguf(path: Path, tensors: List[Tuple[str, List[int], int]], payload: bytes = b"\x00" * 64) -> None:
    def _str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)  # version 3
    buf += struct.pack("<Q", len(tensors))
    buf += struct.pack("<Q", 1)  # 1 metadata KV
    buf += _str("general.architecture")
    buf += struct.pack("<I", 8)  # STRING
    buf += _str("ministral3")
    offset = 0
    for name, dims, t_id in tensors:
        buf += _str(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<I", t_id)
        buf += struct.pack("<Q", offset)
        offset += 32
    buf += payload
    path.write_bytes(bytes(buf))


def run_selftest() -> int:
    with tempfile.TemporaryDirectory() as td:
        d_ok = Path(td) / "ok"
        d_ok.mkdir()
        _write_synthetic_gguf(d_ok / "m-Q8_0.gguf", [("token_embd.weight", [32, 32], 8), ("blk.0.attn_q.weight", [32, 32], 8)], b"Q8" * 32)
        _write_synthetic_gguf(d_ok / "m-Q6_K.gguf", [("token_embd.weight", [32, 32], 14), ("blk.0.attn_q.weight", [32, 32], 14)], b"Q6" * 32)
        _write_synthetic_gguf(d_ok / "m-Q4_K_M.gguf", [("token_embd.weight", [32, 32], 14), ("blk.0.attn_q.weight", [32, 32], 12)], b"Q4" * 32)
        rep_ok = audit_export_dir(d_ok)
        assert rep_ok["ok"], f"Expected ok audit, got: {rep_ok}"
        by_name = {a["name"]: a for a in rep_ok["artifacts"]}
        assert by_name["m-Q8_0.gguf"]["key_tensor_dtypes"]["token_embd.weight"] == "Q8_0"
        assert by_name["m-Q6_K.gguf"]["key_tensor_dtypes"]["token_embd.weight"] == "Q6_K"
        assert by_name["m-Q4_K_M.gguf"]["key_tensor_dtypes"]["blk.0.attn_q.weight"] == "Q4_K"

        d_dup = Path(td) / "dup"
        d_dup.mkdir()
        _write_synthetic_gguf(d_dup / "m-Q5_K_M.gguf", [("token_embd.weight", [32, 32], 14), ("blk.0.attn_q.weight", [32, 32], 13)], b"SAME" * 16)
        _write_synthetic_gguf(d_dup / "m-Q5_K_M_io6.gguf", [("token_embd.weight", [32, 32], 14), ("blk.0.attn_q.weight", [32, 32], 13)], b"SAME" * 16)
        rep_dup = audit_export_dir(d_dup)
        assert not rep_dup["ok"], "Expected duplicate SHA256 audit to FAIL"
        assert len(rep_dup["duplicate_sha256"]) == 1
        assert len(rep_dup["duplicate_tensor_dtype_sig"]) == 1

    print(json.dumps({"selftest": "PASS", "distinct_case_ok": True, "dup_noop_caught": True}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="M2X OMEGA v9 Pillar 9 Quantization Matrix Spec & GGUF Auditor")
    ap.add_argument("--selftest", action="store_true", help="Run synthetic GGUF parser + duplicate-SHA selftest")
    ap.add_argument("--print-matrix", action="store_true", help="Print full v9 quant matrix spec as JSON")
    ap.add_argument("--check-dir", default="", help="Audit directory of exported .gguf files")
    ap.add_argument("--out", default="", help="Optional JSON output path for --check-dir")
    ap.add_argument("--check-gate", action="store_true", help="Evaluate promotion gate on candidate JSON")
    ap.add_argument("--candidate-json", default="")
    ap.add_argument("--baseline-json", default="")
    args = ap.parse_args()

    if args.selftest:
        return run_selftest()
    if args.print_matrix:
        payload = {
            "imatrix_profiles": V9_IMATRIX_PROFILES,
            "quant_matrix": list(V9_QUANT_MATRIX),
            "baselines": BASELINES,
            "promotion_gates": PROMOTION_GATES,
            "known_noop_duplicates": list(KNOWN_NOOP_DUPLICATE_NOTES),
        }
        print(json.dumps(payload, indent=2))
        return 0
    if args.check_dir:
        rep = audit_export_dir(Path(args.check_dir))
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return 0 if rep["ok"] else 2
    if args.check_gate:
        if not args.candidate_json:
            raise SystemExit("--candidate-json is required for --check-gate")
        cand = json.loads(Path(args.candidate_json).read_text(encoding="utf-8"))
        base = json.loads(Path(args.baseline_json).read_text(encoding="utf-8")) if args.baseline_json else None
        res = evaluate_promotion_gate(cand, base)
        print(json.dumps(res, indent=2))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
