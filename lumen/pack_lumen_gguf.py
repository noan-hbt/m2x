"""Standalone GGUF Packer for M2X-LUMEN Retro-Looped V1 & V2 checkpoints.

Reads an existing quantized or F16 base GGUF (e.g. `m2x_lumen_v11_RL-Q8_0.gguf`),
copies all base metadata & tensors verbatim, appends all canonical `lumen.*`
GGUF metadata keys (including V2 `lumen.diff_attn_version` and `lumen.use_uploop_gates`)
and all trained LUMEN tensors from `lumen_adapters.pt`, records exact SHA-256 digests
in `lumen.tensor_manifest`, and writes `<out_gguf>`.

Usage:
    python -B lumen/pack_lumen_gguf.py \
        --base-gguf m2x_lumen_v11_RL-Q8_0.gguf \
        --adapters lumen_upcycle_v2/latest/lumen_adapters.pt \
        --lumen-config lumen_upcycle_v2/latest/lumen_config.json \
        --out-gguf m2x_lumen_v2_looped-Q8_0.gguf
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Canonical PyTorch state_dict key -> GGUF tensor name mapping (V1 + V2).
_EXACT_KEY_MAP: Dict[str, Tuple[str, str]] = {
    "inject_norm.weight": ("lumen.inject_norm.weight", "f32"),
    "alpha_r": ("lumen.alpha_r", "f32"),
    "step_embeddings": ("lumen.step_embed.weight", "f32"),
    "loop_lora.lora_A": ("lumen.loop_lora.lora_a", "f16"),
    "loop_lora.lora_B": ("lumen.loop_lora.lora_b", "f16"),
    "uploop_gates": ("lumen.uploop.gates", "f32"),
    "slot_cross_attn.projector.in_proj.weight": ("lumen.slot_xattn.proj.in.weight", "f16"),
    "slot_cross_attn.projector.in_proj.bias": ("lumen.slot_xattn.proj.in.bias", "f32"),
    "slot_cross_attn.projector.out_proj.weight": ("lumen.slot_xattn.proj.out.weight", "f16"),
    "slot_cross_attn.projector.out_proj.bias": ("lumen.slot_xattn.proj.out.bias", "f32"),
    "slot_cross_attn.projector.band_embed.weight": ("lumen.slot_xattn.proj.band_embed.weight", "f16"),
    "slot_cross_attn.projector.slot_pos_embed.weight": ("lumen.slot_xattn.proj.slot_pos_embed.weight", "f16"),
    "slot_cross_attn.projector.norm.weight": ("lumen.slot_xattn.proj.norm.weight", "f32"),
    "slot_cross_attn.projector.band_ids": ("lumen.slot_xattn.proj.band_ids", "i64"),
    "slot_cross_attn.projector.slot_positions": ("lumen.slot_xattn.proj.slot_positions", "i64"),
    "slot_cross_attn.q_norm.weight": ("lumen.slot_xattn.q_norm.weight", "f32"),
    "slot_cross_attn.kv_norm.weight": ("lumen.slot_xattn.kv_norm.weight", "f32"),
    "slot_cross_attn.q_proj.weight": ("lumen.slot_xattn.q_proj.weight", "f16"),
    "slot_cross_attn.k_proj.weight": ("lumen.slot_xattn.k_proj.weight", "f16"),
    "slot_cross_attn.v_proj.weight": ("lumen.slot_xattn.v_proj.weight", "f16"),
    "slot_cross_attn.o_proj.weight": ("lumen.slot_xattn.o_proj.weight", "f16"),
    "slot_cross_attn.gamma": ("lumen.slot_xattn.gamma", "f32"),
    "diff_norm.weight": ("lumen.diff_attn.norm.weight", "f32"),
    "diff_attn.q_proj.weight": ("lumen.diff_attn.q_proj.weight", "f16"),
    "diff_attn.k_proj.weight": ("lumen.diff_attn.k_proj.weight", "f16"),
    "diff_attn.v_proj.weight": ("lumen.diff_attn.v_proj.weight", "f16"),
    "diff_attn.o_proj.weight": ("lumen.diff_attn.o_proj.weight", "f16"),
    # DiffAttn V1
    "diff_attn.lambda_q1": ("lumen.diff_attn.lambda_q1", "f32"),
    "diff_attn.lambda_k1": ("lumen.diff_attn.lambda_k1", "f32"),
    "diff_attn.lambda_q2": ("lumen.diff_attn.lambda_q2", "f32"),
    "diff_attn.lambda_k2": ("lumen.diff_attn.lambda_k2", "f32"),
    "diff_attn.head_norm.weight": ("lumen.diff_attn.head_norm.weight", "f32"),
    # DiffAttn V2
    "diff_attn.lambda_proj.weight": ("lumen.diff_attn.lambda_proj.weight", "f32"),
    "diff_attn.lambda_proj.bias": ("lumen.diff_attn.lambda_proj.bias", "f32"),
    "diff_gamma": ("lumen.diff_attn.gamma", "f32"),
    "halting_gate.norm.weight": ("lumen.halt.norm.weight", "f32"),
    "halting_gate.proj.weight": ("lumen.halt.proj.weight", "f32"),
    "halting_gate.proj.bias": ("lumen.halt.proj.bias", "f32"),
    "coconut_adapter.norm.weight": ("lumen.coconut.norm.weight", "f32"),
    "coconut_adapter.fc1.weight": ("lumen.coconut.fc1.weight", "f16"),
    "coconut_adapter.fc2.weight": ("lumen.coconut.fc2.weight", "f16"),
}


def map_lumen_key(pt_key: str) -> Optional[Tuple[str, str]]:
    """Map a PyTorch `RetroLoopedWrapper` adapter key to `(gguf_name, target_dtype)`."""
    if pt_key in _EXACT_KEY_MAP:
        return _EXACT_KEY_MAP[pt_key]
    if pt_key.startswith("mtp_head.blocks."):
        rest = pt_key[len("mtp_head.blocks."):]
        parts = rest.split(".")
        if len(parts) == 3 and parts[0].isdigit():
            k, sub, kind = parts
            dt = "f32" if sub in ("norm", "out_norm") else "f16"
            return (f"lumen.mtp.{k}.{sub}.{kind}", dt)
    if pt_key == "mtp_head.shared_lm_head.weight":
        return ("lumen.mtp.shared_lm_head.weight", "f16")
    if pt_key.startswith("mtp_head.separate_lm_heads.") and pt_key.endswith(".weight"):
        k = pt_key.split(".")[2]
        if k.isdigit():
            return (f"lumen.mtp.{k}.lm_head.weight", "f16")
    return None


def _to_numpy(tensor: Any, target_dtype: str) -> Any:
    import numpy as np
    arr = tensor.detach().cpu()
    if target_dtype == "i64":
        return arr.to(dtype=tensor.dtype if str(tensor.dtype) == "torch.int64" else arr.long().dtype).numpy().astype(np.int64)
    if target_dtype == "f16":
        return arr.float().numpy().astype(np.float16)
    return arr.float().numpy().astype(np.float32)


def pack_lumen_gguf(
    base_gguf: pathlib.Path,
    adapters_path: pathlib.Path,
    lumen_config_path: pathlib.Path,
    out_gguf: pathlib.Path,
) -> Dict[str, Any]:
    import gguf
    import torch

    cfg = json.loads(lumen_config_path.read_text(encoding="utf-8"))
    sd = torch.load(str(adapters_path), map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]

    reader = gguf.GGUFReader(str(base_gguf))
    arch = "llama"
    arch_field = reader.fields.get("general.architecture")
    if arch_field is not None:
        arch = bytes(arch_field.parts[arch_field.data[0]]).decode("utf-8", errors="replace")

    writer = gguf.GGUFWriter(str(out_gguf), arch=arch)

    # Copy base KV metadata verbatim (except keys rewritten by writer or overridden by lumen.*)
    skip_prefixes = ("general.architecture", "GGUF.", "lumen.")
    for k, field in reader.fields.items():
        if any(k == p or k.startswith(p) for p in skip_prefixes):
            continue
        try:
            ft = field.types[0]
            if ft == gguf.GGUFValueType.STRING:
                val = bytes(field.parts[field.data[0]]).decode("utf-8")
                writer.add_string(k, val)
            elif ft == gguf.GGUFValueType.UINT32:
                writer.add_uint32(k, int(field.parts[field.data[0]][0]))
            elif ft == gguf.GGUFValueType.INT32:
                writer.add_int32(k, int(field.parts[field.data[0]][0]))
            elif ft == gguf.GGUFValueType.FLOAT32:
                writer.add_float32(k, float(field.parts[field.data[0]][0]))
            elif ft == gguf.GGUFValueType.BOOL:
                writer.add_bool(k, bool(field.parts[field.data[0]][0]))
            elif ft == gguf.GGUFValueType.ARRAY and len(field.types) >= 2:
                elem_t = field.types[1]
                if elem_t == gguf.GGUFValueType.STRING:
                    vals = [bytes(field.parts[i]).decode("utf-8") for i in field.data]
                    writer.add_array(k, vals)
                elif elem_t == gguf.GGUFValueType.FLOAT32:
                    vals = [float(field.parts[i][0]) for i in field.data]
                    writer.add_array(k, vals)
                elif elem_t == gguf.GGUFValueType.INT32:
                    vals = [int(field.parts[i][0]) for i in field.data]
                    writer.add_array(k, vals)
                elif elem_t == gguf.GGUFValueType.UINT32:
                    vals = [int(field.parts[i][0]) for i in field.data]
                    writer.add_array(k, vals)
        except Exception:
            continue

    # Emit canonical LUMEN metadata (V1 + V2)
    max_loops = int(cfg.get("max_loops", 4))
    diff_v = int(cfg.get("diff_attn_version", 1))
    use_uploop = bool(cfg.get("use_uploop_gates", False))
    writer.add_string("lumen.arch_version", "lumen.retro_looped.v2" if (diff_v == 2 or use_uploop) else "lumen.retro_looped.v1")
    writer.add_uint32("lumen.num_layers", int(cfg.get("num_layers", 26)))
    writer.add_uint32("lumen.prelude_end", int(cfg.get("prelude_end", 6)))
    writer.add_uint32("lumen.core_end", int(cfg.get("core_end", 20)))
    writer.add_uint32("lumen.max_loops", max_loops)
    writer.add_uint32("lumen.d_model", int(cfg.get("d_model", 3072)))
    writer.add_uint32("lumen.lora_r", int(cfg.get("lora_r", 16)))
    writer.add_float32("lumen.lora_alpha", float(cfg.get("lora_alpha", 16.0)))
    writer.add_uint32("lumen.slot_count", int(cfg.get("slot_count", 32)))
    writer.add_uint32("lumen.slot_dim", int(cfg.get("slot_dim", 32)))
    writer.add_uint32("lumen.slot_num_heads", int(cfg.get("slot_num_heads", 8)))
    writer.add_uint32("lumen.diff_num_heads", int(cfg.get("diff_num_heads", 8)))
    writer.add_float32("lumen.diff_lambda_init", float(cfg.get("diff_lambda_init", 0.2)))
    writer.add_uint32("lumen.diff_attn_version", diff_v)
    writer.add_bool("lumen.use_uploop_gates", use_uploop)
    writer.add_uint32("lumen.mtp_steps", int(cfg.get("mtp_steps", 3)))
    writer.add_float32("lumen.halt_threshold", float(cfg.get("halt_threshold", 0.85)))
    writer.add_float32("lumen.halting_prior_p", float(cfg.get("halting_prior_p", 0.5)))
    writer.add_bool("lumen.use_loop_lora", bool(cfg.get("use_loop_lora", True)))
    writer.add_bool("lumen.use_state_slots", bool(cfg.get("use_state_slots", True)))
    writer.add_bool("lumen.use_diff_attn", bool(cfg.get("use_diff_attn", True)))
    writer.add_bool("lumen.use_mtp", bool(cfg.get("use_mtp", True)))
    writer.add_bool("lumen.tie_mtp_lm_head", bool(cfg.get("tie_mtp_lm_head", True)))

    alpha_list = [0.0]
    if "alpha_r" in sd and sd["alpha_r"].numel() > 0:
        alpha_list.extend(float(x) for x in sd["alpha_r"].detach().cpu().float().tolist())
    while len(alpha_list) < max_loops:
        alpha_list.append(float(cfg.get("alpha_init", 0.5)))
    writer.add_array("lumen.alpha_r", alpha_list[:max_loops])

    # Copy base tensors verbatim
    base_count = 0
    for tensor in reader.tensors:
        writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)
        base_count += 1

    # Append canonical LUMEN tensors with SHA-256 manifest
    manifest: Dict[str, Dict[str, Any]] = {}
    lumen_count = 0
    for pt_key in sorted(sd.keys()):
        if pt_key.startswith("backbone."):
            continue
        mapped = map_lumen_key(pt_key)
        if mapped is None:
            continue
        gguf_name, dt = mapped
        raw_t = sd[pt_key]
        if raw_t.numel() == 0:
            # GGML/GGUF forbids 0-element tensors (e.g. alpha_r when max_loops==1)
            continue
        if pt_key == "step_embeddings" and raw_t.ndim == 4:
            raw_t = raw_t.squeeze(1).squeeze(1)
        arr = _to_numpy(raw_t, dt)
        digest = hashlib.sha256(arr.tobytes()).hexdigest()
        writer.add_tensor(gguf_name, arr)
        manifest[gguf_name] = {
            "pt_key": pt_key,
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "sha256": digest,
        }
        lumen_count += 1

    writer.add_string("lumen.tensor_manifest", json.dumps(manifest, sort_keys=True))
    writer.add_string("lumen.step_embeddings", "lumen.step_embed.weight")
    writer.add_string("lumen.lora_tensor_map", json.dumps({"post_core": ["lumen.loop_lora.lora_a", "lumen.loop_lora.lora_b"]}))

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    return {
        "ok": True,
        "out_gguf": str(out_gguf),
        "bytes": out_gguf.stat().st_size,
        "base_tensors": base_count,
        "lumen_tensors": lumen_count,
        "diff_attn_version": diff_v,
        "use_uploop_gates": use_uploop,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Pack M2X-LUMEN adapters (V1/V2) into a ggml_looped GGUF")
    ap.add_argument("--base-gguf", type=pathlib.Path, required=True)
    ap.add_argument("--adapters", type=pathlib.Path, required=True)
    ap.add_argument("--lumen-config", type=pathlib.Path, required=True)
    ap.add_argument("--out-gguf", type=pathlib.Path, required=True)
    args = ap.parse_args(argv)
    res = pack_lumen_gguf(args.base_gguf, args.adapters, args.lumen_config, args.out_gguf)
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
