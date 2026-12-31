"""PyTorch HTTP Inference Server for M2X-LUMEN Phase 3 (`RetroLoopedWrapper` V1/V2).

Exposes the exact `/health`, `/completion`, and `/v1/completions` contracts used by
`diamondbench_v1/engine.py:LLMClient` and `lumen/lumen_rollout.py`, so Phase 3
checkpoints (`lumen_adapters.pt` + `lumen_config.json`) can be evaluated on
DiamondBench v1, rolled out for Phase 3.5 RL, and played live immediately without
waiting for the C++ `ggml_looped` llama.cpp patch.

Key features:
  - Extracts `[1, 32, 32]` structured world-state slots on every turn via
    `lumen.world_state_encoder.encode_obs_text(prompt)["slot_matrix"]` (or honors
    caller-supplied `body["state_slots"]`).
  - Fast incremental decode using `LoopedKVCache` keyed by `(loop_iter, layer_idx)`.
  - Optional lossless greedy MTP-4 speculative draft/verify (`--use-mtp-speculative`).
  - Returns `completion_probabilities` when `n_probs > 0` for `lumen_rollout.py`.
  - Thread-safe via a single GPU execution lock (requests queue cleanly).
"""
from __future__ import annotations

import argparse
import ctypes
import dataclasses
import json
import math
import pathlib
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from lumen.arch_retro_looped import LoopedKVCache, RetroLoopedConfig, RetroLoopedWrapper
from lumen.world_state_encoder import encode_obs_text


class GBNFDeadEndError(RuntimeError):
    """Raised when native llama.cpp GBNF masking hits zero valid tokens (`valid <= 0`)."""

    def __init__(self, message: str, *, valid_count: int = 0) -> None:
        super().__init__(message)
        self.valid_count = int(valid_count)


class _GBNFSamplerHandle:
    """Per-request native llama.cpp GBNF grammar state."""

    def __init__(self, lib: Any, handle: Any, n_vocab: int) -> None:
        self._lib = lib
        self._handle = handle
        self.n_vocab = int(n_vocab)
        self.last_error: Optional[str] = None

    def mask_logits(self, logits_1d: torch.Tensor) -> torch.Tensor:
        if not self._handle:
            return logits_1d
        buf = logits_1d.detach().to(device="cpu", dtype=torch.float32).contiguous()
        ptr = ctypes.cast(buf.data_ptr(), ctypes.POINTER(ctypes.c_float))
        valid = int(self._lib.lumen_gbnf_apply(self._handle, ptr, int(buf.numel())))
        if valid <= 0:
            err = f"lumen_gbnf_apply returned valid={valid} (grammar dead-end; unmasked fallback forbidden)"
            self.last_error = err
            print(f"[lumen_hf_server] ERROR: {err}", file=sys.stderr, flush=True)
            raise GBNFDeadEndError(err, valid_count=valid)
        return buf.to(device=logits_1d.device, dtype=logits_1d.dtype)

    def accept(self, token_id: int) -> None:
        if self._handle:
            self._lib.lumen_gbnf_accept(self._handle, int(token_id))

    def close(self) -> None:
        if self._handle:
            self._lib.lumen_gbnf_free(self._handle)
            self._handle = None


class LlamaCppGBNFBridge:
    """Loads `liblumen_gbnf.so` + GGUF vocab (`vocab_only=True`, 0 VRAM) for exact GBNF masking."""

    def __init__(self, vocab_gguf: str, *, lib_path: Optional[str] = None) -> None:
        candidates = []
        if lib_path:
            candidates.append(pathlib.Path(lib_path))
        candidates.extend([
            pathlib.Path("/content/workspace/llama.cpp/build/bin/liblumen_gbnf.so"),
            ROOT / "lumen" / "liblumen_gbnf.so",
        ])
        chosen = next((p for p in candidates if p.is_file()), None)
        if chosen is None:
            raise FileNotFoundError(f"liblumen_gbnf.so not found in {[str(c) for c in candidates]}")
        if not pathlib.Path(vocab_gguf).is_file():
            raise FileNotFoundError(f"GBNF vocab GGUF not found: {vocab_gguf}")

        self._lib = ctypes.CDLL(str(chosen))
        self._lib.lumen_gbnf_open_vocab.argtypes = [ctypes.c_char_p]
        self._lib.lumen_gbnf_open_vocab.restype = ctypes.c_void_p
        self._lib.lumen_gbnf_close_vocab.argtypes = [ctypes.c_void_p]
        self._lib.lumen_gbnf_close_vocab.restype = None
        self._lib.lumen_gbnf_n_tokens.argtypes = [ctypes.c_void_p]
        self._lib.lumen_gbnf_n_tokens.restype = ctypes.c_int32
        self._lib.lumen_gbnf_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
        self._lib.lumen_gbnf_new.restype = ctypes.c_void_p
        self._lib.lumen_gbnf_apply.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int32]
        self._lib.lumen_gbnf_apply.restype = ctypes.c_int32
        self._lib.lumen_gbnf_accept.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        self._lib.lumen_gbnf_accept.restype = None
        self._lib.lumen_gbnf_free.argtypes = [ctypes.c_void_p]
        self._lib.lumen_gbnf_free.restype = None

        self._vocab_handle = self._lib.lumen_gbnf_open_vocab(str(vocab_gguf).encode("utf-8"))
        if not self._vocab_handle:
            raise RuntimeError(f"Failed to load GGUF vocab from {vocab_gguf}")
        self.n_vocab = int(self._lib.lumen_gbnf_n_tokens(self._vocab_handle))
        self.vocab_gguf = str(vocab_gguf)
        self.lib_path = str(chosen)

    def create_sampler(self, grammar_str: str, *, root: str = "root") -> Optional[_GBNFSamplerHandle]:
        if not grammar_str or not grammar_str.strip():
            return None
        h = self._lib.lumen_gbnf_new(
            self._vocab_handle,
            grammar_str.encode("utf-8"),
            root.encode("utf-8"),
        )
        if not h:
            return None
        return _GBNFSamplerHandle(self._lib, h, self.n_vocab)

    def close(self) -> None:
        if getattr(self, "_vocab_handle", None):
            self._lib.lumen_gbnf_close_vocab(self._vocab_handle)
            self._vocab_handle = None


def _build_retro_config(cfg_data: Dict[str, Any], *, override_max_loops: Optional[int] = None) -> RetroLoopedConfig:
    valid = {f.name for f in dataclasses.fields(RetroLoopedConfig)}
    filtered = {k: v for k, v in cfg_data.items() if k in valid}
    if override_max_loops is not None:
        filtered["max_loops"] = int(override_max_loops)
    return RetroLoopedConfig(**filtered)


def _strip_stop_sequence(text: str, stops: Sequence[str]) -> Tuple[str, bool]:
    """Return `(trimmed_text, hit_stop)` stopping at the earliest match in `stops`."""
    best_idx: Optional[int] = None
    for st in stops:
        if not st:
            continue
        idx = text.find(st)
        if idx != -1 and (best_idx is None or idx < best_idx):
            best_idx = idx
    if best_idx is not None:
        return text[:best_idx], True
    return text, False


def _sample_next_token(
    logits_1d: torch.Tensor,
    *,
    temperature: float,
    top_k: int,
    generator: Optional[torch.Generator] = None,
) -> Tuple[int, float]:
    """Sample `(token_id, logprob)` from `[V]` logits."""
    l_f = logits_1d.float()
    log_probs = F.log_softmax(l_f, dim=-1)
    if temperature <= 0.0:
        tok = int(torch.argmax(log_probs).item())
        return tok, float(log_probs[tok].item())

    scaled = l_f / max(float(temperature), 1e-5)
    if top_k > 0 and top_k < scaled.shape[-1]:
        vals, idxs = torch.topk(scaled, k=int(top_k))
        probs = F.softmax(vals, dim=-1)
        choice = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
        tok = int(idxs[choice].item())
        return tok, float(log_probs[tok].item())
    probs = F.softmax(scaled, dim=-1)
    tok = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
    return tok, float(log_probs[tok].item())


class LumenRetroEngine:
    """Thread-safe inference wrapper around `RetroLoopedWrapper`."""

    def __init__(
        self,
        wrapper: RetroLoopedWrapper,
        tokenizer: Any,
        *,
        device: torch.device,
        dtype: torch.dtype,
        max_loops: int = 4,
        use_mtp_speculative: bool = False,
        disable_slots: bool = False,
        model_label: str = "lumen_retro_looped_v2",
        gbnf_bridge: Optional[LlamaCppGBNFBridge] = None,
    ) -> None:
        self.wrapper = wrapper
        self.tokenizer = tokenizer
        self.device = device
        self.dtype = dtype
        self.max_loops = max(1, int(max_loops))
        self.use_mtp_speculative = bool(use_mtp_speculative)
        self.disable_slots = bool(disable_slots)
        self.model_label = str(model_label)
        self.gbnf_bridge = gbnf_bridge
        self.lock = threading.Lock()
        self.eos_id = getattr(tokenizer, "eos_token_id", None)
        self.wrapper.eval()

    def _slots_tensor(
        self,
        prompt: str,
        explicit_slots: Any = None,
    ) -> Tuple[Optional[torch.Tensor], bool]:
        if self.disable_slots or self.wrapper.slot_cross_attn is None:
            return None, False
        mat: Any = None
        if isinstance(explicit_slots, list) and explicit_slots and isinstance(explicit_slots[0], list):
            mat = explicit_slots
        elif "<obs>" in prompt or "<world>" in prompt:
            try:
                mat = encode_obs_text(prompt)["slot_matrix"]
            except Exception:
                mat = None
        if mat is None:
            return None, False
        sc = self.wrapper.config.slot_count
        sd = self.wrapper.config.slot_dim
        t = torch.zeros((1, sc, sd), device=self.device, dtype=torch.float32)
        for i in range(min(len(mat), sc)):
            row = mat[i]
            n_c = min(len(row), sd)
            if n_c > 0:
                t[0, i, :n_c] = torch.tensor(row[:n_c], device=self.device, dtype=torch.float32)
        return t.to(dtype=self.dtype), True

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        *,
        n_predict: int = 512,
        temperature: float = 0.0,
        top_k: int = 40,
        seed: int = 0,
        stop: Optional[Sequence[str]] = None,
        n_probs: int = 0,
        explicit_slots: Any = None,
        grammar: Optional[str] = None,
    ) -> Dict[str, Any]:
        stops = list(stop) if stop is not None else ["<eot>"]
        max_new = max(1, min(int(n_predict), 2048))
        gen: Optional[torch.Generator] = None
        if temperature > 0.0:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(seed) if seed else 42)

        enc = self.tokenizer(prompt, add_special_tokens=True, return_tensors="pt")
        input_ids = enc["input_ids"].to(self.device)
        if input_ids.shape[1] == 0:
            bos = getattr(self.tokenizer, "bos_token_id", None) or 1
            input_ids = torch.tensor([[bos]], device=self.device, dtype=torch.long)

        t0 = time.perf_counter()
        g_state: Optional[_GBNFSamplerHandle] = None
        gbnf_error = False
        gbnf_error_detail: Optional[str] = None
        with self.lock:
            if grammar and self.gbnf_bridge is not None:
                g_state = self.gbnf_bridge.create_sampler(str(grammar))
                if g_state is None:
                    gbnf_error = True
                    gbnf_error_detail = "gbnf_compile_failed"
                    print(
                        "[lumen_hf_server] ERROR: GBNF grammar failed to compile in liblumen_gbnf — "
                        "refusing silent unmasked fallback",
                        file=sys.stderr,
                        flush=True,
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return {
                        "content": "",
                        "tokens_predicted": 0,
                        "stopped_eos": False,
                        "stopped_word": True,
                        "stop_type": "gbnf_error",
                        "stopping_word": (stops[0] if stops else "<eot>"),
                        "gbnf_error": True,
                        "gbnf_error_detail": gbnf_error_detail,
                        "completion_probabilities": [],
                        "timings": {"predicted_ms": round(elapsed_ms, 2)},
                        "lumen_meta": {
                            "expected_loops": 0.0,
                            "max_loops": self.max_loops,
                            "slots_active": False,
                            "mtp_speculative": False,
                            "gbnf_active": False,
                            "gbnf_error": True,
                            "gbnf_error_detail": gbnf_error_detail,
                        },
                    }
            try:
                slots_t, slots_active = self._slots_tensor(prompt, explicit_slots=explicit_slots)
                kv_cache = LoopedKVCache()

                # 1. Prefill full prompt once
                use_spec = bool(
                    self.use_mtp_speculative
                    and g_state is None
                    and temperature <= 0.0
                    and self.wrapper.mtp_head is not None
                )
                out = self.wrapper(
                    input_ids,
                    state_slots=slots_t,
                    max_loops=self.max_loops,
                    past_key_values=kv_cache,
                    use_cache=True,
                    return_mtp_logits=use_spec,
                )
                kv_cache = out["past_key_values"]
                exp_loops = float(out["expected_loops"].float().mean().item())
                next_logits = out["logits"][0, -1, :]

                generated_ids: List[int] = []
                probs_out: List[Dict[str, Any]] = []
                stopped_eos = False
                hit_stop = False
                generated_text = ""

                # 2. Incremental decode (token-by-token on LoopedKVCache; greedy MTP-4 speculative option)
                can_mtp = bool(use_spec and out.get("mtp_logits"))
                mtp_logits_last = out.get("mtp_logits") or []

                while len(generated_ids) < max_new:
                    if g_state is not None:
                        try:
                            step_logits = g_state.mask_logits(next_logits)
                        except GBNFDeadEndError as gerr:
                            gbnf_error = True
                            gbnf_error_detail = str(gerr)
                            partial = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
                            print(
                                f"[lumen_hf_server] GBNF dead-end at step={len(generated_ids)}: {gerr} | "
                                f"partial={partial[-160:]!r} -> terminating cleanly at <eot>",
                                file=sys.stderr,
                                flush=True,
                            )
                            # Keep only complete lines already validated by GBNF (never emit unmasked tokens).
                            if "\n" in partial:
                                generated_text = partial.rsplit("\n", 1)[0] + "\n"
                            else:
                                generated_text = ""
                            hit_stop = True
                            break
                    else:
                        step_logits = next_logits
                    tok, lp = _sample_next_token(
                        step_logits, temperature=temperature, top_k=top_k, generator=gen
                    )
                    generated_ids.append(tok)
                    if g_state is not None:
                        g_state.accept(tok)
                    if n_probs > 0:
                        probs_out.append({
                            "id": tok,
                            "logprob": lp,
                            "tok_str": self.tokenizer.decode([tok], skip_special_tokens=False),
                        })
                    if self.eos_id is not None and tok == int(self.eos_id):
                        stopped_eos = True
                        break

                    # Check stop sequences cheaply every token
                    generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
                    trimmed, hit_stop = _strip_stop_sequence(generated_text, stops)
                    if hit_stop:
                        generated_text = trimmed
                        break
                    if len(generated_ids) >= max_new:
                        break

                    if can_mtp and mtp_logits_last and (max_new - len(generated_ids)) >= 2:
                        # Draft up to len(mtp_logits_last) extra tokens greedily from MTP heads
                        draft_extra = [int(torch.argmax(ml[0, -1, :].float()).item()) for ml in mtp_logits_last]
                        step_ids = torch.tensor([[tok] + draft_extra], device=self.device, dtype=torch.long)
                        v_out = self.wrapper(
                            step_ids,
                            state_slots=slots_t,
                            max_loops=self.max_loops,
                            past_key_values=kv_cache,
                            use_cache=True,
                            return_mtp_logits=True,
                        )
                        kv_cache = v_out["past_key_values"]
                        v_logits = v_out["logits"][0]  # [1 + K, V]
                        accepted = 0
                        for d_i, d_tok in enumerate(draft_extra):
                            if len(generated_ids) >= max_new:
                                break
                            t_lp = F.log_softmax(v_logits[d_i].float(), dim=-1)
                            t_tok = int(torch.argmax(t_lp).item())
                            if t_tok == d_tok:
                                generated_ids.append(d_tok)
                                if n_probs > 0:
                                    probs_out.append({
                                        "id": d_tok,
                                        "logprob": float(t_lp[d_tok].item()),
                                        "tok_str": self.tokenizer.decode([d_tok], skip_special_tokens=False),
                                    })
                                accepted += 1
                                if self.eos_id is not None and d_tok == int(self.eos_id):
                                    stopped_eos = True
                                    break
                            else:
                                n_rej = len(draft_extra) - accepted
                                _rewind_looped_kv(kv_cache, n_rej)
                                next_logits = v_logits[d_i]
                                mtp_logits_last = [ml[:, : d_i + 1, :] for ml in (v_out.get("mtp_logits") or [])]
                                break
                        else:
                            next_logits = v_logits[-1]
                            mtp_logits_last = v_out.get("mtp_logits") or []
                        if stopped_eos:
                            break
                        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
                        trimmed, hit_stop = _strip_stop_sequence(generated_text, stops)
                        if hit_stop:
                            generated_text = trimmed
                            break
                    else:
                        step_ids = torch.tensor([[tok]], device=self.device, dtype=torch.long)
                        s_out = self.wrapper(
                            step_ids,
                            state_slots=slots_t,
                            max_loops=self.max_loops,
                            past_key_values=kv_cache,
                            use_cache=True,
                            return_mtp_logits=can_mtp,
                        )
                        kv_cache = s_out["past_key_values"]
                        next_logits = s_out["logits"][0, -1, :]
                        mtp_logits_last = s_out.get("mtp_logits") or []

                if not hit_stop:
                    generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
                    trimmed, hit_stop = _strip_stop_sequence(generated_text, stops)
                    if hit_stop:
                        generated_text = trimmed
            finally:
                if g_state is not None:
                    g_state.close()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        resp: Dict[str, Any] = {
            "content": generated_text,
            "tokens_predicted": len(generated_ids),
            "stopped_eos": bool(stopped_eos),
            "stopped_word": bool(hit_stop),
            "stop_type": "gbnf_error" if gbnf_error else ("word" if hit_stop else ("eos" if stopped_eos else "limit")),
            "stopping_word": (stops[0] if (hit_stop and stops) else ""),
            "gbnf_error": bool(gbnf_error),
            "completion_probabilities": probs_out if n_probs > 0 else [],
            "timings": {"predicted_ms": round(elapsed_ms, 2)},
            "lumen_meta": {
                "expected_loops": round(exp_loops, 3),
                "max_loops": self.max_loops,
                "slots_active": bool(slots_active),
                "mtp_speculative": bool(can_mtp),
                "gbnf_active": bool(grammar and self.gbnf_bridge is not None and not gbnf_error),
                "gbnf_error": bool(gbnf_error),
            },
        }
        if gbnf_error_detail:
            resp["gbnf_error_detail"] = gbnf_error_detail
            resp["lumen_meta"]["gbnf_error_detail"] = gbnf_error_detail
        return resp


def _rewind_looped_kv(kv_cache: LoopedKVCache, n_drop: int) -> None:
    """Drop the last `n_drop` cached KV tokens across all `(loop_iter, layer_idx)` slices."""
    if n_drop <= 0:
        return
    for key in list(kv_cache._kv.keys()):
        k_t, v_t = kv_cache._kv[key]
        if k_t.shape[2] > n_drop:
            kv_cache._kv[key] = (k_t[:, :, :-n_drop, :], v_t[:, :, :-n_drop, :])
        else:
            del kv_cache._kv[key]
    for r_key in list(kv_cache._diff_kv.keys()):
        d_t = kv_cache._diff_kv[r_key]
        if d_t.shape[1] > n_drop:
            kv_cache._diff_kv[r_key] = d_t[:, :-n_drop, :]
        else:
            del kv_cache._diff_kv[r_key]


def make_handler(engine: LumenRetroEngine):
    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path.rstrip("/") in ("/health", "/v1/models", ""):
                self._send_json(200, {
                    "status": "ok",
                    "model": engine.model_label,
                    "max_loops": engine.max_loops,
                    "diff_attn_version": getattr(engine.wrapper.config, "diff_attn_version", 1),
                    "use_uploop_gates": getattr(engine.wrapper.config, "use_uploop_gates", False),
                    "slots_enabled": engine.wrapper.slot_cross_attn is not None and not engine.disable_slots,
                    "mtp_speculative": engine.use_mtp_speculative,
                    "gbnf_ready": engine.gbnf_bridge is not None,
                })
                return
            self._send_json(404, {"error": f"unknown path: {self.path}"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"invalid json: {exc}"})
                return

            if self.path.startswith("/completion"):
                prompt = str(body.get("prompt") or "")
                res = engine.generate(
                    prompt,
                    n_predict=int(body.get("n_predict", 512) or 512),
                    temperature=float(body.get("temperature", 0.0) or 0.0),
                    top_k=int(body.get("top_k", 40) or 40),
                    seed=int(body.get("seed", 0) or 0),
                    stop=body.get("stop") if isinstance(body.get("stop"), list) else ["<eot>"],
                    n_probs=int(body.get("n_probs", 0) or 0),
                    explicit_slots=body.get("state_slots"),
                    grammar=body.get("grammar"),
                )
                self._send_json(200, res)
                return

            if self.path.startswith("/v1/completions"):
                prompt = str(body.get("prompt") or "")
                res = engine.generate(
                    prompt,
                    n_predict=int(body.get("max_tokens", 512) or 512),
                    temperature=float(body.get("temperature", 0.0) or 0.0),
                    top_k=int(body.get("top_k", 40) or 40),
                    seed=int(body.get("seed", 0) or 0),
                    stop=body.get("stop") if isinstance(body.get("stop"), list) else ["<eot>"],
                    explicit_slots=body.get("state_slots"),
                    grammar=body.get("grammar"),
                )
                self._send_json(200, {
                    "id": "cmpl-lumen",
                    "object": "text_completion",
                    "model": engine.model_label,
                    "choices": [{"index": 0, "text": res["content"], "finish_reason": "stop"}],
                    "usage": {"completion_tokens": res["tokens_predicted"]},
                    "lumen_meta": res["lumen_meta"],
                })
                return

            self._send_json(404, {"error": f"unknown endpoint: {self.path}"})

    return _Handler


def load_engine_from_paths(
    model_dir: str,
    adapters_path: str,
    lumen_config_path: str,
    *,
    max_loops: Optional[int] = None,
    use_mtp_speculative: bool = False,
    disable_slots: bool = False,
    dtype_name: str = "bf16",
    gbnf_vocab_gguf: Optional[str] = None,
    gbnf_lib: Optional[str] = None,
) -> LumenRetroEngine:
    from transformers import AutoTokenizer
    from lumen.train_hint_grpo_qat import _load_hf_causal_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dtype_name == "bf16" and device.type == "cuda" and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    elif dtype_name == "fp16" and device.type == "cuda":
        dtype = torch.float16
    else:
        dtype = torch.float32

    cfg_data = json.loads(pathlib.Path(lumen_config_path).read_text(encoding="utf-8"))
    # Build wrapper with the checkpoint's native max_loops so parameter shapes match;
    # apply --max-loops only as the runtime inference loop budget.
    retro_cfg = _build_retro_config(cfg_data, override_max_loops=None)
    run_max_loops = int(max_loops) if max_loops is not None else int(retro_cfg.max_loops)
    run_max_loops = max(1, min(run_max_loops, int(retro_cfg.max_loops)))
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True, trust_remote_code=True)
    base_model = _load_hf_causal_model(model_dir, dtype=dtype, device=device)
    for p in base_model.parameters():
        p.requires_grad = False
    wrapper = RetroLoopedWrapper(base_model, retro_cfg).to(device=device, dtype=dtype)

    sd = torch.load(adapters_path, map_location="cpu", weights_only=True)
    # Unwrap common nested dict formats if present
    if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]
    missing, unexpected = wrapper.load_state_dict(sd, strict=False)
    loaded_lumen = [k for k in sd.keys() if not k.startswith("backbone.")]
    print(
        f"[lumen_hf_server] loaded {len(loaded_lumen)} LUMEN adapter tensors "
        f"(unexpected={len(unexpected)}, missing_total={len(missing)}) "
        f"diff_v={retro_cfg.diff_attn_version} uploop={retro_cfg.use_uploop_gates} "
        f"cfg_loops={retro_cfg.max_loops} run_loops={run_max_loops} device={device} dtype={dtype}",
        flush=True,
    )
    gbnf_bridge: Optional[LlamaCppGBNFBridge] = None
    if gbnf_vocab_gguf:
        gbnf_bridge = LlamaCppGBNFBridge(gbnf_vocab_gguf, lib_path=gbnf_lib)
        print(
            f"[lumen_hf_server] GBNF bridge ready (vocab={gbnf_bridge.n_vocab}, lib={gbnf_bridge.lib_path})",
            flush=True,
        )
    return LumenRetroEngine(
        wrapper,
        tokenizer,
        device=device,
        dtype=dtype,
        max_loops=run_max_loops,
        use_mtp_speculative=use_mtp_speculative,
        disable_slots=disable_slots,
        gbnf_bridge=gbnf_bridge,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="M2X-LUMEN Retro-Looped PyTorch HTTP Server")
    ap.add_argument("--model", required=True, help="HF base model dir (e.g. v11_rl_r2_hf)")
    ap.add_argument("--adapters", required=True, help="Path to lumen_adapters.pt (or lumen_ema_adapters.pt)")
    ap.add_argument("--lumen-config", required=True, help="Path to lumen_config.json or retro_config.json")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--max-loops", type=int, default=None)
    ap.add_argument("--use-mtp-speculative", action="store_true")
    ap.add_argument("--disable-slots", action="store_true")
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--gbnf-vocab-gguf", default=None, help="Path to base GGUF for native llama.cpp GBNF masking (0 VRAM)")
    ap.add_argument("--gbnf-lib", default=None, help="Optional path to liblumen_gbnf.so")
    args = ap.parse_args(argv)

    engine = load_engine_from_paths(
        args.model,
        args.adapters,
        args.lumen_config,
        max_loops=args.max_loops,
        use_mtp_speculative=args.use_mtp_speculative,
        disable_slots=args.disable_slots,
        dtype_name=args.dtype,
        gbnf_vocab_gguf=args.gbnf_vocab_gguf,
        gbnf_lib=args.gbnf_lib,
    )
    srv = ThreadingHTTPServer((args.host, int(args.port)), make_handler(engine))
    print(f"[lumen_hf_server] listening on http://{args.host}:{args.port} (POST /completion, GET /health)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
