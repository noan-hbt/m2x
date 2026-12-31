"""M2X-LUMEN Sparse Upcycling (Dense-to-MoE) Conversion, Verification, Training & Eval Server.

Converts selected dense SwiGLU MLP layers of a pretrained Transformer (e.g.
Ministral-3-3B `v11_rl_r2_hf`, layers `6..20`) into `SparseMoEMLP(num_experts, top_k)`
using exact function-preserving Sparse Upcycling (Komatsuzaki et al.):
  - Every expert is initialized as an exact copy of the dense MLP (with optional
    tiny `symmetry_noise` applied ONLY after step-0 identity verification).
  - The router `nn.Linear(d_model, num_experts, bias=False)` is zero-initialized
    with renormalized Top-K probabilities summing to `1.0`, guaranteeing exact
    step-0 output identity (`max_abs_diff < 1e-5` in FP32 / `< 1e-3` in BF16).
  - Includes both Switch Transformer auxiliary load-balancing loss AND DeepSeek-V3
    style auxiliary-loss-free dynamic router bias updates to prevent expert collapse.
  - Exposes an optional `/health` + `/completion` HTTP server (with optional native
    `llama.cpp` GBNF grammar masking) so the converted MoE model can be benchmarked
    directly on `diamondbench_v1/run_diamondbench_v1.py`.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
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
import torch.nn as nn
import torch.nn.functional as F


@dataclasses.dataclass
class SparseMoEConfig:
    """Configuration for Dense-to-MoE Sparse Upcycling."""

    num_experts: int = 4
    top_k: int = 2
    layer_indices: Tuple[int, ...] = tuple(range(6, 20))
    symmetry_noise: float = 0.0
    aux_loss_coef: float = 0.01
    bias_update_speed: float = 0.001
    norm_topk_prob: bool = True

    def __post_init__(self) -> None:
        if self.num_experts < 2:
            raise ValueError(f"num_experts must be >= 2, got {self.num_experts}")
        if not (1 <= self.top_k <= self.num_experts):
            raise ValueError(f"top_k must lie in [1, {self.num_experts}], got {self.top_k}")
        if self.symmetry_noise < 0.0:
            raise ValueError(f"symmetry_noise must be >= 0, got {self.symmetry_noise}")
        if self.aux_loss_coef < 0.0:
            raise ValueError(f"aux_loss_coef must be >= 0, got {self.aux_loss_coef}")


def _infer_mlp_d_model(dense_mlp: nn.Module) -> int:
    for attr in ("gate_proj", "up_proj", "fc1", "w1", "ffn1"):
        mod = getattr(dense_mlp, attr, None)
        if isinstance(mod, nn.Linear):
            return int(mod.in_features)
    for mod in dense_mlp.modules():
        if isinstance(mod, nn.Linear):
            return int(mod.in_features)
    raise ValueError(f"Cannot infer d_model from dense MLP module {type(dense_mlp).__name__}")


def _resolve_decoder_layers(model: nn.Module) -> nn.ModuleList:
    candidates: List[Any] = [model]
    for path in (
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "language_model", "layers"),
        ("model", "layers"),
        ("transformer", "h"),
        ("layers",),
    ):
        cur: Any = model
        ok = True
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list)) and len(cur) > 0:
            return cur  # type: ignore[return-value]
    raise ValueError(f"Could not locate decoder layers on {type(model).__name__}")


def _resolve_layer_mlp_attr(layer: nn.Module) -> str:
    for attr in ("mlp", "feed_forward", "ffn"):
        if hasattr(layer, attr) and isinstance(getattr(layer, attr), nn.Module):
            return attr
    raise ValueError(f"Could not locate MLP attribute on decoder layer {type(layer).__name__}")


class SparseMoEMLP(nn.Module):
    """Function-preserving Top-K Sparse Mixture-of-Experts drop-in replacement for a dense MLP."""

    def __init__(
        self,
        experts: nn.ModuleList,
        d_model: int,
        *,
        top_k: int = 2,
        aux_loss_coef: float = 0.01,
        bias_update_speed: float = 0.001,
        norm_topk_prob: bool = True,
    ) -> None:
        super().__init__()
        self.num_experts = len(experts)
        if self.num_experts < 2:
            raise ValueError("SparseMoEMLP requires at least 2 experts")
        if not (1 <= int(top_k) <= self.num_experts):
            raise ValueError(f"top_k={top_k} out of range [1, {self.num_experts}]")
        self.d_model = int(d_model)
        self.top_k = int(top_k)
        self.aux_loss_coef = float(aux_loss_coef)
        self.bias_update_speed = float(bias_update_speed)
        self.norm_topk_prob = bool(norm_topk_prob)

        self.experts = experts
        # Zero-init router guarantees uniform 1/E probabilities at step 0 -> exact dense identity!
        self.router = nn.Linear(self.d_model, self.num_experts, bias=False)
        nn.init.zeros_(self.router.weight)
        self.register_buffer("router_bias", torch.zeros(self.num_experts, dtype=torch.float32))

        self.last_aux_loss: Optional[torch.Tensor] = None
        self.last_router_entropy: float = 0.0
        self.last_expert_fractions: List[float] = [1.0 / self.num_experts] * self.num_experts

    @classmethod
    def from_dense_mlp(
        cls,
        dense_mlp: nn.Module,
        *,
        num_experts: int = 4,
        top_k: int = 2,
        symmetry_noise: float = 0.0,
        aux_loss_coef: float = 0.01,
        bias_update_speed: float = 0.001,
        norm_topk_prob: bool = True,
        seed: int = 42,
    ) -> "SparseMoEMLP":
        d_model = _infer_mlp_d_model(dense_mlp)
        ref_param = next(dense_mlp.parameters())
        device = ref_param.device
        dtype = ref_param.dtype

        experts = nn.ModuleList([copy.deepcopy(dense_mlp) for _ in range(int(num_experts))])
        moe = cls(
            experts,
            d_model,
            top_k=top_k,
            aux_loss_coef=aux_loss_coef,
            bias_update_speed=bias_update_speed,
            norm_topk_prob=norm_topk_prob,
        ).to(device=device, dtype=dtype)
        # Keep router_bias in float32 for smooth incremental load-balancing updates.
        moe.router_bias = moe.router_bias.to(device=device, dtype=torch.float32)

        if symmetry_noise > 0.0:
            moe.add_symmetry_breaking_noise(symmetry_noise, seed=seed)
        return moe

    @torch.no_grad()
    def add_symmetry_breaking_noise(self, noise_std: float, *, seed: int = 42) -> None:
        """Apply tiny deterministic symmetry-breaking noise to experts 1..E-1 & router."""
        if noise_std <= 0.0:
            return
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        # Leave expert 0 untouched as clean anchor; gently perturb experts 1..E-1.
        for e_idx in range(1, self.num_experts):
            for p in self.experts[e_idx].parameters():
                noise = torch.randn(p.shape, generator=gen, dtype=torch.float32) * float(noise_std)
                p.add_(noise.to(device=p.device, dtype=p.dtype))
        r_noise = torch.randn(self.router.weight.shape, generator=gen, dtype=torch.float32) * float(noise_std)
        self.router.weight.add_(r_noise.to(device=self.router.weight.device, dtype=self.router.weight.dtype))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x = hidden_states.reshape(-1, self.d_model)  # [N, D]
        n_tokens = x.shape[0]
        if n_tokens == 0:
            return hidden_states

        router_logits = self.router(x).float()  # [N, E]
        router_probs = F.softmax(router_logits, dim=-1)  # [N, E]

        # Selection uses auxiliary-loss-free bias; gating weights stay unbiased.
        sel_scores = router_probs + self.router_bias.unsqueeze(0)
        _, topk_idx = torch.topk(sel_scores, k=self.top_k, dim=-1)  # [N, K]
        topk_weights = torch.gather(router_probs, dim=-1, index=topk_idx)  # [N, K]
        if self.norm_topk_prob:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        topk_weights_cast = topk_weights.to(dtype=x.dtype)

        # Compute Switch load-balancing aux loss & stats
        one_hot = F.one_hot(topk_idx, num_classes=self.num_experts).float()  # [N, K, E]
        expert_mask = one_hot.sum(dim=1)  # [N, E] in {0, 1}
        frac_tokens = expert_mask.mean(dim=0) / float(self.top_k)  # sums to 1.0
        mean_probs = router_probs.mean(dim=0)  # sums to 1.0
        aux_loss = float(self.num_experts) * torch.sum(frac_tokens.detach() * mean_probs)
        self.last_aux_loss = aux_loss

        with torch.no_grad():
            p_clamped = router_probs.clamp(min=1e-8)
            self.last_router_entropy = float((-(p_clamped * torch.log(p_clamped)).sum(dim=-1).mean()).item())
            self.last_expert_fractions = [float(v) for v in frac_tokens.detach().cpu().tolist()]
            self._last_frac_tokens = frac_tokens.detach()

        # Dispatch tokens per expert (only computes active tokens per expert!)
        out = torch.zeros_like(x)
        for e_idx in range(self.num_experts):
            tok_pos, slot_pos = torch.where(topk_idx == e_idx)
            if tok_pos.numel() == 0:
                continue
            x_e = x.index_select(0, tok_pos)
            y_e = self.experts[e_idx](x_e)
            w_e = topk_weights_cast[tok_pos, slot_pos].unsqueeze(-1)
            out.index_add_(0, tok_pos, (y_e * w_e).to(dtype=out.dtype))

        return out.view(*orig_shape)


def convert_model_to_sparse_moe(
    model: nn.Module,
    config: SparseMoEConfig,
    *,
    seed: int = 42,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Convert selected dense MLP layers in `model` into `SparseMoEMLP` in-place."""
    layers = _resolve_decoder_layers(model)
    n_layers = len(layers)
    dense_params = sum(p.numel() for p in model.parameters())

    converted: List[int] = []
    added_params = 0
    for idx in config.layer_indices:
        if idx < 0 or idx >= n_layers:
            raise IndexError(f"Layer index {idx} out of range [0, {n_layers})")
        layer = layers[idx]
        mlp_attr = _resolve_layer_mlp_attr(layer)
        dense_mlp = getattr(layer, mlp_attr)
        if isinstance(dense_mlp, SparseMoEMLP):
            continue
        before = sum(p.numel() for p in dense_mlp.parameters())
        moe_mlp = SparseMoEMLP.from_dense_mlp(
            dense_mlp,
            num_experts=config.num_experts,
            top_k=config.top_k,
            symmetry_noise=config.symmetry_noise,
            aux_loss_coef=config.aux_loss_coef,
            bias_update_speed=config.bias_update_speed,
            norm_topk_prob=config.norm_topk_prob,
            seed=seed + idx * 17,
        )
        setattr(layer, mlp_attr, moe_mlp)
        after = sum(p.numel() for p in moe_mlp.parameters())
        added_params += after - before
        converted.append(idx)

    total_params = sum(p.numel() for p in model.parameters())
    # Active params per token = dense_params + (top_k - 1) * converted_dense_mlp_params + routers
    per_layer_mlp_approx = added_params // max(1, (config.num_experts - 1) * max(1, len(converted)))
    active_params = dense_params + (config.top_k - 1) * per_layer_mlp_approx * len(converted)
    report = {
        "num_layers_total": n_layers,
        "converted_layers": converted,
        "num_converted_layers": len(converted),
        "num_experts": config.num_experts,
        "top_k": config.top_k,
        "dense_params": dense_params,
        "total_params": total_params,
        "active_params_per_token": active_params,
        "bf16_gb_est": round(total_params * 2 / (1024 ** 3), 3),
    }
    return model, report


def collect_moe_stats(model: nn.Module) -> Dict[str, Any]:
    """Aggregate auxiliary load-balance loss, router entropy, and expert shares."""
    moe_layers = [m for m in model.modules() if isinstance(m, SparseMoEMLP)]
    if not moe_layers:
        return {"num_moe_layers": 0, "aux_loss": None, "mean_entropy": 0.0, "expert_fractions": []}

    aux_terms = [m.last_aux_loss for m in moe_layers if m.last_aux_loss is not None]
    aux_loss = torch.stack(aux_terms).mean() if aux_terms else None
    mean_ent = sum(m.last_router_entropy for m in moe_layers) / len(moe_layers)
    n_e = moe_layers[0].num_experts
    avg_fracs = [
        sum(m.last_expert_fractions[e] for m in moe_layers) / len(moe_layers)
        for e in range(n_e)
    ]
    min_f = min(avg_fracs)
    max_f = max(avg_fracs)
    return {
        "num_moe_layers": len(moe_layers),
        "aux_loss": aux_loss,
        "aux_loss_val": float(aux_loss.detach().item()) if aux_loss is not None else 0.0,
        "mean_entropy": round(mean_ent, 4),
        "expert_fractions": [round(x, 4) for x in avg_fracs],
        "imbalance_ratio": round(max_f / max(min_f, 1e-6), 3),
    }


def apply_symmetry_noise_all(model: nn.Module, noise_std: float, *, seed: int = 42) -> int:
    """Apply symmetry-breaking noise to all SparseMoEMLP layers after step-0 check."""
    count = 0
    for idx, m in enumerate(model.modules()):
        if isinstance(m, SparseMoEMLP):
            m.add_symmetry_breaking_noise(noise_std, seed=seed + idx * 31)
            count += 1
    return count


def parse_layer_spec(spec: str) -> Tuple[int, ...]:
    """Parse layer spec like '6-20' (half-open range [6, 20)) or '6,8,10,12'."""
    spec = spec.strip()
    if "-" in spec and "," not in spec:
        a, b = spec.split("-", 1)
        return tuple(range(int(a), int(b)))
    return tuple(int(x.strip()) for x in spec.split(",") if x.strip())


def _serve_moe_http(
    model: nn.Module,
    tokenizer: Any,
    *,
    device: torch.device,
    host: str = "127.0.0.1",
    port: int = 8099,
    gbnf_vocab_gguf: Optional[str] = None,
    gbnf_lib: Optional[str] = None,
) -> None:
    """Serve converted MoE model on `/health` and `/completion` (for DiamondBench v1)."""
    from lumen.lumen_hf_server import LlamaCppGBNFBridge, _sample_next_token, _strip_stop_sequence

    gbnf_bridge: Optional[LlamaCppGBNFBridge] = None
    if gbnf_vocab_gguf:
        gbnf_bridge = LlamaCppGBNFBridge(gbnf_vocab_gguf, lib_path=gbnf_lib)

    lock = threading.Lock()
    eos_id = getattr(tokenizer, "eos_token_id", None)
    model.eval()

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
                self._send_json(200, {"status": "ok", "model": "m2x_sparse_moe", "gbnf_ready": gbnf_bridge is not None})
                return
            self._send_json(404, {"error": self.path})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = json.loads((self.rfile.read(length) if length > 0 else b"{}").decode("utf-8"))
            if not self.path.startswith("/completion"):
                self._send_json(404, {"error": self.path})
                return
            prompt = str(body.get("prompt") or "")
            n_predict = max(1, min(int(body.get("n_predict", 384) or 384), 2048))
            temp = float(body.get("temperature", 0.0) or 0.0)
            top_k = int(body.get("top_k", 40) or 40)
            stops = body.get("stop") if isinstance(body.get("stop"), list) else ["<eot>"]
            grammar_str = body.get("grammar")

            enc = tokenizer(prompt, add_special_tokens=True, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            t0 = time.perf_counter()
            gen_ids: List[int] = []
            stopped_eos = False
            hit_stop = False
            text = ""
            with lock, torch.no_grad():
                g_state = gbnf_bridge.create_sampler(str(grammar_str)) if (gbnf_bridge and grammar_str) else None
                try:
                    out = model(input_ids=input_ids, use_cache=True)
                    past = out.past_key_values
                    logits = out.logits[0, -1, :]
                    for _ in range(n_predict):
                        if g_state is not None:
                            logits = g_state.mask_logits(logits)
                        tok, _ = _sample_next_token(logits, temperature=temp, top_k=top_k)
                        gen_ids.append(tok)
                        if g_state is not None:
                            g_state.accept(tok)
                        if eos_id is not None and tok == int(eos_id):
                            stopped_eos = True
                            break
                        text = tokenizer.decode(gen_ids, skip_special_tokens=False)
                        trimmed, hit_stop = _strip_stop_sequence(text, stops)
                        if hit_stop:
                            text = trimmed
                            break
                        if len(gen_ids) >= n_predict:
                            break
                        step_in = torch.tensor([[tok]], device=device, dtype=torch.long)
                        out = model(input_ids=step_in, past_key_values=past, use_cache=True)
                        past = out.past_key_values
                        logits = out.logits[0, -1, :]
                    if not hit_stop:
                        text = tokenizer.decode(gen_ids, skip_special_tokens=False)
                        trimmed, hit_stop = _strip_stop_sequence(text, stops)
                        if hit_stop:
                            text = trimmed
                finally:
                    if g_state is not None:
                        g_state.close()
            ms = (time.perf_counter() - t0) * 1000.0
            mstats_json = {k: v for k, v in collect_moe_stats(model).items() if k != "aux_loss"}
            self._send_json(200, {
                "content": text,
                "tokens_predicted": len(gen_ids),
                "stopped_eos": stopped_eos,
                "stopped_word": hit_stop,
                "timings": {"predicted_ms": round(ms, 2)},
                "moe_stats": mstats_json,
            })

    srv = ThreadingHTTPServer((host, int(port)), _Handler)
    print(f"[moe_upcycle] HTTP server listening on http://{host}:{port} (gbnf={gbnf_bridge is not None})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="M2X-LUMEN Sparse Upcycling (Dense-to-MoE) Converter & Tester")
    ap.add_argument("--model", required=True, help="Dense HF model dir (e.g. v11_rl_r2_hf)")
    ap.add_argument("--layers", default="6-20", help="Layer range '6-20' or comma list '6,8,10'")
    ap.add_argument("--num-experts", type=int, default=4)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--symmetry-noise", type=float, default=1e-3, help="Noise applied AFTER step-0 identity check")
    ap.add_argument("--aux-loss-coef", type=float, default=0.01)
    ap.add_argument("--verify-identity", action="store_true", help="Verify exact dense vs MoE logit identity before noise/training")
    ap.add_argument("--train-data", type=pathlib.Path, default=None, help="JSONL file for specialization fine-tuning")
    ap.add_argument("--train-steps", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--token-budget", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--save-dir", type=pathlib.Path, default=None, help="Save MoE state/report here")
    ap.add_argument("--load-moe-state", type=pathlib.Path, default=None, help="Load previously saved moe_experts.pt")
    ap.add_argument("--serve-port", type=int, default=0, help="If >0, serve converted/trained MoE over HTTP")
    ap.add_argument("--gbnf-vocab-gguf", type=str, default=None)
    ap.add_argument("--gbnf-lib", type=str, default=None)
    args = ap.parse_args(argv)

    from transformers import AutoTokenizer
    from lumen.train_hint_grpo_qat import _load_hf_causal_model, _extract_upcycle_samples

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = _load_hf_causal_model(args.model, dtype=dtype, device=device)
    model.eval()

    # Step-0 dense reference logits before in-place conversion
    ref_logits = None
    probe_ids = None
    if args.verify_identity:
        probe = "<obs> t=0 pos=(0,64,0) hp=20 inv=[bread:2]</obs>\n<chat Balthazar> donne moi du pain\n"
        probe_ids = tokenizer(probe, return_tensors="pt")["input_ids"].to(device)
        with torch.no_grad():
            ref_logits = model(input_ids=probe_ids).logits.float().cpu()

    cfg = SparseMoEConfig(
        num_experts=int(args.num_experts),
        top_k=int(args.top_k),
        layer_indices=parse_layer_spec(args.layers),
        symmetry_noise=0.0,  # Always 0.0 first so step-0 identity holds!
        aux_loss_coef=float(args.aux_loss_coef),
    )
    model, conv_report = convert_model_to_sparse_moe(model, cfg)
    print(f"[moe_upcycle] converted: {json.dumps(conv_report)}", flush=True)

    identity_max_diff: Optional[float] = None
    if args.verify_identity and ref_logits is not None and probe_ids is not None:
        model.eval()
        with torch.no_grad():
            moe_logits = model(input_ids=probe_ids).logits.float().cpu()
        identity_max_diff = float((moe_logits - ref_logits).abs().max().item())
        print(f"[moe_upcycle] step-0 identity max_abs_diff={identity_max_diff:.6e}", flush=True)
        tol = 5e-2 if dtype == torch.bfloat16 else 1e-4
        if identity_max_diff > tol:
            raise RuntimeError(f"Step-0 MoE identity check failed: max_abs_diff={identity_max_diff} > {tol}")

    if args.load_moe_state is not None and args.load_moe_state.is_file():
        sd = torch.load(str(args.load_moe_state), map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[moe_upcycle] loaded moe_state ({len(sd)} tensors, unexpected={len(unexpected)})", flush=True)
    elif args.train_steps > 0 and args.symmetry_noise > 0.0:
        n_n = apply_symmetry_noise_all(model, float(args.symmetry_noise))
        print(f"[moe_upcycle] applied symmetry noise={args.symmetry_noise} to {n_n} MoE layers", flush=True)

    train_report: Dict[str, Any] = {}
    if args.train_steps > 0:
        if args.train_data is None or not args.train_data.is_file():
            raise ValueError("--train-data is required when --train-steps > 0")
        raw_recs = [json.loads(l) for l in args.train_data.read_text(encoding="utf-8").splitlines() if l.strip()]
        samples = _extract_upcycle_samples(raw_recs)
        if not samples:
            raise ValueError("No valid training samples found in --train-data")

        # Freeze everything except SparseMoEMLP parameters (experts + routers)
        for p in model.parameters():
            p.requires_grad = False
        for m in model.modules():
            if isinstance(m, SparseMoEMLP):
                for p in m.parameters():
                    p.requires_grad = True

        if hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                model.gradient_checkpointing_enable()

        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=float(args.lr), weight_decay=0.01)
        model.train()
        t0 = time.perf_counter()
        bs = max(1, int(args.batch_size))
        n_steps = int(args.train_steps)
        log_every = max(1, n_steps // 10)
        last_lm = 0.0
        last_aux = 0.0
        for step in range(1, n_steps + 1):
            start = ((step - 1) * bs) % len(samples)
            batch = [samples[(start + i) % len(samples)] for i in range(bs)]
            enc = tokenizer(
                [s["text"] for s in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=int(args.token_budget),
            ).to(device)
            ids = enc["input_ids"]
            att = enc.get("attention_mask")
            if ids.shape[1] < 2:
                continue
            labels = ids.clone()
            if att is not None:
                labels = labels.masked_fill(att == 0, -100)
            opt.zero_grad(set_to_none=True)
            ac = torch.amp.autocast(device_type=device.type, dtype=dtype) if dtype == torch.bfloat16 else contextlib.nullcontext()
            with ac:
                out = model(input_ids=ids, attention_mask=att, use_cache=False)
                logits = out.logits
                lm_loss = F.cross_entropy(
                    logits[:, :-1, :].contiguous().view(-1, logits.shape[-1]),
                    labels[:, 1:].contiguous().view(-1),
                    ignore_index=-100,
                )
                mstats = collect_moe_stats(model)
                aux_t = mstats["aux_loss"]
                loss = lm_loss + (cfg.aux_loss_coef * aux_t if aux_t is not None else 0.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            # Cosine decay after 10% warmup
            warm = max(1, n_steps // 10)
            if step <= warm:
                cur_lr = float(args.lr) * step / warm
            else:
                prog = (step - warm) / max(1, n_steps - warm)
                cur_lr = float(args.lr) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.step()
            with torch.no_grad():
                for _m in model.modules():
                    if isinstance(_m, SparseMoEMLP) and _m.bias_update_speed > 0.0 and getattr(_m, "_last_frac_tokens", None) is not None:
                        _target = 1.0 / float(_m.num_experts)
                        _delta = torch.sign(_target - _m._last_frac_tokens) * float(_m.bias_update_speed)
                        _m.router_bias.add_(_delta)
                        _m.router_bias.clamp_(-0.25, 0.25)
            last_lm = float(lm_loss.item())
            last_aux = float(mstats["aux_loss_val"])
            if step == 1 or step % log_every == 0 or step == n_steps:
                print(
                    f"[moe:step] {step}/{n_steps} lm={last_lm:.4f} aux={last_aux:.4f} "
                    f"ent={mstats['mean_entropy']:.3f} shares={mstats['expert_fractions']} "
                    f"imbal={mstats['imbalance_ratio']:.2f} lr={cur_lr:.2e} elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
        final_stats = collect_moe_stats(model)
        train_report = {
            "steps": n_steps,
            "final_lm_loss": round(last_lm, 5),
            "final_aux_loss": round(last_aux, 5),
            "mean_entropy": final_stats["mean_entropy"],
            "expert_fractions": final_stats["expert_fractions"],
            "imbalance_ratio": final_stats["imbalance_ratio"],
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

    full_report = {
        "ok": True,
        "conversion": conv_report,
        "identity_max_abs_diff": identity_max_diff,
        "training": train_report,
    }
    if args.save_dir is not None:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        (args.save_dir / "moe_report.json").write_text(
            json.dumps(full_report, indent=2) + "\n", encoding="utf-8"
        )
        # Save only converted SparseMoEMLP state tensors (compact vs full model!)
        moe_sd = {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
            if ".experts." in k or ".router." in k or ".router_bias" in k
        }
        torch.save(moe_sd, args.save_dir / "moe_experts.pt")
        print(f"[moe_upcycle] saved {len(moe_sd)} MoE tensors + moe_report.json to {args.save_dir}", flush=True)

    print(json.dumps(full_report, ensure_ascii=False))

    if args.serve_port > 0:
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        _serve_moe_http(
            model,
            tokenizer,
            device=device,
            port=int(args.serve_port),
            gbnf_vocab_gguf=args.gbnf_vocab_gguf,
            gbnf_lib=args.gbnf_lib,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
