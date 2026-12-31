#!/usr/bin/env python3
"""M2X Tree-GiGPO RL Trainer: CISPO + Dr.GRPO + KL k3 + Anchor CE + Adaptive Entropy Floor + FP32 Master.

Consumes closed-loop multi-turn tree rollout groups produced by `lumen/tree_rollout.py` and updates
Dense `Ministral-3-3B 1x` with:
  - FP32 master weights on trainable text parameters + BF16 Tensor Core forward/backward autocast
  - Fused CUDA AdamW: `betas=(0.9, 0.95)`, `eps=1e-15`, `weight_decay=0.01`, `grad_clip=1.0`,
    cosine LR `1.5e-6 -> 3e-7`
  - **CISPO** clipped detached importance sampling weight `rho_hat = sg(clamp(rho, 0.0, 5.0))`
    so off-policy hint-injected witness turns AND multi-epoch updates retain smooth gradients
    without catastrophic ratio explosions
  - **Dr.GRPO** token-level mean normalization (ZERO per-sequence length bias, ZERO `/std` scaling)
  - **FP32 Schulman KL `k3`** (`beta=0.02`): `k3 = exp(log_ref - log_pi) - (log_ref - log_pi) - 1 >= 0`
    against frozen SFT reference (precomputed cleanly via `no_grad` pass so peak VRAM stays low!)
  - **Anchor CE** (`lambda_ce=0.10`) on verified gold / ReST-EM `strict_ok` winner turns
  - **Adaptive Entropy Floor** (`entropy_floor=0.15` nats/tok): computes chunked exact FP32 policy
    entropy and smoothly penalizes entropy collapse below `0.15` nats/tok
  - Clean HF `save_pretrained` export (`bf16` default) ready for immediate
    `llama.cpp/convert_hf_to_gguf.py` -> `llama-server` reload for the next RL round.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "dsl"), str(ROOT / "sim")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import torch
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - lightweight offline sim/.venv
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

from lumen.decontam_69 import assert_zero_leak  # noqa: E402
from lumen.train_omni_sft import (  # noqa: E402
    _make_cosine_lr,
    _resolve_text_backbone_and_head,
    _save_hf_checkpoint,
    extract_episode_text_and_weighted_spans,
    load_ministral_model_and_tokenizer,
    tokenize_episode_with_weights,
)


# =============================================================================
# 1. Core RL Objective Math: CISPO + Dr.GRPO + FP32 KL k3 + Adaptive Entropy Floor
# =============================================================================


@dataclass(frozen=True)
class TreeGiGPOConfig:
    clip_low: float = 0.0
    clip_high: float = 5.0
    beta_kl: float = 0.02
    lambda_ce: float = 0.10
    entropy_floor: float = 0.15
    entropy_coef: float = 0.02
    log_ratio_clamp: float = 20.0
    adv_clip: float = 8.0


def compute_cispo_drgrpo_loss_torch(
    logp_new: Any,
    logp_old: Any,
    advantages: Any,
    mask: Any,
    *,
    clip_low: float = 0.0,
    clip_high: float = 5.0,
    log_ratio_clamp: float = 20.0,
) -> Tuple[Any, Dict[str, float]]:
    """CISPO + Dr.GRPO token-level policy loss in FP32.

    Args:
      logp_new:   `[N]` or `[B, T]` differentiable FP32 log-probs under current policy `pi_theta`.
      logp_old:   same shape, detached FP32 log-probs under behavior/old policy `pi_old`.
      advantages: same shape, per-token GiGPO+Dr.GRPO advantages `A(s_t, a_t)` (NO `/std`!).
      mask:       same shape, float/bool mask `1.0` on supervised assistant tokens, `0.0` elsewhere.

    Formula:
      `rho_hat = clamp(exp(logp_new - logp_old), clip_low, clip_high).detach()`
      `L_cispo = - sum(mask * rho_hat * adv * logp_new) / max(sum(mask), 1.0)`
    """
    lp_n = logp_new.float()
    lp_o = logp_old.detach().float()
    adv = advantages.detach().float()
    m = mask.float()

    log_ratio = (lp_n - lp_o).clamp(-float(log_ratio_clamp), float(log_ratio_clamp))
    rho = torch.exp(log_ratio)
    rho_hat = rho.clamp(float(clip_low), float(clip_high)).detach()

    denom = m.sum().clamp_min(1.0)
    loss = -(m * rho_hat * adv * lp_n).sum() / denom

    with torch.no_grad():
        active = m > 0.5
        if active.any():
            r_act = rho[active]
            clip_frac = float(((r_act < clip_low) | (r_act > clip_high)).float().mean().item())
            mean_rho = float(r_act.mean().item())
        else:
            clip_frac = 0.0
            mean_rho = 1.0

    return loss, {"mean_rho": mean_rho, "clip_frac": clip_frac}


def compute_kl_k3_torch(
    logp_new: Any,
    logp_ref: Any,
    mask: Any,
    *,
    log_ratio_clamp: float = 20.0,
) -> Any:
    """FP32 Schulman KL `k3` unbiased non-negative estimator: `exp(delta) - delta - 1`."""
    delta = (logp_ref.detach().float() - logp_new.float()).clamp(
        -float(log_ratio_clamp), float(log_ratio_clamp)
    )
    k3 = torch.exp(delta) - delta - 1.0
    m = mask.float()
    return (m * k3).sum() / m.sum().clamp_min(1.0)


def compute_entropy_floor_loss_torch(
    token_entropies: Any,
    mask: Any,
    *,
    entropy_floor: float = 0.15,
    entropy_coef: float = 0.02,
) -> Tuple[Any, float]:
    """Smooth adaptive entropy floor penalty: activates whenever mean entropy < `entropy_floor`.

    Uses `pen = coef * (deficit + 0.5 * deficit^2 / floor)` so `d(pen)/d(deficit) = coef * (1 + deficit / floor)`
    smoothly increases restoring gradient as entropy dips deeper below `entropy_floor`.
    """
    m = mask.float()
    mean_h = (m * token_entropies.float()).sum() / m.sum().clamp_min(1.0)
    deficit = F.relu(float(entropy_floor) - mean_h)
    pen = float(entropy_coef) * (deficit + 0.5 * (deficit * deficit) / max(float(entropy_floor), 1e-6))
    return pen, float(mean_h.detach().item())


def compute_cispo_total_loss_pure(
    logits_new: Sequence[Sequence[float]],
    target_ids: Sequence[int],
    logp_old: Sequence[float],
    logp_ref: Sequence[float],
    advantages: Sequence[float],
    mask: Sequence[float],
    *,
    cfg: Optional[TreeGiGPOConfig] = None,
) -> Dict[str, Any]:
    """Exact pure-Python FP64/FP32 reference for CISPO + KL k3 + entropy floor + exact analytic gradients!

    Used in torch-free CPU smoke tests to verify finite loss and exact analytical gradients
    `dL / d(logits_new)` when `sim/.venv` does not have PyTorch installed.
    """
    c = cfg or TreeGiGPOConfig()
    n = len(target_ids)
    if n == 0:
        return {"total_loss": 0.0, "cispo_loss": 0.0, "kl_k3": 0.0, "entropy": 0.0, "grads": []}

    denom = max(sum(float(x) for x in mask), 1.0)
    probs_list: List[List[float]] = []
    logp_new_list: List[float] = []
    ent_list: List[float] = []

    for i in range(n):
        row = [float(v) for v in logits_new[i]]
        m_val = max(row)
        exps = [math.exp(v - m_val) for v in row]
        s = sum(exps)
        ps = [e / s for e in exps]
        probs_list.append(ps)
        tgt = int(target_ids[i])
        lp = math.log(max(ps[tgt], 1e-30))
        logp_new_list.append(lp)
        h = -sum(p * math.log(max(p, 1e-30)) for p in ps)
        ent_list.append(h)

    cispo_sum = 0.0
    kl_sum = 0.0
    ent_sum = 0.0
    d_logp: List[float] = [0.0] * n
    d_ent: List[float] = [0.0] * n

    for i in range(n):
        mi = float(mask[i])
        if mi <= 0.0:
            continue
        lr = max(-c.log_ratio_clamp, min(c.log_ratio_clamp, logp_new_list[i] - float(logp_old[i])))
        rho = math.exp(lr)
        rho_hat = max(c.clip_low, min(c.clip_high, rho))
        adv_i = max(-c.adv_clip, min(c.adv_clip, float(advantages[i])))
        cispo_sum += -(mi * rho_hat * adv_i * logp_new_list[i])
        # Detached rho_hat -> d(L_cispo)/d(logp_new_i) = -(mi / denom) * rho_hat * adv_i
        d_logp[i] += -(mi / denom) * rho_hat * adv_i

        delta = max(-c.log_ratio_clamp, min(c.log_ratio_clamp, float(logp_ref[i]) - logp_new_list[i]))
        exp_d = math.exp(delta)
        kl_sum += mi * (exp_d - delta - 1.0)
        # d(k3)/d(logp_new) = -(exp(delta) - 1)
        d_logp[i] += float(c.beta_kl) * (mi / denom) * (1.0 - exp_d)

        ent_sum += mi * ent_list[i]

    cispo_loss = cispo_sum / denom
    kl_k3 = kl_sum / denom
    mean_h = ent_sum / denom

    ent_loss = 0.0
    if mean_h < c.entropy_floor:
        deficit = c.entropy_floor - mean_h
        floor_safe = max(c.entropy_floor, 1e-6)
        ent_loss = c.entropy_coef * (deficit + 0.5 * (deficit * deficit) / floor_safe)
        d_pen_d_h = -c.entropy_coef * (1.0 + deficit / floor_safe)
        for i in range(n):
            mi = float(mask[i])
            if mi > 0.0:
                d_ent[i] = d_pen_d_h * (mi / denom)

    # Backprop d_logp and d_ent to d(logits_new[i][v])
    grads: List[List[float]] = []
    for i in range(n):
        ps = probs_list[i]
        tgt = int(target_ids[i])
        hi = ent_list[i]
        g_row: List[float] = []
        for v, pv in enumerate(ps):
            # d(log p_tgt)/d(z_v) = 1_{v==tgt} - p_v
            g_lp = d_logp[i] * ((1.0 if v == tgt else 0.0) - pv)
            # d(H)/d(z_v) = -p_v * (log p_v + H)
            g_h = d_ent[i] * (-pv * (math.log(max(pv, 1e-30)) + hi))
            g_row.append(g_lp + g_h)
        grads.append(g_row)

    total_loss = cispo_loss + c.beta_kl * kl_k3 + ent_loss
    return {
        "total_loss": total_loss,
        "cispo_loss": cispo_loss,
        "kl_k3": kl_k3,
        "entropy": mean_h,
        "entropy_loss": ent_loss,
        "grads": grads,
    }


# =============================================================================
# 2. Rollout Group Tokenization & Reference/Old Logprob Caching
# =============================================================================


@dataclass
class TokenizedRLSample:
    input_ids: List[int]
    adv_per_tok: List[float]  # aligned to `input_ids` (0.0 on env/prompt tokens)
    sup_mask: List[float]     # 1.0 on assistant tokens, 0.0 on prompt/env tokens
    is_hint: bool
    strict_ok: bool
    old_logprobs: Optional[List[float]] = None  # length `len(input_ids) - 1`, aligned to shift positions
    ref_logprobs: Optional[List[float]] = None  # length `len(input_ids) - 1`, aligned to shift positions


def tokenize_trajectory_for_rl(
    tokenizer: Any,
    traj: Mapping[str, Any],
    *,
    max_seq_len: int = 2048,
    bos_id: Optional[int] = None,
    adv_clip: float = 8.0,
) -> Optional[TokenizedRLSample]:
    """Tekken-safe tokenization of a multi-turn trajectory preserving exact per-turn `A(s_t, a_t)`."""
    ids: List[int] = []
    advs: List[float] = []
    masks: List[float] = []

    if bos_id is not None:
        ids.append(int(bos_id))
        advs.append(0.0)
        masks.append(0.0)

    prompt = str(traj.get("prompt") or "").rstrip("\n")
    if prompt:
        p_toks = tokenizer.encode(prompt + "\n", add_special_tokens=False)
        ids.extend(p_toks)
        advs.extend([0.0] * len(p_toks))
        masks.extend([0.0] * len(p_toks))

    turns = traj.get("turns") or []
    for turn in turns:
        t_text = str(turn.get("text") or "").strip()
        if not t_text:
            continue
        adv_val = max(-float(adv_clip), min(float(adv_clip), float(turn.get("advantage", 0.0))))
        a_toks = tokenizer.encode(t_text + "\n", add_special_tokens=False)
        ids.extend(a_toks)
        advs.extend([adv_val] * len(a_toks))
        masks.extend([1.0] * len(a_toks))

        env_fb = turn.get("env_feedback") or []
        if env_fb:
            fb_str = "\n".join(str(x) for x in env_fb).rstrip("\n") + "\n"
            e_toks = tokenizer.encode(fb_str, add_special_tokens=False)
            ids.extend(e_toks)
            advs.extend([0.0] * len(e_toks))
            masks.extend([0.0] * len(e_toks))

    if len(ids) > int(max_seq_len):
        ids = ids[: int(max_seq_len)]
        advs = advs[: int(max_seq_len)]
        masks = masks[: int(max_seq_len)]

    # Need at least 1 supervised target token in shifted positions [1:]
    if len(ids) < 2 or sum(masks[1:]) < 1.0:
        return None

    return TokenizedRLSample(
        input_ids=ids,
        adv_per_tok=advs,
        sup_mask=masks,
        is_hint=bool(traj.get("is_hint", False)),
        strict_ok=bool(traj.get("strict_ok", False)),
    )


def _forward_logprobs_and_entropy(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    sup_mask_shift: Any,
    *,
    compute_entropy: bool = True,
    ce_chunk_size: int = 1024,
) -> Tuple[Any, Any]:
    """Memory-safe chunked per-token `logp` and exact FP32 `entropy` on shifted supervised positions.

    Returns `(logp_shift [B, T-1], ent_shift [B, T-1])` in FP32. Only runs `lm_head` on supervised
    positions (`sup_mask_shift > 0.5`) so `[B, T, 131072]` is NEVER materialized!
    """
    bsz, seq_len = input_ids.shape
    t_shift = seq_len - 1
    device = input_ids.device

    targets = input_ids[:, 1:].contiguous()
    valid_flat = (sup_mask_shift.reshape(-1) > 0.5).nonzero(as_tuple=False).squeeze(-1)
    n_valid = int(valid_flat.numel())
    if n_valid == 0:
        z = torch.zeros((bsz, t_shift), dtype=torch.float32, device=device)
        return z, z

    backbone, lm_head = _resolve_text_backbone_and_head(model)
    if backbone is not None and lm_head is not None:
        out = backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        hidden = out[0] if isinstance(out, tuple) else out.last_hidden_state
        shift_h = hidden[:, :-1, :].contiguous()
        flat_h = shift_h.reshape(-1, shift_h.shape[-1]).index_select(0, valid_flat)
        flat_t = targets.reshape(-1).index_select(0, valid_flat).long()

        lp_chunks: List[Any] = []
        ent_chunks: List[Any] = []
        for start in range(0, n_valid, int(ce_chunk_size)):
            end = min(start + int(ce_chunk_size), n_valid)
            logits_c = lm_head(flat_h[start:end]).float()
            log_probs_c = F.log_softmax(logits_c, dim=-1)
            chosen_lp = log_probs_c.gather(-1, flat_t[start:end].unsqueeze(-1)).squeeze(-1)
            lp_chunks.append(chosen_lp)
            if compute_entropy:
                probs_c = torch.exp(log_probs_c)
                ent_c = -(probs_c * log_probs_c).sum(dim=-1)
                ent_chunks.append(ent_c)

        flat_lp = torch.cat(lp_chunks, dim=0)
        lp_out = torch.zeros(bsz * t_shift, dtype=torch.float32, device=device)
        lp_out = lp_out.scatter(0, valid_flat, flat_lp).view(bsz, t_shift)

        if compute_entropy:
            flat_ent = torch.cat(ent_chunks, dim=0)
            ent_out = torch.zeros(bsz * t_shift, dtype=torch.float32, device=device)
            ent_out = ent_out.scatter(0, valid_flat, flat_ent).view(bsz, t_shift)
        else:
            ent_out = torch.zeros((bsz, t_shift), dtype=torch.float32, device=device)
        return lp_out, ent_out

    # Fallback path
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = out.logits[:, :-1, :].contiguous()
    flat_logits = logits.reshape(-1, logits.shape[-1]).index_select(0, valid_flat).float()
    flat_t = targets.reshape(-1).index_select(0, valid_flat).long()
    log_probs = F.log_softmax(flat_logits, dim=-1)
    chosen_lp = log_probs.gather(-1, flat_t.unsqueeze(-1)).squeeze(-1)

    lp_out = torch.zeros(bsz * t_shift, dtype=torch.float32, device=device)
    lp_out = lp_out.scatter(0, valid_flat, chosen_lp).view(bsz, t_shift)

    if compute_entropy:
        ent_vals = -(torch.exp(log_probs) * log_probs).sum(dim=-1)
        ent_out = torch.zeros(bsz * t_shift, dtype=torch.float32, device=device)
        ent_out = ent_out.scatter(0, valid_flat, ent_vals).view(bsz, t_shift)
    else:
        ent_out = torch.zeros((bsz, t_shift), dtype=torch.float32, device=device)
    return lp_out, ent_out


def _collate_rl_batch(
    samples: Sequence[TokenizedRLSample],
    *,
    pad_id: int,
    device: Any,
) -> Dict[str, Any]:
    max_len = max(len(s.input_ids) for s in samples)
    bsz = len(samples)
    t_shift = max_len - 1

    input_ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long, device=device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    sup_mask_shift = torch.zeros((bsz, t_shift), dtype=torch.float32, device=device)
    adv_shift = torch.zeros((bsz, t_shift), dtype=torch.float32, device=device)
    old_lp_shift = torch.zeros((bsz, t_shift), dtype=torch.float32, device=device)
    ref_lp_shift = torch.zeros((bsz, t_shift), dtype=torch.float32, device=device)

    for i, s in enumerate(samples):
        L = len(s.input_ids)
        input_ids[i, :L] = torch.tensor(s.input_ids, dtype=torch.long, device=device)
        attn_mask[i, :L] = 1
        sup_mask_shift[i, : L - 1] = torch.tensor(s.sup_mask[1:], dtype=torch.float32, device=device)
        adv_shift[i, : L - 1] = torch.tensor(s.adv_per_tok[1:], dtype=torch.float32, device=device)
        if s.old_logprobs is not None:
            olp = s.old_logprobs[: L - 1]
            old_lp_shift[i, : len(olp)] = torch.tensor(olp, dtype=torch.float32, device=device)
        if s.ref_logprobs is not None:
            rlp = s.ref_logprobs[: L - 1]
            ref_lp_shift[i, : len(rlp)] = torch.tensor(rlp, dtype=torch.float32, device=device)

    return {
        "input_ids": input_ids,
        "attention_mask": attn_mask,
        "sup_mask_shift": sup_mask_shift,
        "adv_shift": adv_shift,
        "old_lp_shift": old_lp_shift,
        "ref_lp_shift": ref_lp_shift,
    }


def _precompute_logprobs(
    model: Any,
    samples: List[TokenizedRLSample],
    *,
    pad_id: int,
    batch_size: int,
    device: Any,
    target_field: str,  # "old_logprobs" or "ref_logprobs"
    ce_chunk_size: int = 1024,
) -> None:
    """Fast `no_grad` pass caching exact token logprobs so reference model can be freed before RL."""
    model.eval()
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    amp_ctx = (
        (lambda: torch.amp.autocast("cuda", dtype=amp_dtype))
        if (device.type == "cuda" and amp_dtype == torch.bfloat16)
        else (lambda: nullcontext())
    )
    with torch.no_grad():
        for start in range(0, len(samples), int(batch_size)):
            batch = samples[start : start + int(batch_size)]
            coll = _collate_rl_batch(batch, pad_id=pad_id, device=device)
            with amp_ctx():
                lp_shift, _ = _forward_logprobs_and_entropy(
                    model,
                    coll["input_ids"],
                    coll["attention_mask"],
                    coll["sup_mask_shift"],
                    compute_entropy=False,
                    ce_chunk_size=ce_chunk_size,
                )
            lp_cpu = lp_shift.float().cpu().tolist()
            for s, row in zip(batch, lp_cpu):
                setattr(s, target_field, row[: len(s.input_ids) - 1])
    model.train()


def _load_anchor_samples(
    anchor_path: Optional[Path],
    rl_samples: Sequence[TokenizedRLSample],
    tokenizer: Any,
    *,
    max_seq_len: int,
    bos_id: int,
    max_anchor: int = 512,
) -> List[Tuple[List[int], List[float]]]:
    """Load gold anchor episodes from `--anchor-data` plus verified ReST-EM `strict_ok` winners."""
    anchors: List[Tuple[List[int], List[float]]] = []

    if anchor_path is not None and anchor_path.is_file():
        with anchor_path.open("r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                assert_zero_leak(line)
                rec = json.loads(line)
                assert_zero_leak(rec)
                text, wspans = extract_episode_text_and_weighted_spans(rec, think_ground_weight=1.0)
                if not text or not wspans:
                    continue
                ids, lbls, _ = tokenize_episode_with_weights(tokenizer, text, wspans, bos_id=bos_id)
                if len(ids) > max_seq_len:
                    ids = ids[:max_seq_len]
                    lbls = lbls[:max_seq_len]
                m = [1.0 if lb != -100 else 0.0 for lb in lbls]
                if len(ids) >= 2 and sum(m[1:]) >= 1.0:
                    anchors.append((ids, m))
                if len(anchors) >= max_anchor:
                    break

    # Mine verified clean ReST-EM winners from rollout trajectories
    for s in rl_samples:
        if s.strict_ok:
            anchors.append((list(s.input_ids), list(s.sup_mask)))
            if len(anchors) >= max_anchor * 2:
                break

    return anchors


# =============================================================================
# 3. Main RL Training Loop
# =============================================================================


def run_tree_gigpo_training(args: argparse.Namespace) -> Dict[str, Any]:
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for Tree-GiGPO RL training")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rl_path = Path(args.rl_groups)
    if not rl_path.is_file():
        raise FileNotFoundError(f"Rollout groups JSONL not found: {rl_path}")

    t_start = time.perf_counter()
    print(
        f"[tree-gigpo] Loading policy {args.model} (mode={args.mode}, master_fp32={args.master_fp32}, "
        f"lr={args.lr}->{args.min_lr}, beta_kl={args.beta_kl}, lambda_ce={args.lambda_ce}, "
        f"entropy_floor={args.entropy_floor})...",
        flush=True,
    )
    model, tokenizer = load_ministral_model_and_tokenizer(
        args.model,
        mode=args.mode,
        master_fp32=args.master_fp32,
        grad_checkpoint=args.grad_checkpoint,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        device=device,
    )

    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 1
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    # Load & tokenize rollout trajectories
    rl_samples: List[TokenizedRLSample] = []
    n_groups = 0
    n_hint_trajs = 0
    with rl_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            assert_zero_leak(line)
            grp = json.loads(line)
            assert_zero_leak(grp)
            n_groups += 1
            for traj in grp.get("trajectories") or []:
                sample = tokenize_trajectory_for_rl(
                    tokenizer,
                    traj,
                    max_seq_len=args.max_seq_len,
                    bos_id=bos_id,
                    adv_clip=args.adv_clip,
                )
                if sample is not None:
                    rl_samples.append(sample)
                    if sample.is_hint:
                        n_hint_trajs += 1

    if not rl_samples:
        raise ValueError(f"No valid RL trajectories tokenized from {rl_path}")

    print(
        f"[tree-gigpo] Tokenized {len(rl_samples)} trajectories from {n_groups} groups "
        f"(hint_trajs={n_hint_trajs}, strict_winners={sum(s.strict_ok for s in rl_samples)})",
        flush=True,
    )

    # Precompute exact `old_logprobs` on initial policy (before any gradient updates)
    print("[tree-gigpo] Caching old_logprobs from initial policy...", flush=True)
    _precompute_logprobs(
        model,
        rl_samples,
        pad_id=pad_id,
        batch_size=max(2, int(args.batch_size)),
        device=device,
        target_field="old_logprobs",
        ce_chunk_size=args.ce_chunk_size,
    )

    # Precompute `ref_logprobs` from frozen SFT reference (or reuse `old_logprobs` if same path)
    ref_path = args.ref_model or args.model
    if Path(ref_path).resolve() == Path(args.model).resolve():
        for s in rl_samples:
            s.ref_logprobs = list(s.old_logprobs or ())
        print("[tree-gigpo] Reference model == policy init: reusing exact cached logprobs.", flush=True)
    else:
        print(f"[tree-gigpo] Loading frozen SFT reference {ref_path} to cache ref_logprobs...", flush=True)
        ref_model, _ = load_ministral_model_and_tokenizer(
            ref_path, mode="full", master_fp32=False, grad_checkpoint=False, device=device
        )
        _precompute_logprobs(
            ref_model,
            rl_samples,
            pad_id=pad_id,
            batch_size=max(2, int(args.batch_size)),
            device=device,
            target_field="ref_logprobs",
            ce_chunk_size=args.ce_chunk_size,
        )
        del ref_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    anchor_samples = _load_anchor_samples(
        Path(args.anchor_data) if args.anchor_data else None,
        rl_samples,
        tokenizer,
        max_seq_len=args.max_seq_len,
        bos_id=bos_id,
    )
    print(f"[tree-gigpo] Anchor CE pool size: {len(anchor_samples)}", flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    adam_kwargs: Dict[str, Any] = {
        "lr": float(args.lr),
        "betas": (0.9, 0.95),
        "eps": 1e-15,
        "weight_decay": float(args.weight_decay),
    }
    if device.type == "cuda":
        adam_kwargs["fused"] = True
    try:
        optimizer = torch.optim.AdamW(trainable, **adam_kwargs)
    except TypeError:
        adam_kwargs.pop("fused", None)
        optimizer = torch.optim.AdamW(trainable, **adam_kwargs)

    bs = int(args.batch_size)
    ga = max(1, int(args.grad_accum))
    micro_per_epoch = max(1, math.ceil(len(rl_samples) / bs))
    opt_steps_per_epoch = max(1, math.ceil(micro_per_epoch / ga))
    total_opt_steps = opt_steps_per_epoch * int(args.epochs)
    if args.max_steps > 0:
        total_opt_steps = min(total_opt_steps, int(args.max_steps))
    warmup_steps = max(1, int(round(total_opt_steps * float(args.warmup_ratio))))

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    amp_ctx_factory = (
        (lambda: torch.amp.autocast("cuda", dtype=amp_dtype))
        if (device.type == "cuda" and amp_dtype == torch.bfloat16)
        else (lambda: nullcontext())
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    opt_step = 0
    anchor_cursor = 0
    last_metrics: Dict[str, float] = {
        "total_loss": 0.0,
        "cispo_loss": 0.0,
        "kl_k3": 0.0,
        "anchor_ce": 0.0,
        "entropy": 0.0,
        "mean_rho": 1.0,
        "clip_frac": 0.0,
    }

    for epoch in range(int(args.epochs)):
        order = list(rl_samples)
        random.Random(args.seed + epoch).shuffle(order)

        micro_idx = 0
        win_totals = {k: 0.0 for k in last_metrics}
        win_n = 0

        for b_start in range(0, len(order), bs):
            if args.max_steps > 0 and opt_step >= args.max_steps:
                break
            batch = order[b_start : b_start + bs]
            coll = _collate_rl_batch(batch, pad_id=pad_id, device=device)

            with amp_ctx_factory():
                lp_new, ent_new = _forward_logprobs_and_entropy(
                    model,
                    coll["input_ids"],
                    coll["attention_mask"],
                    coll["sup_mask_shift"],
                    compute_entropy=True,
                    ce_chunk_size=args.ce_chunk_size,
                )

            cispo_loss, c_stats = compute_cispo_drgrpo_loss_torch(
                lp_new,
                coll["old_lp_shift"],
                coll["adv_shift"],
                coll["sup_mask_shift"],
                clip_low=args.clip_low,
                clip_high=args.clip_high,
            )
            kl_k3 = compute_kl_k3_torch(
                lp_new, coll["ref_lp_shift"], coll["sup_mask_shift"]
            )
            ent_pen, mean_h = compute_entropy_floor_loss_torch(
                ent_new,
                coll["sup_mask_shift"],
                entropy_floor=args.entropy_floor,
                entropy_coef=args.entropy_coef,
            )

            anchor_ce = torch.zeros((), dtype=torch.float32, device=device)
            if args.lambda_ce > 0.0 and anchor_samples:
                a_ids, a_mask = anchor_samples[anchor_cursor % len(anchor_samples)]
                anchor_cursor += 1
                a_in = torch.tensor([a_ids], dtype=torch.long, device=device)
                a_am = torch.ones_like(a_in)
                a_sm = torch.tensor([a_mask[1:]], dtype=torch.float32, device=device)
                with amp_ctx_factory():
                    a_lp, _ = _forward_logprobs_and_entropy(
                        model, a_in, a_am, a_sm, compute_entropy=False, ce_chunk_size=args.ce_chunk_size
                    )
                anchor_ce = -(a_sm * a_lp).sum() / a_sm.sum().clamp_min(1.0)

            total_loss = (
                cispo_loss
                + float(args.beta_kl) * kl_k3
                + float(args.lambda_ce) * anchor_ce
                + ent_pen
            )
            (total_loss / float(ga)).backward()

            micro_idx += 1
            win_n += 1
            win_totals["total_loss"] += float(total_loss.item())
            win_totals["cispo_loss"] += float(cispo_loss.item())
            win_totals["kl_k3"] += float(kl_k3.item())
            win_totals["anchor_ce"] += float(anchor_ce.item())
            win_totals["entropy"] += float(mean_h)
            win_totals["mean_rho"] += c_stats["mean_rho"]
            win_totals["clip_frac"] += c_stats["clip_frac"]

            is_last = (b_start + bs) >= len(order)
            if (micro_idx % ga == 0) or is_last:
                lr_now = _make_cosine_lr(
                    opt_step,
                    total_opt_steps,
                    peak_lr=float(args.lr),
                    min_lr=float(args.min_lr),
                    warmup_steps=warmup_steps,
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now

                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, float(args.grad_clip)).item())
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                for k in last_metrics:
                    last_metrics[k] = win_totals[k] / max(1, win_n)
                    win_totals[k] = 0.0
                win_n = 0

                if opt_step == 1 or (opt_step % int(args.log_every) == 0) or (opt_step == total_opt_steps):
                    vram_gb = (
                        torch.cuda.max_memory_allocated() / (1024.0 ** 3) if device.type == "cuda" else 0.0
                    )
                    print(
                        f"[tree-gigpo] ep={epoch + 1}/{args.epochs} step={opt_step}/{total_opt_steps} "
                        f"loss={last_metrics['total_loss']:.4f} cispo={last_metrics['cispo_loss']:.4f} "
                        f"kl_k3={last_metrics['kl_k3']:.5f} ce={last_metrics['anchor_ce']:.4f} "
                        f"H={last_metrics['entropy']:.3f} rho={last_metrics['mean_rho']:.3f} "
                        f"clip={100.0 * last_metrics['clip_frac']:.1f}% lr={lr_now:.2e} "
                        f"gnorm={grad_norm:.2f} vram={vram_gb:.1f}GB",
                        flush=True,
                    )

        if args.max_steps > 0 and opt_step >= args.max_steps:
            break

    elapsed = max(time.perf_counter() - t_start, 1e-6)
    vram_peak_gb = (
        torch.cuda.max_memory_allocated() / (1024.0 ** 3) if device.type == "cuda" else 0.0
    )

    print(f"[tree-gigpo] Saving updated HF model to {out_dir} (save_dtype={args.save_dtype})...", flush=True)
    _save_hf_checkpoint(
        model,
        tokenizer,
        out_dir,
        mode=args.mode,
        merge_lora=args.merge_lora,
        save_dtype=args.save_dtype,
    )

    summary = {
        "model": str(args.model),
        "ref_model": str(ref_path),
        "rl_groups": str(rl_path),
        "out_dir": str(out_dir),
        "trajectories": len(rl_samples),
        "hint_trajectories": n_hint_trajs,
        "anchor_pool": len(anchor_samples),
        "opt_steps": opt_step,
        "final_metrics": {k: round(v, 6) for k, v in last_metrics.items()},
        "vram_peak_gb": round(vram_peak_gb, 2),
        "elapsed_s": round(elapsed, 2),
    }
    (out_dir / "rl_train_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[tree-gigpo] DONE: {json.dumps(summary)}", flush=True)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="M2X Tree-GiGPO + CISPO + Dr.GRPO + KL k3 + Anchor CE Trainer")
    p.add_argument("--model", type=str, required=True, help="Starting HF checkpoint (SFT or previous RL round)")
    p.add_argument("--ref-model", type=str, default="", help="Frozen SFT reference HF path (defaults to --model)")
    p.add_argument("--rl-groups", type=str, required=True, help="Rollout groups JSONL from lumen/tree_rollout.py")
    p.add_argument("--anchor-data", type=str, default="", help="Optional gold SFT JSONL for Anchor CE")
    p.add_argument("--out-dir", type=str, required=True, help="Output updated HF model directory")
    p.add_argument("--mode", choices=("full", "lora"), default="full")
    p.add_argument("--master-fp32", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--grad-checkpoint", action="store_true", default=False)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--lr", type=float, default=1.5e-6)
    p.add_argument("--min-lr", type=float, default=3.0e-7)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--clip-low", type=float, default=0.0)
    p.add_argument("--clip-high", type=float, default=5.0)
    p.add_argument("--beta-kl", type=float, default=0.02)
    p.add_argument("--lambda-ce", type=float, default=0.10)
    p.add_argument("--entropy-floor", type=float, default=0.15)
    p.add_argument("--entropy-coef", type=float, default=0.02)
    p.add_argument("--adv-clip", type=float, default=8.0)
    p.add_argument("--ce-chunk-size", type=int, default=1024)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--merge-lora", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save-dtype", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_tree_gigpo_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
