"""M2X OMEGA v9 Wave 2 — Pillar 7 Preference Innovations (`rpo_v2`, `kto`, `orpo`).

Standalone pure-Python + optional PyTorch module implementing:
  1. `rpo_v2`: length-normalized RPO + dynamic length-control penalty + margin-capped KL term
  2. `kto`: Kahneman-Tversky Optimization (unpaired desirable/undesirable asymmetric utility)
  3. `orpo`: reference-free Odds-Ratio Preference Optimization (zero ref pass)
  4. `mine_critique_revision_pairs()`: converts `(draft_with_defect, deterministic_critique, revised_pass)`
     traces into matched-format DPO pairs automatically
  5. `compute_adaptive_beta()`: smooth rolling-KL schedule for `beta` to prevent saturation

Matches `omega_v7/v9_dpo_ops.py` conventions (zero hard PyTorch dependency on CPU/CI;
automatic vectorized PyTorch dispatch when inputs are `torch.Tensor`).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - CPU CI without torch
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

VALID_W2_MODES = ("rpo_v2", "kto", "orpo")


def _is_tensor(x: Any) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


def _softplus(x: float) -> float:
    if x >= 0.0:
        return x + math.log1p(math.exp(-x))
    return math.log1p(math.exp(x))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _log1mexp(x: float) -> float:
    """Stable log(1 - exp(x)) for strictly negative x."""
    xc = min(-1e-6, max(-50.0, float(x)))
    # For x < -log(2) (~-0.6931), log1p(-exp(x)); else log(-expm1(x))
    if xc < -0.6931471805599453:
        return math.log1p(-math.exp(xc))
    return math.log(max(1e-30, -math.expm1(xc)))


def _log_odds_from_mean_lp(mean_lp: float) -> float:
    """Compute log(p / (1 - p)) = log(p) - log(1 - p) from average token log-prob."""
    lp = min(-1e-6, max(-50.0, float(mean_lp)))
    return lp - _log1mexp(lp)


def _torch_log_odds_from_mean_lp(mean_lp: Any) -> Any:
    lp = mean_lp.clamp(min=-50.0, max=-1e-6)
    one_minus = (1.0 - torch.exp(lp)).clamp(min=1e-7)
    return lp - torch.log(one_minus)


# =============================================================================
# 1. RPO-v2: Length-Normalized RPO + Length Penalty + Margin-Capped KL Term
# =============================================================================

def pure_rpo_v2_loss(
    pi_c_sum: float,
    pi_r_sum: float,
    ref_c_sum: float,
    ref_r_sum: float,
    n_c: float,
    n_r: float,
    *,
    beta: float = 0.10,
    len_norm_alpha: float = 1.0,
    nll_alpha: float = 0.50,
    len_penalty_weight: float = 0.25,
    target_margin: float = 2.0,
    kl_cap_weight: float = 1.0,
    sample_weight: float = 1.0,
) -> Dict[str, float]:
    """Exact scalar reference for `rpo_v2`.

    Formula:
      dc = (pi_c - ref_c) / n_c^len_norm_alpha
      dr = (pi_r - ref_r) / n_r^len_norm_alpha
      margin = beta * (dc - dr)
      pref_loss = -log sigmoid(margin)
      nll_term = nll_alpha * (-pi_c / n_c)
      len_excess = max(0, (n_c - n_r) / max(n_c, n_r))
      len_pen = len_penalty_weight * len_excess * max(0, margin)
      kl_cap = kl_cap_weight * beta * max(0, margin - target_margin)
      total = sample_weight * (pref_loss + nll_term + len_pen + kl_cap)
    """
    beta_f = max(1e-6, float(beta))
    nc = max(1.0, float(n_c))
    nr = max(1.0, float(n_r))
    alpha_len = float(len_norm_alpha)

    dc = (float(pi_c_sum) - float(ref_c_sum)) / (nc ** alpha_len)
    dr = (float(pi_r_sum) - float(ref_r_sum)) / (nr ** alpha_len)
    diff = dc - dr
    margin = beta_f * diff

    pref_loss = _softplus(-margin)
    raw_nll = -float(pi_c_sum) / nc
    nll_term = float(nll_alpha) * raw_nll

    len_excess = max(0.0, (nc - nr) / max(nc, nr))
    len_pen = float(len_penalty_weight) * len_excess * max(0.0, margin)
    kl_cap = float(kl_cap_weight) * beta_f * max(0.0, margin - float(target_margin))

    c_tok_delta = (float(pi_c_sum) - float(ref_c_sum)) / nc
    r_tok_delta = (float(pi_r_sum) - float(ref_r_sum)) / nr
    abs_kl_est = 0.5 * (c_tok_delta * c_tok_delta + r_tok_delta * r_tok_delta)

    unweighted = pref_loss + nll_term + len_pen + kl_cap
    w = float(sample_weight)
    return {
        "loss": w * unweighted,
        "unweighted_loss": unweighted,
        "pref_loss": pref_loss,
        "nll_loss": raw_nll,
        "nll_term": nll_term,
        "len_penalty": len_pen,
        "kl_cap_penalty": kl_cap,
        "margin": margin,
        "delta_c": dc,
        "delta_r": dr,
        "pref_acc": 1.0 if margin > 0.0 else 0.0,
        "abs_kl_est": abs_kl_est,
        "chosen_kl": c_tok_delta,
    }


def compute_rpo_v2_loss(
    pi_c_sum: Any,
    pi_r_sum: Any,
    ref_c_sum: Any,
    ref_r_sum: Any,
    n_c: Any,
    n_r: Any,
    *,
    beta: float = 0.10,
    len_norm_alpha: float = 1.0,
    nll_alpha: float = 0.50,
    len_penalty_weight: float = 0.25,
    target_margin: float = 2.0,
    kl_cap_weight: float = 1.0,
    sample_weights: Any = None,
) -> Tuple[Any, Dict[str, float]]:
    beta_f = max(1e-6, float(beta))
    alpha_len = float(len_norm_alpha)

    if _is_tensor(pi_c_sum):
        nc = n_c.to(dtype=pi_c_sum.dtype, device=pi_c_sum.device).clamp(min=1.0)
        nr = n_r.to(dtype=pi_r_sum.dtype, device=pi_r_sum.device).clamp(min=1.0)
        rc = ref_c_sum.to(dtype=pi_c_sum.dtype, device=pi_c_sum.device)
        rr = ref_r_sum.to(dtype=pi_r_sum.dtype, device=pi_r_sum.device)

        dc = (pi_c_sum - rc) / torch.pow(nc, alpha_len)
        dr = (pi_r_sum - rr) / torch.pow(nr, alpha_len)
        margin = beta_f * (dc - dr)

        pref_loss = -F.logsigmoid(margin)
        raw_nll = -pi_c_sum / nc
        nll_term = float(nll_alpha) * raw_nll
        len_excess = ((nc - nr) / torch.maximum(nc, nr)).clamp(min=0.0)
        len_pen = float(len_penalty_weight) * len_excess * F.relu(margin)
        kl_cap = float(kl_cap_weight) * beta_f * F.relu(margin - float(target_margin))

        vec_losses = pref_loss + nll_term + len_pen + kl_cap
        if sample_weights is not None:
            vec_losses = vec_losses * sample_weights.to(dtype=vec_losses.dtype, device=vec_losses.device)

        c_tok_delta = (pi_c_sum.detach() - rc.detach()) / nc
        r_tok_delta = (pi_r_sum.detach() - rr.detach()) / nr
        abs_kl = 0.5 * (c_tok_delta.pow(2) + r_tok_delta.pow(2))
        metrics = {
            "loss": float(vec_losses.detach().mean().item()),
            "pref_loss": float(pref_loss.detach().mean().item()),
            "nll_loss": float(raw_nll.detach().mean().item()),
            "len_penalty": float(len_pen.detach().mean().item()),
            "kl_cap_penalty": float(kl_cap.detach().mean().item()),
            "margin": float(margin.detach().mean().item()),
            "pref_acc": float((margin.detach() > 0.0).float().mean().item()),
            "abs_kl_est": float(abs_kl.mean().item()),
            "chosen_kl": float(c_tok_delta.mean().item()),
        }
        return vec_losses, metrics

    is_scalar = isinstance(pi_c_sum, (int, float))
    if is_scalar:
        sc, sr, src, srr, snc, snr = [float(pi_c_sum)], [float(pi_r_sum)], [float(ref_c_sum)], [float(ref_r_sum)], [float(n_c)], [float(n_r)]
        sw = [1.0 if sample_weights is None else float(sample_weights)]
    else:
        sc = [float(x) for x in pi_c_sum]
        sr = [float(x) for x in pi_r_sum]
        src = [float(x) for x in ref_c_sum]
        srr = [float(x) for x in ref_r_sum]
        snc = [float(x) for x in n_c]
        snr = [float(x) for x in n_r]
        sw = [1.0] * len(sc) if sample_weights is None else [float(x) for x in sample_weights]
        if not (len(sc) == len(sr) == len(src) == len(srr) == len(snc) == len(snr) == len(sw)):
            raise ValueError("All sequence arguments to compute_rpo_v2_loss must have equal length")

    rows = [
        pure_rpo_v2_loss(
            c, r, rc, rr, nc, nr,
            beta=beta_f, len_norm_alpha=alpha_len, nll_alpha=nll_alpha,
            len_penalty_weight=len_penalty_weight, target_margin=target_margin,
            kl_cap_weight=kl_cap_weight, sample_weight=w,
        )
        for c, r, rc, rr, nc, nr, w in zip(sc, sr, src, srr, snc, snr, sw)
    ]
    n = float(max(1, len(rows)))
    keys = ("loss", "pref_loss", "nll_loss", "len_penalty", "kl_cap_penalty", "margin", "pref_acc", "abs_kl_est", "chosen_kl")
    return [row["loss"] for row in rows], {k: sum(row[k] for row in rows) / n for k in keys}


# =============================================================================
# 2. KTO: Kahneman-Tversky Optimization (Unpaired Desirable / Undesirable)
# =============================================================================

def pure_kto_loss(
    pi_sum: float,
    ref_sum: float,
    n_tok: float,
    is_desirable: bool,
    *,
    beta: float = 0.10,
    z0: float = 0.0,
    len_norm_alpha: float = 1.0,
    lambda_d: float = 1.0,
    lambda_u: float = 1.33,
    nll_alpha: float = 0.0,
    sample_weight: float = 1.0,
) -> Dict[str, float]:
    """Exact scalar reference for unpaired Kahneman-Tversky Optimization (KTO)."""
    beta_f = max(1e-6, float(beta))
    n = max(1.0, float(n_tok))
    r = (float(pi_sum) - float(ref_sum)) / (n ** float(len_norm_alpha))
    z_ref = max(0.0, float(z0))
    tok_delta = (float(pi_sum) - float(ref_sum)) / n
    raw_nll = -float(pi_sum) / n

    if bool(is_desirable):
        v = float(lambda_d) * (1.0 - _sigmoid(beta_f * (r - z_ref)))
        nll_term = float(nll_alpha) * raw_nll
        acc = 1.0 if r > z_ref else 0.0
    else:
        v = float(lambda_u) * (1.0 - _sigmoid(beta_f * (z_ref - r)))
        nll_term = 0.0
        acc = 1.0 if r < z_ref else 0.0

    unweighted = v + nll_term
    return {
        "loss": float(sample_weight) * unweighted,
        "unweighted_loss": unweighted,
        "kto_loss": v,
        "nll_loss": raw_nll if bool(is_desirable) else 0.0,
        "log_ratio": r,
        "z0": z_ref,
        "kto_acc": acc,
        "abs_kl_est": tok_delta * tok_delta,
        "is_desirable": 1.0 if bool(is_desirable) else 0.0,
    }


def compute_kto_loss(
    pi_sum: Any,
    ref_sum: Any,
    n_tok: Any,
    is_desirable: Any,
    *,
    beta: float = 0.10,
    z0: Optional[float] = None,
    len_norm_alpha: float = 1.0,
    lambda_d: float = 1.0,
    lambda_u: float = 1.33,
    nll_alpha: float = 0.0,
    sample_weights: Any = None,
) -> Tuple[Any, Dict[str, float]]:
    """Vectorized KTO loss for PyTorch tensors or Python scalars/sequences.

    If `z0 is None`, estimates the batch reference offset as `max(0, mean(detached log_ratio))`.
    """
    beta_f = max(1e-6, float(beta))
    alpha_len = float(len_norm_alpha)

    if _is_tensor(pi_sum):
        n = n_tok.to(dtype=pi_sum.dtype, device=pi_sum.device).clamp(min=1.0)
        rs = ref_sum.to(dtype=pi_sum.dtype, device=pi_sum.device)
        y = is_desirable.to(dtype=pi_sum.dtype, device=pi_sum.device)
        r = (pi_sum - rs) / torch.pow(n, alpha_len)
        if z0 is None:
            z_ref = float(r.detach().mean().clamp(min=0.0).item())
        else:
            z_ref = max(0.0, float(z0))

        loss_d = float(lambda_d) * (1.0 - torch.sigmoid(beta_f * (r - z_ref)))
        loss_u = float(lambda_u) * (1.0 - torch.sigmoid(beta_f * (z_ref - r)))
        kto_vec = y * loss_d + (1.0 - y) * loss_u
        raw_nll = -pi_sum / n
        nll_vec = y * float(nll_alpha) * raw_nll
        vec_losses = kto_vec + nll_vec
        if sample_weights is not None:
            vec_losses = vec_losses * sample_weights.to(dtype=vec_losses.dtype, device=vec_losses.device)

        tok_delta = (pi_sum.detach() - rs.detach()) / n
        acc_d = (r.detach() > z_ref).float()
        acc_u = (r.detach() < z_ref).float()
        acc_vec = y * acc_d + (1.0 - y) * acc_u
        metrics = {
            "loss": float(vec_losses.detach().mean().item()),
            "kto_loss": float(kto_vec.detach().mean().item()),
            "log_ratio": float(r.detach().mean().item()),
            "z0": z_ref,
            "kto_acc": float(acc_vec.mean().item()),
            "abs_kl_est": float(tok_delta.pow(2).mean().item()),
            "desirable_frac": float(y.mean().item()),
        }
        return vec_losses, metrics

    is_scalar = isinstance(pi_sum, (int, float))
    if is_scalar:
        sp, sr, sn, sy = [float(pi_sum)], [float(ref_sum)], [float(n_tok)], [bool(is_desirable)]
        sw = [1.0 if sample_weights is None else float(sample_weights)]
    else:
        sp = [float(x) for x in pi_sum]
        sr = [float(x) for x in ref_sum]
        sn = [float(x) for x in n_tok]
        sy = [bool(x) for x in is_desirable]
        sw = [1.0] * len(sp) if sample_weights is None else [float(x) for x in sample_weights]
        if not (len(sp) == len(sr) == len(sn) == len(sy) == len(sw)):
            raise ValueError("All sequence arguments to compute_kto_loss must have equal length")

    if z0 is None:
        ratios = [(p - r) / (max(1.0, n) ** alpha_len) for p, r, n in zip(sp, sr, sn)]
        z_ref = max(0.0, sum(ratios) / float(max(1, len(ratios))))
    else:
        z_ref = max(0.0, float(z0))

    rows = [
        pure_kto_loss(
            p, r, n, y, beta=beta_f, z0=z_ref, len_norm_alpha=alpha_len,
            lambda_d=lambda_d, lambda_u=lambda_u, nll_alpha=nll_alpha, sample_weight=w,
        )
        for p, r, n, y, w in zip(sp, sr, sn, sy, sw)
    ]
    cnt = float(max(1, len(rows)))
    return [row["loss"] for row in rows], {
        "loss": sum(row["loss"] for row in rows) / cnt,
        "kto_loss": sum(row["kto_loss"] for row in rows) / cnt,
        "log_ratio": sum(row["log_ratio"] for row in rows) / cnt,
        "z0": z_ref,
        "kto_acc": sum(row["kto_acc"] for row in rows) / cnt,
        "abs_kl_est": sum(row["abs_kl_est"] for row in rows) / cnt,
        "desirable_frac": sum(row["is_desirable"] for row in rows) / cnt,
    }


# =============================================================================
# 3. ORPO: Reference-Free Odds-Ratio Preference Optimization
# =============================================================================

def pure_orpo_loss(
    pi_c_sum: float,
    pi_r_sum: float,
    n_c: float,
    n_r: float,
    *,
    lambda_or: float = 0.50,
    sample_weight: float = 1.0,
) -> Dict[str, float]:
    """Exact scalar reference for reference-free ORPO (`SFT + lambda_or * -log sigmoid(log_OR)`)."""
    nc = max(1.0, float(n_c))
    nr = max(1.0, float(n_r))
    c_mean = float(pi_c_sum) / nc
    r_mean = float(pi_r_sum) / nr
    sft_loss = -c_mean
    log_odds_c = _log_odds_from_mean_lp(c_mean)
    log_odds_r = _log_odds_from_mean_lp(r_mean)
    log_or = log_odds_c - log_odds_r
    or_loss = _softplus(-log_or)
    unweighted = sft_loss + float(lambda_or) * or_loss
    return {
        "loss": float(sample_weight) * unweighted,
        "unweighted_loss": unweighted,
        "sft_loss": sft_loss,
        "or_loss": or_loss,
        "log_or": log_or,
        "pref_acc": 1.0 if log_or > 0.0 else 0.0,
    }


def compute_orpo_loss(
    pi_c_sum: Any,
    pi_r_sum: Any,
    n_c: Any,
    n_r: Any,
    *,
    lambda_or: float = 0.50,
    sample_weights: Any = None,
) -> Tuple[Any, Dict[str, float]]:
    if _is_tensor(pi_c_sum):
        nc = n_c.to(dtype=pi_c_sum.dtype, device=pi_c_sum.device).clamp(min=1.0)
        nr = n_r.to(dtype=pi_r_sum.dtype, device=pi_r_sum.device).clamp(min=1.0)
        c_mean = pi_c_sum / nc
        r_mean = pi_r_sum / nr
        sft_loss = -c_mean
        log_or = _torch_log_odds_from_mean_lp(c_mean) - _torch_log_odds_from_mean_lp(r_mean)
        or_loss = -F.logsigmoid(log_or)
        vec_losses = sft_loss + float(lambda_or) * or_loss
        if sample_weights is not None:
            vec_losses = vec_losses * sample_weights.to(dtype=vec_losses.dtype, device=vec_losses.device)
        metrics = {
            "loss": float(vec_losses.detach().mean().item()),
            "sft_loss": float(sft_loss.detach().mean().item()),
            "or_loss": float(or_loss.detach().mean().item()),
            "log_or": float(log_or.detach().mean().item()),
            "pref_acc": float((log_or.detach() > 0.0).float().mean().item()),
        }
        return vec_losses, metrics

    is_scalar = isinstance(pi_c_sum, (int, float))
    if is_scalar:
        sc, sr, snc, snr = [float(pi_c_sum)], [float(pi_r_sum)], [float(n_c)], [float(n_r)]
        sw = [1.0 if sample_weights is None else float(sample_weights)]
    else:
        sc = [float(x) for x in pi_c_sum]
        sr = [float(x) for x in pi_r_sum]
        snc = [float(x) for x in n_c]
        snr = [float(x) for x in n_r]
        sw = [1.0] * len(sc) if sample_weights is None else [float(x) for x in sample_weights]
        if not (len(sc) == len(sr) == len(snc) == len(snr) == len(sw)):
            raise ValueError("All sequence arguments to compute_orpo_loss must have equal length")

    rows = [pure_orpo_loss(c, r, nc, nr, lambda_or=lambda_or, sample_weight=w) for c, r, nc, nr, w in zip(sc, sr, snc, snr, sw)]
    cnt = float(max(1, len(rows)))
    return [row["loss"] for row in rows], {
        "loss": sum(row["loss"] for row in rows) / cnt,
        "sft_loss": sum(row["sft_loss"] for row in rows) / cnt,
        "or_loss": sum(row["or_loss"] for row in rows) / cnt,
        "log_or": sum(row["log_or"] for row in rows) / cnt,
        "pref_acc": sum(row["pref_acc"] for row in rows) / cnt,
    }


# =============================================================================
# 4. Adaptive Beta Scheduler (prevents DPO/RPO/KTO over-saturation)
# =============================================================================

def compute_adaptive_beta(
    current_beta: float,
    val_kl: float,
    *,
    target_kl: float = 0.04,
    beta_min: float = 0.05,
    beta_max: float = 0.35,
    adapt_rate: float = 0.35,
    deadband: float = 0.10,
) -> float:
    """Smoothly adjust preference `beta` from rolling `val_kl`.

    - When `val_kl > target_kl * (1 + deadband)`: tighten KL tether by increasing `beta`.
    - When `val_kl < target_kl * (1 - deadband)`: gently relax `beta`.
    - Inside deadband: leave `current_beta` unchanged to prevent oscillation.
    """
    cur = min(float(beta_max), max(float(beta_min), float(current_beta)))
    tgt = max(1e-6, float(target_kl))
    kl = max(0.0, float(val_kl))
    if abs(kl - tgt) / tgt <= float(deadband):
        return round(cur, 6)
    raw_ratio = max(0.5, min(2.0, kl / tgt)) if kl > 0.0 else 0.5
    new_beta = cur * (raw_ratio ** float(adapt_rate))
    return round(min(float(beta_max), max(float(beta_min), new_beta)), 6)


# =============================================================================
# 5. Self-Play Critique / Revision -> Matched-Format DPO Pair Miner
# =============================================================================

def _has_think(text: str) -> bool:
    return "<think>" in (text or "")


def _len_ratio_diff(a: str, b: str) -> float:
    la, lb = len((a or "").strip()), len((b or "").strip())
    return abs(la - lb) / float(max(1, la, lb))


def mine_critique_revision_pairs(
    traces: Sequence[Dict[str, Any]],
    *,
    max_len_ratio_diff: float = 0.30,
    require_think_parity: bool = True,
    mode: str = "direct_contrast",
    default_source: str = "v9_w2_critique_revision",
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Convert `(draft_with_defect, deterministic_critique, revised_pass)` traces to DPO pairs.

    Expected input keys per trace dict:
      - `prompt`: shared context prompt before draft
      - `draft` (or `draft_with_defect`): failing/defective model turn
      - `critique` (or `deterministic_critique`): deterministic verifier critique string
      - `revised` (or `revised_pass`): passing revised model turn
      - optional: `draft_ok` (must be False if present), `revised_ok` (must be True if present),
        `id`, `seed`, `actors`, `family`, `category`, `defect_kind`
    """
    if mode not in ("direct_contrast", "prompt_append"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'direct_contrast' or 'prompt_append'")

    mined: List[Dict[str, Any]] = []
    stats: Dict[str, int] = {
        "total_in": len(traces),
        "kept": 0,
        "drop_missing_field": 0,
        "drop_status_gate": 0,
        "drop_identical": 0,
        "drop_think_parity": 0,
        "drop_len_ratio": 0,
    }
    for i, tr in enumerate(traces):
        prompt = str(tr.get("prompt") or "")
        draft = str(tr.get("draft_with_defect") if tr.get("draft_with_defect") is not None else (tr.get("draft") or "")).strip()
        critique = str(tr.get("deterministic_critique") if tr.get("deterministic_critique") is not None else (tr.get("critique") or "")).strip()
        revised = str(tr.get("revised_pass") if tr.get("revised_pass") is not None else (tr.get("revised") or "")).strip()

        if not prompt.strip() or not draft or not critique or not revised:
            stats["drop_missing_field"] += 1
            continue
        if ("draft_ok" in tr and bool(tr["draft_ok"])) or ("revised_ok" in tr and not bool(tr["revised_ok"])):
            stats["drop_status_gate"] += 1
            continue
        if draft == revised:
            stats["drop_identical"] += 1
            continue
        if require_think_parity and _has_think(draft) != _has_think(revised):
            stats["drop_think_parity"] += 1
            continue
        if _len_ratio_diff(draft, revised) > float(max_len_ratio_diff):
            stats["drop_len_ratio"] += 1
            continue

        out_prompt = prompt if prompt.endswith("\n") else prompt + "\n"
        if mode == "prompt_append":
            out_prompt = f"{out_prompt}<ev> critique {critique}\n"

        fam = str(tr.get("family") or tr.get("category") or tr.get("defect_kind") or "critique_revision")
        pair: Dict[str, Any] = {
            "id": str(tr.get("id") or f"cr_dpo_{i:05d}"),
            "source": str(tr.get("source") or default_source),
            "dpo_family": fam,
            "category": fam,
            "prompt": out_prompt,
            "chosen": revised if revised.endswith("\n") else revised + "\n",
            "rejected": draft if draft.endswith("\n") else draft + "\n",
            "critique": critique,
            "defect_kind": str(tr.get("defect_kind") or fam),
            "mining_mode": mode,
        }
        if "seed" in tr:
            pair["seed"] = int(tr["seed"])
        if "actors" in tr:
            pair["actors"] = list(tr["actors"])
        if "lang" in tr:
            pair["lang"] = str(tr["lang"])
        mined.append(pair)
        stats["kept"] += 1

    return mined, stats
