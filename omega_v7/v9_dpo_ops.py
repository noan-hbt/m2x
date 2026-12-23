"""M2X OMEGA v9 Pillar 7 — Standalone Anti-Saturation Preference Optimization Ops.

Implements length-normalized preference objectives (`dpo`, `rpo`, `ipo`, `simpo`, `cdpo`),
margin-based hard-negative sample weighting, and KL/accuracy early-stopping for
`omega_v7/train_omega_v7.py::run_phase_dpo`.

Zero hard dependency on PyTorch: pure-Python math works on CPU/CI without `torch`,
and tensor inputs automatically dispatch to vectorized PyTorch ops during GPU training.

Integration hook for `train_omega_v7.py::run_phase_dpo` (~10 lines):
-------------------------------------------------------------------
    from omega_v7.v9_dpo_ops import (
        PrefEarlyStopMonitor,
        compute_dpo_sample_weight,
        compute_pref_loss_v9,
    )

    monitor = PrefEarlyStopMonitor(
        stop_val_acc=args.dpo_stop_acc,      # default 0.88
        stop_train_acc=args.dpo_stop_train_acc,  # default 0.90
        stop_kl=args.dpo_stop_kl,            # default 0.06
        max_steps=args.dpo_max_steps,        # default 150
    )
    # Inside microbatch loop (replace lines 5157-5173):
    vec_losses, metrics = compute_pref_loss_v9(
        pi_c_sum, pi_r_sum, rc_t, rr_t,
        counts[:half], counts[half:],
        mode=args.dpo_loss,                  # "rpo" | "dpo" | "ipo" | "simpo" | "cdpo"
        beta=beta_val,                       # default 0.10
        len_norm_alpha=args.dpo_len_norm_alpha,  # default 1.0
        nll_alpha=args.dpo_nll_alpha,        # None -> 0.5 for rpo, 0.0 otherwise
        label_smoothing=args.dpo_label_smoothing,  # default 0.1
        simpo_beta=args.simpo_beta,          # default 2.0
        simpo_gamma=args.simpo_gamma,        # default 0.5
        sample_weights=w_t,                  # optional tensor from compute_dpo_sample_weight
    )
    # Every log_every opt steps (after evaluating held-out 10% val slice):
    decision = monitor.update(
        opt_steps,
        train_loss=recent_loss, train_pref_acc=recent_acc,
        abs_kl_est=recent_kl, val_loss=val_loss,
        val_pref_acc=val_acc, val_kl=val_kl,
        mean_margin=recent_margin, chosen_kl=recent_chosen_kl,
    )
    if decision["save_best"]:
        raw.save_pretrained(str(out_dir / "best"))
    if decision["should_stop"]:
        break
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - CPU CI without torch
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

VALID_PREF_MODES = ("dpo", "rpo", "ipo", "simpo", "cdpo")


def _softplus(x: float) -> float:
    """Numerically stable log(1 + exp(x))."""
    if x >= 0.0:
        return x + math.log1p(math.exp(-x))
    return math.log1p(math.exp(x))


def _is_tensor(x: Any) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


def _resolve_nll_alpha(mode: str, nll_alpha: Optional[float]) -> float:
    if nll_alpha is not None:
        return float(nll_alpha)
    return 0.5 if mode == "rpo" else 0.0


def pure_pref_loss_v9(
    pi_c_sum: float,
    pi_r_sum: float,
    ref_c_sum: float,
    ref_r_sum: float,
    n_c: float,
    n_r: float,
    *,
    mode: str = "rpo",
    beta: float = 0.10,
    len_norm_alpha: float = 1.0,
    nll_alpha: Optional[float] = None,
    label_smoothing: float = 0.10,
    simpo_beta: float = 2.0,
    simpo_gamma: float = 0.50,
    sample_weight: float = 1.0,
) -> Dict[str, float]:
    """Exact scalar reference implementation for all v9 preference losses."""
    mode_l = str(mode).lower().strip()
    if mode_l not in VALID_PREF_MODES:
        raise ValueError(f"Unsupported mode={mode!r}; expected one of {VALID_PREF_MODES}")

    beta_f = max(1e-6, float(beta))
    alpha_len = float(len_norm_alpha)
    eff_nll_alpha = _resolve_nll_alpha(mode_l, nll_alpha)
    nc = max(1.0, float(n_c))
    nr = max(1.0, float(n_r))

    c_tok_delta = (float(pi_c_sum) - float(ref_c_sum)) / nc
    r_tok_delta = (float(pi_r_sum) - float(ref_r_sum)) / nr

    dc = (float(pi_c_sum) - float(ref_c_sum)) / (nc ** alpha_len)
    dr = (float(pi_r_sum) - float(ref_r_sum)) / (nr ** alpha_len)
    diff = dc - dr

    raw_nll = -float(pi_c_sum) / nc
    nll_term = eff_nll_alpha * raw_nll

    if mode_l == "dpo":
        margin = beta_f * diff
        pref_loss = _softplus(-margin)
        pref_acc = 1.0 if margin > 0.0 else 0.0
    elif mode_l == "rpo":
        margin = beta_f * diff
        pref_loss = _softplus(-margin)
        pref_acc = 1.0 if margin > 0.0 else 0.0
    elif mode_l == "cdpo":
        eps = min(0.499, max(0.0, float(label_smoothing)))
        margin = beta_f * diff
        pref_loss = (1.0 - eps) * _softplus(-margin) + eps * _softplus(margin)
        pref_acc = 1.0 if margin > 0.0 else 0.0
    elif mode_l == "ipo":
        target = 1.0 / (2.0 * beta_f)
        margin = diff
        pref_loss = (diff - target) ** 2
        pref_acc = 1.0 if diff > 0.0 else 0.0
    else:  # simpo
        c_mean = float(pi_c_sum) / nc
        r_mean = float(pi_r_sum) / nr
        margin = float(simpo_beta) * (c_mean - r_mean) - float(simpo_gamma)
        pref_loss = _softplus(-margin)
        pref_acc = 1.0 if c_mean > r_mean else 0.0

    # Per-token quadratic KL proxy (scale-invariant across len_norm_alpha values)
    abs_kl_est = 0.5 * (c_tok_delta * c_tok_delta + r_tok_delta * r_tok_delta)
    if mode_l == "simpo":
        # No reference model in pure SimPO; report 0.0 unless caller supplies ref logps
        if float(ref_c_sum) == 0.0 and float(ref_r_sum) == 0.0:
            abs_kl_est = 0.0
            c_tok_delta = 0.0

    unweighted_loss = pref_loss + nll_term
    w = float(sample_weight)
    return {
        "loss": w * unweighted_loss,
        "unweighted_loss": unweighted_loss,
        "pref_loss": pref_loss,
        "nll_loss": raw_nll,
        "nll_term": nll_term,
        "margin": margin,
        "delta_c": dc,
        "delta_r": dr,
        "pref_acc": pref_acc,
        "abs_kl_est": abs_kl_est,
        "chosen_kl": c_tok_delta,
    }


def compute_pref_loss_v9(
    pi_c_sum: Any,
    pi_r_sum: Any,
    ref_c_sum: Any,
    ref_r_sum: Any,
    n_c: Any,
    n_r: Any,
    *,
    mode: str = "rpo",
    beta: float = 0.10,
    len_norm_alpha: float = 1.0,
    nll_alpha: Optional[float] = None,
    label_smoothing: float = 0.10,
    simpo_beta: float = 2.0,
    simpo_gamma: float = 0.50,
    sample_weights: Any = None,
) -> Tuple[Any, Dict[str, float]]:
    """Compute vectorized v9 preference loss for PyTorch tensors OR Python scalars/sequences.

    Returns:
        `(vec_losses, metrics_dict)` where `vec_losses` is a 1-D tensor (for torch inputs)
        or a `List[float]` (for pure-Python inputs), and `metrics_dict` holds detached
        batch means for logging & `PrefEarlyStopMonitor`.
    """
    mode_l = str(mode).lower().strip()
    if mode_l not in VALID_PREF_MODES:
        raise ValueError(f"Unsupported mode={mode!r}; expected one of {VALID_PREF_MODES}")

    beta_f = max(1e-6, float(beta))
    alpha_len = float(len_norm_alpha)
    eff_nll_alpha = _resolve_nll_alpha(mode_l, nll_alpha)

    if _is_tensor(pi_c_sum):
        nc = n_c.to(dtype=pi_c_sum.dtype, device=pi_c_sum.device).clamp(min=1.0)
        nr = n_r.to(dtype=pi_r_sum.dtype, device=pi_r_sum.device).clamp(min=1.0)
        rc = ref_c_sum.to(dtype=pi_c_sum.dtype, device=pi_c_sum.device)
        rr = ref_r_sum.to(dtype=pi_r_sum.dtype, device=pi_r_sum.device)

        c_tok_delta = (pi_c_sum - rc) / nc
        r_tok_delta = (pi_r_sum - rr) / nr
        dc = (pi_c_sum - rc) / torch.pow(nc, alpha_len)
        dr = (pi_r_sum - rr) / torch.pow(nr, alpha_len)
        diff = dc - dr
        raw_nll = -pi_c_sum / nc
        nll_term = eff_nll_alpha * raw_nll

        if mode_l in ("dpo", "rpo"):
            margin = beta_f * diff
            pref_loss = -F.logsigmoid(margin)
            pref_acc = (margin.detach() > 0.0).float()
        elif mode_l == "cdpo":
            eps = min(0.499, max(0.0, float(label_smoothing)))
            margin = beta_f * diff
            pref_loss = -(1.0 - eps) * F.logsigmoid(margin) - eps * F.logsigmoid(-margin)
            pref_acc = (margin.detach() > 0.0).float()
        elif mode_l == "ipo":
            target = 1.0 / (2.0 * beta_f)
            margin = diff
            pref_loss = (diff - target).pow(2)
            pref_acc = (diff.detach() > 0.0).float()
        else:  # simpo
            c_mean = pi_c_sum / nc
            r_mean = pi_r_sum / nr
            margin = float(simpo_beta) * (c_mean - r_mean) - float(simpo_gamma)
            pref_loss = -F.logsigmoid(margin)
            pref_acc = (c_mean.detach() > r_mean.detach()).float()

        abs_kl_vec = 0.5 * (c_tok_delta.detach().pow(2) + r_tok_delta.detach().pow(2))
        chosen_kl_vec = c_tok_delta.detach()
        if mode_l == "simpo" and bool((rc == 0).all().item()) and bool((rr == 0).all().item()):
            abs_kl_vec = torch.zeros_like(abs_kl_vec)
            chosen_kl_vec = torch.zeros_like(chosen_kl_vec)

        vec_losses = pref_loss + nll_term
        if sample_weights is not None:
            w = sample_weights.to(dtype=vec_losses.dtype, device=vec_losses.device)
            vec_losses = vec_losses * w

        metrics = {
            "loss": float(vec_losses.detach().mean().item()),
            "pref_loss": float(pref_loss.detach().mean().item()),
            "nll_loss": float(raw_nll.detach().mean().item()),
            "margin": float(margin.detach().mean().item()),
            "delta_c": float(dc.detach().mean().item()),
            "delta_r": float(dr.detach().mean().item()),
            "pref_acc": float(pref_acc.mean().item()),
            "abs_kl_est": float(abs_kl_vec.mean().item()),
            "chosen_kl": float(chosen_kl_vec.mean().item()),
        }
        return vec_losses, metrics

    # Pure-Python scalar or sequence path
    is_scalar = isinstance(pi_c_sum, (int, float))
    if is_scalar:
        seq_c = [float(pi_c_sum)]
        seq_r = [float(pi_r_sum)]
        seq_rc = [float(ref_c_sum)]
        seq_rr = [float(ref_r_sum)]
        seq_nc = [float(n_c)]
        seq_nr = [float(n_r)]
        seq_w = [1.0 if sample_weights is None else float(sample_weights)]
    else:
        seq_c = [float(x) for x in pi_c_sum]
        seq_r = [float(x) for x in pi_r_sum]
        seq_rc = [float(x) for x in ref_c_sum]
        seq_rr = [float(x) for x in ref_r_sum]
        seq_nc = [float(x) for x in n_c]
        seq_nr = [float(x) for x in n_r]
        if sample_weights is None:
            seq_w = [1.0] * len(seq_c)
        else:
            seq_w = [float(x) for x in sample_weights]
        if not (len(seq_c) == len(seq_r) == len(seq_rc) == len(seq_rr) == len(seq_nc) == len(seq_nr) == len(seq_w)):
            raise ValueError("All sequence arguments to compute_pref_loss_v9 must have equal length")

    rows = [
        pure_pref_loss_v9(
            c, r, rc, rr, nc, nr,
            mode=mode_l,
            beta=beta_f,
            len_norm_alpha=alpha_len,
            nll_alpha=eff_nll_alpha,
            label_smoothing=label_smoothing,
            simpo_beta=simpo_beta,
            simpo_gamma=simpo_gamma,
            sample_weight=w,
        )
        for c, r, rc, rr, nc, nr, w in zip(seq_c, seq_r, seq_rc, seq_rr, seq_nc, seq_nr, seq_w)
    ]
    n = float(max(1, len(rows)))
    metrics = {
        k: sum(row[k] for row in rows) / n
        for k in ("loss", "pref_loss", "nll_loss", "margin", "delta_c", "delta_r", "pref_acc", "abs_kl_est", "chosen_kl")
    }
    return [row["loss"] for row in rows], metrics


def compute_dpo_sample_weight(
    ref_margin: float,
    *,
    center: float = 0.5,
    temp: float = 1.0,
    min_weight: float = 0.2,
    max_weight: float = 2.0,
) -> float:
    """Smoothly down-weight trivially easy / saturated pairs and up-weight hard boundary pairs.

    Formula: `clamp(2.0 / (1.0 + exp((ref_margin - center) / temp)), min_weight, max_weight)`.
      - At `ref_margin == center` (`0.5`): weight = `1.00`
      - Hard mistakes (`ref_margin < 0.0`): weight rises toward `max_weight` (`2.0`)
      - Trivially easy saturated pairs (`ref_margin >= 3.0`): weight decays to `min_weight` (`0.2`)
    """
    z = (float(ref_margin) - float(center)) / max(1e-6, float(temp))
    if z >= 50.0:
        raw = 0.0
    elif z <= -50.0:
        raw = 2.0
    else:
        raw = 2.0 / (1.0 + math.exp(z))
    return min(float(max_weight), max(float(min_weight), raw))


def compute_dpo_sample_weights_batch(
    ref_margins: Sequence[float],
    *,
    center: float = 0.5,
    temp: float = 1.0,
    min_weight: float = 0.2,
    max_weight: float = 2.0,
) -> List[float]:
    return [
        compute_dpo_sample_weight(m, center=center, temp=temp, min_weight=min_weight, max_weight=max_weight)
        for m in ref_margins
    ]


@dataclass
class PrefEarlyStopMonitor:
    """Tracks KL/margin/accuracy dynamics and triggers anti-saturation early stopping.

    Stops training once ANY gate fires (at `step >= min_steps`):
      - `val_pref_acc >= stop_val_acc` (default 0.88)
      - `train_pref_acc >= stop_train_acc` (default 0.90)
      - `eff_kl >= stop_kl` (default 0.06, where `eff_kl = val_kl` if provided else `abs_kl_est`)
      - `step >= max_steps` (default 150)

    Tracks `best_val_loss` ONLY for checkpoints strictly within the KL budget (`eff_kl <= stop_kl`).
    """

    stop_val_acc: float = 0.88
    stop_train_acc: float = 0.90
    stop_kl: float = 0.06
    max_steps: int = 150
    min_steps: int = 1
    best_val_loss: float = math.inf
    best_step: int = -1
    best_metrics: Dict[str, Any] = field(default_factory=dict)
    stopped: bool = False
    stop_reason: Optional[str] = None
    history: List[Dict[str, Any]] = field(default_factory=list)

    def update(
        self,
        step: int,
        *,
        train_loss: float,
        train_pref_acc: float,
        abs_kl_est: float,
        val_loss: Optional[float] = None,
        val_pref_acc: Optional[float] = None,
        val_kl: Optional[float] = None,
        mean_margin: Optional[float] = None,
        chosen_kl: Optional[float] = None,
    ) -> Dict[str, Any]:
        eff_kl = float(val_kl) if val_kl is not None else float(abs_kl_est)
        eff_loss = float(val_loss) if val_loss is not None else float(train_loss)

        save_best = False
        within_kl = eff_kl <= self.stop_kl
        if within_kl and eff_loss < self.best_val_loss:
            self.best_val_loss = eff_loss
            self.best_step = int(step)
            save_best = True

        reason: Optional[str] = None
        if int(step) >= self.min_steps and not self.stopped:
            if val_pref_acc is not None and float(val_pref_acc) >= self.stop_val_acc:
                reason = "val_pref_acc_cap"
            elif float(train_pref_acc) >= self.stop_train_acc:
                reason = "train_pref_acc_cap"
            elif eff_kl >= self.stop_kl:
                reason = "kl_budget_exceeded"
            elif int(step) >= self.max_steps:
                reason = "max_steps_reached"

        if reason is not None:
            self.stopped = True
            self.stop_reason = reason

        entry: Dict[str, Any] = {
            "step": int(step),
            "train_loss": round(float(train_loss), 6),
            "train_pref_acc": round(float(train_pref_acc), 4),
            "abs_kl_est": round(float(abs_kl_est), 6),
            "eff_kl": round(eff_kl, 6),
            "val_loss": None if val_loss is None else round(float(val_loss), 6),
            "val_pref_acc": None if val_pref_acc is None else round(float(val_pref_acc), 4),
            "val_kl": None if val_kl is None else round(float(val_kl), 6),
            "mean_margin": None if mean_margin is None else round(float(mean_margin), 6),
            "chosen_kl": None if chosen_kl is None else round(float(chosen_kl), 6),
            "within_kl": within_kl,
            "save_best": save_best,
            "should_stop": self.stopped,
            "stop_reason": self.stop_reason,
        }
        if save_best:
            self.best_metrics = dict(entry)
        self.history.append(entry)
        return entry

    def summary(self) -> Dict[str, Any]:
        return {
            "stop_val_acc": self.stop_val_acc,
            "stop_train_acc": self.stop_train_acc,
            "stop_kl": self.stop_kl,
            "max_steps": self.max_steps,
            "stopped": self.stopped,
            "stop_reason": self.stop_reason,
            "best_step": self.best_step,
            "best_val_loss": None if math.isinf(self.best_val_loss) else round(self.best_val_loss, 6),
            "best_metrics": self.best_metrics,
            "n_checks": len(self.history),
        }


# =============================================================================
# Shared Pair Hygiene & Length-Balance Gates (used by audit script + tests)
# =============================================================================

def has_think_block(text: str) -> bool:
    return "<think>" in (text or "")


def pair_len_ratio_diff(chosen: str, rejected: str) -> float:
    lc = len((chosen or "").strip())
    lr = len((rejected or "").strip())
    denom = max(1, lc, lr)
    return abs(lc - lr) / float(denom)


def audit_pair_hygiene(
    chosen: str,
    rejected: str,
    *,
    max_len_ratio_diff: float = 0.35,
    require_think_parity: bool = True,
) -> Tuple[bool, Optional[str]]:
    cs = (chosen or "").strip()
    rs = (rejected or "").strip()
    if not cs or not rs:
        return False, "empty_completion"
    if cs == rs:
        return False, "identical_pair"
    if require_think_parity and has_think_block(cs) != has_think_block(rs):
        return False, "think_parity_mismatch"
    if pair_len_ratio_diff(cs, rs) > max_len_ratio_diff:
        return False, "length_ratio_exceeded"
    return True, None


def compute_pair_group_stats(pairs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(pairs)
    if n == 0:
        return {
            "count": 0,
            "c_mean_len": 0.0,
            "r_mean_len": 0.0,
            "c_longer_frac": 0.0,
            "r_longer_frac": 0.0,
            "len_ratio_diff_max": 0.0,
            "len_ratio_diff_mean": 0.0,
            "think_parity_frac": 1.0,
            "c_has_think_frac": 0.0,
            "r_has_think_frac": 0.0,
        }
    c_lens: List[int] = []
    r_lens: List[int] = []
    ratios: List[float] = []
    c_long = 0
    r_long = 0
    t_match = 0
    c_think = 0
    r_think = 0
    for p in pairs:
        cs = str(p.get("chosen", "")).strip()
        rs = str(p.get("rejected", "")).strip()
        lc, lr = len(cs), len(rs)
        c_lens.append(lc)
        r_lens.append(lr)
        ratios.append(abs(lc - lr) / float(max(1, lc, lr)))
        if lc > lr:
            c_long += 1
        elif lr > lc:
            r_long += 1
        hc, hr = has_think_block(cs), has_think_block(rs)
        if hc:
            c_think += 1
        if hr:
            r_think += 1
        if hc == hr:
            t_match += 1
    return {
        "count": n,
        "c_mean_len": round(sum(c_lens) / float(n), 2),
        "r_mean_len": round(sum(r_lens) / float(n), 2),
        "c_longer_frac": round(c_long / float(n), 4),
        "r_longer_frac": round(r_long / float(n), 4),
        "len_ratio_diff_max": round(max(ratios), 4),
        "len_ratio_diff_mean": round(sum(ratios) / float(n), 4),
        "think_parity_frac": round(t_match / float(n), 4),
        "c_has_think_frac": round(c_think / float(n), 4),
        "r_has_think_frac": round(r_think / float(n), 4),
    }


def balance_c_longer_pairs(
    pairs: Sequence[Dict[str, Any]],
    *,
    target_tol: float = 0.12,
    seed: int = 202609,
    min_keep: int = 20,
) -> List[Dict[str, Any]]:
    """Subsample majority length side so `|c_longer_frac - 0.5| <= target_tol` when feasible.

    Note: `equal`-length pairs remain untouched; only the excess of `c_longer` over
    `r_longer` (or vice versa) is deterministically trimmed so:
      `c_long / (c_long + r_long + eq)` lies inside `[0.5 - target_tol, 0.5 + target_tol]`
    Wait: strictly, we enforce `|c_long / total - 0.5| <= target_tol` AND
    `|r_long / total - 0.5| <= target_tol` where possible (when the minority side is non-empty).
    """
    rng = random.Random(seed)
    c_longer: List[Dict[str, Any]] = []
    r_longer: List[Dict[str, Any]] = []
    equal: List[Dict[str, Any]] = []
    for p in pairs:
        lc = len(str(p.get("chosen", "")).strip())
        lr = len(str(p.get("rejected", "")).strip())
        if lc > lr:
            c_longer.append(p)
        elif lr > lc:
            r_longer.append(p)
        else:
            equal.append(p)

    n_eq = len(equal)
    total = len(c_longer) + len(r_longer) + n_eq
    if total == 0:
        return []

    def _within(nc: int, nr: int) -> bool:
        tot = nc + nr + n_eq
        if tot == 0:
            return True
        return abs(nc / float(tot) - 0.5) <= target_tol

    if _within(len(c_longer), len(r_longer)):
        out = list(c_longer) + list(r_longer) + list(equal)
        rng.shuffle(out)
        return out

    # Trim majority side toward balance: solve nc / (nc + nr + eq) <= 0.5 + tol
    p_hi = 0.5 + target_tol
    p_lo = 0.5 - target_tol
    rng.shuffle(c_longer)
    rng.shuffle(r_longer)
    if len(c_longer) > len(r_longer):
        # max allowed nc such that nc <= p_hi * (nc + nr + eq) -> nc <= (p_hi/(1-p_hi))*(nr+eq)
        max_nc = int(math.floor((p_hi / max(1e-6, 1.0 - p_hi)) * (len(r_longer) + n_eq)))
        if max_nc < min_keep and (len(r_longer) + n_eq) == 0:
            return []
        c_longer = c_longer[: max(0, max_nc)]
    else:
        # Also prevent c_longer fraction from dropping below p_lo if r_longer dominates
        # nc / (nc + nr + eq) >= p_lo -> nr <= nc*(1/p_lo - 1) - eq
        max_nr = int(math.floor(len(c_longer) * ((1.0 / max(1e-6, p_lo)) - 1.0) - n_eq))
        if max_nr < 0:
            return []
        r_longer = r_longer[: max(0, max_nr)]

    out = list(c_longer) + list(r_longer) + list(equal)
    if len(out) < min_keep:
        return []
    rng.shuffle(out)
    return out
