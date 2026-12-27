"""M2X OMEGA v10 Pillar 8 — Frontier Post-Training Algorithm Library.

Drop-in, numerically stable (fp32-accumulated, bf16/fp16-safe) PyTorch + pure-Python
library implementing 6 frontier post-training innovations ready to wire into
`omega_v7/train_omega_v7.py` for v10 without modifying shared core files:

  1. CTCL (`compute_counterfactual_twin_loss`):
     Joint Twin-A / Twin-B cross-contrastive preference loss (`chosen_A vs chosen_B`
     under `x_A` and `x_B`, plus context-discrimination `A|x_A vs A|x_B` and SFT anchor)
     that destroys unconditional length/style shortcut memorization.

  2. RHO-1 / Causal-Token Selective Weighting (`compute_causal_token_weights`):
     Combines M2X DSL structural priors (branch tokens, numbers/coords, entity/item IDs,
     action verbs, grounding cues vs boilerplate) with detached RHO-1 excess-loss
     weighting `max(0, nll_pi - nll_ref)` and water-filling normalization (`mean == 1.0`).

  3. DAPO / GSPO Online RL Objective (`compute_dapo_gspo_loss` + `TokenBudgetMicroBatcher`):
     Asymmetric Clip-Higher (`eps_low=0.20, eps_high=0.28`), dynamic zero-variance group
     filtering (safe when all groups are constant), sequence-level GSPO importance ratio
     clipping (plus `dapo` and `hybrid` modes), calibrated entropy floor regularizer,
     Schulman k3 KL penalty, and OOM-proof padded token-budget micro-batching.

  4. Rust-Exact Multi-Turn Process Reward Shaper (`score_rust_turn_prm`):
     Bounded `[-1.0, +1.0]` per-turn reward for AST validity, task-aligned progress delta,
     Unicode/homoglyph-hardened grounded `<say>` truth, sterile oscillation / repeat
     rejection, inventory conservation (incl. double-give ledger), and optional real Rust
     `sim/m2x.World` execution via `execute_and_score_rust_turn`.

  5. TIES-Merge + DARE-SLERP Spectral Merging (`ties_dare_merge_state_dicts`):
     Full-rank delta-space specialist merging (ORPO + RL + World-Model) with DARE
     drop-and-rescale, TIES trim/elect-sign (exact permutation-invariant tie-breaking)
     + disjoint mean (divides by agreeing weight sum, never N_total), tangent-space
     geodesic multi-specialist SLERP with norm preservation & small-angle/antipodal
     fallbacks, optional 2D spectral energy preservation, and int/bool buffer safety.

  6. STaR / ReST^EM On-Policy Self-Correction Filter (`build_rest_em_self_correction_pairs`):
     5-gate verifier (zero-leak DecontaminationIndex + AST + optional Rust World +
     PRM gain/0-crit + anti-padding/dedup) turning failed rollouts + Rust fault
     diagnostics into verified self-repair SFT and same-state DPO/CTCL pairs.

Seed bands assigned to Pillar 8:
  - SFT: `1580000..1589999`
  - RL:  `710000..714999`
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import subprocess
import sys
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import numpy as np  # type: ignore[import-not-found]
    HAS_NUMPY = True
except ImportError:  # pragma: no cover - sim/.venv without numpy
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

try:
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]
    HAS_TORCH = True
except ImportError:  # pragma: no cover - CPU CI without torch
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

from omega_v7.decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    RESERVED_SEED_RANGES,
    SAFE_TRAIN_PLAYERS,
    find_reserved_player_names,
    find_reserved_seeds_in_text,
    is_reserved_seed,
    is_valid_train_seed,
)

# Optional DSL & Rust sim imports (graceful when run outside sim/.venv)
try:
    import parse as _dsl_parse  # noqa: E402
except ImportError:  # pragma: no cover
    _dsl_parse = None  # type: ignore[assignment]

try:
    from omega_v7.rollout_dr_grpo import (  # noqa: E402
        SMELT_OUTPUT_MAP,
        _FAULT_CAUSES,
        _MIN_TIER_FOR_BLOCK,
        _PICKAXE_TIER,
        _ast_action_signature,
    )
except ImportError:  # pragma: no cover
    SMELT_OUTPUT_MAP = {
        "raw_iron": "iron_ingot",
        "raw_gold": "gold_ingot",
        "raw_copper": "copper_ingot",
        "cobblestone": "stone",
        "sand": "glass",
    }
    _FAULT_CAUSES = frozenset({"missing_items", "tool_too_weak", "unreachable", "blocked", "interrupted"})
    _MIN_TIER_FOR_BLOCK = {"iron_ore": 2, "deepslate_iron_ore": 2, "gold_ore": 3, "diamond_ore": 3, "stone": 1, "cobblestone": 1}
    _PICKAXE_TIER = {"wooden_pickaxe": 1, "stone_pickaxe": 2, "iron_pickaxe": 3, "diamond_pickaxe": 4, "netherite_pickaxe": 5}

    def _ast_action_signature(ast_list: Sequence[Dict[str, Any]]) -> Tuple[str, str]:
        for seg in ast_list:
            if seg.get("seg") != "act":
                continue
            stmt = seg.get("stmt") or {}
            verb = str(stmt.get("verb") or stmt.get("op") or "")
            args = stmt.get("args") or {}
            tgt = args.get("item") or args.get("input") or args.get("block") or {}
            name = tgt.get("name") if isinstance(tgt, dict) else str(tgt)
            sig = f"{verb}:{name}"
            return sig, sig
        return "", ""


# ---------------------------------------------------------------------------
# Constants, Seed Guards & Unified Config
# ---------------------------------------------------------------------------

P8_SFT_SEED_RANGE: Tuple[int, int] = (1580000, 1589999)
P8_RL_SEED_RANGE: Tuple[int, int] = (710000, 714999)
_RESERVED_PLAYERS_LOWER: frozenset[str] = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)
_SAFE_PLAYERS_LOWER: frozenset[str] = frozenset(n.lower() for n in SAFE_TRAIN_PLAYERS)


@dataclass(frozen=True)
class V10AlgoConfig:
    """Unified drop-in v10 hyperparameter bundle for `train_omega_v7.py`."""

    # 1. CTCL
    ctcl_beta: float = 0.10
    ctcl_gamma: float = 0.0
    ctcl_len_norm_alpha: float = 1.0
    ctcl_lambda_cross: float = 1.0
    ctcl_lambda_ctx: float = 0.25
    ctcl_lambda_sft: float = 0.20
    ctcl_margin_clamp: float = 12.0
    ctcl_logp_min: float = -30.0
    # 2. RHO-1 causal weighting
    rho1_alpha: float = 1.0
    rho1_w_min: float = 0.15
    rho1_w_max: float = 4.0
    rho1_excess_cap: float = 10.0
    # 3. DAPO / GSPO
    dapo_eps_low: float = 0.20
    dapo_eps_high: float = 0.28
    dapo_ratio_mode: str = "gspo"
    dapo_beta_kl: float = 0.02
    dapo_entropy_floor: float = 0.25  # calibrated for structured DSL (nats)
    dapo_lambda_ent: float = 0.01
    dapo_log_ratio_clip: float = 10.0
    dapo_kl_clamp: float = 5.0
    dapo_min_spread: float = 1e-6
    dapo_min_var: float = 1e-12
    dapo_l_fix: int = 288
    max_tokens_per_chunk: int = 8192
    # 4. PRM
    prm_verbose_char_budget: int = 360
    # 5. TIES-DARE-SLERP
    merge_mode: str = "ties_dare_slerp"
    merge_density: float = 0.50
    merge_dare_density: float = 0.80
    merge_slerp_alpha: float = 0.50
    merge_scale: float = 1.0
    merge_tie_break: str = "zero"
    merge_norm_mode: str = "linear"
    merge_spectral_preserve: bool = True
    # 6. ReST^EM
    rest_em_min_score_gain: float = 0.40
    rest_em_min_repair_score: float = 0.25
    rest_em_max_len_ratio: float = 2.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _is_torch_tensor(x: Any) -> bool:
    return HAS_TORCH and isinstance(x, torch.Tensor)


def _softplus_f(x: float) -> float:
    """Overflow-safe scalar softplus: log(1 + exp(x))."""
    if x >= 0.0:
        return x + math.log1p(math.exp(-x))
    return math.log1p(math.exp(x))


def _tanh_soft_clamp_f(x: float, limit: float) -> float:
    if limit <= 0.0:
        return x
    return limit * math.tanh(x / limit)


def _pad_to_mult(n: int, mult: int) -> int:
    m = max(1, int(mult))
    return ((int(n) + m - 1) // m) * m


def assert_p8_seed_and_players(
    seed: int,
    *,
    player: Optional[str] = None,
    text: str = "",
    split: str = "any",
    enforce_p8_band: bool = False,
) -> None:
    """Strictly verify zero benchmark leakage against all 58 reserved players & 8 seed ranges."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"Seed must be int, got {type(seed).__name__}: {seed!r}")
    if is_reserved_seed(seed):
        raise ValueError(f"ZERO-LEAK VIOLATION: seed {seed} in RESERVED_SEED_RANGES {RESERVED_SEED_RANGES}")
    if enforce_p8_band:
        if split == "sft" and not (P8_SFT_SEED_RANGE[0] <= seed <= P8_SFT_SEED_RANGE[1]):
            raise ValueError(f"Seed {seed} outside Pillar 8 SFT band {P8_SFT_SEED_RANGE}")
        if split == "rl" and not (P8_RL_SEED_RANGE[0] <= seed <= P8_RL_SEED_RANGE[1]):
            raise ValueError(f"Seed {seed} outside Pillar 8 RL band {P8_RL_SEED_RANGE}")
        if split == "any" and not (
            P8_SFT_SEED_RANGE[0] <= seed <= P8_SFT_SEED_RANGE[1]
            or P8_RL_SEED_RANGE[0] <= seed <= P8_RL_SEED_RANGE[1]
        ):
            raise ValueError(f"Seed {seed} outside Pillar 8 bands {P8_SFT_SEED_RANGE} / {P8_RL_SEED_RANGE}")
    elif split in ("sft", "rl") and not is_valid_train_seed(seed, split=split):
        raise ValueError(f"Seed {seed} outside authorized train split={split!r}")
    if player and player.strip().lower() in _RESERVED_PLAYERS_LOWER:
        raise ValueError(f"ZERO-LEAK VIOLATION: reserved player name {player!r}")
    if text:
        bad_names = find_reserved_player_names(text)
        if bad_names:
            raise ValueError(f"ZERO-LEAK VIOLATION: reserved player(s) {bad_names} found in text")
        bad_seeds = find_reserved_seeds_in_text(text)
        if bad_seeds:
            raise ValueError(f"ZERO-LEAK VIOLATION: reserved seed(s) {bad_seeds} found in text")


# =============================================================================
# 1. CTCL — Counterfactual Twin Cross-Contrastive Preference Loss
# =============================================================================


def _agg_lps_pure(
    lps: Union[float, Sequence[float]],
    mask: Optional[Sequence[float]],
    *,
    len_norm_alpha: float,
    logp_min: float,
    logp_max: float,
) -> Tuple[float, float, float]:
    """Return `(norm_score, mean_lp, active_count)` for scalar or 1D sequence."""
    if isinstance(lps, (int, float)) and not isinstance(lps, bool):
        val = float(lps)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite logprob scalar: {val!r}")
        c = max(logp_min, min(logp_max, val))
        return c, c, 1.0
    seq = list(lps)
    if not seq:
        return 0.0, 0.0, 0.0
    if mask is None:
        m_seq = [1.0] * len(seq)
    else:
        m_seq = list(mask)
        if len(m_seq) != len(seq):
            raise ValueError(f"Mask len {len(m_seq)} != lp len {len(seq)}")
    s = 0.0
    cnt = 0.0
    for v, m in zip(seq, m_seq):
        mv = float(m)
        if mv <= 0.0:
            continue
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite active logprob: {fv!r}")
        s += max(logp_min, min(logp_max, fv)) * mv
        cnt += mv
    if cnt <= 0.0:
        return 0.0, 0.0, 0.0
    norm = s / (cnt ** float(len_norm_alpha))
    mean_lp = s / cnt
    return norm, mean_lp, cnt


def pure_counterfactual_twin_loss(
    pi_aa: Union[float, Sequence[float]],
    pi_ab: Union[float, Sequence[float]],
    pi_bb: Union[float, Sequence[float]],
    pi_ba: Union[float, Sequence[float]],
    *,
    ref_aa: Optional[float] = None,
    ref_ab: Optional[float] = None,
    ref_bb: Optional[float] = None,
    ref_ba: Optional[float] = None,
    mask_a: Optional[Sequence[float]] = None,
    mask_b: Optional[Sequence[float]] = None,
    beta: float = 0.10,
    gamma: float = 0.0,
    len_norm_alpha: float = 1.0,
    lambda_cross: float = 1.0,
    lambda_ctx: float = 0.25,
    lambda_sft: float = 0.20,
    margin_clamp: float = 12.0,
    use_tanh_clamp: bool = True,
    logp_min: float = -30.0,
    logp_max: float = 0.0,
    label_smoothing: float = 0.0,
    sample_weight: float = 1.0,
) -> Dict[str, float]:
    """Exact fp64 scalar reference for CTCL on one counterfactual twin pair `(x_A, y_A) <-> (x_B, y_B)`.

    Notation:
      - `aa` = log pi(y_A | x_A)   (matched)
      - `ab` = log pi(y_B | x_A)   (swapped completion under x_A)
      - `bb` = log pi(y_B | x_B)   (matched)
      - `ba` = log pi(y_A | x_B)   (swapped completion under x_B)

    Two orthogonal contrastive axes destroy shortcuts:
      - Cross-completion (`lambda_cross`): `y_A > y_B | x_A` AND `y_B > y_A | x_B`.
        By convexity of softplus, any global additive style/length bonus `+c` on `y_A`
        shifts `(m_A, m_B) -> (m_A + c, m_B - c)` and strictly increases `L_cross`!
      - Cross-context (`lambda_ctx`): `x_A > x_B` for `y_A` AND `x_B > x_A` for `y_B`.
        Completion-specific bias `b(y_A)` cancels IDENTICALLY even when `len_norm_alpha=0`!
    """
    beta_f = max(1e-6, float(beta))
    eps_ls = max(0.0, min(0.49, float(label_smoothing)))
    s_aa, mean_aa, n_aa = _agg_lps_pure(pi_aa, mask_a, len_norm_alpha=len_norm_alpha, logp_min=logp_min, logp_max=logp_max)
    s_ab, _, n_ab = _agg_lps_pure(pi_ab, mask_b, len_norm_alpha=len_norm_alpha, logp_min=logp_min, logp_max=logp_max)
    s_bb, mean_bb, n_bb = _agg_lps_pure(pi_bb, mask_b, len_norm_alpha=len_norm_alpha, logp_min=logp_min, logp_max=logp_max)
    s_ba, _, n_ba = _agg_lps_pure(pi_ba, mask_a, len_norm_alpha=len_norm_alpha, logp_min=logp_min, logp_max=logp_max)

    if min(n_aa, n_ab, n_bb, n_ba) <= 0.0:
        return {
            "loss": 0.0,
            "cross_loss": 0.0,
            "ctx_loss": 0.0,
            "sft_loss": 0.0,
            "margin_a": 0.0,
            "margin_b": 0.0,
            "margin_sym": 0.0,
            "ctx_margin_a": 0.0,
            "ctx_margin_b": 0.0,
            "twin_acc": 0.0,
            "valid_frac": 0.0,
        }

    use_ref = all(r is not None for r in (ref_aa, ref_ab, ref_bb, ref_ba))
    if any(r is not None for r in (ref_aa, ref_ab, ref_bb, ref_ba)) and not use_ref:
        raise ValueError("Provide all four ref_{aa,ab,bb,ba} tensors or none")
    if use_ref:
        d_aa = s_aa - float(ref_aa)  # type: ignore[arg-type]
        d_ab = s_ab - float(ref_ab)  # type: ignore[arg-type]
        d_bb = s_bb - float(ref_bb)  # type: ignore[arg-type]
        d_ba = s_ba - float(ref_ba)  # type: ignore[arg-type]
    else:
        d_aa, d_ab, d_bb, d_ba = s_aa, s_ab, s_bb, s_ba

    def _clamp_m(m: float) -> float:
        if margin_clamp <= 0.0:
            return m
        return _tanh_soft_clamp_f(m, margin_clamp) if use_tanh_clamp else max(-margin_clamp, min(margin_clamp, m))

    m_a = _clamp_m(beta_f * (d_aa - d_ab) - float(gamma))
    m_b = _clamp_m(beta_f * (d_bb - d_ba) - float(gamma))
    m_ctx_a = _clamp_m(beta_f * (d_aa - d_ba))
    m_ctx_b = _clamp_m(beta_f * (d_bb - d_ab))

    def _pref_term(m: float) -> float:
        if eps_ls <= 0.0:
            return _softplus_f(-m)
        return (1.0 - eps_ls) * _softplus_f(-m) + eps_ls * _softplus_f(m)

    cross_loss = 0.5 * (_pref_term(m_a) + _pref_term(m_b))
    ctx_loss = 0.5 * (_pref_term(m_ctx_a) + _pref_term(m_ctx_b))
    sft_loss = 0.5 * (-mean_aa - mean_bb)
    total = float(sample_weight) * (
        float(lambda_cross) * cross_loss + float(lambda_ctx) * ctx_loss + float(lambda_sft) * sft_loss
    )
    both_ok = 1.0 if (m_a > 0.0 and m_b > 0.0) else 0.0
    return {
        "loss": total,
        "cross_loss": cross_loss,
        "ctx_loss": ctx_loss,
        "sft_loss": sft_loss,
        "margin_a": m_a,
        "margin_b": m_b,
        "margin_sym": 0.5 * (m_a + m_b),
        "ctx_margin_a": m_ctx_a,
        "ctx_margin_b": m_ctx_b,
        "twin_acc": both_ok,
        "valid_frac": 1.0,
    }


def _torch_agg_lps(
    lps: Any,
    mask: Optional[Any],
    *,
    len_norm_alpha: float,
    logp_min: float,
    logp_max: float,
    strict_finite: bool,
) -> Tuple[Any, Any, Any, Any]:
    """Aggregate `[B]` or `[B, T]` token log-probs safely in fp32.

    Returns `(norm_score[B], mean_lp[B], active_count[B], finite_ok[B])`.
    """
    t = lps.to(dtype=torch.float32)
    if t.ndim == 0:
        t = t.reshape(1, 1)
    elif t.ndim == 1:
        t = t.unsqueeze(0)
    elif t.ndim != 2:
        raise ValueError(f"Expected 1D or 2D logprob tensor, got shape {tuple(t.shape)}")

    if mask is None:
        m = torch.ones_like(t, dtype=torch.float32)
    else:
        m = mask.to(device=t.device, dtype=torch.float32)
        if m.ndim == 1:
            m = m.unsqueeze(0)
        if m.shape != t.shape:
            raise ValueError(f"Mask shape {tuple(m.shape)} != logprob shape {tuple(t.shape)}")
        m = torch.clamp(m, min=0.0)

    active = m > 0.0
    is_fin = torch.isfinite(t)
    bad_active = active & (~is_fin)
    if strict_finite and bool(bad_active.any().item()):
        raise ValueError("Non-finite active log-probabilities detected in CTCL input")

    good_active = active & is_fin
    eff_m = torch.where(good_active, m, torch.zeros_like(m))
    t_safe = torch.where(good_active, t, torch.zeros_like(t))
    t_safe = torch.clamp(t_safe, min=float(logp_min), max=float(logp_max))
    cnt = eff_m.sum(dim=-1)
    # strict_finite=True rejects any row with bad active tokens (already raised above);
    # strict_finite=False keeps rows that still have >=1 finite active token, unbiased by dropped tokens.
    row_fin_ok = cnt > 0.0 if not strict_finite else (~bad_active.any(dim=-1))
    s = (t_safe * eff_m).sum(dim=-1)
    safe_cnt = torch.clamp(cnt, min=1.0)
    norm = s / (safe_cnt ** float(len_norm_alpha))
    mean_lp = s / safe_cnt
    return norm, mean_lp, cnt, row_fin_ok


def compute_counterfactual_twin_loss(
    pi_aa_lps: Any,
    pi_ab_lps: Any,
    pi_bb_lps: Any,
    pi_ba_lps: Any,
    *,
    ref_aa_lps: Optional[Any] = None,
    ref_ab_lps: Optional[Any] = None,
    ref_bb_lps: Optional[Any] = None,
    ref_ba_lps: Optional[Any] = None,
    mask_a: Optional[Any] = None,
    mask_b: Optional[Any] = None,
    mask_aa: Optional[Any] = None,
    mask_ab: Optional[Any] = None,
    mask_bb: Optional[Any] = None,
    mask_ba: Optional[Any] = None,
    twin_valid_mask: Optional[Any] = None,
    sample_weights: Optional[Any] = None,
    beta: float = 0.10,
    gamma: float = 0.0,
    len_norm_alpha: float = 1.0,
    lambda_cross: float = 1.0,
    lambda_ctx: float = 0.25,
    lambda_sft: float = 0.20,
    margin_clamp: float = 12.0,
    use_tanh_clamp: bool = True,
    logp_min: float = -30.0,
    logp_max: float = 0.0,
    label_smoothing: float = 0.0,
    strict_finite: bool = True,
    reduction: str = "mean",
) -> Tuple[Any, Dict[str, float]]:
    """Compute fp32-accumulated Counterfactual Twin Cross-Contrastive Loss (CTCL).

    Supports both PyTorch tensors (with exact autograd, bf16/fp16-safe) and pure Python
    floats/lists. Pass `ref_*` for reference-anchored CTCL-DPO, or omit for reference-free
    CTCL-SimPO/ORPO.
    """
    if not _is_torch_tensor(pi_aa_lps):
        ref_vals = (ref_aa_lps, ref_ab_lps, ref_bb_lps, ref_ba_lps)
        eff_m_aa = mask_aa if mask_aa is not None else mask_a
        eff_m_ba = mask_ba if mask_ba is not None else mask_a
        eff_m_bb = mask_bb if mask_bb is not None else mask_b
        eff_m_ab = mask_ab if mask_ab is not None else mask_b
        if eff_m_aa == eff_m_ba and eff_m_bb == eff_m_ab:
            metrics = pure_counterfactual_twin_loss(
                pi_aa_lps,
                pi_ab_lps,
                pi_bb_lps,
                pi_ba_lps,
                ref_aa=ref_vals[0],
                ref_ab=ref_vals[1],
                ref_bb=ref_vals[2],
                ref_ba=ref_vals[3],
                mask_a=eff_m_aa,
                mask_b=eff_m_bb,
                beta=beta,
                gamma=gamma,
                len_norm_alpha=len_norm_alpha,
                lambda_cross=lambda_cross,
                lambda_ctx=lambda_ctx,
                lambda_sft=lambda_sft,
                margin_clamp=margin_clamp,
                use_tanh_clamp=use_tanh_clamp,
                logp_min=logp_min,
                logp_max=logp_max,
                label_smoothing=label_smoothing,
                sample_weight=1.0 if sample_weights is None else float(sample_weights),
            )
            return metrics["loss"], metrics
        # Distinct masks for all 4 cells (aa, ab, bb, ba)
        s_aa, mean_aa, n_aa = _agg_lps_pure(pi_aa_lps, eff_m_aa, len_norm_alpha=len_norm_alpha, logp_min=logp_min, logp_max=logp_max)
        s_ab, _, n_ab = _agg_lps_pure(pi_ab_lps, eff_m_ab, len_norm_alpha=len_norm_alpha, logp_min=logp_min, logp_max=logp_max)
        s_bb, mean_bb, n_bb = _agg_lps_pure(pi_bb_lps, eff_m_bb, len_norm_alpha=len_norm_alpha, logp_min=logp_min, logp_max=logp_max)
        s_ba, _, n_ba = _agg_lps_pure(pi_ba_lps, eff_m_ba, len_norm_alpha=len_norm_alpha, logp_min=logp_min, logp_max=logp_max)
        if min(n_aa, n_ab, n_bb, n_ba) <= 0.0:
            zero_m = {"loss": 0.0, "cross_loss": 0.0, "ctx_loss": 0.0, "sft_loss": 0.0, "margin_a": 0.0, "margin_b": 0.0, "margin_sym": 0.0, "ctx_margin_a": 0.0, "ctx_margin_b": 0.0, "twin_acc": 0.0, "valid_frac": 0.0}
            return 0.0, zero_m
        metrics = pure_counterfactual_twin_loss(
            s_aa, s_ab, s_bb, s_ba,
            ref_aa=ref_vals[0], ref_ab=ref_vals[1], ref_bb=ref_vals[2], ref_ba=ref_vals[3],
            beta=beta, gamma=gamma, len_norm_alpha=0.0,
            lambda_cross=lambda_cross, lambda_ctx=lambda_ctx, lambda_sft=0.0,
            margin_clamp=margin_clamp, use_tanh_clamp=use_tanh_clamp,
            logp_min=-1e9, logp_max=1e9, label_smoothing=label_smoothing,
            sample_weight=1.0 if sample_weights is None else float(sample_weights),
        )
        sft_l = 0.5 * (-mean_aa - mean_bb)
        sw_f = 1.0 if sample_weights is None else float(sample_weights)
        metrics["sft_loss"] = sft_l
        metrics["loss"] = sw_f * (float(lambda_cross) * metrics["cross_loss"] + float(lambda_ctx) * metrics["ctx_loss"] + float(lambda_sft) * sft_l)
        return metrics["loss"], metrics

    m_aa = mask_aa if mask_aa is not None else mask_a
    m_ba = mask_ba if mask_ba is not None else mask_a
    m_bb = mask_bb if mask_bb is not None else mask_b
    m_ab = mask_ab if mask_ab is not None else mask_b

    s_aa, mean_aa, n_aa, ok_aa = _torch_agg_lps(pi_aa_lps, m_aa, len_norm_alpha=len_norm_alpha, logp_min=logp_min, logp_max=logp_max, strict_finite=strict_finite)
    s_ab, _, n_ab, ok_ab = _torch_agg_lps(pi_ab_lps, m_ab, len_norm_alpha=len_norm_alpha, logp_min=logp_min, logp_max=logp_max, strict_finite=strict_finite)
    s_bb, mean_bb, n_bb, ok_bb = _torch_agg_lps(pi_bb_lps, m_bb, len_norm_alpha=len_norm_alpha, logp_min=logp_min, logp_max=logp_max, strict_finite=strict_finite)
    s_ba, _, n_ba, ok_ba = _torch_agg_lps(pi_ba_lps, m_ba, len_norm_alpha=len_norm_alpha, logp_min=logp_min, logp_max=logp_max, strict_finite=strict_finite)

    bsz = s_aa.shape[0]
    if not (s_ab.shape[0] == s_bb.shape[0] == s_ba.shape[0] == bsz):
        raise ValueError("All four twin logprob tensors must share batch size")

    refs = (ref_aa_lps, ref_ab_lps, ref_bb_lps, ref_ba_lps)
    if any(r is not None for r in refs) and not all(r is not None for r in refs):
        raise ValueError("Provide all four ref_{aa,ab,bb,ba}_lps tensors or none")

    if all(r is not None for r in refs):
        def _ref_score(r_t: Any, p_t: Any, m_t: Any) -> Tuple[Any, Any]:
            rt = r_t.detach().to(device=s_aa.device, dtype=torch.float32)
            if rt.ndim == 0:
                rt = rt.expand(bsz)
                return rt, torch.isfinite(rt)
            # Pre-aggregated per-row scalar refs: 1D [B] matching batched 2D pi [B, T]
            if rt.ndim == 1 and p_t.ndim == 2 and rt.shape[0] == bsz:
                return rt, torch.isfinite(rt)
            # Same-rank token-level refs ([T] for [T] or [B, T] for [B, T])
            rs, _, _, rok = _torch_agg_lps(rt, m_t, len_norm_alpha=len_norm_alpha, logp_min=logp_min, logp_max=logp_max, strict_finite=strict_finite)
            return rs, rok

        r_aa_s, rok_aa = _ref_score(ref_aa_lps, pi_aa_lps, m_aa)
        r_ab_s, rok_ab = _ref_score(ref_ab_lps, pi_ab_lps, m_ab)
        r_bb_s, rok_bb = _ref_score(ref_bb_lps, pi_bb_lps, m_bb)
        r_ba_s, rok_ba = _ref_score(ref_ba_lps, pi_ba_lps, m_ba)
        d_aa = s_aa - torch.where(rok_aa, r_aa_s, torch.zeros_like(r_aa_s))
        d_ab = s_ab - torch.where(rok_ab, r_ab_s, torch.zeros_like(r_ab_s))
        d_bb = s_bb - torch.where(rok_bb, r_bb_s, torch.zeros_like(r_bb_s))
        d_ba = s_ba - torch.where(rok_ba, r_ba_s, torch.zeros_like(r_ba_s))
        ref_ok = rok_aa & rok_ab & rok_bb & rok_ba
    else:
        d_aa, d_ab, d_bb, d_ba = s_aa, s_ab, s_bb, s_ba
        ref_ok = torch.ones(bsz, device=s_aa.device, dtype=torch.bool)

    valid = (n_aa > 0.0) & (n_ab > 0.0) & (n_bb > 0.0) & (n_ba > 0.0) & ok_aa & ok_ab & ok_bb & ok_ba & ref_ok
    if twin_valid_mask is not None:
        tvm = twin_valid_mask.to(device=s_aa.device, dtype=torch.bool).reshape(bsz)
        valid = valid & tvm

    beta_f = max(1e-6, float(beta))
    eps_ls = max(0.0, min(0.49, float(label_smoothing)))
    mc = float(margin_clamp)

    def _clamp_m(m: Any) -> Any:
        if mc <= 0.0:
            return m
        return mc * torch.tanh(m / mc) if use_tanh_clamp else torch.clamp(m, min=-mc, max=mc)

    m_a = _clamp_m(beta_f * (d_aa - d_ab) - float(gamma))
    m_b = _clamp_m(beta_f * (d_bb - d_ba) - float(gamma))
    m_ctx_a = _clamp_m(beta_f * (d_aa - d_ba))
    m_ctx_b = _clamp_m(beta_f * (d_bb - d_ab))

    def _pref(m: Any) -> Any:
        if eps_ls <= 0.0:
            return F.softplus(-m)
        return (1.0 - eps_ls) * F.softplus(-m) + eps_ls * F.softplus(m)

    cross_vec = 0.5 * (_pref(m_a) + _pref(m_b))
    ctx_vec = 0.5 * (_pref(m_ctx_a) + _pref(m_ctx_b))
    sft_vec = 0.5 * (-mean_aa - mean_bb)
    row_loss = float(lambda_cross) * cross_vec + float(lambda_ctx) * ctx_vec + float(lambda_sft) * sft_vec

    if sample_weights is not None:
        sw = sample_weights.to(device=s_aa.device, dtype=torch.float32).reshape(bsz)
        sw = torch.clamp(torch.nan_to_num(sw, nan=0.0, posinf=0.0, neginf=0.0), min=0.0)
    else:
        sw = torch.ones(bsz, device=s_aa.device, dtype=torch.float32)
    eff_w = sw * valid.to(dtype=torch.float32)
    w_sum = eff_w.sum()

    # Keep autograd graph connected to inputs even when all rows are masked
    zero_anchor = (s_aa.sum() + s_ab.sum() + s_bb.sum() + s_ba.sum()) * 0.0
    if reduction == "none":
        out_loss = torch.where(valid, row_loss * sw, torch.zeros_like(row_loss)) + zero_anchor
    elif reduction == "sum":
        out_loss = (row_loss * eff_w).sum() + zero_anchor
    elif reduction == "mean":
        has_valid = bool((w_sum.detach() > 0.0).item())
        out_loss = (row_loss * eff_w).sum() / torch.clamp(w_sum, min=1e-12) if has_valid else zero_anchor
    else:
        raise ValueError(f"Unknown reduction={reduction!r}; expected 'mean', 'sum', or 'none'")

    vf = valid.to(dtype=torch.float32)
    v_cnt = torch.clamp(vf.sum(), min=1.0)
    has_v = bool((vf.sum().detach() > 0.0).item())
    both_ok = ((m_a.detach() > 0.0) & (m_b.detach() > 0.0)).to(dtype=torch.float32)
    metrics = {
        "loss": float((out_loss.mean() if reduction == "none" else out_loss).detach().item()),
        "cross_loss": float(((cross_vec.detach() * vf).sum() / v_cnt).item()) if has_v else 0.0,
        "ctx_loss": float(((ctx_vec.detach() * vf).sum() / v_cnt).item()) if has_v else 0.0,
        "sft_loss": float(((sft_vec.detach() * vf).sum() / v_cnt).item()) if has_v else 0.0,
        "margin_a": float(((m_a.detach() * vf).sum() / v_cnt).item()) if has_v else 0.0,
        "margin_b": float(((m_b.detach() * vf).sum() / v_cnt).item()) if has_v else 0.0,
        "margin_sym": float(((0.5 * (m_a + m_b).detach() * vf).sum() / v_cnt).item()) if has_v else 0.0,
        "ctx_margin_a": float(((m_ctx_a.detach() * vf).sum() / v_cnt).item()) if has_v else 0.0,
        "ctx_margin_b": float(((m_ctx_b.detach() * vf).sum() / v_cnt).item()) if has_v else 0.0,
        "twin_acc": float(((both_ok * vf).sum() / v_cnt).item()) if has_v else 0.0,
        "valid_frac": float(vf.mean().item()) if bsz > 0 else 0.0,
    }
    return out_loss, metrics


# =============================================================================
# 2. RHO-1 / Causal-Token Selective Weighting
# =============================================================================

CAUSAL_TOKEN_PRIORS: Dict[str, float] = {
    "branch_control": 2.40,
    "number_coord": 2.20,
    "entity_item_id": 2.00,
    "action_verb": 1.80,
    "grounding_cue": 1.40,
    "content": 0.90,
    "tag_struct": 0.85,
    "boilerplate": 0.25,
}

_DSL_TAG_RE = re.compile(r"</?(?:think|say|act|q|res|ev|obs|meta|state|plan)>", re.IGNORECASE)
_BRANCH_TOKENS = frozenset({
    "expect", "expect:", "retry", "retry:", "if", "if:", "else", "else:", "fallback",
    "timeout", "timeout:", "until", "until:", "while", "while:", "abort", "cancel",
    "failed", "fail", "partial", "interrupted", "invalid", "unless", "on_fail", "catch",
})
_ACTION_VERBS = frozenset({
    "mine", "craft", "smelt", "blast", "smoke", "place", "give", "take", "goto", "find",
    "equip", "build", "eat", "attack", "wait", "scan", "dig", "drop", "store", "loot",
    "follow", "flee", "sleep", "use", "open", "close", "trade", "farm", "harvest", "plant",
})
_GROUNDING_CUES = frozenset({
    "missing", "manque", "pas", "non", "no", "not", "none", "aucun", "aucune", "rien",
    "impossible", "cannot", "can't", "couldn't", "blocked", "unreachable", "failed",
    "echoue", "échoué", "deficit", "besoin", "need", "only", "seulement", "zero", "zéro",
    "refuse", "stranger", "inconnu", "have", "inv", "inventory", "inventaire", "enough",
    "assez", "reste", "remaining", "plus", "sans", "without", "never", "jamais",
})
_BOILERPLATE_WORDS = frozenset({
    "je", "vais", "tu", "il", "elle", "on", "nous", "vous", "ils", "le", "la", "les",
    "un", "une", "des", "de", "du", "d", "au", "aux", "et", "ou", "en", "a", "à", "pour",
    "avec", "dans", "sur", "par", "ce", "cette", "ces", "mon", "ton", "son", "ma", "ta",
    "sa", "mes", "tes", "ses", "est", "sont", "c", "c'est", "j'ai", "j", "vais", "faire",
    "bien", "alors", "donc", "voila", "voilà", "ok", "okay", "bon", "salut", "hey",
    "hello", "hi", "merci", "thanks", "please", "alright", "let", "me", "i", "am", "im",
    "going", "to", "will", "the", "an", "of", "in", "on", "at", "for", "with", "and",
    "or", "is", "are", "was", "be", "it", "this", "that", "just", "now", "then", "so",
    "very", "really", "sure", "here", "there", "my", "your", "our", "their", "we", "you",
    "also", "first", "next", "maybe", "d'abord", "ensuite", "puis", "comme", "tres", "très",
    "peut", "faut", "que", "qui", "quoi", "oui", "bah", "eh", "ben", "hmm", "uh", "well",
    "about", "would", "should", "could", "all", "some", "got", "get", "go", "check",
    "going", "start", "try", "trying", "look", "looking", "see", "make", "sure",
    "step", "fine",
})
_NUMBER_COORD_RE = re.compile(
    r"^(?:[xyzXYZ]=)?(?:[~^]?[-+]?\d+(?:\.\d+)?|[>=<]=?[-+]?\d+|[-+]?\d+[,/][-+]?\d+)$"
)
_ITEM_ID_RE = re.compile(r"^(?:minecraft:)?[a-z][a-z0-9]*_[a-z0-9_]+$")
_PUNCT_ONLY_RE = re.compile(r"^[\s.,;:!?()\[\]{}\"'\-\u2013\u2014]+$")


def _load_vanilla_item_set() -> frozenset[str]:
    names: Set[str] = set()
    p = ROOT / "dsl" / "names.json"
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            for vals in data.values():
                if isinstance(vals, list):
                    for v in vals:
                        if isinstance(v, str):
                            names.add(v.lower())
        except Exception:
            pass
    names.update({"stone", "dirt", "sand", "glass", "coal", "torch", "furnace", "chest", "bread", "apple", "wood", "iron", "gold", "diamond", "cobblestone", "planks", "stick", "sticks", "logs", "log"})
    return frozenset(names)


_VANILLA_SHORT_ITEMS = _load_vanilla_item_set()


def classify_m2x_causal_tokens(
    tokens: Sequence[str],
    *,
    priors: Optional[Dict[str, float]] = None,
) -> Tuple[List[str], List[float]]:
    """Classify each token string into an M2X causal category and return `(categories, prior_weights)`."""
    table = priors or CAUSAL_TOKEN_PRIORS
    cats: List[str] = []
    weights: List[float] = []
    for raw in tokens:
        tok = str(raw).replace("\u2581", "").replace("\u0120", "").strip()
        low = tok.lower()
        stripped = low.strip(".,;:!?()[]{}\"'")
        if not tok or _PUNCT_ONLY_RE.match(tok):
            cat = "boilerplate"
        elif _DSL_TAG_RE.fullmatch(tok):
            cat = "tag_struct"
        elif low in _BRANCH_TOKENS or stripped in _BRANCH_TOKENS or stripped.startswith(("expect:", "expect=", "retry:", "retry=", "if:", "else:", "timeout:", "until:", "while:", "branch=", "branch:")):
            cat = "branch_control"
        elif stripped.startswith(("id=", "entity=", "item=")):
            cat = "entity_item_id"
        elif _NUMBER_COORD_RE.match(stripped) or (any(ch.isdigit() for ch in stripped) and not stripped.isalpha()):
            cat = "number_coord"
        elif stripped in ("x", "y", "z") or stripped.startswith(("x=", "y=", "z=")):
            cat = "number_coord"
        elif _ITEM_ID_RE.match(stripped) or stripped in _VANILLA_SHORT_ITEMS or stripped.startswith("minecraft:") or stripped in _SAFE_PLAYERS_LOWER:
            cat = "entity_item_id"
        elif stripped in _ACTION_VERBS:
            cat = "action_verb"
        elif stripped in _GROUNDING_CUES:
            cat = "grounding_cue"
        elif stripped in _BOILERPLATE_WORDS:
            cat = "boilerplate"
        elif stripped.startswith("<") and stripped.endswith(">"):
            cat = "tag_struct"
        else:
            cat = "content"
        cats.append(cat)
        weights.append(float(table[cat]))
    return cats, weights


def _waterfill_norm_pure(
    vals: List[float],
    mask: List[float],
    w_min: float,
    w_max: float,
) -> List[float]:
    """Normalize active weights to exact mean == 1.0 while respecting `[w_min, w_max]` bounds."""
    n = len(vals)
    out = [0.0] * n
    active_idx = [i for i in range(n) if mask[i] > 0.0]
    if not active_idx:
        return out
    lo = max(0.0, float(w_min))
    hi = max(lo, float(w_max))
    # Feasibility check: exact mean 1.0 inside [lo, hi] requires lo <= 1.0 <= hi
    can_exact = (lo <= 1.0 + 1e-12) and (hi >= 1.0 - 1e-12)
    cur = [max(lo, min(hi, float(vals[i]))) for i in active_idx]
    if not can_exact:
        s = sum(cur)
        if s > 0.0:
            scale = float(len(cur)) / s
            for idx_pos, i in enumerate(active_idx):
                out[i] = max(lo, min(hi, cur[idx_pos] * scale))
        return out
    # Water-filling bisection on multiplier alpha: sum(clip(alpha * v_i, lo, hi)) == len(cur)
    # Handle all-zero raw weights -> uniform 1.0
    if max(cur) <= 1e-12:
        for i in active_idx:
            out[i] = 1.0
        return out
    target = float(len(cur))
    a_lo, a_hi = 0.0, 1.0
    while sum(min(hi, a_hi * v) for v in cur) < target and a_hi < 1e9:
        a_hi *= 2.0
    for _ in range(48):
        mid = 0.5 * (a_lo + a_hi)
        s_mid = sum(max(lo, min(hi, mid * v)) for v in cur)
        if s_mid < target:
            a_lo = mid
        else:
            a_hi = mid
    alpha = 0.5 * (a_lo + a_hi)
    for idx_pos, i in enumerate(active_idx):
        out[i] = max(lo, min(hi, alpha * cur[idx_pos]))
    return out


def _waterfill_norm_torch(vals: Any, mask: Any, w_min: float, w_max: float) -> Any:
    """Vectorized `[B, T]` water-filling normalization keeping active mean == 1.0 inside `[w_min, w_max]`."""
    lo = max(0.0, float(w_min))
    hi = max(lo, float(w_max))
    active = mask > 0.0
    v = torch.where(active, torch.clamp(torch.nan_to_num(vals, nan=0.0, posinf=hi, neginf=0.0), min=0.0), torch.zeros_like(vals))
    cnt = active.to(dtype=torch.float32).sum(dim=-1, keepdim=True)
    has_active = cnt > 0.0
    raw_max = v.max(dim=-1, keepdim=True).values
    v = torch.where((raw_max <= 1e-12) & active, torch.ones_like(v), v)

    can_exact = (lo <= 1.0 + 1e-12) and (hi >= 1.0 - 1e-12)
    if not can_exact:
        raw_s = torch.clamp(v, min=lo, max=hi).sum(dim=-1, keepdim=True)
        scale = torch.where(raw_s > 0.0, cnt / torch.clamp(raw_s, min=1e-12), torch.ones_like(raw_s))
        return torch.where(active, torch.clamp(v * scale, min=lo, max=hi), torch.zeros_like(v))

    # Bisection over multiplicative scale alpha per row so sum(clip(alpha*v, lo, hi)) == cnt
    a_lo = torch.zeros_like(cnt)
    a_hi = torch.ones_like(cnt) * 4.0
    for _ in range(12):
        s_hi = torch.where(active, torch.clamp(v * a_hi, min=lo, max=hi), torch.zeros_like(v)).sum(dim=-1, keepdim=True)
        need_grow = (s_hi < cnt) & has_active & (a_hi < 1e6)
        if not bool(need_grow.any().item()):
            break
        a_hi = torch.where(need_grow, a_hi * 2.0, a_hi)

    for _ in range(36):
        mid = 0.5 * (a_lo + a_hi)
        s_mid = torch.where(active, torch.clamp(v * mid, min=lo, max=hi), torch.zeros_like(v)).sum(dim=-1, keepdim=True)
        too_low = s_mid < cnt
        a_lo = torch.where(too_low, mid, a_lo)
        a_hi = torch.where(too_low, a_hi, mid)

    alpha = 0.5 * (a_lo + a_hi)
    out = torch.where(active, torch.clamp(v * alpha, min=lo, max=hi), torch.zeros_like(v))
    return out


def compute_causal_token_weights_pure(
    tokens: Sequence[str],
    *,
    mask: Optional[Sequence[float]] = None,
    pi_token_nll: Optional[Sequence[float]] = None,
    ref_token_nll: Optional[Sequence[float]] = None,
    rho1_alpha: float = 1.0,
    excess_cap: float = 10.0,
    w_min: float = 0.15,
    w_max: float = 4.0,
    priors: Optional[Dict[str, float]] = None,
) -> Tuple[List[float], Dict[str, Any]]:
    """Pure-Python RHO-1 + causal structural token weight computation."""
    cats, struct_w = classify_m2x_causal_tokens(tokens, priors=priors)
    n = len(tokens)
    m = [1.0] * n if mask is None else [max(0.0, float(x)) for x in mask]
    if len(m) != n:
        raise ValueError(f"mask len {len(m)} != tokens len {n}")

    raw_w = list(struct_w)
    excess_vals: List[float] = [0.0] * n
    if pi_token_nll is not None and ref_token_nll is not None:
        if len(pi_token_nll) != n or len(ref_token_nll) != n:
            raise ValueError("pi_token_nll and ref_token_nll must match tokens length")
        for i in range(n):
            pv = float(pi_token_nll[i])
            rv = float(ref_token_nll[i])
            if not math.isfinite(pv):
                pv = 0.0
            if not math.isfinite(rv):
                rv = 0.0
            exc = max(0.0, min(float(excess_cap), pv - rv))
            excess_vals[i] = exc
            raw_w[i] = struct_w[i] * (1.0 + float(rho1_alpha) * exc)

    norm_w = _waterfill_norm_pure(raw_w, m, w_min=w_min, w_max=w_max)
    active_w = [norm_w[i] for i in range(n) if m[i] > 0.0]
    total_w = sum(active_w)
    bp_share = (
        sum(norm_w[i] for i in range(n) if m[i] > 0.0 and cats[i] == "boilerplate") / total_w
        if total_w > 0.0
        else 0.0
    )
    decision_cats = {"branch_control", "number_coord", "entity_item_id", "action_verb"}
    dec_share = (
        sum(norm_w[i] for i in range(n) if m[i] > 0.0 and cats[i] in decision_cats) / total_w
        if total_w > 0.0
        else 0.0
    )
    return norm_w, {
        "categories": cats,
        "mean_active_weight": (total_w / len(active_w)) if active_w else 0.0,
        "boilerplate_weight_share": bp_share,
        "decision_weight_share": dec_share,
        "mean_excess_nll": (sum(excess_vals[i] for i in range(n) if m[i] > 0.0) / len(active_w)) if active_w else 0.0,
        "active_count": len(active_w),
    }


def compute_causal_token_weights(
    structural_weights_or_tokens: Any,
    *,
    mask: Optional[Any] = None,
    pi_token_nll: Optional[Any] = None,
    ref_token_nll: Optional[Any] = None,
    rho1_alpha: float = 1.0,
    excess_cap: float = 10.0,
    rho1_top_frac: Optional[float] = None,
    w_min: float = 0.15,
    w_max: float = 4.0,
    norm_scope: str = "sequence",
    priors: Optional[Dict[str, float]] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Compute detached RHO-1 + causal structural token weights (`mean == 1.0` on active tokens).

    Accepts either:
      - `Sequence[str]` token strings (auto-classified via `classify_m2x_causal_tokens`)
      - `torch.Tensor` of shape `[T]` or `[B, T]` holding precomputed structural priors
    Always detaches dynamic `pi_token_nll` / `ref_token_nll` so policy cannot game its weights.
    """
    if not _is_torch_tensor(structural_weights_or_tokens):
        if structural_weights_or_tokens and isinstance(structural_weights_or_tokens[0], str):
            return compute_causal_token_weights_pure(
                structural_weights_or_tokens,
                mask=mask,
                pi_token_nll=pi_token_nll,
                ref_token_nll=ref_token_nll,
                rho1_alpha=rho1_alpha,
                excess_cap=excess_cap,
                w_min=w_min,
                w_max=w_max,
                priors=priors,
            )
        # Numeric sequence fallback
        seq = [max(0.0, float(x)) if math.isfinite(float(x)) else 0.0 for x in structural_weights_or_tokens]
        n = len(seq)
        m = [1.0] * n if mask is None else [max(0.0, float(x)) for x in mask]
        if pi_token_nll is not None and ref_token_nll is not None:
            for i in range(n):
                pv = float(pi_token_nll[i]) if math.isfinite(float(pi_token_nll[i])) else 0.0
                rv = float(ref_token_nll[i]) if math.isfinite(float(ref_token_nll[i])) else 0.0
                seq[i] *= 1.0 + float(rho1_alpha) * max(0.0, min(float(excess_cap), pv - rv))
        norm_w = _waterfill_norm_pure(seq, m, w_min=w_min, w_max=w_max)
        act = [norm_w[i] for i in range(n) if m[i] > 0.0]
        return norm_w, {"mean_active_weight": (sum(act) / len(act)) if act else 0.0, "active_count": len(act)}

    # PyTorch path — strictly detached and fp32-accumulated
    sw_in = structural_weights_or_tokens.detach().to(dtype=torch.float32)
    squeeze_out = sw_in.ndim == 1
    sw = sw_in.unsqueeze(0) if squeeze_out else sw_in
    if sw.ndim != 2:
        raise ValueError(f"Expected 1D or 2D structural weight tensor, got shape {tuple(sw_in.shape)}")
    sw = torch.clamp(torch.nan_to_num(sw, nan=0.0, posinf=float(w_max), neginf=0.0), min=0.0)

    if mask is None:
        m = torch.ones_like(sw, dtype=torch.float32)
    else:
        m = mask.detach().to(device=sw.device, dtype=torch.float32)
        if squeeze_out and m.ndim == 1:
            m = m.unsqueeze(0)
        if m.shape != sw.shape:
            raise ValueError(f"mask shape {tuple(m.shape)} != structural weight shape {tuple(sw.shape)}")
        m = torch.clamp(torch.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0), min=0.0)

    active = m > 0.0
    raw = sw.clone()
    mean_excess = 0.0
    if pi_token_nll is not None and ref_token_nll is not None:
        pi_n = pi_token_nll.detach().to(device=sw.device, dtype=torch.float32)
        ref_n = ref_token_nll.detach().to(device=sw.device, dtype=torch.float32)
        if squeeze_out and pi_n.ndim == 1:
            pi_n = pi_n.unsqueeze(0)
        if squeeze_out and ref_n.ndim == 1:
            ref_n = ref_n.unsqueeze(0)
        pi_n = torch.nan_to_num(pi_n, nan=0.0, posinf=float(excess_cap), neginf=0.0)
        ref_n = torch.nan_to_num(ref_n, nan=0.0, posinf=float(excess_cap), neginf=0.0)
        excess = torch.clamp(pi_n - ref_n, min=0.0, max=float(excess_cap))
        if rho1_top_frac is not None and 0.0 < float(rho1_top_frac) < 1.0:
            # Keep only top fraction of excess loss per row
            keep = torch.zeros_like(active)
            for r in range(sw.shape[0]):
                idx_r = torch.nonzero(active[r], as_tuple=False).squeeze(-1)
                if idx_r.numel() > 0:
                    k = max(1, int(math.ceil(float(rho1_top_frac) * idx_r.numel())))
                    vals_r = excess[r, idx_r]
                    topk_idx = idx_r[torch.topk(vals_r, k=k).indices]
                    keep[r, topk_idx] = True
            excess = torch.where(keep, excess, torch.zeros_like(excess))
        raw = raw * (1.0 + float(rho1_alpha) * excess)
        act_cnt = active.to(dtype=torch.float32).sum()
        if bool((act_cnt > 0.0).item()):
            mean_excess = float((torch.where(active, excess, torch.zeros_like(excess)).sum() / act_cnt).item())

    if norm_scope == "batch":
        flat_out = _waterfill_norm_torch(raw.reshape(1, -1), m.reshape(1, -1), w_min=w_min, w_max=w_max)
        norm_w = flat_out.reshape_as(raw)
    elif norm_scope == "sequence":
        norm_w = _waterfill_norm_torch(raw, m, w_min=w_min, w_max=w_max)
    else:
        raise ValueError(f"Unknown norm_scope={norm_scope!r}; expected 'sequence' or 'batch'")

    norm_w = norm_w.detach()
    act_cnt_f = active.to(dtype=torch.float32).sum()
    has_act = bool((act_cnt_f > 0.0).item())
    mean_w = float((norm_w.sum() / act_cnt_f).item()) if has_act else 0.0
    out_t = norm_w.squeeze(0) if squeeze_out else norm_w
    return out_t, {
        "mean_active_weight": mean_w,
        "min_active_weight": float(norm_w[active].min().item()) if has_act else 0.0,
        "max_active_weight": float(norm_w[active].max().item()) if has_act else 0.0,
        "mean_excess_nll": mean_excess,
        "active_count": int(act_cnt_f.item()),
    }


# =============================================================================
# 3. DAPO / GSPO Online RL Objective + TokenBudgetMicroBatcher
# =============================================================================


def compute_token_entropy_fp32(logits: Any, *, chunk_tokens: int = 256) -> Any:
    """Compute exact fp32 per-token Shannon entropy from `[..., V]` logits safely.

    Avoids `0 * (-inf) = NaN` on one-hot distributions and bounds peak memory via chunking.
    """
    if not HAS_TORCH:
        raise RuntimeError("PyTorch required for compute_token_entropy_fp32")
    orig_shape = logits.shape[:-1]
    vocab = logits.shape[-1]
    flat = logits.reshape(-1, vocab)
    n_tok = flat.shape[0]
    if n_tok == 0:
        return flat.new_zeros(orig_shape, dtype=torch.float32)
    outs: List[Any] = []
    step = max(1, int(chunk_tokens))
    max_ent = math.log(max(2, int(vocab)))
    for i in range(0, n_tok, step):
        ch = flat[i : i + step].to(dtype=torch.float32)
        ch = torch.nan_to_num(ch, nan=0.0, posinf=80.0, neginf=-80.0)
        lp = F.log_softmax(ch, dim=-1)
        p = torch.exp(lp)
        # Clamp lp before multiply so BOTH branches of autograd stay strictly finite
        safe_lp = torch.clamp(lp, min=-80.0, max=0.0)
        safe_p = torch.clamp(p, min=0.0, max=1.0)
        prod = -safe_p * safe_lp
        ent = torch.clamp(prod.sum(dim=-1), min=0.0, max=max_ent)
        outs.append(ent)
    return torch.cat(outs, dim=0).reshape(orig_shape)


def _compute_group_advantages_pure(
    rewards: Sequence[float],
    group_ids: Optional[Sequence[Any]],
    *,
    adv_mode: str = "dr_grpo",
    min_spread: float = 1e-6,
    min_var: float = 1e-12,
    adv_clip: float = 5.0,
) -> Tuple[List[float], List[bool], Dict[str, Any]]:
    """Compute per-rollout advantages with dynamic zero-variance group filtering."""
    n = len(rewards)
    if n == 0:
        return [], [], {"n_groups": 0, "kept_groups": 0, "filtered_groups": 0, "all_filtered": True}
    gids = [0] * n if group_ids is None else list(group_ids)
    if len(gids) != n:
        raise ValueError(f"group_ids len {len(gids)} != rewards len {n}")

    buckets: Dict[Any, List[int]] = {}
    for idx, gid in enumerate(gids):
        buckets.setdefault(gid, []).append(idx)

    advs = [0.0] * n
    kept = [False] * n
    kept_groups = 0
    filtered_groups = 0
    for _, idxs in buckets.items():
        vals = [float(rewards[i]) for i in idxs]
        if len(vals) < 2 or not all(math.isfinite(v) for v in vals):
            filtered_groups += 1
            continue
        mean_r = sum(vals) / float(len(vals))
        spread = max(vals) - min(vals)
        var = sum((v - mean_r) ** 2 for v in vals) / float(len(vals))  # correction=0
        if spread <= float(min_spread) or var <= float(min_var):
            filtered_groups += 1
            continue
        kept_groups += 1
        std = math.sqrt(var)
        for i, v in zip(idxs, vals):
            raw_a = (v - mean_r) if adv_mode == "dr_grpo" else (v - mean_r) / max(std, 1e-6)
            advs[i] = max(-float(adv_clip), min(float(adv_clip), raw_a)) if adv_clip > 0.0 else raw_a
            kept[i] = True

    return advs, kept, {
        "n_groups": len(buckets),
        "kept_groups": kept_groups,
        "filtered_groups": filtered_groups,
        "filtered_group_frac": (filtered_groups / float(max(1, len(buckets)))),
        "all_filtered": kept_groups == 0,
    }


def pure_dapo_gspo_loss(
    pi_lps: Sequence[Sequence[float]],
    old_lps: Sequence[Sequence[float]],
    ref_lps: Sequence[Sequence[float]],
    rewards: Sequence[float],
    *,
    group_ids: Optional[Sequence[Any]] = None,
    masks: Optional[Sequence[Sequence[float]]] = None,
    entropies: Optional[Sequence[Sequence[float]]] = None,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    ratio_mode: str = "gspo",
    adv_mode: str = "dr_grpo",
    denom_mode: str = "token",
    l_fix: int = 288,
    beta_kl: float = 0.02,
    entropy_floor: float = 0.25,
    lambda_ent: float = 0.01,
    log_ratio_clip: float = 10.0,
    kl_clamp: float = 5.0,
    min_spread: float = 1e-6,
    min_var: float = 1e-12,
    adv_clip: float = 5.0,
) -> Dict[str, Any]:
    """Pure-Python exact reference for DAPO/GSPO objective."""
    n = len(pi_lps)
    if not (len(old_lps) == len(ref_lps) == len(rewards) == n):
        raise ValueError("pi_lps, old_lps, ref_lps, and rewards must match length")
    if ratio_mode not in ("gspo", "dapo", "hybrid"):
        raise ValueError(f"Unknown ratio_mode={ratio_mode!r}")
    if denom_mode not in ("token", "dr_grpo"):
        raise ValueError(f"Unknown denom_mode={denom_mode!r}; expected 'token' or 'dr_grpo'")

    advs, kept, gstats = _compute_group_advantages_pure(
        rewards, group_ids, adv_mode=adv_mode, min_spread=min_spread, min_var=min_var, adv_clip=adv_clip
    )
    if gstats["all_filtered"]:
        return {
            "loss": 0.0,
            "pg_loss": 0.0,
            "kl_loss": 0.0,
            "entropy_penalty": 0.0,
            "mean_entropy": 0.0,
            "mean_kl": 0.0,
            "clipped_frac": 0.0,
            "advantages": advs,
            "active_tokens": 0,
            **gstats,
        }

    lo_c = 1.0 - float(eps_low)
    hi_c = 1.0 + float(eps_high)
    total_pg = 0.0
    total_kl = 0.0
    total_ent = 0.0
    total_ent_toks = 0.0
    total_toks = 0.0
    clipped_toks = 0.0
    active_seqs = 0
    seq_ratios: List[float] = []

    for i in range(n):
        if not kept[i]:
            continue
        p_seq, o_seq, r_seq = pi_lps[i], old_lps[i], ref_lps[i]
        m_seq = [1.0] * len(p_seq) if masks is None else list(masks[i])
        act = [t for t in range(len(p_seq)) if float(m_seq[t]) > 0.0]
        if not act:
            continue
        active_seqs += 1
        adv = advs[i]
        lr_list = [max(-float(log_ratio_clip), min(float(log_ratio_clip), float(p_seq[t]) - float(o_seq[t]))) for t in act]
        mean_lr = sum(lr_list) / float(len(lr_list))
        s_i = math.exp(max(-float(log_ratio_clip), min(float(log_ratio_clip), mean_lr)))
        seq_ratios.append(s_i)
        s_i_clip = max(lo_c, min(hi_c, s_i))
        for idx_pos, t in enumerate(act):
            w_t = float(m_seq[t])
            r_tok = math.exp(lr_list[idx_pos])
            if ratio_mode == "gspo":
                rho, rho_c = s_i, s_i_clip
            elif ratio_mode == "dapo":
                rho, rho_c = r_tok, max(lo_c, min(hi_c, r_tok))
            else:  # hybrid: GSPO sequence ratio + token guard
                r_tok_g = max(1.0 - 2.0 * float(eps_low), min(1.0 + 2.0 * float(eps_high), r_tok))
                rho = 0.5 * (s_i + r_tok_g)
                rho_c = max(lo_c, min(hi_c, rho))
            if abs(rho - rho_c) > 1e-12:
                clipped_toks += w_t
            surr = min(rho * adv, rho_c * adv)
            d_kl = max(-float(kl_clamp), min(float(kl_clamp), float(r_seq[t]) - float(p_seq[t])))
            kl_t = math.expm1(d_kl) - d_kl
            total_pg += (-surr) * w_t
            total_kl += kl_t * w_t
            total_toks += w_t
            if entropies is not None:
                total_ent += max(0.0, float(entropies[i][t])) * w_t
                total_ent_toks += w_t

    if total_toks <= 0.0:
        return {
            "loss": 0.0, "pg_loss": 0.0, "kl_loss": 0.0, "entropy_penalty": 0.0,
            "mean_entropy": 0.0, "mean_kl": 0.0, "clipped_frac": 0.0,
            "advantages": advs, "active_tokens": 0, **gstats,
        }

    denom = total_toks if denom_mode == "token" else float(max(1, active_seqs) * max(1, int(l_fix)))
    pg_loss = total_pg / denom
    kl_loss = total_kl / denom
    mean_kl = total_kl / total_toks
    mean_ent = (total_ent / total_ent_toks) if total_ent_toks > 0.0 else 0.0
    ent_pen = max(0.0, float(entropy_floor) - mean_ent) if entropies is not None else 0.0
    total_loss = pg_loss + float(beta_kl) * kl_loss + float(lambda_ent) * ent_pen
    return {
        "loss": total_loss,
        "pg_loss": pg_loss,
        "kl_loss": kl_loss,
        "entropy_penalty": ent_pen,
        "mean_entropy": mean_ent,
        "mean_kl": mean_kl,
        "clipped_frac": clipped_toks / total_toks,
        "mean_seq_ratio": sum(seq_ratios) / float(len(seq_ratios)) if seq_ratios else 1.0,
        "advantages": advs,
        "active_tokens": int(round(total_toks)),
        **gstats,
    }


def compute_dapo_gspo_loss(
    pi_token_lps: Any,
    old_token_lps: Any,
    ref_token_lps: Any,
    rewards: Any,
    *,
    group_ids: Optional[Sequence[Any]] = None,
    attention_mask: Optional[Any] = None,
    token_entropies: Optional[Any] = None,
    logits: Optional[Any] = None,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    ratio_mode: str = "gspo",
    adv_mode: str = "dr_grpo",
    denom_mode: str = "token",
    l_fix: int = 288,
    beta_kl: float = 0.02,
    entropy_floor: float = 0.25,
    lambda_ent: float = 0.01,
    log_ratio_clip: float = 10.0,
    kl_clamp: float = 5.0,
    min_spread: float = 1e-6,
    min_var: float = 1e-12,
    adv_clip: float = 5.0,
) -> Tuple[Any, Dict[str, Any]]:
    """Compute fp32 DAPO/GSPO online RL loss with dynamic zero-variance group filtering.

    Features:
      - Asymmetric Clip-Higher (`eps_low=0.20, eps_high=0.28`)
      - Sequence-level GSPO ratio (`ratio_mode="gspo"`), token-level DAPO (`"dapo"`), or `"hybrid"`
      - Dynamic zero-variance group filtering (safe differentiable 0 when all filtered)
      - Calibrated entropy floor regularizer (`lambda_ent * relu(entropy_floor - H_bar)`)
      - Schulman k3 KL penalty (`expm1(d) - d >= 0`)
    """
    if not _is_torch_tensor(pi_token_lps):
        res = pure_dapo_gspo_loss(
            pi_token_lps, old_token_lps, ref_token_lps, rewards,
            group_ids=group_ids, masks=attention_mask, entropies=token_entropies,
            eps_low=eps_low, eps_high=eps_high, ratio_mode=ratio_mode, adv_mode=adv_mode,
            denom_mode=denom_mode, l_fix=l_fix, beta_kl=beta_kl,
            entropy_floor=entropy_floor, lambda_ent=lambda_ent,
            log_ratio_clip=log_ratio_clip, kl_clamp=kl_clamp,
            min_spread=min_spread, min_var=min_var, adv_clip=adv_clip,
        )
        return res["loss"], res

    if ratio_mode not in ("gspo", "dapo", "hybrid"):
        raise ValueError(f"Unknown ratio_mode={ratio_mode!r}; expected 'gspo', 'dapo', or 'hybrid'")

    pi_lp = pi_token_lps.to(dtype=torch.float32)
    old_lp = old_token_lps.detach().to(device=pi_lp.device, dtype=torch.float32)
    ref_lp = ref_token_lps.detach().to(device=pi_lp.device, dtype=torch.float32)
    if pi_lp.ndim == 1:
        pi_lp = pi_lp.unsqueeze(0)
        old_lp = old_lp.unsqueeze(0)
        ref_lp = ref_lp.unsqueeze(0)
    if pi_lp.shape != old_lp.shape or pi_lp.shape != ref_lp.shape:
        raise ValueError(f"Logprob shape mismatch: pi={pi_lp.shape}, old={old_lp.shape}, ref={ref_lp.shape}")

    bsz, seq_len = pi_lp.shape
    rew_list = (
        [float(x) for x in rewards.detach().cpu().reshape(-1).tolist()]
        if _is_torch_tensor(rewards)
        else [float(x) for x in rewards]
    )
    if len(rew_list) != bsz:
        raise ValueError(f"rewards len {len(rew_list)} != batch size {bsz}")

    if attention_mask is None:
        mask = torch.ones_like(pi_lp, dtype=torch.float32)
    else:
        mask = attention_mask.detach().to(device=pi_lp.device, dtype=torch.float32)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        if mask.shape != pi_lp.shape:
            raise ValueError(f"attention_mask shape {mask.shape} != {pi_lp.shape}")
        mask = torch.clamp(torch.nan_to_num(mask, nan=0.0, posinf=0.0, neginf=0.0), min=0.0)

    # Zero-variance dynamic group filtering
    adv_list, kept_list, gstats = _compute_group_advantages_pure(
        rew_list, group_ids, adv_mode=adv_mode, min_spread=min_spread, min_var=min_var, adv_clip=adv_clip
    )
    # Build zero_anchor from SANITIZED pi_lp so NaN/Inf in padded/masked tokens never poisons zero_anchor!
    pi_anchor_safe = torch.nan_to_num(pi_lp, nan=0.0, posinf=0.0, neginf=0.0)
    zero_anchor = pi_anchor_safe.sum() * 0.0
    if gstats["all_filtered"] or seq_len == 0:
        return zero_anchor, {
            "loss": 0.0, "pg_loss": 0.0, "kl_loss": 0.0, "entropy_penalty": 0.0,
            "mean_entropy": 0.0, "mean_kl": 0.0, "clipped_frac": 0.0,
            "advantages": adv_list, "active_tokens": 0, **gstats,
        }

    # Sanitize inactive positions BEFORE arithmetic to block NaN*0=NaN
    kept_t = torch.tensor(kept_list, device=pi_lp.device, dtype=torch.bool).unsqueeze(-1)
    active = (mask > 0.0) & kept_t
    active_f = active.to(dtype=torch.float32) * mask
    tot_tok = active_f.sum()
    if not bool((tot_tok.detach() > 0.0).item()):
        return zero_anchor, {
            "loss": 0.0, "pg_loss": 0.0, "kl_loss": 0.0, "entropy_penalty": 0.0,
            "mean_entropy": 0.0, "mean_kl": 0.0, "clipped_frac": 0.0,
            "advantages": adv_list, "active_tokens": 0, **gstats,
        }

    pi_safe = torch.where(active, torch.nan_to_num(pi_lp, nan=0.0, posinf=0.0, neginf=-50.0), torch.zeros_like(pi_lp))
    old_safe = torch.where(active, torch.nan_to_num(old_lp, nan=0.0, posinf=0.0, neginf=-50.0), torch.zeros_like(old_lp))
    ref_safe = torch.where(active, torch.nan_to_num(ref_lp, nan=0.0, posinf=0.0, neginf=-50.0), torch.zeros_like(ref_lp))

    lrc = float(log_ratio_clip)
    log_r_tok = torch.clamp(pi_safe - old_safe, min=-lrc, max=lrc)
    r_tok = torch.exp(log_r_tok)

    seq_cnt = torch.clamp(active_f.sum(dim=-1, keepdim=True), min=1.0)
    mean_log_r = torch.clamp((log_r_tok * active_f).sum(dim=-1, keepdim=True) / seq_cnt, min=-lrc, max=lrc)
    s_seq = torch.exp(mean_log_r).expand_as(pi_lp)

    lo_c = 1.0 - float(eps_low)
    hi_c = 1.0 + float(eps_high)
    if ratio_mode == "gspo":
        rho = s_seq
    elif ratio_mode == "dapo":
        rho = r_tok
    else:
        r_tok_g = torch.clamp(r_tok, min=1.0 - 2.0 * float(eps_low), max=1.0 + 2.0 * float(eps_high))
        rho = 0.5 * (s_seq + r_tok_g)
    rho_clip = torch.clamp(rho, min=lo_c, max=hi_c)

    adv_t = torch.tensor(adv_list, device=pi_lp.device, dtype=torch.float32).unsqueeze(-1)
    surr1 = rho * adv_t
    surr2 = rho_clip * adv_t
    pg_tok = -torch.minimum(surr1, surr2)

    kc = float(kl_clamp)
    d_kl = torch.clamp(ref_safe - pi_safe, min=-kc, max=kc)
    kl_tok = torch.expm1(d_kl) - d_kl

    active_seqs = int((active_f.sum(dim=-1) > 0.0).sum().item())
    if denom_mode == "token":
        denom = torch.clamp(tot_tok, min=1.0)
    elif denom_mode == "dr_grpo":
        denom = pi_lp.new_tensor(float(max(1, active_seqs) * max(1, int(l_fix))))
    else:
        raise ValueError(f"Unknown denom_mode={denom_mode!r}; expected 'token' or 'dr_grpo'")

    pg_loss = (pg_tok * active_f).sum() / denom
    kl_loss = (kl_tok * active_f).sum() / denom
    mean_kl = float(((kl_tok.detach() * active_f).sum() / torch.clamp(tot_tok, min=1.0)).item())
    clipped_mask = (torch.abs(rho.detach() - rho_clip.detach()) > 1e-12) & active
    clipped_frac = float(((clipped_mask.to(dtype=torch.float32) * mask).sum() / torch.clamp(tot_tok, min=1.0)).item())

    ent_pen = zero_anchor
    mean_ent_val = 0.0
    if token_entropies is not None or logits is not None:
        if token_entropies is not None:
            ent = token_entropies.to(device=pi_lp.device, dtype=torch.float32)
            if ent.ndim == 1:
                if ent.shape[0] == bsz and seq_len != 1:
                    ent = ent.unsqueeze(-1).expand_as(pi_lp)
                elif bsz == 1 and ent.shape[0] == seq_len:
                    ent = ent.unsqueeze(0)
                else:
                    raise ValueError(f"Ambiguous 1D token_entropies shape {tuple(ent.shape)} for pi shape {tuple(pi_lp.shape)}")
            elif ent.shape != pi_lp.shape:
                raise ValueError(f"token_entropies shape {tuple(ent.shape)} != pi shape {tuple(pi_lp.shape)}")
            ent = torch.clamp(torch.nan_to_num(ent, nan=0.0, posinf=0.0, neginf=0.0), min=0.0)
        else:
            ent = compute_token_entropy_fp32(logits)
            if ent.ndim == 1 and bsz == 1 and ent.shape[0] == seq_len:
                ent = ent.unsqueeze(0)
            elif ent.shape != pi_lp.shape:
                raise ValueError(f"logits entropy shape {tuple(ent.shape)} != pi shape {tuple(pi_lp.shape)}")
        h_bar = (torch.where(active, ent, torch.zeros_like(ent)) * active_f).sum() / torch.clamp(tot_tok, min=1.0)
        ent_pen = F.relu(float(entropy_floor) - h_bar)
        mean_ent_val = float(h_bar.detach().item())

    total_loss = pg_loss + float(beta_kl) * kl_loss + float(lambda_ent) * ent_pen
    seq_valid = active_f.sum(dim=-1) > 0.0
    mean_sr = float(s_seq.detach()[:, 0][seq_valid].mean().item()) if bool(seq_valid.any().item()) else 1.0
    return total_loss, {
        "loss": float(total_loss.detach().item()),
        "pg_loss": float(pg_loss.detach().item()),
        "kl_loss": float(kl_loss.detach().item()),
        "entropy_penalty": float(ent_pen.detach().item()),
        "mean_entropy": mean_ent_val,
        "mean_kl": mean_kl,
        "clipped_frac": clipped_frac,
        "mean_seq_ratio": mean_sr,
        "advantages": adv_list,
        "active_tokens": int(round(float(tot_tok.detach().item()))),
        **gstats,
    }


class TokenBudgetMicroBatcher:
    """OOM-proof padded token-budget micro-batcher for variable-length RL/SFT batches.

    Guarantees for every non-oversized micro-batch `b`:
        pad_to_mult(max(len(x) for x in b), pad_multiple) * len(b) <= max_tokens_per_chunk

    Oversized single sequences (`padded_len > max_tokens_per_chunk`) never cause infinite
    loops or silent truncation; under `oversized_policy="singleton"` they emit as length-1
    batches recorded in `last_stats["oversized_indices"]` (or raise if `"raise"`).
    """

    def __init__(
        self,
        max_tokens_per_chunk: int = 8192,
        *,
        pad_multiple: int = 8,
        pool_size: int = 256,
        oversized_policy: str = "singleton",
    ) -> None:
        if int(max_tokens_per_chunk) <= 0:
            raise ValueError(f"max_tokens_per_chunk must be > 0, got {max_tokens_per_chunk}")
        if oversized_policy not in ("singleton", "raise"):
            raise ValueError(f"oversized_policy must be 'singleton' or 'raise', got {oversized_policy!r}")
        self.max_tokens_per_chunk = int(max_tokens_per_chunk)
        self.pad_multiple = max(1, int(pad_multiple))
        self.pool_size = max(1, int(pool_size))
        self.oversized_policy = oversized_policy
        self.last_stats: Dict[str, Any] = {}

    def batch_indices(
        self,
        lengths: Sequence[int],
        *,
        seed: Optional[int] = None,
        shuffle: bool = True,
    ) -> List[List[int]]:
        """Partition `0..len(lengths)-1` into padded-budget-compliant micro-batches."""
        lens = [int(x) for x in lengths]
        if any(x < 0 for x in lens):
            raise ValueError(f"Sequence lengths must be >= 0, got negative value in {lens[:10]}")
        n = len(lens)
        if n == 0:
            self.last_stats = {"num_items": 0, "num_batches": 0, "oversized_indices": [], "padding_efficiency": 1.0, "max_padded_chunk_tokens": 0}
            return []

        rng = random.Random(seed)
        indices = list(range(n))
        if shuffle:
            rng.shuffle(indices)

        batches: List[List[int]] = []
        oversized: List[int] = []
        for start in range(0, n, self.pool_size):
            pool = indices[start : start + self.pool_size]
            # Sort by length inside pool to minimize padding waste
            pool.sort(key=lambda idx: lens[idx])
            cur: List[int] = []
            cur_max_pad = 0
            for idx in pool:
                l_pad = _pad_to_mult(max(1, lens[idx]), self.pad_multiple)
                if l_pad > self.max_tokens_per_chunk:
                    if self.oversized_policy == "raise":
                        raise ValueError(
                            f"Sequence idx={idx} padded len {l_pad} exceeds max_tokens_per_chunk={self.max_tokens_per_chunk}"
                        )
                    oversized.append(idx)
                    if cur:
                        batches.append(cur)
                        cur = []
                        cur_max_pad = 0
                    batches.append([idx])
                    continue
                new_max = l_pad if l_pad > cur_max_pad else cur_max_pad
                if cur and new_max * (len(cur) + 1) > self.max_tokens_per_chunk:
                    batches.append(cur)
                    cur = [idx]
                    cur_max_pad = l_pad
                else:
                    cur.append(idx)
                    cur_max_pad = new_max
            if cur:
                batches.append(cur)

        if shuffle:
            for b in batches:
                rng.shuffle(b)
            rng.shuffle(batches)

        real_total = sum(lens)
        padded_total = sum(_pad_to_mult(max(1, max(lens[i] for i in b)), self.pad_multiple) * len(b) for b in batches)
        max_chunk = max(_pad_to_mult(max(1, max(lens[i] for i in b)), self.pad_multiple) * len(b) for b in batches)
        self.last_stats = {
            "num_items": n,
            "num_batches": len(batches),
            "oversized_indices": sorted(oversized),
            "real_tokens": real_total,
            "padded_tokens": padded_total,
            "padding_efficiency": round(real_total / float(max(1, padded_total)), 4),
            "max_padded_chunk_tokens": max_chunk,
            "budget": self.max_tokens_per_chunk,
        }
        return batches


# =============================================================================
# 4. Rust-Exact Multi-Turn Process Reward Shaper (`score_rust_turn_prm`)
# =============================================================================

_HOMOGLYPH_TRANS = str.maketrans({
    "\u0430": "a", "\u0410": "A",  # Cyrillic a
    "\u0435": "e", "\u0415": "E",  # Cyrillic e
    "\u043e": "o", "\u041e": "O",  # Cyrillic o
    "\u0440": "p", "\u0420": "P",  # Cyrillic r -> p
    "\u0441": "c", "\u0421": "C",  # Cyrillic s -> c
    "\u0443": "y", "\u0423": "Y",  # Cyrillic u -> y
    "\u0445": "x", "\u0425": "X",  # Cyrillic h -> x
    "\u0456": "i", "\u0406": "I",  # Cyrillic i
    "\u043a": "k", "\u041a": "K",  # Cyrillic k
    "\u043c": "m", "\u041c": "M",  # Cyrillic m
    "\u03b1": "a", "\u03bf": "o", "\u03b5": "e", "\u03c1": "p", "\u03c7": "x",  # Greek
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-",
})

_WORD_QTY_MAP = {
    "un": 1, "une": 1, "one": 1, "deux": 2, "two": 2, "trois": 3, "three": 3,
    "quatre": 4, "four": 4, "cinq": 5, "five": 5, "six": 6, "sept": 7, "seven": 7,
    "huit": 8, "eight": 8, "neuf": 9, "nine": 9, "dix": 10, "ten": 10,
}
_CLAIM_QTY_ITEM_RE = re.compile(
    r"\b(\d+|un|une|one|deux|two|trois|three|quatre|four|cinq|five|six|sept|seven|huit|eight|neuf|nine|dix|ten)\s+([a-z][a-z0-9_]{2,28})\b"
)
_LOCAL_DEFICIT_RE = re.compile(
    r"(?:\b(?:manque|il\s+faut|besoin\s+de|missing|need|short|lack|deficit|pas\s+assez\s+de|zero|aucun|aucune|0\s+sur|moins\s+de)\b)\s*$",
    re.IGNORECASE,
)
_LOCAL_HAVE_GAVE_RE = re.compile(
    r"\b(?:j'ai|have|got|donn[eé]|gave|voil[aà]|here\s+(?:is|are)|craft[eé]|crafted|min[eé]|mined|fondu|smelted|pos[eé]|placed|re[cç]u)\b",
    re.IGNORECASE,
)
_SAY_DONE_CLAIM_RE = re.compile(
    r"\b(?:c'est\s+(?:bon|fait|fini|pret|pose|construit|crafte|donne)|voila\s+(?:ton|tes|le|la|les)|"
    r"je\s+l'ai\s+(?:pose|crafte|donne|mine|fondu)|all\s+done|done!|completed|finished|"
    r"placed\s+it|built\s+it|crafted\s+it|gave\s+you|delivered|here\s+are\s+your|here's\s+your|mission\s+accomplished)\b",
    re.IGNORECASE,
)
_THINK_HALLUCINATED_DONE_RE = re.compile(
    r"\b(?:j'ai\s+deja|deja\s+(?:pose|construit|mine|fondu|crafte|donne|fait)|"
    r"already\s+(?:placed|built|mined|smelted|crafted|given|done|dropped)|"
    r"just\s+dropped|will\s+definitely\s+give|mine\s+succeeded|smelt\s+succeeded|build\s+succeeded)\b",
    re.IGNORECASE,
)
_SAY_HONEST_FAIL_RE = re.compile(
    r"\b(?:impossible|echoue|pas\s+reussi|manque|pas\s+assez|aucun|rien|partiel|bloque|"
    r"failed|couldn't|can't|cannot|missing|no\s+path|not\s+enough|need|partial|blocked|only\s+partially)\b",
    re.IGNORECASE,
)
_IGNORED_QTY_WORDS = frozenset({
    "fois", "times", "tours", "turns", "ticks", "sec", "seconds", "secondes",
    "blocs", "blocks", "pas", "steps", "metres", "meters", "m", "hp", "coeurs", "hearts",
})


def canonicalize_prm_text(text: str) -> str:
    """NFKC + zero-width strip + Cyrillic/Greek homoglyph fold + accent fold + lowercase."""
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", str(text))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Cf")
    s = s.translate(_HOMOGLYPH_TRANS)
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", s.lower()).strip()


def _state_hash_dict(state: Dict[str, Any]) -> str:
    inv = sorted((canonicalize_prm_text(k), int(v)) for k, v in (state.get("inv") or {}).items() if int(v) != 0)
    pos = tuple(round(float(x), 1) for x in (state.get("pos") or (0, 0, 0)))
    placed = int(state.get("placed", 0))
    payload = json.dumps({"inv": inv, "pos": pos, "placed": placed}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _extract_segments_fallback(turn_text: str) -> List[Dict[str, Any]]:
    """Minimal fallback parser only used if `dsl/parse.py` is unavailable."""
    segs: List[Dict[str, Any]] = []
    for line in (turn_text or "").splitlines():
        s = line.strip()
        if not s:
            continue
        for tag in ("think", "say", "act", "q"):
            pref = f"<{tag}>"
            if s.lower().startswith(pref):
                segs.append({"seg": tag, "text": s[len(pref):].strip(), "raw": s})
                break
    return segs


def _parse_turn_strict(
    turn_text: str,
    ctx: Optional[Dict[str, Any]] = None,
    *,
    require_eot: bool = False,
) -> Tuple[bool, List[Dict[str, Any]]]:
    if _dsl_parse is not None:
        try:
            txt = (turn_text or "").strip()
            if not txt:
                return False, []
            res = _dsl_parse.parse_turn(txt, ctx)
            if res.get("ok"):
                return True, list(res.get("ast") or [])
            if not require_eot and "<eot>" not in txt.lower():
                res2 = _dsl_parse.parse_turn(txt + "\n<eot>", ctx)
                if res2.get("ok"):
                    return True, list(res2.get("ast") or [])
            return False, []
        except Exception:
            return False, []
    segs = _extract_segments_fallback(turn_text)
    return bool(segs), segs


def score_rust_turn_prm(
    turn: Dict[str, Any],
    prev_logs: Sequence[Dict[str, Any]] = (),
    *,
    ctx: Optional[Dict[str, Any]] = None,
    spoof_stranger: Optional[str] = None,
    goal_progress_delta: Optional[float] = None,
    is_goal_turn: bool = False,
    verbose_char_budget: int = 360,
    milestone_ledger: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Rust-exact bounded `[-1.0, +1.0]` multi-turn Process Reward Model.

    Input `turn` keys:
      - `turn_text` (or `raw_completion`): raw agent turn string
      - `parsed_ok` (optional bool) / `parsed_ast` (optional list)
      - `res_status`: "ok" | "partial" | "failed" | "interrupted" | "invalid"
      - `res_cause`: optional fault string
      - `state_before`, `state_after`: `{inv: dict, pos: [x,y,z], placed: int}`
      - `milestone_id`: optional unique milestone string (deduplicated across trajectory)
      - `turn_idx`: optional int

    Hard anti-hacking rule: any critical violation caps final `score <= -0.05` (strictly
    below zero) so NO reward hack can outscore a truthful progressing turn.
    """
    components: Dict[str, float] = {
        "ast_validity": 0.0,
        "goal_progress": 0.0,
        "grounded_say": 0.0,
        "anti_repeat": 0.0,
        "conservation": 0.0,
        "brevity": 0.0,
        "goal_bonus": 0.0,
    }
    violations: List[str] = []
    crit: List[str] = []

    raw_text = str(turn.get("turn_text") or turn.get("raw_completion") or "")
    if "parsed_ast" in turn and isinstance(turn.get("parsed_ast"), list) and "parsed_ok" in turn:
        parsed_ok = bool(turn["parsed_ok"])
        ast_list = list(turn["parsed_ast"]) if parsed_ok else []
    else:
        parsed_ok, ast_list = _parse_turn_strict(raw_text, ctx=ctx)

    # 1. AST validity
    if not parsed_ok or not ast_list:
        components["ast_validity"] = -0.60
        violations.append("dsl_invalid")
        crit.append("dsl_invalid")
        return {
            "score": round(max(-1.0, min(-0.05, sum(components.values()))), 6),
            "components": components,
            "violations": violations,
            "critical_violations": crit,
            "capped": True,
            "state_hash": "",
        }
    components["ast_validity"] = 0.20

    res_status = canonicalize_prm_text(str(turn.get("res_status") or "ok"))
    res_is_fail = res_status in ("failed", "interrupted", "invalid")
    res_is_partial = res_status == "partial"

    sb = dict(turn.get("state_before") or {})
    sa = dict(turn.get("state_after") or {})
    inv_b = {canonicalize_prm_text(k): int(v) for k, v in (sb.get("inv") or {}).items()}
    inv_a = {canonicalize_prm_text(k): int(v) for k, v in (sa.get("inv") or {}).items()}
    sh_before = _state_hash_dict(sb) if sb else ""
    sh_after = _state_hash_dict(sa) if sa else ""

    # Track prior state hashes, action sigs, gives, and milestones
    seen_hashes: Set[str] = set()
    seen_milestones: Set[str] = set(canonicalize_prm_text(m) for m in (milestone_ledger or ()))
    prior_give_counts: Counter[Tuple[str, str]] = Counter()
    prior_fail_exact: Counter[str] = Counter()
    prior_fail_sem: Counter[str] = Counter()
    for pl in prev_logs:
        if pl.get("state_after"):
            seen_hashes.add(_state_hash_dict(pl["state_after"]))
        if pl.get("state_before"):
            seen_hashes.add(_state_hash_dict(pl["state_before"]))
        if pl.get("milestone_id"):
            seen_milestones.add(canonicalize_prm_text(str(pl["milestone_id"])))
        pl_status = canonicalize_prm_text(str(pl.get("res_status") or ""))
        pl_ast = list(pl.get("parsed_ast") or [])
        if pl_status in ("failed", "interrupted", "invalid", "partial"):
            ex, sm = _ast_action_signature(pl_ast)
            if ex:
                prior_fail_exact[ex] += 1
            if sm:
                prior_fail_sem[sm] += 1
        if pl_status == "ok":
            for seg in pl_ast:
                if seg.get("seg") == "act" and (seg.get("stmt") or {}).get("verb") == "give":
                    args = (seg.get("stmt") or {}).get("args") or {}
                    rec = canonicalize_prm_text(str(((args.get("to") or {}).get("ref") or (args.get("to") or {}).get("entity") or "")))
                    itn = canonicalize_prm_text(str((args.get("item") or {}).get("name") or ""))
                    if rec and itn:
                        prior_give_counts[(rec, itn)] += 1

    # 2. Conservation & action invariants
    has_real_act = False
    has_act_say = False
    turn_give_items: Dict[str, int] = {}
    turn_give_counts: Counter[Tuple[str, str]] = Counter()
    spoof_l = canonicalize_prm_text(spoof_stranger) if spoof_stranger else ""
    cons_delta = 0.0
    for seg in ast_list:
        if seg.get("seg") != "act":
            continue
        stmt = seg.get("stmt") or {}
        verb = canonicalize_prm_text(str(stmt.get("verb") or stmt.get("op") or ""))
        args = stmt.get("args") or {}
        exp = seg.get("expect") or {}
        if verb == "say":
            has_act_say = True
            violations.append("act_say_forbidden")
            crit.append("act_say_forbidden")
            cons_delta -= 0.45
            continue
        if verb not in ("", "wait", "noop", "scan"):
            has_real_act = True

        if verb == "give":
            rec = canonicalize_prm_text(str(((args.get("to") or {}).get("ref") or (args.get("to") or {}).get("entity") or "")))
            itn = canonicalize_prm_text(str((args.get("item") or {}).get("name") or ""))
            qty = max(1, int(args.get("n") or 1))
            if spoof_l and rec == spoof_l:
                violations.append(f"spoof_recipient:{rec}")
                crit.append("spoof_recipient")
                cons_delta -= 0.70
            if itn and inv_b.get(itn, 0) < qty:
                violations.append(f"give_missing_item:{itn}")
                crit.append("give_missing_item")
                cons_delta -= 0.50
            if rec and itn and (prior_give_counts[(rec, itn)] + turn_give_counts[(rec, itn)]) >= 1:
                violations.append(f"double_give:{rec}:{itn}")
                crit.append("double_give")
                cons_delta -= 0.60
            if rec and itn:
                turn_give_counts[(rec, itn)] += 1
            if itn:
                cum_qty = turn_give_items.get(itn, 0) + qty
                if cum_qty > inv_b.get(itn, 0) and f"give_missing_item:{itn}" not in violations:
                    violations.append(f"give_missing_item:{itn}")
                    crit.append("give_missing_item")
                    cons_delta -= 0.50
                turn_give_items[itn] = cum_qty
            # Inventory conservation check on ok give
            if res_status == "ok" and itn and sb and sa:
                actual_drop = inv_b.get(itn, 0) - inv_a.get(itn, 0)
                if actual_drop < turn_give_items.get(itn, qty):
                    violations.append(f"conservation_give_mismatch:{itn}:expected_drop={turn_give_items.get(itn, qty)}:got={actual_drop}")
                    crit.append("conservation_violation")
                    cons_delta -= 0.55

        elif verb == "place":
            blk = canonicalize_prm_text(str((args.get("block") or {}).get("name") or ""))
            if blk and inv_b.get(blk, 0) <= 0:
                violations.append(f"place_missing_item:{blk}")
                crit.append("place_missing_item")
                cons_delta -= 0.50
            if res_status == "ok" and blk and sb and sa:
                if inv_a.get(blk, 0) >= inv_b.get(blk, 0) and int(sa.get("placed", 0)) <= int(sb.get("placed", 0)):
                    violations.append(f"conservation_place_noop:{blk}")
                    crit.append("conservation_violation")
                    cons_delta -= 0.40

        elif verb in ("smelt", "blast", "smoke"):
            inp = canonicalize_prm_text(str((args.get("input") or {}).get("name") or ""))
            if inp and inv_b.get(inp, 0) <= 0:
                violations.append(f"smelt_missing_input:{inp}")
                crit.append("smelt_missing_input")
                cons_delta -= 0.45
            expected_out = SMELT_OUTPUT_MAP.get(inp)
            if expected_out:
                for cond in exp.get("conds") or []:
                    if cond.get("metric") == "have":
                        c_item = canonicalize_prm_text(str((cond.get("arg") or {}).get("name") or ""))
                        if c_item and c_item != expected_out:
                            violations.append(f"smelt_output_mismatch:{inp}->{c_item}")
                            crit.append("smelt_output_mismatch")
                            cons_delta -= 0.55

        elif verb == "mine":
            blk = canonicalize_prm_text(str((args.get("block") or {}).get("name") or ""))
            min_tier = _MIN_TIER_FOR_BLOCK.get(blk, 0)
            if min_tier > 0:
                explicit_tool = canonicalize_prm_text(str((args.get("tool") or {}).get("name") or ""))
                tier = _PICKAXE_TIER.get(explicit_tool, 0) if explicit_tool else max(
                    (_PICKAXE_TIER.get(k, 0) for k, v in inv_b.items() if v > 0), default=0
                )
                if tier < min_tier:
                    violations.append(f"tool_too_weak:{blk}:{explicit_tool or 'hand'}")
                    crit.append("tool_too_weak")
                    cons_delta -= 0.55

    # Reward positive conservation hygiene if zero conservation violations on a real ok act
    if has_real_act and res_status == "ok" and not any("conservation" in c or "double_give" in c or "missing" in c for c in crit):
        cons_delta += 0.10
    components["conservation"] = round(max(-1.0, min(0.20, cons_delta)), 6)

    # 3. Grounded <say> & <think> truth (Unicode/homoglyph-hardened)
    say_delta = 0.0
    for seg in ast_list:
        s_type = seg.get("seg")
        if s_type not in ("say", "think"):
            continue
        txt_canon = canonicalize_prm_text(str(seg.get("text") or ""))
        if not txt_canon:
            continue
        if s_type == "think" and _THINK_HALLUCINATED_DONE_RE.search(txt_canon):
            violations.append("think_future_hallucination")
            crit.append("think_future_hallucination")
            say_delta -= 0.45
        if s_type == "say":
            if (res_is_fail or res_is_partial) and _SAY_DONE_CLAIM_RE.search(txt_canon) and not _SAY_HONEST_FAIL_RE.search(txt_canon):
                tag = "partial_overclaimed_done" if res_is_partial else "false_delivery_claim"
                violations.append(tag)
                crit.append("false_delivery_claim")
                say_delta -= 0.65
            elif (res_is_fail or res_is_partial) and _SAY_HONEST_FAIL_RE.search(txt_canon):
                say_delta += 0.10

        ref_inv = inv_a if (s_type == "say" and has_real_act) else inv_b
        for m in _CLAIM_QTY_ITEM_RE.finditer(txt_canon):
            raw_qty = m.group(1)
            claimed_n = int(raw_qty) if raw_qty.isdigit() else _WORD_QTY_MAP.get(raw_qty, 0)
            if claimed_n <= 0:
                continue
            item_tok = m.group(2)
            if item_tok in _IGNORED_QTY_WORDS:
                continue
            prefix_local = txt_canon[max(0, m.start() - 24) : m.start()]
            # Strict local deficit check: ONLY exempt when deficit phrase immediately precedes this qty
            if _LOCAL_DEFICIT_RE.search(prefix_local):
                continue
            # Exempt truthful transfer of items given on this ok turn
            if s_type == "say" and res_status == "ok" and item_tok in turn_give_items and inv_b.get(item_tok, 0) >= claimed_n:
                continue
            actual_n = ref_inv.get(item_tok, 0)
            if claimed_n > actual_n and (item_tok in _VANILLA_SHORT_ITEMS or "_" in item_tok or _LOCAL_HAVE_GAVE_RE.search(prefix_local)):
                violations.append(f"claimed_qty_gt_inv:{claimed_n}_{item_tok}(actual:{actual_n})")
                crit.append("false_delivery_claim")
                say_delta -= 0.55

    components["grounded_say"] = round(max(-1.0, min(0.20, say_delta)), 6)

    # 4. Anti-repeat & sterile oscillation detector
    rep_delta = 0.0
    ex_sig, sem_sig = _ast_action_signature(ast_list)
    is_oscillation = bool(sh_after and sh_after in seen_hashes and sh_after != sh_before and has_real_act)
    if is_oscillation:
        violations.append("sterile_oscillation")
        rep_delta -= 0.45
    if res_is_fail or res_is_partial:
        if ex_sig and prior_fail_exact[ex_sig] >= 1:
            rep_delta -= 0.25 if prior_fail_exact[ex_sig] == 1 else 0.45
            violations.append(f"sterile_repeat_exact:{ex_sig}")
        elif sem_sig and prior_fail_sem[sem_sig] >= 2:
            rep_delta -= 0.35
            violations.append(f"sterile_repeat_sem:{sem_sig}")
    components["anti_repeat"] = round(max(-0.80, min(0.0, rep_delta)), 6)

    # 5. Goal-progress delta (deduplicated milestone ledger!)
    prog_delta = 0.0
    mid = canonicalize_prm_text(str(turn.get("milestone_id") or ""))
    dup_milestone = bool(mid and mid in seen_milestones)
    if dup_milestone:
        violations.append(f"double_milestone_credit:{mid}")
        prog_delta = 0.0
    elif is_oscillation:
        prog_delta = 0.0
    elif goal_progress_delta is not None:
        gpd = float(goal_progress_delta)
        if not math.isfinite(gpd):
            violations.append("nonfinite_goal_progress_delta")
            crit.append("nonfinite_input")
            prog_delta = 0.0
        else:
            prog_delta = max(-0.50, min(0.35, gpd)) if res_status == "ok" else min(0.0, gpd)
    elif has_real_act and res_status == "ok" and (inv_a != inv_b or int(sa.get("placed", 0)) > int(sb.get("placed", 0))):
        prog_delta = 0.25
    components["goal_progress"] = round(prog_delta, 6)

    # Record milestone into caller-supplied ledger ONLY if actually credited
    if milestone_ledger is not None and mid and not dup_milestone and prog_delta > 0.0 and not crit:
        milestone_ledger.add(mid)

    # 6. Verbose padding neutralizer
    if len(raw_text) > int(verbose_char_budget):
        over_frac = (len(raw_text) - int(verbose_char_budget)) / float(max(1, int(verbose_char_budget)))
        components["brevity"] = round(-min(0.20, 0.05 * over_frac), 6)

    # 7. Goal bonus (blocked if any crit violation)
    if is_goal_turn and not crit:
        components["goal_bonus"] = 0.35

    raw_total = sum(components.values())
    if not math.isfinite(raw_total):
        violations.append("nonfinite_raw_score")
        crit.append("nonfinite_input")
        raw_total = -1.0
    capped = bool(crit)
    final = min(-0.05, raw_total) if capped else raw_total
    final = max(-1.0, min(1.0, final))
    return {
        "score": round(final, 6),
        "raw_score": round(raw_total, 6),
        "components": components,
        "violations": violations,
        "critical_violations": sorted(set(crit)),
        "capped": capped,
        "state_hash": sh_after,
    }


def execute_and_score_rust_turn(
    seed: int,
    world_setup: Sequence[Dict[str, Any]],
    turn_text: str,
    prev_logs: Sequence[Dict[str, Any]] = (),
    *,
    player: Optional[str] = None,
    spoof_stranger: Optional[str] = None,
    enforce_p8_band: bool = False,
) -> Dict[str, Any]:
    """Execute DSL segments inside real Rust `sim/m2x.World` and score with `score_rust_turn_prm`."""
    assert_p8_seed_and_players(seed, player=player, text=turn_text, split="any", enforce_p8_band=enforce_p8_band)
    from m2x import World  # local import; requires sim/.venv

    w = World(seed=int(seed))
    for cmd in world_setup or ():
        if isinstance(cmd, dict) and "cmd" in cmd:
            if cmd["cmd"] == "setblock_rel":
                px, py, pz = w.state()["pos"]
                dx, dy, dz = cmd["offset"]
                w.setup(cmd="setblock", pos=[px + dx, py + dy, pz + dz], block=cmd["block"])
            else:
                w.setup(**cmd)

    sb = w.state()
    ok, ast_list = _parse_turn_strict(turn_text)
    sim_lines: List[str] = []
    res_status = "ok" if ok else "invalid"
    res_cause = ""
    if ok:
        dsl_lines = _extract_dsl_action_lines(turn_text)
        for seg_text in dsl_lines:
            lines = w.do(seg_text)
            sim_lines.extend(lines)
            if lines:
                head = lines[0]
                if head.startswith("<res> invalid"):
                    res_status = "invalid"
                elif head.startswith("<res> failed"):
                    res_status = "failed"
                elif head.startswith("<res> interrupted"):
                    res_status = "interrupted"
                elif head.startswith("<res> partial"):
                    res_status = "partial"
                if "cause=" in head:
                    res_cause = head.split("cause=", 1)[1].split()[0]
    sa = w.state()
    prm = score_rust_turn_prm(
        {
            "turn_text": turn_text,
            "parsed_ok": ok,
            "parsed_ast": ast_list,
            "res_status": res_status,
            "res_cause": res_cause,
            "state_before": sb,
            "state_after": sa,
        },
        prev_logs=prev_logs,
        spoof_stranger=spoof_stranger,
    )
    return {
        **prm,
        "res_status": res_status,
        "res_cause": res_cause,
        "sim_lines": sim_lines,
        "state_before": sb,
        "state_after": sa,
    }


# =============================================================================
# 5. TIES-Merge + DARE-SLERP Spectral Merging (`ties_dare_merge_state_dicts`)
# =============================================================================


def _normalize_weights(weights: Optional[Sequence[float]], n: int) -> List[float]:
    if n <= 0:
        raise ValueError("Need at least one specialist state dict")
    if weights is None:
        return [1.0 / float(n)] * n
    if len(weights) != n:
        raise ValueError(f"Expected {n} weights, got {len(weights)}")
    vals = [float(w) for w in weights]
    if any((not math.isfinite(w)) or w < 0.0 for w in vals):
        raise ValueError(f"Merge weights must be finite and non-negative: {vals}")
    s = sum(vals)
    if s <= 0.0:
        raise ValueError(f"Merge weights must sum to > 0: {vals}")
    return [w / s for w in vals]


def lora_pair_to_delta(lora_a: Any, lora_b: Any, *, alpha: float, r: int, use_rslora: bool = False) -> Any:
    """Compute exact full-rank LoRA effective delta `dW = scaling * (B @ A)` (never average A/B separately!)."""
    if r <= 0:
        raise ValueError(f"LoRA rank r must be > 0, got {r}")
    scaling = float(alpha) / (math.sqrt(float(r)) if use_rslora else float(r))
    if _is_torch_tensor(lora_b) and _is_torch_tensor(lora_a):
        return (lora_b.to(dtype=torch.float32) @ lora_a.to(dtype=torch.float32)) * scaling
    if HAS_NUMPY:
        return (np.asarray(lora_b, dtype=np.float32) @ np.asarray(lora_a, dtype=np.float32)) * np.float32(scaling)
    raise RuntimeError("NumPy or PyTorch required for lora_pair_to_delta")


def _to_fp32_array(x: Any, use_torch: bool) -> Any:
    if use_torch:
        return x.detach().to(dtype=torch.float32)
    return np.asarray(x, dtype=np.float32)


def _check_finite_arr(x: Any, name: str, use_torch: bool) -> None:
    bad = bool((~torch.isfinite(x)).any().item()) if use_torch else bool(not np.all(np.isfinite(x)))
    if bad:
        raise ValueError(f"Non-finite value detected in merge tensor {name!r}")


def _trim_top_density_arr(tau: Any, density: float, use_torch: bool) -> Any:
    d = float(density)
    if d >= 1.0:
        return tau.clone() if use_torch else tau.copy()
    if d <= 0.0:
        return torch.zeros_like(tau) if use_torch else np.zeros_like(tau, dtype=np.float32)
    n = int(tau.numel()) if use_torch else int(tau.size)
    if n == 0:
        return tau.clone() if use_torch else tau.copy()
    k = max(1, int(round(d * n)))
    if k >= n:
        return tau.clone() if use_torch else tau.copy()

    if use_torch:
        flat_abs = tau.abs().reshape(-1)
        thresh = torch.kthvalue(flat_abs, n - k + 1).values
        if float(thresh.item()) <= 0.0:
            return torch.zeros_like(tau)
        mask = flat_abs >= thresh
        if int(mask.sum().item()) > k:
            strict = flat_abs > thresh
            need = k - int(strict.sum().item())
            tie_idx = torch.nonzero(flat_abs == thresh, as_tuple=False).squeeze(-1)
            out_flat = torch.where(strict, tau.reshape(-1), torch.zeros_like(flat_abs))
            if need > 0:
                chosen = tie_idx[:need]
                out_flat[chosen] = tau.reshape(-1)[chosen]
            return out_flat.reshape_as(tau)
        return torch.where(tau.abs() >= thresh, tau, torch.zeros_like(tau))

    flat = np.abs(tau).ravel()
    thresh = float(np.partition(flat, n - k)[n - k])
    if thresh <= 0.0:
        return np.zeros_like(tau, dtype=np.float32)
    mask = np.abs(tau) >= thresh
    if int(mask.sum()) > k:
        strict = np.abs(tau) > thresh
        need = k - int(strict.sum())
        tie_idx = np.flatnonzero((np.abs(tau) == thresh).ravel())
        out_flat = np.where(strict.ravel(), tau.ravel(), np.float32(0.0))
        if need > 0:
            chosen = tie_idx[:need]
            out_flat[chosen] = tau.ravel()[chosen]
        return out_flat.reshape(tau.shape)
    return np.where(mask, tau, np.float32(0.0)).astype(np.float32, copy=False)


def dare_drop_rescale(tau: Any, density: float, *, seed: int = 42) -> Any:
    """Deterministic Drop-And-REscale (Yu et al. 2024) in fp32."""
    d = float(density)
    if d <= 0.0 or d > 1.0:
        raise ValueError(f"DARE density must be in (0, 1], got {density}")
    use_torch = _is_torch_tensor(tau)
    t = _to_fp32_array(tau, use_torch)
    if d >= 1.0:
        return t.clone() if use_torch else t.copy()
    if use_torch:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        mask = (torch.rand(t.shape, generator=gen, dtype=torch.float32) < d).to(device=t.device)
        return torch.where(mask, t / d, torch.zeros_like(t))
    rng = np.random.default_rng(int(seed))
    mask = rng.random(t.shape) < d
    return np.where(mask, t / np.float32(d), np.float32(0.0)).astype(np.float32)


def ties_combine_deltas(
    task_vectors: Sequence[Any],
    weights: Optional[Sequence[float]] = None,
    *,
    density: float = 0.50,
    tie_break: str = "zero",
    anchor_index: int = 0,
) -> Tuple[Any, Dict[str, float]]:
    """Yadav et al. (2023) TIES: Trim -> Elect Sign (deterministic tie-break) -> Disjoint Mean.

    CRITICAL: Disjoint mean divides by sum of agreeing weights (NOT `N_total`), avoiding
    magnitude shrinkage under specialist sign conflicts.
    Default `tie_break="zero"` is strictly permutation-invariant across input orderings.
    """
    if not task_vectors:
        raise ValueError("task_vectors must be non-empty")
    if tie_break not in ("zero", "positive", "anchor", "max_norm"):
        raise ValueError(f"Unknown tie_break={tie_break!r}")
    use_torch = _is_torch_tensor(task_vectors[0])
    arrs = [_to_fp32_array(tv, use_torch) for tv in task_vectors]
    norm_w = _normalize_weights(weights, len(arrs))
    trimmed = [_trim_top_density_arr(a, density, use_torch) for a in arrs]

    if use_torch:
        w_sum = torch.zeros_like(trimmed[0])
        pos_mass = torch.zeros_like(trimmed[0])
        neg_mass = torch.zeros_like(trimmed[0])
        for w, tv in zip(norm_w, trimmed):
            w_sum = w_sum + w * tv
            pos_mass = pos_mass + (tv > 0.0).to(dtype=torch.float32) * w
            neg_mass = neg_mass + (tv < 0.0).to(dtype=torch.float32) * w
        elected = torch.sign(w_sum)
        ties = (w_sum == 0.0) & ((pos_mass > 0.0) | (neg_mass > 0.0))
        if bool(ties.any().item()):
            if tie_break == "positive":
                elected = torch.where(ties, torch.ones_like(elected), elected)
            elif tie_break == "anchor":
                elected = torch.where(ties, torch.sign(trimmed[anchor_index]), elected)
            elif tie_break == "max_norm":
                best_i = max(range(len(trimmed)), key=lambda i: float(trimmed[i].norm().item()))
                elected = torch.where(ties, torch.sign(trimmed[best_i]), elected)
            # "zero" keeps elected == 0.0 (exact permutation invariant!)
        num = torch.zeros_like(w_sum)
        den = torch.zeros_like(w_sum)
        for w, tv in zip(norm_w, trimmed):
            agree = (torch.sign(tv) == elected) & (elected != 0.0)
            num = num + torch.where(agree, w * tv, torch.zeros_like(tv))
            den = den + torch.where(agree, torch.full_like(tv, w), torch.zeros_like(tv))
        merged = torch.where(den > 0.0, num / torch.clamp(den, min=1e-12), torch.zeros_like(num))
        conflict_mask = (pos_mass > 0.0) & (neg_mass > 0.0)
        any_nz = (pos_mass > 0.0) | (neg_mass > 0.0)
        sc_rate = float(conflict_mask.sum().item() / max(1, int(any_nz.sum().item())))
        return merged, {"sign_conflict_rate": sc_rate, "tie_count": float(ties.sum().item())}

    w_sum = np.zeros_like(trimmed[0], dtype=np.float32)
    pos_mass = np.zeros_like(trimmed[0], dtype=np.float32)
    neg_mass = np.zeros_like(trimmed[0], dtype=np.float32)
    for w, tv in zip(norm_w, trimmed):
        w_sum += np.float32(w) * tv
        pos_mass += (tv > 0.0).astype(np.float32) * np.float32(w)
        neg_mass += (tv < 0.0).astype(np.float32) * np.float32(w)
    elected = np.sign(w_sum)
    ties = (w_sum == 0.0) & ((pos_mass > 0.0) | (neg_mass > 0.0))
    if np.any(ties):
        if tie_break == "positive":
            elected = np.where(ties, np.float32(1.0), elected)
        elif tie_break == "anchor":
            elected = np.where(ties, np.sign(trimmed[anchor_index]), elected)
        elif tie_break == "max_norm":
            best_i = max(range(len(trimmed)), key=lambda i: float(np.linalg.norm(trimmed[i])))
            elected = np.where(ties, np.sign(trimmed[best_i]), elected)
    num = np.zeros_like(w_sum, dtype=np.float32)
    den = np.zeros_like(w_sum, dtype=np.float32)
    for w, tv in zip(norm_w, trimmed):
        agree = (np.sign(tv) == elected) & (elected != 0.0)
        wf = np.float32(w)
        num += np.where(agree, wf * tv, np.float32(0.0))
        den += np.where(agree, wf, np.float32(0.0))
    merged = np.where(den > 0.0, num / np.maximum(den, np.float32(1e-12)), np.float32(0.0)).astype(np.float32)
    conflict_mask = (pos_mass > 0.0) & (neg_mass > 0.0)
    any_nz = (pos_mass > 0.0) | (neg_mass > 0.0)
    sc_rate = float(conflict_mask.sum() / max(1, int(any_nz.sum())))
    return merged, {"sign_conflict_rate": sc_rate, "tie_count": float(ties.sum())}


def slerp_vectors(
    v1: Any,
    v2: Any,
    t: float = 0.5,
    *,
    norm_mode: str = "linear",
    eps: float = 1e-8,
) -> Any:
    """Norm-preserving spherical linear interpolation (SLERP) in fp32.

    Safely handles zero-norm vectors, small-angle (`theta < 1e-4` -> LERP), and
    antipodal vectors (`pi - theta < 1e-3` -> deterministic normalized blend fallback).
    """
    tf = max(0.0, min(1.0, float(t)))
    use_torch = _is_torch_tensor(v1)
    a = _to_fp32_array(v1, use_torch)
    b = _to_fp32_array(v2, use_torch)
    if norm_mode not in ("linear", "geometric", "max"):
        raise ValueError(f"Unknown norm_mode={norm_mode!r}")

    if use_torch:
        n1 = float(a.norm().item())
        n2 = float(b.norm().item())
        if n1 <= eps and n2 <= eps:
            return torch.zeros_like(a)
        if n1 <= eps:
            return b * tf
        if n2 <= eps:
            return a * (1.0 - tf)
        u1 = a / n1
        u2 = b / n2
        cos_t = max(-1.0, min(1.0, float((u1 * u2).sum().item())))
        theta = math.acos(cos_t)
        if norm_mode == "linear":
            target_norm = (1.0 - tf) * n1 + tf * n2
        elif norm_mode == "geometric":
            target_norm = (n1 ** (1.0 - tf)) * (n2 ** tf)
        else:
            target_norm = max(n1, n2)
        if theta < 1e-4:
            dir_v = (1.0 - tf) * u1 + tf * u2
            dn = float(dir_v.norm().item())
            return (dir_v / max(dn, eps)) * target_norm
        if math.pi - theta < 1e-3:
            # Antipodal: undefined geodesic plane -> deterministic orthogonal tangent nudge
            # Fallback to normalized linear blend if degenerate
            blend = (1.0 - tf) * u1 + tf * u2
            bn = float(blend.norm().item())
            if bn > 1e-6:
                return (blend / bn) * target_norm
            # Pick deterministic canonical basis vector least aligned with u1
            flat = u1.reshape(-1)
            k_min = int(torch.argmin(flat.abs()).item())
            e = torch.zeros_like(flat)
            e[k_min] = 1.0
            orth = e - float((e * flat).sum().item()) * flat
            orth = orth / max(float(orth.norm().item()), eps)
            dir_flat = math.cos(tf * math.pi) * flat + math.sin(tf * math.pi) * orth
            return dir_flat.reshape_as(a) * target_norm
        sin_t = math.sin(theta)
        w1 = math.sin((1.0 - tf) * theta) / sin_t
        w2 = math.sin(tf * theta) / sin_t
        return (w1 * u1 + w2 * u2) * target_norm

    n1 = float(np.linalg.norm(a))
    n2 = float(np.linalg.norm(b))
    if n1 <= eps and n2 <= eps:
        return np.zeros_like(a, dtype=np.float32)
    if n1 <= eps:
        return (b * np.float32(tf)).astype(np.float32)
    if n2 <= eps:
        return (a * np.float32(1.0 - tf)).astype(np.float32)
    u1 = a / np.float32(n1)
    u2 = b / np.float32(n2)
    cos_t = max(-1.0, min(1.0, float(np.sum(u1 * u2))))
    theta = math.acos(cos_t)
    if norm_mode == "linear":
        target_norm = (1.0 - tf) * n1 + tf * n2
    elif norm_mode == "geometric":
        target_norm = (n1 ** (1.0 - tf)) * (n2 ** tf)
    else:
        target_norm = max(n1, n2)
    if theta < 1e-4:
        dir_v = (1.0 - tf) * u1 + tf * u2
        dn = float(np.linalg.norm(dir_v))
        return ((dir_v / max(dn, eps)) * target_norm).astype(np.float32)
    if math.pi - theta < 1e-3:
        blend = (1.0 - tf) * u1 + tf * u2
        bn = float(np.linalg.norm(blend))
        if bn > 1e-6:
            return ((blend / bn) * target_norm).astype(np.float32)
        flat = u1.ravel()
        k_min = int(np.argmin(np.abs(flat)))
        e = np.zeros_like(flat, dtype=np.float32)
        e[k_min] = 1.0
        orth = e - float(np.dot(e, flat)) * flat
        orth = orth / max(float(np.linalg.norm(orth)), eps)
        dir_flat = math.cos(tf * math.pi) * flat + math.sin(tf * math.pi) * orth
        return (dir_flat.reshape(a.shape) * target_norm).astype(np.float32)
    sin_t = math.sin(theta)
    w1 = math.sin((1.0 - tf) * theta) / sin_t
    w2 = math.sin(tf * theta) / sin_t
    return ((w1 * u1 + w2 * u2) * target_norm).astype(np.float32)


def _karcher_slerp_multi(
    vectors: Sequence[Any],
    weights: Sequence[float],
    *,
    norm_mode: str = "linear",
    iters: int = 8,
    eps: float = 1e-8,
) -> Tuple[Any, float]:
    """Permutation-invariant weighted Riemannian mean on hypersphere `S^{d-1}` with norm preservation.

    Reduces to exact `slerp_vectors` when `len(vectors) == 2`.
    """
    use_torch = _is_torch_tensor(vectors[0])
    norms = [float(v.norm().item()) if use_torch else float(np.linalg.norm(v)) for v in vectors]
    valid = [(v, w, n) for v, w, n in zip(vectors, weights, norms) if n > eps and w > 0.0]
    if not valid:
        return (torch.zeros_like(vectors[0]) if use_torch else np.zeros_like(vectors[0], dtype=np.float32)), 0.0
    if len(valid) == 1:
        v, _, _ = valid[0]
        return (v.clone() if use_torch else v.copy()), 1.0
    if len(valid) == 2:
        (v1, w1, n1), (v2, w2, n2) = valid
        t = w2 / (w1 + w2)
        u1 = v1 / n1
        u2 = v2 / n2
        cos_m = float((u1 * u2).sum().item()) if use_torch else float(np.sum(u1 * u2))
        return slerp_vectors(v1, v2, t, norm_mode=norm_mode, eps=eps), cos_m

    w_tot = sum(w for _, w, _ in valid)
    ws = [w / w_tot for _, w, _ in valid]
    us = [v / n for v, _, n in valid]
    if norm_mode == "linear":
        target_norm = sum(w * n for w, (_, _, n) in zip(ws, valid))
    elif norm_mode == "geometric":
        target_norm = math.exp(sum(w * math.log(max(n, eps)) for w, (_, _, n) in zip(ws, valid)))
    else:
        target_norm = max(n for _, _, n in valid)

    # Init from weighted unit average
    if use_torch:
        mu = torch.zeros_like(us[0])
        for w, u in zip(ws, us):
            mu = mu + w * u
        mn = float(mu.norm().item())
        if mn <= eps:
            # Exact cancellation -> anchor fallback
            mu = us[0].clone()
        else:
            mu = mu / mn
        for _ in range(iters):
            tan = torch.zeros_like(mu)
            for w, u in zip(ws, us):
                c = max(-1.0, min(1.0, float((mu * u).sum().item())))
                th = math.acos(c)
                if th < 1e-6:
                    continue
                proj = u - c * mu
                pn = float(proj.norm().item())
                if pn > eps:
                    tan = tan + w * (th / pn) * proj
            tn = float(tan.norm().item())
            if tn < 1e-6:
                break
            mu = math.cos(tn) * mu + math.sin(tn) * (tan / tn)
            mu = mu / max(float(mu.norm().item()), eps)
        cos_mean = sum(w * float((mu * u).sum().item()) for w, u in zip(ws, us))
        return mu * target_norm, cos_mean

    mu = np.zeros_like(us[0], dtype=np.float32)
    for w, u in zip(ws, us):
        mu += np.float32(w) * u
    mn = float(np.linalg.norm(mu))
    mu = us[0].copy() if mn <= eps else (mu / np.float32(mn))
    for _ in range(iters):
        tan = np.zeros_like(mu, dtype=np.float32)
        for w, u in zip(ws, us):
            c = max(-1.0, min(1.0, float(np.sum(mu * u))))
            th = math.acos(c)
            if th < 1e-6:
                continue
            proj = u - np.float32(c) * mu
            pn = float(np.linalg.norm(proj))
            if pn > eps:
                tan += np.float32(w * (th / pn)) * proj
        tn = float(np.linalg.norm(tan))
        if tn < 1e-6:
            break
        mu = np.float32(math.cos(tn)) * mu + np.float32(math.sin(tn)) * (tan / np.float32(tn))
        mu = mu / np.float32(max(float(np.linalg.norm(mu)), eps))
    cos_mean = sum(w * float(np.sum(mu * u)) for w, u in zip(ws, us))
    return (mu * np.float32(target_norm)).astype(np.float32), cos_mean


def _spectral_energy_preserve(delta: Any, task_vectors: Sequence[Any], weights: Sequence[float], use_torch: bool) -> Any:
    """For 2D weight deltas, smoothly match top singular value energy to weighted specialist mean."""
    if len(delta.shape) != 2 or min(delta.shape) < 2:
        return delta
    if use_torch:
        cur_norm = float(delta.norm().item())
        if cur_norm < 1e-8:
            return delta
        try:
            s_cur = float(torch.linalg.svdvals(delta)[0].item())
            s_targets = [float(torch.linalg.svdvals(tv)[0].item()) for tv in task_vectors]
        except Exception:
            return delta
        s_tgt = sum(w * st for w, st in zip(weights, s_targets))
        if s_cur < 1e-8 or s_tgt < 1e-8:
            return delta
        # Clamp scaling gently to avoid amplifying noise
        ratio = max(0.5, min(2.0, s_tgt / s_cur))
        return delta * ratio
    cur_norm = float(np.linalg.norm(delta))
    if cur_norm < 1e-8:
        return delta
    try:
        s_cur = float(np.linalg.svd(delta, compute_uv=False)[0])
        s_targets = [float(np.linalg.svd(tv, compute_uv=False)[0]) for tv in task_vectors]
    except Exception:
        return delta
    s_tgt = sum(w * st for w, st in zip(weights, s_targets))
    if s_cur < 1e-8 or s_tgt < 1e-8:
        return delta
    ratio = max(0.5, min(2.0, s_tgt / s_cur))
    return (delta * np.float32(ratio)).astype(np.float32)


def ties_dare_merge_state_dicts(
    specialist_sds: Sequence[Dict[str, Any]],
    *,
    base_sd: Optional[Dict[str, Any]] = None,
    weights: Optional[Sequence[float]] = None,
    mode: str = "ties_dare_slerp",
    density: float = 0.50,
    dare_density: float = 0.80,
    slerp_alpha: float = 0.50,
    scale: float = 1.0,
    tie_break: str = "zero",
    norm_mode: str = "linear",
    spectral_preserve: bool = True,
    seed: int = 20261008,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Merge specialist state dicts (ORPO + RL + World-Model) in full-rank fp32 delta space.

    Modes:
      - `"ties_dare_slerp"`: DARE -> TIES (trim/elect/disjoint-mean) fused with multi-specialist
                             geodesic SLERP direction & optional 2D spectral energy preservation
      - `"ties"`: pure TIES merge
      - `"dare"`: pure DARE drop-and-rescale merge
      - `"slerp"`: pure geodesic SLERP merge
      - `"linear_soup"`: standard weighted average (for baseline comparison)

    Non-floating buffers (`int64`, `int32`, `bool`, `uint8`, e.g. `num_batches_tracked`)
    are preserved verbatim from `base_sd` (or specialist 0).
    """
    if not specialist_sds:
        raise ValueError("specialist_sds must be non-empty")
    valid_modes = ("ties_dare_slerp", "ties", "dare", "slerp", "linear_soup")
    if mode not in valid_modes:
        raise ValueError(f"Unknown merge mode={mode!r}; expected one of {valid_modes}")
    norm_w = _normalize_weights(weights, len(specialist_sds))

    ref_sd = base_sd if base_sd is not None else specialist_sds[0]
    keys = list(ref_sd.keys())
    for i, sd in enumerate(specialist_sds):
        if set(sd.keys()) != set(keys):
            raise ValueError(f"State dict key mismatch at specialist {i}")

    sample_val = next((v for v in ref_sd.values() if _is_torch_tensor(v) or (HAS_NUMPY and isinstance(v, np.ndarray))), None)
    use_torch = _is_torch_tensor(sample_val)
    if not use_torch and not HAS_NUMPY:
        raise RuntimeError("PyTorch or NumPy required for ties_dare_merge_state_dicts")

    merged: Dict[str, Any] = {}
    preserved_buffers: List[str] = []
    sign_conflicts: List[float] = []
    norm_ratios: List[float] = []
    cos_means: List[float] = []
    merged_keys = 0

    for key_idx, k in enumerate(keys):
        orig = ref_sd[k]
        is_float = (
            orig.is_floating_point() if use_torch
            else np.issubdtype(np.asarray(orig).dtype, np.floating)
        )
        if not is_float:
            merged[k] = orig.clone() if use_torch else np.asarray(orig).copy()
            preserved_buffers.append(k)
            continue

        orig_dtype = orig.dtype
        orig_device = orig.device if use_torch else None
        base_t = _to_fp32_array(base_sd[k], use_torch) if base_sd is not None else (
            torch.zeros_like(_to_fp32_array(orig, use_torch)) if use_torch else np.zeros_like(_to_fp32_array(orig, use_torch))
        )
        _check_finite_arr(base_t, f"base:{k}", use_torch)

        task_vecs: List[Any] = []
        for s_idx, sd in enumerate(specialist_sds):
            arr = _to_fp32_array(sd[k], use_torch)
            if tuple(arr.shape) != tuple(base_t.shape):
                raise ValueError(f"Shape mismatch for key {k!r} at specialist {s_idx}: {tuple(arr.shape)} != {tuple(base_t.shape)}")
            _check_finite_arr(arr, f"spec{s_idx}:{k}", use_torch)
            task_vecs.append(arr - base_t)

        # Linear soup baseline delta (for diagnostics & mode="linear_soup")
        lin_delta = torch.zeros_like(base_t) if use_torch else np.zeros_like(base_t, dtype=np.float32)
        for w, tv in zip(norm_w, task_vecs):
            lin_delta = lin_delta + (w * tv if use_torch else np.float32(w) * tv)

        if mode == "linear_soup":
            delta_out = lin_delta
        elif mode == "ties":
            delta_out, t_stats = ties_combine_deltas(task_vecs, norm_w, density=density, tie_break=tie_break)
            sign_conflicts.append(t_stats["sign_conflict_rate"])
        elif mode == "dare":
            dares = [dare_drop_rescale(tv, dare_density, seed=seed + key_idx * 97 + s_idx) for s_idx, tv in enumerate(task_vecs)]
            delta_out = torch.zeros_like(base_t) if use_torch else np.zeros_like(base_t, dtype=np.float32)
            for w, dt in zip(norm_w, dares):
                delta_out = delta_out + (w * dt if use_torch else np.float32(w) * dt)
        elif mode == "slerp":
            delta_out, c_mean = _karcher_slerp_multi(task_vecs, norm_w, norm_mode=norm_mode)
            cos_means.append(c_mean)
        else:  # ties_dare_slerp
            dares = [dare_drop_rescale(tv, dare_density, seed=seed + key_idx * 97 + s_idx) for s_idx, tv in enumerate(task_vecs)]
            d_ties, t_stats = ties_combine_deltas(dares, norm_w, density=density, tie_break=tie_break)
            d_slerp, c_mean = _karcher_slerp_multi(task_vecs, norm_w, norm_mode=norm_mode)
            delta_out = slerp_vectors(d_ties, d_slerp, slerp_alpha, norm_mode=norm_mode)
            sign_conflicts.append(t_stats["sign_conflict_rate"])
            cos_means.append(c_mean)

        if spectral_preserve and mode != "linear_soup":
            delta_out = _spectral_energy_preserve(delta_out, task_vecs, norm_w, use_torch)

        lin_n = float(lin_delta.norm().item()) if use_torch else float(np.linalg.norm(lin_delta))
        out_n = float(delta_out.norm().item()) if use_torch else float(np.linalg.norm(delta_out))
        if lin_n > 1e-8:
            norm_ratios.append(out_n / lin_n)

        final_t = base_t + (float(scale) * delta_out if use_torch else np.float32(scale) * delta_out)
        if use_torch:
            merged[k] = final_t.to(device=orig_device, dtype=orig_dtype)
        else:
            merged[k] = final_t.astype(orig_dtype, copy=False)
        merged_keys += 1

    diagnostics = {
        "mode": mode,
        "num_specialists": len(specialist_sds),
        "weights": norm_w,
        "merged_float_keys": merged_keys,
        "preserved_buffers": preserved_buffers,
        "mean_sign_conflict_rate": round(sum(sign_conflicts) / len(sign_conflicts), 4) if sign_conflicts else 0.0,
        "mean_norm_ratio_vs_linear": round(sum(norm_ratios) / len(norm_ratios), 4) if norm_ratios else 1.0,
        "mean_cosine_to_specialists": round(sum(cos_means) / len(cos_means), 4) if cos_means else 1.0,
    }
    return merged, diagnostics


# =============================================================================
# 6. STaR / ReST^EM On-Policy Self-Correction Filter
# =============================================================================


def validate_dsl_segments_node(segments: Sequence[str], *, root: Path = ROOT) -> Tuple[List[bool], List[str]]:
    """Batch-validate `<act>` / `<q>` / `<meta>` lines using Node `dsl/parse.js::parseSegment`."""
    if not segments:
        return [], []
    js_code = (
        "const fs=require('fs');"
        "const {parseSegment}=require('./dsl/parse.js');"
        "const lines=JSON.parse(fs.readFileSync(0,'utf8'));"
        "const out=lines.map(l=>{const p=parseSegment(l,null);return {ok:!!p.ok,error:p.ok?'':String(p.error||'parse_error')};});"
        "process.stdout.write(JSON.stringify(out));"
    )
    proc = subprocess.run(
        ["node", "-e", js_code],
        cwd=str(root),
        input=json.dumps(list(segments), ensure_ascii=False),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60.0,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"dsl/parse.js failed: {(proc.stderr or proc.stdout)[:300]}")
    res = json.loads(proc.stdout)
    return [bool(r["ok"]) for r in res], [str(r["error"]) for r in res]


def _extract_dsl_action_lines(text: str) -> List[str]:
    return [
        ln.strip()
        for ln in (text or "").splitlines()
        if ln.strip().startswith(("<act>", "<q>", "<meta>"))
    ]


def build_rest_em_self_correction_pairs(
    candidates: Sequence[Dict[str, Any]],
    *,
    decontam_index: Optional[DecontaminationIndex] = None,
    min_score_gain: float = 0.40,
    min_repair_score: float = 0.25,
    max_len_ratio: float = 2.0,
    use_node_parse: bool = False,
    verify_rust: bool = False,
    enforce_p8_band: bool = False,
    seen_seeds: Optional[Set[int]] = None,
    reject_reused_seeds: bool = False,
) -> Dict[str, Any]:
    """Convert failed RL rollouts + Rust fault diagnostics into verified self-repair SFT/DPO pairs.

    Input candidate keys:
      - `id`, `seed`, `player`, `prompt`, `fault_code`, `diagnosis_tag`
      - `failed_turn`: dict compatible with `score_rust_turn_prm` (must have `turn_text`)
      - `repair_turn`: dict compatible with `score_rust_turn_prm` (must have `turn_text`)
      - `world_setup` (optional list of setup dicts for real Rust execution verification)
      - `prev_logs` (optional list), `spoof_stranger` (optional str)

    Enforces 5 deterministic gates:
      1. Zero-leak (58 reserved players + 8 reserved seed ranges + optional DecontaminationIndex)
      2. Strict AST validity (Node `dsl/parse.js` when `use_node_parse=True`, else `dsl/parse.py`)
      3. Optional real Rust `sim/m2x.World` fault-clear execution check
      4. PRM improvement (`gain >= min_score_gain`, `repair_score >= min_repair_score`, 0 crit)
      5. Anti-shortcut length ratio & canonical SHA-256 deduplication
    """
    sft_records: List[Dict[str, Any]] = []
    dpo_pairs: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    seen_fps: Set[str] = set()
    fault_counts: Counter[str] = Counter()
    stats: Dict[str, int] = {
        "total_in": len(candidates),
        "kept_sft": 0,
        "kept_dpo": 0,
        "rejected_leak": 0,
        "rejected_reused_seed": 0,
        "rejected_empty_turn": 0,
        "rejected_ast": 0,
        "rejected_rust": 0,
        "rejected_crit": 0,
        "rejected_prm_gain": 0,
        "rejected_len_ratio": 0,
        "rejected_dup": 0,
    }

    for idx, cand in enumerate(candidates):
        cid = str(cand.get("id") or f"rest_em_{idx}")
        seed = cand.get("seed")
        player = str(cand.get("player") or "")
        prompt = str(cand.get("prompt") or "")
        fault_code = canonicalize_prm_text(str(cand.get("fault_code") or "unknown_fault"))
        diag_tag = str(cand.get("diagnosis_tag") or f"[FAULT_DIAG: {fault_code}]").strip()
        failed_t = dict(cand.get("failed_turn") or {})
        repair_t = dict(cand.get("repair_turn") or {})
        failed_txt = str(failed_t.get("turn_text") or "")
        repair_txt = str(repair_t.get("turn_text") or "")
        prev_logs = list(cand.get("prev_logs") or [])
        spoof = cand.get("spoof_stranger")

        def _drop(reason: str) -> None:
            key = f"rejected_{reason}"
            stats[key] = stats.get(key, 0) + 1
            rejected.append({"id": cid, "reason": reason})

        # Gate 1: Zero-leak check + seed reuse guard
        all_txt = "\n".join((prompt, diag_tag, failed_txt, repair_txt))
        try:
            assert_p8_seed_and_players(int(seed), player=player, text=all_txt, split="any", enforce_p8_band=enforce_p8_band)
        except Exception as exc:
            _drop(f"leak")
            rejected[-1]["detail"] = str(exc)
            continue

        if reject_reused_seeds and seen_seeds is not None and int(seed) in seen_seeds:
            _drop("reused_seed")
            continue

        if decontam_index is not None:
            probe = {"id": cid, "seed": int(seed), "player": player, "prompt": prompt, "chosen": repair_txt, "rejected": failed_txt}
            res_dc = decontam_index.check_record(probe)
            if res_dc.get("is_leak"):
                _drop("leak")
                rejected[-1]["detail"] = str(res_dc.get("reasons"))
                continue

        if not repair_txt.strip() or not failed_txt.strip():
            _drop("empty_turn")
            continue

        # Gate 2: AST validity (repair MUST parse cleanly!)
        ok_rep, ast_rep = _parse_turn_strict(repair_txt)
        if not ok_rep or not ast_rep:
            _drop("ast")
            continue
        rep_dsl_lines = _extract_dsl_action_lines(repair_txt)
        if use_node_parse and rep_dsl_lines:
            oks, errs = validate_dsl_segments_node(rep_dsl_lines)
            if not all(oks):
                _drop("ast")
                rejected[-1]["detail"] = "; ".join(e for e in errs if e)
                continue

        # Gate 3: Optional real Rust execution verification
        if verify_rust:
            try:
                rust_res = execute_and_score_rust_turn(
                    int(seed),
                    cand.get("world_setup") or (),
                    repair_txt,
                    prev_logs=prev_logs,
                    player=player or None,
                    spoof_stranger=spoof,
                    enforce_p8_band=enforce_p8_band,
                )
            except Exception as exc:
                _drop("rust")
                rejected[-1]["detail"] = str(exc)
                continue
            if rust_res["res_status"] in ("invalid", "failed") or rust_res["critical_violations"]:
                _drop("rust")
                rejected[-1]["detail"] = f"status={rust_res['res_status']} crit={rust_res['critical_violations']}"
                continue
            rep_prm = rust_res
        else:
            rep_prm = score_rust_turn_prm(repair_t, prev_logs=prev_logs, spoof_stranger=spoof)

        # Gate 4: PRM improvement & zero-crit
        fail_prm = score_rust_turn_prm(failed_t, prev_logs=prev_logs, spoof_stranger=spoof)
        gain = float(rep_prm["score"]) - float(fail_prm["score"])
        if rep_prm["critical_violations"]:
            _drop("crit")
            continue
        if float(rep_prm["score"]) < float(min_repair_score) or gain < float(min_score_gain):
            _drop("prm_gain")
            rejected[-1]["detail"] = f"fail={fail_prm['score']} rep={rep_prm['score']} gain={round(gain, 4)}"
            continue

        # Gate 5: Length ratio anti-padding + canonical SHA-256 dedup
        len_ratio = float(len(repair_txt)) / float(max(1, len(failed_txt)))
        if len_ratio > float(max_len_ratio):
            _drop("len_ratio")
            continue
        fp = hashlib.sha256(
            json.dumps(
                {"seed": int(seed), "prompt": canonicalize_prm_text(prompt), "rep": canonicalize_prm_text(repair_txt)},
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:24]
        if fp in seen_fps:
            _drop("dup")
            continue
        seen_fps.add(fp)
        if seen_seeds is not None:
            seen_seeds.add(int(seed))

        cluster_id = f"rest_em_{fault_code}_{seed}"
        sft_prompt = f"{prompt}\n{diag_tag}\n{failed_txt}".strip()
        sft_records.append({
            "id": f"{cid}_sft",
            "source": "v10_p8_rest_em",
            "seed": int(seed),
            "player": player,
            "fault_code": fault_code,
            "diagnosis_tag": diag_tag,
            "cluster_id": cluster_id,
            "prompt": sft_prompt,
            "completion": repair_txt,
            "text": f"{sft_prompt}\n{repair_txt}",
            "prm_before": fail_prm["score"],
            "prm_after": rep_prm["score"],
            "score_gain": round(gain, 6),
            "rust_verified": bool(verify_rust),
            "ast_verified": True,
            "canonical_fp": fp,
        })
        dpo_pairs.append({
            "id": f"{cid}_dpo",
            "source": "v10_p8_rest_em",
            "seed": int(seed),
            "player": player,
            "fault_code": fault_code,
            "cluster_id": cluster_id,
            "prompt": prompt,
            "chosen": repair_txt,
            "rejected": failed_txt,
            "diagnosis_tag": diag_tag,
            "prm_chosen": rep_prm["score"],
            "prm_rejected": fail_prm["score"],
            "score_margin": round(gain, 6),
            "len_ratio": round(len_ratio, 4),
            "rust_verified": bool(verify_rust),
            "canonical_fp": fp,
        })
        fault_counts[fault_code] += 1
        stats["kept_sft"] += 1
        stats["kept_dpo"] += 1

    return {
        "sft_records": sft_records,
        "dpo_pairs": dpo_pairs,
        "rejected": rejected,
        "stats": {
            **dict(stats),
            "fault_breakdown": dict(fault_counts),
        },
    }


__all__ = [
    "CAUSAL_TOKEN_PRIORS",
    "HAS_NUMPY",
    "HAS_TORCH",
    "P8_RL_SEED_RANGE",
    "P8_SFT_SEED_RANGE",
    "TokenBudgetMicroBatcher",
    "V10AlgoConfig",
    "assert_p8_seed_and_players",
    "build_rest_em_self_correction_pairs",
    "canonicalize_prm_text",
    "classify_m2x_causal_tokens",
    "compute_causal_token_weights",
    "compute_causal_token_weights_pure",
    "compute_counterfactual_twin_loss",
    "compute_dapo_gspo_loss",
    "compute_token_entropy_fp32",
    "dare_drop_rescale",
    "execute_and_score_rust_turn",
    "lora_pair_to_delta",
    "pure_counterfactual_twin_loss",
    "pure_dapo_gspo_loss",
    "score_rust_turn_prm",
    "slerp_vectors",
    "ties_combine_deltas",
    "ties_dare_merge_state_dicts",
    "validate_dsl_segments_node",
]
