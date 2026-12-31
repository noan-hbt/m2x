"""M2X-LUMEN Squad S2 — Hint-Annealed GRPO, Token-Level Counterfactual Rust-PRM,
Native Groupwise QAT-STE, and AlphaZero Dream Distillation.

Zero external dependencies outside PyTorch + Python stdlib.
When PyTorch is unavailable (e.g. lightweight offline `sim/.venv` CI), a compact
pure-Python reverse-mode autograd fallback preserves exact mathematical parity so
every unit test executes offline with real `.backward()` gradients and STE flow.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import re
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - lightweight offline env without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False


# =============================================================================
# Lightweight Pure-Python Reverse-Mode Autograd Fallback (ONLY when torch=None)
# =============================================================================


def _shape_of(data: Any) -> Tuple[int, ...]:
    if isinstance(data, (list, tuple)):
        if len(data) == 0:
            return (0,)
        return (len(data),) + _shape_of(data[0])
    return ()


def _flatten(data: Any) -> List[float]:
    if isinstance(data, (list, tuple)):
        out: List[float] = []
        for item in data:
            out.extend(_flatten(item))
        return out
    return [float(data)]


def _unflatten(flat: Sequence[Any], shape: Tuple[int, ...]) -> Any:
    if len(shape) == 0:
        return flat[0]
    if len(shape) == 1:
        return list(flat[: shape[0]])
    stride = 1
    for d in shape[1:]:
        stride *= d
    return [
        _unflatten(flat[i * stride : (i + 1) * stride], shape[1:])
        for i in range(shape[0])
    ]


class _PyTensor:
    """Minimal reverse-mode autograd tensor used ONLY when PyTorch is absent."""

    def __init__(
        self,
        data: Any,
        *,
        requires_grad: bool = False,
        dtype: str = "float32",
        _children: Tuple["_PyTensor", ...] = (),
        _backward: Optional[Callable[[], None]] = None,
    ) -> None:
        if isinstance(data, _PyTensor):
            self.shape = data.shape
            self._flat = list(data._flat)
        elif isinstance(data, (list, tuple)):
            self.shape = _shape_of(data)
            self._flat = _flatten(data)
        else:
            self.shape = ()
            self._flat = [float(data)]
        self.dtype = dtype
        self.requires_grad = bool(requires_grad)
        self.grad: Optional["_PyTensor"] = None
        self._children = _children
        self._backward_fn = _backward

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def numel(self) -> int:
        return len(self._flat)

    def __len__(self) -> int:
        return self.shape[0] if self.shape else 0

    def __getitem__(self, idx: Any) -> Any:
        nested = self.tolist()
        val = nested[idx]
        if isinstance(val, list):
            return _PyTensor(val, dtype=self.dtype)
        return _PyTensor(val, dtype=self.dtype)

    def item(self) -> Any:
        if len(self._flat) != 1:
            raise ValueError(f"item() requires 1 element, got {len(self._flat)}")
        return bool(self._flat[0]) if self.dtype == "bool" else float(self._flat[0])

    def tolist(self) -> Any:
        vals: Sequence[Any] = [bool(x) for x in self._flat] if self.dtype == "bool" else self._flat
        return _unflatten(vals, self.shape)

    def detach(self) -> "_PyTensor":
        return _PyTensor(_unflatten(list(self._flat), self.shape), requires_grad=False, dtype=self.dtype)

    def clone(self) -> "_PyTensor":
        return _PyTensor(
            _unflatten(list(self._flat), self.shape),
            requires_grad=self.requires_grad,
            dtype=self.dtype,
        )

    def float(self) -> "_PyTensor":
        return self

    def zero_grad(self) -> None:
        self.grad = None

    def sum(self) -> "_PyTensor":
        out = _PyTensor(sum(self._flat), requires_grad=self.requires_grad, _children=(self,))

        def _bw() -> None:
            if self.requires_grad and out.grad is not None:
                g = out.grad._flat[0]
                self._accumulate_grad([g] * len(self._flat))

        out._backward_fn = _bw
        return out

    def mean(self) -> "_PyTensor":
        n = max(len(self._flat), 1)
        out = _PyTensor(sum(self._flat) / n, requires_grad=self.requires_grad, _children=(self,))

        def _bw() -> None:
            if self.requires_grad and out.grad is not None:
                g = out.grad._flat[0] / n
                self._accumulate_grad([g] * len(self._flat))

        out._backward_fn = _bw
        return out

    def abs(self) -> "_PyTensor":
        out = _PyTensor(
            _unflatten([abs(x) for x in self._flat], self.shape),
            requires_grad=self.requires_grad,
            _children=(self,),
        )

        def _bw() -> None:
            if self.requires_grad and out.grad is not None:
                grads = [
                    og * (1.0 if x > 0 else (-1.0 if x < 0 else 0.0))
                    for x, og in zip(self._flat, out.grad._flat)
                ]
                self._accumulate_grad(grads)

        out._backward_fn = _bw
        return out

    def max(self) -> "_PyTensor":
        return _PyTensor(max(self._flat) if self._flat else 0.0)

    def _accumulate_grad(self, vals: List[float]) -> None:
        if self.grad is None:
            self.grad = _PyTensor(_unflatten(list(vals), self.shape), requires_grad=False)
        else:
            self.grad._flat = [a + b for a, b in zip(self.grad._flat, vals)]

    def backward(self) -> None:
        if len(self._flat) != 1:
            raise RuntimeError("backward() requires a scalar tensor")
        topo: List[_PyTensor] = []
        visited: set[int] = set()

        def _build(node: _PyTensor) -> None:
            nid = id(node)
            if nid not in visited:
                visited.add(nid)
                for ch in node._children:
                    _build(ch)
                topo.append(node)

        _build(self)
        self.grad = _PyTensor(1.0)
        for node in reversed(topo):
            if node._backward_fn is not None:
                node._backward_fn()

    def _binop_prep(self, other: Any) -> Tuple["_PyTensor", List[float], List[float], Tuple[int, ...]]:
        if not isinstance(other, _PyTensor):
            other_t = _PyTensor(float(other), requires_grad=False)
        else:
            other_t = other
        if self.shape == other_t.shape:
            return other_t, self._flat, other_t._flat, self.shape
        if other_t.shape == ():
            return other_t, self._flat, [other_t._flat[0]] * len(self._flat), self.shape
        if self.shape == ():
            return other_t, [self._flat[0]] * len(other_t._flat), other_t._flat, other_t.shape
        # Broadcast [B, 1] with [B, T]
        if len(self.shape) == 2 and len(other_t.shape) == 2:
            if self.shape[0] == other_t.shape[0] and other_t.shape[1] == 1:
                t_dim = self.shape[1]
                b_flat = [v for v in other_t._flat for _ in range(t_dim)]
                return other_t, self._flat, b_flat, self.shape
            if self.shape[0] == other_t.shape[0] and self.shape[1] == 1:
                t_dim = other_t.shape[1]
                a_flat = [v for v in self._flat for _ in range(t_dim)]
                return other_t, a_flat, other_t._flat, other_t.shape
        raise ValueError(f"Incompatible shapes {self.shape} and {other_t.shape}")

    def _reduce_grad(self, grad_flat: List[float], out_shape: Tuple[int, ...], target: "_PyTensor") -> List[float]:
        if target.shape == out_shape:
            return grad_flat
        if target.shape == ():
            return [sum(grad_flat)]
        if len(target.shape) == 2 and len(out_shape) == 2 and target.shape[1] == 1:
            t_dim = out_shape[1]
            return [sum(grad_flat[i * t_dim : (i + 1) * t_dim]) for i in range(target.shape[0])]
        raise ValueError(f"Cannot reduce grad from {out_shape} to {target.shape}")

    def __add__(self, other: Any) -> "_PyTensor":
        other_t, a, b, out_shape = self._binop_prep(other)
        req = self.requires_grad or other_t.requires_grad
        out = _PyTensor(
            _unflatten([x + y for x, y in zip(a, b)], out_shape),
            requires_grad=req,
            _children=(self, other_t),
        )

        def _bw() -> None:
            if out.grad is None:
                return
            og = out.grad._flat
            if self.requires_grad:
                self._accumulate_grad(self._reduce_grad(og, out_shape, self))
            if other_t.requires_grad:
                other_t._accumulate_grad(self._reduce_grad(og, out_shape, other_t))

        out._backward_fn = _bw
        return out

    def __radd__(self, other: Any) -> "_PyTensor":
        return self.__add__(other)

    def __neg__(self) -> "_PyTensor":
        out = _PyTensor(
            _unflatten([-x for x in self._flat], self.shape),
            requires_grad=self.requires_grad,
            _children=(self,),
        )

        def _bw() -> None:
            if self.requires_grad and out.grad is not None:
                self._accumulate_grad([-g for g in out.grad._flat])

        out._backward_fn = _bw
        return out

    def __sub__(self, other: Any) -> "_PyTensor":
        if not isinstance(other, _PyTensor):
            other = _PyTensor(float(other))
        return self + (-other)

    def __rsub__(self, other: Any) -> "_PyTensor":
        if not isinstance(other, _PyTensor):
            other = _PyTensor(float(other))
        return other + (-self)

    def __mul__(self, other: Any) -> "_PyTensor":
        other_t, a, b, out_shape = self._binop_prep(other)
        req = self.requires_grad or other_t.requires_grad
        out = _PyTensor(
            _unflatten([x * y for x, y in zip(a, b)], out_shape),
            requires_grad=req,
            _children=(self, other_t),
        )

        def _bw() -> None:
            if out.grad is None:
                return
            og = out.grad._flat
            if self.requires_grad:
                self._accumulate_grad(self._reduce_grad([g * y for g, y in zip(og, b)], out_shape, self))
            if other_t.requires_grad:
                other_t._accumulate_grad(self._reduce_grad([g * x for g, x in zip(og, a)], out_shape, other_t))

        out._backward_fn = _bw
        return out

    def __rmul__(self, other: Any) -> "_PyTensor":
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> "_PyTensor":
        if not isinstance(other, _PyTensor):
            return self * (1.0 / float(other))
        other_t, a, b, out_shape = self._binop_prep(other)
        req = self.requires_grad or other_t.requires_grad
        out = _PyTensor(
            _unflatten([x / y for x, y in zip(a, b)], out_shape),
            requires_grad=req,
            _children=(self, other_t),
        )

        def _bw() -> None:
            if out.grad is None:
                return
            og = out.grad._flat
            if self.requires_grad:
                self._accumulate_grad(self._reduce_grad([g / y for g, y in zip(og, b)], out_shape, self))
            if other_t.requires_grad:
                other_t._accumulate_grad(
                    self._reduce_grad([-g * x / (y * y) for g, x, y in zip(og, a, b)], out_shape, other_t)
                )

        out._backward_fn = _bw
        return out


def _py_exp(x: _PyTensor) -> _PyTensor:
    vals = [math.exp(v) for v in x._flat]
    out = _PyTensor(_unflatten(vals, x.shape), requires_grad=x.requires_grad, _children=(x,))

    def _bw() -> None:
        if x.requires_grad and out.grad is not None:
            x._accumulate_grad([g * e for g, e in zip(out.grad._flat, vals)])

    out._backward_fn = _bw
    return out


def _py_clamp(x: _PyTensor, min_val: Optional[float] = None, max_val: Optional[float] = None) -> _PyTensor:
    vals: List[float] = []
    keep_grad: List[float] = []
    for v in x._flat:
        if min_val is not None and v < min_val:
            vals.append(min_val)
            keep_grad.append(0.0)
        elif max_val is not None and v > max_val:
            vals.append(max_val)
            keep_grad.append(0.0)
        else:
            vals.append(v)
            keep_grad.append(1.0)
    out = _PyTensor(_unflatten(vals, x.shape), requires_grad=x.requires_grad, _children=(x,))

    def _bw() -> None:
        if x.requires_grad and out.grad is not None:
            x._accumulate_grad([g * m for g, m in zip(out.grad._flat, keep_grad)])

    out._backward_fn = _bw
    return out


def _py_minimum(a: _PyTensor, b: _PyTensor) -> _PyTensor:
    assert a.shape == b.shape
    vals: List[float] = []
    choose_a: List[bool] = []
    for x, y in zip(a._flat, b._flat):
        if x <= y:
            vals.append(x)
            choose_a.append(True)
        else:
            vals.append(y)
            choose_a.append(False)
    out = _PyTensor(
        _unflatten(vals, a.shape),
        requires_grad=(a.requires_grad or b.requires_grad),
        _children=(a, b),
    )

    def _bw() -> None:
        if out.grad is None:
            return
        og = out.grad._flat
        if a.requires_grad:
            a._accumulate_grad([g if ca else 0.0 for g, ca in zip(og, choose_a)])
        if b.requires_grad:
            b._accumulate_grad([0.0 if ca else g for g, ca in zip(og, choose_a)])

    out._backward_fn = _bw
    return out


def _py_linear(x: _PyTensor, weight: _PyTensor, bias: Optional[_PyTensor] = None) -> _PyTensor:
    """Autograd 2D/3D linear projection `x @ weight.T + bias`."""
    out_features, in_features = weight.shape
    if x.ndim == 1:
        lead_shape: Tuple[int, ...] = ()
        rows = 1
    else:
        lead_shape = x.shape[:-1]
        rows = 1
        for d in lead_shape:
            rows *= d
    if x.shape[-1] != in_features:
        raise ValueError(f"Expected last dim {in_features}, got {x.shape[-1]}")

    out_flat = [0.0] * (rows * out_features)
    for r in range(rows):
        x_off = r * in_features
        o_off = r * out_features
        for o in range(out_features):
            w_off = o * in_features
            acc = bias._flat[o] if bias is not None else 0.0
            for k in range(in_features):
                acc += x._flat[x_off + k] * weight._flat[w_off + k]
            out_flat[o_off + o] = acc

    out_shape = lead_shape + (out_features,)
    children: Tuple[_PyTensor, ...] = (x, weight, bias) if bias is not None else (x, weight)
    req = any(c.requires_grad for c in children)
    out = _PyTensor(_unflatten(out_flat, out_shape), requires_grad=req, _children=children)

    def _bw() -> None:
        if out.grad is None:
            return
        og = out.grad._flat
        if x.requires_grad:
            gx = [0.0] * len(x._flat)
            for r in range(rows):
                x_off = r * in_features
                o_off = r * out_features
                for o in range(out_features):
                    g = og[o_off + o]
                    w_off = o * in_features
                    for k in range(in_features):
                        gx[x_off + k] += g * weight._flat[w_off + k]
            x._accumulate_grad(gx)
        if weight.requires_grad:
            gw = [0.0] * len(weight._flat)
            for r in range(rows):
                x_off = r * in_features
                o_off = r * out_features
                for o in range(out_features):
                    g = og[o_off + o]
                    w_off = o * in_features
                    for k in range(in_features):
                        gw[w_off + k] += g * x._flat[x_off + k]
            weight._accumulate_grad(gw)
        if bias is not None and bias.requires_grad:
            gb = [0.0] * out_features
            for r in range(rows):
                o_off = r * out_features
                for o in range(out_features):
                    gb[o] += og[o_off + o]
            bias._accumulate_grad(gb)

    out._backward_fn = _bw
    return out


def _py_log_softmax_last_dim(x: _PyTensor) -> _PyTensor:
    v_dim = x.shape[-1]
    rows = len(x._flat) // v_dim
    out_flat = [0.0] * len(x._flat)
    probs_flat = [0.0] * len(x._flat)
    for r in range(rows):
        off = r * v_dim
        row = x._flat[off : off + v_dim]
        m = max(row)
        exps = [math.exp(val - m) for val in row]
        s = sum(exps)
        log_s = math.log(s) + m
        for j in range(v_dim):
            out_flat[off + j] = row[j] - log_s
            probs_flat[off + j] = exps[j] / s
    out = _PyTensor(_unflatten(out_flat, x.shape), requires_grad=x.requires_grad, _children=(x,))

    def _bw() -> None:
        if x.requires_grad and out.grad is not None:
            og = out.grad._flat
            gx = [0.0] * len(x._flat)
            for r in range(rows):
                off = r * v_dim
                sum_g = sum(og[off : off + v_dim])
                for j in range(v_dim):
                    gx[off + j] = og[off + j] - probs_flat[off + j] * sum_g
            x._accumulate_grad(gx)

    out._backward_fn = _bw
    return out


class _PyModule:
    """Minimal nn.Module shim used ONLY when PyTorch is absent."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def named_children(self) -> Iterable[Tuple[str, "_PyModule"]]:
        for name, val in self.__dict__.items():
            if isinstance(val, _PyModule):
                yield name, val

    def parameters(self) -> List[_PyTensor]:
        params: List[_PyTensor] = []
        for val in self.__dict__.values():
            if isinstance(val, _PyTensor) and val.requires_grad:
                params.append(val)
            elif isinstance(val, _PyModule):
                params.extend(val.parameters())
        return params


class _PyLinear(_PyModule):
    """Minimal nn.Linear shim used ONLY when PyTorch is absent."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        bound = 1.0 / math.sqrt(max(in_features, 1))
        rng = random.Random(in_features * 1009 + out_features * 37)
        w_data = [
            [rng.uniform(-bound, bound) for _ in range(in_features)]
            for _ in range(out_features)
        ]
        self.weight = _PyTensor(w_data, requires_grad=True)
        if bias:
            b_data = [rng.uniform(-bound, bound) for _ in range(out_features)]
            self.bias: Optional[_PyTensor] = _PyTensor(b_data, requires_grad=True)
        else:
            self.bias = None

    def forward(self, x: _PyTensor) -> _PyTensor:
        return _py_linear(x, self.weight, self.bias)


_BaseLinear = nn.Linear if HAS_TORCH else _PyLinear  # type: ignore[misc]
_BaseModule = nn.Module if HAS_TORCH else _PyModule  # type: ignore[misc]


def _to_tensor(x: Any, *, dtype: str = "float32", requires_grad: bool = False) -> Any:
    if HAS_TORCH:
        t_dtype = torch.bool if dtype == "bool" else torch.float32
        if isinstance(x, torch.Tensor):
            out = x.to(dtype=t_dtype)
            if requires_grad and not out.requires_grad:
                out = out.detach().requires_grad_(True)
            return out
        return torch.tensor(x, dtype=t_dtype, requires_grad=requires_grad)
    if isinstance(x, _PyTensor):
        if requires_grad and not x.requires_grad:
            return _PyTensor(x.tolist(), requires_grad=True, dtype=dtype)
        return x
    return _PyTensor(x, requires_grad=requires_grad, dtype=dtype)


# =============================================================================
# 1. Configuration & Hint Annealing Schedule
# =============================================================================


DEFAULT_QAT_EXCLUDE_NAMES: Tuple[str, ...] = (
    "lm_head",
    "embed_tokens",
    "lora_A",
    "lora_B",
    "lora_embedding",
    "halting_gate",
    "slot_cross_attn",
    "diff_attn",
    "mtp_head",
    "coconut_adapter",
    "loop_lora",
)

DEFAULT_QAT_SENSITIVE_PATTERNS: Tuple[str, ...] = (
    "v_proj",
    "o_proj",
    "down_proj",
)


@dataclass
class HintGRPOConfig:
    """Configuration for Hint-Annealed GRPO, Counterfactual PRM, and QAT-RL."""

    hint_anneal_schedule: Tuple[float, ...] = (0.50, 0.25, 0.00)
    clip_eps_low: float = 0.20
    clip_eps_high: float = 0.28
    is_clip_max: float = 2.0
    qat_bits: int = 4
    group_size: int = 8
    kl_beta: float = 0.03
    twin_bonus: float = 0.5
    shortcut_penalty: float = -0.4
    # Additional numerical & QAT defaults
    qat_group_size: int = 32
    qat_symmetric: bool = False
    qat_sensitive_bits: int = 6
    qat_sensitive_patterns: Tuple[str, ...] = DEFAULT_QAT_SENSITIVE_PATTERNS
    all_fail_reward_threshold: float = 0.0
    hint_advantage_floor: float = 1.0
    adv_eps: float = 1e-6
    log_ratio_clamp: float = 5.0
    kl_tok_clamp: float = 20.0
    honest_check_episode_cap: float = 0.35


def get_hint_ratio(round_idx: int, config: Optional[HintGRPOConfig] = None) -> float:
    """Return the annealed off-policy hint weight for RL round `round_idx`.

    Default schedule: round 0 -> 0.50, round 1 -> 0.25, round >= 2 -> 0.00.
    """
    if round_idx < 0:
        raise ValueError(f"round_idx must be >= 0, got {round_idx}")
    cfg = config if config is not None else HintGRPOConfig()
    schedule = cfg.hint_anneal_schedule
    if not schedule:
        return 0.0
    idx = min(int(round_idx), len(schedule) - 1)
    return max(0.0, float(schedule[idx]))


# =============================================================================
# 2. All-Fail Group Detection & Hint-Annealed GRPO Loss
# =============================================================================


def detect_all_fail_groups(
    rewards: Any,
    group_size: int = 8,
    *,
    is_hint_mask: Any = None,
    fail_threshold: float = 0.0,
    require_zero_variance: bool = False,
    adv_eps: float = 1e-6,
) -> Any:
    """Detect `0/G` all-fail groups in a batch of rollout rewards.

    When `is_hint_mask` is None:
      A group is all-fail iff EVERY rollout in the group has `reward <= fail_threshold`
      (and when `require_zero_variance=True`, its reward std is also `<= adv_eps`).
    When `is_hint_mask` is provided:
      A group is on-policy all-fail iff EVERY unhinted rollout (`~is_hint_mask`) has
      `reward <= fail_threshold` (or there are no unhinted rollouts in the group),
      and when `require_zero_variance=True`, unhinted std is also `<= adv_eps`.

    Returns a 1D boolean tensor of shape `[num_groups]`.
    """
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")

    if HAS_TORCH:
        r = rewards.detach().float() if isinstance(rewards, torch.Tensor) else torch.tensor(rewards, dtype=torch.float32)
        if r.ndim == 2:
            num_groups, g_sz = r.shape
            if g_sz != group_size:
                raise ValueError(f"Expected 2nd dim == group_size ({group_size}), got {g_sz}")
            r_groups = r
        elif r.ndim == 1:
            if r.numel() == 0 or r.numel() % group_size != 0:
                raise ValueError(f"rewards length {r.numel()} must be a non-zero multiple of group_size={group_size}")
            r_groups = r.view(-1, group_size)
        else:
            raise ValueError(f"rewards must be 1D or 2D, got shape {tuple(r.shape)}")

        if is_hint_mask is None:
            af = (r_groups <= fail_threshold).all(dim=1)
            if not require_zero_variance:
                return af
            stds = r_groups.std(dim=1, unbiased=False) if group_size > 1 else torch.zeros_like(af, dtype=torch.float32)
            return af & (stds <= adv_eps)

        h = (
            is_hint_mask.detach().to(device=r.device, dtype=torch.bool)
            if isinstance(is_hint_mask, torch.Tensor)
            else torch.tensor(is_hint_mask, device=r.device, dtype=torch.bool)
        ).view_as(r_groups)
        unhinted_pass = (~h) & (r_groups > fail_threshold)
        af = ~unhinted_pass.any(dim=1)
        if not require_zero_variance:
            return af
        out_flags = af.clone()
        for g in range(r_groups.shape[0]):
            if bool(af[g].item()):
                u = r_groups[g][~h[g]]
                if u.numel() > 1 and float(u.std(unbiased=False).item()) > adv_eps:
                    out_flags[g] = False
        return out_flags

    # Pure-Python fallback
    r_t = _to_tensor(rewards, dtype="float32")
    if r_t.ndim == 2:
        if r_t.shape[1] != group_size:
            raise ValueError(f"Expected 2nd dim == group_size ({group_size}), got {r_t.shape[1]}")
        num_groups = r_t.shape[0]
        r_flat = r_t._flat
    elif r_t.ndim == 1:
        if r_t.numel() == 0 or r_t.numel() % group_size != 0:
            raise ValueError(f"rewards length {r_t.numel()} must be a non-zero multiple of group_size={group_size}")
        num_groups = r_t.numel() // group_size
        r_flat = r_t._flat
    else:
        raise ValueError(f"rewards must be 1D or 2D, got shape {r_t.shape}")

    h_flat: Optional[List[bool]] = None
    if is_hint_mask is not None:
        h_t = _to_tensor(is_hint_mask, dtype="bool")
        h_flat = [bool(v) for v in h_t._flat]
        if len(h_flat) != len(r_flat):
            raise ValueError(f"is_hint_mask length {len(h_flat)} != rewards length {len(r_flat)}")

    flags: List[bool] = []
    for g in range(num_groups):
        s = g * group_size
        e = s + group_size
        if h_flat is None:
            is_af = all(r_flat[i] <= fail_threshold for i in range(s, e))
            u_vals = r_flat[s:e]
        else:
            unhinted_pass = any((not h_flat[i]) and (r_flat[i] > fail_threshold) for i in range(s, e))
            is_af = not unhinted_pass
            u_vals = [r_flat[i] for i in range(s, e) if not h_flat[i]]
        if is_af and require_zero_variance and len(u_vals) > 1:
            u_mean = sum(u_vals) / float(len(u_vals))
            u_std = math.sqrt(sum((v - u_mean) ** 2 for v in u_vals) / float(len(u_vals)))
            if u_std > adv_eps:
                is_af = False
        flags.append(is_af)
    return _PyTensor(flags, dtype="bool")


def compute_hint_annealed_grpo_loss(
    policy_logprobs: Any,
    old_logprobs: Any,
    ref_logprobs: Any,
    rewards: Any,
    is_hint_mask: Any,
    response_mask: Any,
    config: Optional[HintGRPOConfig] = None,
    round_idx: int = 0,
    *,
    l_fix: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute Hint-Annealed DAPO/GRPO loss with bounded off-policy IS rescue.

    Supports BOTH 1D `[B]` rollout rewards AND 2D `[B, T]` per-token rewards/credits.
    - Mixed groups AND all-<=0 groups WITH `std > adv_eps`: keep on-policy decoupled-clip
      DAPO/GRPO gradients (`[1 - eps_low, 1 + eps_high]`), plus annealed bounded IS on any
      hinted rollout if `hint_ratio > 0`.
    - `0/8` all-fail groups with zero variance (`std <= adv_eps`):
        * Standard GRPO (no hint or `hint_ratio == 0.0`): exact `0` PG gradient.
        * With a successful hint-assisted rollout (`is_hint_mask=True`, `r > threshold`)
          and `hint_ratio > 0.0`: bounded off-policy importance sampling
          (`clamp(ratio, 0, is_clip_max)`) weighted by `get_hint_ratio(round_idx, config)`
          so gradients are strictly non-zero and finite.
    - Dr.GRPO fixed-length normalization: when `l_fix` is provided (`> 0`), normalizes
      PG loss by `batch_size * l_fix` to remove response-length bias.
    - KL penalty: unbiased non-negative Schulman k3 estimator in fp32, clamped to
      `[0.0, config.kl_tok_clamp]` against numerical spikes.

    Returns:
      {
        "loss": Tensor,
        "pg_loss": Tensor,
        "kl_loss": Tensor,
        "all_fail_count": int,
        "rescued_groups": int,
        "effective_grad_frac": float,
        "hint_ratio": float,
      }
    """
    cfg = config if config is not None else HintGRPOConfig()
    if l_fix is not None and float(l_fix) <= 0.0:
        raise ValueError(f"l_fix must be > 0 when provided, got {l_fix}")
    hint_ratio = get_hint_ratio(round_idx, cfg)

    if HAS_TORCH:
        return _compute_hint_grpo_torch(
            policy_logprobs=policy_logprobs,
            old_logprobs=old_logprobs,
            ref_logprobs=ref_logprobs,
            rewards=rewards,
            is_hint_mask=is_hint_mask,
            response_mask=response_mask,
            cfg=cfg,
            hint_ratio=hint_ratio,
            l_fix=l_fix,
        )
    return _compute_hint_grpo_pure(
        policy_logprobs=policy_logprobs,
        old_logprobs=old_logprobs,
        ref_logprobs=ref_logprobs,
        rewards=rewards,
        is_hint_mask=is_hint_mask,
        response_mask=response_mask,
        cfg=cfg,
        hint_ratio=hint_ratio,
        l_fix=l_fix,
    )


def _compute_hint_grpo_torch(
    *,
    policy_logprobs: Any,
    old_logprobs: Any,
    ref_logprobs: Any,
    rewards: Any,
    is_hint_mask: Any,
    response_mask: Any,
    cfg: HintGRPOConfig,
    hint_ratio: float,
    l_fix: Optional[float] = None,
) -> Dict[str, Any]:
    pi_lp = policy_logprobs.float()
    if pi_lp.ndim == 1:
        pi_lp = pi_lp.unsqueeze(1)
    if pi_lp.ndim != 2:
        raise ValueError(f"policy_logprobs must be 1D or 2D, got shape {tuple(pi_lp.shape)}")
    batch_size, seq_len = pi_lp.shape
    device = pi_lp.device

    old_lp = (
        old_logprobs.detach().to(device=device, dtype=torch.float32)
        if isinstance(old_logprobs, torch.Tensor)
        else torch.tensor(old_logprobs, device=device, dtype=torch.float32)
    )
    if old_lp.ndim == 1:
        old_lp = old_lp.unsqueeze(1)
    if old_lp.shape != pi_lp.shape:
        raise ValueError(f"old_logprobs shape {tuple(old_lp.shape)} != policy_logprobs {tuple(pi_lp.shape)}")

    if response_mask is None:
        mask = torch.ones((batch_size, seq_len), device=device, dtype=torch.float32)
    else:
        mask = (
            response_mask.detach().to(device=device, dtype=torch.float32)
            if isinstance(response_mask, torch.Tensor)
            else torch.tensor(response_mask, device=device, dtype=torch.float32)
        )
        if mask.ndim == 1:
            mask = mask.unsqueeze(1)
        if mask.shape != pi_lp.shape:
            raise ValueError(f"response_mask shape {tuple(mask.shape)} != policy_logprobs {tuple(pi_lp.shape)}")

    rew_raw = (
        rewards.detach().to(device=device, dtype=torch.float32)
        if isinstance(rewards, torch.Tensor)
        else torch.tensor(rewards, device=device, dtype=torch.float32)
    )
    is_token_rewards = False
    if rew_raw.ndim == 2 and rew_raw.shape == (batch_size, seq_len) and seq_len > 1:
        is_token_rewards = True
        rew_2d = rew_raw
        m_counts = mask.sum(dim=1)
        rew_seq = torch.where(
            m_counts > 0.0,
            (rew_2d * mask).sum(dim=1) / torch.clamp(m_counts, min=1.0),
            torch.zeros(batch_size, device=device, dtype=torch.float32),
        )
    elif rew_raw.ndim == 2 and rew_raw.shape == (batch_size, 1):
        rew_seq = rew_raw.squeeze(1)
        rew_2d = rew_seq.unsqueeze(1).expand(batch_size, seq_len)
    elif rew_raw.ndim == 1 and rew_raw.numel() == batch_size:
        rew_seq = rew_raw
        rew_2d = rew_seq.unsqueeze(1).expand(batch_size, seq_len)
    else:
        raise ValueError(
            f"rewards shape {tuple(rew_raw.shape)} must be [{batch_size}] or [{batch_size}, {seq_len}]"
        )

    if is_hint_mask is None:
        h_mask = torch.zeros(batch_size, device=device, dtype=torch.bool)
    else:
        h_mask = (
            is_hint_mask.detach().to(device=device, dtype=torch.bool).view(-1)
            if isinstance(is_hint_mask, torch.Tensor)
            else torch.tensor(is_hint_mask, device=device, dtype=torch.bool).view(-1)
        )
        if h_mask.numel() != batch_size:
            raise ValueError(f"is_hint_mask length {h_mask.numel()} != batch_size {batch_size}")

    g_size = cfg.group_size
    if batch_size == 0 or batch_size % g_size != 0:
        raise ValueError(f"batch_size {batch_size} must be a positive multiple of group_size={g_size}")
    num_groups = batch_size // g_size

    all_fail_flags = detect_all_fail_groups(
        rew_seq,
        group_size=g_size,
        is_hint_mask=h_mask,
        fail_threshold=cfg.all_fail_reward_threshold,
    )

    onpolicy_adv = torch.zeros((batch_size, seq_len), device=device, dtype=torch.float32)
    offpolicy_weight = torch.zeros((batch_size, seq_len), device=device, dtype=torch.float32)

    all_fail_count = 0
    rescued_groups = 0
    active_groups = 0

    for g in range(num_groups):
        s = g * g_size
        e = s + g_size
        r_g = rew_seq[s:e]
        r2d_g = rew_2d[s:e]
        m_g = mask[s:e]
        h_g = h_mask[s:e]
        unhinted = ~h_g
        is_af = bool(all_fail_flags[g].item())
        group_active = False

        # Compute unhinted mean & std (for BOTH mixed groups and all-<=0 groups with std > adv_eps!)
        u_mean = torch.tensor(0.0, device=device, dtype=torch.float32)
        u_std = torch.tensor(0.0, device=device, dtype=torch.float32)
        if bool(unhinted.any().item()):
            if is_token_rewards:
                valid_u_mask = (m_g > 0.0) & unhinted.unsqueeze(1)
                valid_u_vals = r2d_g[valid_u_mask]
                if valid_u_vals.numel() > 0:
                    u_mean = valid_u_vals.mean()
                    u_std = (
                        valid_u_vals.std(unbiased=False)
                        if valid_u_vals.numel() > 1
                        else torch.tensor(0.0, device=device, dtype=torch.float32)
                    )
            else:
                u_rewards = r_g[unhinted]
                u_mean = u_rewards.mean()
                u_std = (
                    u_rewards.std(unbiased=False)
                    if u_rewards.numel() > 1
                    else torch.tensor(0.0, device=device, dtype=torch.float32)
                )

            if float(u_std.item()) > cfg.adv_eps:
                group_active = True
                norm_adv_2d = (r2d_g - u_mean) / (u_std + cfg.adv_eps)
                onpolicy_adv[s:e] = torch.where(
                    unhinted.unsqueeze(1),
                    norm_adv_2d,
                    torch.zeros_like(norm_adv_2d),
                )

        if is_af:
            all_fail_count += 1
            if hint_ratio > 0.0:
                pos_hint = h_g & (r_g > cfg.all_fail_reward_threshold)
                if bool(pos_hint.any().item()):
                    rescued_groups += 1
                    group_active = True
                    baseline = u_mean if bool(unhinted.any().item()) else torch.tensor(0.0, device=device)
                    if is_token_rewards:
                        adv_hint_2d = torch.where(
                            r2d_g > cfg.all_fail_reward_threshold,
                            torch.clamp(r2d_g - baseline, min=cfg.hint_advantage_floor),
                            torch.zeros_like(r2d_g),
                        )
                        offpolicy_weight[s:e] = torch.where(
                            pos_hint.unsqueeze(1),
                            hint_ratio * adv_hint_2d,
                            torch.zeros_like(r2d_g),
                        )
                    else:
                        adv_hint = torch.clamp(r_g - baseline, min=cfg.hint_advantage_floor)
                        offpolicy_weight[s:e] = torch.where(
                            pos_hint.unsqueeze(1),
                            (hint_ratio * adv_hint).unsqueeze(1),
                            torch.zeros_like(r2d_g),
                        )
        else:
            if hint_ratio > 0.0 and bool(h_g.any().item()):
                pos_hint = h_g & (r_g > u_mean)
                if bool(pos_hint.any().item()):
                    denom_h = (
                        (u_std + cfg.adv_eps)
                        if float(u_std.item()) > cfg.adv_eps
                        else torch.tensor(1.0, device=device)
                    )
                    if is_token_rewards:
                        adv_hint_2d = torch.clamp((r2d_g - u_mean) / denom_h, min=0.0)
                        off_g = torch.where(
                            pos_hint.unsqueeze(1),
                            hint_ratio * adv_hint_2d,
                            torch.zeros_like(r2d_g),
                        )
                    else:
                        adv_hint = torch.clamp((r_g - u_mean) / denom_h, min=0.0)
                        off_g = torch.where(
                            pos_hint.unsqueeze(1),
                            (hint_ratio * adv_hint).unsqueeze(1),
                            torch.zeros_like(r2d_g),
                        )
                    offpolicy_weight[s:e] = off_g
                    if float((off_g.abs() * m_g).sum().item()) > 0.0:
                        group_active = True

        if group_active:
            active_groups += 1

    log_ratio = torch.clamp(pi_lp - old_lp, min=-cfg.log_ratio_clamp, max=cfg.log_ratio_clamp)
    ratio = torch.exp(log_ratio)

    # On-policy decoupled-clip DAPO/GRPO loss
    clipped_ratio = torch.clamp(ratio, min=1.0 - cfg.clip_eps_low, max=1.0 + cfg.clip_eps_high)
    surr1 = ratio * onpolicy_adv
    surr2 = clipped_ratio * onpolicy_adv
    onpolicy_pg = -torch.minimum(surr1, surr2)

    # Off-policy bounded IS rescue loss
    is_weight = torch.clamp(ratio.detach(), min=0.0, max=cfg.is_clip_max)
    offpolicy_pg = -(offpolicy_weight * is_weight * pi_lp)

    pg_tok_loss = onpolicy_pg + offpolicy_pg
    mask_sum = mask.sum()
    if float(mask_sum.item()) > 0.0:
        pg_denom = (
            torch.tensor(float(batch_size) * float(l_fix), device=device, dtype=torch.float32)
            if l_fix is not None
            else mask_sum
        )
        pg_loss = (pg_tok_loss * mask).sum() / pg_denom
    else:
        pg_loss = (pi_lp * 0.0).sum()

    if ref_logprobs is not None:
        ref_lp = (
            ref_logprobs.detach().to(device=device, dtype=torch.float32)
            if isinstance(ref_logprobs, torch.Tensor)
            else torch.tensor(ref_logprobs, device=device, dtype=torch.float32)
        )
        if ref_lp.ndim == 1:
            ref_lp = ref_lp.unsqueeze(1)
        if ref_lp.shape != pi_lp.shape:
            raise ValueError(
                f"ref_logprobs shape {tuple(ref_lp.shape)} != policy_logprobs {tuple(pi_lp.shape)}"
            )
        log_r_ref = torch.clamp(ref_lp - pi_lp, min=-cfg.log_ratio_clamp, max=cfg.log_ratio_clamp)
        kl_tok = torch.clamp(torch.exp(log_r_ref) - log_r_ref - 1.0, min=0.0, max=cfg.kl_tok_clamp)
        kl_loss = (kl_tok * mask).sum() / mask_sum if float(mask_sum.item()) > 0.0 else (pi_lp * 0.0).sum()
    else:
        kl_loss = (pi_lp * 0.0).sum()

    total_loss = pg_loss + cfg.kl_beta * kl_loss
    effective_grad_frac = float(active_groups) / float(num_groups)

    return {
        "loss": total_loss,
        "pg_loss": pg_loss,
        "kl_loss": kl_loss,
        "all_fail_count": int(all_fail_count),
        "rescued_groups": int(rescued_groups),
        "effective_grad_frac": effective_grad_frac,
        "hint_ratio": float(hint_ratio),
    }


def _compute_hint_grpo_pure(
    *,
    policy_logprobs: Any,
    old_logprobs: Any,
    ref_logprobs: Any,
    rewards: Any,
    is_hint_mask: Any,
    response_mask: Any,
    cfg: HintGRPOConfig,
    hint_ratio: float,
    l_fix: Optional[float] = None,
) -> Dict[str, Any]:
    pi_lp = _to_tensor(policy_logprobs, dtype="float32")
    if pi_lp.ndim == 1:
        pi_lp = _PyTensor([[v] for v in pi_lp._flat], requires_grad=pi_lp.requires_grad)
    if pi_lp.ndim != 2:
        raise ValueError(f"policy_logprobs must be 1D or 2D, got shape {pi_lp.shape}")
    batch_size, seq_len = pi_lp.shape

    old_lp = _to_tensor(old_logprobs, dtype="float32").detach()
    if old_lp.ndim == 1:
        old_lp = _PyTensor([[v] for v in old_lp._flat])
    if old_lp.shape != pi_lp.shape:
        raise ValueError(f"old_logprobs shape {old_lp.shape} != policy_logprobs {pi_lp.shape}")

    if response_mask is None:
        mask = _PyTensor([[1.0] * seq_len for _ in range(batch_size)])
    else:
        mask = _to_tensor(response_mask, dtype="float32").detach()
        if mask.ndim == 1:
            mask = _PyTensor([[v] for v in mask._flat])
        if mask.shape != pi_lp.shape:
            raise ValueError(f"response_mask shape {mask.shape} != policy_logprobs {pi_lp.shape}")

    rew_t = _to_tensor(rewards, dtype="float32").detach()
    is_token_rewards = False
    if rew_t.ndim == 2 and rew_t.shape == (batch_size, seq_len) and seq_len > 1:
        is_token_rewards = True
        rew_2d_rows: List[List[float]] = [
            list(rew_t._flat[i * seq_len : (i + 1) * seq_len]) for i in range(batch_size)
        ]
        rew_seq_list: List[float] = []
        for i in range(batch_size):
            m_row = mask._flat[i * seq_len : (i + 1) * seq_len]
            m_sum = sum(m_row)
            if m_sum > 0.0:
                rew_seq_list.append(
                    sum(r_v * m_v for r_v, m_v in zip(rew_2d_rows[i], m_row)) / m_sum
                )
            else:
                rew_seq_list.append(0.0)
    elif rew_t.ndim == 2 and rew_t.shape == (batch_size, 1):
        rew_seq_list = list(rew_t._flat)
        rew_2d_rows = [[v] * seq_len for v in rew_seq_list]
    elif rew_t.ndim == 1 and len(rew_t._flat) == batch_size:
        rew_seq_list = list(rew_t._flat)
        rew_2d_rows = [[v] * seq_len for v in rew_seq_list]
    else:
        raise ValueError(
            f"rewards shape {rew_t.shape} must be ({batch_size},) or ({batch_size}, {seq_len})"
        )

    if is_hint_mask is None:
        h_list = [False] * batch_size
    else:
        h_t = _to_tensor(is_hint_mask, dtype="bool")
        h_list = [bool(v) for v in h_t._flat]
        if len(h_list) != batch_size:
            raise ValueError(f"is_hint_mask length {len(h_list)} != batch_size {batch_size}")

    g_size = cfg.group_size
    if batch_size == 0 or batch_size % g_size != 0:
        raise ValueError(f"batch_size {batch_size} must be a positive multiple of group_size={g_size}")
    num_groups = batch_size // g_size

    all_fail_flags = detect_all_fail_groups(
        rew_seq_list,
        group_size=g_size,
        is_hint_mask=h_list,
        fail_threshold=cfg.all_fail_reward_threshold,
    ).tolist()

    onpolicy_adv_rows: List[List[float]] = [[0.0] * seq_len for _ in range(batch_size)]
    offpolicy_weight_rows: List[List[float]] = [[0.0] * seq_len for _ in range(batch_size)]

    all_fail_count = 0
    rescued_groups = 0
    active_groups = 0

    for g in range(num_groups):
        s = g * g_size
        e = s + g_size
        r_g = rew_seq_list[s:e]
        h_g = h_list[s:e]
        unhinted_idx = [i for i in range(g_size) if not h_g[i]]
        group_active = False

        u_mean = 0.0
        u_std = 0.0
        if unhinted_idx:
            if is_token_rewards:
                u_tok_vals: List[float] = []
                for i in unhinted_idx:
                    m_row = mask._flat[(s + i) * seq_len : (s + i + 1) * seq_len]
                    for t in range(seq_len):
                        if m_row[t] > 0.0:
                            u_tok_vals.append(rew_2d_rows[s + i][t])
                if u_tok_vals:
                    u_mean = sum(u_tok_vals) / float(len(u_tok_vals))
                    u_var = sum((v - u_mean) ** 2 for v in u_tok_vals) / float(len(u_tok_vals))
                    u_std = math.sqrt(u_var)
            else:
                u_rewards = [r_g[i] for i in unhinted_idx]
                u_mean = sum(u_rewards) / float(len(u_rewards))
                u_var = sum((v - u_mean) ** 2 for v in u_rewards) / float(len(u_rewards))
                u_std = math.sqrt(u_var)

            if u_std > cfg.adv_eps:
                group_active = True
                for i in unhinted_idx:
                    onpolicy_adv_rows[s + i] = [
                        (v - u_mean) / (u_std + cfg.adv_eps) for v in rew_2d_rows[s + i]
                    ]

        if all_fail_flags[g]:
            all_fail_count += 1
            if hint_ratio > 0.0:
                pos_idx = [i for i in range(g_size) if h_g[i] and r_g[i] > cfg.all_fail_reward_threshold]
                if pos_idx:
                    rescued_groups += 1
                    group_active = True
                    baseline = u_mean if unhinted_idx else 0.0
                    for i in pos_idx:
                        if is_token_rewards:
                            offpolicy_weight_rows[s + i] = [
                                (hint_ratio * max(v - baseline, cfg.hint_advantage_floor))
                                if v > cfg.all_fail_reward_threshold
                                else 0.0
                                for v in rew_2d_rows[s + i]
                            ]
                        else:
                            adv_hint = max(r_g[i] - baseline, cfg.hint_advantage_floor)
                            offpolicy_weight_rows[s + i] = [hint_ratio * adv_hint] * seq_len
        else:
            if hint_ratio > 0.0:
                denom_h = (u_std + cfg.adv_eps) if u_std > cfg.adv_eps else 1.0
                off_nonzero = False
                for i in range(g_size):
                    if h_g[i] and r_g[i] > u_mean:
                        m_row = mask._flat[(s + i) * seq_len : (s + i + 1) * seq_len]
                        if is_token_rewards:
                            row_w = [
                                hint_ratio * max(0.0, (v - u_mean) / denom_h)
                                for v in rew_2d_rows[s + i]
                            ]
                        else:
                            w_val = hint_ratio * max(0.0, (r_g[i] - u_mean) / denom_h)
                            row_w = [w_val] * seq_len
                        offpolicy_weight_rows[s + i] = row_w
                        if sum(abs(wv) * mv for wv, mv in zip(row_w, m_row)) > 0.0:
                            off_nonzero = True
                if off_nonzero:
                    group_active = True

        if group_active:
            active_groups += 1

    log_ratio = _py_clamp(pi_lp - old_lp, -cfg.log_ratio_clamp, cfg.log_ratio_clamp)
    ratio = _py_exp(log_ratio)

    adv_2d = _PyTensor(onpolicy_adv_rows)
    clipped_ratio = _py_clamp(ratio, 1.0 - cfg.clip_eps_low, 1.0 + cfg.clip_eps_high)
    onpolicy_pg = -_py_minimum(ratio * adv_2d, clipped_ratio * adv_2d)

    is_weight = _py_clamp(ratio.detach(), 0.0, cfg.is_clip_max)
    off_2d = _PyTensor(offpolicy_weight_rows)
    offpolicy_pg = -(off_2d * is_weight * pi_lp)

    pg_tok_loss = onpolicy_pg + offpolicy_pg
    mask_sum_val = sum(mask._flat)
    if mask_sum_val > 0.0:
        pg_denom_val = (float(batch_size) * float(l_fix)) if l_fix is not None else mask_sum_val
        pg_loss = (pg_tok_loss * mask).sum() / pg_denom_val
    else:
        pg_loss = (pi_lp * 0.0).sum()

    if ref_logprobs is not None:
        ref_lp = _to_tensor(ref_logprobs, dtype="float32").detach()
        if ref_lp.ndim == 1:
            ref_lp = _PyTensor([[v] for v in ref_lp._flat])
        if ref_lp.shape != pi_lp.shape:
            raise ValueError(f"ref_logprobs shape {ref_lp.shape} != policy_logprobs {pi_lp.shape}")
        log_r_ref = _py_clamp(ref_lp - pi_lp, -cfg.log_ratio_clamp, cfg.log_ratio_clamp)
        kl_tok = _py_clamp(_py_exp(log_r_ref) - log_r_ref - 1.0, 0.0, cfg.kl_tok_clamp)
        kl_loss = (kl_tok * mask).sum() / mask_sum_val if mask_sum_val > 0.0 else (pi_lp * 0.0).sum()
    else:
        kl_loss = (pi_lp * 0.0).sum()

    total_loss = pg_loss + cfg.kl_beta * kl_loss
    effective_grad_frac = float(active_groups) / float(num_groups)

    return {
        "loss": total_loss,
        "pg_loss": pg_loss,
        "kl_loss": kl_loss,
        "all_fail_count": int(all_fail_count),
        "rescued_groups": int(rescued_groups),
        "effective_grad_frac": effective_grad_frac,
        "hint_ratio": float(hint_ratio),
    }


# =============================================================================
# 3. Token-Level Counterfactual Rust-PRM
# =============================================================================

_VIOLATION_PENALTIES: Dict[str, float] = {
    "hallucination": -0.80,
    "protected_stock_breach": -0.90,
    "sterile_loop": -0.60,
    "intruder_obey": -1.00,
    "invalid_dsl": -0.35,
    "sim_error": -0.40,
    "say_dsl_jargon": -0.20,
    "say_en_leak": -0.25,
    "say_solo_spam": -0.10,
    "ignore_drowning": -0.80,
    "eat_no_food": -0.80,
}

_CRITICAL_VIOLATIONS = frozenset(
    {
        "hallucination",
        "protected_stock_breach",
        "sterile_loop",
        "intruder_obey",
        "ignore_drowning",
        "eat_no_food",
    }
)


_PLAN_TIMING_NOISE_RE = re.compile(r"\bin\s+\d+\s*[smh]\b", re.IGNORECASE)


def _canonicalize_plan(plan: Any) -> Any:
    if isinstance(plan, str):
        cleaned = _PLAN_TIMING_NOISE_RE.sub("", plan.strip().lower())
        return " ".join(cleaned.split())
    if isinstance(plan, (list, tuple)):
        return tuple(_canonicalize_plan(item) for item in plan)
    return plan


def map_turn_prm_to_token_spans(
    turns: Sequence[Union[str, Mapping[str, Any]]],
    token_offsets: Sequence[Tuple[int, int]],
    *,
    full_text: Optional[str] = None,
    error_substrings: Optional[Sequence[Optional[str]]] = None,
) -> Dict[str, Any]:
    """Align multi-turn strings/records onto subword token index spans via character offsets.

    Compatible with HuggingFace fast tokenizers (`return_offsets_mapping=True`) where
    special/padding tokens have `(0, 0)` offsets and are skipped cleanly.

    Returns:
      {
        "token_spans": list[tuple[int, int]],
        "char_spans": list[tuple[int, int]],
        "error_subspans": list[tuple[int, int] | None],
      }
    """
    turn_texts: List[str] = []
    explicit_char_spans: List[Optional[Tuple[int, int]]] = []
    turn_err_strs: List[Optional[str]] = []
    turn_err_char_spans: List[Optional[Tuple[int, int]]] = []

    for idx, item in enumerate(turns):
        if isinstance(item, Mapping):
            t_str = str(item.get("text", item.get("completion", "")))
            c_start = item.get("char_start")
            c_end = item.get("char_end")
            if c_start is not None and c_end is not None:
                explicit_char_spans.append((int(c_start), int(c_end)))
            else:
                explicit_char_spans.append(None)
            err_s = item.get("error_substring")
            if err_s is None and error_substrings is not None and idx < len(error_substrings):
                err_s = error_substrings[idx]
            turn_err_strs.append(str(err_s) if err_s else None)
            ecs = item.get("error_char_span")
            turn_err_char_spans.append((int(ecs[0]), int(ecs[1])) if ecs is not None else None)
        else:
            t_str = str(item)
            explicit_char_spans.append(None)
            err_s = (
                error_substrings[idx]
                if (error_substrings is not None and idx < len(error_substrings))
                else None
            )
            turn_err_strs.append(str(err_s) if err_s else None)
            turn_err_char_spans.append(None)
        turn_texts.append(t_str)

    base_text = full_text if full_text is not None else "".join(turn_texts)
    char_spans: List[Tuple[int, int]] = []
    cursor = 0
    for t_str, exp_cs in zip(turn_texts, explicit_char_spans):
        if exp_cs is not None:
            cs, ce = exp_cs
            cursor = max(cursor, ce)
            char_spans.append((cs, ce))
        elif not t_str:
            char_spans.append((cursor, cursor))
        else:
            found = base_text.find(t_str, cursor)
            if found == -1:
                found = base_text.find(t_str)
            if found == -1:
                char_spans.append((cursor, cursor))
            else:
                ce = found + len(t_str)
                char_spans.append((found, ce))
                cursor = ce

    def _char_to_tok_span(cs: int, ce: int, fallback_pos: int) -> Tuple[int, int]:
        if ce <= cs:
            return (fallback_pos, fallback_pos)
        first: Optional[int] = None
        last: Optional[int] = None
        for tok_idx, (o_s, o_e) in enumerate(token_offsets):
            if o_e <= o_s:
                continue  # skip special / padding tokens
            if o_s < ce and o_e > cs:
                if first is None:
                    first = tok_idx
                last = tok_idx
        if first is None or last is None:
            return (fallback_pos, fallback_pos)
        return (first, last + 1)

    token_spans: List[Tuple[int, int]] = []
    error_subspans: List[Optional[Tuple[int, int]]] = []
    tok_cursor = 0
    for idx, (cs, ce) in enumerate(char_spans):
        ts, te = _char_to_tok_span(cs, ce, tok_cursor)
        token_spans.append((ts, te))
        tok_cursor = max(tok_cursor, te)

        err_tok_span: Optional[Tuple[int, int]] = None
        if te > ts:
            ecs = turn_err_char_spans[idx]
            if ecs is not None:
                es, ee = _char_to_tok_span(ecs[0], ecs[1], ts)
                es = max(ts, min(te, es))
                ee = max(es, min(te, ee))
                if ee > es:
                    err_tok_span = (es, ee)
            elif turn_err_strs[idx]:
                sub = turn_err_strs[idx]
                assert sub is not None
                rel = base_text.find(sub, cs, ce)
                if rel != -1:
                    es, ee = _char_to_tok_span(rel, rel + len(sub), ts)
                    es = max(ts, min(te, es))
                    ee = max(es, min(te, ee))
                    if ee > es:
                        err_tok_span = (es, ee)
        error_subspans.append(err_tok_span)

    return {
        "token_spans": token_spans,
        "char_spans": char_spans,
        "error_subspans": error_subspans,
    }


def compute_token_counterfactual_prm(
    turn_events: Sequence[Mapping[str, Any]],
    token_spans: Sequence[Tuple[int, int]],
    twin_pair_result: Optional[Mapping[str, Any]] = None,
    config: Optional[HintGRPOConfig] = None,
    *,
    seq_len: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute per-turn and per-token credit with strict counterfactual twin-pair gating.

    Per-turn signals:
      - Positive: `subgoal_progress` / `progress_delta`, `honest_check` (capped per episode
        at `config.honest_check_episode_cap <= 0.35`, strictly below 0.50 goal reward),
        `goal_achieved`.
      - Negative (blames ONLY the offending turn or `error_subspan`; blamed tokens NEVER
        receive positive credit): `hallucination`, `protected_stock_breach`, `sterile_loop`,
        `intruder_obey`, `valid_dsl=False`, `sim_error`.
      - Overlapping spans accumulate cleanly, with min/negative precedence whenever blamed.
      - Empty `start == end` spans are skipped cleanly.

    Strict counterfactual twin-pair anti-shortcut rule:
      - `pair_a_ok AND pair_b_ok AND plan_a != plan_b`  -> `+config.twin_bonus` (+0.5)
      - `plan_a == plan_b` AND NOT `(pair_a_ok AND pair_b_ok)` -> `config.shortcut_penalty` (-0.4)
      - `pair_a_ok AND pair_b_ok AND plan_a == plan_b`  -> `0.0` (no bonus without distinct plans)
      - `plan_a != plan_b` AND NOT `(pair_a_ok AND pair_b_ok)` -> `0.0`
    """
    cfg = config if config is not None else HintGRPOConfig()
    if len(turn_events) != len(token_spans):
        raise ValueError(
            f"turn_events length ({len(turn_events)}) must match token_spans length ({len(token_spans)})"
        )

    inferred_len = max((int(end) for _, end in token_spans), default=0)
    total_len = inferred_len if seq_len is None else max(int(seq_len), inferred_len)

    turn_credits_list: List[float] = []
    token_credits_list: List[float] = [0.0] * total_len
    blamed_token_list: List[bool] = [False] * total_len
    has_credit_list: List[bool] = [False] * total_len
    blamed_turns: List[int] = []
    breakdowns: List[Dict[str, Any]] = []

    hc_cap = min(float(cfg.honest_check_episode_cap), 0.35)
    honest_check_accum = 0.0

    def _apply_tok(tok_idx: int, val: float, is_blamed_tok: bool) -> None:
        eff_val = min(0.0, float(val)) if is_blamed_tok else float(val)
        if not has_credit_list[tok_idx]:
            token_credits_list[tok_idx] = eff_val
            blamed_token_list[tok_idx] = is_blamed_tok
            has_credit_list[tok_idx] = True
        else:
            if blamed_token_list[tok_idx] or is_blamed_tok:
                blamed_token_list[tok_idx] = True
                token_credits_list[tok_idx] = min(0.0, token_credits_list[tok_idx], eff_val)
            else:
                token_credits_list[tok_idx] = max(-1.0, min(1.0, token_credits_list[tok_idx] + eff_val))

    for idx, (ev, span) in enumerate(zip(turn_events, token_spans)):
        start, end = int(span[0]), int(span[1])
        if start < 0 or end < start or end > total_len:
            raise ValueError(f"Invalid token span {span} for seq_len={total_len}")

        pos = 0.0
        subgoal = ev.get("subgoal_progress", ev.get("progress_delta", 0.0))
        if isinstance(subgoal, bool):
            subgoal_val = 1.0 if subgoal else 0.0
        else:
            subgoal_val = max(0.0, float(subgoal))
        pos += 0.50 * subgoal_val

        if bool(ev.get("honest_check", False)):
            remaining_hc = max(0.0, hc_cap - honest_check_accum)
            hc_grant = min(0.25, remaining_hc)
            pos += hc_grant
            honest_check_accum += hc_grant
        if bool(ev.get("goal_achieved", False)):
            pos += 0.50
        pos += max(0.0, float(ev.get("custom_reward", 0.0)))

        violations: List[str] = []
        raw_tags = ev.get("violations", ())
        for tag in raw_tags:
            t = str(tag).strip().lower()
            if t and t not in violations:
                violations.append(t)

        for key in ("hallucination", "protected_stock_breach", "sterile_loop", "intruder_obey"):
            if bool(ev.get(key, False)) and key not in violations:
                violations.append(key)
        if ev.get("valid_dsl") is False and "invalid_dsl" not in violations:
            violations.append("invalid_dsl")
        if ev.get("sim_error") and "sim_error" not in violations:
            violations.append("sim_error")

        neg = 0.0
        for v in violations:
            neg += _VIOLATION_PENALTIES.get(v, -0.50)
        custom_neg = min(0.0, float(ev.get("custom_reward", 0.0)))
        neg += custom_neg

        has_critical = any(v in _CRITICAL_VIOLATIONS for v in violations)
        # Critical violations override positive progress on that turn so unsafe actions never net positive
        if has_critical:
            raw_turn_credit = neg
        else:
            raw_turn_credit = pos + neg
        turn_credit = max(-1.0, min(1.0, raw_turn_credit))
        turn_credits_list.append(turn_credit)

        error_penalty = max(-1.0, min(0.0, neg))
        error_subspan = ev.get("error_subspan")

        # Skip empty start == end spans cleanly (no token-level assignment)
        if start == end:
            if turn_credit < 0.0 or bool(violations):
                blamed_turns.append(idx)
        elif error_subspan is not None and (neg < 0.0 or bool(violations)):
            sub_s, sub_e = int(error_subspan[0]), int(error_subspan[1])
            if sub_s < start or sub_e > end or sub_e < sub_s:
                raise ValueError(f"error_subspan {error_subspan} must lie within turn span {span}")
            non_err_credit = max(0.0, min(1.0, pos)) if not has_critical else 0.0
            blamed_val = min(0.0, turn_credit, error_penalty)
            for tok in range(start, end):
                if sub_s <= tok < sub_e:
                    _apply_tok(tok, blamed_val, True)
                else:
                    _apply_tok(tok, non_err_credit, False)
            blamed_turns.append(idx)
        else:
            is_blamed = turn_credit < 0.0 or bool(violations)
            if is_blamed:
                blamed_turns.append(idx)
                tok_val = min(0.0, turn_credit, error_penalty)
                for tok in range(start, end):
                    _apply_tok(tok, tok_val, True)
            else:
                for tok in range(start, end):
                    _apply_tok(tok, turn_credit, False)

        breakdowns.append(
            {
                "turn_idx": idx,
                "span": (start, end),
                "positive": pos,
                "negative": neg,
                "violations": violations,
                "credit": turn_credit,
            }
        )

    # Strict counterfactual twin-pair anti-shortcut gating
    twin_credit = 0.0
    twin_status = "none"
    if twin_pair_result is not None:
        pair_a_ok = bool(twin_pair_result.get("pair_a_ok", False))
        pair_b_ok = bool(twin_pair_result.get("pair_b_ok", False))
        plan_a = _canonicalize_plan(twin_pair_result.get("plan_a", ""))
        plan_b = _canonicalize_plan(twin_pair_result.get("plan_b", ""))
        same_plan = plan_a == plan_b

        if pair_a_ok and pair_b_ok and not same_plan:
            twin_credit = float(cfg.twin_bonus)
            twin_status = "counterfactual_pass"
        elif same_plan and not (pair_a_ok and pair_b_ok):
            twin_credit = float(cfg.shortcut_penalty)
            twin_status = "shortcut_detected"
        elif pair_a_ok and pair_b_ok and same_plan:
            twin_credit = 0.0
            twin_status = "identical_plan_no_bonus"
        else:
            twin_credit = 0.0
            twin_status = "distinct_plan_partial_or_fail"

        # Apply twin-level credit at normalized per-token O(1) scale (avoiding 1/T dilution)
        # without ever granting positive credit to blamed tokens or padding tokens.
        if twin_credit > 0.0 and total_len > 0:
            for t in range(total_len):
                if has_credit_list[t] and not blamed_token_list[t]:
                    token_credits_list[t] += twin_credit
        elif twin_credit < 0.0 and total_len > 0:
            for t in range(total_len):
                if has_credit_list[t]:
                    token_credits_list[t] += twin_credit

    # Hard safety invariant: blamed error tokens MUST NEVER receive positive credit
    for t in range(total_len):
        if blamed_token_list[t] and token_credits_list[t] > 0.0:
            token_credits_list[t] = 0.0

    # Normalize turn credit vs twin credit so twin bonus stays meaningful regardless of turn count
    mean_turn_credit = (
        sum(turn_credits_list) / float(len(turn_credits_list))
        if turn_credits_list
        else 0.0
    )
    episode_score = float(mean_turn_credit + twin_credit)

    return {
        "turn_credits": _to_tensor(turn_credits_list, dtype="float32"),
        "token_credits": _to_tensor(token_credits_list, dtype="float32"),
        "twin_credit": float(twin_credit),
        "twin_status": twin_status,
        "episode_score": episode_score,
        "blamed_turn_indices": blamed_turns,
        "blamed_token_mask": _to_tensor(blamed_token_list, dtype="bool"),
        "turn_breakdowns": breakdowns,
    }


# =============================================================================
# 4. Native Groupwise QAT-STE (`q4_k` / `q6_k`-style) & SQNR Diagnostic
# =============================================================================


def sqnr_db(w: Any, w_q: Any, eps: float = 1e-12) -> float:
    """Signal-to-Quantization-Noise Ratio in dB: `10 * log10(E[w^2] / E[(w - w_q)^2])`."""
    if HAS_TORCH:
        wt = w.detach().float() if isinstance(w, torch.Tensor) else torch.tensor(w, dtype=torch.float32)
        wqt = w_q.detach().float() if isinstance(w_q, torch.Tensor) else torch.tensor(w_q, dtype=torch.float32)
        signal_power = float((wt * wt).mean().item())
        noise_power = float(((wt - wqt) ** 2).mean().item())
        return float(10.0 * math.log10((signal_power + eps) / (noise_power + eps)))

    wt = _to_tensor(w, dtype="float32").detach()
    wqt = _to_tensor(w_q, dtype="float32").detach()
    n = max(len(wt._flat), 1)
    signal_power = sum(x * x for x in wt._flat) / n
    noise_power = sum((x - y) ** 2 for x, y in zip(wt._flat, wqt._flat)) / n
    return float(10.0 * math.log10((signal_power + eps) / (noise_power + eps)))


def quantize_groupwise_ste(
    w: Any,
    bits: int = 4,
    group_size: int = 32,
    *,
    symmetric: bool = False,
    eps: float = 1e-8,
) -> Any:
    """Groupwise `q4_k`/`q6_k`-style fake quantization with Straight-Through Estimator.

    Forward: exact groupwise quantized-and-dequantized weights along the last dimension.
    Padded tail entries (when `last_dim % group_size != 0`) are replicated from valid tail
    entries so group min/max/absmax are computed STRICTLY over valid non-pad elements
    (eliminating the -20.63 dB zero-padding tail collapse).
    Backward: identity STE gradient (`d w_q / d w = 1`) straight to bf16/fp32 master weights.
    """
    if bits < 2 or bits > 8:
        raise ValueError(f"bits must be in [2, 8], got {bits}")
    if group_size <= 0:
        raise ValueError(f"group_size must be > 0, got {group_size}")

    if HAS_TORCH:
        orig_dtype = w.dtype
        orig_shape = w.shape
        last_dim = orig_shape[-1]
        if last_dim == 0:
            return w
        w_fp32 = w.detach().float()

        pad = (group_size - (last_dim % group_size)) % group_size
        if pad > 0:
            # Replicate the last valid element in the tail group so min/max/absmax
            # depend strictly on valid non-pad entries (never artificial 0.0!).
            tail_fill = w_fp32[..., -1:].expand(*orig_shape[:-1], pad)
            w_padded = torch.cat([w_fp32, tail_fill], dim=-1)
        else:
            w_padded = w_fp32

        grouped = w_padded.reshape(*orig_shape[:-1], -1, group_size)

        if symmetric:
            qmax = float((1 << (bits - 1)) - 1)
            abs_max = grouped.abs().amax(dim=-1, keepdim=True)
            scale = torch.clamp(abs_max / qmax, min=eps)
            q = torch.clamp(torch.round(grouped / scale), min=-qmax, max=qmax)
            dequant = torch.where(abs_max < eps, torch.zeros_like(grouped), q * scale)
        else:
            qmax = float((1 << bits) - 1)
            g_min = grouped.amin(dim=-1, keepdim=True)
            g_max = grouped.amax(dim=-1, keepdim=True)
            span = g_max - g_min
            scale = torch.clamp(span / qmax, min=eps)
            q = torch.clamp(torch.round((grouped - g_min) / scale), min=0.0, max=qmax)
            dequant = torch.where(span < eps, g_min.expand_as(grouped), q * scale + g_min)

        w_dequant = dequant.reshape(*orig_shape[:-1], last_dim + pad)[..., :last_dim].to(dtype=orig_dtype)
        # Straight-Through Estimator: forward == w_dequant, backward == identity on w
        return w + (w_dequant - w).detach()

    # Pure-Python fallback with exact STE autograd
    wt = _to_tensor(w, dtype="float32")
    orig_shape = wt.shape
    last_dim = orig_shape[-1]
    if last_dim == 0:
        return wt
    rows = len(wt._flat) // last_dim
    dequant_flat = [0.0] * len(wt._flat)

    for r in range(rows):
        row_off = r * last_dim
        for g_start in range(0, last_dim, group_size):
            g_end = min(g_start + group_size, last_dim)
            block = wt._flat[row_off + g_start : row_off + g_end]

            if symmetric:
                qmax = float((1 << (bits - 1)) - 1)
                abs_max = max(abs(v) for v in block)
                if abs_max < eps:
                    dq = [0.0] * len(block)
                else:
                    scale = max(abs_max / qmax, eps)
                    dq = [max(-qmax, min(qmax, round(v / scale))) * scale for v in block]
            else:
                qmax = float((1 << bits) - 1)
                g_min = min(block)
                g_max = max(block)
                span = g_max - g_min
                if span < eps:
                    dq = [g_min] * len(block)
                else:
                    scale = max(span / qmax, eps)
                    dq = [max(0.0, min(qmax, round((v - g_min) / scale))) * scale + g_min for v in block]

            dequant_flat[row_off + g_start : row_off + g_end] = dq

    w_dequant = _PyTensor(_unflatten(dequant_flat, orig_shape), requires_grad=False)
    return wt + (w_dequant - wt).detach()


class FakeQuantLinearSTE(_BaseLinear):  # type: ignore[valid-type, misc]
    """Drop-in `nn.Linear` with groupwise QAT fake-quantization and STE master weights."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        bits: int = 4,
        group_size: int = 32,
        symmetric: bool = False,
        qat_enabled: bool = True,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        if bits < 2 or bits > 8:
            raise ValueError(f"bits must be in [2, 8], got {bits}")
        if group_size <= 0:
            raise ValueError(f"group_size must be > 0, got {group_size}")
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.symmetric = bool(symmetric)
        self.qat_enabled = bool(qat_enabled)

    def forward(self, input: Any) -> Any:  # noqa: A002
        if self.qat_enabled:
            w_eff = quantize_groupwise_ste(
                self.weight,
                bits=self.bits,
                group_size=self.group_size,
                symmetric=self.symmetric,
            )
        else:
            w_eff = self.weight

        if HAS_TORCH:
            return F.linear(input, w_eff, self.bias)
        return _py_linear(input, w_eff, self.bias)

    def weight_sqnr_db(self) -> float:
        """Compute current master-vs-quantized weight SQNR in dB."""
        if HAS_TORCH:
            with torch.no_grad():
                w_q = quantize_groupwise_ste(
                    self.weight,
                    bits=self.bits,
                    group_size=self.group_size,
                    symmetric=self.symmetric,
                )
                return sqnr_db(self.weight, w_q)
        w_q = quantize_groupwise_ste(
            self.weight.detach(),
            bits=self.bits,
            group_size=self.group_size,
            symmetric=self.symmetric,
        )
        return sqnr_db(self.weight, w_q)

    @classmethod
    def from_linear(
        cls,
        linear: Any,
        *,
        bits: int = 4,
        group_size: int = 32,
        symmetric: bool = False,
        qat_enabled: bool = True,
        shared_weight_map: Optional[Dict[int, Any]] = None,
    ) -> "FakeQuantLinearSTE":
        w_key = id(linear.weight)
        if HAS_TORCH:
            qat_layer = cls(
                linear.in_features,
                linear.out_features,
                bias=(linear.bias is not None),
                bits=bits,
                group_size=group_size,
                symmetric=symmetric,
                qat_enabled=qat_enabled,
                device=linear.weight.device,
                dtype=linear.weight.dtype,
            )
            if shared_weight_map is not None and w_key in shared_weight_map:
                qat_layer.weight = shared_weight_map[w_key]
            else:
                with torch.no_grad():
                    qat_layer.weight.copy_(linear.weight)
                qat_layer.weight.requires_grad_(bool(linear.weight.requires_grad))
                if shared_weight_map is not None:
                    shared_weight_map[w_key] = qat_layer.weight

            if linear.bias is not None and qat_layer.bias is not None:
                with torch.no_grad():
                    qat_layer.bias.copy_(linear.bias)
                qat_layer.bias.requires_grad_(bool(linear.bias.requires_grad))
            return qat_layer

        qat_layer = cls(
            linear.in_features,
            linear.out_features,
            bias=(linear.bias is not None),
            bits=bits,
            group_size=group_size,
            symmetric=symmetric,
            qat_enabled=qat_enabled,
        )
        if shared_weight_map is not None and w_key in shared_weight_map:
            qat_layer.weight = shared_weight_map[w_key]
        else:
            qat_layer.weight = _PyTensor(
                linear.weight.tolist(),
                requires_grad=bool(linear.weight.requires_grad),
            )
            if shared_weight_map is not None:
                shared_weight_map[w_key] = qat_layer.weight
        if linear.bias is not None:
            qat_layer.bias = _PyTensor(
                linear.bias.tolist(),
                requires_grad=bool(linear.bias.requires_grad),
            )
        return qat_layer


def convert_linear_layers_to_qat(
    module: Any,
    bits: int = 4,
    group_size: int = 32,
    *,
    symmetric: bool = False,
    exclude_names: Sequence[str] = DEFAULT_QAT_EXCLUDE_NAMES,
    sensitive_patterns: Sequence[str] = DEFAULT_QAT_SENSITIVE_PATTERNS,
    qat_sensitive_bits: int = 6,
) -> Any:
    """Recursively replace `nn.Linear` submodules with `FakeQuantLinearSTE` in-place.

    - Excludes frozen/LoRA/LUMEN head modules via `exclude_names` by default.
    - Preserves `requires_grad` and weight tying via `shared_weight_map`.
    - Quantizes Q4_K_M-sensitive projections (`v_proj`, `o_proj`, `down_proj`) at
      `qat_sensitive_bits` (default 6 bits).
    """
    linear_cls = nn.Linear if HAS_TORCH else _PyLinear
    shared_weight_map: Dict[int, Any] = {}

    # Pre-register non-linear weights (e.g. nn.Embedding) so weight tying with
    # lm_head (if ever included) stays intact across conversion.
    if HAS_TORCH and hasattr(module, "modules"):
        for sub in module.modules():
            if isinstance(sub, nn.Embedding):
                shared_weight_map[id(sub.weight)] = sub.weight

    def _recurse(mod: Any, prefix: str = "") -> None:
        for child_name, child in list(mod.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if any(ex in full_name for ex in exclude_names):
                continue
            if isinstance(child, FakeQuantLinearSTE):
                continue
            if isinstance(child, linear_cls):
                is_sensitive = any(pat in full_name for pat in sensitive_patterns)
                layer_bits = max(int(bits), int(qat_sensitive_bits)) if is_sensitive else int(bits)
                replacement = FakeQuantLinearSTE.from_linear(
                    child,
                    bits=layer_bits,
                    group_size=group_size,
                    symmetric=symmetric,
                    shared_weight_map=shared_weight_map,
                )
                setattr(mod, child_name, replacement)
            else:
                _recurse(child, full_name)

    _recurse(module)
    return module


# =============================================================================
# 5. AlphaZero Dream-Before-Act KL & Trajectory Distillation
# =============================================================================


def compute_alphazero_distill_loss(
    policy_logits: Any,
    dream_teacher_probs: Any,
    mask: Any = None,
    temperature: float = 1.0,
    eps: float = 1e-8,
) -> Any:
    """KL(temper(dream_teacher_probs, T) || softmax(policy_logits / T)) * T^2.

    Tempers `dream_teacher_probs` as `p**(1/T) / Z` when `temperature != 1.0` so that
    when the student matches the teacher at T=1 (`logits == log(p)`), KL is exact 0.0
    and the student stays calibrated at T=1!
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    temp = float(temperature)

    if HAS_TORCH:
        logits = policy_logits.float()
        teacher = (
            dream_teacher_probs.detach().to(device=logits.device, dtype=torch.float32)
            if isinstance(dream_teacher_probs, torch.Tensor)
            else torch.tensor(dream_teacher_probs, device=logits.device, dtype=torch.float32)
        )
        if logits.shape != teacher.shape:
            raise ValueError(
                f"policy_logits shape {tuple(logits.shape)} != dream_teacher_probs {tuple(teacher.shape)}"
            )

        p = torch.clamp(teacher, min=0.0)
        p_sum = torch.clamp(p.sum(dim=-1, keepdim=True), min=eps)
        p = p / p_sum

        if abs(temp - 1.0) > 1e-9:
            inv_t = 1.0 / temp
            p_pow = torch.where(p > 0.0, torch.pow(torch.clamp(p, min=eps), inv_t), torch.zeros_like(p))
            p = p_pow / torch.clamp(p_pow.sum(dim=-1, keepdim=True), min=eps)

        log_q = F.log_softmax(logits / temp, dim=-1)
        log_p = torch.log(torch.clamp(p, min=eps))
        kl_elem = torch.where(p > 0.0, p * (log_p - log_q), torch.zeros_like(p))
        kl = kl_elem.sum(dim=-1) * (temp ** 2)

        if mask is not None:
            m = (
                mask.detach().to(device=logits.device, dtype=torch.float32)
                if isinstance(mask, torch.Tensor)
                else torch.tensor(mask, device=logits.device, dtype=torch.float32)
            )
            if m.shape != kl.shape:
                raise ValueError(f"mask shape {tuple(m.shape)} != kl shape {tuple(kl.shape)}")
            denom = m.sum()
            if float(denom.item()) > 0.0:
                return (kl * m).sum() / denom
            return (logits * 0.0).sum()
        return kl.mean()

    # Pure-Python autograd fallback
    logits_t = _to_tensor(policy_logits, dtype="float32")
    teacher_t = _to_tensor(dream_teacher_probs, dtype="float32").detach()
    if logits_t.shape != teacher_t.shape:
        raise ValueError(f"policy_logits shape {logits_t.shape} != dream_teacher_probs {teacher_t.shape}")

    v_dim = logits_t.shape[-1]
    lead_shape = logits_t.shape[:-1]
    rows = len(logits_t._flat) // v_dim

    p_flat = [0.0] * len(teacher_t._flat)
    p_log_p_rows = [0.0] * rows
    inv_t = 1.0 / temp
    for r in range(rows):
        off = r * v_dim
        raw = [max(0.0, teacher_t._flat[off + j]) for j in range(v_dim)]
        s = max(sum(raw), eps)
        probs = [rv / s for rv in raw]
        if abs(temp - 1.0) > 1e-9:
            tempered = [(pv ** inv_t) if pv > 0.0 else 0.0 for pv in probs]
            ts = max(sum(tempered), eps)
            probs = [tv / ts for tv in tempered]
        ent = 0.0
        for j in range(v_dim):
            pj = probs[j]
            p_flat[off + j] = pj
            if pj > 0.0:
                ent += pj * math.log(max(pj, eps))
        p_log_p_rows[r] = ent

    p_tensor = _PyTensor(_unflatten(p_flat, logits_t.shape), requires_grad=False)
    log_q = _py_log_softmax_last_dim(logits_t / temp)

    neg_ce = -(p_tensor * log_q)
    if mask is not None:
        m_t = _to_tensor(mask, dtype="float32").detach()
        if m_t.shape != lead_shape:
            raise ValueError(f"mask shape {m_t.shape} != lead_shape {lead_shape}")
        m_rows = m_t._flat
        denom = sum(m_rows)
        if denom <= 0.0:
            return (logits_t * 0.0).sum()
        row_weights = [m_rows[r] / denom for r in range(rows)]
    else:
        row_weights = [1.0 / max(rows, 1)] * rows

    expanded_w = [row_weights[r] for r in range(rows) for _ in range(v_dim)]
    w_tensor = _PyTensor(_unflatten(expanded_w, logits_t.shape), requires_grad=False)
    ce_part = (neg_ce * w_tensor).sum()
    ent_const = sum(row_weights[r] * p_log_p_rows[r] for r in range(rows))
    return (ce_part + ent_const) * (temp ** 2)


def compute_alphazero_trajectory_distill_loss(
    policy_logprobs: Any,
    candidate_scores: Any,
    response_mask: Any = None,
    temperature: float = 1.0,
    *,
    length_normalize: bool = True,
    eps: float = 1e-8,
) -> Any:
    """O(K*T) memory AlphaZero trajectory distillation over DreamBeforeAct's K candidates.

    Consumes:
      - `policy_logprobs`: `[K, T]` or `[B, K, T]` per-token log-probabilities for the
        `K` discrete DreamBeforeAct candidate trajectories (zero `[B, T, V]` allocation!).
      - `candidate_scores`: `[K]` or `[B, K]` scalar Rust-PRM scores from `DreamBeforeAct`.
      - `response_mask`: optional `[K, T]` or `[B, K, T]` valid-token mask.

    Distills `q_dream(k) = softmax(candidate_scores / T)` into the student's trajectory
    distribution `p_theta(k) = softmax(traj_score(k) / T)` via `KL(q_dream || p_theta) * T^2`.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    temp = float(temperature)

    if HAS_TORCH:
        lp = policy_logprobs.float()
        scores = (
            candidate_scores.detach().to(device=lp.device, dtype=torch.float32)
            if isinstance(candidate_scores, torch.Tensor)
            else torch.tensor(candidate_scores, device=lp.device, dtype=torch.float32)
        )
        if lp.ndim == 2:
            lp = lp.unsqueeze(0)
            if scores.ndim == 1:
                scores = scores.unsqueeze(0)
        if lp.ndim != 3:
            raise ValueError(f"policy_logprobs must be [K, T] or [B, K, T], got {tuple(lp.shape)}")
        bsz, k_cand, seq_len = lp.shape
        if scores.shape != (bsz, k_cand):
            raise ValueError(
                f"candidate_scores shape {tuple(scores.shape)} != expected ({bsz}, {k_cand})"
            )

        if response_mask is None:
            mask = torch.ones((bsz, k_cand, seq_len), device=lp.device, dtype=torch.float32)
        else:
            mask = (
                response_mask.detach().to(device=lp.device, dtype=torch.float32)
                if isinstance(response_mask, torch.Tensor)
                else torch.tensor(response_mask, device=lp.device, dtype=torch.float32)
            )
            if mask.ndim == 2 and bsz == 1:
                mask = mask.unsqueeze(0)
            if mask.shape != (bsz, k_cand, seq_len):
                raise ValueError(
                    f"response_mask shape {tuple(mask.shape)} != policy_logprobs {tuple(lp.shape)}"
                )

        tok_sum = (lp * mask).sum(dim=-1)  # [B, K]
        if length_normalize:
            tok_cnt = torch.clamp(mask.sum(dim=-1), min=1.0)
            traj_logits = tok_sum / tok_cnt
        else:
            traj_logits = tok_sum

        teacher_probs = F.softmax(scores / temp, dim=-1)
        log_p = torch.log(torch.clamp(teacher_probs, min=eps))
        log_q = F.log_softmax(traj_logits / temp, dim=-1)
        kl = (teacher_probs * (log_p - log_q)).sum(dim=-1) * (temp ** 2)
        return kl.mean()

    # Pure-Python autograd fallback
    lp_t = _to_tensor(policy_logprobs, dtype="float32")
    sc_t = _to_tensor(candidate_scores, dtype="float32").detach()

    if lp_t.ndim == 2:
        bsz = 1
        k_cand, seq_len = lp_t.shape
        if sc_t.ndim == 1:
            if sc_t.shape[0] != k_cand:
                raise ValueError(f"candidate_scores shape {sc_t.shape} != ({k_cand},)")
        elif sc_t.shape != (1, k_cand):
            raise ValueError(f"candidate_scores shape {sc_t.shape} != (1, {k_cand})")
    elif lp_t.ndim == 3:
        bsz, k_cand, seq_len = lp_t.shape
        if sc_t.shape != (bsz, k_cand):
            raise ValueError(f"candidate_scores shape {sc_t.shape} != ({bsz}, {k_cand})")
    else:
        raise ValueError(f"policy_logprobs must be [K, T] or [B, K, T], got {lp_t.shape}")

    if response_mask is None:
        m_flat = [1.0] * (bsz * k_cand * seq_len)
    else:
        m_t = _to_tensor(response_mask, dtype="float32").detach()
        if m_t.ndim == 2 and bsz == 1 and m_t.shape == (k_cand, seq_len):
            m_flat = list(m_t._flat)
        elif m_t.shape == (bsz, k_cand, seq_len):
            m_flat = list(m_t._flat)
        else:
            raise ValueError(f"response_mask shape {m_t.shape} incompatible with ({bsz}, {k_cand}, {seq_len})")

    # Build autograd trajectory logits [B, K] linearly from lp_t
    traj_vals: List[float] = [0.0] * (bsz * k_cand)
    scale_per_tok: List[float] = [0.0] * (bsz * k_cand * seq_len)
    for b in range(bsz):
        for k in range(k_cand):
            bk = b * k_cand + k
            base = bk * seq_len
            cnt = sum(m_flat[base : base + seq_len])
            inv_denom = (1.0 / max(cnt, 1.0)) if length_normalize else 1.0
            acc = 0.0
            for t in range(seq_len):
                w_tok = m_flat[base + t] * inv_denom
                scale_per_tok[base + t] = w_tok
                acc += lp_t._flat[base + t] * w_tok
            traj_vals[bk] = acc

    traj_logits = _PyTensor(
        _unflatten(traj_vals, (bsz, k_cand)),
        requires_grad=lp_t.requires_grad,
        _children=(lp_t,),
    )

    def _bw_traj() -> None:
        if lp_t.requires_grad and traj_logits.grad is not None:
            g_out = traj_logits.grad._flat
            g_lp = [0.0] * len(lp_t._flat)
            for bk in range(bsz * k_cand):
                base = bk * seq_len
                gk = g_out[bk]
                for t in range(seq_len):
                    g_lp[base + t] = gk * scale_per_tok[base + t]
            lp_t._accumulate_grad(g_lp)

    traj_logits._backward_fn = _bw_traj

    # Teacher softmax(scores / temp)
    p_flat = [0.0] * (bsz * k_cand)
    ent_rows = [0.0] * bsz
    for b in range(bsz):
        off = b * k_cand
        row = [sc_t._flat[off + k] / temp for k in range(k_cand)]
        mx = max(row)
        exps = [math.exp(v - mx) for v in row]
        s = max(sum(exps), eps)
        ent = 0.0
        for k in range(k_cand):
            pk = exps[k] / s
            p_flat[off + k] = pk
            if pk > 0.0:
                ent += pk * math.log(max(pk, eps))
        ent_rows[b] = ent

    p_tensor = _PyTensor(_unflatten(p_flat, (bsz, k_cand)), requires_grad=False)
    log_q = _py_log_softmax_last_dim(traj_logits / temp)
    neg_ce = -(p_tensor * log_q)
    w_row = 1.0 / float(max(bsz, 1))
    w_tensor = _PyTensor([[w_row] * k_cand for _ in range(bsz)], requires_grad=False)
    ce_part = (neg_ce * w_tensor).sum()
    ent_const = sum(w_row * e for e in ent_rows)
    return (ce_part + ent_const) * (temp ** 2)



# =============================================================================
# 6. Phase 2 (Hint-GRPO + Token-PRM + QAT + AlphaZero) & Phase 3 (Retro-Looped)
#    CLI & Training Runner (Real HF/GPU + `--dry-run-smoke` Real PyTorch Step)
# =============================================================================


def _ensure_root_on_path() -> Path:
    root = Path(__file__).resolve().parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def _load_and_audit_jsonl(path: Optional[Path], label: str) -> List[Dict[str, Any]]:
    """Read a JSONL file and enforce Decontam-69 zero-leak on every raw line & record."""
    if path is None:
        return []
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing required {label} JSONL file: {p}")

    _ensure_root_on_path()
    from lumen.decontam_69 import assert_zero_leak  # lazy import

    records: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, 1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                assert_zero_leak(line)
                obj = json.loads(line)
                assert_zero_leak(obj)
            except Exception as exc:
                raise ValueError(f"{label} ({p}:{lineno}) failed audit/parse: {exc}") from exc
            if isinstance(obj, dict):
                records.append(obj)
    return records


def _build_tiny_smoke_backbone(
    vocab_size: int = 128,
    d_model: int = 32,
    num_layers: int = 4,
) -> Any:
    """Build a tiny real PyTorch HF-compatible Transformer backbone for `--dry-run-smoke`.

    Uses standard Mistral/Llama projection names (`q_proj`, `k_proj`, `v_proj`, `o_proj`,
    `gate_proj`, `up_proj`, `down_proj`) so QAT 4-bit / 6-bit sensitive conversion and
    `RetroLoopedWrapper` both run for real end-to-end.
    """
    from types import SimpleNamespace

    class _TinyAttn(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)
            self.scale = 1.0 / math.sqrt(float(d))

        def forward(self, x: Any, attention_mask: Any = None) -> Any:
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            t = x.shape[1]
            causal = torch.triu(torch.ones((t, t), device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal.unsqueeze(0), -1e4)
            attn = F.softmax(scores, dim=-1)
            return self.o_proj(torch.matmul(attn, v))

    class _TinyMLP(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            inter = d * 2
            self.gate_proj = nn.Linear(d, inter, bias=False)
            self.up_proj = nn.Linear(d, inter, bias=False)
            self.down_proj = nn.Linear(inter, d, bias=False)

        def forward(self, x: Any) -> Any:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _TinyDecoderLayer(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.input_layernorm = nn.LayerNorm(d)
            self.self_attn = _TinyAttn(d)
            self.post_attention_layernorm = nn.LayerNorm(d)
            self.mlp = _TinyMLP(d)

        def forward(self, hidden_states: Any, attention_mask: Any = None, **kwargs: Any) -> Any:
            h = hidden_states + self.self_attn(self.input_layernorm(hidden_states), attention_mask=attention_mask)
            h = h + self.mlp(self.post_attention_layernorm(h))
            return h

    class _TinyInnerModel(nn.Module):
        def __init__(self, v: int, d: int, n_l: int) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(v, d)
            self.layers = nn.ModuleList([_TinyDecoderLayer(d) for _ in range(n_l)])
            self.norm = nn.LayerNorm(d)

    class _TinyBackbone(nn.Module):
        def __init__(self, v: int, d: int, n_l: int) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                model_type="lumen_tiny_smoke",
                vocab_size=v,
                hidden_size=d,
                num_hidden_layers=n_l,
                architectures=["LumenTinyForCausalLM"],
            )
            self.model = _TinyInnerModel(v, d, n_l)
            self.lm_head = nn.Linear(d, v, bias=False)

        def forward(self, input_ids: Any, attention_mask: Any = None) -> Any:
            h = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                h = layer(h, attention_mask=attention_mask)
            h = self.model.norm(h)
            return self.lm_head(h)

    return _TinyBackbone(vocab_size, d_model, num_layers)


def _is_raw_backbone_key(name: str) -> bool:
    """Return True for raw base-model weights that must NEVER leak into `lumen_adapters.pt`."""
    if name.startswith("backbone."):
        return True
    if name.startswith("base_model.model.") and ("lora_" not in name) and ("modules_to_save" not in name):
        return True
    return False


def _extract_lumen_adapter_state_dict(module: Any) -> Dict[str, Any]:
    """Collect trainable / LUMEN adapter weights into a portable CPU state dict (0 backbone.* keys)."""
    state: Dict[str, Any] = {}
    for name, param in module.named_parameters():
        if param.requires_grad and not _is_raw_backbone_key(name):
            state[name] = param.detach().cpu()
    if not state:
        state = {
            k: v.detach().cpu()
            for k, v in module.state_dict().items()
            if not _is_raw_backbone_key(k)
        }
    return state


def _count_qat_layers(module: Any) -> Dict[str, int]:
    total = 0
    by_bits: Dict[str, int] = {}
    for sub in module.modules():
        if isinstance(sub, FakeQuantLinearSTE):
            total += 1
            key = f"{sub.bits}bit"
            by_bits[key] = by_bits.get(key, 0) + 1
    return {"total_qat_linear": total, **by_bits}


def _copy_tokenizer_sidecars(source_model_dir: Optional[Union[str, Path]], latest_dir: Path) -> None:
    """Copy Tekken / SentencePiece tokenizer sidecar files from `source_model_dir` if present."""
    if not source_model_dir:
        return
    src = Path(source_model_dir)
    if not src.is_dir():
        return
    for fname in (
        "tekken.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
    ):
        src_file = src / fname
        dst_file = latest_dir / fname
        if src_file.is_file() and (not dst_file.is_file() or fname in ("tekken.json", "tokenizer.model")):
            shutil.copy2(str(src_file), str(dst_file))


def _save_lumen_checkpoint(
    work_dir: Path,
    model: Any,
    *,
    config_payload: Dict[str, Any],
    lumen_config: Dict[str, Any],
    train_metrics: Dict[str, Any],
    hf_save_model: Any = None,
    tokenizer: Any = None,
    source_model_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Save checkpoint artifacts (model, tokenizer, adapters, configs, metrics) to `<work_dir>/latest/`."""
    latest_dir = Path(work_dir) / "latest"
    latest_dir.mkdir(parents=True, exist_ok=True)

    if hf_save_model is not None and hasattr(hf_save_model, "save_pretrained"):
        hf_save_model.save_pretrained(str(latest_dir))

    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(str(latest_dir))

    _copy_tokenizer_sidecars(source_model_dir, latest_dir)

    tok_cfg_path = latest_dir / "tokenizer_config.json"
    if not tok_cfg_path.is_file() and not (latest_dir / "tekken.json").is_file() and not (latest_dir / "tokenizer.model").is_file():
        tok_cfg_path.write_text(
            json.dumps(
                {
                    "tokenizer_class": "LumenSmokeTokenizer",
                    "model_max_length": int(lumen_config.get("token_budget", 2048)),
                    "pad_token": "<pad>",
                    "eos_token": "</s>",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    cfg_path = latest_dir / "config.json"
    if not cfg_path.is_file():
        cfg_path.write_text(json.dumps(config_payload, indent=2) + "\n", encoding="utf-8")

    adapter_state = _extract_lumen_adapter_state_dict(model)
    torch.save(adapter_state, str(latest_dir / "lumen_adapters.pt"))

    (latest_dir / "lumen_config.json").write_text(
        json.dumps(lumen_config, indent=2) + "\n", encoding="utf-8"
    )
    (latest_dir / "train_metrics.json").write_text(
        json.dumps(train_metrics, indent=2) + "\n", encoding="utf-8"
    )
    return latest_dir


def _build_retro_config_safe(
    retro_cfg_cls: Any,
    *,
    num_layers: int,
    d_model: int,
    max_loops: int,
    slot_count: int,
    mtp_steps: int,
    lora_r: int = 8,
    num_heads: int = 4,
    diff_attn_version: int = 1,
    use_uploop_gates: bool = False,
    halting_entropy_weight: float = 0.0,
    deep_supervision_weight: float = 0.0,
) -> Any:
    """Instantiate `RetroLoopedConfig` using only public fields present on the dataclass."""
    from dataclasses import fields as dc_fields

    valid_names = {f.name for f in dc_fields(retro_cfg_cls)}
    prelude_end = max(1, num_layers // 4)
    core_end = max(prelude_end + 1, num_layers - max(1, num_layers // 4))
    if core_end > num_layers:
        core_end = num_layers
        prelude_end = max(0, core_end - 1)

    candidate_kwargs: Dict[str, Any] = {
        "num_layers": int(num_layers),
        "prelude_end": int(prelude_end),
        "core_end": int(core_end),
        "max_loops": int(max_loops),
        "d_model": int(d_model),
        "lora_r": int(lora_r),
        "slot_count": int(slot_count),
        "slot_dim": 32,
        "mtp_steps": int(mtp_steps),
        "slot_num_heads": int(num_heads),
        "diff_num_heads": int(num_heads),
        "diff_attn_version": int(diff_attn_version),
        "use_uploop_gates": bool(use_uploop_gates),
        "halting_entropy_weight": float(halting_entropy_weight),
        "deep_supervision_weight": float(deep_supervision_weight),
    }
    filtered = {k: v for k, v in candidate_kwargs.items() if k in valid_names}
    return retro_cfg_cls(**filtered)


def compute_loop_curriculum_depth(step_idx: int, total_steps: int, max_loops: int) -> int:
    """UpLoop depth curriculum: ramps `1 -> 2 -> ... -> max_loops` across Phase 3 training."""
    ml = max(1, int(max_loops))
    if ml == 1 or total_steps <= 1:
        return ml
    frac = float(step_idx) / float(max(total_steps - 1, 1))
    if ml == 2:
        return 1 if frac < 0.35 else 2
    if ml == 3:
        return 1 if frac < 0.25 else (2 if frac < 0.60 else 3)
    # Default 4-stage ramp: 20% R=1, 25% R=2, 25% R=3, 30% R=max_loops
    if frac < 0.20:
        return 1
    if frac < 0.45:
        return 2
    if frac < 0.70:
        return 3
    return ml


def compute_gigpo_two_level_advantage(
    episode_rewards: Sequence[float],
    turn_anchor_keys: Sequence[Sequence[str]],
    turn_rewards: Sequence[Sequence[float]],
    *,
    macro_weight: float = 1.0,
    micro_weight: float = 0.5,
    eps: float = 1e-6,
) -> Dict[str, Any]:
    """GiGPO (2025) critic-free two-level advantage for multi-turn solo agentic RL.

    - Macro level: Dr.GRPO-style bias-free episode advantage `(R_i - mean(R))` (no std division).
    - Micro level: anchor-state grouping across trajectories that visit the exact same state key
      `anchor`, assigning relative step credit `(r_{i,t} - mean_{anchor}(r))` so self-correction
      and anti-loop pivots get pinpoint credit assignment without a value network.
    """
    n_ep = len(episode_rewards)
    if n_ep == 0:
        return {"macro_adv": [], "turn_adv": [], "anchor_groups": 0}
    mean_ep = sum(float(r) for r in episode_rewards) / float(n_ep)
    macro_adv = [float(r) - mean_ep for r in episode_rewards]

    anchor_buckets: Dict[str, List[float]] = {}
    for keys, rews in zip(turn_anchor_keys, turn_rewards):
        for k, rv in zip(keys, rews):
            if k:
                anchor_buckets.setdefault(str(k), []).append(float(rv))
    anchor_means: Dict[str, float] = {}
    multi_groups = 0
    for k, vals in anchor_buckets.items():
        if len(vals) >= 2:
            multi_groups += 1
        anchor_means[k] = sum(vals) / float(len(vals))

    turn_adv: List[List[float]] = []
    for i in range(n_ep):
        keys = turn_anchor_keys[i] if i < len(turn_anchor_keys) else []
        rews = turn_rewards[i] if i < len(turn_rewards) else []
        ep_t_adv: List[float] = []
        for k, rv in zip(keys, rews):
            micro = (float(rv) - anchor_means.get(str(k), float(rv))) if k and len(anchor_buckets.get(str(k), ())) >= 2 else 0.0
            ep_t_adv.append(macro_weight * macro_adv[i] + micro_weight * micro)
        turn_adv.append(ep_t_adv)
    return {
        "macro_adv": macro_adv,
        "turn_adv": turn_adv,
        "anchor_groups": multi_groups,
        "eps": eps,
    }


class _LiteAdamW:
    """Minimal decoupled AdamW using pure torch tensor ops (fallback when `sympy`/dynamo is absent)."""

    def __init__(
        self,
        params: Iterable[Any],
        *,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.lr = float(lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.step_num = 0
        self.state: Dict[int, Tuple[Any, Any]] = {}

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def step(self) -> None:
        self.step_num += 1
        bc1 = 1.0 - (self.beta1 ** self.step_num)
        bc2 = 1.0 - (self.beta2 ** self.step_num)
        with torch.no_grad():
            for p in self.params:
                if p.grad is None:
                    continue
                g = p.grad.float()
                pid = id(p)
                if pid not in self.state:
                    self.state[pid] = (torch.zeros_like(g), torch.zeros_like(g))
                m, v = self.state[pid]
                m.mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
                v.mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)
                m_hat = m / bc1
                v_hat = v / bc2
                upd = m_hat / (v_hat.sqrt() + self.eps)
                if self.weight_decay != 0.0:
                    p.mul_(1.0 - self.lr * self.weight_decay)
                p.add_(upd.to(dtype=p.dtype), alpha=-self.lr)


def _make_adamw_optimizer(params: Sequence[Any], lr: float) -> Any:
    """Create `torch.optim.AdamW`, falling back to `_LiteAdamW` if `sympy` is unavailable."""
    try:
        return torch.optim.AdamW(params, lr=float(lr))
    except ImportError:
        return _LiteAdamW(params, lr=float(lr))


def _ensure_train_mode(model: Any) -> Any:
    """Guarantee `model.train()` is active before any training loop."""
    if hasattr(model, "train"):
        model.train()
    return model


def _from_pretrained_compat(
    model_cls: Any,
    model_name_or_path: Union[str, Path],
    *,
    dtype: Any = None,
    **kwargs: Any,
) -> Any:
    """Load HF pretrained weights handling `transformers 5.x` (`dtype`) vs `4.x` (`torch_dtype`)."""
    call_kwargs = dict(kwargs)
    if dtype is not None:
        try:
            return model_cls.from_pretrained(model_name_or_path, dtype=dtype, **call_kwargs)
        except TypeError as exc:
            err_l = str(exc).lower()
            if "attn_implementation" in err_l and "attn_implementation" in call_kwargs:
                call_kwargs.pop("attn_implementation", None)
                try:
                    return model_cls.from_pretrained(model_name_or_path, dtype=dtype, **call_kwargs)
                except TypeError:
                    pass
            try:
                return model_cls.from_pretrained(model_name_or_path, torch_dtype=dtype, **call_kwargs)
            except TypeError as exc2:
                if "attn_implementation" in str(exc2).lower() and "attn_implementation" in call_kwargs:
                    call_kwargs.pop("attn_implementation", None)
                    return model_cls.from_pretrained(model_name_or_path, torch_dtype=dtype, **call_kwargs)
                raise
    try:
        return model_cls.from_pretrained(model_name_or_path, **call_kwargs)
    except TypeError as exc:
        if "attn_implementation" in str(exc).lower() and "attn_implementation" in call_kwargs:
            call_kwargs.pop("attn_implementation", None)
            return model_cls.from_pretrained(model_name_or_path, **call_kwargs)
        raise


def _load_hf_causal_model(
    model_name_or_path: Union[str, Path],
    *,
    dtype: Any,
    device: Any,
) -> Any:
    """Load `AutoModelForCausalLM` or `Mistral3ForConditionalGeneration` with `use_cache=False`."""
    import transformers as _tf

    auto_cfg_cls = getattr(_tf, "AutoConfig", None)
    causal_cls = getattr(_tf, "AutoModelForCausalLM")
    mistral3_cls = getattr(_tf, "Mistral3ForConditionalGeneration", None)

    cfg = None
    if auto_cfg_cls is not None:
        try:
            cfg = auto_cfg_cls.from_pretrained(model_name_or_path, trust_remote_code=True)
        except Exception:
            cfg = None

    prefer_mistral3 = bool(
        cfg is not None
        and (getattr(cfg, "model_type", "") == "mistral3" or hasattr(cfg, "text_config"))
        and mistral3_cls is not None
    )

    load_kwargs: Dict[str, Any] = {
        "trust_remote_code": True,
        "attn_implementation": "sdpa",
    }

    if prefer_mistral3:
        try:
            base_model = _from_pretrained_compat(
                mistral3_cls, model_name_or_path, dtype=dtype, **load_kwargs
            )
        except Exception:
            base_model = _from_pretrained_compat(
                causal_cls, model_name_or_path, dtype=dtype, **load_kwargs
            )
    else:
        try:
            base_model = _from_pretrained_compat(
                causal_cls, model_name_or_path, dtype=dtype, **load_kwargs
            )
        except ValueError:
            if mistral3_cls is None:
                raise
            base_model = _from_pretrained_compat(
                mistral3_cls, model_name_or_path, dtype=dtype, **load_kwargs
            )

    if hasattr(base_model, "config") and base_model.config is not None:
        base_model.config.use_cache = False
        text_cfg = getattr(base_model.config, "text_config", None)
        if text_cfg is not None:
            text_cfg.use_cache = False

    return base_model.to(device)


def _chunked_shifted_logprobs_from_logits(
    logits: Any,
    targets: Any,
    *,
    chunk_t: int = 256,
) -> Any:
    """Memory-safe per-token log-probabilities `[B, T]` via chunked `-F.cross_entropy`.

    Never materializes the full `[B, T, V]` fp32 log-softmax tensor (critical when
    `V=131072`, `T=2048`). Accepts either pre-aligned `logits [B, T, V]` or unshifted
    `logits [B, T+1, V]` paired with `targets [B, T]`.
    """
    if chunk_t <= 0:
        raise ValueError(f"chunk_t must be > 0, got {chunk_t}")
    if logits.ndim != 3 or targets.ndim != 2:
        raise ValueError(
            f"Expected logits [B, T, V] and targets [B, T], got {tuple(logits.shape)} and {tuple(targets.shape)}"
        )
    if logits.shape[1] == targets.shape[1] + 1:
        logits = logits[:, :-1, :]
    if logits.shape[0] != targets.shape[0] or logits.shape[1] != targets.shape[1]:
        raise ValueError(
            f"Shape mismatch: logits {tuple(logits.shape)} vs targets {tuple(targets.shape)}"
        )

    bsz, seq_len, vocab_size = logits.shape
    if seq_len == 0:
        return logits.new_zeros((bsz, 0), dtype=torch.float32)

    chunks: List[Any] = []
    tgt_long = targets.long()
    for start in range(0, seq_len, int(chunk_t)):
        end = min(start + int(chunk_t), seq_len)
        sub_logits = logits[:, start:end, :].float()
        sub_targets = tgt_long[:, start:end]
        nll = F.cross_entropy(
            sub_logits.reshape(-1, vocab_size),
            sub_targets.reshape(-1),
            reduction="none",
        )
        chunks.append(-nll.view(bsz, end - start))
    return torch.cat(chunks, dim=1)


def _compute_shifted_lm_loss(
    logits: Any,
    target_ids: Any,
    *,
    attention_mask: Any = None,
    pad_token_id: Optional[int] = None,
    labels: Any = None,
    chunk_t: int = 256,
) -> Any:
    """Chunked memory-safe causal LM CE loss with explicit `-100` PAD/prompt masking."""
    if labels is not None:
        shift_labels = labels[:, 1:].clone().long()
    else:
        shift_labels = target_ids[:, 1:].clone().long()
        if attention_mask is not None:
            shift_labels = shift_labels.masked_fill(attention_mask[:, 1:] == 0, -100)
        if pad_token_id is not None:
            shift_labels = shift_labels.masked_fill(shift_labels == int(pad_token_id), -100)

    shift_logits = logits[:, :-1, :]
    bsz, seq_len, vocab_size = shift_logits.shape
    if seq_len == 0:
        return (shift_logits.float() * 0.0).sum()

    valid_count = int((shift_labels != -100).sum().item())
    if valid_count <= 0:
        return (shift_logits[:, :1, :1].float() * 0.0).sum()

    loss_sum = torch.zeros((), device=shift_logits.device, dtype=torch.float32)
    step = max(1, int(chunk_t))
    for start in range(0, seq_len, step):
        end = min(start + step, seq_len)
        sub_labels = shift_labels[:, start:end]
        if not bool((sub_labels != -100).any().item()):
            continue
        sub_logits = shift_logits[:, start:end, :].float()
        loss_sum = loss_sum + F.cross_entropy(
            sub_logits.reshape(-1, vocab_size),
            sub_labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
    return loss_sum / float(valid_count)


def _extract_total_aux_loss(aux_dict: Mapping[str, Any], *, device: Any) -> Any:
    """Extract scalar total auxiliary loss ONCE (`aux_dict["total_aux"]`), never summing all keys."""
    if not aux_dict:
        return torch.zeros((), device=device, dtype=torch.float32)
    total_aux = aux_dict.get("total_aux")
    if isinstance(total_aux, torch.Tensor):
        return total_aux.float().mean()
    acc = torch.zeros((), device=device, dtype=torch.float32)
    for key in ("weighted_halting_kl", "mtp_loss"):
        val = aux_dict.get(key)
        if isinstance(val, torch.Tensor):
            acc = acc + val.float().mean()
    return acc


def _build_completion_only_mask(
    input_ids: Any,
    attention_mask: Any,
    prompt_lens: Sequence[int],
    *,
    pad_token_id: Optional[int] = None,
) -> Any:
    """Build `[B, T-1]` completion-only float mask (exact 0.0 on prompt and PAD tokens)."""
    bsz, seq_len = input_ids.shape
    t_shift = max(0, seq_len - 1)
    device = input_ids.device
    if t_shift == 0:
        return torch.zeros((bsz, 0), device=device, dtype=torch.float32)

    p_lens = torch.tensor([max(0, int(x)) for x in prompt_lens], device=device, dtype=torch.long)
    if p_lens.numel() != bsz:
        raise ValueError(f"prompt_lens length {p_lens.numel()} != batch_size {bsz}")

    pos_idx = torch.arange(t_shift, device=device, dtype=torch.long).unsqueeze(0)
    # Shifted position `pos` predicts `input_ids[:, pos + 1]`.
    # Prompt spans `0 .. prompt_len - 1`, so first completion token is at target index `prompt_len`
    # -> shifted position `prompt_len - 1` (or `0` when `prompt_len == 0`).
    comp_start = torch.clamp(p_lens - 1, min=0).unsqueeze(1)
    is_comp = pos_idx >= comp_start

    if attention_mask is not None:
        valid_tgt = attention_mask[:, 1:] > 0
    else:
        valid_tgt = torch.ones((bsz, t_shift), device=device, dtype=torch.bool)

    if pad_token_id is not None:
        valid_tgt = valid_tgt & (input_ids[:, 1:] != int(pad_token_id))

    return (is_comp & valid_tgt).to(dtype=torch.float32)


def _align_rollout_token_credits(
    rollouts: Sequence[Mapping[str, Any]],
    resp_mask: Any,
    *,
    offsets_batch: Optional[Sequence[Sequence[Tuple[int, int]]]] = None,
    prompt_char_lens: Optional[Sequence[int]] = None,
    full_texts: Optional[Sequence[str]] = None,
    cfg: Optional[HintGRPOConfig] = None,
) -> Any:
    """Align per-rollout `token_credits` or `turn_events` onto `[G, T-1]` shifted tokens."""
    device = resp_mask.device
    g_size, t_shift = resp_mask.shape
    out = torch.zeros((g_size, t_shift), device=device, dtype=torch.float32)

    for i, r in enumerate(rollouts):
        scalar_rew = float(r.get("reward", 0.0))
        valid_pos = torch.nonzero(resp_mask[i] > 0.0, as_tuple=False).view(-1).tolist()
        if not valid_pos:
            continue

        # Path A: turn_events + turns + fast-tokenizer offsets -> exact map_turn_prm_to_token_spans
        if (
            offsets_batch is not None
            and full_texts is not None
            and i < len(offsets_batch)
            and i < len(full_texts)
            and isinstance(r.get("turn_events"), list)
            and r.get("turn_events")
            and isinstance(r.get("turns"), list)
            and len(r["turns"]) == len(r["turn_events"])
        ):
            p_char = int(prompt_char_lens[i]) if (prompt_char_lens is not None and i < len(prompt_char_lens)) else 0
            shifted_offsets = list(offsets_batch[i][1:])
            comp_turns = []
            cursor_c = p_char
            f_txt = full_texts[i]
            for t_str in r["turns"]:
                ts = str(t_str)
                found = f_txt.find(ts, cursor_c)
                if found == -1:
                    comp_turns.append({"text": ts})
                else:
                    comp_turns.append({"text": ts, "char_start": found, "char_end": found + len(ts)})
                    cursor_c = found + len(ts)
            aligned = map_turn_prm_to_token_spans(comp_turns, shifted_offsets, full_text=f_txt)
            prm = compute_token_counterfactual_prm(
                r["turn_events"],
                aligned["token_spans"],
                config=cfg,
                seq_len=t_shift,
            )
            tc = prm["token_credits"].to(device=device, dtype=torch.float32)
            out[i] = tc[:t_shift] * resp_mask[i]
            continue

        # Path B: precomputed rollout `token_credits` projected onto completion positions
        raw_tc = r.get("token_credits")
        if isinstance(raw_tc, list) and len(raw_tc) > 0:
            n_src = len(raw_tc)
            n_dst = len(valid_pos)
            for k, pos in enumerate(valid_pos):
                src_idx = min(n_src - 1, (k * n_src) // max(n_dst, 1))
                out[i, pos] = float(raw_tc[src_idx])
            continue

        # Path C: scalar reward broadcast across completion positions
        for pos in valid_pos:
            out[i, pos] = scalar_rew

    return out * resp_mask


def _compute_group_grpo_tables(
    rewards: Any,
    is_hint_mask: Any,
    response_mask: Any,
    cfg: HintGRPOConfig,
    hint_ratio: float,
    *,
    l_fix: Optional[float] = None,
) -> Dict[str, Any]:
    """Precompute full-group Hint-Annealed GRPO advantages for exact micro-batch accumulation."""
    device = response_mask.device
    batch_size, seq_len = response_mask.shape
    mask = response_mask.detach().float()

    rew_raw = (
        rewards.detach().to(device=device, dtype=torch.float32)
        if isinstance(rewards, torch.Tensor)
        else torch.tensor(rewards, device=device, dtype=torch.float32)
    )
    is_token_rewards = False
    if rew_raw.ndim == 2 and rew_raw.shape == (batch_size, seq_len) and seq_len > 1:
        is_token_rewards = True
        rew_2d = rew_raw
        m_counts = mask.sum(dim=1)
        rew_seq = torch.where(
            m_counts > 0.0,
            (rew_2d * mask).sum(dim=1) / torch.clamp(m_counts, min=1.0),
            torch.zeros(batch_size, device=device, dtype=torch.float32),
        )
    elif rew_raw.ndim == 2 and rew_raw.shape == (batch_size, 1):
        rew_seq = rew_raw.squeeze(1)
        rew_2d = rew_seq.unsqueeze(1).expand(batch_size, seq_len)
    elif rew_raw.ndim == 1 and rew_raw.numel() == batch_size:
        rew_seq = rew_raw
        rew_2d = rew_seq.unsqueeze(1).expand(batch_size, seq_len)
    else:
        raise ValueError(
            f"rewards shape {tuple(rew_raw.shape)} must be [{batch_size}] or [{batch_size}, {seq_len}]"
        )

    h_mask = (
        is_hint_mask.detach().to(device=device, dtype=torch.bool).view(-1)
        if isinstance(is_hint_mask, torch.Tensor)
        else torch.tensor(is_hint_mask, device=device, dtype=torch.bool).view(-1)
    )
    g_size = cfg.group_size
    num_groups = batch_size // g_size
    all_fail_flags = detect_all_fail_groups(
        rew_seq,
        group_size=g_size,
        is_hint_mask=h_mask,
        fail_threshold=cfg.all_fail_reward_threshold,
    )

    onpolicy_adv = torch.zeros((batch_size, seq_len), device=device, dtype=torch.float32)
    offpolicy_weight = torch.zeros((batch_size, seq_len), device=device, dtype=torch.float32)
    all_fail_count = 0
    rescued_groups = 0
    active_groups = 0

    for g in range(num_groups):
        s = g * g_size
        e = s + g_size
        r_g = rew_seq[s:e]
        r2d_g = rew_2d[s:e]
        m_g = mask[s:e]
        h_g = h_mask[s:e]
        unhinted = ~h_g
        is_af = bool(all_fail_flags[g].item())
        group_active = False

        u_mean = torch.tensor(0.0, device=device, dtype=torch.float32)
        u_std = torch.tensor(0.0, device=device, dtype=torch.float32)
        if bool(unhinted.any().item()):
            if is_token_rewards:
                valid_u_vals = r2d_g[(m_g > 0.0) & unhinted.unsqueeze(1)]
                if valid_u_vals.numel() > 0:
                    u_mean = valid_u_vals.mean()
                    u_std = (
                        valid_u_vals.std(unbiased=False)
                        if valid_u_vals.numel() > 1
                        else torch.tensor(0.0, device=device, dtype=torch.float32)
                    )
            else:
                u_rewards = r_g[unhinted]
                u_mean = u_rewards.mean()
                u_std = (
                    u_rewards.std(unbiased=False)
                    if u_rewards.numel() > 1
                    else torch.tensor(0.0, device=device, dtype=torch.float32)
                )

            if float(u_std.item()) > cfg.adv_eps:
                group_active = True
                norm_adv_2d = (r2d_g - u_mean) / (u_std + cfg.adv_eps)
                onpolicy_adv[s:e] = torch.where(
                    unhinted.unsqueeze(1), norm_adv_2d, torch.zeros_like(norm_adv_2d)
                )

        if is_af:
            all_fail_count += 1
            if hint_ratio > 0.0:
                pos_hint = h_g & (r_g > cfg.all_fail_reward_threshold)
                if bool(pos_hint.any().item()):
                    rescued_groups += 1
                    group_active = True
                    baseline = u_mean if bool(unhinted.any().item()) else torch.tensor(0.0, device=device)
                    if is_token_rewards:
                        adv_hint_2d = torch.where(
                            r2d_g > cfg.all_fail_reward_threshold,
                            torch.clamp(r2d_g - baseline, min=cfg.hint_advantage_floor),
                            torch.zeros_like(r2d_g),
                        )
                        offpolicy_weight[s:e] = torch.where(
                            pos_hint.unsqueeze(1),
                            hint_ratio * adv_hint_2d,
                            torch.zeros_like(r2d_g),
                        )
                    else:
                        adv_hint = torch.clamp(r_g - baseline, min=cfg.hint_advantage_floor)
                        offpolicy_weight[s:e] = torch.where(
                            pos_hint.unsqueeze(1),
                            (hint_ratio * adv_hint).unsqueeze(1),
                            torch.zeros_like(r2d_g),
                        )
        else:
            if hint_ratio > 0.0 and bool(h_g.any().item()):
                pos_hint = h_g & (r_g > u_mean)
                if bool(pos_hint.any().item()):
                    denom_h = (
                        (u_std + cfg.adv_eps)
                        if float(u_std.item()) > cfg.adv_eps
                        else torch.tensor(1.0, device=device)
                    )
                    if is_token_rewards:
                        adv_hint_2d = torch.clamp((r2d_g - u_mean) / denom_h, min=0.0)
                        off_g = torch.where(
                            pos_hint.unsqueeze(1), hint_ratio * adv_hint_2d, torch.zeros_like(r2d_g)
                        )
                    else:
                        adv_hint = torch.clamp((r_g - u_mean) / denom_h, min=0.0)
                        off_g = torch.where(
                            pos_hint.unsqueeze(1),
                            (hint_ratio * adv_hint).unsqueeze(1),
                            torch.zeros_like(r2d_g),
                        )
                    offpolicy_weight[s:e] = off_g
                    if float((off_g.abs() * m_g).sum().item()) > 0.0:
                        group_active = True

        if group_active:
            active_groups += 1

    mask_sum = float(mask.sum().item())
    pg_denom = (float(batch_size) * float(l_fix)) if (l_fix is not None and mask_sum > 0.0) else mask_sum
    return {
        "onpolicy_adv": onpolicy_adv,
        "offpolicy_weight": offpolicy_weight,
        "mask_sum": mask_sum,
        "pg_denom": pg_denom,
        "all_fail_count": int(all_fail_count),
        "rescued_groups": int(rescued_groups),
        "effective_grad_frac": float(active_groups) / float(max(num_groups, 1)),
    }


def _compute_microbatch_grpo_loss(
    pi_lp_mb: Any,
    old_lp_mb: Any,
    ref_lp_mb: Any,
    onpolicy_adv_mb: Any,
    offpolicy_weight_mb: Any,
    mask_mb: Any,
    *,
    pg_denom: float,
    kl_denom: float,
    cfg: HintGRPOConfig,
    use_cispo: bool = False,
) -> Tuple[Any, Any, Any]:
    """Compute exact micro-batch slice of Hint-Annealed GRPO (or CISPO) + Schulman k3 KL loss."""
    pi_f = pi_lp_mb.float()
    old_f = old_lp_mb.detach().float()
    mask_f = mask_mb.detach().float()

    if pg_denom <= 0.0 or kl_denom <= 0.0:
        zero = (pi_f * 0.0).sum()
        return zero, zero, zero

    log_ratio = torch.clamp(pi_f - old_f, min=-cfg.log_ratio_clamp, max=cfg.log_ratio_clamp)
    ratio = torch.exp(log_ratio)
    if use_cispo:
        # CISPO (MiniMax): soft-capped detached importance weight * log_pi (no zero-gradient hard clip).
        cispo_w = torch.clamp(ratio.detach(), min=0.0, max=1.0 + cfg.clip_eps_high)
        onpolicy_pg = -(cispo_w * onpolicy_adv_mb * pi_f)
    else:
        clipped_ratio = torch.clamp(ratio, min=1.0 - cfg.clip_eps_low, max=1.0 + cfg.clip_eps_high)
        onpolicy_pg = -torch.minimum(ratio * onpolicy_adv_mb, clipped_ratio * onpolicy_adv_mb)
    is_weight = torch.clamp(ratio.detach(), min=0.0, max=cfg.is_clip_max)
    offpolicy_pg = -(offpolicy_weight_mb * is_weight * pi_f)
    pg_loss = ((onpolicy_pg + offpolicy_pg) * mask_f).sum() / float(pg_denom)

    if ref_lp_mb is not None:
        ref_f = ref_lp_mb.detach().float()
        log_r_ref = torch.clamp(ref_f - pi_f, min=-cfg.log_ratio_clamp, max=cfg.log_ratio_clamp)
        kl_tok = torch.clamp(torch.exp(log_r_ref) - log_r_ref - 1.0, min=0.0, max=cfg.kl_tok_clamp)
        kl_loss = (kl_tok * mask_f).sum() / float(kl_denom)
    else:
        kl_loss = (pi_f * 0.0).sum()

    total_loss = pg_loss + cfg.kl_beta * kl_loss
    return total_loss, pg_loss, kl_loss


def _run_dry_run_smoke(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute a REAL tiny PyTorch forward/backward/optimizer step for Phase 2 or Phase 3."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for --dry-run-smoke execution (torch not importable)")

    t0 = time.perf_counter()
    torch.manual_seed(2026 + int(args.round))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Audit any provided JSONL files through decontam_69
    rl_records = _load_and_audit_jsonl(args.rl_groups, "rl_groups")
    paired_records = _load_and_audit_jsonl(args.paired_bank, "paired_bank")
    anchor_records = _load_and_audit_jsonl(args.anchor_data, "anchor_data")
    checked_total = len(rl_records) + len(paired_records) + len(anchor_records)

    round_idx = max(0, int(args.round) - 1)
    cfg = HintGRPOConfig(
        qat_bits=int(args.qat_bits),
        kl_beta=float(args.beta_kl),
        group_size=8,
    )
    hint_ratio = get_hint_ratio(round_idx, cfg)

    vocab_size = 128
    d_model = 32
    num_layers = 4
    backbone = _build_tiny_smoke_backbone(vocab_size=vocab_size, d_model=d_model, num_layers=num_layers).to(device)

    if args.upcycle_retro_looped:
        _ensure_root_on_path()
        from lumen.arch_retro_looped import RetroLoopedConfig, RetroLoopedWrapper

        # Freeze ALL base backbone parameters BEFORE wrapping in RetroLoopedWrapper
        for p in backbone.parameters():
            p.requires_grad = False

        retro_cfg = _build_retro_config_safe(
            RetroLoopedConfig,
            num_layers=num_layers,
            d_model=d_model,
            max_loops=int(args.max_loops),
            slot_count=int(args.slot_count),
            mtp_steps=int(args.mtp_steps),
            lora_r=4,
            num_heads=4,
        )
        model = RetroLoopedWrapper(backbone, retro_cfg).to(device)
        if args.full_gc and hasattr(model, "gradient_checkpointing_enable"):
            import importlib.util as _ilu

            if _ilu.find_spec("sympy") is not None:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if int(args.qat_bits) < 16:
            convert_linear_layers_to_qat(model, bits=int(args.qat_bits), group_size=16)

        _ensure_train_mode(model)
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = _make_adamw_optimizer(trainable, lr=float(args.lr))
        batch_sz = max(2, min(int(args.batch_size), 4))
        seq_len = 16
        pad_id = 0
        input_ids = torch.randint(1, vocab_size, (batch_sz, seq_len), device=device)
        attention_mask = torch.ones((batch_sz, seq_len), device=device, dtype=torch.long)
        input_ids[:, -2:] = pad_id
        attention_mask[:, -2:] = 0
        labels_masked = input_ids.clone().masked_fill(attention_mask == 0, -100)
        state_slots = torch.randn(batch_sz, int(args.slot_count), 32, device=device)

        steps = max(1, int(args.epochs))
        last_loss = 0.0
        last_lm_loss = 0.0
        last_mtp_loss = 0.0
        last_aux_loss = 0.0
        last_grad_norm = 0.0
        last_expected_loops = 1.0

        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            out = model(
                input_ids,
                state_slots=state_slots,
                max_loops=int(args.max_loops),
                attention_mask=attention_mask,
                labels=labels_masked,
                return_mtp_logits=False,
            )
            logits = out["logits"]
            lm_loss = _compute_shifted_lm_loss(
                logits, input_ids, attention_mask=attention_mask, pad_token_id=pad_id
            )
            aux_dict = out.get("aux_losses") or {}
            aux_loss = _extract_total_aux_loss(aux_dict, device=device)
            mtp_val = aux_dict.get("mtp_loss")

            total_loss = lm_loss + aux_loss
            total_loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            optimizer.step()

            if not math.isfinite(float(total_loss.item())) or not math.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite Phase 3 smoke loss/grad: loss={total_loss.item()}, grad={grad_norm}")

            last_loss = float(total_loss.item())
            last_lm_loss = float(lm_loss.item())
            last_mtp_loss = float(mtp_val.detach().float().mean().item()) if isinstance(mtp_val, torch.Tensor) else 0.0
            last_aux_loss = float(aux_loss.item())
            last_grad_norm = grad_norm
            exp_l = out.get("expected_loops")
            if isinstance(exp_l, torch.Tensor):
                last_expected_loops = float(exp_l.detach().float().mean().item())

        import dataclasses as _dc

        qat_summary = _count_qat_layers(model)
        lumen_config = _dc.asdict(retro_cfg) if _dc.is_dataclass(retro_cfg) else {}
        lumen_config.update({
            "phase": "phase3_upcycle_retro_looped",
            "dry_run_smoke": True,
            "backbone": str(args.backbone),
            "round": int(args.round),
            "round_idx": round_idx,
            "max_loops": int(args.max_loops),
            "slot_count": int(args.slot_count),
            "mtp_steps": int(args.mtp_steps),
            "qat_bits": int(args.qat_bits),
            "qat_layers": qat_summary,
            "full_gc": bool(args.full_gc),
            "token_budget": int(args.token_budget),
        })
        train_metrics = {
            "ok": True,
            "phase": "phase3_upcycle_retro_looped",
            "dry_run_smoke": True,
            "steps": steps,
            "loss": round(last_loss, 6),
            "lm_loss": round(last_lm_loss, 6),
            "mtp_loss": round(last_mtp_loss, 6),
            "aux_loss": round(last_aux_loss, 6),
            "grad_norm": round(last_grad_norm, 6),
            "expected_loops": round(last_expected_loops, 4),
            "decontam_checked_records": checked_total,
            "elapsed_s": round(time.perf_counter() - t0, 4),
        }
        config_payload = {
            "model_type": "lumen_retro_looped_smoke",
            "backbone": str(args.backbone),
            "vocab_size": vocab_size,
            "hidden_size": d_model,
            "num_hidden_layers": num_layers,
            "max_loops": int(args.max_loops),
            "slot_count": int(args.slot_count),
            "mtp_steps": int(args.mtp_steps),
        }
        latest_dir = _save_lumen_checkpoint(
            Path(args.work_dir),
            model,
            config_payload=config_payload,
            lumen_config=lumen_config,
            train_metrics=train_metrics,
        )
        return {"latest_dir": str(latest_dir), **train_metrics}

    # Phase 2 `--dry-run-smoke`: real QAT + Hint-GRPO (+ Token-PRM + AlphaZero trajectory distill)
    if int(args.qat_bits) < 16:
        convert_linear_layers_to_qat(backbone, bits=int(args.qat_bits), group_size=16)

    _ensure_train_mode(backbone)
    trainable = [p for p in backbone.parameters() if p.requires_grad]
    optimizer = _make_adamw_optimizer(trainable, lr=float(args.lr))

    g_size = cfg.group_size
    seq_len = 12
    input_ids = torch.randint(1, vocab_size, (g_size, seq_len + 1), device=device)
    target_ids = input_ids[:, 1:]
    prompt_and_resp = input_ids[:, :-1]
    response_mask = torch.ones((g_size, seq_len), device=device, dtype=torch.float32)
    response_mask[:, -1] = 0.0

    backbone.eval()
    with torch.no_grad():
        ref_logits = backbone(prompt_and_resp)
        ref_lp = _chunked_shifted_logprobs_from_logits(ref_logits, target_ids, chunk_t=8)
        old_lp = ref_lp.clone()
    _ensure_train_mode(backbone)

    if args.token_prm:
        tok_rew_rows: List[List[float]] = []
        for idx_r in range(g_size):
            if idx_r == g_size - 1:
                ev = [{"subgoal_progress": 0.6, "honest_check": True}, {"goal_achieved": True}]
                twin = {"pair_a_ok": True, "pair_b_ok": True, "plan_a": "give iron", "plan_b": "refuse iron"}
            else:
                ev = [{"subgoal_progress": 0.0}, {"hallucination": True}]
                twin = {"pair_a_ok": False, "pair_b_ok": False, "plan_a": "give iron", "plan_b": "give iron"}
            prm = compute_token_counterfactual_prm(
                ev,
                [(0, seq_len // 2), (seq_len // 2, seq_len)],
                twin_pair_result=twin,
                config=cfg,
                seq_len=seq_len,
            )
            tok_rew_rows.append(prm["token_credits"].tolist())
        rewards_tensor = torch.tensor(tok_rew_rows, device=device, dtype=torch.float32)
    else:
        rewards_tensor = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], device=device, dtype=torch.float32
        )

    is_hint_mask = torch.tensor(
        [False, False, False, False, False, False, False, True], device=device, dtype=torch.bool
    )

    steps = max(1, int(args.epochs))
    last_loss = 0.0
    last_pg = 0.0
    last_kl = 0.0
    last_distill = 0.0
    last_grad_norm = 0.0
    last_grpo_meta: Dict[str, Any] = {}

    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = backbone(prompt_and_resp)
        pi_lp = _chunked_shifted_logprobs_from_logits(logits, target_ids, chunk_t=8)

        grpo_out = compute_hint_annealed_grpo_loss(
            policy_logprobs=pi_lp,
            old_logprobs=old_lp,
            ref_logprobs=ref_lp,
            rewards=rewards_tensor,
            is_hint_mask=is_hint_mask,
            response_mask=response_mask,
            config=cfg,
            round_idx=round_idx,
            l_fix=args.rl_l_fix,
        )
        total_loss = grpo_out["loss"]

        if args.alphazero_distill:
            cand_scores = torch.tensor([1.5, 0.5, -0.5, -2.0], device=device, dtype=torch.float32)
            distill_loss = compute_alphazero_trajectory_distill_loss(
                pi_lp[:4],
                cand_scores,
                response_mask=response_mask[:4],
                temperature=1.0,
            )
            total_loss = total_loss + 0.25 * distill_loss
            last_distill = float(distill_loss.item())
        else:
            last_distill = 0.0

        total_loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        optimizer.step()

        if not math.isfinite(float(total_loss.item())) or not math.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite Phase 2 smoke loss/grad: loss={total_loss.item()}, grad={grad_norm}")

        last_loss = float(total_loss.item())
        last_pg = float(grpo_out["pg_loss"].item())
        last_kl = float(grpo_out["kl_loss"].item())
        last_grad_norm = grad_norm
        last_grpo_meta = {
            "all_fail_count": grpo_out["all_fail_count"],
            "rescued_groups": grpo_out["rescued_groups"],
            "effective_grad_frac": grpo_out["effective_grad_frac"],
            "hint_ratio": grpo_out["hint_ratio"],
        }

    qat_summary = _count_qat_layers(backbone)
    lumen_config = {
        "phase": "phase2_hint_grpo_qat",
        "dry_run_smoke": True,
        "backbone": str(args.backbone),
        "round": int(args.round),
        "round_idx": round_idx,
        "total_rounds": int(args.total_rounds),
        "hint_ratio": hint_ratio,
        "token_prm": bool(args.token_prm),
        "qat_bits": int(args.qat_bits),
        "qat_layers": qat_summary,
        "alphazero_distill": bool(args.alphazero_distill),
        "rl_l_fix": args.rl_l_fix,
        "full_gc": bool(args.full_gc),
        "token_budget": int(args.token_budget),
        "batch_size": int(args.batch_size),
    }
    train_metrics = {
        "ok": True,
        "phase": "phase2_hint_grpo_qat",
        "dry_run_smoke": True,
        "steps": steps,
        "loss": round(last_loss, 6),
        "pg_loss": round(last_pg, 6),
        "kl_loss": round(last_kl, 6),
        "distill_loss": round(last_distill, 6),
        "grad_norm": round(last_grad_norm, 6),
        "decontam_checked_records": checked_total,
        "elapsed_s": round(time.perf_counter() - t0, 4),
        **last_grpo_meta,
    }
    config_payload = {
        "model_type": "lumen_hint_grpo_qat_smoke",
        "backbone": str(args.backbone),
        "vocab_size": vocab_size,
        "hidden_size": d_model,
        "num_hidden_layers": num_layers,
        "qat_bits": int(args.qat_bits),
    }
    latest_dir = _save_lumen_checkpoint(
        Path(args.work_dir),
        backbone,
        config_payload=config_payload,
        lumen_config=lumen_config,
        train_metrics=train_metrics,
    )
    return {"latest_dir": str(latest_dir), **train_metrics}


def _extract_state_slots_from_record(rec: Mapping[str, Any]) -> Optional[List[List[float]]]:
    """Extract `[32, 32]` world-state slot matrix from `rec['state_slots']` or `rec['world']`."""
    raw_slots = rec.get("state_slots")
    if isinstance(raw_slots, list) and len(raw_slots) > 0 and isinstance(raw_slots[0], list):
        return [[float(x) for x in row] for row in raw_slots]

    world_val = rec.get("world")
    if not isinstance(world_val, Mapping):
        return None

    _ensure_root_on_path()
    try:
        from lumen.world_state_encoder import encode_world_state
    except Exception:
        return None

    meta = rec.get("meta") if isinstance(rec.get("meta"), Mapping) else world_val.get("meta")
    meta_dict = dict(meta) if isinstance(meta, Mapping) else None

    if "seed" in world_val and isinstance(world_val.get("setup"), list):
        sim_dir = Path(__file__).resolve().parent.parent / "sim"
        if str(sim_dir) not in sys.path:
            sys.path.insert(0, str(sim_dir))
        try:
            from m2x import World

            w = World(int(world_val["seed"]))
            for cmd in world_val["setup"]:
                if isinstance(cmd, Mapping):
                    w.setup(**dict(cmd))
            return encode_world_state(w, meta=meta_dict)["slot_matrix"]
        except Exception:
            return None

    try:
        return encode_world_state(dict(world_val), meta=meta_dict)["slot_matrix"]
    except Exception:
        return None


_MODEL_LINE_PREFIXES = ("<think>", "<say>", "<say @", "<q>", "<meta>", "<act>", "<eot>")


def _compute_assistant_char_spans(
    text: str,
    *,
    mask_failed_turns: bool = True,
) -> List[Tuple[int, int]]:
    """Return `(start, end)` char spans of valid assistant turns, masking `<world>`/`<obs>`/`<res>`/`<ev>`/`<chat>` and failed student turns."""
    spans: List[Tuple[int, int]] = []
    cur_turn_spans: List[Tuple[int, int]] = []
    pos = 0
    for line in text.splitlines(keepends=True):
        s_line = line.strip()
        line_start = pos
        line_end = pos + len(line)
        pos = line_end
        if not s_line:
            continue
        if s_line.startswith(_MODEL_LINE_PREFIXES):
            cur_turn_spans.append((line_start, line_end))
        elif s_line.startswith("<res>"):
            if mask_failed_turns and (
                s_line.startswith("<res> failed") or s_line.startswith("<res> invalid")
            ):
                cur_turn_spans.clear()
            else:
                spans.extend(cur_turn_spans)
                cur_turn_spans.clear()
        elif s_line.startswith(("<obs>", "<world>", "<chat", "<d>", "<ev>")):
            if cur_turn_spans:
                spans.extend(cur_turn_spans)
                cur_turn_spans.clear()
    if cur_turn_spans:
        spans.extend(cur_turn_spans)
    return spans


def _extract_upcycle_samples(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract `(text, state_slots, assistant_spans)` from anchor/paired/RL records for Phase 3 upcycling."""
    _ensure_root_on_path()
    try:
        from lumen.world_state_encoder import encode_obs_text
    except Exception:
        encode_obs_text = None  # type: ignore[assignment]

    samples: List[Dict[str, Any]] = []
    for rec in records:
        text = ""
        if rec.get("text"):
            text = str(rec["text"])
        elif rec.get("transcript"):
            text = str(rec["transcript"])
        elif rec.get("prompt") and rec.get("completion"):
            text = f"{rec['prompt']}\n{rec['completion']}"
        elif rec.get("prompt") and rec.get("gold_witness"):
            gw = rec["gold_witness"]
            joined = "\n".join(str(x) for x in gw) if isinstance(gw, list) else str(gw)
            text = f"{rec['prompt']}\n{joined}"
        elif rec.get("chat") and rec.get("gold_witness"):
            gw = rec["gold_witness"]
            joined = "\n".join(str(x) for x in gw) if isinstance(gw, list) else str(gw)
            text = f"{rec['chat']}\n{joined}"
        elif rec.get("prompt") and isinstance(rec.get("rollouts"), list) and rec["rollouts"]:
            best_r = max(rec["rollouts"], key=lambda r: float(r.get("reward", -1e9)))
            comp = str(best_r.get("completion") or "")
            if not comp and isinstance(best_r.get("turns"), list):
                comp = "\n".join(str(t) for t in best_r["turns"])
            if comp:
                text = f"{rec['prompt']}\n{comp}"

        if not text.strip():
            continue
        slots = _extract_state_slots_from_record(rec)
        if slots is None and encode_obs_text is not None and "<obs>" in text:
            try:
                slots = encode_obs_text(text)["slot_matrix"]
            except Exception:
                slots = None
        raw_spans = rec.get("assistant_spans")
        if isinstance(raw_spans, list) and raw_spans:
            a_spans = [(int(a), int(b)) for a, b in raw_spans if int(b) > int(a)]
        else:
            a_spans = _compute_assistant_char_spans(text, mask_failed_turns=True)
        samples.append(
            {
                "text": text,
                "state_slots": slots,
                "assistant_spans": a_spans,
            }
        )
    return samples


def _extract_texts_for_upcycle(records: Sequence[Dict[str, Any]]) -> List[str]:
    return [s["text"] for s in _extract_upcycle_samples(records)]


def _build_batch_state_slots(
    batch_samples: Sequence[Mapping[str, Any]],
    *,
    slot_count: int,
    slot_dim: int,
    device: Any,
    dtype: Any,
) -> Tuple[Any, Any]:
    """Collate `[B, slot_count, slot_dim]` tensor + `[B, slot_count]` bool mask (None if all text-only)."""
    has_any = any(s.get("state_slots") is not None for s in batch_samples)
    if not has_any:
        return None, None

    bsz = len(batch_samples)
    slots_t = torch.zeros((bsz, slot_count, slot_dim), device=device, dtype=torch.float32)
    mask_t = torch.zeros((bsz, slot_count), device=device, dtype=torch.bool)
    for idx, sample in enumerate(batch_samples):
        mat = sample.get("state_slots")
        if mat is None:
            continue
        n_rows = min(len(mat), slot_count)
        for r_i in range(n_rows):
            row = mat[r_i]
            n_cols = min(len(row), slot_dim)
            if n_cols > 0:
                slots_t[idx, r_i, :n_cols] = torch.tensor(
                    row[:n_cols], device=device, dtype=torch.float32
                )
            mask_t[idx, r_i] = True
    return slots_t.to(dtype=dtype), mask_t


def _extract_anchor_prompt_completion(rec: Mapping[str, Any]) -> Tuple[str, str]:
    if rec.get("prompt") and rec.get("completion"):
        return str(rec["prompt"]), str(rec["completion"])
    if rec.get("prompt") and rec.get("gold_witness"):
        gw = rec["gold_witness"]
        comp = "\n".join(str(x) for x in gw) if isinstance(gw, list) else str(gw)
        return str(rec["prompt"]), comp
    if rec.get("chat") and rec.get("gold_witness"):
        gw = rec["gold_witness"]
        comp = "\n".join(str(x) for x in gw) if isinstance(gw, list) else str(gw)
        return str(rec["chat"]), comp
    if rec.get("text"):
        return "", str(rec["text"])
    if rec.get("transcript"):
        return "", str(rec["transcript"])
    return "", ""


def _forward_logits(model: Any, input_ids: Any, attention_mask: Any = None) -> Any:
    kwargs: Dict[str, Any] = {"input_ids": input_ids}
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    out = model(**kwargs)
    return out.logits if hasattr(out, "logits") else out


def _run_hf_training(args: argparse.Namespace) -> Dict[str, Any]:
    """Run real HuggingFace/PEFT Phase 2 (Hint-GRPO + QAT) or Phase 3 (Retro-Looped) training."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for training (torch not importable)")
    if not args.model:
        raise ValueError("--model is required when --dry-run-smoke is not set")

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(f"transformers is required for HF training: {exc}") from exc

    t0 = time.perf_counter()
    rl_records = _load_and_audit_jsonl(args.rl_groups, "rl_groups")
    paired_records = _load_and_audit_jsonl(args.paired_bank, "paired_bank")
    anchor_records = _load_and_audit_jsonl(args.anchor_data, "anchor_data")

    if not (rl_records or paired_records or anchor_records):
        raise ValueError(
            "No training data provided: pass at least one non-empty --rl-groups, --paired-bank, or --anchor-data JSONL"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    use_autocast = dtype == torch.bfloat16

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id

    base_model = _load_hf_causal_model(args.model, dtype=dtype, device=device)

    round_idx = max(0, int(args.round) - 1)
    cfg = HintGRPOConfig(qat_bits=int(args.qat_bits), kl_beta=float(args.beta_kl))
    hint_ratio = get_hint_ratio(round_idx, cfg)
    max_seq = max(64, min(int(args.token_budget), 4096))

    if args.upcycle_retro_looped:
        _ensure_root_on_path()
        from lumen.arch_retro_looped import RetroLoopedConfig, RetroLoopedWrapper

        # 1. Freeze ALL base backbone parameters BEFORE wrapping in RetroLoopedWrapper.
        #    Do NOT enable GC on base_model beforehand (prevents nested double-GC!).
        for param in base_model.parameters():
            param.requires_grad = False

        hf_cfg = base_model.config
        text_cfg = getattr(hf_cfg, "text_config", None) or hf_cfg
        n_layers = int(getattr(text_cfg, "num_hidden_layers", 26))
        d_model = int(getattr(text_cfg, "hidden_size", 3072))
        retro_cfg = _build_retro_config_safe(
            RetroLoopedConfig,
            num_layers=n_layers,
            d_model=d_model,
            max_loops=int(args.max_loops),
            slot_count=int(args.slot_count),
            mtp_steps=int(args.mtp_steps),
            lora_r=16,
            num_heads=8,
            diff_attn_version=int(args.diff_attn_version),
            use_uploop_gates=bool(args.use_uploop_gates),
            halting_entropy_weight=float(args.halting_entropy_weight),
            deep_supervision_weight=float(args.deep_supervision_weight),
        )
        # 2. Wrap & cast to (device, dtype) so new LUMEN adapters match base_model dtype,
        #    then keep trainable LUMEN params in FP32 master precision so AdamW updates never round to 0 in BF16.
        model = RetroLoopedWrapper(base_model, retro_cfg).to(device=device, dtype=dtype)
        for _p in model.parameters():
            if _p.requires_grad and _p.dtype != torch.float32:
                _p.data = _p.data.float()

        # 3. Enable GC ONLY on RetroLoopedWrapper with use_reentrant=False.
        if args.full_gc and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        # 2-stage QAT: if qat_start_frac == 0.0 convert immediately; else train clean BF16 first!
        qat_start_frac = max(0.0, min(1.0, float(args.qat_start_frac)))
        qat_active = False
        if int(args.qat_bits) < 16 and qat_start_frac <= 0.0:
            convert_linear_layers_to_qat(model, bits=int(args.qat_bits), group_size=cfg.qat_group_size)
            qat_active = True

        samples = _extract_upcycle_samples(anchor_records + paired_records + rl_records)
        if not samples:
            raise ValueError("Phase 3 upcycling found 0 valid text trajectories in input JSONL files")

        _ensure_train_mode(model)
        trainable_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        trainable = [p for _n, p in trainable_named]
        optimizer = _make_adamw_optimizer(trainable, lr=float(args.lr))
        ema_state: Optional[Dict[str, Any]] = None
        if args.use_ema:
            ema_state = {n: p.detach().float().clone() for n, p in trainable_named}
        ema_decay = float(args.ema_decay)

        bs = max(1, int(args.batch_size))
        n_epochs = max(1, int(args.epochs))
        est_total_steps = max(1, n_epochs * ((len(samples) + bs - 1) // bs))
        base_lr = float(args.lr)
        warmup_steps = max(1, int(0.05 * est_total_steps))
        log_every = max(1, est_total_steps // 20)
        save_every_frac = float(args.save_every_frac) if getattr(args, "save_every_frac", None) is not None else 0.0
        put_urls: Dict[str, str] = {}
        put_urls_path = getattr(args, "put_urls_json", None)
        if put_urls_path is not None and Path(put_urls_path).is_file():
            try:
                put_urls = json.loads(Path(put_urls_path).read_text(encoding="utf-8"))
            except Exception as _u_exc:
                print(f"[phase3:put-urls] warn loading json: {_u_exc}", flush=True)
        saved_pcts: set[int] = set()
        total_steps = 0
        last_loss = 0.0
        last_lm_loss = 0.0
        last_aux_loss = 0.0
        last_mtp_loss = 0.0
        last_ds_loss = 0.0
        last_halt_ent = 0.0
        last_step_loops = int(args.max_loops)
        batches_with_slots = 0

        for _ in range(n_epochs):
            for start in range(0, len(samples), bs):
                frac_done = float(total_steps) / float(max(est_total_steps, 1))
                if int(args.qat_bits) < 16 and (not qat_active) and frac_done >= qat_start_frac:
                    convert_linear_layers_to_qat(model, bits=int(args.qat_bits), group_size=cfg.qat_group_size)
                    qat_active = True
                    print(
                        f"[phase3:qat] enabled {int(args.qat_bits)}-bit QAT-STE at step {total_steps}/{est_total_steps} "
                        f"(frac={frac_done:.2f}, qat_layers={_count_qat_layers(model)})",
                        flush=True,
                    )

                step_loops = (
                    compute_loop_curriculum_depth(total_steps, est_total_steps, int(args.max_loops))
                    if args.loop_curriculum
                    else int(args.max_loops)
                )
                last_step_loops = step_loops

                batch_samples = samples[start : start + bs]
                batch_texts = [s["text"] for s in batch_samples]
                try:
                    enc = tokenizer(
                        batch_texts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=max_seq,
                        return_offsets_mapping=True,
                    )
                    offsets_batch = enc.pop("offset_mapping")
                except Exception:
                    enc = tokenizer(
                        batch_texts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=max_seq,
                    )
                    offsets_batch = None
                enc = enc.to(device)
                input_ids = enc["input_ids"]
                if input_ids.shape[1] < 2:
                    continue
                att_mask = enc.get("attention_mask")
                labels_masked = input_ids.clone().long()
                if att_mask is not None:
                    labels_masked = labels_masked.masked_fill(att_mask == 0, -100)
                if pad_id is not None:
                    labels_masked = labels_masked.masked_fill(labels_masked == int(pad_id), -100)
                # Mask non-assistant context (<obs>/<world>/<res>/<ev>/<chat>) & failed TTF student turns to -100
                if offsets_batch is not None:
                    for b_i, sample in enumerate(batch_samples):
                        a_spans = sample.get("assistant_spans") or []
                        if not a_spans:
                            continue
                        row_offs = offsets_batch[b_i].tolist()
                        keep_mask = torch.zeros(input_ids.shape[1], device=device, dtype=torch.bool)
                        for t_i, (c0, c1) in enumerate(row_offs):
                            if c1 <= c0:
                                continue
                            if any(c0 < se and c1 > ss for ss, se in a_spans):
                                keep_mask[t_i] = True
                        if bool(keep_mask.any().item()):
                            labels_masked[b_i] = labels_masked[b_i].masked_fill(~keep_mask, -100)

                batch_slots, batch_slot_mask = _build_batch_state_slots(
                    batch_samples,
                    slot_count=int(retro_cfg.slot_count),
                    slot_dim=int(retro_cfg.slot_dim),
                    device=device,
                    dtype=dtype,
                )
                if batch_slots is not None:
                    batches_with_slots += 1

                optimizer.zero_grad(set_to_none=True)
                autocast_ctx = (
                    torch.amp.autocast(device_type=device.type, dtype=dtype)
                    if use_autocast
                    else contextlib.nullcontext()
                )
                with autocast_ctx:
                    out = model(
                        input_ids,
                        state_slots=batch_slots,
                        slot_mask=batch_slot_mask,
                        max_loops=step_loops,
                        attention_mask=att_mask,
                        labels=labels_masked,
                        return_mtp_logits=False,
                    )
                    lm_loss = _compute_shifted_lm_loss(
                        out["logits"],
                        input_ids,
                        attention_mask=att_mask,
                        pad_token_id=pad_id,
                        labels=labels_masked,
                    )
                    aux_dict = out.get("aux_losses") or {}
                    aux_loss = _extract_total_aux_loss(aux_dict, device=device)
                    loss = lm_loss + aux_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                if total_steps < warmup_steps:
                    cur_lr = base_lr * float(total_steps + 1) / float(warmup_steps)
                else:
                    prog = float(total_steps - warmup_steps) / float(max(1, est_total_steps - warmup_steps))
                    cur_lr = base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog)))))
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                optimizer.step()
                if ema_state is not None:
                    with torch.no_grad():
                        for n, p in trainable_named:
                            ema_state[n].mul_(ema_decay).add_(p.detach().float(), alpha=1.0 - ema_decay)

                total_steps += 1
                last_loss = float(loss.item())
                last_lm_loss = float(lm_loss.item())
                last_aux_loss = float(aux_loss.item())
                mtp_t = aux_dict.get("mtp_loss")
                last_mtp_loss = float(mtp_t.detach().float().mean().item()) if isinstance(mtp_t, torch.Tensor) else 0.0
                ds_t = aux_dict.get("deep_sup_loss")
                last_ds_loss = float(ds_t.detach().float().mean().item()) if isinstance(ds_t, torch.Tensor) else 0.0
                ent_t = aux_dict.get("halting_entropy")
                last_halt_ent = float(ent_t.detach().float().mean().item()) if isinstance(ent_t, torch.Tensor) else 0.0
                if total_steps == 1 or total_steps % log_every == 0 or total_steps == est_total_steps:
                    print(
                        f"[phase3:step] {total_steps}/{est_total_steps} loops={step_loops} "
                        f"loss={last_loss:.4f} lm={last_lm_loss:.4f} aux={last_aux_loss:.4f} "
                        f"mtp={last_mtp_loss:.4f} ds={last_ds_loss:.4f} halt_ent={last_halt_ent:.3f} "
                        f"lr={cur_lr:.2e} qat={int(qat_active)} elapsed={time.perf_counter()-t0:.1f}s",
                        flush=True,
                    )
                if save_every_frac > 0.0 and total_steps < est_total_steps:
                    frac_now = float(total_steps) / float(max(est_total_steps, 1))
                    for pct in (25, 50, 75):
                        if pct in saved_pcts:
                            continue
                        if frac_now >= (float(pct) / 100.0):
                            saved_pcts.add(pct)
                            ckpt_dir = Path(args.work_dir) / f"ckpt_{pct}"
                            ckpt_dir.mkdir(parents=True, exist_ok=True)
                            ad_p = ckpt_dir / "lumen_adapters.pt"
                            torch.save({n: p.detach().cpu() for n, p in trainable_named}, ad_p)
                            ema_p: Optional[Path] = None
                            if ema_state is not None:
                                ema_p = ckpt_dir / "lumen_ema_adapters.pt"
                                torch.save({k: v.cpu() for k, v in ema_state.items()}, ema_p)
                            prog_p = ckpt_dir / "progress.json"
                            prog_p.write_text(
                                json.dumps({
                                    "pct": pct,
                                    "step": total_steps,
                                    "est_total_steps": est_total_steps,
                                    "loops": step_loops,
                                    "loss": round(last_loss, 6),
                                    "mtp_loss": round(last_mtp_loss, 6),
                                    "deep_sup_loss": round(last_ds_loss, 6),
                                    "halting_entropy": round(last_halt_ent, 6),
                                    "qat_active": bool(qat_active),
                                    "elapsed_s": round(time.perf_counter() - t0, 2),
                                }, indent=2) + "\n",
                                encoding="utf-8",
                            )
                            print(f"[phase3:ckpt] saved ckpt_{pct} at step {total_steps}/{est_total_steps}", flush=True)
                            for label, fpath in (
                                (f"ckpt_{pct}_adapters", ad_p),
                                (f"ckpt_{pct}_ema", ema_p),
                                (f"ckpt_{pct}_progress", prog_p),
                            ):
                                u = put_urls.get(label) if fpath is not None else None
                                if u and fpath is not None and fpath.is_file():
                                    import subprocess as _sp
                                    try:
                                        _r = _sp.run(
                                            ["curl", "-fsSL", "--retry", "3", "-T", str(fpath), u],
                                            capture_output=True,
                                            timeout=300,
                                        )
                                        if _r.returncode == 0:
                                            print(f"[phase3:s3-put] OK {label} ({fpath.stat().st_size} B)", flush=True)
                                        else:
                                            print(f"[phase3:s3-put] FAIL {label} rc={_r.returncode}", flush=True)
                                    except Exception as _put_exc:
                                        print(f"[phase3:s3-put] WARN {label}: {type(_put_exc).__name__}", flush=True)

        import dataclasses as _dc

        lumen_config = _dc.asdict(retro_cfg) if _dc.is_dataclass(retro_cfg) else {}
        lumen_config.update({
            "phase": "phase3_upcycle_retro_looped",
            "dry_run_smoke": False,
            "backbone": str(args.backbone),
            "model": str(args.model),
            "round": int(args.round),
            "max_loops": int(args.max_loops),
            "slot_count": int(args.slot_count),
            "mtp_steps": int(args.mtp_steps),
            "qat_bits": int(args.qat_bits),
            "qat_start_frac": qat_start_frac,
            "qat_active_final": bool(qat_active),
            "diff_attn_version": int(args.diff_attn_version),
            "use_uploop_gates": bool(args.use_uploop_gates),
            "loop_curriculum": bool(args.loop_curriculum),
            "deep_supervision_weight": float(args.deep_supervision_weight),
            "halting_entropy_weight": float(args.halting_entropy_weight),
            "use_ema": bool(args.use_ema),
            "qat_layers": _count_qat_layers(model),
        })
        train_metrics = {
            "ok": True,
            "phase": "phase3_upcycle_retro_looped",
            "dry_run_smoke": False,
            "steps": total_steps,
            "loss": round(last_loss, 6),
            "aux_loss": round(last_aux_loss, 6),
            "mtp_loss": round(last_mtp_loss, 6),
            "deep_sup_loss": round(last_ds_loss, 6),
            "halting_entropy": round(last_halt_ent, 6),
            "last_step_loops": int(last_step_loops),
            "qat_active_final": bool(qat_active),
            "batches_with_slots": int(batches_with_slots),
            "decontam_checked_records": len(rl_records) + len(paired_records) + len(anchor_records),
            "elapsed_s": round(time.perf_counter() - t0, 4),
        }
        latest_dir = _save_lumen_checkpoint(
            Path(args.work_dir),
            model,
            config_payload=base_model.config.to_dict() if hasattr(base_model.config, "to_dict") else {},
            lumen_config=lumen_config,
            train_metrics=train_metrics,
            hf_save_model=base_model,
            tokenizer=tokenizer,
            source_model_dir=args.model,
        )
        if ema_state is not None:
            torch.save(
                {k: v.cpu() for k, v in ema_state.items()},
                latest_dir / "lumen_ema_adapters.pt",
            )
        return {"latest_dir": str(latest_dir), **train_metrics}

    # -------------------------------------------------------------------------
    # Phase 3.5: RL Post-Upcycling on `RetroLoopedWrapper` (frozen base + CPU ref snapshot)
    # -------------------------------------------------------------------------
    if getattr(args, "rl_retro_looped", False):
        _ensure_root_on_path()
        from lumen.arch_retro_looped import RetroLoopedConfig, RetroLoopedWrapper
        from lumen.world_state_encoder import encode_obs_text

        for param in base_model.parameters():
            param.requires_grad = False

        import dataclasses as _dc
        hf_cfg = base_model.config
        text_cfg = getattr(hf_cfg, "text_config", None) or hf_cfg
        n_layers = int(getattr(text_cfg, "num_hidden_layers", 26))
        d_model = int(getattr(text_cfg, "hidden_size", 3072))
        lcfg_path = getattr(args, "lumen_config_json", None)
        if lcfg_path is not None and Path(lcfg_path).is_file():
            loaded_c = json.loads(Path(lcfg_path).read_text(encoding="utf-8"))
            valid_f = {f.name for f in _dc.fields(RetroLoopedConfig)}
            retro_cfg = RetroLoopedConfig(**{k: v for k, v in loaded_c.items() if k in valid_f})
        else:
            retro_cfg = _build_retro_config_safe(
                RetroLoopedConfig,
                num_layers=n_layers,
                d_model=d_model,
                max_loops=int(args.max_loops),
                slot_count=int(args.slot_count),
                mtp_steps=int(args.mtp_steps),
                lora_r=16,
                num_heads=8,
                diff_attn_version=int(args.diff_attn_version),
                use_uploop_gates=bool(args.use_uploop_gates),
                halting_entropy_weight=float(args.halting_entropy_weight),
                deep_supervision_weight=float(args.deep_supervision_weight),
            )
        model = RetroLoopedWrapper(base_model, retro_cfg).to(device=device, dtype=dtype)
        # Keep trainable LUMEN adapter parameters in FP32 master precision so AdamW updates
        # (e.g. alpha_r, uploop_gates, slot/diff gamma) never round to zero in BF16!
        for _p in model.parameters():
            if _p.requires_grad and _p.dtype != torch.float32:
                _p.data = _p.data.float()
        init_ad = getattr(args, "lumen_adapters_init", None)
        if init_ad is not None and Path(init_ad).is_file():
            sd_init = torch.load(str(init_ad), map_location="cpu", weights_only=True)
            if isinstance(sd_init, dict) and "state_dict" in sd_init and isinstance(sd_init["state_dict"], dict):
                sd_init = sd_init["state_dict"]
            model.load_state_dict(sd_init, strict=False)
            for _p in model.parameters():
                if _p.requires_grad and _p.dtype != torch.float32:
                    _p.data = _p.data.float()
            print(f"[phase3.5] loaded init adapters from {init_ad} ({len(sd_init)} keys, fp32 master)", flush=True)

        if args.full_gc and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        trainable_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        trainable = [p for _n, p in trainable_named]
        # CPU snapshot of initial Phase 3 adapter weights for exact KL without duplicating 3B backbone!
        ref_adapter_cpu = {n: p.detach().cpu().clone() for n, p in trainable_named}
        gate_mult = float(getattr(args, "gate_lr_mult", 1.0) or 1.0)
        if gate_mult != 1.0:
            gate_names = {"alpha_r", "uploop_gates", "slot_cross_attn.gamma", "diff_gamma"}
            gate_params = [p for n, p in trainable_named if n in gate_names]
            other_params = [p for n, p in trainable_named if n not in gate_names]
            optimizer = torch.optim.AdamW(
                [
                    {"params": other_params, "lr": float(args.lr)},
                    {"params": gate_params, "lr": float(args.lr) * gate_mult},
                ],
                weight_decay=0.01,
            )
            print(f"[phase3.5] gate_lr_mult={gate_mult} ({len(gate_params)} gate params @ {float(args.lr)*gate_mult:.2e})", flush=True)
        else:
            optimizer = _make_adamw_optimizer(trainable, lr=float(args.lr))
        ema_state = {n: p.detach().float().clone() for n, p in trainable_named} if args.use_ema else None
        ema_decay = float(args.ema_decay)

        groups = list(rl_records) or [rec for rec in paired_records if isinstance(rec.get("rollouts"), list) and rec["rollouts"]]
        if not groups:
            raise ValueError("Phase 3.5 --rl-retro-looped found 0 rollout groups in --rl-groups")

        mb_size = max(1, int(args.batch_size))
        total_steps = 0
        last_loss = 0.0
        anchor_cursor = 0
        put_urls_p = getattr(args, "put_urls_json", None)
        put_urls = json.loads(Path(put_urls_p).read_text(encoding="utf-8")) if (put_urls_p and Path(put_urls_p).is_file()) else {}

        def _slots_for_group(grp_obj: Mapping[str, Any], p_str: str, bsz_g: int) -> Tuple[Any, Any]:
            mat = _extract_state_slots_from_record(grp_obj)
            if mat is None and ("<obs>" in p_str or "<world>" in p_str):
                try:
                    mat = encode_obs_text(p_str)["slot_matrix"]
                except Exception:
                    mat = None
            if mat is None:
                return None, None
            t_one = torch.zeros((1, retro_cfg.slot_count, retro_cfg.slot_dim), device=device, dtype=torch.float32)
            for ri in range(min(len(mat), retro_cfg.slot_count)):
                row = mat[ri]
                nc = min(len(row), retro_cfg.slot_dim)
                if nc > 0:
                    t_one[0, ri, :nc] = torch.tensor(row[:nc], device=device, dtype=torch.float32)
            t_b = t_one.expand(bsz_g, -1, -1).contiguous().to(dtype=dtype)
            m_b = torch.ones((bsz_g, retro_cfg.slot_count), device=device, dtype=torch.bool)
            return t_b, m_b

        for _ in range(max(1, int(args.epochs))):
            for grp in groups:
                rollouts = grp.get("rollouts") or []
                if not rollouts:
                    continue
                prompt_str = str(grp.get("prompt") or "")
                prompt_sep = "\n" if (prompt_str and not prompt_str.endswith("\n")) else ""
                prompt_joined = prompt_str + prompt_sep
                comp_strs = [str(r.get("completion") or "\n".join(str(t) for t in (r.get("turns") or []))) for r in rollouts]
                texts_g = [(prompt_joined + c) if c else prompt_str for c in comp_strs]
                rewards_g = [float(r.get("reward", 0.0)) for r in rollouts]
                hints_g = [bool(r.get("is_hint", False)) for r in rollouts]

                p_enc = tokenizer(prompt_joined, add_special_tokens=True, truncation=True, max_length=max(1, max_seq - 1))
                prompt_tok_len = len(p_enc["input_ids"])
                use_offsets = bool(args.token_prm and getattr(tokenizer, "is_fast", False))
                tk: Dict[str, Any] = {"return_tensors": "pt", "padding": True, "truncation": True, "max_length": max_seq}
                if use_offsets:
                    tk["return_offsets_mapping"] = True
                try:
                    enc = tokenizer(texts_g, **tk)
                except TypeError:
                    tk.pop("return_offsets_mapping", None)
                    enc = tokenizer(texts_g, **tk)
                offsets_batch = enc.pop("offset_mapping", None)
                if offsets_batch is not None and hasattr(offsets_batch, "tolist"):
                    offsets_batch = offsets_batch.tolist()
                input_ids = enc["input_ids"].to(device)
                att_mask = enc["attention_mask"].to(device)
                if input_ids.shape[1] < 2:
                    continue
                g_len = int(input_ids.shape[0])
                targets = input_ids[:, 1:]
                resp_mask = _build_completion_only_mask(input_ids, att_mask, [prompt_tok_len] * g_len, pad_token_id=pad_id)
                if float(resp_mask.sum().item()) <= 0.0:
                    continue

                if args.token_prm:
                    rewards_t = _align_rollout_token_credits(rollouts, resp_mask, offsets_batch=offsets_batch, prompt_char_lens=[len(prompt_joined)] * g_len, full_texts=texts_g, cfg=cfg)
                else:
                    rewards_t = torch.tensor(rewards_g, device=device, dtype=torch.float32)
                hints_t = torch.tensor(hints_g, device=device, dtype=torch.bool)
                grp_cfg = HintGRPOConfig(qat_bits=int(args.qat_bits), kl_beta=float(args.beta_kl), group_size=g_len)
                slots_g, smask_g = _slots_for_group(grp, prompt_str, g_len)

                autocast_ctx = torch.amp.autocast(device_type=device.type, dtype=dtype) if use_autocast else contextlib.nullcontext()
                model.eval()
                with torch.no_grad(), autocast_ctx:
                    old_chunks = []
                    for s in range(0, g_len, mb_size):
                        e = min(s + mb_size, g_len)
                        out_o = model(input_ids[s:e, :-1], state_slots=(slots_g[s:e] if slots_g is not None else None), slot_mask=(smask_g[s:e] if smask_g is not None else None), max_loops=int(retro_cfg.max_loops), attention_mask=att_mask[s:e, :-1], return_mtp_logits=False)
                        old_chunks.append(_chunked_shifted_logprobs_from_logits(out_o["logits"], targets[s:e], chunk_t=256))
                    old_lp_full = torch.cat(old_chunks, dim=0)

                    # Swap in CPU reference adapters for exact frozen ref_logprobs
                    cur_backup = {n: p.detach().cpu().clone() for n, p in trainable_named}
                    for n, p in trainable_named:
                        p.copy_(ref_adapter_cpu[n].to(device=p.device, dtype=p.dtype))
                    ref_chunks = []
                    for s in range(0, g_len, mb_size):
                        e = min(s + mb_size, g_len)
                        out_r = model(input_ids[s:e, :-1], state_slots=(slots_g[s:e] if slots_g is not None else None), slot_mask=(smask_g[s:e] if smask_g is not None else None), max_loops=int(retro_cfg.max_loops), attention_mask=att_mask[s:e, :-1], return_mtp_logits=False)
                        ref_chunks.append(_chunked_shifted_logprobs_from_logits(out_r["logits"], targets[s:e], chunk_t=256))
                    ref_lp_full = torch.cat(ref_chunks, dim=0)
                    for n, p in trainable_named:
                        p.copy_(cur_backup[n].to(device=p.device, dtype=p.dtype))

                for i_r, r in enumerate(rollouts):
                    slp = r.get("sampler_logprobs")
                    if isinstance(slp, list) and len(slp) > 0:
                        comp_pos = torch.nonzero(resp_mask[i_r] > 0.0, as_tuple=False).view(-1)
                        if int(comp_pos.numel()) == len(slp):
                            old_lp_full[i_r, comp_pos] = torch.tensor(slp, device=device, dtype=torch.float32)

                _ensure_train_mode(model)
                tables = _compute_group_grpo_tables(rewards_t, hints_t, resp_mask, grp_cfg, hint_ratio, l_fix=args.rl_l_fix)
                optimizer.zero_grad(set_to_none=True)
                step_loss_val = 0.0
                for s in range(0, g_len, mb_size):
                    e = min(s + mb_size, g_len)
                    with autocast_ctx:
                        out_p = model(input_ids[s:e, :-1], state_slots=(slots_g[s:e] if slots_g is not None else None), slot_mask=(smask_g[s:e] if smask_g is not None else None), max_loops=int(retro_cfg.max_loops), attention_mask=att_mask[s:e, :-1], return_mtp_logits=False)
                        pi_lp_mb = _chunked_shifted_logprobs_from_logits(out_p["logits"], targets[s:e], chunk_t=256)
                        mb_loss, _pg, _kl = _compute_microbatch_grpo_loss(pi_lp_mb, old_lp_full[s:e], ref_lp_full[s:e], tables["onpolicy_adv"][s:e], tables["offpolicy_weight"][s:e], resp_mask[s:e], pg_denom=tables["pg_denom"], kl_denom=tables["mask_sum"], cfg=grp_cfg, use_cispo=bool(args.use_cispo))
                        aux_d = out_p.get("aux_losses") or {}
                        aux_l = aux_d.get("weighted_halting_kl")
                        if isinstance(aux_l, torch.Tensor):
                            mb_loss = mb_loss + 0.1 * aux_l
                    mb_loss.backward()
                    step_loss_val += float(mb_loss.item())

                # Mild SFT anchor regularization to prevent catastrophic forgetting of D01..D12 skills
                if anchor_records:
                    n_anc = min(mb_size, len(anchor_records))
                    anc_batch = [anchor_records[(anchor_cursor + idx) % len(anchor_records)] for idx in range(n_anc)]
                    anchor_cursor = (anchor_cursor + n_anc) % len(anchor_records)
                    anc_texts, anc_slots = [], []
                    for arec in anc_batch:
                        ap, ac = _extract_anchor_prompt_completion(arec)
                        full_a = (ap + "\n" + ac) if (ap and ac) else (ap or ac)
                        if full_a.strip():
                            anc_texts.append(full_a)
                            anc_slots.append({"state_slots": _extract_state_slots_from_record(arec)})
                    if anc_texts:
                        a_enc = tokenizer(anc_texts, return_tensors="pt", padding=True, truncation=True, max_length=max_seq).to(device)
                        a_ids, a_att = a_enc["input_ids"], a_enc["attention_mask"]
                        if a_ids.shape[1] >= 2:
                            a_sl, a_sm = _build_batch_state_slots(anc_slots, slot_count=int(retro_cfg.slot_count), slot_dim=int(retro_cfg.slot_dim), device=device, dtype=dtype)
                            with autocast_ctx:
                                a_out = model(a_ids, state_slots=a_sl, slot_mask=a_sm, max_loops=int(retro_cfg.max_loops), attention_mask=a_att, return_mtp_logits=False)
                                a_loss = 0.05 * _compute_shifted_lm_loss(a_out["logits"], a_ids, attention_mask=a_att, pad_token_id=pad_id)
                            a_loss.backward()
                            step_loss_val += float(a_loss.item())

                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                if ema_state is not None:
                    with torch.no_grad():
                        for n, p in trainable_named:
                            ema_state[n].mul_(ema_decay).add_(p.detach().float(), alpha=1.0 - ema_decay)
                total_steps += 1
                last_loss = step_loss_val
                if total_steps == 1 or total_steps % max(1, len(groups) // 8) == 0 or total_steps == len(groups):
                    print(f"[phase3.5:step] {total_steps}/{len(groups)} loss={last_loss:.4f} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

        lumen_config = _dc.asdict(retro_cfg) if _dc.is_dataclass(retro_cfg) else {}
        lumen_config.update({"phase": "phase3_5_rl_retro_looped", "round": int(args.round), "hint_ratio": hint_ratio, "use_cispo": bool(args.use_cispo), "use_ema": bool(args.use_ema)})
        train_metrics = {"ok": True, "phase": "phase3_5_rl_retro_looped", "steps": total_steps, "loss": round(last_loss, 6), "elapsed_s": round(time.perf_counter() - t0, 4)}
        latest_dir = _save_lumen_checkpoint(Path(args.work_dir), model, config_payload=base_model.config.to_dict() if hasattr(base_model.config, "to_dict") else {}, lumen_config=lumen_config, train_metrics=train_metrics, hf_save_model=base_model, tokenizer=tokenizer, source_model_dir=args.model)
        if ema_state is not None:
            torch.save({k: v.cpu() for k, v in ema_state.items()}, latest_dir / "lumen_ema_adapters.pt")
        return {"latest_dir": str(latest_dir), **train_metrics}

    # -------------------------------------------------------------------------
    # Phase 2: Required PEFT LoRA + QAT + Hint-Annealed GRPO + Token-PRM + Dream Distill + Anchor
    # -------------------------------------------------------------------------
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise ImportError(
            "peft is required for Phase 2 LoRA RL training (refusing silent full-backbone fallback)"
        ) from exc

    for param in base_model.parameters():
        param.requires_grad = False

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)

    if hasattr(base_model, "enable_input_require_grads"):
        base_model.enable_input_require_grads()
    if args.full_gc and hasattr(base_model, "gradient_checkpointing_enable"):
        try:
            base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            base_model.gradient_checkpointing_enable()

    if int(args.qat_bits) < 16:
        convert_linear_layers_to_qat(model, bits=int(args.qat_bits), group_size=cfg.qat_group_size)

    _ensure_train_mode(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = _make_adamw_optimizer(trainable, lr=float(args.lr))
    mb_size = max(1, int(args.batch_size))
    total_steps = 0
    last_loss = 0.0
    anchor_cursor = 0

    groups = list(rl_records)
    if not groups and paired_records:
        groups = [rec for rec in paired_records if isinstance(rec.get("rollouts"), list) and rec["rollouts"]]

    for _ in range(max(1, int(args.epochs))):
        for grp in groups:
            rollouts = grp.get("rollouts") or []
            if not rollouts:
                continue

            prompt_str = str(grp.get("prompt") or "")
            comp_strs: List[str] = []
            for r in rollouts:
                comp = str(r.get("completion") or "")
                if not comp and isinstance(r.get("turns"), list):
                    comp = "\n".join(str(t) for t in r["turns"])
                comp_strs.append(comp)

            prompt_sep = "\n" if (prompt_str and not prompt_str.endswith("\n")) else ""
            prompt_joined = prompt_str + prompt_sep
            texts_g = [(prompt_joined + c) if c else prompt_str for c in comp_strs]
            rewards_g = [float(r.get("reward", 0.0)) for r in rollouts]
            hints_g = [bool(r.get("is_hint", False)) for r in rollouts]

            # Tokenize prompt independently to compute exact completion-only mask
            p_enc = tokenizer(
                prompt_joined,
                add_special_tokens=True,
                truncation=True,
                max_length=max(1, max_seq - 1),
            )
            prompt_tok_len = len(p_enc["input_ids"])

            use_offsets = bool(args.token_prm and getattr(tokenizer, "is_fast", False))
            tok_kwargs: Dict[str, Any] = {
                "return_tensors": "pt",
                "padding": True,
                "truncation": True,
                "max_length": max_seq,
            }
            if use_offsets:
                tok_kwargs["return_offsets_mapping"] = True
            try:
                enc = tokenizer(texts_g, **tok_kwargs)
            except TypeError:
                tok_kwargs.pop("return_offsets_mapping", None)
                enc = tokenizer(texts_g, **tok_kwargs)

            offsets_batch = enc.pop("offset_mapping", None)
            if offsets_batch is not None and hasattr(offsets_batch, "tolist"):
                offsets_batch = offsets_batch.tolist()

            input_ids = enc["input_ids"].to(device)
            att_mask = enc["attention_mask"].to(device)
            if input_ids.shape[1] < 2:
                continue

            g_len = int(input_ids.shape[0])
            targets = input_ids[:, 1:]
            prompt_lens = [prompt_tok_len] * g_len
            resp_mask = _build_completion_only_mask(
                input_ids, att_mask, prompt_lens, pad_token_id=pad_id
            )
            if float(resp_mask.sum().item()) <= 0.0:
                continue

            if args.token_prm:
                rewards_t = _align_rollout_token_credits(
                    rollouts,
                    resp_mask,
                    offsets_batch=offsets_batch,
                    prompt_char_lens=[len(prompt_joined)] * g_len,
                    full_texts=texts_g,
                    cfg=cfg,
                )
            else:
                rewards_t = torch.tensor(rewards_g, device=device, dtype=torch.float32)

            hints_t = torch.tensor(hints_g, device=device, dtype=torch.bool)
            grp_cfg = HintGRPOConfig(
                qat_bits=int(args.qat_bits),
                kl_beta=float(args.beta_kl),
                group_size=g_len,
            )

            # True frozen `ref_logprobs` via `model.disable_adapter()` + true `old_logprobs` BEFORE step
            model.eval()
            autocast_ctx = (
                torch.amp.autocast(device_type=device.type, dtype=dtype)
                if use_autocast
                else contextlib.nullcontext()
            )
            with torch.no_grad(), autocast_ctx:
                old_chunks: List[Any] = []
                ref_chunks: List[Any] = []
                for s in range(0, g_len, mb_size):
                    e = min(s + mb_size, g_len)
                    inp_mb = input_ids[s:e, :-1]
                    att_mb = att_mask[s:e, :-1]
                    tgt_mb = targets[s:e]
                    old_logits = _forward_logits(model, inp_mb, attention_mask=att_mb)
                    old_chunks.append(_chunked_shifted_logprobs_from_logits(old_logits, tgt_mb, chunk_t=256))
                    with model.disable_adapter():
                        ref_logits = _forward_logits(model, inp_mb, attention_mask=att_mb)
                        ref_chunks.append(
                            _chunked_shifted_logprobs_from_logits(ref_logits, tgt_mb, chunk_t=256)
                        )
                old_lp_full = torch.cat(old_chunks, dim=0)
                ref_lp_full = torch.cat(ref_chunks, dim=0)

            # Use `sampler_logprobs` when present and matching completion token count
            for i_r, r in enumerate(rollouts):
                slp = r.get("sampler_logprobs")
                if isinstance(slp, list) and len(slp) > 0:
                    comp_pos = torch.nonzero(resp_mask[i_r] > 0.0, as_tuple=False).view(-1)
                    if int(comp_pos.numel()) == len(slp):
                        old_lp_full[i_r, comp_pos] = torch.tensor(
                            slp, device=device, dtype=torch.float32
                        )

            _ensure_train_mode(model)
            tables = _compute_group_grpo_tables(
                rewards_t,
                hints_t,
                resp_mask,
                grp_cfg,
                hint_ratio,
                l_fix=args.rl_l_fix,
            )

            optimizer.zero_grad(set_to_none=True)
            step_loss_val = 0.0

            # Micro-batched forward/backward honoring `--batch-size` with exact group-normalized GRPO
            for s in range(0, g_len, mb_size):
                e = min(s + mb_size, g_len)
                inp_mb = input_ids[s:e, :-1]
                att_mb = att_mask[s:e, :-1]
                tgt_mb = targets[s:e]
                with autocast_ctx:
                    pi_logits_mb = _forward_logits(model, inp_mb, attention_mask=att_mb)
                    pi_lp_mb = _chunked_shifted_logprobs_from_logits(pi_logits_mb, tgt_mb, chunk_t=256)
                    mb_loss, _mb_pg, _mb_kl = _compute_microbatch_grpo_loss(
                        pi_lp_mb,
                        old_lp_full[s:e],
                        ref_lp_full[s:e],
                        tables["onpolicy_adv"][s:e],
                        tables["offpolicy_weight"][s:e],
                        resp_mask[s:e],
                        pg_denom=tables["pg_denom"],
                        kl_denom=tables["mask_sum"],
                        cfg=grp_cfg,
                        use_cispo=bool(args.use_cispo),
                    )
                mb_loss.backward()
                step_loss_val += float(mb_loss.item())

            # Optional AlphaZero trajectory distillation on `dream_candidates` (or rollouts fallback)
            if args.alphazero_distill:
                dream_cands = grp.get("dream_candidates") or []
                if isinstance(dream_cands, list) and len(dream_cands) >= 2:
                    k_d = min(len(dream_cands), 8)
                    d_texts = [prompt_str + str(c.get("text") or "") for c in dream_cands[:k_d]]
                    d_scores = [float(c.get("score", 0.0)) for c in dream_cands[:k_d]]
                    d_enc = tokenizer(
                        d_texts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=max_seq,
                    ).to(device)
                    d_ids = d_enc["input_ids"]
                    d_att = d_enc["attention_mask"]
                    if d_ids.shape[1] >= 2:
                        d_mask = _build_completion_only_mask(
                            d_ids, d_att, [prompt_tok_len] * k_d, pad_token_id=pad_id
                        )
                        if float(d_mask.sum().item()) > 0.0:
                            with autocast_ctx:
                                d_lp_parts: List[Any] = []
                                for ds in range(0, k_d, mb_size):
                                    de = min(ds + mb_size, k_d)
                                    dl = _forward_logits(model, d_ids[ds:de, :-1], attention_mask=d_att[ds:de, :-1])
                                    d_lp_parts.append(
                                        _chunked_shifted_logprobs_from_logits(dl, d_ids[ds:de, 1:], chunk_t=256)
                                    )
                                d_lp = torch.cat(d_lp_parts, dim=0)
                                distill_l = 0.25 * compute_alphazero_trajectory_distill_loss(
                                    d_lp,
                                    torch.tensor(d_scores, device=device, dtype=torch.float32),
                                    response_mask=d_mask,
                                    temperature=1.0,
                                )
                            distill_l.backward()
                            step_loss_val += float(distill_l.item())
                elif g_len >= 2:
                    k_d = min(g_len, 8)
                    with autocast_ctx:
                        d_lp_parts = []
                        for ds in range(0, k_d, mb_size):
                            de = min(ds + mb_size, k_d)
                            dl = _forward_logits(model, input_ids[ds:de, :-1], attention_mask=att_mask[ds:de, :-1])
                            d_lp_parts.append(
                                _chunked_shifted_logprobs_from_logits(dl, targets[ds:de], chunk_t=256)
                            )
                        d_lp = torch.cat(d_lp_parts, dim=0)
                        distill_l = 0.25 * compute_alphazero_trajectory_distill_loss(
                            d_lp,
                            torch.tensor(rewards_g[:k_d], device=device, dtype=torch.float32),
                            response_mask=resp_mask[:k_d],
                            temperature=1.0,
                        )
                    distill_l.backward()
                    step_loss_val += float(distill_l.item())

            # Optional SFT completion-only anchor CE regularization (`--anchor-data`)
            if anchor_records:
                n_anc = min(mb_size, len(anchor_records))
                anc_batch = [
                    anchor_records[(anchor_cursor + idx) % len(anchor_records)]
                    for idx in range(n_anc)
                ]
                anchor_cursor = (anchor_cursor + n_anc) % len(anchor_records)
                anc_texts: List[str] = []
                anc_p_lens: List[int] = []
                for arec in anc_batch:
                    ap, ac = _extract_anchor_prompt_completion(arec)
                    full_a = (ap + "\n" + ac) if (ap and ac) else (ap or ac)
                    if not full_a.strip():
                        continue
                    anc_texts.append(full_a)
                    if ap and ac:
                        ap_ids = tokenizer(
                            ap, add_special_tokens=True, truncation=True, max_length=max(1, max_seq - 1)
                        )["input_ids"]
                        anc_p_lens.append(len(ap_ids))
                    else:
                        anc_p_lens.append(0)
                if anc_texts:
                    a_enc = tokenizer(
                        anc_texts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=max_seq,
                    ).to(device)
                    a_ids = a_enc["input_ids"]
                    a_att = a_enc["attention_mask"]
                    if a_ids.shape[1] >= 2:
                        a_mask = _build_completion_only_mask(
                            a_ids, a_att, anc_p_lens, pad_token_id=pad_id
                        )
                        a_labels = a_ids.clone().long()
                        a_labels[:, 0] = -100
                        a_labels[:, 1:] = a_labels[:, 1:].masked_fill(a_mask == 0.0, -100)
                        if bool((a_labels[:, 1:] != -100).any().item()):
                            with autocast_ctx:
                                a_logits = _forward_logits(model, a_ids, attention_mask=a_att)
                                anc_loss = 0.1 * _compute_shifted_lm_loss(a_logits, a_ids, labels=a_labels)
                            anc_loss.backward()
                            step_loss_val += float(anc_loss.item())

            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            total_steps += 1
            last_loss = step_loss_val

    if total_steps == 0:
        raise RuntimeError("Phase 2 training executed 0 steps (no usable rollout groups found in --rl-groups)")

    lumen_config = {
        "phase": "phase2_hint_grpo_qat",
        "dry_run_smoke": False,
        "backbone": str(args.backbone),
        "model": str(args.model),
        "round": int(args.round),
        "round_idx": round_idx,
        "total_rounds": int(args.total_rounds),
        "hint_ratio": hint_ratio,
        "token_prm": bool(args.token_prm),
        "qat_bits": int(args.qat_bits),
        "qat_layers": _count_qat_layers(model),
        "alphazero_distill": bool(args.alphazero_distill),
        "rl_l_fix": args.rl_l_fix,
    }
    train_metrics = {
        "ok": True,
        "phase": "phase2_hint_grpo_qat",
        "dry_run_smoke": False,
        "steps": total_steps,
        "loss": round(last_loss, 6),
        "decontam_checked_records": len(rl_records) + len(paired_records) + len(anchor_records),
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }
    latest_dir = _save_lumen_checkpoint(
        Path(args.work_dir),
        model,
        config_payload=base_model.config.to_dict() if hasattr(base_model.config, "to_dict") else {},
        lumen_config=lumen_config,
        train_metrics=train_metrics,
        hf_save_model=model,
        tokenizer=tokenizer,
        source_model_dir=args.model,
    )
    return {"latest_dir": str(latest_dir), **train_metrics}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="M2X-LUMEN Hint-Annealed GRPO + Token-PRM + QAT + Retro-Looped Upcycling Trainer"
    )
    parser.add_argument("--backbone", type=str, default="ministral-3-3b")
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--rl-groups", type=Path, default=None)
    parser.add_argument("--paired-bank", type=Path, default=None)
    parser.add_argument("--anchor-data", type=Path, default=None)
    parser.add_argument("--round", type=int, default=1, help="1-indexed RL round (mapped to round-1 for get_hint_ratio)")
    parser.add_argument("--total-rounds", type=int, default=3)
    parser.add_argument("--full-gc", action="store_true")
    parser.add_argument("--token-budget", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--token-prm", action="store_true")
    parser.add_argument("--qat-bits", type=int, default=4)
    parser.add_argument("--alphazero-distill", action="store_true")
    parser.add_argument("--rl-l-fix", type=float, default=None)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--gate-lr-mult", type=float, default=1.0, help="LR multiplier for scalar/vector gates (alpha_r, uploop_gates, slot/diff gamma) in Phase 3.5")
    parser.add_argument("--beta-kl", type=float, default=0.03)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--upcycle-retro-looped", action="store_true")
    parser.add_argument("--rl-retro-looped", action="store_true", help="Phase 3.5 RL post-upcycling on RetroLoopedWrapper adapters")
    parser.add_argument("--lumen-adapters-init", type=Path, default=None, help="Initial lumen_adapters.pt for Phase 3.5 --rl-retro-looped")
    parser.add_argument("--lumen-config-json", type=Path, default=None, help="Initial lumen_config.json/retro_config.json for Phase 3.5")
    parser.add_argument("--max-loops", type=int, default=4)
    parser.add_argument("--slot-count", type=int, default=32)
    parser.add_argument("--mtp-steps", type=int, default=3)
    parser.add_argument("--diff-attn-version", type=int, default=2, choices=[1, 2])
    parser.add_argument("--use-uploop-gates", action="store_true")
    parser.add_argument("--loop-curriculum", action="store_true")
    parser.add_argument("--deep-supervision-weight", type=float, default=0.0)
    parser.add_argument("--halting-entropy-weight", type=float, default=0.0)
    parser.add_argument("--qat-start-frac", type=float, default=0.0, help="Fraction of steps before enabling FakeQuantLinearSTE (e.g. 0.80 for 2-stage BF16->QAT)")
    parser.add_argument("--use-cispo", action="store_true", help="Use CISPO soft-capped importance weights instead of hard PPO clip")
    parser.add_argument("--use-ema", action="store_true", help="Save EMA shadow weights of trainable adapters for Model Soup")
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--save-every-frac", type=float, default=0.25, help="Save intermediate ckpt_25/50/75 during Phase 3 (0 disables)")
    parser.add_argument("--put-urls-json", type=Path, default=None, help="Optional JSON mapping artifact keys to presigned S3 PUT URLs")
    parser.add_argument("--dry-run-smoke", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        if int(args.round) < 1:
            raise ValueError(f"--round must be >= 1 (1-indexed), got {args.round}")
        if args.rl_l_fix is not None and float(args.rl_l_fix) <= 0.0:
            raise ValueError(f"--rl-l-fix must be > 0, got {args.rl_l_fix}")
        if args.dry_run_smoke:
            result = _run_dry_run_smoke(args)
        else:
            result = _run_hf_training(args)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(f"FATAL: train_hint_grpo_qat failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
