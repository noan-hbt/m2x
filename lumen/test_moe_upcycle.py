"""Offline CPU unit tests for M2X-LUMEN Sparse MoE Upcycling (`lumen/moe_upcycle.py`)."""
from __future__ import annotations

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

from lumen.moe_upcycle import (
    SparseMoEConfig,
    SparseMoEMLP,
    apply_symmetry_noise_all,
    collect_moe_stats,
    convert_model_to_sparse_moe,
    parse_layer_spec,
)


class _SwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, hidden: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, hidden, bias=False)
        self.up_proj = nn.Linear(d_model, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyLayer(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mlp = _SwiGLUMLP(d_model, d_model * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(self.norm(x))


class _TinyModel(nn.Module):
    def __init__(self, vocab: int = 64, d_model: int = 32, n_layers: int = 6) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([_TinyLayer(d_model) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.lm_head(h)


class TestSparseMoEUpcycle(unittest.TestCase):
    def test_step0_exact_identity(self) -> None:
        torch.manual_seed(7)
        model = _TinyModel(vocab=64, d_model=32, n_layers=6)
        model.eval()
        x = torch.randint(0, 64, (2, 10))
        with torch.no_grad():
            y_dense = model(x)

        cfg = SparseMoEConfig(num_experts=4, top_k=2, layer_indices=(2, 3, 4), symmetry_noise=0.0)
        model, rep = convert_model_to_sparse_moe(model, cfg)
        self.assertEqual(rep["converted_layers"], [2, 3, 4])
        self.assertGreater(rep["total_params"], rep["dense_params"])

        with torch.no_grad():
            y_moe = model(x)
        max_diff = float((y_moe - y_dense).abs().max().item())
        self.assertLess(max_diff, 1e-5)

    def test_gradient_flow_and_load_balancing(self) -> None:
        torch.manual_seed(11)
        model = _TinyModel(vocab=64, d_model=32, n_layers=4)
        cfg = SparseMoEConfig(num_experts=4, top_k=2, layer_indices=(1, 2), symmetry_noise=0.0)
        model, _ = convert_model_to_sparse_moe(model, cfg)
        n_noised = apply_symmetry_noise_all(model, 1e-2, seed=99)
        self.assertEqual(n_noised, 2)

        model.train()
        x = torch.randint(0, 64, (3, 12))
        logits = model(x)
        stats = collect_moe_stats(model)
        self.assertEqual(stats["num_moe_layers"], 2)
        self.assertIsNotNone(stats["aux_loss"])
        self.assertGreater(stats["mean_entropy"], 0.5)
        self.assertAlmostEqual(sum(stats["expert_fractions"]), 1.0, places=3)

        loss = logits.pow(2).mean() + 0.01 * stats["aux_loss"]
        loss.backward()
        for m in model.modules():
            if isinstance(m, SparseMoEMLP):
                self.assertIsNotNone(m.router.weight.grad)
                self.assertTrue(torch.isfinite(m.router.weight.grad).all())
                self.assertGreater(float(m.router.weight.grad.norm().item()), 0.0)

    def test_parse_layer_spec(self) -> None:
        self.assertEqual(parse_layer_spec("6-10"), (6, 7, 8, 9))
        self.assertEqual(parse_layer_spec("1,3,5"), (1, 3, 5))


if __name__ == "__main__":
    unittest.main()
