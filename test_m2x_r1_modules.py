"""Verification suite for M2X-R1 architectural modules (R0.1 - R0.4)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
import torch.nn as nn

from heads.multi_head_v3 import M2XMultiHeadPack, LightweightMultiHeadRuntime, fuse_head_outputs
from heads.action_pointer_r1 import (
    NativeActionChunkDecoderR1,
    PointerCandidate,
    StructuredAction,
    encode_candidate_features,
)
from heads.early_exit_r1 import EarlyExitActionControllerR1
from sft.mole_r1 import MoLELinear, collect_mole_aux_loss


def test_multi_head_v3() -> None:
    pack = M2XMultiHeadPack(hidden_dim=128, dsl_vocab_size=64, mtp_steps=2)
    h = torch.randn(4, 128, requires_grad=True)
    targets = {
        "wake_label": torch.tensor([0, 1, 2, 3]),
        "value_target": torch.rand(4, 2),
        "uncertainty_target": torch.rand(4, 2),
        "surprise_target": torch.rand(4, 2),
        "mtp_targets": torch.randint(0, 64, (4, 2)),
    }
    loss, met = pack.compute_loss(h, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert h.grad is not None and h.grad.abs().sum().item() > 0

    # Shock reflex override check
    dec = fuse_head_outputs(
        wake_probs=[0.8, 0.1, 0.05, 0.05],
        success_prob=0.4,
        survival_prob=0.2,
        epistemic_unc=0.3,
        action_fail_risk=0.2,
        shock=0.85,
        novelty=0.72,
    )
    assert dec.force_halt is True
    assert dec.wake_mode == "ACT_FAST"
    assert dec.pin_m4 is True

    # Lightweight CPU export & reload
    tmp = Path(tempfile.gettempdir()) / "m2x_r1_mh_test.json"
    pack.export_lightweight(tmp)
    rt = LightweightMultiHeadRuntime.load(tmp)
    pred = rt.predict([0.05] * 128)
    assert pred.wake_mode in ("SILENT", "ACT_FAST", "THINK", "SPEAK")
    tmp.unlink(missing_ok=True)
    print(f"[PASS] multi_head_v3 (loss={met['loss_total']:.3f})")


def test_action_pointer_chunking() -> None:
    dec = NativeActionChunkDecoderR1(hidden_dim=128, decoder_dim=64, num_layers=2, num_heads=4, horizon=4)
    h = torch.randn(3, 128, requires_grad=True)
    cands = [
        PointerCandidate(kind="player", name="ZeiK_0", x=4, y=0, z=2),
        PointerCandidate(kind="block", name="crafting_table", x=2, y=0, z=1),
        PointerCandidate(kind="block", name="oak_log", x=8, y=1, z=-3),
    ]
    c_feats = torch.tensor([[encode_candidate_features(c) for c in cands]] * 3, dtype=torch.float32)
    c_mask = torch.ones((3, len(cands)), dtype=torch.bool)
    targets = {
        "mode": torch.tensor([0, 0, 1]),
        "verb": torch.randint(0, 10, (3, 4)),
        "item": torch.randint(0, 10, (3, 4)),
        "quantity": torch.randint(1, 8, (3, 4)),
        "direction": torch.randint(0, 5, (3, 4)),
        "pointer": torch.randint(0, 4 + len(cands), (3, 4)),
        "stop": torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1], [0, 1, 1, 1]]),
    }
    loss, met = dec.compute_loss(h, targets, cand_feats=c_feats, cand_mask=c_mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert h.grad is not None and h.grad.abs().sum().item() > 0

    actions = dec.decode_actions(h[:1].detach(), candidates=cands)
    assert 1 <= len(actions) <= 4
    # Direct DSL serialization checks
    assert StructuredAction(mode="ACTION", verb="craft", item="stone_pickaxe", quantity=1).to_dsl() == "craft stone_pickaxe 1"
    assert StructuredAction(mode="ACTION", verb="use", pointer_target="crafting_table").to_dsl() == "use crafting_table"
    assert StructuredAction(mode="ACTION", verb="give", item="iron_ingot", quantity=3, pointer_target="ZeiK_0").to_dsl() == "give ZeiK_0 iron_ingot 3"
    print(f"[PASS] action_pointer_r1 (loss={met['loss_total']:.3f}, chunk_len={len(actions)}, params={dec.param_count():,})")


def test_early_exit() -> None:
    ctrl = EarlyExitActionControllerR1(hidden_dim=128, num_actions=24, exit_layers=(8, 18, 26), total_layers=26)
    h8 = torch.randn(4, 128, requires_grad=True)
    h18 = torch.randn(4, 128, requires_grad=True)
    h26 = torch.randn(4, 128, requires_grad=True)
    tgt = torch.randint(0, 24, (4,))
    loss, met = ctrl.compute_distillation_loss({8: h8, 18: h18, 26: h26}, tgt)
    assert torch.isfinite(loss)
    loss.backward()
    # Final layer always exits
    res26 = ctrl.check_exit(26, h26[:1].detach())
    assert res26 is not None and res26.exit_layer == 26 and res26.compute_saved_pct == 0.0
    print(f"[PASS] early_exit_r1 (loss={met['loss_early_exit_total']:.3f})")


def test_mole_r1() -> None:
    base = nn.Linear(64, 128)
    x = torch.randn(2, 5, 64)
    base_ref = base(x).detach()

    # Observation routing: exact base preservation at step 0 (B zero-init)
    mole_obs = MoLELinear(base, num_experts=8, rank=8, alpha=16.0, top_k=1, shared_expert=True, route_mode="observation")
    out0 = mole_obs(x)
    assert torch.allclose(out0, base_ref, atol=1e-5), "Step-0 output must preserve frozen base weights!"
    assert not any(p.requires_grad for p in mole_obs.base_linear.parameters())

    aux, met = collect_mole_aux_loss(mole_obs)
    (out0.pow(2).mean() + 0.01 * aux).backward()
    assert mole_obs.lora_B.grad is not None and mole_obs.lora_B.grad.abs().sum().item() > 0

    # Token routing check
    base2 = nn.Linear(64, 128)
    mole_tok = MoLELinear(base2, num_experts=4, rank=8, alpha=16.0, top_k=2, shared_expert=False, route_mode="token")
    out_tok = mole_tok(x)
    assert out_tok.shape == (2, 5, 128)
    print(f"[PASS] mole_r1 (trainable_params={mole_obs.trainable_param_count():,}, aux={met['mole_aux_loss']:.3f})")


if __name__ == "__main__":
    test_multi_head_v3()
    test_action_pointer_chunking()
    test_early_exit()
    test_mole_r1()
    print("ALL M2X-R1 MODULE TESTS PASSED!")
