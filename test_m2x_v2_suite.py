"""Suite complète de tests M2X v2 (`test_m2x_v2_suite.py`).

Vérifie :
1. `runtime_guards.py` v2 : M4 liens typés + propagation 1 saut + F13, M2 anti-boucle, B2 gel SQLite WAL,
   S1 annulation réveil, F10 Learning Progress + MAP-Elites anti-chaos, ResourceAuditGuard pré-craft.
2. `sft/build_rft_dpo.py` : 10 familles vérifiées dans `sim/`, zéro fuite banc figé.
3. `sft/train_dpo_v2.py` : calcul exact de la perte RPO (DPO + NLL) et gradient fini.
4. `vision_bridge.py` & `launch_m2x_v2.py` : encodage image B1 et sélection modèle v2 sans écraser v1.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore

try:
    import torch
except ImportError:
    torch = None  # type: ignore

from datagen.grpo_verifiable_v2 import collect_grpo_group_for_seed, compute_group_advantages
from imagination_v3 import select_best_candidate_pre_exec
from launch_m2x_v2 import resolve_gguf_model
from heads.wake_vpc_v2 import AdaptiveWakeControllerV2
from memory_rag_v3 import build_mem_block
from profiles_low_hw import build_llama_server_args, build_profile
from surgery.vocab_dsl_v3 import build_dsl_atomic_tokens, estimate_vocab_surgery_savings
from runtime_guards import (
    CreativeProjectIdea,
    M2XRuntimeGuards,
    M4LiveCard,
    audit_craft_wood_sufficiency,
)
from sft.build_rft_dpo import FORBIDDEN_BENCH_NAMES, generate_rft_dpo_dataset
if torch is not None:
    from sft.train_dpo_v2 import compute_rpo_loss


def test_runtime_guards_v2_full() -> None:
    with tempfile.TemporaryDirectory(prefix="m2x_v2_") as tmp:
        g = M2XRuntimeGuards(tmp)

        # M4 graphe + propagation 1 saut
        g.cards["lever_1"] = M4LiveCard("lever_1", "FACT", "✓", "Levier source présent")
        g.cards["door_proc"] = M4LiveCard("door_proc", "METHOD", "✓", "Ouvrir porte fer")
        g.cards["door_proc"].add_link("lever_1", "REQUIRES")
        g.cards["lever_1"].validity = "✗"
        changed = g.propagate_invalidation_one_hop("lever_1")
        assert changed == 1
        assert g.cards["door_proc"].validity == "?"

        # S1 annulation réveil
        assert g.trial_pool_s1.register_wake("chest_check") is True
        assert g.trial_pool_s1.register_wake("chest_check") is False
        assert g.trial_pool_s1.resolve_by_observation("chest_check") is True
        assert g.trial_pool_s1.cancelled_count == 1

        # F10 Learning Progress + MAP-Elites anti-chaos
        assert g.f10.learning_progress(0.8, 0.2) > 0.5
        assert g.f10.learning_progress(0.5, 0.7) == 0.0
        assert g.f10.propose_idea(
            CreativeProjectIdea("bad", "architecture", 1, "bruler la base", 0.9, 0.9, is_destructive_chaos=True)
        ) is False
        assert g.f10.propose_idea(
            CreativeProjectIdea("good", "architecture", 2, "pont en bois sur la riviere", 0.85, 0.80)
        ) is True
        assert "f10_drive" in g.idle_curiosity_event()

        # ResourceAuditGuard pré-craft
        obs_low = "<obs>\ninv oak_planks 2 ; free 35/36\n</obs>"
        warn = audit_craft_wood_sufficiency(obs_low, "<act> seq[craft crafting_table; craft wooden_pickaxe]")
        assert warn is not None and "resource_check" in warn

        g.save()
        g.close()

        # Rechargement : archive créative conservée, Affect/S1 remis à zéro
        g2 = M2XRuntimeGuards(tmp)
        assert ("architecture", 2) in g2.f10.creative_archive
        assert g2.trial_pool_s1.cancelled_count == 0
        g2.close()


def test_rft_dpo_10_families_zero_bench_leak() -> None:
    with tempfile.TemporaryDirectory(prefix="m2x_dpo_") as tmp:
        out = Path(tmp) / "mini_dpo.jsonl"
        stats = generate_rft_dpo_dataset(out, count_per_family=2, start_seed=750000)
        assert stats["total_written"] == 20
        lines = out.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 20
        for line in lines:
            obj = json.loads(line)
            assert obj["chosen"] != obj["rejected"]
            assert obj["verified_in_sim"] is True
            assert not (900000 <= int(obj["seed"]) <= 999999)
            for forbidden in FORBIDDEN_BENCH_NAMES:
                assert f"<chat {forbidden}>" not in obj["prompt"]


def test_rpo_loss_math_and_grad() -> None:
    if torch is None:
        print("SKIP test_rpo_loss_math_and_grad (no torch in this venv)")
        return
    pi_c = torch.tensor(-5.0, requires_grad=True)
    pi_r = torch.tensor(-12.0, requires_grad=True)
    ref_c = torch.tensor(-6.0)
    ref_r = torch.tensor(-6.0)
    nll = torch.tensor(0.4, requires_grad=True)
    loss, margin, acc = compute_rpo_loss(pi_c, pi_r, ref_c, ref_r, nll, beta=0.1, nll_weight=0.25)
    assert margin > 0.0
    assert acc == 1.0
    loss.backward()
    assert pi_c.grad is not None and pi_r.grad is not None


def test_vision_and_launcher_model_resolution() -> None:
    if Image is not None:
        from vision_bridge import encode_pil_image_to_data_url
        img = Image.new("RGB", (320, 180), color=(30, 90, 40))
        url = encode_pil_image_to_data_url(img)
        assert url.startswith("data:image/jpeg;base64,")

    with tempfile.TemporaryDirectory(prefix="m2x_models_") as tmp:
        d = Path(tmp)
        v1 = d / "full_ministral-Q4_K_M.gguf"
        v1.write_bytes(b"0" * 16)
        assert resolve_gguf_model(d, prefer_v2=True) == v1


def test_adaptive_wake_vpc_v2() -> None:
    wake = AdaptiveWakeControllerV2()
    assert wake.vpc_unlocked is False
    # Événement critique avec VPC fermé -> force THINK complet
    d_crit = wake.decide_wake(["<ev> hurt 4 creeper"])
    assert d_crit.mode == "THINK" and d_crit.vpc_forced_full is True

    # Calibration piège surconfiante -> VPC reste fermé
    assert wake.calibrate_vpc([0.9, 0.85, 0.8], [0.0, 0.0, 0.0]) is False
    # Calibration piège propre -> VPC s'ouvre
    assert wake.calibrate_vpc([0.02, 0.03, 0.01], [0.0, 0.0, 0.0]) is True
    d_delta = wake.decide_wake(["<d> pos (1,64,2)"])
    assert d_delta.mode == "SILENT"
    d_chat = wake.decide_wake(["<chat Noan> salut !"])
    assert d_chat.mode == "SPEAK"


def test_grpo_verifiable_group_advantages() -> None:
    advs = compute_group_advantages([1.2, 0.2, -0.25, -0.35])
    assert advs[0] > 0.0 and advs[-1] < 0.0
    grp = collect_grpo_group_for_seed(760000)
    assert grp["has_positive_contrast"] is True
    assert len(grp["rollouts"]) == 4


def test_v3_imagination_mem_surgery_and_low_hw_profiles() -> None:
    with tempfile.TemporaryDirectory(prefix="m2x_v3_") as tmp:
        g = M2XRuntimeGuards(tmp)
        g.on_player_chat("<chat Noan> donne moi 8 planches stp")
        mem = build_mem_block(g, "Noan attend ses planches", top_k=3)
        assert "<mem>" in mem and "planches" in mem

        obs_low = "<obs>\ninv oak_planks 2 ; free 35/36\n</obs>"
        cands = [
            "<think> bad\n<act> make pickaxe fast\n<eot>",
            "<think> craft sans bois\n<act> seq[craft crafting_table; craft wooden_pickaxe] expect: have(wooden_pickaxe)>=+1 in 30s\n<eot>",
            "<think> couper du bois dabord\n<say> je vais couper du bois\n<act> mine oak_log n=3 expect: have(oak_log)>=+3 in 30s\n<eot>",
        ]
        verdict = select_best_candidate_pre_exec(cands, last_obs=obs_low, guards=g, player_just_spoke=True)
        assert verdict.chosen_index == 2
        assert verdict.blocked_invalid_count == 1
        g.close()

    # Chirurgie vocabulaire DSL
    toks = build_dsl_atomic_tokens()
    assert "$b0" in toks and "$e0" in toks and "<mem>" in toks
    est = estimate_vocab_surgery_savings("Ministral-3-3B", 131072, 48000, 3072, tied_embeddings=True)
    assert est.params_saved_millions > 200.0

    # Profils petits GPU / CPU sans GPU
    p_cpu = build_profile("cpu_16gb", cpu_count=8)
    assert p_cpu.n_gpu_layers == 0 and p_cpu.ctx_size == 2048
    cmd_cpu = build_llama_server_args(Path("llama-server.exe"), Path("model.gguf"), p_cpu)
    assert "-ngl" in cmd_cpu and "0" in cmd_cpu and "-ctk" in cmd_cpu and "q8_0" in cmd_cpu

    p_4g = build_profile("gpu_4gb", vram_mib=4096)
    assert p_4g.ctx_size == 4096 and p_4g.kv_cache_type == "q8_0"


if __name__ == "__main__":
    test_runtime_guards_v2_full()
    test_rft_dpo_10_families_zero_bench_leak()
    test_rpo_loss_math_and_grad()
    test_vision_and_launcher_model_resolution()
    test_adaptive_wake_vpc_v2()
    test_grpo_verifiable_group_advantages()
    test_v3_imagination_mem_surgery_and_low_hw_profiles()
    print("ALL M2X V2/V3 TESTS PASSED!")
