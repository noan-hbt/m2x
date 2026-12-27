#!/usr/bin/env python3
"""Offline unit tests for Squad S5 (export manifests, GGML spec, OVH2 runner)."""
from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

from lumen import lumen_export as exp

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
RUNNER_SH = REPO_ROOT / "colab" / "run_ovh2_lumen.sh"
PATCH_SPEC_MD = REPO_ROOT / "lumen" / "GGML_LOOPED_PATCH_SPEC.md"


@dataclasses.dataclass
class _DummyRetroLoopedConfig:
    """Duck-typed stand-in mirroring S1 RetroLoopedConfig contract."""

    num_layers: int = 26
    prelude_end: int = 6
    core_end: int = 20
    max_loops: int = 4
    d_model: int = 3072
    lora_r: int = 16
    slot_count: int = 32
    slot_dim: int = 32
    mtp_steps: int = 3


class TestLumenExport(unittest.TestCase):
    def test_standard_gguf_manifest_and_sha256_verification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            models_dir = pathlib.Path(td) / "models"
            models_dir.mkdir()
            prefix = "m2x_lumen_v11_RL"

            for q in exp.STANDARD_QUANTS:
                fp = models_dir / f"{prefix}-{q}.gguf"
                fp.write_bytes(f"fake-gguf-payload-{q}".encode("utf-8"))
                exp.write_sha256_sidecar(fp)

            ver = exp.verify_quant_sha256(models_dir, prefix, require_all=True)
            self.assertTrue(ver["all_ok"], ver)
            self.assertEqual(ver["missing"], [])
            self.assertEqual(ver["mismatched"], [])
            self.assertEqual(set(ver["results"].keys()), set(exp.STANDARD_QUANTS))

            manifest = exp.build_export_manifest(
                "standard_gguf",
                model_name=prefix,
                source_model="models/v11_rl_hf",
                quant_verification=ver,
                created_at_utc="2026-12-27T12:00:00Z",
            )
            out_path = pathlib.Path(td) / exp.DEFAULT_MANIFEST_NAME
            exp.write_manifest(manifest, out_path)
            loaded, info = exp.load_and_verify_manifest(out_path)
            self.assertTrue(info["ok"])
            self.assertEqual(loaded["mode"], "standard_gguf")
            self.assertFalse(loaded["requires_cpp_patch"])
            self.assertEqual(loaded, manifest)

            # Tamper one quant file -> sha256_mismatch.
            q4 = models_dir / f"{prefix}-Q4_K_M.gguf"
            q4.write_bytes(b"corrupted-bytes")
            ver_bad = exp.verify_quant_sha256(models_dir, prefix, require_all=True)
            self.assertFalse(ver_bad["all_ok"])
            self.assertEqual(ver_bad["mismatched"], ["Q4_K_M"])
            self.assertEqual(ver_bad["results"]["Q4_K_M"]["reason"], "sha256_mismatch")

            # Remove one quant -> missing_file.
            (models_dir / f"{prefix}-Q8_0.gguf").unlink()
            ver_miss = exp.verify_quant_sha256(models_dir, prefix, require_all=True)
            self.assertFalse(ver_miss["all_ok"])
            self.assertIn("Q8_0", ver_miss["missing"])

            # Remove sidecar -> missing_sidecar when require_all=True.
            (models_dir / f"{prefix}-Q6_K.gguf.sha256").unlink()
            ver_noside = exp.verify_quant_sha256(models_dir, prefix, require_all=True)
            self.assertFalse(ver_noside["all_ok"])
            self.assertEqual(ver_noside["results"]["Q6_K"]["reason"], "missing_sidecar")

    def test_coconut_manifest_roundtrip_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = exp.CoconutConfig(
                coconut_latent_steps=6,
                stop_token_id=2,
                latent_start_token_id=32000,
                latent_end_token_id=32001,
            )
            manifest = exp.build_export_manifest(
                "coconut",
                model_name="m2x_lumen_coconut",
                source_model="models/coconut_hf",
                coconut_config=cfg,
                created_at_utc="2026-12-27T12:00:00Z",
            )
            out_path = pathlib.Path(td) / exp.DEFAULT_MANIFEST_NAME
            exp.write_manifest(manifest, out_path)
            loaded, info = exp.load_and_verify_manifest(out_path)
            self.assertTrue(info["ok"])
            self.assertEqual(loaded["mode"], "coconut")
            self.assertFalse(loaded["requires_cpp_patch"])
            self.assertEqual(loaded["coconut"]["coconut_latent_steps"], 6)
            self.assertEqual(loaded["coconut"]["stop_token_id"], 2)
            self.assertEqual(exp.CoconutConfig.from_dict(loaded["coconut"]), cfg)

            # Invalid coconut configs rejected.
            with self.assertRaises(ValueError):
                exp.CoconutConfig(coconut_latent_steps=0, stop_token_id=2).validate()
            with self.assertRaises(ValueError):
                exp.CoconutConfig(coconut_latent_steps=2, stop_token_id=2, requires_cpp_patch=True).validate()

    def test_ggml_looped_metadata_determinism_and_roundtrip(self) -> None:
        dummy_cfg = _DummyRetroLoopedConfig()
        meta1 = exp.build_ggml_looped_metadata(dummy_cfg)
        meta2 = exp.build_ggml_looped_metadata(dummy_cfg)
        self.assertEqual(
            json.dumps(meta1, sort_keys=True),
            json.dumps(meta2, sort_keys=True),
        )
        for key in exp.REQUIRED_GGUF_LOOPED_KEYS:
            self.assertIn(key, meta1)
        self.assertEqual(meta1["lumen.prelude_end"], 6)
        self.assertEqual(meta1["lumen.core_end"], 20)
        self.assertEqual(meta1["lumen.max_loops"], 4)
        self.assertEqual(meta1["lumen.slot_count"], 32)
        self.assertEqual(meta1["lumen.mtp_steps"], 3)
        # r=0 is fixed 0.0; r>=1 reads alpha_init (default 0.5).
        self.assertEqual(meta1["lumen.alpha_r"], [0.0, 0.5, 0.5, 0.5])
        # Post-core LoopLoRA: 2 tensors total (lora_A & lora_B), NOT 112 per-layer tensors.
        self.assertEqual(list(meta1["lumen.lora_tensor_map"].keys()), ["post_core"])
        self.assertEqual(meta1["lumen.lora_tensor_map"]["post_core"]["num_tensors"], 2)
        self.assertEqual(
            meta1["lumen.lora_tensor_map"]["post_core"]["lora_a_shape"],
            [4, 16, 3072],
        )
        self.assertEqual(
            meta1["lumen.lora_tensor_map"]["post_core"]["lora_b_shape"],
            [4, 3072, 16],
        )
        # Canonical tensor manifest covers inject_norm, slots, diff_attn, halt RMSNorm, MTP-4 blocks.
        tman = meta1["lumen.tensor_manifest"]
        for expected_tensor in (
            "lumen.inject_norm.weight",
            "lumen.step_embed.weight",
            "lumen.loop_lora.lora_a",
            "lumen.loop_lora.lora_b",
            "lumen.slot_xattn.proj.band_embed.weight",
            "lumen.slot_xattn.q_norm.weight",
            "lumen.slot_xattn.kv_norm.weight",
            "lumen.diff_attn.norm.weight",
            "lumen.diff_attn.lambda_q1",
            "lumen.halt.norm.weight",
            "lumen.mtp.0.fc1.weight",
            "lumen.mtp.2.out_norm.weight",
        ):
            self.assertIn(expected_tensor, tman)
        self.assertNotIn("lumen.coconut.fc1.weight", tman)

        rt = exp.validate_ggml_looped_roundtrip(meta1, json.loads(json.dumps(meta1)))
        self.assertTrue(rt["ok"])
        self.assertEqual(rt["num_lora_tensors"], 2)

        # prelude_end == 0 must be accepted cleanly (matches RetroLoopedConfig).
        meta_p0 = exp.build_ggml_looped_metadata(
            {"num_layers": 6, "prelude_end": 0, "core_end": 4, "max_loops": 2, "d_model": 64, "lora_r": 4}
        )
        self.assertEqual(meta_p0["lumen.prelude_end"], 0)
        self.assertTrue(exp.validate_ggml_looped_roundtrip(meta_p0, meta_p0)["ok"])

        # Mutate alpha_r -> roundtrip mismatch.
        tampered = json.loads(json.dumps(meta1))
        tampered["lumen.alpha_r"][1] = 0.25
        with self.assertRaises(ValueError):
            exp.validate_ggml_looped_roundtrip(meta1, tampered)

        # Explicit small 2D step_embeddings round-trip.
        tiny = exp.RetroLoopedSpec(
            num_layers=6, prelude_end=1, core_end=4, max_loops=2, d_model=16, lora_r=4,
            slot_count=8, slot_dim=8, slot_num_heads=4, diff_num_heads=4, mtp_steps=3,
        )
        step_mat = [[round(0.1 * i, 4) for i in range(16)], [round(-0.05 * i, 4) for i in range(16)]]
        meta_tiny = exp.build_ggml_looped_metadata(
            tiny, alpha_r=[0.0, 0.75], step_embeddings=step_mat
        )
        self.assertEqual(meta_tiny["lumen.step_embeddings"]["values"], step_mat)
        self.assertEqual(meta_tiny["lumen.alpha_r"], [0.0, 0.75])
        self.assertTrue(exp.validate_ggml_looped_roundtrip(meta_tiny, meta_tiny)["ok"])

        # Manifest write + reload round-trip.
        with tempfile.TemporaryDirectory() as td:
            manifest = exp.build_export_manifest(
                "ggml_looped",
                model_name="m2x_lumen_upcycled",
                source_model="models/upcycled_hf",
                retro_config=dummy_cfg,
                created_at_utc="2026-12-27T12:00:00Z",
            )
            out_path = pathlib.Path(td) / exp.DEFAULT_MANIFEST_NAME
            exp.write_manifest(manifest, out_path)
            loaded, info = exp.load_and_verify_manifest(out_path)
            self.assertTrue(info["ok"])
            self.assertTrue(loaded["requires_cpp_patch"])
            self.assertEqual(info["num_lora_tensors"], 2)

            # Tampering manifest payload invalidates manifest_sha256.
            loaded["ggml_looped"]["gguf_metadata"]["lumen.max_loops"] = 2
            with self.assertRaises(ValueError):
                exp.verify_manifest(loaded)

        # Invalid partition rejected.
        with self.assertRaises(ValueError):
            exp.build_ggml_looped_metadata(
                {"num_layers": 26, "prelude_end": 20, "core_end": 6, "max_loops": 4}
            )

    def test_zero_secrets_enforced(self) -> None:
        clean = exp.build_export_manifest(
            "coconut",
            model_name="clean_model",
            source_model="models/clean_hf",
            coconut_config=exp.CoconutConfig(
                coconut_latent_steps=4,
                stop_token_id=2,
                latent_start_token_id=10,
                latent_end_token_id=11,
            ),
            extra_metadata={"tok_budget": 2048, "tensor_ref": "token_embd"},
        )
        exp.assert_no_secrets_in_manifest(clean)

        bad_cases = [
            {"secret_key": "abc"},
            {"access_key": "xyz"},
            {"api_key": "123"},
            {"password": "pw"},
            {"hf_token": "tok"},
            {"ovh2_s3_creds": "path"},
            {"note": "-----BEGIN RSA PRIVATE KEY-----\nabc"},
            {"note": "leaked sk-1234567890abcdef"},
            {"note": "leaked hf_1234567890abcdef1234"},
            {"note": "leaked AKIA1234567890ABCDEF"},
            {"note": "/workspace/.ovh2_s3_creds.json"},
        ]
        for bad in bad_cases:
            with self.assertRaises(ValueError, msg=f"Failed to catch {bad!r}"):
                exp.assert_no_secrets_in_manifest(bad)

        with self.assertRaises(ValueError):
            exp.build_export_manifest(
                "standard_gguf",
                model_name="bad",
                source_model="src",
                extra_metadata={"aws_secret_access_key": "nope"},
            )

    def test_cli_all_three_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for mode in exp.EXPORT_MODES:
                out_file = pathlib.Path(td) / f"{mode}_manifest.json"
                rc = exp._cli_main([
                    "--mode", mode,
                    "--model-name", f"cli_{mode}",
                    "--source-model", "models/src_hf",
                    "--out", str(out_file),
                ])
                self.assertEqual(rc, 0)
                _, info = exp.load_and_verify_manifest(out_file)
                self.assertTrue(info["ok"])
                self.assertEqual(info["mode"], mode)

    def test_import_and_pure_manifest_without_torch(self) -> None:
        # Phase 1 runs WITHOUT torch: verify lumen_export imports & builds manifests with torch blocked.
        code = (
            "import sys, json; "
            "sys.modules['torch'] = None; "
            "from lumen import lumen_export as exp; "
            "assert 'torch' not in sys.modules or sys.modules['torch'] is None; "
            "m1 = exp.build_export_manifest('standard_gguf', model_name='m', source_model='s'); "
            "m2 = exp.build_export_manifest('coconut', model_name='m', source_model='s'); "
            "m3 = exp.build_export_manifest('ggml_looped', model_name='m', source_model='s'); "
            "assert exp.verify_manifest(m1)['ok']; "
            "assert exp.verify_manifest(m2)['ok']; "
            "assert exp.verify_manifest(m3)['ok']; "
            "print('TORCH_FREE_OK')"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            capture_output=True,
            text=True,
            env=env,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")
        self.assertIn("TORCH_FREE_OK", proc.stdout)

    def test_real_lumen_checkpoint_export_and_locked_cli(self) -> None:
        try:
            import torch
            import torch.nn as nn
            from lumen.arch_retro_looped import RetroLoopedConfig, RetroLoopedWrapper
            from lumen.arch_state_slots import RMSNorm
        except ImportError:
            self.skipTest("torch unavailable in this environment")

        class _MiniLayer(nn.Module):
            def __init__(self, d: int) -> None:
                super().__init__()
                self.lin = nn.Linear(d, d, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + 0.01 * self.lin(x)

        class _MiniBackbone(nn.Module):
            def __init__(self, vocab: int = 32, d: int = 32, n: int = 4) -> None:
                super().__init__()
                self.embed_tokens = nn.Embedding(vocab, d)
                self.layers = nn.ModuleList([_MiniLayer(d) for _ in range(n)])
                self.norm = RMSNorm(d)
                self.lm_head = nn.Linear(d, vocab, bias=False)

        cfg = RetroLoopedConfig(
            num_layers=4,
            prelude_end=1,
            core_end=3,
            max_loops=3,
            d_model=32,
            lora_r=4,
            slot_count=32,
            slot_dim=32,
            slot_num_heads=4,
            diff_num_heads=4,
            mtp_steps=3,
            alpha_init=0.5,
        )
        wrapper = RetroLoopedWrapper(_MiniBackbone(), cfg)
        with torch.no_grad():
            wrapper.alpha_r.copy_(torch.tensor([0.35, 0.72]))
            wrapper.step_embeddings.normal_(std=0.1)
            assert wrapper.loop_lora is not None
            wrapper.loop_lora.lora_B.normal_(std=0.05)

        lumen_sd = {k: v for k, v in wrapper.state_dict().items() if not k.startswith("backbone.")}

        with tempfile.TemporaryDirectory() as td:
            model_dir = pathlib.Path(td) / "upcycled_ckpt"
            gguf_dir = pathlib.Path(td) / "ggufs"
            model_dir.mkdir()
            gguf_dir.mkdir()

            ckpt_pt = model_dir / "lumen_adapters.pt"
            cfg_json = model_dir / "lumen_config.json"
            torch.save({"state_dict": lumen_sd, "config": dataclasses.asdict(cfg)}, str(ckpt_pt))
            cfg_json.write_text(json.dumps(dataclasses.asdict(cfg), indent=2), encoding="utf-8")

            # Create 5 fake quant files + sidecars to test --gguf-dir & --require-all-quants.
            prefix = "upcycled_ckpt"
            for q in exp.STANDARD_QUANTS:
                fp = gguf_dir / f"{prefix}-{q}.gguf"
                fp.write_bytes(f"gguf-{q}".encode("utf-8"))
                exp.write_sha256_sidecar(fp)

            # 1. Explicit --lumen-checkpoint + --retro-config-json + --out-manifest + --require-all-quants.
            out_explicit = pathlib.Path(td) / "explicit_manifest.json"
            rc = exp._cli_main([
                "--mode", "ggml_looped",
                "--model-dir", str(model_dir),
                "--gguf-dir", str(gguf_dir),
                "--out-manifest", str(out_explicit),
                "--retro-config-json", str(cfg_json),
                "--lumen-checkpoint", str(ckpt_pt),
                "--require-all-quants",
            ])
            self.assertEqual(rc, 0)
            loaded, info = exp.load_and_verify_manifest(out_explicit)
            self.assertTrue(info["ok"])
            self.assertIn("lumen_checkpoint", loaded)
            self.assertEqual(loaded["lumen_checkpoint"]["checkpoint_file"], "lumen_adapters.pt")
            self.assertGreater(loaded["lumen_checkpoint"]["tensor_count"], 20)

            meta = loaded["ggml_looped"]["gguf_metadata"]
            self.assertEqual(len(meta["lumen.alpha_r"]), 3)
            self.assertEqual(meta["lumen.alpha_r"][0], 0.0)
            self.assertAlmostEqual(meta["lumen.alpha_r"][1], 0.35, places=6)
            self.assertAlmostEqual(meta["lumen.alpha_r"][2], 0.72, places=6)
            self.assertEqual(meta["lumen.step_embeddings"]["shape"], [3, 32])
            self.assertEqual(meta["lumen.step_embeddings"]["init"], "trained")
            self.assertIn("lora_a_sha256", meta["lumen.lora_tensor_map"]["post_core"])
            self.assertIn("lora_b_sha256", meta["lumen.lora_tensor_map"]["post_core"])
            self.assertEqual(
                meta["lumen.tensor_manifest"]["lumen.inject_norm.weight"]["source"],
                "checkpoint",
            )
            self.assertIn(
                "sha256",
                meta["lumen.tensor_manifest"]["lumen.inject_norm.weight"],
            )

            # 2. Auto-detect <model-dir>/lumen_adapters.pt WITHOUT passing --lumen-checkpoint.
            out_auto = pathlib.Path(td) / "auto_manifest.json"
            rc2 = exp._cli_main([
                "--mode", "ggml_looped",
                "--model-dir", str(model_dir),
                "--out-manifest", str(out_auto),
            ])
            self.assertEqual(rc2, 0)
            loaded2, info2 = exp.load_and_verify_manifest(out_auto)
            self.assertTrue(info2["ok"])
            self.assertEqual(
                loaded2["ggml_looped"]["gguf_metadata"]["lumen.alpha_r"],
                meta["lumen.alpha_r"],
            )
            self.assertEqual(
                loaded2["lumen_checkpoint"]["checkpoint_sha256"],
                loaded["lumen_checkpoint"]["checkpoint_sha256"],
            )

    def test_p1_4_feature_flags_roundtrip_use_diff_attn_false(self) -> None:
        # d_model=18, diff_num_heads=8 is ONLY valid when use_diff_attn=False;
        # build_ggml_looped_metadata + parse_ggml_looped_metadata must serialize and restore flags!
        spec = exp.RetroLoopedSpec(
            num_layers=6,
            prelude_end=1,
            core_end=4,
            max_loops=2,
            d_model=18,
            lora_r=4,
            slot_count=8,
            slot_dim=8,
            slot_num_heads=2,
            diff_num_heads=8,
            mtp_steps=2,
            use_diff_attn=False,
            use_state_slots=True,
            use_loop_lora=True,
            use_mtp=True,
        )
        meta = exp.build_ggml_looped_metadata(spec)
        self.assertIs(meta["lumen.use_diff_attn"], False)
        self.assertIs(meta["lumen.use_state_slots"], True)
        self.assertIs(meta["lumen.use_loop_lora"], True)
        self.assertIs(meta["lumen.use_mtp"], True)
        self.assertNotIn("lumen.diff_attn.q_proj.weight", meta["lumen.tensor_manifest"])

        parsed = exp.parse_ggml_looped_metadata(meta)
        self.assertIs(parsed["config"]["use_diff_attn"], False)
        self.assertEqual(parsed["config"]["d_model"], 18)
        self.assertEqual(parsed["config"]["diff_num_heads"], 8)
        rt = exp.validate_ggml_looped_roundtrip(meta, json.loads(json.dumps(meta)))
        self.assertTrue(rt["ok"])

        # All optional modules disabled must also round-trip cleanly.
        spec_min = exp.RetroLoopedSpec(
            num_layers=4,
            prelude_end=1,
            core_end=3,
            max_loops=2,
            d_model=18,
            lora_r=4,
            slot_count=8,
            slot_dim=8,
            slot_num_heads=2,
            diff_num_heads=8,
            mtp_steps=3,
            use_diff_attn=False,
            use_state_slots=False,
            use_loop_lora=False,
            use_mtp=False,
        )
        meta_min = exp.build_ggml_looped_metadata(spec_min)
        self.assertEqual(meta_min["lumen.lora_tensor_map"], {})
        self.assertIs(meta_min["lumen.use_loop_lora"], False)
        self.assertIs(meta_min["lumen.use_state_slots"], False)
        self.assertIs(meta_min["lumen.use_mtp"], False)
        self.assertTrue(exp.validate_ggml_looped_roundtrip(meta_min, json.loads(json.dumps(meta_min)))["ok"])

    def test_p2_max_loops_1_omits_empty_alpha_r_tensor_and_maps_buffers_and_untied_mtp(self) -> None:
        # 1. Pure spec max_loops=1: metadata key lumen.alpha_r == [0.0], empty [0] tensor omitted!
        spec_r1 = exp.RetroLoopedSpec(
            num_layers=4,
            prelude_end=1,
            core_end=3,
            max_loops=1,
            d_model=32,
            lora_r=4,
            slot_count=32,
            slot_dim=32,
            slot_num_heads=4,
            diff_num_heads=4,
            mtp_steps=2,
        )
        meta_r1 = exp.build_ggml_looped_metadata(spec_r1)
        self.assertEqual(meta_r1["lumen.alpha_r"], [0.0])
        tman_r1 = meta_r1["lumen.tensor_manifest"]
        self.assertNotIn("lumen.alpha_r", tman_r1)
        for tname, tinfo in tman_r1.items():
            self.assertTrue(all(d > 0 for d in tinfo["shape"]), f"Empty dim in {tname}: {tinfo}")
        # Persistent slot buffers mapped cleanly.
        self.assertIn("lumen.slot_xattn.proj.band_ids", tman_r1)
        self.assertEqual(tman_r1["lumen.slot_xattn.proj.band_ids"]["dtype"], "I64")
        self.assertIn("lumen.slot_xattn.proj.slot_positions", tman_r1)
        self.assertEqual(tman_r1["lumen.slot_xattn.proj.slot_positions"]["dtype"], "I64")
        self.assertTrue(exp.validate_ggml_looped_roundtrip(meta_r1, json.loads(json.dumps(meta_r1)))["ok"])

        # 2. Untied MTP tensor name mapping (shared & separate).
        self.assertEqual(
            exp._pytorch_to_gguf_tensor_name("mtp_head.shared_lm_head.weight"),
            "lumen.mtp.shared_lm_head.weight",
        )
        self.assertEqual(
            exp._pytorch_to_gguf_tensor_name("mtp_head.separate_lm_heads.0.weight"),
            "lumen.mtp.0.lm_head.weight",
        )
        self.assertEqual(
            exp._pytorch_to_gguf_tensor_name("mtp_head.separate_lm_heads.2.weight"),
            "lumen.mtp.2.lm_head.weight",
        )

        # 3. Real PyTorch checkpoint with max_loops=1 AND untied MTP head (tie_mtp_lm_head=False).
        try:
            import torch
            import torch.nn as nn
            from lumen.arch_retro_looped import RetroLoopedConfig, RetroLoopedWrapper
            from lumen.arch_state_slots import RMSNorm
        except ImportError:
            return

        class _MiniLayer(nn.Module):
            def __init__(self, d: int) -> None:
                super().__init__()
                self.lin = nn.Linear(d, d, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + 0.01 * self.lin(x)

        class _MiniBackbone(nn.Module):
            def __init__(self, vocab: int = 32, d: int = 32, n: int = 4) -> None:
                super().__init__()
                self.embed_tokens = nn.Embedding(vocab, d)
                self.layers = nn.ModuleList([_MiniLayer(d) for _ in range(n)])
                self.norm = RMSNorm(d)
                self.lm_head = nn.Linear(d, vocab, bias=False)

        cfg_pt = RetroLoopedConfig(
            num_layers=4,
            prelude_end=1,
            core_end=3,
            max_loops=1,
            d_model=32,
            lora_r=4,
            slot_count=32,
            slot_dim=32,
            slot_num_heads=4,
            diff_num_heads=4,
            mtp_steps=2,
            tie_mtp_lm_head=False,
        )
        wrapper = RetroLoopedWrapper(_MiniBackbone(), cfg_pt)
        lumen_sd = {k: v for k, v in wrapper.state_dict().items() if not k.startswith("backbone.")}
        self.assertEqual(tuple(lumen_sd["alpha_r"].shape), (0,))

        with tempfile.TemporaryDirectory() as td:
            ckpt_pt = pathlib.Path(td) / "lumen_adapters.pt"
            torch.save({"state_dict": lumen_sd, "config": dataclasses.asdict(cfg_pt)}, str(ckpt_pt))
            ckpt_info = exp.inspect_lumen_checkpoint(ckpt_pt)
            self.assertNotIn("lumen.alpha_r", ckpt_info["tensors"])
            self.assertIn("lumen.mtp.shared_lm_head.weight", ckpt_info["tensors"])
            self.assertIn("lumen.slot_xattn.proj.band_ids", ckpt_info["tensors"])
            self.assertIn("lumen.slot_xattn.proj.slot_positions", ckpt_info["tensors"])
            # Ensure zero fallback lumen.raw.* keys!
            raw_keys = [k for k in ckpt_info["tensors"] if k.startswith("lumen.raw.")]
            self.assertEqual(raw_keys, [], f"Unmapped raw keys in checkpoint: {raw_keys}")

            meta_ckpt = exp.build_ggml_looped_metadata(checkpoint_info=ckpt_info)
            self.assertEqual(meta_ckpt["lumen.alpha_r"], [0.0])
            self.assertIs(meta_ckpt["lumen.tie_mtp_lm_head"], False)
            self.assertNotIn("lumen.alpha_r", meta_ckpt["lumen.tensor_manifest"])
            self.assertIn("lumen.mtp.shared_lm_head.weight", meta_ckpt["lumen.tensor_manifest"])
            self.assertEqual(
                meta_ckpt["lumen.tensor_manifest"]["lumen.mtp.shared_lm_head.weight"]["source"],
                "checkpoint",
            )
            self.assertTrue(
                exp.validate_ggml_looped_roundtrip(meta_ckpt, json.loads(json.dumps(meta_ckpt)))["ok"]
            )


class TestGGMLPatchSpec(unittest.TestCase):
    def test_spec_documents_all_required_concepts_and_keys(self) -> None:
        self.assertTrue(PATCH_SPEC_MD.is_file(), f"Missing {PATCH_SPEC_MD}")
        text = PATCH_SPEC_MD.read_text(encoding="utf-8")
        required_tokens = (
            "lumen.prelude_end",
            "lumen.core_end",
            "lumen.max_loops",
            "lumen.slot_count",
            "lumen.mtp_steps",
            "lumen.alpha_r",
            "lumen.step_embeddings",
            "lumen.lora_tensor_map",
            "lumen.tensor_manifest",
            "lumen.inject_norm.weight",
            "lumen.loop_lora.lora_a",
            "lumen.loop_lora.lora_b",
            "lumen.slot_xattn.proj.band_embed.weight",
            "lumen.slot_xattn.proj.band_ids",
            "lumen.slot_xattn.proj.slot_positions",
            "lumen.diff_attn.lambda_q1",
            "lumen.halt.norm.weight",
            "lumen.mtp.{k}.{norm,fc1,fc2,out_norm}.weight",
            "lumen.mtp.shared_lm_head.weight",
            "lumen.use_diff_attn",
            "lumen.use_state_slots",
            "lumen.use_loop_lora",
            "lumen.use_mtp",
            "(layer, loop_iter)",
            "Input-Injection Gate",
            "RMSNorm",
            "AdaptiveHaltingGate",
            "token_halting_probs",
            "Zero halting state rewind",
            "World-State Slot",
            "llama_decode",
            "MTP-4",
            "llama_lumen_set_world_slots",
        )
        for tok in required_tokens:
            self.assertIn(tok, text, f"Missing {tok!r} in GGML_LOOPED_PATCH_SPEC.md")


class TestOVH2LumenRunner(unittest.TestCase):
    def test_strict_lf_line_endings(self) -> None:
        self.assertTrue(RUNNER_SH.is_file(), f"Missing {RUNNER_SH}")
        raw = RUNNER_SH.read_bytes()
        self.assertNotIn(b"\r", raw, "colab/run_ovh2_lumen.sh MUST use strict LF line endings")
        self.assertTrue(raw.startswith(b"#!/usr/bin/env bash\n"))

    def test_bash_syntax_or_structural_check(self) -> None:
        checked_with_bash = False
        wsl = shutil.which("wsl")
        if wsl is not None:
            rel = "m2x/colab/run_ovh2_lumen.sh"
            win_path = str(RUNNER_SH).replace("\\", "/")
            if len(win_path) >= 3 and win_path[1] == ":":
                drive = win_path[0].lower()
                wsl_path = f"/mnt/{drive}{win_path[2:]}"
            else:
                wsl_path = rel
            try:
                proc = subprocess.run(
                    [wsl, "-e", "bash", "-n", wsl_path],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if proc.returncode == 0:
                    checked_with_bash = True
                elif "not found" not in (proc.stderr or "").lower():
                    self.fail(f"bash -n failed ({proc.returncode}): {proc.stderr or proc.stdout}")
            except (subprocess.TimeoutExpired, OSError):
                checked_with_bash = False

        if not checked_with_bash:
            # Strict structural fallback check when WSL is unavailable/slow.
            text = RUNNER_SH.read_text(encoding="utf-8")
            self.assertIn("set -euo pipefail", text)
            lines = text.splitlines()
            if_count = sum(1 for ln in lines if re.match(r"^\s*(if|elif)\b", ln) and not re.match(r"^\s*elif\b", ln))
            fi_count = sum(1 for ln in lines if re.match(r"^\s*fi\b", ln))
            self.assertEqual(if_count, fi_count, f"Unbalanced if/fi: {if_count} vs {fi_count}")
            case_count = sum(1 for ln in lines if re.match(r"^\s*case\b", ln))
            esac_count = sum(1 for ln in lines if re.match(r"^\s*esac\b", ln))
            self.assertEqual(case_count, esac_count, f"Unbalanced case/esac: {case_count} vs {esac_count}")
            # Heredoc terminator balance check.
            heredocs = re.findall(r"<<'([A-Z0-9_]+)'", text)
            for tag in heredocs:
                self.assertRegex(text, rf"(?m)^{re.escape(tag)}$", f"Unclosed heredoc {tag}")
            print("[note] WSL bash -n unavailable or timed out (>10s); structural shell check PASSED.")

    def test_runner_contracts_and_retired_v3(self) -> None:
        text = RUNNER_SH.read_text(encoding="utf-8")
        code_lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
        code = "\n".join(code_lines)

        # bench_omega_v3 MUST be retired (never executed in code lines).
        self.assertNotIn("bench_omega_v3", code, "run_ovh2_lumen.sh must not invoke bench_omega_v3")
        self.assertNotIn("run_omega_v3_sim.py", text, "run_ovh2_lumen.sh must retire run_omega_v3_sim.py")

        # Primary gate is DiamondBench v1.
        self.assertIn("diamondbench_v1/run_diamondbench_v1.py", code)
        self.assertIn("--witness", code)
        self.assertIn('DIAMOND_REPS_FAST="${DIAMOND_REPS_FAST:-1}"', code)
        self.assertIn('DIAMOND_REPS_FINAL="${DIAMOND_REPS_FINAL:-3}"', code)
        self.assertIn("frontier_board/build_frontier_board.py", code)

        # L40S 46GB OOM-proof safeguards + S3 + sentinels + 3 phases.
        required_snippets = (
            "PYTORCH_CUDA_ALLOC_CONF=\"expandable_segments:True\"",
            "FULL_GC=\"${FULL_GC:-1}\"",
            "RL_TOK_BUDGET=\"${RL_TOK_BUDGET:-2048}\"",
            "RL_BS=\"${RL_BS:-6}\"",
            "stop_llama_and_wait",
            "1500",
            "LUMEN_PHASE",
            "1|2|3|all",
            "m2x-omega-v9-3",
            "lumen_ovh2",
            "stage0_bootstrap",
            "stage0_gates",
            "stage1_phase1_ttc",
            "stage2_phase2_v11_rl",
            "stage3_phase3_upcycle",
            "lumen_export.py",
            "DONE_LUMEN",
        )
        for snip in required_snippets:
            self.assertIn(snip, code, f"Missing required runner element: {snip!r}")

    def test_optional_decontam_69_compatibility(self) -> None:
        try:
            from lumen import decontam_69  # type: ignore[attr-defined]
        except Exception:
            return  # S4 module may not be present yet during parallel build.
        manifest = exp.build_export_manifest(
            "ggml_looped",
            model_name="m2x_lumen_upcycled",
            source_model="models/upcycled_hf",
            retro_config=_DummyRetroLoopedConfig(),
            created_at_utc="2026-12-27T12:00:00Z",
        )
        # Strip 64-hex-char SHA-256 digests so random hex digit substrings do not collide with seed regexes.
        sanitized = re.sub(r'"[0-9a-f]{64}"', '"<sha256>"', json.dumps(manifest))
        res = decontam_69.find_leaks(sanitized)
        self.assertTrue(res["ok"], f"Unexpected decontam_69 leak in manifest: {res}")


if __name__ == "__main__":
    unittest.main()
