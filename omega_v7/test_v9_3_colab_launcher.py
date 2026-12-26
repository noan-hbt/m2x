#!/usr/bin/env python3
"""Unit & bundle verification tests for M2X OMEGA v9.3 Colab Ultra launcher."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from colab import launch_omega_v9_3_colab as lc  # noqa: E402

RUNNER_SH = ROOT / "colab" / "run_colab_omega_v9_3_ultra.sh"


class TestV93ColabLauncher(unittest.TestCase):
    def test_runner_lf_endings_and_bash_syntax(self) -> None:
        self.assertTrue(RUNNER_SH.is_file(), f"Missing {RUNNER_SH}")
        raw = RUNNER_SH.read_bytes()
        self.assertNotIn(b"\r\n", raw, "run_colab_omega_v9_3_ultra.sh MUST use LF endings")
        bash_bin = next(
            (str(p) for p in (
                Path(r"C:\Program Files\Git\bin\bash.exe"),
                Path("/bin/bash"),
                Path("/usr/bin/bash"),
            ) if p.is_file()),
            shutil.which("bash"),
        )
        self.assertIsNotNone(bash_bin)
        cp = subprocess.run([str(bash_bin), "-n", str(RUNNER_SH)], capture_output=True, text=True)
        self.assertEqual(cp.returncode, 0, f"bash -n failed:\n{cp.stdout}\n{cp.stderr}")

    def test_runner_cli_flags_and_contracts(self) -> None:
        text = RUNNER_SH.read_text(encoding="utf-8")
        # 1. bench_omega_v4 uses --out (NOT --out-json / --out-md!)
        for ln in text.splitlines():
            if "run_omega_v4_sim.py" in ln:
                self.assertNotIn("--out-json", ln)
                self.assertNotIn("--out-md", ln)
        self.assertIn("--out \"${WORK_DIR}/v4_witness.json\"", text)
        # 2. Must invoke DDP via `-m torch.distributed.run`, never bare `torchrun`, never `-u` to it
        self.assertIn('-m torch.distributed.run --standalone', text)
        self.assertNotIn("torch.distributed.run -u", text)
        self.assertNotIn('"${TORCHRUN}"', text)
        # 3. Required v9.3 flags & persistence contracts
        for must in (
            "sim/data/mc.json",
            "/content/drive/MyDrive/M2X/omega_v9_3",
            "v9_2_replay_balancer.py",
            "--loss-balance ema_loss",
            "--neftune-alpha",
            "--sft-curriculum",
            "--sft-kl-beta",
            "--dpo-loss orpo",
            "--orpo-lambda",
            "--rl-snap-every",
            "--rl-kl-pid",
            "--rl-turn-prm-weight",
            '--chunks "${IMAT_CHUNKS}"',
            "Q4_K_M_sens_Q6K",
            "DONE_OMEGA_V9_3",
        ):
            self.assertIn(must, text, f"Missing required contract {must!r} in runner script")
        self.assertIn('IMAT_CHUNKS="${IMAT_CHUNKS:-512}"', text)

    def test_launcher_gpu_order_keepalive_and_cli(self) -> None:
        self.assertEqual(lc.GPU_TIERS, (("H100", ()), ("A100", ("--high-mem",))))
        self.assertEqual(lc.REQUIRED_TAR_MEMBER, "sim/data/mc.json")
        ka = lc.make_keepalive_script()
        self.assertIn("runtime.unassign()", ka)
        self.assertIn("tmux", ka)
        for flag in ("--check-auth", "--bundle-only", "--launch", "--status", "--pull"):
            self.assertIn(flag, lc.build_parser().format_help())

    def test_bundle_only_includes_mc_json_and_excludes_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bp = Path(td) / "test_v9_3_bundle.tar.gz"
            rc = lc.main(["--bundle-only", "--bundle-path", str(bp)])
            self.assertEqual(rc, 0)
            self.assertTrue(bp.is_file())
            with tarfile.open(bp, "r:gz") as tf:
                names = set(tf.getnames())
            self.assertIn("sim/data/mc.json", names)
            self.assertIn("colab/run_colab_omega_v9_3_ultra.sh", names)
            self.assertIn("omega_v7/v9_2_replay_balancer.py", names)
            for secret in ("ovh_s3_creds.json", "runs/ovh_s3_creds.json", ".ovh.conf"):
                self.assertNotIn(secret, names)
            self.assertFalse(any(n.endswith(".gguf") for n in names))
            self.assertFalse(any(n.endswith(".safetensors") for n in names))
            self.assertFalse(any(n.startswith("models/") for n in names))


if __name__ == "__main__":
    unittest.main(verbosity=2)
