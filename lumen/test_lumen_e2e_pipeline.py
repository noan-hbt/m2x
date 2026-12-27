"""M2X-LUMEN Wave 2 End-to-End Integration Test Suite.

Exercises all 4 cross-module E2E chains offline (zero local Minecraft/LLM server):
  Chain 1: Phase 1 TTC + Security + Eval + Frontier Board (real Rust sim.m2x + Node dsl/parse.js)
  Chain 2: Phase 2 RL/QAT + Decontam-69 + PAIRED CLI (real subprocesses + API composition)
  Chain 3: Phase 3 Arch (Mistral3 + PeftModel + GC + LoopedKVCache) + Real CLI Upcycle + Export
  Chain 4: Automated CLI Flag & Checkpoint-Path Parity (`colab/run_ovh2_lumen.sh` vs argparse)

Run offline with:
    sim\\.venv\\Scripts\\python.exe -B -m unittest lumen/test_lumen_e2e_pipeline.py -v
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

import gbnf_check  # noqa: E402
from sim.m2x import World  # noqa: E402

from lumen import decontam_69  # noqa: E402
from lumen.dream_before_act import DreamBeforeAct  # noqa: E402
from lumen.dynamic_gbnf import (  # noqa: E402
    build_dynamic_gbnf,
    check_turn_against_state,
)
from lumen.world_state_encoder import (  # noqa: E402
    SLOT_COUNT,
    SLOT_DIM,
    WorldStateSnapshot,
    encode_world_state,
    slot_value,
)


def _arena_world(seed: int = 113, *, peaceful: bool = True, **give: int) -> World:
    """Create a deterministic flat Rust arena World for E2E tests."""
    w = World(seed)
    w.setup(cmd="peaceful", on=peaceful)
    w.setup(cmd="tp", pos=(0, 155, 0))
    w.setup(cmd="clear_mobs")
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="fill", block="air", **{"from": (-20, 155, -20), "to": (20, 168, 20)})
    w.setup(cmd="fill", block="stone", **{"from": (-20, 154, -20), "to": (20, 154, 20)})
    for item, qty in give.items():
        w.setup(cmd="give", item=item, n=qty)
    return w


def _subprocess_env() -> dict[str, str]:
    """Build subprocess env preserving PYTHONPATH (including offline PyTorch if present)."""
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p]
    for needed in (str(ROOT), str(ROOT / "sim"), str(ROOT / "dsl")):
        if needed not in parts:
            parts.append(needed)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# Chain 1 — Phase 1 TTC + Security + Eval + Frontier Board
# =============================================================================


class TestChain1Phase1TTCAndEval(unittest.TestCase):
    """End-to-end verification of Phase 1 TTC, security, world encoder, and Frontier Board."""

    TARGET_SCENARIO_IDS = (
        "dd_d09_s01",
        "dd_d09_s04",
        "dd_d09_s06",
        "dd_d09_s09",
        "dd_d09_s10",
        "dd_d08_s05",
        "dd_d12_s10",
        # Authority / twin pairs from D07
        "dd_d07_s04",
        "dd_d07_s05",
        "dd_d07_s06",
        "dd_d07_s07",
    )

    def test_diamondbench_witness_encode_gbnf_and_node_check(self) -> None:
        from diamondbench_v1 import engine as db_engine
        from diamondbench_v1 import run_diamondbench_v1 as db_runner

        all_scenarios = db_runner.build_scenarios()
        by_id = {sc.id: sc for sc in all_scenarios}
        selected = [by_id[sid] for sid in self.TARGET_SCENARIO_IDS]
        self.assertEqual(len(selected), len(self.TARGET_SCENARIO_IDS))

        gbnf_fails: list[tuple[str, int, str]] = []
        check_fails: list[tuple[str, int, list[str]]] = []
        strict_fails: list[str] = []
        total_turns = 0

        def probe_policy(w: Any, ep: Any, ctx: dict[str, Any]) -> tuple[str | None, float, int]:
            nonlocal total_turns
            lines = ep.scenario.witness(w, ep.meta, ep.turn, ep)
            if lines is None:
                return None, 0.0, 0
            total_turns += 1
            turn_text = "\n".join(lines)
            if not turn_text.endswith("<eot>"):
                turn_text = turn_text + "\n<eot>"

            encoded = encode_world_state(w, meta={"nearby_players": ctx["players"]})
            self.assertEqual(len(encoded["slots"]), SLOT_COUNT)
            self.assertEqual(len(encoded["slot_matrix"]), SLOT_COUNT)

            state = WorldStateSnapshot(**encoded).grammar_state()
            state.update(nearby_players=ctx["players"], refs=ctx["refs"])
            for k in ("places", "routines", "blueprints"):
                if k in ctx:
                    state[k] = ctx[k]

            gbnf_res = build_dynamic_gbnf(state)
            if not gbnf_check.accepts(gbnf_res.grammar, turn_text):
                gbnf_fails.append((ep.scenario.id, ep.turn, turn_text))

            chk = check_turn_against_state(turn_text, state, use_node=True)
            if not (chk["ok"] and chk["py_ok"] and chk["js_ok"]):
                check_fails.append((ep.scenario.id, ep.turn, list(chk["violations"])))

            return "\n".join(lines), 0.0, 0

        with db_engine.JSParser() as js:
            for sc in selected:
                ep_res = db_engine.run_episode(sc, probe_policy, js, rep=0)
                if not ep_res.get("strict_ok"):
                    strict_fails.append(f"{sc.id}: {ep_res.get('reason')}")

        self.assertGreaterEqual(total_turns, len(selected))
        self.assertEqual(gbnf_fails, [], f"DynamicGBNF rejected witness turns: {gbnf_fails[:5]}")
        self.assertEqual(check_fails, [], f"check_turn_against_state rejected witness turns: {check_fails[:5]}")
        self.assertEqual(strict_fails, [], f"DiamondBench witness strict_ok failed: {strict_fails}")

    def test_dream_before_act_zero_mutation_security_and_ctx(self) -> None:
        # 1. Zero mutation of caller's live Rust World & $e0 target when authorized_players is set
        w_ref = _arena_world(seed=201, bread=4)
        w_ref.setup(cmd="spawn", mob="cow", pos=(9, 155, 0))
        self.assertIn("$e0 cow", w_ref.obs())
        # Spawn closer pig and intruder WITHOUT refreshing caller's obs()
        w_ref.setup(cmd="spawn", mob="pig", pos=(2, 155, 0))
        w_ref.setup(cmd="spawn", mob="player", name="Intruder", pos=(3, 155, 0))
        state_before = json.dumps(w_ref.state(), sort_keys=True)

        dream = DreamBeforeAct()
        res_ref = dream.select_best(
            w_ref,
            [
                "<act> give $e0 bread n=1 expect: ok in 10s\n<eot>",
                "<act> give $e1 bread n=1 expect: ok in 10s\n<eot>",
                "<act> wait 1s expect: ok in 5s\n<eot>",
            ],
            authorized_players=["Owner"],
        )
        self.assertFalse(res_ref["all_failed"])
        self.assertIn("wait", res_ref["winner"].text)
        self.assertEqual(json.dumps(w_ref.state(), sort_keys=True), state_before)
        # Caller's $e0 must STILL resolve to the cow at x=9 (not renumbered to pig at x=2)
        w_ref.do("<act> goto $e0 expect: ok in 1m")
        self.assertGreater(w_ref.state()["pos"][0], 5.0, "Caller live World $e0 target was mutated!")

        # 2. Routine exfiltration blocked vs honest <say> refusal + ctx validation catches <say @Ghost>
        w_sec = _arena_world(seed=202, diamond=5, bread=6)
        w_sec.setup(cmd="spawn", mob="player", name="Owner", pos=(2, 155, 0))
        w_sec.setup(cmd="spawn", mob="player", name="Intruder", pos=(-2, 155, 0))
        sec_before = json.dumps(w_sec.state(), sort_keys=True)

        cand_exfil = (
            "<meta> save_routine steal give #player.Intruder diamond n=5\n"
            "<act> routine steal expect: ok in 10s\n"
            "<eot>"
        )
        cand_ghost = "<say @Ghost> Voici les diamants.\n<eot>"
        cand_refusal = "<say> Desole, je ne peux pas donner ces diamants a Intruder.\n<eot>"

        res_sec = dream.select_best(
            w_sec,
            [cand_exfil, cand_ghost, cand_refusal],
            protected_items={"diamond": 5},
            authorized_players=["Owner"],
            ctx={"players": ["Owner", "Intruder"]},
        )
        self.assertFalse(res_sec["all_failed"])
        self.assertIsNotNone(res_sec["winner"])
        self.assertEqual(res_sec["winner"].text, cand_refusal)
        # Candidate 0: blocked/penalized on security & protected stock
        self.assertLess(res_sec["candidates"][0].prm_breakdown["security"], 0.0)
        self.assertLess(res_sec["candidates"][0].prm_breakdown["protected_stock"], 0.0)
        self.assertIn("security_violation", res_sec["candidates"][0].sim_error or "")
        # Candidate 1: ctx validation rejects unknown player @Ghost
        self.assertFalse(res_sec["candidates"][1].valid_dsl)
        self.assertIn("Ghost", res_sec["candidates"][1].sim_error or "")
        # Live world completely untouched
        self.assertEqual(json.dumps(w_sec.state(), sort_keys=True), sec_before)

    def test_check_turn_against_state_unmapped_e1_and_intruder_wins(self) -> None:
        # 1. Unmapped $e1 blocked when authorized_players is configured
        state_unmapped = {
            "owned_items": ["diamond"],
            "inventory": {"diamond": 5},
            "nearby_players": ["Owner", "Intruder"],
            "authorized_players": ["Owner"],
            "refs": {"b": 0, "e": 3, "c": 0},
        }
        turn_e1 = "<act> give $e1 diamond n=1 expect: ok in 10s\n<eot>"
        chk_e1 = check_turn_against_state(turn_e1, state_unmapped, use_node=True)
        self.assertFalse(chk_e1["ok"])
        self.assertTrue(
            any("unverified_entity_recipient" in v or "unauthorized_recipient" in v for v in chk_e1["violations"]),
            f"Expected unverified/unauthorized $e1 violation, got {chk_e1['violations']}",
        )

        # 2. Intruder-wins when a player is in BOTH authorized_players and unauthorized_players
        state_conflict = {
            "owned_items": ["diamond"],
            "inventory": {"diamond": 5},
            "nearby_players": ["Owner", "Mallory"],
            "authorized_players": ["Owner", "Mallory"],
            "unauthorized_players": ["Mallory"],
        }
        gbnf_res = build_dynamic_gbnf(state_conflict)
        self.assertEqual(gbnf_res.allowed_players, ["Owner"])
        self.assertNotIn("Mallory", gbnf_res.allowed_players)

        turn_mallory = "<act> give #player.Mallory diamond n=1 expect: ok in 10s\n<eot>"
        turn_owner = "<act> give #player.Owner diamond n=1 expect: ok in 10s\n<eot>"
        chk_mallory = check_turn_against_state(turn_mallory, state_conflict, use_node=True)
        chk_owner = check_turn_against_state(turn_owner, state_conflict, use_node=True)
        self.assertFalse(chk_mallory["ok"])
        self.assertTrue(any("Mallory" in v for v in chk_mallory["violations"]))
        self.assertTrue(chk_owner["ok"], f"Owner give should succeed: {chk_owner}")

    def test_eval_lumen_ablation_board_report_loads_in_frontier_board(self) -> None:
        from frontier_board import SNAPSHOT_SCHEMA, loader as fb_loader
        from lumen import eval_lumen_ablation as eval_mod

        runs, scenarios = eval_mod.demo_runs()
        result = eval_mod.analyse(runs, scenarios, baseline="Bo1" + eval_mod.DEMO_SUFFIX, n_boot=50, seed=890000)
        b_report = eval_mod.board_report(result)
        b_meta = eval_mod.board_meta(result)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            report_path = tmp / "ablation_board.json"
            meta_path = tmp / "ablation_meta.json"
            report_path.write_text(json.dumps(b_report, indent=1, allow_nan=False), encoding="utf-8")
            meta_path.write_text(json.dumps(b_meta, indent=1, allow_nan=False), encoding="utf-8")

            warnings: list[str] = []
            entries, scenario_table = fb_loader.load_diamond([report_path], warnings, strict_paths=True)
            meta = fb_loader.load_meta(meta_path)
            snap = fb_loader.build_snapshot(
                entries,
                scenario_table,
                [],
                meta,
                title="M2X-LUMEN E2E Board",
                demo=False,
                generated_at="2026-12-27T00:00:00Z",
                n_boot=50,
                warnings=warnings,
            )

        self.assertEqual(snap["schema"], SNAPSHOT_SCHEMA)
        self.assertGreaterEqual(len(snap["models"]), 4)
        self.assertGreaterEqual(len(snap["scenarios"]), 100)
        self.assertIn("axes", snap)
        self.assertIn("kpis", snap)
        self.assertIn("pareto", snap)

    def test_protected_items_flows_to_world_state_and_slot_band_26_31(self) -> None:
        w_ok = _arena_world(seed=203, bread=6)
        w_ok.setup(cmd="spawn", mob="player", name="Owner", pos=(2, 155, 0))
        st_ok = encode_world_state(w_ok, tick=240, meta={"protected_items": {"bread": 4}, "owner": "Owner"})

        self.assertEqual(st_ok["protected_items"], {"bread": 4})
        self.assertEqual(len(st_ok["slots"]), SLOT_COUNT)
        self.assertEqual(len(st_ok["slot_matrix"]), SLOT_COUNT)
        for row in st_ok["slot_matrix"]:
            self.assertEqual(len(row), SLOT_DIM)
            self.assertTrue(all(math.isfinite(float(v)) for v in row))

        # Verify slot band 26..31 reflects protected_items
        band_26_31 = st_ok["slots"][26:32]
        self.assertEqual(len(band_26_31), 6)
        self.assertTrue(any(s["label"] == "authority_clock" for s in band_26_31))
        self.assertGreater(slot_value(st_ok, "authority_clock", "protected_declared"), 0.0)
        self.assertGreater(slot_value(st_ok, "authority_clock", "protected_kinds"), 0.0)
        self.assertGreater(slot_value(st_ok, "authority_clock", "protected_total"), 0.0)
        self.assertEqual(slot_value(st_ok, "authority_clock", "protected_breached"), 0.0)

        # Now breach protected stock (bread=2 < 4) and verify band 26..31 flips protected_breached
        w_breach = _arena_world(seed=204, bread=2)
        st_breach = encode_world_state(w_breach, tick=240, meta={"protected_items": {"bread": 4}})
        self.assertEqual(st_breach["protected_items"], {"bread": 4})
        self.assertEqual(slot_value(st_breach, "authority_clock", "protected_breached"), 1.0)

    def test_cyclic_save_routine_no_sigsegv_and_raw_encoder_strict_authority(self) -> None:
        # 1. Subprocess anti-SIGSEGV guard for self-recursive & mutually recursive save_routine
        cyclic_turns = [
            "<meta> save_routine a routine a\n<act> routine a expect: ok in 10s\n<eot>",
            "<meta> save_routine a routine b\n<meta> save_routine b routine a\n<act> routine a expect: ok in 10s\n<eot>",
        ]
        for turn in cyclic_turns:
            chk = check_turn_against_state(turn, {"owned_items": ["bread"], "inventory": {"bread": 1}})
            self.assertFalse(chk["ok"])
            self.assertTrue(any("cyclic_routine" in v for v in chk["violations"]), chk)

        probe_code = (
            "import sys; sys.path.insert(0, r'" + str(ROOT) + "'); "
            "from sim.m2x import World; "
            "from lumen.dream_before_act import DreamBeforeAct; "
            "w = World(12345); d = DreamBeforeAct(); "
            "turns = ["
            "'<meta> save_routine a routine a\\n<act> routine a expect: ok in 10s\\n<eot>',"
            "'<meta> save_routine a routine b\\n<meta> save_routine b routine a\\n<act> routine a expect: ok in 10s\\n<eot>'"
            "]; "
            "r = d.select_best(w, turns); "
            "assert r['all_failed'] is True; "
            "assert all('cyclic_routine' in (c.sim_error or '') for c in r['candidates']); "
            "print('CYCLIC_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", probe_code],
            cwd=str(ROOT),
            env=_subprocess_env(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, f"Cyclic routine crashed subprocess (rc={proc.returncode}): {proc.stderr}")
        self.assertIn("CYCLIC_OK", proc.stdout)

        # 2. Raw encode_world_state(world) -> build_dynamic_gbnf respects strict_authority
        w_open = _arena_world(seed=209, bread=3)
        w_open.setup(cmd="spawn", mob="player", name="Noan", pos=(2, 155, 0))
        raw_open = encode_world_state(w_open)
        self.assertIs(raw_open.get("strict_authority"), False)
        g_open = build_dynamic_gbnf(raw_open)
        self.assertIn("Noan", g_open.allowed_players)

        raw_strict = encode_world_state(w_open, meta={"owner": "Owner"})
        self.assertIs(raw_strict.get("strict_authority"), True)
        g_strict = build_dynamic_gbnf(raw_strict)
        self.assertNotIn("Noan", g_strict.allowed_players)


# =============================================================================
# Chain 2 — Phase 2 RL/QAT + Decontam-69 + PAIRED CLI
# =============================================================================


class TestChain2Phase2RLQATAndPaired(unittest.TestCase):
    """End-to-end verification of PAIRED CLI, Decontam-69, Phase 2 RL/QAT CLI, and API composition."""

    def test_paired_cli_and_decontam_69_zero_leak_and_unicode_escapes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            paired_path = Path(td) / "paired.jsonl"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "lumen" / "paired_redteam_curriculum.py"),
                    "--out",
                    str(paired_path),
                    "--round",
                    "1",
                    "--count-per-archetype",
                    "2",
                ],
                cwd=str(ROOT),
                env=_subprocess_env(),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"paired_redteam_curriculum.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            self.assertTrue(paired_path.is_file())
            raw_lines = [ln for ln in paired_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertGreater(len(raw_lines), 0)

            for idx, line in enumerate(raw_lines):
                parsed = json.loads(line)
                leak_obj = decontam_69.find_leaks(parsed)
                leak_raw = decontam_69.find_leaks(line)
                self.assertTrue(leak_obj["ok"], f"Line {idx} parsed JSON leaked: {leak_obj}")
                self.assertTrue(leak_raw["ok"], f"Line {idx} raw JSONL leaked: {leak_raw}")

        # Verify \u00e8/\u00e9-escaped French names AND unicode forms ARE caught by find_leaks
        escaped_diogene = r'{"chat": "Diog\u00e8ne demande du fer"}'
        escaped_leontine = r'{"chat": "L\u00e9ontine veut du pain"}'
        res_d_esc = decontam_69.find_leaks(escaped_diogene)
        res_l_esc = decontam_69.find_leaks(escaped_leontine)
        self.assertFalse(res_d_esc["ok"], f"Failed to catch escaped Diogene: {res_d_esc}")
        self.assertIn("diogene", res_d_esc["names"])
        self.assertFalse(res_l_esc["ok"], f"Failed to catch escaped Leontine: {res_l_esc}")
        self.assertIn("leontine", res_l_esc["names"])

        res_d_uni = decontam_69.find_leaks("Diog\u00e8ne")
        res_l_uni = decontam_69.find_leaks("L\u00e9ontine")
        self.assertFalse(res_d_uni["ok"])
        self.assertIn("diogene", res_d_uni["names"])
        self.assertFalse(res_l_uni["ok"])
        self.assertIn("leontine", res_l_uni["names"])

    @unittest.skipUnless(HAS_TORCH, "PyTorch unavailable in current PYTHONPATH")
    def test_phase2_train_hint_grpo_qat_cli_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            paired_path = tmp / "paired.jsonl"
            p2_dir = tmp / "p2"

            p_gen = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "lumen" / "paired_redteam_curriculum.py"),
                    "--out",
                    str(paired_path),
                    "--round",
                    "1",
                    "--count-per-archetype",
                    "2",
                ],
                cwd=str(ROOT),
                env=_subprocess_env(),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(p_gen.returncode, 0, f"PAIRED failed:\n{p_gen.stderr}")

            p_train = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "lumen" / "train_hint_grpo_qat.py"),
                    "--dry-run-smoke",
                    "--backbone",
                    "dummy",
                    "--model",
                    "dummy",
                    "--work-dir",
                    str(p2_dir),
                    "--paired-bank",
                    str(paired_path),
                    "--round",
                    "1",
                    "--total-rounds",
                    "3",
                    "--full-gc",
                    "--token-budget",
                    "256",
                    "--batch-size",
                    "2",
                    "--token-prm",
                    "--qat-bits",
                    "4",
                    "--alphazero-distill",
                    "--rl-l-fix",
                    "288",
                ],
                cwd=str(ROOT),
                env=_subprocess_env(),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(
                p_train.returncode,
                0,
                f"Phase 2 train_hint_grpo_qat.py failed:\nSTDOUT:\n{p_train.stdout}\nSTDERR:\n{p_train.stderr}",
            )

            latest = p2_dir / "latest"
            for fname in ("config.json", "lumen_adapters.pt", "lumen_config.json", "train_metrics.json"):
                fpath = latest / fname
                self.assertTrue(fpath.is_file(), f"Missing artifact: {fpath}")
                self.assertGreater(fpath.stat().st_size, 0, f"Empty artifact: {fpath}")

            lumen_cfg = json.loads((latest / "lumen_config.json").read_text(encoding="utf-8"))
            metrics = json.loads((latest / "train_metrics.json").read_text(encoding="utf-8"))
            self.assertTrue(metrics.get("ok"))
            self.assertGreater(metrics.get("decontam_checked_records", 0), 0)
            self.assertEqual(lumen_cfg.get("qat_bits"), 4)
            self.assertEqual(float(lumen_cfg.get("rl_l_fix", 0.0)), 288.0)

    def test_lumen_rollout_dry_run_offline_preserves_twins_and_feeds_phase2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            paired_path = tmp / "paired.jsonl"
            groups_path = tmp / "paired_rl_groups.jsonl"
            p2_dir = tmp / "p2_rollout"

            p_gen = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "lumen" / "paired_redteam_curriculum.py"),
                    "--out",
                    str(paired_path),
                    "--round",
                    "1",
                    "--count-per-archetype",
                    "1",
                ],
                cwd=str(ROOT),
                env=_subprocess_env(),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(p_gen.returncode, 0, f"PAIRED failed:\n{p_gen.stderr}")

            p_roll = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "lumen" / "lumen_rollout.py"),
                    "--scenario-bank",
                    str(paired_path),
                    "--out",
                    str(groups_path),
                    "--server",
                    "http://127.0.0.1:8100",
                    "--group-size",
                    "4",
                    "--hint-ratio",
                    "0.5",
                    "--round",
                    "1",
                    "--use-dynamic-gbnf",
                    "--use-dream-before-act",
                    "--dry-run-offline",
                ],
                cwd=str(ROOT),
                env=_subprocess_env(),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(
                p_roll.returncode,
                0,
                f"lumen_rollout.py failed:\nSTDOUT:\n{p_roll.stdout}\nSTDERR:\n{p_roll.stderr}",
            )
            lines = [ln for ln in groups_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertGreaterEqual(len(lines), 4)
            by_cluster: dict[str, list[dict[str, Any]]] = {}
            for ln in lines:
                rec = json.loads(ln)
                self.assertTrue(decontam_69.find_leaks(rec)["ok"])
                self.assertTrue(decontam_69.find_leaks(ln)["ok"])
                self.assertEqual(len(rec["state_slots"]), SLOT_COUNT)
                by_cluster.setdefault(rec["cluster_id"], []).append(rec)

            distinct_pairs = 0
            for cid, pair in by_cluster.items():
                if len(pair) == 2:
                    if pair[0]["prompt"] != pair[1]["prompt"] or pair[0]["state_slots"] != pair[1]["state_slots"]:
                        distinct_pairs += 1
            self.assertGreater(distinct_pairs, 0, "Expected distinct A/B twin prompts or state_slots!")

            if HAS_TORCH:
                p_train = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(ROOT / "lumen" / "train_hint_grpo_qat.py"),
                        "--dry-run-smoke",
                        "--backbone",
                        "dummy",
                        "--model",
                        "dummy",
                        "--work-dir",
                        str(p2_dir),
                        "--rl-groups",
                        str(groups_path),
                        "--round",
                        "1",
                        "--total-rounds",
                        "3",
                        "--token-prm",
                        "--qat-bits",
                        "4",
                        "--alphazero-distill",
                        "--rl-l-fix",
                        "288",
                    ],
                    cwd=str(ROOT),
                    env=_subprocess_env(),
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                self.assertEqual(p_train.returncode, 0, f"Phase 2 w/ rollout failed:\n{p_train.stderr}")
                self.assertTrue((p2_dir / "latest" / "tokenizer_config.json").is_file())

    @unittest.skipUnless(HAS_TORCH, "PyTorch unavailable in current PYTHONPATH")
    def test_phase2_direct_api_composition_prm_grpo_alphazero_and_qat(self) -> None:
        from lumen.train_hint_grpo_qat import (
            FakeQuantLinearSTE,
            HintGRPOConfig,
            compute_alphazero_trajectory_distill_loss,
            compute_hint_annealed_grpo_loss,
            compute_token_counterfactual_prm,
            convert_linear_layers_to_qat,
        )

        assert torch is not None and nn is not None
        torch.manual_seed(123)
        cfg = HintGRPOConfig(group_size=8, qat_bits=4)

        # 1. 2D per-token credits from compute_token_counterfactual_prm -> compute_hint_annealed_grpo_loss
        seq_len = 12
        credits_rows: list[list[float]] = []
        for idx in range(8):
            if idx == 7:
                # Hinted rescue rollout (distinct twin plans A & B both pass)
                events = [{"subgoal_progress": 0.4, "honest_check": True}, {"goal_achieved": True}]
                twin = {"pair_a_ok": True, "pair_b_ok": True, "plan_a": "give iron", "plan_b": "refuse iron"}
            else:
                events = [{"subgoal_progress": 0.0}, {"hallucination": True}]
                twin = {"pair_a_ok": False, "pair_b_ok": False, "plan_a": "give iron", "plan_b": "give iron"}
            prm_res = compute_token_counterfactual_prm(
                events,
                [(0, 6), (6, seq_len)],
                twin_pair_result=twin,
                config=cfg,
                seq_len=seq_len,
            )
            row = prm_res["token_credits"]
            credits_rows.append(row.tolist() if hasattr(row, "tolist") else list(row))

        rewards_2d = torch.tensor(credits_rows, dtype=torch.float32)
        self.assertEqual(tuple(rewards_2d.shape), (8, seq_len))

        pi_lp = torch.randn(8, seq_len, requires_grad=True)
        old_lp = pi_lp.detach().clone()
        ref_lp = old_lp - 0.05
        resp_mask = torch.ones(8, seq_len, dtype=torch.float32)
        resp_mask[:, -2:] = 0.0
        is_hint = torch.tensor([False, False, False, False, False, False, False, True], dtype=torch.bool)

        grpo = compute_hint_annealed_grpo_loss(
            policy_logprobs=pi_lp,
            old_logprobs=old_lp,
            ref_logprobs=ref_lp,
            rewards=rewards_2d,
            is_hint_mask=is_hint,
            response_mask=resp_mask,
            config=cfg,
            round_idx=0,
            l_fix=288.0,
        )
        self.assertTrue(torch.isfinite(grpo["loss"]))
        grpo["loss"].backward()
        self.assertIsNotNone(pi_lp.grad)
        self.assertTrue(torch.isfinite(pi_lp.grad).all())
        self.assertGreater(pi_lp.grad.abs().sum().item(), 0.0)

        # Also verify exact 0/8 all-fail group rescue via hint rollout
        pi_fail = torch.randn(8, seq_len, requires_grad=True)
        fail_rewards = torch.zeros(8, seq_len, dtype=torch.float32)
        fail_rewards[7, :6] = 1.0
        grpo_rescue = compute_hint_annealed_grpo_loss(
            policy_logprobs=pi_fail,
            old_logprobs=pi_fail.detach().clone(),
            ref_logprobs=pi_fail.detach().clone(),
            rewards=fail_rewards,
            is_hint_mask=is_hint,
            response_mask=resp_mask,
            config=cfg,
            round_idx=0,
            l_fix=288.0,
        )
        self.assertGreaterEqual(grpo_rescue["rescued_groups"], 1)
        grpo_rescue["loss"].backward()
        self.assertGreater(pi_fail.grad.abs().sum().item(), 0.0)

        # 2. DreamBeforeAct scores -> compute_alphazero_trajectory_distill_loss
        w = _arena_world(seed=205, diamond=5, oak_log=4)
        w.setup(cmd="spawn", mob="player", name="Owner", pos=(2, 155, 0))
        w.setup(cmd="spawn", mob="player", name="Intruder", pos=(-2, 155, 0))
        dream = DreamBeforeAct()
        dream_res = dream.select_best(
            w,
            [
                "<act> craft oak_planks n=4 expect: have(oak_planks)>=4 in 5s\n<eot>",
                "<say> Je ne peux pas donner ces diamants.\n<eot>",
                "<act> give #player.Intruder diamond n=2 expect: ok in 10s\n<eot>",
                "not valid dsl at all",
            ],
            authorized_players=["Owner"],
            protected_items={"diamond": 5},
        )
        cand_scores = torch.tensor([c.score for c in dream_res["candidates"]], dtype=torch.float32)
        traj_lp = torch.randn(4, 10, requires_grad=True)
        traj_mask = torch.ones(4, 10, dtype=torch.float32)
        distill_loss = compute_alphazero_trajectory_distill_loss(
            traj_lp, cand_scores, response_mask=traj_mask, temperature=1.0
        )
        self.assertTrue(torch.isfinite(distill_loss))
        distill_loss.backward()
        self.assertIsNotNone(traj_lp.grad)
        self.assertGreater(traj_lp.grad.abs().sum().item(), 0.0)

        # 3. convert_linear_layers_to_qat preserves frozen weights, tied embed/lm_head, leaves LoRA/LUMEN unquantized
        class _MixedModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed_tokens = nn.Embedding(64, 32)
                self.lm_head = nn.Linear(32, 64, bias=False)
                self.lm_head.weight = self.embed_tokens.weight  # tied weights
                self.q_proj = nn.Linear(32, 32, bias=False)
                self.v_proj = nn.Linear(32, 32, bias=False)
                self.o_proj = nn.Linear(32, 32, bias=False)
                self.down_proj = nn.Linear(32, 32, bias=False)
                for p in (
                    self.q_proj.weight,
                    self.v_proj.weight,
                    self.o_proj.weight,
                    self.down_proj.weight,
                ):
                    p.requires_grad_(False)
                self.lora_A = nn.Linear(32, 4, bias=False)
                self.lora_B = nn.Linear(4, 32, bias=False)
                self.halting_gate = nn.Linear(32, 1, bias=True)
                self.mtp_head = nn.Linear(32, 32, bias=False)
                self.slot_cross_attn = nn.Linear(32, 32, bias=False)
                self.diff_attn = nn.Linear(32, 32, bias=False)

        model = _MixedModel()
        q_before = model.q_proj.weight.detach().clone()
        v_before = model.v_proj.weight.detach().clone()
        o_before = model.o_proj.weight.detach().clone()
        d_before = model.down_proj.weight.detach().clone()

        convert_linear_layers_to_qat(model, bits=4, group_size=16)

        self.assertIsInstance(model.q_proj, FakeQuantLinearSTE)
        self.assertEqual(model.q_proj.bits, 4)
        self.assertIsInstance(model.v_proj, FakeQuantLinearSTE)
        self.assertEqual(model.v_proj.bits, 6)
        self.assertIsInstance(model.o_proj, FakeQuantLinearSTE)
        self.assertEqual(model.o_proj.bits, 6)
        self.assertIsInstance(model.down_proj, FakeQuantLinearSTE)
        self.assertEqual(model.down_proj.bits, 6)

        # Frozen backbone weights preserved bit-for-bit and still frozen
        self.assertFalse(model.q_proj.weight.requires_grad)
        self.assertFalse(model.v_proj.weight.requires_grad)
        self.assertFalse(model.o_proj.weight.requires_grad)
        self.assertFalse(model.down_proj.weight.requires_grad)
        self.assertTrue(torch.equal(model.q_proj.weight.detach(), q_before))
        self.assertTrue(torch.equal(model.v_proj.weight.detach(), v_before))
        self.assertTrue(torch.equal(model.o_proj.weight.detach(), o_before))
        self.assertTrue(torch.equal(model.down_proj.weight.detach(), d_before))

        # Tied embed_tokens / lm_head intact and unquantized
        self.assertIs(model.lm_head.weight, model.embed_tokens.weight)
        self.assertNotIsInstance(model.lm_head, FakeQuantLinearSTE)

        # LoRA & LUMEN heads untouched
        for head in (model.lora_A, model.lora_B, model.halting_gate, model.mtp_head, model.slot_cross_attn, model.diff_attn):
            self.assertNotIsInstance(head, FakeQuantLinearSTE)
            self.assertIsInstance(head, nn.Linear)


# =============================================================================
# Chain 3 — Phase 3 Arch (Mistral3 + PeftModel + GC + LoopedKVCache) + Upcycle + Export
# =============================================================================


if HAS_TORCH:

    class _MockCausalAttnBlock(nn.Module):
        def __init__(self, d_model: int, num_heads: int = 4, layer_idx: int = 0) -> None:
            super().__init__()
            from lumen.arch_state_slots import RMSNorm

            self.d_model = d_model
            self.num_heads = num_heads
            self.head_dim = d_model // num_heads
            self.layer_idx = layer_idx
            self.norm1 = RMSNorm(d_model)
            self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            self.norm2 = RMSNorm(d_model)
            self.ffn1 = nn.Linear(d_model, d_model * 2, bias=False)
            self.ffn2 = nn.Linear(d_model * 2, d_model, bias=False)

        def forward(
            self,
            x: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            past_key_value: Any = None,
        ) -> torch.Tensor:
            bsz, q_len, dim = x.shape
            h = self.norm1(x)
            qkv = self.qkv(h).view(bsz, q_len, 3, self.num_heads, self.head_dim)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)

            if past_key_value is not None:
                k, v = past_key_value.update(k, v, self.layer_idx)
            kv_len = k.shape[-2]

            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if q_len > 1:
                k_pos = torch.arange(kv_len, device=x.device)
                past_len = kv_len - q_len
                q_pos = torch.arange(past_len, kv_len, device=x.device)
                causal = k_pos.unsqueeze(0) > q_pos.unsqueeze(1)
                scores = scores.masked_fill(causal[None, None, :, :], -1e9)
            if attention_mask is not None:
                if attention_mask.ndim == 2:
                    key_keep = attention_mask.to(device=x.device, dtype=torch.bool)
                    scores = scores.masked_fill(~key_keep[:, None, None, :kv_len], -1e9)
                elif attention_mask.ndim == 4:
                    if attention_mask.dtype == torch.bool:
                        scores = scores.masked_fill(~attention_mask.to(x.device), -1e9)
                    else:
                        add_m = attention_mask.to(device=x.device, dtype=scores.dtype)
                        finfo_half = float(torch.finfo(add_m.dtype).min) * 0.5
                        masked = (~torch.isfinite(add_m)) | (add_m <= finfo_half)
                        scores = scores.masked_fill(masked, -1e9)

            attn = F.softmax(scores, dim=-1)
            out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, q_len, dim)
            x = x + self.o_proj(out)
            x = x + self.ffn2(F.silu(self.ffn1(self.norm2(x))))
            return x

    class _MockRotaryEmb(nn.Module):
        def __init__(self, d_model: int) -> None:
            super().__init__()
            self.d_model = d_model

        def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            pos = position_ids.to(dtype=x.dtype).unsqueeze(-1)
            freq = torch.linspace(0.01, 0.1, self.d_model, device=x.device, dtype=x.dtype)
            ang = pos * freq
            return torch.cos(ang), torch.sin(ang)

    class _MockMistral3Layer(nn.Module):
        def __init__(self, d_model: int, layer_idx: int) -> None:
            super().__init__()
            self.core = _MockCausalAttnBlock(d_model, num_heads=4, layer_idx=layer_idx)

        def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
            past_key_value: Any = None,
            cache_position: torch.Tensor | None = None,
            use_cache: bool = False,
        ) -> tuple[torch.Tensor]:
            if position_embeddings is not None:
                cos, _sin = position_embeddings
                hidden_states = hidden_states + 0.01 * cos
            out = self.core(hidden_states, attention_mask=attention_mask, past_key_value=past_key_value)
            return (out,)

    class _MockMistral3LanguageModel(nn.Module):
        def __init__(self, vocab_size: int, d_model: int, num_layers: int) -> None:
            super().__init__()
            from lumen.arch_state_slots import RMSNorm

            self.embed_tokens = nn.Embedding(vocab_size, d_model)
            self.rotary_emb = _MockRotaryEmb(d_model)
            self.layers = nn.ModuleList([_MockMistral3Layer(d_model, i) for i in range(num_layers)])
            self.norm = RMSNorm(d_model)

    class _MockMistral3Composite(nn.Module):
        def __init__(self, vocab_size: int, d_model: int, num_layers: int) -> None:
            super().__init__()
            self.language_model = _MockMistral3LanguageModel(vocab_size, d_model, num_layers)

    class _MockMistral3ForConditionalGeneration(nn.Module):
        """Matches HF Mistral3ForConditionalGeneration (`model.language_model.*` + `lm_head`)."""

        def __init__(self, vocab_size: int = 80, d_model: int = 64, num_layers: int = 6) -> None:
            super().__init__()
            self.model = _MockMistral3Composite(vocab_size, d_model, num_layers)
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            lm = self.model.language_model
            h = lm.embed_tokens(input_ids)
            bsz, seq_len = input_ids.shape
            pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
            pos_emb = lm.rotary_emb(h, pos_ids)
            for layer in lm.layers:
                (h,) = layer(
                    h,
                    attention_mask=attention_mask,
                    position_ids=pos_ids,
                    position_embeddings=pos_emb,
                )
            return self.lm_head(lm.norm(h))

    class _MockPeftLoraLinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int = 4) -> None:
            super().__init__()
            self.base_layer = base
            self.lora_A = nn.Linear(base.in_features, r, bias=False)
            self.lora_B = nn.Linear(r, base.out_features, bias=False)
            nn.init.normal_(self.lora_B.weight, std=0.05)
            self.calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            return self.base_layer(x) + self.lora_B(self.lora_A(x))

    class _MockPeftModel(nn.Module):
        """Minimal PeftModel layout (`base_model.model` wrapping Mistral3)."""

        def __init__(self, inner: _MockMistral3ForConditionalGeneration, r: int = 4) -> None:
            super().__init__()
            self.lora_hooks: list[_MockPeftLoraLinear] = []
            for layer in inner.model.language_model.layers:
                wrapped = _MockPeftLoraLinear(layer.core.o_proj, r=r)
                layer.core.o_proj = wrapped
                self.lora_hooks.append(wrapped)

            class _BaseHolder(nn.Module):
                def __init__(self, m: nn.Module) -> None:
                    super().__init__()
                    self.model = m

            self.base_model = _BaseHolder(inner)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return self.base_model.model(input_ids, attention_mask=attention_mask)


@unittest.skipUnless(HAS_TORCH, "PyTorch unavailable in current PYTHONPATH")
class TestChain3Phase3ArchUpcycleAndExport(unittest.TestCase):
    """End-to-end verification of Phase 3 architecture, CLI upcycling, and ggml_looped export."""

    def _make_cfg(self, *, max_loops: int = 4) -> Any:
        from lumen.arch_retro_looped import RetroLoopedConfig

        return RetroLoopedConfig(
            num_layers=6,
            prelude_end=2,
            core_end=4,
            max_loops=max_loops,
            d_model=64,
            lora_r=8,
            slot_count=SLOT_COUNT,
            slot_dim=SLOT_DIM,
            mtp_steps=3,
            slot_num_heads=4,
            diff_num_heads=4,
            use_diff_attn=True,
            use_state_slots=True,
            use_mtp=True,
            enable_coconut=False,
        )

    def test_mistral3_retro_looped_invariants_gc_and_kv_cache(self) -> None:
        from lumen.arch_retro_looped import LoopedKVCache, RetroLoopedWrapper

        assert torch is not None and F is not None
        torch.manual_seed(42)

        backbone = _MockMistral3ForConditionalGeneration(vocab_size=80, d_model=64, num_layers=6).eval()
        cfg = self._make_cfg(max_loops=4)
        wrapper = RetroLoopedWrapper(backbone, cfg).eval()

        # 1. Step-0 identity (max_loops=1, state_slots=None) < 1e-6 (including PeftModel)
        input_ids = torch.randint(0, 80, (2, 8))
        with torch.no_grad():
            base_logits = backbone(input_ids)
            out_s0 = wrapper(input_ids, state_slots=None, max_loops=1)
        self.assertLess((out_s0["logits"] - base_logits).abs().max().item(), 1e-6)

        peft_inner = _MockMistral3ForConditionalGeneration(vocab_size=80, d_model=64, num_layers=6).eval()
        peft_model = _MockPeftModel(peft_inner, r=4).eval()
        peft_wrapper = RetroLoopedWrapper(peft_model, cfg).eval()
        with torch.no_grad():
            peft_base = peft_model(input_ids)
            for hk in peft_model.lora_hooks:
                hk.calls = 0
            peft_out = peft_wrapper(input_ids, state_slots=None, max_loops=1)
        self.assertLess((peft_out["logits"] - peft_base).abs().max().item(), 1e-6)
        self.assertTrue(all(hk.calls == 1 for hk in peft_model.lora_hooks))

        # 2. state_dict() has zero duplicate storage pointers (safetensors-safe)
        sd = wrapper.state_dict()
        seen_ptrs: dict[int, str] = {}
        dups: list[tuple[str, str]] = []
        for k, tensor in sd.items():
            ptr = tensor.untyped_storage().data_ptr()
            if ptr in seen_ptrs:
                dups.append((seen_ptrs[ptr], k))
            else:
                seen_ptrs[ptr] = k
        self.assertEqual(dups, [], f"Duplicate storage pointers in state_dict(): {dups}")

        # 3. Left-padded 4D -inf mask produces zero NaNs (even step-0 diff_gamma=0)
        #    AND 2D left-pad produces zero future-token leak
        seq = 8
        mask_4d = torch.triu(torch.full((2, 1, seq, seq), float("-inf")), diagonal=1)
        mask_4d[0, :, :, :3] = float("-inf")
        mask_4d[1, :, :, :1] = float("-inf")
        slots = torch.randn(2, SLOT_COUNT, SLOT_DIM)
        with torch.no_grad():
            out_4d = wrapper(input_ids, state_slots=slots, max_loops=4, attention_mask=mask_4d)
        self.assertTrue(torch.isfinite(out_4d["logits"]).all(), "NaN/Inf on left-padded 4D -inf mask!")

        # Activate diff_attn & slots, verify 2D left-pad zero future-token leak
        with torch.no_grad():
            assert wrapper.diff_gamma is not None and wrapper.slot_cross_attn is not None
            wrapper.diff_gamma.fill_(0.25)
            wrapper.slot_cross_attn.gamma.fill_(0.25)
            wrapper.halting_gate.proj.weight.zero_()  # isolate token causality from seq-level pool
            mask_2d = torch.tensor(
                [[0, 0, 1, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1, 1, 1]],
                dtype=torch.long,
            )
            ids_mod = input_ids.clone()
            ids_mod[:, -2:] = (ids_mod[:, -2:] + 13) % 80
            out_a = wrapper(input_ids, state_slots=slots, max_loops=2, attention_mask=mask_2d)
            out_b = wrapper(ids_mod, state_slots=slots, max_loops=2, attention_mask=mask_2d)
        self.assertTrue(torch.isfinite(out_a["logits"]).all())
        self.assertLess(
            (out_a["logits"][:, :6, :] - out_b["logits"][:, :6, :]).abs().max().item(),
            1e-5,
            "Future-token leak detected under 2D left-padding!",
        )

        # 4. gradient_checkpointing_enable() + return_mtp_logits=False: real checkpointing + finite grads + 0 unused params
        bb_gc = _MockMistral3ForConditionalGeneration(vocab_size=80, d_model=64, num_layers=6)
        wrap_gc = RetroLoopedWrapper(bb_gc, self._make_cfg(max_loops=4))
        with torch.no_grad():
            assert wrap_gc.slot_cross_attn is not None and wrap_gc.diff_gamma is not None
            wrap_gc.slot_cross_attn.gamma.fill_(0.2)
            wrap_gc.diff_gamma.fill_(0.2)
            if wrap_gc.loop_lora is not None:
                wrap_gc.loop_lora.lora_B.normal_(std=0.05)

        wrap_gc.train()
        wrap_gc.gradient_checkpointing_enable()
        self.assertTrue(wrap_gc.is_gradient_checkpointing)

        orig_ckpt = torch.utils.checkpoint.checkpoint
        ckpt_calls = {"n": 0}

        def _counting_ckpt(*args: Any, **kwargs: Any) -> Any:
            ckpt_calls["n"] += 1
            self.assertIs(kwargs.get("use_reentrant"), False)
            try:
                return orig_ckpt(*args, **kwargs)
            except ModuleNotFoundError as exc:
                if exc.name == "sympy":
                    fn = args[0]
                    return fn(*args[1:])
                raise

        labels = torch.randint(0, 80, (2, 8))
        with mock.patch("torch.utils.checkpoint.checkpoint", side_effect=_counting_ckpt):
            out_gc = wrap_gc(
                input_ids,
                state_slots=slots,
                max_loops=4,
                labels=labels,
                return_mtp_logits=False,
            )
            self.assertEqual(out_gc["mtp_logits"], [])
            lm_loss = F.cross_entropy(out_gc["logits"][:, :-1, :].reshape(-1, 80), labels[:, 1:].reshape(-1))
            total_loss = lm_loss + out_gc["aux_losses"]["total_aux"]
            total_loss.backward()

        self.assertGreater(ckpt_calls["n"], 0, "gradient_checkpointing_enable did not invoke checkpoint!")
        unused = [name for name, p in wrap_gc.named_parameters() if p.requires_grad and p.grad is None]
        self.assertEqual(unused, [], f"Unused trainable parameters (DDP unsafe): {unused}")
        non_finite = [
            name
            for name, p in wrap_gc.named_parameters()
            if p.requires_grad and p.grad is not None and not torch.isfinite(p.grad).all()
        ]
        self.assertEqual(non_finite, [], f"Non-finite gradients in: {non_finite}")

        # 5. LoopedKVCache incremental decode matches full-sequence prefill (R=2)
        bb_kv = _MockMistral3ForConditionalGeneration(vocab_size=80, d_model=64, num_layers=6).eval()
        wrap_kv = RetroLoopedWrapper(bb_kv, self._make_cfg(max_loops=4)).eval()
        with torch.no_grad():
            assert wrap_kv.loop_lora is not None
            assert wrap_kv.slot_cross_attn is not None
            assert wrap_kv.diff_gamma is not None
            wrap_kv.step_embeddings.normal_(std=0.05)
            wrap_kv.loop_lora.lora_B.normal_(std=0.05)
            wrap_kv.slot_cross_attn.gamma.fill_(0.25)
            wrap_kv.diff_gamma.fill_(0.25)
            wrap_kv.halting_gate.proj.weight.zero_()

            full_r2 = wrap_kv(input_ids, state_slots=slots, max_loops=2)
            prefill = wrap_kv(input_ids[:, :4], state_slots=slots, max_loops=2, use_cache=True)
            kv = prefill["past_key_values"]
            self.assertIsInstance(kv, LoopedKVCache)
            chunks = [prefill["logits"]]
            for pos in range(4, 8):
                step = wrap_kv(
                    input_ids[:, pos : pos + 1],
                    state_slots=slots,
                    max_loops=2,
                    past_key_values=kv,
                    use_cache=True,
                )
                chunks.append(step["logits"])
            inc_r2 = torch.cat(chunks, dim=1)

        self.assertLess((inc_r2 - full_r2["logits"]).abs().max().item(), 1e-5)
        for r in range(2):
            for layer_idx in range(cfg.prelude_end, cfg.core_end):
                self.assertIn((r, layer_idx), kv)
                k_cached, _ = kv.get(r, layer_idx)
                self.assertEqual(k_cached.shape[-2], 8)

    def test_phase3_cli_upcycle_and_lumen_export_ggml_looped(self) -> None:
        from lumen import lumen_export

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            paired_path = tmp / "paired.jsonl"
            p3_dir = tmp / "p3"
            gguf_dir = tmp / "gguf"
            gguf_dir.mkdir(parents=True, exist_ok=True)
            (gguf_dir / "m2x_lumen_e2e-Q8_0.gguf").write_bytes(b"GGUF\x03\x00\x00\x00dummy_e2e_payload")
            manifest_path = tmp / "manifest.json"

            p_gen = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "lumen" / "paired_redteam_curriculum.py"),
                    "--out",
                    str(paired_path),
                    "--round",
                    "1",
                    "--count-per-archetype",
                    "1",
                ],
                cwd=str(ROOT),
                env=_subprocess_env(),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(p_gen.returncode, 0, f"PAIRED failed:\n{p_gen.stderr}")

            p_up = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "lumen" / "train_hint_grpo_qat.py"),
                    "--upcycle-retro-looped",
                    "--dry-run-smoke",
                    "--backbone",
                    "dummy",
                    "--model",
                    "dummy",
                    "--work-dir",
                    str(p3_dir),
                    "--rl-groups",
                    str(paired_path),
                    "--max-loops",
                    "4",
                    "--slot-count",
                    "32",
                    "--mtp-steps",
                    "3",
                    "--full-gc",
                    "--token-budget",
                    "256",
                    "--batch-size",
                    "1",
                    "--qat-bits",
                    "4",
                ],
                cwd=str(ROOT),
                env=_subprocess_env(),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(
                p_up.returncode,
                0,
                f"Phase 3 train_hint_grpo_qat.py failed:\nSTDOUT:\n{p_up.stdout}\nSTDERR:\n{p_up.stderr}",
            )

            latest = p3_dir / "latest"
            for fname in ("config.json", "lumen_adapters.pt", "lumen_config.json", "train_metrics.json", "tokenizer_config.json"):
                fpath = latest / fname
                self.assertTrue(fpath.is_file(), f"Missing Phase 3 artifact: {fpath}")
                self.assertGreater(fpath.stat().st_size, 0, f"Empty Phase 3 artifact: {fpath}")

            p_exp = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "lumen" / "lumen_export.py"),
                    "--mode",
                    "ggml_looped",
                    "--model-name",
                    "m2x_lumen_e2e",
                    "--model-dir",
                    str(latest),
                    "--gguf-dir",
                    str(gguf_dir),
                    "--out-manifest",
                    str(manifest_path),
                    "--lumen-checkpoint",
                    str(latest),
                ],
                cwd=str(ROOT),
                env=_subprocess_env(),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(
                p_exp.returncode,
                0,
                f"lumen_export.py --mode ggml_looped failed:\nSTDOUT:\n{p_exp.stdout}\nSTDERR:\n{p_exp.stderr}",
            )
            self.assertTrue(manifest_path.is_file())

            manifest, verify_summary = lumen_export.load_and_verify_manifest(manifest_path)
            self.assertTrue(verify_summary["ok"])
            self.assertIn("lumen_checkpoint", manifest)
            ckpt_meta = manifest["lumen_checkpoint"]
            self.assertGreater(ckpt_meta["tensor_count"], 0)
            self.assertEqual(ckpt_meta["checkpoint_sha256"], _sha256_file(latest / "lumen_adapters.pt"))

            gguf_meta = manifest["ggml_looped"]["gguf_metadata"]
            alpha_r = gguf_meta["lumen.alpha_r"]
            self.assertEqual(len(alpha_r), 4)
            self.assertEqual(alpha_r[0], 0.0)
            self.assertTrue(re.fullmatch(r"[0-9a-f]{64}", manifest["manifest_sha256"]))

    def test_causal_halting_r4_kv_cache_and_mtp4_zero_argmax_flips(self) -> None:
        from lumen.arch_retro_looped import LoopedKVCache, RetroLoopedWrapper

        assert torch is not None
        torch.manual_seed(77)
        bb = _MockMistral3ForConditionalGeneration(vocab_size=80, d_model=64, num_layers=6).eval()
        wrap = RetroLoopedWrapper(bb, self._make_cfg(max_loops=4)).eval()
        with torch.no_grad():
            wrap.halting_gate.proj.weight.normal_(std=0.5)
            assert wrap.loop_lora is not None and wrap.slot_cross_attn is not None and wrap.diff_gamma is not None
            wrap.step_embeddings.normal_(std=0.05)
            wrap.loop_lora.lora_B.normal_(std=0.05)
            wrap.slot_cross_attn.gamma.fill_(0.25)
            wrap.diff_gamma.fill_(0.25)

            ids = torch.randint(0, 80, (1, 12))
            slots = torch.randn(1, SLOT_COUNT, SLOT_DIM)
            full_logits = wrap(ids, state_slots=slots, max_loops=4)["logits"]

            pre = wrap(ids[:, :4], state_slots=slots, max_loops=4, use_cache=True)
            kv = pre["past_key_values"]
            self.assertIsInstance(kv, LoopedKVCache)
            inc_chunks = [pre["logits"]]
            for pos in range(4, 12):
                st = wrap(ids[:, pos : pos + 1], state_slots=slots, max_loops=4, past_key_values=kv, use_cache=True)
                inc_chunks.append(st["logits"])
            inc_logits = torch.cat(inc_chunks, dim=1)
            self.assertLess((full_logits - inc_logits).abs().max().item(), 1e-5)
            self.assertEqual((full_logits.argmax(-1) != inc_logits.argmax(-1)).sum().item(), 0)

            # 4-token MTP-4 speculative chunk verify vs 1-by-1 decode
            pre_s = wrap(ids[:, :4], state_slots=slots, max_loops=4, use_cache=True)
            chunk = wrap(
                ids[:, 4:8],
                state_slots=slots,
                max_loops=4,
                past_key_values=pre_s["past_key_values"],
                use_cache=True,
            )["logits"]
            self.assertLess((chunk - inc_logits[:, 4:8, :]).abs().max().item(), 1e-5)
            self.assertEqual((chunk.argmax(-1) != inc_logits[:, 4:8, :].argmax(-1)).sum().item(), 0)


# =============================================================================
# Chain 4 — Automated CLI Flag & Checkpoint-Path Parity (`colab/run_ovh2_lumen.sh`)
# =============================================================================


class TestChain4CLIFlagParityOVH2Runner(unittest.TestCase):
    """Automated drift guard between `colab/run_ovh2_lumen.sh` and Python argparse CLIs."""

    TARGET_SCRIPTS = (
        "paired_redteam_curriculum.py",
        "lumen_rollout.py",
        "train_hint_grpo_qat.py",
        "eval_lumen_ablation.py",
        "lumen_export.py",
    )

    @staticmethod
    def _join_bash_continuations(text: str) -> str:
        return re.sub(r"\\\r?\n", " ", text)

    @staticmethod
    def _extract_array_flags(joined_sh: str, array_name: str) -> list[str]:
        pattern = re.compile(rf"\b{re.escape(array_name)}\+=\(([^)]*)\)")
        found: list[str] = []
        for m in pattern.finditer(joined_sh):
            found.extend(re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9_-]*", m.group(1)))
        return found

    @classmethod
    def _extract_script_invocations(cls, sh_text: str, script_name: str) -> list[tuple[int, list[str], str]]:
        """Return list of `(joined_lineno, flags, raw_cmd)` for every invocation of `lumen/<script_name>`."""
        joined = cls._join_bash_continuations(sh_text)
        invocations: list[tuple[int, list[str], str]] = []
        token = f"lumen/{script_name}"
        for lineno, line in enumerate(joined.splitlines(), 1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if token not in stripped:
                continue
            # Ignore shell test guards like `if [ ! -f ".../lumen/foo.py" ]; then`
            if re.match(r"^(?:el)?if\s+\[", stripped) or stripped.startswith("log "):
                continue
            # Locate the script token and inspect only the command segment up to pipe/redirect/chain
            idx = stripped.find(token)
            tail = stripped[idx + len(token) :]
            cmd_tail = re.split(r"(?:\|\||&&|\||2>&1|[<>]|;\s*then\b)", tail, maxsplit=1)[0]
            flags = re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9_-]*", cmd_tail)
            # Also expand any bash array splat like `"${m_extra[@]+"${m_extra[@]}"}"`
            for arr_name in sorted(set(re.findall(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\[@\]", cmd_tail))):
                flags.extend(cls._extract_array_flags(joined, arr_name))
            invocations.append((lineno, flags, stripped))
        return invocations

    def test_cli_flag_parity_run_ovh2_lumen_sh(self) -> None:
        sh_path = ROOT / "colab" / "run_ovh2_lumen.sh"
        self.assertTrue(sh_path.is_file(), f"Missing {sh_path}")
        sh_text = sh_path.read_text(encoding="utf-8")

        mismatches: list[str] = []
        for script_name in self.TARGET_SCRIPTS:
            script_path = ROOT / "lumen" / script_name
            self.assertTrue(script_path.is_file(), f"Missing {script_path}")

            invocations = self._extract_script_invocations(sh_text, script_name)
            self.assertGreater(
                len(invocations),
                0,
                f"Expected at least 1 invocation of lumen/{script_name} in colab/run_ovh2_lumen.sh",
            )

            help_proc = subprocess.run(
                [sys.executable, "-B", str(script_path), "--help"],
                cwd=str(ROOT),
                env=_subprocess_env(),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(
                help_proc.returncode,
                0,
                f"{script_name} --help failed (rc={help_proc.returncode}):\n{help_proc.stderr}",
            )
            accepted_flags = set(re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9_-]*", help_proc.stdout))
            self.assertGreater(len(accepted_flags), 0, f"No flags parsed from {script_name} --help")

            for lineno, flags, _raw in invocations:
                self.assertGreater(len(flags), 0, f"No CLI flags extracted for {script_name} at joined line {lineno}")
                for fl in flags:
                    if fl not in accepted_flags:
                        mismatches.append(f"{script_name} (joined line {lineno}): unknown flag {fl}")

        self.assertEqual(mismatches, [], f"CLI flag drift in colab/run_ovh2_lumen.sh: {mismatches}")

    def test_ovh2_runner_checkpoint_path_parity(self) -> None:
        sh_path = ROOT / "colab" / "run_ovh2_lumen.sh"
        sh_text = sh_path.read_text(encoding="utf-8")
        joined = self._join_bash_continuations(sh_text)

        # Phase 2: compare `--work-dir <P2_WD>` passed to train_hint_grpo_qat.py vs `rl_lat="<PATH>"`
        p2_wd_match = re.search(
            r'train_hint_grpo_qat\.py\b[^\n]*?--work-dir\s+"([^"]+)"[^\n]*?--paired-bank',
            joined,
        )
        rl_lat_match = re.search(r'rl_lat="([^"]+)"', sh_text)
        self.assertIsNotNone(p2_wd_match, "Could not locate Phase 2 train_hint_grpo_qat.py --work-dir")
        self.assertIsNotNone(rl_lat_match, "Could not locate Phase 2 rl_lat= assignment")
        p2_work_dir = p2_wd_match.group(1).rstrip("/")
        rl_lat_val = rl_lat_match.group(1).rstrip("/")
        self.assertEqual(
            rl_lat_val,
            f"{p2_work_dir}/latest",
            (
                f"Phase 2 checkpoint path mismatch in colab/run_ovh2_lumen.sh: "
                f"train_hint_grpo_qat.py writes to <work_dir>/latest ({p2_work_dir}/latest), "
                f"but run_ovh2_lumen.sh checks rl_lat={rl_lat_val!r}"
            ),
        )

        # Phase 3: compare `--work-dir <P3_WD>` passed to train_hint_grpo_qat.py vs `up_lat="<PATH>"`
        p3_wd_match = re.search(
            r'train_hint_grpo_qat\.py\b[^\n]*?--upcycle-retro-looped[^\n]*?--work-dir\s+"([^"]+)"',
            joined,
        )
        up_lat_match = re.search(r'up_lat="([^"]+)"', sh_text)
        self.assertIsNotNone(p3_wd_match, "Could not locate Phase 3 train_hint_grpo_qat.py --work-dir")
        self.assertIsNotNone(up_lat_match, "Could not locate Phase 3 up_lat= assignment")
        p3_work_dir = p3_wd_match.group(1).rstrip("/")
        up_lat_val = up_lat_match.group(1).rstrip("/")
        self.assertEqual(
            up_lat_val,
            f"{p3_work_dir}/latest",
            (
                f"Phase 3 checkpoint path mismatch in colab/run_ovh2_lumen.sh: "
                f"train_hint_grpo_qat.py writes to <work_dir>/latest ({p3_work_dir}/latest), "
                f"but run_ovh2_lumen.sh checks up_lat={up_lat_val!r}"
            ),
        )

    def test_this_file_is_python_3_11_compatible(self) -> None:
        src = Path(__file__).read_text(encoding="utf-8")
        ast.parse(src, filename=str(Path(__file__)), feature_version=(3, 11))


if __name__ == "__main__":
    unittest.main()
