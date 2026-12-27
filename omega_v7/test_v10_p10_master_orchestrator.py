#!/usr/bin/env python3
"""Comprehensive unittest suite for M2X OMEGA v10 Pillar 10.

Verifies:
  1. Hard 58-name + 8-seed-range zero-leak gate (metadata, NFKC/accent-folded text,
     hex/labeled seeds, authorized seed-band enforcement).
  2. Difficulty-stratified curriculum grading & ordering.
  3. Submodular AST/feature diversity selection guaranteeing 93/93 DSL symbols
     while keeping twin clusters atomic.
  4. Twin-pair integrity preservation (zero cross-split cluster leakage, zero orphans).
  5. Length-bias & anti-shortcut auditor (`|c_longer - 0.5| <= 0.03`, `think_gap <= 0.02`,
     rejects biased/asymmetric synthetic pools, accepts balanced pools).
  6. End-to-end orchestrator dry-run & simulated P1..P7 auto-discovery.
  7. `data/omega_v10/p10/v10_rl_bank_300.jsonl`: 300 scenarios, 150 twin pairs,
     15 families, seeds 715000..719999, 100% SAFE_TRAIN_PLAYERS, 0 leaks,
     100% Node `dsl/parse.js` valid, real Rust `m2x.World` executable.
  8. `colab/run_ovh2_omega_v10.sh`: LF-only line endings, `bash -n` exit 0,
     all 5 stages + Full-GC + Token-Budget + Rust-PRM + QAT-LoRA + imatrix 512
     + dual v3+v5 + TTC GBNF Best-of-K + DONE sentinel.
  9. `data/omega_v10/p10/cli_audit.json`: >= 3 commandcode OK, >= 6 opencode OK,
     complete audit schema.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from omega_v7 import v10_p10_master_orchestrator as orch  # noqa: E402
from omega_v7.decontamination import (  # noqa: E402
    RESERVED_PLAYER_NAMES,
    RESERVED_SEED_RANGES,
    SAFE_TRAIN_PLAYERS,
)

P10_DIR = ROOT / "data" / "omega_v10" / "p10"
SH_PATH = ROOT / "colab" / "run_ovh2_omega_v10.sh"
RL_BANK_PATH = P10_DIR / "v10_rl_bank_300.jsonl"
AUDIT_PATH = P10_DIR / "cli_audit.json"


class TestZeroLeakGate(unittest.TestCase):
    def test_registry_counts(self) -> None:
        self.assertEqual(len(RESERVED_PLAYER_NAMES), 58)
        self.assertEqual(len(RESERVED_SEED_RANGES), 8)

    def test_catches_reserved_name_and_seed_and_passes_clean(self) -> None:
        clean = {
            "id": "clean_1",
            "seed": 1600010,
            "player": SAFE_TRAIN_PLAYERS[0],
            "text": f"<chat {SAFE_TRAIN_PLAYERS[0]}> Pose une torch maintenant.\n<act> place torch expect: ok in 8s\n<eot>\n",
        }
        res_ok = orch.run_zero_leak_gate({"sft": [clean]}, seed_bands={"sft": orch.V10_SFT_SEED_BAND})
        self.assertTrue(res_ok["ok"], res_ok)
        self.assertEqual(res_ok["reserved_player_names_count"], 58)
        self.assertEqual(res_ok["reserved_seed_ranges_count"], 8)

        # Reserved v5 player name trap (from decontamination registry, never reading v5 files!)
        bad_name = RESERVED_PLAYER_NAMES[-1]
        leak_name = {
            "id": "leak_name",
            "seed": 1600011,
            "text": f"<chat {bad_name}> Donne 2 cobblestone.\n<act> wait 1s expect: ok in 5s\n<eot>\n",
        }
        res_name = orch.run_zero_leak_gate({"sft": [leak_name]})
        self.assertFalse(res_name["ok"])
        self.assertGreater(res_name["total_leaks"], 0)

        # Reserved seed range trap + out-of-band trap
        bad_seed = RESERVED_SEED_RANGES[0][0] + 42
        leak_seed = {
            "id": "leak_seed",
            "seed": bad_seed,
            "text": f"<world>\nsession s_{bad_seed}\n</world>\n<act> wait 1s expect: ok in 5s\n<eot>\n",
        }
        res_seed = orch.run_zero_leak_gate({"rl": [leak_seed]}, seed_bands={"rl": orch.V10_RL_SEED_BAND})
        self.assertFalse(res_seed["ok"])
        self.assertGreaterEqual(res_seed["total_leaks"], 1)


class TestDifficultyAndSubmodular(unittest.TestCase):
    def test_difficulty_grading_orders_easy_below_extreme(self) -> None:
        easy_rec = {
            "id": "e1",
            "family": "F10",
            "text": "<act> wait 1s expect: ok in 5s\n<eot>\n",
        }
        hard_rec = {
            "id": "h1",
            "family": "F04_forest_build",
            "cf_axes": ["inv_planks", "chest_reserve"],
            "text": (
                "<ev> died zombie at (0,64,0)\n"
                "<meta> blueprint abri size=(3,3,3) { palette w=oak_planks ; room w ((0,0,0),(2,2,2)) door=north roof=flat }\n"
                "<q> materials abri\n<eot>\n"
                "<res> failed 2s missing_items | need planks\n"
                "<act> take oak_planks n=32 chest=$c0 expect: have(oak_planks)>=+32 in 20s\n<eot>\n"
                "<act> build abri at=(2,64,2) facing=north expect: built(abri)>=100 in 3m\n<eot>\n"
                "<act> place torch expect: ok in 8s\n<eot>\n"
            ),
        }
        ge = orch.grade_record_difficulty(easy_rec)
        gh = orch.grade_record_difficulty(hard_rec)
        self.assertLess(ge["difficulty_score"], gh["difficulty_score"])
        self.assertIn(ge["difficulty_tier"], ("easy", "medium"))
        self.assertIn(gh["difficulty_tier"], ("hard", "extreme"))

    def test_submodular_guarantees_93_of_93_and_cluster_atomicity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = orch.build_synthetic_dry_run_fixture(Path(td))
            disc = orch.discover_pillar_files(fx["pillars_root"])
            rows = orch.load_discovered_records(disc, "sft")
            selected, cov = orch.submodular_select_clusters(
                rows, target_count=len(rows), require_full_coverage=True
            )
            self.assertTrue(cov["ok"], cov)
            self.assertEqual(cov["covered"], 93)
            self.assertEqual(cov["total"], 93)
            # Check no cluster was partially dropped
            in_cnt = Counter(orch.resolve_cluster_id(r) for r in rows)
            sel_cnt = Counter(orch.resolve_cluster_id(r) for r in selected)
            for cid, cnt in sel_cnt.items():
                self.assertEqual(cnt, in_cnt[cid], f"Cluster {cid} broken during selection!")


class TestTwinIntegrityAndShortcuts(unittest.TestCase):
    def test_twin_split_zero_overlap_zero_orphans(self) -> None:
        rows = []
        for i in range(30):
            cid = f"pair_{i:02d}"
            fam = ("F01", "F04", "F07")[i % 3]
            for v in ("A", "B"):
                rows.append({"id": f"{cid}_{v}", "twin_pair_id": cid, "family": fam, "text": f"row {cid} {v}"})
        tr, va, audit = orch.split_train_val_twin_safe(rows, val_frac=0.20, seed=7)
        self.assertTrue(audit["ok"], audit)
        self.assertEqual(audit["cross_split_clusters"], 0)
        self.assertEqual(audit["orphaned_twins"], 0)
        self.assertEqual(len(tr) + len(va), len(rows))
        self.assertGreater(len(va), 0)

    def test_union_find_merges_drifted_twin_ids(self) -> None:
        rows = [
            {"id": "a1", "twin_pair_id": "tp_01", "cluster_id": "c_01", "family": "F04", "text": "x"},
            {"id": "b1", "cluster_id": "c_01", "root_id": "r_01", "family": "F04", "text": "y"},
            {"id": "c1", "root_id": "r_01", "family": "F04", "text": "z"},
            {"id": "d1", "twin_pair_id": "tp_99", "family": "F04", "text": "w"},
        ]
        labels = orch.build_union_find_cluster_map(rows)
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[1], labels[2])
        self.assertNotEqual(labels[0], labels[3])

    def test_shortcut_auditor_catches_length_and_think_bias(self) -> None:
        biased = [
            {
                "prompt": f"p{i}",
                "chosen": "<think> very detailed long reasoning text here!\n<act> place torch expect: ok in 8s\n<eot>",
                "rejected": "<act> wait 1s expect: ok in 5s\n<eot>",
            }
            for i in range(40)
        ]
        res_bad = orch.audit_dpo_anti_shortcut(biased)
        self.assertFalse(res_bad["ok"])
        self.assertGreater(res_bad["len_bias_abs"], 0.03)
        self.assertGreater(res_bad["think_gap"], 0.02)

        balanced = []
        for i in range(40):
            if i % 2 == 0:
                c = "<think> etat verifie avec reserve respectee ici\n<act> place torch expect: ok in 8s\n<eot>"
                r = "<think> suppose ok\n<act> wait 1s expect: ok in 5s\n<eot>"
            else:
                c = "<think> sac ok pose\n<act> place torch expect: ok in 8s\n<eot>"
                r = "<think> longue supposition incorrecte sans aucun controle\n<act> wait 1s expect: ok in 5s\n<eot>"
            balanced.append({"prompt": f"q{i}", "chosen": c, "rejected": r})
        res_ok = orch.audit_dpo_anti_shortcut(balanced)
        self.assertTrue(res_ok["ok"], res_ok)
        self.assertLessEqual(res_ok["len_bias_abs"], 0.03)
        self.assertLessEqual(res_ok["think_gap"], 0.02)


class TestDryRunAndDiscovery(unittest.TestCase):
    def test_end_to_end_dry_run_orchestrator(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fx = orch.build_synthetic_dry_run_fixture(td_path)
            out_dir = td_path / "out"
            rep = orch.run_orchestrator(
                pillars_root=fx["pillars_root"],
                out_dir=out_dir,
                strict=True,
                require_93_dsl=True,
                p10_dir=td_path,
            )
            self.assertTrue(rep["gate_ok"], rep)
            self.assertEqual(rep["dsl_coverage"]["covered"], 93)
            self.assertEqual(rep["decontamination"]["total_leaks"], 0)
            self.assertTrue(rep["twin_integrity"]["sft"]["ok"])
            self.assertTrue(rep["twin_integrity"]["dpo"]["ok"])
            self.assertTrue(rep["shortcut_audit"]["ok"])
            self.assertEqual(len(rep["discovery"]["present_pillars"]), 7)
            self.assertTrue((out_dir / "curriculum_spec.json").is_file())
            self.assertTrue((out_dir / "report.json").is_file())
            self.assertTrue((out_dir / "v10_sft_train.jsonl").is_file())
            self.assertTrue((out_dir / "v10_dpo_train.jsonl").is_file())


class TestRealArtifacts(unittest.TestCase):
    def test_rl_bank_300_real_rust_parse_js_zero_leak(self) -> None:
        self.assertTrue(RL_BANK_PATH.is_file(), f"Missing {RL_BANK_PATH}")
        rows = orch.load_jsonl(RL_BANK_PATH)
        self.assertEqual(len(rows), 300)

        # Twin-pair integrity & families
        pair_counts = Counter(r["cluster_id"] for r in rows)
        self.assertEqual(len(pair_counts), 150)
        self.assertTrue(all(v == 2 for v in pair_counts.values()))
        # Non-adjacent twin seeds (cc_02 red-team #1) & frozen scenario_sha256
        by_cid = {}
        for r in rows:
            by_cid.setdefault(r["cluster_id"], []).append(int(r["seed"]))
            self.assertEqual(len(r.get("scenario_sha256", "")), 64)
        for cid, (sa, sb) in by_cid.items():
            self.assertGreaterEqual(abs(sa - sb), 11, f"Adjacent seeds in {cid}: {sa}, {sb}")
        fam_counts = Counter(r["family"] for r in rows)
        self.assertEqual(len(fam_counts), 15)
        self.assertTrue(all(v == 20 for v in fam_counts.values()))

        # Strict seeds & safe players
        safe_lower = {p.lower() for p in SAFE_TRAIN_PLAYERS}
        for r in rows:
            sd = int(r["seed"])
            self.assertTrue(orch.V10_RL_SEED_BAND[0] <= sd <= orch.V10_RL_SEED_BAND[1], sd)
            self.assertIn(r["player"].lower(), safe_lower)
            self.assertTrue(r["witness_ok"], r["scenario_id"])
            self.assertTrue(r["parse_js_ok"], r["scenario_id"])
            self.assertGreaterEqual(len(r.get("cf_axes") or []), 2)

        # Zero-leak gate (58 names + 8 seed ranges + v10 RL band)
        dec = orch.run_zero_leak_gate({"rl_bank": rows}, seed_bands={"rl_bank": orch.V10_RL_SEED_BAND})
        self.assertTrue(dec["ok"], dec)
        self.assertEqual(dec["total_leaks"], 0)

        # Batched Node dsl/parse.js check on ALL segments
        segs = []
        for r in rows:
            for t in r["witness_turns"]:
                for ln in str(t).splitlines():
                    s = ln.strip()
                    if s.startswith(("<act>", "<meta>", "<q>")):
                        segs.append(s)
        oks, errs = orch.validate_dsl_js_batch(segs)
        self.assertTrue(all(oks), f"parse.js failures: {[e for o, e in zip(oks, errs) if not o][:5]}")

        # Real Rust m2x.World execution across all 15 families (1 pair = 2 scenarios per family = 30 live Rust runs)
        seen_fams = set()
        rust_checked = 0
        for r in rows:
            key = (r["family"], r["cf_variant"])
            if key not in seen_fams:
                seen_fams.add(key)
                ok, msg = orch.verify_v10_rl_record_rust(r)
                self.assertTrue(ok, f"{r['scenario_id']}: {msg}")
                rust_checked += 1
        self.assertEqual(rust_checked, 30)

    def test_ovh2_shell_script_lf_syntax_and_stages(self) -> None:
        self.assertTrue(SH_PATH.is_file(), f"Missing {SH_PATH}")
        raw_bytes = SH_PATH.read_bytes()
        self.assertEqual(raw_bytes.count(b"\r"), 0, "Shell script contains CR bytes (must be strict LF!)")

        proc = subprocess.run(
            ["bash", "-n", "colab/run_ovh2_omega_v10.sh"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(proc.returncode, 0, f"bash -n failed: {proc.stderr}")

        txt = raw_bytes.decode("utf-8")
        for token in (
            "Stage 1/5",
            "Stage 2/5",
            "Stage 3/5",
            "Stage 4/5",
            "Stage 5/5",
            "FULL_GC",
            "gc=all_layers",
            "M2X_GRADIENT_CHECKPOINTING_ALL_LAYERS",
            "M2X_RL_TOKEN_BUDGET",
            "v10_rl_bank_300.jsonl",
            "ties_dare_slerp",
            "--qat-mode q4_k",
            "llama-imatrix",
            "IMAT_CHUNKS",
            "run_omega_v3_sim.py",
            "run_omega_v5_sim.py",
            "dsl/gbnf.py",
            "DONE_OMEGA_V10",
            "mark_sentinel",
        ):
            self.assertIn(token, txt, f"Missing required marker {token!r} in {SH_PATH}")

    def test_cli_audit_totals_and_schema(self) -> None:
        self.assertTrue(AUDIT_PATH.is_file(), f"Missing {AUDIT_PATH}")
        data = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
        calls = data["calls"]
        required_keys = {"cli", "model", "effort_or_variant", "rc", "elapsed_s", "out_chars", "ok", "tag"}
        for c in calls:
            self.assertTrue(required_keys.issubset(c.keys()), f"Missing keys in {c}")
        cc_ok = sum(1 for c in calls if c["cli"] == "commandcode" and c["ok"])
        oc_ok = sum(1 for c in calls if c["cli"] == "opencode" and c["ok"])
        self.assertGreaterEqual(cc_ok, 3, f"Need >=3 ok commandcode calls, got {cc_ok}")
        self.assertGreaterEqual(oc_ok, 6, f"Need >=6 ok opencode calls, got {oc_ok}")


if __name__ == "__main__":
    unittest.main()
