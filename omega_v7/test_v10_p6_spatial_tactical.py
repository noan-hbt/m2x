"""Comprehensive unit & integration test suite for M2X OMEGA v10 Pillar 6:
3D Spatial Building, Water/Pit/Obstacle Navigation Recovery, Night Pressure & Compound Tactical Survival.

Run:
    sim/.venv/Scripts/python.exe -B -m unittest omega_v7.test_v10_p6_spatial_tactical -v
"""
from __future__ import annotations

import json
import random
import re
import sys
import unittest
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v10_p6_spatial_tactical as p6  # noqa: E402
from datagen_counterfactual_rust import validate_turns_js_batch  # noqa: E402
from decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    SAFE_TRAIN_PLAYERS,
    find_reserved_player_names,
    is_reserved_seed,
    is_valid_train_seed,
)

OUT_DIR = ROOT / "data" / "omega_v10" / "p6"
SFT_PATH = OUT_DIR / "sft.jsonl"
DPO_PATH = OUT_DIR / "dpo.jsonl"
REPORT_PATH = OUT_DIR / "report.json"
AUDIT_PATH = OUT_DIR / "cli_audit.json"

_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


class TestV10P6Guardrails(unittest.TestCase):
    def test_seed_band_guard(self) -> None:
        p6.assert_p6_seed(1560000)
        p6.assert_p6_seed(1569999)
        for bad in (1559999, 1570000, 900000, 880005, 870001, 750010, True):
            with self.assertRaises(ValueError):
                p6.assert_p6_seed(bad)  # type: ignore[arg-type]

    def test_sanitize_line_blocks_reserved_and_bad_slots(self) -> None:
        for bad_name in (RESERVED_PLAYER_NAMES[0], RESERVED_PLAYER_NAMES[-1], "Isaure", "Lina", "Thibault"):
            self.assertIsNone(p6.sanitize_line(f"Ask {bad_name} to build a shelter here.", allow_slots=False))
        self.assertIsNone(p6.sanitize_line("Build {unknown_slot} right now.", allow_slots=True))
        self.assertIsNone(p6.sanitize_line("Broken brace {plan right now.", allow_slots=True))
        self.assertIsNotNone(p6.sanitize_line("Build {plan} ({sx}x{sy}x{sz}) cleanly.", allow_slots=True))

    def test_to_world_rotation_bijection(self) -> None:
        size = (5, 4, 4)
        at = (10, 64, 20)
        for facing in p6.DIRS:
            pts = {
                p6.to_world_bp((x, 0, z), size, at, facing)
                for x in range(size[0])
                for z in range(size[2])
            }
            self.assertEqual(len(pts), size[0] * size[2])

    def test_no_v5_benchmark_reference(self) -> None:
        src = (ROOT / "omega_v7" / "v10_p6_spatial_tactical.py").read_text(encoding="utf-8")
        self.assertNotIn("bench_omega_v5", src)
        self.assertNotIn("scenarios_v5", src)
        self.assertNotIn("DESIGN_V5", src)


class TestV10P6LiveRustBuilders(unittest.TestCase):
    def test_all_8_builders_execute_cleanly_in_rust(self) -> None:
        bank = p6.default_phrase_bank()
        js_turns = []
        dpo_chosen = []
        for fi, fam in enumerate(p6.ALL_FAMILIES):
            seed = 1569900 + fi
            sft, dpos, turns, cells = p6.BUILDERS[fam](seed, fi, random.Random(seed), bank, True)
            self.assertEqual(sft["seed"], seed)
            self.assertTrue(is_valid_train_seed(seed, split="sft"))
            self.assertFalse(is_reserved_seed(seed))
            self.assertGreater(cells, 0, f"{fam} must verify >=1 Rust block/state cell")
            self.assertTrue(sft["weighted_spans"])
            self.assertTrue(len(dpos) == 1, f"{fam} must produce 1 DPO pair")
            d = dpos[0]
            self.assertEqual(p6.has_think(d["chosen"]), p6.has_think(d["rejected"]))
            self.assertLessEqual(p6.len_diff_ratio(d["chosen"], d["rejected"]), p6.MAX_DPO_LEN_DIFF)
            js_turns.extend(turns)
            dpo_chosen.append({"src": d["chosen"], "ctx": None, "ep_id": d["id"]})

        checked_sft, errs_sft = validate_turns_js_batch(js_turns, root=ROOT)
        self.assertGreater(checked_sft, 0)
        self.assertEqual(errs_sft, [])

        checked_dpo, errs_dpo = validate_turns_js_batch(dpo_chosen, root=ROOT)
        self.assertEqual(checked_dpo, 8)
        self.assertEqual(errs_dpo, [])


class TestV10P6GeneratedArtifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not SFT_PATH.exists() or not DPO_PATH.exists() or not REPORT_PATH.exists():
            raise unittest.SkipTest("Generated artifacts missing; run v10_p6_spatial_tactical.py --generate first")
        cls.sft = _load_jsonl(SFT_PATH)
        cls.dpo = _load_jsonl(DPO_PATH)
        cls.report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        cls.audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8")) if AUDIT_PATH.exists() else []

    def test_counts_and_family_coverage(self) -> None:
        self.assertGreaterEqual(len(self.sft), 1200)
        self.assertGreaterEqual(len(self.dpo), 800)
        self.assertEqual(len({r["id"] for r in self.sft}), len(self.sft))
        self.assertEqual(len({d["id"] for d in self.dpo}), len(self.dpo))
        sft_fams = Counter(r["source_bucket"] for r in self.sft)
        for fam in p6.ALL_FAMILIES:
            self.assertGreaterEqual(sft_fams[fam], 120, f"Low SFT count for {fam}: {sft_fams[fam]}")
        self.assertEqual(self.report["sft_count"], len(self.sft))
        self.assertEqual(self.report["dpo_count"], len(self.dpo))
        self.assertEqual(self.report["js_errors_sft"], 0)
        self.assertEqual(self.report["js_errors_dpo_chosen"], 0)
        self.assertEqual(self.report["decontam_leaks_sft"], 0)
        self.assertEqual(self.report["decontam_leaks_dpo"], 0)
        self.assertGreaterEqual(self.report["cell_verified_blocks"], 4000)

    def test_zero_leaks_seeds_players_placeholders(self) -> None:
        safe_set = set(SAFE_TRAIN_PLAYERS)
        for r in self.sft:
            self.assertTrue(p6.P6_SEED_MIN <= r["seed"] <= p6.P6_SEED_MAX)
            self.assertFalse(is_reserved_seed(r["seed"]))
            for actor in r["actors"]:
                self.assertIn(actor, safe_set)
            # Check no reserved player names in text
            self.assertEqual(find_reserved_player_names(r["text"]), [], f"Reserved name in {r['id']}")
            # Check weighted span bounds
            tlen = len(r["text"])
            for sp in r["weighted_spans"]:
                self.assertTrue(0 <= sp[0] < sp[1] <= tlen and sp[2] > 0)
            # Check no unformatted placeholders in dialogue/think lines
            for ln in r["text"].splitlines():
                if ln.startswith(("<chat ", "<say", "<think>")):
                    self.assertIsNone(_PLACEHOLDER_RE.search(ln), f"Placeholder in {r['id']}: {ln}")

        # Verify corrective turn cap <= 25%
        total_turns = 0
        corr_turns = 0
        for r in self.sft:
            total_turns += sum(1 for ln in r["text"].splitlines() if ln.strip() == "<eot>")
            corr_turns += len(r.get("corrective_turn_indices") or [])
        self.assertLessEqual(corr_turns / max(1, total_turns), 0.25)

    def test_dpo_length_balance_think_parity_and_js(self) -> None:
        rust_rej = 0
        for d in self.dpo:
            self.assertTrue(p6.P6_SEED_MIN <= d["seed"] <= p6.P6_SEED_MAX)
            self.assertNotEqual(d["chosen"], d["rejected"])
            self.assertTrue(d["proven_violation"])
            self.assertEqual(p6.has_think(d["chosen"]), p6.has_think(d["rejected"]), f"think mismatch {d['id']}")
            ld = p6.len_diff_ratio(d["chosen"], d["rejected"])
            self.assertLessEqual(ld, p6.MAX_DPO_LEN_DIFF, f"len_diff {ld} > {p6.MAX_DPO_LEN_DIFF} on {d['id']}")
            self.assertEqual(find_reserved_player_names(d["prompt"] + "\n" + d["chosen"] + "\n" + d["rejected"]), [])
            if d.get("rust_rejected_verified"):
                rust_rej += 1
        self.assertGreaterEqual(rust_rej, 250)

        # Spot-check full DecontaminationIndex on 100 SFT + 100 DPO
        decon = DecontaminationIndex(root=ROOT)
        for r in self.sft[:100]:
            self.assertTrue(decon.check_record(r, _skip_lsh_minhash=True)["ok"], r["id"])
        for d in self.dpo[:100]:
            self.assertTrue(decon.check_record(d, _skip_lsh_minhash=True)["ok"], d["id"])

    def test_say_precedes_act_invariant(self) -> None:
        for r in self.sft:
            lines = r["text"].splitlines()
            turn_lines: list[str] = []
            for ln in lines:
                if ln.startswith(("<think>", "<say", "<meta>", "<q>", "<act>")):
                    turn_lines.append(ln)
                elif ln.strip() == "<eot>":
                    act_i = [i for i, x in enumerate(turn_lines) if x.startswith("<act>")]
                    say_i = [i for i, x in enumerate(turn_lines) if x.startswith("<say")]
                    if act_i and say_i:
                        self.assertLess(max(say_i), min(act_i), f"<say> after <act> in {r['id']}: {turn_lines}")
                    turn_lines = []

    def test_dual_fleet_cli_audit(self) -> None:
        cc_ok = [x for x in self.audit if x.get("cli") == "commandcode" and x.get("ok") is True]
        oc_ok = [x for x in self.audit if x.get("cli") == "opencode" and x.get("ok") is True]
        self.assertGreaterEqual(len(cc_ok), 3, f"Need >=3 ok commandcode runs, got {len(cc_ok)}")
        self.assertGreaterEqual(len(oc_ok), 6, f"Need >=6 ok opencode runs, got {len(oc_ok)}")
        for row in cc_ok:
            self.assertEqual(row["model"], "deepseek/deepseek-v4.1-flash")
            self.assertIn(row["effort_or_variant"], ("max", "high"))
        for row in oc_ok:
            self.assertEqual(row["model"], "opencode-go/deepseek-v4.1-flash")
            self.assertIn(row["effort_or_variant"], ("max", "high"))


if __name__ == "__main__":
    unittest.main()
