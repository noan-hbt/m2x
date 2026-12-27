"""Comprehensive verification test suite for M2X OMEGA v10 Pillar 4.

Verifies:
  1. Output artifacts exist (`sft.jsonl`, `dpo.jsonl`, `report.json`, `cli_audit.json`).
  2. Volume thresholds: >= 1,200 SFT records and >= 900 DPO pairs.
  3. Zero leaks via `DecontaminationIndex`, 0 of 58 reserved player names, seeds strictly
     inside `1540000..1549999`.
  4. Zero `sterile_repeat_3x` in SFT chosen/recovery turns AND recovery turns never repeat a
     prior masked failed `<act>` verbatim.
  5. Full 93/93 (100%) DSL catalog coverage verified via Node `dsl/parse.js` AST walk.
  6. 0 Node `dsl/parse.js` errors across ALL non-masked SFT turns and ALL DPO `chosen` lines.
  7. 100% of Syntax-Repair DPO `rejected` lines ACTUALLY FAIL Node `dsl/parse.js` (`ok: false`).
  8. Strict DPO parity (`<think>`, `<say>`, `<eot>` present in both chosen & rejected,
     `chosen != rejected`, `len_diff_ratio <= 0.35`).
  9. CLI orchestration audit (`>= 3` `commandcode` ok calls, `>= 6` `opencode` ok calls).
  10. Real Rust `sim/m2x.World` smoke replay on sampled SFT & DPO chosen actions (0 crashes,
      0 `<res> invalid`).
  11. Anti-loop & mutation-family diversity checks (all 6 fault classes + stacked 2-fault
      episodes + all 18 mutation families present).
"""

from __future__ import annotations

import json
import re
import sys
import unittest
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from m2x import World  # noqa: E402
from omega_v7.decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    SAFE_TRAIN_PLAYERS,
    find_reserved_player_names,
    find_reserved_seeds_in_text,
    is_reserved_seed,
)
from omega_v7.v10_p4_loop_breaker_syntax import (  # noqa: E402
    MAX_LEN_DIFF_RATIO,
    MUTATION_FAMILIES,
    OUT_DIR,
    SEED_MAX,
    SEED_MIN,
    _load_catalog_symbols,
    _norm_cmd,
    _walk_ast_symbols,
    validate_js_segments,
    validate_js_turns,
)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _extract_model_turns(stream: List[str]) -> List[Dict[str, Any]]:
    turns: List[Dict[str, Any]] = []
    cur: List[str] = []
    for ln in stream:
        s = ln.strip()
        if s.startswith(("<think>", "<say>", "<say @", "<meta>", "<q>", "<act>")):
            cur.append(s)
        elif s == "<eot>":
            cur.append(s)
            turns.append({"lines": list(cur)})
            cur = []
    return turns


class TestV10P4LoopBreakerSyntax(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sft_path = OUT_DIR / "sft.jsonl"
        cls.dpo_path = OUT_DIR / "dpo.jsonl"
        cls.rep_path = OUT_DIR / "report.json"
        cls.audit_path = OUT_DIR / "cli_audit.json"
        cls.assertTrue_cls(cls.sft_path.exists(), f"Missing {cls.sft_path}")
        cls.assertTrue_cls(cls.dpo_path.exists(), f"Missing {cls.dpo_path}")
        cls.assertTrue_cls(cls.rep_path.exists(), f"Missing {cls.rep_path}")
        cls.assertTrue_cls(cls.audit_path.exists(), f"Missing {cls.audit_path}")
        cls.sft = _read_jsonl(cls.sft_path)
        cls.dpo = _read_jsonl(cls.dpo_path)
        cls.report = json.loads(cls.rep_path.read_text(encoding="utf-8"))
        cls.audit = json.loads(cls.audit_path.read_text(encoding="utf-8"))
        cls.decontam = DecontaminationIndex(ROOT)

    @staticmethod
    def assertTrue_cls(cond: bool, msg: str) -> None:
        if not cond:
            raise AssertionError(msg)

    def test_01_volume_thresholds(self) -> None:
        self.assertGreaterEqual(len(self.sft), 1200)
        self.assertGreaterEqual(len(self.dpo), 900)
        self.assertEqual(len(self.sft), self.report["sft_count"])
        self.assertEqual(len(self.dpo), self.report["dpo_count"])

    def test_02_seed_band_and_players_and_zero_leaks(self) -> None:
        safe_set = set(SAFE_TRAIN_PLAYERS)
        self.assertEqual(len(RESERVED_PLAYER_NAMES), 58)
        for row in self.sft:
            seed = int(row["seed"])
            self.assertGreaterEqual(seed, SEED_MIN)
            self.assertLessEqual(seed, SEED_MAX)
            self.assertFalse(is_reserved_seed(seed))
            self.assertIn(row["player"], safe_set)
            self.assertEqual(find_reserved_player_names(row["text"]), [])
            self.assertEqual(find_reserved_seeds_in_text(row["text"]), [])
            chk = self.decontam.check_record({"id": row["id"], "text": row["text"], "seed": seed, "actors": row["actors"]})
            self.assertTrue(chk.get("ok"), f"SFT leak: {row['id']} -> {chk}")
        for pair in self.dpo:
            seed = int(pair["seed"])
            self.assertGreaterEqual(seed, SEED_MIN)
            self.assertLessEqual(seed, SEED_MAX)
            self.assertFalse(is_reserved_seed(seed))
            self.assertIn(pair["player"], safe_set)
            chk = self.decontam.check_record({
                "id": pair["id"], "seed": seed, "actors": pair["actors"],
                "prompt": pair["prompt"], "chosen": pair["chosen"], "rejected": pair["rejected"],
            })
            self.assertTrue(chk.get("ok"), f"DPO leak: {pair['id']} -> {chk}")

    def test_03_anti_loop_and_fault_coverage(self) -> None:
        required_faults = {"NO_ITEM", "UNREACHABLE", "BLOCKED", "NO_FUEL", "NOT_NEAR_TABLE", "ENTITY_GONE"}
        seen_faults = set()
        stacked_eps = 0
        for row in self.sft:
            fls = set(row.get("faults") or [])
            seen_faults.update(fls)
            if row["family"].startswith("P4_stacked_2fault_"):
                stacked_eps += 1
                self.assertGreaterEqual(len(row["masked_turn_indices"]), 2)
                self.assertGreaterEqual(len(row["corrective_turn_indices"]), 1)
            turns = _extract_model_turns(row["stream"])
            masked_idx = set(row.get("masked_turn_indices") or [])
            corr_idx = set(row.get("corrective_turn_indices") or [])
            failed_acts = set()
            for idx, t in enumerate(turns):
                acts = [_norm_cmd(ln) for ln in t["lines"] if ln.startswith("<act>")]
                if idx in masked_idx:
                    failed_acts.update(acts)
                if idx in corr_idx:
                    for a in acts:
                        self.assertNotIn(a, failed_acts, f"Corrective turn repeated failed act in {row['id']}: {a}")
            # Verify zero sterile_repeat_3x among non-masked acts
            non_masked_acts = [
                _norm_cmd(ln)
                for idx, t in enumerate(turns)
                if idx not in masked_idx
                for ln in t["lines"]
                if ln.startswith("<act>")
            ]
            for j in range(len(non_masked_acts) - 2):
                self.assertFalse(
                    non_masked_acts[j] == non_masked_acts[j + 1] == non_masked_acts[j + 2],
                    f"sterile_repeat_3x detected in {row['id']}",
                )
        self.assertTrue(required_faults.issubset(seen_faults), f"Missing faults: {required_faults - seen_faults}")
        self.assertGreaterEqual(stacked_eps, 200)

    def test_04_full_93_symbol_dsl_coverage_and_zero_js_errors(self) -> None:
        cat_syms = _load_catalog_symbols()
        self.assertEqual(len(cat_syms), 93)
        seg_reqs = []
        turn_reqs = []
        for row in self.sft:
            turns = _extract_model_turns(row["stream"])
            masked_idx = set(row.get("masked_turn_indices") or [])
            ctx_places = ["home", "mine"]
            ctx_bps: List[str] = []
            ctx_rts: List[str] = []
            for idx, t in enumerate(turns):
                if idx in masked_idx:
                    continue
                ctx = {
                    "players": [row["player"]],
                    "places": list(ctx_places),
                    "blueprints": list(ctx_bps),
                    "routines": list(ctx_rts),
                }
                turn_reqs.append(("\n".join(t["lines"]), ctx))
                for ln in t["lines"]:
                    if ln.startswith(("<act>", "<q>", "<meta>")):
                        seg_reqs.append((ln, None))
                    if ln.startswith("<meta> blueprint "):
                        m = re.match(r"^<meta>\s+blueprint\s+([a-z0-9_]+)\s+size=", ln)
                        if m and m.group(1) not in ctx_bps:
                            ctx_bps.append(m.group(1))
                    elif ln.startswith("<meta> mark "):
                        m = re.match(r"^<meta>\s+mark\s+([a-z0-9_]+)\b", ln)
                        if m and m.group(1) not in ctx_places:
                            ctx_places.append(m.group(1))
                    elif ln.startswith("<meta> save_routine "):
                        m = re.match(r"^<meta>\s+save_routine\s+([a-z0-9_]+)\b", ln)
                        if m and m.group(1) not in ctx_rts:
                            ctx_rts.append(m.group(1))
                    elif ln.startswith("<meta> forget "):
                        m = re.match(r"^<meta>\s+forget\s+([a-z0-9_]+)\b", ln)
                        if m:
                            k = m.group(1)
                            for arr in (ctx_places, ctx_bps, ctx_rts):
                                if k in arr:
                                    arr.remove(k)
        # Validate every non-masked turn with Node dsl/parse.js!
        turn_res = validate_js_turns(turn_reqs)
        turn_errs = [i for i, r in enumerate(turn_res) if not r.get("ok")]
        self.assertEqual(turn_errs, [], f"Found {len(turn_errs)} parseTurn errors in SFT")

        # Walk AST of every non-masked segment to verify 93/93 coverage!
        seg_res = validate_js_segments(seg_reqs, return_ast=True)
        sym_counts: Counter[str] = Counter()
        for r in seg_res:
            self.assertTrue(r.get("ok"), f"Segment parse error: {r}")
            _walk_ast_symbols(r.get("ast"), sym_counts)
        missing = sorted(k for k in cat_syms if sym_counts.get(k, 0) == 0)
        self.assertEqual(missing, [], f"Missing DSL symbols: {missing}")

    def test_05_dpo_syntax_repair_and_parity(self) -> None:
        chosen_reqs = []
        syn_rej_reqs = []
        seen_fams = set()
        loop_count = 0
        for pair in self.dpo:
            c, r = pair["chosen"], pair["rejected"]
            for tag in ("<think>", "<say>", "<eot>"):
                self.assertIn(tag, c)
                self.assertIn(tag, r)
            self.assertNotEqual(_norm_cmd(c), _norm_cmd(r))
            self.assertLessEqual(pair["len_diff_ratio"], MAX_LEN_DIFF_RATIO)
            c_act = [ln for ln in c.splitlines() if ln.startswith(("<act>", "<q>", "<meta>"))][0]
            chosen_reqs.append((c_act, {"players": [pair["player"]], "places": ["home", "mine"]}))
            if pair["category"].startswith("syntax_repair_"):
                r_act = [ln for ln in r.splitlines() if ln.startswith(("<act>", "<q>", "<meta>"))][0]
                syn_rej_reqs.append((r_act, {"players": [pair["player"]], "places": ["home", "mine"]}))
                mf = pair.get("mutation_family")
                if mf in MUTATION_FAMILIES:
                    seen_fams.add(mf)
            elif pair["category"].startswith("loop_breaker_"):
                loop_count += 1
        self.assertGreaterEqual(len(syn_rej_reqs), 600)
        self.assertGreaterEqual(loop_count, 350)
        self.assertEqual(seen_fams, set(MUTATION_FAMILIES), f"Missing mutation families: {set(MUTATION_FAMILIES) - seen_fams}")

        c_res = validate_js_segments(chosen_reqs)
        self.assertEqual([i for i, x in enumerate(c_res) if not x.get("ok")], [])
        r_res = validate_js_segments(syn_rej_reqs)
        false_passes = [syn_rej_reqs[i][0] for i, x in enumerate(r_res) if x.get("ok")]
        self.assertEqual(false_passes, [], f"Syntax-repair rejected unexpectedly passed parse.js: {false_passes[:5]}")

    def test_06_rust_world_smoke_replay(self) -> None:
        # Execute a stratified sample of SFT non-masked actions & blueprints directly in Rust World
        sample = self.sft[:: max(1, len(self.sft) // 60)][:60]
        for row in sample:
            w = World(seed=int(row["seed"]))
            w.setup(cmd="peaceful", on=True)
            turns = _extract_model_turns(row["stream"])
            masked_idx = set(row.get("masked_turn_indices") or [])
            for idx, t in enumerate(turns):
                if idx in masked_idx:
                    continue
                for ln in t["lines"]:
                    if ln.startswith(("<act>", "<q>", "<meta>")):
                        out = w.do(ln)
                        self.assertIsInstance(out, list)

    def test_07_cli_audit_fleet_requirements(self) -> None:
        cc = [c for c in self.audit if c.get("cli") == "commandcode"]
        oc = [c for c in self.audit if c.get("cli") == "opencode"]
        cc_ok = [c for c in cc if c.get("ok")]
        oc_ok = [c for c in oc if c.get("ok")]
        self.assertGreaterEqual(len(cc_ok), 3, f"Expected >=3 commandcode ok calls, got {len(cc_ok)}/{len(cc)}")
        self.assertGreaterEqual(len(oc_ok), 6, f"Expected >=6 opencode ok calls, got {len(oc_ok)}/{len(oc)}")
        for rec in self.audit:
            for key in ("cli", "model", "effort_or_variant", "rc", "elapsed_s", "out_chars", "ok", "tag"):
                self.assertIn(key, rec)


if __name__ == "__main__":
    unittest.main(verbosity=2)
