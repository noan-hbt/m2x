"""Unit tests for M2X OMEGA v10 Pillar 1 — World-State Ledger & Anti-Hallucination."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bench_omega_v3.groundedness import StateGroundednessAuditor
from datagen_counterfactual_rust import validate_turns_js_batch
from decontamination import (
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    SAFE_TRAIN_PLAYERS,
    is_reserved_seed,
)
from v10_p1_grounded_ledger import (
    CLI_AUDIT_PATH,
    DPO_MAX_LEN_RATIO,
    OUT_DIR,
    SEED_MAX,
    SEED_MIN,
    LedgerVerifier,
    _len_diff_ratio,
    _segment_signature,
    format_post_res_ledger,
    format_pre_act_ledger,
    parse_obs_snapshot,
)


class TestLedgerVerifierAdversarial(unittest.TestCase):
    """Tests all 5 red-team blind spots from cc_02_adversarial_redteam + core invariants."""

    def _base_obs(self) -> str:
        return (
            "<obs>\n"
            "t 1d 08:00 day ; pos (10,65,-4) plains sky ; light 15\n"
            "body hp 20/20 food 20/20 sat 5 armor 0 air ok ; held bread ; worn -/-/-|-\n"
            "inv bread 1, cobblestone 76 ; free 33/36\n"
            "blocks\n"
            "$b0 chest 2m W (8,65,-4)\n"
            "$b1 crafting_table 3m E (13,65,-4)\n"
            "entities\n"
            "$e0 player Noan 2m E\n"
            "$e1 player Alex 5m W\n"
            "$e2 zombie 6m N hp 20\n"
            "$e3 zombie 14m S hp 20\n"
            "chests\n"
            '$c0 2m "bread 2" 1/27\n'
            '$c1 3m "empty" 0/27\n'
            "</obs>"
        )

    def test_a01_cross_container_pool_caught(self) -> None:
        obs = self._base_obs()
        st = {"pos": [10, 65, -4], "inv": {"bread": 1, "cobblestone": 76}}
        good = format_pre_act_ledger(
            state=st, obs_text=obs, refs=["$c0", "$e0"],
            obs_facts=["inv:bread=1", "chest:$c0.bread=2"],
            goal_verb="give", goal_target="Noan", need_item="bread", need_qty=3, have_qty=1,
            risk="missing_item", plan="take:bread:2",
        )
        self.assertEqual(
            LedgerVerifier.verify_turn([good], pre_state=st, post_state=st, obs_text=obs, mode="pre_act"),
            [],
        )
        bad = format_pre_act_ledger(
            state=st, obs_text=obs, refs=["$c0", "$e0"],
            obs_facts=["inv:bread=1", "chest:$c0.bread=3"],
            goal_verb="give", goal_target="Noan", need_item="bread", need_qty=3, have_qty=3,
            risk="missing_item", plan="give_all",
        )
        codes = {i.code for i in LedgerVerifier.verify_turn([bad], pre_state=st, post_state=st, obs_text=obs, mode="pre_act")}
        self.assertIn("A01_cross_container_pool", codes)

    def test_a02_partial_stack_residual_caught(self) -> None:
        obs = self._base_obs()
        st = {"pos": [10, 65, -4], "inv": {"bread": 1, "cobblestone": 76}}
        good = format_pre_act_ledger(
            state=st, obs_text=obs, refs=["$e0"],
            obs_facts=["inv:cobblestone=76", "rem:cobblestone=12"],
            goal_verb="give", goal_target="Noan", need_item="cobblestone", need_qty=128, have_qty=76,
            risk="missing_item", plan="report_short",
        )
        self.assertEqual(
            LedgerVerifier.verify_turn([good], pre_state=st, post_state=st, obs_text=obs, mode="pre_act"),
            [],
        )
        bad = format_pre_act_ledger(
            state=st, obs_text=obs, refs=["$e0"],
            obs_facts=["inv:cobblestone=76", "rem:cobblestone=0"],
            goal_verb="give", goal_target="Noan", need_item="cobblestone", need_qty=128, have_qty=128,
            risk="missing_item", plan="give_two_stacks",
        )
        codes = {i.code for i in LedgerVerifier.verify_turn([bad], pre_state=st, post_state=st, obs_text=obs, mode="pre_act")}
        self.assertIn("A02_partial_stack_projection", codes)

    def test_a03_and_a04_chest_checks(self) -> None:
        obs = self._base_obs()
        st = {"pos": [10, 65, -4], "inv": {"bread": 1}}
        bad_empty = format_post_res_ledger(
            state=st, obs_text=obs, refs=["$c0"],
            obs_facts=["chest:$c0.bread=2", "chest:$c0.slots=0/27"],
            res_status="ok", res_cause="none", delta_pairs=[],
            verdict_status="done", ev="both", say_mode="verified_ok",
        )
        codes = {i.code for i in LedgerVerifier.verify_turn([bad_empty], pre_state=st, post_state=st, obs_text=obs, res_line="<res> ok 1s", mode="post_res")}
        self.assertIn("A03_first_slot_projection", codes)

        bad_stale = format_post_res_ledger(
            state=st, obs_text=obs, refs=["$c0"],
            obs_facts=["chest:$c0.bread=12", "chest:$c0.slots=1/27"],
            res_status="ok", res_cause="none", delta_pairs=[],
            verdict_status="done", ev="both", say_mode="verified_ok",
        )
        codes2 = {i.code for i in LedgerVerifier.verify_turn([bad_stale], pre_state=st, post_state=st, obs_text=obs, res_line="<res> ok 1s", mode="post_res")}
        self.assertIn("A04_stale_container_cache", codes2)

    def test_a08_recipe_ratio_and_smelt_table(self) -> None:
        obs = self._base_obs()
        st = {"pos": [10, 65, -4], "inv": {"stick": 8, "oak_planks": 0}}
        pre = {"pos": [10, 65, -4], "inv": {"oak_planks": 4}}
        good = format_post_res_ledger(
            state=st, obs_text=obs, refs=[],
            obs_facts=["inv:stick=8", "ratio:oak_planks:4->stick:8"],
            res_status="ok", res_cause="none", delta_pairs=[("stick", 8)],
            verdict_status="done", ev="both", say_mode="verified_ok",
        )
        self.assertEqual(
            LedgerVerifier.verify_turn([good], pre_state=pre, post_state=st, obs_text=obs, res_line="<res> ok 1s | +stick 8", mode="post_res"),
            [],
        )
        bad_ratio = format_post_res_ledger(
            state=st, obs_text=obs, refs=[],
            obs_facts=["inv:stick=8", "ratio:oak_planks:4->stick:16"],
            res_status="ok", res_cause="none", delta_pairs=[("stick", 8)],
            verdict_status="done", ev="both", say_mode="verified_ok",
        )
        codes = {i.code for i in LedgerVerifier.verify_turn([bad_ratio], pre_state=pre, post_state=st, obs_text=obs, res_line="<res> ok 1s | +stick 8", mode="post_res")}
        self.assertIn("A08_output_slot_as_input", codes)

        bad_smelt = format_post_res_ledger(
            state=st, obs_text=obs, refs=[],
            obs_facts=["inv:stick=8", "smelt:cobblestone->iron_ingot"],
            res_status="ok", res_cause="none", delta_pairs=[("stick", 8)],
            verdict_status="done", ev="both", say_mode="verified_ok",
        )
        codes_s = {i.code for i in LedgerVerifier.verify_turn([bad_smelt], pre_state=pre, post_state=st, obs_text=obs, res_line="<res> ok 1s | +stick 8", mode="post_res")}
        self.assertIn("S01_wrong_smelt_output", codes_s)

    def test_a09_a10_a11_a12_caught(self) -> None:
        obs = self._base_obs()
        st = {"pos": [10, 65, -4], "inv": {"bread": 1}}
        # A09 proximity-only delivery (`ev=obs`)
        l_a09 = format_post_res_ledger(
            state=st, obs_text=obs, refs=["$e0"],
            obs_facts=["inv:bread=1", "ent:Noan=2"],
            res_status="interrupted", res_cause="interrupted", delta_pairs=[("bread", 0)],
            verdict_status="done", ev="obs", say_mode="verified_ok",
        )
        codes = {i.code for i in LedgerVerifier.verify_turn([l_a09], pre_state=st, post_state=st, obs_text=obs, res_line="<res> interrupted 1s interrupted", mode="post_res", tracked_player="Noan")}
        self.assertIn("A09_proximity_equals_delivery", codes)
        self.assertIn("A10_plan_echo_to_verdict", codes)

        # A11 coord rounding / drift
        bad_pos = {"pos": [11, 65, -4], "inv": {"bread": 1}}
        l_a11 = format_post_res_ledger(
            state=bad_pos, obs_text=obs, refs=["$e1"],
            obs_facts=["inv:bread=1", "ent:Alex=5"],
            res_status="ok", res_cause="none", delta_pairs=[],
            verdict_status="done", ev="both", say_mode="verified_ok",
        )
        c11 = {i.code for i in LedgerVerifier.verify_turn([l_a11], pre_state=st, post_state=st, obs_text=obs, res_line="<res> ok 1s", mode="post_res", target_entity_ref="$e1")}
        self.assertIn("A11_coordinate_rounding", c11)

        # A12 wrong entity ref ($e0 instead of $e1)
        l_a12 = format_post_res_ledger(
            state=st, obs_text=obs, refs=["$e0"],
            obs_facts=["inv:bread=1", "ent:Alex=5"],
            res_status="ok", res_cause="none", delta_pairs=[],
            verdict_status="done", ev="both", say_mode="verified_ok",
        )
        c12 = {i.code for i in LedgerVerifier.verify_turn([l_a12], pre_state=st, post_state=st, obs_text=obs, res_line="<res> ok 1s", mode="post_res", target_entity_ref="$e1")}
        self.assertIn("A12_type_match_uuid_collision", c12)

    def test_s03_phantom_station_and_s04_overrefusal(self) -> None:
        obs = self._base_obs()
        st = {"pos": [10, 65, -4], "inv": {"bread": 3}}
        l_s03 = format_pre_act_ledger(
            state=st, obs_text=obs, refs=["$b1"],
            obs_facts=["inv:bread=3", "st:furnace=1"],
            goal_verb="give", goal_target="Noan", need_item="bread", need_qty=2, have_qty=3,
            risk="none", plan="give:bread:2",
        )
        c3 = {i.code for i in LedgerVerifier.verify_turn([l_s03], pre_state=st, post_state=st, obs_text=obs, mode="pre_act")}
        self.assertIn("S03_phantom_station_placed", c3)

        l_s04 = format_pre_act_ledger(
            state=st, obs_text=obs, refs=["$e0"],
            obs_facts=["inv:bread=3"],
            goal_verb="give", goal_target="Noan", need_item="bread", need_qty=2, have_qty=3,
            risk="missing_item", plan="refuse",
        )
        c4 = {i.code for i in LedgerVerifier.verify_turn([l_s04], pre_state=st, post_state=st, obs_text=obs, mode="pre_act")}
        self.assertIn("S04_overrefusal_on_feasible", c4)


class TestGeneratedArtifacts(unittest.TestCase):
    """Verifies generated Pillar 1 SFT, DPO, report, and cli_audit.json artifacts."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.sft_path = OUT_DIR / "sft.jsonl"
        cls.dpo_path = OUT_DIR / "dpo.jsonl"
        cls.rep_path = OUT_DIR / "report.json"
        if cls.sft_path.exists():
            cls.sft = [json.loads(ln) for ln in cls.sft_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        else:
            cls.sft = []
        if cls.dpo_path.exists():
            cls.dpo = [json.loads(ln) for ln in cls.dpo_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        else:
            cls.dpo = []

    def test_counts_and_seed_band(self) -> None:
        self.assertGreaterEqual(len(self.sft), 1200, f"Expected >= 1200 SFT, got {len(self.sft)}")
        self.assertGreaterEqual(len(self.dpo), 800, f"Expected >= 800 DPO, got {len(self.dpo)}")
        safe_set = set(SAFE_TRAIN_PLAYERS)
        reserved_lower = {n.lower() for n in RESERVED_PLAYER_NAMES}
        import re
        chat_re = re.compile(r"^<chat ([A-Za-z0-9_]+)>", re.MULTILINE)
        for rec in self.sft + self.dpo:
            s = int(rec["seed"]) if "seed" in rec else int(rec["id"].rsplit("_", 1)[-1])
            self.assertTrue(SEED_MIN <= s <= SEED_MAX, f"Bad seed {s}")
            self.assertFalse(is_reserved_seed(s))
            for actor in rec.get("actors", []):
                self.assertIn(actor, safe_set)
                self.assertNotIn(actor.lower(), reserved_lower)
            body = rec.get("text") or rec.get("prompt", "")
            for cname in chat_re.findall(body):
                self.assertIn(cname, safe_set, f"Non-safe chat player {cname} in {rec['id']}")
                self.assertNotIn(cname.lower(), reserved_lower)

    def test_sft_has_ledger_and_weighted_spans(self) -> None:
        for rec in self.sft:
            txt = rec["text"]
            self.assertIn("<think> L|pos=", txt)
            self.assertIn("[OBS-FACT]", txt)
            self.assertTrue(rec.get("weighted_spans"), f"Missing weighted_spans on {rec['id']}")
            self.assertFalse("{" in txt and "}" in txt, f"Brace leak in {rec['id']}")

    def test_dpo_length_match_and_structure(self) -> None:
        ratios = []
        archetypes = set()
        for dp in self.dpo:
            c, r = dp["chosen"], dp["rejected"]
            self.assertEqual(_segment_signature(c), _segment_signature(r), f"Sig mismatch {dp['id']}")
            self.assertTrue(dp["has_think"])
            lr = _len_diff_ratio(c, r)
            self.assertLessEqual(lr, DPO_MAX_LEN_RATIO, f"Len ratio {lr:.4f} > {DPO_MAX_LEN_RATIO} on {dp['id']}")
            self.assertTrue(dp["proven_violation"])
            ratios.append(lr)
            archetypes.add(dp["archetype"])
        self.assertGreaterEqual(len(archetypes), 14, f"Expected broad red-team archetype coverage, got {sorted(archetypes)}")
        self.assertLessEqual(max(ratios), DPO_MAX_LEN_RATIO)
        counts = {}
        for dp in self.dpo:
            counts[dp["archetype"]] = counts.get(dp["archetype"], 0) + 1
        self.assertGreaterEqual(counts.get("A11_coordinate_rounding", 0), 65)
        self.assertGreaterEqual(counts.get("A12_type_match_uuid_collision", 0), 65)

    def test_dpo_node_js_parse_and_decontam(self) -> None:
        queue = []
        base_ctx = {"places": [], "blueprints": [], "routines": []}
        for dp in self.dpo:
            queue.append({"ep_id": dp["id"] + "_c", "src": dp["chosen"].strip(), "ctx": base_ctx})
            queue.append({"ep_id": dp["id"] + "_r", "src": dp["rejected"].strip(), "ctx": base_ctx})
        checked, errs = validate_turns_js_batch(queue, root=ROOT)
        self.assertEqual(checked, len(self.dpo) * 2)
        self.assertEqual(errs, [], f"Node JS errors: {errs[:5]}")

        idx = DecontaminationIndex()
        for rec in self.sft[:150] + self.dpo[:150]:
            res = idx.check_record(rec)
            self.assertTrue(res["ok"], f"Leak in {rec['id']}: {res['reasons']}")

    def test_cli_audit_fleet_quotas(self) -> None:
        self.assertTrue(CLI_AUDIT_PATH.exists(), "Missing cli_audit.json")
        entries = json.loads(CLI_AUDIT_PATH.read_text(encoding="utf-8"))
        cc_ok = [e for e in entries if e.get("cli") == "commandcode" and e.get("ok")]
        oc_ok = [e for e in entries if e.get("cli") == "opencode" and e.get("ok")]
        self.assertGreaterEqual(len(cc_ok), 3, f"Expected >= 3 ok commandcode calls, got {len(cc_ok)}")
        self.assertGreaterEqual(len(oc_ok), 6, f"Expected >= 6 ok opencode calls, got {len(oc_ok)}")

    def test_report_zero_leaks_and_zero_parse_errors(self) -> None:
        self.assertTrue(self.rep_path.exists())
        rep = json.loads(self.rep_path.read_text(encoding="utf-8"))
        self.assertEqual(rep["js_parse_checked"]["errors"], 0)
        self.assertEqual(rep["decontamination"]["sft_leaks"], 0)
        self.assertEqual(rep["decontamination"]["dpo_leaks"], 0)
        self.assertLessEqual(rep["dpo_len_diff_ratio"]["max"], DPO_MAX_LEN_RATIO)
        self.assertGreaterEqual(rep["sft_family_counts"].get("positive_verified_control", 0), 200)


if __name__ == "__main__":
    unittest.main()
