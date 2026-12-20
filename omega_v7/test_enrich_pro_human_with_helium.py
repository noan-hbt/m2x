"""Unit & integration tests for `omega_v7/enrich_pro_human_with_helium.py`.

Verifies:
  1. Strict `agy` CLI command ordering (`--model` before `-p`, ZERO Claude/OpenRouter).
  2. Lossless stream parsing & round-tripping on real `pro_human_m2x_episodes.jsonl` records.
  3. IRONCLAD GROUNDING RULE (blocks ANY change to `<world>`, `<obs>`, `<d>`, `<ev>`, `<res>`,
     `<act>`, `<meta>`, `<eot>`, `<chat NAME>` player name, `<say>` after `<act>`, or `<mood>` inside turns).
  4. Strategic pivot detection & 55-70% think omission targeting across all episode lengths.
  5. `<think>` 6-16 token bounds, anti-cliché uniqueness cap, and rejection of original generic templates.
  6. Authentic Maax persona & zero-leak decontamination (blocks corporate LLM phrases, emoji,
     reserved bench player names & seeds).
  7. Dual Python (`dsl/parse.py`) + Node.js (`dsl/parse.js`) parity validation including
     `<meta> blueprint` -> `<act> build` episodes.
  8. Parallel pipeline execution + checkpointed `--resume` idempotency.

Run with:
    sim/.venv/Scripts/python.exe -m unittest omega_v7/test_enrich_pro_human_with_helium.py -v
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "dsl") not in sys.path:
    sys.path.insert(0, str(ROOT / "dsl"))
if str(ROOT / "sim") not in sys.path:
    sys.path.insert(0, str(ROOT / "sim"))

from omega_v7.datagen_helium_living_mind import (  # noqa: E402
    ClicheTracker,
    DualDslValidator,
    build_agy_command,
    validate_helium_model,
)
from omega_v7.decontamination import DecontaminationIndex  # noqa: E402
from omega_v7.enrich_pro_human_with_helium import (  # noqa: E402
    apply_helium_annotations,
    classify_turn_pivot,
    compute_target_think_count,
    discover_input_files,
    enrich_single_episode,
    load_jsonl_records,
    parse_episode_stream,
    plan_episode_enrichment,
    render_episode_stream,
    run_enrichment,
    select_episodes_to_enrich,
    think_token_count,
    validate_episode_dual_dsl,
    verify_ironclad_grounding,
)

PRO_HUMAN_JSONL = ROOT / "data" / "omega_v7" / "pro_human" / "pro_human_m2x_episodes.jsonl"


def _sample_caving_record() -> Dict[str, Any]:
    stream = [
        "<world>\nprogression galerie y~33 : eclairer, extraire le fer, fondre au four et monter en outils fer\n</world>",
        (
            "<obs>\n"
            "t 1d 19:48 night ; pos (-24,65,0) plains sky ; light 4\n"
            "body hp 20/20 food 20/20 sat 5 armor 0 air ok ; held wooden_pickaxe ; worn -/-/-/-\n"
            "inv wooden_pickaxe 1, stick 6, birch_planks 8, crafting_table 1, cobblestone 3 ; free 31/36\n"
            "blocks\n"
            "$b0 iron_ore 3m E (-21,66,-1) x2\n"
            "$b1 coal_ore 3m E (-21,65,1) x2\n"
            "entities\n"
            "chests\n"
            "</obs>"
        ),
        "<chat Sora> faut du fer la, mine le filon pose le four et upgrade ton matos",
        "<say> nickel je mine le filon j eclaire et je lance la fonte\n<act> place crafting_table expect: have(crafting_table)==0 in 10s\n<eot>",
        "<res> ok 0s | -crafting_table 1",
        "<think> etabli actif et 3 cobbles, pioche pierre prioritaire\n<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>",
        "<res> ok 1s | +stone_pickaxe 1, -cobblestone 3, -stick 2",
        "<act> mine coal_ore n=3 expect: have(coal)>=+3 in 30s\n<eot>",
        "<res> ok 5s | +coal 3",
        "<act> craft torch n=4 expect: have(torch)>=+4 in 10s\n<eot>",
        "<res> ok 1s | +torch 4, -coal 1, -stick 1",
        "<think> pose torche pour securiser la zone de minage\n<act> place torch expect: ok in 10s\n<eot>",
        "<res> ok 0s | -torch 1",
        "<act> mine iron_ore n=4 expect: have(raw_iron)>=+4 in 40s\n<eot>",
        "<res> ok 6s | +raw_iron 4",
        "<act> mine stone n=8 expect: have(cobblestone)>=+8 in 40s\n<eot>",
        "<res> ok 8s | +cobblestone 8",
        "<act> craft furnace expect: have(furnace)>=+1 in 12s\n<eot>",
        "<res> ok 1s | +furnace 1, -cobblestone 8",
        "<act> place furnace expect: have(furnace)==0 in 10s\n<eot>",
        "<res> ok 0s | -furnace 1",
        "<think> charbon (2) dispo, je fonds les 4 fer brut\n<act> smelt raw_iron n=4 fuel=coal expect: have(iron_ingot)>=+4 in 55s\n<eot>",
        "<res> ok 40s | +iron_ingot 4, -raw_iron 4, -coal 1",
        "<think> 4 fer fondu, pioche fer debloque diamant\n<say> nickel le fer est fondu, pioche fer en poche\n<act> craft iron_pickaxe expect: have(iron_pickaxe)>=+1 in 12s\n<eot>",
        "<res> ok 1s | +iron_ingot -3, +iron_pickaxe 1, -stick 2",
        "<mood proud 0.7>",
    ]
    return {
        "id": "pro_human_unit_caving_01",
        "root_id": "unit_test:caving_01",
        "source": "omega_v7_pro_human_minecraft",
        "sub_source": "unit_test/caving",
        "license": "MIT",
        "split": "train_sft",
        "seed": 342311,
        "category": "caving_iron_diamond",
        "actors": ["Maax", "Sora"],
        "lang": "fr",
        "turns_count": 11,
        "ok_actions": 11,
        "think_count": 4,
        "think_omission_rate": 0.636,
        "text": "\n".join(stream),
        "stream": stream,
        "tokens_est": 520,
    }


def _sample_building_record() -> Dict[str, Any]:
    stream = [
        "<world>\nchantier abri en birch et cobble sur replat ; poser etabli et lumiere\n</world>",
        (
            "<obs>\n"
            "t 1d 18:12 day ; pos (0,83,0) taiga sky ; light 15\n"
            "body hp 20/20 food 20/20 sat 5 armor 0 air ok ; held stone_axe ; worn -/-/-/-\n"
            "inv stone_axe 1, stone_pickaxe 1, birch_planks 56, cobblestone 36, crafting_table 1, torch 4 ; free 30/36\n"
            "blocks\n"
            "$b0 birch_log 2m SW (-1,83,2) tree\n"
            "entities\n"
            "$e0 cow 6m S adult\n"
            "chests\n"
            "</obs>"
        ),
        "<act> mine tag:logs n=3 expect: have(tag:logs)>=+3 in 40s\n<eot>",
        "<res> ok 3s | +birch_log 3",
        "<act> craft birch_planks n=8 expect: have(birch_planks)>=+8 in 12s\n<eot>",
        "<res> ok 1s | +birch_planks 8, -birch_log 2",
        (
            "<think> flat pad and materials ready, defining shelter blueprint\n"
            "<meta> blueprint abri_birch_75 size=(5,4,5) { palette w=birch_planks f=cobblestone ; room w ((0,0,0),(4,3,4)) floor=f door=south roof=flat }\n"
            "<act> build abri_birch_75 at=(3,83,2) facing=south expect: built(abri_birch_75)>=90 in 3m\n"
            "<eot>"
        ),
        "<res> ok 26s | -birch_planks 55, -cobblestone 25",
        "<mood proud 0.7>",
        "<act> place crafting_table expect: have(crafting_table)==0 in 10s\n<eot>",
        "<res> ok 0s | -crafting_table 1",
        "<say> shelter is up and clean, solid roof over our heads\n<act> place torch expect: ok in 10s\n<eot>",
        "<res> ok 0s | -torch 1",
    ]
    return {
        "id": "pro_human_unit_build_01",
        "root_id": "unit_test:build_01",
        "source": "omega_v7_pro_human_minecraft",
        "sub_source": "unit_test/build",
        "license": "MIT",
        "split": "train_sft",
        "seed": 356775,
        "category": "house_building",
        "actors": ["Maax"],
        "lang": "en",
        "turns_count": 5,
        "ok_actions": 5,
        "think_count": 1,
        "think_omission_rate": 0.8,
        "text": "\n".join(stream),
        "stream": stream,
        "tokens_est": 400,
    }


class MockHeliumClient:
    """Deterministic fake Helium backend for fast, zero-network unit testing."""

    def __init__(self, responses_by_call: List[Dict[str, Any]] | None = None) -> None:
        self.model = "gemini-helium-medium"
        self.calls: List[str] = []
        self._responses = list(responses_by_call or [])
        self._idx = 0

    def generate_json(self, prompt: str, *, model_override: str | None = None) -> Dict[str, Any]:
        self.calls.append(prompt)
        if self._responses:
            r = self._responses[min(self._idx, len(self._responses) - 1)]
            self._idx += 1
            return r
        # Dynamically synthesize valid unique annotations matching requested NEED_THINK / NEED_SAY / NEED_MOOD
        call_n = len(self.calls)
        import re as _re

        turns_out: Dict[str, Any] = {}
        is_en = "lang: en" in prompt
        for m in _re.finditer(r"TURN\s+(\d+)\s+\[([a-z_]+)\]\s+=>\s+([^\n]+)", prompt):
            t_idx = m.group(1)
            piv = m.group(2)
            flags = m.group(3)
            entry: Dict[str, Any] = {}
            if "NEED_THINK" in flags:
                if is_en:
                    entry["think"] = f"pivot {piv} step {t_idx} run {call_n} with fresh taiga plan"
                else:
                    entry["think"] = f"etape {piv} tour {t_idx} session {call_n} ressources pretes en sac"
            if "NEED_SAY_COMBAT_SHORT" in flags:
                entry["say"] = "mob devant" if not is_en else "mob incoming"
            elif "NEED_SAY" in flags:
                if is_en:
                    entry["say"] = f"clean setup here, moving on step {t_idx} now"
                else:
                    entry["say"] = f"c est carre j enchane sur la suite du plan {t_idx}"
            if "NEED_MOOD" in flags:
                entry["mood_after"] = {"emotion": "proud", "intensity": 0.7}
            if entry:
                turns_out[t_idx] = entry

        chat_rewrites: Dict[str, str] = {}
        for cm in _re.finditer(r"CHAT\[(\d+)\]\s+<chat\s+[^>]+>\s+([^\n]+)", prompt):
            c_idx = cm.group(1)
            chat_rewrites[c_idx] = (
                "hey chop wood and upgrade tools fast"
                if is_en
                else "vsy on fonce sur le filon et on fond tout direct"
            )
        return {"chat_rewrites": chat_rewrites, "turns": turns_out}

    def stats(self, elapsed_wall_s: float) -> Dict[str, Any]:
        return {
            "model": self.model,
            "calls_total": len(self.calls),
            "calls_ok": len(self.calls),
            "calls_failed": 0,
            "elapsed_wall_s": round(elapsed_wall_s, 3),
        }


class TestProHumanHeliumEnricher(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.decontam = DecontaminationIndex(ROOT)
        cls.validator = DualDslValidator(use_js=True, root=ROOT)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.validator.close()

    # ------------------------------------------------------------------
    # 1. CLI & Model Guard Tests
    # ------------------------------------------------------------------
    def test_agy_command_model_strictly_before_prompt_and_no_claude(self) -> None:
        cmd = build_agy_command("agy.exe", "gemini-helium-medium", "hello prompt")
        self.assertEqual(cmd[0], "agy.exe")
        self.assertLess(cmd.index("--model"), cmd.index("-p"))
        self.assertEqual(cmd[cmd.index("--model") + 1], "gemini-helium-medium")
        self.assertIn("--disable-slash-commands", cmd)
        self.assertIn("--output-format", cmd)
        self.assertEqual(cmd[cmd.index("--output-format") + 1], "text")
        self.assertEqual(cmd[-2:], ["-p", "hello prompt"])

        for bad in ("claude-3-5-sonnet", "openrouter/gemini", "anthropic-opus", "gpt-4o"):
            with self.assertRaises(ValueError):
                validate_helium_model(bad)

    # ------------------------------------------------------------------
    # 2. Lossless Parsing & Round-Trip on Real Pro-Human Data
    # ------------------------------------------------------------------
    def test_roundtrip_identity_on_real_pro_human_episodes(self) -> None:
        self.assertTrue(PRO_HUMAN_JSONL.exists(), f"Missing dataset: {PRO_HUMAN_JSONL}")
        rows = load_jsonl_records([PRO_HUMAN_JSONL])[:25]
        self.assertGreaterEqual(len(rows), 10)
        for rec in rows:
            parsed = parse_episode_stream(rec["stream"])
            rendered = render_episode_stream(parsed)
            ok_g, err_g = verify_ironclad_grounding(rec["stream"], rendered)
            self.assertTrue(ok_g, f"Roundtrip failed on {rec['id']}: {err_g}")
            self.assertEqual("\n".join(rendered), rec["text"], f"Text mismatch on {rec['id']}")

    # ------------------------------------------------------------------
    # 3. Ironclad Grounding Invariants
    # ------------------------------------------------------------------
    def test_ironclad_grounding_detects_every_forbidden_mutation(self) -> None:
        rec = _sample_building_record()
        orig = rec["stream"]

        # Valid mutation: changing <think>, <say>, <mood> ONLY -> MUST PASS
        valid_mod = list(orig)
        valid_mod[6] = valid_mod[6].replace(
            "<think> flat pad and materials ready, defining shelter blueprint",
            "<think> 56 birch planks and cobble set, framing 5x5 shelter",
        )
        valid_mod[8] = "<mood happy 0.6>"
        valid_mod[11] = valid_mod[11].replace(
            "<say> shelter is up and clean, solid roof over our heads",
            "<say> cozy birch cabin is up, dropping a torch inside",
        )
        ok, err = verify_ironclad_grounding(orig, valid_mod)
        self.assertTrue(ok, f"Valid annotation edit falsely rejected: {err}")

        # Forbidden 1: altering <act>
        bad_act = list(orig)
        bad_act[2] = bad_act[2].replace("n=3", "n=4")
        self.assertFalse(verify_ironclad_grounding(orig, bad_act)[0])

        # Forbidden 2: altering <res>
        bad_res = list(orig)
        bad_res[3] = "<res> ok 2s | +birch_log 3"
        self.assertFalse(verify_ironclad_grounding(orig, bad_res)[0])

        # Forbidden 3: altering <obs>
        bad_obs = list(orig)
        bad_obs[1] = bad_obs[1].replace("light 15", "light 14")
        self.assertFalse(verify_ironclad_grounding(orig, bad_obs)[0])

        # Forbidden 4: altering <world>
        bad_world = list(orig)
        bad_world[0] = "<world>\nmodified\n</world>"
        self.assertFalse(verify_ironclad_grounding(orig, bad_world)[0])

        # Forbidden 5: altering <meta> blueprint
        bad_meta = list(orig)
        bad_meta[6] = bad_meta[6].replace("roof=flat", "roof=gable")
        self.assertFalse(verify_ironclad_grounding(orig, bad_meta)[0])

        # Forbidden 6: <say> placed AFTER <act>
        bad_say_order = list(orig)
        bad_say_order[11] = "<act> place torch expect: ok in 10s\n<say> oops after act\n<eot>"
        ok_so, err_so = verify_ironclad_grounding(orig, bad_say_order)
        self.assertFalse(ok_so)
        self.assertIn("say_after_act", err_so)

        # Forbidden 7: <mood> placed INSIDE model turn before <eot>
        bad_mood_loc = list(orig)
        bad_mood_loc[11] = "<say> cabin up\n<act> place torch expect: ok in 10s\n<mood proud 0.7>\n<eot>"
        ok_ml, err_ml = verify_ironclad_grounding(orig, bad_mood_loc)
        self.assertFalse(ok_ml)
        self.assertIn("mood_inside_model_turn", err_ml)

        # Forbidden 8: changing <chat NAME> player name
        cav = _sample_caving_record()
        bad_chat = list(cav["stream"])
        bad_chat[2] = "<chat Milo> nouvelle phrase"
        self.assertFalse(verify_ironclad_grounding(cav["stream"], bad_chat)[0])

    # ------------------------------------------------------------------
    # 4. Strategic Pivot Classification & 55-70% Omission Target
    # ------------------------------------------------------------------
    def test_pivot_plan_hits_55_to_70_omission_rate(self) -> None:
        rng = random.Random(42)
        for T in range(5, 15):
            k = compute_target_think_count(T, rng)
            omit = (T - k) / T
            self.assertGreaterEqual(omit, 0.55 - 1e-9, f"T={T}, k={k}, omit={omit}")
            self.assertLessEqual(omit, 0.70 + 1e-9, f"T={T}, k={k}, omit={omit}")

        cav = _sample_caving_record()
        parsed = parse_episode_stream(cav["stream"])
        plan = plan_episode_enrichment(parsed, cav, random.Random(123))
        self.assertGreaterEqual(plan.expected_omission_rate, 0.55)
        self.assertLessEqual(plan.expected_omission_rate, 0.70)
        # Key human pivots MUST be selected for <think>
        by_piv = {tp.pivot_type: tp for tp in plan.turns}
        self.assertTrue(by_piv["stone_upgrade"].need_think)
        self.assertTrue(by_piv["iron_upgrade"].need_think)
        self.assertTrue(by_piv["smelt_iron"].need_think)
        self.assertTrue(by_piv["torch_cave"].need_think)
        # Routine steps MUST omit <think>
        for tp in plan.turns:
            if tp.pivot_type == "routine":
                self.assertFalse(tp.need_think)

    # ------------------------------------------------------------------
    # 5. Think Length, Anti-Cliché, Persona & Decontamination Gates
    # ------------------------------------------------------------------
    def test_rejects_cliches_bad_length_corporate_say_and_bench_leaks(self) -> None:
        rec = _sample_caving_record()
        parsed = parse_episode_stream(rec["stream"])
        plan = plan_episode_enrichment(parsed, rec, random.Random(7))
        tracker = ClicheTracker(expected_total_thinks=50, max_share=0.005)

        def _make_base_resp() -> Dict[str, Any]:
            turns = {}
            for tp in plan.turns:
                d: Dict[str, Any] = {}
                if tp.need_think:
                    d["think"] = f"plan {tp.pivot_type} nuit light quatre avec pioche rapide"
                if tp.need_say:
                    d["say"] = "vsy je gere le filon et j eclaire la galerie"
                if tp.need_mood:
                    d["mood_after"] = {"emotion": "proud", "intensity": 0.7}
                if d:
                    turns[str(tp.turn_idx)] = d
            return {"chat_rewrites": {"0": "vsy mine le fer et fais un four"}, "turns": turns}

        # Valid response passes
        ok, _, thinks, _, err = apply_helium_annotations(
            parsed, plan, _make_base_resp(), canon_lang="fr", cliche_tracker=tracker
        )
        self.assertTrue(ok, f"Expected valid response to pass, got: {err}")
        for th in thinks:
            tc = think_token_count(th)
            self.assertGreaterEqual(tc, 6)
            self.assertLessEqual(tc, 16)

        # Too-short think rejected (< 6 tokens)
        bad_short = _make_base_resp()
        first_th_idx = next(str(tp.turn_idx) for tp in plan.turns if tp.need_think)
        bad_short["turns"][first_th_idx]["think"] = "pioche pierre"
        ok_s, _, _, _, err_s = apply_helium_annotations(
            parsed, plan, bad_short, canon_lang="fr", cliche_tracker=tracker
        )
        self.assertFalse(ok_s)
        self.assertIn("tokens_out_of_range", err_s)

        # Too-long think rejected (> 16 tokens)
        bad_long = _make_base_resp()
        bad_long["turns"][first_th_idx]["think"] = (
            "je vais maintenant reflechir longuement au fait que j ai trois pierres dans mon inventaire et que je dois absolument fabriquer une pioche"
        )
        ok_l, _, _, _, err_l = apply_helium_annotations(
            parsed, plan, bad_long, canon_lang="fr", cliche_tracker=tracker
        )
        self.assertFalse(ok_l)

        # Corporate cliché in <say> rejected
        bad_corp = _make_base_resp()
        first_sy_idx = next(str(tp.turn_idx) for tp in plan.turns if tp.need_say)
        bad_corp["turns"][first_sy_idx]["say"] = "Bien sur ! Je serais ravi de miner du fer pour vous."
        ok_c, _, _, _, err_c = apply_helium_annotations(
            parsed, plan, bad_corp, canon_lang="fr", cliche_tracker=tracker
        )
        self.assertFalse(ok_c)
        self.assertIn("banned_corporate", err_c)

        # Emoji in <say> rejected
        bad_emoji = _make_base_resp()
        bad_emoji["turns"][first_sy_idx]["say"] = "super pioche en fer 🔥"
        ok_e, _, _, _, err_e = apply_helium_annotations(
            parsed, plan, bad_emoji, canon_lang="fr", cliche_tracker=tracker
        )
        self.assertFalse(ok_e)
        self.assertIn("emoji", err_e)

        # Reserved bench player name in <say> rejected
        bad_leak = _make_base_resp()
        bad_leak["turns"][first_sy_idx]["say"] = "ok Lina je mine le fer direct"
        ok_lk, _, _, _, err_lk = apply_helium_annotations(
            parsed, plan, bad_leak, canon_lang="fr", cliche_tracker=tracker
        )
        self.assertFalse(ok_lk)
        self.assertIn("reserved_player", err_lk)

        # Duplicate normalized <think> rejected after commit
        tracker.commit(thinks)
        ok_dup, _, _, _, err_dup = apply_helium_annotations(
            parsed, plan, _make_base_resp(), canon_lang="fr", cliche_tracker=tracker
        )
        self.assertFalse(ok_dup)
        self.assertIn("cliche_cap_exceeded", err_dup)

    # ------------------------------------------------------------------
    # 6. Dual Python + JS Parser Validation on Enriched Blueprint Episode
    # ------------------------------------------------------------------
    def test_enrich_single_episode_dual_py_js_and_decontam(self) -> None:
        mock = MockHeliumClient()
        tracker = ClicheTracker(expected_total_thinks=50, max_share=0.005)
        for rec in (_sample_caving_record(), _sample_building_record()):
            ok, enr, reason = enrich_single_episode(
                rec,
                mock,
                self.validator,
                self.decontam,
                tracker,
                ["vsy ramene toi au spawn stp", "c est carre jai 4 fer brut"],
                rng_seed=99,
            )
            self.assertTrue(ok, f"Enrichment failed on {rec['id']}: {reason}")
            assert enr is not None
            self.assertTrue(verify_ironclad_grounding(rec["stream"], enr["stream"])[0])
            ok_p, err_p, n_turns = validate_episode_dual_dsl(enr["stream"], self.validator)
            self.assertTrue(ok_p, f"Dual DSL failed: {err_p}")
            self.assertEqual(n_turns, rec["turns_count"])
            self.assertTrue(self.decontam.check_record(enr)["ok"])
            self.assertEqual(self.validator.parity_mismatches, 0)

    # ------------------------------------------------------------------
    # 7. Parallel Pipeline + Checkpointed Resume Idempotency
    # ------------------------------------------------------------------
    def test_parallel_run_and_resume_idempotency(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            in_path = td_p / "pro_human_m2x_episodes.jsonl"
            out_dir = td_p / "enriched"
            recs = [_sample_caving_record(), _sample_building_record()]
            with in_path.open("w", encoding="utf-8") as fh:
                for r in recs:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")

            mock1 = MockHeliumClient()
            rep1 = run_enrichment(
                input_paths=[in_path],
                out_dir=out_dir,
                model="gemini-helium-medium",
                workers=2,
                resume=False,
                backend=mock1,
                use_js_parser=True,
            )
            self.assertEqual(rep1["episodes"]["final_enriched_count"], 2)
            self.assertEqual(rep1["grounding_audit"]["ironclad_grounding_failures"], 0)
            self.assertEqual(rep1["parser_audit"]["dsl_episode_failures"], 0)
            self.assertEqual(rep1["parser_audit"]["py_js_parity_mismatches"], 0)
            self.assertTrue(rep1["decontamination_audit"]["zero_leak_verified"])
            self.assertTrue(rep1["cognitive_quality"]["cliche_cap_ok"])
            self.assertEqual(len(mock1.calls), 2)

            # Resume run MUST skip all 2 already-enriched episodes with 0 new LLM calls!
            mock2 = MockHeliumClient()
            rep2 = run_enrichment(
                input_paths=[in_path],
                out_dir=out_dir,
                model="gemini-helium-medium",
                workers=2,
                resume=True,
                backend=mock2,
                use_js_parser=True,
            )
            self.assertEqual(rep2["episodes"]["final_enriched_count"], 2)
            self.assertEqual(rep2["episodes"]["newly_enriched_this_run"], 0)
            self.assertEqual(len(mock2.calls), 0)

    # ------------------------------------------------------------------
    # 8. Input Discovery & Stratified Selection
    # ------------------------------------------------------------------
    def test_discover_and_stratified_selection(self) -> None:
        files = discover_input_files(None, root=ROOT)
        self.assertTrue(any(f.name == "pro_human_m2x_episodes.jsonl" for f in files))
        rows = load_jsonl_records(files)
        picked = select_episodes_to_enrich(rows, limit=10, sample_mode="stratified", rng_seed=20261220)
        self.assertEqual(len(picked), 10)
        cats = {r["category"] for r in picked}
        langs = {r["lang"] for r in picked}
        # Stratified 10-episode pick covers all 6 human gameplay categories and multiple languages!
        self.assertGreaterEqual(len(cats), 5)
        self.assertGreaterEqual(len(langs), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
