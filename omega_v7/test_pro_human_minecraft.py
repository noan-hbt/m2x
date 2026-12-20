"""Tests for M2X OMEGA v7.1 Pro Human Minecraft Gameplay Harvester & M2X DSL v3 Serializer.

Verifies:
  1. OpenAI VPT `.jsonl` symbolic macro-action & human timing heuristic extraction.
  2. HuggingFace `dami2106/Minecraft-Skill-Data` frame-to-macro parser.
  3. Rust `m2x_sim.World` grounded replay across all 6 gameplay categories
     (early_progression, caving_iron_diamond, house_building, combat_survival,
     farming_ranching, death_recovery).
  4. 100% Python (`dsl/parse.py`) AND Node.js (`dsl/parse.js`) parser parity on all turns.
  5. `<say>` ALWAYS before `<act>`, `<obs>` present, `<think>` omitted on routine turns.
  6. 0% benchmark leakage on the real harvested dataset (`data/omega_v7/pro_human/`)
     via `omega_v7.decontamination.DecontaminationIndex`.

Run with:
    sim/.venv/Scripts/python.exe omega_v7/test_pro_human_minecraft.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "dsl") not in sys.path:
    sys.path.insert(0, str(ROOT / "dsl"))
if str(ROOT / "sim") not in sys.path:
    sys.path.insert(0, str(ROOT / "sim"))

import parse as dsl_parse  # noqa: E402
from omega_v7.cognitive_pilot import sheet_ctx  # noqa: E402
from omega_v7.collect_pro_human_minecraft import (  # noqa: E402
    PRO_HUMAN_SEED_MAX,
    PRO_HUMAN_SEED_MIN,
    parse_skill_data_lines,
    parse_vpt_jsonl_lines,
    replay_human_macro_to_m2x,
    verify_turns_with_js_parser,
)
from omega_v7.decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    SAFE_TRAIN_PLAYERS,
    is_reserved_seed,
    is_valid_train_seed,
)

PRO_HUMAN_DIR = ROOT / "data" / "omega_v7" / "pro_human"

_CORPORATE_RE = re.compile(
    r"(bien sur\s*!|n['’]?hesite pas|absolument|je serais ravi|autre chose\s*\?|as an ai|certainly\s*!)",
    re.IGNORECASE,
)


def _extract_turns_with_ctx(stream: List[str]) -> List[Dict[str, Any]]:
    """Reconstruct `(turn_text, ctx)` pairs from a serialized M2X stream list."""
    out: List[Dict[str, Any]] = []
    prefix: List[str] = []
    known: Dict[str, set] = {"places": set(), "routines": set(), "blueprints": set()}

    for chunk in stream:
        if "<eot>" in chunk:
            ctx = sheet_ctx(prefix, state=None, known=known)
            out.append({"turn": chunk, "ctx": ctx})
            # Track any blueprint / place defined in <meta>
            for ln in chunk.splitlines():
                m_bp = re.match(r"<meta>\s+blueprint\s+([a-z0-9_]+)", ln.strip())
                if m_bp:
                    known["blueprints"].add(m_bp.group(1))
                m_mk = re.match(r"<meta>\s+mark\s+([a-z0-9_]+)", ln.strip())
                if m_mk:
                    known["places"].add(m_mk.group(1))
        prefix.append(chunk)
    return out


class TestVptAndSkillParsers(unittest.TestCase):
    def test_vpt_jsonl_parser_extracts_full_progression_and_heuristics(self) -> None:
        ticks = [
            {
                "tick": 0, "ypos": 72.0, "inventory": [], "stats": {},
            },
            {
                "tick": 100, "ypos": 72.0,
                "inventory": [{"type": "oak_log", "quantity": 5}],
                "stats": {"minecraft.mine_block:minecraft.oak_log": 5},
            },
            {
                "tick": 160, "ypos": 72.0,
                "inventory": [
                    {"type": "oak_planks", "quantity": 12},
                    {"type": "crafting_table", "quantity": 1},
                    {"type": "stick", "quantity": 4},
                ],
                "stats": {
                    "minecraft.mine_block:minecraft.oak_log": 5,
                    "minecraft.craft_item:minecraft.oak_planks": 16,
                    "minecraft.craft_item:minecraft.crafting_table": 1,
                    "minecraft.craft_item:minecraft.stick": 4,
                },
            },
            {
                "tick": 220, "ypos": 71.0,
                "inventory": [{"type": "wooden_pickaxe", "quantity": 1}, {"type": "stick", "quantity": 2}],
                "stats": {
                    "minecraft.mine_block:minecraft.oak_log": 5,
                    "minecraft.craft_item:minecraft.oak_planks": 16,
                    "minecraft.craft_item:minecraft.crafting_table": 1,
                    "minecraft.craft_item:minecraft.stick": 4,
                    "minecraft.use_item:minecraft.crafting_table": 1,
                    "minecraft.craft_item:minecraft.wooden_pickaxe": 1,
                },
            },
            {
                "tick": 320, "ypos": 61.0,  # descended 10 blocks!
                "inventory": [
                    {"type": "wooden_pickaxe", "quantity": 1},
                    {"type": "cobblestone", "quantity": 3},
                    {"type": "stick", "quantity": 2},
                ],
                "stats": {
                    "minecraft.mine_block:minecraft.oak_log": 5,
                    "minecraft.craft_item:minecraft.oak_planks": 16,
                    "minecraft.craft_item:minecraft.crafting_table": 1,
                    "minecraft.craft_item:minecraft.stick": 4,
                    "minecraft.use_item:minecraft.crafting_table": 1,
                    "minecraft.craft_item:minecraft.wooden_pickaxe": 1,
                    "minecraft.mine_block:minecraft.stone": 3,
                },
            },
            {
                "tick": 360, "ypos": 61.0,
                "inventory": [{"type": "stone_pickaxe", "quantity": 1}, {"type": "iron_ore", "quantity": 3}],
                "stats": {
                    "minecraft.mine_block:minecraft.oak_log": 5,
                    "minecraft.craft_item:minecraft.oak_planks": 16,
                    "minecraft.craft_item:minecraft.crafting_table": 1,
                    "minecraft.craft_item:minecraft.stick": 4,
                    "minecraft.use_item:minecraft.crafting_table": 1,
                    "minecraft.craft_item:minecraft.wooden_pickaxe": 1,
                    "minecraft.mine_block:minecraft.stone": 3,
                    "minecraft.craft_item:minecraft.stone_pickaxe": 1,
                    "minecraft.mine_block:minecraft.iron_ore": 3,
                    "minecraft.use_item:minecraft.torch": 2,
                    "minecraft.use_item:minecraft.cooked_beef": 1,
                    "minecraft.kill_entity:minecraft.zombie": 1,
                },
            },
            {
                "tick": 460, "ypos": 50.0,
                "inventory": [{"type": "stone_pickaxe", "quantity": 1}, {"type": "iron_ingot", "quantity": 3}],
                "stats": {
                    "minecraft.mine_block:minecraft.oak_log": 5,
                    "minecraft.craft_item:minecraft.oak_planks": 16,
                    "minecraft.craft_item:minecraft.crafting_table": 1,
                    "minecraft.craft_item:minecraft.stick": 4,
                    "minecraft.use_item:minecraft.crafting_table": 1,
                    "minecraft.craft_item:minecraft.wooden_pickaxe": 1,
                    "minecraft.mine_block:minecraft.stone": 3,
                    "minecraft.craft_item:minecraft.stone_pickaxe": 1,
                    "minecraft.mine_block:minecraft.iron_ore": 3,
                    "minecraft.use_item:minecraft.torch": 2,
                    "minecraft.use_item:minecraft.cooked_beef": 1,
                    "minecraft.kill_entity:minecraft.zombie": 1,
                    "minecraft.custom:minecraft.interact_with_furnace": 1,
                },
            },
        ]
        lines = [json.dumps(t) for t in ticks]
        rec = parse_vpt_jsonl_lines(
            lines,
            source_id="unit_test_vpt_01",
            provenance_url="https://openaipublic.blob.core.windows.net/minecraft-rl/test.jsonl",
            sample_stride=1,
        )
        self.assertIsNotNone(rec)
        assert rec is not None
        ops = [(m["op"], m["target"]) for m in rec["macros"]]
        self.assertIn(("mine", "oak_log"), ops)
        self.assertIn(("craft", "wooden_pickaxe"), ops)
        self.assertIn(("craft", "stone_pickaxe"), ops)
        self.assertIn(("mine", "iron_ore"), ops)
        self.assertIn(("place", "torch"), ops)
        self.assertIn(("eat", "cooked_beef"), ops)
        self.assertIn(("fight", "zombie"), ops)
        self.assertIn(("smelt", "raw_iron"), ops)
        self.assertIn(("descend", "y_61"), ops)

        h = rec["heuristics"]
        self.assertEqual(h["torches_placed"], 2)
        self.assertEqual(h["foods_eaten"], 1)
        self.assertEqual(h["hostile_kills"], 1)
        self.assertEqual(h["ores_mined"], 3)
        self.assertEqual(h["smelted_items"].get("iron_ingot"), 3)
        self.assertEqual(h["stone_upgrade_cobble_count"], 6)  # 3 in prev_inv + 3 consumed

    def test_skill_data_parser(self) -> None:
        raw_frames = (
            ["log"] * 40 + ["planks"] * 10 + ["crafting_table"] * 8 + ["stick"] * 6
            + ["wooden_pickaxe"] * 10 + ["dirt"] * 15 + ["cobblestone"] * 50
            + ["stone_pickaxe"] * 10 + ["coal"] * 20 + ["torch"] * 6
            + ["iron_ore"] * 25 + ["furnace"] * 8 + ["iron_ingot"] * 30
        )
        rec = parse_skill_data_lines(
            raw_frames,
            source_id="iron_ingot_unit_01",
            provenance_url="https://huggingface.co/datasets/dami2106/Minecraft-Skill-Data",
            task_folder="iron_ingot",
        )
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(rec["category"], "caving_iron_diamond")
        ops = [(m["op"], m["target"]) for m in rec["macros"]]
        self.assertIn(("craft", "stone_pickaxe"), ops)
        self.assertIn(("mine", "iron_ore"), ops)
        self.assertIn(("smelt", "raw_iron"), ops)


class TestRustReplayAllCategories(unittest.TestCase):
    def test_replay_all_six_categories_python_and_js_valid(self) -> None:
        sample_traces = [
            {
                "source": "openai_vpt_contractor",
                "sub_source": "unit_early",
                "license": "MIT",
                "source_id": "cat_early_1",
                "provenance_url": "https://example.org/early",
                "category": "early_progression",
                "macros": [
                    {"op": "mine", "target": "oak_log", "n": 5},
                    {"op": "craft", "target": "stone_pickaxe", "n": 1},
                    {"op": "craft", "target": "stone_axe", "n": 1},
                    {"op": "mine", "target": "coal_ore", "n": 2},
                ],
                "heuristics": {"stone_upgrade_cobble_count": 3, "max_tier": 2},
            },
            {
                "source": "openai_vpt_contractor",
                "sub_source": "unit_caving",
                "license": "MIT",
                "source_id": "cat_caving_1",
                "provenance_url": "https://example.org/caving",
                "category": "caving_iron_diamond",
                "macros": [
                    {"op": "mine", "target": "coal_ore", "n": 3},
                    {"op": "mine", "target": "iron_ore", "n": 4},
                    {"op": "smelt", "target": "raw_iron", "n": 3},
                    {"op": "mine", "target": "diamond_ore", "n": 2},
                ],
                "heuristics": {"max_tier": 3, "torches_placed": 4},
            },
            {
                "source": "openai_vpt_contractor",
                "sub_source": "unit_house",
                "license": "MIT",
                "source_id": "cat_house_1",
                "provenance_url": "https://example.org/house",
                "category": "house_building",
                "macros": [
                    {"op": "mine", "target": "oak_log", "n": 6},
                    {"op": "place", "target": "oak_planks", "n": 40},
                ],
                "heuristics": {"build_blocks_placed": 40, "max_tier": 2},
            },
            {
                "source": "openai_vpt_contractor",
                "sub_source": "unit_combat",
                "license": "MIT",
                "source_id": "cat_combat_1",
                "provenance_url": "https://example.org/combat",
                "category": "combat_survival",
                "macros": [
                    {"op": "eat", "target": "cooked_beef", "n": 1},
                    {"op": "fight", "target": "zombie", "n": 1},
                ],
                "heuristics": {"mobs_killed": {"zombie": 1}, "foods_eaten": 1, "hostile_kills": 1},
            },
            {
                "source": "openai_vpt_contractor",
                "sub_source": "unit_farm",
                "license": "MIT",
                "source_id": "cat_farm_1",
                "provenance_url": "https://example.org/farm",
                "category": "farming_ranching",
                "macros": [
                    {"op": "fight", "target": "cow", "n": 2},
                    {"op": "smelt", "target": "beef", "n": 2},
                ],
                "heuristics": {"passive_kills": 2},
            },
            {
                "source": "openai_vpt_contractor",
                "sub_source": "unit_death",
                "license": "MIT",
                "source_id": "cat_death_1",
                "provenance_url": "https://example.org/death",
                "category": "death_recovery",
                "macros": [
                    {"op": "died", "target": "death", "n": 1},
                    {"op": "mine", "target": "oak_log", "n": 4},
                    {"op": "craft", "target": "stone_pickaxe", "n": 1},
                ],
                "heuristics": {"deaths": 1, "stone_upgrade_cobble_count": 3},
            },
        ]

        results = []
        decontam = DecontaminationIndex(root=ROOT)
        for tr in sample_traces:
            out = replay_human_macro_to_m2x(tr, variant_idx=0)
            self.assertIsNotNone(out, f"Replay returned None for category {tr['category']}")
            assert out is not None
            ep, turns = out
            results.append((ep, turns))

            # Seed & player hygiene
            self.assertTrue(PRO_HUMAN_SEED_MIN <= ep["seed"] <= PRO_HUMAN_SEED_MAX)
            self.assertFalse(is_reserved_seed(ep["seed"]))
            self.assertTrue(is_valid_train_seed(ep["seed"], "sft"))
            for act_name in ep["actors"]:
                if act_name != "Maax":
                    self.assertIn(act_name, SAFE_TRAIN_PLAYERS)
                    self.assertNotIn(act_name, RESERVED_PLAYER_NAMES)

            # Must contain authentic <obs>...</obs> and at least 2 <res> ok
            self.assertIn("<obs>", ep["text"])
            self.assertIn("</obs>", ep["text"])
            self.assertGreaterEqual(ep["ok_actions"], 2)

            # Check <say> ALWAYS before <act> and Python parse_turn OK
            for turn_text, ctx in turns:
                p = dsl_parse.parse_turn(turn_text, ctx)
                self.assertTrue(p["ok"], f"Python parse failed: {p} on {turn_text}")
                lines = [l.strip() for l in turn_text.splitlines() if l.strip()]
                say_idxs = [i for i, l in enumerate(lines) if l.startswith("<say")]
                act_idxs = [i for i, l in enumerate(lines) if l.startswith("<act>")]
                if say_idxs and act_idxs:
                    self.assertLess(max(say_idxs), min(act_idxs), f"<say> must precede <act>: {turn_text}")
                for i in say_idxs:
                    self.assertIsNone(_CORPORATE_RE.search(lines[i]), f"Corporate cliché in <say>: {lines[i]}")

            # Decontamination check
            chk = decontam.check_record(ep)
            self.assertTrue(chk["ok"], f"Leakage detected: {chk['reasons']}")

        # Batch JS parser parity check
        passed, js_rep = verify_turns_with_js_parser(results)
        self.assertEqual(js_rep["failed_turns"], 0, f"JS parser failures: {js_rep['bad_samples']}")
        self.assertEqual(len(passed), len(sample_traces))


class TestRealHarvestedDatasetAudit(unittest.TestCase):
    def test_real_harvested_outputs_exist_and_are_100pct_clean(self) -> None:
        manifest_p = PRO_HUMAN_DIR / "manifest.json"
        raw_p = PRO_HUMAN_DIR / "raw_human_macros.jsonl"
        eps_p = PRO_HUMAN_DIR / "pro_human_m2x_episodes.jsonl"

        self.assertTrue(manifest_p.exists(), f"Missing {manifest_p}")
        self.assertTrue(raw_p.exists(), f"Missing {raw_p}")
        self.assertTrue(eps_p.exists(), f"Missing {eps_p}")

        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        self.assertGreater(manifest["raw_human_traces_parsed"], 50, "Expected >= 50 real downloaded human traces")
        self.assertGreater(manifest["verified_accepted_episodes"], 50, "Expected >= 50 verified M2X episodes")
        self.assertEqual(manifest["bench_leaks_count"], 0)
        self.assertEqual(manifest["js_parser_verification"]["failed_turns"], 0)
        self.assertEqual(manifest["js_parser_verification"]["js_pass_rate_pct"], 100.0)

        # Verify OpenAI VPT real contractor traces were actually downloaded
        raw_by_src = manifest.get("raw_traces_by_source", {})
        self.assertGreater(raw_by_src.get("openai_vpt_contractor", 0), 0, "Expected real OpenAI VPT traces")

        # Independently audit EVERY episode in pro_human_m2x_episodes.jsonl
        decontam = DecontaminationIndex(root=ROOT)
        all_js_payload: List[Dict[str, Any]] = []
        ep_count = 0
        total_turns = 0
        total_thinks = 0

        with eps_p.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                if not raw.strip():
                    continue
                ep = json.loads(raw)
                ep_count += 1

                # Decontam 0% leak check
                chk = decontam.check_record(ep)
                self.assertTrue(chk["ok"], f"Line {line_no} failed decontamination: {chk['reasons']}")
                self.assertFalse(is_reserved_seed(ep["seed"]))

                # Verify real provenance URL
                self.assertTrue(str(ep.get("provenance_url", "")).startswith("https://"))

                # Verify <obs> present
                self.assertIn("<obs>", ep["text"])
                self.assertIn("</obs>", ep["text"])

                # Extract and verify EVERY turn with Python parser + prepare batch JS check
                turns = _extract_turns_with_ctx(ep["stream"])
                self.assertGreaterEqual(len(turns), 2)
                for ti, item in enumerate(turns):
                    turn_text = item["turn"]
                    ctx = item["ctx"]
                    total_turns += 1
                    p = dsl_parse.parse_turn(turn_text, ctx)
                    self.assertTrue(p["ok"], f"Ep {ep['id']} turn {ti} failed Python parser: {p}")

                    lines = [l.strip() for l in turn_text.splitlines() if l.strip()]
                    if any(l.startswith("<think>") for l in lines):
                        total_thinks += 1
                    say_idxs = [i for i, l in enumerate(lines) if l.startswith("<say")]
                    act_idxs = [i for i, l in enumerate(lines) if l.startswith("<act>")]
                    if say_idxs and act_idxs:
                        self.assertLess(max(say_idxs), min(act_idxs))

                    all_js_payload.append({"ep_idx": ep_count - 1, "turn_idx": ti, "turn": turn_text, "ctx": ctx})

        self.assertEqual(ep_count, manifest["verified_accepted_episodes"])

        # Check OMEGA v7 think omission rate (~55-75% omitted on routine steps)
        omit_rate = 1.0 - (total_thinks / max(1, total_turns))
        self.assertGreaterEqual(omit_rate, 0.45, f"Too many <think> lines (omit_rate={omit_rate:.3f})")
        self.assertLessEqual(omit_rate, 0.90, f"Too few <think> lines (omit_rate={omit_rate:.3f})")

        # Independent Node.js `dsl/parse.js` verification across 100% of serialized turns
        js_code = """
        const fs = require('fs');
        const { parseTurn } = require('./dsl/parse.js');
        const items = JSON.parse(fs.readFileSync(0, 'utf8'));
        let fails = 0;
        const bad = [];
        for (const it of items) {
          const r = parseTurn(it.turn, it.ctx);
          if (!r.ok) { fails++; if (bad.length < 5) bad.push({ep: it.ep_idx, t: it.turn_idx, err: r.error}); }
        }
        process.stdout.write(JSON.stringify({total: items.length, fails, bad}));
        """
        proc = subprocess.run(
            ["node", "-e", js_code],
            input=json.dumps(all_js_payload, ensure_ascii=False),
            text=True,
            encoding="utf-8",
            capture_output=True,
            cwd=ROOT,
            check=True,
        )
        js_res = json.loads(proc.stdout)
        self.assertEqual(js_res["fails"], 0, f"JS parser failed on harvested corpus: {js_res['bad']}")
        self.assertEqual(js_res["total"], total_turns)


if __name__ == "__main__":
    unittest.main(verbosity=2)
