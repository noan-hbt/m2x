#!/usr/bin/env python3
"""Unit & integration tests for 100x-Diversity `datagen/omni_sim_scale.py`.

Verifies:
  1. Real Rust `sim/m2x` closed-loop execution across ALL 24 gameplay domains:
     - Full `diversity_nlp.py` + `diversity_worlds.py` integration
     - `<world>` biome/structure/cast headers, `<mem v=1>`, `<obs>`, `<res>`
     - 0 Decontam-N leaks & 100% `dsl/parse.py` valid turns
     - Grounded `<think>` strictly < 40 tokens
  2. Real Rust execution of Nether barter/blaze, Stronghold 2-ray triangulation,
     End crystal/dragon combat, and `no_target_known -> explore` recovery (masked).
  3. Continuous 100-200 turn Multi-Day Survival Arc (`plan_multiday_arc`) with
     3-5 `<ev> context_reset` wipes & `<mem v=1>` continuity across days.
  4. Pre-tokenized binary MMap shard writer + reader roundtrip integrity
     (`ids.u32`, `wts.u8` in {0, 1, 3}, `pos.u16` per-doc reset, zero doc-start bleed,
      multi-shard rollover, masked fault turns = 0, `<think>` `inv:/hand:/need:` = 3).
  5. Hard Anti-Dominance Re-Filter on BOTH `.jsonl` AND `.jsonl.gz` (`--include-existing`):
     adversarial 90% `stone_pickaxe` + leaked + invalid rows -> enforces
     `stone_pickaxe <= 0.03`, 0 leaks, 0 invalid DSL.
  6. Hard Anti-Duplication & Anti-Bloat Gate (`action_skeleton_hash`, 64-bit 6-gram
     `SimHash`, tightened `validate_manifest_assertions`).
  7. Contrastive minimal-flip A/B pairs (0 leaks, 100% `dsl/parse.py` valid).
  8. 300-episode multi-worker smoke shard build (with `.jsonl.gz` `--include-existing`):
     - ALL 24 domains covered (`max_domain_share <= 0.10`, `domain_entropy_bits >= 4.4`)
     - `unique_chat_ratio >= 0.95`, `unique_action_skeleton_ratio >= 0.90`
     - `gzip_compression_ratio` significantly lower than legacy `6.51x`
     - `stone_pickaxe_craft_share <= 0.03`, `max_single_craft_share <= 0.05`
     - `0` Decontam-N leaks, `0` `parse_py_invalid`
     - Fast multi-worker throughput (`>= 100k tok/s` on 4 cores).
"""

from __future__ import annotations

import gzip
import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "dsl"), str(ROOT / "sim")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse as dsl_parse  # noqa: E402
from datagen.diversity_nlp import count_compact_tokens  # noqa: E402
from lumen.decontam_69 import assert_zero_leak  # noqa: E402
from datagen.omni_sim_scale import (  # noqa: E402
    AntiBloatQualityGate,
    AntiDominanceFilter,
    DOMAINS,
    FastDeterministicTokenizer,
    MMapShardReader,
    MMapShardWriter,
    build_omni_shards,
    compute_simhash64,
    compute_weighted_char_spans,
    extract_model_turns_from_text,
    generate_contrastive_pair,
    generate_sim_episode,
    run_d02_full_nether,
    run_d03_stronghold_end,
    run_d10_exploration_nav,
    stream_filtered_existing_jsonl,
    tokenize_record_tekken_safe,
    validate_manifest_assertions,
)


class TestOmniSimScale(unittest.TestCase):
    def test_01_real_rust_sim_all_24_domains_and_grounded_think(self) -> None:
        """All 24 domains run real closed-loop Rust `World(seed)` trajectories with 0 leaks, <40-tok think & 100% parse.py valid."""
        self.assertEqual(len(DOMAINS), 24)
        for idx, dom in enumerate(DOMAINS):
            rec = generate_sim_episode(idx, domain=dom, min_turns=16, max_turns=22)
            self.assertEqual(rec["domain"], dom)
            self.assertGreaterEqual(rec["turns"], 15, f"{dom} had too few turns: {rec['turns']}")
            self.assertIn("<mem v=1", rec["text"])
            self.assertIn("<obs>", rec["text"])
            self.assertIn("<res>", rec["text"])
            self.assertIn(f"biome={rec['biome']}", rec["text"])
            self.assertIn(f"structure={rec['structure']}", rec["text"])
            self.assertTrue(rec["chats"], f"{dom} should emit high-entropy chats")
            assert_zero_leak({k: v for k, v in rec.items() if not k.startswith("_")})

            ctx = {}
            turns = extract_model_turns_from_text(rec["text"])
            self.assertEqual(len(turns), rec["turns"])
            for t in turns:
                think_ln = next((ln for ln in t.splitlines() if ln.startswith("<think>")), "")
                self.assertTrue(think_ln, f"Missing <think> in {dom}")
                self.assertLess(
                    count_compact_tokens(think_ln),
                    40,
                    f"<think> exceeded 40 tokens in {dom}: {think_ln}",
                )
                p = dsl_parse.parse_turn(t, ctx)
                self.assertTrue(p.get("ok"), f"parse.py failed on {dom}: {p.get('error')} | {t}")
                for seg in p["ast"]:
                    if seg.get("seg") == "meta" and "stmt" in seg:
                        dsl_parse.apply_meta(ctx, seg["stmt"])

    def test_02_nether_stronghold_end_and_no_target_explore(self) -> None:
        """Verify REAL Rust `sim/m2x` execution of Nether barter/blaze, Stronghold eye throw, End crystal/dragon, and no_target_known -> explore."""
        saw_barter = False
        saw_blaze = False
        saw_nether_dim = False
        for k in range(8):
            rng = random.Random(1000 + k)
            rec = run_d02_full_nether(k, 2001000 + k, "fr", rng, 16)
            txt = rec["text"]
            if "barter " in txt and "<res> ok" in txt:
                saw_barter = True
            if "fight #blaze" in txt and "blaze_rod" in txt:
                saw_blaze = True
            if "dim=nether" in txt or "dim nether" in txt or "entered nether" in txt:
                saw_nether_dim = True
        self.assertTrue(saw_barter, "Expected real Rust Nether Piglin barter execution")
        self.assertTrue(saw_blaze, "Expected real Rust Nether Fortress Blaze combat execution")
        self.assertTrue(saw_nether_dim, "Expected real Rust Nether dimension execution")

        saw_eye = False
        saw_crystal = False
        saw_dragon = False
        for k in range(12):
            rng = random.Random(2000 + k)
            rec = run_d03_stronghold_end(k, 2002000 + k, "en", rng, 16)
            txt = rec["text"]
            if "throw ender_eye" in txt and "stronghold " in txt:
                saw_eye = True
            if "shoot #end_crystal" in txt and "end_crystal destroyed" in txt:
                saw_crystal = True
            if "ender_dragon" in txt and ("bed exploded" in txt or "fight #ender_dragon" in txt or "shoot #ender_dragon" in txt):
                saw_dragon = True
        self.assertTrue(saw_eye, "Expected real Rust `throw ender_eye` stronghold bearing")
        self.assertTrue(saw_crystal, "Expected real Rust `shoot #end_crystal` destruction")
        self.assertTrue(saw_dragon, "Expected real Rust `ender_dragon` combat")

        rng = random.Random(3001)
        rec_nav = run_d10_exploration_nav(10, 2003001, "fr", rng, 16)
        self.assertIn("no_target_known", rec_nav["text"])
        self.assertIn("<act> explore ", rec_nav["text"])
        self.assertGreaterEqual(rec_nav["masked_turns"], 1, "Failed no_target_known probe should be masked")
        idx_ntk = rec_nav["text"].index("no_target_known")
        idx_exp = rec_nav["text"].index("<act> explore ", idx_ntk)
        self.assertGreater(idx_exp, idx_ntk)

    def test_03_continuous_multiday_survival_arc_100_plus_turns(self) -> None:
        """Verify continuous 100-150 turn Multi-Day Survival Arc with 3-5 `<ev> context_reset` wipes & `<mem v=1>` recall."""
        rec = generate_sim_episode(19, force_multiday=True)
        self.assertTrue(rec["is_multiday_arc"])
        self.assertGreaterEqual(rec["turns"], 100)
        self.assertGreaterEqual(rec["context_resets"], 3)
        self.assertLessEqual(rec["context_resets"], 5)
        self.assertIn("<ev> context_reset", rec["text"])
        for mem_tok in ("@home:", "@portal:", "@fortress:", "EYES ", "@last_death=", "STORE "):
            self.assertIn(mem_tok, rec["text"], f"Missing persisted memory token {mem_tok}")
        assert_zero_leak({k: v for k, v in rec.items() if not k.startswith("_")})

        # Verify every turn in the 100+ turn arc is parse.py valid
        ctx = {}
        turns = extract_model_turns_from_text(rec["text"])
        self.assertEqual(len(turns), rec["turns"])
        for t in turns:
            p = dsl_parse.parse_turn(t, ctx)
            self.assertTrue(p.get("ok"), f"Multiday arc parse.py failed: {p.get('error')} | {t}")
            for seg in p["ast"]:
                if seg.get("seg") == "meta" and "stmt" in seg:
                    dsl_parse.apply_meta(ctx, seg["stmt"])

    def test_04_mmap_shard_writer_reader_exact_roundtrip_and_weights(self) -> None:
        """Exact binary roundtrip of `ids.u32`, `wts.u8` (0/1/3), `pos.u16`, doc-boundary masking, and multi-shard rollover."""
        tok = FastDeterministicTokenizer()
        rec_fault = generate_sim_episode(23, domain="d24_social_coop_chaos", min_turns=16, max_turns=20)
        ids, wts = tokenize_record_tekken_safe(tok, rec_fault, bos_id=1)

        w_set = set(wts)
        self.assertTrue(w_set.issubset({0, 1, 3}), f"Unexpected weights: {w_set}")
        self.assertIn(0, w_set)
        self.assertIn(1, w_set)
        self.assertIn(3, w_set, "Expected 3x <think> grounding weights for inv:/hand:/need:")
        self.assertEqual(wts[0], 0, "BOS must be masked (0)")

        self.assertTrue(rec_fault["masked_spans"], "D24 chaos episode must have fault-injected masked_spans")
        _, w_spans = compute_weighted_char_spans(rec_fault)
        for ma, mb in rec_fault["masked_spans"]:
            for sa, sb, sw in w_spans:
                self.assertEqual(
                    max(0, min(mb, sb) - max(ma, sa)),
                    0,
                    f"Masked fault span [{ma},{mb}] overlapped supervised span [{sa},{sb}] (w={sw})",
                )

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            seq_len = 512
            writer = MMapShardWriter(tdir, seq_len=seq_len, shard_tokens=seq_len * 2, pad_id=0, bos_id=1)
            ep_a_ids = [1, 100, 101, 102, 103, 104]
            ep_a_wts = [0, 0, 1, 3, 3, 1]
            ep_b_ids = [1, 200, 201, 202, 203]
            ep_b_wts = [0, 1, 3, 1, 0]
            writer.add_tokenized(ep_a_ids, ep_a_wts)
            writer.add_tokenized(ep_b_ids, ep_b_wts)
            writer.add_tokenized(ids, wts)
            writer.flush_and_close()

            self.assertGreaterEqual(len(writer.shards_meta), 2, "Expected multi-shard rollover")

            total_read_chunks = 0
            saw_packed_multi_doc = False
            for meta in writer.shards_meta:
                prefix = meta["prefix"]
                self.assertTrue((tdir / f"{prefix}.ids.u32").exists())
                self.assertTrue((tdir / f"{prefix}.wts.u8").exists())
                self.assertTrue((tdir / f"{prefix}.pos.u16").exists())
                with MMapShardReader(tdir, prefix, seq_len=seq_len) as rdr:
                    self.assertEqual(len(rdr), meta["chunks"])
                    for ci in range(len(rdr)):
                        c_ids, c_wts, c_pos = rdr[ci]
                        self.assertEqual(len(c_ids), seq_len)
                        self.assertEqual(len(c_wts), seq_len)
                        self.assertEqual(len(c_pos), seq_len)
                        self.assertTrue(set(c_wts).issubset({0, 1, 3}))
                        for jp, p in enumerate(c_pos):
                            if p == 0:
                                self.assertEqual(c_wts[jp], 0, f"Cross-doc leak at pos=0 idx={jp}")
                        non_pad_starts = [j for j in range(seq_len) if c_pos[j] == 0 and c_ids[j] != 0]
                        if len(non_pad_starts) >= 2:
                            saw_packed_multi_doc = True
                        for j in range(1, seq_len):
                            if c_pos[j] > 0:
                                self.assertEqual(c_pos[j], c_pos[j - 1] + 1)
                        total_read_chunks += 1

            self.assertEqual(total_read_chunks, writer.total_chunks)
            self.assertTrue(saw_packed_multi_doc, "Expected packed chunk containing >=2 documents with pos reset")

    def test_05_anti_dominance_filter_jsonl_and_jsonl_gz(self) -> None:
        """Feed synthetic 90% stone_pickaxe + leaked + invalid rows via BOTH `.jsonl` and `.jsonl.gz` -> enforce <= 3% stone_pickaxe, 0 leaks, 0 invalid."""
        diverse_items = [
            "oak_boat", "shield", "compass", "hopper", "observer", "repeater",
            "comparator", "piston", "lever", "lantern", "bookshelf", "shears",
            "fishing_rod", "bread", "rail", "minecart", "anvil", "crafter",
            "dropper", "bucket", "spyglass", "conduit", "cauldron", "barrel",
            "lectern", "loom", "smoker", "blast_furnace", "grindstone", "stonecutter",
            "smithing_table", "cartography_table", "fletching_table", "composter",
            "campfire", "soul_campfire", "soul_lantern", "torch", "redstone_torch",
            "redstone_lamp", "target", "daylight_detector", "tripwire_hook",
            "powered_rail", "detector_rail", "activator_rail", "sticky_piston",
            "dispenser", "note_block", "jukebox", "clock", "lead", "cake",
            "cookie", "pumpkin_pie", "golden_carrot", "golden_apple", "beehive",
            "scaffolding", "ladder",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "poisoned.jsonl"
            gzpath = Path(tmp) / "poisoned_extra.jsonl.gz"
            rows_plain = []
            rows_gz = []
            for i in range(1000):
                if i % 10 == 0:
                    item = diverse_items[(i // 10) % len(diverse_items)]
                else:
                    item = "stone_pickaxe"
                row = {
                    "id": f"syn_{i}",
                    "seed": 2500000 + i,
                    "text": (
                        "<obs>\nt 1d 08:00 day ; pos (0,65,0) plains sky ; light 15\n"
                        "inv cobblestone 8, stick 4 ; free 34/36\nblocks\n</obs>\n"
                        f"<think> inv:cobblestone:8,stick:4 | hand:none | need:{item} | stn:crafting_table | thr:none | plan:craft {item}\n"
                        f"<act> craft {item} n=1 expect: ok in 15s\n<eot>\n"
                    ),
                }
                if i < 500:
                    rows_plain.append(row)
                else:
                    rows_gz.append(row)

            # Inject Decontam-N leaked rows + invalid DSL into BOTH files
            rows_plain.append({
                "id": "leak_name",
                "seed": 2600001,
                "text": "<chat Balthazar> craft a shield\n<think> inv:empty | hand:none | need:shield | stn:none | thr:none | plan:say\n<say> ok\n<eot>\n",
            })
            rows_gz.append({
                "id": "leak_seed",
                "seed": 890005,
                "text": "<obs>\n</obs>\n<think> inv:empty | hand:none | need:ok | stn:none | thr:none | plan:wait\n<act> wait 5s expect: ok in 10s\n<eot>\n",
            })
            rows_gz.append({
                "id": "bad_dsl",
                "seed": 2600002,
                "text": "<act> bogus_nonexistent_verb foo bar\n<eot>\n",
            })

            with open(jpath, "w", encoding="utf-8") as fh:
                for r in rows_plain:
                    fh.write(json.dumps(r) + "\n")
            with gzip.open(gzpath, "wt", encoding="utf-8") as gfh:
                for r in rows_gz:
                    gfh.write(json.dumps(r) + "\n")

            filt = AntiDominanceFilter()
            gen, stats = stream_filtered_existing_jsonl([str(jpath), str(gzpath)], filt)
            kept = list(gen)

            self.assertGreater(len(kept), 50, "Expected diverse non-stone_pickaxe rows from .jsonl + .jsonl.gz to survive")
            self.assertLessEqual(
                filt.stone_pickaxe_share(),
                0.03,
                f"stone_pickaxe share exceeded 3%: {filt.stone_pickaxe_share():.4f}",
            )
            self.assertEqual(stats["dropped_leak"], 2, f"Expected both Decontam-N leaked rows dropped: {stats}")
            self.assertGreaterEqual(stats["dropped_invalid"], 1, f"Expected invalid DSL row dropped: {stats}")
            self.assertGreater(stats["dropped_dominance"], 800, f"Expected >800 stone_pickaxe flood rows dropped: {stats}")
            for rec in kept:
                assert_zero_leak(rec)

    def test_06_anti_bloat_duplicate_and_tightened_manifest_assertions(self) -> None:
        """Verify AntiBloatQualityGate rejects exact/near duplicates and tightened manifest assertions catch bloat/low-diversity."""
        gate = AntiBloatQualityGate(max_skeleton_repeats=1, simhash_hamming_thresh=4)
        sample_a = (
            "<think> inv:iron_ingot:6,stick:4 | hand:iron_pickaxe | need:hopper | stn:crafting_table | thr:none | plan:craft hopper\n"
            "<act> craft hopper n=1 expect: have(hopper)>=+1 in 15s\n<eot>\n"
        )
        sh_a = compute_simhash64(sample_a)
        ok1, _ = gate.check_and_add("aaaaaaaabbbbbbbb", sh_a, sample_a)
        self.assertTrue(ok1)

        ok2, r2 = gate.check_and_add("aaaaaaaabbbbbbbb", sh_a ^ 0xFFFF0000FFFF0000, sample_a)
        self.assertFalse(ok2)
        self.assertEqual(r2, "skeleton_duplicate")

        ok3, r3 = gate.check_and_add("ccccccccdddddddd", sh_a, sample_a)
        self.assertFalse(ok3)
        self.assertEqual(r3, "simhash_near_duplicate")
        self.assertEqual(gate.rejected_duplicates_count, 2)

        bloated_manifest = {
            "episodes_sim": 300,
            "decontam_n_leaks": 0,
            "parse_py_invalid": 0,
            "max_domain_share": 0.05,
            "domain_entropy_bits": 4.58,
            "stone_pickaxe_craft_share": 0.01,
            "max_single_craft_share": 0.03,
            "gzip_compression_ratio": 6.51,
            "unique_action_skeleton_ratio": 0.99,
            "unique_chat_ratio": 0.99,
        }
        with self.assertRaises(AssertionError):
            validate_manifest_assertions(bloated_manifest)

    def test_07_contrastive_pairs_zero_leak_and_valid_dsl(self) -> None:
        """All 6 contrastive flip types are Decontam-N clean and parse.py valid."""
        for i in range(12):
            pair = generate_contrastive_pair(i)
            assert_zero_leak(pair)
            self.assertTrue(dsl_parse.parse_turn(pair["chosen"])["ok"], pair)
            self.assertTrue(dsl_parse.parse_turn(pair["rejected"])["ok"], pair)

    def test_08_smoke_300_episodes_100x_diversity_shards_and_jsonl_gz(self) -> None:
        """300-episode multi-worker smoke build verifying ALL 24 domains, 100x diversity metrics, `.jsonl.gz` include-existing & throughput."""
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            out_dir = tpath / "smoke_300"
            # Also create a clean `.jsonl.gz` existing corpus to test end-to-end `--include-existing` merge
            ex_gz = tpath / "human_replay_sample.jsonl.gz"
            with gzip.open(ex_gz, "wt", encoding="utf-8") as gfh:
                for k, it in enumerate(("spyglass", "lantern", "compass", "bookshelf", "barrel", "lectern")):
                    rec = {
                        "id": f"human_gz_{k}",
                        "seed": 2700000 + k,
                        "text": (
                            "<obs>\nt 1d 09:00 day ; pos (4,65,4) plains sky ; light 15\n"
                            "inv oak_planks 8, iron_ingot 4, stick 4 ; free 33/36\nblocks\n</obs>\n"
                            f"<think> inv:oak_planks:8,iron_ingot:4 | hand:none | need:{it} | stn:crafting_table | thr:none | plan:craft {it}\n"
                            f"<act> craft {it} n=1 expect: ok in 15s\n<eot>\n"
                        ),
                    }
                    gfh.write(json.dumps(rec) + "\n")

            workers = max(1, min(4, os.cpu_count() or 1))
            manifest = build_omni_shards(
                out_dir=out_dir,
                target_episodes=300,
                seq_len=2048,
                workers=workers,
                tokenizer_spec="fast",
                min_turns=16,
                max_turns=26,
                include_existing=[str(ex_gz)],
                max_existing_ratio=0.10,
                contrastive_count=12,
                multiday_every=20,
            )

            # Hard tightened 100x diversity, balance, zero-leak & parser assertions
            self.assertTrue(manifest["assertions_passed"])
            self.assertEqual(manifest["episodes_sim"], 300)
            self.assertEqual(manifest["episodes_existing"], 6, "Expected all 6 clean .jsonl.gz records merged")
            self.assertEqual(manifest["episodes_total"], 306)
            self.assertEqual(manifest["unique_domains"], 24, "ALL 24 domains must be covered")
            self.assertGreaterEqual(manifest["unique_biomes"], 30)
            self.assertGreaterEqual(manifest["unique_structures"], 22)
            self.assertGreaterEqual(manifest["unique_registers"], 28)
            self.assertGreaterEqual(manifest["unique_blueprints"], 20)
            self.assertGreaterEqual(manifest["unique_chaos_faults"], 15)
            self.assertGreaterEqual(manifest["multiday_arc_episodes"], 10)

            self.assertEqual(manifest["decontam_n_leaks"], 0)
            self.assertEqual(manifest["parse_py_invalid"], 0)
            self.assertLessEqual(manifest["max_domain_share"], 0.10)
            self.assertGreaterEqual(manifest["domain_entropy_bits"], 4.4)
            self.assertLessEqual(manifest["stone_pickaxe_craft_share"], 0.03)
            self.assertLessEqual(manifest["max_single_craft_share"], 0.05)
            self.assertGreaterEqual(manifest["unique_chat_ratio"], 0.95)
            self.assertGreaterEqual(manifest["unique_action_skeleton_ratio"], 0.90)
            self.assertLess(manifest["gzip_compression_ratio"], 6.0, "Expected significant gzip drop vs legacy 6.51x")

            # Lexical & action entropy
            self.assertGreaterEqual(manifest["unique_verbs"], 35)
            self.assertGreaterEqual(manifest["unique_craft_items"], 250)
            self.assertGreaterEqual(manifest["unique_mine_blocks"], 250)
            self.assertGreaterEqual(manifest["craft_entropy_bits"], 7.0)
            self.assertGreater(manifest["grounding_3x_tokens"], 20_000)
            self.assertGreaterEqual(manifest["throughput_tok_per_sec"], 100_000.0)

            # Verify manifest JSON & contrastive pairs exist on disk
            m_path = out_dir / "dataset_manifest.json"
            self.assertTrue(m_path.exists())
            loaded_m = json.loads(m_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded_m["total_tokens"], manifest["total_tokens"])
            self.assertTrue((out_dir / "contrastive_pairs.jsonl").exists())

            # MMap readback verification on generated shards
            total_chunks = 0
            for sm in manifest["shards"]:
                with MMapShardReader(out_dir, sm["prefix"], seq_len=2048) as rdr:
                    self.assertEqual(len(rdr), sm["chunks"])
                    total_chunks += len(rdr)
                    for ci in {0, len(rdr) // 2, len(rdr) - 1}:
                        c_ids, c_wts, c_pos = rdr[ci]
                        self.assertEqual(len(c_ids), 2048)
                        self.assertTrue(set(c_wts).issubset({0, 1, 3}))
                        self.assertEqual(c_pos[0], 0)
                        self.assertEqual(c_wts[0], 0)
            self.assertEqual(total_chunks, manifest["total_chunks"])

            print(
                f"\n[SMOKE-300 100x PASS] tokens={manifest['total_tokens']:,} chunks={manifest['total_chunks']} "
                f"speed={manifest['throughput_tok_per_sec']:,.1f} tok/s ({manifest['elapsed_sec']:.2f}s) | "
                f"domains={manifest['unique_domains']}/24 biomes={manifest['unique_biomes']} "
                f"structs={manifest['unique_structures']} regs={manifest['unique_registers']} "
                f"bps={manifest['unique_blueprints']} chaos={manifest['unique_chaos_faults']} "
                f"multiday={manifest['multiday_arc_episodes']} | "
                f"verbs={manifest['unique_verbs']} crafts={manifest['unique_craft_items']} "
                f"mines={manifest['unique_mine_blocks']} | "
                f"max_dom={manifest['max_domain_share']:.4f} stone_pick={manifest['stone_pickaxe_craft_share']:.4f} "
                f"max_craft={manifest['max_single_craft_share']:.4f} | "
                f"uniq_chat={manifest['unique_chat_ratio']:.4f} uniq_skel={manifest['unique_action_skeleton_ratio']:.4f} "
                f"gzip={manifest['gzip_compression_ratio']:.2f}x | "
                f"ent(dom={manifest['domain_entropy_bits']:.2f}b, craft={manifest['craft_entropy_bits']:.2f}b) | "
                f"langs={manifest['lang_shares']}"
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
