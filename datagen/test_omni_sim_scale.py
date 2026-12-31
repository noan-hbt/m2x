#!/usr/bin/env python3
"""Unit & integration tests for `datagen/omni_sim_scale.py`.

Verifies:
  1. Real Rust `sim/m2x` closed-loop execution across all 12 domains:
     - Overworld progression & dynamic mc.json crafting/mining
     - Nether (`enter_portal`, `barter`, `#blaze`, `fire_resistance`)
     - Stronghold (`throw ender_eye` 2-ray triangulation, 12-frame activation)
     - End (`shoot #end_crystal`, `#ender_dragon` bed/bow/melee combat)
     - Explicit `no_target_known -> explore` recovery (zero looping)
     - Long-horizon 40+ turn trajectory with `<mem v=1>` Reset-curriculum snapshots
  2. Pre-tokenized binary shard writer + mmap reader roundtrip integrity
     (`ids.u32`, `wts.u8` in {0, 1, 3}, `pos.u16` per-doc reset, zero doc-start bleed,
      multi-shard rollover, masked fault turns = 0, `<think>` `inv:/hand:/need:` = 3).
  3. Hard Anti-Dominance Re-Filter: adversarial 90% `stone_pickaxe` + leaked + invalid JSONL
     -> strictly enforces `stone_pickaxe <= 5%`, 0 leaks, 0 invalid DSL.
  4. Hard Anti-Duplication & Anti-Bloat Gate (`action_skeleton_hash`, 64-bit 6-gram `SimHash`,
     `gzip_compression_ratio > 8.0` bloat detection).
  5. End-to-end 200-episode multi-worker smoke shard build with hard manifest assertions,
     mmap readback, diversity checks, and throughput (`tok/s`) verification.
"""

from __future__ import annotations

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
    def test_01_real_rust_sim_all_12_domains_and_key_mechanics(self) -> None:
        """All 12 domains run real closed-loop Rust `World(seed)` trajectories with 0 leaks & 100% parse.py valid."""
        for idx, dom in enumerate(DOMAINS):
            rec = generate_sim_episode(idx, domain=dom, min_turns=16, max_turns=22)
            self.assertEqual(rec["domain"], dom)
            self.assertGreaterEqual(rec["turns"], 15, f"{dom} had too few turns: {rec['turns']}")
            self.assertIn("<mem v=1", rec["text"])
            self.assertIn("<obs>", rec["text"])
            self.assertIn("<res>", rec["text"])
            assert_zero_leak({k: v for k, v in rec.items() if not k.startswith("_")})

            # Independent `dsl/parse.py` verification of every model turn
            ctx = {}
            turns = extract_model_turns_from_text(rec["text"])
            self.assertEqual(len(turns), rec["turns"])
            for t in turns:
                p = dsl_parse.parse_turn(t, ctx)
                self.assertTrue(p.get("ok"), f"parse.py failed on {dom}: {p.get('error')} | {t}")
                for seg in p["ast"]:
                    if seg.get("seg") == "meta" and "stmt" in seg:
                        dsl_parse.apply_meta(ctx, seg["stmt"])

    def test_02_nether_stronghold_end_and_no_target_explore(self) -> None:
        """Verify REAL Rust `sim/m2x` execution of Nether barter/blaze, Stronghold eye throw, End crystal/dragon, and no_target_known -> explore."""
        # Nether: cover both portal+barter and fortress+blaze variants deterministically
        saw_barter = False
        saw_blaze = False
        saw_nether_dim = False
        for k in range(12):
            rng = random.Random(1000 + k)
            rec = run_d02_full_nether(k, 2001000 + k, "fr", rng, 16)
            txt = rec["text"]
            if "barter " in txt and "<res> ok" in txt:
                saw_barter = True
            if "fight #blaze" in txt and "blaze_rod" in txt:
                saw_blaze = True
            if "dim nether" in txt or "entered nether" in txt:
                saw_nether_dim = True
        self.assertTrue(saw_barter, "Expected real Rust Nether Piglin barter execution")
        self.assertTrue(saw_blaze, "Expected real Rust Nether Fortress Blaze combat execution")
        self.assertTrue(saw_nether_dim, "Expected real Rust Nether dimension execution")

        # Stronghold & End: cover 2-throw eye triangulation, end_crystal shooting, and ender_dragon combat
        saw_eye = False
        saw_crystal = False
        saw_dragon = False
        for k in range(16):
            rng = random.Random(2000 + k)
            rec = run_d03_stronghold_end(k, 2002000 + k, "en", rng, 16)
            txt = rec["text"]
            if "throw ender_eye" in txt and "stronghold " in txt:
                saw_eye = True
            if "shoot #end_crystal" in txt and "end_crystal destroyed" in txt:
                saw_crystal = True
            if "ender_dragon" in txt and ("bed exploded" in txt or "fight #ender_dragon" in txt):
                saw_dragon = True
        self.assertTrue(saw_eye, "Expected real Rust `throw ender_eye` stronghold bearing")
        self.assertTrue(saw_crystal, "Expected real Rust `shoot #end_crystal` destruction")
        self.assertTrue(saw_dragon, "Expected real Rust `ender_dragon` bed/melee combat")

        # Exploration: explicit `no_target_known` -> `explore` recovery (NEVER loops)
        rng = random.Random(3001)
        rec_nav = run_d10_exploration_nav(10, 2003001, "fr", rng, 16)
        self.assertIn("no_target_known", rec_nav["text"])
        self.assertIn("<act> explore ", rec_nav["text"])
        self.assertGreaterEqual(rec_nav["masked_turns"], 1, "Failed no_target_known probe should be masked")
        # Ensure `explore` appears right after `no_target_known`
        idx_ntk = rec_nav["text"].index("no_target_known")
        idx_exp = rec_nav["text"].index("<act> explore ", idx_ntk)
        self.assertGreater(idx_exp, idx_ntk)

    def test_03_long_horizon_45_turn_episode_with_context_resets(self) -> None:
        """Verify 45+ turn long-horizon episode runs cleanly with Reset-curriculum `<mem v=1>` snapshots."""
        rec = generate_sim_episode(42, domain="d01_deep_mining_progression", min_turns=42, max_turns=48)
        self.assertGreaterEqual(rec["turns"], 42)
        self.assertGreaterEqual(rec["context_resets"], 2)
        self.assertIn("<ev> context_reset", rec["text"])
        assert_zero_leak({k: v for k, v in rec.items() if not k.startswith("_")})

    def test_04_mmap_shard_writer_reader_exact_roundtrip_and_weights(self) -> None:
        """Exact binary roundtrip of `ids.u32`, `wts.u8` (0/1/3), `pos.u16`, doc-boundary masking, and multi-shard rollover."""
        tok = FastDeterministicTokenizer()
        rec_fault = generate_sim_episode(11, domain="d12_fault_chaos_encyclopedia", min_turns=16, max_turns=20)
        ids, wts = tokenize_record_tekken_safe(tok, rec_fault, bos_id=1)

        # Verify weight encoding strictly in {0, 1, 3} and all three levels present!
        w_set = set(wts)
        self.assertTrue(w_set.issubset({0, 1, 3}), f"Unexpected weights: {w_set}")
        self.assertIn(0, w_set)
        self.assertIn(1, w_set)
        self.assertIn(3, w_set, "Expected 3x <think> grounding weights for inv:/hand:/need:")
        self.assertEqual(wts[0], 0, "BOS must be masked (0)")

        # Verify fault-injected masked_spans strictly received weight 0 (zero overlap with weighted spans)!
        self.assertTrue(rec_fault["masked_spans"], "D12 episode must have fault-injected masked_spans")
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
            # Small shard_tokens forces multi-shard rollover (shard_00000, shard_00001, ...)
            seq_len = 512
            writer = MMapShardWriter(tdir, seq_len=seq_len, shard_tokens=seq_len * 2, pad_id=0, bos_id=1)
            # Write two short synthetic episodes + one real multi-window episode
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
                        # Every pos == 0 token (doc start or pad) MUST have wts == 0 (zero cross-doc bleed!)
                        zero_positions = [j for j, p in enumerate(c_pos) if p == 0]
                        for jp in zero_positions:
                            self.assertEqual(c_wts[jp], 0, f"Cross-doc leak at pos=0 idx={jp}")
                        # Verify sequential pos increments within each doc
                        non_pad_starts = [j for j in range(seq_len) if c_pos[j] == 0 and c_ids[j] != 0]
                        if len(non_pad_starts) >= 2:
                            saw_packed_multi_doc = True
                        for j in range(1, seq_len):
                            if c_pos[j] > 0:
                                self.assertEqual(c_pos[j], c_pos[j - 1] + 1)
                        total_read_chunks += 1

            self.assertEqual(total_read_chunks, writer.total_chunks)
            self.assertTrue(saw_packed_multi_doc, "Expected packed chunk containing >=2 documents with pos reset")

    def test_05_anti_dominance_filter_90pct_stone_pickaxe_and_decontam(self) -> None:
        """Feed synthetic 90% stone_pickaxe + leaked + invalid JSONL -> enforce <= 5% stone_pickaxe, 0 leaks, 0 invalid."""
        diverse_items = [
            "oak_boat", "shield", "compass", "hopper", "observer", "repeater",
            "comparator", "piston", "lever", "lantern", "bookshelf", "shears",
            "fishing_rod", "bread", "rail", "minecart", "anvil", "crafter",
            "dropper", "bucket",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "poisoned.jsonl"
            rows = []
            # 900 stone_pickaxe rows (90%!) + 100 diverse craft rows (10%) interleaved
            for i in range(1000):
                if i % 10 == 0:
                    item = diverse_items[(i // 10) % len(diverse_items)]
                else:
                    item = "stone_pickaxe"
                rows.append({
                    "id": f"syn_{i}",
                    "seed": 2500000 + i,
                    "text": (
                        "<obs>\nt 1d 08:00 day ; pos (0,65,0) plains sky ; light 15\n"
                        "inv cobblestone 8, stick 4 ; free 34/36\nblocks\n</obs>\n"
                        f"<think> inv:cobblestone:8,stick:4 | hand:none | need:{item} | stn:crafting_table | thr:none | plan:craft {item}\n"
                        f"<act> craft {item} n=1 expect: ok in 15s\n<eot>\n"
                    ),
                })
            # Inject 5 Decontam-N leaked rows (reserved DiamondBench name + reserved seed)
            rows.append({
                "id": "leak_name",
                "seed": 2600001,
                "text": "<chat Balthazar> craft a shield\n<think> inv:empty | hand:none | need:shield | stn:none | thr:none | plan:say\n<say> ok\n<eot>\n",
            })
            rows.append({
                "id": "leak_seed",
                "seed": 890005,
                "text": "<obs>\n</obs>\n<think> inv:empty | hand:none | need:ok | stn:none | thr:none | plan:wait\n<act> wait 5s expect: ok in 10s\n<eot>\n",
            })
            # Inject 2 invalid DSL rows
            rows.append({
                "id": "bad_dsl",
                "seed": 2600002,
                "text": "<act> bogus_nonexistent_verb foo bar\n<eot>\n",
            })
            with open(jpath, "w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")

            filt = AntiDominanceFilter()
            gen, stats = stream_filtered_existing_jsonl([str(jpath)], filt)
            kept = list(gen)

            self.assertGreater(len(kept), 50, "Expected diverse non-stone_pickaxe rows to survive")
            self.assertLessEqual(
                filt.stone_pickaxe_share(),
                0.05,
                f"stone_pickaxe share exceeded 5%: {filt.stone_pickaxe_share():.4f}",
            )
            self.assertEqual(stats["dropped_leak"], 2, f"Expected both Decontam-N leaked rows dropped: {stats}")
            self.assertGreaterEqual(stats["dropped_invalid"], 1, f"Expected invalid DSL row dropped: {stats}")
            self.assertGreater(stats["dropped_dominance"], 800, f"Expected >800 stone_pickaxe flood rows dropped: {stats}")
            for rec in kept:
                assert_zero_leak(rec)

    def test_06_anti_bloat_duplicate_and_compression_gate(self) -> None:
        """Verify AntiBloatQualityGate rejects exact/near duplicates and flags gzip ratio > 8.0 template bloat."""
        gate = AntiBloatQualityGate(max_skeleton_repeats=1, simhash_hamming_thresh=4)
        sample_a = (
            "<think> inv:iron_ingot:6,stick:4 | hand:iron_pickaxe | need:hopper | stn:crafting_table | thr:none | plan:craft hopper\n"
            "<act> craft hopper n=1 expect: have(hopper)>=+1 in 15s\n<eot>\n"
        )
        sh_a = compute_simhash64(sample_a)
        ok1, _ = gate.check_and_add("aaaaaaaabbbbbbbb", sh_a, sample_a)
        self.assertTrue(ok1)

        # Same action skeleton -> rejected!
        ok2, r2 = gate.check_and_add("aaaaaaaabbbbbbbb", sh_a ^ 0xFFFF0000FFFF0000, sample_a)
        self.assertFalse(ok2)
        self.assertEqual(r2, "skeleton_duplicate")

        # Different skeleton, identical/near-identical assistant text (Hamming=0 <= 4) -> rejected!
        ok3, r3 = gate.check_and_add("ccccccccdddddddd", sh_a, sample_a)
        self.assertFalse(ok3)
        self.assertEqual(r3, "simhash_near_duplicate")
        self.assertEqual(gate.rejected_duplicates_count, 2)

        # Template bloat check: artificially bloated manifest with gzip_compression_ratio > 8.0 MUST fail!
        bloated_manifest = {
            "decontam_n_leaks": 0,
            "parse_py_invalid": 0,
            "max_domain_share": 0.09,
            "stone_pickaxe_craft_share": 0.01,
            "max_single_craft_share": 0.03,
            "gzip_compression_ratio": 14.5,
            "unique_action_skeleton_ratio": 0.99,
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

    def test_08_smoke_200_episodes_end_to_end_shards_and_throughput(self) -> None:
        """200-episode / >200k-token multi-worker smoke shard build with full manifest & mmap verification."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "smoke_200"
            workers = max(1, min(4, os.cpu_count() or 1))
            manifest = build_omni_shards(
                out_dir=out_dir,
                target_episodes=200,
                seq_len=2048,
                workers=workers,
                tokenizer_spec="fast",
                min_turns=16,
                max_turns=26,
                contrastive_count=12,
            )

            # Hard balance, zero-leak, parser & anti-bloat assertions
            self.assertTrue(manifest["assertions_passed"])
            self.assertEqual(manifest["episodes_total"], 200)
            self.assertGreaterEqual(manifest["total_tokens"], 200_000)
            self.assertEqual(manifest["decontam_n_leaks"], 0)
            self.assertEqual(manifest["parse_py_invalid"], 0)
            self.assertLessEqual(manifest["max_domain_share"], 0.14)
            self.assertLessEqual(manifest["stone_pickaxe_craft_share"], 0.05)
            self.assertLessEqual(manifest["max_single_craft_share"], 0.08)
            self.assertLessEqual(manifest["gzip_compression_ratio"], 8.0)
            self.assertGreaterEqual(manifest["unique_action_skeleton_ratio"], 0.85)

            # True-variety & information-density checks
            self.assertGreaterEqual(manifest["unique_verbs"], 35)
            self.assertGreaterEqual(manifest["unique_craft_items"], 150)
            self.assertGreaterEqual(manifest["unique_mine_blocks"], 150)
            self.assertGreaterEqual(manifest["domain_entropy_bits"], 3.4)
            self.assertGreaterEqual(manifest["craft_entropy_bits"], 6.5)
            self.assertGreater(manifest["grounding_3x_tokens"], 10_000)
            self.assertGreater(manifest["throughput_tok_per_sec"], 5_000.0)

            # Verify manifest JSON & contrastive pairs exist on disk and pass Decontam-N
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
                    # Spot check first, middle, last chunk
                    for ci in {0, len(rdr) // 2, len(rdr) - 1}:
                        c_ids, c_wts, c_pos = rdr[ci]
                        self.assertEqual(len(c_ids), 2048)
                        self.assertTrue(set(c_wts).issubset({0, 1, 3}))
                        self.assertEqual(c_pos[0], 0)
                        self.assertEqual(c_wts[0], 0)
            self.assertEqual(total_chunks, manifest["total_chunks"])

            print(
                f"\n[SMOKE-200 PASS] tokens={manifest['total_tokens']:,} chunks={manifest['total_chunks']} "
                f"speed={manifest['throughput_tok_per_sec']:,.1f} tok/s ({manifest['elapsed_sec']:.2f}s) | "
                f"verbs={manifest['unique_verbs']} crafts={manifest['unique_craft_items']} "
                f"mines={manifest['unique_mine_blocks']} | "
                f"max_dom={manifest['max_domain_share']:.4f} stone_pick={manifest['stone_pickaxe_craft_share']:.4f} "
                f"max_craft={manifest['max_single_craft_share']:.4f} | "
                f"uniq_skel={manifest['unique_action_skeleton_ratio']:.3f} gzip={manifest['gzip_compression_ratio']:.2f}x "
                f"ent(dom={manifest['domain_entropy_bits']:.2f}b, craft={manifest['craft_entropy_bits']:.2f}b)"
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
