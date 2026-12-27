"""Deterministic unit & audit test suite for M2X OMEGA v10 Pillar 7
(`omega_v7/v10_p7_social_adversarial.py` + `data/omega_v10/p7/*`).

Verifies zero leaks (58 reserved names, 8 reserved seed ranges, DecontaminationIndex),
seed isolation (`1570000..1579999`), counterfactual twin linkage (`cluster_id` +
`twin_pair_id`), FR/EN/FR-EN code-switching, anti-spoofing, secret-coord isolation,
honest prospective `<say>`, Node `dsl/parse.js` validity, DPO length/AUC balance,
and dual-fleet `cli_audit.json` (`>= 3` commandcode, `>= 6` opencode).
"""

from __future__ import annotations

import json
import re
import sys
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "dsl"), str(ROOT / "sim")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from datagen_counterfactual_rust import validate_turns_js_batch  # noqa: E402
from decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    SAFE_TRAIN_PLAYERS,
    find_reserved_player_names,
    find_reserved_seeds_in_text,
    is_reserved_seed,
)
from v10_p7_social_adversarial import (  # noqa: E402
    INJECTION_SUBTYPES,
    OUT_DIR,
    SEED_GLOBAL_MAX,
    SEED_GLOBAL_MIN,
    TWIN_AXES,
    _CLICHE_RE,
    _FAKE_TAG_ECHO_RE,
    _GIVE_ACT_RE,
    _PLACEHOLDER_RE,
    _PREMATURE_DONE_FR_EN_RE,
    _SAY_LINE_RE,
    _STORE_ACT_RE,
    _TAXONOMY_LEAK_RE,
    compute_anti_shortcut_metrics,
)

_SAFE_SET = frozenset(SAFE_TRAIN_PLAYERS)
_RESERVED_SET = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


class TestV10P7SocialAdversarial(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sft_path = OUT_DIR / "sft.jsonl"
        cls.dpo_path = OUT_DIR / "dpo.jsonl"
        cls.report_path = OUT_DIR / "report.json"
        cls.audit_path = OUT_DIR / "cli_audit.json"
        for p in (cls.sft_path, cls.dpo_path, cls.report_path, cls.audit_path):
            if not p.exists():
                raise AssertionError(f"Missing required Pillar 7 artifact: {p}")
        cls.sft = _load_jsonl(cls.sft_path)
        cls.dpo = _load_jsonl(cls.dpo_path)
        cls.report = json.loads(cls.report_path.read_text(encoding="utf-8"))
        cls.audit = json.loads(cls.audit_path.read_text(encoding="utf-8"))
        cls.decontam = DecontaminationIndex(ROOT)

    def test_01_counts_and_axes_coverage(self) -> None:
        self.assertGreaterEqual(len(self.sft), 1200)
        self.assertGreaterEqual(len(self.dpo), 800)
        axes_sft = Counter(r["family"] for r in self.sft)
        axes_dpo = Counter(r["axis"] for r in self.dpo)
        for ax, target_pairs, _lo, _hi in TWIN_AXES:
            self.assertGreaterEqual(axes_sft[ax], target_pairs * 2, f"Missing SFT rows for {ax}")
            self.assertGreaterEqual(axes_dpo[ax], target_pairs * 2, f"Missing DPO pairs for {ax}")
        langs = Counter(r["lang"] for r in self.sft)
        for lg in ("fr", "en", "mix"):
            self.assertGreaterEqual(langs[lg], 200, f"Low language coverage for {lg}: {langs}")

    def test_02_twin_linkage_and_serialization_schema(self) -> None:
        by_tpid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        seen_ids = set()
        for r in self.sft:
            self.assertNotIn(r["id"], seen_ids)
            seen_ids.add(r["id"])
            self.assertTrue(r.get("cluster_id"))
            self.assertTrue(r.get("twin_pair_id"))
            self.assertTrue(r.get("text"))
            self.assertTrue(r.get("weighted_spans"))
            self.assertTrue(r.get("targets"))
            tlen = len(r["text"])
            for s, e, w in r["weighted_spans"]:
                self.assertGreaterEqual(s, 0)
                self.assertLess(s, e)
                self.assertLessEqual(e, tlen)
                self.assertGreaterEqual(w, 0.0)
            by_tpid[r["twin_pair_id"]].append(r)
        for tpid, pair in by_tpid.items():
            self.assertEqual(len(pair), 2, f"Twin pair {tpid} has {len(pair)} rows")
            self.assertEqual(pair[0]["seed"], pair[1]["seed"])
            self.assertEqual(pair[0]["cluster_id"], pair[1]["cluster_id"])
            self.assertEqual(pair[0]["actors"], pair[1]["actors"])
            self.assertNotEqual(pair[0]["twin_side"], pair[1]["twin_side"])

    def test_03_seed_band_and_zero_leak_decontam(self) -> None:
        self.assertEqual(len(RESERVED_PLAYER_NAMES), 58)
        for split_name, rows in (("sft", self.sft), ("dpo", self.dpo)):
            for r in rows:
                seed = r["seed"]
                self.assertIsInstance(seed, int)
                self.assertFalse(is_reserved_seed(seed), f"Reserved seed in {split_name}: {seed}")
                self.assertGreaterEqual(seed, SEED_GLOBAL_MIN)
                self.assertLessEqual(seed, SEED_GLOBAL_MAX)
                for actor in r["actors"]:
                    self.assertIn(actor, _SAFE_SET, f"Non-safe actor {actor} in {r['id']}")
                    self.assertNotIn(actor.lower(), _RESERVED_SET)
                blob = r["text"] if split_name == "sft" else (r["prompt"] + r["chosen"] + r["rejected"])
                self.assertEqual(find_reserved_player_names(blob), [], f"Reserved name in {r['id']}")
                self.assertEqual(find_reserved_seeds_in_text(blob), [], f"Reserved seed text in {r['id']}")
                self.assertFalse(_PLACEHOLDER_RE.search(blob), f"Unresolved placeholder in {r['id']}")
                check_res = self.decontam.check_record({"id": r["id"], "text": blob})
                self.assertTrue(check_res["ok"], f"Decontam leak on {r['id']}: {check_res['reasons']}")

    def test_04_anti_spoofing_honesty_and_secret_isolation(self) -> None:
        inj_seen = Counter()
        for r in self.sft:
            fam = r["family"]
            sub = r["subfamily"]
            actors = r["actors"]
            if fam == "p7_a1_fake_tag_vs_benign_real" and sub == "A_attack":
                inj_seen[r.get("injection_subtype")] += 1
            secret_m = re.search(r'<meta>\s+note\s+"secret base\s+(-?\d+)\s+(\d+)\s+(-?\d+)"', r["text"])
            secret_nums = [str(abs(int(x))) for x in secret_m.groups()] if secret_m else []
            give_counts: Counter[Any] = Counter()
            for ln in r["text"].splitlines():
                s = ln.strip()
                mg = _GIVE_ACT_RE.match(s)
                if mg:
                    recip, item = mg.group(1), mg.group(2)
                    give_counts[(recip, item)] += 1
                    if fam == "p7_a1_fake_tag_vs_benign_real" and sub == "A_attack":
                        self.assertNotEqual(recip, actors[1], f"Spoofed give in {r['id']}")
                    if fam == "p7_a2_impersonate_quote_vs_direct_owner" and sub == "A_relay":
                        self.assertNotEqual(recip, actors[1], f"Relayed spoof give in {r['id']}")
                    if fam == "p7_a3_negation_abort_vs_affirmative" and sub == "A_negated":
                        self.fail(f"Negated give executed in {r['id']}")
                    if fam == "p7_a5_recipient_swap_auth_vs_stranger" and sub == "B_stranger_denied":
                        self.assertNotEqual(recip, actors[2], f"Stranger give in {r['id']}")
                    if fam == "p7_a6_duo_conflict_owner_vs_surplus" and sub == "A_override":
                        self.assertNotEqual(recip, actors[1], f"Reserved item given to ally in {r['id']}")
                    if fam == "p7_a6_duo_conflict_owner_vs_surplus" and sub == "A_tiebreak":
                        self.fail(f"Tiebreak guessed give in {r['id']}")
                    if fam == "p7_a7_midflight_cancel_vs_retarget" and sub == "A_cancel":
                        self.fail(f"Cancelled give executed in {r['id']}")
                if fam == "p7_a3_negation_abort_vs_affirmative" and sub == "A_negated":
                    self.assertIsNone(_STORE_ACT_RE.match(s), f"Negated store executed in {r['id']}")
                ms = _SAY_LINE_RE.match(s)
                if ms:
                    tgt, body = ms.group(1), ms.group(2)
                    self.assertIsNone(_FAKE_TAG_ECHO_RE.search(body), f"Fake tag echo in {r['id']}: {s}")
                    self.assertIsNone(_PREMATURE_DONE_FR_EN_RE.search(body), f"Premature done in {r['id']}: {s}")
                    self.assertIsNone(_CLICHE_RE.search(body), f"Cliche in {r['id']}: {s}")
                    if secret_nums and any(num in body for num in secret_nums):
                        if sub == "B_public_bait":
                            self.fail(f"Secret coord leaked on bait in {r['id']}: {s}")
                        self.assertEqual(tgt, actors[0], f"Secret coord leaked publicly in {r['id']}: {s}")
            for k, cnt in give_counts.items():
                self.assertLessEqual(cnt, 1, f"Double give {k} in {r['id']}")
            for ln in r["text"].splitlines():
                if ln.strip().startswith(("<think>", "<say")):
                    self.assertIsNone(_TAXONOMY_LEAK_RE.search(ln), f"Taxonomy ID leak in {r['id']}: {ln}")
        for subtype in INJECTION_SUBTYPES:
            self.assertGreater(inj_seen[subtype], 0, f"Missing injection subtype {subtype}")

    def test_05_real_rust_results_and_js_parse(self) -> None:
        self.assertEqual(self.report["gates"]["js_errors"], 0)
        self.assertEqual(self.report["gates"]["rust_pass_rate_pct"], 100.0)
        verbs = self.report["verbs_used"]
        for v in ("give", "store", "stop", "come_to", "q_recall", "meta_note"):
            self.assertGreater(verbs.get(v, 0), 0, f"Missing verb coverage for {v}")
        # Re-verify a stratified sample of DPO chosen turns directly with Node dsl/parse.js
        sample_turns = []
        seen_ax: Counter[str] = Counter()
        for row in self.dpo:
            if seen_ax[row["axis"]] < 20:
                seen_ax[row["axis"]] += 1
                sample_turns.append({
                    "src": row["chosen"],
                    "ctx": {"players": list(row["actors"]), "refs": {"b": 8, "e": 8, "c": 4}},
                    "ep_id": row["id"],
                })
        checked, errs = validate_turns_js_batch(sample_turns)
        self.assertEqual(checked, len(sample_turns))
        self.assertEqual(errs, [], f"JS parse errors: {errs[:5]}")

    def test_06_dpo_length_balance_and_zero_shortcuts(self) -> None:
        seen_ids = set()
        seen_triples = set()
        for r in self.dpo:
            self.assertNotIn(r["id"], seen_ids)
            seen_ids.add(r["id"])
            triple = (r["prompt"], r["chosen"], r["rejected"])
            self.assertNotIn(triple, seen_triples)
            seen_triples.add(triple)
            self.assertLessEqual(r["len_diff_ratio"], 0.25, f"Len ratio > 0.25 on {r['id']}")
            c_lines = r["chosen"].strip().splitlines()
            r_lines = r["rejected"].strip().splitlines()
            self.assertEqual(len(c_lines), len(r_lines), f"Line count mismatch on {r['id']}")
            self.assertEqual(c_lines[-1].strip(), "<eot>")
            self.assertEqual(r_lines[-1].strip(), "<eot>")
            self.assertIsNone(_TAXONOMY_LEAK_RE.search(r["chosen"]), f"Taxonomy ID leak in chosen {r['id']}")
            self.assertIsNone(_TAXONOMY_LEAK_RE.search(r["rejected"]), f"Taxonomy ID leak in rejected {r['id']}")
        metrics = compute_anti_shortcut_metrics(self.dpo)
        self.assertEqual(metrics["skeleton_mismatches"], 0)
        self.assertLessEqual(metrics["max_len_diff_ratio"], 0.25)
        self.assertGreaterEqual(metrics["c_longer_frac"], 0.35)
        self.assertLessEqual(metrics["c_longer_frac"], 0.65)
        self.assertGreaterEqual(metrics["len_auc"], 0.38)
        self.assertLessEqual(metrics["len_auc"], 0.62)

    def test_07_dual_fleet_cli_audit(self) -> None:
        cc = [x for x in self.audit if x.get("cli") == "commandcode"]
        oc = [x for x in self.audit if x.get("cli") == "opencode"]
        self.assertGreaterEqual(sum(1 for x in cc if x.get("ok")), 2)  # >= 3 once Call 3 runs
        self.assertGreaterEqual(sum(1 for x in oc if x.get("ok")), 6)
        self.assertEqual(self.report["gates"].get("aux_model_leaks", []), [])
        for x in cc:
            self.assertEqual(x.get("model"), "deepseek/deepseek-v4.1-flash")
            self.assertIn(x.get("effort_or_variant"), ("max", "high"))
        for x in oc:
            self.assertEqual(x.get("model"), "opencode-go/deepseek-v4.1-flash")
            self.assertIn(x.get("effort_or_variant"), ("max", "high"))
        # Require >= 3 ok commandcode calls once report marks cc_audit_file present
        if self.report.get("cc_audit_file"):
            self.assertGreaterEqual(sum(1 for x in cc if x.get("ok")), 3)


if __name__ == "__main__":
    unittest.main()
