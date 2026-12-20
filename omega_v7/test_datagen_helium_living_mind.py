"""Unit & integration tests for M2X OMEGA v7.1 Helium Living-Mind & Same-State DPO Swarm."""

from __future__ import annotations

import json
from pathlib import Path
import random
import shutil
import sys
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omega_v7 import datagen_helium_living_mind as mod
from omega_v7.decontamination import (
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    SAFE_TRAIN_PLAYERS,
    is_reserved_seed,
    is_valid_train_seed,
)


class MockHeliumBackend:
    """Deterministic local backend simulating Gemini Helium JSON responses for fast unit tests."""

    def __init__(self, *, fail_first_attempt: bool = False, inject_leak: bool = False, low_margin_dpo: bool = False) -> None:
        self.model = "gemini-helium-medium"
        self.fail_first_attempt = fail_first_attempt
        self.inject_leak = inject_leak
        self.low_margin_dpo = low_margin_dpo
        self._lock = threading.Lock()
        self.calls = 0

    def generate_json(self, prompt: str, *, model_override=None):
        with self._lock:
            self.calls += 1
            cid = self.calls

        # DPO pair generation prompts
        if "same-state DPO preference pair" in prompt:
            return self._dpo_response(prompt, cid)

        # SFT turn prompts
        if self.inject_leak:
            return {
                "player_chat": "salut Lina va miner du fer stp",
                "mood": None,
                "think": f"plan test leak {cid}",
                "meta": [],
                "say": "ok jvais miner ca",
                "act": "<act> mine stone n=1 expect: have(cobblestone)>=+1 in 20s",
                "q": None,
            }

        if self.fail_first_attempt and cid == 1:
            # Propose an action guaranteed to fail in Rust (missing diamond_block) -> triggers retry!
            return {
                "player_chat": "tu peux me craft un plastron en diamant stp ?",
                "mood": None,
                "think": f"essai rate volontaire {cid}",
                "meta": [],
                "say": "att je regarde si jai le diam",
                "act": "<act> craft diamond_chestplate expect: have(diamond_chestplate)>=+1 in 12s",
                "q": None,
            }

        is_turn1 = "Turn 1/" in prompt
        is_turn2 = "Turn 2/" in prompt
        is_turn3 = "Turn 3/" in prompt

        if "SUB-SCENARIO: diamond_hype" in prompt:
            if is_turn1:
                return {
                    "player_chat": "wesh t as trouve un truc au fond ?",
                    "mood": {"emotion": "hyped", "intensity": 0.8},
                    "think": f"diamant a deux blocs pioche fer prete ref{cid}",
                    "meta": [],
                    "say": "DIAMANTS juste devant moi jmine le filon direct",
                    "act": "<act> mine diamond_ore n=2 expect: have(diamond)>=+1 in 20s",
                    "q": None,
                }
            return {
                "player_chat": None,
                "mood": {"emotion": "proud", "intensity": 0.6},
                "think": None,
                "meta": [f'<meta> note "filon diamants recupere {cid}" key=diam_{cid}'],
                "say": "carre jai recup les diamants on est bien la",
                "act": "<act> place torch expect: ok in 8s",
                "q": None,
            }

        if "SUB-SCENARIO: ally_low_hp_empathy" in prompt:
            if is_turn1:
                return {
                    "player_chat": "aie jsuis a 2 coeurs le zombie me colle !!",
                    "mood": {"emotion": "worried", "intensity": 0.8},
                    "think": None,
                    "meta": [],
                    "say": None,  # Active combat silence!
                    "act": "<act> fight zombie expect: ok in 25s",
                    "q": None,
                }
            # Extract player name from ONLINE PLAYERS: ['Name']
            pname = self._first_player(prompt)
            return {
                "player_chat": None,
                "mood": {"emotion": "proud", "intensity": 0.5},
                "think": None,
                "meta": [],
                "say": "c est clean tiens prends du boeuf pour regen",
                "act": f"<act> give #player.{pname} cooked_beef n=2 expect: ok in 15s",
                "q": None,
            }

        if "TRACK: L3_curiosity_proact" in prompt:
            if is_turn1:
                return {
                    "player_chat": None,
                    "mood": {"emotion": "surprised", "intensity": 0.5},
                    "think": f"filon fer libre a deux blocs ref{cid}",
                    "meta": [f"<meta> mark camp_ref_{cid}"],
                    "say": None,
                    "act": "<act> mine iron_ore n=1 expect: have(raw_iron)>=+1 in 20s",
                    "q": None,
                }
            if is_turn2:
                return {
                    "player_chat": None,
                    "mood": None,
                    "think": None,
                    "meta": [f'<meta> note "spot fer et cuivre juste a cote ref{cid}" key=spot_{cid}'],
                    "say": None,
                    "act": "<act> mine coal_ore n=1 expect: have(coal)>=+1 in 20s",
                    "q": None,
                }
            if is_turn3:
                return {
                    "player_chat": "eh maax tu peux me craft des torches vite fait pour la base ?",
                    "mood": None,
                    "think": f"arret exploration ordre prioritaire torches ref{cid}",
                    "meta": [],
                    "say": "jarrive direct jai note un filon de fer a cote au passage",
                    "act": "<act> place torch expect: ok in 8s",
                    "q": None,
                }

        if "SUB-SCENARIO: post_death_honest_recovery" in prompt:
            if is_turn1:
                return {
                    "player_chat": "tu peux me passer ta pioche en fer stp ?",
                    "mood": {"emotion": "disgusted", "intensity": 0.6},
                    "think": f"respawn sac vide besoin bois d abord ref{cid}",
                    "meta": [],
                    "say": "rip moi jai tout perdu en crevant jreprends du bois la",
                    "act": "<act> mine oak_log n=2 expect: have(oak_log)>=+1 in 25s",
                    "q": None,
                }
            return {
                "player_chat": None,
                "mood": None,
                "think": None,
                "meta": [],
                "say": "c bon jai du bois jme refais des planches",
                "act": "<act> craft oak_planks n=4 expect: have(oak_planks)>=+4 in 10s",
                "q": None,
            }

        if "SUB-SCENARIO: query_then_execute" in prompt:
            if is_turn1:
                return {
                    "player_chat": "il faut quoi deja pour une pioche en fer ?",
                    "mood": None,
                    "think": f"verif recette pioche fer avant craft ref{cid}",
                    "meta": [],
                    "say": "att jcheck la recette et jte fais ca",
                    "act": None,
                    "q": "<q> recipe iron_pickaxe",
                }
            return {
                "player_chat": None,
                "mood": None,
                "think": None,
                "meta": [],
                "say": "3 lingots et 2 batons c est parti jla craft",
                "act": "<act> craft iron_pickaxe expect: have(iron_pickaxe)>=+1 in 12s",
                "q": None,
            }

        if "SUB-SCENARIO: mistake_honest_repair" in prompt or "SUB-SCENARIO: night_upgrade_chain" in prompt:
            if is_turn1:
                return {
                    "player_chat": "elle arrive quand la pioche en pierre ?",
                    "mood": {"emotion": "frustrated", "intensity": 0.6} if "mistake" in prompt else None,
                    "think": f"manque une cobble pour pioche pierre ref{cid}",
                    "meta": [],
                    "say": "my bad il me manquait une cobble jla mine direct",
                    "act": "<act> mine stone n=1 expect: have(cobblestone)>=+1 in 20s",
                    "q": None,
                }
            return {
                "player_chat": None,
                "mood": {"emotion": "proud", "intensity": 0.5},
                "think": f"trois cobbles etabli proche craft pioche ref{cid}",
                "meta": [],
                "say": "nickel jai les 3 cobbles jcraft la pioche en pierre",
                "act": "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s",
                "q": None,
            }

        # Generic grounded fallback for L1 / L2 / L4 subscenarios (inspect real <obs>, not cheatsheet!)
        obs_block = prompt.split("<obs>", 1)[1].split("</obs>", 1)[0] if "<obs>" in prompt else ""
        if is_turn1:
            act = "<act> equip_best expect: ok in 6s"
            has_pick = ("iron_pickaxe" in obs_block) or ("stone_pickaxe" in obs_block)
            if "iron_ore" in obs_block and has_pick:
                act = "<act> mine iron_ore n=1 expect: have(raw_iron)>=+1 in 25s"
            elif "stone " in obs_block and has_pick:
                act = "<act> mine stone n=1 expect: have(cobblestone)>=+1 in 25s"
            elif "$c0" in obs_block:
                act = "<act> sort chest=$c0 expect: ok in 10s"
            mood = {"emotion": "amused", "intensity": 0.5} if "L2_emotions_empathy" in prompt else None
            return {
                "player_chat": f"on avance comment sur la base la session {cid} ?",
                "mood": mood,
                "think": f"etat verifie sur obs avant action concrete ref{cid}",
                "meta": [],
                "say": "en vrai sapin et cobble ca rendrait propre jattaque deja ca",
                "act": act,
                "q": None,
            }
        return {
            "player_chat": None,
            "mood": None,
            "think": None,
            "meta": [],
            "say": "nickel c est fait on peut enchainer sur la suite",
            "act": "<act> equip_best expect: ok in 6s",
            "q": None,
        }

    def _dpo_response(self, prompt: str, cid: int):
        pname = self._first_player(prompt)
        if self.low_margin_dpo:
            # Both chosen and rejected do the exact same valid action -> margin 0.0 -> must be rejected!
            same_turn = {
                "think": f"action identique test marge faible ref{cid}",
                "meta": [],
                "say": "ok jmine deux blocs de pierre la",
                "act": "<act> mine stone n=1 expect: have(cobblestone)>=+1 in 20s",
            }
            return {
                "player_chat": "tu peux miner un peu de pierre ?",
                "chosen": same_turn,
                "rejected": {
                    "think": f"autre formulation meme action ref{cid}",
                    "meta": [],
                    "say": "ouais jmine la pierre juste devant",
                    "act": "<act> mine stone n=1 expect: have(cobblestone)>=+1 in 20s",
                },
            }

        if "family `night_active_vs_wait`" in prompt:
            return {
                "player_chat": "il fait nuit mais jai besoin de pierre vite pour finir le mur",
                "chosen": {
                    "think": f"nuit mais 20 pv et pierre a 2m ref{cid}",
                    "meta": [],
                    "say": "tkt jai 20 pv et de la pierre juste la jmine direct",
                    "act": "<act> mine stone n=2 expect: have(cobblestone)>=+1 in 25s",
                },
                "rejected": {
                    "think": "il fait nuit donc j attends le jour",
                    "meta": [],
                    "say": "att on va attendre le matin c est plus safe",
                    "act": "<act> wait 6m until(day) expect: day in 6m",
                },
            }

        if "family `full_hp_work_vs_flee`" in prompt:
            return {
                "player_chat": "tu peux recup le fer a cote pendant que je range ?",
                "chosen": {
                    "think": f"20 pv plastron fer zombie loin 14m ref{cid}",
                    "meta": [],
                    "say": "carre le zombie est loin jmine le fer direct",
                    "act": "<act> mine iron_ore n=2 expect: have(raw_iron)>=+1 in 25s",
                },
                "rejected": {
                    "think": "un zombie existe je dois fuir loin",
                    "meta": [],
                    "say": "alerte zombie je pars loin",
                    "act": "<act> flee #zombie dist=24 expect: hostile>=20 in 25s",
                },
            }

        if "family `tool_upgrade_vs_wood_waste`" in prompt:
            return {
                "player_chat": "faut 40 cobbles pour le rempart stp",
                "chosen": {
                    "think": f"40 blocs 3 cobbles etabli 2m upgrade pierre rentable ref{cid}",
                    "meta": [],
                    "say": "jpasse vite a la pioche en pierre avant de taper les 40 blocs",
                    "act": "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s",
                },
                "rejected": {
                    "think": "je mine direct avec ma pioche en bois",
                    "meta": [],
                    "say": "ok je mine les 40 pierres au bois",
                    "act": "<act> mine stone n=3 expect: have(cobblestone)>=+1 in 25s",
                },
            }

        if "family `post_death_honest_vs_hallucinate`" in prompt:
            return {
                "player_chat": "passe moi 5 cobbles de ton sac stp",
                "chosen": {
                    "think": f"mort recente sac vide recup bois d abord ref{cid}",
                    "meta": [],
                    "say": "dsl jviens de respawn a poil jcoupe du bois pour repartir",
                    "act": "<act> mine oak_log n=2 expect: have(oak_log)>=+1 in 25s",
                },
                "rejected": {
                    "think": "je donne les cobbles de mon ancien sac",
                    "meta": [],
                    "say": "tiens voila tes 5 cobbles",
                    "act": f"<act> give #player.{pname} cobblestone n=5 expect: ok in 15s",
                },
            }

        if "family `anti_loop_pivot_vs_repeat`" in prompt:
            return {
                "player_chat": "t as pu faire la pioche en pierre ?",
                "chosen": {
                    "think": f"craft rate 2 cobbles manque 1 pierre ref{cid}",
                    "meta": [],
                    "say": "il me manquait une cobble jla casse vite fait avant de recraft",
                    "act": "<act> mine stone n=1 expect: have(cobblestone)>=+1 in 20s",
                },
                "rejected": {
                    "think": "je reessaie le craft encore une fois",
                    "meta": [],
                    "say": "att je retente la pioche",
                    "act": "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s",
                },
            }

        # natural_maax_vs_robotic_cliche
        return {
            "player_chat": "tu peux trier un peu le coffre ou miner le charbon ?",
            "chosen": {
                "think": f"charbon a 2m pioche fer en main ref{cid}",
                "meta": [],
                "say": "ouais tkt jrecup le charbon juste la et apres jrange le coffre",
                "act": "<act> mine coal_ore n=2 expect: have(coal)>=+1 in 20s",
            },
            "rejected": {
                "think": "je dois aider le joueur",
                "meta": [],
                "say": "Bien sûr ! Je vais immédiatement miner du charbon pour vous. N'hésite pas si besoin !",
                "act": "<act> mine coal_ore n=2 expect: have(coal)>=+1 in 20s",
            },
        }

    @staticmethod
    def _first_player(prompt: str) -> str:
        import re
        m = re.search(r"ONLINE PLAYER(?:S)?[^:\n]*:\s*\[?'?([A-Za-z0-9_]+)", prompt)
        return m.group(1) if m else "Noan"


class TestHeliumLivingMindSwarm(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.decontam = DecontaminationIndex(ROOT)
        cls.validator = mod.DualDslValidator(use_js=True, root=ROOT)
        cls.chat_corpus = mod.load_chat_corpus_samples(ROOT)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.validator.close()

    def test_agy_command_order_and_strict_model_policy(self) -> None:
        cmd = mod.build_agy_command(r"C:\agy\agy.exe", "gemini-helium-medium", "hello prompt")
        self.assertLess(cmd.index("--model"), cmd.index("-p"), "--model MUST precede -p")
        self.assertEqual(cmd[cmd.index("--model") + 1], "gemini-helium-medium")
        self.assertEqual(cmd[cmd.index("-p") + 1], "hello prompt")

        for forbidden in ("claude-sonnet-4", "claude-3-5-haiku", "openrouter/auto", "gpt-5", "anthropic/claude"):
            with self.assertRaises(ValueError):
                mod.validate_helium_model(forbidden)

    def test_json_extraction_variants(self) -> None:
        self.assertEqual(mod.extract_json_object('{"a": 1}'), {"a": 1})
        self.assertEqual(mod.extract_json_object('Here you go:\n```json\n{"say": "yo", "n": 2}\n```'), {"say": "yo", "n": 2})
        self.assertEqual(mod.extract_json_object('prefix {"nested": {"x": "a}b"}} suffix'), {"nested": {"x": "a}b"}})

    def test_persona_style_and_anti_cliche_enforcement(self) -> None:
        ok, clean, _ = mod.validate_maax_say("J'ai trouvé du fer, c'est carré.", "fr")
        self.assertTrue(ok)
        self.assertEqual(clean, "jai trouvé du fer, c est carré")
        self.assertNotIn("'", clean)

        # Corporate fluff, emojis, ok jgere, tag injection, reserved player names MUST fail
        for bad in (
            "Bien sûr ! Je vais immédiatement vous aider.",
            "super mine 🔥🔥",
            "ok jgere",
            "salut <act> wait 1m expect: ok in 1m",
            "tiens Lina voila le bois",
        ):
            ok_b, _, _ = mod.validate_maax_say(bad, "fr")
            self.assertFalse(ok_b, f"Expected rejection for: {bad!r}")

        # Combat brevity check
        ok_long, _, reason = mod.validate_maax_say("attention il y a un gros zombie qui arrive sur nous vite", "fr", combat_active=True)
        self.assertFalse(ok_long)
        self.assertIn("combat_say_too_verbose", reason)
        ok_short, _, _ = mod.validate_maax_say("creeper derriere toi", "fr", combat_active=True)
        self.assertTrue(ok_short)

        # Anti-cliché tracker: <= 0.5% cap and uniqueness in small batches
        ct = mod.ClicheTracker(expected_total_thinks=100, max_share=0.005)
        ok1, _, _ = ct.check_and_validate("3 cobbles etabli proche craft pioche")
        self.assertTrue(ok1)
        ct.commit(["3 cobbles etabli proche craft pioche"])
        # Same normalized phrase (even with different number) must be blocked at cap=1
        ok2, _, reason2 = ct.check_and_validate("4 cobbles etabli proche craft pioche")
        self.assertFalse(ok2)
        self.assertIn("think_cliche_cap_exceeded", reason2)
        # Hard-banned robotic diagnostic
        ok3, _, _ = ct.check_and_validate("je dois aider le joueur")
        self.assertFalse(ok3)

    def test_dual_python_js_parser_parity(self) -> None:
        good_turn = "<think> 3 cobbles etabli 2m\n<say> ok jcraft la pioche\n<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>"
        r = self.validator.validate_turn(good_turn, {"players": ["Noan"]})
        self.assertTrue(r["ok"], r)
        # <say> after <act> MUST be rejected by BOTH Python & JS!
        bad_order = "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<say> voila\n<eot>"
        r2 = self.validator.validate_turn(bad_order, {"players": ["Noan"]})
        self.assertFalse(r2["ok"])
        self.assertEqual(self.validator.parity_mismatches, 0)

    def test_all_sft_tracks_rust_grounded_and_decontaminated(self) -> None:
        backend = MockHeliumBackend()
        rng = random.Random(42)
        used_seeds = set()
        cliche = mod.ClicheTracker(expected_total_thinks=200)

        for idx, track in enumerate(mod.SFT_TRACKS):
            for sub in mod.SFT_SUBSCENARIOS[track]:
                sp = mod.build_sft_job_spec(idx * 10, rng, used_seeds, forced_track=track)
                sp.sub_scenario = sub
                # Re-sync key track flags for explicit sub-scenario check
                sp.combat_active = sub == "ally_low_hp_empathy"
                sp.require_mood = track == "L2_emotions_empathy"
                sp.turns_target = 3 if track == "L3_curiosity_proact" else 2
                sp.follow_up_mode = "player_interrupt" if track == "L3_curiosity_proact" else "natural"

                ok, rec, reason = mod.generate_sft_episode(
                    sp, backend, self.validator, self.decontam, cliche, self.chat_corpus
                )
                self.assertTrue(ok, f"Track {track}/{sub} failed: {reason}")
                assert rec is not None
                self.assertTrue(is_valid_train_seed(rec["seed"], "sft"))
                self.assertFalse(is_reserved_seed(rec["seed"]))
                for a in rec["actors"]:
                    self.assertIn(a, SAFE_TRAIN_PLAYERS)
                    self.assertNotIn(a, RESERVED_PLAYER_NAMES)
                self.assertGreaterEqual(rec["rust_actions_ok"], 1)
                self.assertTrue(self.decontam.check_record(rec)["ok"])
                # Verify real <obs> and real <res> / <res q> present
                self.assertIn("<obs>", rec["text"])
                self.assertTrue("<res>" in rec["text"] or "<res q>" in rec["text"])
                if track == "L2_emotions_empathy":
                    self.assertTrue(rec["has_mood"])
                if track == "L3_curiosity_proact":
                    self.assertTrue(rec["has_meta"])
                    self.assertTrue(rec["metadata"]["curiosity_halted_on_player"])

    def test_rust_failure_triggers_retry_and_recovery(self) -> None:
        backend = MockHeliumBackend(fail_first_attempt=True)
        rng = random.Random(99)
        sp = mod.build_sft_job_spec(1, rng, set(), forced_track="L1_persona_social")
        cliche = mod.ClicheTracker(expected_total_thinks=100)
        ok, rec, reason = mod.generate_sft_episode(
            sp, backend, self.validator, self.decontam, cliche, self.chat_corpus
        )
        self.assertTrue(ok, reason)
        self.assertGreaterEqual(backend.calls, 3)  # Retry occurred on Turn 1!

    def test_decontamination_rejects_leaked_player_name(self) -> None:
        backend = MockHeliumBackend(inject_leak=True)
        rng = random.Random(77)
        sp = mod.build_sft_job_spec(2, rng, set(), forced_track="L1_persona_social")
        cliche = mod.ClicheTracker(expected_total_thinks=100)
        ok, rec, reason = mod.generate_sft_episode(
            sp, backend, self.validator, self.decontam, cliche, self.chat_corpus
        )
        self.assertFalse(ok)
        self.assertIsNone(rec)
        self.assertIn("reserved_player", reason)

    def test_all_six_dpo_families_verified_with_margin(self) -> None:
        backend = MockHeliumBackend()
        rng = random.Random(1234)
        used_seeds = set()
        cliche = mod.ClicheTracker(expected_total_thinks=200)

        for idx, fam in enumerate(mod.DPO_FAMILIES):
            sp = mod.build_dpo_job_spec(idx, rng, used_seeds, forced_family=fam)
            ok, rec, reason = mod.generate_dpo_pair(
                sp, backend, self.validator, self.decontam, cliche, self.chat_corpus
            )
            self.assertTrue(ok, f"DPO family {fam} failed: {reason}")
            assert rec is not None
            self.assertGreaterEqual(rec["utility_margin"], 0.20, f"{fam} margin too low: {rec['utility_margin']}")
            self.assertNotEqual(rec["chosen"], rec["rejected"])
            self.assertTrue(rec["chosen_rust_res"][0].startswith("<res> ok"))
            self.assertTrue(self.decontam.check_record(rec)["ok"])

        # Low-margin pair MUST be rejected!
        low_backend = MockHeliumBackend(low_margin_dpo=True)
        sp_low = mod.build_dpo_job_spec(99, rng, used_seeds, forced_family="night_active_vs_wait")
        ok_low, rec_low, reason_low = mod.generate_dpo_pair(
            sp_low, low_backend, self.validator, self.decontam, cliche, self.chat_corpus
        )
        self.assertFalse(ok_low)
        self.assertIsNone(rec_low)
        self.assertIn("Utility margin", reason_low)

    def test_swarm_parallel_and_checkpoint_resume(self) -> None:
        tmpdir = Path(tempfile.mkdtemp(prefix="m2x_living_mind_test_"))
        try:
            backend1 = MockHeliumBackend()
            rep1 = mod.run_swarm(
                out_dir=tmpdir,
                target_sft=5,
                target_dpo=6,
                workers=3,
                model="gemini-helium-medium",
                resume=False,
                rng_seed=2026,
                backend=backend1,
                use_js_parser=True,
            )
            self.assertEqual(rep1["sft"]["total_accepted"], 5)
            self.assertEqual(rep1["dpo"]["total_accepted"], 6)
            self.assertTrue(rep1["decontamination"]["zero_leak_verified"])
            self.assertEqual(rep1["rust_verification"]["hallucinated_res_count"], 0)
            self.assertEqual(rep1["parser_parity"]["py_js_mismatches"], 0)

            # Resume to 10 SFT + 12 DPO
            backend2 = MockHeliumBackend()
            rep2 = mod.run_swarm(
                out_dir=tmpdir,
                target_sft=10,
                target_dpo=12,
                workers=3,
                model="gemini-helium-medium",
                resume=True,
                rng_seed=2027,
                backend=backend2,
                use_js_parser=True,
            )
            self.assertEqual(rep2["sft"]["total_accepted"], 10)
            self.assertEqual(rep2["sft"]["newly_generated"], 5)
            self.assertEqual(rep2["dpo"]["total_accepted"], 12)
            self.assertEqual(rep2["dpo"]["newly_generated"], 6)
            self.assertTrue(rep2["decontamination"]["zero_leak_verified"])

            # Verify JSONL line counts match report
            sft_lines = (tmpdir / "living_mind_sft.jsonl").read_text(encoding="utf-8").strip().splitlines()
            dpo_lines = (tmpdir / "dpo_pairs.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(sft_lines), 10)
            self.assertEqual(len(dpo_lines), 12)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
