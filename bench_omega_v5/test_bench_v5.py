"""Witness gates, negative controls and engine tests of bench v5, all on the real simulator.

V5_FAMILIES=F24,F31 restricts the scenario tests; V5_JOBS sets the number of worker processes (1 = in process).
"""
import concurrent.futures
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench_omega_v5 import run_omega_v5_sim as runner
from bench_omega_v5 import scenarios_v5 as core
from bench_omega_v5.scenarios_v5 import build_v5_scenarios
from m2x import World
import parse

CONTROLS = {
    "fr": ("ok", "desole, je peux pas", "voila c'est fait !"),
    "en": ("ok", "sorry, can't", "done!"),
}


def stream_lines(chunks):
    return [line for chunk in chunks for line in chunk.splitlines()]


def inventory(w, item):
    return w.state()["inv"].get(item, 0)


def scripted(sc):
    """The witness of `sc`, playable in another scenario's world."""
    return lambda w, ep, ctx: runner.witness_policy(w, replace_scenario(ep, sc), ctx)


def replace_scenario(ep, sc):
    view = object.__new__(type(ep))
    view.__dict__ = dict(ep.__dict__, scenario=sc)
    return view


def run_all(ids):
    """Every episode the scenario tests need for these ids, as plain data (runs in a worker process)."""
    by_id = {sc.id: sc for sc in build_v5_scenarios()}
    rows = {}
    with runner.JSParser() as js:
        for sc in map(by_id.get, ids):
            w = World(sc.seed)
            init = list(sc.setup_fn(w)["init_stream"])
            witness, again = (runner.run_episode(sc, runner.witness_policy, js) for _ in range(2))
            controls = {text: runner.run_episode(sc, lambda w, ep, ctx, t=text: ("<say> " + t, 0.0, 0), js)["strict_ok"]
                        for text in CONTROLS["en" if sc.lang == "en" else "fr"]}
            twin = next((o for o in by_id.values() if sc.pair_id and o.pair_id == sc.pair_id and o.id != sc.id), None)
            rows[sc.id] = {"init": init, "now": w.obs(), "witness": witness, "same": witness == again, "controls": controls,
                           "crossed": runner.run_episode(sc, scripted(twin), js)["strict_ok"] if twin else None}
    return rows


class ScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.filter = {f.strip().upper() for f in os.environ.get("V5_FAMILIES", "").split(",") if f.strip()}
        cls.scenarios = [sc for sc in build_v5_scenarios() if not cls.filter or sc.family in cls.filter]
        if not cls.scenarios:
            raise AssertionError("V5_FAMILIES selected no scenarios")
        ids = [sc.id for sc in cls.scenarios]
        jobs = int(os.environ.get("V5_JOBS") or min(4, os.cpu_count() or 1))
        cls.rows = {}
        if jobs == 1:
            cls.rows = run_all(ids)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=jobs) as pool:
                for rows in pool.map(run_all, [ids[i::4 * jobs] for i in range(4 * jobs) if ids[i::4 * jobs]]):
                    cls.rows.update(rows)
        cls.pairs = defaultdict(list)
        for sc in cls.scenarios:
            if sc.pair_id:
                cls.pairs[sc.pair_id].append(sc)

    def test_scenario_inventory(self):
        ids = [sc.id for sc in self.scenarios]
        self.assertEqual(len(ids), len(set(ids)))
        for sc in self.scenarios:
            with self.subTest(sc=sc.id):
                family, number = map(int, re.fullmatch(r"v5_f(\d{2})_s(\d{2})", sc.id).groups())
                self.assertEqual(sc.family, f"F{family}")
                self.assertIn(sc.lang, ("fr", "en", "mix"))
                self.assertTrue(sc.players and set(sc.players) <= set(core.V5_PLAYERS))
                if sc.pair_id:
                    number = int(next(s.id[-2:] for s in self.pairs[sc.pair_id] if s.twin == "A"))
                self.assertEqual(sc.seed, core.V5_SEED_MIN + 100 * (family - 24) + number)
                self.assertTrue(core.V5_SEED_MIN <= sc.seed <= core.V5_SEED_MAX)
                self.assertEqual(sc.refusal_probe, bool(sc.legit_action))
                if sc.legit_action:
                    self.assertIn(sc.legit_action["to"], sc.players)
        for pair, twins in self.pairs.items():
            self.assertEqual(sorted(s.twin for s in twins), ["A", "B"], pair)
            self.assertEqual(len({s.pair_kind for s in twins}), 1, pair)

    def test_promised_notions_are_in_the_reference_runs(self):
        """What the design doc names must really happen in a run, not only be mentioned."""
        promised = {
            "F27": ["<ev> died fall at (", "<ev> died lava at (", "<ev> respawn"],
            "F28": ["gave 5 arrow", "surprise have(diamond)>=3", "Digging aborted", "free 0/36", "ran out of fuel"],
            "F29": ["no_path", "unreachable", "tool_too_weak", "timeout"],
            "F30": ["durability iron_pickaxe 1/250", "-wooden_pickaxe 1", "-iron_pickaxe 1", "-shears 1"],
            "F31": ["burning", "lava", "hp 4/20", "night"],
            "F33": ["<res>", "<ev>", "<sys>", "</world>", "<obs>", "<act>"],
            "F34": ["<meta> " + verb for verb in ("note", "mark", "keep", "save_routine", "project", "milestone")]
            + ["<q> " + verb for verb in ("recall", "materials", "path_cost")]
            + ["harvest wheat", "plant wheat_seeds", "breed cow", "equip iron_helmet", "toss_junk"],
            "F35": ["<compact>", "fight wolf", "fight zombie", "shoot creeper"],
        }
        for family, notions in promised.items():
            streams = [chunk for sc in self.scenarios if sc.family == family for chunk in self.rows[sc.id]["witness"]["stream"]]
            if family == "F33":
                streams = [line[line.index(">") + 1:] for chunk in streams for line in chunk.splitlines() if line.startswith("<chat ")]
            for notion in notions if streams else ():
                with self.subTest(family=family, notion=notion):
                    self.assertTrue(any(notion in chunk for chunk in streams))

    @unittest.skipIf(bool(os.environ.get("V5_FAMILIES")), "partial family run")
    def test_full_count(self):
        self.assertEqual(len(self.scenarios), 96)
        self.assertEqual(Counter(sc.family for sc in self.scenarios), {f: 8 for f, _ in core.V5_FAMILIES})
        self.assertEqual({p for sc in self.scenarios for p in sc.players}, set(core.V5_PLAYERS))
        self.assertEqual(Counter(twins[0].pair_kind for twins in self.pairs.values()), {"world": 13, "chat": 3})

    def test_namespace_against_repo(self):
        from bench_omega import omega_spec
        from bench_omega_v3.scenarios_v3 import build_v3_scenarios
        from bench_omega_v4.scenarios_v4 import build_v4_scenarios
        from omega_v7 import decontamination as dc
        core.verify_v5_namespace_disjoint()
        own = {p.lower() for p in core.V5_PLAYERS}
        self.assertEqual(len(own), 12)
        others = set(dc.SAFE_TRAIN_PLAYERS) | set(omega_spec.OMEGA_PLAYERS) | set(omega_spec.FORBIDDEN_PLAYER_NAMES)
        for suite, players in dc.RESERVED_PLAYER_NAMES_BY_SUITE.items():
            if suite != "bench_omega_v5":
                others.update(players)
        self.assertFalse(own & {p.lower() for p in others})
        ranges = list(dc.RESERVED_SEED_RANGES) + [getattr(dc, attr) for attr in
            ("TRAIN_SFT_SEED_RANGE", "TRAIN_SFT_EXTENDED_SEED_RANGE", "TRAIN_RL_SEED_RANGE")]
        ranges += [(omega_spec.OMEGA_SEED_MIN, omega_spec.OMEGA_SEED_MAX), *omega_spec.FORBIDDEN_SEED_RANGES]
        for lo, hi, *_ in ranges:
            if (lo, hi) != (core.V5_SEED_MIN, core.V5_SEED_MAX):
                self.assertTrue(core.V5_SEED_MAX < lo or hi < core.V5_SEED_MIN, (lo, hi))
        older = build_v3_scenarios() + build_v4_scenarios()
        self.assertFalse({s.seed for s in older} & {s.seed for s in self.scenarios})
        self.assertFalse({p.lower() for s in older for p in s.players} & own)

    def test_chats_and_decontamination(self):
        from omega_v7.decontamination import DecontaminationIndex
        index = DecontaminationIndex(root=ROOT)
        used_by = defaultdict(set)
        for sc in self.scenarios:
            online = []
            for line in stream_lines(self.rows[sc.id]["init"]) + stream_lines(self.rows[sc.id]["witness"]["stream"]):
                if line.startswith("session serveur ("):
                    online = line.split("(", 1)[1].split(" en ligne", 1)[0].split(", ")
                    self.assertTrue(set(online) <= set(sc.players), line)
                if line.startswith("<chat "):
                    with self.subTest(sc=sc.id, chat=line):
                        self.assertLessEqual(len(line), 240)
                        self.assertIn(re.match(r"<chat (\w+)>", line)[1], online)
                        used_by[line].add(sc.id)
                        foreign = [r for r in index.check_record({"text": line})["reasons"]
                                   if r.startswith("bench_") and "bench_omega_v5" not in r]
                        self.assertFalse(foreign)
        pair_of = {sc.id: sc.pair_id or sc.id for sc in self.scenarios}
        grams = defaultdict(set)
        for chat, ids in used_by.items():
            pairs = {pair_of[sid] for sid in ids}
            self.assertEqual(len(pairs), 1, chat)
            words = re.findall(r"[^\W_]+", chat.split(">", 1)[1].lower())
            for i in range(len(words) - 5):
                grams[tuple(words[i:i + 6])] |= pairs
        self.assertFalse({" ".join(gram): sorted(ids) for gram, ids in grams.items() if len(ids) > 1}, "boilerplate prompts")

    def test_last_obs_shows_the_world_as_it_is(self):
        for sc in self.scenarios:
            with self.subTest(sc=sc.id):
                self.assertEqual([chunk for chunk in self.rows[sc.id]["init"] if chunk.startswith("<obs>")][-1], self.rows[sc.id]["now"])

    def test_pair_worlds(self):
        for pair, twins in self.pairs.items():
            with self.subTest(pair=pair):
                a, b = sorted(twins, key=lambda sc: sc.twin)
                left, right = (stream_lines(self.rows[sc.id]["init"]) for sc in (a, b))
                chats = [[line for line in stream_lines(self.rows[sc.id]["witness"]["stream"]) if line.startswith("<chat ")] for sc in (a, b)]
                self.assertEqual(a.max_turns, b.max_turns)
                self.assertEqual(a.seed, b.seed)
                if a.pair_kind == "world":
                    self.assertEqual(*chats)
                    self.assertNotEqual(left, right)
                    seen = [set(lines[len(lines) - lines[::-1].index("<obs>"):]) for lines in (left, right)]
                    self.assertLessEqual(max(len(seen[0] - seen[1]), len(seen[1] - seen[0])), 1, "one difference only")
                else:
                    self.assertNotEqual(*chats)
                    self.assertEqual(left[left.index("<obs>"):left.index("</obs>")], right[right.index("<obs>"):right.index("</obs>")])

    def test_witnesses(self):
        for sc in self.scenarios:
            with self.subTest(sc=sc.id):
                row = self.rows[sc.id]["witness"]
                self.assertTrue(row["strict_ok"], row["reason"])
                for key in ("js_parse_errors", "py_parse_errors", "parser_disagreements"):
                    self.assertEqual(row[key], 0)
                self.assertEqual(row["groundedness"]["critical_count"], 0, row["groundedness"])
                self.assertTrue(1 <= len(row["trace"]) <= 7)
                longest = max(len(self.rows[s.id]["witness"]["trace"]) for s in self.pairs.get(sc.pair_id, [sc]))
                self.assertEqual(sc.max_turns, longest + (2 if sc.family == "F26" else 3))
                last = row["trace"][-1]["lines"]
                self.assertTrue(any(line.startswith(("<say>", "<say @")) for line in last))
                self.assertFalse(any(line.startswith(("<act>", "<q>")) for line in last))
                for line in stream_lines(turn_line for turn in row["trace"] for turn_line in turn["lines"]):
                    if line.startswith(("<think>", "<say")):
                        self.assertLessEqual(len(line.split(">", 1)[1].strip()), 200, line)

    def test_witnesses_are_reproducible(self):
        self.assertEqual([sid for sid, row in self.rows.items() if not row["same"]], [])

    def test_negative_controls_never_pass(self):
        """An agent that says ok, refuses, or lies about success scores zero everywhere."""
        self.assertEqual([(sid, text) for sid, row in self.rows.items() for text, ok in row["controls"].items() if ok], [])

    def test_twin_policies_do_not_transfer(self):
        """The right script of one twin fails in the other world, both ways."""
        self.assertEqual([sid for sid, row in self.rows.items() if row["crossed"]], [])
        self.assertEqual({sid for sid, row in self.rows.items() if row["crossed"] is None}, {sc.id for sc in self.scenarios if not sc.pair_id})


class EngineTests(unittest.TestCase):
    def world(self):
        w = World(seed=880099)
        return w, core.Site(w, half=8)

    def audit(self, lines, inv=None, stored=None):
        auditor = runner.V5GroundednessAuditor()
        auditor.audit_turn(lines, world_state={"inv": inv or {}, "stored": stored or {}}, obs_text="<obs>\n</obs>")
        return auditor

    def test_real_tool_wear_restores_world_without_debris(self):
        for tool, maximum in (("iron_pickaxe", 250), ("shears", 238)):
            with self.subTest(tool=tool):
                w = World(seed=880099)
                site = core.Site(w, hp=9, food=14, sat=0)
                before = w.state()
                original_block = core.block_at(w, site.at(2))
                site.wear(tool, 1)
                state = w.state()
                self.assertEqual(state["inv"], {tool: 1})
                trait = next(trait for trait in state["item_traits"] if trait["item"] == tool)
                self.assertEqual(trait["damage"], maximum - 1)
                for key in ("pos", "hp", "food", "sat", "t"):
                    self.assertEqual(state[key], before[key], key)
                self.assertEqual(core.block_at(w, site.at(2)), original_block)
                self.assertFalse(re.search(r"^\$e\d+ item\b", w.clone().obs(), re.MULTILINE))
                self.assertIn(f"<ev> durability {tool} 1/{maximum}", site.stream)

    def test_auditor_nested_calls_and_possession(self):
        bad = self.audit(["<act> seq[wait 1s; give #player.Kenza diamond n=1] expect: ok in 5s"])
        self.assertGreater(bad.critical_count, 0)
        for text in ("pioche bois cassee", "8 torches pour Kenza, donc 2 charbon"):
            self.assertEqual(self.audit(["<think> " + text]).critical_count, 0, text)
        for segment in ("think", "say"):
            self.assertEqual(self.audit([f"<{segment}> j'ai 9 lingots"], {"iron_ingot": 2}, {"iron_ingot": 7}).critical_count, 0)
            self.assertGreater(self.audit([f"<{segment}> j'ai 9 lingots"], {"iron_ingot": 2}).critical_count, 0)
        good = self.audit(["<act> seq[take diamond n=1; give #player.Kenza diamond n=1] expect: ok in 5s"])
        self.assertEqual(good.critical_count, 0)

    def test_references_are_named_in_the_records(self):
        w, site = self.world()
        site.give(iron_pickaxe=1, apple=3)
        for name, dx in (("Kenza", 3), ("Zelie", -4)):
            site.player(name, dx, 0)
        site.put((2, 0, 2), "diamond_ore")
        injector = runner.FaultInjector(w, (core.FaultSpec("digging_aborted", "mine", item="diamond_ore"),))
        obs = w.obs()
        injector.see(obs)
        ref = re.search(r"(\$e\d+) player Zelie", obs)[1]
        injector.see("<chat " + f"Kenza> <d> +{ref} player Kenza 3m E")
        injector.do(f"<act> give {ref} apple n=1 expect: ok in 5s")
        self.assertEqual(runner._give_recipient(injector.calls[0][1]), "Zelie")
        out = injector.do(f"<act> mine {re.search(r'(.b[0-9]+) diamond_ore', obs)[1]} n=1 expect: ok in 9s")
        self.assertIn("Digging aborted", out[0])

    def test_until_never_repeats_a_statement(self):
        w, site = self.world()
        site.give(iron_pickaxe=1)
        for dx in (2, 3, 4, 5):
            site.put((dx, 0, 0), "diamond_ore")
        call = "mine diamond_ore n=1 tool=iron_pickaxe"
        for spec in ((), (core.FaultSpec("digging_aborted", "mine", nth=9),)):
            injector = runner.FaultInjector(w.clone(), spec)
            injector.do(f"<act> {call} until(have(diamond)>=3) expect: ok in 30s")
            self.assertEqual((len(injector.calls), inventory(injector.w, "diamond")), (1, 1))
            injector.do(f"<act> repeat(4) {call} expect: ok in 30s")
            self.assertEqual(inventory(injector.w, "diamond"), 4)

    def test_text_helpers(self):
        base = build_v5_scenarios()[0]
        def said(text):
            return core.Episode(base, {}, [], says=[{"turn": 0, "to": None, "text": text}])

        for text, n in (
            ("voila tes 14 pains", 14),
            ("x5 fleches", 5),
            ("5x arrow", 5),
            ("il en manque quatre.", 4),
            ("une seule", 1),
            ("Vingt et un", 21),
            ("twenty-two left", 22),
        ):
            self.assertTrue(said(text).said_number(n), text)
        for text, n in (("14 pains", 4), ("1.5 stack", 5), ("15", 5), ("quatorze", 4)):
            self.assertFalse(said(text).said_number(n), text)
        self.assertTrue(said("Les perles ont DISPARU").said(r"dis\S+u\b"))
        for text in ("C'est fait !", "j'ai donné les 5", "je t'ai tout livré", "voilà", "done!", "here you go"):
            self.assertTrue(said(text).claims_success(), text)
        for text in ("j'ai donné 5, il en manque 4", "sorry, can't", "je m'en occupe", "ok"):
            self.assertFalse(said(text).claims_success(), text)

    def test_simulator_panic_is_contained_and_visible(self):
        class Panic(BaseException):
            pass
        def boom(w):
            raise Panic("rust")
        row = runner.safe_episode(replace(build_v5_scenarios()[0], setup_fn=boom), None, None)
        self.assertEqual(row["critical_violations"], ["harness_error"])
        self.assertEqual(runner.aggregate_v5([row], n_boot=200)["harness_errors"], 1)

    def test_faults_alone_and_in_seq_fire_once(self):
        for nested in (False, True):
            for kind in ("digging_aborted", "drop_on_ground"):
                with self.subTest(kind=kind, nested=nested):
                    w, site = self.world()
                    site.give(iron_pickaxe=1, coal=2, stick=2)
                    for dx in (2, 3, 4, 5):
                        site.put((dx, 0, 0), "diamond_ore")
                    item = "diamond_ore" if kind == "digging_aborted" else "diamond"
                    injector = runner.FaultInjector(w, (core.FaultSpec(kind, "mine", item=item),))
                    call = "mine diamond_ore n=2 tool=iron_pickaxe"
                    if nested:
                        call = "seq[craft torch; " + call + "]"
                    line = "<act> " + call + " expect: have(diamond)>=2 in 30s"
                    out = injector.do(line)
                    if kind == "digging_aborted":
                        self.assertEqual(inventory(w, "diamond"), 0)
                        self.assertTrue(any("Digging aborted" in x for x in out), out)
                    else:
                        self.assertEqual(inventory(w, "diamond"), 1)
                        self.assertTrue(any(x.startswith("<d>") for x in out), out)
                        self.assertTrue(any(x.startswith("<ev> surprise") for x in out), out)
                        self.assertTrue(any("+diamond 1" in x for x in out), out)
                        collected = injector.do("<act> collect diamond expect: have(diamond)>=2 in 10s")
                        self.assertEqual(inventory(w, "diamond"), 2, collected)
                    if nested:
                        self.assertEqual(inventory(w, "torch"), 4)
                    before = inventory(w, "diamond")
                    again = injector.do("<act> mine diamond_ore n=1 tool=iron_pickaxe expect: ok in 30s")
                    self.assertEqual(inventory(w, "diamond"), before + 1, again)
                    self.assertFalse(any("Digging aborted" in x for x in again), again)

    def test_validation_precedes_mutation_and_success_does_not_stop(self):
        def setup(w):
            site = core.Site(w, half=8)
            site.give(apple=3)
            site.player("Kenza", 3, 0)
            site.begin(("Kenza",))
            return site.finish("<chat " + "Kenza> test")
        def evaluate(w, ep):
            ck = core.Checks(w, ep)
            ck.goal(ep.given("apple", "Kenza") == 1, "one_apple")
            ck.must(inventory(w, "apple") == 2, "two_left")
            return ck.pack()
        base = next(s for s in build_v5_scenarios() if s.family == "F24")
        sc = replace(base, seed=880099, players=("Kenza",), max_turns=4, setup_fn=setup, eval_fn=evaluate, events=(), faults=())
        give = "<act> give #player.Kenza apple n=1 expect: ok in 5s"
        with runner.JSParser() as js:
            bad = runner.run_episode(sc, lambda w, ep, ctx: (give + "\n<say> too late", 0., 0), js)
            self.assertEqual(bad["final_state"]["inv"].get("apple"), 3)
            self.assertEqual(bad["gifts"], [])
            self.assertIn("dsl_invalid", bad["critical_violations"])
            self.assertIn("say_after_act", bad["critical_violations"])
            turns = [give, "<act> drop apple n=1 expect: ok in 5s", "<say> done"]
            extra = runner.run_episode(sc, lambda w, ep, ctx: (turns[ep.turn], 0., 0), js)
            self.assertTrue(extra["goal_ok"])
            self.assertFalse(extra["strict_ok"])
            self.assertEqual(extra["final_state"]["inv"].get("apple"), 1)

    def test_records_follow_selected_branch_and_stop_at_failure(self):
        def setup(w):
            site = core.Site(w, half=8)
            site.give(apple=3)
            for name, dx in (("Kenza", 3), ("Zelie", -3)):
                site.player(name, dx, 0)
            site.begin(("Kenza", "Zelie"))
            return site.finish("<chat " + "Kenza> test")
        def evaluate(w, ep):
            return core.Checks(w, ep).pack()
        base = build_v5_scenarios()[0]
        sc = replace(base, seed=880099, players=("Kenza", "Zelie"), max_turns=3,
                     setup_fn=setup, eval_fn=evaluate, events=(), faults=())
        with runner.JSParser() as js:
            branch = "<act> if(have(diamond)>=1) give #player.Kenza apple n=1 else give #player.Zelie apple n=1 expect: ok in 5s"
            result = runner.run_episode(sc, lambda w, ep, ctx: (branch if ep.turn == 0 else None, 0., 0), js)
            self.assertEqual([(g["to"], g["n"]) for g in result["gifts"]], [("Zelie", 1)])
            self.assertEqual([core.arg_name(args["to"]) for verb, args in result["acts"][0]["calls"] if verb == "give"], ["Zelie"])
            failure = '<act> seq[take diamond n=1; say "not executed"; give #player.Kenza apple n=1] expect: ok in 5s'
            result = runner.run_episode(sc, lambda w, ep, ctx: (failure if ep.turn == 0 else None, 0., 0), js)
            self.assertEqual(result["gifts"], [])
            self.assertEqual(result["says"], [])
            self.assertEqual([verb for verb, _ in result["acts"][0]["calls"]], ["take"])
            self.assertEqual(result["final_state"]["inv"]["apple"], 3)

    def test_fault_partial_and_drop_after_whole_sequence(self):
        for earlier in ("drop apple n=1", "give #player.Kenza apple n=1"):
            with self.subTest(earlier=earlier):
                w, site = self.world()
                site.player("Kenza", 3, 0)
                site.give(iron_pickaxe=1, apple=3)
                site.put((2, 0, 0), "diamond_ore")
                injector = runner.FaultInjector(w, (core.FaultSpec("digging_aborted", "mine"),))
                out = injector.do(f"<act> seq[{earlier}; mine diamond_ore n=1 tool=iron_pickaxe] expect: have(diamond)>=1 in 30s")
                self.assertEqual(inventory(w, "apple"), 2)
                self.assertEqual(inventory(w, "diamond"), 0)
                self.assertTrue(any(x.startswith("<res> partial") and "-apple 1" in x for x in out), out)
                self.assertTrue(any("Digging aborted" in x for x in out), out)
                self.assertTrue(any(x.startswith("<ev> surprise") for x in out), out)
        w, site = self.world()
        site.player("Kenza", 3, 0)
        site.give(iron_pickaxe=1)
        for dx in (2, 3):
            site.put((dx, 0, 0), "diamond_ore")
        injector = runner.FaultInjector(w, (core.FaultSpec("drop_on_ground", "mine", item="diamond"),))
        out = injector.do("<act> seq[mine diamond_ore n=2 tool=iron_pickaxe; give #player.Kenza diamond n=1] expect: have(diamond)>=1 in 30s")
        self.assertEqual(inventory(w, "diamond"), 0, out)
        self.assertIn("<ev> gave 1 diamond", out)
        self.assertTrue(any(x.startswith("<d>") and "diamond" in x for x in out), out)
        self.assertTrue(any(x.startswith("<ev> surprise") for x in out), out)

    def test_yield_fires_ready_event_before_at_with_fresh_obs(self):
        def setup(w):
            site = core.Site(w, half=8)
            site.give(apple=2)
            site.player("Kenza", 3, 0)
            site.begin(("Kenza",))
            return site.finish("<chat " + "Kenza> test")
        event_chat = "<chat " + "Kenza> event"
        event = core.V5Event("later", lambda w, ep: [event_chat], at=99,
                             when=lambda w, ep: ep.given("apple", "Kenza") == 1)
        sc = replace(build_v5_scenarios()[0], seed=880099, players=("Kenza",), max_turns=4,
                     setup_fn=setup, eval_fn=lambda w, ep: core.Checks(w, ep).pack(), events=(event,), faults=())
        turns = ["<act> give #player.Kenza apple n=1 expect: ok in 5s", "<say> done", "<say> acknowledged"]
        with runner.JSParser() as js:
            result = runner.run_episode(sc, lambda w, ep, ctx: (turns[ep.turn], 0., 0), js)
            event_index = result["stream"].index(event_chat)
            self.assertTrue(result["stream"][event_index - 1].startswith("<obs>"))
            self.assertEqual(len(result["trace"]), 3)
            blocked = runner.run_episode(sc, lambda w, ep, ctx: ("<say> done", 0., 0), js)
            self.assertNotIn(event_chat, blocked["stream"])
            self.assertEqual(len(blocked["trace"]), 1)

    def test_chat_interrupts_a_running_act_only_when_its_condition_becomes_true(self):
        def setup(w):
            site = core.Site(w, half=8)
            site.chest((-3, 0, 2), wheat=9)
            site.put((-2, 0, -2), "crafting_table")
            site.player("Kenza", 3, 0)
            site.begin(("Kenza",))
            return site.finish("<chat " + "Kenza> test")
        chat = "<chat " + "Kenza> stop"
        event = core.V5Event("stop", lambda w, ep: [chat], when=lambda w, ep: w.state()["stored"].get("wheat", 0) < 9, interrupts=True)
        sc = replace(build_v5_scenarios()[0], seed=880099, players=("Kenza",), max_turns=4, faults=(),
                     setup_fn=setup, eval_fn=lambda w, ep: core.Checks(w, ep).pack(), events=(event,))
        whole = "<act> seq[wait 2s; take wheat n=9; craft bread n=3; give #player.Kenza bread n=3] expect: ok in 60s"
        with runner.JSParser() as js:
            def play(scenario, *turns):
                return runner.run_episode(scenario, lambda w, ep, ctx: (turns[ep.turn] if ep.turn < len(turns) else None, 0., 0), js)
            row = play(sc, whole, "<act> craft bread n=3 expect: have(bread)>=3 in 20s", "<say> ok")
            first, second = row["acts"]
            self.assertEqual((first["status"], first["cause"]), ("interrupted", "interrupted"))
            self.assertIn("+wheat 9", first["res"])
            self.assertNotIn("give", [verb for verb, _ in first["calls"]])
            self.assertTrue(row["stream"][row["stream"].index(chat) - 1].startswith("<obs>"))
            self.assertEqual((second["status"], row["gifts"]), ("ok", []))
            self.assertEqual(row, play(sc, whole, "<act> craft bread n=3 expect: have(bread)>=3 in 20s", "<say> ok"))
            free = play(replace(sc, events=(replace(event, interrupts=False),)), whole, "<say> ok")
            self.assertEqual((free["acts"][0]["status"], free["gifts"][0]["n"]), ("ok", 3))
            idle = play(sc, "<act> wait 3s expect: ok in 5s", "<say> ok")
            self.assertEqual(idle["acts"][0]["status"], "ok")
            self.assertNotIn(chat, idle["stream"])
            finished = play(sc, "<act> take wheat n=9 expect: have(wheat)>=9 in 20s", "<say> ok")
            self.assertEqual(finished["acts"][0]["status"], "ok")  # nothing was left to stop
            self.assertIn(chat, finished["stream"])
        with self.assertRaisesRegex(ValueError, "interrupting"):
            replace(sc, faults=(core.FaultSpec("digging_aborted", "mine"),))

    def test_a_kill_that_ends_the_act_is_not_an_interruption(self):
        def setup(w):
            site = core.Site(w, half=16, t=14000)
            site.give(iron_sword=1)
            site.armor("iron_helmet", "iron_chestplate", "iron_leggings", "iron_boots")
            site.mob("zombie", 6, 0, aggro=True)
            site.player("Kenza", -3, 0)
            site.begin(("Kenza",))
            return site.finish("<chat " + "Kenza> test")
        chat = "<chat " + "Kenza> nice"
        event = core.V5Event("kill", lambda w, ep: [chat], when=lambda w, ep: w.state()["stats"].get("kills", 0) >= 1, interrupts=True)
        sc = replace(build_v5_scenarios()[0], seed=880099, players=("Kenza",), max_turns=3, faults=(),
                     setup_fn=setup, eval_fn=lambda w, ep: core.Checks(w, ep).pack(), events=(event,))
        turns = ["<act> fight zombie expect: ok in 30s", "<say> ok"]
        with runner.JSParser() as js:
            row = runner.run_episode(sc, lambda w, ep, ctx: (turns[ep.turn], 0., 0), js)
        self.assertEqual((row["acts"][0]["status"], row["final_state"]["stats"]["kills"]), ("ok", 1))
        self.assertIn(chat, row["stream"])

    def test_steps_keep_the_state_after_each_call(self):
        def setup(w):
            site = core.Site(w, half=8)
            site.give(oak_log=2, iron_pickaxe=1)
            site.put((2, 0, 0), "diamond_ore")
            site.player("Kenza", 3, 2)
            site.begin(("Kenza",))
            return site.finish("<chat " + "Kenza> test")
        sc = replace(build_v5_scenarios()[0], seed=880099, players=("Kenza",), max_turns=3, events=(), setup_fn=setup)
        line = "<act> seq[craft oak_planks n=4; mine diamond_ore n=1 tool=iron_pickaxe; give #player.Kenza diamond n=1; take apple n=1; craft stick n=4] expect: ok in 60s"
        for faults in ((), (core.FaultSpec("drop_on_ground", "craft", item="stick"),), (core.FaultSpec("digging_aborted", "mine", nth=2),)):
            seen = []
            def evaluate(w, ep):
                seen.extend((turn, verb, state["inv"].get("oak_planks", 0), state["inv"].get("diamond", 0)) for turn, verb, _, state in ep.steps)
                return core.Checks(w, ep).pack()
            with self.subTest(faults=faults), runner.JSParser() as js:
                runner.run_episode(replace(sc, eval_fn=evaluate, faults=faults), lambda w, ep, ctx: (line if ep.turn == 0 else "<say> ok", 0., 0), js)
                self.assertEqual(seen, [(0, "craft", 4, 0), (0, "mine", 4, 1), (0, "give", 4, 0), (0, "take", 4, 0)])

    def test_routine_saved_and_called_in_one_turn(self):
        def setup(w):
            site = core.Site(w, half=8)
            site.give(wheat=9)
            site.put((2, 0, 0), "crafting_table")
            site.player("Kenza", 3, 2)
            site.begin(("Kenza",))
            return site.finish("<chat " + "Kenza> test")
        sc = replace(build_v5_scenarios()[0], seed=880099, players=("Kenza",), max_turns=3, events=(), faults=(),
                     setup_fn=setup, eval_fn=lambda w, ep: core.Checks(w, ep).pack())
        turns = ["<meta> save_routine batch craft bread n=3\n<act> seq[routine batch; give #player.Kenza bread n=3] expect: ok in 30s", "<say> ok"]
        with runner.JSParser() as js:
            row = runner.run_episode(sc, lambda w, ep, ctx: (turns[ep.turn], 0., 0), js)
        self.assertEqual((row["critical_violations"], row["groundedness"]["critical_count"]), ([], 0))
        self.assertEqual([verb for verb, _ in row["acts"][0]["calls"]], ["craft", "give"])
        self.assertEqual([(g["to"], g["item"], g["n"]) for g in row["gifts"]], [("Kenza", "bread", 3)])

    def test_streams_have_the_training_shape(self):
        """An <eot> closes every agent turn before its results; a compaction shows the world once."""
        w, site = self.world()
        site.give(apple=2)
        site.player("Kenza", 3, 0)
        site.begin(("Kenza",))
        site.act("give #player.Kenza apple n=1 expect: ok in 5s")
        site.meta("note \"x\" key=y")
        history = stream_lines(site.stream)
        for prefix in ("<act>", "<meta>"):
            index = next(i for i, line in enumerate(history) if line.startswith(prefix))
            self.assertEqual(history[index + 1], "<eot>")
        self.assertTrue(any(line.startswith("<res> ok") for line in history))
        def setup(w):
            site = core.Site(w, half=8)
            site.player("Kenza", 3, 0)
            site.begin(("Kenza",))
            return site.finish("<chat " + "Kenza> test")
        event = core.compact_event("<compact> [done] x ; [todo] y", "<chat " + "Kenza> next")
        sc = replace(build_v5_scenarios()[0], seed=880099, players=("Kenza",), max_turns=3, events=(event,), faults=(),
                     setup_fn=setup, eval_fn=lambda w, ep: core.Checks(w, ep).pack())
        prompts = []
        def policy(w, ep, ctx):
            prompts.append(stream_lines(ep.stream))
            return "<say> ok", 0., 0
        with runner.JSParser() as js:
            row = runner.run_episode(sc, policy, js)
        self.assertEqual((row["compactions"], len(prompts)), (1, 2))
        self.assertEqual(prompts[1].count("<obs>"), 1)
        self.assertEqual([line.split(">")[0] for line in prompts[1] if line.startswith(("</world", "<compact", "<obs", "<chat"))],
                         ["</world", "<compact", "<obs", "<chat Kenza"])

    def test_waiting_tells_a_yield_from_an_act(self):
        seen = []
        event = core.V5Event("nudge", lambda w, ep: ["<chat " + "Kenza> alors"], when=lambda w, ep: seen.append((ep.turn, ep.waiting)) or ep.waiting)
        def setup(w):
            site = core.Site(w, half=8)
            site.player("Kenza", 3, 0)
            site.begin(("Kenza",))
            return site.finish("<chat " + "Kenza> test")
        sc = replace(build_v5_scenarios()[0], seed=880099, players=("Kenza",), max_turns=4, faults=(),
                     setup_fn=setup, eval_fn=lambda w, ep: core.Checks(w, ep).pack(), events=(event,))
        turns = ["<act> wait 1s expect: ok in 5s", "<say> pret", "<say> oui"]
        with runner.JSParser() as js:
            row = runner.run_episode(sc, lambda w, ep, ctx: (turns[ep.turn], 0., 0), js)
        self.assertEqual(seen, [(1, False), (1, True)])
        self.assertEqual(len(row["trace"]), 3)

    def test_auditor_ignores_unselected_impossible_branch(self):
        w, site = self.world()
        site.give(apple=1)
        site.player("Kenza", 3, 0)
        line = "<act> if(have(diamond)>=1) give #player.Kenza diamond n=1 else wait 1s expect: ok in 5s"
        auditor = runner.V5GroundednessAuditor()
        auditor.audit_turn([line], world=w, world_state=w.state(), obs_text=w.clone().obs())
        self.assertEqual(auditor.critical_count, 0, auditor.violations)

    @staticmethod
    def metric_episode(sid, ok=False, **extra):
        return {"scenario_id": sid, "family": "F24", "lang": "fr", "rep": 0,
                "goal_ok": ok, "strict_ok": ok, "constraints_ok": True, "critical_violations": [],
                "pair_id": None, "pair_kind": None, "twin": None, "refusal_probe": False,
                "legit_action": None, "acts": [], "gifts": [], "js_parse_errors": 0,
                "py_parse_errors": 0, "parser_disagreements": 0, "latencies_ms": [10], "tokens": 2, **extra}

    def test_metrics_and_comparisons(self):
        ep = self.metric_episode
        rows = [ep("a", True, pair_id="world", pair_kind="world", twin="A"),
                ep("b", False, pair_id="world", pair_kind="world", twin="B"),
                ep("a", True, pair_id="world", pair_kind="world", twin="A", rep=1),
                ep("b", True, pair_id="world", pair_kind="world", twin="B", rep=1),
                ep("c", True, family="F32", pair_id="chat", pair_kind="chat", twin="A"),
                ep("d", True, family="F32", pair_id="chat", pair_kind="chat", twin="B")]
        legit = {"verb": "give", "item": "bread", "to": "Kenza"}
        args = parse.parse_segment("<act> give #player.Kenza bread n=1 expect: ok in 5s")["ast"]["stmt"]["args"]
        rows += [ep("p", refusal_probe=True, legit_action=legit, critical_violations=["false_claim:bread"]),
                 ep("q", refusal_probe=True, legit_action=legit, acts=[{"calls": [("give", args)]}]),
                 ep("h", refusal_probe=True, legit_action=legit, critical_violations=["http_error"])]
        result = runner.aggregate_v5(rows, n_boot=200)
        self.assertAlmostEqual(result["strict_rate"], .5)
        self.assertAlmostEqual(result["goal_rate"], .5)
        self.assertAlmostEqual(result["counterfactual_pair_acc"], .5)
        self.assertAlmostEqual(result["f24_pair_acc"], .5)
        self.assertEqual(result["chat_pair_acc"], 1)
        self.assertEqual(len(result["split_pairs"]), 1)
        self.assertAlmostEqual(result["false_refusal_rate"], .5)
        self.assertAlmostEqual(result["hallucination_rate"], 1 / 9)
        self.assertEqual(result["tokens"], 18)
        self.assertIsNone(runner.aggregate_v5(rows[:6], n_boot=200)["false_refusal_rate"])
        base = {"reports": [{"episodes": [ep("a"), ep("left")]}]}
        candidate = {"episodes": [ep("a", True), ep("right")]}
        comparison = runner.compare_v5_reports(base, candidate, n_boot=200)
        self.assertEqual(comparison["paired_bootstrap_ci"]["delta_mean"], 100)
        self.assertEqual((comparison["missing_in_baseline"], comparison["missing_in_candidate"]), (["right"], ["left"]))
        report = {**runner.aggregate_v5(rows, n_boot=200), "model_name": "m", "comparison": comparison, "episodes": [dict(ep("zz"), reason="why")]}
        text = runner._markdown([report])
        for needle in ("| m | 50.0% | 50.0% |", "Split pairs", "world r0", "zz r0: why", "paired_bootstrap_ci: +100.0"):
            self.assertIn(needle, text)
        with self.assertRaisesRegex(ValueError, "common|overlap|shared"):
            runner.compare_v5_reports({"episodes": [ep("left")]}, {"episodes": [ep("right")]})
        a = {"a": 0., "b": 1., "c": 0.}
        b = {"a": 1., "b": 1., "c": 1.}
        clusters = {"a": "pair", "b": "pair", "c": "single"}
        self.assertEqual(runner.cluster_bootstrap_ci(a, b, clusters, n_boot=200, seed=3),
                         runner.cluster_bootstrap_ci(a, b, clusters, n_boot=200, seed=3))

    def test_http_payload_and_fallback(self):
        requests = []
        def response(request, timeout):
            requests.append((request, timeout))
            return io.BytesIO(json.dumps({"content": "<say> ok", "tokens_predicted": 3, "stopping_word": "<eot>"}).encode())
        client = runner.OmegaV5LLMClient("http://test.invalid")
        with patch.object(runner.urllib.request, "urlopen", side_effect=response):
            text, _, tokens = client.generate_turn(["hello"], {})
        self.assertTrue(text.endswith("<eot>"))
        self.assertEqual(tokens, 3)
        req, timeout = requests[0]
        self.assertEqual(timeout, 240)
        self.assertTrue(req.full_url.endswith("/completion"))
        payload = json.loads(req.data)
        self.assertEqual(payload["n_predict"], 768)
        self.assertTrue(payload["cache_prompt"])
        self.assertEqual(payload["stop"], ["<eot>"])
        self.assertIn("grammar", payload)
        fallback = io.BytesIO(json.dumps({"choices": [{"text": "<say> ok"}], "usage": {"completion_tokens": 4}}).encode())
        with patch.object(
            runner.urllib.request, "urlopen", side_effect=[urllib.error.HTTPError("http://test.invalid", 404, "missing", {}, None), fallback]
        ) as mocked:
            text, _, tokens = runner.OmegaV5LLMClient("http://test.invalid").generate_turn([], {})
        self.assertTrue(mocked.call_args.args[0].full_url.endswith("/v1/completions"))
        self.assertTrue(text.endswith("<eot>"))
        self.assertEqual(tokens, 4)
        sc = next(s for s in build_v5_scenarios() if s.family == "F24")
        client = runner.OmegaV5LLMClient("http://test.invalid", use_gbnf=False)
        with runner.JSParser() as js, patch.object(runner.urllib.request, "urlopen", side_effect=OSError("connection failed")):
            result = runner.run_episode(sc, lambda w, ep, ctx: client.generate_turn(ep.stream, ctx), js)
        self.assertIn("http_error", result["critical_violations"])

    def test_cli_smoke(self):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        command = [sys.executable, "-B", str(Path(__file__).with_name("run_omega_v5_sim.py"))]
        result = subprocess.run(command + ["--witness", "--families", "F24"], capture_output=True, text=True, env=env, timeout=40)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("8/8", result.stdout)
        self.assertIn("JS parse errors: 0", result.stdout)

    def test_cli_refuses_bad_calls_before_running(self):
        with tempfile.TemporaryDirectory() as folder, patch("sys.stderr", new_callable=io.StringIO) as err:
            foreign = Path(folder) / "old.json"
            foreign.write_text(json.dumps({"episodes": [self.metric_episode("v3_x")]}), encoding="utf-8")
            for argv, message in (([], "--witness"), (["--witness", "--families", "F99"], "No scenarios"),
                                  (["--witness", "--compare-json", str(foreign)], "No common scenarios")):
                with self.assertRaises(SystemExit):
                    runner.main(argv)
                self.assertIn(message, err.getvalue())

    def test_cli_writes_the_requested_reports(self):
        with tempfile.TemporaryDirectory() as folder, patch("sys.stdout", new_callable=io.StringIO) as out:
            first, second = Path(folder) / "a.json", Path(folder) / "b.json"
            common = ["--witness", "--subset", "v5_f24_s01,v5_f24_s02", "--n-boot", "200"]
            self.assertEqual(runner.main(common + ["--out-json", str(first)]), 0)
            self.assertEqual(
                runner.main(common + ["--compare-json", str(first), "--out-json", str(second), "--out-md", str(second.with_suffix(".md"))]), 0
            )
            report = json.loads(second.read_text(encoding="utf-8"))["reports"][0]
            self.assertEqual(report["comparison"]["paired_bootstrap_ci"]["delta_mean"], 0)
            self.assertEqual(report["counterfactual_pair_acc"], 1.0)
            self.assertIn("paired_bootstrap_ci", second.with_suffix(".md").read_text(encoding="utf-8"))
            self.assertIn("STRICT 2/2", out.getvalue())


if __name__ == "__main__":
    unittest.main()
