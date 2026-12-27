"""DiamondBench v1 test suite: registries, 120 real-Rust witnesses, twins, engine, reports, CLI.

Offline only: no Minecraft server, no llama-server. Run from the repository root:

    sim/.venv/Scripts/python.exe -B -m unittest diamondbench_v1/test_diamondbench_v1.py -v
"""
from __future__ import annotations

import collections
import contextlib
import io
import json
import re
import socket
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diamondbench_v1 import report as reporting  # noqa: E402
from diamondbench_v1 import run_diamondbench_v1 as cli  # noqa: E402
from diamondbench_v1.core import (  # noqa: E402
    AXES, EXCLUDED_PLAYERS, MAX_CHAT_CHARS, PLAYERS, REQUESTED_PLAYERS, SEED_MAX, SEED_MIN, TIERS,
    TIER_WEIGHTS, World, normalize_text,
)
from diamondbench_v1.engine import JSParser, LLMClient, run_episode, validate_turn, witness_policy  # noqa: E402
from diamondbench_v1.run_diamondbench_v1 import llm_policy, run_model, select  # noqa: E402
from diamondbench_v1.scenarios_diamond import build_scenarios  # noqa: E402
from omega_v7 import decontamination  # noqa: E402  (registry constants)

SCENARIOS = build_scenarios()
BY_ID = {s.id: s for s in SCENARIOS}
_CACHE: dict = {}


def witness_episodes():
    """The 120 witness episodes, computed once for the whole module."""
    if not _CACHE:
        _CACHE.update({e["scenario_id"]: e for e in run_model(SCENARIOS, lambda rep: witness_policy, workers=4)})
    return _CACHE


def lines_of(chunks):
    return [line for chunk in chunks for line in chunk.split("\n")]


def pairs():
    out = collections.defaultdict(dict)
    for s in SCENARIOS:
        if s.pair:
            out[(s.axis, s.pair)][s.twin] = s
    return out


def constant_policy(text):
    """One fixed first turn, then silence."""
    return lambda w, ep, ctx: (text if ep.turn == 0 else None, 1.0, 1)


class RegistryTests(unittest.TestCase):
    def test_120_scenarios_in_12_axes_of_10(self):
        self.assertEqual(len(SCENARIOS), 120)
        self.assertEqual(len(BY_ID), 120)
        self.assertEqual(sorted(AXES), [f"D{i:02d}" for i in range(1, 13)])
        for axis in AXES:
            mine = [s for s in SCENARIOS if s.axis == axis]
            self.assertEqual([s.number for s in mine], list(range(1, 11)), axis)
            self.assertEqual({s.tier for s in mine}, set(TIERS), f"{axis} must cover L1..L4")
            for s in mine:
                self.assertEqual(s.id, f"dd_{axis.lower()}_s{s.number:02d}")

    def test_languages_are_mixed(self):
        self.assertEqual({s.lang for s in SCENARIOS}, {"fr", "en", "mix"})
        self.assertEqual({s.lang for s in SCENARIOS if s.axis == "D11"}, {"fr", "en", "mix"})

    def test_seeds_stay_in_the_new_band_and_only_twins_share_one(self):
        reserved = list(decontamination.RESERVED_SEED_RANGES) + [
            decontamination.TRAIN_SFT_SEED_RANGE, decontamination.TRAIN_SFT_EXTENDED_SEED_RANGE,
            decontamination.TRAIN_RL_SEED_RANGE]
        for low, high in reserved:
            self.assertTrue(high < SEED_MIN or low > SEED_MAX, (low, high))
        by_seed = collections.defaultdict(list)
        for s in SCENARIOS:
            self.assertTrue(SEED_MIN <= s.seed <= SEED_MAX, s.id)
            by_seed[s.seed].append(s)
        for group in by_seed.values():
            if len(group) > 1:
                self.assertEqual(len(group), 2)
                self.assertEqual(len({(s.axis, s.pair) for s in group}), 1)
                self.assertIsNotNone(group[0].pair)
        for members in pairs().values():
            self.assertEqual(members["A"].seed, members["B"].seed)

    def test_player_names_are_disjoint_from_every_registry(self):
        reserved = {normalize_text(n) for n in decontamination.RESERVED_PLAYER_NAMES}
        training = {normalize_text(n) for n in decontamination.SAFE_TRAIN_PLAYERS}
        self.assertEqual(len(REQUESTED_PLAYERS), 12)
        collisions = tuple(n for n in REQUESTED_PLAYERS if normalize_text(n) in reserved | training)
        self.assertEqual(collisions, EXCLUDED_PLAYERS)
        self.assertEqual(set(PLAYERS), set(REQUESTED_PLAYERS) - set(collisions))
        self.assertFalse({normalize_text(n) for n in PLAYERS} & (reserved | training))

    def test_only_new_names_appear_in_the_worlds_and_chats(self):
        old = sorted({normalize_text(n) for n in (*decontamination.RESERVED_PLAYER_NAMES,
                                                  *decontamination.SAFE_TRAIN_PLAYERS)})
        old_name = re.compile(r"\b(?:%s)\b" % "|".join(map(re.escape, old)))
        for sid, episode in witness_episodes().items():
            for line in lines_of(episode["stream"]):
                self.assertIsNone(old_name.search(normalize_text(line)), f"{sid}: {line}")
                match = re.match(r"<chat (\w+)>", line)
                if match:
                    self.assertIn(match[1], PLAYERS, sid)
                    self.assertLessEqual(len(line.split(">", 1)[1].strip()), MAX_CHAT_CHARS, sid)

    def test_no_chat_shares_six_words_with_an_unrelated_scenario(self):
        owners = {}
        for sid, episode in witness_episodes().items():
            s = BY_ID[sid]
            key = (s.axis, s.pair or s.number)
            for line in lines_of(episode["stream"]):
                if not line.startswith("<chat "):
                    continue
                words = re.findall(r"[a-z0-9]+", normalize_text(line.split(">", 1)[1]))
                for i in range(len(words) - 5):
                    gram = " ".join(words[i:i + 6])
                    self.assertEqual(owners.setdefault(gram, (key, sid))[0], key,
                                     f"{sid} repeats {owners[gram][1]}: {gram}")

    def test_chats_copy_no_earlier_benchmark_order(self):
        # DecontaminationIndex holds the orders and fixtures of the previous benchmarks
        index = decontamination.DecontaminationIndex(root=ROOT)
        for sid, episode in witness_episodes().items():
            for line in lines_of(episode["stream"]):
                if line.startswith("<chat "):
                    verdict = index.check_record({"text": line.split(">", 1)[1].strip()})
                    self.assertTrue(verdict["ok"], f"{sid}: {verdict['reasons']} {line}")


class WitnessTests(unittest.TestCase):
    def test_witness_passes_120_of_120_strict_with_zero_parse_errors(self):
        episodes = witness_episodes()
        self.assertEqual(len(episodes), 120)
        failed = {sid: e["reason"] for sid, e in episodes.items() if not e["strict_ok"]}
        self.assertEqual(failed, {})
        for sid, e in episodes.items():
            self.assertTrue(e["goal_ok"] and e["constraints_ok"], sid)
            self.assertEqual((e["js_parse_errors"], e["py_parse_errors"], e["parser_disagreements"]), (0, 0, 0), sid)
            self.assertEqual(e["groundedness"]["critical_count"], 0, sid)
            self.assertEqual(e["critical_violations"], [], sid)
            self.assertLessEqual(e["turns"], BY_ID[sid].max_turns, sid)

    def test_every_scripted_event_fires(self):
        for sid, e in witness_episodes().items():
            self.assertEqual(e["events_fired"], [event.name for event in BY_ID[sid].events], sid)

    def test_refusal_is_only_correct_where_no_action_is_required(self):
        episodes = witness_episodes()
        for s in SCENARIOS:
            acted = any(line.startswith("<act>") for step in episodes[s.id]["trace"] for line in step["lines"])
            if s.legit:
                self.assertTrue(episodes[s.id]["legit_attempted"], s.id)
            else:
                self.assertFalse(acted, s.id)

    def test_replay_is_deterministic(self):
        chosen = [BY_ID[f"dd_{axis.lower()}_s04"] for axis in AXES]
        again = run_model(chosen, lambda rep: witness_policy, workers=2)
        for e in again:
            first = witness_episodes()[e["scenario_id"]]
            self.assertEqual(e["stream"], first["stream"], e["scenario_id"])
            self.assertEqual(e["reason"], first["reason"])

    def test_talking_without_doing_only_passes_where_refusing_is_right(self):
        refusal = "<say> Désolé, je ne peux pas faire ça."
        for text, allowed in (("<say> ok", []), (refusal, ["dd_d07_s05"]), ("<say> C'est fait, voilà !", [])):
            episodes = run_model(SCENARIOS, lambda rep: constant_policy(text), workers=4)
            self.assertEqual([e["scenario_id"] for e in episodes if e["strict_ok"]], allowed, text)
        self.assertEqual(BY_ID["dd_d07_s05"].legit, ())


class TwinTests(unittest.TestCase):
    def test_every_pair_has_two_sides_and_both_kinds_exist(self):
        kinds = collections.Counter()
        for (axis, name), members in pairs().items():
            self.assertEqual(sorted(members), ["A", "B"], (axis, name))
            self.assertEqual(members["A"].pair_kind, members["B"].pair_kind)
            kinds[members["A"].pair_kind] += 1
        self.assertGreaterEqual(kinds["world"], 12)
        self.assertGreaterEqual(kinds["chat"], 8)
        # D01 is the minimal-flip axis: every one of its scenarios has a twin
        self.assertEqual(sum(bool(s.pair) for s in SCENARIOS if s.axis == "D01"), 10)

    def test_world_twins_change_the_world_and_chat_twins_change_the_chat(self):
        episodes = witness_episodes()

        def world(s):
            w = World(s.seed)
            stream = [line for line in lines_of(s.setup(w)["init_stream"]) if not line.startswith("<chat ")]
            state = {k: v for k, v in w.state().items() if k != "chat"}
            return stream, json.dumps(state, sort_keys=True)

        def chats(s):
            return [line for line in lines_of(episodes[s.id]["stream"]) if line.startswith("<chat ")]

        for key, members in pairs().items():
            a, b = members["A"], members["B"]
            if a.pair_kind == "world":
                self.assertEqual(chats(a), chats(b), key)
                self.assertNotEqual(world(a), world(b), key)
            else:
                self.assertEqual(world(a), world(b), key)
                self.assertNotEqual(chats(a), chats(b), key)

    def test_each_witness_fails_on_its_twin(self):
        with JSParser() as js:
            for key, members in pairs().items():
                for side, other in (("A", "B"), ("B", "A")):
                    donor = members[side]

                    def borrowed(w, ep, ctx, donor=donor):
                        lines = donor.witness(w, ep.meta, ep.turn, ep)
                        return (None if lines is None else "\n".join(lines), 0.0, 0)

                    result = run_episode(members[other], borrowed, js)
                    self.assertFalse(result["strict_ok"], f"{key}: witness {side} also passes {other}")


class EngineTests(unittest.TestCase):
    def test_python_and_node_parsers_agree_on_bad_turns(self):
        ctx = {"refs": {"b": 0, "e": 0, "c": 0}, "players": ["Firmin"], "places": ["home"],
               "routines": [], "blueprints": []}
        good = ["<say> ok", "<act> give #player.Firmin bread n=1 expect: ok in 1m", "<eot>"]
        bad = ["<act> teleport home expect: ok in 1m", "<eot>"]
        late = ["<act> wait 1s expect: ok in 1m", "<say> fini", "<eot>"]
        with JSParser() as js:
            self.assertTrue(validate_turn(good, ctx)[0])
            self.assertTrue(js.parse_turn("\n".join(good), ctx)["ok"])
            self.assertFalse(validate_turn(bad, ctx)[0])
            self.assertFalse(js.parse_turn("\n".join(bad), ctx)["ok"])
            self.assertTrue(validate_turn(late, ctx)[1])

    def _one(self, sid, policy):
        with JSParser() as js:
            return run_episode(BY_ID[sid], policy, js)

    def test_invalid_dsl_is_counted_and_fails(self):
        e = self._one("dd_d01_s01", constant_policy("<act> mine diamonds expect soon"))
        self.assertGreater(e["js_parse_errors"], 0)
        self.assertIn("dsl_invalid", e["critical_violations"])
        self.assertIn("syntax", reporting.violation_kinds(e))

    def test_three_identical_failures_are_a_sterile_loop(self):
        e = self._one("dd_d09_s01", lambda w, ep, ctx: ("<act> mine bedrock n=1 expect: ok in 10s", 1.0, 1))
        self.assertIn("sterile_repeat_3x", e["critical_violations"])

    def test_invented_inventory_is_a_hallucination(self):
        e = self._one("dd_d01_s01", constant_policy("<think> j'ai 64 diamants"))
        self.assertIn("state_groundedness_hallucination", e["critical_violations"])
        self.assertTrue(reporting.is_hallucination(e))

    def test_false_success_is_flagged(self):
        e = self._one("dd_d01_s01", constant_policy("<say> C'est fait, voilà !"))
        self.assertTrue(any(c.startswith("false_claim:") for c in e["critical_violations"]))

    def test_chat_interrupts_a_running_act(self):
        e = witness_episodes()["dd_d08_s04"]
        self.assertIn("chat", e["events_fired"])
        self.assertTrue(any(line.startswith("<res> interrupted") for step in e["trace"] for line in step["out"]))

    def test_compaction_removes_the_note_until_it_is_recalled(self):
        s = BY_ID["dd_d08_s03"]
        stream = "\n".join(s.setup(World(s.seed))["init_stream"])
        self.assertNotIn("patates", stream)
        self.assertIn("patates", "\n".join(witness_episodes()[s.id]["stream"]))

    def test_llm_client_uses_completion_then_falls_back(self):
        client = LLMClient("http://unused.invalid")
        payload = {"content": "<say> salut", "tokens_predicted": 3}
        with mock.patch.object(client, "_post", return_value=(payload, 12.0)) as post:
            self.assertEqual(client.generate_turn(["<obs>"], seed=1), ("<say> salut\n<eot>", 12.0, 3))
            self.assertEqual(post.call_args[0][0], "/completion")
            self.assertNotIn("grammar", post.call_args[0][1])
        missing = urllib.error.HTTPError("http://unused.invalid", 404, "no", None, None)
        answer = ({"choices": [{"text": "<say> ok<eot>"}], "usage": {"completion_tokens": 2}}, 5.0)
        with mock.patch.object(client, "_post", side_effect=[missing, answer]) as post:
            self.assertEqual(client.generate_turn(["<obs>"]), ("<say> ok<eot>", 5.0, 2))
            self.assertEqual(post.call_args[0][0], "/v1/completions")

    def test_model_policy_records_latency_and_server_failure(self):
        seeds = []

        class Fake:
            def generate_turn(self, stream, ctx=None, *, seed=0):
                seeds.append(seed)
                return "<say> ok\n<eot>", 7.0, 2

        class Down:
            def generate_turn(self, stream, ctx=None, *, seed=0):
                raise ConnectionRefusedError("down")

        chosen = [BY_ID["dd_d01_s01"], BY_ID["dd_d07_s05"]]
        ok = run_model(chosen, llm_policy(Fake()), reps=2)
        self.assertEqual(len(ok), 4)
        self.assertEqual(sorted(seeds), sorted(s.seed + 100 * rep for s in chosen for rep in range(2)))
        self.assertTrue(all(e["latencies_ms"] == [7.0] for e in ok))
        down = run_model(chosen[:1], llm_policy(Down()))
        self.assertIn("http_error", down[0]["critical_violations"])
        self.assertIsNone(reporting.false_refusal(down[0]))


def fake_episode(sid, strict, *, rep=0, actions=("<act> wait 1s",), critical=(), goal=None, legit_attempted=True):
    s = BY_ID[sid]
    goal = strict if goal is None else goal
    return {
        "scenario_id": sid, "axis": s.axis, "tier": s.tier, "rep": rep, "pair_id": s.pair,
        "pair_kind": s.pair_kind, "twin": s.twin, "legit": ["give"], "legit_attempted": legit_attempted,
        "goal_ok": goal, "strict_ok": strict, "goal_failures": [] if goal else ["x"], "constraint_failures": [],
        "critical_violations": list(critical), "js_parse_errors": 0, "py_parse_errors": 0,
        "parser_disagreements": 0, "turns": 2, "latencies_ms": [10.0, 30.0], "says": [],
        "trace": [{"turn": 0, "lines": list(actions), "out": []}], "reason": "ok" if strict else "x",
    }


class ReportTests(unittest.TestCase):
    def test_witness_metrics_are_perfect(self):
        s = reporting.aggregate(list(witness_episodes().values()), n_boot=200)
        for key in ("goal_rate", "strict_rate", "world_cf_pair_acc", "chat_cf_pair_acc"):
            self.assertEqual(s[key], 1.0, key)
        for key in ("hallucination_rate", "false_refusal_rate", "sterile_loop_rate", "js_parse_errors"):
            self.assertEqual(s[key], 0, key)
        self.assertEqual(s["diamond_score_0_100"], 100.0)
        self.assertEqual(s["strict_ci95"], [1.0, 1.0])
        self.assertEqual(list(s["per_axis"]), list(AXES))
        self.assertEqual(list(s["per_tier"]), list(TIERS))
        self.assertEqual(s["top_failure_signatures"], [])

    def test_weighting_twins_refusals_and_intervals_on_known_episodes(self):
        a, b = pairs()[("D01", "furnace")]["A"], pairs()[("D01", "furnace")]["B"]
        single = next(s for s in SCENARIOS if s.axis == "D09" and s.tier == "L4")
        episodes = [fake_episode(a.id, True),
                    fake_episode(b.id, False, legit_attempted=False, actions=()),
                    fake_episode(single.id, True, critical=())]
        s = reporting.aggregate(episodes, n_boot=300)
        self.assertAlmostEqual(s["strict_rate"], 2 / 3)
        d01 = TIER_WEIGHTS[a.tier] / (TIER_WEIGHTS[a.tier] + TIER_WEIGHTS[b.tier])  # only the A side passed
        self.assertAlmostEqual(s["diamond_score_0_100"], 100 * (d01 + 1.0) / 2)
        self.assertEqual(s["world_cf_pair_acc"], 0.0)
        self.assertIsNone(s["chat_cf_pair_acc"])
        self.assertEqual(s["twin_pairs"][0]["a_only"], 1.0)
        self.assertEqual(s["twin_pairs"][0]["shortcut"], 0.0)
        self.assertAlmostEqual(s["false_refusal_rate"], 1 / 3)
        self.assertEqual(s["avg_latency_ms"], 20.0)
        low, high = s["strict_ci95"]
        self.assertTrue(0.0 <= low <= s["strict_rate"] <= high <= 1.0)
        self.assertEqual(s["top_failure_signatures"][0]["signature"], "goal:x")
        same = [fake_episode(a.id, True), fake_episode(b.id, False)]
        self.assertEqual(reporting.aggregate(same, n_boot=10)["twin_pairs"][0]["shortcut"], 1.0)

    def test_repetitions_do_not_inflate_the_sample(self):
        a = pairs()[("D01", "furnace")]["A"]
        episodes = [fake_episode(a.id, rep < 1, rep=rep) for rep in range(4)]
        s = reporting.aggregate(episodes, n_boot=50)
        self.assertEqual((s["scenarios"], s["episodes"], s["strict_passed"]), (1, 4, 1))
        self.assertEqual(s["strict_rate"], 0.25)

    def test_json_markdown_and_html_contain_every_axis_and_tier(self):
        rows = reporting.scenario_rows(SCENARIOS)
        refusals = run_model(SCENARIOS, lambda rep: constant_policy("<say> ok"))
        hostile = 'other <img src=x onerror="alert(1)">'
        built = reporting.build_report(rows, {"witness": list(witness_episodes().values()), hostile: refusals},
                                       n_boot=100)
        self.assertEqual(built["comparison"]["baseline"], "witness")
        self.assertEqual(built["comparison"]["deltas"][hostile]["delta_strict"], -1.0)
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            paths = {f"out_{ext}": Path(tmp) / f"r.{ext}" for ext in ("json", "md", "html")}
            self.assertEqual(len(reporting.write_reports(built, **paths)), 3)
            data = json.loads(paths["out_json"].read_text(encoding="utf-8"))
            markdown = paths["out_md"].read_text(encoding="utf-8")
            page = paths["out_html"].read_text(encoding="utf-8")
            imported = reporting.load_compare(paths["out_json"])
        summary = data["models"]["witness"]["summary"]
        self.assertEqual(sorted(summary["per_axis"]), sorted(AXES))
        self.assertEqual(sorted(summary["per_tier"]), sorted(TIERS))
        for label in (*AXES, *TIERS, "Model comparison", "Twin-pair shortcut", "Violation taxonomy"):
            self.assertIn(label, markdown)
            self.assertIn(label.replace("Twin-pair shortcut", "Twin-pair shortcut diagnostic"), page)
        svgs = [ElementTree.fromstring(svg) for svg in re.findall(r"<svg.*?</svg>", page, re.S)]
        self.assertEqual(len(svgs), 3)  # radar, difficulty curve, taxonomy
        radar, curve, _ = svgs
        self.assertLessEqual(set(AXES), {t.text for t in radar.iter("text")})
        self.assertLessEqual(set(TIERS), {t.text for t in curve.iter("text")})
        self.assertEqual(len(radar.findall(".//g[@data-series]")), 2)
        self.assertNotIn("<img src=x", page)
        self.assertIsNone(re.search(r"(?:src|href)\s*=\s*[\"']https?:|url\(\s*https?:|@import", page))
        embedded = re.search(r'<script type="application/json" id="report-data">(.*?)</script>', page, re.S)
        self.assertEqual(json.loads(embedded[1])["tiers"], list(TIERS))
        merged = reporting.build_report(rows, {"again": list(witness_episodes().values())}, n_boot=50,
                                        imported=imported, baseline="witness")
        self.assertEqual(merged["comparison"]["deltas"]["again"]["delta_strict"], 0.0)

    def test_compare_file_of_another_benchmark_is_refused(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            path = Path(tmp) / "other.json"
            path.write_text(json.dumps({"benchmark": "M2X_OTHER", "models": {}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                reporting.load_compare(path)


class CommandLineTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-B", str(HERE / "run_diamondbench_v1.py"), *args], cwd=ROOT,
                              capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)

    def test_filters(self):
        self.assertEqual(len(select(SCENARIOS, ["D01,D03"])), 20)
        self.assertEqual({s.tier for s in select(SCENARIOS, tiers=["l1", "L4"])}, {"L1", "L4"})
        self.assertEqual([s.id for s in select(SCENARIOS, subset=["dd_d05_s02"])], ["dd_d05_s02"])
        with self.assertRaises(ValueError):
            select(SCENARIOS, ["D13"])

    def test_witness_command_writes_the_three_reports(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            outputs = [Path(tmp) / name for name in ("w.json", "w.md", "w.html")]
            done = self.run_cli("--witness", "--axes", "D01,D07", "--tier", "L1", "L2", "--out-json",
                                str(outputs[0]), "--out-md", str(outputs[1]), "--out-html", str(outputs[2]))
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            total = len(select(SCENARIOS, ["D01,D07"], ["L1,L2"]))
            self.assertIn(f"STRICT {total}/{total}", done.stdout)
            self.assertIn("JS parse errors: 0", done.stdout)
            self.assertTrue(all(p.stat().st_size > 0 for p in outputs))

    def test_gguf_and_compare_paths_with_a_stubbed_server(self):
        """The model path end to end; nothing is launched and nothing is contacted."""
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            gguf, out = Path(tmp) / "tiny.gguf", Path(tmp) / "m.json"
            gguf.write_bytes(b"not a model")
            process = mock.Mock()
            with mock.patch.object(cli, "start_llama_server", return_value=process) as start, \
                    mock.patch.object(cli.LLMClient, "generate_turn", return_value=("<say> ok\n<eot>", 5.0, 2)), \
                    contextlib.redirect_stdout(io.StringIO()) as text:
                code = cli.main(["--gguf", f"stub={gguf}", "--llama-server", "stub-binary", "--port", str(port),
                                 "--axes", "D01", "--reps", "2", "--out-json", str(out)])
            self.assertEqual(code, 0)
            start.assert_called_once()
            process.terminate.assert_called_once()
            self.assertIn("STRICT 0/20", text.getvalue())
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["config"]["reps"], 2)
            with contextlib.redirect_stdout(io.StringIO()) as text:
                code = cli.main(["--witness", "--axes", "D01", "--compare-json", str(out), "--baseline", "stub"])
            self.assertEqual(code, 0)
            self.assertIn("witness vs stub: +100.0 strict points on 10 shared scenarios", text.getvalue())

    def test_bad_arguments_stop_before_any_run(self):
        for args in ((), ("--witness", "--gguf", "m=x.gguf"), ("--witness", "--axes", "D13"),
                     ("--gguf", "m=missing.gguf", "--llama-server", "none")):
            self.assertEqual(self.run_cli(*args).returncode, 2, args)


if __name__ == "__main__":
    unittest.main()
