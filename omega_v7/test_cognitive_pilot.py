"""Comprehensive verification suite for M2X OMEGA v7 Cognitive Pilot & Live Executor patches.

Run with:
    PYTHONIOENCODING=utf-8 ./sim/.venv/Scripts/python.exe -B omega_v7/test_cognitive_pilot.py
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl"), str(ROOT / "executor")):
    if p not in sys.path:
        sys.path.insert(0, p)

import parse  # noqa: E402
from m2x import World  # noqa: E402
from cognitive_pilot import (  # noqa: E402
    CertainState,
    CognitiveEpisode,
    CommitmentStack,
    CuriosityTracker,
    EventJournal,
    LoopDetector,
    MoodTracker,
    PersonaProfile,
    estimate_upgrade_gain,
    evaluate_tool_upgrade,
    extract_terminal_effect,
)
import live_pilot  # noqa: E402


@dataclass
class DummyTurn:
    text: str
    ms: float = 12.0
    tokens: int = 16
    prompt_tokens: int = 120


class ScriptedBrain:
    """Deterministic test brain returning pre-scripted turns and recording received streams."""

    def __init__(self, turns: List[str]):
        self._turns = list(turns)
        self.idx = 0
        self.seen_streams: List[List[str]] = []
        self.seen_ctxs: List[dict] = []

    def reset(self) -> None:
        self.idx = 0

    def turn(self, stream, ctx, mode="any", scenario=None):
        self.seen_streams.append(list(stream))
        self.seen_ctxs.append(dict(ctx))
        if self.idx >= len(self._turns):
            return DummyTurn("<eot>")
        txt = self._turns[self.idx]
        self.idx += 1
        return DummyTurn(txt)


class DynamicPlayerWorldWrapper:
    """Wraps a real Rust `World` to simulate dynamic players joining/leaving (like `Real.players()`)."""

    def __init__(self, world: World, initial_players: Optional[List[str]] = None):
        self._w = world
        self.sim = world.sim
        self._players = list(initial_players or [])

    def set_players(self, players: List[str]) -> None:
        self._players = list(players)

    def players(self) -> List[str]:
        return list(self._players)

    def obs(self) -> str:
        return self._w.obs()

    def do(self, line: str) -> List[str]:
        return self._w.do(line)

    def state(self) -> dict:
        return self._w.state()

    def setup(self, **cmd) -> None:
        self._w.setup(**cmd)

    def ctx(self):
        return self._w.ctx()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_post_death_compaction_and_dedup() -> None:
    """Post-death compaction: death event once, life_id increments, inv - == 0, stale refs cleared."""
    w = World(seed=104242)
    w.setup(cmd="give", item="cobblestone", n=12)
    w.setup(cmd="give", item="oak_log", n=4)

    brain = ScriptedBrain([
        "<say> ok je repars de zero\n<act> wait 1s expect: ok in 2s\n<eot>",
        "<act> wait 1s expect: ok in 2s\n<eot>",
    ])
    ep = CognitiveEpisode(w, brain, session_id="test-death")
    ep.add(ep.build_world_header(), w.obs())

    assert ep.state_tracker.life_id == 1
    assert ep.state_tracker.inv_certain is True
    assert ep.state_tracker.count("cobblestone") == 12

    # Simulate death rupture + empty inventory on respawn
    death_line = "<ev> died zombie at (10,64,-4)"
    ep.add(death_line)
    # Duplicate death injection must be deduplicated by EventJournal!
    ep.add(death_line)
    assert len(ep.journal.death_event_ids) == 1, f"Expected 1 death in journal, got {ep.journal.death_event_ids}"
    assert ep.state_tracker.life_id == 2
    assert ep.state_tracker.refs == {"b": 0, "e": 0, "c": 0}
    assert ep.state_tracker.inv is None  # unknown until fresh post-respawn <obs>
    assert ep.state_tracker.needs_fresh_obs is True

    # Empty the inventory on respawn so fresh <obs> reports `inv -`
    w.setup(cmd="clear_inv")

    # Turn 1 triggers rupture compaction automatically before calling brain
    r1 = ep.turn()
    assert r1 == "act"
    assert ep.m["compactions"] == 1

    # Inspect stream passed to brain on Turn 1
    s1 = "\n".join(brain.seen_streams[0])
    assert "vie 2" in s1, s1
    assert "cobblestone 12" not in s1, "Stale inventory leaked into post-death stream!"
    assert s1.count("<ev> died zombie") == 1, f"Death should appear exactly once before respawn obs:\n{s1}"
    assert "inv - ;" in s1, f"Expected empty `inv -` in fresh obs:\n{s1}"
    assert ep.state_tracker.inv_certain is True
    assert ep.state_tracker.count("cobblestone") == 0, "Empty `inv -` MUST be exact 0!"
    assert ep.state_tracker.count("oak_log") == 0

    # Force a SECOND compaction -> death event MUST NOT be replayed a second time!
    ep.compact(reason="budget")
    s2 = "\n".join(ep.stream)
    assert s2.count("<ev> died zombie") == 0, f"Death event was replayed twice across compaction!\n{s2}"
    assert len(ep.journal.death_event_ids) == 1
    assert ep.state_tracker.count("cobblestone") == 0
    print("  [PASS] test_post_death_compaction_and_dedup")


def test_dynamic_online_player_refresh() -> None:
    """`<world>` dynamically refreshes online_players after compaction (never stuck at startup)."""
    base_w = World(seed=104243)
    w = DynamicPlayerWorldWrapper(base_w, initial_players=[])
    brain = ScriptedBrain(["<eot>"])

    # Even if legacy startup header mentioned nobody online, compaction rebuilds dynamically
    ep = CognitiveEpisode(
        w,
        brain,
        header=["<world>", "personne de connecte, tu joues seul.", "</world>"],
        session_id="test-players",
    )
    ep.add(ep.build_world_header(), w.obs())
    assert "seul en ligne" in ep.stream[0]
    assert "personne de connecte" not in ep.stream[0]

    # Player Noan joins
    w.set_players(["Noan"])
    ep.compact(reason="budget")
    world_hdr_1 = ep.stream[0]
    assert "Noan" in world_hdr_1, f"Missing live player Noan in compacted <world>:\n{world_hdr_1}"
    assert "personne de connecte" not in world_hdr_1
    assert "seul en ligne" not in world_hdr_1

    # Second player Maya joins
    w.set_players(["Noan", "Maya"])
    ep.compact(reason="budget")
    world_hdr_2 = ep.stream[0]
    assert "Maya" in world_hdr_2 and "Noan" in world_hdr_2, world_hdr_2
    assert ep.ctx()["players"] == ["Maya", "Noan"]
    print("  [PASS] test_dynamic_online_player_refresh")


def test_chat_preservation_before_obs_and_commitments() -> None:
    """Active `<chat>` preserved verbatim with original event_id BEFORE `<obs>`, loss_weight=0."""
    w = World(seed=104244)
    brain = ScriptedBrain(["<eot>"])
    ep = CognitiveEpisode(w, brain, session_id="test-chat-preserve")
    ep.add(ep.build_world_header(), w.obs())

    # Add a bot proposal first, then a player order -> player order takes precedence
    ep.commitments.add_bot_proposal("decorer la tour", event_id=999, tick=10)
    chat_order = "<chat Noan> Le toit d'abord, les vitres peuvent attendre."
    added = ep.add(chat_order)
    assert len(added) == 1
    orig_chat_eid = added[0]

    # Add 4 more orders to verify <= 3 projection cap in <world>
    ep.add("<chat Alex> Apporte 8 torches apres le toit.")
    ep.add("<chat Maya> Mine du fer au nord.")
    ep.add("<chat Leo> Range le coffre a la base.")
    ep.add("<chat Theo> Fais une pioche en pierre.")

    ep.compact(reason="budget")

    # Verify ordering: <world> -> preserved <chat> -> <obs>
    world_idx = next(i for i, l in enumerate(ep.stream) if l.startswith("<world>"))
    obs_idx = next(i for i, l in enumerate(ep.stream) if l.startswith("<obs>"))
    chat_indices = [i for i, l in enumerate(ep.stream) if l.startswith("<chat ")]
    assert chat_indices, "Active <chat> orders were dropped during compaction!"
    assert all(world_idx < ci < obs_idx for ci in chat_indices), (
        f"Expected preserved <chat> BEFORE <obs>, got world={world_idx}, chats={chat_indices}, obs={obs_idx}"
    )
    assert chat_order in ep.stream[:obs_idx], f"Verbatim chat order missing before <obs>:\n{ep.stream[:obs_idx]}"

    # Verify <= 3 commitments projected in <world>
    world_lines = ep.stream[world_idx].splitlines()
    comm_lines = [l for l in world_lines if l.startswith(("engagement ", "suspendu ", "proposition "))]
    assert len(comm_lines) <= 3, f"Projected >3 commitments into <world>: {comm_lines}"

    # Verify export_training_record preserves original event_id & loss_weight=0 on replayed lines
    rec = ep.export_training_record()
    assert orig_chat_eid in rec["event_ids"]
    assert orig_chat_eid in rec["replay_event_ids"]
    replayed_chat_entries = [
        e for e in rec["stream_entries"] if e["event_id"] == orig_chat_eid and e["text"] == chat_order
    ]
    assert len(replayed_chat_entries) == 1
    assert replayed_chat_entries[0]["replayed"] is True
    assert replayed_chat_entries[0]["loss_weight"] == 0.0

    # Verify cancellation & proof-based completion on CommitmentStack
    cs = CommitmentStack()
    c1 = cs.add_player_order("Noan", "Construis un pont en bois", event_id=10)
    bp = cs.add_bot_proposal("Planter des fleurs", event_id=11)
    assert c1.kind == "player_order" and bp.kind == "bot_proposal"
    try:
        cs.mark_done(c1.commitment_id, evidence="")
        raise AssertionError("mark_done must reject empty evidence")
    except ValueError:
        pass
    cs.on_player_chat("Noan", "annule finalement non", event_id=12)
    assert cs.get(c1.commitment_id).status == "cancelled"
    assert not cs.has_active_player_order()
    print("  [PASS] test_chat_preservation_before_obs_and_commitments")


def test_semantic_loop_detector() -> None:
    """Detects `oak_planks -> craft stone_pickaxe` and `birch_planks -> craft stone_pickaxe` as SAME loop."""
    act1 = "<act> seq[craft oak_planks; craft stone_pickaxe] expect: have(stone_pickaxe)>=+1 in 12s"
    act2 = "<act> seq[craft birch_planks; craft stone_pickaxe] expect: have(stone_pickaxe)>=+1 in 12s"
    assert parse.parse_segment(act1)["ok"]
    assert parse.parse_segment(act2)["ok"]
    assert extract_terminal_effect(act1) == ("craft", "craft:stone_pickaxe")
    assert extract_terminal_effect(act2) == ("craft", "craft:stone_pickaxe")

    st = CertainState()
    st.apply_obs(
        "<obs>\n"
        "t 1d 08:00 day ; pos (12,64,8) plains sky ; light 15\n"
        "body hp 20/20 food 20/20 sat 5 armor 0 air ok ; held - ; worn -/-/-/-\n"
        "inv oak_log 2, birch_log 2, stick 2 ; free 33/36\n"
        "blocks\n"
        "$b0 crafting_table 1m E (13,64,8)\n"
        "entities\n"
        "chests\n"
        "</obs>"
    )

    ld = LoopDetector()
    res1 = "<res> partial 1s missing_items | +oak_planks 4, -oak_log 1 | need 3 cobblestone"
    st.apply_res(res1, act1)
    s1 = ld.record(act1, res1, st, goal="upgrade_pickaxe")
    assert s1 is not None and s1.count == 1 and s1.level == "first_failure"

    res2 = "<res> partial 1s missing_items | +birch_planks 4, -birch_log 1 | need 3 cobblestone"
    st.apply_res(res2, act2)
    s2 = ld.record(act2, res2, st, goal="upgrade_pickaxe")
    assert s2 is not None and s2.count == 2 and s2.level == "blocked", f"Expected blocked loop, got {s2}"
    assert s1.key == s2.key, f"Semantic keys differed: {s1.key} vs {s2.key}"

    # Causal progress: mining 3 cobblestone MUST reset the blocked loop!
    res_mine = "<res> ok 6s | +cobblestone 3"
    st.apply_res(res_mine, "<act> mine stone n=3 expect: have(cobblestone)>=+3 in 20s")
    ld.record("<act> mine stone n=3 expect: have(cobblestone)>=+3 in 20s", res_mine, st, goal="upgrade_pickaxe")
    assert len(ld.blocked_methods()) == 0, "Acquiring missing cobblestone must unlock the blocked loop!"

    # Real Rust simulator integration test for the exact same seq[...] scenario
    w = World(seed=104300)
    w.setup(cmd="give", item="oak_log", n=2)
    w.setup(cmd="give", item="birch_log", n=2)
    w.setup(cmd="give", item="stick", n=2)
    w.setup(cmd="give", item="crafting_table", n=1)
    place_out = w.do("<act> place crafting_table expect: have(crafting_table)==0 in 8s")
    assert place_out[0].startswith("<res> ok"), place_out

    brain = ScriptedBrain([f"{act1}\n<eot>", f"{act2}\n<eot>"])
    ep = CognitiveEpisode(w, brain, session_id="test-rust-loop")
    ep.add(ep.build_world_header(), w.obs())
    ep.turn()
    assert ep.m["loop_blocks"] == 0
    ep.turn()
    assert ep.m["loop_blocks"] == 1, f"Expected semantic loop block on 2nd craft attempt, stream:\n" + "\n".join(ep.stream)
    print("  [PASS] test_semantic_loop_detector")


def test_tool_upgrade_estimator() -> None:
    """Verify all 5 sign-change regimes of `estimate_upgrade_gain` (Plan §1)."""
    # 1. 48 blocks remaining, nearby table -> positive gain (upgrade!)
    g_48 = estimate_upgrade_gain(48, s_old=1.15, s_new=0.60, detour_s=2.0, craft_s=3.0, refill_s=4.0)
    assert g_48 > 0, f"Expected >0 for 48 blocks, got {g_48}"

    # 2. Only 2 blocks remaining -> negative (don't upgrade)
    g_2 = estimate_upgrade_gain(2, s_old=1.15, s_new=0.60, detour_s=2.0, craft_s=3.0, refill_s=4.0)
    assert g_2 < 0, f"Expected <0 for 2 blocks, got {g_2}"

    # 3. Distant crafting table -> negative
    g_far = estimate_upgrade_gain(48, s_old=1.15, s_new=0.60, detour_s=35.0, craft_s=3.0, refill_s=4.0)
    assert g_far < 0, f"Expected <0 for distant table, got {g_far}"

    # 4. 3 stones reserved (high refill cost) -> negative
    g_res = estimate_upgrade_gain(48, s_old=1.15, s_new=0.60, detour_s=2.0, craft_s=3.0, refill_s=25.0)
    assert g_res < 0, f"Expected <0 for reserved stones, got {g_res}"

    # 5. Superior tool already available (s_old <= s_new) -> negative
    g_sup = estimate_upgrade_gain(48, s_old=0.60, s_new=0.60, detour_s=2.0, craft_s=3.0, refill_s=0.0)
    assert g_sup < 0, f"Expected <0 when superior tool already held, got {g_sup}"

    ev = evaluate_tool_upgrade(48, 1.15, 0.60, 2.0, 3.0, 4.0)
    assert ev.should_upgrade is True and ev.break_even_blocks is not None and ev.break_even_blocks < 48
    print("  [PASS] test_tool_upgrade_estimator")


def test_persona_mood_and_curiosity() -> None:
    """Verify PersonaProfile, MoodTracker (`<mood E I>` decay/threshold), and bounded CuriosityTracker."""
    prof = PersonaProfile.from_persona_md()
    assert prof.name == "Maax"
    prof.record_player_preference("Noan", "prefere les toits en sapin", provenance="chat:12", tick=200)
    assert len(prof.player_preferences["Noan"]) == 1

    clock = [100.0]
    mt = MoodTracker(half_life_s=180.0, now_fn=lambda: clock[0])
    m1 = mt.on_event("ev", "<ev> died lava at (0,10,0)")
    assert m1 == "<mood disgusted 0.8>", m1
    # Small change < 0.3 in same emotion should NOT re-emit
    assert mt.update("disgusted", 0.7) is None
    # Decay over 10 minutes -> back to neutral 0.0 and emits once
    clock[0] += 600.0
    m2 = mt.maybe_emit()
    assert m2 == "<mood neutral 0.0>", m2
    assert mt.maybe_emit() is None

    # Bounded curiosity <= 10% free time + instant halt on player message
    c_clock = [0.0]
    ct = CuriosityTracker(max_ratio=0.10, now_fn=lambda: c_clock[0])
    ct.record_free_time(100.0)  # budget = 10.0s
    assert ct.can_start(has_active_commitment=True, estimated_cost_s=5.0) is False
    assert ct.can_start(has_active_commitment=False, estimated_cost_s=12.0) is False
    lead = ct.start_lead("cave_check", "is there iron?", has_active_commitment=False, estimated_cost_s=5.0)
    assert lead is not None
    c_clock[0] = 4.0
    # Incoming player message instantly halts active curiosity lead
    halted = ct.on_player_message()
    assert halted is True and ct.active_lead is None
    assert ct.history[-1].halted_reason == "player_message"
    assert ct.ratio() <= 0.10
    print("  [PASS] test_persona_mood_and_curiosity")


def test_end_to_end_rust_and_js_parser_parity() -> None:
    """Multi-turn Rust episode: `<say>` before `<act>`, 75% compaction, Python + JS parser validation."""
    w = World(seed=104250)
    w.setup(cmd="give", item="oak_log", n=4)
    # Intentionally test model outputting <say> after <act> to verify CognitiveEpisode reorders <say> before <act>!
    turns = [
        "<think> je fais des planches\n<say> jcraft des planches\n<act> craft oak_planks n=4 expect: have(oak_planks)>=+4 in 10s\n<eot>",
        "<act> craft stick n=4 expect: have(stick)>=+4 in 10s\n<say> je fais des batons\n<eot>",
    ]
    brain = ScriptedBrain(turns)
    # Tight token budget (max_tokens=120, compact_ratio=0.75 => 90 tokens) to trigger 75% budget compaction
    ep = CognitiveEpisode(w, brain, max_tokens=120, compact_ratio=0.75, session_id="test-e2e")
    ep.add(ep.build_world_header(), w.obs())
    ep.add("<chat Noan> Prepare du bois et des batons stp.")

    assert ep.turn() == "act"
    assert ep.turn() == "act"
    assert ep.acts == 2 and ep.act_ok == 2 and ep.invalid == 0
    assert ep.m["compactions"] >= 1, "Expected 75% token budget compaction to trigger"

    # Verify `<say>` was executed BEFORE `<act>` in turn 2!
    journal_kinds = [(e.kind, e.payload) for e in ep.journal.events if e.source == "model"]
    say2_idx = next(i for i, (k, p) in enumerate(journal_kinds) if k == "say" and "batons" in p)
    act2_idx = next(i for i, (k, p) in enumerate(journal_kinds) if k == "act" and "craft stick" in p)
    assert say2_idx < act2_idx, "Model `<say>` MUST always precede `<act>`!"

    # Validate every model segment line with BOTH dsl/parse.py and dsl/parse.js!
    model_lines = [e.payload for e in ep.journal.events if e.source == "model" and not e.payload.startswith("<eot>")]
    for ml in model_lines:
        assert parse.parse_segment(ml, None)["ok"], ml
    js_check = """const {parseSegment} = require('./dsl/parse.js')
    for (const l of JSON.parse(require('fs').readFileSync(0, 'utf8'))) {
      const r = parseSegment(l, null)
      if (!r.ok) throw Error(l + ' -> ' + JSON.stringify(r))
    }"""
    subprocess.run(["node", "-e", js_check], input=json.dumps(model_lines), text=True, cwd=ROOT, check=True)
    print("  [PASS] test_end_to_end_rust_and_js_parser_parity")


def test_real_client_rpc_timeout_and_ctx() -> None:
    """Verify `executor/client.py::Real` RPC watchdog timeout & `.ctx()` without needing a live MC server."""
    import client as real_client

    # Spawn a tiny Python mock JSON-lines server that supports obs/state/players/do and a hang op
    mock_script = (
        "import json, sys, time\n"
        "sys.stdout.write(json.dumps({'ready': True}) + '\\n'); sys.stdout.flush()\n"
        "for raw in sys.stdin:\n"
        "  m = json.loads(raw)\n"
        "  op = m.get('op')\n"
        "  if op == 'obs':\n"
        "    obs = '<obs>\\nt 1d 08:00 day ; pos (0,64,0) plains sky ; light 15\\n"
        "body hp 20/20 food 20/20 sat 5 armor 0 air ok ; held - ; worn -/-/-/-\\n"
        "inv - ; free 36/36\\nblocks\\n$b0 oak_log 3m N (0,64,-3) tree\\nentities\\n$e0 player Noan 4m E\\nchests\\n</obs>'\n"
        "    out = {'id': m['id'], 'ok': True, 'obs': obs}\n"
        "  elif op == 'state':\n"
        "    out = {'id': m['id'], 'ok': True, 'state': {'places': [['home', [0, 64, 0]]]}}\n"
        "  elif op == 'players':\n"
        "    out = {'id': m['id'], 'ok': True, 'players': ['Noan']}\n"
        "  elif op == 'do':\n"
        "    if m.get('line') == 'HANG':\n"
        "      time.sleep(5)\n"
        "    out = {'id': m['id'], 'ok': True, 'out': {'status': 'ok'}, 'lines': ['<res> ok 0s']}\n"
        "  elif op == 'quit':\n"
        "    out = {'id': m['id'], 'ok': True}\n"
        "    sys.stdout.write(json.dumps(out) + '\\n'); sys.stdout.flush(); break\n"
        "  else:\n"
        "    out = {'id': m['id'], 'ok': True}\n"
        "  sys.stdout.write(json.dumps(out) + '\\n'); sys.stdout.flush()\n"
    )
    orig_popen = real_client.subprocess.Popen

    def fake_popen(cmd, **kw):
        return orig_popen([sys.executable, "-u", "-c", mock_script], **kw)

    real_client.subprocess.Popen = fake_popen
    r = None
    try:
        r = real_client.Real(rpc_timeout=0.5)
        r.obs()
        r.do("<meta> blueprint cabane size=(3,3,3) { fill oak_planks ((0,0,0),(2,0,2)) }")
        r.do("<meta> save_routine wood chop n=1")
        ctx = r.ctx()
        assert ctx["refs"] == {"b": 1, "e": 1, "c": 0}, ctx
        assert "home" in ctx["places"], ctx
        assert "cabane" in ctx["blueprints"], ctx
        assert "wood" in ctx["routines"], ctx
        assert "Noan" in ctx["players"], ctx

        # Verify RPC timeout watchdog fires cleanly!
        t0 = time.monotonic()
        timed_out = False
        try:
            r.do("HANG", timeout=0.35)
        except TimeoutError:
            timed_out = True
        dt = time.monotonic() - t0
        assert timed_out, "Expected TimeoutError from frozen RPC!"
        assert dt < 2.0, f"RPC timeout waited too long: {dt:.2f}s"
    finally:
        real_client.subprocess.Popen = orig_popen
        if r is not None:
            r.close()
    print("  [PASS] test_real_client_rpc_timeout_and_ctx")


def test_live_pilot_cli_and_profiles() -> None:
    """Smoke-test `omega_v7/live_pilot.py` CLI parser & profile loading."""
    ap = live_pilot.build_arg_parser()
    args = ap.parse_args(["--profile", "builder", "--max-tokens", "4096", "--temp", "0.2", "--rpc-timeout", "45"])
    assert args.profile == "builder"
    assert args.max_tokens == 4096
    assert abs(args.temp - 0.2) < 1e-9
    assert abs(args.rpc_timeout - 45.0) < 1e-9
    prof = live_pilot.load_profile("builder")
    assert prof.name == "Maax"
    print("  [PASS] test_live_pilot_cli_and_profiles")


def test_zero_bench_leakage_in_new_files() -> None:
    """Enforce zero bench seeds / forbidden names in our created files."""
    forbidden_names = [
        "Lina", "Tomy", "Sam", "Kev",
        "Camille", "Remy", "Eva", "Lucas", "Clara", "Paul", "Emma", "Alice", "Bob",
        "Kilian", "Solene", "Bastien", "Romane", "Yanis", "Manon", "Dorian", "Aline",
        "Thibault", "Oceane", "Mathis", "Clemence", "Gabin", "Agathe", "Corentin", "Margot",
    ]
    for path in (ROOT / "omega_v7" / "cognitive_pilot.py", ROOT / "omega_v7" / "live_pilot.py"):
        txt = path.read_text(encoding="utf-8")
        for name in forbidden_names:
            assert not re.search(rf"\b{name}\b", txt), f"Forbidden bench name {name} found in {path}"
        for m in re.finditer(r"\b(\d{6})\b", txt):
            n = int(m.group(1))
            assert not (900000 <= n <= 999999 or 810000 <= n <= 819999 or 750000 <= n <= 759999 or 850000 <= n <= 859999), (
                f"Forbidden bench seed {n} found in {path}"
            )
    print("  [PASS] test_zero_bench_leakage_in_new_files")


def main() -> int:
    print("Running M2X OMEGA v7 Cognitive Pilot & Executor tests...")
    tests = [
        test_post_death_compaction_and_dedup,
        test_dynamic_online_player_refresh,
        test_chat_preservation_before_obs_and_commitments,
        test_semantic_loop_detector,
        test_tool_upgrade_estimator,
        test_persona_mood_and_curiosity,
        test_end_to_end_rust_and_js_parser_parity,
        test_real_client_rpc_timeout_and_ctx,
        test_live_pilot_cli_and_profiles,
        test_zero_bench_leakage_in_new_files,
    ]
    for fn in tests:
        fn()
    print(f"ALL {len(tests)}/{len(tests)} TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
