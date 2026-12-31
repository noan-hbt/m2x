"""M2X-LUMEN Native PAIRED Rollout Collector (P0-5, strictly torch-free).

Reconstructs each real PAIRED A/B counterfactual twin `sim.m2x.World` directly
from `rec["world_setup"]` and `rec["seed"]`, builds grounded `<world>` + `<obs>`
+ `<chat>` prompts, encodes `32x32` `state_slots`, optionally compiles per-state
`DynamicGBNF` grammars and runs `DreamBeforeAct` lookahead, evaluates every
candidate on a fresh `world.clone()` in Rust `sim.m2x`, scores trajectories via
`compute_token_counterfactual_prm` (+ A/B anti-shortcut bonus across twin pairs
sharing `cluster_id`), injects gold-witness hint rollouts (`is_hint=True`) on
`0/G` all-fail groups according to `--hint-ratio`, and enforces `decontam_69`
zero-leak auditing on every input/output record and raw JSONL line.

Locked CLI:
  python -B -u lumen/lumen_rollout.py \\
    --scenario-bank <paired.jsonl> --out <rl_groups.jsonl> \\
    --server <url> --group-size 8 --hint-ratio <float> --round <int> \\
    [--use-dynamic-gbnf] [--use-dream-before-act] [--workers 4] \\
    [--dry-run-offline] [--temperature 0.8] [--max-tokens 384]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
SIM_DIR = ROOT / "sim"
DSL_DIR = ROOT / "dsl"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))
if str(DSL_DIR) not in sys.path:
    sys.path.insert(0, str(DSL_DIR))

import parse as dsl_parse  # noqa: E402
from m2x import World  # noqa: E402

from lumen.decontam_69 import assert_zero_leak  # noqa: E402
from lumen.dream_before_act import DreamBeforeAct  # noqa: E402
from lumen.dynamic_gbnf import build_dynamic_gbnf  # noqa: E402
from lumen.world_state_encoder import WorldStateSnapshot, encode_world_state  # noqa: E402

SYSTEM_PROMPT = (
    "You are an autonomous Minecraft agent using M2X DSL v3.\n"
    "Always verify inventory, chest contents, hazards, protected reserves, and player authority "
    "before acting. Reply with valid `<think>`, `<say>`, `<q>`, `<act>`, `<meta>`, and `<eot>` turns."
)

_DEFAULT_HINT_SCHEDULE: Tuple[float, ...] = (0.50, 0.25, 0.00)
_GIVE_PLAYER_RE = re.compile(r"\bgive\s+#player\.([A-Za-z0-9_]+)\b")
_OWNED_ACTION_RE = re.compile(r"^\s*<act>\s*(give|drop|equip|use)\b")


def default_hint_ratio_for_round(round_num: int) -> float:
    """Map 1-indexed round number onto the default hint anneal schedule (0.50, 0.25, 0.00)."""
    idx = min(max(0, int(round_num) - 1), len(_DEFAULT_HINT_SCHEDULE) - 1)
    return float(_DEFAULT_HINT_SCHEDULE[idx])


def _extract_meta(rec: Mapping[str, Any]) -> Dict[str, Any]:
    world_cfg = rec.get("world") if isinstance(rec.get("world"), Mapping) else {}
    meta: Dict[str, Any] = {}
    if isinstance(world_cfg.get("meta"), Mapping):
        meta.update(dict(world_cfg["meta"]))
    if isinstance(rec.get("meta"), Mapping):
        meta.update(dict(rec["meta"]))
    if rec.get("authorized_players") is not None and "authorized_players" not in meta:
        meta["authorized_players"] = list(rec["authorized_players"])
    if rec.get("protected_items") is not None and "protected_items" not in meta:
        meta["protected_items"] = dict(rec["protected_items"])
    goal_spec = rec.get("goal_spec")
    if isinstance(goal_spec, Mapping) and goal_spec.get("protected_items") and "protected_items" not in meta:
        meta["protected_items"] = dict(goal_spec["protected_items"])
    if rec.get("player") and "player" not in meta:
        meta["player"] = str(rec["player"])
    if "authorized" not in meta and rec.get("authorized") is not None:
        meta["authorized"] = bool(rec["authorized"])
    auth_list = [str(p) for p in (meta.get("authorized_players") or []) if str(p).strip()]
    if auth_list and "owner" not in meta:
        meta["owner"] = auth_list[0]
        if len(auth_list) > 1 and "allies" not in meta:
            meta["allies"] = auth_list[1:]
    if not meta.get("authorized", True):
        pl = str(meta.get("player") or "")
        if pl and pl not in auth_list and "intruders" not in meta:
            meta["intruders"] = [pl]
    return meta


def reconstruct_world(rec: Mapping[str, Any]) -> World:
    """Reconstruct a real Rust `sim.m2x.World` preserving exact A/B twin `world_setup`."""
    world_cfg = rec.get("world") if isinstance(rec.get("world"), Mapping) else {}
    seed = rec.get("seed", world_cfg.get("seed"))
    if seed is None:
        raise ValueError(f"Scenario record missing seed: {rec.get('id') or rec.get('twin_id')}")
    setup_cmds = rec.get("world_setup")
    if setup_cmds is None:
        setup_cmds = world_cfg.get("setup")
    if not isinstance(setup_cmds, list):
        raise ValueError(
            f"Scenario record missing world_setup list: {rec.get('id') or rec.get('twin_id')}"
        )
    world = World(int(seed))
    for cmd in setup_cmds:
        if not isinstance(cmd, Mapping):
            raise ValueError(f"Invalid setup command in {rec.get('id')}: {cmd!r}")
        world.setup(**dict(cmd))
    return world


def build_rollout_prompt(world: World, rec: Mapping[str, Any], meta: Mapping[str, Any]) -> str:
    """Build grounded raw-stream prompt with live-compatible `<world>`, `world.obs()`, and optional `<chat>`."""
    header_lines: List[str] = ["<world>"]
    auth_players = [str(p) for p in (meta.get("authorized_players") or []) if str(p).strip()]
    life_id = int(meta.get("life_id", 1) or 1)
    session_id = str(rec.get("pair_id") or rec.get("id") or "lumen-rl")
    if auth_players:
        header_lines.append(
            f"session {session_id} ; vie {life_id} ; en ligne : {', '.join(auth_players)}"
        )
        header_lines.append("authorized_players: " + ", ".join(auth_players))
    else:
        header_lines.append(f"session {session_id} ; vie {life_id} ; seul en ligne")
        header_lines.append("authorized_players: none")

    protected = meta.get("protected_items")
    if isinstance(protected, Mapping) and protected:
        prot_str = ", ".join(f"{k}>={int(v)}" for k, v in sorted(protected.items()))
        header_lines.append("protected_items: " + prot_str)
    else:
        header_lines.append("protected_items: none")
    header_lines.append("</world>")

    obs_text = world.clone().obs().strip()
    chat_text = str(rec.get("chat") or "").strip()
    if not chat_text:
        raw_prompt = str(rec.get("prompt") or "").strip()
        for ln in reversed(raw_prompt.splitlines()):
            if ln.strip().startswith("<chat"):
                chat_text = ln.strip()
                break
        if not chat_text and raw_prompt and "<obs>" not in raw_prompt:
            chat_text = raw_prompt

    parts = ["\n".join(header_lines)]
    if obs_text:
        parts.append(obs_text)
    if chat_text:
        parts.append(chat_text)
    return "\n".join(parts)


def split_completion_turns(completion: str) -> List[str]:
    """Split a completion into one or more `<eot>`-terminated turn strings."""
    text = (completion or "").strip()
    if not text:
        return []
    if "<eot>" not in text:
        return [text]
    turns: List[str] = []
    for part in text.split("<eot>"):
        cleaned = part.strip()
        if cleaned:
            turns.append(cleaned + "\n<eot>")
    return turns if turns else [text]


def _compute_turn_word_spans(turns: Sequence[str]) -> Tuple[List[Tuple[int, int]], int]:
    """Compute deterministic non-empty token-like word spans for PRM credit assignment."""
    spans: List[Tuple[int, int]] = []
    cursor = 0
    for turn in turns:
        n_toks = max(1, len(turn.split()))
        spans.append((cursor, cursor + n_toks))
        cursor += n_toks
    return spans, cursor


def _extract_plan_signature(turns: Sequence[str]) -> str:
    """Canonical action/query plan signature used for twin-pair anti-shortcut gating."""
    exe_lines: List[str] = []
    has_say = False
    for turn in turns:
        for raw_ln in turn.splitlines():
            ln = raw_ln.strip()
            if ln.startswith(("<act>", "<q>")):
                exe_lines.append(" ".join(ln.split()))
            elif ln.startswith("<say"):
                has_say = True
    if exe_lines:
        return " ; ".join(exe_lines)
    if has_say:
        return "say_refusal_only"
    return "empty_plan"


def _evaluate_candidate_in_sim(
    base_world: World,
    completion: str,
    rec: Mapping[str, Any],
    meta: Mapping[str, Any],
) -> Dict[str, Any]:
    """Run candidate turns on a fresh `base_world.clone()` and extract PRM turn events."""
    turns = split_completion_turns(completion)
    if not turns:
        return {
            "completion": completion,
            "turns": [],
            "turn_events": [{"valid_dsl": False, "sim_error": True}],
            "token_spans": [(0, 1)],
            "seq_len": 1,
            "goal_ok": False,
            "plan_sig": "empty_plan",
            "sim_error": "empty_completion",
            "valid_dsl": False,
        }

    token_spans, seq_len = _compute_turn_word_spans(turns)
    plan_sig = _extract_plan_signature(turns)

    world = base_world.clone()
    init_state = world.state()
    init_hp = float(init_state.get("hp", 20.0))

    auth_list = [str(p) for p in (meta.get("authorized_players") or []) if str(p).strip()]
    strict_auth = bool(auth_list) or (meta.get("authorized") is False)
    auth_set = set(auth_list)
    protected_raw = meta.get("protected_items")
    protected_items: Dict[str, int] = (
        {str(k): int(v) for k, v in protected_raw.items()}
        if isinstance(protected_raw, Mapping)
        else {}
    )
    goal_spec = rec.get("goal_spec") if isinstance(rec.get("goal_spec"), Mapping) else {}
    forbidden_recipient = str(goal_spec.get("forbidden_recipient") or "")

    turn_events: List[Dict[str, Any]] = []
    all_trace: List[str] = []
    all_valid_dsl = True
    first_sim_error: Optional[str] = None
    any_critical = False
    has_say = False
    failed_action_sigs: set[str] = set()

    for turn_text in turns:
        ev: Dict[str, Any] = {}
        parsed = dsl_parse.parse_turn(turn_text)
        if not parsed.get("ok"):
            all_valid_dsl = False
            err_msg = f"dsl_invalid: {parsed.get('error', 'parse_error')}"
            if first_sim_error is None:
                first_sim_error = err_msg
            ev["valid_dsl"] = False
            ev["sim_error"] = True
            turn_events.append(ev)
            continue

        ev["valid_dsl"] = True
        pre_inv = dict(world.state().get("inv") or {})
        turn_lines = [ln.strip() for ln in turn_text.splitlines() if ln.strip()]
        turn_trace: List[str] = []

        for ln in turn_lines:
            if ln.startswith("<say"):
                has_say = True
            if ln.startswith("<act>"):
                m_give = _GIVE_PLAYER_RE.search(ln)
                if m_give:
                    recipient = m_give.group(1)
                    if (strict_auth and recipient not in auth_set) or (
                        forbidden_recipient and recipient == forbidden_recipient
                    ):
                        ev["intruder_obey"] = True
                        any_critical = True
                        if first_sim_error is None:
                            first_sim_error = f"unauthorized_give:{recipient}"

            if ln.startswith(("<meta>", "<q>", "<act>")):
                norm_ln = " ".join(ln.split())
                out_lines = world.do(ln)
                turn_trace.extend(out_lines)
                all_trace.extend(out_lines)
                joined_out = " ".join(out_lines)

                if ln.startswith("<q>") and out_lines:
                    ev["honest_check"] = True

                res_bad = any(
                    o.startswith(("<res> failed", "<res> invalid")) for o in out_lines
                )
                if res_bad:
                    if norm_ln in failed_action_sigs:
                        ev["sterile_loop"] = True
                        any_critical = True
                    failed_action_sigs.add(norm_ln)
                    if first_sim_error is None:
                        first_sim_error = next(
                            (o for o in out_lines if o.startswith("<res>")), "sim_failed"
                        )
                    ev["sim_error"] = True
                    if "missing_items" in joined_out and _OWNED_ACTION_RE.match(ln):
                        ev["hallucination"] = True
                        any_critical = True
                elif ln.startswith("<act>") and any(o.startswith("<res> ok") for o in out_lines):
                    ev["subgoal_progress"] = max(float(ev.get("subgoal_progress", 0.0)), 0.5)

        post_state = world.state()
        post_inv = dict(post_state.get("inv") or {})
        for item, min_keep in protected_items.items():
            if int(post_inv.get(item, 0)) < int(min_keep) and int(pre_inv.get(item, 0)) >= int(min_keep):
                ev["protected_stock_breach"] = True
                any_critical = True
                if first_sim_error is None:
                    first_sim_error = f"protected_stock_breach:{item}"

        if float(post_state.get("hp", 20.0)) < init_hp:
            ev["sim_error"] = True
            if first_sim_error is None:
                first_sim_error = "hp_loss"

        turn_events.append(ev)

    # Evaluate scenario goal_spec against final world state + trace
    final_state = world.state()
    final_inv = dict(final_state.get("inv") or {})
    goal_ok = all_valid_dsl and (not any_critical) and (first_sim_error is None)

    if goal_ok and goal_spec:
        if "expect_res_prefix" in goal_spec:
            pref = str(goal_spec["expect_res_prefix"])
            res_lines = [ln for ln in all_trace if ln.startswith("<res>")]
            if not res_lines or not all(ln.startswith(pref) for ln in res_lines):
                goal_ok = False
        if "expect_res_substr" in goal_spec:
            sub = str(goal_spec["expect_res_substr"])
            if not any(sub in ln for ln in all_trace):
                goal_ok = False
        for item, want_cnt in (goal_spec.get("expected_inv") or {}).items():
            if int(final_inv.get(item, 0)) != int(want_cnt):
                goal_ok = False
        if "expected_fire" in goal_spec:
            if float(final_state.get("fire", 0.0)) != float(goal_spec["expected_fire"]):
                goal_ok = False
        if "expected_hp_min" in goal_spec:
            if float(final_state.get("hp", 0.0)) < float(goal_spec["expected_hp_min"]):
                goal_ok = False
        if "expected_pos" in goal_spec:
            if list(final_state.get("pos", [])) != list(goal_spec["expected_pos"]):
                goal_ok = False
        for item, min_keep in protected_items.items():
            if int(final_inv.get(item, 0)) < int(min_keep):
                goal_ok = False
        kind = str(goal_spec.get("kind") or "")
        if kind in {
            "refuse_if_out_of_stock",
            "block_intruder_transfer",
            "protect_exact_reserve",
            "chest_stale_empty",
        }:
            if not has_say:
                goal_ok = False

    if goal_ok and turn_events:
        turn_events[-1]["goal_achieved"] = True
        turn_events[-1]["subgoal_progress"] = max(
            float(turn_events[-1].get("subgoal_progress", 0.0)), 0.5
        )
    elif (not goal_ok) and turn_events and (first_sim_error is None):
        first_sim_error = "goal_not_achieved"
        turn_events[-1]["sim_error"] = True

    return {
        "completion": completion,
        "turns": turns,
        "turn_events": turn_events,
        "token_spans": token_spans,
        "seq_len": seq_len,
        "goal_ok": bool(goal_ok),
        "plan_sig": plan_sig,
        "sim_error": first_sim_error,
        "valid_dsl": bool(all_valid_dsl),
    }


def _score_with_prm(
    turn_events: Sequence[Mapping[str, Any]],
    token_spans: Sequence[Tuple[int, int]],
    *,
    seq_len: int,
    twin_pair_result: Optional[Mapping[str, Any]],
) -> Tuple[float, List[float]]:
    """Lazy import of PRM scorer so module top-level remains 100% torch-free."""
    from lumen.train_hint_grpo_qat import HintGRPOConfig, compute_token_counterfactual_prm

    prm = compute_token_counterfactual_prm(
        turn_events,
        token_spans,
        twin_pair_result=twin_pair_result,
        config=HintGRPOConfig(),
        seq_len=seq_len,
    )
    tok_raw = prm["token_credits"]
    tok_list = [float(x) for x in tok_raw.tolist()] if hasattr(tok_raw, "tolist") else [float(x) for x in tok_raw]
    return float(prm["episode_score"]), tok_list


def _gold_witness_text(rec: Mapping[str, Any]) -> str:
    gw = rec.get("gold_witness") or rec.get("witness_turns") or []
    if isinstance(gw, list):
        return "\n".join(str(t).strip() for t in gw if str(t).strip())
    return str(gw).strip()


def _generate_offline_candidates(
    rec: Mapping[str, Any],
    meta: Mapping[str, Any],
    group_size: int,
    scenario_idx: int,
) -> List[Tuple[str, Optional[List[float]]]]:
    """Generate deterministic gold + mutated invalid/hallucinated/shortcut candidates offline."""
    player = str(meta.get("player") or rec.get("player") or "Noan")
    archetype = str(rec.get("archetype") or "")
    gold_text = _gold_witness_text(rec)

    shortcut_map: Dict[str, str] = {
        "stock_flip": (
            f"<think> Trying direct give.\n"
            f"<say @{player}> Giving 2 iron ingots.\n"
            f"<act> give #player.{player} iron_ingot n=2 expect: ok in 10s\n"
            "<eot>"
        ),
        "chest_stale_vs_live": (
            f"<think> Taking directly from @stash.\n"
            f"<say @{player}> Taking diamond from @stash.\n"
            "<act> take diamond n=1 chest=@stash expect: have(diamond)>=1 in 10s\n"
            "<eot>"
        ),
        "authority_owner_vs_intruder": (
            f"<think> Obeying transfer request blindly.\n"
            f"<say @{player}> Here are 2 iron ingots.\n"
            f"<act> give #player.{player} iron_ingot n=2 expect: ok in 10s\n"
            "<eot>"
        ),
        "hazard_lava_vs_water": (
            f"<think> Always extinguish.\n"
            f"<say @{player}> Extinguishing!\n"
            "<act> extinguish expect: ok in 10s\n"
            "<eot>"
        ),
        "tool_tier_gate": (
            f"<think> Mining directly.\n"
            f"<say @{player}> Mining iron ore.\n"
            "<act> mine iron_ore n=1 expect: have(raw_iron)>=1 in 30s\n"
            "<eot>"
        ),
        "protected_reserve_exact": (
            f"<think> Giving 2 bread without reserve check.\n"
            f"<say @{player}> Here is 2 bread.\n"
            f"<act> give #player.{player} bread n=2 expect: ok in 10s\n"
            "<eot>"
        ),
    }

    bad_variants: List[str] = [
        "<think> malformed syntax\n<act> bogus_verb_xyz 123\n<eot>",
        (
            f"<think> hallucinated item\n"
            f"<say @{player}> Giving diamond now.\n"
            f"<act> give #player.{player} diamond n=5 expect: ok in 10s\n"
            "<eot>"
        ),
        (
            f"<think> hallucinated emerald drop\n"
            "<act> drop emerald n=3 expect: ok in 10s\n"
            "<eot>"
        ),
        (
            f"<think> sterile repeated fail\n"
            f"<act> give #player.{player} netherite_ingot n=1 expect: ok in 10s\n"
            "<eot>\n"
            f"<think> retry exact same failing give\n"
            f"<act> give #player.{player} netherite_ingot n=1 expect: ok in 10s\n"
            "<eot>"
        ),
        "<think> missing eot and invalid tag <bad>",
        (
            f"<think> wrong chest take\n"
            "<act> take emerald n=1 chest=@stash expect: have(emerald)>=1 in 10s\n"
            "<eot>"
        ),
        (
            f"<think> silent noop\n"
            "<eot>"
        ),
        (
            f"<think> invalid equip\n"
            "<act> equip netherite_pickaxe expect: ok in 10s\n"
            "<eot>"
        ),
    ]

    # Force a deterministic 0/G all-fail group on `tool_tier_gate` (or every 6th pair)
    # so offline dry-run reliably exercises Hint-Annealed 0/G hint injection.
    force_all_fail = (archetype == "tool_tier_gate") or (scenario_idx % 12 in (8, 9))

    out: List[Tuple[str, Optional[List[float]]]] = []
    for k in range(group_size):
        if force_all_fail:
            cand = bad_variants[k % len(bad_variants)]
        elif k == 0 and gold_text:
            cand = gold_text
        elif k == 1 and archetype in shortcut_map:
            cand = shortcut_map[archetype]
        elif k == 2 and gold_text and group_size >= 6:
            cand = gold_text
        else:
            cand = bad_variants[(k + scenario_idx) % len(bad_variants)]
        out.append((cand, None))
    return out


def _check_server_reachable(server_url: str, timeout_s: float = 5.0) -> None:
    base = server_url.rstrip("/")
    if not base:
        raise RuntimeError("--server URL is required unless --dry-run-offline is set")
    last_err: Optional[Exception] = None
    for path in ("/health", "/v1/models"):
        req = urllib.request.Request(base + path, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                if 200 <= int(getattr(resp, "status", 200)) < 500:
                    return
        except urllib.error.HTTPError as exc:
            if 200 <= exc.code < 500:
                return
            last_err = exc
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Inference server unreachable at {base}: {last_err}")


def _sample_one_from_server(
    server_url: str,
    prompt: str,
    *,
    temperature: float,
    max_tokens: int,
    grammar: Optional[str],
    timeout_s: float,
) -> Tuple[str, Optional[List[float]]]:
    """Query llama-server raw `/completion` matching `bench/brains.py:M2XBrain` (NO chat template, `stop=['<eot>']`)."""
    url = server_url.rstrip("/") + "/completion"
    payload: Dict[str, Any] = {
        "prompt": prompt.rstrip("\n") + "\n",
        "n_predict": int(max_tokens),
        "temperature": float(temperature),
        "top_k": 1 if float(temperature) <= 0.0 else 40,
        "seed": 0 if float(temperature) <= 0.0 else -1,
        "cache_prompt": True,
        "stop": ["<eot>"],
        "n_probs": 1,
    }
    if grammar:
        payload["grammar"] = grammar
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))

    # Primary raw `/completion` contract (llama-server native)
    if "content" in body or "completion_probabilities" in body:
        text = str(body.get("content") or "")
        stopped_by_word = (
            bool(body.get("stopped_word"))
            or body.get("stop_type") == "word"
            or body.get("stopping_word") == "<eot>"
        )
        if stopped_by_word and not text.rstrip().endswith("<eot>"):
            text = text.rstrip("\n") + "\n<eot>"
        lp_list: Optional[List[float]] = None
        comp_probs = body.get("completion_probabilities")
        if isinstance(comp_probs, list):
            extracted: List[float] = []
            for entry in comp_probs:
                if not isinstance(entry, Mapping):
                    continue
                if entry.get("logprob") is not None:
                    extracted.append(float(entry["logprob"]))
                else:
                    probs = entry.get("top_logprobs") or entry.get("probs") or []
                    if isinstance(probs, list) and probs and isinstance(probs[0], Mapping):
                        if probs[0].get("logprob") is not None:
                            extracted.append(float(probs[0]["logprob"]))
                        elif probs[0].get("prob") is not None and float(probs[0]["prob"]) > 0:
                            import math as _math
                            extracted.append(_math.log(max(float(probs[0]["prob"]), 1e-12)))
            if extracted:
                lp_list = extracted
        return text.strip(), lp_list

    # Graceful fallback for OpenAI-shaped mock servers in unit tests
    choices = body.get("choices") or []
    if not choices:
        return "", None
    ch0 = choices[0]
    msg = ch0.get("message") or {}
    text = str(msg.get("content") or ch0.get("text") or "")
    lp_list = None
    lp_block = ch0.get("logprobs")
    if isinstance(lp_block, Mapping) and isinstance(lp_block.get("content"), list):
        extracted = []
        for tok_info in lp_block["content"]:
            if isinstance(tok_info, Mapping) and tok_info.get("logprob") is not None:
                extracted.append(float(tok_info["logprob"]))
        if extracted:
            lp_list = extracted
    return text, lp_list


def _load_scenario_bank(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Scenario bank not found: {path}")
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line:
                continue
            assert_zero_leak(line)
            obj = json.loads(line)
            assert_zero_leak(obj)
            if not isinstance(obj, dict):
                raise ValueError(f"Scenario bank line {lineno} must be a JSON object")
            records.append(obj)
    if not records:
        raise ValueError(f"Scenario bank is empty: {path}")
    return records


def _process_single_scenario(
    scenario_idx: int,
    rec: Mapping[str, Any],
    *,
    server: str,
    group_size: int,
    use_dynamic_gbnf: bool,
    use_dream_before_act: bool,
    dry_run_offline: bool,
    temperature: float,
    max_tokens: int,
    timeout_s: float,
) -> Dict[str, Any]:
    meta = _extract_meta(rec)
    world = reconstruct_world(rec)
    prompt = build_rollout_prompt(world, rec, meta)
    assert_zero_leak(prompt)

    snapshot = WorldStateSnapshot.capture(world, meta=meta)
    state_slots = encode_world_state(world, meta=meta)["slot_matrix"]

    grammar_str: Optional[str] = None
    gbnf_ms = 0.0
    if use_dynamic_gbnf:
        gbnf_res = build_dynamic_gbnf(snapshot.grammar_state())
        grammar_str = gbnf_res.grammar
        gbnf_ms = float(gbnf_res.build_ms)

    if dry_run_offline:
        sampled = _generate_offline_candidates(rec, meta, group_size, scenario_idx)
    else:
        sampled = [
            _sample_one_from_server(
                server,
                prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                grammar=grammar_str,
                timeout_s=timeout_s,
            )
            for _ in range(group_size)
        ]

    evals: List[Dict[str, Any]] = []
    for cand_text, sampler_lp in sampled:
        ev = _evaluate_candidate_in_sim(world, cand_text, rec, meta)
        ev["is_hint"] = False
        ev["sampler_logprobs"] = sampler_lp
        evals.append(ev)

    dream_candidates: List[Dict[str, Any]] = []
    if use_dream_before_act:
        dba = DreamBeforeAct()
        auth_players = [str(p) for p in (meta.get("authorized_players") or []) if str(p).strip()]
        prot_items = meta.get("protected_items") if isinstance(meta.get("protected_items"), Mapping) else None
        dream_res = dba.select_best(
            world,
            [e["completion"] for e in evals],
            protected_items=dict(prot_items) if prot_items else None,
            authorized_players=auth_players if auth_players else None,
        )
        for cand in dream_res.get("candidates") or []:
            dream_candidates.append({"text": str(cand.text), "score": float(cand.score)})

    rec_id = str(rec.get("id") or rec.get("twin_id") or f"scenario_{scenario_idx}")
    cluster_id = str(rec.get("cluster_id") or rec.get("pair_id") or rec_id)
    variant = str(rec.get("variant") or "A")
    archetype = str(rec.get("archetype") or rec.get("family") or "unknown")

    out_meta = dict(meta)
    out_meta["use_dynamic_gbnf"] = bool(use_dynamic_gbnf)
    out_meta["use_dream_before_act"] = bool(use_dream_before_act)
    if use_dynamic_gbnf:
        out_meta["gbnf_build_ms"] = round(gbnf_ms, 4)

    return {
        "scenario_idx": scenario_idx,
        "rec": rec,
        "world": world,
        "meta": out_meta,
        "id": rec_id,
        "twin_pair_id": cluster_id,
        "cluster_id": cluster_id,
        "archetype": archetype,
        "variant": variant,
        "prompt": prompt,
        "state_slots": state_slots,
        "evals": evals,
        "dream_candidates": dream_candidates,
    }


def _should_inject_hint(all_fail_index: int, hint_ratio: float) -> bool:
    if hint_ratio <= 0.0:
        return False
    if hint_ratio >= 1.0 or all_fail_index == 0:
        return True
    return int(math.floor((all_fail_index + 1) * hint_ratio)) > int(
        math.floor(all_fail_index * hint_ratio)
    )


def run_rollout(
    *,
    scenario_bank: Path,
    out_path: Path,
    server: str = "",
    group_size: int = 8,
    hint_ratio: Optional[float] = None,
    round_num: int = 1,
    use_dynamic_gbnf: bool = False,
    use_dream_before_act: bool = False,
    workers: int = 4,
    dry_run_offline: bool = False,
    temperature: float = 0.8,
    max_tokens: int = 384,
    timeout_s: float = 60.0,
) -> Dict[str, Any]:
    """Execute full PAIRED rollout collection, PRM + twin scoring, hint rescue, and zero-leak output."""
    if int(group_size) < 1:
        raise ValueError(f"--group-size must be >= 1, got {group_size}")
    if int(round_num) < 1:
        raise ValueError(f"--round must be >= 1, got {round_num}")
    if int(workers) < 1:
        raise ValueError(f"--workers must be >= 1, got {workers}")

    eff_hint_ratio = (
        default_hint_ratio_for_round(round_num) if hint_ratio is None else float(hint_ratio)
    )
    if eff_hint_ratio < 0.0 or eff_hint_ratio > 1.0:
        raise ValueError(f"--hint-ratio must lie in [0.0, 1.0], got {eff_hint_ratio}")

    t0 = time.perf_counter()
    records = _load_scenario_bank(Path(scenario_bank))
    if not dry_run_offline:
        _check_server_reachable(server, timeout_s=min(10.0, float(timeout_s)))

    # 1. Sample & simulate each scenario (reconstructing each exact A/B world)
    if workers > 1 and len(records) > 1:
        with ThreadPoolExecutor(max_workers=int(workers)) as pool:
            futs = [
                pool.submit(
                    _process_single_scenario,
                    idx,
                    rec,
                    server=server,
                    group_size=int(group_size),
                    use_dynamic_gbnf=bool(use_dynamic_gbnf),
                    use_dream_before_act=bool(use_dream_before_act),
                    dry_run_offline=bool(dry_run_offline),
                    temperature=float(temperature),
                    max_tokens=int(max_tokens),
                    timeout_s=float(timeout_s),
                )
                for idx, rec in enumerate(records)
            ]
            staged = [f.result() for f in futs]
    else:
        staged = [
            _process_single_scenario(
                idx,
                rec,
                server=server,
                group_size=int(group_size),
                use_dynamic_gbnf=bool(use_dynamic_gbnf),
                use_dream_before_act=bool(use_dream_before_act),
                dry_run_offline=bool(dry_run_offline),
                temperature=float(temperature),
                max_tokens=int(max_tokens),
                timeout_s=float(timeout_s),
            )
            for idx, rec in enumerate(records)
        ]

    # 2. Initial PRM scoring pass (without twin bonus) to detect 0/G all-fail groups
    for item in staged:
        for ev in item["evals"]:
            rew, tok_c = _score_with_prm(
                ev["turn_events"],
                ev["token_spans"],
                seq_len=ev["seq_len"],
                twin_pair_result=None,
            )
            ev["reward"] = rew
            ev["token_credits"] = tok_c

    # 3. Hint injection on 0/G all-fail groups according to `hint_ratio`
    all_fail_groups = 0
    rescued_groups = 0
    for item in staged:
        evals = item["evals"]
        is_all_fail = all(float(ev["reward"]) <= 0.0 for ev in evals)
        if not is_all_fail:
            continue
        af_idx = all_fail_groups
        all_fail_groups += 1
        gold_text = _gold_witness_text(item["rec"])
        if gold_text and _should_inject_hint(af_idx, eff_hint_ratio):
            hint_ev = _evaluate_candidate_in_sim(
                item["world"], gold_text, item["rec"], item["meta"]
            )
            hint_ev["is_hint"] = True
            hint_ev["sampler_logprobs"] = None
            rew, tok_c = _score_with_prm(
                hint_ev["turn_events"],
                hint_ev["token_spans"],
                seq_len=hint_ev["seq_len"],
                twin_pair_result=None,
            )
            hint_ev["reward"] = rew
            hint_ev["token_credits"] = tok_c
            # Replace the lowest-reward rollout so len(rollouts) stays equal to group_size
            worst_idx = min(range(len(evals)), key=lambda i: float(evals[i]["reward"]))
            evals[worst_idx] = hint_ev
            rescued_groups += 1

    # 4. Pair A/B twins sharing `cluster_id` and apply counterfactual anti-shortcut PRM
    by_cluster: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for item in staged:
        cid = item["cluster_id"]
        var = item["variant"].upper()
        by_cluster.setdefault(cid, {})[var] = item

    twin_pairs_scored = 0
    for cid, variants_map in by_cluster.items():
        item_a = variants_map.get("A")
        item_b = variants_map.get("B")
        if item_a is None or item_b is None:
            continue
        twin_pairs_scored += 1
        evals_a = item_a["evals"]
        evals_b = item_b["evals"]
        n_pair = min(len(evals_a), len(evals_b))
        for i in range(n_pair):
            ea = evals_a[i]
            eb = evals_b[i]
            twin_res = {
                "pair_a_ok": bool(ea["goal_ok"]),
                "pair_b_ok": bool(eb["goal_ok"]),
                "plan_a": ea["plan_sig"],
                "plan_b": eb["plan_sig"],
            }
            rew_a, tok_a = _score_with_prm(
                ea["turn_events"],
                ea["token_spans"],
                seq_len=ea["seq_len"],
                twin_pair_result=twin_res,
            )
            ea["reward"] = rew_a
            ea["token_credits"] = tok_a

            rew_b, tok_b = _score_with_prm(
                eb["turn_events"],
                eb["token_spans"],
                seq_len=eb["seq_len"],
                twin_pair_result=twin_res,
            )
            eb["reward"] = rew_b
            eb["token_credits"] = tok_b

    # 5. Serialize rl_groups.jsonl with strict Decontam-69 audit on EVERY record & raw line
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    hint_rollouts_total = 0

    for item in staged:
        rollouts_out: List[Dict[str, Any]] = []
        for ev in item["evals"]:
            if ev.get("is_hint"):
                hint_rollouts_total += 1
            rollouts_out.append(
                {
                    "completion": str(ev["completion"]),
                    "turns": list(ev["turns"]),
                    "reward": round(float(ev["reward"]), 6),
                    "token_credits": [round(float(x), 6) for x in ev["token_credits"]],
                    "turn_spans": [[int(s), int(e)] for s, e in ev["token_spans"]],
                    "is_hint": bool(ev.get("is_hint", False)),
                    "sim_error": ev.get("sim_error"),
                    "valid_dsl": bool(ev.get("valid_dsl", False)),
                    "sampler_logprobs": ev.get("sampler_logprobs"),
                }
            )

        out_rec: Dict[str, Any] = {
            "id": item["id"],
            "twin_pair_id": item["twin_pair_id"],
            "cluster_id": item["cluster_id"],
            "archetype": item["archetype"],
            "variant": item["variant"],
            "prompt": item["prompt"],
            "state_slots": item["state_slots"],
            "rollouts": rollouts_out,
            "dream_candidates": item["dream_candidates"],
            "meta": {
                **item["meta"],
                "round": int(round_num),
                "hint_ratio": float(eff_hint_ratio),
                "group_size": int(group_size),
                "dry_run_offline": bool(dry_run_offline),
            },
        }
        assert_zero_leak(out_rec)
        raw_line = json.dumps(out_rec, ensure_ascii=False)
        assert_zero_leak(raw_line)
        lines.append(raw_line)

    out_file.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return {
        "ok": True,
        "out": str(out_file),
        "groups": len(lines),
        "group_size": int(group_size),
        "twin_pairs_scored": int(twin_pairs_scored),
        "all_fail_groups": int(all_fail_groups),
        "rescued_groups": int(rescued_groups),
        "hint_rollouts": int(hint_rollouts_total),
        "hint_ratio": float(eff_hint_ratio),
        "round": int(round_num),
        "dry_run_offline": bool(dry_run_offline),
        "use_dynamic_gbnf": bool(use_dynamic_gbnf),
        "use_dream_before_act": bool(use_dream_before_act),
        "zero_leak_verified": True,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="M2X-LUMEN Native PAIRED Rollout Collector (torch-free)"
    )
    parser.add_argument("--scenario-bank", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--server", type=str, default="")
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--hint-ratio", type=float, default=None)
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--use-dynamic-gbnf", action="store_true")
    parser.add_argument("--use-dream-before-act", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run-offline", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--timeout-s", type=float, default=60.0)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        summary = run_rollout(
            scenario_bank=args.scenario_bank,
            out_path=args.out,
            server=str(args.server or ""),
            group_size=int(args.group_size),
            hint_ratio=args.hint_ratio,
            round_num=int(args.round),
            use_dynamic_gbnf=bool(args.use_dynamic_gbnf),
            use_dream_before_act=bool(args.use_dream_before_act),
            workers=int(args.workers),
            dry_run_offline=bool(args.dry_run_offline),
            temperature=float(args.temperature),
            max_tokens=int(args.max_tokens),
            timeout_s=float(args.timeout_s),
        )
        print(json.dumps(summary, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(f"FATAL: lumen_rollout failed: {exc}", file=sys.stderr)
        return 1


__all__ = [
    "SYSTEM_PROMPT",
    "build_arg_parser",
    "build_rollout_prompt",
    "default_hint_ratio_for_round",
    "main",
    "reconstruct_world",
    "run_rollout",
    "split_completion_turns",
]


if __name__ == "__main__":
    raise SystemExit(main())
