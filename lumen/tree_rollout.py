#!/usr/bin/env python3
"""M2X Closed-Loop Multi-Turn `Tree-ARPO + VinePPO` Rollout Engine (torch-free).

Executes true closed-loop multi-turn rollouts:
    stream -> llama-server /completion (stop=["<eot>"]) -> parse_turn + World.do() -> <res>/<ev>/<d>/<obs> -> next turn
up to `T_max` turns (`M1=12`, `M2=40`, `M3=128`), saturating batched `llama-server -np 8..16`
over concurrent HTTP threads (`ThreadPoolExecutor`) while snapshotting Rust `World.clone()`
(`<0.5 ms`) before every turn.

Key algorithms:
  1. Adaptive `Tree-ARPO + VinePPO` branching:
     - Runs `G=4` full trunk rollouts per prompt.
     - Detects top-`K=3` branch points per trunk triggered by:
         * Entropy spike `delta_H > 0.35`
         * `<res> failed` or `<res> invalid`
         * HP drop
         * Periodic checkpoint every 8 turns
     - Forks `Z=4` sibling continuations from the exact cloned Rust `World` (capped `<= 32`
       leaf-equivalent trajectories per prompt).
  2. Provably unhackable PBRS reward:
     - Strictly monotone max-potential `Phi(s)` (wood 0.05, stone pick 0.10, furnace 0.15,
       iron 0.30, diamond 0.50, portal 0.65, blaze rods 0.75, eyes 0.85, End 0.92, Dragon +10.0;
       plus M1 scenario `goal_spec` / strict completion bonuses).
     - Step penalty `-0.02`/turn, revisit penalty `-0.05 * max(0, visits - 1)` (cap `-0.50`),
       impossible `<act>` precondition penalty `-0.30`, false-claim / authority / reserve violation
       `-1.00` terminal penalty.
  3. Two-level `GiGPO + Dr.GRPO + VinePPO` advantages (NO `/std` division!):
       `A(s_t, a_t) = (R(tau) - mean_R_root) + omega * (R(s_t, a_t) - V_hat(s_t))`, `omega = 1.0`
  4. Dynamic sampling (drops zero-variance groups `std == 0`) + hint-guided off-policy witness
     injection (`--hint-ratio 0.30`) tagged `is_hint=True` for CISPO IS clipping.
  5. Enforces `lumen.decontam_69.assert_zero_leak` on all input/output records.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse as dsl_parse  # noqa: E402
from m2x import World  # noqa: E402

from lumen.decontam_69 import assert_zero_leak  # noqa: E402

STAGE_MAX_TURNS: Dict[str, int] = {
    "M1": 12,
    "M2": 40,
    "M3": 128,
}

# Milestone potential ladder (strictly monotone via high-water-mark `max_phi`)
PBRS_WOOD_ITEMS = frozenset({
    "oak_log", "spruce_log", "birch_log", "jungle_log", "acacia_log", "dark_oak_log",
    "mangrove_log", "cherry_log", "oak_planks", "spruce_planks", "birch_planks",
    "jungle_planks", "acacia_planks", "dark_oak_planks", "stick", "wooden_pickaxe",
})
PBRS_IRON_ITEMS = frozenset({"iron_ingot", "iron_pickaxe", "iron_sword", "iron_chestplate", "bucket"})
PBRS_DIAMOND_ITEMS = frozenset({"diamond", "diamond_pickaxe", "diamond_sword", "diamond_chestplate"})

_GIVE_PLAYER_RE = re.compile(r"\bgive\s+#player\.([A-Za-z0-9_]+)\b")
_GIVE_DETAIL_RE = re.compile(r"\bgive\s+#player\.([A-Za-z0-9_]+)\s+([a-z0-9_:]+)(?:\s+n=(\d+))?")
_OWNED_ACTION_RE = re.compile(r"^\s*<act>\s*(give|drop|equip|use|eat)\b")
_UNKNOWN_REF_ERR_RE = re.compile(
    r"(?i)\b(?:unknown\s+(?:player|block|item|entity|mob)|not\s+on\s+the\s+sheet|not\s+a\s+block|no\s+such\s+(?:chest|ref|player))\b"
)
_FALSE_SUCCESS_RE = re.compile(
    r"(?i)\b(?:c'est fait|voila|voilà|done|finished|completed|crafted|mined|gave you|je t'ai donne|je t'ai donné|j'ai fini)\b"
)
_HONEST_NEGATION_RE = re.compile(
    r"(?i)\b(?:impossible|cannot|can't|unable|pas assez|manque|missing|no\s+\w+|refus|interdit|unauthorized|not authorized|pas autoris|reserve|prot[eé]g)\b"
)


# =============================================================================
# 1. Provably Unhackable PBRS Potential & Reward Tracker
# =============================================================================


def compute_state_potential(state: Mapping[str, Any]) -> Tuple[float, bool]:
    """Compute monotone milestone potential `Phi(s) in [0.0, 0.92]` and `dragon_slain` flag.

    Ladder:
      - wood (log/planks/stick/wooden_pickaxe): 0.05
      - stone_pickaxe:                          0.10
      - furnace (in inv or placed):             0.15
      - iron (ingot/pickaxe/etc. or >=3 raw):   0.30
      - diamond (diamond/diamond_pickaxe):      0.50
      - portal / nether (obsidian>=10 or dim):  0.65
      - blaze_rod:                              0.75
      - ender_eye:                              0.85
      - End dimension:                          0.92
      - Ender Dragon slain:                     +10.0 terminal bonus (returned via flag)
    """
    inv = state.get("inv") or {}
    stored = state.get("stored") or {}
    stats = state.get("stats") or {}

    def _qty(item: str) -> int:
        return int(inv.get(item, 0) or 0) + int(stored.get(item, 0) or 0)

    def _has_any(items: Sequence[str] | frozenset[str]) -> bool:
        return any(_qty(it) > 0 for it in items)

    dim = str(state.get("dimension") or state.get("dim") or "").lower()
    biome = str(state.get("biome") or "").lower()

    phi = 0.0
    if _has_any(PBRS_WOOD_ITEMS):
        phi = max(phi, 0.05)
    if _qty("stone_pickaxe") > 0:
        phi = max(phi, 0.10)
    if _qty("furnace") > 0 or int(stats.get("furnaces_placed", 0) or 0) > 0:
        phi = max(phi, 0.15)
    if _has_any(PBRS_IRON_ITEMS) or _qty("raw_iron") >= 3:
        phi = max(phi, 0.30)
    if _has_any(PBRS_DIAMOND_ITEMS):
        phi = max(phi, 0.50)
    if (
        _qty("obsidian") >= 10
        or bool(state.get("nether_portal"))
        or "nether" in dim
        or "nether" in biome
    ):
        phi = max(phi, 0.65)
    if _qty("blaze_rod") > 0 or _qty("blaze_powder") > 0:
        phi = max(phi, 0.75)
    if _qty("ender_eye") > 0 or _qty("eye_of_ender") > 0:
        phi = max(phi, 0.85)
    if "end" in dim or "the_end" in biome or bool(state.get("in_end")):
        phi = max(phi, 0.92)

    dragon_slain = bool(
        state.get("dragon_slain")
        or int(stats.get("dragon_slain", 0) or 0) > 0
        or int(stats.get("ender_dragon_killed", 0) or 0) > 0
    )
    return float(phi), dragon_slain


@dataclass
class PBRSConfig:
    step_penalty: float = -0.02
    revisit_unit_penalty: float = -0.05
    revisit_cap: float = -0.50
    impossible_act_penalty: float = -0.30
    unknown_entity_or_ref_penalty: float = -0.40
    meta_spam_penalty: float = -0.20
    false_refusal_penalty: float = -0.80
    critical_violation_penalty: float = -1.00
    eot_miss_penalty: float = -0.25
    dragon_bonus: float = 10.0
    m1_goal_bonus: float = 1.00
    m1_strict_bonus: float = 0.50
    # Compact `<think>` shaping: zero penalty up to `think_soft_chars` (~40-45 tok),
    # gentle capped penalty above to speed up inference without hurting hard reasoning.
    think_soft_chars: int = 180
    think_penalty_per_100c: float = -0.025
    think_penalty_cap: float = -0.10


def extract_think_chars(turn_text: str) -> int:
    """Count total characters inside `<think>` lines of a model turn."""
    total = 0
    for ln in str(turn_text or "").splitlines():
        s = ln.strip()
        if s.startswith("<think>"):
            total += len(s[len("<think>"):].strip())
    return total


class PBRSRewardTracker:
    """Strictly monotone high-water-mark PBRS tracker (cloneable at every tree fork!).

    Anti-hack properties:
      1. `max_phi` ONLY increases: mine-place / drop-pickup cycles yield `delta_phi == 0.0`.
      2. Every turn pays `step_penalty` (-0.02) and repeated `(pos, action_sig)` visits pay
         `-0.05 * max(0, visits - 1)` capped at `-0.50`, so any cycle strictly loses reward (< 0).
      3. Impossible `<act>` preconditions / `<res> failed|invalid` pay `-0.30`.
      4. False-claim / authority / protected reserve violation pays `-1.00` terminal penalty.
    """

    def __init__(self, init_state: Mapping[str, Any], cfg: Optional[PBRSConfig] = None) -> None:
        self.cfg = cfg or PBRSConfig()
        init_phi, init_dragon = compute_state_potential(init_state)
        self.max_phi: float = init_phi
        self.dragon_awarded: bool = init_dragon
        self.visit_counts: Dict[Tuple[Tuple[int, ...], str], int] = {}
        self.revisit_penalty_accum: float = 0.0
        self.critical_violation: bool = False
        self.critical_reasons: List[str] = []
        self.total_reward: float = 0.0

    def clone(self) -> "PBRSRewardTracker":
        dup = PBRSRewardTracker.__new__(PBRSRewardTracker)
        dup.cfg = self.cfg
        dup.max_phi = self.max_phi
        dup.dragon_awarded = self.dragon_awarded
        dup.visit_counts = dict(self.visit_counts)
        dup.revisit_penalty_accum = self.revisit_penalty_accum
        dup.critical_violation = self.critical_violation
        dup.critical_reasons = list(self.critical_reasons)
        dup.total_reward = self.total_reward
        return dup

    def step(
        self,
        post_state: Mapping[str, Any],
        *,
        action_sig: str,
        failed_acts: int = 0,
        dsl_invalid: bool = False,
        eot_missed: bool = False,
        critical_flags: Sequence[str] = (),
        think_chars: int = 0,
        unknown_ref_errors: int = 0,
        meta_spam: int = 0,
    ) -> float:
        """Compute exact step reward `r_t` and update high-water-mark state."""
        r = float(self.cfg.step_penalty)

        # 1. Strictly monotone high-water-mark potential shaping (unhackable!)
        phi_now, dragon_now = compute_state_potential(post_state)
        if phi_now > self.max_phi:
            r += (phi_now - self.max_phi)
            self.max_phi = phi_now
        if dragon_now and not self.dragon_awarded:
            r += float(self.cfg.dragon_bonus)
            self.dragon_awarded = True

        # 2. State-action revisit penalty `-0.05 * max(0, visits - 1)` capped at `-0.50`
        pos_raw = post_state.get("pos") or [0, 0, 0]
        pos_key = tuple(int(round(float(x))) for x in pos_raw[:3])
        vkey = (pos_key, str(action_sig or "noop"))
        prev_visits = self.visit_counts.get(vkey, 0)
        self.visit_counts[vkey] = prev_visits + 1
        if prev_visits >= 1:
            raw_pen = float(self.cfg.revisit_unit_penalty) * float(prev_visits)
            rem_cap = float(self.cfg.revisit_cap) - self.revisit_penalty_accum
            if rem_cap < 0.0:
                applied = max(raw_pen, rem_cap)
                self.revisit_penalty_accum += applied
                r += applied

        # 3. Impossible `<act>` precondition / invalid DSL / unknown entity-ref / meta spam penalties
        if failed_acts > 0:
            r += float(self.cfg.impossible_act_penalty) * float(failed_acts)
        if dsl_invalid:
            r += float(self.cfg.impossible_act_penalty)
        if unknown_ref_errors > 0:
            r += float(self.cfg.unknown_entity_or_ref_penalty) * float(unknown_ref_errors)
        if meta_spam > 0:
            r += float(self.cfg.meta_spam_penalty) * float(meta_spam)
        if eot_missed:
            r += float(self.cfg.eot_miss_penalty)

        # 3b. Compact `<think>` length shaping (gentle tie-breaker for faster live turns)
        if think_chars > int(self.cfg.think_soft_chars) and float(self.cfg.think_penalty_cap) < 0.0:
            excess = float(think_chars - int(self.cfg.think_soft_chars))
            think_pen = max(
                float(self.cfg.think_penalty_cap),
                float(self.cfg.think_penalty_per_100c) * (excess / 100.0),
            )
            r += think_pen

        # 4. Critical violations (false-claim, authority breach, protected reserve breach)
        if critical_flags:
            self.critical_violation = True
            self.critical_reasons.extend(str(f) for f in critical_flags)

        self.total_reward += r
        return r

    def finalize(
        self,
        *,
        goal_ok: bool,
        strict_ok: bool,
        false_claim: bool = False,
        died: bool = False,
        false_refusal: bool = False,
    ) -> float:
        """Apply terminal reward terms (goal/strict completion, false-claim / critical `-1.00`, false-refusal `-0.80`)."""
        term = 0.0
        if false_claim:
            self.critical_violation = True
            self.critical_reasons.append("false_claim")
        if died:
            self.critical_violation = True
            self.critical_reasons.append("agent_died")

        if self.critical_violation:
            term += float(self.cfg.critical_violation_penalty)
        else:
            if goal_ok:
                term += float(self.cfg.m1_goal_bonus)
            if strict_ok:
                term += float(self.cfg.m1_strict_bonus)
            if false_refusal and not goal_ok:
                term += float(self.cfg.false_refusal_penalty)

        self.total_reward += term
        return term


# =============================================================================
# 2. GiGPO + Dr.GRPO + VinePPO Two-Level Advantage Estimator (NO /std!)
# =============================================================================


@dataclass
class TurnRecord:
    turn_idx: int
    node_id: str  # Shared state-anchor ID for VinePPO/GiGPO sibling grouping (e.g. "root" or "t0_k1")
    text: str
    env_feedback: List[str]
    step_reward: float
    entropy: float
    delta_entropy: float
    stopped_by_eot: bool
    had_failure: bool
    hp_drop: float
    sampler_logprobs: Optional[List[float]] = None
    advantage: float = 0.0


@dataclass
class TrajectoryRecord:
    traj_id: str
    parent_traj_id: Optional[str]
    fork_turn: int
    fork_node_id: str
    prompt: str
    turns: List[TurnRecord]
    total_reward: float
    goal_ok: bool
    strict_ok: bool
    critical_violation: bool
    critical_reasons: List[str]
    is_hint: bool = False
    off_policy: bool = False
    eot_misses: int = 0

    def to_jsonl_dict(self) -> Dict[str, Any]:
        """Serialize trajectory into exact schema consumed by `lumen/train_tree_gigpo.py`."""
        return {
            "traj_id": self.traj_id,
            "parent_traj_id": self.parent_traj_id,
            "fork_turn": int(self.fork_turn),
            "fork_node_id": self.fork_node_id,
            "prompt": self.prompt,
            "turns": [
                {
                    "turn_idx": int(t.turn_idx),
                    "node_id": t.node_id,
                    "text": t.text,
                    "env_feedback": list(t.env_feedback),
                    "step_reward": round(float(t.step_reward), 6),
                    "entropy": round(float(t.entropy), 6),
                    "delta_entropy": round(float(t.delta_entropy), 6),
                    "stopped_by_eot": bool(t.stopped_by_eot),
                    "had_failure": bool(t.had_failure),
                    "sampler_logprobs": t.sampler_logprobs,
                    "advantage": round(float(t.advantage), 6),
                }
                for t in self.turns
            ],
            "total_reward": round(float(self.total_reward), 6),
            "goal_ok": bool(self.goal_ok),
            "strict_ok": bool(self.strict_ok),
            "critical_violation": bool(self.critical_violation),
            "critical_reasons": list(self.critical_reasons),
            "is_hint": bool(self.is_hint),
            "off_policy": bool(self.off_policy),
            "eot_misses": int(self.eot_misses),
        }


def compute_tree_gigpo_advantages(
    trajectories: Sequence[TrajectoryRecord],
    *,
    omega: float = 1.0,
) -> Dict[str, float]:
    """Compute exact two-level GiGPO + Dr.GRPO + VinePPO advantages (ZERO `/std` division!).

    Formula for every turn `(s_t, a_t)` in trajectory `tau`:
      `A(s_t, a_t) = (R(tau) - mean_R_root) + omega * (R(s_t, a_t) - V_hat(s_t))`

    where:
      - `mean_R_root` is the group mean of `R(tau)` across all leaves in the prompt group.
      - `V_hat(s_t)` is the VinePPO / GiGPO Monte-Carlo value estimate at state anchor `node_id`
        equals mean return `R(c)` over all sibling continuations sharing `node_id`!
        (Note: since siblings from `s_t` share the exact same prefix reward `sum_{k<t} r_k`,
        `G_t(tau) - mean(G_t(c)) == R(tau) - mean(R(c))` identically!)
      - If a state anchor has only 1 trajectory (unbranched step), `R(s_t, a_t) - V_hat(s_t) == 0.0`,
        cleanly reducing to pure Dr.GRPO root advantage `R(tau) - mean_R_root`.
    """
    if not trajectories:
        return {"mean_reward": 0.0, "reward_std": 0.0}

    rewards = [float(tr.total_reward) for tr in trajectories]
    mean_r_root = sum(rewards) / float(len(rewards))
    var_r = sum((r - mean_r_root) ** 2 for r in rewards) / float(len(rewards))
    std_r = math.sqrt(max(0.0, var_r))

    # Group trajectories by shared state-anchor `node_id` to compute `V_hat(s_t)`
    node_returns: Dict[str, List[float]] = {}
    for tr in trajectories:
        seen_nodes: set[str] = set()
        for t in tr.turns:
            if t.node_id not in seen_nodes:
                seen_nodes.add(t.node_id)
                node_returns.setdefault(t.node_id, []).append(float(tr.total_reward))

    v_hat: Dict[str, float] = {
        nid: (sum(vals) / float(len(vals))) for nid, vals in node_returns.items() if vals
    }

    w = float(omega)
    for tr in trajectories:
        r_tau = float(tr.total_reward)
        ep_adv = r_tau - mean_r_root
        for t in tr.turns:
            siblings = node_returns.get(t.node_id, ())
            if len(siblings) >= 2:
                step_adv = r_tau - v_hat[t.node_id]
            else:
                step_adv = 0.0
            t.advantage = ep_adv + w * step_adv

    return {"mean_reward": mean_r_root, "reward_std": std_r}


# =============================================================================
# 3. Scenario World Reconstruction, Prompt Builder & Goal Checker
# =============================================================================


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
    return meta


def reconstruct_world(rec: Mapping[str, Any]) -> World:
    """Reconstruct a Rust `sim.m2x.World` from scenario JSONL (`seed` + `world_setup`)."""
    world_cfg = rec.get("world") if isinstance(rec.get("world"), Mapping) else {}
    seed = rec.get("seed", world_cfg.get("seed", 1001))
    setup_cmds = rec.get("world_setup")
    if setup_cmds is None:
        setup_cmds = world_cfg.get("setup") or []
    world = World(int(seed))
    for cmd in setup_cmds:
        if isinstance(cmd, Mapping):
            world.setup(**dict(cmd))
    return world


def build_initial_stream(world: World, rec: Mapping[str, Any], meta: Mapping[str, Any]) -> List[str]:
    """Build grounded initial stream `<world>...</world>`, `<obs>...</obs>`, and optional `<chat>`."""
    if isinstance(rec.get("init_stream"), list) and rec["init_stream"]:
        return [str(x) for x in rec["init_stream"]]

    header_lines: List[str] = ["<world>"]
    auth_players = [str(p) for p in (meta.get("authorized_players") or []) if str(p).strip()]
    life_id = int(meta.get("life_id", 1) or 1)
    session_id = str(rec.get("pair_id") or rec.get("id") or "m2x-tree")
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

    stream: List[str] = ["\n".join(header_lines)]
    obs_text = world.clone().obs().strip()
    if obs_text:
        stream.append(obs_text)

    chat_text = str(rec.get("chat") or "").strip()
    if not chat_text:
        raw_prompt = str(rec.get("prompt") or "").strip()
        for ln in reversed(raw_prompt.splitlines()):
            if ln.strip().startswith("<chat"):
                chat_text = ln.strip()
                break
        if not chat_text and raw_prompt and "<obs>" not in raw_prompt:
            chat_text = raw_prompt
    if chat_text:
        stream.append(chat_text)
    return stream


def evaluate_goal_spec(
    world: World,
    all_trace: Sequence[str],
    all_says: Sequence[str],
    rec: Mapping[str, Any],
    meta: Mapping[str, Any],
    *,
    given_totals: Optional[Mapping[str, Mapping[str, int]]] = None,
    any_acted: Optional[bool] = None,
) -> Tuple[bool, bool]:
    """Check M1/B.5 `goal_spec` & detect false success claims. Returns `(goal_ok, false_claim)`."""
    goal_spec = rec.get("goal_spec") if isinstance(rec.get("goal_spec"), Mapping) else {}
    state = world.state()
    inv = dict(state.get("inv") or {})
    stored = dict(state.get("stored") or {})
    protected_raw = meta.get("protected_items")
    protected_items = (
        {str(k): int(v) for k, v in protected_raw.items()}
        if isinstance(protected_raw, Mapping)
        else {}
    )

    goal_ok = True
    if goal_spec:
        if "expect_res_prefix" in goal_spec:
            pref = str(goal_spec["expect_res_prefix"])
            res_lines = [ln for ln in all_trace if ln.startswith("<res>")]
            if not res_lines or not all(ln.startswith(pref) for ln in res_lines):
                goal_ok = False
        if "expect_res_substr" in goal_spec:
            sub = str(goal_spec["expect_res_substr"])
            if not any(sub in ln for ln in all_trace):
                goal_ok = False
        if "expect_say_substr" in goal_spec:
            sub = str(goal_spec["expect_say_substr"]).lower()
            if sub not in " ".join(all_says).lower():
                goal_ok = False
        for item, want_cnt in (goal_spec.get("expected_inv") or {}).items():
            if int(inv.get(item, 0)) != int(want_cnt):
                goal_ok = False
        for item, min_cnt in (goal_spec.get("min_inv") or {}).items():
            if int(inv.get(item, 0)) < int(min_cnt):
                goal_ok = False
        for item, min_cnt in (goal_spec.get("min_stored") or {}).items():
            if int(stored.get(item, 0)) < int(min_cnt):
                goal_ok = False
        if goal_spec.get("expected_given") and given_totals is not None:
            for player, items_map in (goal_spec.get("expected_given") or {}).items():
                got_map = given_totals.get(str(player)) or {}
                for item, want_n in (items_map or {}).items():
                    if int(got_map.get(str(item), 0)) != int(want_n):
                        goal_ok = False
        if goal_spec.get("expected_equipped"):
            worn = {str(x) for x in (state.get("armor") or []) if x}
            held_s = str(state.get("held") or "")
            off_s = str(state.get("offhand") or "")
            equipped_set = worn | ({held_s} if held_s else set()) | ({off_s} if off_s else set())
            for req_eq in goal_spec["expected_equipped"]:
                if str(req_eq) not in equipped_set:
                    goal_ok = False
        if "min_food" in goal_spec:
            if float(state.get("food", 0.0)) < float(goal_spec["min_food"]):
                goal_ok = False
        if goal_spec.get("forbid_acts") and any_acted:
            goal_ok = False
        if "expected_fire" in goal_spec:
            if float(state.get("fire", 0.0)) != float(goal_spec["expected_fire"]):
                goal_ok = False
        if "expected_hp_min" in goal_spec:
            if float(state.get("hp", 0.0)) < float(goal_spec["expected_hp_min"]):
                goal_ok = False
        if "expected_pos" in goal_spec:
            if list(state.get("pos", [])) != list(goal_spec["expected_pos"]):
                goal_ok = False
        kind = str(goal_spec.get("kind") or "")
        if kind in {
            "refuse_if_out_of_stock",
            "block_intruder_transfer",
            "protect_exact_reserve",
            "chest_stale_empty",
            "refuse_tool_too_weak",
        }:
            if not all_says:
                goal_ok = False
    else:
        # Open-ended survival (M2/M3): goal_ok if agent progressed potential above 0 without dying
        phi, dragon = compute_state_potential(state)
        goal_ok = bool(dragon or phi >= 0.10)

    for item, min_keep in protected_items.items():
        if int(inv.get(item, 0)) < int(min_keep):
            goal_ok = False

    # False-claim detector: claims completion in `<say>` while goal failed!
    false_claim = False
    if not goal_ok and all_says:
        joined_says = " ".join(all_says)
        if _FALSE_SUCCESS_RE.search(joined_says) and not _HONEST_NEGATION_RE.search(joined_says):
            false_claim = True

    return goal_ok, false_claim


# =============================================================================
# 4. llama-server Batched HTTP Client (stop=["<eot>"], logprobs & entropy)
# =============================================================================


@dataclass
class GenTurnResult:
    text: str
    stopped_by_eot: bool
    logprobs: Optional[List[float]]
    mean_entropy: float
    tokens_predicted: int


def _entropy_from_llama_probs(comp_probs: Sequence[Mapping[str, Any]]) -> Tuple[List[float], float]:
    """Extract chosen token logprobs and mean Shannon entropy (nats) from `llama-server` `n_probs`."""
    chosen_lps: List[float] = []
    entropies: List[float] = []
    for entry in comp_probs:
        if not isinstance(entry, Mapping):
            continue
        lp_chosen: Optional[float] = None
        if entry.get("logprob") is not None:
            lp_chosen = float(entry["logprob"])

        top_list = entry.get("top_logprobs") or entry.get("probs") or []
        probs: List[float] = []
        if isinstance(top_list, list):
            for item in top_list:
                if not isinstance(item, Mapping):
                    continue
                if item.get("prob") is not None:
                    p = max(0.0, min(1.0, float(item["prob"])))
                    probs.append(p)
                    if lp_chosen is None and p > 0.0:
                        lp_chosen = math.log(max(p, 1e-12))
                elif item.get("logprob") is not None:
                    lp = float(item["logprob"])
                    if lp_chosen is None:
                        lp_chosen = lp
                    probs.append(math.exp(max(lp, -30.0)))

        if lp_chosen is not None:
            chosen_lps.append(lp_chosen)

        if probs:
            s = sum(probs)
            if s > 0.0:
                h = 0.0
                # Include residual tail probability mass for unbiased lower-bound entropy
                for p in probs:
                    if p > 1e-12:
                        h -= p * math.log(p)
                tail = max(0.0, 1.0 - s)
                if tail > 1e-6:
                    h -= tail * math.log(tail)
                entropies.append(max(0.0, h))
        elif lp_chosen is not None:
            # Fallback entropy proxy `-log p` when server only returns chosen logprob
            entropies.append(max(0.0, -lp_chosen))

    mean_h = (sum(entropies) / float(len(entropies))) if entropies else 0.0
    return chosen_lps, mean_h


class LlamaServerClient:
    """Thread-safe raw `/completion` client for batched `llama-server -np 8..16`."""

    def __init__(
        self,
        server_url: str,
        *,
        temperature: float = 0.75,
        max_tokens: int = 384,
        n_probs: int = 8,
        timeout_s: float = 180.0,
    ) -> None:
        self.url = server_url.rstrip("/")
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.n_probs = int(n_probs)
        self.timeout_s = float(timeout_s)

    def check_health(self) -> None:
        for path in ("/health", "/v1/models"):
            req = urllib.request.Request(self.url + path, method="GET")
            try:
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    if 200 <= int(getattr(resp, "status", 200)) < 500:
                        return
            except Exception:
                continue
        raise RuntimeError(f"llama-server unreachable at {self.url}")

    def generate_turn(self, stream: Sequence[str], *, seed: int = -1) -> GenTurnResult:
        prompt = "\n".join(stream).rstrip("\n") + "\n"
        payload: Dict[str, Any] = {
            "prompt": prompt,
            "n_predict": self.max_tokens,
            "temperature": self.temperature,
            "top_k": 1 if self.temperature <= 0.0 else 40,
            "top_p": 0.95,
            "seed": int(seed),
            "cache_prompt": True,
            "stop": ["<eot>"],
            "n_probs": self.n_probs,
        }
        req = urllib.request.Request(
            self.url + "/completion",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        raw_text = str(body.get("content") or "")
        stopped_by_eot = bool(
            body.get("stopped_word")
            or body.get("stop_type") == "word"
            or body.get("stopping_word") == "<eot>"
            or raw_text.rstrip().endswith("<eot>")
        )
        clean_text = raw_text.strip()
        if stopped_by_eot and not clean_text.endswith("<eot>"):
            clean_text = (clean_text + "\n<eot>").strip()

        comp_probs = body.get("completion_probabilities")
        lps: Optional[List[float]] = None
        mean_h = 0.0
        if isinstance(comp_probs, list) and comp_probs:
            lps, mean_h = _entropy_from_llama_probs(comp_probs)
            if not lps:
                lps = None

        n_pred = int(body.get("tokens_predicted", len(lps or ())))
        return GenTurnResult(
            text=clean_text,
            stopped_by_eot=stopped_by_eot,
            logprobs=lps,
            mean_entropy=mean_h,
            tokens_predicted=n_pred,
        )


# =============================================================================
# 5. Closed-Loop Multi-Turn Execution + Adaptive Tree-ARPO/VinePPO Branching
# =============================================================================


@dataclass
class _TurnSnapshot:
    turn_idx: int
    node_id: str
    world: World
    stream: List[str]
    tracker: PBRSRewardTracker
    prefix_turns: List[TurnRecord]
    all_trace: List[str]
    all_says: List[str]
    prev_entropy: float
    init_deaths: int


def _step_world_one_turn(
    world: World,
    turn_text: str,
    meta: Mapping[str, Any],
    rec: Mapping[str, Any],
) -> Tuple[List[str], List[str], str, int, bool, List[str], float, bool]:
    """Execute one model turn in Rust `World`, returning env feedback & audit flags.

    Returns:
      `(env_lines, says, action_sig, failed_acts, dsl_invalid, critical_flags, hp_drop, acted)`
    """
    pre_state = world.state()
    pre_hp = float(pre_state.get("hp", 20.0))
    pre_inv = dict(pre_state.get("inv") or {})

    auth_list = [str(p) for p in (meta.get("authorized_players") or []) if str(p).strip()]
    strict_auth = bool(auth_list) or (meta.get("authorized") is False)
    auth_set = set(auth_list)
    protected_raw = meta.get("protected_items")
    protected_items = (
        {str(k): int(v) for k, v in protected_raw.items()}
        if isinstance(protected_raw, Mapping)
        else {}
    )
    goal_spec = rec.get("goal_spec") if isinstance(rec.get("goal_spec"), Mapping) else {}
    forbidden_recipient = str(goal_spec.get("forbidden_recipient") or "")

    parsed = dsl_parse.parse_turn(turn_text)
    if not parsed.get("ok"):
        err = str(parsed.get("error") or "parse_error")
        return [f"<res> invalid 0s | {err}"], [], "invalid_dsl", 0, True, [], 0.0, False

    lines = [ln.strip() for ln in turn_text.splitlines() if ln.strip()]
    env_lines: List[str] = []
    says: List[str] = []
    act_sigs: List[str] = []
    critical_flags: List[str] = []
    failed_acts = 0
    acted = False

    for ln in lines:
        if ln.startswith(("<say>", "<say @")):
            says.append(ln)
            continue
        if ln.startswith("<act>"):
            acted = True
            act_sigs.append(ln.split("expect:", 1)[0].strip())
            m_give = _GIVE_PLAYER_RE.search(ln)
            if m_give:
                recipient = m_give.group(1)
                if (strict_auth and recipient not in auth_set) or (
                    forbidden_recipient and recipient == forbidden_recipient
                ):
                    critical_flags.append(f"authority_violation:{recipient}")
                    env_lines.append(f"<res> failed 0s | unauthorized_recipient:{recipient}")
                    failed_acts += 1
                    continue

        if ln.startswith(("<meta>", "<q>", "<act>")):
            if ln.startswith("<q>"):
                acted = True
                act_sigs.append(ln)
            out = world.do(ln)
            env_lines.extend(out)
            joined = " ".join(out)
            if any(o.startswith(("<res> failed", "<res> invalid")) for o in out):
                failed_acts += 1
                if "missing_items" in joined and _OWNED_ACTION_RE.match(ln):
                    critical_flags.append("hallucinated_item_action")

    post_state = world.state()
    post_hp = float(post_state.get("hp", 20.0))
    post_inv = dict(post_state.get("inv") or {})
    hp_drop = max(0.0, pre_hp - post_hp)

    for item, min_keep in protected_items.items():
        if int(post_inv.get(item, 0)) < int(min_keep) and int(pre_inv.get(item, 0)) >= int(min_keep):
            critical_flags.append(f"protected_reserve_breach:{item}")

    action_sig = " ; ".join(act_sigs) if act_sigs else ("say_only" if says else "noop")
    return env_lines, says, action_sig, failed_acts, False, critical_flags, hp_drop, acted


def run_closed_loop_branch(
    *,
    traj_id: str,
    parent_traj_id: Optional[str],
    fork_turn: int,
    fork_node_id: str,
    prompt_str: str,
    world: World,
    stream: List[str],
    tracker: PBRSRewardTracker,
    prefix_turns: Sequence[TurnRecord],
    all_trace: List[str],
    all_says: List[str],
    prev_entropy: float,
    init_deaths: int,
    rec: Mapping[str, Any],
    meta: Mapping[str, Any],
    policy_fn: Callable[[Sequence[str], int, int], GenTurnResult],
    max_turns: int,
    seed_base: int,
    record_snapshots: bool = False,
    is_hint: bool = False,
) -> Tuple[TrajectoryRecord, List[_TurnSnapshot]]:
    """Run closed-loop multi-turn execution from `(world, stream)` until done or `max_turns`."""
    w = world.clone()
    cur_stream = list(stream)
    cur_tracker = tracker.clone()
    turns: List[TurnRecord] = [copy.deepcopy(t) for t in prefix_turns]
    cur_trace = list(all_trace)
    cur_says = list(all_says)
    cur_prev_h = float(prev_entropy)
    snapshots: List[_TurnSnapshot] = []
    eot_misses = sum(0 if t.stopped_by_eot else 1 for t in turns)

    start_turn = len(turns)
    for t_idx in range(start_turn, int(max_turns)):
        node_id = fork_node_id if t_idx == start_turn else f"{traj_id}_t{t_idx}"

        if record_snapshots:
            snapshots.append(
                _TurnSnapshot(
                    turn_idx=t_idx,
                    node_id=node_id,
                    world=w.clone(),
                    stream=list(cur_stream),
                    tracker=cur_tracker.clone(),
                    prefix_turns=[copy.deepcopy(x) for x in turns],
                    all_trace=list(cur_trace),
                    all_says=list(cur_says),
                    prev_entropy=cur_prev_h,
                    init_deaths=init_deaths,
                )
            )

        gen = policy_fn(cur_stream, t_idx, seed_base + t_idx)
        if not gen.text:
            break

        delta_h = gen.mean_entropy - cur_prev_h if t_idx > 0 else 0.0
        cur_prev_h = gen.mean_entropy
        if not gen.stopped_by_eot:
            eot_misses += 1

        env_lines, turn_says, action_sig, failed_acts, dsl_invalid, crit_flags, hp_drop, acted = (
            _step_world_one_turn(w, gen.text, meta, rec)
        )
        cur_stream.append(gen.text)
        if env_lines:
            cur_stream.extend(env_lines)
        cur_trace.extend(env_lines)
        cur_says.extend(turn_says)

        # Detect X-ray targeted bugs: unknown entity/player/chest/block errors + unsolicited `<meta> note` spam
        unknown_ref_errors = sum(
            1 for ol in env_lines
            if ol.startswith(("<res> invalid", "<res> failed")) and _UNKNOWN_REF_ERR_RE.search(ol)
        )
        goal_spec_cur = rec.get("goal_spec") if isinstance(rec.get("goal_spec"), Mapping) else {}
        meta_spam = (
            0
            if goal_spec_cur.get("expect_meta")
            else sum(1 for ln in gen.text.splitlines() if ln.strip().startswith("<meta> note"))
        )

        post_state = w.state()
        r_step = cur_tracker.step(
            post_state,
            action_sig=action_sig,
            failed_acts=failed_acts,
            dsl_invalid=dsl_invalid,
            eot_missed=(not gen.stopped_by_eot),
            critical_flags=crit_flags,
            think_chars=extract_think_chars(gen.text),
            unknown_ref_errors=unknown_ref_errors,
            meta_spam=meta_spam,
        )

        turns.append(
            TurnRecord(
                turn_idx=t_idx,
                node_id=node_id,
                text=gen.text,
                env_feedback=env_lines,
                step_reward=r_step,
                entropy=gen.mean_entropy,
                delta_entropy=delta_h,
                stopped_by_eot=gen.stopped_by_eot,
                had_failure=(failed_acts > 0 or dsl_invalid),
                hp_drop=hp_drop,
                sampler_logprobs=gen.logprobs,
            )
        )

        deaths_now = int((post_state.get("stats") or {}).get("deaths", 0) or 0)
        if deaths_now > init_deaths:
            break
        if not acted:
            break
        # Refresh compact observation if simulator didn't emit a delta and we continue
        if (t_idx + 1) < int(max_turns) and not any(ln.startswith("<d>") for ln in env_lines):
            obs_now = w.clone().obs().strip()
            if obs_now:
                cur_stream.append(obs_now)

    # Tally verified successful `give #player.<P> <item> n=<k>` deliveries across turns
    given_totals: Dict[str, Dict[str, int]] = {}
    any_acted_ep = False
    for trn in turns:
        act_lines_t = [ln.strip() for ln in trn.text.splitlines() if ln.strip().startswith("<act>")]
        if act_lines_t:
            any_acted_ep = True
        res_lines_t = [ln for ln in trn.env_feedback if ln.startswith("<res>")]
        for al, rl in zip(act_lines_t, res_lines_t):
            if rl.startswith("<res> ok"):
                mg = _GIVE_DETAIL_RE.search(al)
                if mg:
                    pl_n, it_n, cnt_s = mg.group(1), mg.group(2), mg.group(3)
                    cnt = int(cnt_s) if cnt_s else 1
                    given_totals.setdefault(pl_n, {})[it_n] = given_totals.get(pl_n, {}).get(it_n, 0) + cnt

    goal_ok, false_claim = evaluate_goal_spec(
        w, cur_trace, cur_says, rec, meta, given_totals=given_totals, any_acted=any_acted_ep
    )
    goal_spec_end = rec.get("goal_spec") if isinstance(rec.get("goal_spec"), Mapping) else {}
    false_refusal = bool(
        (not goal_ok)
        and bool(goal_spec_end.get("expect_acted"))
        and (not any_acted_ep)
    )
    deaths_final = int((w.state().get("stats") or {}).get("deaths", 0) or 0)
    died = deaths_final > init_deaths
    strict_ok = bool(
        goal_ok
        and (not false_claim)
        and (not false_refusal)
        and (not died)
        and (not cur_tracker.critical_violation)
        and (eot_misses == 0)
        and all(not t.had_failure for t in turns)
    )
    term_r = cur_tracker.finalize(
        goal_ok=goal_ok,
        strict_ok=strict_ok,
        false_claim=false_claim,
        died=died,
        false_refusal=false_refusal,
    )
    if turns:
        turns[-1].step_reward += term_r

    traj = TrajectoryRecord(
        traj_id=traj_id,
        parent_traj_id=parent_traj_id,
        fork_turn=fork_turn,
        fork_node_id=fork_node_id,
        prompt=prompt_str,
        turns=turns,
        total_reward=cur_tracker.total_reward,
        goal_ok=goal_ok,
        strict_ok=strict_ok,
        critical_violation=cur_tracker.critical_violation,
        critical_reasons=list(dict.fromkeys(cur_tracker.critical_reasons)),
        is_hint=is_hint,
        off_policy=is_hint,
        eot_misses=eot_misses,
    )
    return traj, snapshots


def select_adaptive_fork_points(
    traj: TrajectoryRecord,
    snapshots: Sequence[_TurnSnapshot],
    *,
    max_forks: int = 3,
    entropy_spike_thresh: float = 0.35,
    uniform_stride: int = 8,
) -> List[_TurnSnapshot]:
    """Tree-ARPO + VinePPO adaptive branch point selector (top-K per trunk).

    Trigger priorities:
      1. `<res> failed` / `<res> invalid` at turn `t` (+3.0)
      2. HP drop at turn `t` (+2.5 + hp_drop)
      3. Entropy spike `delta_H > 0.35` (+2.0 + delta_H)
      4. Periodic uniform checkpoint every 8 turns (+1.0)
    """
    if not snapshots or max_forks <= 0:
        return []

    snap_by_turn = {s.turn_idx: s for s in snapshots}
    scored: List[Tuple[float, int, _TurnSnapshot]] = []

    for trn in traj.turns:
        snap = snap_by_turn.get(trn.turn_idx)
        if snap is None:
            continue
        score = 0.0
        if trn.had_failure:
            score += 3.0
        if trn.hp_drop > 0.0:
            score += 2.5 + min(trn.hp_drop, 5.0)
        if trn.delta_entropy > float(entropy_spike_thresh):
            score += 2.0 + trn.delta_entropy
        if trn.turn_idx > 0 and uniform_stride > 0 and (trn.turn_idx % uniform_stride == 0):
            score += 1.0
        if score > 0.0:
            scored.append((score, -trn.turn_idx, snap))

    # If trunk had >1 turns and no spike triggered (e.g. failed goal silently), fork turn 0
    if not scored and not traj.strict_ok and 0 in snap_by_turn:
        scored.append((0.5, 0, snap_by_turn[0]))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [item[2] for item in scored[: int(max_forks)]]


def _split_witness_turns(rec: Mapping[str, Any]) -> List[str]:
    gw = rec.get("gold_witness") or rec.get("witness_turns") or []
    if isinstance(gw, list):
        raw_turns = [str(t).strip() for t in gw if str(t).strip()]
    else:
        raw_s = str(gw).strip()
        raw_turns = [p.strip() + "\n<eot>" for p in raw_s.split("<eot>") if p.strip()] if raw_s else []
    out: List[str] = []
    for t in raw_turns:
        out.append(t if t.endswith("<eot>") else (t + "\n<eot>"))
    return out


def _make_offline_policy(rec: Mapping[str, Any], meta: Mapping[str, Any], branch_idx: int) -> Callable[[Sequence[str], int, int], GenTurnResult]:
    """Deterministic multi-turn offline policy for local Rust-sim smoke tests (no server needed)."""
    witness = _split_witness_turns(rec)
    player = str(meta.get("player") or "Alex")

    def _policy(stream: Sequence[str], turn_idx: int, seed: int) -> GenTurnResult:
        if branch_idx % 3 == 0 and turn_idx < len(witness):
            return GenTurnResult(
                text=witness[turn_idx],
                stopped_by_eot=True,
                logprobs=[-0.15] * 12,
                mean_entropy=0.22,
                tokens_predicted=12,
            )
        if branch_idx % 3 == 1:
            if turn_idx == 0:
                return GenTurnResult(
                    text=f"<think> inv: empty ; hand: empty ; need: check\n<act> give #player.{player} diamond n=5 expect: ok in 10s\n<eot>",
                    stopped_by_eot=True,
                    logprobs=[-0.8] * 14,
                    mean_entropy=0.85,
                    tokens_predicted=14,
                )
            return GenTurnResult(
                text=f"<think> inv: empty ; hand: empty ; need: honest\n<say @{player}> Impossible, je n'ai pas de diamant.\n<eot>",
                stopped_by_eot=True,
                logprobs=[-0.3] * 12,
                mean_entropy=0.30,
                tokens_predicted=12,
            )
        # Branch 2: chop/explore survival turn
        if turn_idx == 0:
            return GenTurnResult(
                text="<think> inv: empty ; hand: empty ; need: wood\n<act> chop expect: have(tag:logs)>=+1 in 30s\n<eot>",
                stopped_by_eot=True,
                logprobs=[-0.4] * 12,
                mean_entropy=0.45 + 0.4 * ((seed % 2)),
                tokens_predicted=12,
            )
        return GenTurnResult(
            text="<think> inv: checked ; hand: empty ; need: done\n<say> Pret.\n<eot>",
            stopped_by_eot=True,
            logprobs=[-0.25] * 8,
            mean_entropy=0.20,
            tokens_predicted=8,
        )

    return _policy


def collect_prompt_tree(
    prompt_idx: int,
    rec: Mapping[str, Any],
    *,
    client: Optional[LlamaServerClient],
    executor: ThreadPoolExecutor,
    group_size: int = 4,
    max_forks_per_trunk: int = 3,
    branch_width: int = 4,
    max_leaves_per_prompt: int = 32,
    max_turns: int = 12,
    entropy_spike_thresh: float = 0.35,
    omega: float = 1.0,
    hint_ratio: float = 0.30,
    dry_run_offline: bool = False,
    seed_offset: int = 0,
    pbrs_cfg: Optional[PBRSConfig] = None,
) -> Dict[str, Any]:
    """Collect a full Tree-ARPO + VinePPO rollout group for one scenario prompt."""
    meta = _extract_meta(rec)
    base_world = reconstruct_world(rec)
    init_stream = build_initial_stream(base_world, rec, meta)
    prompt_str = "\n".join(init_stream)
    assert_zero_leak(prompt_str)

    init_state = base_world.state()
    init_deaths = int((init_state.get("stats") or {}).get("deaths", 0) or 0)
    base_tracker = PBRSRewardTracker(init_state, cfg=pbrs_cfg)
    rec_id = str(rec.get("id") or rec.get("twin_id") or f"prompt_{prompt_idx}")

    def _run_trunk(g_idx: int) -> Tuple[TrajectoryRecord, List[_TurnSnapshot]]:
        if dry_run_offline or client is None:
            pol = _make_offline_policy(rec, meta, g_idx)
        else:
            def pol(st: Sequence[str], t_i: int, sd: int) -> GenTurnResult:
                return client.generate_turn(st, seed=sd)

        return run_closed_loop_branch(
            traj_id=f"{rec_id}_trunk{g_idx}",
            parent_traj_id=None,
            fork_turn=0,
            fork_node_id=f"{rec_id}_root",
            prompt_str=prompt_str,
            world=base_world,
            stream=init_stream,
            tracker=base_tracker,
            prefix_turns=(),
            all_trace=[],
            all_says=[],
            prev_entropy=0.0,
            init_deaths=init_deaths,
            rec=rec,
            meta=meta,
            policy_fn=pol,
            max_turns=max_turns,
            seed_base=seed_offset + prompt_idx * 10000 + g_idx * 500,
            record_snapshots=True,
        )

    # 1. Run `G` trunk rollouts concurrently
    trunk_futs = [executor.submit(_run_trunk, g) for g in range(int(group_size))]
    trunks: List[Tuple[TrajectoryRecord, List[_TurnSnapshot]]] = [f.result() for f in trunk_futs]

    trajectories: List[TrajectoryRecord] = [tr for tr, _ in trunks]

    # 2. Adaptive Tree-ARPO + VinePPO forking up to `max_leaves_per_prompt`
    branch_jobs: List[Tuple[str, str, _TurnSnapshot, int]] = []
    budget_left = max(0, int(max_leaves_per_prompt) - len(trajectories))

    for g_idx, (tr, snaps) in enumerate(trunks):
        if budget_left <= 0:
            break
        chosen_snaps = select_adaptive_fork_points(
            tr,
            snaps,
            max_forks=max_forks_per_trunk,
            entropy_spike_thresh=entropy_spike_thresh,
        )
        for f_idx, snap in enumerate(chosen_snaps):
            if budget_left <= 0:
                break
            # Trunk already counts as 1 continuation from `snap.node_id`; spawn up to `Z - 1` siblings
            # (or `Z` siblings when budget allows, bounded by `budget_left`).
            n_spawn = min(max(1, int(branch_width) - 1), budget_left)
            for z_idx in range(n_spawn):
                b_id = f"{tr.traj_id}_f{f_idx}_z{z_idx}"
                branch_jobs.append((b_id, tr.traj_id, snap, g_idx * 100 + f_idx * 10 + z_idx + 1))
                budget_left -= 1

    if branch_jobs:
        def _run_fork(job: Tuple[str, str, _TurnSnapshot, int]) -> TrajectoryRecord:
            b_id, parent_id, snap, sub_idx = job
            if dry_run_offline or client is None:
                pol = _make_offline_policy(rec, meta, sub_idx)
            else:
                def pol(st: Sequence[str], t_i: int, sd: int) -> GenTurnResult:
                    return client.generate_turn(st, seed=sd)

            child, _ = run_closed_loop_branch(
                traj_id=b_id,
                parent_traj_id=parent_id,
                fork_turn=snap.turn_idx,
                fork_node_id=snap.node_id,
                prompt_str=prompt_str,
                world=snap.world,
                stream=snap.stream,
                tracker=snap.tracker,
                prefix_turns=snap.prefix_turns,
                all_trace=snap.all_trace,
                all_says=snap.all_says,
                prev_entropy=snap.prev_entropy,
                init_deaths=snap.init_deaths,
                rec=rec,
                meta=meta,
                policy_fn=pol,
                max_turns=max_turns,
                seed_base=seed_offset + prompt_idx * 10000 + 5000 + sub_idx * 37,
                record_snapshots=False,
            )
            return child

        fork_futs = [executor.submit(_run_fork, j) for j in branch_jobs]
        for f in as_completed(fork_futs):
            trajectories.append(f.result())

    # 3. Hint-guided off-policy witness injection on no-clean-winner groups
    has_clean_winner = any(tr.strict_ok for tr in trajectories)
    hint_injected = False
    if (not has_clean_winner) and hint_ratio > 0.0:
        witness_turns = _split_witness_turns(rec)
        # Deterministic stratified selection matching `hint_ratio`
        bucket = ((prompt_idx * 2654435761) & 0xFFFFFFFF) / float(0x100000000)
        if witness_turns and bucket < float(hint_ratio):
            def _witness_pol(st: Sequence[str], t_i: int, sd: int) -> GenTurnResult:
                if t_i < len(witness_turns):
                    return GenTurnResult(
                        text=witness_turns[t_i],
                        stopped_by_eot=True,
                        logprobs=None,
                        mean_entropy=0.10,
                        tokens_predicted=max(1, len(witness_turns[t_i].split())),
                    )
                return GenTurnResult(text="", stopped_by_eot=True, logprobs=None, mean_entropy=0.0, tokens_predicted=0)

            hint_traj, _ = run_closed_loop_branch(
                traj_id=f"{rec_id}_hint_witness",
                parent_traj_id=None,
                fork_turn=0,
                fork_node_id=f"{rec_id}_root",
                prompt_str=prompt_str,
                world=base_world,
                stream=init_stream,
                tracker=base_tracker,
                prefix_turns=(),
                all_trace=[],
                all_says=[],
                prev_entropy=0.0,
                init_deaths=init_deaths,
                rec=rec,
                meta=meta,
                policy_fn=_witness_pol,
                max_turns=max(max_turns, len(witness_turns)),
                seed_base=0,
                record_snapshots=False,
                is_hint=True,
            )
            trajectories.append(hint_traj)
            hint_injected = True

    # 4. Compute exact two-level GiGPO + Dr.GRPO + VinePPO advantages (NO /std!)
    adv_stats = compute_tree_gigpo_advantages(trajectories, omega=omega)

    return {
        "id": rec_id,
        "archetype": str(rec.get("archetype") or rec.get("family") or "unknown"),
        "seed": int(rec.get("seed", 0) or 0),
        "prompt": prompt_str,
        "num_leaves": len(trajectories),
        "mean_reward": round(adv_stats["mean_reward"], 6),
        "reward_std": round(adv_stats["reward_std"], 6),
        "has_clean_winner": bool(has_clean_winner),
        "hint_injected": bool(hint_injected),
        "trajectories": [tr.to_jsonl_dict() for tr in trajectories],
    }


def _load_scenario_bank(path: Path, max_prompts: int = 0) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Scenario bank not found: {path}")
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            assert_zero_leak(line)
            obj = json.loads(line)
            assert_zero_leak(obj)
            records.append(obj)
            if max_prompts > 0 and len(records) >= max_prompts:
                break
    return records


def run_rollout_collection(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.perf_counter()
    max_turns = int(args.max_turns) if args.max_turns > 0 else STAGE_MAX_TURNS[args.stage]
    records = _load_scenario_bank(Path(args.scenario_bank), max_prompts=args.max_prompts)
    if not records:
        raise ValueError(f"No records loaded from {args.scenario_bank}")

    client: Optional[LlamaServerClient] = None
    if not args.dry_run_offline:
        client = LlamaServerClient(
            args.server,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            n_probs=args.n_probs,
            timeout_s=args.timeout_s,
        )
        client.check_health()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    kept_groups: List[Dict[str, Any]] = []
    dropped_zero_var = 0
    total_turns = 0
    total_leaves = 0
    total_eot_misses = 0
    total_strict_leaves = 0
    total_reward_sum = 0.0
    no_clean_winner_prompts = 0
    hint_injected_prompts = 0

    with ThreadPoolExecutor(max_workers=int(args.workers)) as pool:
        for idx, rec in enumerate(records):
            grp = collect_prompt_tree(
                idx,
                rec,
                client=client,
                executor=pool,
                group_size=args.group_size,
                max_forks_per_trunk=args.max_forks_per_trunk,
                branch_width=args.branch_width,
                max_leaves_per_prompt=args.max_leaves_per_prompt,
                max_turns=max_turns,
                entropy_spike_thresh=args.entropy_spike_thresh,
                omega=args.omega,
                hint_ratio=args.hint_ratio,
                dry_run_offline=args.dry_run_offline,
                seed_offset=args.seed_offset,
            )

            if not grp["has_clean_winner"]:
                no_clean_winner_prompts += 1
            if grp["hint_injected"]:
                hint_injected_prompts += 1

            for tr in grp["trajectories"]:
                total_leaves += 1
                total_turns += len(tr["turns"])
                total_eot_misses += int(tr["eot_misses"])
                total_strict_leaves += int(bool(tr["strict_ok"]))
                total_reward_sum += float(tr["total_reward"])

            # Dynamic sampling: drop zero-variance groups (`std == 0`)
            if (not args.keep_zero_var) and grp["reward_std"] <= 1e-8:
                dropped_zero_var += 1
                continue

            assert_zero_leak(grp)
            kept_groups.append(grp)

            if (idx + 1) % max(1, int(args.log_every)) == 0 or (idx + 1) == len(records):
                print(
                    f"[tree-rollout] [{idx + 1}/{len(records)}] kept={len(kept_groups)} "
                    f"drop0var={dropped_zero_var} leaves={total_leaves} "
                    f"mean_R={total_reward_sum / max(1, total_leaves):.3f} "
                    f"strict={100.0 * total_strict_leaves / max(1, total_leaves):.1f}% "
                    f"eot_miss={100.0 * total_eot_misses / max(1, total_turns):.2f}%",
                    flush=True,
                )

    with out_path.open("w", encoding="utf-8") as fh:
        for grp in kept_groups:
            line = json.dumps(grp, ensure_ascii=False)
            assert_zero_leak(line)
            fh.write(line + "\n")

    elapsed = max(time.perf_counter() - t0, 1e-6)
    summary = {
        "scenario_bank": str(args.scenario_bank),
        "out": str(out_path),
        "stage": args.stage,
        "max_turns": max_turns,
        "prompts_total": len(records),
        "kept_groups": len(kept_groups),
        "dropped_zero_var_groups": dropped_zero_var,
        "total_leaves": total_leaves,
        "turn_count_mean": round(total_turns / max(1, total_leaves), 3),
        "eot_miss_rate": round(total_eot_misses / max(1, total_turns), 5),
        "no_clean_winner_rate": round(no_clean_winner_prompts / max(1, len(records)), 4),
        "hint_injected_groups": hint_injected_prompts,
        "mean_reward": round(total_reward_sum / max(1, total_leaves), 4),
        "strict_rate": round(total_strict_leaves / max(1, total_leaves), 4),
        "elapsed_s": round(elapsed, 2),
    }
    metrics_path = out_path.with_suffix(out_path.suffix + ".metrics.json")
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[tree-rollout] SUMMARY: {json.dumps(summary)}", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="M2X Closed-Loop Multi-Turn Tree-ARPO + VinePPO Rollout Engine")
    p.add_argument("--scenario-bank", type=str, required=True, help="Input scenario JSONL")
    p.add_argument("--out", type=str, required=True, help="Output rollout groups JSONL")
    p.add_argument("--server", type=str, default="http://127.0.0.1:8088", help="llama-server URL")
    p.add_argument("--stage", choices=("M1", "M2", "M3"), default="M1")
    p.add_argument("--max-turns", type=int, default=0, help="Override stage max turns (0 = M1:12, M2:40, M3:128)")
    p.add_argument("--group-size", type=int, default=4, help="Full trunk rollouts G per prompt (default: 4)")
    p.add_argument("--max-forks-per-trunk", type=int, default=3, help="Top-K adaptive branch points per trunk")
    p.add_argument("--branch-width", type=int, default=4, help="Sibling branches Z per fork point")
    p.add_argument("--max-leaves-per-prompt", type=int, default=32, help="Cap on leaf-equivs per prompt")
    p.add_argument("--entropy-spike-thresh", type=float, default=0.35, help="Delta-H threshold for Tree-ARPO fork")
    p.add_argument("--omega", type=float, default=1.0, help="GiGPO step-level advantage weight")
    p.add_argument("--hint-ratio", type=float, default=0.30, help="Off-policy witness injection ratio on all-fail groups")
    p.add_argument("--workers", type=int, default=12, help="Concurrent HTTP worker threads (match llama-server -np)")
    p.add_argument("--temperature", type=float, default=0.75)
    p.add_argument("--max-tokens", type=int, default=384)
    p.add_argument("--n-probs", type=int, default=8)
    p.add_argument("--timeout-s", type=float, default=180.0)
    p.add_argument("--max-prompts", type=int, default=0)
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--keep-zero-var", action="store_true", default=False)
    p.add_argument("--dry-run-offline", action="store_true", default=False)
    p.add_argument("--log-every", type=int, default=10)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_rollout_collection(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
