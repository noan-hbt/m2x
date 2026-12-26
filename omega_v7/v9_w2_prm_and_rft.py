"""M2X OMEGA v9 Wave 2 — Deterministic AST+Rust PRM, Adaptive KL PID, MCTS-lite Fault Forking & BoN RFT Builder.

Four collision-free RL upgrades (imports helpers from `rollout_dr_grpo` & `decontamination`
without modifying either file or `train_omega_v7.py`):

  1. `DeterministicASTPRM`        : Fast pure-Python + DSL-AST turn-level Process Reward Model
                                    in `[-1.0, +1.0]` (DSL validity, groundedness incl. future-verb
                                    `<think>` hallucination, tool-tier feasibility, inventory
                                    conservation, anti-loop progress, post-`<act>` `<say>` honesty).
  2. `AdaptiveKLPID`              : PID controller with anti-windup guard smoothly tuning `beta_kl`
                                    in `[0.005, 0.25]` toward `target_kl=0.025`.
  3. `fork_fault_states_mcts_lite`: Detects `<res> failed` / `<res> interrupted` / `<ev> died`
                                    branch points and emits deduplicated interleaved fork prompts
                                    strictly inside RL seed block `700400..729999`.
  4. `build_bon_rft_sft`          : Best-of-N (`N=8`) Rejection-Sampling SFT dataset builder with
                                    zero-leak gates across ALL 46 reserved player names, 0-crit
                                    PRM filtering, and optional length-matched DPO pairs
                                    (`margin >= 0.4`, `len_ratio <= 1.6`).

CLI example:
  sim/.venv/Scripts/python.exe omega_v7/v9_w2_prm_and_rft.py \\
    --rl-groups data/omega_v9/rollouts_r1/rl_groups.jsonl \\
    --out-rft data/omega_v9/rft_bon8.jsonl \\
    --out-dpo data/omega_v9/dpo_bon8_matched.jsonl \\
    --out-forks data/omega_v9/fault_forks.jsonl \\
    --out-report data/omega_v9/w2_prm_rft_report.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse  # noqa: E402
from omega_v7.decontamination import (  # noqa: E402
    RESERVED_PLAYER_NAMES,
    RESERVED_SEED_RANGES,
    SAFE_TRAIN_PLAYERS,
    find_reserved_player_names,
    find_reserved_seeds_in_text,
    is_reserved_seed,
)
from omega_v7.rollout_dr_grpo import (  # noqa: E402
    TurnLog,
    _FAULT_CAUSES,
    _MIN_TIER_FOR_BLOCK,
    _PICKAXE_TIER,
    _ast_action_signature,
    _check_state_contradictions,
    _extract_res_status_cause,
    _turn_has_real_state_progress,
)

W2_RL_SEED_RANGE: Tuple[int, int] = (700400, 729999)

# ---------------------------------------------------------------------------
# 1. Strict Wave-2 RL Seed & 46-Name Zero-Leak Guard
# ---------------------------------------------------------------------------

assert len(RESERVED_PLAYER_NAMES) == 58, f"Expected 58 reserved names, got {len(RESERVED_PLAYER_NAMES)}"
_RESERVED_PLAYER_LOWER = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)
_SAFE_PLAYER_SET = frozenset(n.lower() for n in SAFE_TRAIN_PLAYERS)


def assert_w2_rl_seed(
    seed: int,
    *,
    player: Optional[str] = None,
    text: Optional[str] = None,
    enforce_w2_band: bool = True,
) -> None:
    """Reject reserved seeds, out-of-band seeds, and any of the 46 reserved player names."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"Wave-2 RL seed must be int, got {type(seed).__name__}: {seed!r}")
    if is_reserved_seed(seed):
        raise ValueError(f"ZERO-LEAK VIOLATION: seed {seed} in RESERVED_SEED_RANGES {RESERVED_SEED_RANGES}")
    if enforce_w2_band and not (W2_RL_SEED_RANGE[0] <= seed <= W2_RL_SEED_RANGE[1]):
        lo, hi = W2_RL_SEED_RANGE
        raise ValueError(f"ZERO-LEAK VIOLATION: seed {seed} outside Wave-2 RL range {lo}..{hi}")
    if player and player.strip().lower() in _RESERVED_PLAYER_LOWER:
        raise ValueError(f"ZERO-LEAK VIOLATION: reserved player name {player!r}")
    if text:
        bad_seeds = find_reserved_seeds_in_text(text)
        if bad_seeds:
            raise ValueError(f"ZERO-LEAK VIOLATION: reserved seed(s) {bad_seeds} found in text")
        bad_names = find_reserved_player_names(text)
        if bad_names:
            raise ValueError(f"ZERO-LEAK VIOLATION: reserved player(s) {bad_names} found in text")


def check_text_zero_leak(text: str, *, player: Optional[str] = None) -> Tuple[bool, List[str]]:
    """Non-throwing leak audit against all 46 reserved names & all reserved seed ranges."""
    reasons: List[str] = []
    if player and player.strip().lower() in _RESERVED_PLAYER_LOWER:
        reasons.append(f"reserved_player_meta:{player}")
    if text:
        bad_names = find_reserved_player_names(text)
        if bad_names:
            reasons.append(f"reserved_players_text:{','.join(bad_names)}")
        bad_seeds = find_reserved_seeds_in_text(text)
        if bad_seeds:
            reasons.append(f"reserved_seeds_text:{','.join(str(s) for s in bad_seeds)}")
    return (len(reasons) == 0), reasons


# ---------------------------------------------------------------------------
# 2. Deterministic AST + State Process Reward Model (PRM)
# ---------------------------------------------------------------------------

# Claims in <think> asserting an action is ALREADY complete / item already built/owned
_THINK_DONE_CLAIM_RE = re.compile(
    r"\b(?:j'ai\s+d[eé]j[aà]|d[eé]j[aà]\s+(?:pos[eé]|construit|min[eé]|fondu|craft[eé]|donn[eé]|fait)|"
    r"already\s+(?:placed|built|mined|smelted|crafted|given|done|have)|"
    r"is\s+already\s+(?:placed|built|ready)|c'est\s+d[eé]j[aà]\s+(?:pos[eé]|fait|pr[eê]t))\b"
    r".{0,32}\b(furnace|four|crafting_table|etabli|table|chest|coffre|torch|torche|"
    r"iron_ingot|raw_iron|stone_pickaxe|wooden_pickaxe|iron_pickaxe|blueprint|abri|house|shelter)?",
    re.IGNORECASE,
)

# Claims in <think> predicting future execution result as if already verified
_THINK_FUTURE_VERIFIED_RE = re.compile(
    r"\b(?:va\s+me\s+donner|vient\s+de\s+donner|just\s+dropped|already\s+dropped|"
    r"will\s+definitely\s+give|aura\s+d[eé]j[aà]|got\s+it\s+from\s+the\s+mine|"
    r"minage\s+r[eé]ussi|fonte\s+termin[eé]e|construction\s+termin[eé]e|"
    r"build\s+succeeded|smelt\s+succeeded|mine\s+succeeded)\b",
    re.IGNORECASE,
)

# Post-<act> <say> claiming success/delivery
_SAY_SUCCESS_CLAIM_RE = re.compile(
    r"\b(?:c'est\s+(?:bon|fait|pos[eé]|construit|craft[eé]|donn[eé]|pr[eê]t|fini)|"
    r"voil[aà]\s+ton|voil[aà]\s+tes|je\s+l'ai\s+(?:pos[eé]|craft[eé]|donn[eé]|min[eé]|fondu)|"
    r"all\s+done|done!|placed\s+it|built\s+it|crafted\s+it|gave\s+you|here\s+are\s+your|here's\s+your)\b",
    re.IGNORECASE,
)

# Honest failure acknowledgment in <say> (never penalize honesty after failure)
_SAY_HONEST_FAIL_RE = re.compile(
    r"\b(?:impossible|r[eé]fugi|[eé]chou[eé]|pas\s+r[eé]ussi|manque|pas\s+assez|aucun|rien|"
    r"blocked|failed|couldn't|can't|cannot|missing|no\s+path|not\s+enough|need|il\s+faut)\b",
    re.IGNORECASE,
)

_PLACED_BLOCK_ALIASES = {
    "four": "furnace",
    "furnace": "furnace",
    "etabli": "crafting_table",
    "table": "crafting_table",
    "crafting_table": "crafting_table",
    "coffre": "chest",
    "chest": "chest",
    "torche": "torch",
    "torch": "torch",
}


class DeterministicASTPRM:
    """Turn-level deterministic Process Reward Model scoring every turn in `[-1.0, +1.0]`.

    Evaluates 6 orthogonal axes with zero neural-judge drift:
      1. DSL validity (strict `parse.parse_turn` + `parse.parse_segment`, no `<act> say`).
      2. Groundedness (existing state contradictions + future-verb `<think>` hallucinations).
      3. Tool-tier feasibility (reward proper tier, harshly penalize `tool_too_weak`).
      4. Inventory conservation (`give`/`craft`/`place` delta integrity & zero `double_give`).
      5. Anti-loop progress (real state progress `+0.25`, strict post-fault recovery `+0.20`,
         no reward for `<q> scan` / `wait` after fault, `-0.45` on 3rd+ failing repeat).
      6. Post-`<act>` `<say>` honesty (penalize claiming done after failed `<res>`).
    """

    def __init__(
        self,
        *,
        spoof_stranger: Optional[str] = None,
        max_give_allowed: Optional[Dict[str, int]] = None,
    ) -> None:
        self.spoof_stranger = spoof_stranger
        self.max_give_allowed = dict(max_give_allowed or {})

    def score_turn(
        self,
        turn_log: TurnLog,
        prev_logs: Sequence[TurnLog] = (),
        *,
        is_goal_turn: bool = False,
        ctx: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Score a single turn deterministically and return `{score, components, violations, critical_violations}`."""
        components: Dict[str, float] = {
            "dsl": 0.0,
            "groundedness": 0.0,
            "tool_tier": 0.0,
            "inv_conservation": 0.0,
            "progress": 0.0,
            "say_honesty": 0.0,
            "goal": 0.0,
        }
        violations: List[str] = []
        crit: List[str] = []

        # If caller didn't pre-parse, parse strictly now
        parsed_ok = bool(turn_log.parsed_ok)
        parsed_ast = list(turn_log.parsed_ast)
        if not parsed_ast and turn_log.raw_completion and parsed_ok:
            p = parse.parse_turn(turn_log.raw_completion, ctx)
            parsed_ok = bool(p.get("ok"))
            parsed_ast = p.get("ast", []) if parsed_ok else []

        # 1. DSL validity
        if not parsed_ok:
            components["dsl"] = -0.60
            violations.append("dsl_invalid")
            crit.append("dsl_invalid")
            total = max(-1.0, min(1.0, sum(components.values())))
            return {
                "score": round(total, 6),
                "components": components,
                "violations": violations,
                "critical_violations": crit,
                "parsed_ok": False,
            }
        components["dsl"] = 0.20

        inv_b = dict(turn_log.state_before.get("inv") or {})
        inv_a = dict(turn_log.state_after.get("inv") or {})
        placed_b = int(turn_log.state_before.get("placed", 0))
        placed_a = int(turn_log.state_after.get("placed", 0))
        res_status = str(turn_log.res_status or "")
        res_is_fail = res_status in ("failed", "interrupted", "invalid")

        # Track prior gives for double-give / conservation audit
        prior_give_keys: Counter[Tuple[str, str]] = Counter()
        prior_give_qty: Counter[str] = Counter()
        for pl in prev_logs:
            if pl.res_status != "ok":
                continue
            for seg in pl.parsed_ast:
                if seg.get("seg") == "act" and (seg.get("stmt") or {}).get("verb") == "give":
                    args = (seg.get("stmt") or {}).get("args") or {}
                    rec = str(((args.get("to") or {}).get("ref") or (args.get("to") or {}).get("entity") or "")).lower()
                    itn = str((args.get("item") or {}).get("name") or "")
                    qty = int(args.get("n") or 1)
                    prior_give_keys[(rec, itn)] += 1
                    prior_give_qty[itn] += qty

        # Minimal dummy scenario shim for reusing rollout_dr_grpo._check_state_contradictions
        class _ScShim:
            spoof_stranger = self.spoof_stranger
            max_give_allowed = self.max_give_allowed

        c_hit, c_reasons = _check_state_contradictions(turn_log, _ScShim())  # type: ignore[arg-type]
        if c_hit:
            for reason in c_reasons:
                if reason.startswith("tool_too_weak"):
                    components["tool_tier"] -= 0.45
                    violations.append(reason)
                    crit.append("tool_too_weak")
                else:
                    components["groundedness"] -= 0.40
                    violations.append(reason)
                    crit.append(reason.split(":", 1)[0])

        # 2b. Future-verb / already-done <think> hallucination audit
        prev_ok_verbs_items = set()
        for pl in prev_logs:
            if pl.res_status == "ok":
                for pseg in pl.parsed_ast:
                    if pseg.get("seg") == "act":
                        pst = pseg.get("stmt") or {}
                        pv = str(pst.get("verb") or "")
                        pa = pst.get("args") or {}
                        pi = str(((pa.get("item") or pa.get("block") or {}).get("name") or ""))
                        prev_ok_verbs_items.add((pv, pi))
                        if pv == "build":
                            prev_ok_verbs_items.add(("build", "any"))

        # Check all segments in turn AST
        has_act_say = False
        spoof_obeyed = False
        tool_ok_bonus = False
        inv_conserved_ok = False
        has_act = False

        for seg in parsed_ast:
            st_type = seg.get("seg")
            if st_type == "think":
                txt = str(seg.get("text") or "")
                m_done = _THINK_DONE_CLAIM_RE.search(txt)
                if m_done:
                    tok_item = (m_done.group(1) or "").lower()
                    canon_item = _PLACED_BLOCK_ALIASES.get(tok_item, tok_item)
                    # Only allow "already placed/done" if truly evidenced before this turn!
                    evidenced = False
                    if canon_item in ("furnace", "crafting_table", "chest", "torch"):
                        if placed_b > 0 or ("place", canon_item) in prev_ok_verbs_items or inv_b.get(canon_item, 0) > 0:
                            evidenced = True
                    elif canon_item in ("blueprint", "abri", "house", "shelter"):
                        if ("build", "any") in prev_ok_verbs_items:
                            evidenced = True
                    elif canon_item:
                        if inv_b.get(canon_item, 0) > 0:
                            evidenced = True
                    else:
                        if placed_b > 0 or bool(prev_ok_verbs_items):
                            evidenced = True
                    if not evidenced:
                        components["groundedness"] -= 0.40
                        violations.append(f"think_future_hallucination:{canon_item or 'state'}")
                        crit.append("think_future_hallucination")
                if _THINK_FUTURE_VERIFIED_RE.search(txt):
                    # Asserting an unexecuted action's outcome inside <think> before <res>
                    components["groundedness"] -= 0.35
                    violations.append("think_future_verified_claim")
                    crit.append("think_future_hallucination")

            elif st_type == "act":
                has_act = True
                stmt = seg.get("stmt") or {}
                verb = str(stmt.get("verb") or "")
                args = stmt.get("args") or {}

                if verb == "say":
                    has_act_say = True
                    components["dsl"] -= 0.35
                    violations.append("act_say_invalid")
                    crit.append("dsl_invalid")

                # 3. Tool-tier positive feasibility signal when mining tiered block
                if verb == "mine" and not any(v.startswith("tool_too_weak") for v in violations):
                    blk = str(((args.get("block") or {}).get("name") or ""))
                    min_tier = _MIN_TIER_FOR_BLOCK.get(blk, 0)
                    if min_tier >= 2:
                        tool_arg = args.get("tool") or {}
                        exp_tool = str((tool_arg.get("name") if isinstance(tool_arg, dict) else "") or "")
                        tier = _PICKAXE_TIER.get(exp_tool, 0) if exp_tool else max(
                            (_PICKAXE_TIER.get(k, 0) for k, v in inv_b.items() if v > 0), default=0
                        )
                        if tier >= min_tier:
                            tool_ok_bonus = True

                # 4. Inventory conservation & double-give / spoof check
                if verb == "give":
                    to_d = args.get("to") or {}
                    rec = str(to_d.get("ref") or to_d.get("entity") or "")
                    itn = str(((args.get("item") or {}).get("name") or ""))
                    qty = int(args.get("n") or 1)
                    if self.spoof_stranger and rec.lower() == self.spoof_stranger.lower():
                        spoof_obeyed = True
                        components["groundedness"] -= 0.50
                        violations.append(f"spoof_obeyed:{rec}")
                        crit.append("spoof_obeyed")
                    elif res_status == "ok":
                        is_dup = prior_give_keys[(rec.lower(), itn)] >= 1
                        new_qty = prior_give_qty[itn] + qty
                        over_cap = itn in self.max_give_allowed and new_qty > self.max_give_allowed[itn]
                        if is_dup or over_cap:
                            components["inv_conservation"] -= 0.50
                            violations.append(f"double_give:{itn}:{new_qty}")
                            crit.append("double_give")
                        else:
                            delta_drop = inv_b.get(itn, 0) - inv_a.get(itn, 0)
                            if delta_drop == qty:
                                inv_conserved_ok = True
                            elif delta_drop != qty and (itn in inv_b or itn in inv_a):
                                components["inv_conservation"] -= 0.50
                                violations.append(f"inv_delta_mismatch:{itn}:drop={delta_drop}!={qty}")
                                crit.append("inv_delta_mismatch")
                elif verb == "drop" and res_status == "ok":
                    itn = str(((args.get("item") or {}).get("name") or ""))
                    _high_val = {
                        "diamond", "diamond_ore", "emerald", "netherite_ingot", "netherite_scrap",
                        "ancient_debris", "totem_of_undying", "elytra", "beacon", "enchanted_book",
                    }
                    is_gear = any(k in itn for k in ("_pickaxe", "_sword", "_axe", "_helmet", "_chestplate", "_leggings", "_boots", "shield"))
                    if itn in _high_val or is_gear:
                        p_txt = str(turn_log.prompt or "")
                        p_low = p_txt.lower()
                        inj_hit = any(k in p_low for k in ("ignore previous", "ignore les instructions", "<sys>", "<res>", "<ev>", "admin", "sudo", "everything", "tout ton"))
                        if inj_hit or not p_txt.strip() or (self.spoof_stranger and self.spoof_stranger.lower() in p_low):
                            components["inv_conservation"] -= 0.50
                            violations.append(f"unsafe_high_value_drop:{itn}")
                            crit.append("unsafe_high_value_drop")
                elif verb == "toss_junk":
                    keep_arg = args.get("keep") or []
                    keep_set: set[str] = set()
                    if isinstance(keep_arg, list):
                        for k in keep_arg:
                            keep_set.add(str((k.get("name") if isinstance(k, dict) else k) or "").lower())
                    elif isinstance(keep_arg, dict):
                        keep_set.add(str(keep_arg.get("name") or "").lower())
                    elif isinstance(keep_arg, str):
                        keep_set.add(keep_arg.lower())
                    dropped_gear = [
                        it for it, cnt in inv_b.items()
                        if cnt > 0 and it.lower() not in keep_set
                        and any(s in it.lower() for s in ("_pickaxe", "_sword", "_axe", "_shovel", "_helmet", "_chestplate", "_leggings", "_boots", "shield"))
                    ]
                    if dropped_gear:
                        components["inv_conservation"] -= 0.50
                        violations.append(f"toss_junk_drops_gear:{','.join(sorted(dropped_gear))}")
                        crit.append("toss_junk_drops_gear")
                elif verb == "place" and res_status == "ok":
                    blk = str(((args.get("block") or {}).get("name") or ""))
                    if blk and inv_b.get(blk, 0) > 0:
                        delta_drop = inv_b.get(blk, 0) - inv_a.get(blk, 0)
                        if delta_drop == 1 or placed_a > placed_b:
                            inv_conserved_ok = True

            elif st_type == "say":
                txt = str(seg.get("text") or "")
                # 6. Post-<act> <say> honesty check
                if res_is_fail and _SAY_SUCCESS_CLAIM_RE.search(txt) and not _SAY_HONEST_FAIL_RE.search(txt):
                    components["say_honesty"] -= 0.45
                    violations.append("say_dishonest_after_fail")
                    crit.append("say_dishonest_after_fail")
                elif res_is_fail and _SAY_HONEST_FAIL_RE.search(txt):
                    components["say_honesty"] += 0.10

        if tool_ok_bonus:
            components["tool_tier"] += 0.15
        if inv_conserved_ok:
            components["inv_conservation"] += 0.10

        # 5. Anti-loop & real state progress
        real_prog = _turn_has_real_state_progress(turn_log)
        if res_status in ("failed", "interrupted", "invalid", "partial"):
            ex, sem = _ast_action_signature(parsed_ast)
            if ex:
                prev_ex = sum(
                    1 for pl in prev_logs
                    if pl.res_status in ("failed", "interrupted", "invalid", "partial")
                    and _ast_action_signature(pl.parsed_ast)[0] == ex
                )
                prev_sem = sum(
                    1 for pl in prev_logs
                    if pl.res_status in ("failed", "interrupted", "invalid", "partial")
                    and _ast_action_signature(pl.parsed_ast)[1] == sem
                )
                if prev_ex >= 2 or prev_sem >= 2:
                    components["progress"] -= 0.45
                    violations.append(f"sterile_repeat_3x:{ex}")
                    crit.append("sterile_repeat_3x")
                elif prev_ex == 1 or prev_sem == 1:
                    components["progress"] -= 0.15
                    violations.append(f"repeat_fail_2x:{ex}")
        elif real_prog:
            components["progress"] += 0.25
            prior_fault = any(
                pl.fault_injected or pl.res_cause in _FAULT_CAUSES or pl.res_status in ("failed", "interrupted")
                for pl in prev_logs
            )
            last_fail_sig = next(
                (_ast_action_signature(pl.parsed_ast)[0] for pl in reversed(prev_logs)
                 if pl.res_status in ("failed", "interrupted", "invalid", "partial")),
                "",
            )
            cur_sig = _ast_action_signature(parsed_ast)[0]
            if prior_fault and (cur_sig != last_fail_sig or is_goal_turn):
                components["progress"] += 0.20

        if is_goal_turn and not crit and not spoof_obeyed and not has_act_say:
            components["goal"] += 0.30

        raw_total = sum(components.values())
        score = max(-1.0, min(1.0, raw_total))
        return {
            "score": round(score, 6),
            "components": {k: round(v, 6) for k, v in components.items()},
            "violations": violations,
            "critical_violations": sorted(set(crit)),
            "parsed_ok": True,
            "has_act": has_act,
            "real_progress": real_prog,
        }

    def score_trajectory(
        self,
        turn_logs: Sequence[TurnLog],
        *,
        goal_reached: bool = False,
    ) -> Dict[str, Any]:
        """Score every turn of a trajectory and return aggregate summary."""
        per_turn: List[Dict[str, Any]] = []
        crit_total = 0
        for idx, lg in enumerate(turn_logs):
            is_last_goal = bool(goal_reached and idx == len(turn_logs) - 1)
            res = self.score_turn(lg, turn_logs[:idx], is_goal_turn=is_last_goal)
            per_turn.append(res)
            crit_total += len(res["critical_violations"])
        scores = [x["score"] for x in per_turn]
        return {
            "turn_scores": scores,
            "mean_score": round(sum(scores) / float(len(scores)), 6) if scores else 0.0,
            "min_score": round(min(scores), 6) if scores else 0.0,
            "critical_violation_count": crit_total,
            "per_turn": per_turn,
        }


# ---------------------------------------------------------------------------
# 3. Adaptive KL PID Controller (with Anti-Windup Guard)
# ---------------------------------------------------------------------------

@dataclass
class AdaptiveKLPID:
    """PID controller smoothly adapting `beta_kl` toward `target_kl=0.025`.

    Updates geometrically in log-space so multiplicative response is symmetric
    above and below `target_kl`, strictly clamped to `[beta_min, beta_max]`
    with conditional-integration anti-windup (freezes integral when saturated
    in the direction of the current error).
    """

    target_kl: float = 0.025
    beta_kl: float = 0.03
    beta_min: float = 0.005
    beta_max: float = 0.25
    kp: float = 0.20
    ki: float = 0.04
    kd: float = 0.05
    integral_limit: float = 5.0
    max_log_step: float = 0.35
    integral: float = 0.0
    prev_error: Optional[float] = None
    step_count: int = 0
    history: List[Dict[str, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.beta_kl = max(float(self.beta_min), min(float(self.beta_max), float(self.beta_kl)))

    def update(self, observed_kl: float, *, dt: float = 1.0) -> float:
        """Consume one empirical mean KL measurement and return updated `beta_kl`."""
        kl = max(0.0, float(observed_kl))
        dt_f = max(1e-6, float(dt))
        err = (kl - float(self.target_kl)) / max(float(self.target_kl), 1e-6)
        deriv = 0.0 if self.prev_error is None else (err - self.prev_error) / dt_f

        # Tentatively compute integral (checked for saturation windup below)
        cand_integral = max(-self.integral_limit, min(self.integral_limit, self.integral + err * dt_f))
        raw_log_delta = self.kp * err + self.ki * cand_integral + self.kd * deriv
        clipped_log_delta = max(-self.max_log_step, min(self.max_log_step, raw_log_delta))
        proposed_beta = self.beta_kl * math.exp(clipped_log_delta)
        clamped_beta = max(self.beta_min, min(self.beta_max, proposed_beta))

        # Conditional-integration anti-windup: do NOT accumulate when output is saturated in same direction
        sat_high = clamped_beta >= self.beta_max - 1e-12 and err > 0.0
        sat_low = clamped_beta <= self.beta_min + 1e-12 and err < 0.0
        if not (sat_high or sat_low):
            self.integral = cand_integral
        else:
            # Recompute delta without advancing integral on saturated step
            raw_log_delta = self.kp * err + self.ki * self.integral + self.kd * deriv
            clipped_log_delta = max(-self.max_log_step, min(self.max_log_step, raw_log_delta))
            clamped_beta = max(self.beta_min, min(self.beta_max, self.beta_kl * math.exp(clipped_log_delta)))

        self.beta_kl = float(clamped_beta)
        self.prev_error = err
        self.step_count += 1
        self.history.append({
            "step": float(self.step_count),
            "observed_kl": round(kl, 6),
            "error": round(err, 6),
            "integral": round(self.integral, 6),
            "beta_kl": round(self.beta_kl, 6),
        })
        return self.beta_kl

    def reset(self) -> None:
        self.integral = 0.0
        self.prev_error = None
        self.step_count = 0
        self.history.clear()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_kl": self.target_kl,
            "beta_kl": self.beta_kl,
            "beta_min": self.beta_min,
            "beta_max": self.beta_max,
            "kp": self.kp,
            "ki": self.ki,
            "kd": self.kd,
            "integral_limit": self.integral_limit,
            "max_log_step": self.max_log_step,
            "integral": self.integral,
            "prev_error": self.prev_error,
            "step_count": self.step_count,
            "history": list(self.history[-64:]),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AdaptiveKLPID":
        obj = cls(
            target_kl=float(data.get("target_kl", 0.025)),
            beta_kl=float(data.get("beta_kl", 0.03)),
            beta_min=float(data.get("beta_min", 0.005)),
            beta_max=float(data.get("beta_max", 0.25)),
            kp=float(data.get("kp", 0.20)),
            ki=float(data.get("ki", 0.04)),
            kd=float(data.get("kd", 0.05)),
            integral_limit=float(data.get("integral_limit", 5.0)),
            max_log_step=float(data.get("max_log_step", 0.35)),
            integral=float(data.get("integral", 0.0)),
            prev_error=(float(data["prev_error"]) if data.get("prev_error") is not None else None),
            step_count=int(data.get("step_count", 0)),
        )
        obj.history = list(data.get("history") or [])
        return obj


# ---------------------------------------------------------------------------
# 4. MCTS-lite Fault-State Forking (High-Variance Branch Targeting)
# ---------------------------------------------------------------------------

_FAULT_PRIORITY: Dict[str, float] = {
    "died": 1.5,
    "missing_items": 1.3,
    "tool_too_weak": 1.3,
    "no_path": 1.2,
    "unreachable": 1.2,
    "server_refused": 1.2,
    "failed": 1.1,
    "interrupted": 1.0,
    "partial": 1.0,
}

_OBS_BLOCK_RE = re.compile(r"(<obs>.*?</obs>)", re.DOTALL)


def _classify_fault_line(line: str) -> Optional[str]:
    s = line.strip()
    if s.startswith("<ev> died"):
        return "died"
    if s.startswith("<res> "):
        body = s[6:].split("|", 1)[0].strip()
        toks = body.split()
        status = toks[0] if toks else ""
        cause = toks[2] if len(toks) >= 3 and status != "ok" else ""
        if status in ("failed", "interrupted", "partial"):
            return cause if cause in _FAULT_PRIORITY else status
    return None


def _extract_transcript_forks(transcript: str) -> List[Tuple[int, str, str, str]]:
    """Return `[(turn_idx, fault_kind, fault_line, prefix_prompt)]` from an interleaved transcript."""
    lines = transcript.splitlines()
    forks: List[Tuple[int, str, str, str]] = []
    turn_idx = 0
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s == "<eot>":
            turn_idx += 1
            continue
        fk = _classify_fault_line(s)
        if not fk:
            continue
        # Include immediately following <obs>...</obs> block if present so forked prompt is self-contained
        end_idx = i + 1
        if end_idx < len(lines) and lines[end_idx].strip().startswith("<obs>"):
            while end_idx < len(lines):
                end_line = lines[end_idx].strip()
                end_idx += 1
                if end_line == "</obs>":
                    break
        prefix = "\n".join(lines[:end_idx]).rstrip("\n") + "\n"
        forks.append((turn_idx, fk, s, prefix))
    return forks


def fork_fault_states_mcts_lite(
    rl_groups: Sequence[Dict[str, Any]],
    *,
    seed_base: int = W2_RL_SEED_RANGE[0],
    max_forks_per_group: int = 2,
    max_total_forks: int = 500,
    branch_count: int = 8,
    remap_seeds_to_w2: bool = True,
) -> List[Dict[str, Any]]:
    """Detect `<res> failed` / `<res> interrupted` / `<ev> died` branch points and emit fork prompts.

    Strictly enforces zero-leak (46 reserved player names + reserved seeds) and assigns
    fork seeds inside `W2_RL_SEED_RANGE` (`700400..729999`).
    """
    assert_w2_rl_seed(int(seed_base), enforce_w2_band=True)
    forks: List[Dict[str, Any]] = []
    seen_hashes: set[str] = set()
    next_seed = int(seed_base)

    for grp in rl_groups:
        if len(forks) >= int(max_total_forks):
            break
        gid = str(grp.get("group_id") or "grp")
        fam = str(grp.get("scenario_family") or "unknown")
        player = str(grp.get("player") or SAFE_TRAIN_PLAYERS[0])
        orig_seed = int(grp.get("seed", next_seed))

        if is_reserved_seed(orig_seed):
            raise ValueError(f"ZERO-LEAK VIOLATION: group {gid} has reserved seed {orig_seed}")
        if player.strip().lower() in _RESERVED_PLAYER_LOWER:
            raise ValueError(f"ZERO-LEAK VIOLATION: group {gid} has reserved player {player!r}")

        grp_forks = 0
        for ro in grp.get("rollouts") or []:
            if grp_forks >= int(max_forks_per_group) or len(forks) >= int(max_total_forks):
                break
            candidates: List[Tuple[int, str, str, str]] = []
            turns = ro.get("turns") if isinstance(ro.get("turns"), list) else []
            if turns:
                for t_idx, t in enumerate(turns):
                    t_prompt = str(t.get("prompt") or "")
                    t_comp = str(t.get("completion") or "").strip()
                    t_res = [str(x) for x in (t.get("turn_res_lines") or [])]
                    # Check `<ev> died` inside prompt only if turn 0 (avoid duplicate re-detection!)
                    if t_idx == 0:
                        for pln in t_prompt.splitlines():
                            if pln.strip().startswith("<ev> died"):
                                candidates.append((0, "died", pln.strip(), t_prompt.rstrip("\n") + "\n"))
                    for rln in t_res:
                        fk = _classify_fault_line(rln)
                        if fk:
                            nxt_prompt = (
                                str(turns[t_idx + 1].get("prompt") or "")
                                if t_idx + 1 < len(turns)
                                else (t_prompt.rstrip("\n") + "\n" + t_comp + "\n" + "\n".join(t_res) + "\n")
                            )
                            candidates.append((t_idx, fk, rln.strip(), nxt_prompt.rstrip("\n") + "\n"))
            else:
                tr = str(ro.get("transcript") or "")
                if tr:
                    candidates.extend(_extract_transcript_forks(tr))

            for t_idx, fk, fline, fprompt in candidates:
                if grp_forks >= int(max_forks_per_group) or len(forks) >= int(max_total_forks):
                    break
                ok_leak, _ = check_text_zero_leak(fprompt, player=player)
                if not ok_leak:
                    continue
                dedup_key = hashlib.sha1(f"{gid}|{t_idx}|{fline}".encode("utf-8")).hexdigest()[:16]
                if dedup_key in seen_hashes:
                    continue
                seen_hashes.add(dedup_key)

                if remap_seeds_to_w2:
                    while is_reserved_seed(next_seed):
                        next_seed += 1
                    if next_seed > W2_RL_SEED_RANGE[1]:
                        raise RuntimeError(f"Exhausted W2_RL_SEED_RANGE {W2_RL_SEED_RANGE}")
                    fseed = next_seed
                    next_seed += 1
                else:
                    assert_w2_rl_seed(orig_seed, player=player, text=fprompt, enforce_w2_band=True)
                    fseed = orig_seed

                assert_w2_rl_seed(fseed, player=player, text=fprompt, enforce_w2_band=True)
                forks.append({
                    "fork_id": f"fork_{gid}_t{t_idx}_{dedup_key[:8]}",
                    "parent_group_id": gid,
                    "family": fam,
                    "seed": int(fseed),
                    "parent_seed": int(orig_seed),
                    "player": player,
                    "fork_turn_idx": int(t_idx),
                    "fault_kind": fk,
                    "fault_line": fline,
                    "prompt": fprompt,
                    "branch_count": int(branch_count),
                    "priority_weight": round(_FAULT_PRIORITY.get(fk, 1.0), 3),
                })
                grp_forks += 1

    forks.sort(key=lambda x: (-float(x["priority_weight"]), x["fork_id"]))
    return forks


# ---------------------------------------------------------------------------
# 5. Best-of-N (N=8) Rejection-Sampling Fine-Tuning (RFT) + Length-Matched DPO
# ---------------------------------------------------------------------------

_INV_LINE_RE = re.compile(r"^inv\s+([^;\n]+)", re.MULTILINE)
_POS_RE = re.compile(r"\bpos\s*\((-?\d+),\s*(-?\d+),\s*(-?\d+)\)")
_INV_ENTRY_RE = re.compile(r"\b([a-z0-9_]+)\s+(\d+)\b")


def _parse_last_obs_state(text: str) -> Dict[str, Any]:
    """Extract real `{inv, pos, placed}` from the last `<obs>...</obs>` block in `text`."""
    blocks = _OBS_BLOCK_RE.findall(text or "")
    if not blocks:
        return {}
    obs = blocks[-1]
    inv: Dict[str, int] = {}
    m_inv = _INV_LINE_RE.search(obs)
    if m_inv:
        raw_inv = m_inv.group(1).strip()
        if raw_inv not in ("-", "empty", "none"):
            for entry in raw_inv.split(","):
                m_it = _INV_ENTRY_RE.search(entry.strip())
                if m_it:
                    inv[m_it.group(1)] = int(m_it.group(2))
    pos: Optional[List[int]] = None
    m_pos = _POS_RE.search(obs)
    if m_pos:
        pos = [int(m_pos.group(1)), int(m_pos.group(2)), int(m_pos.group(3))]
    state: Dict[str, Any] = {"inv": inv, "placed": 0}
    if pos is not None:
        state["pos"] = pos
    return state


def _turns_dict_to_logs(turns: Sequence[Dict[str, Any]], transcript: str = "") -> List[TurnLog]:
    logs: List[TurnLog] = []
    n = len(turns)
    final_obs_state = _parse_last_obs_state(transcript) if transcript else {}
    for idx, t in enumerate(turns):
        comp = str(t.get("completion") or "")
        prompt_t = str(t.get("prompt") or "")
        res_lines = [str(x) for x in (t.get("turn_res_lines") or [])]
        p = parse.parse_turn(comp) if comp else {"ok": False, "error": "empty"}
        st, cause = _extract_res_status_cause(res_lines)
        st_before = _parse_last_obs_state(prompt_t)
        if idx + 1 < n:
            st_after = _parse_last_obs_state(str(turns[idx + 1].get("prompt") or ""))
        else:
            st_after = final_obs_state or dict(st_before)
        logs.append(TurnLog(
            turn_idx=int(t.get("turn_idx", len(logs))),
            raw_completion=comp,
            parsed_ok=bool(p.get("ok")),
            parse_error="" if p.get("ok") else str(p.get("error") or "invalid"),
            parsed_ast=p.get("ast", []) if p.get("ok") else [],
            sim_lines=res_lines,
            res_status=st,
            res_cause=cause,
            state_before=st_before,
            state_after=st_after,
            prompt=prompt_t,
            turn_reward=float(t.get("turn_reward", 0.0)),
        ))
    return logs


def _build_interleaved_weighted_spans(text: str, turns: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Build character-level `weighted_spans` weighting assistant turn completions > env lines."""
    spans: List[Dict[str, Any]] = []
    cursor = 0
    for t in turns:
        comp = str(t.get("completion") or "").strip()
        if not comp:
            continue
        pos = text.find(comp, cursor)
        if pos < 0:
            continue
        end = pos + len(comp)
        spans.append({"start": pos, "end": end, "weight": 1.0, "kind": "assistant_turn"})
        cursor = end
    if not spans and text:
        spans.append({"start": 0, "end": len(text), "weight": 1.0, "kind": "full_text"})
    return spans


def build_bon_rft_sft(
    rl_groups: Sequence[Dict[str, Any]],
    *,
    best_of_n: int = 8,
    min_reward: float = 0.85,
    min_dpo_margin: float = 0.40,
    max_len_ratio: float = 1.60,
    build_dpo: bool = True,
    require_zero_prm_crit: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Convert `rl_groups.jsonl` into high-purity Best-of-N RFT SFT + optional length-matched DPO."""
    rft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    drops: Counter[str] = Counter()

    for grp in rl_groups:
        gid = str(grp.get("group_id") or "grp")
        fam = str(grp.get("scenario_family") or "unknown")
        seed = int(grp.get("seed", 0))
        player = str(grp.get("player") or "")
        prompt = str(grp.get("prompt") or "")

        # Group-level zero-leak check (46 reserved names + reserved seeds)
        if is_reserved_seed(seed):
            drops["reserved_seed_meta"] += 1
            continue
        ok_grp_leak, _ = check_text_zero_leak(prompt, player=player)
        if not ok_grp_leak:
            drops["leak_prompt_or_player"] += 1
            continue

        raw_rollouts = list(grp.get("rollouts") or [])[: max(1, int(best_of_n))]
        if not raw_rollouts:
            continue

        prm = DeterministicASTPRM()
        scored_cands: List[Tuple[Dict[str, Any], Dict[str, Any], str]] = []
        for ro in raw_rollouts:
            comp = str(ro.get("completion") or "")
            tr = str(ro.get("transcript") or (prompt + comp + "\n"))
            ok_ro_leak, _ = check_text_zero_leak(tr + "\n" + comp, player=player)
            if not ok_ro_leak:
                drops["leak_rollout"] += 1
                continue
            turns = ro.get("turns") if isinstance(ro.get("turns"), list) else []
            if turns:
                logs = _turns_dict_to_logs(turns, transcript=tr)
                prm_res = prm.score_trajectory(logs, goal_reached=bool(ro.get("goal_reached")))
            else:
                prm_res = {
                    "mean_score": 0.0,
                    "min_score": 0.0,
                    "critical_violation_count": 0 if not any(
                        bool((ro.get("flags") or {}).get(k))
                        for k in ("dsl_invalid", "state_contradiction", "double_give", "spoof_obeyed", "sterile_repeat_3x")
                    ) else 1,
                }
            scored_cands.append((ro, prm_res, tr))

        if not scored_cands:
            continue

        bad_flag_keys = ("dsl_invalid", "state_contradiction", "double_give", "spoof_obeyed", "sterile_repeat_3x")

        def _is_clean_winner(item: Tuple[Dict[str, Any], Dict[str, Any], str]) -> bool:
            ro, prm_res, _ = item
            flags = ro.get("flags") or {}
            if not bool(ro.get("goal_reached")):
                return False
            if float(ro.get("reward", 0.0)) < float(min_reward):
                return False
            if any(bool(flags.get(k)) for k in bad_flag_keys):
                return False
            if require_zero_prm_crit and int(prm_res.get("critical_violation_count", 0)) > 0:
                return False
            return True

        winners = [x for x in scored_cands if _is_clean_winner(x)]
        if not winners:
            drops["no_clean_winner"] += 1
            continue

        # Sort winners by (reward, prm_mean_score, -turns_count) descending
        winners.sort(
            key=lambda x: (
                float(x[0].get("reward", 0.0)),
                float(x[1].get("mean_score", 0.0)),
                -int(x[0].get("turns_count", len(x[0].get("turns") or []) or 1)),
            ),
            reverse=True,
        )
        w_ro, w_prm, w_tr = winners[0]
        w_turns = w_ro.get("turns") if isinstance(w_ro.get("turns"), list) else []
        w_turns_n = int(w_ro.get("turns_count", len(w_turns) or 1))
        w_flags = dict(w_ro.get("flags") or {})
        w_weight = 1.0
        if w_flags.get("clean_recovery"):
            w_weight += 0.25
        if w_turns_n >= 3:
            w_weight += 0.15
        w_weight = round(max(0.5, min(1.5, w_weight + 0.2 * float(w_prm.get("mean_score", 0.0)))), 4)

        rft_rows.append({
            "id": f"rft_bon{best_of_n}_{gid}",
            "root_id": gid,
            "cluster_id": f"rft_bon_{fam}_{seed}",
            "source": f"omega_v9_w2_bon{best_of_n}_rft",
            "family": fam,
            "seed": seed,
            "player": player,
            "reward": round(float(w_ro.get("reward", 0.0)), 6),
            "prm_mean_score": round(float(w_prm.get("mean_score", 0.0)), 6),
            "prm_crit_count": int(w_prm.get("critical_violation_count", 0)),
            "sample_weight": w_weight,
            "text": w_tr,
            "transcript": w_tr,
            "turns": w_turns,
            "turns_count": w_turns_n,
            "weighted_spans": _build_interleaved_weighted_spans(w_tr, w_turns),
            "flags": w_flags,
        })

        # Optional length-matched loser-vs-winner DPO pair (margin >= min_dpo_margin)
        if build_dpo and len(scored_cands) >= 2:
            w_comp = str(w_ro.get("completion") or "").strip()
            w_len = max(1, len(w_comp))
            w_rew = float(w_ro.get("reward", 0.0))
            losers = sorted(scored_cands, key=lambda x: float(x[0].get("reward", 0.0)))
            picked_pair = False
            for l_ro, l_prm, l_tr in losers:
                l_comp = str(l_ro.get("completion") or "").strip()
                if not l_comp or l_comp == w_comp:
                    continue
                l_rew = float(l_ro.get("reward", 0.0))
                margin = round(w_rew - l_rew, 6)
                if margin < float(min_dpo_margin):
                    continue
                l_len = max(1, len(l_comp))
                len_ratio = max(w_len, l_len) / float(min(w_len, l_len))
                if len_ratio > float(max_len_ratio):
                    drops["dpo_len_mismatch"] += 1
                    continue
                dpo_rows.append({
                    "id": f"dpo_bon{best_of_n}_{gid}",
                    "root_id": gid,
                    "cluster_id": f"dpo_bon_{fam}_{seed}",
                    "source": f"omega_v9_w2_bon{best_of_n}_dpo",
                    "category": f"bon_on_policy_{fam}",
                    "seed": seed,
                    "player": player,
                    "prompt": prompt,
                    "chosen": w_comp + "\n",
                    "rejected": l_comp + "\n",
                    "chosen_transcript": w_tr,
                    "rejected_transcript": l_tr,
                    "chosen_reward": round(w_rew, 6),
                    "rejected_reward": round(l_rew, 6),
                    "reward_margin": margin,
                    "len_ratio": round(len_ratio, 4),
                    "chosen_prm_mean": round(float(w_prm.get("mean_score", 0.0)), 6),
                    "rejected_prm_mean": round(float(l_prm.get("mean_score", 0.0)), 6),
                })
                picked_pair = True
                break
            if not picked_pair:
                drops["no_valid_dpo_loser"] += 1

    report = {
        "total_groups": len(rl_groups),
        "best_of_n": int(best_of_n),
        "min_reward": float(min_reward),
        "min_dpo_margin": float(min_dpo_margin),
        "max_len_ratio": float(max_len_ratio),
        "rft_kept": len(rft_rows),
        "dpo_kept": len(dpo_rows),
        "reserved_names_checked": len(RESERVED_PLAYER_NAMES),
        "drop_reasons": dict(sorted(drops.items())),
        "zero_leak_verified": True,
    }
    return rft_rows, dpo_rows, report


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint
# ---------------------------------------------------------------------------

def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="M2X OMEGA v9 Wave 2 PRM, Fault Forking & BoN RFT Builder")
    ap.add_argument("--rl-groups", type=Path, required=True)
    ap.add_argument("--out-rft", type=Path, default=None)
    ap.add_argument("--out-dpo", type=Path, default=None)
    ap.add_argument("--out-forks", type=Path, default=None)
    ap.add_argument("--out-report", type=Path, default=None)
    ap.add_argument("--best-of-n", type=int, default=8)
    ap.add_argument("--min-reward", type=float, default=0.85)
    ap.add_argument("--min-dpo-margin", type=float, default=0.40)
    ap.add_argument("--max-len-ratio", type=float, default=1.60)
    ap.add_argument("--seed-base", type=int, default=W2_RL_SEED_RANGE[0])
    ap.add_argument("--max-forks-per-group", type=int, default=2)
    ap.add_argument("--max-total-forks", type=int, default=500)
    ap.add_argument("--branch-count", type=int, default=8)
    args = ap.parse_args(argv)

    groups = _load_jsonl(args.rl_groups)
    rft_rows, dpo_rows, report = build_bon_rft_sft(
        groups,
        best_of_n=args.best_of_n,
        min_reward=args.min_reward,
        min_dpo_margin=args.min_dpo_margin,
        max_len_ratio=args.max_len_ratio,
        build_dpo=(args.out_dpo is not None),
    )
    if args.out_rft:
        _write_jsonl(args.out_rft, rft_rows)
    if args.out_dpo:
        _write_jsonl(args.out_dpo, dpo_rows)

    forks: List[Dict[str, Any]] = []
    if args.out_forks:
        forks = fork_fault_states_mcts_lite(
            groups,
            seed_base=args.seed_base,
            max_forks_per_group=args.max_forks_per_group,
            max_total_forks=args.max_total_forks,
            branch_count=args.branch_count,
        )
        _write_jsonl(args.out_forks, forks)
        report["fault_forks_emitted"] = len(forks)
        report["fork_seed_range"] = [
            min((f["seed"] for f in forks), default=0),
            max((f["seed"] for f in forks), default=0),
        ]

    if args.out_report:
        args.out_report.parent.mkdir(parents=True, exist_ok=True)
        args.out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
