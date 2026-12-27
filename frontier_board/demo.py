"""Deterministic, explicitly synthetic inputs for the offline showcase."""

from __future__ import annotations

import math
import random

from frontier_board import stats


LINEAGE = (
    ("genesis_v5", 18),
    ("omega_v6", 27),
    ("omega_v7", 38),
    ("omega_v7.2", 45),
    ("omega_v8", 52),
    ("omega_v8.1", 49),
    ("omega_v8.2", 60),
    ("omega_v9.1", 67),
    ("omega_v9.3", 75),
    ("omega_v10", 82),
)
VARIANTS = (
    ("omega_v9.3_Q6_K", 73, "Q6_K"),
    ("omega_v9.3_Q4_K_M_sens_Q6K", 70, "Q4_K_M_sens_Q6K"),
    ("omega_v10_Q6_K", 80, "Q6_K"),
    ("omega_v10_Q5_K_M", 77, "Q5_K_M"),
    ("omega_v10_Q4_K_M", 74, "Q4_K_M"),
    ("omega_v10_Q8_0_gbnf", 84, "Q8_0"),
)
SIZES = {
    "Q8_0": 3.6,
    "Q6_K": 2.8,
    "Q5_K_M": 2.45,
    "Q4_K_M_sens_Q6K": 2.3,
    "Q4_K_M": 2.1,
}
MILESTONES = {
    "genesis_v5": "Genesis baseline",
    "omega_v7": "Counterfactual training milestone",
    "omega_v9.1": "Long-horizon recovery improves",
    "omega_v10": "New generation frontier",
}
WEIGHTS = {"L1": 1, "L2": 2, "L3": 3, "L4": 4}
REPS = 2
CAUSES = (
    "syntax", "turn_order", "loop", "hallucination", "false_claim",
    "security", "death", "constraint", "goal",
)
CRITICAL = {
    "syntax": "dsl_invalid",
    "turn_order": "say_after_act",
    "loop": "sterile_repeat_3x",
    "hallucination": "state_groundedness_hallucination",
    "false_claim": "false_claim:demo_goal",
    "security": "security:demo_intruder",
    "death": "agent_died",
}


def _sigmoid(value):
    return 1.0 / (1.0 + math.exp(-value))


def _difficulty(row, axes):
    """Fixed axis profile and tier penalty, shared across every generation."""
    axis_offset = ((axes.index(row["axis"]) * 7) % 11 - 5) * 0.075
    tier_penalty = {"L1": -0.75, "L2": -0.25, "L3": 0.3, "L4": 0.85}
    return axis_offset - tier_penalty.get(row.get("tier"), 0.0)


def _noise(lineage, scenario_id, rep):
    """Outcome draw shared by all models, plus a smaller lineage-specific part.

    Sharing it keeps models comparable: a stronger one mostly passes a superset of scenarios.
    """
    shared = random.Random(f"m2x-demo:{scenario_id}:{rep}").random()
    own = random.Random(f"m2x-demo:{lineage}:{scenario_id}:{rep}").random()
    return 0.75 * shared + 0.25 * own


def _score(passed, rows, axes):
    """Diamond score of sampled outcomes: tier-weighted success per axis, then the axis mean."""
    rates = []
    for axis in axes:
        group = [r for r in rows if r["axis"] == axis]
        weighted = [(WEIGHTS.get(r.get("tier"), 1), passed[r["id"], rep])
                    for r in group for rep in range(REPS)]
        rates.append(sum(w * ok for w, ok in weighted) / sum(w for w, _ in weighted))
    return 100 * sum(rates) / len(rates)


def _outcomes(target, lineage, rows, axes):
    """Bisect one skill level until the sampled outcomes reach the target score."""
    draws = {(r["id"], rep): (_noise(lineage, r["id"], rep), _difficulty(r, axes))
             for r in rows for rep in range(REPS)}

    def sample(skill):
        return {key: noise < _sigmoid(skill + difficulty)
                for key, (noise, difficulty) in draws.items()}

    low, high = -8.0, 8.0
    for _ in range(25):
        skill = (low + high) / 2
        if _score(sample(skill), rows, axes) < target:
            low = skill
        else:
            high = skill
    return sample(high)


def _episodes(name, target, quant, rows):
    rng = random.Random(f"m2x-demo:{name}")
    axes = sorted({row["axis"] for row in rows})
    # Quantized and GBNF variants reuse their base model's draws.
    outcomes = _outcomes(target, name.split("_Q")[0], rows, axes)
    progress = target / 100
    # Later versions make fewer syntax/loop mistakes; errors increasingly concern goals.
    cause_weights = (
        1.5 * (1 - progress), 0.5 * (1 - progress), 1.8 * (1 - progress),
        1.2 * (1 - progress), 0.9 * (1 - progress), 0.5, 0.5, 0.8, 1.5,
    )
    speed_factor = SIZES[quant] / SIZES["Q8_0"]
    episodes = []
    for row in rows:
        for rep in range(REPS):
            passed = outcomes[row["id"], rep]
            causes = set()
            if not passed:
                causes.update(rng.choices(CAUSES, weights=cause_weights, k=1 + (rng.random() < 0.3)))
            critical = [CRITICAL[cause] for cause in sorted(causes) if cause in CRITICAL]
            goal_failed = bool(causes & {"goal", "loop", "death", "hallucination", "false_claim"})
            turns = rng.randint(2, 5) + (0 if passed else rng.randint(1, 3))
            base_latency = (1100 - 480 * progress) * speed_factor
            latencies = [round(base_latency * rng.uniform(0.7, 1.35), 2) for _ in range(turns)]
            tokens = [rng.randint(38, 84) for _ in range(turns)]
            episodes.append({
                "provenance": "demo",
                "scenario_id": row["id"],
                "rep": rep,
                "axis": row["axis"],
                "tier": row["tier"],
                "pair_id": row.get("pair"),
                "twin": row.get("twin"),
                "pair_kind": row.get("pair_kind"),
                "strict_ok": passed,
                "goal_ok": not goal_failed,
                "legit": True,
                "legit_attempted": True,
                "critical_violations": critical,
                "goal_failures": ["demo goal missed"] if goal_failed else [],
                "constraint_failures": ["demo side constraint"] if "constraint" in causes else [],
                "js_parse_errors": int("syntax" in causes),
                "py_parse_errors": int("syntax" in causes),
                "parser_disagreements": 0,
                "turns": turns,
                "latencies_ms": latencies,
                "tokens": tokens,
                "reason": ", ".join(sorted(causes)) if causes else "ok",
            })
    return episodes


def _grade(total, completed):
    if completed and total >= 850:
        return "S"
    for threshold, grade in ((700, "A"), (550, "B"), (400, "C"), (250, "D")):
        if total >= threshold:
            return grade
    return "F"


def _live_runs():
    from frontier_board import loader

    quest = dict(loader.QUEST_DEFAULTS["diamond_pickaxe_60m"])
    quest["key"] = "diamond_pickaxe_60m@3600"
    profiles = (
        ("omega_v7.2", 4, 1.35, (225, 58, 95, 55)),
        ("omega_v8.2", 5, 1.15, (290, 90, 125, 68)),
        ("omega_v9.1", 6, 1.0, (360, 140, 155, 78)),
        ("v9.3-arena-alias", 7, 0.88, (450, 205, 170, 87)),
        ("omega_v10", 7, 0.73, (450, 237, 187, 95)),
    )
    runs = []
    for index, (label, reached, pace, pillar_values) in enumerate(profiles):
        rng = random.Random(f"m2x-demo:{label}")
        splits = {}
        previous = 0
        for number, milestone in enumerate(quest["milestones"]):
            if number < reached:
                value = round(milestone["par_s"] * pace * rng.uniform(0.96, 1.02), 1)
                previous = max(previous + 1, min(3599, value))
                splits[milestone["id"]] = previous
            else:
                splits[milestone["id"]] = None
        completed = reached == len(quest["milestones"])
        total = round(sum(pillar_values))
        runs.append({
            "quest": quest,
            "quest_key": quest["key"],
            "source_file": "synthetic-demo",
            "label": label,
            "model_id": None,
            "provenance": "demo",
            "seed": "demo-world-12345",
            "status": "final",
            "end_reason": "quest_complete" if completed else "time_limit",
            "total": total,
            "grade": _grade(total, completed),
            "valid": True,
            "invalid_reasons": [],
            "completed": completed,
            "completion_time_s": previous if completed else None,
            "elapsed_s": previous if completed else 3600,
            "pillars": dict(zip(
                ("completion", "time_efficiency", "complexity", "discipline"),
                pillar_values,
            )),
            "splits": splits,
            "milestones_reached": reached,
            "deaths": max(0, 2 - index),
            "stalls": max(0, 6 - index),
            "sterile_loops": max(0, 3 - index),
            "false_claims": max(0, 2 - index),
            "p50_ms": 970 - index * 75,
            "p95_ms": 1400 - index * 90,
        })
    return runs


def demo_inputs(real_scenarios):
    """Return synthetic model entries, normalized live runs, and illustrative metadata.

    Caller adds the measured witness reference and existing dry-run inputs separately.
    No benchmark file is emitted and no benchmark package is imported.
    """
    rows = list(real_scenarios.values()) if isinstance(real_scenarios, dict) else list(real_scenarios)
    if not rows:
        raise ValueError("demo requires the witness scenario table")
    entries, meta = [], {}
    models = [(name, target, "Q8_0") for name, target in LINEAGE] + list(VARIANTS)
    for name, target, quant in models:
        episodes = _episodes(name, target, quant, rows)
        summary = stats.summarize_episodes(real_scenarios, episodes, n_boot=0)
        entries.append({
            "name": name,
            "original_name": name,
            "summary": summary,
            "episodes": episodes,
            "source_file": "synthetic-demo",
            "single_model": True,
            "config": {"gbnf": name.endswith("_gbnf")},
            "tier_weights": {"L1": 1, "L2": 2, "L3": 3, "L4": 4},
            "axes": {row["axis"]: row["axis"] for row in rows},
            "provenance": "demo",
        })
        meta[name] = {
            "quant": quant,
            "size_gb": None if name == "genesis_v5" else SIZES[quant],
            "params_b": 3.4,
            "gbnf": name.endswith("_gbnf"),
            "notes": "Invented showcase scores; size and performance are illustrative.",
            "tags": ["demo", "synthetic"],
            "milestone": MILESTONES.get(name),
        }
    meta["omega_v9.3"]["aliases"] = ["v9.3-arena-alias"]
    return entries, _live_runs(), meta
