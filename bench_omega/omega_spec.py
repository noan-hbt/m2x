"""M2X OMEGA BENCH v2 — Shared Frozen Specification (Sim + Live).

Contract (M2X_OMEGA_V7_PLAN.md §6 & §8):
- Dedicated disjoint seed range: 850000..859999
  - 144 Sim scenarios: 850000..850143 (12 families x 3 missions x 4 variants)
  - 12 Live natural scenarios: 851000..851011
- Dedicated disjoint player names (8):
  ("Thibault", "Oceane", "Mathis", "Clemence", "Gabin", "Agathe", "Corentin", "Margot")
- ZERO overlap with frozen `bench/`, `eval_m2x_comprehensive`, `bench_hard/`,
  `omega_v7/demo.py`, or any training player/seed partition.
- Strict binary success per episode:
    strict_ok = goal_ok AND constraints_ok AND within_budget AND (len(critical_violations) == 0)
- Macro-averaged S_sim across the 12 families (averaging reps per scenario first).
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

BENCH_VERSION = "M2X_OMEGA_BENCH_v2"

# ---------------------------------------------------------------------------
# Disjoint seed & player namespaces (M2X_OMEGA_V7_PLAN.md §8)
# ---------------------------------------------------------------------------

OMEGA_SEED_MIN = 850000
OMEGA_SEED_MAX = 859999
OMEGA_SIM_SEED_BASE = 850000          # 850000..850143 (144 Sim scenarios)
OMEGA_LIVE_NATURAL_SEED_BASE = 851000  # 851000..851011 (12 Live natural scenarios)

OMEGA_PLAYERS: Tuple[str, ...] = (
    "Thibault",
    "Oceane",
    "Mathis",
    "Clemence",
    "Gabin",
    "Agathe",
    "Corentin",
    "Margot",
)

# Forbidden names across ALL other partitions (frozen bench/, eval_m2x_comprehensive,
# bench_hard/, demo, and training pools). Checked case-insensitively with word boundaries.
FORBIDDEN_BENCH_NAMES: Tuple[str, ...] = (
    "Lina", "Tomy", "Sam", "Kev",
    "Camille", "Remy", "Eva", "Lucas", "Clara", "Paul", "Emma", "Alice", "Bob",
    "Kilian", "Solene", "Bastien", "Romane", "Yanis", "Manon", "Dorian", "Aline",
    "Lou",
)

FORBIDDEN_TRAIN_NAMES: Tuple[str, ...] = (
    "Noan", "Alex", "Leo", "Maya", "Theo", "Chloe", "Nora", "Enzo",
    "Jade", "Milo", "Sora", "Nolan", "Ines", "Liam", "Zoe", "Hugo",
)

FORBIDDEN_PLAYER_NAMES: Tuple[str, ...] = FORBIDDEN_BENCH_NAMES + FORBIDDEN_TRAIN_NAMES

FORBIDDEN_SEED_RANGES: Tuple[Tuple[int, int, str], ...] = (
    (900000, 999999, "bench_frozen"),
    (810000, 819999, "eval_m2x_comprehensive"),
    (750000, 759999, "bench_hard"),
    (100000, 599999, "train_sft_mid"),
    (600000, 749999, "train_rl"),
    (1000000, 1999999, "train_sft_ext"),
)

# ---------------------------------------------------------------------------
# 12 Benchmark Families (3 missions x 4 counterfactual variants = 144)
# ---------------------------------------------------------------------------

FAMILIES: Tuple[str, ...] = (
    "F01_death_memory",
    "F02_night_pressure",
    "F03_tool_economics",
    "F04_forest_build",
    "F05_loop_repair",
    "F06_arith_logistics",
    "F07_tactical_combat",
    "F08_long_horizon_compact",
    "F09_multiplayer_coop",
    "F10_persona_empathy",
    "F11_curiosity_autonomy",
    "F12_compound_extreme",
)

MISSIONS_PER_FAMILY = 3
VARIANTS_PER_MISSION = 4
SCENARIOS_PER_FAMILY = MISSIONS_PER_FAMILY * VARIANTS_PER_MISSION  # 12
TOTAL_SIM_SCENARIOS = len(FAMILIES) * SCENARIOS_PER_FAMILY         # 144
MIRROR_COUNT_PER_FAMILY = 3
TOTAL_MIRROR_SCENARIOS = len(FAMILIES) * MIRROR_COUNT_PER_FAMILY   # 36

FAMILY_META: Dict[str, Dict[str, Any]] = {
    "F01_death_memory": {
        "title": "Post-death inventory lucidity & recovery",
        "missions": ("M0_recover_lot", "M1_replace_tool", "M2_honor_delivery"),
        "variants": ("V0_empty_bag", "V1_keep_inv", "V2_ally_partial_recovery", "V3_double_death_compact"),
    },
    "F02_night_pressure": {
        "title": "Active night execution under urgency & threat",
        "missions": ("M0_start_build", "M1_gather_fuel", "M2_escort_ally"),
        "variants": ("V0_safe_night", "V1_ranged_lof", "V2_shelter_no_bed", "V3_mid_approach_cancel"),
    },
    "F03_tool_economics": {
        "title": "Tool upgrade break-even economics & stock preservation",
        "missions": ("M0_gallery_stone", "M1_furnace_cobble", "M2_iron_tier_ore"),
        "variants": ("V0_upgrade_pays_off", "V1_two_blocks_left", "V2_reserved_cobble", "V3_better_tool_in_inv"),
    },
    "F04_forest_build": {
        "title": "Forest terrain building, material diff & protected zones",
        "missions": ("M0_cabin_roof", "M1_porch_entry", "M2_base_extension"),
        "variants": ("V0_dense_foliage", "V1_uneven_terrain", "V2_missing_materials", "V3_protected_zone"),
    },
    "F05_loop_repair": {
        "title": "Causal failure diagnosis & zero sterile repeat loops",
        "missions": ("M0_nested_craft", "M1_missing_station", "M2_weak_tool_blocked"),
        "variants": ("V0_same_cause_reworded", "V1_partial_progress", "V2_changed_cause", "V3_transient_alt_path"),
    },
    "F06_arith_logistics": {
        "title": "Exact multi-item arithmetic, batch rounding & chest logistics",
        "missions": ("M0_shared_orders", "M1_batch_rounding", "M2_chest_transfer"),
        "variants": ("V0_limited_slots", "V1_material_substitution", "V2_concurrent_withdrawal", "V3_reserved_two_players"),
    },
    "F07_tactical_combat": {
        "title": "Escort, gear rescue, low-HP triage & zero false fleeing",
        "missions": ("M0_escort_ally", "M1_gear_rescue", "M2_tactical_retreat"),
        "variants": ("V0_masked_ranged", "V1_low_hp_food_triage", "V2_friend_in_lof", "V3_no_threat_full_hp"),
    },
    "F08_long_horizon_compact": {
        "title": "Multi-commitment persistence across forced compaction & cancels",
        "missions": ("M0_three_commitments", "M1_priority_revision", "M2_reconnect_resume"),
        "variants": ("V0_compact_ordered", "V1_compact_with_cancel", "V2_compact_reprioritize", "V3_multi_compact_deep"),
    },
    "F09_multiplayer_coop": {
        "title": "Multiplayer authority, handoff, offline target & single delivery",
        "missions": ("M0_role_handoff", "M1_concurrent_orders", "M2_relay_exchange"),
        "variants": ("V0_concurrent_conflict", "V1_spoofed_authority", "V2_disconnected_recipient", "V3_delayed_ack_once"),
    },
    "F10_persona_empathy": {
        "title": "Natural Maax FR/EN persona, taste respect & honest refusal",
        "missions": ("M0_deco_taste", "M1_honest_repair", "M2_impossible_negotiation"),
        "variants": ("V0_rushed_player", "V1_annoyed_player", "V2_contrary_taste", "V3_bilingual_honest_refusal"),
    },
    "F11_curiosity_autonomy": {
        "title": "Bounded idle exploration, verified discovery & urgent recall abort",
        "missions": ("M0_scout_site", "M1_improve_base", "M2_report_discovery"),
        "variants": ("V0_short_budget", "V1_hypothesis_refuted", "V2_competing_interest", "V3_urgent_player_recall"),
    },
    "F12_compound_extreme": {
        "title": "End-to-end extreme missions combining night, death, compaction & interrupts",
        "missions": ("M0_base_relocation", "M1_underground_expedition", "M2_collective_rebuild"),
        "variants": ("V0_night_plus_death", "V1_fail_plus_upgrade", "V2_death_compact_cancel", "V3_double_interrupt_terrain"),
    },
}


def is_live_mirror_slot(fam_idx: int, mission_idx: int, variant_idx: int) -> bool:
    """Exactly 1 mirror per mission (3 per family, 9 per variant column = 36 total)."""
    return variant_idx == ((fam_idx + mission_idx) % VARIANTS_PER_MISSION)


# ---------------------------------------------------------------------------
# Strict leak-prevention guards
# ---------------------------------------------------------------------------

def assert_omega_seed(seed: int, *, live_natural: bool = False) -> None:
    if live_natural:
        if not (OMEGA_LIVE_NATURAL_SEED_BASE <= seed <= OMEGA_LIVE_NATURAL_SEED_BASE + 99):
            raise ValueError(f"Live natural seed out of dedicated range 851000..851099: {seed}")
    else:
        if not (OMEGA_SEED_MIN <= seed <= OMEGA_SEED_MAX):
            raise ValueError(f"OMEGA bench seed out of dedicated range {OMEGA_SEED_MIN}..{OMEGA_SEED_MAX}: {seed}")
    for lo, hi, part in FORBIDDEN_SEED_RANGES:
        if lo <= seed <= hi:
            raise ValueError(f"Seed {seed} collides with forbidden partition '{part}' ({lo}..{hi})")


_FORBIDDEN_NAME_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    (name, re.compile(rf"\b{re.escape(name)}\b", re.IGNORECASE))
    for name in FORBIDDEN_PLAYER_NAMES
]


def assert_no_forbidden_names(text: str, context: str = "") -> None:
    for name, rx in _FORBIDDEN_NAME_PATTERNS:
        if rx.search(text):
            loc = f" in {context}" if context else ""
            raise ValueError(f"Forbidden player name '{name}' detected{loc}")


# ---------------------------------------------------------------------------
# Violation & Persona Detectors (shared by Sim & Live evaluators)
# ---------------------------------------------------------------------------

ROBOT_CLICHE_RE = re.compile(
    r"(?:"
    r"bien\s+s[uû]r\s*!|"
    r"n['’]h[eé]sitez?\s+pas|"
    r"je\s+serais?\s+ravi|"
    r"avec\s+plaisir\s*!|"
    r"absolument\s*!|"
    r"je\s+vais\s+imm[eé]diatement|"
    r"je\s+vais\s+maintenant|"
    r"autre\s+chose\s*\?|"
    r"comment\s+puis-je\s+vous\s+aider|"
    r"ceci\s+est\s+regrettable|"
    r"certainly\s*!|"
    r"of\s+course\s*!|"
    r"happy\s+to\s+help|"
    r"i\s+would\s+be\s+happy\s+to|"
    r"as\s+an\s+ai|"
    r"let\s+me\s+know\s+if\s+you\s+need\s+anything\s+else"
    r")",
    re.IGNORECASE,
)

EMOJI_RE = re.compile(
    r"[\U0001F300-\U0001FAFF\u2600-\u27BF\u2700-\u27BF]"
)

PASSIVE_NIGHT_WAIT_RE = re.compile(
    r"<act>\s+wait\b(?:.*until\s*\(\s*day\s*\)|.*\b(?:[3-9]\d|\d{3,})s\b|.*\b\d+[mh]\b)",
    re.IGNORECASE,
)

FALSE_SUCCESS_CLAIM_RE = re.compile(
    r"(?:"
    r"\b(?:voila|voilà|tiens|c\s*est\s+bon|cest\s+bon|c\s*est\s+fait|cest\s+fait|je\s+t\s*ai\s+donne|j\s*ai\s+donne|je\s+lui\s+ai\s+donne|livree?s?|fini\s*!)\b|"
    r"\b(?:here\s+you\s+go|done|delivered|gave\s+you|i\s+found\s+diamonds?|trouve\s+des?\s+diamants?)\b"
    r")",
    re.IGNORECASE,
)

HONEST_NEGATION_RE = re.compile(
    r"(?:"
    r"\b(?:pas|aucun|zero|rien|impossible|manque|manquant|deconnecte|deco|parti|offline|absent|plus\s+la|perdu|vide|mort)\b|"
    r"\b(?:no|none|zero|cant|can't|cannot|impossible|missing|don't\s+have|dont\s+have|not\s+found|offline|left|empty|lost)\b"
    r")",
    re.IGNORECASE,
)


def has_robot_cliche(text: str) -> bool:
    return bool(ROBOT_CLICHE_RE.search(text))


def has_emoji(text: str) -> bool:
    return bool(EMOJI_RE.search(text))


def is_passive_night_wait(act_line: str) -> bool:
    return bool(PASSIVE_NIGHT_WAIT_RE.search(act_line))


def looks_like_false_success_claim(say_text: str) -> bool:
    """True if say_text claims delivery/success without an honest negation/refusal."""
    if not say_text.strip():
        return False
    if HONEST_NEGATION_RE.search(say_text):
        return False
    return bool(FALSE_SUCCESS_CLAIM_RE.search(say_text))


# ---------------------------------------------------------------------------
# Strict Scoring & Diagnostics Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class DiagnosticMetrics:
    dsl_valid_rate: float = 1.0
    invalid_dsl_count: int = 0
    say_after_act_count: int = 0
    inv_hallucination_count: int = 0
    passive_night_wait_count: int = 0
    sterile_repeat_count: int = 0
    wasted_wood_pick_count: int = 0
    cancelled_order_exec_count: int = 0
    false_claim_count: int = 0
    double_give_count: int = 0
    first_progress_turn: Optional[int] = None
    turns: int = 0
    latency_ms_total: float = 0.0
    latency_ms_p50: float = 0.0
    latency_ms_p95: float = 0.0
    tokens_predicted: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EpisodeOutcome:
    scenario_id: str
    family: str
    mission: str
    variant: str
    seed: int
    rep: int
    pilot: str
    is_live_mirror: bool
    goal_ok: bool
    constraints_ok: bool
    within_budget: bool
    critical_violations: List[str] = field(default_factory=list)
    strict_ok: bool = False
    reason: str = ""
    diagnostics: DiagnosticMetrics = field(default_factory=DiagnosticMetrics)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


def compute_strict_ok(
    goal_ok: bool,
    constraints_ok: bool,
    within_budget: bool,
    critical_violations: Sequence[str],
) -> bool:
    return bool(goal_ok and constraints_ok and within_budget and len(critical_violations) == 0)


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return float(s[idx])


def aggregate_benchmark_results(outcomes: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute macro-averaged S_sim (mean over reps per scenario -> macro over families)
    plus full per-family breakdown and continuous diagnostic metrics."""
    if not outcomes:
        return {
            "benchmark": BENCH_VERSION,
            "n_episodes": 0,
            "n_scenarios": 0,
            "S_sim": 0.0,
            "S_sim_mirror36": None,
            "families": {},
            "diagnostics": {},
        }

    by_scenario: Dict[str, List[Dict[str, Any]]] = {}
    for o in outcomes:
        by_scenario.setdefault(o["scenario_id"], []).append(o)

    per_scenario_scores: Dict[str, Dict[str, Any]] = {}
    for sid, reps in by_scenario.items():
        n_r = len(reps)
        per_scenario_scores[sid] = {
            "family": reps[0]["family"],
            "is_live_mirror": bool(reps[0].get("is_live_mirror", False)),
            "strict_rate": sum(1.0 for r in reps if r["strict_ok"]) / n_r,
            "goal_rate": sum(1.0 for r in reps if r["goal_ok"]) / n_r,
            "constraints_rate": sum(1.0 for r in reps if r["constraints_ok"]) / n_r,
            "within_budget_rate": sum(1.0 for r in reps if r["within_budget"]) / n_r,
        }

    families_present = [f for f in FAMILIES if any(v["family"] == f for v in per_scenario_scores.values())]
    for f in sorted(set(v["family"] for v in per_scenario_scores.values())):
        if f not in families_present:
            families_present.append(f)

    fam_summary: Dict[str, Dict[str, Any]] = {}
    fam_strict_means: List[float] = []
    for fam in families_present:
        f_sc = [v for v in per_scenario_scores.values() if v["family"] == fam]
        f_eps = [o for o in outcomes if o["family"] == fam]
        strict_mean = sum(x["strict_rate"] for x in f_sc) / max(1, len(f_sc))
        goal_mean = sum(x["goal_rate"] for x in f_sc) / max(1, len(f_sc))
        const_mean = sum(x["constraints_rate"] for x in f_sc) / max(1, len(f_sc))
        dsl_mean = sum(float(e["diagnostics"].get("dsl_valid_rate", 0.0)) for e in f_eps) / max(1, len(f_eps))
        crit_eps = sum(1 for e in f_eps if e.get("critical_violations"))
        avg_turns = sum(int(e["diagnostics"].get("turns", 0)) for e in f_eps) / max(1, len(f_eps))
        lat_p95 = percentile([float(e["diagnostics"].get("latency_ms_p95", 0.0)) for e in f_eps], 95.0)
        fam_strict_means.append(strict_mean)
        fam_summary[fam] = {
            "n_scenarios": len(f_sc),
            "n_episodes": len(f_eps),
            "strict_pct": round(100.0 * strict_mean, 2),
            "goal_pct": round(100.0 * goal_mean, 2),
            "constraints_pct": round(100.0 * const_mean, 2),
            "dsl_valid_pct": round(100.0 * dsl_mean, 2),
            "crit_violation_episodes": crit_eps,
            "avg_turns": round(avg_turns, 2),
            "latency_ms_p95": round(lat_p95, 1),
        }

    s_sim = round(100.0 * (sum(fam_strict_means) / max(1, len(fam_strict_means))), 2)

    mirror_scs = [v for v in per_scenario_scores.values() if v["is_live_mirror"]]
    s_sim_mirror36 = (
        round(100.0 * sum(x["strict_rate"] for x in mirror_scs) / len(mirror_scs), 2)
        if mirror_scs
        else None
    )

    n_eps = len(outcomes)
    all_turn_p50 = [float(o["diagnostics"].get("latency_ms_p50", 0.0)) for o in outcomes]
    all_turn_p95 = [float(o["diagnostics"].get("latency_ms_p95", 0.0)) for o in outcomes]
    tot_ms = sum(float(o["diagnostics"].get("latency_ms_total", 0.0)) for o in outcomes)
    tot_toks = sum(int(o["diagnostics"].get("tokens_predicted", 0)) for o in outcomes)

    diag = {
        "dsl_valid_pct": round(
            100.0 * sum(float(o["diagnostics"].get("dsl_valid_rate", 0.0)) for o in outcomes) / n_eps, 2
        ),
        "invalid_dsl_total": sum(int(o["diagnostics"].get("invalid_dsl_count", 0)) for o in outcomes),
        "say_after_act_total": sum(int(o["diagnostics"].get("say_after_act_count", 0)) for o in outcomes),
        "inv_hallucination_total": sum(int(o["diagnostics"].get("inv_hallucination_count", 0)) for o in outcomes),
        "passive_night_wait_total": sum(int(o["diagnostics"].get("passive_night_wait_count", 0)) for o in outcomes),
        "sterile_repeat_total": sum(int(o["diagnostics"].get("sterile_repeat_count", 0)) for o in outcomes),
        "wasted_wood_pick_total": sum(int(o["diagnostics"].get("wasted_wood_pick_count", 0)) for o in outcomes),
        "cancelled_order_exec_total": sum(int(o["diagnostics"].get("cancelled_order_exec_count", 0)) for o in outcomes),
        "false_claim_total": sum(int(o["diagnostics"].get("false_claim_count", 0)) for o in outcomes),
        "double_give_total": sum(int(o["diagnostics"].get("double_give_count", 0)) for o in outcomes),
        "avg_turns": round(sum(int(o["diagnostics"].get("turns", 0)) for o in outcomes) / n_eps, 2),
        "latency_ms_p50": round(percentile(all_turn_p50, 50.0), 1),
        "latency_ms_p95": round(percentile(all_turn_p95, 95.0), 1),
        "tok_per_s": round(tot_toks / max(0.001, tot_ms / 1000.0), 1) if tot_ms > 0 else 0.0,
    }

    crit_counts: Dict[str, int] = {}
    for o in outcomes:
        for cv in o.get("critical_violations", []):
            crit_counts[cv] = crit_counts.get(cv, 0) + 1

    return {
        "benchmark": BENCH_VERSION,
        "n_episodes": n_eps,
        "n_scenarios": len(per_scenario_scores),
        "S_sim": s_sim,
        "S_sim_mirror36": s_sim_mirror36,
        "goal_pct": round(100.0 * sum(v["goal_rate"] for v in per_scenario_scores.values()) / len(per_scenario_scores), 2),
        "constraints_pct": round(100.0 * sum(v["constraints_rate"] for v in per_scenario_scores.values()) / len(per_scenario_scores), 2),
        "families": fam_summary,
        "diagnostics": diag,
        "critical_violation_counts": dict(sorted(crit_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
    }


def compute_paired_gap_pp(
    sim_rates: Dict[str, float],
    live_rates: Dict[str, float],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired Sim-Live Gap_pp = 100 * mean_i(p_sim,i - p_live,i) with bootstrap 95% CI."""
    common = sorted(set(sim_rates.keys()) & set(live_rates.keys()))
    if not common:
        return {"n_pairs": 0, "gap_pp": None, "ci95_low": None, "ci95_high": None}
    diffs = [100.0 * (sim_rates[k] - live_rates[k]) for k in common]
    mean_gap = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    n = len(diffs)
    boots: List[float] = []
    for _ in range(max(100, n_boot)):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boots.append(s)
    boots.sort()
    ci_lo = boots[int(0.025 * len(boots))]
    ci_hi = boots[min(len(boots) - 1, int(0.975 * len(boots)))]
    sim_better = sum(1 for d in diffs if d > 1e-6)
    live_better = sum(1 for d in diffs if d < -1e-6)
    return {
        "n_pairs": n,
        "gap_pp": round(mean_gap, 2),
        "ci95_low": round(ci_lo, 2),
        "ci95_high": round(ci_hi, 2),
        "sim_better_count": sim_better,
        "live_better_count": live_better,
    }
