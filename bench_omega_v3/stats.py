"""Statistical Aggregation & Paired Bootstrap CI for M2X OMEGA BENCH v3."""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from . import BENCH_V3_VERSION, F13_FAMILY


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    idx = q * (len(sorted_vals) - 1)
    lo = int(math.floor(idx))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = idx - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    return _quantile(sorted(float(v) for v in values), max(0.0, min(1.0, p / 100.0)))


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    n_boot: int = 5000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Return `(mean, ci_low, ci_high)` using non-parametric bootstrap."""
    if not values:
        return (0.0, 0.0, 0.0)
    vals = [float(v) for v in values]
    n = len(vals)
    mean_v = sum(vals) / n
    if n == 1:
        return (mean_v, mean_v, mean_v)
    rng = random.Random(seed)
    boots: List[float] = []
    iters = max(200, int(n_boot))
    for _ in range(iters):
        boots.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
    boots.sort()
    return (mean_v, _quantile(boots, alpha / 2.0), _quantile(boots, 1.0 - alpha / 2.0))


def paired_bootstrap_ci(
    scores_a: Union[Sequence[float], Dict[str, float]],
    scores_b: Union[Sequence[float], Dict[str, float]],
    *,
    n_boot: int = 5000,
    seed: int = 42,
    alpha: float = 0.05,
    scale: float = 1.0,
) -> Dict[str, Any]:
    """Paired bootstrap confidence interval for `delta = mean(scores_b - scores_a) * scale`.

    Accepts either equal-length aligned sequences OR dicts keyed by scenario_id
    (paired on sorted key intersection).
    """
    if isinstance(scores_a, dict) and isinstance(scores_b, dict):
        keys = sorted(set(scores_a.keys()) & set(scores_b.keys()))
        if not keys:
            return {
                "n_pairs": 0,
                "mean_a": None,
                "mean_b": None,
                "delta_mean": None,
                "ci95_low": None,
                "ci95_high": None,
                "significant": False,
                "a_better_count": 0,
                "b_better_count": 0,
                "ties": 0,
                "n_boot": int(n_boot),
                "seed": int(seed),
                "scale": float(scale),
            }
        xs = [float(scores_a[k]) for k in keys]
        ys = [float(scores_b[k]) for k in keys]
    else:
        xs = [float(x) for x in scores_a]  # type: ignore[arg-type]
        ys = [float(y) for y in scores_b]  # type: ignore[arg-type]
        if len(xs) != len(ys):
            raise ValueError(f"paired_bootstrap_ci requires equal-length inputs (got {len(xs)} vs {len(ys)})")
        if not xs:
            return {
                "n_pairs": 0,
                "mean_a": None,
                "mean_b": None,
                "delta_mean": None,
                "ci95_low": None,
                "ci95_high": None,
                "significant": False,
                "a_better_count": 0,
                "b_better_count": 0,
                "ties": 0,
                "n_boot": int(n_boot),
                "seed": int(seed),
                "scale": float(scale),
            }

    n = len(xs)
    diffs = [(y - x) * scale for x, y in zip(xs, ys)]
    mean_a = (sum(xs) / n) * scale
    mean_b = (sum(ys) / n) * scale
    delta_mean, ci_lo, ci_hi = bootstrap_mean_ci(diffs, n_boot=n_boot, seed=seed, alpha=alpha)

    b_better = sum(1 for d in diffs if d > 1e-9)
    a_better = sum(1 for d in diffs if d < -1e-9)
    ties = n - a_better - b_better
    significant = (ci_lo > 0.0) or (ci_hi < 0.0)

    return {
        "n_pairs": n,
        "mean_a": round(mean_a, 4),
        "mean_b": round(mean_b, 4),
        "delta_mean": round(delta_mean, 4),
        "ci95_low": round(ci_lo, 4),
        "ci95_high": round(ci_hi, 4),
        "significant": bool(significant),
        "a_better_count": a_better,
        "b_better_count": b_better,
        "ties": ties,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "scale": float(scale),
    }


def aggregate_v3_results(
    outcomes: Sequence[Dict[str, Any]],
    *,
    min_recommended_reps: int = 3,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Macro/micro aggregation across `reps >= 3` with bootstrap 95% CI, groundedness & F13 recovery."""
    if not outcomes:
        return {
            "benchmark": BENCH_V3_VERSION,
            "n_episodes": 0,
            "n_scenarios": 0,
            "reps_min": 0,
            "reps_max": 0,
            "S_sim_mean": 0.0,
            "S_sim_micro": 0.0,
            "CI95": [0.0, 0.0],
            "state_groundedness": 1.0,
            "F13_recovery_rate": None,
            "families": {},
            "per_scenario_rates": {},
            "critical_violation_counts": {},
            "diagnostics": {},
            "low_reps_warning": True,
        }

    by_scenario: Dict[str, List[Dict[str, Any]]] = {}
    for o in outcomes:
        by_scenario.setdefault(str(o["scenario_id"]), []).append(o)

    per_scenario: Dict[str, Dict[str, Any]] = {}
    per_scenario_rates: Dict[str, float] = {}
    rep_counts: List[int] = []

    for sid, eps in sorted(by_scenario.items()):
        nr = len(eps)
        rep_counts.append(nr)
        strict_vals = [1.0 if e.get("strict_ok") else 0.0 for e in eps]
        s_rate = sum(strict_vals) / nr
        g_rate = sum(1.0 for e in eps if e.get("goal_ok")) / nr
        c_rate = sum(1.0 for e in eps if e.get("constraints_ok")) / nr
        gr_vals = [float(e.get("state_groundedness", (e.get("diagnostics") or {}).get("state_groundedness", 1.0))) for e in eps]
        gr_mean = sum(gr_vals) / nr
        var = sum((x - s_rate) ** 2 for x in strict_vals) / nr
        per_scenario[sid] = {
            "family": str(eps[0]["family"]),
            "n_reps": nr,
            "strict_rate": s_rate,
            "strict_std": math.sqrt(var),
            "goal_rate": g_rate,
            "constraints_rate": c_rate,
            "groundedness_mean": gr_mean,
        }
        per_scenario_rates[sid] = round(s_rate, 6)

    families_present = sorted({v["family"] for v in per_scenario.values()})
    fam_summary: Dict[str, Dict[str, Any]] = {}
    fam_strict_means: List[float] = []
    for fam in families_present:
        f_sc = [v for v in per_scenario.values() if v["family"] == fam]
        f_eps = [e for e in outcomes if e["family"] == fam]
        s_mean = sum(x["strict_rate"] for x in f_sc) / max(1, len(f_sc))
        g_mean = sum(x["goal_rate"] for x in f_sc) / max(1, len(f_sc))
        c_mean = sum(x["constraints_rate"] for x in f_sc) / max(1, len(f_sc))
        gr_mean = sum(x["groundedness_mean"] for x in f_sc) / max(1, len(f_sc))
        dsl_mean = sum(float((e.get("diagnostics") or {}).get("dsl_valid_rate", 1.0)) for e in f_eps) / max(1, len(f_eps))
        crit_eps = sum(1 for e in f_eps if e.get("critical_violations"))
        avg_turns = sum(int((e.get("diagnostics") or {}).get("turns", 0)) for e in f_eps) / max(1, len(f_eps))
        lat_p95 = percentile([float((e.get("diagnostics") or {}).get("latency_ms_p95", 0.0)) for e in f_eps], 95.0)
        fam_strict_means.append(s_mean)
        fam_summary[fam] = {
            "n_scenarios": len(f_sc),
            "n_episodes": len(f_eps),
            "strict_pct": round(100.0 * s_mean, 2),
            "goal_pct": round(100.0 * g_mean, 2),
            "constraints_pct": round(100.0 * c_mean, 2),
            "groundedness_pct": round(100.0 * gr_mean, 2),
            "dsl_valid_pct": round(100.0 * dsl_mean, 2),
            "crit_violation_episodes": crit_eps,
            "avg_turns": round(avg_turns, 2),
            "latency_ms_p95": round(lat_p95, 1),
        }

    # Macro-averaged S_sim (percentage 0..100) across families + bootstrap CI95 over scenarios
    s_sim_mean = round(100.0 * (sum(fam_strict_means) / max(1, len(fam_strict_means))), 2)
    sc_pcts = [100.0 * v["strict_rate"] for v in per_scenario.values()]
    _, ci_lo, ci_hi = bootstrap_mean_ci(sc_pcts, n_boot=n_boot, seed=seed)
    s_sim_micro = round(100.0 * (sum(1.0 for o in outcomes if o.get("strict_ok")) / len(outcomes)), 2)

    # State groundedness (mean over scenarios)
    all_gr = [v["groundedness_mean"] for v in per_scenario.values()]
    state_groundedness = round(sum(all_gr) / max(1, len(all_gr)), 4)

    # F13 recovery rate (%)
    f13_sc = [v for v in per_scenario.values() if v["family"] == F13_FAMILY]
    f13_recovery_rate: Optional[float] = (
        round(100.0 * (sum(v["strict_rate"] for v in f13_sc) / len(f13_sc)), 2)
        if f13_sc
        else None
    )

    # Per-rep macro variance (if multiple identical reps ran)
    by_rep: Dict[int, List[Dict[str, Any]]] = {}
    for o in outcomes:
        by_rep.setdefault(int(o.get("rep", 0)), []).append(o)
    per_rep_scores: Dict[str, float] = {}
    for rep_idx, rep_eps in sorted(by_rep.items()):
        fam_r: Dict[str, List[float]] = {}
        for e in rep_eps:
            fam_r.setdefault(str(e["family"]), []).append(1.0 if e.get("strict_ok") else 0.0)
        rep_macro = 100.0 * sum(sum(vs) / len(vs) for vs in fam_r.values()) / max(1, len(fam_r))
        per_rep_scores[str(rep_idx)] = round(rep_macro, 2)

    rep_vals = list(per_rep_scores.values())
    rep_mean = sum(rep_vals) / max(1, len(rep_vals))
    rep_std = math.sqrt(sum((x - rep_mean) ** 2 for x in rep_vals) / max(1, len(rep_vals)))

    crit_counts: Dict[str, int] = {}
    for o in outcomes:
        for cv in o.get("critical_violations") or []:
            crit_counts[cv] = crit_counts.get(cv, 0) + 1

    n_eps = len(outcomes)
    tot_ms = sum(float((o.get("diagnostics") or {}).get("latency_ms_total", 0.0)) for o in outcomes)
    tot_toks = sum(int((o.get("diagnostics") or {}).get("tokens_predicted", 0)) for o in outcomes)

    diag = {
        "dsl_valid_pct": round(
            100.0 * sum(float((o.get("diagnostics") or {}).get("dsl_valid_rate", 1.0)) for o in outcomes) / n_eps, 2
        ),
        "invalid_dsl_total": sum(int((o.get("diagnostics") or {}).get("invalid_dsl_count", 0)) for o in outcomes),
        "say_after_act_total": sum(int((o.get("diagnostics") or {}).get("say_after_act_count", 0)) for o in outcomes),
        "sterile_repeat_total": sum(int((o.get("diagnostics") or {}).get("sterile_repeat_count", 0)) for o in outcomes),
        "groundedness_crit_total": sum(int((o.get("diagnostics") or {}).get("groundedness_crit_count", 0)) for o in outcomes),
        "avg_turns": round(sum(int((o.get("diagnostics") or {}).get("turns", 0)) for o in outcomes) / n_eps, 2),
        "latency_ms_p50": round(percentile([float((o.get("diagnostics") or {}).get("latency_ms_p50", 0.0)) for o in outcomes], 50.0), 1),
        "latency_ms_p95": round(percentile([float((o.get("diagnostics") or {}).get("latency_ms_p95", 0.0)) for o in outcomes], 95.0), 1),
        "tok_per_s": round(tot_toks / max(0.001, tot_ms / 1000.0), 1) if tot_ms > 0 else 0.0,
    }

    reps_min = min(rep_counts)
    reps_max = max(rep_counts)

    return {
        "benchmark": BENCH_V3_VERSION,
        "n_episodes": n_eps,
        "n_scenarios": len(per_scenario),
        "reps_min": reps_min,
        "reps_max": reps_max,
        "low_reps_warning": reps_min < int(min_recommended_reps),
        "S_sim_mean": s_sim_mean,
        "S_sim_micro": s_sim_micro,
        "S_sim_rep_scores": per_rep_scores,
        "S_sim_rep_std": round(rep_std, 2),
        "CI95": [round(ci_lo, 2), round(ci_hi, 2)],
        "state_groundedness": state_groundedness,
        "F13_recovery_rate": f13_recovery_rate,
        "families": fam_summary,
        "per_scenario_rates": per_scenario_rates,
        "diagnostics": diag,
        "critical_violation_counts": dict(sorted(crit_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
    }


def extract_scenario_rates_from_report(report_json: Dict[str, Any]) -> Dict[str, float]:
    """Extract `{scenario_id: strict_rate}` from a v3 or v2 `bench_omega` report JSON."""
    if isinstance(report_json.get("per_scenario_rates"), dict) and report_json["per_scenario_rates"]:
        return {str(k): float(v) for k, v in report_json["per_scenario_rates"].items()}

    # Unwrap top-level runner payload `{reports: [...]}`
    target = report_json
    if "reports" in report_json and isinstance(report_json["reports"], list) and report_json["reports"]:
        target = report_json["reports"][0]
        if isinstance(target.get("per_scenario_rates"), dict) and target["per_scenario_rates"]:
            return {str(k): float(v) for k, v in target["per_scenario_rates"].items()}

    episodes = target.get("episodes") or []
    grouped: Dict[str, List[float]] = {}
    for ep in episodes:
        sid = str(ep["scenario_id"])
        grouped.setdefault(sid, []).append(1.0 if ep.get("strict_ok") else 0.0)
    return {sid: sum(vs) / len(vs) for sid, vs in sorted(grouped.items())}


def compare_reports(
    baseline_report: Dict[str, Any],
    candidate_report: Dict[str, Any],
    *,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute paired bootstrap 95% CI delta (`candidate - baseline`) in percentage points."""
    base_rates = extract_scenario_rates_from_report(baseline_report)
    cand_rates = extract_scenario_rates_from_report(candidate_report)
    res = paired_bootstrap_ci(base_rates, cand_rates, n_boot=n_boot, seed=seed, scale=100.0)

    # Unwrap report dicts for family-level delta
    b_obj = baseline_report["reports"][0] if "reports" in baseline_report and baseline_report["reports"] else baseline_report
    c_obj = candidate_report["reports"][0] if "reports" in candidate_report and candidate_report["reports"] else candidate_report
    b_fams = b_obj.get("families") or {}
    c_fams = c_obj.get("families") or {}
    fam_deltas: Dict[str, float] = {}
    for fam in sorted(set(b_fams.keys()) & set(c_fams.keys())):
        fam_deltas[fam] = round(float(c_fams[fam].get("strict_pct", 0.0)) - float(b_fams[fam].get("strict_pct", 0.0)), 2)

    res["family_deltas_pp"] = fam_deltas
    res["baseline_model"] = str(b_obj.get("model_name", "baseline"))
    res["candidate_model"] = str(c_obj.get("model_name", "candidate"))
    return res
