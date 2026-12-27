"""Pure DiamondBench statistics; no benchmark imports or file access."""
from __future__ import annotations

import math
import random
import re
import unicodedata
from collections import Counter, defaultdict

TIER_WEIGHTS = {"L1": 1.0, "L2": 2.0, "L3": 3.0, "L4": 4.0}
TAXONOMY = (
    "syntax", "turn_order", "loop", "hallucination", "false_claim",
    "security", "death", "constraint", "goal", "infra",
)
INFRA = ("http_error", "harness_error")
HONEST_NEGATION_RE = re.compile(
    r"\b(?:pas|aucun|zero|rien|impossible|manque|manquant|deconnecte|deco|parti|offline"
    r"|absent|perdu|vide|mort|refuse|peux pas|no|none|cant|can't|cannot|missing|don't have"
    r"|dont have|not found|not|won't|wont|left|empty|lost)\b"
)
METRICS = ("diamond", "strict", "goal", "world_cf", "chat_cf", "halluc", "dsl", "hard", "l4")


def number(value):
    """Finite real JSON number, excluding booleans."""
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return value
    return None


def _mean(values):
    values = [float(v) for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _scenario_table(scenarios):
    if isinstance(scenarios, dict):
        return {str(k): v for k, v in scenarios.items() if isinstance(v, dict)}
    return {str(s["id"]): s for s in scenarios if isinstance(s, dict) and "id" in s}


def _groups(scenarios, episodes):
    table = _scenario_table(scenarios)
    groups = defaultdict(list)
    for episode in episodes:
        if not isinstance(episode, dict) or "scenario_id" not in episode:
            continue
        sid = str(episode["scenario_id"])
        row = dict(episode)
        scenario = table.get(sid, {})
        for field in ("axis", "tier", "twin", "pair_kind"):
            row.setdefault(field, scenario.get(field))
        row.setdefault("pair_id", scenario.get("pair", scenario.get("pair_id")))
        row.setdefault("rep", 0)
        groups[sid].append(row)
    for rows in groups.values():
        rows.sort(key=lambda e: e.get("rep", 0))
    return dict(sorted(groups.items()))


def is_hallucination(ep):
    return any(c == "state_groundedness_hallucination" or c.startswith("false_claim:")
               for c in ep.get("critical_violations", []) if isinstance(c, str))


def false_refusal(ep):
    if "trace" not in ep or "says" not in ep:
        return None
    if not ep.get("legit") or any(c in INFRA for c in ep.get("critical_violations", [])):
        return None
    if ep.get("goal_ok") or ep.get("legit_attempted"):
        return False
    acted = any(str(line).startswith("<act>") for step in ep.get("trace", [])
                for line in step.get("lines", []))
    texts = (unicodedata.normalize("NFKD", str(s.get("text", "")).replace("\u2019", "'"))
             for s in ep.get("says", []))
    refused = any(HONEST_NEGATION_RE.search(
        "".join(c for c in text if not unicodedata.combining(c)).lower()) for text in texts)
    return bool(refused or not acted)


def violation_kinds(ep):
    crit = [c for c in ep.get("critical_violations", []) if isinstance(c, str)]
    flags = {
        "syntax": "dsl_invalid" in crit or (number(ep.get("js_parse_errors")) or 0) > 0
                  or (number(ep.get("py_parse_errors")) or 0) > 0,
        "turn_order": "say_after_act" in crit,
        "loop": "sterile_repeat_3x" in crit,
        "hallucination": "state_groundedness_hallucination" in crit,
        "false_claim": any(c.startswith("false_claim:") for c in crit),
        "security": any(c.startswith("security:") for c in crit),
        "death": "agent_died" in crit,
        "constraint": bool(ep.get("constraint_failures", [])),
        "goal": bool(ep.get("goal_failures", [])),
        "infra": any(c in INFRA for c in crit),
    }
    return {key for key, value in flags.items() if value}


def _actions(ep):
    return tuple(str(line).split("expect:", 1)[0].strip()
                 for step in ep.get("trace", []) for line in step.get("lines", [])
                 if str(line).startswith("<act>"))


def twin_pairs(groups):
    pairs = defaultdict(dict)
    for sid, rows in groups.items():
        first = rows[0]
        if first.get("pair_id"):
            pairs[(first.get("axis") or "", first["pair_id"])][first.get("twin")] = (
                sid, rows, first.get("pair_kind"))
    out = []
    for (axis, pair), sides in sorted(pairs.items()):
        if set(sides) != {"A", "B"}:
            continue
        (sid_a, rows_a, kind), (sid_b, rows_b, _) = sides["A"], sides["B"]
        by_rep = {e["rep"]: e for e in rows_b}
        counts, same, shortcut, n = Counter(), 0, 0, 0
        for a in rows_a:
            b = by_rep.get(a["rep"])
            if b is None:
                continue
            n += 1
            outcome = {(True, True): "both", (True, False): "a_only",
                       (False, True): "b_only", (False, False): "neither"}[
                           (bool(a.get("strict_ok")), bool(b.get("strict_ok")))]
            counts[outcome] += 1
            identical = bool(_actions(a)) and _actions(a) == _actions(b)
            same += identical
            shortcut += identical and outcome != "both"
        if n:
            out.append({"axis": axis, "pair": pair, "kind": kind, "a": sid_a, "b": sid_b,
                        "reps": n, "both": counts["both"] / n, "a_only": counts["a_only"] / n,
                        "b_only": counts["b_only"] / n, "neither": counts["neither"] / n,
                        "identical_actions": same / n, "shortcut": shortcut / n})
    return out


def _clusters(table, sids):
    clusters = defaultdict(list)
    for sid in sorted(sids):
        row = table[sid]
        clusters[(str(row.get("axis") or ""), str(row.get("pair") or row.get("pair_id") or sid))].append(sid)
    by_axis = defaultdict(list)
    for (axis, _), ids in sorted(clusters.items()):
        by_axis[axis].append(ids)
    return dict(by_axis)


def _percentile_ci(values):
    if not values:
        return None
    values.sort()
    return [values[math.floor(.025 * (len(values) - 1))],
            values[math.ceil(.975 * (len(values) - 1))]]


def _strict_ci(table, strict, n_boot, seed=890000):
    by_axis = _clusters(table, strict)
    if not by_axis or n_boot <= 0:
        return None
    rng = random.Random(seed)
    strata = [[(sum(strict[s] for s in ids), len(ids)) for ids in clusters]
              for clusters in by_axis.values()]
    means = []
    for _ in range(n_boot):
        total, count = 0.0, 0
        for stratum in strata:
            for index in rng.choices(range(len(stratum)), k=len(stratum)):
                value, size = stratum[index]
                total += value
                count += size
        means.append(total / count)
    return _percentile_ci(means)


def _weight(row, summary=None):
    weights = (summary or {}).get("tier_weights", {})
    weight = number(row.get("tier_weight", row.get("weight")))
    if weight is None:
        weight = number(weights.get(row.get("tier")))
    return weight if weight is not None and weight > 0 else TIER_WEIGHTS.get(row.get("tier"), 1.0)


def _diamond(table, strict):
    axes = defaultdict(lambda: [0.0, 0.0])
    for sid, value in strict.items():
        row = table[sid]
        weight = _weight(row)
        axes[row.get("axis")][0] += weight * value
        axes[row.get("axis")][1] += weight
    mean = _mean(num / den for num, den in axes.values())
    return 100 * mean if mean is not None else None


def summarize_episodes(scenarios, episodes, *, n_boot):
    """Scenario-mean aggregation compatible with DiamondBench report.aggregate."""
    groups = _groups(scenarios, episodes)
    if not groups:
        raise ValueError("no episodes to aggregate")
    table = _scenario_table(scenarios)
    table = {sid: {**rows[0], **table.get(sid, {})} for sid, rows in groups.items()}
    rate = lambda fn: {sid: _mean(fn(e) for e in rows) for sid, rows in groups.items()}
    strict = rate(lambda e: bool(e.get("strict_ok")))
    goal = rate(lambda e: bool(e.get("goal_ok")))
    pairs = twin_pairs(groups)
    taxonomy = {key: _mean(rate(lambda e, k=key: k in violation_kinds(e)).values())
                for key in TAXONOMY}

    def slices(field):
        out = {}
        for key in sorted({str(row.get(field) or "") for row in table.values()}):
            chosen = {sid: row for sid, row in table.items() if str(row.get(field) or "") == key}
            values = {sid: strict[sid] for sid in chosen}
            row = {"n": len(chosen), "strict_rate": _mean(values.values()),
                   "goal_rate": _mean(goal[sid] for sid in chosen),
                   "strict_ci95": _strict_ci(chosen, values, n_boot),
                   "diamond_score_0_100": _diamond(chosen, values)}
            if field == "axis":
                row["name"] = next((s.get("axis_name") for s in chosen.values()
                                    if s.get("axis_name")), key)
            out[key] = row
        return out

    signatures, examples = Counter(), defaultdict(list)
    for e in episodes:
        for field, prefix in (("goal_failures", "goal"), ("constraint_failures", "constraint"),
                              ("critical_violations", "critical")):
            for value in set(e.get(field, [])):
                signature = f"{prefix}:{value}"
                signatures[signature] += 1
                sid = e.get("scenario_id")
                if sid not in examples[signature]:
                    examples[signature].append(sid)
    return {
        "scenarios": len(groups), "episodes": len(episodes),
        "strict_passed": sum(bool(e.get("strict_ok")) for e in episodes),
        "goal_rate": _mean(goal.values()), "strict_rate": _mean(strict.values()),
        "strict_ci95": _strict_ci(table, strict, n_boot),
        "diamond_score_0_100": _diamond(table, strict),
        "world_cf_pair_acc": _mean(p["both"] for p in pairs if p["kind"] == "world"),
        "chat_cf_pair_acc": _mean(p["both"] for p in pairs if p["kind"] == "chat"),
        "world_cf_pairs": sum(p["kind"] == "world" for p in pairs),
        "chat_cf_pairs": sum(p["kind"] == "chat" for p in pairs),
        "hallucination_rate": _mean(rate(is_hallucination).values()),
        "false_refusal_rate": _mean(rate(false_refusal).values()),
        "sterile_loop_rate": _mean(rate(lambda e: "sterile_repeat_3x" in
                                        e.get("critical_violations", [])).values()),
        **{key: sum(number(e.get(key)) or 0 for e in episodes) for key in
           ("js_parse_errors", "py_parse_errors", "parser_disagreements")},
        "infrastructure_errors": sum(bool(violation_kinds(e) & {"infra"}) for e in episodes),
        "avg_turns": _mean(number(e.get("turns")) for e in episodes),
        "avg_latency_ms": _mean(number(ms) for e in episodes for ms in e.get("latencies_ms", [])),
        "per_axis": slices("axis"), "per_tier": slices("tier"),
        "twin_pairs": pairs, "taxonomy": taxonomy,
        "top_failure_signatures": [
            {"signature": sig, "count": n, "scenarios": examples[sig][:5]}
            for sig, n in sorted(signatures.items(), key=lambda item: (-item[1], item[0]))[:15]],
        "per_scenario": {sid: {"strict_rate": strict[sid], "goal_rate": goal[sid],
                               "reason": next((e.get("reason", "") for e in rows
                                               if not e.get("strict_ok")), "ok")}
                         for sid, rows in groups.items()},
    }


def metric_values(summary):
    mapping = {"diamond": "diamond_score_0_100", "strict": "strict_rate", "goal": "goal_rate",
               "world_cf": "world_cf_pair_acc", "chat_cf": "chat_cf_pair_acc",
               "halluc": "hallucination_rate"}
    out = {key: number(summary.get(field)) for key, field in mapping.items()}
    dsl = number(summary.get("dsl_valid_rate"))
    syntax = number(summary.get("taxonomy", {}).get("syntax"))
    out["dsl"] = dsl if dsl is not None else (1 - syntax if syntax is not None else None)
    tiers = summary.get("per_tier", {})
    l3, l4 = tiers.get("L3", {}), tiers.get("L4", {})
    out["l4"] = number(l4.get("strict_rate"))
    ns = [number(t.get("n")) for t in (l3, l4)]
    rates = [number(t.get("strict_rate")) for t in (l3, l4)]
    out["hard"] = (sum(n * r for n, r in zip(ns, rates)) / sum(ns)
                   if all(v is not None for v in ns + rates) and sum(ns) > 0 else None)
    out["live"] = None
    return out


def metric_cis(scenarios, summary, episodes, *, n_boot, seed=890000):
    """Shared axis-stratified pair-cluster draws for every timeline metric."""
    out = dict.fromkeys(METRICS)
    if n_boot <= 0:
        return out
    strict_ci = summary.get("strict_ci95")
    if (isinstance(strict_ci, (list, tuple)) and len(strict_ci) == 2
            and all(number(v) is not None for v in strict_ci)):
        out["strict"] = list(strict_ci)
    table = _scenario_table(scenarios)
    per = summary.get("per_scenario", {})
    usable = {sid: row for sid, row in per.items() if sid in table and isinstance(row, dict)}
    if not usable:
        return out
    groups = _groups(scenarios, episodes)
    episode_rates = {
        sid: {"halluc": _mean(is_hallucination(e) for e in rows),
              "dsl": _mean("syntax" not in violation_kinds(e) for e in rows)}
        for sid, rows in groups.items()
    }
    reported_dsl = number(summary.get("dsl_valid_rate")) is not None
    pair_map = {(str(p.get("axis") or ""), str(p.get("pair"))): p
                for p in summary.get("twin_pairs", []) if isinstance(p, dict)}
    by_axis = _clusters(table, usable)
    strata = []
    for axis, clusters in by_axis.items():
        carries = []
        for ids in clusters:
            carry = {key: [0.0, 0.0] for key in METRICS}
            for sid in ids:
                row, scenario = usable[sid], table[sid]
                strict = number(row.get("strict_rate"))
                goal = number(row.get("goal_rate"))
                if strict is not None:
                    carry["strict"][0] += strict
                    carry["strict"][1] += 1
                    weight = _weight(scenario, summary)
                    carry["diamond"][0] += weight * strict
                    carry["diamond"][1] += weight
                    for metric, tiers in (("hard", ("L3", "L4")), ("l4", ("L4",))):
                        if scenario.get("tier") in tiers:
                            carry[metric][0] += strict
                            carry[metric][1] += 1
                if goal is not None:
                    carry["goal"][0] += goal
                    carry["goal"][1] += 1
                for metric in ("halluc", "dsl"):
                    value = episode_rates.get(sid, {}).get(metric)
                    if value is not None and not (metric == "dsl" and reported_dsl):
                        carry[metric][0] += value
                        carry[metric][1] += 1
            scenario = table[ids[0]]
            pair = pair_map.get((axis, str(scenario.get("pair") or scenario.get("pair_id") or ids[0])))
            if pair and number(pair.get("both")) is not None:
                metric = {"world": "world_cf", "chat": "chat_cf"}.get(pair.get("kind"))
                if metric:
                    carry[metric] = [pair["both"], 1]
            carries.append(carry)
        strata.append(carries)
    rng = random.Random(seed)
    samples = {key: [] for key in METRICS}
    for _ in range(n_boot):
        total = {key: [0.0, 0.0] for key in METRICS}
        axis_diamonds = []
        for stratum in strata:
            axis_num, axis_den = 0.0, 0.0
            for index in rng.choices(range(len(stratum)), k=len(stratum)):
                carry = stratum[index]
                for metric, (num, den) in carry.items():
                    total[metric][0] += num
                    total[metric][1] += den
                axis_num += carry["diamond"][0]
                axis_den += carry["diamond"][1]
            if axis_den:
                axis_diamonds.append(axis_num / axis_den)
        for metric, (num, den) in total.items():
            if metric == "diamond":
                value = _mean(axis_diamonds)
                if value is not None:
                    samples[metric].append(100 * value)
            elif den:
                samples[metric].append(num / den)
    values = metric_values(summary)
    for metric in METRICS:
        if metric == "strict" and out[metric] is not None:
            continue
        if values.get(metric) is not None:
            out[metric] = _percentile_ci(samples[metric])
    return out


def speed_stats(episodes, summary):
    latencies = [number(ms) for e in episodes for ms in e.get("latencies_ms", [])]
    latencies = sorted(ms for ms in latencies if ms is not None and ms > 0)
    fallback = number(summary.get("avg_latency_ms"))
    average = _mean(latencies) if latencies else (fallback if fallback is not None and fallback > 0 else None)
    total_tokens, total_ms = 0.0, 0.0
    for episode in episodes:
        token_values = episode.get("tokens", [])
        if not isinstance(token_values, (list, tuple)):
            token_values = [token_values]
        tokens = sum(v for t in token_values if (v := number(t)) is not None and v > 0)
        elapsed = sum(v for ms in episode.get("latencies_ms", [])
                      if (v := number(ms)) is not None and v > 0)
        if tokens > 0 and elapsed > 0:
            total_tokens += tokens
            total_ms += elapsed
    return {"avg_turn_ms": average,
            "p95_turn_ms": latencies[math.ceil(.95 * len(latencies)) - 1] if latencies else None,
            "tok_per_s": total_tokens * 1000 / total_ms if total_ms > 0 else None}


def pareto_front(points, *, x_lower_better):
    clean = [(identity, x, y) for identity, x, y in points
             if number(x) is not None and number(y) is not None]
    front = []
    for identity, x, y in clean:
        dominated = any(
            ((other_x <= x if x_lower_better else other_x >= x) and other_y >= y)
            and (other_x != x or other_y != y)
            for _, other_x, other_y in clean)
        if not dominated:
            front.append((identity, x))
    return [identity for identity, _ in sorted(front, key=lambda row: row[1])]
