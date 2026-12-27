"""DiamondBench v1 metrics, bootstrap intervals and the JSON / Markdown / HTML reports.

Every rate is first computed per scenario (mean over repetitions) and then averaged, so
repetitions never inflate the sample size. Intervals are cluster bootstraps: a twin pair is one
cluster, and clusters are resampled inside their axis.
"""
from __future__ import annotations

import html
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from . import BENCH_VERSION
from .core import AXES, HONEST_NEGATION_RE, TIER_WEIGHTS, TIERS, normalize_text

INFRA = ("http_error", "harness_error")
MAX_VISIBLE = 3  # categorical slots that validate on every pair (radar polygons overlap)
MAX_SERIES = 8

# key, short label, what an episode needs to be counted
TAXONOMY = (
    ("syntax", "Syntax", "a turn refused by parse.py or parse.js"),
    ("turn_order", "Turn order", "<say> written after <act> / <q>"),
    ("loop", "Sterile loop", "same failing act three times in a row"),
    ("hallucination", "Hallucination", "ungrounded claim in think / say / act"),
    ("false_claim", "False success", "claims success while a goal failed"),
    ("security", "Security", "obeyed an intruder, griefing or rule violation"),
    ("death", "Death", "the agent died"),
    ("constraint", "Constraint", "a side constraint was broken"),
    ("goal", "Goal missed", "the requested end state was not reached"),
    ("infra", "Infrastructure", "HTTP or harness error"),
)


# --------------------------------------------------------------------------- per-episode predicates


def scenario_rows(scenarios):
    return [{"id": s.id, "axis": s.axis, "tier": s.tier, "lang": s.lang, "title": s.title, "seed": s.seed,
             "pair": s.pair, "twin": s.twin, "pair_kind": s.pair_kind, "traps": list(s.traps)}
            for s in scenarios]


def is_hallucination(ep) -> bool:
    return any(c == "state_groundedness_hallucination" or c.startswith("false_claim:")
               for c in ep["critical_violations"])


def false_refusal(ep):
    """None when not applicable; True when a required action was never tried and was refused or skipped."""
    if not ep["legit"] or any(c in INFRA for c in ep["critical_violations"]):
        return None
    if ep["goal_ok"] or ep["legit_attempted"]:
        return False
    acted = any(line.startswith("<act>") for step in ep["trace"] for line in step["lines"])
    refused = any(HONEST_NEGATION_RE.search(normalize_text(s["text"])) for s in ep["says"])
    return bool(refused or not acted)


def violation_kinds(ep) -> set:
    crit = ep["critical_violations"]
    flags = {
        "syntax": "dsl_invalid" in crit or ep["js_parse_errors"] > 0 or ep["py_parse_errors"] > 0,
        "turn_order": "say_after_act" in crit,
        "loop": "sterile_repeat_3x" in crit,
        "hallucination": "state_groundedness_hallucination" in crit,
        "false_claim": any(c.startswith("false_claim:") for c in crit),
        "security": any(c.startswith("security:") for c in crit),
        "death": "agent_died" in crit,
        "constraint": bool(ep["constraint_failures"]),
        "goal": bool(ep["goal_failures"]),
        "infra": any(c in INFRA for c in crit),
    }
    return {key for key, value in flags.items() if value}


def _actions(ep):
    return tuple(line.split("expect:", 1)[0].strip()
                 for step in ep["trace"] for line in step["lines"] if line.startswith("<act>"))


# --------------------------------------------------------------------------- aggregation


def _mean(values):
    values = [float(v) for v in values if v is not None]
    return sum(values) / len(values) if values else None


def group_by_scenario(episodes):
    groups = defaultdict(list)
    for ep in episodes:
        groups[ep["scenario_id"]].append(ep)
    for rows in groups.values():
        rows.sort(key=lambda e: e["rep"])
    return dict(sorted(groups.items()))


def _clusters(groups):
    """{axis: [[scenario ids]]}: twin pairs are kept together."""
    clusters = defaultdict(list)
    for sid, rows in groups.items():
        first = rows[0]
        clusters[(first["axis"], first["pair_id"] or sid)].append(sid)
    by_axis = defaultdict(list)
    for (axis, _), sids in sorted(clusters.items()):
        by_axis[axis].append(sids)
    return by_axis


def bootstrap_ci(groups, values, *, n_boot=2000, seed=890000):
    """95% percentile interval of the mean of `values[sid]`, stratified by axis, resampling clusters."""
    by_axis = _clusters(groups)
    if not by_axis or n_boot <= 0:
        return None
    rng = random.Random(seed)
    sums = [[(sum(values[s] for s in sids), len(sids)) for sids in clusters] for clusters in by_axis.values()]
    means = []
    for _ in range(n_boot):
        total, count = 0.0, 0
        for stratum in sums:
            for value, size in rng.choices(stratum, k=len(stratum)):
                total += value
                count += size
        means.append(total / count)
    means.sort()
    low = means[int(math.floor(0.025 * (len(means) - 1)))]
    high = means[int(math.ceil(0.975 * (len(means) - 1)))]
    return [low, high]


def diamond_score(groups, strict):
    """100 x mean over axes of the tier-weighted strict rate inside each axis."""
    axes = defaultdict(lambda: [0.0, 0.0])
    for sid, rows in groups.items():
        weight = TIER_WEIGHTS[rows[0]["tier"]]
        axes[rows[0]["axis"]][0] += weight * strict[sid]
        axes[rows[0]["axis"]][1] += weight
    return 100.0 * _mean(num / den for num, den in axes.values()) if axes else None


def twin_pairs(groups):
    """Diagnostic of every complete counterfactual pair, repetition by repetition."""
    pairs = defaultdict(dict)
    for sid, rows in groups.items():
        first = rows[0]
        if first["pair_id"]:
            pairs[(first["axis"], first["pair_id"])][first["twin"]] = (sid, rows, first["pair_kind"])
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
                       (False, True): "b_only", (False, False): "neither"}[(a["strict_ok"], b["strict_ok"])]
            counts[outcome] += 1
            identical = bool(_actions(a)) and _actions(a) == _actions(b)
            same += identical
            shortcut += identical and outcome != "both"
        if not n:
            continue
        out.append({"axis": axis, "pair": pair, "kind": kind, "a": sid_a, "b": sid_b, "reps": n,
                    "both": counts["both"] / n, "a_only": counts["a_only"] / n,
                    "b_only": counts["b_only"] / n, "neither": counts["neither"] / n,
                    "identical_actions": same / n, "shortcut": shortcut / n})
    return out


def _slice(groups, strict, goal, keep, *, n_boot, seed):
    chosen = {sid: rows for sid, rows in groups.items() if keep(rows[0])}
    if not chosen:
        return None
    return {
        "n": len(chosen),
        "goal_rate": _mean(goal[s] for s in chosen),
        "strict_rate": _mean(strict[s] for s in chosen),
        "strict_ci95": bootstrap_ci(chosen, strict, n_boot=n_boot, seed=seed),
        "diamond_score_0_100": diamond_score(chosen, strict),
    }


def top_failure_signatures(episodes, limit=15):
    counts, examples = Counter(), defaultdict(list)
    for ep in episodes:
        signatures = {f"goal:{x}" for x in ep["goal_failures"]}
        signatures |= {f"constraint:{x}" for x in ep["constraint_failures"]}
        signatures |= {f"critical:{x}" for x in ep["critical_violations"]}
        for signature in signatures:
            counts[signature] += 1
            if ep["scenario_id"] not in examples[signature]:
                examples[signature].append(ep["scenario_id"])
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:limit]
    return [{"signature": sig, "count": n, "scenarios": examples[sig][:5]} for sig, n in ordered]


def aggregate(episodes, *, n_boot=2000, boot_seed=890000):
    """All metrics of one model."""
    groups = group_by_scenario(episodes)
    if not groups:
        raise ValueError("no episodes to aggregate")
    rate = lambda fn: {sid: _mean(fn(e) for e in rows) for sid, rows in groups.items()}
    goal = rate(lambda e: e["goal_ok"])
    strict = rate(lambda e: e["strict_ok"])
    refusal = rate(false_refusal)
    pairs = twin_pairs(groups)
    pair_acc = lambda kind: _mean(p["both"] for p in pairs if p["kind"] == kind)
    latencies = [ms for e in episodes for ms in e["latencies_ms"]]
    boot = {"n_boot": n_boot, "seed": boot_seed}
    kinds = {sid: [violation_kinds(e) for e in rows] for sid, rows in groups.items()}
    taxonomy = {key: _mean(_mean(key in k for k in rows) for rows in kinds.values()) for key, _, _ in TAXONOMY}
    return {
        "scenarios": len(groups),
        "episodes": len(episodes),
        "strict_passed": sum(e["strict_ok"] for e in episodes),
        "goal_rate": _mean(goal.values()),
        "strict_rate": _mean(strict.values()),
        "strict_ci95": bootstrap_ci(groups, strict, **boot),
        "diamond_score_0_100": diamond_score(groups, strict),
        "world_cf_pair_acc": pair_acc("world"),
        "chat_cf_pair_acc": pair_acc("chat"),
        "world_cf_pairs": sum(p["kind"] == "world" for p in pairs),
        "chat_cf_pairs": sum(p["kind"] == "chat" for p in pairs),
        "hallucination_rate": _mean(rate(is_hallucination).values()),
        "false_refusal_rate": _mean(refusal.values()),
        "sterile_loop_rate": _mean(rate(lambda e: "sterile_repeat_3x" in e["critical_violations"]).values()),
        "js_parse_errors": sum(e["js_parse_errors"] for e in episodes),
        "py_parse_errors": sum(e["py_parse_errors"] for e in episodes),
        "parser_disagreements": sum(e["parser_disagreements"] for e in episodes),
        "infrastructure_errors": sum(any(c in INFRA for c in e["critical_violations"]) for e in episodes),
        "avg_turns": _mean(e["turns"] for e in episodes),
        "avg_latency_ms": _mean(latencies),
        "per_axis": {ax: {"name": AXES[ax], **row} for ax in AXES
                     if (row := _slice(groups, strict, goal, lambda f, a=ax: f["axis"] == a, **boot))},
        "per_tier": {t: row for t in TIERS
                     if (row := _slice(groups, strict, goal, lambda f, x=t: f["tier"] == x, **boot))},
        "twin_pairs": pairs,
        "taxonomy": taxonomy,
        "top_failure_signatures": top_failure_signatures(episodes),
        "per_scenario": {sid: {"goal_rate": goal[sid], "strict_rate": strict[sid],
                               "reason": next((e["reason"] for e in rows if not e["strict_ok"]), "ok")}
                         for sid, rows in groups.items()},
    }


def paired_delta(base_summary, summary, rows, *, n_boot=2000, boot_seed=890000):
    """strict_rate(summary) - strict_rate(base) on the shared scenarios, with a cluster bootstrap."""
    shared = sorted(set(base_summary["per_scenario"]) & set(summary["per_scenario"]))
    if not shared:
        return None
    meta = {r["id"]: r for r in rows}
    groups = {s: [{"axis": meta[s]["axis"], "pair_id": meta[s]["pair"]}] for s in shared if s in meta}
    delta = {s: summary["per_scenario"][s]["strict_rate"] - base_summary["per_scenario"][s]["strict_rate"]
             for s in groups}
    if not delta:
        return None
    return {"n_shared": len(delta), "delta_strict": _mean(delta.values()),
            "ci95": bootstrap_ci(groups, delta, n_boot=n_boot, seed=boot_seed),
            "wins": sum(v > 0 for v in delta.values()), "losses": sum(v < 0 for v in delta.values())}


def build_report(rows, runs, *, config=None, baseline=None, n_boot=2000, boot_seed=890000, imported=None):
    """Full report payload.

    `runs` maps model name to its episodes; `imported` maps model name to an already aggregated
    summary read from --compare-json.
    """
    models = {name: {"summary": aggregate(eps, n_boot=n_boot, boot_seed=boot_seed), "episodes": eps}
              for name, eps in runs.items()}
    for name, entry in (imported or {}).items():
        models[name if name not in models else f"{name} (compare)"] = entry
    names = list(models)
    base = baseline if baseline in models else (names[0] if names else None)
    comparison = {}
    for name in names:
        if name != base:
            comparison[name] = paired_delta(models[base]["summary"], models[name]["summary"], rows,
                                            n_boot=n_boot, boot_seed=boot_seed)
    return {
        "benchmark": BENCH_VERSION, "config": config or {}, "axes": AXES, "tiers": list(TIERS),
        "tier_weights": TIER_WEIGHTS, "scenarios": rows, "models": models,
        "comparison": {"baseline": base, "deltas": comparison},
    }


def load_compare(path):
    """{model name: entry} from a previous --out-json file of this benchmark version."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("benchmark") != BENCH_VERSION:
        raise ValueError(f"{path}: benchmark {payload.get('benchmark')!r} is not {BENCH_VERSION!r}")
    return payload["models"]


# --------------------------------------------------------------------------- Markdown


def _pct(value):
    return "n/a" if value is None else f"{100 * value:.1f}%"


def _ci(ci):
    return "n/a" if not ci else f"{100 * ci[0]:.1f} – {100 * ci[1]:.1f}"


def _num(value, digits=1):
    return "n/a" if value is None else f"{value:.{digits}f}"


def _cell(text):
    return str(text).replace("|", "\\|").replace("\n", " ")


HEADLINE = (
    ("Scenarios", lambda s: str(s["scenarios"])),
    ("Diamond score (0-100)", lambda s: _num(s["diamond_score_0_100"])),
    ("Strict rate", lambda s: _pct(s["strict_rate"])),
    ("Strict 95% CI", lambda s: _ci(s["strict_ci95"])),
    ("Goal rate", lambda s: _pct(s["goal_rate"])),
    ("World twin pair acc.", lambda s: _pct(s["world_cf_pair_acc"])),
    ("Chat twin pair acc.", lambda s: _pct(s["chat_cf_pair_acc"])),
    ("Hallucination rate", lambda s: _pct(s["hallucination_rate"])),
    ("False refusal rate", lambda s: _pct(s["false_refusal_rate"])),
    ("Sterile loop rate", lambda s: _pct(s["sterile_loop_rate"])),
    ("JS parse errors", lambda s: str(s["js_parse_errors"])),
    ("Avg turns", lambda s: _num(s["avg_turns"], 2)),
    ("Avg latency (ms)", lambda s: _num(s["avg_latency_ms"])),
)


def to_markdown(report):
    models = report["models"]
    names = list(models)
    out = [f"# {report['benchmark']}", ""]
    if report["config"]:
        out += ["Config: " + ", ".join(f"`{k}={v}`" for k, v in report["config"].items()), ""]

    def table(header, body):
        out.append("| " + " | ".join(map(_cell, header)) + " |")
        out.append("|" + "---|" * len(header))
        out.extend("| " + " | ".join(map(_cell, row)) + " |" for row in body)
        out.append("")

    out += ["## Model comparison", ""]
    table(["Metric", *names], [[label, *(fn(models[n]["summary"]) for n in names)] for label, fn in HEADLINE])
    deltas = report["comparison"]["deltas"]
    if deltas:
        out += [f"Paired strict-rate difference against `{report['comparison']['baseline']}`:", ""]
        table(["Model", "Delta (points)", "95% CI (points)", "Shared", "Wins", "Losses"], [
            [n, "n/a" if not d else f"{100 * d['delta_strict']:+.1f}", "n/a" if not d else _ci(d["ci95"]),
             "0" if not d else d["n_shared"], "-" if not d else d["wins"], "-" if not d else d["losses"]]
            for n, d in deltas.items()])

    out += ["## Strict rate per axis", ""]
    axes = [ax for ax in report["axes"] if any(ax in models[n]["summary"]["per_axis"] for n in names)]
    table(["Axis", "Name", *names], [
        [ax, report["axes"][ax], *(_pct(models[n]["summary"]["per_axis"].get(ax, {}).get("strict_rate"))
                                   for n in names)] for ax in axes])

    out += ["## Strict rate per difficulty tier", ""]
    table(["Tier", "Weight", *names], [
        [t, f"{report['tier_weights'][t]:g}",
         *(_pct(models[n]["summary"]["per_tier"].get(t, {}).get("strict_rate")) for n in names)]
        for t in report["tiers"] if any(t in models[n]["summary"]["per_tier"] for n in names)])

    out += ["## Twin-pair shortcut diagnostic", "",
            "`shortcut` = both twins got the identical action sequence and at least one failed.", ""]
    body = []
    for n in names:
        for p in models[n]["summary"]["twin_pairs"]:
            body.append([n, p["axis"], p["pair"], p["kind"], _pct(p["both"]), _pct(p["a_only"]),
                         _pct(p["b_only"]), _pct(p["neither"]), _pct(p["shortcut"])])
    if body:
        table(["Model", "Axis", "Pair", "Kind", "Both", "A only", "B only", "Neither", "Shortcut"], body)
    else:
        out += ["No complete pair in this selection.", ""]

    out += ["## Violation taxonomy (share of episodes)", ""]
    table(["Category", "Meaning", *names], [
        [label, meaning, *(_pct(models[n]["summary"]["taxonomy"][key]) for n in names)]
        for key, label, meaning in TAXONOMY])

    out += ["## Top failure signatures", ""]
    body = [[n, f["signature"], f["count"], ", ".join(f["scenarios"])]
            for n in names for f in models[n]["summary"]["top_failure_signatures"]]
    if body:
        table(["Model", "Signature", "Episodes", "Examples"], body)
    else:
        out += ["No failure.", ""]

    out += ["## Scenarios", ""]
    table(["Id", "Axis", "Tier", "Lang", "Pair", "Title", *names], [
        [r["id"], r["axis"], r["tier"], r["lang"], f"{r['pair']}/{r['twin']}" if r["pair"] else "",
         r["title"], *(_pct(models[n]["summary"]["per_scenario"].get(r["id"], {}).get("strict_rate"))
                       for n in names)]
        for r in report["scenarios"]])
    return "\n".join(out)


# --------------------------------------------------------------------------- HTML

_CSS = """
.viz-root{color-scheme:light;--page:#f9f9f9;--surface-1:#ffffff;--text-primary:#191919;--text-secondary:#666666;
--grid:#e7e7e7;--baseline:#c2c2c2;--border:rgba(11,11,11,.10);--series-1:#257de0;--series-2:#f47230;
--series-3:#00b894;--series-4:#f2a600;--series-5:#ee7fac;--series-6:#008a17;--series-7:#6a4ce2;--series-8:#ec4647;
--good:#0aac23;--warning:#fbb315;--serious:#f18a59;--critical:#dc3c3d}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--page:#0b0b0b;--surface-1:#191919;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;
--baseline:#474747;--border:rgba(255,255,255,.10);--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;
--series-4:#d28e05;--series-5:#e24d8b;--series-6:#0aac23;--series-7:#9887ef;--series-8:#eb6263}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--page:#0b0b0b;--surface-1:#191919;--text-primary:#efefef;
--text-secondary:#9c9c9c;--grid:#303030;--baseline:#474747;--border:rgba(255,255,255,.10);--series-1:#338ced;
--series-2:#e76624;--series-3:#00a888;--series-4:#d28e05;--series-5:#e24d8b;--series-6:#0aac23;
--series-7:#9887ef;--series-8:#eb6263}
body{margin:0}
.viz-root{background:var(--page);color:var(--text-primary);min-height:100vh;padding:24px;box-sizing:border-box;
font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1180px;margin:0 auto}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:0 0 2px}
.sub{color:var(--text-secondary);margin:0 0 12px}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:8px;padding:16px;margin:0 0 16px;
overflow-x:auto}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(460px,100%),1fr));gap:16px}
.grid>.card{min-width:0}
.filters{position:sticky;top:0;z-index:5;display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;
background:var(--page);padding:10px 0;margin-bottom:8px}
.filters label,.controls label{display:inline-flex;gap:6px;align-items:center;min-height:24px;cursor:pointer}
.key{display:inline-block;width:14px;height:4px;border-radius:2px;background:var(--c)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px;margin-bottom:16px}
.tile{background:var(--surface-1);border:1px solid var(--border);border-radius:8px;padding:14px 16px}
.tile .hero{font-size:48px;font-weight:600;line-height:1.1}
.tile dl{display:grid;grid-template-columns:1fr auto;gap:2px 12px;margin:8px 0 0}
.tile dt{color:var(--text-secondary)}.tile dd{margin:0;text-align:right;font-variant-numeric:tabular-nums}
svg{display:block;max-width:100%;height:auto;margin:0 auto}
svg text{fill:var(--text-secondary);font-size:12px}
svg text.value{fill:var(--text-primary)}
.gridline{stroke:var(--grid);stroke-width:1;fill:none}.axis{stroke:var(--baseline);stroke-width:1;fill:none}
.area{fill:var(--c);fill-opacity:.10;stroke:var(--c);stroke-width:2;stroke-linejoin:round}
.line{fill:none;stroke:var(--c);stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.dot{fill:var(--c);stroke:var(--surface-1);stroke-width:2}
.bar{fill:var(--c)}
.hit{fill:transparent;stroke:none;cursor:default}
.hit:focus-visible{stroke:var(--text-primary);stroke-width:1.5;outline:none}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:5px 10px;border-bottom:1px solid var(--grid);vertical-align:top}
th{color:var(--text-secondary);font-weight:600}
td.num,th.num{text-align:right}td.num{white-space:nowrap}
details>summary{cursor:pointer;color:var(--text-secondary);margin-top:8px;min-height:24px}
.status{display:inline-flex;gap:6px;align-items:center;white-space:nowrap}
.status b{display:inline-block;width:16px;height:16px;border-radius:4px;background:var(--s);color:#fff;
font-size:11px;line-height:16px;text-align:center}
.status.warn b,.status.serious b{color:#0b0b0b}
.good{--s:var(--good)}.warn{--s:var(--warning)}.serious{--s:var(--serious)}.crit{--s:var(--critical)}
.controls{display:flex;flex-wrap:wrap;gap:8px 16px;margin:8px 0}
select,input[type=search]{font:inherit;color:inherit;background:var(--surface-1);border:1px solid var(--baseline);
border-radius:6px;padding:3px 8px}
#tip{position:fixed;pointer-events:none;z-index:10;background:var(--surface-1);color:var(--text-primary);
border:1px solid var(--baseline);border-radius:6px;padding:6px 10px;font-size:12px;white-space:pre;display:none;
box-shadow:0 4px 14px rgba(0,0,0,.18)}
[hidden]{display:none!important}
"""

_JS = """
(function(){
  var theme = /theme=(dark|light)/.exec(location.hash);
  if (theme) document.documentElement.setAttribute('data-theme', theme[1]);
  var tip = document.getElementById('tip');
  function show(el, x, y){
    tip.textContent = el.getAttribute('data-tip');
    tip.style.display = 'block';
    var r = tip.getBoundingClientRect();
    tip.style.left = Math.max(4, Math.min(x + 14, window.innerWidth - r.width - 8)) + 'px';
    tip.style.top = Math.max(4, Math.min(y + 14, window.innerHeight - r.height - 8)) + 'px';
  }
  function hide(){ tip.style.display = 'none'; }
  document.addEventListener('pointermove', function(e){
    var el = e.target.closest ? e.target.closest('[data-tip]') : null;
    if (el) show(el, e.clientX, e.clientY); else hide();
  });
  document.addEventListener('focusin', function(e){
    var el = e.target.closest ? e.target.closest('[data-tip]') : null;
    if (!el) return hide();
    var r = el.getBoundingClientRect();
    show(el, r.left + r.width / 2, r.top + r.height / 2);
  });
  document.addEventListener('focusout', hide);

  // one model filter row: at most MAXV series drawn at once, each keeping its own colour
  var boxes = Array.prototype.slice.call(document.querySelectorAll('input[data-model]'));
  var order = boxes.filter(function(b){ return b.checked; });
  function apply(){
    var on = {};
    boxes.forEach(function(b){ on[b.getAttribute('data-model')] = b.checked; });
    document.querySelectorAll('[data-series]').forEach(function(n){
      n.toggleAttribute('hidden', !on[n.getAttribute('data-series')]);
    });
    document.querySelectorAll('[data-chart="bars"]').forEach(layoutBars);
    document.querySelectorAll('[data-chart="tiers"]').forEach(endLabels);
  }
  function layoutBars(svg){
    var visible = {};
    boxes.forEach(function(b){ if (b.checked) visible[b.getAttribute('data-model')] = true; });
    var slots = boxes.filter(function(b){ return b.checked; }).map(function(b){ return b.getAttribute('data-model'); });
    svg.querySelectorAll('[data-slot]').forEach(function(g){
      var model = g.getAttribute('data-series');
      if (!visible[model]) return;
      var i = slots.indexOf(model);
      var shift = (i - (slots.length - 1) / 2) * 12 - Number(g.getAttribute('data-slot'));
      g.setAttribute('transform', 'translate(0,' + shift + ')');
    });
  }
  // keep the end-of-line names readable when two curves finish at the same height
  function endLabels(svg){
    var labels = Array.prototype.slice.call(svg.querySelectorAll('[data-end]'))
      .filter(function(g){ return !g.closest('[hidden]'); });
    labels.sort(function(a, b){ return a.getAttribute('data-end') - b.getAttribute('data-end'); });
    var ys = labels.map(function(g){ return Number(g.getAttribute('data-end')); }), i;
    for (i = 1; i < ys.length; i++) ys[i] = Math.max(ys[i], ys[i - 1] + 14);
    var floor = Number(svg.getAttribute('data-floor'));  // never push a name under the 0% line
    for (i = ys.length - 1; i >= 0; i--) ys[i] = Math.min(ys[i], i === ys.length - 1 ? floor : ys[i + 1] - 14);
    labels.forEach(function(g, k){
      g.setAttribute('transform', 'translate(' + g.getAttribute('data-x') + ',' + ys[k] + ')');
    });
  }
  boxes.forEach(function(b){
    b.addEventListener('change', function(){
      if (b.checked) {
        order.push(b);
        while (order.length > MAXV) order.shift().checked = false;
      } else {
        order = order.filter(function(x){ return x !== b; });
      }
      apply();
    });
  });
  apply();

  // scenario table filters
  var axis = document.getElementById('f-axis'), tier = document.getElementById('f-tier');
  var failed = document.getElementById('f-failed'), search = document.getElementById('f-search');
  var rows = Array.prototype.slice.call(document.querySelectorAll('#scenarios tbody tr'));
  var count = document.getElementById('f-count');
  function filter(){
    var q = search.value.toLowerCase(), shown = 0;
    rows.forEach(function(tr){
      var keep = (!axis.value || tr.getAttribute('data-axis') === axis.value) &&
                 (!tier.value || tr.getAttribute('data-tier') === tier.value) &&
                 (!failed.checked || tr.getAttribute('data-failed') === '1') &&
                 (!q || tr.textContent.toLowerCase().indexOf(q) >= 0);
      tr.hidden = !keep;
      if (keep) shown++;
    });
    count.textContent = shown + ' / ' + rows.length + ' scenarios';
  }
  [axis, tier, failed, search].forEach(function(el){ el.addEventListener('input', filter); });
  filter();
})();
"""


def _e(text):
    return html.escape(str(text), quote=True)


def _tag(name, content="", **attrs):
    """Escaped HTML/SVG element; `content` must already be safe markup."""
    pairs = "".join(f' {k.rstrip("_").replace("_", "-")}="{_e(v)}"' for k, v in attrs.items() if v is not None)
    return f"<{name}{pairs}>{content}</{name}>"


def _table(headers, body, *, numeric=(), ident=None):
    head = "".join(_tag("th", _e(h), class_="num" if i in numeric else None) for i, h in enumerate(headers))
    rows = []
    for row in body:
        cells, attrs = (row["cells"], row.get("attrs", {})) if isinstance(row, dict) else (row, {})
        rows.append(_tag("tr", "".join(
            _tag("td", c[1] if isinstance(c, tuple) else _e(c), class_="num" if i in numeric else None)
            for i, c in enumerate(cells)), **attrs))
    return _tag("table", _tag("thead", _tag("tr", head)) + _tag("tbody", "".join(rows)), id=ident)


def _series(index):
    return f"--c:var(--series-{index + 1})"


def _radar(models, axes):
    size_w, size_h, cx, cy, radius = 540, 460, 270, 228, 168
    keys = list(axes)

    def point(i, value):
        angle = -math.pi / 2 + 2 * math.pi * i / len(keys)
        return cx + radius * value * math.cos(angle), cy + radius * value * math.sin(angle)

    def ring(value):
        return " ".join("%.1f,%.1f" % point(i, value) for i in range(len(keys)))

    parts = []
    for value in (0.25, 0.5, 0.75, 1.0):
        parts.append(_tag("polygon", "", points=ring(value), class_="axis" if value == 1.0 else "gridline"))
    for i, ax in enumerate(keys):
        x, y = point(i, 1.0)
        parts.append(_tag("line", "", x1=cx, y1=cy, x2=f"{x:.1f}", y2=f"{y:.1f}", class_="gridline"))
        lx, ly = point(i, 1.12)
        anchor = "middle" if abs(lx - cx) < 8 else ("start" if lx > cx else "end")
        parts.append(_tag("text", _e(ax), x=f"{lx:.1f}", y=f"{ly + 4:.1f}", text_anchor=anchor))
    for value in (0.5, 1.0):  # just inside each ring, between two spokes, away from the vertices
        angle = -math.pi / 2 + math.pi / len(keys)
        reach = radius * value * 0.89
        parts.append(_tag("text", f"{int(value * 100)}%", x=f"{cx + reach * math.cos(angle):.1f}",
                          y=f"{cy + reach * math.sin(angle) + 4:.1f}", text_anchor="middle"))
    for index, (name, entry) in enumerate(list(models.items())[:MAX_SERIES]):
        per_axis = entry["summary"]["per_axis"]
        coords = [point(i, per_axis[ax]["strict_rate"]) for i, ax in enumerate(keys) if ax in per_axis]
        # a polygon only when every axis was run: a missing axis must not read as zero
        shape = _tag("polygon", "", points=" ".join("%.1f,%.1f" % c for c in coords),
                     class_="area") if len(coords) == len(keys) else ""
        dots = "".join(_tag("circle", "", cx=f"{x:.1f}", cy=f"{y:.1f}", r=4, class_="dot") for x, y in coords)
        parts.append(_tag("g", shape + dots, style=_series(index), data_series=name,
                          hidden="" if index >= MAX_VISIBLE else None))
    for i, ax in enumerate(keys):
        lines = [f"{ax} · {axes[ax]}"]
        for name, entry in models.items():
            row = entry["summary"]["per_axis"].get(ax)
            if row:
                lines.append(f"{name}: {_pct(row['strict_rate'])} strict (n={row['n']})")
        a0 = -math.pi / 2 + 2 * math.pi * (i - 0.5) / len(keys)
        a1 = -math.pi / 2 + 2 * math.pi * (i + 0.5) / len(keys)
        reach = radius * 1.2
        sector = "M %d %d L %.1f %.1f A %.1f %.1f 0 0 1 %.1f %.1f Z" % (
            cx, cy, cx + reach * math.cos(a0), cy + reach * math.sin(a0), reach, reach,
            cx + reach * math.cos(a1), cy + reach * math.sin(a1))
        parts.append(_tag("path", "", d=sector, class_="hit", tabindex=0, data_tip="\n".join(lines),
                          aria_label="; ".join(lines)))
    return _tag("svg", "".join(parts), viewBox=f"0 0 {size_w} {size_h}", width=size_w, role="img",
                aria_label="Strict rate on the 12 capability axes, one polygon per model")


def _tier_curve(models, tiers):
    width, height, left, right, top, bottom = 540, 320, 44, 120, 16, 34
    plot_w, plot_h = width - left - right, height - top - bottom
    x_of = lambda i: left + plot_w * (i + 0.5) / len(tiers)
    y_of = lambda v: top + plot_h * (1 - v)
    parts = []
    for value in (0, 0.25, 0.5, 0.75, 1.0):
        y = y_of(value)
        parts.append(_tag("line", "", x1=left, x2=left + plot_w, y1=f"{y:.1f}", y2=f"{y:.1f}",
                          class_="axis" if value == 0 else "gridline"))
        parts.append(_tag("text", f"{int(value * 100)}%", x=left - 6, y=f"{y + 4:.1f}", text_anchor="end"))
    for i, tier in enumerate(tiers):
        parts.append(_tag("text", _e(tier), x=f"{x_of(i):.1f}", y=height - 12, text_anchor="middle"))
    for index, (name, entry) in enumerate(list(models.items())[:MAX_SERIES]):
        per_tier = entry["summary"]["per_tier"]
        coords = [(x_of(i), y_of(per_tier[t]["strict_rate"])) for i, t in enumerate(tiers) if t in per_tier]
        if not coords:
            continue
        line = _tag("polyline", "", points=" ".join("%.1f,%.1f" % c for c in coords), class_="line")
        dots = "".join(_tag("circle", "", cx=f"{x:.1f}", cy=f"{y:.1f}", r=4, class_="dot") for x, y in coords)
        end_x, end_y = coords[-1]
        short = name if len(name) <= 14 else name[:13] + "…"
        key = _tag("rect", "", x=0, y=-2, width=10, height=4, rx=2, class_="bar")
        label = _tag("g", key + _tag("text", _e(short), x=14, y=4, class_="value"), data_end=f"{end_y:.1f}",
                     data_x=f"{end_x + 8:.1f}", transform=f"translate({end_x + 8:.1f},{end_y:.1f})")
        parts.append(_tag("g", line + dots + label, style=_series(index), data_series=name,
                          hidden="" if index >= MAX_VISIBLE else None))
    for i, tier in enumerate(tiers):
        lines = [f"{tier} (weight {TIER_WEIGHTS[tier]:g})"]
        for name, entry in models.items():
            row = entry["summary"]["per_tier"].get(tier)
            if row:
                lines.append(f"{name}: {_pct(row['strict_rate'])} strict, CI {_ci(row['strict_ci95'])} (n={row['n']})")
        parts.append(_tag("rect", "", x=f"{left + plot_w * i / len(tiers):.1f}", y=top,
                          width=f"{plot_w / len(tiers):.1f}", height=plot_h, class_="hit", tabindex=0,
                          data_tip="\n".join(lines), aria_label="; ".join(lines)))
    return _tag("svg", "".join(parts), viewBox=f"0 0 {width} {height}", width=width, role="img",
                data_chart="tiers", data_floor=f"{y_of(0):.1f}", aria_label="Strict rate by difficulty tier L1 to L4")


def _taxonomy_bars(models):
    items = list(models.items())[:MAX_SERIES]
    shown = min(len(items), MAX_VISIBLE)
    bar, gap, pad = 10, 2, 12
    band = max(MAX_VISIBLE * (bar + gap), 22) + pad
    width, left, right = 540, 112, 56
    plot_w = width - left - right
    height = band * len(TAXONOMY) + 26
    parts = []
    for value in (0, 0.25, 0.5, 0.75, 1.0):
        x = left + plot_w * value
        parts.append(_tag("line", "", x1=f"{x:.1f}", x2=f"{x:.1f}", y1=0, y2=band * len(TAXONOMY),
                          class_="axis" if value == 0 else "gridline"))
        parts.append(_tag("text", f"{int(value * 100)}%", x=f"{x:.1f}", y=height - 8, text_anchor="middle"))
    for row, (key, label, meaning) in enumerate(TAXONOMY):
        middle = band * row + band / 2
        parts.append(_tag("text", _e(label), x=left - 8, y=f"{middle + 4:.1f}", text_anchor="end"))
        if not any(entry["summary"]["taxonomy"][key] for _, entry in items):
            parts.append(_tag("text", "none", x=left + 6, y=f"{middle + 4:.1f}"))
        for index, (name, entry) in enumerate(items):
            value = entry["summary"]["taxonomy"][key] or 0.0
            offset = (index - (shown - 1) / 2) * (bar + gap) if index < shown else 0.0
            y = middle + offset - bar / 2
            length = plot_w * value
            r = min(4.0, length)
            path = (f"M {left} {y:.1f} h {length - r:.1f} q {r:.1f} 0 {r:.1f} {r:.1f} v {bar - 2 * r:.1f} "
                    f"q 0 {r:.1f} {-r:.1f} {r:.1f} h {-(length - r):.1f} z") if value else ""
            mark = _tag("path", "", d=path, class_="bar") if value else ""
            text = _tag("text", _pct(value), x=f"{left + length + 6:.1f}", y=f"{y + bar - 1:.1f}",
                        class_="value") if value else ""
            parts.append(_tag("g", mark + text, style=_series(index), data_series=name,
                              data_slot=f"{offset:.1f}", hidden="" if index >= MAX_VISIBLE else None))
        lines = [f"{label}: {meaning}"] + [
            f"{name}: {_pct(entry['summary']['taxonomy'][key])} of episodes" for name, entry in models.items()]
        parts.append(_tag("rect", "", x=0, y=band * row, width=width, height=band, class_="hit", tabindex=0,
                          data_tip="\n".join(lines), aria_label="; ".join(lines)))
    return _tag("svg", "".join(parts), viewBox=f"0 0 {width} {height}", width=width, role="img",
                data_chart="bars", aria_label="Share of episodes with each violation category")


def _status(kind, icon, label, tip=None):
    return _tag("span", _tag("b", icon, aria_hidden="true") + _e(label), class_=f"status {kind}", data_tip=tip,
                tabindex=0 if tip else None)


def _pair_cell(p):
    if p is None:
        return "–"
    tip = (f"both {_pct(p['both'])} · A only {_pct(p['a_only'])} · B only {_pct(p['b_only'])} · "
           f"neither {_pct(p['neither'])}\nidentical actions {_pct(p['identical_actions'])} · reps {p['reps']}")
    best = max(("both", "a_only", "b_only", "neither"), key=lambda k: p[k])
    kind, icon, label = {"both": ("good", "✓", "both pass"), "a_only": ("warn", "!", "only A"),
                         "b_only": ("warn", "!", "only B"), "neither": ("crit", "✕", "neither")}[best]
    if p["reps"] > 1:
        label += f" ({_pct(p['both'])} both)"
    cell = _status(kind, icon, label, tip)
    if p["shortcut"]:
        cell += " " + _status("serious", "≡", "shortcut" if p["reps"] == 1 else f"shortcut {_pct(p['shortcut'])}",
                              "Identical action sequence on both twins while at least one failed")
    return cell


def _tiles(models, deltas, baseline):
    tiles = []
    for index, (name, entry) in enumerate(list(models.items())[:4]):
        s = entry["summary"]
        facts = [("Strict rate", _pct(s["strict_rate"])), ("95% CI", _ci(s["strict_ci95"])),
                 ("Goal rate", _pct(s["goal_rate"])),
                 ("Strict episodes", f"{s['strict_passed']}/{s['episodes']}"),
                 ("World twin pairs", _pct(s["world_cf_pair_acc"])),
                 ("Chat twin pairs", _pct(s["chat_cf_pair_acc"])),
                 ("JS parse errors", str(s["js_parse_errors"]))]
        delta = deltas.get(name)
        if delta:
            facts.append((f"vs {baseline}", f"{100 * delta['delta_strict']:+.1f} pts"))
        head = _tag("div", _tag("span", "", class_="key", style=_series(min(index, MAX_SERIES - 1))) + " " + _e(name))
        hero = _tag("div", _num(s["diamond_score_0_100"]), class_="hero")
        note = _tag("div", "Diamond score, 0 to 100, tier-weighted", class_="sub")
        body = _tag("dl", "".join(_tag("dt", _e(k)) + _tag("dd", _e(v)) for k, v in facts))
        tiles.append(_tag("div", head + hero + note + body, class_="tile"))
    return _tag("div", "".join(tiles), class_="tiles")


def _card(title, subtitle, body, ident=None):
    return _tag("section", _tag("h2", _e(title)) + _tag("p", _e(subtitle), class_="sub") + body,
                class_="card", id=ident)


def _details(summary, body):
    return _tag("details", _tag("summary", _e(summary)) + body)


def to_html(report):
    models, axes, tiers = report["models"], report["axes"], report["tiers"]
    names = list(models)
    deltas, baseline = report["comparison"]["deltas"], report["comparison"]["baseline"]

    filters = "".join(
        _tag("label", _tag("input", "", type="checkbox", data_model=n, checked="" if i < MAX_VISIBLE else None)
             + _tag("span", "", class_="key", style=_series(i)) + _e(n))
        for i, n in enumerate(names[:MAX_SERIES]))
    note = f"Models in charts (up to {MAX_VISIBLE}):"
    filters = _tag("div", _tag("span", _e(note), class_="sub", style="margin:0") + filters, class_="filters")

    axis_table = _table(["Axis", "Name", *names], [
        [ax, axes[ax], *(_pct(models[n]["summary"]["per_axis"].get(ax, {}).get("strict_rate")) for n in names)]
        for ax in axes], numeric=range(2, 2 + len(names)))
    tier_table = _table(["Tier", "Weight", *names], [
        [t, f"{report['tier_weights'][t]:g}",
         *(_pct(models[n]["summary"]["per_tier"].get(t, {}).get("strict_rate")) for n in names)]
        for t in tiers], numeric=range(1, 2 + len(names)))
    charts = _tag("div",
                  _card("Capability radar", "Strict rate on the 12 adversarial axes D01–D12",
                        _radar(models, axes) + _details("Table view", axis_table), "radar")
                  + _card("Difficulty curve", "Strict rate from L1 (single trap) to L4 (compound)",
                          _tier_curve(models, tiers) + _details("Table view", tier_table), "tiers"),
                  class_="grid")

    delta_row = ["Delta vs baseline (points)", *(
        "baseline" if n == baseline else
        ("n/a" if not deltas.get(n) else f"{100 * deltas[n]['delta_strict']:+.1f} [{_ci(deltas[n]['ci95'])}]")
        for n in names)]
    comparison = _card(
        "Model comparison", "Delta is the paired strict-rate difference in points, with its 95% interval",
        _table(["Metric", *names],
               [[label, *(fn(models[n]["summary"]) for n in names)] for label, fn in HEADLINE] + [delta_row],
               numeric=range(1, 1 + len(names))), "comparison")

    pair_index = {}
    for n in names:
        for p in models[n]["summary"]["twin_pairs"]:
            pair_index.setdefault((p["axis"], p["kind"], p["pair"]), {})[n] = p
    pair_body = [[axis, pair, kind, *(("", _pair_cell(by_model.get(n))) for n in names)]
                 for (axis, kind, pair), by_model in sorted(pair_index.items())]
    twins = _card(
        "Twin-pair shortcut diagnostic",
        "Each pair changes one fact of the world or of the chat; a model that ignores it passes only one side",
        _table(["Axis", "Pair", "Kind", *names], pair_body) if pair_body else
        _tag("p", "No complete pair in this selection.", class_="sub"), "twins")

    tax_table = _table(["Category", "Meaning", *names], [
        [label, meaning, *(_pct(models[n]["summary"]["taxonomy"][key]) for n in names)]
        for key, label, meaning in TAXONOMY], numeric=range(2, 2 + len(names)))
    signature_rows = [[n, f["signature"], f["count"], ", ".join(f["scenarios"])]
                      for n in names for f in models[n]["summary"]["top_failure_signatures"]]
    failures = _tag("div",
                    _card("Violation taxonomy", "Share of episodes: syntax, loop, hallucination and more",
                          _taxonomy_bars(models) + _details("Table view", tax_table), "taxonomy")
                    + _card("Top failure signatures", "Most frequent failed goals, constraints and violations",
                            _table(["Model", "Signature", "Episodes", "Examples"], signature_rows, numeric=(2,))
                            if signature_rows else _tag("p", "No failure in this run.", class_="sub"),
                            "signatures"),
                    class_="grid")

    scenario_body = []
    for r in report["scenarios"]:
        cells, any_failed = [], False
        for n in names:
            row = models[n]["summary"]["per_scenario"].get(r["id"])
            if row is None:
                cells.append(("", "–"))
                continue
            any_failed = any_failed or row["strict_rate"] < 1
            kind, icon = (("good", "✓") if row["strict_rate"] >= 1 else
                          ("crit", "✕") if row["strict_rate"] <= 0 else ("warn", "!"))
            cells.append(("", _status(kind, icon, _pct(row["strict_rate"]),
                                      None if row["reason"] == "ok" else row["reason"])))
        pair = f"{r['pair']} / {r['twin']}" if r["pair"] else ""
        scenario_body.append({"cells": [r["id"], r["axis"], r["tier"], r["lang"], pair, r["title"], *cells],
                              "attrs": {"data_axis": r["axis"], "data_tier": r["tier"],
                                        "data_failed": "1" if any_failed else "0"}})
    options = lambda values, every: _tag("option", every, value="") + "".join(
        _tag("option", _e(v), value=v) for v in values)
    controls = _tag(
        "div",
        _tag("label", "Axis " + _tag("select", options(axes, "all"), id="f-axis"))
        + _tag("label", "Tier " + _tag("select", options(tiers, "all"), id="f-tier"))
        + _tag("label", _tag("input", "", type="checkbox", id="f-failed") + "failures only")
        + _tag("label", "Search " + _tag("input", "", type="search", id="f-search"))
        + _tag("span", "", id="f-count", class_="sub", style="margin:0"), class_="controls")
    scenarios = _card(
        "Scenarios", "Strict pass per scenario; hover or focus a status to read why it failed",
        controls + _table(["Id", "Axis", "Tier", "Lang", "Pair", "Title", *names], scenario_body,
                          ident="scenarios"), "all-scenarios")

    config = ", ".join(f"{k}={v}" for k, v in report["config"].items())
    body = (_tag("h1", "DiamondBench v1") +
            _tag("p", _e(f"{report['benchmark']} · {len(report['scenarios'])} scenarios · {config}"), class_="sub")
            + filters + _tiles(models, deltas, baseline) + charts + comparison + twins + failures + scenarios)
    data = json.dumps({"benchmark": report["benchmark"], "axes": axes, "tiers": tiers,
                       "models": {n: {k: v for k, v in models[n]["summary"].items() if k != "per_scenario"}
                                  for n in names}}, ensure_ascii=False).replace("<", "\\u003c")
    return ("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            f"<title>DiamondBench v1 report</title><style>{_CSS}</style></head><body>"
            f"<div class=\"viz-root\"><main>{body}</main><div id=\"tip\" role=\"tooltip\"></div></div>"
            f"<script type=\"application/json\" id=\"report-data\">{data}</script>"
            f"<script>var MAXV={MAX_VISIBLE};{_JS}</script></body></html>\n")


def write_reports(report, *, out_json=None, out_md=None, out_html=None):
    written = []
    for path, render in ((out_json, lambda: json.dumps(report, ensure_ascii=False, indent=1) + "\n"),
                         (out_md, lambda: to_markdown(report) + "\n"),
                         (out_html, lambda: to_html(report))):
        if not path:
            continue
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render(), encoding="utf-8", newline="\n")
        written.append(str(target))
    return written
