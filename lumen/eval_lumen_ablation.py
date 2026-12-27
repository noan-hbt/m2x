#!/usr/bin/env python
"""LUMEN ablation on DiamondBench v1: one table, paired statistics, Pareto fronts and Frontier Board files.

Modes
  Bo1          one greedy turn, no constraint (the usual baseline)
  DynamicGBNF  greedy, constrained by a grammar compiled from the current world state
  DreamBoK     K candidate turns, each played on a clone of the world, best score kept
  LUMEN        both at once, on the served checkpoint

Examples
  python -B lumen/eval_lumen_ablation.py --demo-offline
  python -B lumen/eval_lumen_ablation.py --report Bo1=bo1.json --report LUMEN=lumen.json --size-gb 3.4 \\
      --out-json ablation.json --out-md ablation.md --out-board-json board.json --out-board-meta board_meta.json
  python -B lumen/eval_lumen_ablation.py --url http://127.0.0.1:8080 --modes bo1,dream_bo4 --out-json ablation.json

Only DiamondBench v1 reports are accepted (and the --out-json files of this tool, which keep every episode).
bench_omega reports are refused. No server is ever started: --url talks to one that already runs.

Reading the numbers
* Rates are averaged per scenario first, so repetitions never inflate the sample size.
* Intervals are 95% percentile cluster bootstraps, as in `diamondbench_v1/report.py`: a twin pair is one cluster
  and clusters are resampled inside their axis.
* A paired delta uses the same resamples for both modes, on the scenarios they share. The intervals are not
  corrected for the number of comparisons.
* DreamBoK and LUMEN look ahead in the benchmark's own world. That is a perfect forecast, which live play does not
  have, so their score is an upper bound. Their latency counts the candidates one after another.

Exit code: 0 done, 2 bad arguments or inputs, or every episode of --url failed on infrastructure.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frontier_board import loader, stats  # noqa: E402

GENERATOR = "lumen/eval_lumen_ablation.py"
ABLATION_TAG = "M2X_LUMEN_ABLATION_v1"
DIAMOND_TAG = "M2X_DIAMONDBENCH_v1"
FROZEN_DIRS = ("bench", "bench_omega", "bench_omega_v3", "bench_omega_v4", "bench_omega_v5", "diamondbench_v1",
               "livediamond_v1", "omega_v7")

# key, column title, higher is better, display factor, digits
METRICS = (
    ("diamond_score_0_100", "Diamond", True, 1, 1),
    ("strict_rate", "Strict %", True, 100, 1),
    ("goal_rate", "Goal %", True, 100, 1),
    ("world_cf_pair_acc", "World pairs %", True, 100, 1),
    ("chat_cf_pair_acc", "Chat pairs %", True, 100, 1),
    ("hallucination_rate", "Hallucination %", False, 100, 1),
    ("js_parse_errors", "JS parse errors", False, 1, 1),
    ("avg_latency_ms", "ms / turn", False, 1, 0),
)
PARETO_AXES = {"avg_latency_ms": "ms per turn", "size_gb": "model size in GB"}

# What `diamondbench_v1.report` reads. A report without these fields is not a DiamondBench report.
SCENARIO_FIELDS = ("id", "axis", "tier", "seed", "pair", "twin", "pair_kind")
EPISODE_FIELDS = frozenset(
    "scenario_id axis tier rep pair_id pair_kind twin legit legit_attempted goal_ok strict_ok goal_failures"
    " constraint_failures critical_violations reason js_parse_errors py_parse_errors parser_disagreements turns"
    " latencies_ms trace says".split())


class AblationError(ValueError):
    """Something the user can fix: a wrong report, an unknown mode, an unsafe output path."""


@dataclass
class ModeRun:
    """All DiamondBench episodes of one ablation mode."""

    name: str
    episodes: list
    source: str = ""
    model: str = ""  # its name in the source report
    size_gb: float | None = None

    @property
    def synthetic(self):
        return any(episode.get("synthetic") is True for episode in self.episodes)

    @property
    def reference(self):
        """The scripted witness is a reference, not a model: it never enters a Pareto front."""
        return any(loader.infer_meta(name)["reference"] for name in (self.name, self.model))

    @property
    def infrastructure_errors(self):
        return sum(any(code in stats.INFRA for code in episode["critical_violations"]) for episode in self.episodes)


def canonical_mode(name, k=4):
    """`dynamic_gbnf` -> `DynamicGBNF`, `dream-bo4` -> `DreamBo4`, `dream` -> `DreamBo{k}`; other names are kept."""
    key = re.sub(r"[^a-z0-9]", "", name.casefold())
    if match := re.fullmatch(r"dream(?:beforeact)?(?:bo)?(\d*)", key):
        return f"DreamBo{int(match[1] or k)}"
    return {"bo1": "Bo1", "dynamicgbnf": "DynamicGBNF", "dyngbnf": "DynamicGBNF", "lumen": "LUMEN"}.get(key, name)


# --------------------------------------------------------------------------- reading reports


def split_spec(spec):
    """(mode, path, model) of a `[MODE=]PATH[#MODEL]` argument: the first reading that names an existing file."""
    mode, _, rest = str(spec).partition("=")
    for label, text in (("", str(spec)), (mode, rest)):
        path, _, model = text.rpartition("#")
        for candidate, name in ((text, ""), (path, model)):
            if candidate and Path(candidate).is_file():
                return label, candidate, name
    raise AblationError(f"{spec}: no such report file")


def _require(row, fields, source):
    if missing := sorted(field for field in fields if field not in row):
        raise AblationError(f"{source}: malformed report: a row lacks {', '.join(missing)}")


def _reject_json_constant(constant):
    raise ValueError(f"non-standard JSON constant {constant!r} is not allowed")


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def _sanitize_episode(episode):
    """Ensure numeric/list fields are finite and non-None so stats & JSON export never crash."""
    clean = dict(episode)
    raw_lats = clean.get("latencies_ms")
    clean["latencies_ms"] = [
        val for x in (raw_lats if isinstance(raw_lats, (list, tuple)) else ())
        if (val := _finite_number(x)) is not None
    ]
    for key in ("js_parse_errors", "py_parse_errors", "parser_disagreements", "turns"):
        num = _finite_number(clean.get(key))
        clean[key] = int(num) if num is not None else 0
    for key in ("goal_failures", "constraint_failures", "critical_violations", "legit"):
        val = clean.get(key)
        clean[key] = [str(x) for x in val if x is not None] if isinstance(val, (list, tuple)) else []
    return clean


def load_report(spec, *, k=4):
    """(runs, {scenario id: row}, warnings) of one `[MODE=]PATH[#MODEL]` argument."""
    label, path, model = split_spec(spec)
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"), parse_constant=_reject_json_constant)
    except ValueError as error:
        raise AblationError(f"{path}: not a JSON file: {error}") from error
    tag = data.get("benchmark") if isinstance(data, dict) else None
    if tag not in (DIAMOND_TAG, ABLATION_TAG):
        raise AblationError(f"{path}: benchmark is {tag!r}, expected {DIAMOND_TAG!r} (bench_omega reports are retired)")
    try:
        for row in data["scenarios"]:
            _require(row, SCENARIO_FIELDS, path)
        scenarios = {row["id"]: row for row in data["scenarios"]}
        found = {}
        sizes = {}
        for name, entry in data["models"].items():
            raw_eps = entry.get("episodes") or []
            cleaned = []
            for episode in raw_eps:
                _require(episode, EPISODE_FIELDS, f"{path}: {name}")
                _require(scenarios, [episode["scenario_id"]], f"{path}: scenario table")
                cleaned.append(_sanitize_episode(episode))
            found[name] = cleaned
            sizes[name] = entry.get("size_gb")
    except (KeyError, TypeError, AttributeError) as error:
        raise AblationError(f"{path}: malformed report: {type(error).__name__}: {error}") from error

    if model:
        names = [model] if model in found else []
    elif label:
        names = ([name for name in found if canonical_mode(name, k) == canonical_mode(label, k)]
                 or [name for name in found if not loader.infer_meta(name)["reference"]] or list(found))
    else:
        names = list(found)
    if not names or (label and len(names) != 1):
        raise AblationError(f"{path}: cannot tell which model to read; use {label or 'MODE'}=PATH#MODEL with one of: "
                            f"{', '.join(found) or 'none'}")
    warnings = [f"{Path(path).name}: {name} has no episodes and was skipped" for name in names if not found[name]]
    runs = [ModeRun(canonical_mode(label or name, k), found[name], Path(path).name, name, stats.number(sizes[name]))
            for name in names if found[name]]
    return runs, scenarios, warnings


def merge_scenarios(known, new, source):
    """Add scenario rows. Two definitions of one id mean two benchmark versions, which cannot be compared."""
    for sid, row in new.items():
        old = known.setdefault(sid, row)
        if any(old[field] != row[field] for field in SCENARIO_FIELDS):
            raise AblationError(f"{source}: scenario {sid} differs from the other reports; they are not comparable")


# --------------------------------------------------------------------------- statistics


def _mean(values):
    clean = []
    for raw in values:
        if isinstance(raw, bool):
            clean.append(float(raw))
        elif (val := _finite_number(raw)) is not None:
            clean.append(val)
    return sum(clean) / len(clean) if clean else None


def _interval(values):
    """95% percentile interval, with the rank rule of `diamondbench_v1.report.bootstrap_ci`."""
    values = sorted(val for raw in values if (val := _finite_number(raw)) is not None)
    if not values:
        return None
    return [values[math.floor(0.025 * (len(values) - 1))], values[math.ceil(0.975 * (len(values) - 1))]]


def _carry(groups, cluster, pairs):
    """(numerator, denominator) of every metric for one cluster of scenarios."""
    def rates(test):
        return [_mean(float(bool(test(episode))) for episode in groups[sid]) or 0.0 for sid in cluster]

    strict = rates(lambda episode: bool(episode["strict_ok"]))
    weights = [stats.TIER_WEIGHTS[groups[sid][0]["tier"]] for sid in cluster]
    episodes = [episode for sid in cluster for episode in groups[sid]]
    latencies = [
        val
        for episode in episodes
        for raw in (episode.get("latencies_ms") or ())
        if (val := _finite_number(raw)) is not None
    ]
    js_errors = sum(
        val
        for episode in episodes
        if (val := _finite_number(episode.get("js_parse_errors"))) is not None
    )
    pair = pairs.get(cluster[0], {})
    return {
        "diamond_score_0_100": (sum(w * s for w, s in zip(weights, strict)), sum(weights)),
        "strict_rate": (sum(strict), len(cluster)),
        "goal_rate": (sum(rates(lambda episode: bool(episode["goal_ok"]))), len(cluster)),
        "world_cf_pair_acc": (pair["both"], 1) if pair.get("kind") == "world" else (0, 0),
        "chat_cf_pair_acc": (pair["both"], 1) if pair.get("kind") == "chat" else (0, 0),
        "hallucination_rate": (sum(rates(stats.is_hallucination)), len(cluster)),
        "js_parse_errors": (js_errors, len(episodes)),
        "avg_latency_ms": (sum(latencies), len(latencies)),
    }


def _statistic(metric, columns, picks, episodes):
    """Value of a metric when `picks` lists the drawn clusters of each axis.

    Rounded, so that equal results are equal floats: otherwise 0.1 + 0.2 would beat 0.3.
    """
    totals = [(sum(map(nums.__getitem__, picked)), sum(map(dens.__getitem__, picked)))
              for (nums, dens), picked in zip(columns, picks)]
    if metric == "diamond_score_0_100":  # a mean over axes, where every other metric pools them
        return round(100 * _mean(num / den for num, den in totals), 12)
    num, den = sum(num for num, _ in totals), sum(den for _, den in totals)
    if not den:
        return None
    return round(num * (episodes / den) if metric == "js_parse_errors" else num / den, 12)


class PairedBootstrap:
    """Cluster bootstrap whose resamples are the same for every mode measured on the same scenarios."""

    def __init__(self, runs, scenarios, *, n_boot=2000, seed=890000):
        self.scenarios, self.n_boot, self.seed = scenarios, n_boot, seed
        self.groups, self._plans, self._samples = {}, {}, {}
        for run in runs:
            groups = self.groups[run.name] = defaultdict(list)
            for episode in run.episodes:
                row = scenarios[episode["scenario_id"]]
                groups[row["id"]].append({**episode, "axis": row["axis"], "tier": row["tier"], "pair_id": row["pair"],
                                          "twin": row["twin"], "pair_kind": row["pair_kind"]})

    def plan(self, sids):
        """(clusters by axis, picks). picks[0] is the full sample, the others are the resamples."""
        if sids not in self._plans:
            clusters, axes = defaultdict(list), defaultdict(list)
            for sid in sids:
                row = self.scenarios[sid]
                clusters[row["axis"], row["pair"] or sid].append(sid)
            for (axis, _), cluster in sorted(clusters.items()):
                axes[axis].append(cluster)
            sizes = [len(stratum) for stratum in axes.values()]
            rng = random.Random(self.seed)
            self._plans[sids] = list(axes.values()), [[range(size) for size in sizes]] + [
                [rng.choices(range(size), k=size) for size in sizes] for _ in range(self.n_boot)]
        return self._plans[sids]

    def samples(self, name, sids, episodes):
        """{metric: [value on the full sample, then on each resample]}. Error counts are scaled to `episodes`."""
        key = name, sids, episodes
        if key not in self._samples:
            groups = {sid: self.groups[name][sid] for sid in sids}
            pairs = {sid: pair for pair in stats.twin_pairs(groups) for sid in (pair["a"], pair["b"])}
            strata, picks = self.plan(sids)
            carries = [[_carry(groups, cluster, pairs) for cluster in stratum] for stratum in strata]
            values = {}
            for metric, *_ in METRICS:
                columns = [tuple(zip(*(carry[metric] for carry in stratum))) for stratum in carries]
                values[metric] = [_statistic(metric, columns, pick, episodes) for pick in picks]
            if not values["avg_latency_ms"][0]:  # the scripted witness reports 0 ms: not timed, rather than instant
                values["avg_latency_ms"] = [None] * len(picks)
            self._samples[key] = values
        return self._samples[key]

    def _episodes(self, name, sids):
        return sum(len(self.groups[name][sid]) for sid in sids)

    def metrics(self, name):
        """{metric: {"value", "ci95"}} on all the scenarios of a mode."""
        sids = tuple(sorted(self.groups[name]))
        samples = self.samples(name, sids, self._episodes(name, sids))
        return {metric: {"value": values[0], "ci95": _interval(values[1:])} for metric, values in samples.items()}

    def compare(self, baseline, name):
        """Paired deltas (mode minus baseline) on the shared scenarios, or None when they share none."""
        sids = tuple(sorted(self.groups[baseline].keys() & self.groups[name].keys()))
        if not sids:
            return None
        episodes = self._episodes(name, sids)  # both error counts are given for as many episodes as the mode ran
        before, after = self.samples(baseline, sids, episodes), self.samples(name, sids, episodes)
        deltas = {}
        for metric, _, higher_is_better, *_ in METRICS:
            change = [None if None in pair else pair[1] - pair[0] for pair in zip(before[metric], after[metric])]
            ci, verdict = _interval(change[1:]), None
            if ci:
                verdict = "unclear" if ci[0] <= 0 <= ci[1] else "better" if (ci[0] > 0) == higher_is_better else "worse"
            deltas[metric] = {"delta": change[0], "ci95": ci, "verdict": verdict}
        strict = [[_mean(bool(episode["strict_ok"]) for episode in self.groups[mode][sid]) for sid in sids]
                  for mode in (baseline, name)]
        return {"baseline": baseline, "shared_scenarios": len(sids), "deltas": deltas,
                "wins": sum(new > old for old, new in zip(*strict)),
                "losses": sum(new < old for old, new in zip(*strict))}


def pareto_frontier(models, x_metric):
    """Modes that no other mode beats on both Diamond score (higher) and `x_metric` (lower)."""
    points, excluded = [], {}
    for name, row in models.items():
        x = row["size_gb"] if x_metric == "size_gb" else row["metrics"][x_metric]["value"]
        if row["reference"] or x is None:
            excluded[name] = "reference" if row["reference"] else "unknown"
        else:
            points.append((name, x, row["metrics"]["diamond_score_0_100"]["value"]))
    front = stats.pareto_front(points, x_lower_better=True)
    return {"front": front, "dominated": [name for name, *_ in points if name not in front], "excluded": excluded}


def summarize_live(runs, k=4):
    """LiveDiamond runs grouped by label. Descriptive only: a handful of runs supports no interval."""
    groups = defaultdict(list)
    for run in runs:
        groups[canonical_mode(re.sub(r"\s#\d+$", "", run["label"]), k)].append(run)
    return [{
        "mode": mode, "provenance": "dry_run" if any(run["provenance"] == "dry_run" for run in rows) else "measured",
        "runs": len(rows), "valid": sum(run["valid"] for run in rows),
        "completed": sum(run["completed"] for run in rows),
        "mean_total": _mean(run["total"] for run in rows if run["valid"]),
        "best_time_s": min((run["completion_time_s"] for run in rows if run["completion_time_s"] is not None),
                           default=None),
    } for mode, rows in groups.items()]


def analyse(runs, scenarios, *, baseline=None, n_boot=2000, seed=890000, live=(), warnings=(), config=None):
    """Combined ablation result, ready for JSON. `live` holds rows of `summarize_live()`."""
    names = [run.name for run in runs]
    if not names:
        raise AblationError("; ".join(["no episode to compare", *warnings]))
    if len(names) != len(set(names)):
        raise AblationError(f"each mode must appear once (name it with MODE=PATH), got: {', '.join(names)}")
    if baseline is None:
        baseline = next((run.name for run in runs if run.name == "Bo1"),
                        next((run.name for run in runs if not run.reference), names[0]))
    elif baseline not in names:
        raise AblationError(f"baseline {baseline!r} is not one of: {', '.join(names)}")
    warnings = list(warnings)
    boot = PairedBootstrap(runs, scenarios, n_boot=n_boot, seed=seed)
    models, paired = {}, {}
    for run in runs:
        sids = tuple(sorted(boot.groups[run.name]))
        clean_episodes = [_sanitize_episode(ep) for ep in run.episodes]
        models[run.name] = {
            "provenance": "synthetic" if run.synthetic else "measured", "reference": run.reference,
            "source": run.source, "source_model": run.model, "size_gb": run.size_gb, "scenarios": len(sids),
            "clusters": sum(map(len, boot.plan(sids)[0])), "infrastructure_errors": run.infrastructure_errors,
            "metrics": boot.metrics(run.name), "episodes": clean_episodes}
        if run.infrastructure_errors:
            warnings.append(f"{run.name}: {run.infrastructure_errors} of {len(run.episodes)} episodes hit an "
                            "infrastructure error and count as failures")
        if run.name != baseline:
            paired[run.name] = boot.compare(baseline, run.name)
            shared = paired[run.name]["shared_scenarios"] if paired[run.name] else 0
            if shared != len(sids) or shared != len(boot.groups[baseline]):
                warnings.append(f"{run.name}: only {shared} scenarios shared with {baseline}; deltas use those")
    return {
        "benchmark": ABLATION_TAG, "source_benchmark": DIAMOND_TAG, "generator": GENERATOR,
        "config": {**(config or {}), "baseline": baseline, "n_boot": n_boot, "boot_seed": seed},
        "models": models, "paired": paired,
        "pareto": {metric: pareto_frontier(models, metric) for metric in PARETO_AXES},
        "live": list(live), "warnings": warnings, "scenarios": [scenarios[sid] for sid in sorted(scenarios)],
    }


# --------------------------------------------------------------------------- exports


def _number(value, factor, digits, sign=""):
    return "n/a" if value is None else f"{value * factor:{sign}.{digits}f}"


def _with_interval(value, ci, factor, digits, sign=""):
    text = _number(value, factor, digits, sign)
    return text if ci is None else f"{text} [{', '.join(_number(end, factor, digits, sign) for end in ci)}]"


def _table(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    return ["| " + " | ".join(str(cell).replace("|", "\\|") for cell in line) + " |" for line in lines] + [""]


def to_markdown(result):
    """Ablation tables. Intervals are in brackets; a bold delta has an interval that excludes 0."""
    models, baseline = result["models"], result["config"]["baseline"]
    titles = [title for _, title, *_ in METRICS]
    lines = ["# LUMEN ablation on DiamondBench v1", ""]
    if any(row["provenance"] == "synthetic" for row in models.values()):
        lines += ["**SYNTHETIC DEMO: the rows marked so are invented numbers. They measure nothing.**", ""]
    lines += _table(["Mode", "Source", "Scenarios", *titles, "GB"], [
        [name, "synthetic" if row["provenance"] == "synthetic" else "reference" if row["reference"] else "measured",
         row["scenarios"],
         *(_with_interval(row["metrics"][key]["value"], row["metrics"][key]["ci95"], factor, digits)
           for key, _, _, factor, digits in METRICS),
         _number(row["size_gb"], 1, 2)] for name, row in models.items()])
    if result["paired"]:
        lines += [f"## Paired difference with {baseline}", ""]
        rows = []
        for name, pair in result["paired"].items():
            cells = []
            for key, _, _, factor, digits in METRICS if pair else ():
                delta = pair["deltas"][key]
                text = _with_interval(delta["delta"], delta["ci95"], factor, digits, "+")
                cells.append(f"**{text}** {delta['verdict']}" if delta["verdict"] in ("better", "worse") else text)
            rows.append([name, pair["shared_scenarios"], f"{pair['wins']} / {pair['losses']}", *cells] if pair
                        else [name, 0, "n/a", *["n/a"] * len(METRICS)])
        lines += _table(["Mode", "Shared", "Wins / losses", *titles], rows)
    lines += ["## Pareto front: Diamond score against cost", ""]
    for metric, title in PARETO_AXES.items():
        front = result["pareto"][metric]
        parts = [", ".join(front["front"]) or "no mode with a known value"]
        if front["dominated"]:
            parts.append(f"dominated: {', '.join(front['dominated'])}")
        if front["excluded"]:
            parts.append("left out: " + ", ".join(f"{name} ({why})" for name, why in front["excluded"].items()))
        lines.append(f"- {title}: {'; '.join(parts)}")
    lines.append("")
    if result["live"]:
        lines += ["## LiveDiamond v1 (descriptive, no interval)", ""]
        lines += _table(["Label", "Source", "Runs", "Valid", "Completed", "Mean total / 1000", "Best time (s)"], [
            [row["mode"], row["provenance"], row["runs"], row["valid"], row["completed"],
             _number(row["mean_total"], 1, 0), _number(row["best_time_s"], 1, 0)] for row in result["live"]])
    config = result["config"]
    lines += ["## Notes", "",
              f"- Brackets: 95% cluster bootstrap ({config['n_boot']} resamples, seed {config['boot_seed']}), "
              "twin pairs kept together, not corrected for multiple comparisons.",
              "- Bold: the interval of the paired difference excludes 0.",
              "- DreamBoK and LUMEN look ahead in the benchmark's own world, which live play cannot do."]
    lines += [f"- Warning: {warning}" for warning in result["warnings"]]
    return "\n".join([*lines, "", f"<!-- {GENERATOR} -->", ""])


def board_report(result):
    """Plain DiamondBench v1 report, aggregated by the benchmark's own code: `--diamond` input of the board."""
    from diamondbench_v1 import report  # needs the Rust simulator, like the benchmark

    models, config = result["models"], result["config"]
    return report.build_report(
        result["scenarios"], {name: row["episodes"] for name, row in models.items()},
        config={"generator": GENERATOR, "synthetic_models": [
            name for name, row in models.items() if row["provenance"] == "synthetic"]},
        baseline=config["baseline"], n_boot=config["n_boot"], boot_seed=config["boot_seed"])


def board_meta(result):
    """`--meta` input of the board. `reference` keeps synthetic rows and the witness out of its rankings."""
    models = {}
    for name, row in result["models"].items():
        synthetic = row["provenance"] == "synthetic"
        meta = models[name] = {"family": "LUMEN ablation", "reference": synthetic or row["reference"],
                               "tags": ["demo", "synthetic"] if synthetic else ["ablation"],
                               "notes": "Synthetic demo row, not a measurement." if synthetic
                               else f"{row['source_model']} from {row['source']}"}
        if row["size_gb"] is not None:
            meta["size_gb"] = row["size_gb"]
        base_name = name.removesuffix(DEMO_SUFFIX)
        if base_name in ("Bo1", "DynamicGBNF", "LUMEN") or base_name.startswith("DreamBo"):
            meta["gbnf"] = base_name in ("DynamicGBNF", "LUMEN")
    return {"generator": GENERATOR, "models": models}


def check_outputs(outputs, inputs):
    """Refuse to overwrite an input, a frozen folder, or a file that this tool did not write."""
    taken = {Path(path).resolve() for path in inputs}
    for path in outputs:
        target = Path(path).resolve()
        if target in taken:
            raise AblationError(f"{path}: also used as an input or as another output")
        taken.add(target)
        if any(ROOT / folder in target.parents for folder in FROZEN_DIRS):
            raise AblationError(f"{path}: this folder is frozen")
        if target.exists() and GENERATOR not in target.read_text(encoding="utf-8", errors="replace"):
            raise AblationError(f"{path}: already exists and was not written by this tool")


# --------------------------------------------------------------------------- running modes on a live server


def mode_parts(mode, k=4):
    """(constrain with the state grammar, number of candidates) of a canonical mode name."""
    if match := re.fullmatch(r"DreamBo([1-9]\d*)", mode):
        return False, int(match[1])
    parts = {"Bo1": (False, 1), "DynamicGBNF": (True, 1), "LUMEN": (True, k)}.get(mode)
    if parts is None:
        raise AblationError(f"unknown mode {mode!r}: choose among bo1, dynamic_gbnf, dream_bo<K>, lumen")
    return parts


def mode_policy(
    url,
    mode,
    *,
    k=4,
    temp=0.45,
    n_predict=768,
    openai_api=False,
    model_id="m2x",
    sim_err_retry=True,
    retry_max_chars=24000,
):
    """Policy factory for `run_diamondbench_v1.run_model`.

    It only uses what an agent has: the text stream, the legal names in it and the visible world state. The
    hidden checks of the scenario are never read.
    """
    from diamondbench_v1.engine import LLMClient
    from lumen.dream_before_act import DreamBeforeAct
    from lumen.dynamic_gbnf import build_dynamic_gbnf
    from lumen.world_state_encoder import WorldStateSnapshot

    class StateGrammarClient(LLMClient):
        def _grammar(self, ctx):
            return ctx["state_grammar"]

    constrained, candidates = mode_parts(mode, k)
    greedy, sampled = ((StateGrammarClient if constrained else LLMClient)(
        url, use_gbnf=constrained, n_predict=n_predict, temp=t, openai_api=openai_api, model_id=model_id)
        for t in (0.0, temp))

    def policy_for_rep(rep):  # called once per episode, so the failure memory never crosses episodes
        dreamer = DreamBeforeAct() if candidates > 1 else None

        def policy(world, episode, ctx):
            start = time.perf_counter()
            dream_ctx = {
                key: ctx[key]
                for key in ("players", "places", "routines", "blueprints", "refs")
                if key in ctx
            }
            req_ctx = ctx
            if constrained:
                state = WorldStateSnapshot.capture(world).grammar_state()
                # `ctx["players"]` are the names the benchmark's validator accepts at this point.
                state.update(nearby_players=ctx["players"], refs=ctx["refs"])
                req_ctx = {**ctx, "state_grammar": build_dynamic_gbnf(state).grammar}
            seed = episode.scenario.seed + 100 * rep + episode.turn
            texts, tokens = [], 0
            for i in range(candidates):  # the first candidate is the greedy one, so DreamBoK contains Bo1
                try:
                    text, _, count = (sampled if i else greedy).generate_turn(
                        episode.stream, req_ctx, seed=seed + 10_000 * i
                    )
                except Exception:
                    # Degrade gracefully if candidate i > 0 hits a transient HTTP error when
                    # earlier candidates already succeeded (candidate 0 still raises as http_error).
                    if i == 0 or not texts:
                        raise
                    continue
                texts.append(text)
                tokens += count
            best = texts[0]
            if dreamer:
                dream = dreamer.select_best(world.clone(), texts, ctx=dream_ctx)
                all_cands = list(dream["candidates"])
                winner = dream["winner"]
                # 1-shot `<sim_err>` repair retry when all candidates fail Rust pre-execution checks
                if (
                    sim_err_retry
                    and dream["all_failed"]
                    and dream.get("sim_err_feedback")
                ):
                    retry_stream = [*episode.stream, dream["sim_err_feedback"]]
                    if sum(map(len, retry_stream)) <= retry_max_chars:
                        try:
                            retry_text, _, retry_count = greedy.generate_turn(
                                retry_stream, req_ctx, seed=seed + 10_000 * candidates
                            )
                            tokens += retry_count
                            retry_dream = dreamer.select_best(world.clone(), [retry_text], ctx=dream_ctx)
                            all_cands.extend(retry_dream["candidates"])
                            if retry_dream["winner"] is not None:
                                winner = retry_dream["winner"]
                        except Exception:
                            pass
                best = (winner or max(all_cands, key=lambda candidate: candidate.score)).text
            return best, (time.perf_counter() - start) * 1000, tokens
        return policy
    return policy_for_rep


def run_modes(url, modes, *, reps=1, workers=4, axes=None, tier=None, subset=None, progress=False, **options):
    """(runs, scenarios) of every mode, played one after the other on the same scenarios against a running server."""
    from diamondbench_v1 import report, run_diamondbench_v1 as runner

    policies = {mode: mode_policy(url, mode, **options) for mode in modes}  # an unknown mode fails before any call
    chosen = runner.select(runner.build_scenarios(), axes, tier, subset)
    if not chosen:
        raise AblationError("no scenario matches the filters")
    runs = []
    for mode, policy_for_rep in policies.items():
        if progress:
            print(f"== {mode} ==", flush=True)
        episodes = runner.run_model(chosen, policy_for_rep, reps=reps, workers=workers, progress=progress)
        runs.append(ModeRun(mode, episodes, url, options.get("model_id", "m2x")))
    return runs, {row["id"]: row for row in report.scenario_rows(chosen)}


# --------------------------------------------------------------------------- offline demo

DEMO_SUFFIX = " [SYNTHETIC DEMO]"
DEMO_REPORT = ROOT / "diamondbench_v1" / "witness_report.json"
DEMO_LIVE = ROOT / "livediamond_v1" / "dry_run_demo" / "leaderboard.json"
# Invented: chance of failing an L2 scenario, ms per turn, size in GB. Chosen only so that the rows differ.
_DEMO_MODES = {"Bo1": (0.40, 900, 3.4), "DynamicGBNF": (0.32, 930, 3.4), "DreamBo4": (0.22, 3700, 3.4),
               "LUMEN": (0.15, 3900, 3.6)}
_DEMO_TIERS = {"L1": 0.5, "L2": 1.0, "L3": 1.4, "L4": 1.8}


def demo_runs():
    """The measured witness, plus invented rows that only exist to run the whole pipeline offline.

    An invented episode carries `"synthetic": True` and no transcript, so it stays recognisable in every export.
    """
    (witness,), scenarios, _ = load_report(DEMO_REPORT)
    runs = [witness]
    for mode, (miss, ms, size) in _DEMO_MODES.items():
        rng, episodes = random.Random(f"demo:{mode}"), []
        for real in witness.episodes:
            failed = rng.random() < miss * _DEMO_TIERS[real["tier"]]
            kind = rng.choice(("goal", "goal", "hallucination", "syntax")) if failed else ""
            syntax = kind == "syntax" and not mode_parts(mode)[0]  # a grammar rules out parse errors
            episode = {key: real[key] for key in EPISODE_FIELDS | {"lang", "title", "seed"}}
            episodes.append({
                **episode, "synthetic": True, "trace": [], "says": [], "strict_ok": not failed,
                "goal_ok": not failed or kind == "hallucination", "reason": "synthetic demo" if failed else "ok",
                "goal_failures": ["synthetic_demo"] if failed and kind != "hallucination" else [],
                "critical_violations": {"hallucination": ["state_groundedness_hallucination"]}.get(kind, [])
                + ["dsl_invalid"] * syntax, "js_parse_errors": int(syntax), "py_parse_errors": int(syntax),
                "latencies_ms": [round(ms * rng.uniform(0.8, 1.2), 1) for _ in real["latencies_ms"]]})
        runs.append(ModeRun(mode + DEMO_SUFFIX, episodes, "invented by --demo-offline", mode, size))
    return runs, scenarios


# --------------------------------------------------------------------------- command line


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_argument_group("what to compare")
    source.add_argument("--report", action="append", default=[], metavar="[MODE=]PATH[#MODEL]",
                        help="DiamondBench v1 JSON report (repeatable); without MODE, every model of the file")
    source.add_argument("--url", help="run --modes on this llama-server or /v1/completions endpoint")
    source.add_argument("--live", action="append", default=[], metavar="PATH",
                        help="LiveDiamond v1 scorecard or leaderboard (repeatable)")
    source.add_argument("--demo-offline", action="store_true", help="witness report plus labelled synthetic rows")
    run = parser.add_argument_group("with --url")
    run.add_argument("--modes", default="bo1,dynamic_gbnf,dream_bo4,lumen",
                     help="comma separated (default %(default)s)")
    run.add_argument("--k", type=int, default=4, help="candidates of `lumen` and of a bare `dream` (default 4)")
    run.add_argument("--temp", type=float, default=0.45,
                     help="temperature of the dream candidates after the first, greedy one (default 0.45)")
    run.add_argument("--reps", type=int, default=1, help="repetitions per scenario (default 1)")
    run.add_argument("--workers", type=int, default=4, help="parallel episodes (default 4)")
    run.add_argument("--n-predict", type=int, default=768)
    run.add_argument("--openai-api", action="store_true", help="use /v1/completions")
    run.add_argument("--model-id", default="m2x", help="model name sent to /v1/completions")
    run.add_argument("--no-sim-err-retry", action="store_true",
                     help="disable 1-shot <sim_err> repair retry when all dream candidates fail")
    run.add_argument("--axes", nargs="+", metavar="Dxx")
    run.add_argument("--tier", nargs="+", metavar="Lx")
    run.add_argument("--subset", nargs="+", metavar="ID", help="scenario ids")
    calc = parser.add_argument_group("statistics")
    calc.add_argument("--baseline", help="mode the paired deltas are measured against (default Bo1)")
    calc.add_argument("--n-boot", type=int, default=2000)
    calc.add_argument("--boot-seed", type=int, default=890000)
    calc.add_argument("--size-gb", action="append", default=[], metavar="[MODE=]GB",
                      help="model file size, for one mode or for all (repeatable)")
    out = parser.add_argument_group("outputs (the Markdown table is always printed)")
    out.add_argument("--out-json", help="combined result, with every episode")
    out.add_argument("--out-md", help="ablation table")
    out.add_argument("--out-board-json", help="DiamondBench v1 report for `build_frontier_board.py --diamond`")
    out.add_argument("--out-board-meta", help="model metadata for `build_frontier_board.py --meta`")
    return parser


def _set_sizes(runs, specs, k):
    by_name = {run.name: run for run in runs}
    # The value for all modes goes first, so that a value for one mode wins whatever the order of the arguments.
    for spec in sorted(specs, key=lambda spec: "=" in spec):
        mode, _, value = spec.rpartition("=")
        try:
            size = stats.number(float(value))
        except ValueError:
            size = None
        if size is None or size <= 0:
            raise AblationError(f"--size-gb {spec}: expected a positive number")
        if mode and canonical_mode(mode, k) not in by_name:
            raise AblationError(f"--size-gb {spec}: no such mode among {', '.join(by_name)}")
        for run in [by_name[canonical_mode(mode, k)]] if mode else [run for run in runs if not run.reference]:
            run.size_gb = size


def _run(args):
    if args.demo_offline and (args.report or args.url or args.live):
        raise AblationError("--demo-offline takes no other source")
    if not (args.demo_offline or args.report or args.url):
        raise AblationError("nothing to compare: give --report, --url or --demo-offline")
    if min(args.k, args.reps, args.workers, args.n_predict) < 1 or args.n_boot < 0:
        raise AblationError("--k, --reps, --workers and --n-predict must be positive, --n-boot not negative")

    runs, scenarios, warnings, inputs = [], {}, [], list(args.live)
    for spec in args.report:
        found, rows, notes = load_report(spec, k=args.k)
        merge_scenarios(scenarios, rows, spec)
        runs += found
        warnings += notes
        inputs.append(split_spec(spec)[1])
    baseline = canonical_mode(args.baseline, args.k) if args.baseline else None
    modes = list(dict.fromkeys(canonical_mode(mode.strip(), args.k) for mode in args.modes.split(",") if mode.strip()))
    if args.demo_offline:
        runs, scenarios = demo_runs()
        baseline = baseline or "Bo1" + DEMO_SUFFIX
        inputs += [DEMO_REPORT, DEMO_LIVE]
        args.live = [DEMO_LIVE]
    elif args.url and (taken := {run.name for run in runs} & set(modes)):
        raise AblationError(f"{', '.join(sorted(taken))}: given by --report and by --modes")
    outputs = [path for path in (args.out_json, args.out_md, args.out_board_json, args.out_board_meta) if path]
    check_outputs(outputs, inputs)  # before the evaluation, which may take hours

    live = summarize_live(loader.load_live(args.live, warnings, strict_paths=set(map(Path, args.live))), args.k)
    config, failed = {}, False
    if args.url:
        options = {"k": args.k, "temp": args.temp, "n_predict": args.n_predict, "openai_api": args.openai_api,
                   "model_id": args.model_id, "sim_err_retry": not args.no_sim_err_retry}
        filters = {"axes": args.axes, "tier": args.tier, "subset": args.subset}
        fresh, rows = run_modes(args.url, modes, reps=args.reps, workers=args.workers, progress=True, **filters,
                                **options)
        merge_scenarios(scenarios, rows, args.url)
        runs += fresh
        config = {**options, **filters, "reps": args.reps, "workers": args.workers}
        failed = all(run.infrastructure_errors == len(run.episodes) for run in fresh)
    _set_sizes(runs, args.size_gb, args.k)
    result = analyse(runs, scenarios, baseline=baseline, n_boot=args.n_boot, seed=args.boot_seed, live=live,
                     warnings=warnings, config=config)

    markdown = to_markdown(result)
    print(markdown)
    texts = {args.out_md: lambda: markdown}
    for path, build in ((args.out_json, lambda: result), (args.out_board_json, lambda: board_report(result)),
                        (args.out_board_meta, lambda: board_meta(result))):
        texts[path] = lambda build=build: json.dumps(build(), indent=1, allow_nan=False) + "\n"
    for path in outputs:
        text = texts[path]()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text, encoding="utf-8", newline="\n")
        print(f"Saved {path}")
    return 2 if failed else 0


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    try:
        return _run(args)
    except (OSError, ValueError) as error:  # AblationError, the board's BoardError and invalid JSON are ValueErrors
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
