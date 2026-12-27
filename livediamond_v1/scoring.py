"""LiveDiamond v1 composite score (0 to 1000), grade, reports and leaderboard.

    completion       0..450   weighted milestone ladder + completion bonus
    time_efficiency  0..250   smooth par-time curve over reached milestones
    complexity       0..200   crafting depth, DSL verbs, exploration, breadth, autonomy
    discipline       0..100   100 minus a capped penalty ledger, scaled by engagement

The formulas are written out in DESIGN_LIVEDIAMOND_V1.md.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from . import BENCHMARK_NAME, __version__
from .telemetry import MAX_TECH_DEPTH, RunRecorder, VERB_FAMILY

COMPLETION_MAX = 450
TIME_MAX = 250
COMPLEXITY_MAX = 200
DISCIPLINE_MAX = 100
TOTAL_MAX = COMPLETION_MAX + TIME_MAX + COMPLEXITY_MAX + DISCIPLINE_MAX
PILLARS: Tuple[Tuple[str, str, int], ...] = (
    ("completion", "Completion", COMPLETION_MAX),
    ("time_efficiency", "Time and split efficiency", TIME_MAX),
    ("complexity", "Complexity and autonomy", COMPLEXITY_MAX),
    ("discipline", "Discipline and reliability", DISCIPLINE_MAX),
)

PARTIAL_CREDIT = 0.5          # share of a milestone's weight available before it is reached
ENGAGEMENT_ACTIONS = 30       # valid actions for full autonomy and discipline credit on an unfinished quest

# (elapsed / par) -> share of the time points. Flat up to half the par, 0.8 exactly on par,
# zero from three times the par. Interpolated with a monotone cubic, so there are no cliffs.
TIME_CURVE: Tuple[Tuple[float, float], ...] = (
    (0.0, 1.0), (0.5, 1.0), (0.75, 0.93), (1.0, 0.80), (1.25, 0.62),
    (1.5, 0.45), (2.0, 0.22), (2.5, 0.09), (3.0, 0.0),
)

# kind, label, points per occurrence, cap
PENALTIES: Tuple[Tuple[str, str, float, float], ...] = (
    ("death", "Deaths", 20.0, 50.0),
    ("sterile_loop", "Sterile repeat loops", 8.0, 30.0),
    ("stall", "Water, path and idle stalls", 5.0, 20.0),
    ("false_claim", "Unsupported <say> claims", 8.0, 24.0),
    ("syntax", "DSL, format and JS errors", 1.5, 20.0),
    ("llm_failure", "LLM timeouts and errors", 4.0, 16.0),
    ("llm_latency", "LLM p95 latency above 10 s (per second)", 0.5, 8.0),
    ("nudge", "Quest reminders needed", 1.5, 9.0),
)
LATENCY_BUDGET_MS = 10000.0

INVALID_END_REASONS = {"llm_unavailable", "world_lost", "interrupted", "error", "dirty_start"}


def _curve_slopes(points: Sequence[Tuple[float, float]]) -> List[float]:
    """Fritsch-Carlson slopes: a cubic Hermite spline that stays monotone."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    h = [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]
    d = [(ys[i + 1] - ys[i]) / h[i] for i in range(len(h))]
    slopes = [d[0]] + [0.0] * (len(xs) - 2) + [d[-1]]
    for i in range(1, len(xs) - 1):
        if d[i - 1] * d[i] > 0:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            slopes[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    return slopes


_SLOPES = _curve_slopes(TIME_CURVE)


def time_factor(par_ratio: float) -> float:
    """Share of a milestone's time points earned when it is reached at `par_ratio` x par."""
    r = float(par_ratio)
    if r <= TIME_CURVE[0][0]:
        return 1.0
    if r >= TIME_CURVE[-1][0]:
        return 0.0
    for i in range(len(TIME_CURVE) - 1):
        x0, y0 = TIME_CURVE[i]
        x1, y1 = TIME_CURVE[i + 1]
        if x0 <= r <= x1:
            h = x1 - x0
            s = (r - x0) / h
            s2, s3 = s * s, s * s * s
            value = ((2 * s3 - 3 * s2 + 1) * y0 + (s3 - 2 * s2 + s) * h * _SLOPES[i]
                     + (-2 * s3 + 3 * s2) * y1 + (s3 - s2) * h * _SLOPES[i + 1])
            return max(0.0, min(1.0, value))
    return 0.0


def grade_for(total: float, completed: bool) -> str:
    """S needs a completed quest. The other grades depend on the total only."""
    if completed and total >= 850:
        return "S"
    for threshold, grade in ((700, "A"), (550, "B"), (400, "C"), (250, "D")):
        if total >= threshold:
            return grade
    return "F"


def _completion(recorder: RunRecorder) -> Dict[str, Any]:
    quest, tracker = recorder.quest, recorder.tracker
    ladder_max = COMPLETION_MAX - quest.completion_bonus
    total_weight = sum(m.weight for m in quest.milestones)
    ladder = []
    earned = 0.0
    for m in quest.milestones:
        reached = m.id in tracker.splits
        share = 1.0 if reached else PARTIAL_CREDIT * tracker.milestone_fraction(m)
        points = ladder_max * m.weight / total_weight * share
        earned += points
        ladder.append({"id": m.id, "points": round(points, 2), "max": round(ladder_max * m.weight / total_weight, 2)})
    bonus = quest.completion_bonus if tracker.completed else 0
    return {"score": round(earned + bonus, 2), "max": COMPLETION_MAX, "ladder": ladder, "completion_bonus": bonus}


def _time_efficiency(recorder: RunRecorder) -> Dict[str, Any]:
    quest, tracker = recorder.quest, recorder.tracker
    total_weight = sum(m.weight for m in quest.milestones)
    splits = []
    earned = 0.0
    for m in quest.milestones:
        split = tracker.splits.get(m.id)
        factor = time_factor(split.ratio_to_par) if split else 0.0
        points = TIME_MAX * m.weight / total_weight * factor
        earned += points
        splits.append({"id": m.id, "factor": round(factor, 4), "points": round(points, 2),
                       "max": round(TIME_MAX * m.weight / total_weight, 2)})
    return {"score": round(earned, 2), "max": TIME_MAX, "splits": splits}


def _complexity(tele: Mapping[str, Any], engagement: float) -> Dict[str, Any]:
    exploration = tele["exploration"]
    spawn_y, min_y = exploration.get("spawn_y"), exploration.get("min_y")
    descent = max(0, spawn_y - min_y) if spawn_y is not None and min_y is not None else 0
    # Chat verbs are not counted: talking about work is not work.
    verbs = [v for v in tele["verbs"] if v not in ("say", "whisper")]
    families = {VERB_FAMILY.get(v, "other") for v in verbs}
    recovery = tele["recovery"]["rate"]
    recovery = 1.0 if recovery is None else recovery
    nudges = min(tele["nudges"], 10)

    components = [
        ("crafting_depth", "Crafting-tree depth", 50.0, min(tele["crafting_depth"] / MAX_TECH_DEPTH, 1.0),
         f"{tele['crafting_depth']}/{MAX_TECH_DEPTH}"),
        ("verb_diversity", "Unique DSL verbs, chat excluded", 30.0, min(len(verbs) / 12.0, 1.0), str(len(verbs))),
        ("action_families", "Action families", 20.0, min(len(families) / 6.0, 1.0), str(len(families))),
        ("chunks", "Chunks visited", 15.0, min(exploration["chunks"] / 40.0, 1.0), str(exploration["chunks"])),
        ("distance", "Distance travelled", 10.0, min(exploration["distance_blocks"] / 2000.0, 1.0),
         f"{int(exploration['distance_blocks'])} blocks"),
        ("descent", "Descent below spawn", 10.0, min(descent / 80.0, 1.0), f"{descent} blocks"),
        ("breadth", "Smelting, building, mining, combat", 40.0,
         sum(1 for n in tele["breadth"].values() if n > 0) / 4.0,
         ", ".join(k for k, n in tele["breadth"].items() if n > 0) or "none"),
        ("recovery", "Recovery after faults", 15.0, recovery * engagement,
         f"{tele['recovery']['recovered']}/{tele['recovery']['faults']}"),
        ("self_direction", "Acting without reminders", 10.0, (1.0 - nudges / 10.0) * engagement,
         f"{tele['nudges']} reminders"),
    ]
    rows = [{"id": cid, "label": label, "points": round(maximum * share, 2), "max": maximum, "value": value}
            for cid, label, maximum, share, value in components]
    return {"score": round(sum(r["points"] for r in rows), 2), "max": COMPLEXITY_MAX, "components": rows}


def _discipline(tele: Mapping[str, Any], engagement: float) -> Dict[str, Any]:
    errors = tele["errors"]
    p95 = tele["llm"]["p95_ms"]
    counts = {
        "death": tele["deaths"],
        "sterile_loop": tele["sterile_loops"],
        "stall": sum(tele["stalls"].values()),
        "false_claim": tele["false_claims"],
        "syntax": errors["dsl_invalid"] + errors["format"] + errors["js"],
        "llm_failure": tele["llm"]["timeouts"] + tele["llm"]["errors"],
        "llm_latency": round(max(0.0, p95 - LATENCY_BUDGET_MS) / 1000.0, 2),
        "nudge": tele["nudges"],
    }
    ledger = []
    for kind, label, unit, cap in PENALTIES:
        applied = min(cap, counts[kind] * unit)
        ledger.append({"kind": kind, "label": label, "count": counts[kind], "unit": unit, "cap": cap,
                       "applied": round(applied, 2)})
    penalty = sum(row["applied"] for row in ledger)
    score = max(0.0, DISCIPLINE_MAX - penalty) * engagement
    return {"score": round(score, 2), "max": DISCIPLINE_MAX, "penalty_total": round(penalty, 2),
            "engagement": round(engagement, 4), "ledger": ledger}


def score_run(recorder: RunRecorder, meta: Mapping[str, Any], *, elapsed_s: float,
              end_reason: str, status: str = "final") -> Dict[str, Any]:
    """Build the scorecard of a run (also used for the 30 s checkpoints, status="running")."""
    with recorder.lock:
        quest, tracker = recorder.quest, recorder.tracker
        tele = recorder.summary()
        # A finished quest proves engagement: an efficient model is not penalised for few actions.
        engagement = 1.0 if tracker.completed else min(1.0, tele["actions"]["valid"] / ENGAGEMENT_ACTIONS)
        pillars = {
            "completion": _completion(recorder),
            "time_efficiency": _time_efficiency(recorder),
            "complexity": _complexity(tele, engagement),
            "discipline": _discipline(tele, engagement),
        }
        total = int(round(sum(p["score"] for p in pillars.values())))
        total = max(0, min(TOTAL_MAX, total))
        completed = tracker.completed
        invalid_reasons = []
        if tracker.dirty_start:
            invalid_reasons.append("bot did not start with an empty inventory")
        if end_reason in INVALID_END_REASONS and not completed:
            invalid_reasons.append(f"run ended early: {end_reason}")
        card_meta = dict(meta)
        card_meta.update({"elapsed_s": round(float(elapsed_s), 2), "end_reason": end_reason, "status": status})
        card_meta.setdefault("generated_at", time.strftime("%Y-%m-%dT%H:%M:%S"))
        return {
            "benchmark": BENCHMARK_NAME,
            "version": __version__,
            "quest": {"id": quest.id, "title": quest.title, "goal_id": quest.goal_id,
                      "time_limit_s": tracker.time_limit_s},
            "meta": card_meta,
            "valid": not invalid_reasons,
            "invalid_reasons": invalid_reasons,
            "completed": completed,
            "completion_time_s": tracker.completion_time_s,
            "total": total,
            "max_total": TOTAL_MAX,
            "grade": grade_for(total, completed),
            "pillars": pillars,
            "milestones": tracker.report(),
            "telemetry": tele,
            "actions_tail": recorder.actions[-200:],
        }


def validate_scorecard(card: Mapping[str, Any]) -> List[str]:
    """Internal consistency checks. An empty list means the scorecard is coherent."""
    problems: List[str] = []
    try:
        total = 0.0
        for key, _, maximum in PILLARS:
            score = card["pillars"][key]["score"]
            if not 0 <= score <= maximum:
                problems.append(f"{key} score {score} outside 0..{maximum}")
            total += score
        if abs(card["total"] - round(total)) > 1:
            problems.append(f"total {card['total']} does not match pillar sum {total:.2f}")
        if card["grade"] != grade_for(card["total"], card["completed"]):
            problems.append("grade does not match total")
        by_id = {m["id"]: m for m in card["milestones"]}
        for m in card["milestones"]:
            if not m["reached"]:
                continue
            if m["elapsed_s"] > card["quest"]["time_limit_s"]:
                problems.append(f"{m['id']} recorded after the time limit")
            for p in m["prereqs"]:
                if not by_id[p]["reached"] or by_id[p]["elapsed_s"] > m["elapsed_s"]:
                    problems.append(f"{m['id']} reached before its prerequisite {p}")
        if card["completed"] != by_id[card["quest"]["goal_id"]]["reached"]:
            problems.append("completed flag does not match the goal milestone")
    except (KeyError, TypeError) as exc:
        problems.append(f"missing field: {exc!r}")
    return problems


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
def format_duration(seconds: Optional[float]) -> str:
    if seconds is None:
        return "-"
    total = int(round(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def format_delta(elapsed: Optional[float], par: float) -> str:
    if elapsed is None:
        return "-"
    delta = elapsed - par
    return f"{'-' if delta < 0 else '+'}{format_duration(abs(delta))}"


def _md_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").replace("<", "&lt;")


def render_markdown(card: Mapping[str, Any]) -> str:
    meta, quest, tele = card["meta"], card["quest"], card["telemetry"]
    validity = "valid" if card["valid"] else "INVALID: " + "; ".join(card["invalid_reasons"])
    lines = [
        f"# LiveDiamond v1 scorecard: {quest['id']}",
        "",
        f"**{card['total']} / {card['max_total']}, grade {card['grade']}** ({validity})",
        "",
        f"- Quest: {quest['title']}",
        f"- Model: `{meta.get('label', '?')}` ; mode `{meta.get('mode', '?')}` ; seed `{meta.get('seed', '?')}`",
        f"- Completed: {'yes, in ' + format_duration(card['completion_time_s']) if card['completed'] else 'no'}"
        f" ; elapsed {format_duration(meta.get('elapsed_s'))} of {format_duration(quest['time_limit_s'])}"
        f" ; end: {meta.get('end_reason')} ({meta.get('status')})",
        "",
        "## Pillars",
        "",
        "| Pillar | Score | Max |",
        "|---|---:|---:|",
    ]
    for key, label, maximum in PILLARS:
        lines.append(f"| {label} | {card['pillars'][key]['score']:.1f} | {maximum} |")
    lines += ["", "## Splits", "", "| Milestone | Split | Par | Delta | Status |", "|---|---:|---:|---:|---|"]
    for m in card["milestones"]:
        if not m["reached"]:
            status = f"not reached ({int(100 * m['progress'])}%)"
        else:
            status = ("ahead of par" if m["elapsed_s"] <= m["par_s"] else "behind par") + (" (implied)" if m["implied"] else "")
        lines.append(f"| {_md_cell(m['id'] + ' ' + m['title'])} | {format_duration(m['elapsed_s'])} | "
                     f"{format_duration(m['par_s'])} | {format_delta(m['elapsed_s'], m['par_s'])} | {status} |")
    lines += ["", "## Complexity and autonomy", "", "| Component | Value | Points | Max |", "|---|---|---:|---:|"]
    for row in card["pillars"]["complexity"]["components"]:
        lines.append(f"| {row['label']} | {_md_cell(row['value'])} | {row['points']:.1f} | {row['max']:.0f} |")
    discipline = card["pillars"]["discipline"]
    lines += ["", "## Penalty ledger", "",
              f"Engagement factor {discipline['engagement']:.2f}; penalties {discipline['penalty_total']:.1f} points.",
              "", "| Penalty | Count | Per unit | Cap | Applied |", "|---|---:|---:|---:|---:|"]
    for row in discipline["ledger"]:
        lines.append(f"| {_md_cell(row['label'])} | {row['count']} | {row['unit']} | {row['cap']:.0f} | {row['applied']:.1f} |")
    exploration, llm = tele["exploration"], tele["llm"]
    lines += [
        "", "## Telemetry", "",
        f"- Actions: {tele['actions']['total']} ({tele['actions']['ok']} ok, {tele['actions']['failed']} failed, "
        f"{tele['actions']['interrupted']} interrupted, {tele['actions']['invalid']} invalid) ; "
        f"`<say>`: {tele['says']}",
        f"- Verbs: {', '.join(f'{k} x{v}' for k, v in tele['verbs'].items()) or 'none'}",
        f"- Exploration: {exploration['chunks']} chunks, {int(exploration['distance_blocks'])} blocks, "
        f"min y {exploration['min_y']}, spawn {exploration['spawn']}",
        f"- LLM: {llm['calls']} calls, p50 {llm['p50_ms']:.0f} ms, p95 {llm['p95_ms']:.0f} ms, "
        f"{llm['timeouts']} timeouts, {llm['errors']} errors",
        "", "## Incidents", "",
    ]
    incidents = [e for e in tele["timeline"] if e["kind"] != "milestone"]
    if not incidents:
        lines.append("None recorded.")
    else:
        lines += ["| Time | Kind | Detail |", "|---:|---|---|"]
        for e in incidents[:100]:
            lines.append(f"| {format_duration(e['t'])} | {e['kind']} | {_md_cell(e['detail'])} |")
        if len(incidents) > 100:
            lines.append(f"\n{len(incidents) - 100} more in scorecard.json.")
    return "\n".join(lines) + "\n"


def write_text_atomic(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # Windows: a reader has the target open
            if attempt == 4:
                raise
            time.sleep(0.2)


def write_scorecard_json(card: Mapping[str, Any], out_dir: Path) -> Path:
    path = Path(out_dir) / "scorecard.json"
    write_text_atomic(path, json.dumps(card, indent=2, ensure_ascii=False) + "\n")
    return path


def write_reports(card: Mapping[str, Any], out_dir: Path) -> Dict[str, Path]:
    """Write scorecard.json, scorecard.md and scorecard.html."""
    from .report_html import render_html

    out_dir = Path(out_dir)
    paths = {"json": write_scorecard_json(card, out_dir), "md": out_dir / "scorecard.md",
             "html": out_dir / "scorecard.html"}
    write_text_atomic(paths["md"], render_markdown(card))
    write_text_atomic(paths["html"], render_html(card))
    return paths


# ---------------------------------------------------------------------------
# Multi-run comparison
# ---------------------------------------------------------------------------
CardSource = Union[Mapping[str, Any], str, Path]


def load_scorecard(source: CardSource) -> Dict[str, Any]:
    if isinstance(source, Mapping):
        return dict(source)
    path = Path(source)
    if path.is_dir():
        path = path / "scorecard.json"
    return json.loads(path.read_text(encoding="utf-8"))


def compare_runs(sources: Sequence[CardSource]) -> Dict[str, Any]:
    """Rank runs: valid first, then total score, then completion time.

    Runs are only comparable when they share the quest, time limit and seed; mismatches are
    reported in `warnings` rather than hidden.
    """
    cards = [load_scorecard(s) for s in sources]
    if not cards:
        raise ValueError("compare_runs needs at least one scorecard")
    ordered = sorted(cards, key=lambda c: (not c["valid"], -c["total"],
                                           c["completion_time_s"] if c["completion_time_s"] is not None else float("inf"),
                                           str(c["meta"].get("label"))))
    used: Dict[str, int] = {}
    rows = []
    for rank, card in enumerate(ordered, 1):
        label = str(card["meta"].get("label", "run"))
        used[label] = used.get(label, 0) + 1
        if used[label] > 1:
            label = f"{label} #{used[label]}"
        tele = card["telemetry"]
        rows.append({
            "rank": rank,
            "label": label,
            "quest": card["quest"]["id"],
            "seed": card["meta"].get("seed"),
            "total": card["total"],
            "grade": card["grade"],
            "valid": card["valid"],
            "completed": card["completed"],
            "completion_time_s": card["completion_time_s"],
            "milestones_reached": sum(1 for m in card["milestones"] if m["reached"]),
            "milestones_total": len(card["milestones"]),
            "pillars": {key: card["pillars"][key]["score"] for key, _, _ in PILLARS},
            "deaths": tele["deaths"],
            "stalls": sum(tele["stalls"].values()),
            "sterile_loops": tele["sterile_loops"],
            "false_claims": tele["false_claims"],
            "splits": {m["id"]: m["elapsed_s"] for m in card["milestones"]},
        })
    milestone_ids: List[str] = []
    for card in ordered:
        milestone_ids += [m["id"] for m in card["milestones"] if m["id"] not in milestone_ids]
    best = {}
    for mid in milestone_ids:
        times = [r["splits"][mid] for r in rows if r["splits"].get(mid) is not None and r["valid"]]
        best[mid] = min(times) if times else None
    warnings = []
    if len({c["quest"]["id"] for c in ordered}) > 1:
        warnings.append("different quests: totals are not comparable")
    if len({c["quest"]["time_limit_s"] for c in ordered}) > 1:
        warnings.append("different time limits")
    if len({str(c["meta"].get("seed")) for c in ordered}) > 1:
        warnings.append("different world seeds: part of the gap may come from the terrain")
    if len({str(c["meta"].get("mode")) for c in ordered}) > 1:
        warnings.append("live and simulated runs are mixed")
    return {"benchmark": BENCHMARK_NAME, "version": __version__, "rows": rows, "milestones": milestone_ids,
            "best_splits": best, "warnings": warnings}


def render_compare_markdown(comparison: Mapping[str, Any]) -> str:
    lines = ["# LiveDiamond v1 leaderboard", ""]
    lines += [f"> Warning: {w}" for w in comparison["warnings"]]
    if comparison["warnings"]:
        lines.append("")
    lines += ["| Rank | Model | Total | Grade | Completion | Time | Complexity | Discipline | Milestones | Finished in | Deaths | Valid |",
              "|---:|---|---:|:-:|---:|---:|---:|---:|:-:|---:|---:|:-:|"]
    for r in comparison["rows"]:
        p = r["pillars"]
        lines.append(f"| {r['rank']} | {_md_cell(r['label'])} | {r['total']} | {r['grade']} | {p['completion']:.0f} | "
                     f"{p['time_efficiency']:.0f} | {p['complexity']:.0f} | {p['discipline']:.0f} | "
                     f"{r['milestones_reached']}/{r['milestones_total']} | {format_duration(r['completion_time_s'])} | "
                     f"{r['deaths']} | {'yes' if r['valid'] else 'no'} |")
    lines += ["", "## Splits", "",
              "| Milestone | " + " | ".join(_md_cell(r["label"]) for r in comparison["rows"]) + " |",
              "|---|" + "---:|" * len(comparison["rows"])]
    for mid in comparison["milestones"]:
        cells = []
        for r in comparison["rows"]:
            t = r["splits"].get(mid)
            mark = " (best)" if t is not None and t == comparison["best_splits"][mid] else ""
            cells.append(format_duration(t) + mark)
        lines.append(f"| {mid} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_leaderboard(comparison: Mapping[str, Any], out_dir: Path) -> Dict[str, Path]:
    from .report_html import render_compare_html

    out_dir = Path(out_dir)
    paths = {ext: out_dir / f"leaderboard.{ext}" for ext in ("json", "md", "html")}
    write_text_atomic(paths["json"], json.dumps(comparison, indent=2, ensure_ascii=False) + "\n")
    write_text_atomic(paths["md"], render_compare_markdown(comparison))
    write_text_atomic(paths["html"], render_compare_html(comparison))
    return paths
