"""Portable, lossless JSON and publication-ready Markdown exports."""

from __future__ import annotations

import json


def to_json(snapshot):
    return json.dumps(snapshot, ensure_ascii=False, allow_nan=False, indent=2) + "\n"


def md_cell(value):
    """Escape Markdown table content; keep parity with assets/app.js mdCell."""
    if value is None:
        value = "–"
    # splitlines() also covers U+2028/U+2029, which would otherwise split a table row.
    text = " ".join(str(value).splitlines()).replace("\\", "\\\\")
    for char in ("|", "`", "[", "]"):
        text = text.replace(char, "\\" + char)
    return text.replace("<", "&lt;").replace(">", "&gt;")


def _number(value, *, percent=False):
    if value is None:
        return "–"
    return f"{value * 100:.1f}%" if percent else f"{value:.1f}"


def _table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines.extend("| " + " | ".join(md_cell(cell) for cell in row) + " |" for row in rows)
    return lines


def to_markdown(snapshot):
    models = snapshot["models"]
    by_id = {model["id"]: model for model in models}
    kpis = snapshot["kpis"]
    title = md_cell(snapshot["title"])
    lines = [f"# {'[DEMO] ' if snapshot['demo'] else ''}{title}", ""]
    if snapshot.get("demo_notice"):
        lines += ["> " + md_cell(snapshot["demo_notice"]), ""]
    sota = by_id.get(kpis.get("sota_id"))
    baseline = by_id.get(kpis.get("baseline_id"))
    sota_text = md_cell(sota["name"]) if sota else "– (no eligible model)"
    improvement = _number(kpis.get("improvement"))
    origin = f" from {md_cell(baseline['name'])}" if baseline else ""
    lines += [
        f"SOTA: **{sota_text}**; improvement: {improvement} pts{origin}; "
        f"{kpis['models_n']} models, {kpis['episodes_n']} episodes, "
        f"{kpis['references_n']} references.",
        "",
        "## Leaderboard",
        "",
    ]
    rows = []
    ordered = sorted(models, key=lambda model: (
        model.get("rank") is None,
        model.get("rank") or 0,
        model["name"],
    ))
    for model in ordered:
        metrics = model["metrics"]
        badges = []
        if model["provenance"] == "demo":
            badges.append("[DEMO]")
        if model["reference"]:
            badges.append("[REF]")
        if model["partial"]:
            badges.append("[PARTIAL]")
        diamond = _number(metrics.get("diamond"))
        interval = model["ci"].get("diamond")
        if interval:
            diamond += f" ({interval[0]:.1f}–{interval[1]:.1f})"
        rows.append([
            "REF" if model["reference"] else model.get("rank") or "–",
            " ".join([model["name"], *badges]),
            model.get("version") or "–",
            model.get("quant") or "–",
            diamond,
            *[_number(metrics.get(key), percent=True) for key in (
                "strict", "goal", "world_cf", "chat_cf", "halluc", "dsl",
            )],
            _number(model.get("size_gb")),
            _number(model["speed"].get("avg_turn_ms")),
            _number(metrics.get("live")),
        ])
    lines += _table([
        "Rank", "Model", "Version", "Quant", "Diamond (95% CI)", "Strict", "Goal",
        "World CF", "Chat CF", "Halluc", "DSL", "Size GB", "Latency ms", "Live",
    ], rows)
    runs = snapshot["live"]["runs"]
    if runs:
        lines += ["", "## LiveDiamond Arena", ""]
        live_rows = []
        for run in runs:
            badges = []
            if run["provenance"] == "demo":
                badges.append("[DEMO]")
            elif run["provenance"] == "dry_run":
                badges.append("[DRY RUN]")
            if not run["valid"]:
                badges.append("[INVALID]")
            if run.get("status") == "running":
                badges.append("[RUNNING]")
            live_rows.append([
                run.get("rank") or "–",
                " ".join([run["label"], *badges]),
                run["quest_key"],
                _number(run.get("total")),
                run.get("grade") or "–",
                "yes" if run["completed"] else "no",
                _number(run.get("completion_time_s")),
                run.get("seed"),
            ])
        lines += _table([
            "Rank", "Run", "Quest", "Score / 1000", "Grade", "Completed", "Time s", "Seed",
        ], live_rows)
    lines += [
        "",
        "Intervals reflect scenario sampling only; zero-width intervals do not imply certainty.",
        "DSL is reported when supplied; otherwise 1 − taxonomy.syntax, the scenario-mean "
        "share of episodes in which every turn parsed.",
    ]
    if snapshot.get("warnings"):
        lines += ["", "## Warnings", ""]
        lines.extend("- " + md_cell(warning) for warning in snapshot["warnings"])
    return "\n".join(lines) + "\n"
