"""Self-contained interactive HTML dashboards (no external scripts, fonts or images).

All run text is untrusted (the model writes `<say>` lines and actions), so every dynamic value
is HTML-escaped, and tooltips are filled with `textContent`, never `innerHTML`.
Colours follow the validated reference palette: one blue series for measurements, reserved
status colours for events, always paired with a label or glyph.
"""
from __future__ import annotations

import math
from html import escape
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from .scoring import PILLARS, format_delta, format_duration

_CSS = """
:root { color-scheme: light; --page:#f9f9f9; --surface:#ffffff; --ink:#191919; --ink2:#666666; --grid:#e7e7e7;
  --axis:#c2c2c2; --border:rgba(11,11,11,.10); --s1:#257de0; --s2:#f47230; --s3:#00b894; --track:#cce3fd;
  --good:#0aac23; --warning:#fbb315; --serious:#f18a59; --critical:#dc3c3d; }
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) { color-scheme: dark; --page:#0b0b0b;
  --surface:#191919; --ink:#efefef; --ink2:#9c9c9c; --grid:#303030; --axis:#474747; --border:rgba(255,255,255,.10);
  --s1:#338ced; --s2:#e76624; --s3:#00a888; --track:#0e3d7e; } }
:root[data-theme="dark"] { color-scheme: dark; --page:#0b0b0b; --surface:#191919; --ink:#efefef; --ink2:#9c9c9c;
  --grid:#303030; --axis:#474747; --border:rgba(255,255,255,.10); --s1:#338ced; --s2:#e76624; --s3:#00a888; --track:#0e3d7e; }
* { box-sizing: border-box; }
body { margin:0; padding:24px; background:var(--page); color:var(--ink);
  font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; }
main { max-width:1040px; margin:0 auto; display:grid; grid-template-columns:minmax(0,1fr); gap:16px; }
section, header { background:var(--surface); border:1px solid var(--border); border-radius:10px; padding:18px 20px; }
section { overflow-x:auto; }
h1 { font-size:20px; margin:0 0 4px; } h2 { font-size:15px; margin:0 0 12px; }
.muted { color:var(--ink2); }
.hero { display:flex; flex-wrap:wrap; align-items:baseline; gap:18px; margin-top:12px; }
.hero .total { font-size:56px; font-weight:600; line-height:1; }
.chip { display:inline-flex; align-items:center; gap:6px; border:1px solid var(--border); border-radius:999px; padding:3px 10px; }
.dot { width:9px; height:9px; border-radius:50%; display:inline-block; flex:none; }
.pillars { display:grid; grid-template-columns:minmax(0,1.5fr) minmax(0,1fr); gap:20px; align-items:center; }
@media (max-width:760px) { .pillars { grid-template-columns:1fr; } }
.meter { display:grid; grid-template-columns:200px minmax(0,1fr) 96px; gap:10px; align-items:center; margin:10px 0; }
.track { height:12px; background:var(--track); border-radius:4px; overflow:hidden; }
.fill { height:100%; background:var(--s1); border-radius:0 4px 4px 0; }
.num { text-align:right; font-variant-numeric:tabular-nums; }
.tiles { display:grid; grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); gap:10px; margin-bottom:14px; }
.tile { border:1px solid var(--border); border-radius:8px; padding:10px 12px; }
.tile b { display:block; font-size:22px; font-weight:600; }
table { width:100%; border-collapse:collapse; font-size:13px; }
th, td { text-align:left; padding:5px 8px; border-bottom:1px solid var(--grid); vertical-align:top; }
th { color:var(--ink2); font-weight:500; }
td.num, th.num { text-align:right; }
.scroll { overflow-x:auto; } .tall { max-height:340px; overflow:auto; }
svg { display:block; max-width:100%; height:auto; font:12px system-ui,-apple-system,"Segoe UI",sans-serif; }
svg text { fill:var(--ink); } svg text.muted { fill:var(--ink2); }
.hit { fill:transparent; cursor:default; outline:none; }
.hit:hover, .hit:focus { fill:var(--ink); fill-opacity:.05; }
.mark { cursor:default; outline:none; } .mark:hover circle, .mark:focus circle { stroke:var(--ink); }
.filters { display:flex; flex-wrap:wrap; gap:12px; margin-bottom:10px; }
.legend { display:flex; flex-wrap:wrap; gap:14px; margin:6px 0; }
#tip { position:fixed; display:none; pointer-events:none; z-index:9; max-width:380px; white-space:pre-line;
  background:var(--surface); color:var(--ink); border:1px solid var(--axis); border-radius:6px; padding:6px 9px;
  box-shadow:0 4px 14px rgba(0,0,0,.18); font-size:12px; }
.scroll > svg { min-width:700px; }
@media (max-width:560px) { body { padding:10px; } section, header { padding:14px; }
  .meter { grid-template-columns:minmax(0,1fr) 80px; } .meter .track { grid-column:1 / -1; order:3; } }
"""

_JS = """
(function () {
  var tip = document.getElementById('tip');
  function show(el, x, y) {
    tip.textContent = el.getAttribute('data-tip');
    tip.style.display = 'block';
    var w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = Math.max(4, Math.min(x + 14, window.innerWidth - w - 4)) + 'px';
    tip.style.top = Math.max(4, y + 14 + h > window.innerHeight ? y - h - 10 : y + 14) + 'px';
  }
  function hide() { tip.style.display = 'none'; }
  document.querySelectorAll('[data-tip]').forEach(function (el) {
    el.addEventListener('pointermove', function (e) { show(el, e.clientX, e.clientY); });
    el.addEventListener('pointerleave', hide);
    el.addEventListener('focus', function () { var r = el.getBoundingClientRect(); show(el, r.left, r.bottom); });
    el.addEventListener('blur', hide);
  });
  document.querySelectorAll('input[data-filter]').forEach(function (box) {
    box.addEventListener('change', function () {
      var kind = box.getAttribute('data-filter');
      document.querySelectorAll('[data-kind="' + kind + '"]').forEach(function (el) {
        el.style.display = box.checked ? '' : 'none';
      });
    });
  });
})();
"""

# timeline lane: key, label, glyph, status colour, event kinds
_LANES: Tuple[Tuple[str, str, str, str, Tuple[str, ...]], ...] = (
    ("milestone", "Milestones", "\u2713", "good", ("milestone",)),
    ("death", "Deaths", "\u2020", "critical", ("death",)),
    ("stall", "Stalls", "\u23f8", "serious", ("stall_water", "stall_path", "stall_idle")),
    ("loop", "Sterile loops", "\u21bb", "serious", ("sterile_loop",)),
    ("claim", "False claims", "!", "serious", ("false_claim",)),
    ("error", "DSL / JS errors", "\u2715", "warning", ("syntax_error", "format_error", "js_error")),
    ("llm", "LLM failures", "\u231b", "warning", ("llm_timeout", "llm_error")),
    ("nudge", "Reminders", "\u25b7", "warning", ("nudge",)),
    ("infra", "Infrastructure", "\u26a0", "critical", ("infra",)),
)


def _e(value: Any) -> str:
    return escape(str(value), quote=True)


def _page(title: str, body: str) -> str:
    return (
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n"
        f"<title>{_e(title)}</title>\n<style>{_CSS}</style>\n</head>\n<body>\n<main>\n{body}\n</main>\n"
        f"<div id=\"tip\" role=\"status\"></div>\n<script>{_JS}</script>\n</body>\n</html>\n"
    )


def _tick_step(span_s: float) -> int:
    for step in (60, 120, 300, 600, 900, 1800, 3600):
        if span_s / step <= 7:
            return step
    return 3600


def _bar_path(x0: float, x1: float, y: float, height: float, radius: float = 4.0) -> str:
    """Bar with a square baseline end and a rounded data end."""
    r = min(radius, max(0.0, x1 - x0), height / 2)
    return (f"M{x0:.1f},{y:.1f} H{x1 - r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} V{y + height - r:.1f} "
            f"Q{x1:.1f},{y + height:.1f} {x1 - r:.1f},{y + height:.1f} H{x0:.1f} Z")


def _status_dot(x: float, y: float, colour: str, glyph: str) -> str:
    return (f"<circle cx=\"{x:.1f}\" cy=\"{y:.1f}\" r=\"7\" fill=\"var(--{colour})\"/>"
            f"<text x=\"{x:.1f}\" y=\"{y + 3.5:.1f}\" text-anchor=\"middle\" "
            f"style=\"fill:#0b0b0b;font-size:10px;font-weight:700\">{glyph}</text>")


def _gantt(card: Mapping[str, Any]) -> str:
    milestones = card["milestones"]
    limit = card["quest"]["time_limit_s"]
    span = max([limit] + [m["elapsed_s"] or 0 for m in milestones] + [m["par_s"] for m in milestones])
    left, right, width, row, top = 268, 118, 980, 34, 22
    plot = width - left - right
    height = top + row * len(milestones) + 8

    def x(t: float) -> float:
        return left + plot * t / span

    out = [f"<svg viewBox=\"0 0 {width} {height}\" role=\"img\" aria-label=\"Split time per milestone against par\">"]
    step = _tick_step(span)
    for t in range(0, int(span) + 1, step):
        out.append(f"<line x1=\"{x(t):.1f}\" y1=\"{top}\" x2=\"{x(t):.1f}\" y2=\"{height - 8}\" stroke=\"var(--grid)\"/>")
        out.append(f"<text class=\"muted\" x=\"{x(t):.1f}\" y=\"14\" text-anchor=\"middle\">{t // 60}m</text>")
    out.append(f"<line x1=\"{x(0):.1f}\" y1=\"{top}\" x2=\"{x(0):.1f}\" y2=\"{height - 8}\" stroke=\"var(--axis)\"/>")
    for i, m in enumerate(milestones):
        y = top + i * row
        mid = y + row / 2
        label = f"{m['id']} {m['title']}"
        short = label if len(label) <= 40 else label[:39] + "\u2026"
        out.append(f"<text x=\"{left - 10}\" y=\"{mid + 4:.1f}\" text-anchor=\"end\">{_e(short)}</text>")
        if m["reached"]:
            end = max(x(m["elapsed_s"]), x(0) + 2)
            out.append(f"<path d=\"{_bar_path(x(0), end, mid - 7, 14)}\" fill=\"var(--s1)\""
                       + (" fill-opacity=\".45\"" if m["implied"] else "") + "/>")
            ahead = m["elapsed_s"] <= m["par_s"]
            out.append(_status_dot(width - right + 14, mid, "good" if ahead else "serious", "\u2713" if ahead else "!"))
            out.append(f"<text x=\"{width - right + 27}\" y=\"{mid + 4:.1f}\">"
                       f"{_e(format_delta(m['elapsed_s'], m['par_s']))}</text>")
        else:
            out.append(f"<text class=\"muted\" x=\"{x(0) + 8:.1f}\" y=\"{mid + 4:.1f}\">"
                       f"not reached ({int(100 * m['progress'])}% of requirements)</text>")
        out.append(f"<rect x=\"{x(m['par_s']) - 1:.1f}\" y=\"{mid - 11:.1f}\" width=\"2\" height=\"22\" fill=\"var(--ink)\"/>")
        tip = (f"{label}\nsplit {format_duration(m['elapsed_s'])} ; par {format_duration(m['par_s'])}"
               f" ; {format_delta(m['elapsed_s'], m['par_s'])}\nneeds: {', '.join(m['requirements'])}"
               + ("\ncredited from a later milestone" if m["implied"] else ""))
        out.append(f"<rect class=\"hit\" tabindex=\"0\" x=\"0\" y=\"{y}\" width=\"{width}\" height=\"{row}\" "
                   f"data-tip=\"{_e(tip)}\"/>")
    out.append(f"<line x1=\"{x(limit):.1f}\" y1=\"{top}\" x2=\"{x(limit):.1f}\" y2=\"{height - 8}\" "
               "stroke=\"var(--ink2)\" stroke-width=\"1.5\" stroke-dasharray=\"6 4\" pointer-events=\"none\"/>")
    out.append("</svg>")
    return "".join(out)


def _radar(series: Sequence[Tuple[str, str, Sequence[float]]]) -> str:
    """series: (name, css colour variable, shares 0..1 in PILLARS order)."""
    cx, cy, radius = 180.0, 135.0, 92.0
    angles = [-math.pi / 2 + i * 2 * math.pi / len(PILLARS) for i in range(len(PILLARS))]

    def point(i: int, share: float) -> Tuple[float, float]:
        return cx + radius * share * math.cos(angles[i]), cy + radius * share * math.sin(angles[i])

    def polygon(shares: Sequence[float]) -> str:
        return " ".join(f"{px:.1f},{py:.1f}" for px, py in (point(i, s) for i, s in enumerate(shares)))

    out = ["<svg viewBox=\"0 0 360 270\" role=\"img\" aria-label=\"Share of each score pillar\">"]
    for ring in (0.25, 0.5, 0.75, 1.0):
        out.append(f"<polygon points=\"{polygon([ring] * len(PILLARS))}\" fill=\"none\" stroke=\"var(--grid)\"/>")
    for i, (_, label, _) in enumerate(PILLARS):
        px, py = point(i, 1.0)
        out.append(f"<line x1=\"{cx}\" y1=\"{cy}\" x2=\"{px:.1f}\" y2=\"{py:.1f}\" stroke=\"var(--grid)\"/>")
        lx, ly = point(i, 1.16)
        anchor = "middle" if i % 2 == 0 else ("start" if i == 1 else "end")
        short = label.split()[0]
        out.append(f"<text class=\"muted\" x=\"{lx:.1f}\" y=\"{ly + 4:.1f}\" text-anchor=\"{anchor}\">{_e(short)}</text>")
    for name, colour, shares in series:
        out.append(f"<polygon points=\"{polygon(shares)}\" fill=\"var(--{colour})\" fill-opacity=\".10\" "
                   f"stroke=\"var(--{colour})\" stroke-width=\"2\" stroke-linejoin=\"round\"/>")
        for i, share in enumerate(shares):
            px, py = point(i, share)
            tip = f"{name}\n{PILLARS[i][1]}: {100 * share:.0f}%"
            out.append(f"<g class=\"mark\" tabindex=\"0\" data-tip=\"{_e(tip)}\">"
                       f"<circle cx=\"{px:.1f}\" cy=\"{py:.1f}\" r=\"10\" fill=\"transparent\" stroke=\"none\"/>"
                       f"<circle cx=\"{px:.1f}\" cy=\"{py:.1f}\" r=\"4\" fill=\"var(--{colour})\" "
                       "stroke=\"var(--surface)\" stroke-width=\"2\"/></g>")
    out.append("</svg>")
    return "".join(out)


def _timeline(card: Mapping[str, Any]) -> Tuple[str, str]:
    """(svg with filter boxes, table) for the incident, death and stall timeline."""
    events = card["telemetry"]["timeline"]
    lanes = [lane for lane in _LANES if lane[0] == "milestone" or any(ev["kind"] in lane[4] for ev in events)]
    lane_of = {kind: lane[0] for lane in _LANES for kind in lane[4]}
    span = max([card["quest"]["time_limit_s"]] + [ev["t"] for ev in events])
    left, width, row, top = 150, 980, 26, 22
    plot = width - left - 14
    height = top + row * len(lanes) + 6
    out = [f"<svg viewBox=\"0 0 {width} {height}\" role=\"img\" aria-label=\"Timeline of milestones and incidents\">"]
    step = _tick_step(span)
    for t in range(0, int(span) + 1, step):
        x = left + plot * t / span
        out.append(f"<line x1=\"{x:.1f}\" y1=\"{top}\" x2=\"{x:.1f}\" y2=\"{height - 6}\" stroke=\"var(--grid)\"/>")
        out.append(f"<text class=\"muted\" x=\"{x:.1f}\" y=\"14\" text-anchor=\"middle\">{t // 60}m</text>")
    for i, (key, label, glyph, colour, kinds) in enumerate(lanes):
        mid = top + i * row + row / 2
        out.append(f"<g data-kind=\"{key}\">")
        out.append(f"<line x1=\"{left}\" y1=\"{mid:.1f}\" x2=\"{width - 14}\" y2=\"{mid:.1f}\" stroke=\"var(--grid)\"/>")
        out.append(f"<text x=\"{left - 12}\" y=\"{mid + 4:.1f}\" text-anchor=\"end\">{glyph} {_e(label)}</text>")
        for ev in events:
            if ev["kind"] not in kinds:
                continue
            x = left + plot * ev["t"] / span
            tip = f"{format_duration(ev['t'])}  {ev['kind']}\n{ev['detail']}"
            out.append(f"<g class=\"mark\" tabindex=\"0\" data-tip=\"{_e(tip)}\">"
                       f"<circle cx=\"{x:.1f}\" cy=\"{mid:.1f}\" r=\"12\" fill=\"transparent\" stroke=\"none\"/>"
                       f"<circle cx=\"{x:.1f}\" cy=\"{mid:.1f}\" r=\"5\" fill=\"var(--{colour})\" "
                       "stroke=\"var(--surface)\" stroke-width=\"2\"/></g>")
        out.append("</g>")
    out.append("</svg>")
    boxes = "".join(f"<label><input type=\"checkbox\" data-filter=\"{key}\" checked> {glyph} {_e(label)}</label>"
                    for key, label, glyph, _, _ in lanes)
    rows = "".join(
        f"<tr data-kind=\"{lane_of.get(ev['kind'], 'infra')}\"><td class=\"num\">{format_duration(ev['t'])}</td>"
        f"<td>{_e(ev['kind'])}</td><td>{_e(ev['detail'])}</td></tr>" for ev in events)
    if not rows:
        rows = "<tr><td colspan=\"3\" class=\"muted\">No events recorded.</td></tr>"
    table = ("<div class=\"tall\"><table><thead><tr><th class=\"num\">Time</th><th>Kind</th><th>Detail</th></tr></thead>"
             f"<tbody>{rows}</tbody></table></div>")
    return f"<div class=\"filters\">{boxes}</div><div class=\"scroll\">{''.join(out)}</div>", table


def render_html(card: Mapping[str, Any]) -> str:
    meta, quest, tele = card["meta"], card["quest"], card["telemetry"]
    pillars = card["pillars"]
    valid_chip = ("<span class=\"chip\"><span class=\"dot\" style=\"background:var(--good)\"></span>valid run</span>"
                  if card["valid"] else
                  "<span class=\"chip\"><span class=\"dot\" style=\"background:var(--critical)\"></span>"
                  f"\u26a0 invalid: {_e('; '.join(card['invalid_reasons']))}</span>")
    done = (f"\u2713 quest completed in {format_duration(card['completion_time_s'])}" if card["completed"]
            else "\u2715 quest not completed")
    header = (
        "<header>"
        f"<h1>LiveDiamond v1 \u00b7 {_e(quest['id'])}</h1>"
        f"<div class=\"muted\">{_e(quest['title'])}</div>"
        f"<div class=\"muted\">model {_e(meta.get('label', '?'))} \u00b7 mode {_e(meta.get('mode', '?'))} \u00b7 seed "
        f"{_e(meta.get('seed', '?'))} \u00b7 elapsed {format_duration(meta.get('elapsed_s'))} of "
        f"{format_duration(quest['time_limit_s'])} \u00b7 end: {_e(meta.get('end_reason'))} ({_e(meta.get('status'))})</div>"
        "<div class=\"hero\">"
        f"<span><span class=\"total\">{card['total']}</span> <span class=\"muted\">/ {card['max_total']}</span></span>"
        f"<span class=\"chip\">grade <b>{_e(card['grade'])}</b></span><span class=\"chip\">{done}</span>{valid_chip}"
        "</div></header>"
    )

    meters = "".join(
        f"<div class=\"meter\"><span>{_e(label)}</span><span class=\"track\" role=\"meter\" aria-valuemin=\"0\" "
        f"aria-valuemax=\"{maximum}\" aria-valuenow=\"{pillars[key]['score']}\" aria-label=\"{_e(label)}\">"
        f"<div class=\"fill\" style=\"width:{100 * pillars[key]['score'] / maximum:.1f}%\"></div></span>"
        f"<span class=\"num\">{pillars[key]['score']:.0f} / {maximum}</span></div>"
        for key, label, maximum in PILLARS)
    radar = _radar([(str(meta.get("label", "run")), "s1", [pillars[k]["score"] / mx for k, _, mx in PILLARS])])
    pillar_section = f"<section><h2>Score by pillar</h2><div class=\"pillars\"><div>{meters}</div>{radar}</div></section>"

    split_rows = "".join(
        f"<tr><td>{_e(m['id'])} {_e(m['title'])}</td><td class=\"num\">{format_duration(m['elapsed_s'])}</td>"
        f"<td class=\"num\">{format_duration(m['par_s'])}</td><td class=\"num\">{_e(format_delta(m['elapsed_s'], m['par_s']))}</td>"
        f"<td class=\"num\">{int(100 * m['progress'])}%{' (implied)' if m['implied'] else ''}</td></tr>"
        for m in card["milestones"])
    splits_section = (
        "<section><h2>Split times against par</h2>"
        "<div class=\"legend\"><span><span class=\"dot\" style=\"background:var(--s1)\"></span> split time</span>"
        "<span>\u2503 par</span><span>\u254e time limit</span>"
        "<span><span class=\"dot\" style=\"background:var(--good)\"></span> \u2713 ahead of par</span>"
        "<span><span class=\"dot\" style=\"background:var(--serious)\"></span> ! behind par</span></div>"
        f"<div class=\"scroll\">{_gantt(card)}</div>"
        "<details><summary>Table view</summary><table><thead><tr><th>Milestone</th><th class=\"num\">Split</th>"
        "<th class=\"num\">Par</th><th class=\"num\">Delta</th><th class=\"num\">Progress</th></tr></thead>"
        f"<tbody>{split_rows}</tbody></table></details></section>"
    )

    exploration = tele["exploration"]
    scored_verbs = next(r["value"] for r in pillars["complexity"]["components"] if r["id"] == "verb_diversity")
    tiles = "".join(
        f"<div class=\"tile\"><span class=\"muted\">{_e(label)}</span><b>{_e(value)}</b></div>" for label, value in (
            ("DSL verbs, chat excluded", scored_verbs),
            ("Crafting depth", f"{tele['crafting_depth']}/10"),
            ("Valid actions", tele["actions"]["valid"]),
            ("Chunks visited", exploration["chunks"]),
            ("Blocks travelled", f"{int(exploration['distance_blocks']):,}"),
            ("Lowest y", exploration["min_y"] if exploration["min_y"] is not None else "-"),
            ("Deaths", tele["deaths"]),
            ("LLM p95", f"{tele['llm']['p95_ms'] / 1000:.1f} s"),
        ))
    component_rows = "".join(
        f"<tr><td>{_e(r['label'])}</td><td>{_e(r['value'])}</td><td class=\"num\">{r['points']:.1f}</td>"
        f"<td class=\"num\">{r['max']:.0f}</td></tr>" for r in pillars["complexity"]["components"])
    verbs = ", ".join(f"{k} \u00d7{v}" for k, v in tele["verbs"].items()) or "none"
    complexity_section = (
        f"<section><h2>Gameplay complexity and autonomy</h2><div class=\"tiles\">{tiles}</div>"
        "<table><thead><tr><th>Component</th><th>Value</th><th class=\"num\">Points</th><th class=\"num\">Max</th></tr></thead>"
        f"<tbody>{component_rows}</tbody></table><p class=\"muted\">Verbs used: {_e(verbs)}</p></section>"
    )

    timeline_chart, timeline_table = _timeline(card)
    timeline_section = (f"<section><h2>Incident, death and stall timeline</h2>{timeline_chart}"
                        f"{timeline_table}</section>")

    discipline = pillars["discipline"]
    ledger_rows = "".join(
        f"<tr><td>{_e(r['label'])}</td><td class=\"num\">{r['count']}</td><td class=\"num\">{r['unit']}</td>"
        f"<td class=\"num\">{r['cap']:.0f}</td><td class=\"num\">{r['applied']:.1f}</td></tr>" for r in discipline["ledger"])
    ledger_section = (
        "<section><h2>Penalty ledger</h2>"
        f"<p class=\"muted\">Engagement factor {discipline['engagement']:.2f} \u00b7 penalties "
        f"{discipline['penalty_total']:.1f} points \u00b7 discipline score {discipline['score']:.1f} / 100</p>"
        "<table><thead><tr><th>Penalty</th><th class=\"num\">Count</th><th class=\"num\">Per unit</th>"
        f"<th class=\"num\">Cap</th><th class=\"num\">Applied</th></tr></thead><tbody>{ledger_rows}</tbody></table></section>"
    )

    body = "\n".join((header, pillar_section, splits_section, complexity_section, timeline_section, ledger_section))
    return _page(f"LiveDiamond v1 - {quest['id']} - {meta.get('label', '')}", body)


def render_compare_html(comparison: Mapping[str, Any]) -> str:
    rows = comparison["rows"]
    warnings = "".join(f"<div class=\"chip\">\u26a0 {_e(w)}</div> " for w in comparison["warnings"])
    header = (f"<header><h1>LiveDiamond v1 leaderboard</h1><div class=\"muted\">{len(rows)} runs</div>"
              f"<div class=\"legend\">{warnings}</div></header>")
    table_rows = "".join(
        f"<tr><td class=\"num\">{r['rank']}</td><td>{_e(r['label'])}</td><td class=\"num\"><b>{r['total']}</b></td>"
        f"<td>{_e(r['grade'])}</td>"
        + "".join(f"<td class=\"num\">{r['pillars'][k]:.0f}</td>" for k, _, _ in PILLARS)
        + f"<td class=\"num\">{r['milestones_reached']}/{r['milestones_total']}</td>"
        f"<td class=\"num\">{format_duration(r['completion_time_s'])}</td><td class=\"num\">{r['deaths']}</td>"
        f"<td>{'yes' if r['valid'] else 'no'}</td></tr>" for r in rows)
    ranking = (
        "<section><h2>Ranking</h2><div class=\"scroll\"><table><thead><tr><th class=\"num\">#</th><th>Model</th>"
        "<th class=\"num\">Total</th><th>Grade</th><th class=\"num\">Completion</th><th class=\"num\">Time</th>"
        "<th class=\"num\">Complexity</th><th class=\"num\">Discipline</th><th class=\"num\">Milestones</th>"
        "<th class=\"num\">Finished in</th><th class=\"num\">Deaths</th><th>Valid</th></tr></thead>"
        f"<tbody>{table_rows}</tbody></table></div></section>"
    )
    shown = rows[:3]  # three series keep every colour pair distinguishable
    series = [(r["label"], f"s{i + 1}", [r["pillars"][k] / mx for k, _, mx in PILLARS]) for i, r in enumerate(shown)]
    legend = "".join(f"<span><span class=\"dot\" style=\"background:var(--s{i + 1})\"></span> {_e(r['label'])}</span>"
                     for i, r in enumerate(shown))
    radar = (f"<section><h2>Pillar shares, top {len(shown)}</h2><div class=\"legend\">{legend}</div>"
             f"<div style=\"max-width:460px\">{_radar(series)}</div></section>")
    split_head = "".join(f"<th class=\"num\">{_e(r['label'])}</th>" for r in rows)
    split_rows = ""
    for mid in comparison["milestones"]:
        cells = ""
        for r in rows:
            t = r["splits"].get(mid)
            best = t is not None and t == comparison["best_splits"][mid]
            cells += f"<td class=\"num\">{'<b>\u2605 ' if best else ''}{format_duration(t)}{'</b>' if best else ''}</td>"
        split_rows += f"<tr><td>{_e(mid)}</td>{cells}</tr>"
    splits = ("<section><h2>Split times (\u2605 best)</h2><div class=\"scroll\"><table><thead><tr><th>Milestone</th>"
              f"{split_head}</tr></thead><tbody>{split_rows}</tbody></table></div></section>")
    return _page("LiveDiamond v1 leaderboard", "\n".join((header, ranking, radar, splits)))
