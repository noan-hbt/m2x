"""Render a portable, offline Frontier Board document."""

import html
import json
from pathlib import Path


def esc(value):
    """Escape text and attributes, including publication-sensitive URL slashes."""
    return html.escape(str(value), quote=True).replace("/", "&#47;")


def embed_json(obj) -> str:
    text = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    for character, replacement in (
        ("<", "\\u003c"), (">", "\\u003e"), ("&", "\\u0026"),
        ("\u2028", "\\u2028"), ("\u2029", "\\u2029"), ("//", "\\/\\/"),
    ):
        text = text.replace(character, replacement)
    return text


SHELL = """
<nav aria-label="Board sections">
  <a href="#evolution">01 Evolution</a><a href="#pareto">02 Efficiency</a>
  <a href="#leaderboard">03 Leaderboard</a><a href="#diagnostics">04 Diagnostics</a>
  <a href="#arena">05 Live Arena</a>
</nav>
<main>
  <div id="kpis" class="kpis" aria-label="Key performance indicators"></div>
  <div id="warnings"></div>
  <section id="evolution">
    <div class="section-heading"><div><p class="eyebrow">01 / FRONTIER PROGRESS</p>
      <h2>Evolution timeline <span class="demo-mark"></span></h2></div>
      <p>Every checkpoint. Every trade-off.</p></div>
    <div class="controls">
      <label>Metric <select id="timeline-metric"></select></label>
      <label>Series <select id="timeline-series">
        <option value="best">Best per version</option><option value="quant">By quant</option>
        <option value="gbnf">By GBNF</option><option value="family">By family</option>
      </select></label>
      <label class="check"><input type="checkbox" id="timeline-zoom"> Zoom to data</label>
      <span id="metric-direction" class="muted"></span>
    </div>
    <div id="timeline-filters" class="filters"></div>
    <div id="timeline-chart" class="chart"></div><ol id="milestones" class="milestones"></ol>
  </section>
  <section id="pareto">
    <div class="section-heading"><div><p class="eyebrow">02 / INTELLIGENCE × EFFICIENCY</p>
      <h2>Pareto frontier <span class="demo-mark"></span></h2></div>
      <p>Find the best capability for your budget.</p></div>
    <div class="controls">
      <label>Y axis <select id="pareto-y"></select></label>
      <label>X axis <select id="pareto-x"></select></label>
      <span id="pareto-hidden" class="muted"></span>
    </div>
    <div id="pareto-chart" class="chart"></div><div id="pareto-legend" class="legend"></div>
  </section>
  <section id="leaderboard">
    <div class="section-heading"><div><p class="eyebrow">03 / THE COMPLETE PICTURE</p>
      <h2>Model leaderboard <span class="demo-mark"></span></h2></div>
      <p id="model-count"></p></div>
    <div class="controls">
      <label class="search-label">Search models <input id="search" type="search"
        placeholder="Name, family, quant, tags, notes…"></label>
      <button id="clear-pins" type="button">Clear pins</button>
      <button id="csv-export" type="button">Download CSV</button>
      <button id="md-export" type="button">Copy Markdown</button>
    </div>
    <div id="leaderboard-filters" class="filters"></div>
    <p class="muted">Pin up to six models to compare below. Pins survive search and filters.</p>
    <div id="leaderboard-table" class="table-scroll"></div>
    <p id="export-status" role="status" aria-live="polite"></p>
    <textarea id="copy-fallback" aria-label="Markdown export; select and copy" hidden></textarea>
  </section>
  <section id="diagnostics">
    <div class="section-heading"><div><p class="eyebrow">04 / UNDER THE SCORE</p>
      <h2>Capability diagnostics <span class="demo-mark"></span></h2></div>
      <p>Inspect strengths, failure modes, and paired deltas.</p></div>
    <div id="compare-chips" class="legend"></div>
    <div class="diagnostic-grid">
      <article><h3>Capability radar</h3><div id="radar-chart" class="chart"></div></article>
      <article><h3>Difficulty scaling</h3><div id="difficulty-chart" class="chart"></div></article>
    </div>
    <article><h3>Failure taxonomy</h3><p class="muted">Categories overlap and do not sum to 100%.</p>
      <div id="taxonomy-chart" class="chart"></div></article>
    <article><div class="controls"><h3>Model × axis heatmap</h3>
      <label class="check"><input type="checkbox" id="heatmap-pinned"> Pinned first</label>
      <button type="button" id="heatmap-reset">Reset lineage order</button></div>
      <div id="heatmap" class="table-scroll"></div></article>
    <article><h3>Head-to-head</h3><div class="controls">
      <label>Model A <select id="compare-a"></select></label>
      <label>Model B <select id="compare-b"></select></label></div>
      <p class="muted">Paired scenario deltas, B − A. Single-axis deltas rest on about ten scenarios.</p>
      <div id="head-to-head"></div></article>
  </section>
  <section id="arena">
    <div class="section-heading"><div><p class="eyebrow">05 / LIVE WORLD PERFORMANCE</p>
      <h2>LiveDiamond v1 Arena <span class="demo-mark"></span></h2></div>
      <p>Milestones, pace, and discipline.</p></div>
    <div id="arena-content"></div>
  </section>
</main>
<footer id="methodology"></footer>
<div id="tooltip" role="tooltip" hidden></div>
"""


def render_html(snapshot) -> str:
    assets = Path(__file__).parent / "assets"
    title = ("[DEMO] " if snapshot.get("demo") else "") + snapshot["title"]
    notice = ""
    if snapshot.get("demo"):
        notice = '<div class="demo-banner">' + esc(snapshot["demo_notice"]) + "</div>"
    header = (
        '<header><div><p class="eyebrow">M2X / BENCHMARK INTELLIGENCE</p><h1>'
        + esc(snapshot["title"]) + '</h1><p class="muted">Generated '
        + esc(snapshot["generated_at"]) + ' · Offline, self-contained benchmark analytics</p>'
        + '</div><button id="theme-toggle" type="button" aria-pressed="false">Light theme</button></header>'
    )
    return "".join((
        '<!doctype html>\n<html lang="en" data-theme="dark"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; "
        "style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:\">",
        '<title>', esc(title), '</title><style>', assets.joinpath("style.css").read_text(encoding="utf-8"),
        '</style></head><body>', notice, header, SHELL,
        '<script type="application/json" id="board-data">', embed_json(snapshot), '</script>',
        '<script>', assets.joinpath("app.js").read_text(encoding="utf-8"), '</script></body></html>\n',
    ))
