/* Pure helpers stay usable in Node without a DOM. */
"use strict";

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, character => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  })[character]);
}

function csvCell(value) {
  if (value == null) return "";
  let text = String(value);
  if (typeof value !== "number" && /^[=+\-@\t\r]/.test(text)) text = "'" + text;
  return /[",\r\n]/.test(text) ? '"' + text.replace(/"/g, '""') + '"' : text;
}

function mdCell(value) {
  return String(value ?? "–").replace(/\\/g, "\\\\").replace(/[|`\[\]]/g, "\\$&")
    .replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]/g, " ");
}

// Round axis ticks (1, 2, 2.5 or 5 times a power of ten) inside [min, max].
function niceTicks(min, max, count = 5) {
  const raw = (max - min || 1) / count;
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].find(factor => factor * magnitude >= raw * (1 - 1e-9)) * magnitude;
  const decimals = (String(Number(step.toPrecision(12))).split(".")[1] || "").length;
  const ticks = [];
  for (let index = Math.ceil(min / step - 1e-9); index * step <= max + step * 1e-9; index++) {
    ticks.push({value: index * step, label: (index * step).toFixed(decimals)});
  }
  return ticks;
}

function sortRows(rows, key, descending = false) {
  const getter = typeof key === "function" ? key : row => key.split(".").reduce((o, k) => o?.[k], row);
  const direction = descending === true || descending === "desc" ? -1 : 1;
  return rows.map((row, index) => ({row, index})).sort((a, b) => {
    const av = getter(a.row), bv = getter(b.row);
    if (av == null || bv == null) {
      if (av == null && bv != null) return 1;
      if (bv == null && av != null) return -1;
    } else {
      const compared = typeof av === "number" && typeof bv === "number" ? av - bv :
        String(av).localeCompare(String(bv));
      if (compared) return compared * direction;
    }
    return String(a.row.name ?? "").localeCompare(String(b.row.name ?? "")) || a.index - b.index;
  }).map(item => item.row);
}

function stepPath(points, xLowerBetter = true) {
  if (!points.length) return "";
  const ordered = xLowerBetter ? points : points.slice().reverse();
  return ordered.map((point, index) => index ? `H${point[0]}V${point[1]}` :
    `M${point[0]},${point[1]}`).join(" ");
}

function monotonePath(points) {
  // Fritsch-Carlson slopes, with a circle limiter preventing segment overshoot.
  if (!points.length) return "";
  if (points.length === 1) return `M${points[0][0]},${points[0][1]}`;
  const slopes = points.slice(1).map((p, i) => (p[1] - points[i][1]) / (p[0] - points[i][0]));
  const tangents = points.map((_, i) => i === 0 ? slopes[0] : i === points.length - 1 ?
    slopes[slopes.length - 1] : (slopes[i - 1] + slopes[i]) / 2);
  slopes.forEach((slope, i) => {
    if (!Number.isFinite(slope) || slope === 0) {
      tangents[i] = tangents[i + 1] = 0;
      return;
    }
    if (tangents[i] / slope < 0) tangents[i] = 0;
    if (tangents[i + 1] / slope < 0) tangents[i + 1] = 0;
    const a = tangents[i] / slope, b = tangents[i + 1] / slope;
    const magnitude = Math.hypot(a, b);
    if (magnitude > 3) {
      tangents[i] = 3 * a * slope / magnitude;
      tangents[i + 1] = 3 * b * slope / magnitude;
    }
  });
  let path = `M${points[0][0]},${points[0][1]}`;
  points.slice(1).forEach((p, i) => {
    const previous = points[i], dx = (p[0] - previous[0]) / 3;
    path += ` C${previous[0] + dx},${previous[1] + dx * tangents[i]}` +
      ` ${p[0] - dx},${p[1] - dx * tangents[i + 1]} ${p[0]},${p[1]}`;
  });
  return path;
}

if (typeof module !== "undefined") {
  module.exports = {esc, csvCell, mdCell, sortRows, stepPath, monotonePath, niceTicks};
}

if (typeof document !== "undefined") {
  (() => {
    const $ = id => document.getElementById(id);
    const board = JSON.parse($("board-data").textContent);
    const models = board.models;
    const modelById = new Map(models.map(model => [model.id, model]));
    const axes = Object.keys(board.axes);
    const eligible = models.filter(model => model.eligible);
    const colors = Array.from({length: 8}, (_, i) => `var(--series-${i + 1})`);
    const families = [...new Set(models.map(model => model.family))];
    const familyColor = model => colors[families.indexOf(model.family)] || "#888888";
    const demoBadge = board.demo ? '<span class="badge demo">DEMO</span>' : "";
    const metrics = {
      diamond: "Diamond Score", strict: "Strict rate", goal: "Goal rate",
      world_cf: "World CF twins", chat_cf: "Chat CF twins", halluc: "Hallucination rate",
      dsl: "DSL valid", hard: "L3 + L4 hard tier average", l4: "L4 strict", live: "LiveDiamond score"
    };
    const xLabels = {
      size_gb: "Model size (GB)", avg_turn_ms: "Avg turn latency (ms)",
      tok_per_s: "Throughput (tok/s)", avg_turns: "Avg turns"
    };
    const state = {
      sort: "diamond", descending: true, search: "", filters: {}, timelineFilters: {},
      pins: new Map(), hidden: new Set(), heatmapAxis: null, runPins: new Set(),
      quest: board.live.primary_quest || board.live.quests[0]?.key
    };
    let tips = [];

    function fmt(value, digits = 1) {
      return value == null ? "–" : Number(value).toLocaleString("en-US", {
        minimumFractionDigits: digits, maximumFractionDigits: digits
      });
    }

    function metricValue(value, key) {
      return value == null ? "–" : fmt(value * (key === "diamond" || key === "live" ? 1 : 100)) +
        (key === "diamond" || key === "live" ? "" : "%");
    }

    function ciText(interval, key) {
      return interval ? `${metricValue(interval[0], key)}–${metricValue(interval[1], key)}` : "CI unavailable";
    }

    function gbnf(model) { return model.gbnf == null ? "Unknown" : model.gbnf ? "On" : "Off"; }
    function getX(model, key) { return key in model.speed ? model.speed[key] : model[key]; }
    function value(model, key) {
      return key in model.metrics ? model.metrics[key] : key in model.speed ? model.speed[key] : model[key];
    }

    function badges(model) {
      return (model.reference ? '<span class="badge">REFERENCE</span>' : "") +
        (model.partial ? '<span class="badge">PARTIAL ' +
          `${esc(model.scenarios_n)}/${esc(board.reference_set_size)}</span>` : "") +
        (model.provenance === "demo" ? '<span class="badge demo">DEMO</span>' : "") +
        (model.provenance === "dry_run" ? '<span class="badge">DRY RUN</span>' : "");
    }

    function runBadges(run) {
      return (run.provenance === "demo" ? '<span class="badge demo">DEMO</span>' : "") +
        (run.provenance === "dry_run" ? '<span class="badge">DRY RUN</span>' : "") +
        (!run.valid ? '<span class="badge">INVALID</span>' : "") +
        (run.status === "running" ? '<span class="badge">RUNNING</span>' : "");
    }

    function tip(content) {
      const index = tips.push(demoBadge + content) - 1;
      return `tabindex="0" data-tip="${index}"`;
    }

    function modelTip(model) {
      let html = `<strong>${esc(model.name)}</strong>${badges(model)}`;
      html += `<p>${esc(model.family)} · ${esc(model.version || "Unversioned")} · ` +
        `${esc(model.quant || "Unknown quant")} · GBNF ${esc(gbnf(model))}</p><div class="tip-grid">`;
      for (const [key, label] of Object.entries(metrics)) {
        html += `<span>${esc(label)}</span><span>${esc(metricValue(model.metrics[key], key))}</span>`;
      }
      for (const [label, val] of [
        ["Size (GB)", model.size_gb], ["Parameters (B)", model.params_b],
        ["Avg latency (ms)", model.speed.avg_turn_ms], ["p95 latency (ms)", model.speed.p95_turn_ms],
        ["tok/s", model.speed.tok_per_s], ["Scenarios", model.scenarios_n], ["Episodes", model.episodes_n]
      ]) html += `<span>${esc(label)}</span><span>${esc(fmt(val))}</span>`;
      html += `</div><p>DSL: ${esc(model.sources.dsl)}; derived = every turn parsed, scenario mean.</p>`;
      html += '<p>Throughput: per request, includes prompt processing.</p>';
      if (model.live) html += `<p>Live mean ${esc(fmt(model.live.mean))}; best ${esc(fmt(model.live.best))}` +
        `; n=${esc(model.live.n_runs)}</p>`;
      if (model.notes) html += `<p>${esc(model.notes)}</p>`;
      if (model.tags?.length) html += `<p>${esc(model.tags.join(" · "))}</p>`;
      return html;
    }

    function options(items, selected) {
      return Object.entries(items).map(([key, label]) =>
        `<option value="${esc(key)}"${key === selected ? " selected" : ""}>${esc(label)}</option>`).join("");
    }

    function empty() { return '<div class="empty">No DiamondBench models loaded.</div>'; }
    function pinColor(model) { return colors[state.pins.get(model.id) ?? 0]; }

    function addPin(id) {
      if (!id || state.pins.has(id) || state.pins.size >= 6) return;
      let slot = 0;
      while ([...state.pins.values()].includes(slot)) slot++;
      state.pins.set(id, slot);
    }

    addPin(board.kpis.sota_id);
    addPin(board.kpis.baseline_id);
    const sota = modelById.get(board.kpis.sota_id);
    if (sota) {
      const earlier = eligible.filter(model => model.order != null && model.order < sota.order);
      const previousOrder = Math.max(...earlier.map(model => model.order));
      addPin(sortRows(earlier.filter(model => model.order === previousOrder), "metrics.diamond", true)[0]?.id);
    }

    function renderKpis() {
      const kpi = board.kpis, best = modelById.get(kpi.sota_id), base = modelById.get(kpi.baseline_id);
      const halluc = modelById.get(kpi.halluc_id);
      const bestRun = board.live.runs.find(run => run.id === kpi.best_run_id);
      const tiles = [
        ["Current SOTA", best?.name || "–", best ? `${best.family} · ${best.quant || "Unknown quant"}` :
          "No comparable eligible models", true],
        ["Best Diamond Score", metricValue(best?.metrics.diamond, "diamond"), best ?
          `95% CI ${ciText(best.ci.diamond, "diamond")}` : "No comparable eligible models"],
        ["Frontier improvement", kpi.improvement == null ? "–" : `+${fmt(kpi.improvement)} pts`,
          kpi.improvement == null ? "Needs two distinct lineage orders" : `from ${base.name} to ${best.name}`],
        ["Lowest hallucination", metricValue(halluc?.metrics.halluc, "halluc"), halluc ?
          `${halluc.name}${kpi.halluc_ties ? ` +${kpi.halluc_ties} tied` : ""}` : "No eligible hallucination data"]
      ];
      if (bestRun) tiles.push(["Best LiveDiamond", fmt(bestRun.total, 0),
        `${bestRun.label} · Grade ${bestRun.grade} · ${bestRun.quest_key}`]);
      tiles.push(["Models / episodes", `${fmt(kpi.models_n, 0)} / ${fmt(kpi.episodes_n, 0)}`,
        `Evaluated · +${kpi.references_n} reference${kpi.references_n === 1 ? "" : "s"}`]);
      $("kpis").innerHTML = tiles.map(([label, main, note, name]) =>
        `<article class="kpi"><div class="kpi-label">${esc(label)} ${demoBadge}</div>` +
        `<div class="kpi-value${name ? " name" : ""}">${esc(main)}</div>` +
        `<div class="kpi-note">${esc(note)}</div></article>`).join("");
      $("warnings").innerHTML = board.warnings.length ?
        `<details><summary>${board.warnings.length} data warning${board.warnings.length === 1 ? "" : "s"}</summary>` +
        `<ul>${board.warnings.map(warning => `<li>${esc(warning)}</li>`).join("")}</ul></details>` : "";
      document.querySelectorAll(".demo-mark").forEach(element => { element.innerHTML = demoBadge; });
    }

    const filterValues = {
      family: [...new Set(models.map(model => model.family || "Unknown"))],
      quant: [...new Set(models.map(model => model.quant || "Unknown"))],
      gbnf: ["On", "Off", "Unknown"]
    };

    function renderFilters(container, filterState) {
      $(container).innerHTML = Object.entries(filterValues).map(([field, values]) =>
        `<div class="filter-group"><span>${esc(field === "gbnf" ? "GBNF" : field)}</span>` +
        values.map((label, index) => `<button type="button" class="pill" data-field="${field}" ` +
          `data-index="${index}" aria-pressed="${filterState[field]?.has(label) || false}">` +
          `${esc(label)}</button>`).join("") +
        '</div>').join("");
    }

    function passes(model, filters) {
      return Object.entries(filters).every(([field, selected]) => !selected.size || selected.has(
        field === "gbnf" ? gbnf(model) : model[field] || "Unknown"));
    }

    function filterHandler(container, filters, render) {
      $(container).addEventListener("click", event => {
        const button = event.target.closest("button[data-field]");
        if (!button) return;
        const field = button.dataset.field, label = filterValues[field][Number(button.dataset.index)];
        const group = filters[field] || (filters[field] = new Set());
        group.has(label) ? group.delete(label) : group.add(label);
        renderFilters(container, filters);
        render();
      });
    }

    function svgOpen(width, height, label, extra = "") {
      return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(label)}" ${extra}>`;
    }

    function grid(width, height, left, top, bottom, min, max, digits = 0) {
      let html = "";
      for (let i = 0; i <= 4; i++) {
        const y = top + (height - top - bottom) * i / 4;
        html += `<line class="grid" x1="${left}" x2="${width - 25}" y1="${y}" y2="${y}"/>` +
          `<text x="${left - 10}" y="${y + 4}" text-anchor="end">${esc(fmt(max - (max - min) * i / 4, digits))}</text>`;
      }
      return html;
    }

    function segments(items, available) {
      const groups = []; let current = [];
      for (const item of items) {
        if (available(item)) current.push(item);
        else if (current.length) { groups.push(current); current = []; }
      }
      if (current.length) groups.push(current);
      return groups;
    }

    function renderTimeline() {
      if (!models.length) { $("timeline-chart").innerHTML = empty(); return; }
      const key = $("timeline-metric").value || "diamond";
      const mode = $("timeline-series").value || "best";
      $("metric-direction").textContent = key === "halluc" ? "↓ lower is better" : "↑ higher is better";
      const candidates = models.filter(model => !model.reference && passes(model, state.timelineFilters));
      const orders = [...new Set(candidates.filter(model => model.order != null)
        .map(model => model.order))].sort((a, b) => a - b);
      const unversioned = candidates.some(model => model.order == null);
      const width = 1120, height = 385, left = 55, top = 25, bottom = 55;
      const position = model => model.order == null ? orders.length : orders.indexOf(model.order);
      const count = orders.length + (unversioned ? 1 : 0);
      const x = model => left + 20 + position(model) * (width - left - 65) / Math.max(1, count - 1);
      const scaled = model => model.metrics[key] == null ? null : model.metrics[key] * (key === "diamond" ? 1 : 100);
      let min = 0, max = 100;
      if ($("timeline-zoom").checked) {
        const values = candidates.flatMap(model => [scaled(model), ...(model.ci[key] || []).map(
          item => item * (key === "diamond" ? 1 : 100))]).filter(item => item != null);
        if (values.length) {
          min = Math.max(0, Math.floor(Math.min(...values) / 5) * 5 - 5);
          max = Math.min(100, Math.ceil(Math.max(...values) / 5) * 5 + 5);
          if (min === max) { min = Math.max(0, min - 5); max = Math.min(100, max + 5); }
        }
      }
      const y = value => height - bottom - (value - min) / (max - min) * (height - top - bottom);
      const groupKey = model => mode === "best" ? "Best per version" : mode === "gbnf" ? `GBNF ${gbnf(model)}` :
        model[mode] || "Unknown";
      const groupNames = [...new Set(candidates.filter(model => !model.partial && model.order != null).map(groupKey))];
      let html = svgOpen(width, height, metrics[key] + " across versions",
        groupNames.length > 3 ? 'class="many-series"' : "");
      html += grid(width, height, left, top, bottom, min, max);
      const firsts = orders.map(order => candidates.find(item => item.order === order));
      firsts.forEach(model => {
        const label = model.version || model.order;
        html += `<text x="${x(model)}" y="${height - 24}" text-anchor="middle">${esc(label)}</text>`;
        // Quantizations ranked separately share a version: add a short quant (Q4s = Q4 sensitive).
        if (model.quant && firsts.filter(item => (item.version || item.order) === label).length > 1) {
          const short = model.quant.split("_")[0] + (model.quant.includes("sens") ? "s" : "");
          html += `<text x="${x(model)}" y="${height - 9}" text-anchor="middle">${esc(short)}</text>`;
        }
      });
      if (unversioned) html += `<text x="${x({order: null})}" y="${height - 24}" ` +
        'text-anchor="middle">Unversioned</text>';
      const markers = []; let runningBest = -Infinity;
      const annotated = new Set();
      // A version keeps its milestone even when another variant of it carries the line.
      const milestoneAt = order => [...new Set(candidates.filter(item => item.order === order &&
        item.milestone).map(item => item.milestone))].join(" · ");
      groupNames.forEach((name, index) => {
        const color = colors[index % colors.length];
        const selected = orders.map(order => sortRows(candidates.filter(model => !model.partial &&
          model.order === order && groupKey(model) === name), "metrics.diamond", true)[0] || null);
        html += `<g class="series" aria-label="${esc(name)}">`;
        segments(selected, model => model && scaled(model) != null && model.ci[key]).forEach(group => {
          if (group.length < 2) return;
          const upper = group.map(model => [x(model), y(model.ci[key][1] * (key === "diamond" ? 1 : 100))]);
          const lower = group.map(model => [x(model), y(model.ci[key][0] * (key === "diamond" ? 1 : 100))]);
          const back = monotonePath(lower.slice().reverse()).replace(/^M/, "L");
          html += `<path class="band" fill="${color}" d="${monotonePath(upper)} ${back} Z"/>`;
        });
        segments(selected, model => model && scaled(model) != null).forEach(group => {
          const path = monotonePath(group.map(model => [x(model), y(scaled(model))]));
          html += `<path class="line" stroke="${color}" d="${path}"/>`;
        });
        let previous = null;
        selected.forEach(model => {
          if (!model || scaled(model) == null) { previous = null; return; }
          const delta = previous == null ? null : scaled(model) - scaled(previous);
          const change = delta == null ? "–" : `${delta >= 0 ? "+" : ""}${fmt(delta)}`;
          const content = modelTip(model) + `<p>${esc(metrics[key])}: ${esc(metricValue(model.metrics[key], key))}` +
            `; 95% CI ${esc(ciText(model.ci[key], key))}; change ${esc(change)} pp</p>`;
          html += `<circle class="hit" cx="${x(model)}" cy="${y(scaled(model))}" ` +
            `r="5" fill="${color}" ${tip(content)}/>`;
          let annotation = annotated.has(model.order) ? "" : milestoneAt(model.order);
          annotated.add(model.order);
          if (mode === "best" && model.metrics.diamond > runningBest) {
            runningBest = model.metrics.diamond;
            annotation = annotation ? `${annotation} · New SOTA` : "New SOTA";
          }
          if (annotation) {
            markers.push(`${model.version || model.name}: ${annotation}`);
            html += `<text x="${x(model)}" y="${Math.max(14, y(scaled(model)) - 13)}" ` +
              `text-anchor="middle">${markers.length}</text>`;
          }
          previous = model;
        });
        html += "</g>";
      });
      candidates.forEach(model => {
        if (scaled(model) == null) return;
        html += `<circle class="hit" cx="${x(model)}" cy="${y(scaled(model))}" r="${model.partial ? 4 : 2.5}" ` +
          `fill="${model.partial ? "var(--page)" : familyColor(model)}" stroke="${familyColor(model)}" ` +
          `opacity="${model.partial ? 1 : .35}" ${tip(modelTip(model))}/>`;
      });
      html += "</svg>";
      $("timeline-chart").innerHTML = html + '<div class="legend">' + groupNames.map((name, i) =>
        '<span class="legend-item">' +
        `<span class="swatch" style="background:${colors[i % 8]}"></span>${esc(name)}</span>`
      ).join("") + "</div>";
      $("milestones").innerHTML = markers.map(marker => `<li>${esc(marker)}</li>`).join("");
    }

    function marker(model, x, y, color, filled, size = 6) {
      const fill = filled ? color : "var(--page)";
      const common = `fill="${fill}" stroke="${color}" stroke-width="1.7"`;
      let shape;
      switch (model.quant) {
        case "Q8_0": shape = `<circle cx="${x}" cy="${y}" r="${size}" ${common}/>`; break;
        case "Q6_K":
          shape = `<path d="M${x},${y-size-1}l${size+1},${size+1}` +
            `l-${size+1},${size+1}l-${size+1},-${size+1}Z" ${common}/>`;
          break;
        case "Q5_K_M":
          shape = `<rect x="${x-size}" y="${y-size}" width="${size*2}" height="${size*2}" ${common}/>`;
          break;
        case "Q4_K_M": shape = `<path d="M${x},${y-size-1}l${size+1},${size*2+1}h-${size*2+2}Z" ${common}/>`; break;
        case "Q4_K_M_sens_Q6K":
          shape = `<path d="M${x},${y+size+1}l${size+1},-${size*2+1}h-${size*2+2}Z" ${common}/>`;
          break;
        default:
          shape = `<path d="M${x-size},${y-size}l${size*2},${size*2}m0,-${size*2}l-${size*2},${size*2}" ` +
            `stroke="${color}" stroke-width="2"/>`;
      }
      if (model.gbnf) shape += `<circle cx="${x}" cy="${y}" r="${size+4}" fill="none" stroke="${color}"/>`;
      return shape;
    }

    function renderPareto() {
      if (!models.length) { $("pareto-chart").innerHTML = empty(); return; }
      const xKey = $("pareto-x").value || "size_gb", yKey = $("pareto-y").value || "diamond";
      const points = eligible.filter(model => getX(model, xKey) != null && model.metrics[yKey] != null);
      const hidden = eligible.length - points.length;
      $("pareto-hidden").textContent = hidden ? `${hidden} model${hidden === 1 ? "" : "s"} hidden: ` +
        `no ${xLabels[xKey]} or ${metrics[yKey]} data` : "";
      if (!points.length) {
        $("pareto-chart").innerHTML = '<div class="empty">No comparable models have both selected axes.</div>';
        return;
      }
      const width = 1120, height = 410, left = 60, top = 30, bottom = 65;
      const xValues = points.map(model => getX(model, xKey));
      const xmin = Math.min(...xValues) * .85, xmax = Math.max(...xValues) * 1.08;
      const ymax = yKey === "live" ? 1000 : 100;
      const x = model => left + (getX(model, xKey) - xmin) / (xmax - xmin || 1) * (width - left - 45);
      const y = model => height - bottom - model.metrics[yKey] *
        (yKey === "diamond" || yKey === "live" ? 1 : 100) / ymax * (height - top - bottom);
      const frontier = board.pareto[`${yKey}|${xKey}`] || [];
      const frontierSet = new Set(frontier);
      let html = svgOpen(width, height, `${metrics[yKey]} versus ${xLabels[xKey]}`);
      html += grid(width, height, left, top, bottom, 0, ymax);
      for (const {value: tick, label} of niceTicks(xmin, xmax)) {
        const pos = left + (tick - xmin) / (xmax - xmin || 1) * (width - left - 45);
        html += `<text x="${pos}" y="${height - 43}" text-anchor="middle">${esc(label)}</text>`;
      }
      const frontierModels = frontier.map(id => modelById.get(id)).filter(model => points.includes(model));
      const frontierPath = stepPath(frontierModels.map(model => [x(model), y(model)]), xKey !== "tok_per_s");
      html += '<path class="line" stroke="var(--series-3)" stroke-dasharray="5 5" ' +
        `d="${frontierPath}"/>`;
      const occupied = [];
      points.forEach(model => {
        const front = frontierSet.has(model.id), px = x(model), py = y(model);
        html += `<g class="hit" opacity="${front ? 1 : .4}" ${tip(modelTip(model))}>` +
          marker(model, px, py, familyColor(model), front) + "</g>";
        if (front) {
          const label = model.version + (model.quant ? ` ${model.quant}` : "");
          const box = [px + 10, py - 18, label.length * 6.4, 15];
          const overlaps = occupied.some(b => box[0] < b[0]+b[2] && box[0]+box[2] > b[0] &&
            box[1] < b[1]+b[3] && box[1]+box[3] > b[1]);
          if (box[0] + box[2] < width - 10 && !overlaps) {
            occupied.push(box);
            html += `<text x="${box[0]}" y="${py - 7}">${esc(label)}</text>`;
          }
        }
      });
      html += `<text x="${width - 30}" y="${height-7}" text-anchor="end">${esc(xLabels[xKey])} · ` +
        `${xKey === "tok_per_s" ? "better →" : "← better"}</text>`;
      html += `<text x="${left}" y="15">${esc(metrics[yKey])} · better ↑</text></svg>`;
      $("pareto-chart").innerHTML = html;
      $("pareto-legend").innerHTML = families.map((family, index) =>
        '<span class="legend-item">' +
        `<span class="swatch" style="background:${colors[index] || "#888888"}"></span>${esc(family)}</span>`
      ).join("") + '<span>○ Q8_0 · ◇ Q6_K · □ Q5_K_M · △ Q4_K_M · ' +
        '▽ Q4_K_M_sens_Q6K · × other · outer ring: GBNF</span>';
    }

    const columns = [
      ["rank", "Rank"], ["name", "Model"], ["family", "Family"], ["version", "Version"],
      ["quant", "Quant"], ["gbnf", "GBNF"], ["diamond", "Diamond"], ["strict", "Strict"],
      ["goal", "Goal"], ["world_cf", "World CF"], ["chat_cf", "Chat CF"], ["halluc", "Halluc"],
      ["dsl", "DSL"], ["js_parse_errors", "JS errors"], ["size_gb", "Size GB"],
      ["avg_turn_ms", "Latency ms"], ["tok_per_s", "tok/s"], ["live", "Live"]
    ];
    const lowBetter = new Set(["rank", "halluc", "js_parse_errors", "size_gb", "avg_turn_ms", "avg_turns"]);
    const textKeys = new Set(["name", "family", "version", "quant", "gbnf"]);

    function filteredRows() {
      const filtered = models.filter(model => passes(model, state.filters) &&
        [model.name, model.family, model.version, model.quant, model.notes, ...(model.tags || [])]
          .join(" ").toLocaleLowerCase().includes(state.search.toLocaleLowerCase()));
      return sortRows(filtered, model => value(model, state.sort), state.descending);
    }

    function spark(val, max, text) {
      const percent = val == null ? 0 : Math.min(100, Math.max(0, val / (max || 1) * 100));
      return `<span class="spark" style="--bar:${percent}%">${esc(text)}</span>`;
    }

    function renderLeaderboard() {
      const rows = filteredRows();
      $("model-count").textContent = `${rows.length} of ${models.length} models`;
      if (!models.length) { $("leaderboard-table").innerHTML = empty(); return; }
      let html = '<table><thead><tr><th scope="col">Pin</th>' + columns.map(([key, label], index) => {
        const sorted = state.sort === key;
        const order = sorted ? state.descending ? "descending" : "ascending" : "none";
        const arrow = sorted ? state.descending ? " ↓" : " ↑" : "";
        const align = textKeys.has(key) ? ' class="text"' : "";
        return `<th scope="col"${align} aria-sort="${order}"><button type="button" data-column="${index}">` +
          `${esc(label)}${arrow}</button></th>`;
      }).join("") + '</tr></thead><tbody>';
      rows.forEach(model => {
        const pinned = state.pins.has(model.id), disabled = !pinned && state.pins.size >= 6;
        const disabledReason = disabled ? 'disabled title="Unpin a model first; maximum six comparisons"' : "";
        html += `<tr><td><input type="checkbox" data-pin="${esc(model.id)}" aria-label="Pin ${esc(model.name)}" ` +
          `${pinned ? "checked" : ""} ${disabledReason}></td>`;
        columns.forEach(([key]) => {
          const val = value(model, key);
          if (key === "name") html += `<td class="text model-name" ${tip(modelTip(model))}>` +
            `${esc(model.name)}<small>${badges(model)}</small></td>`;
          else if (key === "rank") html += `<td>${model.reference ? "REF" : esc(model.rank ?? "–")}</td>`;
          else if (textKeys.has(key)) html += '<td class="text">' +
            `${esc(key === "gbnf" ? gbnf(model) : val || "–")}</td>`;
          else {
            const isMetric = key in metrics;
            const text = isMetric ? metricValue(val, key) : fmt(val, key === "js_parse_errors" ? 0 : 1);
            const max = isMetric ? key === "diamond" ? 100 : key === "live" ? 1000 : 1 :
              Math.max(1, ...rows.map(row => value(row, key) || 0));
            html += `<td>${key === "tok_per_s" ? esc(text) : spark(val, max, text)}</td>`;
          }
        });
        html += "</tr>";
      });
      $("leaderboard-table").innerHTML = html + "</tbody></table>";
    }

    function exportRows() {
      return filteredRows().map(model => ({
        rank: model.reference ? "REF" : model.rank, model: model.name, provenance: model.provenance,
        version: model.version, quant: model.quant, ...model.metrics, size_gb: model.size_gb,
        latency_ms: model.speed.avg_turn_ms, tok_per_s: model.speed.tok_per_s
      }));
    }

    function exportCsv() {
      const rows = exportRows();
      if (!rows.length) { $("export-status").textContent = "No filtered rows to export."; return; }
      const keys = Object.keys(rows[0]);
      const lines = [keys.map(csvCell).join(","), ...rows.map(row =>
        keys.map(key => csvCell(row[key])).join(","))];
      const text = "\ufeff" + lines.join("\r\n") + "\r\n";
      const url = URL.createObjectURL(new Blob([text], {type: "text/csv;charset=utf-8"}));
      const link = document.createElement("a");
      link.href = url; link.download = board.demo ? "frontier_board_DEMO.csv" : "frontier_board.csv";
      document.body.appendChild(link); link.click(); link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      $("export-status").textContent = `Downloaded ${rows.length} filtered rows.`;
    }

    async function exportMarkdown() {
      const rows = filteredRows();
      const keys = ["diamond", "strict", "goal", "world_cf", "chat_cf", "halluc", "dsl", "live"];
      const headers = ["Rank", "Model", "Version", "Quant", ...keys.map(key => metrics[key]), "Size GB", "Latency ms"];
      const lines = board.demo ? [board.demo_notice, ""] : [];
      lines.push("| " + headers.map(mdCell).join(" | ") + " |", "|" + headers.map(() => "---").join("|") + "|");
      rows.forEach(model => {
        const name = model.name + (model.provenance === "demo" ? " [DEMO]" : "") +
          (model.reference ? " [REF]" : "") + (model.partial ? " [PARTIAL]" : "");
        const cells = [model.reference ? "REF" : model.rank, name, model.version, model.quant,
          ...keys.map(key => metricValue(model.metrics[key], key)), fmt(model.size_gb), fmt(model.speed.avg_turn_ms)];
        lines.push("| " + cells.map(mdCell).join(" | ") + " |");
      });
      const text = lines.join("\n");
      try {
        await navigator.clipboard.writeText(text);
        $("export-status").textContent = `Copied ${rows.length} filtered rows as Markdown.`;
      } catch (_) {
        const textarea = $("copy-fallback");
        textarea.hidden = false; textarea.value = text; textarea.focus(); textarea.select();
        let copied = false;
        try { copied = document.execCommand("copy"); } catch (_) { /* Visible text remains copyable. */ }
        textarea.hidden = copied;
        $("export-status").textContent = copied ? "Markdown copied." : "Markdown selected below. Copy it manually.";
      }
    }

    function visiblePins() {
      return [...state.pins.keys()].filter(id => !state.hidden.has(id)).map(id => modelById.get(id));
    }

    function renderRadar(pinned) {
      if (!pinned.length) {
        $("radar-chart").innerHTML = '<div class="empty">Pin a model in the leaderboard</div>';
        return;
      }
      const size = 510, cx = 255, cy = 235, radius = 175;
      const point = (index, rate) => [cx + Math.sin(index / axes.length * Math.PI * 2) * radius * rate,
        cy - Math.cos(index / axes.length * Math.PI * 2) * radius * rate];
      let html = svgOpen(size, 470, "Capability radar across all benchmark axes");
      for (let ring = 1; ring <= 4; ring++) {
        const points = axes.map((_, i) => point(i, ring / 4).join(",")).join(" ");
        html += `<polygon points="${points}" class="grid" fill="none"/>`;
      }
      axes.forEach((axis, i) => {
        const [x, y] = point(i, 1), [tx, ty] = point(i, 1.15);
        html += `<line x1="${cx}" y1="${cy}" x2="${x}" y2="${y}" class="grid"/>`;
        const breakdown = `<strong>${esc(axis)} · ${esc(board.axes[axis])}</strong>` + pinned.map(model => {
          const row = model.per_axis[axis];
          return `<p>${esc(model.name)}: ${esc(metricValue(row?.strict, "strict"))}; ` +
            `${esc(ciText(row?.ci, "strict"))}; n=${esc(row?.n ?? "–")}</p>`;
        }).join("");
        html += `<text class="hit" x="${tx}" y="${ty + 4}" text-anchor="middle" ${tip(breakdown)}>${esc(axis)}</text>`;
      });
      pinned.forEach(model => {
        const points = axes.map((axis, index) => model.per_axis[axis]?.strict == null ? null :
          point(index, model.per_axis[axis].strict));
        const color = pinColor(model);
        if (points.every(Boolean)) html += `<polygon points="${points.map(p => p.join(",")).join(" ")}" ` +
          `fill="${color}" fill-opacity=".07" stroke="${color}" stroke-width="2"/>`;
        points.forEach((p, index) => {
          if (p) html += `<circle class="hit" cx="${p[0]}" cy="${p[1]}" r="3.5" fill="${color}" ${tip(
            `<strong>${esc(model.name)} · ${esc(axes[index])}</strong>` +
            `${esc(metricValue(model.per_axis[axes[index]].strict, "strict"))}`)}/>`;
        });
      });
      $("radar-chart").innerHTML = html + "</svg>";
    }

    function renderDifficulty(pinned) {
      if (!pinned.length) {
        $("difficulty-chart").innerHTML = '<div class="empty">Pin a model in the leaderboard</div>';
        return;
      }
      const width = 510, height = 470, left = 48, top = 60, bottom = 60;
      const tiers = ["L1", "L2", "L3", "L4"];
      const x = i => left + 30 + i * (width - left - 75) / 3;
      const y = rate => height - bottom - rate * (height - top - bottom);
      let html = svgOpen(width, height, "Strict success by difficulty tier");
      html += grid(width, height, left, top, bottom, 0, 100);
      tiers.forEach((tier, i) => {
        html += `<text x="${x(i)}" y="${height - 30}" text-anchor="middle">${tier}</text>`;
      });
      pinned.forEach(model => {
        const color = pinColor(model), items = tiers.map((tier, i) => ({row: model.per_tier[tier], i, tier}));
        segments(items, item => item.row?.strict != null).forEach(group => {
          const path = monotonePath(group.map(item => [x(item.i), y(item.row.strict)]));
          html += `<path class="line" stroke="${color}" d="${path}"/>`;
        });
        items.forEach(item => {
          if (item.row?.strict == null) return;
          const px = x(item.i), py = y(item.row.strict), ci = item.row.ci;
          if (ci) html += `<path d="M${px},${y(ci[0])}V${y(ci[1])}` +
            `M${px-4},${y(ci[0])}h8M${px-4},${y(ci[1])}h8" stroke="${color}" opacity=".7"/>`;
          html += `<circle class="hit" cx="${px}" cy="${py}" r="4" fill="${color}" ${tip(
            `<strong>${esc(model.name)} · ${item.tier}</strong>${esc(metricValue(item.row.strict, "strict"))}; ` +
            `95% CI ${esc(ciText(ci, "strict"))}; n=${esc(item.row.n)}`)}/>`;
        });
      });
      $("difficulty-chart").innerHTML = html + "</svg>";
    }

    function renderTaxonomy(pinned) {
      if (!pinned.length) {
        $("taxonomy-chart").innerHTML = '<div class="empty">Pin a model in the leaderboard</div>';
        return;
      }
      const taxonomy = {
        syntax: "Syntax", turn_order: "Turn order", loop: "Sterile loop",
        hallucination: "Hallucination", false_claim: "False claim", security: "Security",
        death: "Death", constraint: "Constraint", goal: "Goal"
      };
      if (pinned.some(model => (model.taxonomy.infra || 0) > 0)) taxonomy.infra = "Infrastructure";
      const width = 1120, height = 330, left = 55, top = 20, bottom = 70;
      let html = svgOpen(width, height, "Overlapping failure taxonomy rates");
      html += grid(width, height, left, top, bottom, 0, 100);
      const groupWidth = (width - left - 25) / Object.keys(taxonomy).length;
      const barWidth = Math.min(14, groupWidth / (pinned.length + 2));
      Object.entries(taxonomy).forEach(([key, label], index) => {
        const center = left + (index + .5) * groupWidth;
        html += `<text x="${center}" y="${height - 35}" text-anchor="middle">${esc(label)}</text>`;
        pinned.forEach((model, j) => {
          const val = model.taxonomy[key];
          if (val == null) return;
          const h = val * (height - top - bottom);
          html += `<rect class="hit" x="${center + (j - pinned.length / 2) * barWidth}" y="${height-bottom-h}" ` +
            `width="${barWidth-1}" height="${Math.max(1,h)}" fill="${pinColor(model)}" ${tip(
              `<strong>${esc(model.name)}</strong>${esc(label)}: ${esc(metricValue(val, "strict"))}`)}/>`;
        });
      });
      $("taxonomy-chart").innerHTML = html + "</svg>";
    }

    function renderHeatmap() {
      if (!models.length) { $("heatmap").innerHTML = empty(); return; }
      let rows = models.slice();
      if (state.heatmapAxis) rows = sortRows(rows, model => state.heatmapAxis === "diamond" ?
        model.metrics.diamond : model.per_axis[state.heatmapAxis]?.strict, true);
      if ($("heatmap-pinned").checked) rows.sort((a, b) => Number(state.pins.has(b.id)) - Number(state.pins.has(a.id)));
      const heatAxes = [...axes, "diamond"];
      let html = '<table><thead><tr><th scope="col">Model</th>' + heatAxes.map((axis, index) =>
        `<th scope="col"><button type="button" data-axis="${index}">` +
        `${esc(axis === "diamond" ? "Diamond" : axis)}</button></th>`).join("") + "</tr></thead><tbody>";
      rows.forEach(model => {
        const isPinned = state.pins.has(model.id);
        html += `<tr class="${isPinned ? "pinned-row" : ""}"><td class="text model-name">` +
          `${isPinned ? "● " : ""}${esc(model.name)} ${badges(model)}</td>`;
        heatAxes.forEach(axis => {
          const rate = axis === "diamond" ? model.metrics.diamond == null ? null : model.metrics.diamond / 100 :
            model.per_axis[axis]?.strict;
          const isLight = document.documentElement.dataset.theme === "light";
          const lightness = rate == null ? 0 : isLight ? 96 - rate * 62 : 14 + rate * 46;
          const text = rate != null && lightness > 55 ? "#111111" : "#ffffff";
          html += rate == null ? '<td class="heat-cell missing">–</td>' :
            `<td class="heat-cell" style="background:hsl(210 58% ${lightness}%);color:${text}" ${tip(
              `<strong>${esc(model.name)} · ${esc(axis)}</strong>${esc(fmt(rate * 100))}%`)}>` +
              `${esc(fmt(rate * 100, 0))}${axis === "diamond" ? "" : "%"}</td>`;
        });
        html += "</tr>";
      });
      $("heatmap").innerHTML = html + "</tbody></table>";
    }

    function renderHeadToHead() {
      if (!models.length) { $("head-to-head").innerHTML = empty(); return; }
      const a = modelById.get($("compare-a").value), b = modelById.get($("compare-b").value);
      if (!a || !b || a.id === b.id) {
        $("head-to-head").innerHTML = '<div class="empty">Choose two different models.</div>';
        return;
      }
      const shared = board.scenarios.map((scenario, i) => ({
        ...scenario, a: a.strict_by_scenario[i], b: b.strict_by_scenario[i]
      }))
        .filter(row => row.a != null && row.b != null).map(row => ({...row, delta: row.b - row.a}));
      if (!shared.length) {
        $("head-to-head").innerHTML = '<div class="empty">No shared scenarios with known strict rates.</div>';
        return;
      }
      const deltaRow = (label, rows) => {
        if (!rows.length) return "";
        const delta = rows.reduce((sum, row) => sum + row.delta, 0) / rows.length * 100;
        const wins = rows.filter(row => row.delta > 0).length, losses = rows.filter(row => row.delta < 0).length;
        return `<div class="delta-row"><span>${esc(label)} (n=${rows.length})</span><div class="delta-track">` +
          `<span class="delta-fill${delta < 0 ? " negative" : ""}" ` +
          `style="left:${delta < 0 ? 50 + delta / 2 : 50}%;width:${Math.abs(delta)/2}%"></span>` +
          `</div><span>${delta >= 0 ? "+" : ""}${esc(fmt(delta))} pp · ${wins}W / ${losses}L</span></div>`;
      };
      let html = `<p>${shared.length} shared scenarios · ${esc(b.name)} minus ${esc(a.name)}</p>`;
      html += deltaRow("Overall", shared);
      axes.forEach(axis => { html += deltaRow(axis, shared.filter(row => row.axis === axis)); });
      board.tiers.forEach(tier => { html += deltaRow(tier, shared.filter(row => row.tier === tier)); });
      const scenarioTable = (improved) => {
        const rows = shared.filter(row => improved ? row.delta > 0 : row.delta < 0)
          .sort((x, y) => Math.abs(y.delta)-Math.abs(x.delta) || x.id.localeCompare(y.id)).slice(0, 8);
        return `<div><h3>Top ${improved ? "improved" : "regressed"} scenarios</h3>` +
          (rows.length ? '<div class="table-scroll"><table><thead><tr><th>Scenario</th>' +
            '<th>A → B</th><th>Delta</th></tr></thead><tbody>' + rows.map(row => {
            const reason = improved ? a.reasons[row.id] : b.reasons[row.id];
            return `<tr><td>${esc(row.id)} · ${esc(row.title || "")}` +
              `<small>${esc(row.axis)} · ${esc(row.tier)}</small>` +
              `<small>${esc(reason || "No failure reason recorded")}</small></td>` +
              `<td>${esc(metricValue(row.a, "strict"))} → ${esc(metricValue(row.b, "strict"))}</td>` +
              `<td>${row.delta > 0 ? "+" : ""}${esc(fmt(row.delta*100))} pp</td></tr>`;
          }).join("") + '</tbody></table></div>' : '<p class="muted">None.</p>') + '</div>';
      };
      $("head-to-head").innerHTML = html + '<div class="scenario-tables">' +
        scenarioTable(true) + scenarioTable(false) + '</div>';
    }

    function renderDiagnostics() {
      $("compare-chips").innerHTML = [...state.pins.keys()].map(id => {
        const model = modelById.get(id);
        return `<label class="legend-item"><input type="checkbox" data-visible="${esc(id)}" ` +
          `${state.hidden.has(id) ? "" : "checked"}>` +
          `<span class="swatch" style="background:${pinColor(model)}"></span>${esc(model.name)}</label>`;
      }).join("");
      const pinned = visiblePins();
      renderRadar(pinned); renderDifficulty(pinned); renderTaxonomy(pinned); renderHeatmap(); renderHeadToHead();
    }

    function duration(seconds) {
      if (seconds == null) return "–";
      const total = Math.round(seconds), mins = Math.floor(total / 60), secs = total % 60;
      return `${mins}:${String(secs).padStart(2, "0")}`;
    }

    function arenaRows() { return board.live.runs.filter(run => run.quest_key === state.quest); }

    function renderArena() {
      const runs = board.live.runs;
      if (!runs.length) {
        const runCommand = 'sim\\.venv\\Scripts\\python.exe -B ' +
          'livediamond_v1\\run_livediamond_v1.py --auto-server --seed 12345 ' +
          '--gguf models\\m2x.gguf --gbnf --label m2x-v9.3 ' +
          '--out-dir livediamond_v1\\runs\\m2x-v9.3';
        const buildCommand = 'sim\\.venv\\Scripts\\python.exe -B ' +
          'frontier_board\\build_frontier_board.py --diamond-dir diamondbench_v1\\results ' +
          '--live-dir livediamond_v1\\runs --out-html frontier_board\\frontier_board.html';
        $("arena-content").innerHTML = '<div class="empty"><h3>Ready for LiveDiamond v1 runs</h3>' +
          '<p>Run a benchmark separately, then import its reports:</p><pre>' + esc(runCommand) +
          '</pre><pre>' + esc(buildCommand) + '</pre></div>';
        return;
      }
      const quests = Object.fromEntries(board.live.quests.map(quest => [
        quest.key, `${quest.title} · ${duration(quest.time_limit_s)}`
      ]));
      $("arena-content").innerHTML = '<div class="controls"><label>Quest <select id="arena-quest">' +
        options(quests, state.quest) + '</select></label></div><div id="arena-table" class="table-scroll"></div>' +
        '<h3 style="margin-top:28px">Milestone pace</h3><div id="run-chips" class="legend"></div>' +
        '<div id="gantt-chart" class="chart"></div><h3>Milestone splits</h3>' +
        '<div id="splits-table" class="table-scroll"></div>';
      $("arena-quest").addEventListener("change", event => {
        state.quest = event.target.value; state.runPins.clear();
        arenaRows().slice(0, 8).forEach(run => state.runPins.add(run.id));
        renderArena();
      });
      const rows = arenaRows();
      const quest = board.live.quests.find(item => item.key === state.quest);
      if (!quest) return;
      let html = '<table><thead><tr>' + [
        "Rank", "Run / model", "Score / 1000", "Grade", "Completed", "Total time", "Milestones",
        "Completion", "Time efficiency", "Complexity", "Discipline", "Deaths", "Stalls", "Loops",
        "False claims (hallucination proxy)", "Seed"
      ]
        .map((label, index) => `<th scope="col"${index === 1 ? ' class="text"' : ""}>${esc(label)}</th>`)
        .join("") + '</tr></thead><tbody>';
      rows.forEach(run => {
        const linked = modelById.get(run.model_id);
        const cells = [run.rank ?? "–", null, null, run.grade, run.completed ? "Yes" : "No",
          run.completion_time_s == null ? "not finished" : duration(run.completion_time_s),
          `${run.milestones_reached}/${quest.milestones.length}`,
          ...["completion", "time_efficiency", "complexity", "discipline"].map(key => fmt(run.pillars[key])),
          run.deaths, run.stalls, run.sterile_loops, run.false_claims, run.seed];
        const content = `<strong>${esc(run.label)}</strong>${runBadges(run)}` +
          `<p>${esc(run.end_reason || "")}</p>${esc((run.invalid_reasons || []).join("; "))}`;
        html += '<tr>' + cells.map((cell, index) => {
          if (index === 1) return `<td class="text model-name" ${tip(content)}>` +
            `${esc(run.label)} ${runBadges(run)}<small>${esc(linked?.name || "Unlinked run")}</small></td>`;
          if (index === 2) return `<td>${spark(run.total, 1000, fmt(run.total, 0))}</td>`;
          return `<td>${esc(cell ?? "–")}</td>`;
        }).join("") + '</tr>';
      });
      $("arena-table").innerHTML = html + '</tbody></table>';
      $("run-chips").innerHTML = rows.map(run => `<label><input type="checkbox" data-run="${esc(run.id)}" ` +
        `${state.runPins.has(run.id) ? "checked" : ""}>${esc(run.label)} ${runBadges(run)}</label>`).join("");
      $("run-chips").addEventListener("change", event => {
        const id = event.target.dataset.run;
        if (!id) return;
        event.target.checked ? state.runPins.add(id) : state.runPins.delete(id);
        renderGantt(quest, rows); renderSplits(quest, rows);
      });
      renderGantt(quest, rows); renderSplits(quest, rows);
    }

    function renderGantt(quest, rows) {
      const chosen = rows.filter(run => state.runPins.has(run.id));
      if (!chosen.length) { $("gantt-chart").innerHTML = '<div class="empty">Choose a run above.</div>'; return; }
      const width = 1120, left = 215, top = 85, rowHeight = 38, height = top + chosen.length * rowHeight + 45;
      const x = time => left + Math.max(0, Math.min(time, quest.time_limit_s)) /
        quest.time_limit_s * (width - left - 30);
      let html = svgOpen(width, height, "Milestone splits against par times");
      quest.milestones.forEach((milestone, index) => {
        if (milestone.par_s == null) return;
        const pos = x(milestone.par_s);
        html += `<line x1="${pos}" x2="${pos}" y1="${top-10}" y2="${height-35}" ` +
          'stroke="var(--baseline)" stroke-dasharray="3 4"/>' +
          `<text x="${pos}" y="${15 + index % 4 * 15}" text-anchor="end">` +
          `${esc(milestone.title || milestone.id)} ${duration(milestone.par_s)}</text>`;
      });
      chosen.forEach((run, i) => {
        const y = top + i * rowHeight;
        const label = run.label.length > 30 ? run.label.slice(0, 28) + "…" : run.label;
        const labelTip = `<strong>${esc(run.label)}</strong>${runBadges(run)}`;
        html += `<text class="hit" x="${left-12}" y="${y+14}" text-anchor="end" ` +
          `${tip(labelTip)}>${esc(label)}</text>`;
        let previous = 0;
        const reached = quest.milestones.filter(milestone => run.splits[milestone.id] != null)
          .sort((a, b) => run.splits[a.id] - run.splits[b.id]);
        reached.forEach(milestone => {
          const split = run.splits[milestone.id], delta = milestone.par_s == null ? null : split - milestone.par_s;
          const color = delta == null ? "var(--series-1)" : delta <= 0 ? "var(--series-3)" : "var(--series-2)";
          const pace = delta == null ? "no par data" :
            `${delta <= 0 ? "✓ ahead" : "! behind"} ${duration(Math.abs(delta))}`;
          const content = `<strong>${esc(run.label)} · ${esc(milestone.title || milestone.id)}</strong>` +
            `<p>Split ${duration(split)}; par ${duration(milestone.par_s)}; ` +
            `${pace}</p>`;
          html += `<rect class="hit" x="${x(previous)}" y="${y}" width="${Math.max(1, x(split)-x(previous)-1)}" ` +
            `height="22" rx="2" fill="${color}" ${tip(content)}/>`;
          previous = split;
        });
        if (!run.completed) {
          const end = Math.max(previous, run.elapsed_s ?? quest.time_limit_s);
          const next = quest.milestones.find(milestone => run.splits[milestone.id] == null);
          const content = `<strong>${esc(run.label)}</strong>Unfinished · next: ` +
            `${esc(next?.title || next?.id || "unknown")}`;
          html += `<path class="hit" d="M${x(previous)},${y+11}H${x(end)}" fill="none" ` +
            `stroke="var(--muted)" stroke-width="2" stroke-dasharray="5 4" ${tip(content)}/>`;
          html += `<text x="${Math.min(width-150, x(previous)+8)}" y="${y+31}">` +
            `next: ${esc(next?.id || "unknown")}</text>`;
        }
      });
      for (let i = 0; i <= 6; i++) html += `<text x="${x(quest.time_limit_s*i/6)}" ` +
        `y="${height-7}" text-anchor="middle">${duration(quest.time_limit_s*i/6)}</text>`;
      $("gantt-chart").innerHTML = html + '</svg>' +
        '<p class="muted">Teal: ahead of par · Orange: behind par · Dashed: unfinished.</p>';
    }

    function renderSplits(quest, rows) {
      const chosen = rows.filter(run => state.runPins.has(run.id));
      let html = '<table><thead><tr><th>Milestone</th><th>Par</th>' +
        chosen.map(run => `<th>${esc(run.label)}</th>`).join("") + '</tr></thead><tbody>';
      quest.milestones.forEach(milestone => {
        const times = chosen.filter(run => run.valid && run.splits[milestone.id] != null)
          .map(run => run.splits[milestone.id]);
        const best = times.length ? Math.min(...times) : null;
        html += `<tr><td class="text">${esc(milestone.title || milestone.id)}</td>` +
          `<td>${duration(milestone.par_s)}</td>` + chosen.map(run => {
            const isBest = best != null && run.valid && run.splits[milestone.id] === best;
            return `<td>${duration(run.splits[milestone.id])}` +
              `${isBest ? ' <span class="badge">BEST</span>' : ""}</td>`;
          }).join("") + '</tr>';
      });
      $("splits-table").innerHTML = html + '</tbody></table>';
    }

    function renderFooter() {
      const sources = [...new Set([
        ...models.map(model => model.source_file), ...board.live.runs.map(run => run.source_file)
      ].filter(Boolean))];
      $("methodology").innerHTML = '<details open><summary>Metric definitions & methodology</summary>' +
        '<p>Diamond: tier-weighted strict success, averaged equally over axes (0–100). ' +
        'Strict: complete scenario pass. ' +
        'Goal: goal reached. World / Chat CF: both members of a counterfactual twin pair passed. ' +
        'Hard: scenario-weighted L3 + L4 strict rate. ' +
        'Hallucination: impossible or false claims under the benchmark predicates.</p>' +
        '<p>DSL valid is reported when available; otherwise 1 − taxonomy.syntax: ' +
        'the share of episodes in which every turn parsed, averaged by scenario. ' +
        'Throughput is per request, includes prompt processing. Unknown values stay unknown.</p>' +
        '<p>95% intervals reflect scenario sampling only. ' +
        'A zero-width interval at 0% or 100% does not mean certainty. ' +
        'Bootstrap resamples paired scenario clusters within each axis. ' +
        'Reference and partial models are excluded from frontier KPIs and Pareto.</p>' +
        '<p>LiveDiamond totals are 0–1000. Model Live scores are mean eligible runs on the primary quest. ' +
        'DRY RUN is synthetic and excluded from model scores. Seeds and quest limits affect comparability.</p>' +
        `<p>Sources: ${sources.map(esc).join(", ") || "No DiamondBench sources"}.</p></details>`;
    }

    function setTheme(theme) {
      document.documentElement.dataset.theme = theme;
      $("theme-toggle").textContent = theme === "dark" ? "Light theme" : "Dark theme";
      $("theme-toggle").setAttribute("aria-pressed", String(theme === "light"));
      try { localStorage.setItem("frontier-board-theme", theme); }
      catch (_) { /* file-mode storage can be disabled. */ }
      renderHeatmap();
    }

    function showTooltip(target, clientX, clientY) {
      const index = target?.dataset?.tip;
      if (index == null || !tips[index]) return;
      const tooltip = $("tooltip");
      tooltip.innerHTML = tips[index]; tooltip.hidden = false;
      const bounds = tooltip.getBoundingClientRect();
      const x = Math.max(12, Math.min(clientX + 14, window.innerWidth - bounds.width - 12));
      const y = Math.max(12, Math.min(clientY + 14, window.innerHeight - bounds.height - 12));
      tooltip.style.left = `${x}px`; tooltip.style.top = `${y}px`;
    }

    document.addEventListener("pointerover", event => {
      const target = event.target.closest("[data-tip]");
      if (target) showTooltip(target, event.clientX, event.clientY);
    });
    document.addEventListener("pointerout", event => {
      if (event.target.closest("[data-tip]")) $("tooltip").hidden = true;
    });
    document.addEventListener("focusin", event => {
      const target = event.target.closest("[data-tip]");
      if (target) { const rect = target.getBoundingClientRect(); showTooltip(target, rect.left, rect.bottom); }
    });
    document.addEventListener("focusout", () => { $("tooltip").hidden = true; });
    document.addEventListener("keydown", event => { if (event.key === "Escape") $("tooltip").hidden = true; });

    $("timeline-metric").innerHTML = options(Object.fromEntries(
      Object.entries(metrics).filter(([key]) => !["l4", "live"].includes(key))), "diamond");
    $("pareto-y").innerHTML = options(Object.fromEntries(
      ["diamond", "strict", "l4", "live"].map(key => [key, metrics[key]])), "diamond");
    const xCounts = Object.keys(xLabels).map(key => [key, eligible.filter(model => getX(model, key) != null).length]);
    const defaultX = xCounts[0][1] >= 2 ? "size_gb" : xCounts.sort((a, b) => b[1]-a[1])[0][0];
    $("pareto-x").innerHTML = options(xLabels, defaultX);
    const names = Object.fromEntries(models.map(model => [model.id, model.name]));
    $("compare-a").innerHTML = options(names, board.kpis.baseline_id || models[0]?.id);
    $("compare-b").innerHTML = options(names, board.kpis.sota_id || models[1]?.id || models[0]?.id);
    for (const id of ["timeline-metric", "timeline-series", "timeline-zoom"]) {
      $(id).addEventListener("change", renderTimeline);
    }
    for (const id of ["pareto-x", "pareto-y"]) $(id).addEventListener("change", renderPareto);
    for (const id of ["compare-a", "compare-b"]) $(id).addEventListener("change", renderHeadToHead);
    $("search").addEventListener("input", event => { state.search = event.target.value; renderLeaderboard(); });
    $("clear-pins").addEventListener("click", () => {
      state.pins.clear(); state.hidden.clear(); renderLeaderboard(); renderDiagnostics();
    });
    $("leaderboard-table").addEventListener("click", event => {
      const button = event.target.closest("button[data-column]");
      if (!button) return;
      const key = columns[Number(button.dataset.column)][0];
      state.descending = state.sort === key ? !state.descending : !lowBetter.has(key) && !textKeys.has(key);
      state.sort = key; renderLeaderboard();
    });
    $("leaderboard-table").addEventListener("change", event => {
      const id = event.target.dataset.pin;
      if (!id) return;
      if (event.target.checked) addPin(id);
      else { state.pins.delete(id); state.hidden.delete(id); }
      renderLeaderboard(); renderDiagnostics();
    });
    $("compare-chips").addEventListener("change", event => {
      const id = event.target.dataset.visible;
      if (!id) return;
      event.target.checked ? state.hidden.delete(id) : state.hidden.add(id);
      renderDiagnostics();
    });
    $("heatmap-pinned").addEventListener("change", renderHeatmap);
    $("heatmap-reset").addEventListener("click", () => { state.heatmapAxis = null; renderHeatmap(); });
    $("heatmap").addEventListener("click", event => {
      const button = event.target.closest("button[data-axis]");
      if (button) { state.heatmapAxis = [...axes, "diamond"][Number(button.dataset.axis)]; renderHeatmap(); }
    });
    $("csv-export").addEventListener("click", exportCsv);
    $("md-export").addEventListener("click", exportMarkdown);
    $("theme-toggle").addEventListener("click", () =>
      setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
    filterHandler("timeline-filters", state.timelineFilters, renderTimeline);
    filterHandler("leaderboard-filters", state.filters, renderLeaderboard);
    renderFilters("timeline-filters", state.timelineFilters);
    renderFilters("leaderboard-filters", state.filters);
    arenaRows().slice(0, 8).forEach(run => state.runPins.add(run.id));

    function renderAll() {
      tips = [];
      renderKpis(); renderTimeline(); renderPareto(); renderLeaderboard();
      renderDiagnostics(); renderArena(); renderFooter();
    }

    let theme = "dark";
    try { if (localStorage.getItem("frontier-board-theme") === "light") theme = "light"; }
    catch (_) { /* Keep dark. */ }
    setTheme(theme); renderAll();
    const banner = document.querySelectorAll(".demo-banner")[0];
    if (banner) {
      const measureBanner = () => document.documentElement.style.setProperty(
        "--banner-height", `${banner.getBoundingClientRect().height}px`);
      measureBanner();
      window.addEventListener("resize", measureBanner);
      if (typeof ResizeObserver !== "undefined") new ResizeObserver(measureBanner).observe(banner);
    }
    // Exposed for offline smoke tests and small, dependency-free DOM harnesses.
    window.FrontierBoard = {renderAll, setTheme, state, renderTimeline, renderPareto,
      renderLeaderboard, renderDiagnostics, renderArena, filteredRows, exportRows};
  })();
}
