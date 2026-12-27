# M2X Frontier Board: implementation design
Implementer: Codex. Requirements: `runs/prompt_claude3_frontier_board.txt`. Where this file is more specific, follow this file.

Hard limits: write only inside `frontier_board/`. Never edit `bench*/`, `diamondbench_v1/`, `livediamond_v1/`. Never start a Minecraft or LLM server. Python 3.12 stdlib only, run with `sim\.venv\Scripts\python.exe -B`. Production code never imports the benchmark packages (`diamondbench_v1.core` loads the Rust simulator); only tests may, behind `skipUnless`.

## 1. Files
| File | Responsibility |
|---|---|
| `__init__.py` | `sys.dont_write_bytecode = True`, `SNAPSHOT_SCHEMA = "m2x-frontier-board/1"`. Nothing else. |
| `stats.py` | Pure maths: predicates, episode summary, bootstrap, latency, Pareto. No I/O. |
| `loader.py` | Read and validate files, infer metadata, merge, link live runs, build the snapshot. |
| `demo.py` | Deterministic synthetic lineage and live runs. |
| `export.py` | Snapshot to JSON and Markdown. |
| `render_html.py` | Snapshot to a single HTML string; inlines the two assets. |
| `assets/style.css`, `assets/app.js` | Real CSS/JS files, inlined at build time. |
| `build_frontier_board.py` | CLI only. |
| `test_frontier_board.py` | unittest suite. |
| `README.md` | Usage, meta format, metric definitions, publishing to GitHub Pages. |

Imports: package modules use `from frontier_board import ...`. `build_frontier_board.py` and `test_frontier_board.py` first run: `ROOT = Path(__file__).resolve().parents[1]`; insert `str(ROOT)` at `sys.path[0]` if absent. Both the script form and `python -m unittest frontier_board/test_frontier_board.py` must work from the repo root.

### Key signatures
```python
# stats.py
def summarize_episodes(scenarios, episodes, *, n_boot) -> dict          # same keys as report.aggregate()
def metric_values(summary) -> dict                                      # section 3, point estimates
def metric_cis(scenarios, summary, episodes, *, n_boot, seed=890000) -> dict   # {metric: [lo, hi] | None}
def speed_stats(episodes, summary) -> dict     # avg_turn_ms, p95_turn_ms, tok_per_s (value or None)
def pareto_front(points, *, x_lower_better) -> list[str]                # points: [(id, x, y)]
# loader.py
class BoardError(ValueError)
def load_diamond(paths, warnings, *, strict_paths) -> tuple[list[dict], dict]   # raw entries, scenario table
def load_live(paths, warnings, *, strict_paths) -> list[dict]           # normalized runs
def load_meta(path) -> dict
def infer_meta(name) -> dict                   # family, version, order, quant, gbnf, reference
def build_snapshot(entries, scenarios, runs, meta, *, title, demo, generated_at, n_boot, warnings) -> dict
# demo.py
def demo_inputs(real_scenarios) -> tuple[list[dict], list[dict], dict]  # entries, runs, meta
# export.py / render_html.py
def to_json(snapshot) -> str
def to_markdown(snapshot) -> str
def embed_json(obj) -> str
def render_html(snapshot) -> str
# build_frontier_board.py
def main(argv=None) -> int
```

## 2. Settled decisions
1. **Witness is a reference, not a model.** `reference = name matches ^witness\b (casefold)` or `meta.reference`. Badge `REFERENCE`, rank `REF`. It stays in the leaderboard, heatmap, radar and head-to-head. It is excluded from SOTA, all KPIs, improvement, timeline, Pareto and the model/episode counts (the count tile says "+1 reference").
2. **Provenance** is `measured`, `dry_run` or `demo` on every model and run. A live run is `dry_run` when `meta.mode != "live"` or `meta.brain == "synthetic"`; for a leaderboard row (no `mode`) when `seed == "sim-dry-run"`. Otherwise it is `measured`.
3. **Demo is isolated.** `--demo` is mutually exclusive with `--diamond*`, `--live*` and `--meta` (parser error), so invented and measured scores never share a board. The only real inputs in demo are the witness and the dry run.
4. **Unknown is `null`, never 0**: latency <= 0, tokens 0, missing size. The UI prints an en dash and sorts it last in both directions. Scatter states "N models hidden: no <axis> data".
5. **Comparable set.** Reference scenario set = the largest scenario-id set among non-reference models (tie: set shared by most models, then sorted ids). A model with another set is `partial`: badge `PARTIAL n/N`, warning, hollow and unconnected in the timeline, excluded from SOTA, KPIs, improvement and Pareto. Different reps only warn.
6. **Eligible** = not reference, not partial, provenance `measured` (or `demo` when the board is a demo). Eligible live run = same provenance rule, `valid`, and `status` in (`final`, null).
7. **`dsl_valid_rate` does not exist in DiamondBench v1.** If a summary has it as a number, use it and record source `reported`. Otherwise it is `1 - taxonomy.syntax`, source `derived`: the share of episodes in which every turn parsed (scenario mean). UI tooltip and README state this definition.
8. **HTML is one scrolling page** with a sticky section nav, not hidden tabs, so models pinned in the leaderboard visibly update the charts below.

## 3. Metrics
Stored as raw 0-1 rates except `diamond` (0-100) and `live` (0-1000). Only the UI/exports multiply by 100.

| Key | Source | Better |
|---|---|---|
| `diamond` | `summary.diamond_score_0_100` | high |
| `strict`, `goal` | `strict_rate`, `goal_rate` | high |
| `world_cf`, `chat_cf` | `world_cf_pair_acc`, `chat_cf_pair_acc` | high |
| `halluc` | `hallucination_rate` | low |
| `dsl` | decision 7 | high |
| `hard` | `(n3*s3 + n4*s4)/(n3+n4)` from `per_tier` strict rates; null unless both tiers exist | high |
| `l4` | `per_tier.L4.strict_rate` | high |
| `live` | section 6 | high |

Point estimates always come from the file's `summary`. If episodes exist and the recomputed diamond score differs by more than 0.05, warn and keep the file value. If an entry has episodes but no summary, use `summarize_episodes`. Entry with neither: skip with a warning. Models with `infrastructure_errors > 0` get a warning ("N episodes hit infrastructure errors; scores may be understated").

**Bootstrap (all timeline metrics).** Replicate `report.bootstrap_ci` exactly: cluster = `(axis, pair or scenario_id)`, clusters sorted by that key, grouped by axis, axes in sorted order; `rng = random.Random(890000)`; per replicate and per axis, `rng.choices(range(k), k=k)`; percentile indices `floor(0.025*(n-1))` and `ceil(0.975*(n-1))`. One set of draws serves every metric of a model. Each cluster carries `(num, den)` per metric; a replicate's value is `sum(num)/sum(den)`, and a replicate with `den == 0` is skipped for that metric.
- `strict`, `goal`: scenario rates, den = scenario count. `hard`, `l4`: same, restricted to the tiers.
- `diamond`: per axis `sum(weight*strict)/sum(weight)`, then `100 * mean over axes`.
- `world_cf`, `chat_cf`: num = `both` from `summary.twin_pairs` of that kind, den = 1 per pair.
- `halluc`, `dsl`: per-scenario means, which need episodes. Without episodes the CI is null.
- `strict` uses `summary.strict_ci95` if present. The others need `per_scenario`, `twin_pairs` and the scenario table, so they also work for summary-only entries; missing input gives null. If `dsl` has source `reported`, its CI is null.

Episode predicates copy `report.py` (`is_hallucination`, `false_refusal`, `violation_kinds`, `twin_pairs`). For `false_refusal` in `summarize_episodes`, return null if `trace`/`says` are absent. Missing optional episode keys are treated as empty.

Methodology note in the UI: intervals reflect scenario sampling only, and a zero-width interval at 0% or 100% does not mean certainty.

**Speed.** Pool all `latencies_ms` values > 0. `avg_turn_ms` = mean, falling back to `summary.avg_latency_ms` if > 0. `p95_turn_ms` = nearest rank. `tok_per_s` = `sum(tokens) / (sum(latencies)/1000)` over episodes with tokens > 0 and positive latency; label it "per request, includes prompt processing". `meta.latency_ms` and `meta.tok_per_s` override measured values; `sources` records `meta`, `episodes` or `summary`.

**Pareto.** Drop null x or y. A point is dominated if another is at least as good on both axes and strictly better on one. Exact ties all stay. Return ids sorted by x. Python computes all 4 x 4 combinations over eligible models; JS never recomputes them.

**SOTA** = eligible model with highest `diamond`; ties: higher `strict`, smaller `size_gb` (null last), name. **Rank** uses the same order over eligible models; ineligible models have `rank: null`.
**Baseline** = best-`diamond` eligible model in the lowest lineage order. **Improvement** = SOTA minus baseline diamond; null if fewer than two distinct orders exist among eligible models.

## 4. Ingestion
- A diamond file is valid when `benchmark == "M2X_DIAMONDBENCH_v1"` and `models` is an object. Directories are scanned with sorted `rglob("*.json")`; live directories with `scorecard.json` and `leaderboard.json`. Resolve and dedupe paths.
- Explicit file missing, malformed or wrong benchmark: `BoardError`, exit 2. The same problem inside a scanned directory: warn and skip.
- Parse with `encoding="utf-8-sig"` and `parse_constant` mapping NaN/Infinity to None. Numeric fields accept finite int/float only (not bool), else null.
- Scenario table: union by id. Same id with a different axis, tier, pair or seed: keep the first, warn. Tier weights: file value, default 1/2/3/4. Extra axes or tiers must not crash.
- **Merge.** Compare entries by SHA-256 of canonical JSON of `summary`. Same name and same hash: one entry, keeping the copy with episodes, then the copy from a single-model file. Same name, different hash: first keeps the name, next becomes `name (file-stem)`, then `name (file-stem #2)`, with a warning. Different names with the same hash: keep both. Never merge scenario shards.
- **GBNF.** `config.gbnf` applies only when the file holds one model, because `--compare-json` imports carry foreign settings. Otherwise infer from the name, else null (unknown). Reps are computed as episodes / scenarios, never from config.
- Store file basenames only, never full paths (the page may be published). Truncate scenario `reason` to 160 characters. Never put `trace`, `stream` or `final_state` in the snapshot.

**Name inference** (case-insensitive):
- quant: test in this order, `q4_k_m_sens_q6k`, `q8(_0)?`, `q6(_k)?`, `q5(_k_m)?`, `q4(_k_m)?`, `bf16|f16`, each delimited by non-alphanumerics or string ends. Canonical: `Q4_K_M_sens_Q6K`, `Q8_0`, `Q6_K`, `Q5_K_M`, `Q4_K_M`, `F16`.
- gbnf: `no[-_ ]?gbnf` gives false, else `gbnf` gives true, else null.
- version: last match of `(?<![a-z0-9])v(\d{1,2})(?:[._](\d))?(?![a-z0-9])`. Without a minor, two digits >= 20 mean major.minor (`v72` = 7.2, `v81` = 8.1); `v10` to `v19` are majors. `_q8` after a version must not be eaten. `order = major + minor/10`.
- family: `Genesis` if the name contains `genesis`, else `OMEGA v{major}`, else `Other`.

**Lineage order**: `meta.order`, else derived from `meta.version`, else from the name, else null. `meta.order` is a lineage rank on any increasing scale (9.3, or 1, 2, 3…); warn when only some ranked models have it. Sort key: `(order is null, order, release_date or "", name)`. Models with null order sit in an "Unversioned" zone at the right of the timeline, unconnected, and never serve as baseline.

### Meta JSON
```json
{"models": {"m2x-v9.3-Q8_0": {
  "order": 9.3, "family": "OMEGA v9", "version": "v9.3", "release_date": "2026-12-26",
  "quant": "Q8_0", "size_gb": 3.6, "params_b": 3.4, "tok_per_s": 88.0, "latency_ms": 640,
  "gbnf": false, "notes": "text", "tags": ["rl"], "milestone": "First RL checkpoint",
  "aliases": ["m2x-v9.3"], "reference": false}}}
```

A flat `{name: {...}}` object without `models` is also accepted. All fields are optional; null means "not specified". Extra fields added here: `milestone` (timeline annotation), `aliases` (live labels), `reference`. Wrong type, negative number or non-ISO date: `BoardError` naming model and field. Unknown field, or a model name not loaded: warning. Suffixed models look up their final name, then the original name.

## 5. Snapshot JSON (`--out-json`, also embedded in the HTML)
```
{schema, title, generated_at, demo: bool, demo_notice: str|null, warnings: [str],
 axes: {D01: name}, tiers: [L1..], tier_weights: {},
 scenarios: [{id, axis, tier, lang, title, pair, twin, pair_kind}],
 reference_set_size: int,
 models: [{id: "m0", name, provenance, reference, partial, eligible, rank, source_file,
   order, version, family, release_date, quant, gbnf, size_gb, params_b, notes, tags, milestone,
   scenarios_n, episodes_n, reps, js_parse_errors, py_parse_errors, infrastructure_errors, avg_turns,
   false_refusal, sterile_loop,
   metrics: {diamond, strict, goal, world_cf, chat_cf, halluc, dsl, hard, l4, live},
   ci: {same keys except live: [lo, hi]|null},
   speed: {avg_turn_ms, p95_turn_ms, tok_per_s}, sources: {latency, tok_per_s, dsl},
   per_axis: {D01: {n, strict, goal, diamond, ci}}, per_tier: {L1: {same}}, taxonomy: {key: 0-1},
   strict_by_scenario: [0-1|null aligned with scenarios], reasons: {scenario_id: str (failures only)},
   live: {quest_key, mean, best, n_runs} | null}],
 kpis: {sota_id, baseline_id, improvement, halluc_id, halluc_ties, best_run_id, models_n, references_n, episodes_n},
 pareto: {"diamond|size_gb": [model ids], ...},
 live: {primary_quest, quests: [{key, id, title, time_limit_s, milestones: [{id, title, par_s}]}],
   runs: [{id: "r0", label, model_id|null, provenance, eligible, rank, quest_key, seed, status, end_reason,
     total, grade, valid, invalid_reasons, completed, completion_time_s, elapsed_s,
     pillars: {completion, time_efficiency, complexity, discipline}, splits: {milestone_id: s|null},
     milestones_reached, deaths, stalls, sterile_loops, false_claims, p50_ms, p95_ms}]}}
```

Pareto y keys: `diamond`, `strict`, `l4`, `live`. x keys: `size_gb`, `avg_turn_ms`, `tok_per_s` (higher is better), `avg_turns`. Models are ordered by lineage. `json.dumps(..., ensure_ascii=False, allow_nan=False)`. `generated_at` is UTC ISO seconds; in demo it is the constant `"demo"`, so demo output is byte-identical between builds.

## 6. LiveDiamond rules
- `benchmark == "LiveDiamond"`; `quest` key means scorecard, `rows` key means leaderboard. `stalls` in a scorecard is the sum of its values. The UI labels `false_claims` "False claims (hallucination proxy)".
- Labels in leaderboards may end in ` #2`; strip `\s#\d+$` for comparison and linking.
- **Dedupe** on `(stripped label, quest, str(seed), total, completion_time_s, splits rounded to 0.1 s)`. A leaderboard row matching a scorecard is dropped. Repeated leaderboard rows collapse. Byte-equivalent scorecards collapse; scorecards differing only in `generated_at` are distinct runs.
- **Quest key** = `"{id}@{int(time_limit_s)}"`. Runs with different limits are never compared. Leaderboard rows take the limit and par times from a loaded scorecard of that quest if exactly one key exists, else from `loader.QUEST_DEFAULTS`, a copy of `id, title, time_limit_s, milestones(id, title, par_s)` for the four quests in `livediamond_v1/quests.py`. Unknown quest: `par_s: null`, no par markers, warning.
- **Linking** to a model: exact name; exact alias; then unique match on `re.sub(r"[^a-z0-9]+", "-", s.casefold()).strip("-")`. Never delete separators (`v1.0` would equal `v10`). Ambiguous: warn, no link. Unlinked runs still appear in the Arena.
- **Primary quest** = most eligible linked runs; ties prefer `diamond_pickaxe_60m@3600`, then key order. A model's `metrics.live` is the **mean** total of its eligible runs on that quest; the tooltip shows best and n. The mean is used so extra attempts do not inflate a score.
- `best_run_id` = highest eligible run on the primary quest, linked or not. With no linked run, choose the primary quest from all eligible runs.
- Arena order within a quest: eligible first, then valid, total descending, completion time (null last), label. Only eligible runs get a rank number.
- Warn when a quest mixes seeds or provenances.

## 7. CLI
`--diamond FILE...`, `--diamond-dir DIR`, `--live FILE...`, `--live-dir DIR` (all `nargs="+"`, `action="extend"`), `--meta FILE`, `--out-html`, `--out-json`, `--out-md`, `--title` (default "M2X Frontier Board"), `--demo`, `--n-boot` (default 2000, 0 disables CIs).

No output flag: write `frontier_board/frontier_board.html`, or `frontier_board/demo_board.html` with `--demo`. No input and no `--demo`: parser error. Live-only input is valid. Refuse an output path that equals an input path. Render everything before writing; create parent folders; UTF-8, LF. Print each written path, model/run counts, and warnings on stderr. Exit 0 on success, 2 on usage or data error (one line, no traceback). Reconfigure stdout/stderr with `errors="replace"`.

## 8. UI
General: dark by default; toggle stored in `localStorage` inside try/catch. Start from the validated light and dark palette in `diamondbench_v1/report.py` `_CSS` (copy values). System font stack, `font-variant-numeric: tabular-nums`, content width up to 1440 px, usable at 380 px; wide tables scroll inside their own container. SVGs use `viewBox`, `role="img"`, `aria-label`. One shared tooltip, on hover and keyboard focus, clamped to the viewport. Badges are text, never colour alone. Respect `prefers-reduced-motion`.

**Header**: title, generated time, theme button, section nav. In demo: a sticky, non-dismissible banner, "DEMO: scores for every version here are invented to preview the charts. Only the witness reference is measured, and the LiveDiamond runs are synthetic." Also prefix `<title>` with `[DEMO]`, and show a small `DEMO` badge in every section title, KPI tile and tooltip. Warnings go in a `<details>` with a count.

**KPI strip**, six tiles: SOTA model (family, quant); best Diamond Score with 95% CI; improvement `+XX.X pts` with "from <baseline> to <SOTA>"; lowest hallucination % (model, "+n tied"); best LiveDiamond score (label, grade, quest), omitted when no eligible run exists; models and episodes evaluated. Null shows an en dash and a reason.

**1. Evolution timeline**
- Metric switcher with the eight metrics of the requirement, mapped to `diamond, strict, goal, world_cf, chat_cf, halluc, dsl, hard`. Y axis 0-100 with a "Zoom to data" checkbox. Hallucination keeps a normal axis and shows "lower is better" with a down arrow.
- X = distinct lineage orders, evenly spaced, labelled by version.
- Series select: `Best per version` (default), `By quant`, `By GBNF`, `By family`. Family, quant and GBNF (on/off/unknown) multi-select pills filter first. Each series takes, at each version, its model with the best `diamond`. That choice does not change with the metric, so a line always follows the same checkpoints. Other models are small faint dots.
- Curve and CI band use monotone cubic interpolation (Fritsch-Carlson), so they never overshoot the data. Skip versions with null values without bridging: break the line. Band only where CI exists. When more than three series show, bands appear only for the hovered or focused series.
- Annotations: `milestone` texts as numbered markers with a list under the chart; automatic markers for "New SOTA" (running best improved) in `Best per version` mode only.
- Tooltip: name, version, quant, GBNF, value, CI, n scenarios, change from the previous point.

**2. Pareto**
- X and Y selects per section 5; default `diamond` vs `size_gb`. If the default x has fewer than two points, preselect the x with the most points.
- Colour by family (fixed assignment in lineage order; families after the eighth are grey), shape by quant: circle Q8_0, diamond Q6_K, square Q5_K_M, triangle Q4_K_M, inverted triangle Q4_K_M_sens_Q6K, cross other or unknown. Outer ring when GBNF is on. Legends for both.
- Frontier: step line through `pareto[y|x]`; each step moves from a frontier point toward worse x at constant y until the next point's x. Frontier points are filled and labelled (label collision: skip the label, keep the tooltip); others are faded. Show "better" arrows on both axes and the hidden count.
- Hover card: all metrics, speed, size, params, family, quant, GBNF, notes, tags, badges.

**3. Leaderboard**
- Columns: pin, rank, model (badges), family, version, quant, GBNF, Diamond, Strict, Goal, World CF, Chat CF, Halluc, DSL, JS errors, Size GB, Latency ms, tok/s, Live. World CF and Chat CF are the "Twins %" columns. Sparkbars on Diamond, Strict, Goal, both twins, Halluc, DSL, JS errors, Size, Latency, Live. Rates and scores scale to their fixed maximum; JS errors, size and latency scale to the largest visible value.
- Header cells contain `<button>`; `aria-sort` set. First click sorts best-first, second reverses. Stable sort, ties by name, nulls last. Default Diamond descending.
- Search covers name, family, version, quant, tags, notes. Pills for family, quant, GBNF: OR within a group, AND between groups. Show "x of y models". These filters are separate from the timeline filters.
- Pin up to six. At six, other checkboxes are disabled with an explanation. Each pin takes the lowest free colour slot and keeps it until unpinned. Initial pins: SOTA, baseline, and the best model of the version before SOTA. Pins survive filtering. "Clear" button.
- Export: "Download CSV" and "Copy Markdown" use the filtered rows in the current sort order. CSV has a `provenance` column, raw full-precision values, RFC 4180 quoting, a UTF-8 BOM, and the file name `frontier_board.csv` or `frontier_board_DEMO.csv`. Demo Markdown starts with the demo notice. Copy uses `navigator.clipboard`, then a textarea plus `execCommand`, then a visible selected textarea. Confirm in an `aria-live` region.

**4. Diagnostics** (uses pins; empty state "Pin a model in the leaderboard")
- Compare chips repeat the pinned models with checkboxes that show/hide a series without unpinning.
- Radar over all axes, `per_axis.strict`; no polygon if any axis is missing (dots only). Sector hover lists each model's strict %, CI and n.
- Heatmap: all models (rows, lineage order) by axis (columns) plus a Diamond column, single-hue sequential scale 0-100%, value printed in each cell with readable contrast, missing cells hatched with a CSS gradient (build it as an HTML table; never use `url(#...)`). Pinned rows are marked and can be moved to the top with "Pinned first". Clicking an axis header sorts by it; a reset restores lineage order.
- Difficulty curve L1 to L4: strict % with CI whiskers for pinned models.
- Failure taxonomy: grouped bars for the nine required categories, plus Infrastructure only if non-zero. Note: categories overlap and do not sum to 100%.
- Head-to-head: selects A (default baseline) and B (default SOTA). Use only scenarios non-null in both and show n shared. Delta = B minus A of mean strict rate, in pp, overall, per axis and per tier, as diverging bars with wins/losses counts. Then the top 8 improved and top 8 regressed scenarios (|delta|, then id) with title, axis, tier, both rates and B's or A's failure reason. State that single-axis deltas rest on about ten scenarios. A = B or no shared scenario: clear message.

**5. LiveDiamond Arena**
- Quest select (default primary). Table: rank, label (linked model, badges DRY RUN / DEMO / INVALID / RUNNING), score with bar, grade, completed, total time (`completion_time_s`, else "not finished"), milestones x/y, four pillars, deaths, stalls, loops, false claims, seed.
- Milestone Gantt: x = 0 to time limit, vertical par lines labelled per milestone, one row per run, segments between reached milestones **sorted by elapsed time** (some quests have parallel branches). Segment colour: ahead of or behind that milestone's par, plus an icon in the tooltip. Unfinished runs end with a dashed segment to `elapsed_s` (or the time limit) and "next: <milestone>". Checkboxes choose runs, first 8 on. Tooltip: split, par, difference. Below, a splits table with best split per milestone.
- No runs: panel "Ready for LiveDiamond v1 runs" with these commands as copyable text, using a placeholder path:
  `sim\.venv\Scripts\python.exe -B livediamond_v1\run_livediamond_v1.py --auto-server --seed 12345 --gguf models\m2x.gguf --gbnf --label m2x-v9.3 --out-dir livediamond_v1\runs\m2x-v9.3`
  `sim\.venv\Scripts\python.exe -B frontier_board\build_frontier_board.py --diamond-dir diamondbench_v1\results --live-dir livediamond_v1\runs --out-html frontier_board\frontier_board.html`

**Footer**: metric definitions, methodology note, sources (basenames). No diamond model: sections 1-4 show a short empty state.

## 9. HTML safety
- `render_html` concatenates: head, CSS, static shell, `<script type="application/json" id="board-data">`, app script. Never run `str.replace` or `format` over a string that already contains data.
- `embed_json`: `json.dumps(allow_nan=False)`, then replace `<`, `>`, `&`, U+2028, U+2029 with `\uXXXX`, and `//` with `\/\/`. Result still parses to the same object.
- Python HTML text goes through `esc()` = `html.escape(quote=True)` plus `/` to `&#47;`. The output must contain no `http://` or `https://` at all. SVG is created through `innerHTML`, so no namespace URI is needed.
- JS: one `esc()` covering `& < > " '`, used for every data value put in a template string; tooltips are built from escaped strings. DOM ids and data attributes use `m0`/`r0`, never names. No inline `on*` handlers, no `eval`.
- CSP meta: `default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:`.
- CSV text cells beginning with `=`, `+`, `-`, `@`, tab or CR get a leading `'`. Numeric cells are untouched. Markdown cells escape `\`, `|`, backtick, `<`, `>`, `[`, `]`, and turn newlines into spaces (JS and Python versions behave the same).
- `app.js` puts pure helpers (`esc`, `csvCell`, `mdCell`, `sortRows`, `stepPath`, `monotonePath`) at the top and exports them when `module` exists; DOM code runs only when `document` exists. The file must not contain `</script`.

Python Markdown export: title, demo notice, KPI line, leaderboard (rank, model with `[DEMO]`/`[REF]`/`[PARTIAL]`, version, quant, Diamond with CI, Strict, Goal, World CF, Chat CF, Halluc, DSL, Size, Latency, Live), Arena table if runs exist, warnings.

## 10. Demo data
`demo.py` uses the 120 real scenario rows from the witness file. Pass/fail draws are shared across models (plus a smaller per-lineage part) and one skill level per model is bisected until the sampled Diamond score reaches its target, so versions and quant variants stay ordered. It creates 2 reps of minimal episodes (keys read in section 3, no traces) and calls `summarize_episodes`, so all numbers agree with each other. Pass probability = `sigmoid(skill + axis_offset - tier_penalty)`; a failure draws one or two taxonomy causes from per-version weights. A turn has a positive latency and tokens. Set provenance `demo` on every generated object, and never write them as a DiamondBench or LiveDiamond file.

- Lineage (Q8_0): `genesis_v5`, `omega_v6`, `omega_v7`, `omega_v7.2`, `omega_v8`, `omega_v8.1`, `omega_v8.2`, `omega_v9.1`, `omega_v9.3`, `omega_v10`. Target Diamond scores roughly 18, 27, 38, 45, 52, 49, 60, 67, 75, 82 (v8.1 is a deliberate regression).
- Variants: `omega_v9.3_Q6_K`, `omega_v9.3_Q4_K_M_sens_Q6K`, `omega_v10_Q6_K`, `omega_v10_Q5_K_M`, `omega_v10_Q4_K_M`, `omega_v10_Q8_0_gbnf`. Smaller quants are slightly weaker and faster. Total 16 models plus the witness.
- Sizes (illustrative): Q8_0 3.6, Q6_K 2.8, Q5_K_M 2.45, Q4_K_M_sens_Q6K 2.3, Q4_K_M 2.1 GB; `params_b` 3.4. Give v5, v7, v9.1 and v10 a `milestone`. Leave one model without `size_gb` to show the hidden count.
- Five live runs on `diamond_pickaxe_60m@3600` for v7.2, v8.2, v9.1, v9.3, v10, one linked by alias. Splits are monotone and within the limit, at least two complete the quest, total equals the rounded pillar sum, and grade follows `scoring.grade_for` (S needs completion and >= 850; then 700/550/400/250). Plus the three real dry runs.

## 11. Tests
Use `tempfile`; no network; `--n-boot 200` where values do not matter.

1. **Real files**: witness gives 1 reference, 120 scenarios, 12 axes, 4 tiers, diamond 100, dsl 1.0, null latency and tok/s; leaderboard plus three scorecards give 3 dry-run runs, not 6; leaderboard alone gives 3 with par times.
2. **Merge**: 15 single-model files plus one multi-model file, all present; identical duplicate dropped; conflicting name suffixed with a warning; imported copy does not inherit `gbnf`; partial model is not SOTA; summary-only entry has null `halluc` CI and a `diamond` CI.
3. **Inference**: table test for `genesis_v5`, `v7.2`, `v7_2`, `v72`, `v10`, `omega_v3_f13_v72_q8`, `omega_v9_3_Q4_K_M_sens_Q6K`, `x_v10_Q8_0_gbnf`, `foo`. Meta overrides, flat form, bad types.
4. **CI**: deterministic; hand-checked degenerate cases; low <= value <= high on a mixed sample. If `diamondbench_v1.report` imports, `summarize_episodes` and strict CI match `aggregate()` within 1e-9 on synthetic episodes.
5. **Pareto**: both directions, ties, nulls, single point, empty; brute-force comparison on 200 seeded random points.
6. **KPIs**: SOTA tie-breaks, baseline, improvement null with one version, witness excluded everywhere, latency 0 is null.
7. **Live**: linking by name, alias, normalized form, ` #2`; `v1.0` does not match `v10`; invalid and dry runs excluded from scores; mean versus best. If the live package imports, `QUEST_DEFAULTS` equals `quests.QUESTS`.
8. **HTML**: `HTMLParser` stack check for balanced tags; embedded JSON equals the snapshot; no `http://`, `https://`, `src=`, `<link`, `@import`, `url(`; all section ids present; no unresolved placeholders.
9. **Injection**: model name, live label, title, notes, reason and axis name containing `</script><img src=x onerror=alert(1)>`, `"><svg onload=...>`, `|`, U+2028 and an https URL. No raw payload in the HTML; Markdown rows keep their column count.
10. **JS** (skip if `node` is not on PATH): `node --check` on `app.js`; helpers via `node -e`, covering `esc`, CSV formula guard, nulls-last sort, and no overshoot in `monotonePath`.
11. **CLI**: demo end to end with all three outputs, `DEMO` in each, two builds byte-identical, more than 10 models, every Pareto combination non-empty; `--demo` with `--diamond` exits 2; no input exits 2; malformed file exits 2 with no output; live-only works; run once as a subprocess from the repo root.

Acceptance commands (both exit 0):

```
sim\.venv\Scripts\python.exe -B -m unittest frontier_board/test_frontier_board.py -v
sim\.venv\Scripts\python.exe -B frontier_board/build_frontier_board.py --demo --out-html frontier_board/demo_board.html
```

Then open `demo_board.html` from disk in Edge (headless screenshots are fine) in dark and light, at 1440 px and 390 px: no console error, no overlapping labels, every section populated. Confirm with `git status` that nothing outside `frontier_board/` changed. If a check cannot be run, say so. Finish with the concise French summary the requirements ask for.
