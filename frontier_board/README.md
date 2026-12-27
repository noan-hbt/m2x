# M2X Frontier Board

Offline benchmark dashboard generator. Python 3.12 standard library only. Generated HTML
contains its CSS, JavaScript, SVG charts, and normalized data; no installation, network,
Minecraft server, or LLM server is needed.

Run commands from the repository root:

```powershell
sim\.venv\Scripts\python.exe -B frontier_board\build_frontier_board.py --demo --out-html frontier_board\demo_board.html
sim\.venv\Scripts\python.exe -B frontier_board\build_frontier_board.py --diamond diamondbench_v1\witness_report.json --live-dir livediamond_v1\dry_run_demo --out-html frontier_board\board.html --out-json frontier_board\snapshot.json --out-md frontier_board\leaderboard.md
sim\.venv\Scripts\python.exe -B frontier_board\build_frontier_board.py --diamond-dir diamondbench_v1\results --live-dir livediamond_v1\runs --meta frontier_board\meta.json
sim\.venv\Scripts\python.exe -B -m unittest frontier_board/test_frontier_board.py -v
node --check frontier_board/assets/app.js
```

`--diamond`, `--diamond-dir`, `--live`, and `--live-dir` accept multiple paths and repeated
flags. Explicit invalid files fail; unrelated or invalid directory entries produce warnings.
Live-only boards are supported. Outputs may be written anywhere, including next to the
inputs; the CLI refuses to overwrite an explicit input or any existing DiamondBench or
LiveDiamond JSON file. With no output flag, HTML goes to `frontier_board/frontier_board.html`
(or `demo_board.html` with `--demo`). Use `--title` to customize the heading and `--n-boot 0`
to disable bootstrap intervals (default: 2000 replicates).

Demo mode is mutually exclusive with real input flags and metadata. Its 16 historical
models and five linked arena runs are invented; only the witness reference is measured.
Three original arena dry runs remain labelled DRY RUN. Demo output is deterministic and
never creates benchmark-format files. Illustrative sizes, speeds, regressions, and scores
must not be cited as measured model performance.

## Metadata

Wrapped and flat objects are accepted. Model keys must match report names; conflicting
report names receive a source suffix and fall back to their original metadata key.

```json
{
  "models": {
    "m2x-v9.3-Q8_0": {
      "order": 9.3,
      "family": "OMEGA v9",
      "version": "v9.3",
      "release_date": "2026-12-26",
      "quant": "Q8_0",
      "size_gb": 3.6,
      "params_b": 3.4,
      "tok_per_s": 88.0,
      "latency_ms": 640,
      "gbnf": false,
      "notes": "Same hardware and decoding settings",
      "tags": ["rl"],
      "milestone": "First RL checkpoint",
      "aliases": ["m2x-v9.3"],
      "reference": false
    }
  }
}
```

All fields are optional; null leaves inference intact. `order` is the lineage rank: any
increasing scale works (versions such as `9.3`, or 1, 2, 3…), but give it to every model or
to none, because a model without it is placed by the version parsed from its name. Family,
version, quantization, GBNF and lineage are inferred from names when possible. Unknown values remain null. Dates must be ISO `YYYY-MM-DD`;
numbers must be finite and non-negative; booleans are not numbers. Unknown metadata fields
and unloaded model names generate warnings. Metadata speed values override measured ones
and their source is retained in the snapshot.

## Metrics and comparison rules

Diamond is 100 times the mean across axes of tier-weighted strict success, using file
weights or defaults L1/L2/L3/L4 = 1/2/3/4. Rates are scenario means over repetitions;
more repetitions do not increase scenario sample size. File summary estimates remain
authoritative; discrepancies with recomputed episode scores generate warnings.

Strict means every requirement passed; Goal means the requested goal passed. World CF and
Chat CF count twin pairs for which both sides pass in matching repetitions. Hard is the
scenario-count-weighted L3/L4 strict mean, available only when both tiers exist. Hallucination
includes ungrounded state claims and false success claims. Lower hallucination is better.
Failure taxonomy categories overlap and do not sum to 100%.

DiamondBench v1 does not report DSL validity directly. Unless explicitly reported, DSL is
`1 - taxonomy.syntax`: the scenario mean share of episodes in which every turn parsed.
It is not the fraction of individual valid turns. A reported DSL estimate has no derived CI.

Intervals use a seeded stratified cluster bootstrap: twin scenarios stay together, axes
are resampled separately. Intervals reflect scenario sampling only; zero-width intervals
at 0% or 100% do not establish certainty. Hallucination and derived DSL intervals require
episodes; other intervals require their scenario/pair inputs. Strict uses a reported CI
when present. Summary-only reports retain supported intervals.

Average turn latency pools positive request latencies, falling back to positive summary
latency. p95 uses nearest rank. Throughput is total positive tokens divided by positive
latency for eligible requests, **per request, includes prompt processing**. Missing/zero
latencies, missing sizes and zero token counts remain unknown, displayed as an en dash.

Witness models are references (`REF`); they remain visible in comparisons but do not enter
SOTA, model/episode counts, evolution, or Pareto calculations. A reference flag in metadata
can mark other models. Models with scenario sets different from the chosen largest common
set are PARTIAL and excluded from KPIs and Pareto. Different repetition counts warn.
Unversioned models appear separately on the timeline and cannot serve as baseline.

SOTA ordering: Diamond descending, Strict descending, size ascending (unknown last), name.
Baseline is the best eligible model at the earliest known lineage order. Improvement needs
at least two distinct known orders. Pareto dominance uses at least equal performance on
both axes and strictly better on one; ties all remain. Throughput is maximized; size,
latency and average turns are minimized. Frontiers are precomputed in Python.

Live scores range from 0 to 1000. Only valid final measured runs (demo runs on demo boards)
enter metrics. Synthetic/dry runs remain visible in the Arena. Quests with different time
limits are separate. Model Live score is the **mean** eligible score on the primary quest;
best score and run count remain available. Primary quest favors the most eligible linked
runs, then diamond pickaxe at 3600 seconds. Labels link by exact model name, metadata alias,
or a unique normalized separator-preserving match. Invalid or running runs do not rank.
False claims are labelled as a hallucination proxy, not a direct Diamond hallucination rate.

## Interface and export

One scrolling page contains evolution, Pareto, sortable leaderboard, capability diagnostics,
and the LiveDiamond Arena. Timeline and leaderboard filters are independent. Up to six
pinned models drive the radar, difficulty curves and taxonomy bars; pins survive filtering.
All models remain in the heatmap. Head-to-head comparisons use only shared non-null scenarios.
The theme persists locally when browser storage is available.

CSV and copied Markdown use the current filtered, sorted leaderboard. CSV includes raw
full-precision values and provenance, quotes according to RFC 4180, and guards spreadsheet
formula text. Clipboard fallback provides selected text when browser clipboard permissions
are unavailable. Python JSON uses schema `m2x-frontier-board/1`. Paths in published snapshots
contain basenames only; traces, streams and final world states are excluded.

## Publish

Open the generated HTML directly using `file://`. To publish on GitHub Pages, copy the
single generated HTML into your Pages publishing directory as `index.html`, then use your
repository's normal Pages publishing workflow. No build service, external assets, API keys,
or benchmark servers are required. Review model notes, labels and warnings before publishing.
