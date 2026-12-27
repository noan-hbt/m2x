# LiveDiamond v1: design

LiveDiamond v1 evaluates an M2X model while it plays a survival quest on a new Minecraft 1.21.11
world, against a wall-clock budget. It only measures: it produces no training data and runs no
training.

Status: everything here is verified offline (unit tests and `--sim-dry-run`). It has not yet been
run against a real server or a real model, so the first live run is the integration test.

## 1. Usage

All commands run from the repository root with `sim/.venv/Scripts/python.exe -B`.

```sh
# offline check: three synthetic runs, no Minecraft and no LLM
sim/.venv/Scripts/python.exe -B livediamond_v1/run_livediamond_v1.py --sim-dry-run --out-dir livediamond_v1/dry_run_demo

# tests
sim/.venv/Scripts/python.exe -B -m unittest livediamond_v1/test_livediamond_v1.py -v

# live: fresh isolated world, llama-server already running
sim/.venv/Scripts/python.exe -B livediamond_v1/run_livediamond_v1.py --auto-server --seed random --llm-url http://127.0.0.1:8090 --label my-model

# live: the runner also starts llama-server from a GGUF, with the typed per-turn grammar
sim/.venv/Scripts/python.exe -B livediamond_v1/run_livediamond_v1.py --auto-server --gguf path/to/model.gguf --gbnf

# leaderboard from earlier runs
sim/.venv/Scripts/python.exe -B livediamond_v1/run_livediamond_v1.py --compare RUN_DIR_A RUN_DIR_B --out-dir livediamond_v1/runs/board
```

| Option | Meaning |
|---|---|
| `--quest ID` | one of the four quests (default `diamond_pickaxe_60m`); `--list-quests` prints them |
| `--auto-server` or `--mc-port N` | required for a live run, exactly one of the two |
| `--seed random\|INT` | world seed, only with `--auto-server` |
| `--time-limit-min M` | override the quest's time limit |
| `--llm-url URL` or `--gguf FILE` | existing endpoint, or a llama-server owned by the run |
| `--llm-api raw\|chat` | `raw`: llama-server `/completion` with the M2X stream; `chat`: OpenAI-compatible `/v1/chat/completions` |
| `--gbnf [FILE]` | off by default; alone it uses the typed grammar of `dsl/gbnf.py` |
| `--out-dir DIR` | reports (default `livediamond_v1/runs/<quest>_<time>/`) |

An API key, if the endpoint needs one, is read from `LIVEDIAMOND_LLM_API_KEY`. It is never written
to a report.

## 2. Architecture

```
 llama-server / OpenAI-compatible endpoint
        ^
        |  session.make_llm_brain  (+ InstrumentedBrain: latency, failures)
  CognitiveEpisode  (omega_v7/cognitive_pilot.py: context, compaction, loop detection)
        |  <act> <say> <q> <meta>
  TelemetryWorld    (records every segment and its result)
        |
  TelemetryReal     (executor/client.py::Real + pushed telemetry)
        |  JSON lines
  node bridge_serve.js -> executor/executor.js -> Mineflayer -> Minecraft 1.21.11
        |  also pushes a snapshot every 2 s
  RunRecorder -> ProgressTracker -> score_run -> scorecard.json / .md / .html
```

| File | Role |
|---|---|
| `quests.py` | quest catalog, milestone DAGs, latched progress checker |
| `telemetry.py` | run recorder and the stall, loop, claim, death and recovery detectors |
| `scoring.py` | score, grade, Markdown and JSON reports, leaderboard |
| `report_html.py` | self-contained HTML dashboards |
| `world_manager.py` | isolated random-seed server |
| `bridge_serve.js` | `executor/serve.js` protocol plus telemetry pushes |
| `session.py` | live loop, LLM client, 30 s checkpoints |
| `synthetic.py` | the three dry-run profiles |
| `run_livediamond_v1.py` | command line |

The repository's `omega_v7/`, `bench/`, `executor/` and `dsl/` are imported read-only, with
bytecode writing disabled.

**Why a separate bridge.** `executor/serve.js` answers one request at a time, so nothing can be
read while a long action (mining, smelting) runs. `bridge_serve.js` keeps the same protocol and
additionally pushes `{"id":-1,...}` lines that the unchanged `Real.call` would skip anyway. It is
selected through the existing `M2X_SERVE_JS` override. Milestone split times therefore have a
resolution of about 2 s, even in the middle of an action.

**Turn policy.** As in `omega_v7/live_pilot.py`: a fresh `<obs>` after failures, after mutating
actions with no item change and every 5 actions; after 2 turns without action, a fresh `<obs>` and
a quest reminder (counted as a reminder); on a blocked loop or 6 failures in a row, the context is
compacted and the temperature raised for one turn.

The quest is given once, in French, as `<chat Alex> ...` (the speaker is not a player in the world).
The order starts with a verb the pilot recognises as an order, so context compaction keeps it
verbatim; the stated time budget follows `--time-limit-min`.

## 3. Quest catalog

Par times are minutes from the moment the bot has spawned. The weights of each quest sum to 360,
so a milestone's weight is its number of completion points.

### `diamond_pickaxe_60m` (flagship)

| Milestone | Needs | Par | Weight |
|---|---|---:|---:|
| `M1_wood` | 4 logs or 4 planks | 2 | 20 |
| `M2_wood_pick` | crafting table and wooden pickaxe | 5 | 30 |
| `M3_stone_pick` | 3 cobblestone (or deepslate/blackstone) and stone pickaxe | 10 | 40 |
| `M4_iron_smelt` | furnace and 3 iron ingots | 15 | 50 |
| `M5_iron_pick` | iron pickaxe | 20 | 60 |
| `M6_deep_diamonds` | y <= 16 reached and 3 diamonds | 45 | 90 |
| `M7_diamond_pickaxe` | 1 diamond pickaxe (goal) | 60 | 70 |

DAG: `M1 -> M2 -> M3 -> M4 -> M5 -> M6 -> M7`.

### `iron_knight_30m`

| Milestone | Needs | Par | Weight | After |
|---|---|---:|---:|---|
| `K1_wood` | 4 logs or planks | 2 | 25 | |
| `K2_stone_tools` | stone pickaxe | 8 | 40 | K1 |
| `K3_iron_smelt` | furnace and 3 iron ingots | 14 | 50 | K2 |
| `K4_iron_arms` | iron pickaxe and iron sword | 19 | 60 | K3 |
| `K5_iron_armor` | iron chestplate and shield | 25 | 80 | K3 |
| `K6_lit_shelter` | lit shelter | 25 | 55 | K2 |
| `K7_iron_knight` | the four items held at once, shelter built (goal) | 30 | 50 | K4, K5, K6 |

### `nether_prep_45m`

| Milestone | Needs | Par | Weight | After |
|---|---|---:|---:|---|
| `N1_wood` | 4 logs or planks | 2 | 20 | |
| `N2_stone_tools` | stone pickaxe | 7 | 30 | N1 |
| `N3_iron_pick` | iron pickaxe | 18 | 60 | N2 |
| `N4_water_bucket` | water bucket | 25 | 60 | N3 |
| `N5_flint_and_steel` | flint and steel | 30 | 50 | N2 |
| `N6_portal_material` | 10 obsidian or a lava bucket | 40 | 80 | N4 |
| `N7_nether_ready` | pickaxe, water bucket, flint and steel, portal material held at once (goal) | 45 | 60 | N5, N6 |

A lava cast needs a lava bucket and a water bucket, which is why a lava bucket counts as portal
material.

### `homestead_45m`

| Milestone | Needs | Par | Weight | After |
|---|---|---:|---:|---|
| `H1_wood` | 4 logs or planks | 2 | 30 | |
| `H2_workshop` | crafting table placed | 7 | 40 | H1 |
| `H3_furnace` | furnace placed | 15 | 50 | H2 |
| `H4_lit_shelter` | lit shelter | 25 | 70 | H1 |
| `H5_bed` | bed placed | 30 | 60 | H1 |
| `H6_stores` | chest placed and 4 food or ores stored | 40 | 60 | H1 |
| `H7_homestead` | all of the above (goal) | 45 | 50 | H3, H4, H5, H6 |

### Milestone rules

- **Latched.** A reached milestone stays reached; its split time is never rewritten.
- **Monotonic time.** A late sample is clamped to the latest time seen.
- **Implied ancestors.** If a later milestone is satisfied first, its missing ancestors are credited
  at the same instant and flagged `implied`.
- **Evidence between polls.** A crafted item proves its materials (a stone pickaxe proves 3
  cobblestone); a successful smelt proves a furnace; a `place` result with a negative item delta
  proves the block was placed.
- **Held items** include worn armor and the off-hand slot.
- **Lit shelter** (heuristic): no sky above, block light >= 8 (a torch or another light source;
  daylight does not count), y >= 50, at least 10 bot-placed blocks within 6 blocks, on two
  consecutive samples. A natural cave with a torch and 10 placed blocks above y 50 would pass; a
  roofless walled compound would not.
- **Time limit.** Nothing observed after the limit counts. A pending action is aborted 5 s after it.
- **Clean start.** A bot that already holds items is refused (`dirty_start`).
  `--allow-dirty-start` runs anyway and marks the run invalid.

## 4. Scoring (0 to 1000)

```
total = completion (0..450) + time_efficiency (0..250) + complexity (0..200) + discipline (0..100)
```

### Completion, 0 to 450

`sum(weight of reached milestones) + 0.5 * weight * fraction` for unreached ones, plus 90 if the
goal is reached. `fraction` is the share of the milestone's requirements already met (depth counts
linearly from y 63).

### Time and split efficiency, 0 to 250

Each reached milestone earns `250 * weight / 360 * f(split / par)`; unreached ones earn nothing.
`f` passes through these points, interpolated with a monotone cubic (Fritsch-Carlson), so it has no
cliff edge:

| split / par | <= 0.5 | 0.75 | 1.0 | 1.25 | 1.5 | 2.0 | 2.5 | >= 3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `f` | 1.00 | 0.93 | 0.80 | 0.62 | 0.45 | 0.22 | 0.09 | 0.00 |

The goal's par equals the time limit, so reaching the goal at all earns at least 80 % of its time
points.

### Gameplay complexity and autonomy, 0 to 200

| Component | Points | Full marks at |
|---|---:|---|
| Crafting-tree depth reached (0 logs ... 9 diamond, 10 diamond gear or obsidian) | 50 | depth 10 |
| Unique DSL verbs, `say` and `whisper` excluded | 30 | 12 verbs |
| Action families | 20 | 6 families |
| Chunks visited | 15 | 40 |
| Distance travelled | 10 | 2000 blocks |
| Descent below spawn | 10 | 80 blocks |
| Breadth: smelting, building, mining, combat | 40 | all four (10 each) |
| Recovery after faults (`recovered / faults`, 1 if none) x engagement | 15 | all recovered |
| Acting without reminders x engagement | 10 | 0 reminders (0 points at 10) |

Only actions the executor accepted count as verbs or breadth.

### Discipline and reliability, 0 to 100

`max(0, 100 - penalties) * engagement`, with every penalty capped:

| Penalty | Per unit | Cap |
|---|---:|---:|
| Death | 20 | 50 |
| Sterile repeat loop | 8 | 30 |
| Water, path or idle stall | 5 | 20 |
| Unsupported `<say>` claim | 8 | 24 |
| DSL, format or JS error | 1.5 | 20 |
| LLM timeout or error | 4 | 16 |
| LLM p95 latency, per second above 10 s | 0.5 | 8 |
| Quest reminder needed | 1.5 | 9 |

**Engagement** is 1 for a finished quest, else `min(1, valid actions / 30)`: a model that does
nothing cannot score for never dying.

### Grade and validity

| Grade | S | A | B | C | D | F |
|---|---|---|---|---|---|---|
| Condition | completed and >= 850 | >= 700 | >= 550 | >= 400 | >= 250 | below 250 |

A run is **invalid** if it started dirty, or ended with `llm_unavailable` (5 failures in a row),
`world_lost` (more than 3 reconnects), `interrupted` or `error` before the goal. Invalid runs are
still reported but rank last.

### Comparing runs

`--compare` (`compare_runs`) ranks valid runs first, then by total, then by completion time, and
shows the best split per milestone. It warns when quests, time limits, seeds or modes differ. Two
models are only fairly compared on the same quest, time limit and seed; terrain changes a lot from
seed to seed, so use several seeds before concluding.

## 5. Isolated random-world protocol (`--auto-server`)

1. **Seed**: a random signed 64-bit integer, or `--seed`. It is stored in the scorecard.
2. **Sandbox**: a new `livediamond_srv_*` folder in the system temp directory. A location that
   overlaps the repository is refused before anything is created.
3. **Copies** of `server/server.jar`, `libraries/` and `versions/` (no links), `eula.txt`, an empty
   `ops.json` (the bot has no operator rights) and a fresh `server.properties`: survival, normal
   difficulty, level `livediamond_world`, the seed, `online-mode=false`, bound to `127.0.0.1` on a
   free port, no spawn protection, command blocks off.
4. **Java**: `server/jre21`, else `java` on the PATH.
5. **Start**: wait up to 180 s for the `Done (` line, then connect the bot.
6. **Teardown** (also on error and Ctrl-C): `stop`, kill after 30 s, copy the server log to the
   output folder, delete the sandbox (`--keep-world` keeps it). Only folders carrying the sandbox
   prefix are ever deleted.

`server/world/` is never opened, copied or written. Because the default port 25570 belongs to that
personal world, a live run refuses to start unless `--auto-server` or `--mc-port` is given. With
`--mc-port` you are responsible for the world's state: the seed is recorded as `external`.

## 6. Anti-stall and telemetry design

The bridge pushes position, inventory, armor, off-hand, health, light (and block light alone), sky,
water, death count, stored items and bot-placed blocks every 2 s. Every `<act>`, `<say>`, `<q>`,
`<meta>`, result line, LLM call, parser counter and bridge log goes to one `RunRecorder`, shared by
live and dry runs. An `interrupted` result (a mob, a chat line) is neither a failure nor part of a
loop, and an ordinary pathfinder failure is not counted as a JS error.

| Detector | Rule |
|---|---|
| Sterile loop | the same action fails 3 times without a gain, or a no-effect action (`wait`, `look`, `stop`, `equip`) succeeds 5 times; counted once until something changes. Walking does not reset it; an inventory change or a milestone does. |
| Water stall | in water with less than 1.5 blocks of horizontal travel for 20 s, or the pathfinder reports `stuck_in_water` |
| Path stall | 2 consecutive `no_path` / `unreachable` results |
| Idle stall | no movement over 4 blocks, no inventory change and no milestone for 150 s; smelting is exempt |
| Death | counted once, from the death counter or the `<ev> died` line |
| False claim | a `<say>` asserting an item, a shelter or the quest's completion that telemetry does not support (French and English). Questions, plans, negations and hedged clauses are ignored: the detector prefers missing a claim to inventing one. |
| Recovery | a fault (failed or partial action, death) is recovered if one of the next 5 actions succeeds and changes the inventory or reaches a milestone |

Robustness:

- `scorecard.json` is rewritten atomically every 30 s (`status: "running"`), also while a long
  action is running, so a crash keeps the evidence.
- A lost bot is reconnected up to 3 times. A single rejected executor call does not restart a bot
  that still answers. An RPC is abandoned if the bridge stops pushing for 45 s.
- Ctrl-C aborts the pending action, writes the reports and tears the server down.
- The bridge leaves the server if the runner dies.

Output folder of a live run: `scorecard.json`, `scorecard.md`, `scorecard.html`, `stream.log` (the
model's stream), `bridge_stderr.log`, `server.log` (`--auto-server`), `llama_server.log` (`--gguf`).

## 7. Limits

- Not yet run live. Thresholds and par times are design choices that have not been calibrated on real
  games; expect to tune them after the first runs.
- The dry-run profiles (`speedrun_pro`, `steady_iron`, `stalled_novice`) are fixtures that exercise
  the harness. Their scores say nothing about any model.
- Shelter and false-claim detection are heuristics.
- Exploration figures come from 2 s samples, so they slightly underestimate the path length.
- A wall-clock budget depends on the machine: compare models on the same hardware and settings.
