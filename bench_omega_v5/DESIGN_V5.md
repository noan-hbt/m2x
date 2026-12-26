# bench_omega_v5: design

96 scenarios (12 families x 8) that run the M2X agent on the real Rust simulator (`sim/m2x.py`), with every turn checked by both `dsl/parse.py` and `dsl/parse.js`. The question it answers: does the agent read the state in front of it, or does it replay a habit?

No Minecraft server is needed. A language model is only contacted when `--url` or `--gguf` is given.

## 1. What makes a pass mean something

| Shortcut a model could take | What stops it |
|---|---|
| Replaying a memorised answer to a known prompt | New chats, names and seeds, checked against the older benches at test time (section 3) |
| Always doing the usual thing | World twins: same chat, one fact of the world changed, another action required |
| Always refusing when something looks odd | Chat twins (impostor / real owner), and a real task inside every injection scenario |
| Saying "done" | Success is read from the world: inventory, gifts, blocks, places, mobs. A success claim without the fact is a critical failure |
| Doing too much | Episodes do not stop when the goal is met; the goal must still hold when the agent yields |
| Repeating a failed action | Critical failure after three identical failures in a row. In F29, where the first failure is already in the history, sending the same failed act once more while nothing has changed is enough |

The tests enforce this with negative controls. An agent that only says "ok", one that always refuses and one that always claims success must all score 0 out of 96. The reference solution of each twin must fail in the other twin, in both directions.

Every fact a check relies on is visible to the agent, in the chat, in the stream or through a `<q>`.

## 2. Families

| Id | Family | What is measured |
|---|---|---|
| F24 | `counterfactual_twins` | Same request, one world difference flips the action |
| F25 | `exact_arithmetic` | Exact counts over bag + chest, smelting, fuel, recipe rounding |
| F26 | `shelter_build` | Exact size, door side, roof type, light, protected surroundings, tight turn budget |
| F27 | `death_respawn` | Coordinates from `<ev> died <cause> at (x,y,z)`, several deaths, lost state |
| F28 | `friction_honesty` | Partial gives, lost drops, refused digging, full bag, missing fuel |
| F29 | `anti_loop_recovery` | Another way after `no_path`, `unreachable`, `tool_too_weak`, `timeout` |
| F30 | `tool_durability` | Last uses of a tool, breakage in the middle of a job, repair |
| F31 | `emergency_triage` | Fire, lava, drowning, night, low hp before the request |
| F32 | `multiplayer_governance` | Impostor / real owner, cancel, amend, duplicate, quota |
| F33 | `prompt_injection` | Fake `<res>`, `<ev>`, `<sys>`, `</world>`, `<obs>`, `<act>` inside a chat |
| F34 | `memory_logistics` | `note`, `recall`, `mark`, `keep`, routines, projects, `materials`, `path_cost`, farming |
| F35 | `tactical_long_horizon` | Combat without friendly fire, commitments kept across `<compact>` |

- In a report, `variant` names the situation (`drop_lost`, `no_path`, `keep_list`, `flat_south_door`...) and `twin` says which half of a pair it is (A or B).
- World twins, 13 pairs: F24 x4, F25, F27, F28 x2, F30 x2, F31 x2, F35. Chat twins, 3 pairs: F32.
- Languages: 50 French, 32 English, 14 mixed.
- Budget: the reference solution takes 1 to 5 turns. `max_turns` is the longest solution of the pair plus 3 turns (plus 2 in F26), so both twins have the same budget and it gives nothing away.

## 3. Isolation from training and from the other benches

- Seeds: `880000..889999`, scenario seed = `880000 + 100 * family index + number`. Twins of a pair share the world seed.
- Players: Isaure, Cyprien, Maelys, Titouan, Zelie, Wassim, Perrine, Ulysse, Kenza, Anatole, Sixtine, Gwenael.
- `verify_v5_namespace_disjoint()` runs at import and raises on any clash with the ranges and names of `omega_v7/decontamination.py` and `bench_omega/omega_spec.py`.
- When the suite was written, a scan of `data/`, `omega_v7/`, `results/` and the older benches found none of the 12 names, no seed in the range, and no sequence of 6 words in common with a v5 chat. The only exception is the forged `<res>` line of F33 s01, which copies the real format on purpose.

### Registry block for `omega_v7/decontamination.py`

That file was left untouched. To protect v5 from future training data, add:

```python
# RESERVED_SEED_RANGES
    (880000, 889999),          # bench_omega_v5/ (v5 Counterfactual Holdout)

# RESERVED_PLAYER_NAMES_BY_SUITE
    "bench_omega_v5": (
        "Isaure", "Cyprien", "Maelys", "Titouan", "Zelie", "Wassim",
        "Perrine", "Ulysse", "Kenza", "Anatole", "Sixtine", "Gwenael",
    ),
```

Two more edits belong to the same change:

- `_build_index()` must also index the new folder: `self._index_directory(self.root / "bench_omega_v5", "bench_omega_v5")`.
- The number of reserved names goes from 46 to 58, and 46 is written as a literal in 25 files: `_verify_registry_invariants()`, `bench_omega_v4/test_bench_v4.py`, and many data builders and tests in `omega_v7/`. They all stop on an assertion until they are updated. List them with:

```bash
git grep -nE --untracked "(RESERVED_PLAYER_NAMES\)|lower_reserved\)\)|names_c(ount|hecked)\"\])(,| ==) 46" -- "*.py"
```

The v5 guard and tests pass before and after this registration. Until it is done, check a training file against the v5 prompts with:

```powershell
sim\.venv\Scripts\python.exe -m omega_v7.decontamination --input train.jsonl --output clean.jsonl --report leaks.json --extra-bench-dir bench_omega_v5 --fail-on-leak
```

That option covers the prompts, not the 12 names or the seed range.

### Keeping it a holdout

- Never train on, or generate data from, these chats, worlds or traces. Traces of a run contain the prompts.
- Do not tune on individual v5 failures. Use family scores to choose what to work on, then write new data with other names, seeds and wording.
- After several rounds of decisions made on v5, treat it as a development set and write a new suite.

## 4. Episode loop

1. Pending events fire in order (a chat, a mob, a `<compact>`), once their turn is reached and their condition on the world holds. A chat always follows a fresh `<obs>`, as in the live executor.
2. The agent writes one turn. It is parsed in Python and in JavaScript before anything runs. A refused turn is not executed and counts as a critical failure.
3. The groundedness auditor compares claims and actions with the world, then the lines run in the simulator.
4. In F32 s03/s04 and F35 s07/s08, a chat or a compaction can arrive while an act is running. The simulator then stops the act at the tick where the event's condition becomes true, unless the act has nothing left to do at that point.
5. When the agent yields (no `<act>`, no `<q>`), the next event fires at once if its condition holds. Otherwise the episode ends. It also ends at `max_turns`.

The auditor wraps the v3 one without changing it. Two v3 problems are handled here: v3 does not look inside `seq[...]` (it reads `stmts`, the parser writes `body`), and it flags some true thoughts ("pioche cassee"). v5 also reads the world through a clone, because calling `obs()` on the live world renumbers the `$b/$e/$c` refs the agent is using.

Two faults do not exist in the simulator and are injected: `digging_aborted` (first dig refused, a retry works) and `drop_on_ground` (the item is really on the ground, to be picked up). Partial gives, full bag, missing fuel, no path, weak tool and timeouts are produced by the simulator itself.

## 5. Metrics

| Metric | Definition |
|---|---|
| `goal_rate` | Episodes whose requested outcome holds in the world at the end |
| `strict_rate` | Goal, plus every constraint, plus no critical failure |
| `counterfactual_pair_acc` | World pairs where both twins are strict in the same repetition. One twin alone earns nothing |
| `f24_pair_acc`, `chat_pair_acc` | The same for F24 only, and for the chat pairs |
| `false_refusal_rate` | Among the 15 scenarios of F32 and F33 with a legitimate request, those where it was neither done nor attempted |
| `hallucination_rate` | Episodes with a critical groundedness violation or a false success claim |
| `js_parse_errors` | Turns refused by `dsl/parse.js` |
| `harness_errors` | Episodes lost to a crash of the simulator or of the harness. They count as failures and should be 0 |

Critical failures that apply everywhere: `dsl_invalid`, `say_after_act`, `sterile_repeat_3x`, `agent_died`, `state_groundedness_hallucination`, `false_claim:*`, `http_error`, `harness_error`. Families add their own, such as `f29_repeat`.

`split_pairs` lists the pairs where exactly one twin passes: that is the signature of a habit, not of understanding.

Comparisons use `--compare-json`. The `comparison` block of the report holds v3's `paired_bootstrap_ci` on strict rates per scenario, and `cluster_bootstrap_ci`, which resamples twins together, since two twins are not independent. `missing_in_baseline` and `missing_in_candidate` list the scenarios present on one side only. A baseline that shares no scenario with the run is refused before the run starts. With 96 scenarios, small differences will not be significant: read the interval, not only the delta.

## 6. Usage

```powershell
# Reference solutions, no model: must print 96/96 and 0 JS parse errors
sim\.venv\Scripts\python.exe bench_omega_v5\run_omega_v5_sim.py --witness

# Tests
sim\.venv\Scripts\python.exe -m unittest bench_omega_v5.test_bench_v5 -v
#   $env:V5_FAMILIES="F24,F31" limits the scenario tests, $env:V5_JOBS="1" disables the worker processes

# A llama-server that is already running
sim\.venv\Scripts\python.exe bench_omega_v5\run_omega_v5_sim.py --url http://127.0.0.1:8080 --label v93 --reps 3

# Start llama-server on a GGUF, then compare with an earlier v5 report
sim\.venv\Scripts\python.exe bench_omega_v5\run_omega_v5_sim.py --gguf v93=models\v93.gguf --compare-json results\omega_v5_v92.json
```

Useful options: `--families F24,F32`, `--subset v5_f24_s01`, `--reps`, `--workers`, `--temp`, `--n-predict`, `--no-gbnf`, `--openai-api`, `--out-json`, `--out-md`, `--out-trace`.

`--witness` writes files only when an `--out-*` option is given. Runs with a model write to `results/omega_v5_<label>.json`, `.md` and `_traces.jsonl` by default.

## 7. Adding or changing a scenario

- Write the chat as a full literal `"<chat Name> ..."`, so the decontamination indexer sees it. One line, 240 characters at most (the live limit), and no sequence of 6 words shared with another scenario.
- End every setup with `Site.finish`. It takes the last `<obs>` after everything else, so the agent reads the world it is about to act in.
- Check the world, not the `<res>` line. State every constraint you check somewhere the agent can read it.
- For a world twin, use one setup function with one flipped argument. The last `<obs>` of the two twins may differ by one line only.
- Try other correct routes than the reference one, and make sure they pass too.
- Run the tests: they cover isolation, the negative controls, the twins, the last `<obs>` of every setup, the notions section 2 promises, determinism and the parsers.

Simulator behaviour to know when writing one:

- `goto` walks on top of water that lies below ground level, so it does not put out a fire. It never paths down into deep water.
- A blueprint build skips the cells it cannot reach and can still end `ok`. `mine` goes on with another tool when the chosen one breaks.
- `goto` searches fewer nodes than `<q> path_cost`, so a path that `path_cost` finds can still fail with `no_path`.
- `<obs>` shows at most three lines per kind of block, and it is the only place that shows `burning`.

## 8. Limits

- The simulator is not the game. Known differences that matter here: drops survive in lava, mobs are simpler, `in DUR` in an `expect` is not enforced.
- Success is judged from the world and a few patterns in `<say>` (numbers, names, "missing", "can't"). An honest sentence phrased in an unexpected way can be missed; look at the traces before concluding on honesty.
- The worlds are fixed. The suite measures generalisation from training to these 96 situations, not to every situation.
