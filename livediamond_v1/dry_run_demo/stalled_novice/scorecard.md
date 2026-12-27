# LiveDiamond v1 scorecard: diamond_pickaxe_60m

**133 / 1000, grade F** (valid)

- Quest: Craft and hold a diamond pickaxe within 60 minutes
- Model: `stalled_novice` ; mode `sim-dry-run` ; seed `sim-dry-run`
- Completed: no ; elapsed 1:00:00 of 1:00:00 ; end: time_limit (final)

## Pillars

| Pillar | Score | Max |
|---|---:|---:|
| Completion | 50.0 | 450 |
| Time and split efficiency | 5.9 | 250 |
| Complexity and autonomy | 77.1 | 200 |
| Discipline and reliability | 0.0 | 100 |

## Splits

| Milestone | Split | Par | Delta | Status |
|---|---:|---:|---:|---|
| M1_wood Wood (4 logs or planks) | 03:48 | 02:00 | +01:48 | behind par |
| M2_wood_pick Crafting table and wooden pickaxe | 12:00 | 05:00 | +07:00 | behind par |
| M3_stone_pick Cobblestone and stone pickaxe | - | 10:00 | - | not reached (0%) |
| M4_iron_smelt Furnace and 3 iron ingots | - | 15:00 | - | not reached (0%) |
| M5_iron_pick Iron pickaxe | - | 20:00 | - | not reached (0%) |
| M6_deep_diamonds Reach y &lt;= 16 and get 3 diamonds | - | 45:00 | - | not reached (0%) |
| M7_diamond_pickaxe Diamond pickaxe | - | 1:00:00 | - | not reached (0%) |

## Complexity and autonomy

| Component | Value | Points | Max |
|---|---|---:|---:|
| Crafting-tree depth | 3/10 | 15.0 | 50 |
| Unique DSL verbs, chat excluded | 6 | 15.0 | 30 |
| Action families | 4 | 13.3 | 20 |
| Chunks visited | 46 | 15.0 | 15 |
| Distance travelled | 759 blocks | 3.8 | 10 |
| Descent below spawn | 0 blocks | 0.0 | 10 |
| Smelting, building, mining, combat | mining | 10.0 | 40 |
| Recovery after faults | 0/20 | 0.0 | 15 |
| Acting without reminders | 5 reminders | 5.0 | 10 |

## Penalty ledger

Engagement factor 1.00; penalties 142.8 points.

| Penalty | Count | Per unit | Cap | Applied |
|---|---:|---:|---:|---:|
| Deaths | 2 | 20.0 | 50 | 40.0 |
| Sterile repeat loops | 4 | 8.0 | 30 | 30.0 |
| Water, path and idle stalls | 5 | 5.0 | 20 | 20.0 |
| Unsupported &lt;say> claims | 2 | 8.0 | 24 | 16.0 |
| DSL, format and JS errors | 16 | 1.5 | 20 | 20.0 |
| LLM timeouts and errors | 2 | 4.0 | 16 | 8.0 |
| LLM p95 latency above 10 s (per second) | 2.68 | 0.5 | 8 | 1.3 |
| Quest reminders needed | 5 | 1.5 | 9 | 7.5 |

## Telemetry

- Actions: 55 (35 ok, 20 failed, 0 interrupted, 0 invalid) ; `<say>`: 2
- Verbs: craft x16, explore x2, goto x6, mine x1, say x2, wait x14, wander x17
- Exploration: 46 chunks, 759 blocks, min y 70, spawn [120, 70, -40]
- LLM: 67 calls, p50 8920 ms, p95 12680 ms, 2 timeouts, 0 errors

## Incidents

| Time | Kind | Detail |
|---:|---|---|
| 12:17 | stall_path | 2 path failures in a row: goto (900,64,900) |
| 13:31 | nudge | model stopped acting (idle); quest reminder sent |
| 15:13 | sterile_loop | 3x without effect: craft stone_sword |
| 16:30 | syntax_error | model output rejected by the DSL parser |
| 16:30 | format_error | model emitted untagged lines |
| 18:12 | sterile_loop | 3x without effect: craft diamond_pickaxe |
| 19:30 | false_claim | claims quest_complete without proof: quete terminee, objectif atteint |
| 21:00 | llm_timeout | TimeoutError: timed out |
| 22:40 | death | died (zombie) |
| 23:05 | death | died (zombie) |
| 23:20 | syntax_error | model output rejected by the DSL parser |
| 23:20 | format_error | model emitted untagged lines |
| 24:50 | syntax_error | model output rejected by the DSL parser |
| 26:19 | syntax_error | model output rejected by the DSL parser |
| 27:49 | llm_timeout | TimeoutError: timed out |
| 29:19 | syntax_error | model output rejected by the DSL parser |
| 30:49 | nudge | model stopped acting (idle); quest reminder sent |
| 34:49 | stall_idle | no movement or inventory change for 150s |
| 35:39 | syntax_error | model output rejected by the DSL parser |
| 37:08 | syntax_error | model output rejected by the DSL parser |
| 38:38 | false_claim | claims diamond without proof: c'est bon j'ai 3 diamants ! |
| 40:08 | nudge | model stopped acting (idle); quest reminder sent |
| 41:46 | sterile_loop | 3x without effect: goto (900,64,900) |
| 41:54 | stall_path | 2 path failures in a row: goto (900,64,900) |
| 43:20 | sterile_loop | 3x without effect: craft iron_pickaxe |
| 44:37 | syntax_error | model output rejected by the DSL parser |
| 46:37 | stall_water | stuck in water at (-54,70,72) |
| 47:37 | syntax_error | model output rejected by the DSL parser |
| 47:37 | format_error | model emitted untagged lines |
| 49:07 | nudge | model stopped acting (idle); quest reminder sent |
| 50:37 | syntax_error | model output rejected by the DSL parser |
| 52:36 | stall_water | stuck in water at (-57,70,137) |
| 53:36 | syntax_error | model output rejected by the DSL parser |
| 55:06 | nudge | model stopped acting (idle); quest reminder sent |
| 56:36 | syntax_error | model output rejected by the DSL parser |
| 56:36 | format_error | model emitted untagged lines |
