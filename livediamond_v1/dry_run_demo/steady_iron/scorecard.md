# LiveDiamond v1 scorecard: diamond_pickaxe_60m

**521 / 1000, grade C** (valid)

- Quest: Craft and hold a diamond pickaxe within 60 minutes
- Model: `steady_iron` ; mode `sim-dry-run` ; seed `sim-dry-run`
- Completed: no ; elapsed 1:00:00 of 1:00:00 ; end: time_limit (final)

## Pillars

| Pillar | Score | Max |
|---|---:|---:|
| Completion | 230.0 | 450 |
| Time and split efficiency | 86.4 | 250 |
| Complexity and autonomy | 150.4 | 200 |
| Discipline and reliability | 54.5 | 100 |

## Splits

| Milestone | Split | Par | Delta | Status |
|---|---:|---:|---:|---|
| M1_wood Wood (4 logs or planks) | 02:12 | 02:00 | +00:12 | behind par |
| M2_wood_pick Crafting table and wooden pickaxe | 05:45 | 05:00 | +00:45 | behind par |
| M3_stone_pick Cobblestone and stone pickaxe | 12:12 | 10:00 | +02:12 | behind par |
| M4_iron_smelt Furnace and 3 iron ingots | 19:12 | 15:00 | +04:12 | behind par |
| M5_iron_pick Iron pickaxe | 26:48 | 20:00 | +06:48 | behind par |
| M6_deep_diamonds Reach y &lt;= 16 and get 3 diamonds | - | 45:00 | - | not reached (66%) |
| M7_diamond_pickaxe Diamond pickaxe | - | 1:00:00 | - | not reached (0%) |

## Complexity and autonomy

| Component | Value | Points | Max |
|---|---|---:|---:|
| Crafting-tree depth | 9/10 | 45.0 | 50 |
| Unique DSL verbs, chat excluded | 7 | 17.5 | 30 |
| Action families | 4 | 13.3 | 20 |
| Chunks visited | 204 | 15.0 | 15 |
| Distance travelled | 3028 blocks | 10.0 | 10 |
| Descent below spawn | 58 blocks | 7.2 | 10 |
| Smelting, building, mining, combat | smelting, mining | 20.0 | 40 |
| Recovery after faults | 8/9 | 13.3 | 15 |
| Acting without reminders | 1 reminders | 9.0 | 10 |

## Penalty ledger

Engagement factor 1.00; penalties 45.5 points.

| Penalty | Count | Per unit | Cap | Applied |
|---|---:|---:|---:|---:|
| Deaths | 1 | 20.0 | 50 | 20.0 |
| Sterile repeat loops | 1 | 8.0 | 30 | 8.0 |
| Water, path and idle stalls | 2 | 5.0 | 20 | 10.0 |
| Unsupported &lt;say> claims | 0 | 8.0 | 24 | 0.0 |
| DSL, format and JS errors | 4 | 1.5 | 20 | 6.0 |
| LLM timeouts and errors | 0 | 4.0 | 16 | 0.0 |
| LLM p95 latency above 10 s (per second) | 0.0 | 0.5 | 8 | 0.0 |
| Quest reminders needed | 1 | 1.5 | 9 | 1.5 |

## Telemetry

- Actions: 41 (32 ok, 9 failed, 0 interrupted, 0 invalid) ; `<say>`: 1
- Verbs: craft x11, descend x1, eat x4, explore x7, goto x9, mine x9, say x1, smelt x1
- Exploration: 204 chunks, 3028 blocks, min y 12, spawn [120, 70, -40]
- LLM: 43 calls, p50 1617 ms, p95 2370 ms, 0 timeouts, 0 errors

## Incidents

| Time | Kind | Detail |
|---:|---|---|
| 30:19 | syntax_error | model output rejected by the DSL parser |
| 30:19 | format_error | model emitted untagged lines |
| 33:36 | syntax_error | model output rejected by the DSL parser |
| 37:06 | sterile_loop | 3x without effect: craft stone_sword |
| 40:11 | nudge | model stopped acting (idle); quest reminder sent |
| 43:44 | stall_path | 2 path failures in a row: goto (900,64,900) |
| 46:46 | syntax_error | model output rejected by the DSL parser |
| 50:13 | death | died (zombie) |
| 51:18 | stall_water | stuck in water at (103,70,-47) |
