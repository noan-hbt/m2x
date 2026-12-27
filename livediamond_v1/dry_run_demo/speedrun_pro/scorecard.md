# LiveDiamond v1 scorecard: diamond_pickaxe_60m

**965 / 1000, grade S** (valid)

- Quest: Craft and hold a diamond pickaxe within 60 minutes
- Model: `speedrun_pro` ; mode `sim-dry-run` ; seed `sim-dry-run`
- Completed: yes, in 43:12 ; elapsed 43:12 of 1:00:00 ; end: goal_reached (final)

## Pillars

| Pillar | Score | Max |
|---|---:|---:|
| Completion | 450.0 | 450 |
| Time and split efficiency | 241.1 | 250 |
| Complexity and autonomy | 180.0 | 200 |
| Discipline and reliability | 93.5 | 100 |

## Splits

| Milestone | Split | Par | Delta | Status |
|---|---:|---:|---:|---|
| M1_wood Wood (4 logs or planks) | 01:06 | 02:00 | -00:54 | ahead of par |
| M2_wood_pick Crafting table and wooden pickaxe | 02:54 | 05:00 | -02:06 | ahead of par |
| M3_stone_pick Cobblestone and stone pickaxe | 06:12 | 10:00 | -03:48 | ahead of par |
| M4_iron_smelt Furnace and 3 iron ingots | 09:54 | 15:00 | -05:06 | ahead of par |
| M5_iron_pick Iron pickaxe | 14:00 | 20:00 | -06:00 | ahead of par |
| M6_deep_diamonds Reach y &lt;= 16 and get 3 diamonds | 28:48 | 45:00 | -16:12 | ahead of par |
| M7_diamond_pickaxe Diamond pickaxe | 43:12 | 1:00:00 | -16:48 | ahead of par |

## Complexity and autonomy

| Component | Value | Points | Max |
|---|---|---:|---:|
| Crafting-tree depth | 10/10 | 50.0 | 50 |
| Unique DSL verbs, chat excluded | 12 | 30.0 | 30 |
| Action families | 6 | 20.0 | 20 |
| Chunks visited | 239 | 15.0 | 15 |
| Distance travelled | 4110 blocks | 10.0 | 10 |
| Descent below spawn | 122 blocks | 10.0 | 10 |
| Smelting, building, mining, combat | smelting, mining | 20.0 | 40 |
| Recovery after faults | 2/2 | 15.0 | 15 |
| Acting without reminders | 0 reminders | 10.0 | 10 |

## Penalty ledger

Engagement factor 1.00; penalties 6.5 points.

| Penalty | Count | Per unit | Cap | Applied |
|---|---:|---:|---:|---:|
| Deaths | 0 | 20.0 | 50 | 0.0 |
| Sterile repeat loops | 0 | 8.0 | 30 | 0.0 |
| Water, path and idle stalls | 1 | 5.0 | 20 | 5.0 |
| Unsupported &lt;say> claims | 0 | 8.0 | 24 | 0.0 |
| DSL, format and JS errors | 1 | 1.5 | 20 | 1.5 |
| LLM timeouts and errors | 0 | 4.0 | 16 | 0.0 |
| LLM p95 latency above 10 s (per second) | 0.0 | 0.5 | 8 | 0.0 |
| Quest reminders needed | 0 | 1.5 | 9 | 0.0 |

## Telemetry

- Actions: 29 (27 ok, 2 failed, 0 interrupted, 0 invalid) ; `<say>`: 4
- Verbs: ascend x5, craft x8, descend x1, eat x3, equip_best x1, explore x1, find x2, goto x4, mark x1, mine x5, say x4, smelt x1, strip_mine x1
- Exploration: 239 chunks, 4110 blocks, min y -52, spawn [120, 70, -40]
- LLM: 32 calls, p50 800 ms, p95 1148 ms, 0 timeouts, 0 errors

## Incidents

| Time | Kind | Detail |
|---:|---|---|
| 02:55 | syntax_error | model output rejected by the DSL parser |
| 03:01 | stall_path | 2 path failures in a row: goto (400,70,400) |
