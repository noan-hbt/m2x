# LUMEN ablation on DiamondBench v1

| Mode | Source | Scenarios | Diamond | Strict % | Goal % | World pairs % | Chat pairs % | Hallucination % | JS parse errors | ms / turn | GB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bo1 | measured | 120 | 4.3 [1.1, 8.5] | 5.0 [0.9, 9.2] | 40.0 [31.7, 48.4] | 0.0 [0.0, 0.0] | 11.1 [0.0, 36.4] | 51.7 [44.2, 59.0] | 327.0 [258.3, 403.5] | 2298 [2177, 2487] | 3.40 |
| DynamicGBNF | measured | 120 | 11.1 [6.1, 18.0] | 13.3 [7.9, 19.1] | 45.0 [37.1, 53.4] | 5.3 [0.0, 18.2] | 11.1 [0.0, 36.4] | 43.3 [34.4, 52.4] | 63.0 [29.5, 101.3] | 2671 [2429, 3091] | 3.40 |
| DreamBo4 | measured | 120 | 14.8 [9.6, 20.5] | 16.7 [11.3, 22.4] | 49.2 [40.7, 58.3] | 0.0 [0.0, 0.0] | 11.1 [0.0, 36.4] | 41.7 [33.1, 50.0] | 52.0 [27.8, 78.3] | 10327 [9996, 10685] | 3.40 |
| LUMEN | measured | 120 | 18.7 [12.1, 26.6] | 21.7 [14.4, 28.6] | 50.8 [42.4, 59.7] | 15.8 [0.0, 33.3] | 22.2 [0.0, 50.0] | 43.3 [34.7, 52.1] | 12.0 [2.0, 26.0] | 10211 [9851, 10629] | 3.40 |

## Paired difference with Bo1

| Mode | Shared | Wins / losses | Diamond | Strict % | Goal % | World pairs % | Chat pairs % | Hallucination % | JS parse errors | ms / turn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DynamicGBNF | 120 | 11 / 1 | **+6.8 [+2.4, +12.5]** better | **+8.3 [+3.4, +13.3]** better | +5.0 [-0.9, +10.8] | +5.3 [+0.0, +18.2] | +0.0 [+0.0, +0.0] | -8.3 [-18.5, +1.7] | **-264.0 [-348.1, -190.1]** better | **+373 [+64, +811]** worse |
| DreamBo4 | 120 | 14 / 0 | **+10.4 [+5.6, +15.8]** better | **+11.7 [+6.8, +16.8]** better | **+9.2 [+1.7, +16.3]** better | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | -10.0 [-20.2, +0.0] | **-275.0 [-362.0, -199.0]** better | **+8029 [+7656, +8407]** worse |
| LUMEN | 120 | 21 / 1 | **+14.4 [+7.9, +21.8]** better | **+16.7 [+9.8, +23.8]** better | **+10.8 [+3.3, +18.1]** better | +15.8 [+0.0, +33.3] | +11.1 [+0.0, +37.5] | -8.3 [-18.9, +1.7] | **-315.0 [-388.1, -250.0]** better | **+7913 [+7513, +8334]** worse |

## Pareto front: Diamond score against cost

- ms per turn: Bo1, DynamicGBNF, LUMEN; dominated: DreamBo4
- model size in GB: LUMEN; dominated: Bo1, DynamicGBNF, DreamBo4

## Notes

- Brackets: 95% cluster bootstrap (2000 resamples, seed 890000), twin pairs kept together, not corrected for multiple comparisons.
- Bold: the interval of the paired difference excludes 0.
- DreamBoK and LUMEN look ahead in the benchmark's own world, which live play cannot do.
- Warning: DynamicGBNF: 1 of 120 episodes hit an infrastructure error and count as failures

<!-- lumen/eval_lumen_ablation.py -->
