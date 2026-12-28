# M2X Frontier Evolution — DiamondBench v1 (v7 -&gt; v10 + LUMEN Phase 1)

SOTA: **LUMEN**; improvement: 15.9 pts from omega_v7-Q8_0; 20 models, 2400 episodes, 0 references.

## Leaderboard

| Rank | Model | Version | Quant | Diamond (95% CI) | Strict | Goal | World CF | Chat CF | Halluc | DSL | Size GB | Latency ms | Live |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | LUMEN | LUMEN-p1-LUMEN | Q8_0 | 18.7 (12.1–26.6) | 21.7% | 50.8% | 15.8% | 22.2% | 43.3% | 96.7% | 3.4 | 10211.3 | – |
| 2 | DreamBo4 | LUMEN-p1-DreamBo4 | Q8_0 | 14.8 (9.6–20.5) | 16.7% | 49.2% | 0.0% | 11.1% | 41.7% | 80.8% | 3.4 | 10326.7 | – |
| 3 | DynamicGBNF | LUMEN-p1-DynamicGBNF | Q8_0 | 11.1 (6.1–18.0) | 13.3% | 45.0% | 5.3% | 11.1% | 43.3% | 88.3% | 3.4 | 2670.7 | – |
| 4 | omega_v10_rlA_r2-Q4_K_M | v10-rlA_r2 | Q4_K_M | 6.5 (2.6–11.8) | 8.3% | 37.5% | 5.3% | 11.1% | 38.3% | 52.5% | 2.0 | 2594.2 | – |
| 5 | omega_v9_3_supersoup_50_50-Q4_K_M_sens_Q6K | v9.3-super | Q4_K_M_sens_Q6K | 5.5 (1.9–9.9) | 6.7% | 53.3% | 5.3% | 0.0% | 45.8% | 50.0% | 2.2 | 1795.6 | – |
| 6 | omega_v9_3_traj_soup_A-Q8_0 | v9.3-trajA | Q8_0 | 5.3 (2.0–8.8) | 5.8% | 42.5% | 0.0% | 0.0% | 50.8% | 55.8% | 3.4 | 1941.9 | – |
| 7 | omega_v10_rlA_r2-Q4_K_M_sens_Q6K | v10-rlA_r2 | Q4_K_M_sens_Q6K | 4.9 (1.8–8.6) | 5.0% | 44.2% | 0.0% | 0.0% | 40.8% | 40.0% | 2.2 | 2456.5 | – |
| 8 | omega_v10_rlA_r2-Q8_0 | v10-rlA_r2 | Q8_0 | 4.6 (1.5–9.0) | 5.0% | 43.3% | 0.0% | 0.0% | 45.8% | 45.0% | 3.4 | 2493.0 | – |
| 9 | Bo1 | LUMEN-p1-Bo1 | Q8_0 | 4.3 (1.1–8.5) | 5.0% | 40.0% | 0.0% | 11.1% | 51.7% | 46.7% | 3.4 | 2298.1 | – |
| 10 | omega_v9_3_supersoup_50_50-Q4_K_M | v9.3-super | Q4_K_M | 4.1 (1.1–7.2) | 4.2% | 47.5% | 0.0% | 0.0% | 57.5% | 47.5% | 2.0 | 1845.8 | – |
| 11 | omega_v10_rlA_r2-Q6_K | v10-rlA_r2 | Q6_K | 3.9 (0.7–7.9) | 4.2% | 37.5% | 0.0% | 11.1% | 40.8% | 45.8% | 2.6 | 2629.0 | – |
| 12 | omega_v9_3_supersoup_50_50-Q6_K | v9.3-super | Q6_K | 3.4 (0.7–6.2) | 3.3% | 50.0% | 0.0% | 0.0% | 61.7% | 47.5% | 2.6 | 2175.2 | – |
| 13 | omega_v7-Q8_0 | v7.0 | Q8_0 | 2.8 (0.0–6.3) | 2.5% | 43.3% | 0.0% | 0.0% | 68.3% | 60.8% | 3.4 | 2008.1 | – |
| 14 | omega_v8-Q8_0 | v8.0 | Q8_0 | 2.5 (0.0–5.1) | 2.5% | 44.2% | 0.0% | 0.0% | 64.2% | 66.7% | 3.4 | 1912.2 | – |
| 15 | omega_v9_1_rl_w3_r1-Q8_0 | v9.1 | Q8_0 | 2.3 (0.0–5.1) | 2.5% | 45.0% | 0.0% | 0.0% | 61.7% | 40.0% | 3.4 | 1643.7 | – |
| 16 | omega_v9_3_supersoup_50_50-Q8_0 | v9.3-super | Q8_0 | 1.9 (0.3–4.6) | 3.3% | 48.3% | 0.0% | 0.0% | 63.3% | 54.2% | 3.4 | 2048.8 | – |
| 17 | omega_v9_3_orpo-Q8_0 | v9.3-orpo | Q8_0 | 0.6 (0.0–2.4) | 0.8% | 48.3% | 0.0% | 0.0% | 59.2% | 38.3% | 3.4 | 1690.7 | – |
| 18 | omega_v7_2-Q8_0 | v7.2 | Q8_0 | 0.0 (0.0–0.0) | 0.0% | 45.8% | 0.0% | 0.0% | 65.0% | 63.3% | 3.4 | 1575.0 | – |
| 19 | omega_v8_1-Q8_0 | v8.1 | Q8_0 | 0.0 (0.0–0.0) | 0.0% | 51.7% | 0.0% | 0.0% | 60.0% | 35.0% | 3.4 | 1813.9 | – |
| 20 | omega_v8_2-Q8_0 | v8.2 | Q8_0 | 0.0 (0.0–0.0) | 0.0% | 47.5% | 0.0% | 0.0% | 63.3% | 35.8% | 3.4 | 1854.1 | – |

Intervals reflect scenario sampling only; zero-width intervals do not imply certainty.
DSL is reported when supplied; otherwise 1 − taxonomy.syntax, the scenario-mean share of episodes in which every turn parsed.

## Warnings

- DynamicGBNF: 1 episodes hit infrastructure errors; scores may be understated
