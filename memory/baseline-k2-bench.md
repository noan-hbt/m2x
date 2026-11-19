---
name: baseline-k2-bench
description: Résultats de référence (llm_bench, agent.js --brain k2) que M2X doit battre
metadata:
  type: project
---

Banc `llm_bench.py` (2026-11-18, raisonnement coupé, 256 tokens max). act = decide/20 + yesno/12 ; shuffle = decide sur 2 autres ordres /40 ; stable = même réponse dans 3 ordres /20 ; long = decide avec ~40 options /20 :
- K2-Horizon-4B 27/32 (15+12), shuffle 27, stable 11, long 11 (0 invalide), ~540 ms, 73 tok/s (RTX 4070 Q4).
- Spark-X2.6-4B 25 ; Sharp-Spark-4B 22 ; Nemotron-Nano-4B 19 ; LFM3-1.7B 18 ; Bonsai-2B 17 (262 ms) ; LFM3-1.7B-Unc 16. (Kev-0.8B : 9/20 en decide, abandonné.)
- Raisonnement court par consigne/GBNF : full 16/20 (640 ms) > gbnf_120 12 > short 11 > gbnf_struct 9 (300 ms) > gbnf direct 8 (156 ms) → garder ~30-40 tokens tant que non affiné.
- `agent.js --brain k2` (GBNF raison/DONE/ACTION, historique) : 17/17 ordres, DONE 17/17, médiane ~930 ms, p90 1,5 s.

Leçons : biais d'ordre fort même à 4B (mélanger à l'entraînement / voter) ; listes longues font baisser tout le monde (filtrer côté code) ; latence = tokens générés × ~14-16 ms + prefill.
Banc M2X v1 (2026-11-19, K2 Q4 + GBNF + spéculatif n-gram, RTX 3090, `results/bench_k2_v1.txt`) — la vraie référence à battre :
tasks 9/26, reflex 6/8 (618 ms), pro 0/5, nuits base 0 bloc (3/3 graines, stagnation ~100 %), parole nat 2,3/5 gêne 23/30,
ARC-C 19/25, GSM8K 24/25, MGSM-fr 15/25, decide 14/20, yesno 12/12, know 14/18.

Voir [[m2x-plan]].
