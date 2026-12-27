# M2X OMEGA v10 — Grand Unified Brain Research Blueprint

> **Base checkpoint:** `rl_w3_r1` (Ministral-3-3B, `L=34`, `d=3072`, `bf16` weights ≈ `6.8 GB`).
> **Real measured baseline** (`data/omega_v9_3/p10/score_progression.json`, `bench_omega_v3` `160×3 = 480` eps):
> `S_sim_mean = 46.42` (CI95 `[38.96, 53.75]`), `state_groundedness = 0.9225`, `F13_recovery_rate = 39.58%`.
> **Per-family baseline (%):** `F04=0.0`, `F01=25.0`, `F05=25.0`, `F02=36.1`, `F09=36.1`, `F13=39.6`, `F03=41.7`, `F08=50.0`, `F12=52.8`, `F07=58.3`, `F06=66.7`, `F11=77.8`, `F10=94.4`.
> **Dominant violations to eliminate:** `state_groundedness_hallucination (136)`, `sterile_repeat_3x (33)`, `groundedness_violation (20)`, `double_give (9)`, `dsl_invalid (9)`, `post_death_inv_hallucination (6)`, `sterile_build_missing_mats (3)`, `unnecessary_tool_upgrade (3)`, `avoidable_death (2)`, `cancelled_order_executed (2)`.
> **Targets:** `S_sim_mean >= 60.0`, `F04 >= 35.0`, `state_groundedness >= 0.95`, `hallucinations <= 25`, `dsl_invalid -> 0`.

---

## 1. End-to-End 5-Stage Architecture (`colab/run_ovh2_omega_v10.sh`)

```
P1..P7 JSONLs (+ Replay >=33%)
  │
  ▼  [Pre-Train Hard Gate — omega_v7/v10_p10_master_orchestrator.py]
  │  • 58 reserved names + 8 reserved seed ranges (DecontaminationIndex, 0 leaks)
  │  • Union-Find canonical twin-pair closure (zero cross-split leakage, zero orphans)
  │  • Submodular AST/feature selection (mandatory Phase-1 93/93 DSL set cover)
  │  • Strict DPO anti-shortcut gate: |c_longer - 0.5| <= 0.03, think_gap <= 0.02
  ▼
Stage 1: World-Model + Selective-Token SFT   (WSD, EMA loss, NEFTune=3.0, KL=0.05)
Stage 2: CTCL Twin-ORPO                      (length-norm ORPO λ=0.25 + contrastive twin term)
Stage 3: Dual-Track DAPO/GSPO + Rust-PRM     (Full-GC all layers + Token-Budget Dynamic Batching)
Stage 4: TIES/DARE-SLERP Spectral Merge      (Track A + Track B + within-track trajectory soups)
Stage 5: QAT-LoRA (q4_k) + imatrix-512 5Q    (dual v3+v5 eval + TTC GBNF Best-of-4 + DONE)
```

---

## 2. Stage Objectives & Mathematical Formulation

### Stage 1 — World-Model + Selective-Token SFT
- Weighted cross-entropy over token classes (`act=1.45` with `1.25×` critical verb/item/ref boost, `meta=1.25`, `q=1.15`, `eot=1.00`, `say=0.80`, `think=0.45`) with KL-surprise selective gating $g_t = \text{clip}(1 + \gamma \cdot \text{KL}(\pi_T \| \pi_\theta) / \overline{\text{KL}},\; 0.5, 2.5)$:
  $$\mathcal{L}_1 = \frac{\sum_t w_t \cdot \text{CE}_t}{\sum_t w_t} + 0.3\,\mathcal{L}_{\text{WM}}(s' \mid s, a) + 0.5\,\mathcal{L}_{\text{ground}}(\text{state claims})$$
- **Curriculum schedule:** `easy_to_hard` 3-phase mix (warmup `45/35/15/5` → core `15/35/35/15` → hardening `5/20/40/35` across `easy/medium/hard/extreme`), replay floor `>= 33%`, WSD decay (`20%` tail), NEFTune `α = 3.0`, incumbent KL anchor `β = 0.05`.
- **Fallback compatibility:** invokes `omega_v7/v10_selective_sft.py` if bundled; otherwise runs `train_omega_v7.py --phase sft` with proven WSD/EMA/orthogonal-corrective/NEFTune/KL flags.

### Stage 2 — CTCL Twin-ORPO
- Length-normalized log-odds preference optimization on atomic counterfactual twin pairs `(x, y_w, y_l)` audited strictly to `|c_longer - 0.5| <= 0.03` and `think_gap <= 0.02`:
  $$\mathcal{L}_{\text{ORPO}} = -\log \sigma\!\bigl(\beta \log\tfrac{\bar\pi_\theta(y_w)}{\bar\pi_{\text{ref}}(y_w)}\bigr) - \lambda \log \sigma\!\bigl(\beta (\text{lo}_\theta(y_w) - \text{lo}_\theta(y_l))\bigr), \quad \beta=0.10,\; \lambda=0.25$$
- Paired with cluster-twin contrastive separation ($\mathcal{L}_{\text{CTCL}}$, $\tau = 0.07$, $\lambda_c = 0.25$) pulling hidden representations of true world-grounded choices apart from near-length hard/twin distractors.
- Early-stop guards: `val_acc <= 0.88`, `train_acc <= 0.90`, `KL <= 0.06`, `max_steps = 150`. Note (`cc_03` #10): track `dpo_len_norm_alpha ∈ {0.0, 0.5, 1.0}` sensitivity so parity gating + full length normalization never over-penalize concise valid actions.

### Stage 3 — Dual-Track DAPO/GSPO + Full-GC + Token-Budget Dynamic Batching + Rust-PRM
- **Track A** starts from Stage 2 (`orpo_v10`), optimizing decoupled-clip DAPO (`ε_lo=0.20, ε_hi=0.28`, dropping zero-variance all-pass/all-fail groups) over real-Rust outcomes from **`v10_rl_bank_300.jsonl`**.
- **Track B** starts from incumbent `rl_w3_r1`, preserving strong baseline skills (`F06=66.7`, `F07=58.3`, `F11=77.8`, `F10=94.4`) under GSPO sequence-level ratio clipping (`[1 - 3e-4, 1 + 3e-4]`).
- **Blended advantage with Rust-PRM** (`turn_prm_weight = 0.15..0.40`, `AdaptiveKLPID` target `0.025`):
  $$A_i = (1 - w_p) A_{\text{out},i} + w_p \sum_t \gamma^t r_{\text{PRM}}(t), \quad \gamma = 0.98$$
- **Real L40S 46 GB OOM Lesson & Fix:**
  - Without full gradient checkpointing, bf16 weights (`6.8 GB`) + grads (`6.8 GB`) + AdamW8bit (`6.8 GB`) + uncheckpointed activations (`~31 GB`) peak at **~52 GB → OOM on L40S 46 GB**.
  - **Fix enforced in `run_ovh2_omega_v10.sh`:**
    1. `FULL_GC=1` (`M2X_GRADIENT_CHECKPOINTING_ALL_LAYERS=1`, non-reentrant, **NEVER** `--no-gc` in Stage 3!).
    2. `PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"` (single setting; avoids `max_split_size_mb` fragmentation conflict flagged by `cc_03` #8).
    3. **Token-Budget Dynamic Batching** (`RL_TOK_BUDGET`: L40S `2048` / H100 `6144` / H200 `12288` micro-step tokens; `M_peak = 20.4 + 0.35e-3 × B_tok GB` → L40S stays `<= 40 GB` even with long multi-turn groups!).
    4. **3× automatic OOM backoff** halving micro-batch tokens (logging explicit group-variance warning if `rl_bs` hits floor `<2`).
    5. **Verified GPU handoff:** `stop_llama_and_wait` kills `llama-server` and polls `nvidia-smi memory.used < 1500 MiB` before PyTorch optimizer allocation, plus atomic rollout tmp-dir rename + fingerprinted `rollout_${tag}.done` / `stage3_${tag}.done` sentinels.

### Stage 4 — TIES/DARE-SLERP Spectral Merge
- Combines Track A winner (`BEST_A`) and Track B winner (`BEST_B`) in full-rank effective-weight delta space $\Delta_i = W_i - W_{\text{base}}$:
  1. DARE drop-rescale ($p = 0.50$, keeping top energy),
  2. TIES magnitude trim (density `0.50`), sign election $\tau = \text{sign}(\sum_i \Delta'_i)$, disjoint mean,
  3. SLERP spherical interpolation ($t \in \{0.35, 0.50, 0.65\}$, scale `0.85`),
  4. Optional rank-64 chunked CPU SVD alignment across stacked task vectors (avoiding host OOM).
- Also evaluates within-track trajectory soups (`traj_soup_A`, `traj_soup_B`: `0.20 / 0.25 / 0.25 / 0.30`).

### Stage 5 — QAT-LoRA + `imatrix-512` 5-Quant + Dual `v3+v5` + TTC GBNF Best-of-K
- **QAT-LoRA** (`r=32, α=64`, `--qat-mode q4_k --qat-start-frac 0.20`, 80 continual steps on winning merged HF checkpoint) paired with `v9_w2_qat_lora.py` SQNR/outlier sensitivity report.
- **`imatrix 512` 5-quant export:** `Q8_0`, `Q6_K`, `Q5_K_M`, `Q4_K_M`, and **`Q4_K_M_sens_Q6K`** (`token_embd`, `output`, `ffn_down`, `attn_output` pinned to `q6_K`), each SHA-256 verified and streamed to OVH2 S3.
- **TTC GBNF Best-of-4:** exports typed `dsl/gbnf.py` turn grammar (`dsl_invalid -> 0`), runs `K=4` rerank (optional `v10_ttc_gbnf_bok.py` hook) using deterministic compliance weights from `oc_06_failure_mode_rubrics.json` (`state_groundedness_hallucination: 0.24`, `sterile_repeat_3x: 0.14`, `groundedness_violation: 0.12`, `dsl_invalid: 0.10`, `double_give: 0.09`, `post_death_inv_hallucination: 0.08`, etc.), reporting both Bo1 and Bo4!

---

## 3. Anti-Overfit `v10` Rust RL Bank (`data/omega_v10/p10/v10_rl_bank_300.jsonl`)

- **Size & balance:** `300` scenarios = `150` atomic A/B counterfactual twin pairs across **`15` families (`20` each)**:
  `F01_death_memory`, `F02_night_pressure`, `F03_tool_economics`, `F04_forest_build`, `F05_loop_repair`, `F06_arith_logistics`, `F07_tactical_combat`, `F08_long_horizon_compact`, `F09_multiplayer_coop`, `F11_curiosity_autonomy`, `F12_compound_extreme`, `F13_executor_friction`, plus 3 new v10 causal families: **`F14_worldmodel_state_delta`**, **`F15_cancel_retarget_override`**, **`F16_hazard_rescue`**.
- **Anti-shortcut hardening (from `cc_02` red-team):**
  - **Non-adjacent SHA-256 permuted seeds** inside `715000..719999` (`min_gap >= 11`, kills `seed`/`seed+1` arithmetic oracle!).
  - **Neutral blueprint names** (hash suffix, no `_a_`/`_b_` label leak in `F04`).
  - **Plain stranger chat** in `F09` (no `[MOD]`/`[ADMIN]` prefix cue; symmetric player rotation).
  - **Hazard-neutral phrasing filter** in `F16` (prompts never reveal fall vs fire branch).
  - **Frozen `scenario_sha256`** digest over canonical `{world_setup, prompt, witness_turns}`.
  - **100% verified:** `688/688` Node `dsl/parse.js` segments valid (`0` errors), `300/300` live Rust `sim/m2x.World` witness passes, `16/16` `SAFE_TRAIN_PLAYERS`, `0` leaks (`DecontaminationIndex`: 58 names + 8 seed ranges).
- **Language mix:** `fr: 157`, `en: 102`, `cs: 41` (FR/EN code-switched).

---

## 4. Runtime, VRAM & Cost Table (OVH2 L40S / H100 / H200)

*Top values show **continual v10 OVH2 run** (from `rl_w3_r1`, 3 RL rounds × 2 tracks, `imatrix 512`). Parentheses show `cc_01` full-scale 1500-step upper-bound budget.*

| Stage | Peak VRAM (L40S / H100 / H200) | L40S 46 GB (~$0.80/h) | H100 80 GB (~$2.50/h) | H200 141 GB (~$4.50/h) |
|---|---|---|---|---|
| 0. Bootstrap + Gates + Baseline | 8 / 8 / 8 GB | 0.4 h | 0.3 h | 0.25 h |
| 1. World-Model + Selective SFT | 33 / 33 / 45 GB | 1.8 h *(8.0 h)* | 0.8 h *(4.0 h)* | 0.5 h *(2.5 h)* |
| 2. CTCL Twin-ORPO | 39 / 39 / 45 GB | 0.8 h *(8.0 h)* | 0.4 h *(4.0 h)* | 0.25 h *(2.5 h)* |
| 3. Dual-Track DAPO/GSPO (6 rounds) | **40** / 60 / 90 GB | 5.5 h *(36.0 h)* | 2.6 h *(14.0 h)* | 1.7 h *(8.0 h)* |
| 4. TIES/DARE-SLERP Merge + Eval | 14 / 14 / 14 GB | 1.0 h *(1.5 h)* | 0.6 h *(0.7 h)* | 0.4 h *(0.5 h)* |
| 5. QAT-LoRA + imatrix-512 + TTC Bo4 | 28 / 28 / 28 GB | 1.5 h *(5.0 h)* | 0.8 h *(3.0 h)* | 0.5 h *(2.0 h)* |
| **Total Continual OVH2 Run** | — | **11.0 h (~$8.80)** | **5.5 h (~$13.75)** | **3.6 h (~$16.20)** |
| *Total Full-Scale Upper Bound (`cc_01`)* | — | *58.5 h (~$47)* | *25.7 h (~$64)* | *15.5 h (~$70)* |

**Recommended GPU:** **1× H100 80 GB** (~5.5 h, ~$13.75) for fastest wall-clock with generous Stage 3 headroom; **1× L40S 46 GB** (~11.0 h, ~$8.80) is the lowest-cost verified OOM-safe fallback under `FULL_GC=1` + `RL_TOK_BUDGET=2048`.

---

## 5. Seed & Player Isolation Matrix

| Partition | Seed Band | Players | Zero-Leak Check |
|---|---|---|---|
| Pillar 10 SFT / Fixtures | `1600000..1609999` | `SAFE_TRAIN_PLAYERS` (16 names) | `DecontaminationIndex` (`0` leaks) |
| Pillar 10 `v10_rl_bank_300` | `715000..719999` (non-adjacent SHA-256) | `SAFE_TRAIN_PLAYERS` (16 names) | `DecontaminationIndex` (`0` leaks) |
| Frozen Benchmarks (v1–v5, demo) | **8 reserved ranges** | **58 reserved names** | Hard fail-closed gate in `--build` & Stage 0 |

---

## 6. Dual-Fleet Audit Summary (`data/omega_v10/p10/cli_audit.json`)

- **`commandcode` (`deepseek/deepseek-v4.1-flash`, `max`/`high`):** `cc_01` (systems & scaling laws), `cc_02` (RL bank causal red-team — drove non-adjacent seeds, neutral blueprint/F09/F16 prompts, `scenario_sha256`), `cc_03_v2` (bash/orchestrator audit — drove Union-Find twin closure, fingerprinted sentinels, GPU VRAM poll handoff, `expandable_segments:True` cleanup).
- **`opencode` (`opencode-go/deepseek-v4.1-flash#max/#high`):** 6/6 batches OK (`oc_01..oc_04` FR/EN/CS RL phrasings, `oc_05` curriculum weights & submodular feature priors, `oc_06` failure-mode rubrics & TTC Bo4 verifier weights).
