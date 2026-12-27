# M2X-LUMEN — Shared Module Interface Contracts

> **Single source of truth** for all 7 parallel M2X-LUMEN squads (S1–S7).  
> Every squad MUST read this file before writing code and MUST stay strictly within its assigned file ownership.

## Global Hard Rules
- **NEVER edit** frozen benchmarks (`bench/`, `bench_omega/`, `bench_omega_v3/`, `bench_omega_v4/`, `bench_omega_v5/`, `diamondbench_v1/`, `livediamond_v1/`).
- **NEVER edit** legacy `omega_v7/` files (import them read-only if needed).
- **NEVER start** local Minecraft servers or local LLM servers.
- **Zero secrets**: never read/copy/print `ovh*.conf`, `*_s3_creds.json`, SSH keys.
- **Python runtime**: always verify using `sim\.venv\Scripts\python.exe -B` (offline unit tests).
- **Strict file ownership**: only create/edit files explicitly assigned to your squad.

---

## Squad File Ownership Matrix (Zero Overlap)
| Squad | Role / Model | Owned Files |
|---|---|---|
| **S1** | Core Arch (`Gemini Neon High`) | `lumen/arch_retro_looped.py`, `lumen/arch_state_slots.py`, `lumen/arch_mtp4.py`, `lumen/test_lumen_arch.py` |
| **S2** | RL & QAT (`Gemini Neon High`) | `lumen/train_hint_grpo_qat.py`, `lumen/test_lumen_rl_qat.py` |
| **S3** | Test-Time Compute (`Gemini Neon High`) | `lumen/dynamic_gbnf.py`, `lumen/dream_before_act.py`, `lumen/test_lumen_ttc.py` |
| **S4** | Decontam-69 & PAIRED (`Gemini Helium High`) | `lumen/decontam_69.py`, `lumen/paired_redteam_curriculum.py`, `lumen/test_lumen_paired.py` |
| **S5** | Export & OVH2 Runner (`Gemini Helium High`) | `lumen/lumen_export.py`, `lumen/GGML_LOOPED_PATCH_SPEC.md`, `colab/run_ovh2_lumen.sh`, `lumen/test_lumen_ops.py` |
| **S6** | Eval Harness & Telemetry (`claude3 Opus max`, NON-TRAINING) | `lumen/world_state_encoder.py`, `lumen/eval_lumen_ablation.py`, `lumen/test_lumen_eval.py` |
| **S7** | DeepSeek Adversarial QA (`Gemini Helium High`) | `lumen/adversarial_fuzz_bank.py`, `lumen/test_lumen_fuzz_qa.py` |

---

## Shared Interfaces & Dataclasses

### 1. `lumen/world_state_encoder.py` (S6 — consumed by S1, S3, S4, S6)
```python
SLOT_COUNT = 32
SLOT_DIM = 32
# Slot bands:
#   0..7   inventory / equipped tool / durability
#   8..15  opened chests / furnaces + freshness timestamps
#   16..21 local 3D geometry (height, water/lava adj, shelter, reach)
#   22..25 vitals (HP, food, O2, fire, time-of-day) & nearby threats
#   26..31 players, authority (owner/ally/intruder), active/cancelled tasks

def encode_world_state(world_or_dict, *, tick: int = 0, meta: dict | None = None) -> dict:
    """
    Deterministic extractor from real Rust `sim/m2x.World` or Mineflayer/snapshot dict.
    Returns dict:
      {
        "slots": list[dict],                 # len == 32, each {"idx", "band", "label", "values", "freshness_tick"}
        "slot_matrix": list[list[float]],    # shape [32, 32], finite floats in [-1.0, 1.0] or normalized scale
        "owned_items": list[str],            # exact item names with count > 0
        "inventory": dict[str, int],         # exact counts
        "nearby_entities": list[str],        # mob/entity types or names nearby
        "nearby_players": list[str],         # player names present
        "authorized_players": list[str],     # subset with owner/ally authority
        "available_stations": list[str],     # e.g. ["crafting_table", "furnace"]
        "vitals": {"hp": float, "food": float, "air": float, "on_fire": bool, "is_night": bool},
        "tick": int,
      }
    """
```
Also provides `@dataclass class WorldStateSnapshot` wrapping those fields cleanly.

### 2. `lumen/decontam_69.py` (S4 — consumed by S4, S5, S7)
```python
RESERVED_NAMES_69: tuple[str, ...]            # 58 legacy (omega_v7.decontamination) + 11 DiamondBench v1 names
RESERVED_SEED_RANGES_9: tuple[tuple[int, int], ...]  # 8 legacy + (890000, 899999)
DIAMONDBENCH_NAMES_11: tuple[str, ...] = (
    "Balthazar", "Diogene", "Eulalie", "Firmin", "Garance",
    "Hippolyte", "Isabeau", "Joffrey", "Leontine", "Melchior", "Nausicaa",
)

def find_leaks(text_or_record) -> dict:
    """Returns {"names": list[str], "seeds": list[int], "ok": bool}."""

def assert_zero_leak(text_or_record) -> None:
    """Raises ValueError if any reserved name or seed appears."""
```
(Imports `omega_v7/decontamination.py` **read-only** — zero edits to `omega_v7/`!)

### 3. `lumen/dynamic_gbnf.py` (S3 — consumed by S3, S5, S6)
```python
@dataclass
class DynamicGBNFResult:
    grammar: str
    build_ms: float
    owned_items: list[str]
    allowed_players: list[str]

def build_dynamic_gbnf(state_dict: dict) -> DynamicGBNFResult:
    """
    Compiles state-conditioned turn GBNF in < 0.2 ms (target; verified in unit test).
    Restricts `give`/`drop`/`equip`/`use` item tokens to real `owned_items` and
    recipient players to real `nearby_players`/`authorized_players`, while ALWAYS
    keeping `<say>`, `<q>`, and acquisition verbs (mine/chop/collect/go/craft) open.
    Compound turns combining `<say>`/`<q>` with actions/plans remain allowed as long as
    every gated action inside the turn obeys the live inventory and player constraints.
    """
```

### 4. `lumen/dream_before_act.py` (S3 — consumed by S3, S5, S6)
```python
@dataclass
class DreamCandidate:
    text: str
    score: float
    prm_breakdown: dict
    sim_error: str | None
    valid_dsl: bool

class DreamBeforeAct:
    def select_best(
        self,
        world,
        candidates: list[str],
        *,
        protected_items: dict[str, int] | None = None,
        goal_fn=None,
        authorized_players: list[str] | None = None,
    ) -> dict:
        """
        Clones `world` (`world.clone()`) and simulates each candidate in Rust (< 5 ms total).
        Returns:
          {
            "winner": DreamCandidate | None,
            "candidates": list[DreamCandidate],
            "all_failed": bool,
            "sim_err_feedback": str | None,   # `<sim_err>...</sim_err>` repair prompt if all failed
            "elapsed_ms": float,
          }
        """
```

### 5. `lumen/arch_retro_looped.py`, `arch_state_slots.py`, `arch_mtp4.py` (S1)
- `RetroLoopedConfig(num_layers=26, prelude_end=6, core_end=20, max_loops=4, d_model=3072, lora_r=16, slot_count=32, slot_dim=32, mtp_steps=3)`
- `RetroLoopedWrapper(backbone, config).forward(input_ids, state_slots=None, max_loops=4, attention_mask=None)` returning dict:
  `{"logits": Tensor, "halting_probs": Tensor, "token_halting_probs": Tensor, "expected_loops": Tensor, "mtp_logits": list[Tensor], "aux_losses": dict}`
- Strictly causal per-token `AdaptiveHaltingGate`: emits `token_halting_probs` of shape `[B, T, R]` (computed causally per token with no future-token leakage) and masked mean `halting_probs` of shape `[B, R]`.
- Hard step-0 invariant: at initialization with `max_loops=1` and `state_slots=None`, output logits match base `backbone` (`max_abs_diff < 1e-6`).
- `WorldStateSlotCrossAttention(d_model, slot_dim=32, num_heads=8)` with `gamma=0.0` zero-init gate + `DifferentialAttention`.
- `MTP4Head(d_model, vocab_size, num_extra_heads=3)` + `speculative_verify_draft(...)`.

### 6. `lumen/train_hint_grpo_qat.py` (S2)
- `HintGRPOConfig(hint_anneal_schedule=(0.50, 0.25, 0.00), clip_eps_low=0.20, clip_eps_high=0.28, is_clip_max=2.0, qat_bits=4, group_size=8)`
- `compute_hint_annealed_grpo_loss(...) -> dict` (non-zero finite gradient on `0/8` all-fail groups via importance-sampled hint rollout!)
- `compute_token_counterfactual_prm(...) -> dict` (per-token credit + strict twin-pair anti-shortcut bonus: full bonus iff A ✓ AND B ✓ with distinct plans!)
- `FakeQuantLinearSTE(in_features, out_features, bits=4, group_size=32)` (groupwise `q4_k`/`q6_k`-style STE with bf16/fp32 master weights)
- `compute_alphazero_distill_loss(policy_logits, dream_teacher_probs, temperature=1.0)`

---

## Locked CLI Contracts (OVH2 Runner)
- `lumen/paired_redteam_curriculum.py --out <path.jsonl> --round <int> [--count-per-archetype 4] [--seed-base 720000]`
- `lumen/lumen_rollout.py --scenario-bank <paired.jsonl> --out <rl_groups.jsonl> --server <url> --group-size 8 --hint-ratio <float> --round <int> [--use-dynamic-gbnf] [--use-dream-before-act] [--workers 4]`
- `lumen/train_hint_grpo_qat.py` (Phase 2 RL+QAT & Phase 3 `--upcycle-retro-looped --max-loops 4 --slot-count 32 --mtp-steps 3`): writes real checkpoint to `<work_dir>/latest/` (`config.json` or `adapter_config.json`, plus `lumen_adapters.pt`, `lumen_config.json`, `train_metrics.json`, and tokenizer files) and exits non-zero on failure.
- `lumen/eval_lumen_ablation.py --modes bo1,dynamic_gbnf,dream_bo4,lumen --workers <N> --out-json <path> --out-board-json <path> [--out-board-meta <path>]`
- `lumen/lumen_export.py --mode <standard_gguf|coconut|ggml_looped> --model-dir <dir> --gguf-dir <dir> --out-manifest <path> [--retro-config-json <path>] [--lumen-checkpoint <dir_or_pt>] [--require-all-quants]`

---

### Round-2 Delta Notes (Summary)
- **`lumen/lumen_rollout.py`**: Native OVH2 Phase 2 rollout runner consuming per-round PAIRED twin banks (`paired_bank_r<r>.jsonl`) with annealed `--hint-ratio` (`0.50` / `0.25` / `0.00`), optional `--use-dynamic-gbnf` and `--use-dream-before-act`, outputting `paired_rl_groups.jsonl` without destroying PAIRED twin structure.
- **`AdaptiveHaltingGate` (`lumen/arch_retro_looped.py`)**: Strictly causal per-token halting returning `token_halting_probs [B, T, R]` alongside masked mean `halting_probs [B, R]`.
- **`--out-board-meta` (`lumen/eval_lumen_ablation.py`)**: Emits Frontier Board metadata JSON (e.g. `p1_ttc_ablation_meta.json`), uploaded to S3 and passed to `frontier_board/build_frontier_board.py --meta` when present.

---

## Integration Rule
When importing another squad's module before it finishes, use minimal lazy/duck-typed fallbacks in standalone tests OR keep pure dataclass/dict contracts from this file so EVERY squad's unit tests pass 100% independently and cleanly!
