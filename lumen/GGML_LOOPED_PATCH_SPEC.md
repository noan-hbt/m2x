# M2X-LUMEN — `llama.cpp` / GGML Retro-Looped Core Patch Spec (~170-LOC C++ Plan)

> **Owner**: Squad S5 / Fixer F1 (Arch, HF Runtime & Export)  
> **Target**: `ggml-org/llama.cpp` (Mistral / Ministral-3-3B transformer backend, CUDA + CPU)  
> **Python Reference**: [`lumen/arch_retro_looped.py`](arch_retro_looped.py), [`lumen/arch_state_slots.py`](arch_state_slots.py), [`lumen/arch_mtp4.py`](arch_mtp4.py)  
> **Manifest Producer**: [`lumen/lumen_export.py`](lumen_export.py) (`mode="ggml_looped"`)  
> **Default Config**: `num_layers=26, prelude_end=6, core_end=20, max_loops=4, d_model=3072, lora_r=16, lora_alpha=16.0, slot_count=32, slot_dim=32, slot_num_heads=8, diff_num_heads=8, diff_lambda_init=0.2, mtp_steps=3, alpha_init=0.5`

> **Deployment note**: `standard_gguf` and `coconut` export modes require **zero** C++ patch. This spec applies only to `ggml_looped` checkpoints (Phase 3 M2X-LUMEN upcycling).

---

## 1. GGUF Metadata Keys & Canonical Tensor Map (`src/llama-model-loader.cpp`, `src/llama-hparams.h`)

Extend `llama_hparams` with a nested optional struct `lumen_hparams` (~20 LOC):

| GGUF Key | Type | Default | Meaning |
|---|---|---|---|
| `lumen.arch_version` | `STRING` | `""` | Must equal `"lumen.retro_looped.v1"` to activate looped execution |
| `lumen.num_layers` | `UINT32` | `n_layer` | Total base transformer blocks (`26` for Ministral-3-3B) |
| `lumen.prelude_end` | `UINT32` | `6` | Exclusive end index of prelude layers `[0, prelude_end)` (`0 <= prelude_end < core_end <= num_layers`) |
| `lumen.core_end` | `UINT32` | `20` | Exclusive end index of recurrent core `[prelude_end, core_end)` |
| `lumen.max_loops` | `UINT32` | `1` | Maximum recurrent passes `R` over the core (`1..4`) |
| `lumen.d_model` | `UINT32` | `n_embd` | Residual stream dimension (`3072`) |
| `lumen.lora_r` | `UINT32` | `16` | Post-core per-loop `LoopLoRA` rank (`0` disables) |
| `lumen.lora_alpha` | `FLOAT32` | `16.0` | `LoopLoRA` scaling numerator (`scaling = lora_alpha / lora_r`) |
| `lumen.slot_count` | `UINT32` | `32` | World-state slot count (`32`, 5 canonical bands) |
| `lumen.slot_dim` | `UINT32` | `32` | Input dimension per world-state slot |
| `lumen.slot_num_heads` | `UINT32` | `8` | Head count for `WorldStateSlotCrossAttention` |
| `lumen.diff_num_heads` | `UINT32` | `8` | Head count for `DifferentialAttention` (`head_dim = d_model / diff_num_heads`, `sub_head_dim = head_dim / 2`) |
| `lumen.diff_lambda_init` | `FLOAT32` | `0.2` | Base cancellation constant `lambda_init` for `DifferentialAttention` |
| `lumen.mtp_steps` | `UINT32` | `3` | Extra MTP draft heads beyond base next-token head (`3` for MTP-4: `t+2, t+3, t+4`) |
| `lumen.halt_threshold` | `FLOAT32` | `0.85` | Optional early-exit cumulative halting threshold |
| `lumen.halting_prior_p` | `FLOAT32` | `0.5` | PonderNet truncated-geometric prior parameter |
| `lumen.use_loop_lora` | `BOOL` | `true` | Whether post-core `LoopLoRA` tensors are enabled |
| `lumen.use_state_slots` | `BOOL` | `true` | Whether `WorldStateSlotCrossAttention` tensors are enabled |
| `lumen.use_diff_attn` | `BOOL` | `true` | Whether `DifferentialAttention` tensors are enabled |
| `lumen.use_mtp` | `BOOL` | `true` | Whether `MTP4Head` residual blocks are enabled |
| `lumen.tie_mtp_lm_head` | `BOOL` | `true` | If `true`, MTP blocks project through tied base `lm_head` (`model.output`); if `false`, use untied `lumen.mtp.shared_lm_head.weight` or `lumen.mtp.{k}.lm_head.weight` |
| `lumen.enable_coconut` | `BOOL` | `false` | Whether optional `coconut_adapter` tensors are present |
| `lumen.alpha_r` | `FLOAT32[]` | `[0.0, 0.5, 0.5, 0.5]` | **Metadata key**: effective per-loop input-injection scalars of length `max_loops` (`r=0` is always fixed `0.0`; e.g., `[0.0]` when `max_loops == 1`). Distinct from the optional weight tensor `lumen.alpha_r` below (shape `[max_loops - 1]`, omitted when `max_loops == 1`). |
| `lumen.step_embeddings` | `STRING`/JSON | `lumen.step_embed.weight` | Descriptor (`shape=[max_loops, d_model]`, F32, SHA-256) |
| `lumen.lora_tensor_map` | `STRING`/JSON | `{"post_core": ...}` | Post-core 2-tensor `LoopLoRA` descriptor (`lumen.loop_lora.lora_a` & `lumen.loop_lora.lora_b`) |
| `lumen.tensor_manifest` | `STRING`/JSON | `{...}` | Sorted canonical table of all LUMEN GGUF tensors, PyTorch source keys, shapes, dtypes, and SHA-256 digests |

### Canonical LUMEN GGUF Tensors (1:1 with `RetroLoopedWrapper.state_dict()`)

| GGUF Tensor Name | PyTorch `state_dict` Key | Shape (PyTorch row-major) | Dtype | Execution Stage |
|---|---|---|---|---|
| `lumen.inject_norm.weight` | `inject_norm.weight` | `[d_model]` | F32 | Core entry `r >= 1` ONLY (skipped at `r = 0`) |
| `lumen.alpha_r` | `alpha_r` | `[max_loops - 1]` (omitted when `max_loops == 1`) | F32 | Core entry `r >= 1` (`alpha_r[r - 1]`; `r = 0` fixed `0.0`; never emitted as `[0]` tensor since 0-element tensors are invalid in GGML/GGUF) |
| `lumen.step_embed.weight` | `step_embeddings` (squeezed) | `[max_loops, d_model]` | F32 | Core entry all `r` (`zeros` init) |
| `lumen.loop_lora.lora_a` | `loop_lora.lora_A` | `[max_loops, lora_r, d_model]` | F16 | Post-core once per loop `r` (2 tensors total, NOT per-layer) |
| `lumen.loop_lora.lora_b` | `loop_lora.lora_B` | `[max_loops, d_model, lora_r]` | F16 | Post-core once per loop `r` (`zeros` init) |
| `lumen.slot_xattn.proj.in.{weight,bias}` | `slot_cross_attn.projector.in_proj.{weight,bias}` | `[d_model, slot_dim]`, `[d_model]` | F16/F32 | Pre-projected once across loops |
| `lumen.slot_xattn.proj.out.{weight,bias}` | `slot_cross_attn.projector.out_proj.{weight,bias}` | `[d_model, d_model]`, `[d_model]` | F16/F32 | Pre-projected once (`SiLU` between `in_proj` and `out_proj`) |
| `lumen.slot_xattn.proj.band_embed.weight` | `slot_cross_attn.projector.band_embed.weight` | `[5, d_model]` | F16 | 5 canonical slot bands (`0..7`, `8..15`, `16..21`, `22..25`, `26..31`) |
| `lumen.slot_xattn.proj.slot_pos_embed.weight` | `slot_cross_attn.projector.slot_pos_embed.weight` | `[slot_count, d_model]` | F16 | Per-slot positional embedding |
| `lumen.slot_xattn.proj.norm.weight` | `slot_cross_attn.projector.norm.weight` | `[d_model]` | F32 | Projector output `RMSNorm` |
| `lumen.slot_xattn.proj.band_ids` | `slot_cross_attn.projector.band_ids` | `[slot_count]` | I64 | Persistent slot-to-band index buffer (`0..4`) |
| `lumen.slot_xattn.proj.slot_positions` | `slot_cross_attn.projector.slot_positions` | `[slot_count]` | I64 | Persistent slot position index buffer (`0..slot_count-1`) |
| `lumen.slot_xattn.{q_norm,kv_norm}.weight` | `slot_cross_attn.{q_norm,kv_norm}.weight` | `[d_model]` | F32 | Inside core loop `r` (pre-norm Q and KV) |
| `lumen.slot_xattn.{q,k,v,o}_proj.weight` | `slot_cross_attn.{q,k,v,o}_proj.weight` | `[d_model, d_model]` | F16 | Inside core loop `r` |
| `lumen.slot_xattn.gamma` | `slot_cross_attn.gamma` | `[1]` | F32 | Zero-init residual gate (`tanh(gamma)`) |
| `lumen.diff_attn.norm.weight` | `diff_norm.weight` | `[d_model]` | F32 | Inside core loop `r` pre-norm |
| `lumen.diff_attn.{q,k,v,o}_proj.weight` | `diff_attn.{q,k,v,o}_proj.weight` | `[d_model, d_model]` | F16 | Inside core loop `r` |
| `lumen.diff_attn.lambda_q1`, `lumen.diff_attn.lambda_k1`, `lumen.diff_attn.lambda_q2`, `lumen.diff_attn.lambda_k2` | `diff_attn.lambda_{q1,k1,q2,k2}` | `[sub_head_dim]` | F32 | `lambda = exp(clamp(q1·k1,-20,20)) - exp(clamp(q2·k2,-20,20)) + lambda_init` (computed in FP32) |
| `lumen.diff_attn.head_norm.weight` | `diff_attn.head_norm.weight` | `[head_dim]` | F32 | Per-head `RMSNorm` scaled by `(1 - diff_lambda_init)` |
| `lumen.diff_attn.gamma` | `diff_gamma` | `[1]` | F32 | Zero-init residual gate (`tanh(diff_gamma)`) |
| `lumen.halt.norm.weight` | `halting_gate.norm.weight` | `[d_model]` | F32 | Strictly causal per-token PonderNet pre-norm (`RMSNorm`, zero global pool) |
| `lumen.halt.proj.{weight,bias}` | `halting_gate.proj.{weight,bias}` | `[1, d_model]`, `[1]` | F32 | Strictly causal per-token PonderNet halting logit |
| `lumen.mtp.{k}.{norm,fc1,fc2,out_norm}.weight` | `mtp_head.blocks.{k}.{norm,fc1,fc2,out_norm}.weight` | `[d_model]` / `[d_model, d_model]` | F32/F16 | Post-coda SiLU residual blocks (`k in 0..mtp_steps-1`) |
| `lumen.mtp.shared_lm_head.weight` | `mtp_head.shared_lm_head.weight` | `[vocab_size, d_model]` | F16 | Optional untied shared MTP output head (present when `lumen.tie_mtp_lm_head == false` with shared head) |
| `lumen.mtp.{k}.lm_head.weight` | `mtp_head.separate_lm_heads.{k}.weight` | `[vocab_size, d_model]` | F16 | Optional untied per-horizon MTP output heads (present when `lumen.tie_mtp_lm_head == false` with separate heads) |
| `lumen.coconut.{norm,fc1,fc2}.weight` | `coconut_adapter.{norm,fc1,fc2}.weight` | `[d_model]` / `[d_model, d_model]` | F32/F16 | Optional (ONLY present if `lumen.enable_coconut == true`) |

> **Metadata vs. Tensor Naming (`lumen.alpha_r`)**: The GGUF **metadata key** `lumen.alpha_r` always holds the full effective array of length `max_loops` (`[0.0, alpha_1, ...]`, with index `0` fixed to `0.0`). The GGUF **weight tensor** `lumen.alpha_r` holds only the `max_loops - 1` trainable parameters for `r >= 1` and is **omitted** from `lumen.tensor_manifest` whenever `max_loops == 1` (GGML/GGUF forbids 0-element tensors).

**Step-0 Invariant**: At initialization with `max_loops == 1` (`r = 0` skips `inject_norm`, `step_embed[0] == 0`, `loop_lora.lora_B == 0`, `slot_xattn.gamma == 0`, `diff_attn.gamma == 0`), the graph reproduces the exact unwrapped Mistral forward pass (`max_abs_diff < 1e-6` FP32).

---

## 2. KV-Cache Layout Indexed by `(layer, loop_iter)` (`src/llama-kv-cache.h/.cpp`)

Upstream `llama_kv_cache` indexes K/V buffers by physical layer `il in [0, n_layer)`. For looped core layers, each loop iteration `r in [0, max_loops)` produces distinct keys/values and **must not** overwrite iteration `r-1` (matching Python `LoopedKVCache` keyed by `(loop_iter, layer_idx)`).

**Minimal virtual-layer remapping (~30 LOC):**
```cpp
// Map (physical_layer, loop_iter) -> virtual_kv_slot
static inline int32_t lumen_kv_index(const llama_hparams & hp, int32_t il, int32_t r) {
    if (il < (int32_t)hp.lumen.prelude_end) {
        return il;  // Prelude: single KV slice (loop_iter = 0)
    }
    const int32_t core_len = (int32_t)(hp.lumen.core_end - hp.lumen.prelude_end);
    if (il < (int32_t)hp.lumen.core_end) {
        return (int32_t)hp.lumen.prelude_end + r * core_len + (il - (int32_t)hp.lumen.prelude_end);
    }
    // Coda layers placed immediately after all core loop slices (loop_iter = 0)
    const int32_t coda_base = (int32_t)hp.lumen.prelude_end + (int32_t)hp.lumen.max_loops * core_len;
    return coda_base + (il - (int32_t)hp.lumen.core_end);
}
```
- Total transformer KV slices = `prelude_end + max_loops * (core_end - prelude_end) + (num_layers - core_end)`.
- For Ministral-3-3B (`6 + 4*14 + 6 = 68` slices), at `ctx=4096` Q8_0 KV cache stays `< 1.1 GiB` on L40S 46 GB.
- Each core loop `r` also maintains its own causal KV history for `lumen.diff_attn` (1 buffer per loop `r`, `q_len != kv_len` causal masking supported during incremental decode).
- Prefix caching and RoPE `position_ids` / `cache_position` remain **identical** across `r`: only the KV slice index changes.
- Non-looped models keep `lumen_kv_index(hp, il, 0) == il` identically.

---

## 3. Exact Execution Order: Prelude -> Looped Core -> PonderNet Halt -> Coda -> MTP-4 (`src/llama-graph.cpp`)

Every step below matches `RetroLoopedWrapper._forward_embeddings` 1:1:

### 3.1 Prelude (`il in [0, prelude_end)`)
Run layers `0 .. prelude_end - 1` once (KV slice `lumen_kv_index(hp, il, 0)`), saving `h_pre = cur`. If world-state slots are active, pre-project `slots_proj = RMSNorm(out_proj(SiLU(in_proj(slots))) + band_embed[band_ids] + slot_pos_embed)` once before entering the loop.

### 3.2 Recurrent Core Loop (`r = 0 .. effective_max_loops - 1`)

1. **Input-Injection Gate** (`r = 0` skips `inject_norm.weight`!):
   ```cpp
   ggml_tensor * h_in = cur;
   if (r >= 1) {
       const float alpha_val = hp.lumen.alpha_r[r]; // alpha_r[0] == 0.0; active params for r >= 1
       h_in = ggml_add(ctx0, cur, ggml_scale(ctx0, h_pre, alpha_val));
       h_in = build_norm(h_in, model.lumen_inject_norm, nullptr, LLM_NORM_RMS, -1);
   }
   ggml_tensor * e_r = ggml_view_1d(ctx0, model.lumen_step_embed, n_embd, r * model.lumen_step_embed->nb[1]);
   cur = ggml_add(ctx0, h_in, e_r);
   ```

2. **Core Transformer Layers** (`il in [prelude_end, core_end)`):
   Run standard Mistral layers with KV slice `lumen_kv_index(hp, il, r)` (zero per-layer LoRA overhead).

3. **Post-Core `LoopLoRA`** (2 tensors total across all loops):
   ```cpp
   if (hp.lumen.lora_r > 0) {
       // lora_a[r]: [d_model, lora_r], lora_b[r]: [lora_r, d_model] in ggml column-major
       ggml_tensor * a_r = ggml_view_2d(ctx0, model.lumen_loop_lora_a, n_embd, hp.lumen.lora_r, ...);
       ggml_tensor * b_r = ggml_view_2d(ctx0, model.lumen_loop_lora_b, hp.lumen.lora_r, n_embd, ...);
       ggml_tensor * delta = ggml_mul_mat(ctx0, b_r, ggml_mul_mat(ctx0, a_r, cur));
       cur = ggml_add(ctx0, cur, ggml_scale(ctx0, delta, hp.lumen.lora_alpha / (float)hp.lumen.lora_r));
   }
   ```

4. **World-State Slot Cross-Attention** (inside core loop `r`, when `slots_active`):
   - Pre-norm queries with `lumen.slot_xattn.q_norm.weight` and pre-projected slots with `lumen.slot_xattn.kv_norm.weight`.
   - Standard multi-head cross-attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`) over `slot_count` slots.
   - Zero-init `tanh` residual gate:
     `cur = cur + tanh(lumen.slot_xattn.gamma) * o_proj(attn_out)`.

5. **Differential Attention** (inside core loop `r`):
   - Pre-norm `cur` with `lumen.diff_attn.norm.weight` (`RMSNorm`).
   - Split `Q, K` into `(Q1, Q2)` and `(K1, K2)` of dimension `sub_head_dim = head_dim / 2`, `V` of dimension `head_dim`.
   - Two causal SDPA calls: `out = SDPA(Q1, K1, V) - lambda * SDPA(Q2, K2, V)` where
     `lambda = exp(clamp(dot(lambda_q1, lambda_k1), -20, 20)) - exp(clamp(dot(lambda_q2, lambda_k2), -20, 20)) + diff_lambda_init`.
   - Per-head `RMSNorm` (`lumen.diff_attn.head_norm.weight`) scaled by `(1 - diff_lambda_init)`, then `o_proj`.
   - Zero-init `tanh` residual gate:
     `cur = cur + tanh(lumen.diff_attn.gamma) * diff_out`.

6. Save `core_states[r] = cur`.

### 3.3 Strictly Causal Per-Token PonderNet `AdaptiveHaltingGate` (~20 LOC)
After computing `core_states[0..R-1]` (each `[n_embd, n_tokens]` in ggml column-major):
- **Zero sequence-global pooling**: every token position `t` computes its own halting weights independently from `core_states[r][:, t]`, preserving strict autoregressive causality between full prefill, 1-by-1 incremental `llama_decode`, and multi-token MTP-4 speculative verification chunks.
- **Zero halting state cache**: no running pool `(sum_r, count_r)` state is stored in the KV cache.
1. For each loop `r = 0 .. R - 2`, apply per-token `RMSNorm` (`lumen.halt.norm.weight`), linear projection (`lumen.halt.proj.weight`, `lumen.halt.proj.bias`), and clamped sigmoid in FP32:
   ```cpp
   // core_states[r]: [n_embd, n_tokens] -> lam_r: [1, n_tokens] (computed independently per token t!)
   ggml_tensor * normed = build_norm(core_states[r], model.lumen_halt_norm, nullptr, LLM_NORM_RMS, -1);
   ggml_tensor * logit  = ggml_add(ctx0, ggml_mul_mat(ctx0, model.lumen_halt_proj_w, normed), model.lumen_halt_proj_b);
   ggml_tensor * lam_r  = ggml_clamp(ctx0, ggml_sigmoid(ctx0, logit), 1e-5f, 1.0f - 1e-5f);
   ```
2. Per-token PonderNet geometric distribution (`token_halting_probs`, `[R, n_tokens]`):
   - Initialize `rem[t] = 1.0f` for each token position `t`.
   - For `r = 0 .. R - 2`: `p_r[t] = rem[t] * lam_r[t]`; `rem[t] = rem[t] * (1.0f - lam_r[t])`.
   - For `r = R - 1`: `p_{R-1}[t] = rem[t]` (last loop absorbs remaining probability mass so `sum_r p_r[t] == 1.0f`).
   - Combine core states per token position `t`:
     `h_core_out[:, t] = sum_{r=0}^{R-1} p_r[t] * core_states[r][:, t]` (for `R == 1`, `h_core_out = core_states[0]`).
   - Optional hard early-exit in single-token (`n_tokens == 1`) greedy `llama_decode` when cumulative `1.0f - rem[0] >= hp.lumen.halt_threshold`.

### 3.4 Coda (`il in [core_end, num_layers)`) & Final Norm
Run coda layers `core_end .. num_layers - 1` (KV slice `lumen_kv_index(hp, il, 0)`), then final backbone `RMSNorm` -> `h_final`, then base `lm_head(h_final)` for `t+1` logits.

---

## 4. Optional `World-State Slot` Injection Hook (`include/llama.h`, `src/llama-context.cpp`)

Expose one lightweight C API hook (~25 LOC) — **zero overhead when unused**:

```cpp
// Pass float32[n_slots * slot_dim] encoded by lumen/world_state_encoder.py.
// Set slots == nullptr to disable cross-attention (exact step-0 identity).
LLAMA_API int32_t llama_lumen_set_world_slots(
    struct llama_context * ctx,
    const float          * slots,
    int32_t                n_slots,
    int32_t                slot_dim);
```
- The buffer is copied into a pre-allocated `[slot_count * slot_dim]` device tensor once per turn (`4 KiB` for `32x32` FP32).
- When `slots == nullptr`, `slot_cross_attn` is skipped entirely inside core loops `r = 0..R-1`.

---

## 5. `MTP-4` SiLU Residual Blocks & Speculative Draft Verification (`common/speculative.cpp`, `src/llama-graph.cpp`)

When `hp.lumen.mtp_steps == 3` (base head `t+1` + 3 extra heads `t+2, t+3, t+4` for `k = 0, 1, 2`):

1. **SiLU Residual Blocks (~15 LOC)**: For each `k in [0, mtp_steps)` from `h_final`:
   ```cpp
   // h_k = out_norm(h_final + fc2(SiLU(fc1(norm(h_final)))))
   ggml_tensor * n1  = build_norm(h_final, model.lumen_mtp[k].norm, nullptr, LLM_NORM_RMS, -1);
   ggml_tensor * hid = ggml_silu(ctx0, ggml_mul_mat(ctx0, model.lumen_mtp[k].fc1, n1));
   ggml_tensor * res = ggml_mul_mat(ctx0, model.lumen_mtp[k].fc2, hid);
   ggml_tensor * h_k = build_norm(ggml_add(ctx0, h_final, res), model.lumen_mtp[k].out_norm, nullptr, LLM_NORM_RMS, -1);
   // When lumen.tie_mtp_lm_head == true use model.output; otherwise use
   // lumen.mtp.shared_lm_head.weight or lumen.mtp.{k}.lm_head.weight.
   ggml_tensor * head = hp.lumen.tie_mtp_lm_head ? model.output : model.lumen_mtp_head(k);
   mtp_logits[k]      = ggml_mul_mat(ctx0, head, h_k);
   ```
2. **Drafting (~15 LOC)**: Greedy/top-p sample `d_0` from base logits (`t+1`) and `d_1..d_3` from `mtp_logits[0..2]` (`t+2, t+3, t+4`) without calling the backbone again.
3. **Verification (Zero Halting Rewind Needed)**: Submit `[d_0, d_1, d_2, d_3]` as a single 4-token `llama_decode` batch using the exact base + looped core forward pass:
   - Because `AdaptiveHaltingGate` is strictly per-token causal (zero global pool), the 4-token speculative verification batch produces logits bit-consistent (`max_diff < 1e-5`, 0/4 argmax flips) with 1-by-1 incremental decode!
   - Accept longest prefix `m in [0, 3]` matching target distribution (`p_target(d_i) >= r_i * p_draft(d_i)` or exact argmax match at `temp == 0.0`).
   - Rewind KV cursor by `(4 - (m + 1))` across all virtual `(layer, loop_iter)` slices via `llama_kv_cache_seq_rm` (and rewind per-loop `diff_attn` KV buffers). **Zero halting state rewind is required on speculative rejection.**
   - Always emit the bonus token sampled at position `m + 1` (guarantees lossless output distribution).

---

## 6. Estimated Diff Footprint & Verification Checklist

| File | Approx. LOC | Purpose |
|---|---:|---|
| `src/llama-hparams.h` | +25 | `lumen_hparams` struct + defaults |
| `src/llama-model-loader.cpp` | +40 | Parse `lumen.*` metadata & canonical LUMEN tensors |
| `src/llama-kv-cache.h/.cpp` | +30 | `lumen_kv_index(hp, il, r)` virtual slice mapping + diff_attn KV |
| `src/llama-graph.cpp` | +55 | Prelude / Core-Loop (`inject_norm` `r>=1`, `LoopLoRA`, `SlotXAttn`, `DiffAttn`) / PonderNet Halt / Coda / MTP-4 |
| `include/llama.h`, `src/llama-context.cpp` | +25 | `llama_lumen_set_world_slots` C API hook |
| `common/speculative.cpp` | +15 | MTP-4 draft/verify KV rewind across virtual slices |
| **Total** | **~190 LOC** | Backwards-compatible with all standard GGUFs |

### Acceptance Checks (after compiling on OVH2)
1. Standard `Q8_0` GGUF produces bit-identical logits vs unpatched `llama-server`.
2. `ggml_looped` GGUF at step-0 (`max_loops=1`, `alpha_r[0]=0.0`, `inject_norm` skipped, `lora_B=0`, `gamma=0`, `diff_gamma=0`) matches base HF/GGUF within `max_abs_diff < 1e-5` (FP16) / `< 1e-6` (FP32).
3. `diamondbench_v1/run_diamondbench_v1.py --reps 1` gate completes with zero KV-cache corruption and `mtp_steps=3` lossless greedy agreement (`100%` token match vs `mtp_steps=0`).

---

## 7. V2 Extensions (`lumen.retro_looped.v2` — DiffAttn V2 & UpLoop Residual Gates)

When `lumen.diff_attn_version == 2` and/or `lumen.use_uploop_gates == true`:

| GGUF Key / Tensor | Type / Shape | Execution Rule |
|---|---|---|
| `lumen.diff_attn_version` | `UINT32` (`1` or `2`, default `1`) | Selects V1 (shared exp `lambda` + per-head `RMSNorm`) vs V2 (token-wise/head-wise projected `lambda`, no post-diff `RMSNorm`). |
| `lumen.use_uploop_gates` | `BOOL` (default `false`) | Enables UpLoop hidden-wise residual refinement gates on `r >= 1`. |
| `lumen.diff_attn.lambda_proj.weight` | `[num_heads, d_model]` (`F32`) | V2 only (replaces `lambda_{q1,k1,q2,k2}` and `head_norm.weight`). |
| `lumen.diff_attn.lambda_proj.bias` | `[num_heads]` (`F32`) | V2 only; `lambda = sigmoid(x @ W^T + b)` (`[B, H, Q, 1]`). |
| `lumen.uploop.gates` | `[max_loops - 1, d_model]` (`F32`) | Optional; for `r >= 1` after `LoopLoRA`: `h_core = h + sigmoid(gates[r-1]) * (h_core - h)`. |

Use [`lumen/pack_lumen_gguf.py`](pack_lumen_gguf.py) to pack any V1 or V2 `lumen_adapters.pt` into a base `Q8_0`/`Q4_K_M` GGUF with full SHA-256 manifest verification.
