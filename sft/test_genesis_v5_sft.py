"""Comprehensive CPU-runnable unit tests for `sft/train_genesis_v5_sft.py`.

Verifies (without GPU or HuggingFace downloads):
  1. Auto-adapting GPU profiles (T4 / V100S 32GB / L4 / A100-40G / A100-80G / H100) + CLI overrides + DDP world_size scaling.
  2. Exact Tekken-safe span masking (no `return_offsets_mapping`), `pre_do` `<act>` exclusion,
     all env/model tags, `<mem>`/`<world>`/`<obs>` blocks, and `masked_turn_indices`.
  3. BOS-preserving sliding windows with overlap masking (zero dropped turns, zero double-counting).
  4. Checkpointed chunked CE & `ChunkedCEWrapper` match exact full-vocab `F.cross_entropy` to `< 1e-5` (forward + grads).
  5. Exact token-weighted grad accumulation across uneven micro-batches, partial final windows,
     AND exact 2-rank DDP gradient-averaging identity (`denom = global_window_n_sup / world_size`) + batch sharding.
  6. Real token-weighted validation (`val_bpc = val_loss / ln(2)`), atomic checkpointing,
     tarball drive mirror, `ckpt.old` fallback, soft deadline, and exact bit-for-bit `--resume`.
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_genesis_v5_sft as v5  # noqa: E402


# =============================================================================
# Mock Tekken Tokenizer & Tiny 2-Layer Causal LM (CPU-only, zero HF downloads)
# =============================================================================
class MockTekkenTokenizer:
    """Byte-level mock tokenizer mimicking MistralCommonBackend (forbids offset_mapping)."""

    def __init__(self, bos_token_id: int = 1, eos_token_id: int = 2, pad_token_id: int = 0) -> None:
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.vocab_size = 260

    def __call__(self, *args, **kwargs):
        if kwargs.get("return_offsets_mapping"):
            raise NotImplementedError("Tekken MistralCommonBackend does not support return_offsets_mapping")
        raise AssertionError("Use tok.encode(..., add_special_tokens=False) directly")

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        ids = [b + 4 for b in text.encode("utf-8")]
        if add_special_tokens and self.bos_token_id is not None:
            return [self.bos_token_id] + ids
        return ids

    def decode(self, ids: List[int]) -> str:
        raw = bytes([i - 4 for i in ids if i >= 4])
        return raw.decode("utf-8", errors="replace")


class BoundaryMergeTokenizer(MockTekkenTokenizer):
    """Mock tokenizer that merges '\\n<' into a single token to test drift detection safely."""

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        out: List[int] = []
        raw = text.encode("utf-8")
        i = 0
        while i < len(raw):
            if i + 1 < len(raw) and raw[i] == ord("\n") and raw[i + 1] == ord("<"):
                out.append(259)
                i += 2
            else:
                out.append(raw[i] + 4)
                i += 1
        if add_special_tokens and self.bos_token_id is not None:
            return [self.bos_token_id] + out
        return out


class TinyCausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, 2 * d_model, bias=False)
        self.fc2 = nn.Linear(2 * d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, d_model = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(bsz, seqlen, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seqlen, d_model)
        x = x + self.o_proj(attn)
        x = x + self.fc2(F.silu(self.fc1(self.ln2(x))))
        return x


class TinyBackboneOutput:
    def __init__(self, last_hidden_state: torch.Tensor) -> None:
        self.last_hidden_state = last_hidden_state


class TinyBackbone(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(1024, d_model)
        self.layers = nn.ModuleList([TinyCausalBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> TinyBackboneOutput:
        assert attention_mask is None, "Right-padded causal batches must pass attention_mask=None!"
        bsz, seqlen = input_ids.shape
        pos_ids = torch.arange(seqlen, device=input_ids.device).unsqueeze(0).expand(bsz, seqlen)
        x = self.embed(input_ids) + self.pos(pos_ids)
        for layer in self.layers:
            x = layer(x)
        return TinyBackboneOutput(self.norm(x))


class TinyCausalLM(nn.Module):
    """Minimal 2-layer CausalLM exposing `.model` and `.lm_head` like Ministral3ForCausalLM."""

    def __init__(
        self,
        vocab_size: int = 260,
        d_model: int = 32,
        n_layers: int = 2,
        n_heads: int = 4,
        lm_head_bias: bool = False,
    ) -> None:
        super().__init__()
        self.model = TinyBackbone(vocab_size, d_model, n_layers, n_heads)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=lm_head_bias)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.model(input_ids=input_ids, attention_mask=None, use_cache=False).last_hidden_state
        return self.lm_head(h)


# =============================================================================
# Test 1: Auto-Adapting GPU Profiles & CLI Overrides
# =============================================================================
def test_gpu_profiles() -> None:
    t4 = v5.detect_gpu_profile(override="auto", cc_major=7, vram_gb=15.0)
    assert t4.name == "t4"
    assert t4.load_in_4bit is True
    assert t4.compute_dtype_name == "float16"
    assert t4.use_grad_scaler is True
    assert t4.optimizer_name == "paged_adamw_8bit"
    assert t4.disable_gqa_in_sdpa is True
    assert t4.sdpa_backends == ("EFFICIENT_ATTENTION",)
    assert t4.use_gc is True and t4.gc_skip == 0
    assert t4.ce_chunk_size == 256
    assert t4.max_seq_len == 3072
    assert t4.tok_budget == 4096
    assert t4.grad_accum == 16
    assert abs(t4.lr - 1.2e-4) < 1e-12

    # 16GB Ampere card (vram <= 17GB) also selects T4-safe 4-bit profile
    small_amp = v5.detect_gpu_profile(override="auto", cc_major=8, vram_gb=16.0)
    assert small_amp.name == "t4" and small_amp.load_in_4bit is True

    # V100 16GB (cc=7, vram=16GB < 24GB) still selects t4 profile
    v100_16 = v5.detect_gpu_profile(override="auto", cc_major=7, vram_gb=16.0)
    assert v100_16.name == "t4" and v100_16.load_in_4bit is True

    # V100S 32GB (Volta cc=7.0, vram=32GB >= 24GB) selects native FP16 Tensor Cores profile (NO 4-bit!)
    v100s = v5.detect_gpu_profile(override="auto", cc_major=7, vram_gb=32.0)
    assert v100s.name == "v100s"
    assert v100s.load_in_4bit is False
    assert v100s.compute_dtype_name == "float16"
    assert v100s.torch_dtype == torch.float16
    assert v100s.use_grad_scaler is True
    assert v100s.optimizer_name == "adamw"
    assert v100s.disable_gqa_in_sdpa is True
    assert v100s.sdpa_backends == ("EFFICIENT_ATTENTION",)
    assert v100s.use_liger is False
    assert v100s.use_gc is True and v100s.gc_skip == 4
    assert v100s.ce_chunk_size == 512
    assert v100s.max_seq_len == 4096
    assert v100s.tok_budget == 8192
    assert v100s.grad_accum == 8
    assert abs(v100s.lr - 1.5e-4) < 1e-12
    assert v100s.lora_r == 32
    assert v100s.lora_alpha == 64

    # CLI `--profile v100s` preserves lora_r=32/lora_alpha=64 and auto-halves grad_accum on 2x V100S DDP!
    args_v100s = v5.parse_args(
        ["--model", "dummy", "--train", "dummy.jsonl", "--out-lora", "out", "--profile", "v100s"]
    )
    prof_1gpu = v5.apply_cli_overrides(v5.detect_gpu_profile(override=args_v100s.profile), args_v100s, world_size=1)
    assert prof_1gpu.name == "v100s" and prof_1gpu.grad_accum == 8
    assert prof_1gpu.lora_r == 32 and prof_1gpu.lora_alpha == 64

    prof_2gpu = v5.apply_cli_overrides(v5.detect_gpu_profile(override=args_v100s.profile), args_v100s, world_size=2)
    assert prof_2gpu.name == "v100s" and prof_2gpu.grad_accum == 4
    assert prof_2gpu.tok_budget * prof_2gpu.grad_accum * 2 == 65536
    assert prof_2gpu.lora_r == 32 and prof_2gpu.lora_alpha == 64

    # Explicit --grad-accum on 2x DDP overrides auto-halving cleanly
    args_v100s_ga = v5.parse_args(
        [
            "--model", "dummy", "--train", "dummy.jsonl", "--out-lora", "out",
            "--profile", "v100s", "--grad-accum", "6", "--lora-r", "16",
        ]
    )
    prof_2gpu_ov = v5.apply_cli_overrides(
        v5.detect_gpu_profile(override=args_v100s_ga.profile), args_v100s_ga, world_size=2
    )
    assert prof_2gpu_ov.grad_accum == 6
    assert prof_2gpu_ov.lora_r == 16 and prof_2gpu_ov.lora_alpha == 32

    l4 = v5.detect_gpu_profile(override="auto", cc_major=8, vram_gb=22.5)
    assert l4.name == "l4"
    assert l4.load_in_4bit is False
    assert l4.compute_dtype_name == "bfloat16"
    assert l4.use_grad_scaler is False
    assert l4.optimizer_name == "adamw_fused"
    assert "FLASH_ATTENTION" in l4.sdpa_backends
    assert l4.use_liger is True
    assert l4.use_gc is True and l4.gc_skip == 4
    assert l4.ce_chunk_size == 512
    assert l4.max_seq_len == 4096
    assert l4.tok_budget == 8192
    assert l4.grad_accum == 8
    assert abs(l4.lr - 1.5e-4) < 1e-12

    a40 = v5.detect_gpu_profile(override="auto", cc_major=8, vram_gb=40.0)
    assert a40.name == "a100_40"
    assert a40.load_in_4bit is False
    assert a40.use_gc is True and a40.gc_skip == 12
    assert a40.ce_chunk_size == 512
    assert a40.max_seq_len == 4096
    assert a40.tok_budget == 16384
    assert a40.grad_accum == 4

    h100 = v5.detect_gpu_profile(override="auto", cc_major=9, vram_gb=80.0)
    assert h100.name == "a100_80"
    assert h100.load_in_4bit is False
    assert h100.use_gc is False
    assert h100.ce_chunk_size == 1024
    assert h100.max_seq_len == 8192
    assert h100.tok_budget == 32768
    assert h100.grad_accum == 2

    # CLI override test
    args = v5.parse_args(
        [
            "--model", "dummy",
            "--train", "dummy.jsonl",
            "--out-lora", "out",
            "--profile", "l4",
            "--lr", "9e-5",
            "--tok-budget", "6144",
            "--grad-accum", "12",
            "--no-liger",
            "--gc-skip", "6",
        ]
    )
    prof = v5.apply_cli_overrides(v5.detect_gpu_profile(override=args.profile), args)
    assert prof.name == "l4"
    assert abs(prof.lr - 9e-5) < 1e-12
    assert prof.tok_budget == 6144
    assert prof.grad_accum == 12
    assert prof.use_liger is False
    assert prof.gc_skip == 6


# =============================================================================
# Test 2: Exact Tekken Span Masking + pre_do + masked_turn_indices
# =============================================================================
def test_exact_span_masking() -> None:
    tok = MockTekkenTokenizer(bos_token_id=1)
    stream_lines = [
        "<world>",
        "seed 42 biome plains",
        "<think> fake inside world block must stay masked",
        "</world>",
        "<mem>",
        "base at (0,64,0)",
        "<say> fake inside mem block must stay masked",
        "</mem>",
        "<mem> inline memory note </mem>",
        "<obs>",
        "t 1d 07:00 day",
        "hp 20/20 food 20/20",
        "</obs>",
        "<act> mine stone n=4 expect: ok in 1m",  # pre_do background act (NO <eot> after!) -> MUST BE MASKED!
        "<res> ok 20s | +cobblestone 4",
        "<ev> mob zombie dist=12",
        "<d> hp 18/20",
        "<chat Jade> tu peux miner du fer ?",
        # Turn 0 (will be masked via masked_turn_indices=[0]!)
        "<think> je tente direct sans pioche en pierre",
        "<say @Jade> j'y vais direct",
        "<act> mine iron_ore n=3 expect: ok in 1m",
        "<eot>",
        "<res> fail 4s | need stone_pickaxe",
        # Turn 1 (SUPERVISED recovery turn!)
        "<think> il faut d'abord verifier le fer autour",
        "<meta> mark iron_spot at=(10,60,-4)",
        "<say> attends je verifie le filon",
        "<q> nearby iron_ore",
        "<eot>",
        "<res q> iron_ore (10,60,-4)",
        # Turn 2 (SUPERVISED action turn!)
        "<think> je fabrique la pioche en pierre",
        "<say @Jade> je fais une pioche d'abord",
        "<act> craft stone_pickaxe expect: ok in 5s",
        "<eot>",
        "<res> ok 3s | +stone_pickaxe 1",
        # Turn 3 (masked bare <eot> turn via masked_turn_indices=[0, 3])
        "<eot>",
    ]

    # Case A: `stream` list of lines with masked_turn_indices=[0, 3]
    rec_stream = {"stream": stream_lines, "masked_turn_indices": [0, 3]}
    text, spans = v5.extract_text_and_spans(rec_stream)
    sup_text = "".join(text[a:b] for a, b in spans)

    expected_sup = (
        "<think> il faut d'abord verifier le fer autour\n"
        "<meta> mark iron_spot at=(10,60,-4)\n"
        "<say> attends je verifie le filon\n"
        "<q> nearby iron_ore\n"
        "<eot>\n"
        "<think> je fabrique la pioche en pierre\n"
        "<say @Jade> je fais une pioche d'abord\n"
        "<act> craft stone_pickaxe expect: ok in 5s\n"
        "<eot>\n"
    )
    assert sup_text == expected_sup, f"Mismatch:\nGOT:\n{sup_text!r}\nEXP:\n{expected_sup!r}"

    # Verify forbidden tokens NEVER appear in supervised text
    for forbidden in (
        "<world>", "fake inside world", "<mem>", "fake inside mem", "inline memory",
        "<obs>", "hp 20/20", "mine stone n=4", "<res>", "<res q>", "<ev>", "<d>",
        "<chat Jade>", "je tente direct", "j'y vais direct", "mine iron_ore",
    ):
        assert forbidden not in sup_text, f"Forbidden text leaked into supervision: {forbidden!r}"

    # Case B: `text` string input produces identical spans
    rec_text = {"text": "\n".join(stream_lines) + "\n", "masked_turn_indices": [0, 3]}
    text_b, spans_b = v5.extract_text_and_spans(rec_text)
    assert text_b == text and spans_b == spans

    # Case C: tokenized labels match exact supervised bytes & BOS is prepended with -100
    chunks = v5.encode_record(tok, rec_stream, max_seq_len=4096, overlap_tokens=64)
    assert len(chunks) == 1
    ch = chunks[0]
    assert ch["ids"][0] == tok.bos_token_id
    assert ch["labels"][0] == -100
    supervised_ids = [y for y in ch["labels"] if y != -100]
    assert tok.decode(supervised_ids) == expected_sup
    assert ch["n_sup"] == len(supervised_ids)

    # Case D: startup verification passes on exact tokenizer & warns safely on boundary-merge tokenizer
    exact_stats = v5.verify_chunked_vs_full_tokenization(tok, [rec_stream])
    assert exact_stats["checked"] == 1 and exact_stats["exact_matches"] == 1

    merge_tok = BoundaryMergeTokenizer(bos_token_id=1)
    drift_stats = v5.verify_chunked_vs_full_tokenization(merge_tok, [rec_stream])
    assert drift_stats["checked"] == 1 and drift_stats["exact_matches"] == 0 and drift_stats["max_len_diff"] > 0


# =============================================================================
# Test 3: BOS-Preserving Sliding Windows with Masked Context Overlap
# =============================================================================
def test_sliding_windows_bos_and_no_double_count() -> None:
    tok = MockTekkenTokenizer(bos_token_id=1)
    lines = ["<obs>", "t 1d 08:00 day", "hp 20/20 food 20/20", "</obs>"]
    for step in range(8):
        lines.extend(
            [
                f"<chat Milo> etape numero {step} maintenant",
                f"<think> plan de recuperation numero {step}",
                f"<say @Milo> ok etape {step}",
                f"<act> chop n={step + 1} expect: ok in 1m",
                "<eot>",
                f"<res> ok 10s | +oak_log {step + 1}",
            ]
        )

    rec = {"stream": lines}
    text, spans = v5.extract_text_and_spans(rec)
    body_ids, body_labels = v5.tokenize_spans_no_bos(tok, text, spans)
    assert len(body_ids) > 400

    max_seq_len = 128
    overlap = 32
    windows = v5.encode_record(tok, rec, max_seq_len=max_seq_len, overlap_tokens=overlap)
    assert len(windows) >= 4, f"Expected >= 4 sliding windows, got {len(windows)}"

    all_sup_ids: List[int] = []
    for wi, win in enumerate(windows):
        ids = win["ids"]
        lbl = win["labels"]
        assert len(ids) == len(lbl)
        assert len(ids) <= max_seq_len
        # EVERY window starts with BOS and label -100!
        assert ids[0] == tok.bos_token_id
        assert lbl[0] == -100
        if wi > 0:
            # First `overlap` body tokens after BOS must be masked -100 and match previous tail
            assert all(x == -100 for x in lbl[1 : 1 + overlap]), f"Overlap not masked in window {wi}"
            prev_tail = windows[wi - 1]["ids"][-overlap:]
            assert ids[1 : 1 + overlap] == prev_tail, f"Overlap context mismatch in window {wi}"
        win_sup = [x for x in lbl[1:] if x != -100]
        assert win["n_sup"] == len(win_sup)
        all_sup_ids.extend(win_sup)

    expected_sup_ids = [x for x in body_labels if x != -100]
    # Exact partition: ZERO dropped tokens (including late turn 7!), ZERO double-counted tokens!
    assert all_sup_ids == expected_sup_ids
    decoded_sup = tok.decode(all_sup_ids)
    assert "plan de recuperation numero 7" in decoded_sup
    assert "ok etape 7" in decoded_sup


# =============================================================================
# Test 4: Checkpointed Chunked CE Matches Exact Full-Vocab CE (< 1e-5)
# =============================================================================
def test_checkpointed_chunked_ce_matches_full() -> None:
    for use_bias in (False, True):
        torch.manual_seed(42)
        model_full = TinyCausalLM(vocab_size=260, d_model=32, n_layers=2, n_heads=4, lm_head_bias=use_bias)
        model_chunk = copy.deepcopy(model_full)

        # Right-padded batch (lengths 19, 31, 12 -> padded to 32, multiple of 8)
        bsz, seqlen = 3, 32
        inp = torch.randint(4, 250, (bsz, seqlen), dtype=torch.long)
        inp[:, 0] = 1  # BOS
        lab = torch.full((bsz, seqlen), -100, dtype=torch.long)
        # Sparse realistic supervision masks + right padding
        lab[0, 5:14] = inp[0, 5:14]
        lab[0, 16:19] = inp[0, 16:19]
        lab[1, 3:28] = inp[1, 3:28]
        lab[2, 8:12] = inp[2, 8:12]
        inp[0, 19:] = 0
        inp[1, 31:] = 0
        inp[2, 12:] = 0

        # 1. Exact full-vocab reference loss & gradients
        logits_full = model_full(inp).float()
        loss_full = F.cross_entropy(
            logits_full[:, :-1, :].reshape(-1, logits_full.size(-1)),
            lab[:, 1:].reshape(-1),
            ignore_index=-100,
            reduction="mean",
        )
        loss_full.backward()

        # 2. Checkpointed chunked CE with tiny chunk_size=7 (forces 6 uneven chunks!)
        loss_chunk, raw_sum, n_sup = v5.compute_chunked_ce_loss(
            model_chunk,
            input_ids=inp,
            labels=lab,
            chunk_size=7,
            denom=None,
        )
        loss_chunk.backward()

        expected_n_sup = int((lab[:, 1:] != -100).sum().item())
        assert n_sup == expected_n_sup
        assert abs(loss_chunk.item() - loss_full.item()) < 1e-5, (
            f"Forward loss mismatch (bias={use_bias}): {loss_chunk.item()} vs {loss_full.item()}"
        )
        assert abs((raw_sum / n_sup) - loss_full.item()) < 1e-5

        for (name, p_ref), (_, p_chk) in zip(model_full.named_parameters(), model_chunk.named_parameters()):
            assert p_ref.grad is not None and p_chk.grad is not None, f"Missing grad on {name}"
            max_diff = (p_ref.grad - p_chk.grad).abs().max().item()
            assert max_diff < 1e-5, f"Grad mismatch on {name} (bias={use_bias}): max_diff={max_diff}"


# =============================================================================
# Test 5: Exact Token-Weighted Grad Accum (Uneven Micro-Batches + Partial Final Window)
# =============================================================================
def test_exact_token_weighted_grad_accum() -> None:
    torch.manual_seed(1001)
    model_giant = TinyCausalLM(vocab_size=260, d_model=32, n_layers=2, n_heads=4)
    model_accum = copy.deepcopy(model_giant)

    # 3 micro-batches with wildly uneven supervised counts: 5, 42, 11 tokens!
    def _make_chunk(seq_len: int, sup_start: int, sup_end: int) -> Dict[str, object]:
        ids = [1] + [random.Random(seq_len * 100 + k).randint(4, 240) for k in range(seq_len - 1)]
        lbl = [-100] * seq_len
        for k in range(sup_start, sup_end):
            lbl[k] = ids[k]
        return {"ids": ids, "labels": lbl, "n_sup": sup_end - sup_start}

    chunks = [
        _make_chunk(20, 15, 20),   # 5 sup tokens
        _make_chunk(56, 14, 56),   # 42 sup tokens
        _make_chunk(24, 13, 24),   # 11 sup tokens (partial final window of size 1 when grad_accum=2)
    ]

    # Window 1: micro-batches [0] and [1] -> total 47 sup tokens (uneven: 5 vs 42!)
    window1_indices = [[0], [1]]
    window1_n_sup = sum(chunks[i]["n_sup"] for b in window1_indices for i in b)
    assert window1_n_sup == 47

    # Reference: single giant batch containing chunks 0 and 1 together
    inp_all, lab_all, _, _ = v5.collate_right_padded(chunks, [0, 1], pad_id=0, device=torch.device("cpu"))
    logits_all = model_giant(inp_all).float()
    loss_giant = F.cross_entropy(
        logits_all[:, :-1, :].reshape(-1, logits_all.size(-1)),
        lab_all[:, 1:].reshape(-1),
        ignore_index=-100,
        reduction="mean",
    )
    loss_giant.backward()

    # Our trainer: accumulate across uneven micro-batches using pre-counted window_n_sup
    total_ce = 0.0
    for b in window1_indices:
        inp, lab, _, _ = v5.collate_right_padded(chunks, b, pad_id=0, device=torch.device("cpu"))
        mb_loss, ce_sum, _ = v5.compute_chunked_ce_loss(
            model_accum, inp, lab, chunk_size=11, denom=float(window1_n_sup)
        )
        mb_loss.backward()
        total_ce += ce_sum

    assert abs((total_ce / window1_n_sup) - loss_giant.item()) < 1e-5
    for (name, p_ref), (_, p_acc) in zip(model_giant.named_parameters(), model_accum.named_parameters()):
        max_diff = (p_ref.grad - p_acc.grad).abs().max().item()
        assert max_diff < 1e-5, f"Token-weighted grad accum mismatch on {name}: max_diff={max_diff}"

    # Window 2: partial final window with ONLY 1 micro-batch ([2], 11 sup tokens) even though grad_accum=2!
    model_giant.zero_grad(set_to_none=True)
    model_accum.zero_grad(set_to_none=True)
    inp_p, lab_p, _, _ = v5.collate_right_padded(chunks, [2], pad_id=0, device=torch.device("cpu"))
    loss_p_ref = F.cross_entropy(
        model_giant(inp_p).float()[:, :-1, :].reshape(-1, 260),
        lab_p[:, 1:].reshape(-1),
        ignore_index=-100,
        reduction="mean",
    )
    loss_p_ref.backward()

    partial_n_sup = chunks[2]["n_sup"]
    mb_p_loss, _, _ = v5.compute_chunked_ce_loss(
        model_accum, inp_p, lab_p, chunk_size=5, denom=float(partial_n_sup)
    )
    mb_p_loss.backward()
    for (name, p_ref), (_, p_acc) in zip(model_giant.named_parameters(), model_accum.named_parameters()):
        max_diff = (p_ref.grad - p_acc.grad).abs().max().item()
        assert max_diff < 1e-5, f"Partial final window grad mismatch on {name}: max_diff={max_diff}"


# =============================================================================
# Test 6: Atomic Checkpoint Save + Exact `--resume` + Validation + Soft Deadline
# =============================================================================
def _build_synthetic_chunks(tok: MockTekkenTokenizer, n_samples: int, seed_offset: int) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    players = ["Jade", "Milo", "Nora", "Theo"]
    items = ["oak_log", "cobblestone", "iron_ore", "coal", "torch", "stone_pickaxe"]
    for i in range(n_samples):
        who = players[i % len(players)]
        it = items[i % len(items)]
        n_rep = (i % 3) + 1
        lines = [
            "<obs>",
            f"t 1d 08:{i % 60:02d} day",
            f"hp {18 + (i % 3)}/20 food 19/20",
            "</obs>",
            f"<chat {who}> cherche {it} x{n_rep}",
        ]
        for r in range(n_rep):
            lines.extend(
                [
                    f"<think> je recupere {it} tour {r} graine {seed_offset + i}",
                    f"<say @{who}> c'est parti pour {it} {r}",
                    f"<act> mine {it} n={r + 1} expect: ok in 1m",
                    "<eot>",
                    f"<res> ok 12s | +{it} {r + 1}",
                ]
            )
        out.extend(v5.encode_record(tok, {"stream": lines}, max_seq_len=256, overlap_tokens=32))
    return out


def test_atomic_checkpoint_and_exact_resume() -> None:
    tok = MockTekkenTokenizer(bos_token_id=1, eos_token_id=2, pad_token_id=0)
    train_chunks = _build_synthetic_chunks(tok, n_samples=14, seed_offset=100)
    val_chunks = _build_synthetic_chunks(tok, n_samples=4, seed_offset=500)

    profile = v5.build_named_profile("cpu")
    profile.tok_budget = 256
    profile.grad_accum = 2
    profile.ce_chunk_size = 16
    profile.lr = 1e-3

    torch.manual_seed(2026)
    base_model = TinyCausalLM(vocab_size=260, d_model=32, n_layers=2, n_heads=4)
    device = torch.device("cpu")

    probe = v5.make_token_budget_batches(train_chunks, profile.tok_budget, random.Random(2026), shuffle=True, pool_size=8)
    total_steps = math.ceil(len(probe) / profile.grad_accum) * 2
    assert total_steps >= 6, f"Expected >= 6 total steps for multi-step resume test, got {total_steps}"

    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        out_ref = root / "run_ref"
        out_res = root / "run_resumed"
        drive_sync = root / "drive_mirror"

        # --- Reference Run A: uninterrupted 2 epochs ---
        torch.manual_seed(2026)
        random.seed(2026)
        model_ref = copy.deepcopy(base_model)
        opt_ref = torch.optim.AdamW(model_ref.parameters(), lr=profile.lr, weight_decay=0.01)
        sched_ref = v5.build_cosine_schedule(opt_ref, total_steps=total_steps)
        rep_ref = v5.run_training_loop(
            model=model_ref,
            train_chunks=train_chunks,
            val_chunks=val_chunks,
            optimizer=opt_ref,
            scheduler=sched_ref,
            scaler=None,
            profile=profile,
            out_dir=out_ref,
            pad_id=tok.pad_token_id,
            device=device,
            epochs=2,
            pool_size=8,
            seed=2026,
            eval_every_mins=0.0,
            save_every_mins=0.0,
            deadline_hours=0.0,
            log_every_steps=2,
        )

        # Verify validation BPC exactness: val_bpc == val_loss / ln(2)
        assert rep_ref["last_val_loss"] is not None and rep_ref["last_val_bpc"] is not None
        assert abs(rep_ref["last_val_bpc"] - (rep_ref["last_val_loss"] / math.log(2.0))) < 1e-4
        assert (out_ref / "status.json").is_file()
        assert (out_ref / "progress.log").is_file()
        assert (out_ref / "best" / "model.pt").is_file()

        # --- Resumed Run B (Part 1): stop mid-epoch at max_steps=2 + drive sync ---
        torch.manual_seed(2026)
        random.seed(2026)
        model_p1 = copy.deepcopy(base_model)
        opt_p1 = torch.optim.AdamW(model_p1.parameters(), lr=profile.lr, weight_decay=0.01)
        sched_p1 = v5.build_cosine_schedule(opt_p1, total_steps=total_steps)
        rep_p1 = v5.run_training_loop(
            model=model_p1,
            train_chunks=train_chunks,
            val_chunks=val_chunks,
            optimizer=opt_p1,
            scheduler=sched_p1,
            scaler=None,
            profile=profile,
            out_dir=out_res,
            pad_id=tok.pad_token_id,
            device=device,
            epochs=2,
            max_steps=2,
            pool_size=8,
            seed=2026,
            eval_every_mins=0.0,
            save_every_mins=0.0,
            save_every_steps=2,
            deadline_hours=0.0,
            drive_sync_dir=drive_sync,
            log_every_steps=2,
        )
        assert rep_p1["opt_steps"] == 2
        assert (out_res / "ckpt" / "state.pt").is_file()
        assert not (out_res / "ckpt.tmp").exists()
        assert not (out_res / "ckpt.old").exists()
        tar_path = drive_sync / "ckpt.tar.gz"
        assert tar_path.is_file()
        with tarfile.open(tar_path, "r:gz") as tf:
            names = tf.getnames()
            assert any(n.endswith("state.pt") for n in names)

        # --- Resumed Run B (Part 2): resume from ckpt & finish remaining steps ---
        model_p2 = copy.deepcopy(base_model)
        opt_p2 = torch.optim.AdamW(model_p2.parameters(), lr=profile.lr, weight_decay=0.01)
        sched_p2 = v5.build_cosine_schedule(opt_p2, total_steps=total_steps)
        rep_p2 = v5.run_training_loop(
            model=model_p2,
            train_chunks=train_chunks,
            val_chunks=val_chunks,
            optimizer=opt_p2,
            scheduler=sched_p2,
            scaler=None,
            profile=profile,
            out_dir=out_res,
            pad_id=tok.pad_token_id,
            device=device,
            epochs=2,
            max_steps=0,
            pool_size=8,
            seed=2026,
            eval_every_mins=0.0,
            save_every_mins=0.0,
            deadline_hours=0.0,
            resume=True,
            log_every_steps=2,
        )

        assert rep_p2["opt_steps"] == rep_ref["opt_steps"]
        assert rep_p2["seen_tokens"] == rep_ref["seen_tokens"]
        assert rep_p2["seen_sup_tokens"] == rep_ref["seen_sup_tokens"]
        assert abs(rep_p2["ema_loss"] - rep_ref["ema_loss"]) < 1e-5
        assert abs(rep_p2["last_val_loss"] - rep_ref["last_val_loss"]) < 1e-5
        assert abs(opt_p2.param_groups[0]["lr"] - opt_ref.param_groups[0]["lr"]) < 1e-12

        for (name, p_a), (_, p_b) in zip(model_ref.named_parameters(), model_p2.named_parameters()):
            max_diff = (p_a - p_b).abs().max().item()
            assert max_diff < 1e-6, f"Resumed param drift on {name}: max_diff={max_diff}"

        # --- Test `ckpt.old` interrupted-swap recovery ---
        ckpt_dir = out_res / "ckpt"
        ckpt_old = out_res / "ckpt.old"
        os.rename(ckpt_dir, ckpt_old)
        model_rec = copy.deepcopy(base_model)
        opt_rec = torch.optim.AdamW(model_rec.parameters(), lr=profile.lr, weight_decay=0.01)
        sched_rec = v5.build_cosine_schedule(opt_rec, total_steps=total_steps)
        st_rec = v5.load_atomic_checkpoint(
            ckpt_dir, model_rec, opt_rec, sched_rec, None, random.Random(0), device
        )
        assert st_rec is not None and st_rec["opt_step"] == rep_ref["opt_steps"]
        shutil.rmtree(ckpt_old, ignore_errors=True)

        # --- Test soft deadline stop with synthetic clock ---
        out_dl = root / "run_deadline"
        ticks = [0.0]

        def fake_clock() -> float:
            ticks[0] += 1800.0  # +30 minutes per call
            return ticks[0]

        model_dl = copy.deepcopy(base_model)
        opt_dl = torch.optim.AdamW(model_dl.parameters(), lr=profile.lr, weight_decay=0.01)
        sched_dl = v5.build_cosine_schedule(opt_dl, total_steps=total_steps)
        rep_dl = v5.run_training_loop(
            model=model_dl,
            train_chunks=train_chunks,
            val_chunks=[],
            optimizer=opt_dl,
            scheduler=sched_dl,
            scaler=None,
            profile=profile,
            out_dir=out_dl,
            pad_id=tok.pad_token_id,
            device=device,
            epochs=2,
            pool_size=8,
            seed=2026,
            eval_every_mins=0.0,
            save_every_mins=0.0,
            deadline_hours=0.25,  # 15 minutes -> triggers immediately after step 1
            clock_fn=fake_clock,
        )
        assert rep_dl["soft_stopped"] is True
        assert rep_dl["opt_steps"] == 1
        assert (out_dl / "ckpt" / "state.pt").is_file()


# =============================================================================
# Test 7: ChunkedCEWrapper Parity + Exact 2-Rank DDP Grad-Averaging Identity + Sharding
# =============================================================================
def test_chunked_ce_wrapper_and_ddp_grad_identity() -> None:
    # Part A: ChunkedCEWrapper forward + backward gradient parity (< 1e-5 vs full CE)
    for use_bias in (False, True):
        torch.manual_seed(77)
        model_full = TinyCausalLM(vocab_size=260, d_model=32, n_layers=2, n_heads=4, lm_head_bias=use_bias)
        model_wrap_base = copy.deepcopy(model_full)
        wrapper = v5.ChunkedCEWrapper(model_wrap_base, chunk_size=7)
        assert v5.unwrap_model(wrapper) is model_wrap_base

        bsz, seqlen = 3, 32
        inp = torch.randint(4, 250, (bsz, seqlen), dtype=torch.long)
        inp[:, 0] = 1
        lab = torch.full((bsz, seqlen), -100, dtype=torch.long)
        lab[0, 4:15] = inp[0, 4:15]
        lab[1, 6:29] = inp[1, 6:29]
        lab[2, 9:14] = inp[2, 9:14]
        inp[0, 17:] = 0
        inp[2, 16:] = 0

        logits_full = model_full(inp).float()
        loss_full = F.cross_entropy(
            logits_full[:, :-1, :].reshape(-1, logits_full.size(-1)),
            lab[:, 1:].reshape(-1),
            ignore_index=-100,
            reduction="mean",
        )
        loss_full.backward()

        loss_wrap, ce_sum, n_sup = wrapper(inp, lab)
        loss_wrap.backward()

        assert n_sup == int((lab[:, 1:] != -100).sum().item())
        assert abs(loss_wrap.item() - loss_full.item()) < 1e-5
        assert abs((ce_sum / n_sup) - loss_full.item()) < 1e-5
        for (name, p_ref), (_, p_w) in zip(model_full.named_parameters(), model_wrap_base.named_parameters()):
            assert p_ref.grad is not None and p_w.grad is not None
            max_diff = (p_ref.grad - p_w.grad).abs().max().item()
            assert max_diff < 1e-5, f"ChunkedCEWrapper grad mismatch on {name} (bias={use_bias}): {max_diff}"

    # Part B: Exact 2-rank DDP gradient-averaging identity with wildly uneven micro-batch n_sup!
    # Rank 0: micro-batches with 5 and 13 sup tokens (local total = 18)
    # Rank 1: micro-batches with 42 and 7 sup tokens (local total = 49)
    # Global window_n_sup = 67 -> each rank divides by denom = 67 / 2 = 33.5
    # DDP averages grads: 0.5 * (g_rank0 + g_rank1) == exact global giant-batch gradient!
    def _make_chunk(seed_id: int, seq_len: int, sup_start: int, sup_end: int) -> Dict[str, object]:
        rng = random.Random(seed_id)
        ids = [1] + [rng.randint(4, 240) for _ in range(seq_len - 1)]
        lbl = [-100] * seq_len
        for k in range(sup_start, sup_end):
            lbl[k] = ids[k]
        return {"ids": ids, "labels": lbl, "n_sup": sup_end - sup_start}

    chunks = [
        _make_chunk(101, 20, 15, 20),  # rank 0, mb 0: 5 sup tokens
        _make_chunk(102, 56, 14, 56),  # rank 1, mb 0: 42 sup tokens
        _make_chunk(103, 28, 15, 28),  # rank 0, mb 1: 13 sup tokens
        _make_chunk(104, 24, 17, 24),  # rank 1, mb 1: 7 sup tokens
    ]
    rank0_mbs = [[0], [2]]
    rank1_mbs = [[1], [3]]
    n_sup_r0 = sum(chunks[i]["n_sup"] for b in rank0_mbs for i in b)
    n_sup_r1 = sum(chunks[i]["n_sup"] for b in rank1_mbs for i in b)
    global_n_sup = n_sup_r0 + n_sup_r1
    assert n_sup_r0 == 18 and n_sup_r1 == 49 and global_n_sup == 67

    torch.manual_seed(999)
    model_giant = TinyCausalLM(vocab_size=260, d_model=32, n_layers=2, n_heads=4)
    model_r0 = copy.deepcopy(model_giant)
    model_r1 = copy.deepcopy(model_giant)
    wrap_r0 = v5.ChunkedCEWrapper(model_r0, chunk_size=9)
    wrap_r1 = v5.ChunkedCEWrapper(model_r1, chunk_size=9)

    # Reference: single giant batch with all 4 chunks together
    inp_all, lab_all, _, _ = v5.collate_right_padded(chunks, [0, 1, 2, 3], pad_id=0, device=torch.device("cpu"))
    logits_all = model_giant(inp_all).float()
    loss_giant = F.cross_entropy(
        logits_all[:, :-1, :].reshape(-1, logits_all.size(-1)),
        lab_all[:, 1:].reshape(-1),
        ignore_index=-100,
        reduction="mean",
    )
    loss_giant.backward()

    # Simulated 2-rank DDP forward/backward with exact DDP denominator = global_n_sup / world_size
    denom = v5.compute_ddp_loss_denom(global_n_sup, world_size=2)
    assert abs(denom - 33.5) < 1e-12

    ce_total = 0.0
    for wrap, mbs in ((wrap_r0, rank0_mbs), (wrap_r1, rank1_mbs)):
        for b in mbs:
            inp, lab, _, _ = v5.collate_right_padded(chunks, b, pad_id=0, device=torch.device("cpu"))
            mb_loss, mb_ce, _ = wrap(inp, lab, denom=denom)
            mb_loss.backward()
            ce_total += mb_ce

    assert abs((ce_total / global_n_sup) - loss_giant.item()) < 1e-5
    for (name, p_ref), (_, p0), (_, p1) in zip(
        model_giant.named_parameters(), model_r0.named_parameters(), model_r1.named_parameters()
    ):
        assert p_ref.grad is not None and p0.grad is not None and p1.grad is not None
        ddp_avg_grad = 0.5 * (p0.grad + p1.grad)
        max_diff = (p_ref.grad - ddp_avg_grad).abs().max().item()
        assert max_diff < 1e-5, f"2-rank DDP grad-averaging mismatch on {name}: max_diff={max_diff}"

    # Part C: Batch sharding truncates uneven counts cleanly so every rank runs identical step count
    raw_batches = [[0], [1], [2], [3], [4], [5], [6]]  # 7 batches across 2 ranks -> truncate to 6 (3 each)
    trunc0, r0_b = v5.shard_batches_for_rank(raw_batches, rank=0, world_size=2)
    trunc1, r1_b = v5.shard_batches_for_rank(raw_batches, rank=1, world_size=2)
    assert trunc0 == trunc1 and len(trunc0) == 6
    assert r0_b == [[0], [2], [4]] and r1_b == [[1], [3], [5]]
    assert len(r0_b) == len(r1_b) == 3

    # Part D: ChunkedCEWrapper inside run_training_loop produces identical weights to unwrapped model
    tok = MockTekkenTokenizer(bos_token_id=1, eos_token_id=2, pad_token_id=0)
    tr_chunks = _build_synthetic_chunks(tok, n_samples=8, seed_offset=200)
    va_chunks = _build_synthetic_chunks(tok, n_samples=2, seed_offset=600)
    prof = v5.build_named_profile("cpu")
    prof.tok_budget = 256
    prof.grad_accum = 2
    prof.ce_chunk_size = 16
    prof.lr = 1e-3

    torch.manual_seed(321)
    base_m = TinyCausalLM(vocab_size=260, d_model=32, n_layers=2, n_heads=4)
    m_raw = copy.deepcopy(base_m)
    m_wrapped = v5.ChunkedCEWrapper(copy.deepcopy(base_m), chunk_size=prof.ce_chunk_size)
    with tempfile.TemporaryDirectory() as tmpdir:
        opt_raw = torch.optim.AdamW(m_raw.parameters(), lr=prof.lr)
        opt_wrp = torch.optim.AdamW(m_wrapped.parameters(), lr=prof.lr)
        rep_raw = v5.run_training_loop(
            m_raw, tr_chunks, va_chunks, opt_raw, None, None, prof,
            Path(tmpdir) / "raw", pad_id=0, device=torch.device("cpu"),
            epochs=1, pool_size=8, seed=77, eval_every_mins=0.0, save_every_mins=0.0, deadline_hours=0.0,
        )
        rep_wrp = v5.run_training_loop(
            m_wrapped, tr_chunks, va_chunks, opt_wrp, None, None, prof,
            Path(tmpdir) / "wrp", pad_id=0, device=torch.device("cpu"),
            epochs=1, pool_size=8, seed=77, eval_every_mins=0.0, save_every_mins=0.0, deadline_hours=0.0,
        )
        assert rep_raw["opt_steps"] == rep_wrp["opt_steps"]
        assert abs(rep_raw["last_val_loss"] - rep_wrp["last_val_loss"]) < 1e-5
        for (name, p_a), (_, p_b) in zip(m_raw.named_parameters(), v5.unwrap_model(m_wrapped).named_parameters()):
            assert (p_a - p_b).abs().max().item() < 1e-6, f"Wrapper loop drift on {name}"


def main() -> None:
    tests = [
        test_gpu_profiles,
        test_exact_span_masking,
        test_sliding_windows_bos_and_no_double_count,
        test_checkpointed_chunked_ce_matches_full,
        test_exact_token_weighted_grad_accum,
        test_atomic_checkpoint_and_exact_resume,
        test_chunked_ce_wrapper_and_ddp_grad_identity,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print(f"ALL {len(tests)} TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
