"""M2X-LUMEN Multi-Token Prediction (MTP-4) & Speculative Verification (Squad S1).

Implements:
- `MTP4Head`: parallel multi-token prediction heads predicting `t+2, t+3, t+4`
  from final hidden states via lightweight residual projection blocks and optional
  tied/shared `lm_head`.
- `compute_mtp_loss`: properly shifted & `ignore_index=-100`-masked weighted
  cross-entropy loss across MTP horizons (default weights `(0.3, 0.2, 0.1)`).
- `speculative_verify_draft`: lossless greedy speculative decoding verification
  tracking exact acceptance rate and `tokens_per_forward` speedup.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from lumen.arch_state_slots import RMSNorm


class _MTPResidualBlock(nn.Module):
    """Lightweight pre-norm SwiGLU/SiLU residual projection block for one MTP horizon."""

    def __init__(
        self,
        d_model: int,
        hidden_dim: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim) if hidden_dim is not None else self.d_model
        self.norm = RMSNorm(self.d_model)
        self.fc1 = nn.Linear(self.d_model, self.hidden_dim, bias=False)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(self.hidden_dim, self.d_model, bias=False)
        self.dropout = nn.Dropout(float(dropout))
        self.out_norm = RMSNorm(self.d_model)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = self.fc2(self.dropout(self.act(self.fc1(self.norm(hidden_states)))))
        return self.out_norm(hidden_states + residual)


class MTP4Head(nn.Module):
    """Parallel Multi-Token Prediction head predicting `t+2, ..., t+(1+num_extra_heads)`.

    Paired with the backbone's base `lm_head` (which predicts `t+1`), `num_extra_heads=3`
    yields full 4-token-ahead MTP-4 decoding (`t+1, t+2, t+3, t+4`).
    """

    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        num_extra_heads: int = 3,
        *,
        tied_lm_head: nn.Module | None = None,
        share_output_head: bool = True,
        hidden_mult: float = 1.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if num_extra_heads < 1:
            raise ValueError(f"num_extra_heads must be >= 1, got {num_extra_heads}")
        self.d_model = int(d_model)
        self.vocab_size = int(vocab_size)
        self.num_extra_heads = int(num_extra_heads)
        self.share_output_head = bool(share_output_head)

        hidden_dim = max(16, int(round(self.d_model * float(hidden_mult))))
        self.blocks = nn.ModuleList(
            [
                _MTPResidualBlock(self.d_model, hidden_dim=hidden_dim, dropout=dropout)
                for _ in range(self.num_extra_heads)
            ]
        )

        # Avoid registering the external backbone lm_head as a duplicate submodule when
        # tied dynamically; store a dedicated output head only when not externally tied.
        self._external_tied = tied_lm_head is not None
        self._tied_lm_head_ref: list[nn.Module] = [tied_lm_head] if tied_lm_head is not None else []
        if tied_lm_head is None:
            if self.share_output_head:
                self.shared_lm_head: nn.Linear | None = nn.Linear(
                    self.d_model, self.vocab_size, bias=False
                )
                self.separate_lm_heads: nn.ModuleList | None = None
            else:
                self.shared_lm_head = None
                self.separate_lm_heads = nn.ModuleList(
                    [
                        nn.Linear(self.d_model, self.vocab_size, bias=False)
                        for _ in range(self.num_extra_heads)
                    ]
                )
        else:
            self.shared_lm_head = None
            self.separate_lm_heads = None

    def _project_vocab(
        self,
        h_k: torch.Tensor,
        head_idx: int,
        lm_head: nn.Module | None = None,
    ) -> torch.Tensor:
        if lm_head is not None:
            return lm_head(h_k)
        if self._tied_lm_head_ref:
            return self._tied_lm_head_ref[0](h_k)
        if self.shared_lm_head is not None:
            return self.shared_lm_head(h_k)
        assert self.separate_lm_heads is not None
        return self.separate_lm_heads[head_idx](h_k)

    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_head: nn.Module | None = None,
    ) -> list[torch.Tensor]:
        """Return list of `num_extra_heads` logit tensors, each `[B, T, vocab_size]`."""
        outputs: list[torch.Tensor] = []
        for idx, block in enumerate(self.blocks):
            h_k = block(hidden_states)
            outputs.append(self._project_vocab(h_k, idx, lm_head=lm_head))
        return outputs

    def compute_loss_sequential(
        self,
        hidden_states: torch.Tensor,
        target_ids: torch.Tensor,
        weights: Sequence[float] = (0.3, 0.2, 0.1),
        *,
        lm_head: nn.Module | None = None,
        ignore_index: int = -100,
    ) -> torch.Tensor:
        """Compute weighted shifted MTP CE loss sequentially, freeing each `[B, T, V]` immediately."""
        if len(weights) < self.num_extra_heads:
            raise ValueError(
                f"Expected at least {self.num_extra_heads} MTP loss weights, got {len(weights)}"
            )

        seq_len = int(target_ids.shape[1])
        total_loss: torch.Tensor | None = None

        for idx, block in enumerate(self.blocks):
            w_k = float(weights[idx])
            if w_k == 0.0:
                continue
            shift = idx + 2
            h_k = block(hidden_states)
            if seq_len <= shift:
                head_loss = h_k.sum() * 0.0
            else:
                shifted_targets = target_ids[:, shift:].contiguous()
                if (shifted_targets != ignore_index).any():
                    shifted_h = h_k[:, :-shift, :]
                    shifted_logits = self._project_vocab(shifted_h, idx, lm_head=lm_head)
                    vocab_size = shifted_logits.shape[-1]
                    head_loss = F.cross_entropy(
                        shifted_logits.reshape(-1, vocab_size),
                        shifted_targets.reshape(-1),
                        ignore_index=ignore_index,
                    )
                    del shifted_logits
                else:
                    head_loss = h_k.sum() * 0.0
            del h_k

            weighted = head_loss * w_k
            total_loss = weighted if total_loss is None else (total_loss + weighted)

        if total_loss is None:
            return hidden_states.sum() * 0.0
        return total_loss

    @torch.no_grad()
    def predict_draft_tokens(
        self,
        hidden_states: torch.Tensor,
        *,
        base_logits: torch.Tensor | None = None,
        lm_head: nn.Module | None = None,
    ) -> torch.Tensor:
        """Greedy draft token IDs `[B, K]` from the final sequence position.

        If `base_logits` (`[B, T, V]`) is provided, returns `[t+1, t+2, t+3, t+4]` (`K = 1 + num_extra_heads`);
        otherwise returns `[t+2, ..., t+(1+num_extra_heads)]`.
        """
        last_h = hidden_states[:, -1:, :]
        mtp_logits = self.forward(last_h, lm_head=lm_head)
        drafts: list[torch.Tensor] = []
        if base_logits is not None:
            drafts.append(base_logits[:, -1, :].argmax(dim=-1))
        for logits_k in mtp_logits:
            drafts.append(logits_k[:, -1, :].argmax(dim=-1))
        return torch.stack(drafts, dim=-1)


def compute_mtp_loss(
    mtp_logits: Sequence[torch.Tensor],
    target_ids: torch.Tensor,
    weights: Sequence[float] = (0.3, 0.2, 0.1),
    *,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute weighted shifted cross-entropy loss for MTP heads `t+2, t+3, t+4, ...`.

    Head `k` (`0`-indexed) predicts token at `t + (k + 2)`:
      `logits_k[:, :-(k + 2), :]` vs `target_ids[:, (k + 2):]`.
    Properly masks `ignore_index` and remains finite (`0.0`) when a shifted slice has
    no valid tokens (rather than returning `NaN`).
    """
    if len(mtp_logits) == 0:
        return torch.zeros((), device=target_ids.device, dtype=torch.float32)
    if len(weights) < len(mtp_logits):
        raise ValueError(
            f"Expected at least {len(mtp_logits)} MTP loss weights, got {len(weights)}"
        )

    total_loss: torch.Tensor | None = None
    seq_len = target_ids.shape[1]

    for k, logits_k in enumerate(mtp_logits):
        shift = k + 2
        w_k = float(weights[k])
        if w_k == 0.0:
            continue

        if seq_len <= shift:
            head_loss = logits_k.sum() * 0.0
        else:
            shifted_logits = logits_k[:, :-shift, :].contiguous()
            shifted_targets = target_ids[:, shift:].contiguous()
            if (shifted_targets != ignore_index).any():
                vocab_size = shifted_logits.shape[-1]
                head_loss = F.cross_entropy(
                    shifted_logits.view(-1, vocab_size),
                    shifted_targets.view(-1),
                    ignore_index=ignore_index,
                )
            else:
                head_loss = shifted_logits.sum() * 0.0

        weighted = head_loss * w_k
        total_loss = weighted if total_loss is None else (total_loss + weighted)

    if total_loss is None:
        ref = mtp_logits[0]
        return ref.sum() * 0.0
    return total_loss


@torch.no_grad()
def speculative_verify_draft(
    target_logits_fn: Callable[[torch.Tensor], torch.Tensor],
    draft_tokens: torch.Tensor | Sequence[int],
    prefix_ids: torch.Tensor | Sequence[int] | None = None,
    *,
    eos_token_id: int | None = None,
    return_bonus_token: bool = True,
) -> dict[str, Any]:
    """Lossless greedy speculative verification of `K` draft tokens in 1 target pass.

    Args:
        target_logits_fn: callable mapping token ids `[1, N]` -> logits `[1, N, V]`
            (or `[1, K, V]` / `[1, K+1, V]` when `prefix_ids is None`).
        draft_tokens: sequence or 1D/2D tensor of `K` drafted next-token IDs.
        prefix_ids: optional context prefix `[1, L]` (`L >= 1`). When provided,
            calls `target_logits_fn(concat([prefix_ids, draft_tokens]))` once and
            verifies `draft_tokens[i]` against `logits[0, L + i - 1]` plus an
            optional bonus token from `logits[0, L + K - 1]` if all drafts match.
        eos_token_id: optional EOS token ID halting emission early.
        return_bonus_token: if True and all `K` drafts are accepted (and a bonus
            logit position exists), emits the exact `(K + 1)`-th bonus token.

    Returns:
        Dict with `accepted_tokens`, `emitted_tokens`, `accepted_count`,
        `draft_count`, `acceptance_rate`, `target_forward_calls`,
        `tokens_per_forward`, `all_accepted`, and `rejection_index`.
    """
    if isinstance(draft_tokens, torch.Tensor):
        draft_t = draft_tokens.detach().to(torch.long)
        if draft_t.ndim == 2:
            if draft_t.shape[0] != 1:
                raise ValueError(
                    f"speculative_verify_draft supports batch size 1, got {tuple(draft_t.shape)}"
                )
            draft_t = draft_t[0]
        elif draft_t.ndim != 1:
            raise ValueError(f"draft_tokens must be 1D or [1, K], got {tuple(draft_t.shape)}")
    else:
        draft_t = torch.tensor(list(draft_tokens), dtype=torch.long)

    draft_list = [int(t) for t in draft_t.tolist()]
    k_draft = len(draft_list)
    if k_draft == 0:
        return {
            "accepted_tokens": [],
            "emitted_tokens": [],
            "accepted_count": 0,
            "draft_count": 0,
            "acceptance_rate": 0.0,
            "target_forward_calls": 0,
            "tokens_per_forward": 0.0,
            "all_accepted": True,
            "rejection_index": None,
        }

    if prefix_ids is not None:
        if isinstance(prefix_ids, torch.Tensor):
            prefix_t = prefix_ids.detach().to(torch.long)
            if prefix_t.ndim == 1:
                prefix_t = prefix_t.unsqueeze(0)
            elif prefix_t.ndim != 2 or prefix_t.shape[0] != 1:
                raise ValueError(
                    f"prefix_ids must be 1D or [1, L], got {tuple(prefix_t.shape)}"
                )
        else:
            prefix_t = torch.tensor([list(prefix_ids)], dtype=torch.long)
        prefix_len = int(prefix_t.shape[1])
        if prefix_len < 1:
            raise ValueError("prefix_ids must contain at least 1 token when provided")
        verify_input = torch.cat(
            [prefix_t, draft_t.to(prefix_t.device).unsqueeze(0)], dim=1
        )
        logits = target_logits_fn(verify_input)
        if logits.ndim == 2:
            logits = logits.unsqueeze(0)
        # Position L - 1 predicts draft[0], ..., L + K - 2 predicts draft[K - 1],
        # position L + K - 1 predicts the bonus token.
        pred_offset = prefix_len - 1
        has_bonus = logits.shape[1] >= prefix_len + k_draft
        bonus_pos = prefix_len + k_draft - 1
    else:
        verify_input = draft_t.unsqueeze(0)
        logits = target_logits_fn(verify_input)
        if logits.ndim == 2:
            logits = logits.unsqueeze(0)
        if logits.shape[1] < k_draft:
            raise ValueError(
                f"target_logits_fn returned length {logits.shape[1]} < draft_count {k_draft}"
            )
        pred_offset = 0
        has_bonus = logits.shape[1] > k_draft
        bonus_pos = k_draft

    accepted: list[int] = []
    emitted: list[int] = []
    rejection_index: int | None = None
    stopped_on_eos = False

    for i in range(k_draft):
        target_tok = int(logits[0, pred_offset + i, :].argmax(dim=-1).item())
        if target_tok == draft_list[i]:
            accepted.append(target_tok)
            emitted.append(target_tok)
            if eos_token_id is not None and target_tok == eos_token_id:
                stopped_on_eos = True
                break
        else:
            rejection_index = i
            emitted.append(target_tok)
            break

    all_accepted = (rejection_index is None) and (len(accepted) == k_draft)
    if all_accepted and return_bonus_token and has_bonus and not stopped_on_eos:
        bonus_tok = int(logits[0, bonus_pos, :].argmax(dim=-1).item())
        emitted.append(bonus_tok)

    return {
        "accepted_tokens": accepted,
        "emitted_tokens": emitted,
        "accepted_count": len(accepted),
        "draft_count": k_draft,
        "acceptance_rate": len(accepted) / float(k_draft),
        "target_forward_calls": 1,
        "tokens_per_forward": float(len(emitted)),
        "all_accepted": all_accepted,
        "rejection_index": rejection_index,
    }


__all__ = [
    "MTP4Head",
    "compute_mtp_loss",
    "speculative_verify_draft",
]
