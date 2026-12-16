"""M2X-R1 (Phase R0.1) — Native Action Decoder + Pointer Network + Action Chunking.

Replaces slow autoregressive text generation for routine Minecraft actions with a
single-pass structured decoder attached to Ministral-3-3B's hidden state:

  1. ActionMode + Verb + Item + Quantity + Direction + Duration heads (conditioned on verb)
  2. PointerNetwork : attention-based selection directly over observed entities,
     blocks, inventory slots, players, containers, or memory cards (eliminates
     hallucinated coordinates, player names, and item IDs; includes special slots
     NONE / UNKNOWN / NOT_VISIBLE / NEED_OBSERVATION).
  3. ActionChunkDecoder : lightweight 2-layer Transformer decoder generating an
     interruptible horizon of K=1..4 coordinated future actions in one pass.
  4. Direct DSL serializer (`structured_action_to_dsl`) compatible with M2X DSL++.
  5. Pure-Python / optional-NumPy lightweight inference runtime for CPU / 4 GB GPU rigs.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

OUTPUT_MODES = ("ACTION", "CHAT", "PLAN", "WAIT")
SPECIAL_POINTER_TARGETS = ("NONE", "UNKNOWN", "NOT_VISIBLE", "NEED_OBSERVATION")

# Core M2X DSL++ verbs (aligned with executor.js & sim/)
DSL_VERBS = (
    "none",
    "mine",
    "craft",
    "smelt",
    "place",
    "eat",
    "equip",
    "attack",
    "flee",
    "move",
    "follow",
    "goto",
    "explore",
    "store",
    "take",
    "give",
    "drop",
    "sleep",
    "use",
    "build",
    "look",
    "wait",
    "halt",
    "scan",
)

# Compact common Minecraft item catalog (extensible from surgery/dsl_tokens_v3.json)
DEFAULT_ITEMS = (
    "none",
    "oak_log",
    "birch_log",
    "spruce_log",
    "oak_planks",
    "stick",
    "crafting_table",
    "furnace",
    "chest",
    "torch",
    "cobblestone",
    "stone",
    "coal",
    "raw_iron",
    "iron_ingot",
    "raw_gold",
    "gold_ingot",
    "diamond",
    "wooden_pickaxe",
    "stone_pickaxe",
    "iron_pickaxe",
    "diamond_pickaxe",
    "wooden_axe",
    "stone_axe",
    "iron_axe",
    "wooden_sword",
    "stone_sword",
    "iron_sword",
    "shield",
    "bread",
    "cooked_beef",
    "cooked_porkchop",
    "apple",
    "bed",
    "bucket",
    "water_bucket",
    "dirt",
    "sand",
    "glass",
)

DIRECTIONS = ("none", "north", "south", "east", "west", "up", "down", "forward", "back")

try:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore
    HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    HAS_TORCH = False


@dataclass
class PointerCandidate:
    """One candidate element visible in the current observation."""
    kind: str          # entity | block | inventory | player | container | memory
    name: str          # e.g. "ZeiK_0", "crafting_table", "oak_log"
    x: Optional[float] = None
    y: Optional[float] = None
    z: Optional[float] = None
    count: int = 1
    embedding: Optional[List[float]] = None


@dataclass
class StructuredAction:
    mode: str
    verb: str
    item: str = "none"
    quantity: int = 1
    direction: str = "none"
    pointer_target: str = "NONE"
    pointer_index: int = -1
    confidence: float = 1.0
    stop_chunk: bool = False

    def to_dsl(self) -> str:
        """Convert structured prediction directly into executable M2X DSL++."""
        if self.mode == "WAIT" or self.verb in ("none", "wait"):
            return "wait"
        if self.mode == "CHAT":
            return ""
        v = self.verb
        if v == "craft" and self.item != "none":
            return f"craft {self.item} {max(1, self.quantity)}"
        if v == "mine" and self.item != "none":
            return f"mine {self.item} {max(1, self.quantity)}"
        if v == "smelt" and self.item != "none":
            return f"smelt {self.item} {max(1, self.quantity)}"
        if v == "store":
            return f"store filter={self.item}" if self.item != "none" else "store"
        if v == "give" and self.pointer_target not in SPECIAL_POINTER_TARGETS:
            item_part = f" {self.item} {max(1, self.quantity)}" if self.item != "none" else ""
            return f"give {self.pointer_target}{item_part}"
        if v in ("follow", "attack", "use", "goto") and self.pointer_target not in SPECIAL_POINTER_TARGETS:
            return f"{v} {self.pointer_target}"
        if v in ("eat", "sleep", "flee", "explore", "halt", "scan"):
            return v
        if v == "move" and self.direction != "none":
            return f"move {self.direction}"
        if self.item != "none":
            return f"{v} {self.item}"
        return v

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["dsl"] = self.to_dsl()
        return d


def encode_candidate_features(cand: PointerCandidate, feat_dim: int = 32) -> List[float]:
    """Deterministic compact feature vector for a pointer candidate (usable without LLM)."""
    kinds = ("entity", "block", "inventory", "player", "container", "memory")
    vec = [0.0] * feat_dim
    if cand.kind in kinds:
        vec[kinds.index(cand.kind)] = 1.0
    # Normalized relative coords & count
    vec[6] = math.tanh((cand.x or 0.0) / 32.0)
    vec[7] = math.tanh((cand.y or 0.0) / 32.0)
    vec[8] = math.tanh((cand.z or 0.0) / 32.0)
    vec[9] = math.log1p(max(0, cand.count)) / 5.0
    # Stable character hash projection into remaining dims
    for i, ch in enumerate(cand.name[:32]):
        slot = 10 + ((ord(ch) * 31 + i * 17) % (feat_dim - 10))
        vec[slot] += 0.25
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


if HAS_TORCH:

    class PointerNetworkR1(nn.Module):
        """Attention pointer selecting directly among observed candidates + 4 special tokens."""

        def __init__(self, hidden_dim: int = 3072, cand_dim: int = 32, proj_dim: int = 256):
            super().__init__()
            self.proj_dim = proj_dim
            self.q_proj = nn.Linear(hidden_dim, proj_dim)
            self.k_proj = nn.Linear(cand_dim, proj_dim)
            # 4 special learned keys: NONE, UNKNOWN, NOT_VISIBLE, NEED_OBSERVATION
            self.special_keys = nn.Parameter(torch.randn(len(SPECIAL_POINTER_TARGETS), proj_dim) * 0.02)

        def forward(
            self,
            hidden: "torch.Tensor",
            cand_feats: "torch.Tensor",
            cand_mask: Optional["torch.Tensor"] = None,
        ) -> "torch.Tensor":
            """
            Args:
                hidden:     [B, H]
                cand_feats: [B, N, cand_dim]
                cand_mask:  [B, N] bool (True = valid candidate)
            Returns:
                logits:     [B, 4 + N]  (indices 0..3 = SPECIAL_POINTER_TARGETS, 4..4+N-1 = candidates)
            """
            bsz = hidden.shape[0]
            q = self.q_proj(hidden).unsqueeze(1)  # [B, 1, P]
            k_cand = self.k_proj(cand_feats)      # [B, N, P]
            k_spec = self.special_keys.unsqueeze(0).expand(bsz, -1, -1)  # [B, 4, P]
            keys = torch.cat([k_spec, k_cand], dim=1)  # [B, 4+N, P]

            scores = torch.bmm(q, keys.transpose(1, 2)).squeeze(1) / math.sqrt(self.proj_dim)
            if cand_mask is not None:
                spec_mask = torch.ones((bsz, len(SPECIAL_POINTER_TARGETS)), dtype=torch.bool, device=hidden.device)
                full_mask = torch.cat([spec_mask, cand_mask], dim=1)
                scores = scores.masked_fill(~full_mask, -1e4)
            return scores


    class NativeActionChunkDecoderR1(nn.Module):
        """Single-pass Action Decoder + Pointer Network + Action Chunking (horizon 1..4).

        Produces K coordinated structured actions from one backbone hidden state,
        conditioning argument heads on the predicted verb embedding.
        """

        def __init__(
            self,
            hidden_dim: int = 3072,
            decoder_dim: int = 512,
            num_layers: int = 2,
            num_heads: int = 8,
            horizon: int = 4,
            num_verbs: int = len(DSL_VERBS),
            num_items: int = len(DEFAULT_ITEMS),
            max_quantity: int = 64,
            num_directions: int = len(DIRECTIONS),
            cand_dim: int = 32,
        ):
            super().__init__()
            self.hidden_dim = hidden_dim
            self.decoder_dim = decoder_dim
            self.horizon = horizon
            self.num_verbs = num_verbs
            self.num_items = num_items
            self.max_quantity = max_quantity

            self.mode_head = nn.Linear(hidden_dim, len(OUTPUT_MODES))
            self.in_proj = nn.Linear(hidden_dim, decoder_dim)
            self.action_queries = nn.Parameter(torch.randn(1, horizon, decoder_dim) * 0.02)

            layer = nn.TransformerDecoderLayer(
                d_model=decoder_dim,
                nhead=num_heads,
                dim_feedforward=decoder_dim * 4,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.chunk_decoder = nn.TransformerDecoder(layer, num_layers=num_layers)

            # Verb head + verb conditioning embedding for dependent arguments
            self.verb_head = nn.Linear(decoder_dim, num_verbs)
            self.verb_embed = nn.Embedding(num_verbs, decoder_dim)

            self.item_head = nn.Linear(decoder_dim, num_items)
            self.quantity_head = nn.Linear(decoder_dim, max_quantity + 1)
            self.direction_head = nn.Linear(decoder_dim, num_directions)
            self.stop_head = nn.Linear(decoder_dim, 1)
            self.conf_head = nn.Linear(decoder_dim, 1)

            self.pointer = PointerNetworkR1(hidden_dim=decoder_dim, cand_dim=cand_dim, proj_dim=256)

        def param_count(self) -> int:
            return sum(p.numel() for p in self.parameters())

        def forward(
            self,
            hidden: "torch.Tensor",
            cand_feats: Optional["torch.Tensor"] = None,
            cand_mask: Optional["torch.Tensor"] = None,
            teacher_verbs: Optional["torch.Tensor"] = None,
        ) -> Dict[str, "torch.Tensor"]:
            """
            Args:
                hidden:        [B, hidden_dim]
                cand_feats:    optional [B, N, cand_dim]
                cand_mask:     optional [B, N] bool
                teacher_verbs: optional [B, horizon] long (teacher forcing for argument heads)
            """
            bsz = hidden.shape[0]
            mode_logits = self.mode_head(hidden)  # [B, 4]

            mem = self.in_proj(hidden).unsqueeze(1)  # [B, 1, D]
            tgt = self.action_queries.expand(bsz, -1, -1)  # [B, K, D]
            decoded = self.chunk_decoder(tgt, mem)  # [B, K, D]

            verb_logits = self.verb_head(decoded)  # [B, K, V]
            if teacher_verbs is not None:
                v_ids = teacher_verbs.clamp(0, self.num_verbs - 1)
            else:
                v_ids = verb_logits.argmax(dim=-1)
            cond = decoded + self.verb_embed(v_ids)  # verb-conditioned representation

            out: Dict[str, "torch.Tensor"] = {
                "mode_logits": mode_logits,
                "verb_logits": verb_logits,
                "item_logits": self.item_head(cond),
                "quantity_logits": self.quantity_head(cond),
                "direction_logits": self.direction_head(cond),
                "stop_logits": self.stop_head(cond).squeeze(-1),
                "conf_logits": self.conf_head(cond).squeeze(-1),
            }

            if cand_feats is not None:
                ptr_list = []
                for step in range(self.horizon):
                    ptr_list.append(self.pointer(cond[:, step, :], cand_feats, cand_mask))
                out["pointer_logits"] = torch.stack(ptr_list, dim=1)  # [B, K, 4+N]

            return out

        def compute_loss(
            self,
            hidden: "torch.Tensor",
            targets: Dict[str, "torch.Tensor"],
            cand_feats: Optional["torch.Tensor"] = None,
            cand_mask: Optional["torch.Tensor"] = None,
        ) -> Tuple["torch.Tensor", Dict[str, float]]:
            out = self.forward(
                hidden,
                cand_feats=cand_feats,
                cand_mask=cand_mask,
                teacher_verbs=targets.get("verb"),
            )
            total = hidden.new_tensor(0.0)
            metrics: Dict[str, float] = {}

            if "mode" in targets:
                lm = F.cross_entropy(out["mode_logits"], targets["mode"])
                total = total + lm
                metrics["loss_mode"] = float(lm.detach().item())

            for key, logit_key, weight in (
                ("verb", "verb_logits", 1.0),
                ("item", "item_logits", 0.8),
                ("quantity", "quantity_logits", 0.5),
                ("direction", "direction_logits", 0.3),
            ):
                if key in targets:
                    logits = out[logit_key].reshape(-1, out[logit_key].shape[-1])
                    tgt = targets[key].reshape(-1)
                    lk = F.cross_entropy(logits, tgt, ignore_index=-100)
                    total = total + weight * lk
                    metrics[f"loss_{key}"] = float(lk.detach().item())

            if "pointer" in targets and "pointer_logits" in out:
                pl = out["pointer_logits"].reshape(-1, out["pointer_logits"].shape[-1])
                pt = targets["pointer"].reshape(-1)
                lp = F.cross_entropy(pl, pt, ignore_index=-100)
                total = total + 0.8 * lp
                metrics["loss_pointer"] = float(lp.detach().item())

            if "stop" in targets:
                ls = F.binary_cross_entropy_with_logits(out["stop_logits"], targets["stop"].float())
                total = total + 0.3 * ls
                metrics["loss_stop"] = float(ls.detach().item())

            metrics["loss_total"] = float(total.detach().item())
            return total, metrics

        @torch.no_grad()
        def decode_actions(
            self,
            hidden: "torch.Tensor",
            candidates: Optional[Sequence[PointerCandidate]] = None,
            verbs: Sequence[str] = DSL_VERBS,
            items: Sequence[str] = DEFAULT_ITEMS,
            directions: Sequence[str] = DIRECTIONS,
        ) -> List[StructuredAction]:
            """Decode a single hidden state [1, H] into an interruptible chunk of StructuredActions."""
            if hidden.ndim == 1:
                hidden = hidden.unsqueeze(0)
            cand_feats = None
            cand_mask = None
            if candidates:
                feats = [
                    c.embedding if c.embedding is not None else encode_candidate_features(c)
                    for c in candidates
                ]
                cand_feats = torch.tensor([feats], dtype=hidden.dtype, device=hidden.device)
                cand_mask = torch.ones((1, len(candidates)), dtype=torch.bool, device=hidden.device)

            out = self.forward(hidden, cand_feats=cand_feats, cand_mask=cand_mask)
            mode = OUTPUT_MODES[int(out["mode_logits"][0].argmax().item())]
            actions: List[StructuredAction] = []
            for k in range(self.horizon):
                v_idx = int(out["verb_logits"][0, k].argmax().item())
                i_idx = int(out["item_logits"][0, k].argmax().item())
                q_val = int(out["quantity_logits"][0, k].argmax().item())
                d_idx = int(out["direction_logits"][0, k].argmax().item())
                conf = float(torch.sigmoid(out["conf_logits"][0, k]).item())
                stop = bool(torch.sigmoid(out["stop_logits"][0, k]).item() >= 0.5)

                ptr_target = "NONE"
                ptr_idx = -1
                if "pointer_logits" in out and candidates:
                    p_raw = int(out["pointer_logits"][0, k].argmax().item())
                    if p_raw < len(SPECIAL_POINTER_TARGETS):
                        ptr_target = SPECIAL_POINTER_TARGETS[p_raw]
                    else:
                        ptr_idx = p_raw - len(SPECIAL_POINTER_TARGETS)
                        ptr_target = candidates[ptr_idx].name

                act = StructuredAction(
                    mode=mode,
                    verb=verbs[v_idx] if v_idx < len(verbs) else "wait",
                    item=items[i_idx] if i_idx < len(items) else "none",
                    quantity=max(1, q_val),
                    direction=directions[d_idx] if d_idx < len(directions) else "none",
                    pointer_target=ptr_target,
                    pointer_index=ptr_idx,
                    confidence=round(conf, 4),
                    stop_chunk=stop,
                )
                actions.append(act)
                if stop or mode in ("CHAT", "WAIT"):
                    break
            return actions
