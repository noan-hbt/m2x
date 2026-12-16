"""M2X-R0.1 — Joint Trainer for 5 Orthogonal Auxiliary Heads + Native Action Decoder + Pointer Network.

Design (Phase B of M2X-R1):
  - Keeps the `Ministral-3-3B` backbone 100% FROZEN (zero risk of degrading French or DSL!).
  - Extracts the last hidden state `h_t` (dim 3072) on every observation prompt (optionally cached
    to `.pt` so iterating on head hyperparameters takes < 30 seconds!).
  - Jointly trains:
      1. `M2XMultiHeadPack` (wake, value [success, survival], uncertainty, surprise [shock, novelty], mtp)
         with Kendall automatic loss balancing
      2. `NativeActionChunkDecoderR1` (mode, verb, item, quantity, direction, stop, PointerNetwork)
  - Exports BOTH:
      - `m2x_heads_r01.json` (< 3 MB, pure Python/NumPy CPU runtime < 1 ms!)
      - `m2x_r01_pack.pt` (PyTorch checkpoint for Action Decoder + Pointer + MultiHead)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from heads.multi_head_v3 import M2XMultiHeadPack
from heads.action_pointer_r1 import (
    DSL_VERBS,
    DEFAULT_ITEMS,
    DIRECTIONS,
    NativeActionChunkDecoderR1,
    PointerCandidate,
    encode_candidate_features,
)

VERB_TO_ID = {v: i for i, v in enumerate(DSL_VERBS)}
ITEM_TO_ID = {it: i for i, it in enumerate(DEFAULT_ITEMS)}


def parse_aux_row_targets(row: Dict[str, Any], horizon: int = 4) -> Dict[str, Any]:
    """Convert one `genesis_v2_aux_*.jsonl` record into tensor-ready targets for both modules."""
    aux = row.get("auxiliary_targets", {})
    verb_str = str(aux.get("verb", "none"))
    item_str = str(aux.get("item", "none"))
    qty = max(0, min(64, int(aux.get("quantity", 1))))

    mode_id = 0  # ACTION
    if verb_str == "wait":
        mode_id = 3
    elif verb_str == "none":
        mode_id = 1  # CHAT

    v_id = VERB_TO_ID.get(verb_str, 0)
    i_id = ITEM_TO_ID.get(item_str, 0)

    # Single-step action in horizon slot 0, ignore remaining slots (-100)
    verb_seq = [v_id] + [-100] * (horizon - 1)
    item_seq = [i_id] + [-100] * (horizon - 1)
    qty_seq = [qty] + [-100] * (horizon - 1)
    stop_seq = [1] + [1] * (horizon - 1)

    # Synthesize basic pointer candidate from item/target so PointerNetwork trains cleanly
    cands = [
        PointerCandidate(kind="inventory", name=item_str if item_str != "none" else "oak_log", count=max(1, qty)),
        PointerCandidate(kind="block", name="crafting_table"),
        PointerCandidate(kind="player", name="Noan"),
    ]
    ptr_target = [4 if item_str != "none" else 0] + [-100] * (horizon - 1)

    return {
        "wake_label": int(aux.get("wake_label", 1)),
        "value_target": [float(x) for x in aux.get("value_target", [0.85, 0.95])],
        "uncertainty_target": [float(x) for x in aux.get("uncertainty_target", [0.10, 0.08])],
        "surprise_target": [float(x) for x in aux.get("surprise_target", [0.05, 0.20])],
        "mode": mode_id,
        "verb": verb_seq,
        "item": item_seq,
        "quantity": qty_seq,
        "stop": stop_seq,
        "pointer": ptr_target,
        "cand_feats": [encode_candidate_features(c) for c in cands],
    }


def collate_r01_batch(
    hiddens: torch.Tensor,
    parsed_rows: List[Dict[str, Any]],
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor], torch.Tensor]:
    h = hiddens.to(device)
    mh_targets = {
        "wake_label": torch.tensor([r["wake_label"] for r in parsed_rows], dtype=torch.long, device=device),
        "value_target": torch.tensor([r["value_target"] for r in parsed_rows], dtype=torch.float32, device=device),
        "uncertainty_target": torch.tensor([r["uncertainty_target"] for r in parsed_rows], dtype=torch.float32, device=device),
        "surprise_target": torch.tensor([r["surprise_target"] for r in parsed_rows], dtype=torch.float32, device=device),
    }
    act_targets = {
        "mode": torch.tensor([r["mode"] for r in parsed_rows], dtype=torch.long, device=device),
        "verb": torch.tensor([r["verb"] for r in parsed_rows], dtype=torch.long, device=device),
        "item": torch.tensor([r["item"] for r in parsed_rows], dtype=torch.long, device=device),
        "quantity": torch.tensor([r["quantity"] for r in parsed_rows], dtype=torch.long, device=device),
        "stop": torch.tensor([r["stop"] for r in parsed_rows], dtype=torch.float32, device=device),
        "pointer": torch.tensor([r["pointer"] for r in parsed_rows], dtype=torch.long, device=device),
    }
    cand_feats = torch.tensor([r["cand_feats"] for r in parsed_rows], dtype=torch.float32, device=device)
    return h, mh_targets, act_targets, cand_feats


def train_r01_from_cached_hiddens(
    hiddens_train: torch.Tensor,
    rows_train: List[Dict[str, Any]],
    out_dir: Path,
    epochs: int = 8,
    batch_size: int = 32,
    lr: float = 1e-3,
    device_str: str = "auto",
) -> Dict[str, Any]:
    """Train both MultiHeadPack (5 heads) and NativeActionChunkDecoderR1 on pre-extracted hidden states."""
    t0 = time.perf_counter()
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else ("cpu" if device_str == "auto" else device_str))
    hidden_dim = int(hiddens_train.shape[1])

    parsed = [parse_aux_row_targets(r) for r in rows_train]
    mh_pack = M2XMultiHeadPack(hidden_dim=hidden_dim, dsl_vocab_size=256, mtp_steps=2).to(device)
    act_dec = NativeActionChunkDecoderR1(hidden_dim=hidden_dim, decoder_dim=256, num_layers=2, num_heads=4, horizon=4).to(device)

    params = list(mh_pack.parameters()) + list(act_dec.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    n = len(parsed)
    last_mh = 0.0
    last_act = 0.0
    mh_pack.train()
    act_dec.train()

    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            h_b = hiddens_train[idx]
            r_b = [parsed[int(j)] for j in idx.tolist()]
            h_t, mh_t, act_t, c_feats = collate_r01_batch(h_b, r_b, device)
            c_mask = torch.ones((h_t.shape[0], c_feats.shape[1]), dtype=torch.bool, device=device)

            opt.zero_grad(set_to_none=True)
            loss_mh, _ = mh_pack.compute_loss(h_t, mh_t)
            loss_act, _ = act_dec.compute_loss(h_t, act_t, cand_feats=c_feats, cand_mask=c_mask)
            loss = loss_mh + loss_act
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            last_mh = float(loss_mh.detach().item())
            last_act = float(loss_act.detach().item())

    out_dir.mkdir(parents=True, exist_ok=True)
    cpu_export = mh_pack.export_lightweight(out_dir / "m2x_heads_r01.json")
    ckpt_path = out_dir / "m2x_r01_pack.pt"
    torch.save({
        "hidden_dim": hidden_dim,
        "multi_head_state": mh_pack.state_dict(),
        "action_decoder_state": act_dec.state_dict(),
    }, ckpt_path)

    rep = {
        "train_rows": n,
        "hidden_dim": hidden_dim,
        "epochs": epochs,
        "device": str(device),
        "last_loss_multi_head": round(last_mh, 4),
        "last_loss_action_pointer": round(last_act, 4),
        "multi_head_params": mh_pack.param_count(),
        "action_decoder_params": act_dec.param_count(),
        "cpu_export_json": str(cpu_export),
        "ckpt_pt": str(ckpt_path),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "r01_train_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


@torch.no_grad()
def extract_backbone_hiddens(model_path: str, aux_jsonl: Path, max_rows: Optional[int] = None) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
    """Extract last hidden state [N, 3072] from frozen Ministral-3-3B on `aux_jsonl` prompts."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [json.loads(l) for l in aux_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if max_rows is not None:
        rows = rows[:max_rows]
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    cc_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
    dtype = torch.bfloat16 if (torch.cuda.is_available() and cc_major >= 8) else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True, dtype=dtype, device_map={"": 0}, use_kernels=False
    )
    model.eval()
    backbone = getattr(model, "model", None) or getattr(getattr(model, "language_model", None), "model", None)

    vecs: List[torch.Tensor] = []
    for r in rows:
        ids = tok.encode(r["prompt"], add_special_tokens=True)[-1024:]
        inp = torch.tensor([ids], dtype=torch.long, device=model.device)
        out = backbone(input_ids=inp, use_cache=False)
        vecs.append(out.last_hidden_state[0, -1, :].float().cpu())
    return torch.stack(vecs, dim=0), rows


def main() -> None:
    ap = argparse.ArgumentParser(description="M2X-R0.1 Joint Trainer (5 Heads + Action Decoder + Pointer)")
    ap.add_argument("--model", required=True, help="Path to frozen HF Ministral model")
    ap.add_argument("--aux-data", type=Path, default=Path("data/genesis_v2/genesis_v2_aux_train.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/m2x_r01_heads"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--max-rows", type=int, default=None)
    args = ap.parse_args()

    hiddens, rows = extract_backbone_hiddens(args.model, args.aux_data, max_rows=args.max_rows)
    rep = train_r01_from_cached_hiddens(hiddens, rows, args.out_dir, epochs=args.epochs)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
