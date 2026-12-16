"""M2X v2 · Entraîneur RPO (`DPO + λ·NLL`) léger sur LoRA (zéro copie de modèle de référence en VRAM).

Implémente la perte RPO (Pang et al. 2024 / RD7-04 DCC) :
  L_RPO = -log σ(β * [(log π_θ(y_w|x) - log π_ref(y_w|x)) - (log π_θ(y_l|x) - log π_ref(y_l|x))])
          + λ_NLL * NLL_θ(y_w|x)

Avantages clés sur Colab L4 (24 Go VRAM) :
- Utilise `model.disable_adapter()` pour calculer `log π_ref` sans charger un 2e modèle 3B en VRAM (~11 Go pic).
- Le terme `λ_NLL = 0.25` sur `chosen` empêche toute dérive de grammaire DSL ou de ton français Maax.
- Ne modifie jamais le modèle SFT de départ : sauvegarde un nouvel adaptateur LoRA et un modèle fusionné neuf.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F


def sequence_logprob_and_nll(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    prompt_len: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Calcule `(sum_logprob_completion, mean_nll_completion)` sur les seuls jetons de complétion.

    Optimisation M2X Genesis : ne matérialise les logits FP32 et `log_softmax` QUE sur la tranche
    de complétion (évite `[1, T_prompt, 131072]` FP32 en VRAM et accélère nettement le backward).
    """
    seq_len = int(input_ids.shape[1])
    start = max(0, prompt_len - 1)
    comp_len = (seq_len - 1) - start
    if comp_len <= 0:
        z = torch.tensor(0.0, device=input_ids.device, dtype=torch.float32)
        return z, z

    # Utilise `logits_to_keep` si supporté par le modèle HF pour éviter de projeter le prompt dans `lm_head`
    try:
        outputs = model(input_ids=input_ids, logits_to_keep=comp_len + 1)
        comp_logits = outputs.logits[:, :-1, :].float()  # (1, comp_len, V)
    except TypeError:
        outputs = model(input_ids=input_ids)
        comp_logits = outputs.logits[:, start:-1, :].float()  # (1, comp_len, V)

    targets = input_ids[:, start + 1 :]  # (1, comp_len)
    log_probs = F.log_softmax(comp_logits, dim=-1)
    comp_lp = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)  # (1, comp_len)
    sum_lp = comp_lp.sum()
    mean_nll = -comp_lp.mean()
    return sum_lp, mean_nll


def audit_and_split_pairs(
    pairs: List[Dict[str, str]],
    seed: int = 42,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], Dict[str, object]]:
    """Audit de diversité décisionnelle + split train/val sans fuite de couples `(chosen, rejected)`."""
    unique_chosen = len({p["chosen"].strip() for p in pairs})
    couples: Dict[Tuple[str, str], List[Dict[str, str]]] = {}
    for p in pairs:
        key = (p["chosen"].strip(), p["rejected"].strip())
        couples.setdefault(key, []).append(p)

    rng = random.Random(seed)
    n_val_target = max(2, min(60, int(len(pairs) * 0.10)))
    couple_keys = list(couples.keys())
    rng.shuffle(couple_keys)

    val_pairs: List[Dict[str, str]] = []
    train_pairs: List[Dict[str, str]] = []
    leak_free = len(couple_keys) >= 6
    if leak_free:
        for k in couple_keys:
            grp = couples[k]
            if len(val_pairs) < n_val_target and (len(train_pairs) > 0 or len(val_pairs) + len(grp) <= len(pairs) // 2):
                val_pairs.extend(grp)
            else:
                train_pairs.extend(grp)
        if not val_pairs or not train_pairs:
            leak_free = False

    if not leak_free:
        shuffled = list(pairs)
        rng.shuffle(shuffled)
        val_pairs = shuffled[:n_val_target]
        train_pairs = shuffled[n_val_target:]

    audit = {
        "total_pairs": len(pairs),
        "unique_chosen": unique_chosen,
        "unique_couples": len(couples),
        "leak_free_val_split": leak_free,
        "low_diversity_warning": unique_chosen < 50,
    }
    return train_pairs, val_pairs, audit


def compute_rpo_loss(
    pi_chosen_lp: torch.Tensor,
    pi_rejected_lp: torch.Tensor,
    ref_chosen_lp: torch.Tensor,
    ref_rejected_lp: torch.Tensor,
    chosen_nll: torch.Tensor,
    beta: float = 0.1,
    nll_weight: float = 0.25,
) -> Tuple[torch.Tensor, float, float]:
    """Calcule `(rpo_loss, reward_margin, pref_correct)`."""
    chosen_reward = beta * (pi_chosen_lp - ref_chosen_lp)
    rejected_reward = beta * (pi_rejected_lp - ref_rejected_lp)
    margin = chosen_reward - rejected_reward
    dpo_loss = -F.logsigmoid(margin)
    total_loss = dpo_loss + nll_weight * chosen_nll
    return total_loss, float(margin.detach().item()), float((margin.detach() > 0).item())


def load_dpo_pairs(jsonl_path: Path, max_pairs: int | None = None) -> List[Dict[str, str]]:
    pairs: List[Dict[str, str]] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("prompt") and obj.get("chosen") and obj.get("rejected"):
                pairs.append(obj)
                if max_pairs is not None and len(pairs) >= max_pairs:
                    break
    return pairs


def train_dpo_v2(
    model_path: str,
    data_path: Path,
    out_lora: Path,
    out_merged: Path | None = None,
    epochs: int = 2,
    lr: float = 5e-5,
    beta: float = 0.1,
    nll_weight: float = 0.25,
    grad_accum: int = 8,
    max_seq_len: int = 1024,
    lora_r: int = 16,
    max_pairs: int | None = None,
    cache_ref: bool = True,
    max_margin: float = 3.5,
) -> Dict[str, object]:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    pairs = load_dpo_pairs(data_path, max_pairs=max_pairs)
    if len(pairs) < 4:
        raise ValueError(f"Pas assez de paires DPO ({len(pairs)}) dans {data_path}")

    train_pairs, val_pairs, data_audit = audit_and_split_pairs(pairs, seed=42)
    print(f"[dpo_v2] audit={json.dumps(data_audit, ensure_ascii=False)}", flush=True)

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    compute_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        dtype=compute_dtype,
        device_map={"": 0},
        use_kernels=False,
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable()
    base_model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )

    def _encode_pair(p: Dict[str, str]) -> Tuple[torch.Tensor, torch.Tensor, int]:
        p_ids = tok.encode(p["prompt"], add_special_tokens=True)
        c_ids = tok.encode(p["chosen"], add_special_tokens=False)
        r_ids = tok.encode(p["rejected"], add_special_tokens=False)
        # Tronque le début du prompt si besoin pour garder toujours toute la complétion
        max_p = max(64, max_seq_len - max(len(c_ids), len(r_ids)) - 2)
        if len(p_ids) > max_p:
            p_ids = p_ids[-max_p:]
        chosen_t = torch.tensor([p_ids + c_ids], dtype=torch.long, device=model.device)
        rejected_t = torch.tensor([p_ids + r_ids], dtype=torch.long, device=model.device)
        return chosen_t, rejected_t, len(p_ids)

    # Pré-cache les log-probs de référence une seule fois (dropout désactivé) -> ~2x plus rapide !
    ref_cache_train: List[Tuple[float, float]] = []
    ref_cache_val: List[Tuple[float, float]] = []
    if cache_ref:
        t_ref = time.perf_counter()
        model.eval()
        with torch.no_grad(), model.disable_adapter():
            for pair in train_pairs:
                ct, rt, pl = _encode_pair(pair)
                rc, _ = sequence_logprob_and_nll(model, ct, pl)
                rr, _ = sequence_logprob_and_nll(model, rt, pl)
                ref_cache_train.append((float(rc.item()), float(rr.item())))
            for pair in val_pairs:
                ct, rt, pl = _encode_pair(pair)
                rc, _ = sequence_logprob_and_nll(model, ct, pl)
                rr, _ = sequence_logprob_and_nll(model, rt, pl)
                ref_cache_val.append((float(rc.item()), float(rr.item())))
        print(
            f"[dpo_v2] cached ref logprobs for {len(train_pairs)}+{len(val_pairs)} pairs "
            f"in {time.perf_counter() - t_ref:.1f}s",
            flush=True,
        )

    total_steps = max(1, (len(train_pairs) * epochs + grad_accum - 1) // grad_accum)
    opt_step = 0
    last_loss = 0.0
    train_acc_hist: List[float] = []

    model.train()
    optimizer.zero_grad(set_to_none=True)
    accum_count = 0

    for epoch in range(epochs):
        order = list(range(len(train_pairs)))
        random.Random(100 + epoch).shuffle(order)
        for idx, pair_idx in enumerate(order):
            pair = train_pairs[pair_idx]
            chosen_t, rejected_t, p_len = _encode_pair(pair)

            if cache_ref:
                rc_val, rr_val = ref_cache_train[pair_idx]
                ref_c_lp = torch.tensor(rc_val, device=model.device, dtype=torch.float32)
                ref_r_lp = torch.tensor(rr_val, device=model.device, dtype=torch.float32)
            else:
                with torch.no_grad(), model.disable_adapter():
                    ref_c_lp, _ = sequence_logprob_and_nll(model, chosen_t, p_len)
                    ref_r_lp, _ = sequence_logprob_and_nll(model, rejected_t, p_len)

            pi_c_lp, c_nll = sequence_logprob_and_nll(model, chosen_t, p_len)
            pi_r_lp, _ = sequence_logprob_and_nll(model, rejected_t, p_len)

            loss, margin, acc = compute_rpo_loss(
                pi_c_lp, pi_r_lp, ref_c_lp, ref_r_lp, c_nll, beta=beta, nll_weight=nll_weight
            )
            (loss / float(grad_accum)).backward()
            accum_count += 1
            last_loss = float(loss.detach().item())
            train_acc_hist.append(acc)

            if accum_count >= grad_accum or (idx == len(train_pairs) - 1):
                # Schedule cosine avec warmup 10 %
                warmup = max(1, int(total_steps * 0.10))
                if opt_step < warmup:
                    mult = float(opt_step + 1) / float(warmup)
                else:
                    prog = min(1.0, float(opt_step - warmup) / float(max(1, total_steps - warmup)))
                    mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
                for pg in optimizer.param_groups:
                    pg["lr"] = lr * mult

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0
                opt_step += 1

                if opt_step % 15 == 0 or opt_step == total_steps:
                    recent_acc = sum(train_acc_hist[-40:]) / max(1, len(train_acc_hist[-40:]))
                    msg = (
                        f"[dpo_v2] epoch={epoch + 1}/{epochs} step={opt_step}/{total_steps} "
                        f"loss={last_loss:.4f} margin={margin:+.3f} acc={recent_acc:.3f}"
                    )
                    print(msg, flush=True)
                    out_lora.mkdir(parents=True, exist_ok=True)
                    with (out_lora / "progress.log").open("a", encoding="utf-8") as lf:
                        lf.write(msg + "\n")
                # Anti-collapse early stop: stop DPO before margin over-pushes policy!
                if max_margin > 0 and opt_step >= 15 and margin >= max_margin:
                    stop_msg = f"[dpo_v2] EARLY STOP anti-collapse at step={opt_step} (margin={margin:+.3f} >= {max_margin})"
                    print(stop_msg, flush=True)
                    out_lora.mkdir(parents=True, exist_ok=True)
                    with (out_lora / "progress.log").open("a", encoding="utf-8") as lf:
                        lf.write(stop_msg + "\n")
                    break
        if max_margin > 0 and opt_step >= 15 and margin >= max_margin:
            break

    # Validation préférence sur les paires tenues à l'écart
    model.eval()
    val_margins: List[float] = []
    val_accs: List[float] = []
    with torch.no_grad():
        for v_idx, pair in enumerate(val_pairs):
            chosen_t, rejected_t, p_len = _encode_pair(pair)
            if cache_ref:
                rc_val, rr_val = ref_cache_val[v_idx]
                ref_c_lp = torch.tensor(rc_val, device=model.device, dtype=torch.float32)
                ref_r_lp = torch.tensor(rr_val, device=model.device, dtype=torch.float32)
            else:
                with model.disable_adapter():
                    ref_c_lp, _ = sequence_logprob_and_nll(model, chosen_t, p_len)
                    ref_r_lp, _ = sequence_logprob_and_nll(model, rejected_t, p_len)
            pi_c_lp, c_nll = sequence_logprob_and_nll(model, chosen_t, p_len)
            pi_r_lp, _ = sequence_logprob_and_nll(model, rejected_t, p_len)
            _, margin, acc = compute_rpo_loss(
                pi_c_lp, pi_r_lp, ref_c_lp, ref_r_lp, c_nll, beta=beta, nll_weight=nll_weight
            )
            val_margins.append(margin)
            val_accs.append(acc)

    out_lora.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_lora))
    tok.save_pretrained(str(out_lora))

    if out_merged is not None:
        out_merged.mkdir(parents=True, exist_ok=True)
        merged = model.merge_and_unload()
        merged.save_pretrained(str(out_merged), safe_serialization=True)
        tok.save_pretrained(str(out_merged))

    report = {
        "model_path": model_path,
        "data_path": str(data_path),
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "data_audit": data_audit,
        "cache_ref": cache_ref,
        "epochs": epochs,
        "opt_steps": opt_step,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "last_loss": round(last_loss, 4),
        "val_pref_accuracy": round(sum(val_accs) / max(1, len(val_accs)), 4),
        "val_mean_reward_margin": round(sum(val_margins) / max(1, len(val_margins)), 4),
        "out_lora": str(out_lora),
        "out_merged": str(out_merged) if out_merged else None,
    }
    (out_lora / "dpo_v2_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="M2X v2 · Entraîneur RPO (DPO + NLL) LoRA")
    ap.add_argument("--model", required=True, help="Chemin du modèle HF SFT fusionné (copie propre)")
    ap.add_argument("--data", type=Path, required=True, help="JSONL de paires vérifiées sim/")
    ap.add_argument("--out-lora", type=Path, required=True)
    ap.add_argument("--out-merged", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--nll-weight", type=float, default=0.25)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-pairs", type=int, default=None)
    args = ap.parse_args()

    train_dpo_v2(
        model_path=args.model,
        data_path=args.data,
        out_lora=args.out_lora,
        out_merged=args.out_merged,
        epochs=args.epochs,
        lr=args.lr,
        beta=args.beta,
        nll_weight=args.nll_weight,
        grad_accum=args.grad_accum,
        max_pairs=args.max_pairs,
    )


if __name__ == "__main__":
    main()
