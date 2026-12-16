"""M2X v3 · Entraîneur `GRPO` vérifiable multi-tours (`sft/train_grpo_online_v3.py`).

Implémente la perte GRPO (Group Relative Policy Optimization, DeepSeekMath / RD7-02) :
- Pour chaque groupe de `G` trajectoires vérifiées dans le simulateur Rust `sim/` (`data/grpo_rollouts_v2.jsonl`),
  calcule les avantages intra-groupe normalisés `A_i = (r_i - mean(r)) / (std(r) + 1e-6)`.
- Optimise le ratio de vraisemblance clippé `min(rho_i * A_i, clip(rho_i, 1-eps, 1+eps) * A_i)`
  moins une pénalité KL `beta_kl * KL(π_θ || π_ref)` calculée sans double modèle via `disable_adapter()`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from sft.train_dpo_v2 import sequence_logprob_and_nll


def compute_genesis_reward(
    goal_success: float,
    useful_progress: float = 0.0,
    recovery_success: float = 0.0,
    resource_efficiency: float = 0.0,
    unnecessary_repetition: float = 0.0,
    invalid_action: float = 0.0,
    excessive_time: float = 0.0,
    excessive_tokens: float = 0.0,
) -> float:
    """Formule de récompense vérifiable multi-termes M2X Genesis (priorité à la réussite réelle)."""
    raw = (
        1.00 * goal_success
        + 0.25 * useful_progress
        + 0.15 * recovery_success
        + 0.10 * resource_efficiency
        - 0.15 * unnecessary_repetition
        - 0.20 * invalid_action
        - 0.10 * excessive_time
        - 0.05 * excessive_tokens
    )
    return max(-1.0, min(1.5, float(raw)))


def compute_grpo_group_loss(
    pi_logps: Sequence[torch.Tensor],
    ref_logps: Sequence[torch.Tensor],
    advantages: Sequence[float],
    old_logps: Sequence[torch.Tensor] | None = None,
    clip_eps: float = 0.2,
    beta_kl: float = 0.04,
) -> Tuple[torch.Tensor, float]:
    """Calcule `(loss_grpo, mean_kl)` pour un groupe de `G` trajectoires vérifiées.

    Distingue explicitement les 3 politiques (M2X Genesis Phase 5) :
      - `pi_logps`  : politique actuelle entraînable (π_θ)
      - `old_logps` : politique ayant réellement généré le rollout (π_old), pour le ratio clippé
      - `ref_logps` : référence figée (π_ref), uniquement pour la pénalité KL (Schulman k3)
    """
    assert len(pi_logps) == len(ref_logps) == len(advantages) and len(pi_logps) > 0
    if old_logps is None:
        old_logps = [lp.detach() for lp in pi_logps]
    assert len(old_logps) == len(pi_logps)

    losses: List[torch.Tensor] = []
    kls: List[torch.Tensor] = []

    for pi_lp, old_lp, ref_lp, adv in zip(pi_logps, old_logps, ref_logps, advantages):
        log_ratio = torch.clamp(pi_lp - old_lp.detach(), min=-10.0, max=10.0)
        ratio = torch.exp(log_ratio)
        adv_t = torch.tensor(float(adv), device=pi_lp.device, dtype=torch.float32)

        surr1 = ratio * adv_t
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
        # Approximation non-négative de KL (Schulman k3) : exp(ref - pi) - (ref - pi) - 1
        kl_approx = torch.exp(torch.clamp(ref_lp.detach() - pi_lp, min=-10.0, max=10.0)) - (ref_lp.detach() - pi_lp) - 1.0
        losses.append(-torch.minimum(surr1, surr2) + beta_kl * kl_approx)
        kls.append(kl_approx.detach())

    total_loss = torch.stack(losses).mean()
    mean_kl = float(torch.stack(kls).mean().item())
    return total_loss, mean_kl


def train_grpo_from_rollouts(
    model_path: str,
    rollouts_path: Path,
    out_lora: Path,
    epochs: int = 1,
    lr: float = 2e-5,
    clip_eps: float = 0.2,
    beta_kl: float = 0.04,
    lora_r: int = 16,
    max_groups: int | None = None,
) -> Dict[str, object]:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    groups = [json.loads(l) for l in rollouts_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if max_groups is not None:
        groups = groups[:max_groups]
    if not groups:
        raise ValueError(f"Aucun groupe GRPO dans {rollouts_path}")

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    compute_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    base = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True, dtype=compute_dtype, device_map={"": 0}
    )
    base.config.use_cache = False
    base.gradient_checkpointing_enable()
    base.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)

    last_loss = 0.0
    last_kl = 0.0
    steps = 0
    model.train()
    for _ep in range(epochs):
        for grp in groups:
            p_ids = tok.encode(grp["prompt"], add_special_tokens=True)[-768:]
            pi_lps, old_lps, ref_lps, advs = [], [], [], []
            for ro in grp["rollouts"]:
                c_ids = tok.encode(ro["action"] + "\n<eot>", add_special_tokens=False)
                inp = torch.tensor([p_ids + c_ids], dtype=torch.long, device=model.device)
                with torch.no_grad(), model.disable_adapter():
                    rlp, _ = sequence_logprob_and_nll(model, inp, len(p_ids))
                plp, _ = sequence_logprob_and_nll(model, inp, len(p_ids))
                if "old_logprob" in ro:
                    olp = torch.tensor(float(ro["old_logprob"]), device=model.device, dtype=torch.float32)
                else:
                    olp = plp.detach()
                pi_lps.append(plp)
                old_lps.append(olp)
                ref_lps.append(rlp)
                advs.append(float(ro["advantage"]))

            opt.zero_grad(set_to_none=True)
            loss, kl = compute_grpo_group_loss(
                pi_lps, ref_lps, advs, old_logps=old_lps, clip_eps=clip_eps, beta_kl=beta_kl
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            last_loss = float(loss.detach().item())
            last_kl = kl
            steps += 1

    out_lora.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_lora))
    tok.save_pretrained(str(out_lora))

    rep = {
        "model_path": model_path,
        "groups": len(groups),
        "steps": steps,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "last_loss": round(last_loss, 4),
        "last_kl": round(last_kl, 4),
        "out_lora": str(out_lora),
    }
    (out_lora / "grpo_v3_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="M2X v3 · Entraîneur GRPO vérifiable multi-tours")
    ap.add_argument("--model", required=True)
    ap.add_argument("--rollouts", type=Path, default=Path("data/grpo_rollouts_v2.jsonl"))
    ap.add_argument("--out-lora", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-groups", type=int, default=None)
    args = ap.parse_args()
    rep = train_grpo_from_rollouts(
        model_path=args.model,
        rollouts_path=args.rollouts,
        out_lora=args.out_lora,
        epochs=args.epochs,
        lr=args.lr,
        max_groups=args.max_groups,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
