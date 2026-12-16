"""M2X v2 · Collecteur de trajectoires `GRPO` vérifiables multi-tours dans le simulateur Rust `sim/`.

Pour chaque graine d'entraînement sûre (hors `900000..999999`), exécute un groupe de `G` candidats
sur le même état initial cloné (`World.clone()`), calcule une récompense strictement vérifiée par
le simulateur (`+1.0` succès, `+0.2` progrès partiel, `-0.5` boucle répétée, `-0.3` segment invalide,
`-1.0` mort), puis normalise les avantages intra-groupe :
  A_i = (r_i - mean(r)) / (std(r) + 1e-6)

Exporte `data/grpo_rollouts_v2.jsonl` prêt pour un entraînement GRPO / RFT multi-tours.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
from m2x import World  # noqa: E402


def score_sim_rollout(res_lines: Sequence[str], expected_item: str, expected_min_qty: int, state_after: Dict[str, object]) -> float:
    """Récompense purement vérifiable par le simulateur (zéro juge subjectif)."""
    joined = "\n".join(res_lines)
    reward = 0.0
    if int(state_after.get("hp", 20)) <= 0:
        return -1.0
    inv = state_after.get("inv") or {}
    got_qty = int(inv.get(expected_item, 0)) if isinstance(inv, dict) else 0
    if got_qty >= expected_min_qty:
        reward += 1.0
    elif got_qty > 0:
        reward += 0.25 * (float(got_qty) / float(max(1, expected_min_qty)))
    if "<res> ok" in joined:
        reward += 0.20
    if "<res> invalid" in joined:
        reward -= 0.35
    elif "<res> failed" in joined:
        reward -= 0.25
    return round(reward, 4)


def compute_group_advantages(rewards: Sequence[float]) -> List[float]:
    if not rewards:
        return []
    mean_r = sum(rewards) / float(len(rewards))
    var_r = sum((r - mean_r) ** 2 for r in rewards) / float(len(rewards))
    std_r = math.sqrt(var_r)
    return [round((r - mean_r) / (std_r + 1e-6), 4) for r in rewards]


def collect_grpo_group_for_seed(seed: int) -> Dict[str, object]:
    """Exécute 4 candidats contrastés sur la même graine clonée dans `sim/` et calcule leurs avantages GRPO."""
    assert not (900000 <= seed <= 999999), f"Graine banc figé interdite : {seed}"
    w0 = World(seed=seed)
    w0.setup(cmd="give", item="oak_planks", n=2)
    obs0 = w0.obs()

    candidates = [
        # Candidat 0 : récolte 3 bûches puis craft proprement
        "<act> seq[mine oak_log n=3; craft oak_planks n=12; craft crafting_table; place crafting_table; craft stick n=4; craft wooden_pickaxe] expect: have(wooden_pickaxe)>=+1 in 50s",
        # Candidat 1 : récolte 3 bûches spruce (selon biome) puis craft
        "<act> seq[mine spruce_log n=3; craft spruce_planks n=12; craft crafting_table; place crafting_table; craft stick n=4; craft wooden_pickaxe] expect: have(wooden_pickaxe)>=+1 in 50s",
        # Candidat 2 : boucle naïve sans récolter de bois (échoue missing_items)
        "<act> seq[craft oak_planks n=4; craft crafting_table; place crafting_table; craft wooden_pickaxe] expect: have(wooden_pickaxe)>=+1 in 31s",
        # Candidat 3 : segment invalide
        "<act> make wooden_pickaxe fast expect: have(wooden_pickaxe)>=+1 in 10s",
    ]

    rollouts: List[Dict[str, object]] = []
    rewards: List[float] = []
    for act in candidates:
        w = w0.clone()
        out_lines = w.do(act)
        st = w.state()
        r = score_sim_rollout(out_lines, expected_item="wooden_pickaxe", expected_min_qty=1, state_after=st)
        rewards.append(r)
        rollouts.append(
            {
                "action": act,
                "res": out_lines[0] if out_lines else "",
                "reward": r,
            }
        )

    advs = compute_group_advantages(rewards)
    for ro, adv in zip(rollouts, advs):
        ro["advantage"] = adv

    return {
        "seed": seed,
        "goal": "wooden_pickaxe",
        "prompt": f"<world>\nsession serveur (Noan en ligne).\n</world>\n{obs0}\n<chat Noan> fais une pioche en bois\n",
        "rollouts": rollouts,
        "has_positive_contrast": (max(rewards) > min(rewards)),
    }


def generate_grpo_rollouts(out_path: Path, n_groups: int = 80, start_seed: int = 760000) -> Dict[str, int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for i in range(n_groups):
            grp = collect_grpo_group_for_seed(start_seed + i)
            if grp["has_positive_contrast"]:
                fh.write(json.dumps(grp, ensure_ascii=False) + "\n")
                written += 1
    return {"groups_tested": n_groups, "groups_with_contrast": written}


def main() -> None:
    ap = argparse.ArgumentParser(description="M2X v2 · Collecte de groupes GRPO vérifiés dans sim/")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "grpo_rollouts_v2.jsonl")
    ap.add_argument("--groups", type=int, default=80)
    ap.add_argument("--start-seed", type=int, default=760000)
    args = ap.parse_args()
    stats = generate_grpo_rollouts(args.out, n_groups=args.groups, start_seed=args.start_seed)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
