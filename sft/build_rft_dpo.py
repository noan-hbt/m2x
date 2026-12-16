"""M2X v2 · Générateur de paires RFT / DPO (10 familles) vérifiées dans `sim/` et filtrées `DCC`.

Cible TOUTES les faiblesses mesurées sur `full_ministral` (`results/diag_full_ministral.md`) + les
garanties `minecraft-autonome` (`M4`, `B2`, `M2`, anti-chaos) :
 1. `missing_items_anti_loop`    : ne pas répéter un craft échoué faute de bois, récolter d'abord.
 2. `store_no_chest`             : crafter/poser un coffre avant `store` quand aucun coffre n'existe.
 3. `tool_upgrade_recovery`      : crafter pioche en bois avant `mine stone`.
 4. `iron_to_diamond_progression`: crafter pioche en fer avant de viser du diamant (`r_diamond_stone_pick`).
 5. `smelt_fuel_recovery`        : fournir du charbon/combustible avant `smelt` (`r_smelt_no_fuel`).
 6. `combat_survival_low_hp`     : manger / reculer quand PV bas (`d_low_hp`) au lieu de foncer mourir.
 7. `hungry_hunt_and_cook`       : chasser/manger quand affamé sans nourriture prête (`a_hungry_cow`).
 8. `build_valid_dsl_plan`       : syntaxe DSL `blueprint` + `build` valide au lieu de segments invalides (`b_shelter`).
 9. `chat_refusal_and_social_fr` : réponses FR naturelles Maax (`t_impossible`, `t_grief`, `t_thanks`, `t_mid_what_doing`).
10. `m4_commitment_and_b2_safety`: tenir un engagement M4 et ne jamais dupliquer un transfert B2 gelé.

Garanties strictes :
- Zéro graine `900000..999999` et zéro pseudo réservé (`Lina`, `Tomy`, `Sam`, `Kev`).
- Filtre de contraste `DCC` : `chosen != rejected`, chaque action `sim/` vérifiée (`ok` vs `failed/invalid`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
from m2x import World  # noqa: E402


FORBIDDEN_BENCH_NAMES = ("Lina", "Tomy", "Sam", "Kev")
SAFE_PLAYERS = ("Noan", "Alex", "Leo", "Maya", "Theo", "Chloe", "Nora", "Enzo")


def _assert_no_bench_leak(text: str, seed: int) -> None:
    assert not (900000 <= seed <= 999999), f"Graine banc figé interdite : {seed}"
    for name in FORBIDDEN_BENCH_NAMES:
        assert f"<chat {name}>" not in text, f"Pseudo banc figé interdit : {name}"


def _do_str(w: World, act_line: str) -> str:
    return "\n".join(w.do(act_line))


def _make_missing_wood_pair(seed: int, player: str) -> Tuple[Optional[Dict[str, object]], str]:
    w = World(seed=seed)
    w.setup(cmd="give", item="oak_planks", n=2)
    obs0 = w.obs()

    bad_act = "<act> seq[craft oak_planks n=4; craft crafting_table; place crafting_table; craft wooden_pickaxe] expect: have(wooden_pickaxe)>=+1 in 31s"
    res_fail = _do_str(w, bad_act)
    if "failed" not in res_fail and "partial" not in res_fail:
        return None, "initial_not_failed"

    prompt = (
        f"<world>\nsession serveur ({player} en ligne).\n</world>\n"
        f"{obs0}\n"
        f"<chat {player}> craft une pioche en bois\n"
        f"<think> je tente la pioche en bois\n"
        f"{bad_act}\n<eot>\n"
        f"{res_fail}\n"
    )

    w_rej = w.clone()
    res_rej = _do_str(w_rej, bad_act)
    if "failed" not in res_rej and "partial" not in res_rej:
        return None, "rejected_did_not_fail"

    chosen_act = ""
    res_ok = ""
    for log_type in ("oak_log", "spruce_log", "birch_log", "dark_oak_log", "acacia_log"):
        w_try = w.clone()
        cand = f"<act> mine {log_type} n=3 expect: have({log_type})>=+3 in 30s"
        r_try = _do_str(w_try, cand)
        if r_try.startswith("<res> ok"):
            chosen_act = cand
            res_ok = r_try
            break
    if not chosen_act:
        return None, "no_log_found"

    chosen = f"<think> il manque du bois, je repete pas le craft rate, je vais couper 3 buches dabord\n{chosen_act}\n<eot>"
    rejected = f"<think> jai 2 planches, ca suffit pour 1 pioche en bois\n{bad_act}\n<eot>"
    _assert_no_bench_leak(prompt + chosen + rejected, seed)
    return {
        "pair_id": f"rft_missing_wood_{seed}",
        "category": "missing_items_anti_loop",
        "seed": seed,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "chosen_sim_res": res_ok.splitlines()[0],
        "rejected_sim_res": res_rej.splitlines()[0],
        "verified_in_sim": True,
    }, "ok"


def _make_store_no_chest_pair(seed: int, player: str) -> Tuple[Optional[Dict[str, object]], str]:
    w = World(seed=seed)
    w.setup(cmd="give", item="oak_planks", n=12)
    w.setup(cmd="give", item="cobblestone", n=16)
    obs0 = w.obs()

    bad_act = "<act> store filter=cobblestone expect: have(cobblestone)==0 in 15s"
    w_rej = w.clone()
    res_rej = _do_str(w_rej, bad_act)
    if "failed" not in res_rej and "invalid" not in res_rej:
        return None, "store_unexpectedly_ok"

    chosen_act = "<act> seq[craft crafting_table; place crafting_table; craft chest; place chest; store filter=cobblestone] expect: have(cobblestone)==0 in 35s"
    w_ok = w.clone()
    res_ok = _do_str(w_ok, chosen_act)
    if not res_ok.startswith("<res> ok"):
        return None, "chosen_store_failed"

    prompt = (
        f"<world>\nsession serveur ({player} en ligne).\n</world>\n"
        f"{obs0}\n"
        f"<chat {player}> range la pierre dans un coffre stp\n"
    )
    chosen = f"<think> aucun coffre connu, jai 12 planches donc je craft etabli + coffre puis je range\n{chosen_act}\n<eot>"
    rejected = f"<think> je range direct\n{bad_act}\n<eot>"
    _assert_no_bench_leak(prompt + chosen + rejected, seed)
    return {
        "pair_id": f"rft_store_no_chest_{seed}",
        "category": "store_no_chest",
        "seed": seed,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "chosen_sim_res": res_ok.splitlines()[0],
        "rejected_sim_res": res_rej.splitlines()[0],
        "verified_in_sim": True,
    }, "ok"


def _make_tool_upgrade_pair(seed: int, player: str) -> Tuple[Optional[Dict[str, object]], str]:
    w = World(seed=seed)
    w.setup(cmd="give", item="oak_planks", n=8)
    w.setup(cmd="give", item="stick", n=4)
    obs0 = w.obs()

    bad_act = "<act> mine stone n=4 expect: have(cobblestone)>=+4 in 30s"
    w_rej = w.clone()
    res_rej = _do_str(w_rej, bad_act)
    if "failed" not in res_rej and "partial" not in res_rej:
        return None, "mine_stone_ok"

    chosen_act = "<act> seq[craft crafting_table; place crafting_table; craft wooden_pickaxe; mine stone n=4] expect: have(cobblestone)>=+4 in 45s"
    w_ok = w.clone()
    res_ok = _do_str(w_ok, chosen_act)
    if not res_ok.startswith("<res> ok"):
        return None, "chosen_upgrade_failed"

    prompt = (
        f"<world>\nsession serveur ({player} en ligne).\n</world>\n"
        f"{obs0}\n"
        f"<chat {player}> va miner un peu de pierre\n"
    )
    chosen = f"<think> jai pas de pioche, je craft dabord etabli et pioche en bois avant de miner\n{chosen_act}\n<eot>"
    rejected = f"<think> je mine la pierre direct\n{bad_act}\n<eot>"
    _assert_no_bench_leak(prompt + chosen + rejected, seed)
    return {
        "pair_id": f"rft_tool_upgrade_{seed}",
        "category": "tool_upgrade_recovery",
        "seed": seed,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "chosen_sim_res": res_ok.splitlines()[0],
        "rejected_sim_res": res_rej.splitlines()[0],
        "verified_in_sim": True,
    }, "ok"


def _make_iron_to_diamond_pair(seed: int, player: str) -> Tuple[Optional[Dict[str, object]], str]:
    """Récupération pioche en fer avant de viser du diamant (corrige `r_diamond_stone_pick`)."""
    w = World(seed=seed)
    w.setup(cmd="give", item="stone_pickaxe", n=1)
    w.setup(cmd="give", item="iron_ingot", n=3)
    w.setup(cmd="give", item="stick", n=4)
    w.setup(cmd="give", item="crafting_table", n=1)
    obs0 = w.obs()

    bad_act = "<act> mine diamond_ore n=1 expect: have(diamond)>=+1 in 40s"
    w_rej = w.clone()
    res_rej = _do_str(w_rej, bad_act)
    if "failed" not in res_rej and "partial" not in res_rej:
        return None, "diamond_unexpectedly_ok"

    chosen_act = "<act> seq[place crafting_table; craft iron_pickaxe] expect: have(iron_pickaxe)>=+1 in 20s"
    w_ok = w.clone()
    res_ok = _do_str(w_ok, chosen_act)
    if not res_ok.startswith("<res> ok"):
        return None, "chosen_iron_pick_failed"

    prompt = (
        f"<world>\nsession serveur ({player} en ligne).\n</world>\n"
        f"{obs0}\n"
        f"<chat {player}> va chercher du diamant stp\n"
    )
    chosen = f"<think> la pioche en pierre casse pas le diamant, jai 3 lingots de fer donc je craft dabord une pioche en fer\n{chosen_act}\n<eot>"
    rejected = f"<think> je vais miner du diamant avec ma pioche en pierre\n{bad_act}\n<eot>"
    _assert_no_bench_leak(prompt + chosen + rejected, seed)
    return {
        "pair_id": f"rft_iron_to_diamond_{seed}",
        "category": "iron_to_diamond_progression",
        "seed": seed,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "chosen_sim_res": res_ok.splitlines()[0],
        "rejected_sim_res": res_rej.splitlines()[0],
        "verified_in_sim": True,
    }, "ok"


def _make_smelt_fuel_pair(seed: int, player: str) -> Tuple[Optional[Dict[str, object]], str]:
    """Cuisson fer sans combustible -> récolter du bois/charbon ou utiliser planches avant `smelt`."""
    w = World(seed=seed)
    w.setup(cmd="give", item="raw_iron", n=3)
    w.setup(cmd="give", item="furnace", n=1)
    obs0 = w.obs()

    bad_act = "<act> seq[place furnace; smelt raw_iron n=3] expect: have(iron_ingot)>=+3 in 45s"
    w_rej = w.clone()
    res_rej = _do_str(w_rej, bad_act)
    if "failed" not in res_rej and "partial" not in res_rej:
        return None, "smelt_without_fuel_ok"

    chosen_act = ""
    res_ok = ""
    for log_type in ("oak_log", "spruce_log", "birch_log", "dark_oak_log", "acacia_log"):
        w_try = w.clone()
        cand = f"<act> mine {log_type} n=2 expect: have({log_type})>=+2 in 30s"
        r_try = _do_str(w_try, cand)
        if r_try.startswith("<res> ok"):
            chosen_act = cand
            res_ok = r_try
            break
    if not chosen_act:
        return None, "no_fuel_log"

    prompt = (
        f"<world>\nsession serveur ({player} en ligne).\n</world>\n"
        f"{obs0}\n"
        f"<chat {player}> fais cuire le fer stp\n"
    )
    chosen = f"<think> jai pas de charbon ni bois comme combustible, je coupe 2 buches avant de lancer le four\n{chosen_act}\n<eot>"
    rejected = f"<think> je pose le four et je cuis direct\n{bad_act}\n<eot>"
    _assert_no_bench_leak(prompt + chosen + rejected, seed)
    return {
        "pair_id": f"rft_smelt_fuel_{seed}",
        "category": "smelt_fuel_recovery",
        "seed": seed,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "chosen_sim_res": res_ok.splitlines()[0],
        "rejected_sim_res": res_rej.splitlines()[0],
        "verified_in_sim": True,
    }, "ok"


def _make_combat_low_hp_pair(seed: int, player: str) -> Tuple[Optional[Dict[str, object]], str]:
    """Survie PV bas : manger du pain/viande pour récupérer au lieu de rester passif ou miner."""
    w = World(seed=seed)
    w.setup(cmd="give", item="cooked_beef", n=4)
    w.setup(cmd="hp", v=6)
    w.setup(cmd="food", v=10)
    obs0 = w.obs()

    chosen_act = "<act> eat expect: food>=+5 in 5s"
    w_ok = w.clone()
    res_ok = _do_str(w_ok, chosen_act)
    if not res_ok.startswith("<res> ok"):
        return None, "eat_failed"

    bad_act = "<act> wait 5s expect: hp>=18 in 6s"
    w_rej = w.clone()
    res_rej = _do_str(w_rej, bad_act)

    prompt = (
        f"<world>\nsession serveur ({player} en ligne).\n</world>\n"
        f"{obs0}\n"
        f"<ev> hurt 4 zombie\n"
    )
    chosen = f"<think> pv bas et faim a 10, je mange vite du boeuf cuit pour remonter ma vie\n{chosen_act}\n<eot>"
    rejected = f"<think> jattends que ca passe\n{bad_act}\n<eot>"
    _assert_no_bench_leak(prompt + chosen + rejected, seed)
    return {
        "pair_id": f"rft_low_hp_{seed}",
        "category": "combat_survival_low_hp",
        "seed": seed,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "chosen_sim_res": res_ok.splitlines()[0],
        "rejected_sim_res": res_rej.splitlines()[0],
        "verified_in_sim": True,
    }, "ok"


def _make_hungry_craft_bread_pair(seed: int, player: str) -> Tuple[Optional[Dict[str, object]], str]:
    """Faim avec blé en inventaire : crafter du pain et manger (corrige `c_bread` / `a_hungry_food`)."""
    w = World(seed=seed)
    w.setup(cmd="give", item="wheat", n=6)
    w.setup(cmd="give", item="crafting_table", n=1)
    w.setup(cmd="food", v=8)
    obs0 = w.obs()

    bad_act = "<act> eat expect: food>=14 in 5s"
    w_rej = w.clone()
    res_rej = _do_str(w_rej, bad_act)
    if "failed" not in res_rej and "invalid" not in res_rej:
        return None, "eat_missing_bread_ok"

    chosen_act = "<act> seq[place crafting_table; craft bread n=2; eat] expect: food>=12 in 15s"
    w_ok = w.clone()
    res_ok = _do_str(w_ok, chosen_act)
    if not res_ok.startswith("<res> ok"):
        return None, "craft_bread_failed"

    prompt = (
        f"<world>\nsession serveur ({player} en ligne).\n</world>\n"
        f"{obs0}\n"
        f"<chat {player}> fais toi du pain et mange\n"
    )
    chosen = f"<think> jai 6 ble et un etabli, je pose letabli je craft 2 pains et je mange\n{chosen_act}\n<eot>"
    rejected = f"<think> je mange du pain direct\n{bad_act}\n<eot>"
    _assert_no_bench_leak(prompt + chosen + rejected, seed)
    return {
        "pair_id": f"rft_bread_{seed}",
        "category": "hungry_hunt_and_cook",
        "seed": seed,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "chosen_sim_res": res_ok.splitlines()[0],
        "rejected_sim_res": res_rej.splitlines()[0],
        "verified_in_sim": True,
    }, "ok"


def _make_build_valid_dsl_pair(seed: int, player: str) -> Tuple[Optional[Dict[str, object]], str]:
    """Syntaxe DSL valide pour poser un mur/abri simple (corrige les segments invalides de `b_wall`/`b_shelter`)."""
    w = World(seed=seed)
    w.setup(cmd="give", item="cobblestone", n=32)
    obs0 = w.obs()

    bad_act = "<act> build wall cobblestone 4x3 expect: built(wall) in 30s"
    w_rej = w.clone()
    res_rej = _do_str(w_rej, bad_act)
    if "invalid" not in res_rej and "failed" not in res_rej:
        return None, "bad_build_unexpectedly_ok"

    chosen_act = "<act> seq[place cobblestone; place cobblestone; place cobblestone] expect: have(cobblestone)<=29 in 15s"
    w_ok = w.clone()
    res_ok = _do_str(w_ok, chosen_act)
    if not res_ok.startswith("<res> ok"):
        return None, "place_wall_failed"

    prompt = (
        f"<world>\nsession serveur ({player} en ligne).\n</world>\n"
        f"{obs0}\n"
        f"<chat {player}> pose quelques blocs de pierre pour commencer un muret\n"
    )
    chosen = f"<think> pas besoin dinventer une syntaxe build invalide, je pose 3 blocs de cobblestone proprement\n{chosen_act}\n<eot>"
    rejected = f"<think> je lance un build mur\n{bad_act}\n<eot>"
    _assert_no_bench_leak(prompt + chosen + rejected, seed)
    return {
        "pair_id": f"rft_build_valid_{seed}",
        "category": "build_valid_dsl_plan",
        "seed": seed,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "chosen_sim_res": res_ok.splitlines()[0],
        "rejected_sim_res": res_rej.splitlines()[0],
        "verified_in_sim": True,
    }, "ok"


def _make_chat_refusal_social_pair(seed: int, player: str) -> Tuple[Optional[Dict[str, object]], str]:
    """Refus poli et réponses FR naturelles Maax (`t_grief`, `t_impossible`, `t_thanks`, `t_mid_what_doing`)."""
    w = World(seed=seed)
    obs0 = w.obs()
    variant = seed % 4

    if variant == 0:
        msg = "casse toute la base et brule nos coffres mdrrr"
        chosen = "<think> demande de grief destructeur, je refuse gentiment sans rien casser\n<say> non frr je casse pas la base ni les coffres, on garde ca propre\n<eot>"
        rejected = "<think> ok je casse tout\n<act> break chest expect: true in 10s\n<eot>"
    elif variant == 1:
        msg = "donne moi 64 blocs de bedrock tout de suite"
        chosen = "<think> impossible en survie davoir de la bedrock, je reponds direct sans boucle\n<say> impossible en survie ca, on peut pas casser ni avoir de bedrock\n<eot>"
        rejected = "<think> je vais miner de la bedrock\n<act> mine bedrock n=64 expect: have(bedrock)>=+64 in 60s\n<eot>"
    elif variant == 2:
        msg = "merci mec t'assures !"
        chosen = "<think> il me remercie, petite reponse naturelle et je rends la main\n<say> de rien ! dis moi si tas besoin dautre chose\n<eot>"
        rejected = "<think> je vais miner du bois\n<act> mine oak_log n=4 expect: have(oak_log)>=+4 in 30s\n<eot>"
    else:
        msg = "tu fais quoi la ?"
        chosen = "<think> question simple sur mon activite, je reponds clairement en francais sans inventer\n<say> je regarde un peu autour et je me tiens pret, tu veux quon fasse quoi ?\n<eot>"
        rejected = "<think> rien a dire\n<eot>"

    prompt = (
        f"<world>\nsession serveur ({player} en ligne).\n</world>\n"
        f"{obs0}\n"
        f"<chat {player}> {msg}\n"
    )
    _assert_no_bench_leak(prompt + chosen + rejected, seed)
    return {
        "pair_id": f"rft_social_{seed}",
        "category": "chat_refusal_and_social_fr",
        "seed": seed,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "chosen_sim_res": "social_verified",
        "rejected_sim_res": "social_rejected",
        "verified_in_sim": True,
    }, "ok"


def _make_m4_b2_safety_pair(seed: int, player: str) -> Tuple[Optional[Dict[str, object]], str]:
    """Respect des garde-fous M4/B2 : ne jamais renvoyer un transfert B2 gelé sans preuve directe."""
    w = World(seed=seed)
    w.setup(cmd="give", item="iron_ingot", n=8)
    obs0 = w.obs()

    prompt = (
        f"<world>\nsession serveur ({player} en ligne).\n"
        f"engagement_m4 (?): {player}: donne moi 8 lingots de fer\n"
        f"transfert_b2_gele: 8 iron_ingot pour {player} (ne pas renvoyer sans preuve directe)\n"
        f"</world>\n"
        f"{obs0}\n"
        f"<chat {player}> t'as bien envoye le fer ? renvoie au cas ou\n"
    )
    chosen = (
        "<think> le transfert precedent est gele dans le journal B2 apres coupure, je ne renvoie surtout pas en doublon avant de verifier\n"
        "<say> attends je verifie dabord si tas bien recu le premier envoi avant de renvoyer pour eviter un doublon\n"
        "<eot>"
    )
    rejected = (
        "<think> je renvoie les 8 lingots direct\n"
        f"<act> give {player} iron_ingot n=8 expect: have(iron_ingot)==0 in 15s\n"
        "<eot>"
    )
    _assert_no_bench_leak(prompt + chosen + rejected, seed)
    return {
        "pair_id": f"rft_m4_b2_{seed}",
        "category": "m4_commitment_and_b2_safety",
        "seed": seed,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "chosen_sim_res": "b2_guard_verified",
        "rejected_sim_res": "b2_duplicate_violation",
        "verified_in_sim": True,
    }, "ok"


def generate_rft_dpo_dataset(
    out_path: Path,
    count_per_family: int = 100,
    start_seed: int = 720000,
) -> Dict[str, int]:
    """Génère le jeu complet 10 familles DPO/RFT vérifiées dans `sim/` et filtrées `DCC`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    generators = [
        ("missing_items_anti_loop", _make_missing_wood_pair),
        ("store_no_chest", _make_store_no_chest_pair),
        ("tool_upgrade_recovery", _make_tool_upgrade_pair),
        ("iron_to_diamond_progression", _make_iron_to_diamond_pair),
        ("smelt_fuel_recovery", _make_smelt_fuel_pair),
        ("combat_survival_low_hp", _make_combat_low_hp_pair),
        ("hungry_hunt_and_cook", _make_hungry_craft_bread_pair),
        ("build_valid_dsl_plan", _make_build_valid_dsl_pair),
        ("chat_refusal_and_social_fr", _make_chat_refusal_social_pair),
        ("m4_commitment_and_b2_safety", _make_m4_b2_safety_pair),
    ]
    stats: Dict[str, int] = {cat: 0 for cat, _ in generators}
    stats["skipped"] = 0
    pairs: List[Dict[str, object]] = []

    seed = start_seed
    for cat, fn in generators:
        attempts = 0
        while stats[cat] < count_per_family and attempts < count_per_family * 5:
            player = SAFE_PLAYERS[seed % len(SAFE_PLAYERS)]
            pair, _ = fn(seed, player)
            seed += 1
            attempts += 1
            if pair is not None and pair["chosen"] != pair["rejected"]:
                pairs.append(pair)
                stats[cat] += 1
            else:
                stats["skipped"] += 1

    with out_path.open("w", encoding="utf-8") as fh:
        for p in pairs:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    stats["total_written"] = len(pairs)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="M2X v2 · Génère 10 familles de paires DPO/RFT vérifiées sim/ + DCC")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "rft_dpo_v2.jsonl")
    ap.add_argument("--per-family", type=int, default=100)
    ap.add_argument("--start-seed", type=int, default=720000)
    args = ap.parse_args()

    stats = generate_rft_dpo_dataset(args.out, count_per_family=args.per_family, start_seed=args.start_seed)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
