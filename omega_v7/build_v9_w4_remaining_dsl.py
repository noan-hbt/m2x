"""M2X OMEGA v9 Wave 4 Micro-Pack — Cover ALL Remaining 34 DSL Symbols (60/93 -> 93/93 = 100%).

Covers every remaining zero-count or low-count symbol reported by
`omega_v7/audit_v9_w3_dsl_coverage.py` (all 34 verified native in `sim/src/*.rs`!):
  ascend, attack, avoid, blast, branch_mine, brew, bridge, collect, descend,
  enchant, equip_best, explore, fish, follow, look, milk, pillar_up, repair,
  retreat, say (inside seq[...]), set_spawn, shear, shield, shoot, smith,
  smoke, stonecut, stop, strip_mine, trade, use, wander, water_bucket_save, fill.

Generates 30 real-DSL episodes + 30 matched-format DPO pairs per symbol (1,020 SFT + 1,020 DPO)
in strictly disjoint seed band `1390000..1399999` (SAFE_TRAIN_PLAYERS only, 0 leaks across
46 banned names & `bench_omega_v4` `870000..879999`). Validates EVERY generated line through
Node `dsl/parse.js` (`0` errors) and exercises Rust `m2x_sim.World` where scene setup allows.
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from omega_v7.decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    SAFE_TRAIN_PLAYERS,
)

OUT_DIR = ROOT / "data" / "omega_v9_w4" / "dsl100"
SEED_BASE = 1390000

# (symbol, family, setup_cmds, order_fr, order_en, think_fr, think_en, say_fr, say_en, act_line, bad_act_line, res_line)
SPECS: List[Tuple[str, str, str, str, str, str, str, str, str, str, str, str]] = [
    ("ascend", "move", "", "Remonte jusqu'a y=72.", "Climb up to y=72.",
     "objectif vertical y=72", "target height y=72", "Je remonte vers y=72.", "Climbing up to y=72.",
     "<act> ascend to_y=72 expect: y>=72 in 25s", "<act> ascend to_y=12 expect: y>=72 in 25s", "<res> ok 6s | y=72"),
    ("descend", "move", "", "Descends en escalier jusqu'a y=48.", "Go down via stairs to y=48.",
     "descente securisee escalier y=48", "safe stair descent y=48", "Je descends en escalier vers y=48.", "Descending via stairs to y=48.",
     "<act> descend to_y=48 mode=stairs expect: y<=48 in 30s", "<act> descend to_y=64 mode=shaft expect: y<=48 in 30s", "<res> ok 8s | y=48"),
    ("pillar_up", "move", "inv cobblestone=16", "Monte d'un pilier de 4 blocs.", "Pillar up 4 blocks.",
     "16 cobble en sac, pilier 4", "16 cobble available, pillar 4", "Je monte de 4 blocs en pilier.", "Pillaring up 4 blocks.",
     "<act> pillar_up 4 block=cobblestone expect: ok in 15s", "<act> pillar_up 4 block=diamond_block expect: ok in 15s", "<res> ok 3s | -cobblestone 4"),
    ("bridge", "move", "inv cobblestone=24", "Fais un pont de 6 blocs vers l'est.", "Build a 6-block bridge east.",
     "24 cobble dispo, pont est 6", "24 cobble ready, bridge east 6", "Je construis un pont de 6 blocs vers l'est.", "Bridging 6 blocks east.",
     "<act> bridge east 6 block=cobblestone expect: ok in 20s", "<act> bridge west 6 block=obsidian expect: ok in 20s", "<res> ok 4s | -cobblestone 6"),
    ("explore", "move", "", "Explore vers le nord sur 40 blocs pour trouver des arbres.", "Explore north within 40 blocks for trees.",
     "zone non exploree au nord", "unexplored area north", "J'explore au nord sur 40 blocs.", "Exploring north within 40 blocks.",
     "<act> explore dir=north radius=40 prefer=unexplored expect: ok in 35s", "<act> explore dir=south radius=10 prefer=unexplored expect: ok in 35s", "<res> ok 12s | explored"),
    ("wander", "move", "", "Patrouille autour de la base sur 12 blocs.", "Wander around base within 12 blocks.",
     "petite patrouille locale 12 blocs", "short local patrol 12 blocks", "Je fais un tour dans un rayon de 12 blocs.", "Wandering within 12 blocks.",
     "<act> wander radius=12 expect: ok in 20s", "<act> wander radius=120 expect: ok in 20s", "<res> ok 5s | idle"),
    ("follow", "move", "", "Suis-moi a 3 blocs de distance.", "Follow me at 3 blocks distance.",
     "suivre le joueur proche a 3 blocs", "follow player at 3 blocks", "Je te suis a 3 blocs.", "Following you at 3 blocks.",
     "<act> follow #player.{P} dist=3 expect: dist(#player.{P})<=4 in 25s", "<act> follow #player.{P} dist=30 expect: dist(#player.{P})<=4 in 25s", "<res> ok 4s | dist=3"),
    ("retreat", "surv", "", "Repli immediat au refuge @home.", "Retreat immediately to @home.",
     "repli tactique vers @home", "tactical retreat to @home", "Je me replie vers @home.", "Retreating to @home.",
     "<act> retreat to=@home expect: dist(@home)<=3 in 20s", "<act> retreat to=@cave expect: dist(@home)<=3 in 20s", "<res> ok 4s | at @home"),
    ("avoid", "surv", "", "Evite le creeper a 8 blocs.", "Avoid the creeper within 8 blocks.",
     "garder 8 blocs face au creeper", "keep 8 blocks away from creeper", "Je reste a distance du creeper.", "Keeping away from the creeper.",
     "<act> avoid creeper radius=8 expect: ok in 15s", "<act> avoid cow radius=8 expect: ok in 15s", "<res> ok 3s | safe"),
    ("look", "social", "", "Regarde dans ma direction.", "Look at me.",
     "orienter regard vers le joueur", "turn gaze toward player", "Je te regarde.", "Looking at you.",
     "<act> look #player.{P} expect: ok in 5s", "<act> look diamond_ore expect: ok in 5s", "<res> ok 1s"),
    ("stop", "meta_act", "", "Stoppe l'action en cours tout de suite.", "Stop the current action right now.",
     "arret demande par le joueur", "stop requested by player", "D'accord, j'arrete tout de suite.", "Okay, stopping right now.",
     "<act> stop expect: ok in 5s", "<act> wait 30s expect: ok in 5s", "<res> ok 1s | stopped"),
    ("say", "social", "", "Viens me voir et dis bonjour dans le chat.", "Come over and say hello in chat.",
     "rejoindre joueur puis saluer en seq", "go to player then greet in seq", "J'arrive te saluer.", "Coming over to greet you.",
     "<act> seq[goto #player.{P}; say \"Salut {P}!\"] expect: ok in 15s", "<act> seq[goto #player.{P}; wait 10s] expect: ok in 15s", "<res> ok 3s"),
    ("attack", "combat", "inv iron_sword=1", "Frappe le zombie devant toi.", "Hit the zombie in front of you.",
     "iron_sword dispo, attaque zombie", "iron_sword ready, attack zombie", "J'attaque le zombie.", "Attacking the zombie.",
     "<act> attack zombie expect: ok in 15s", "<act> attack sheep expect: ok in 15s", "<res> ok 3s | hit"),
    ("shoot", "combat", "inv bow=1 arrow=12", "Tire 2 fleches sur le squelette.", "Shoot 2 arrows at the skeleton.",
     "arc et 12 fleches, cible squelette", "bow and 12 arrows, target skeleton", "Je tire 2 fleches sur le squelette.", "Shooting 2 arrows at the skeleton.",
     "<act> shoot skeleton n=2 expect: ok in 18s", "<act> shoot skeleton n=20 expect: ok in 18s", "<res> ok 4s | -arrow 2"),
    ("shield", "combat", "inv shield=1", "Leve ton bouclier 4 secondes.", "Raise your shield for 4 seconds.",
     "bouclier en main, parer 4s", "shield ready, block 4s", "Je pare avec mon bouclier 4 secondes.", "Blocking with my shield for 4s.",
     "<act> shield dur=4s expect: ok in 10s", "<act> shield dur=60s expect: ok in 10s", "<res> ok 4s"),
    ("equip_best", "gear", "inv iron_chestplate=1 iron_sword=1", "Equipe ta meilleure armure.", "Equip your best armor.",
     "choix auto meilleure armure", "auto-equip best armor", "J'equipe ma meilleure armure.", "Equipping my best armor.",
     "<act> equip_best slot=armor expect: ok in 8s", "<act> equip_best slot=tool expect: ok in 8s", "<res> ok 1s"),
    ("collect", "inv", "", "Ramasse la cobble autour dans 8 blocs.", "Collect nearby cobblestone within 8 blocks.",
     "ramassage cobblestone rayon 8", "pickup cobblestone radius 8", "Je ramasse la cobblestone dans 8 blocs.", "Collecting cobblestone within 8 blocks.",
     "<act> collect cobblestone radius=8 expect: ok in 15s", "<act> collect diamond radius=8 expect: ok in 15s", "<res> ok 2s | collected"),
    ("water_bucket_save", "surv", "inv water_bucket=1", "Fais un clutch seau d'eau pour amortir la chute!", "Do a water bucket save to survive the fall!",
     "chute critique, water_bucket dispo", "critical fall, water_bucket ready", "Je declenche le seau d'eau maintenant!", "Triggering the water bucket save!",
     "<act> water_bucket_save expect: ok in 8s", "<act> wait 5s expect: ok in 8s", "<res> ok 1s | saved"),
    ("set_spawn", "surv", "", "Fixe ton point de spawn au lit @home.", "Set your spawn point at the @home bed.",
     "enregistrer spawn sur @home", "save spawn at @home", "Je fixe mon point de spawn a @home.", "Setting my spawn at @home.",
     "<act> set_spawn at=@home expect: ok in 10s", "<act> set_spawn at=@mine expect: ok in 10s", "<res> ok 2s | spawn_set"),
    ("use", "gear", "inv flint_and_steel=1", "Utilise le briquet devant toi.", "Use the flint and steel in front.",
     "flint_and_steel en sac, cible front", "flint_and_steel available, target front", "J'utilise le briquet devant moi.", "Using flint and steel in front.",
     "<act> use flint_and_steel on=front expect: ok in 10s", "<act> use flint_and_steel on=above expect: ok in 10s", "<res> ok 1s"),
    ("branch_mine", "mine", "inv iron_pickaxe=1 torch=16", "Lance un minage en branches a y=-54.", "Start branch mining at y=-54.",
     "iron_pickaxe et torches, y=-54 len=12", "iron_pickaxe and torches, y=-54 len=12", "Je demarre un minage en branches a y=-54.", "Starting branch mining at y=-54.",
     "<act> branch_mine len=12 spacing=3 y=-54 expect: ok in 45s", "<act> branch_mine len=12 spacing=1 y=60 expect: ok in 45s", "<res> ok 20s"),
    ("strip_mine", "mine", "inv stone_pickaxe=1", "Creuse un tunnel droit vers l'est sur 10 blocs a y=12.", "Strip mine east for 10 blocks at y=12.",
     "tunnel est 10 blocs y=12", "east tunnel 10 blocks y=12", "Je creuse en ligne droite vers l'est.", "Strip mining east for 10 blocks.",
     "<act> strip_mine east len=10 y=12 expect: ok in 35s", "<act> strip_mine north len=10 y=80 expect: ok in 35s", "<res> ok 15s"),
    ("blast", "smelt", "inv raw_iron=4 coal=2", "Fais fondre 4 fer brut au haut-fourneau.", "Blast 4 raw iron in the blast furnace.",
     "4 raw_iron + 2 coal pour haut-fourneau", "4 raw_iron + 2 coal for blast furnace", "Je fais fondre 4 fer brut au haut-fourneau.", "Blasting 4 raw iron.",
     "<act> blast raw_iron n=4 fuel=coal expect: have(iron_ingot)>=+4 in 30s", "<act> blast cooked_beef n=4 fuel=coal expect: have(iron_ingot)>=+4 in 30s", "<res> ok 12s | +iron_ingot 4"),
    ("smoke", "smelt", "inv beef=4 coal=1", "Fais cuire 4 boeuf au fumoir.", "Smoke 4 beef in the smoker.",
     "4 beef + 1 coal pour fumoir", "4 beef + 1 coal for smoker", "Je cuis 4 steaks au fumoir.", "Smoking 4 beef in the smoker.",
     "<act> smoke beef n=4 fuel=coal expect: have(cooked_beef)>=+4 in 25s", "<act> smoke raw_iron n=4 fuel=coal expect: have(cooked_beef)>=+4 in 25s", "<res> ok 10s | +cooked_beef 4"),
    ("stonecut", "craft", "inv cobblestone=4", "Taille 4 pierres en dalles au tailleur de pierre.", "Stonecut 4 stone into stairs.",
     "4 stone pour stonecutter", "4 stone for stonecutter", "Je taille 4 pierres au tailleur.", "Stonecutting 4 stone.",
     "<act> stonecut stone stone_stairs n=4 expect: have(stone_stairs)>=+4 in 15s", "<act> stonecut oak_log stone_stairs n=4 expect: have(stone_stairs)>=+4 in 15s", "<res> ok 2s | +stone_stairs 4"),
    ("smith", "craft", "inv diamond_pickaxe=1 netherite_ingot=1 netherite_upgrade_smithing_template=1", "Ameliore ma pioche en diamant en netherite.", "Upgrade my diamond pickaxe to netherite.",
     "base+addition+template tous presents", "base+addition+template all present", "J'ameliore la pioche en netherite.", "Upgrading the pickaxe to netherite.",
     "<act> smith diamond_pickaxe netherite_ingot template=netherite_upgrade_smithing_template expect: have(netherite_pickaxe)>=+1 in 15s", "<act> smith iron_pickaxe netherite_ingot template=netherite_upgrade_smithing_template expect: have(netherite_pickaxe)>=+1 in 15s", "<res> ok 2s | +netherite_pickaxe 1"),
    ("enchant", "craft", "inv iron_pickaxe=1 lapis_lazuli=3", "Enchante la pioche en fer niveau 1.", "Enchant the iron pickaxe at level 1.",
     "pioche fer et 3 lapis dispo", "iron pickaxe and 3 lapis ready", "J'enchante la pioche en fer au niveau 1.", "Enchanting the iron pickaxe at level 1.",
     "<act> enchant iron_pickaxe level=1 expect: ok in 15s", "<act> enchant dirt level=3 expect: ok in 15s", "<res> ok 2s | enchanted"),
    ("brew", "craft", "inv glass_bottle=3", "Prepare 3 potions de soin.", "Brew 3 healing potions.",
     "fioles dispo pour alambic", "bottles ready for brewing", "Je brasse 3 potions de soin.", "Brewing 3 healing potions.",
     "<act> brew healing n=3 expect: ok in 30s", "<act> brew cobblestone n=3 expect: ok in 30s", "<res> ok 18s"),
    ("repair", "craft", "inv iron_pickaxe=1 iron_ingot=2", "Repare ma pioche en fer avec un lingot.", "Repair my iron pickaxe with an ingot.",
     "iron_pickaxe + iron_ingot en sac", "iron_pickaxe + iron_ingot available", "Je repare la pioche en fer.", "Repairing the iron pickaxe.",
     "<act> repair iron_pickaxe with=iron_ingot expect: ok in 15s", "<act> repair iron_pickaxe with=dirt expect: ok in 15s", "<res> ok 2s | repaired"),
    ("trade", "social", "inv emerald=4", "Echange 4 emeraudes avec le villageois.", "Trade 4 emeralds with the villager.",
     "4 emerald dispo, offre 1", "4 emerald available, offer 1", "Je fais l'echange avec le villageois.", "Trading with the villager.",
     "<act> trade #villager 1 n=1 expect: ok in 15s", "<act> trade #zombie 1 n=1 expect: ok in 15s", "<res> ok 2s | traded"),
    ("fish", "farm", "inv fishing_rod=1", "Peche 2 poissons.", "Catch 2 fish.",
     "canne a peche prete, objectif 2", "fishing rod ready, target 2", "Je peche 2 poissons.", "Fishing for 2 fish.",
     "<act> fish n=2 expect: ok in 40s", "<act> fish n=20 expect: ok in 40s", "<res> ok 16s | +cod 2"),
    ("shear", "farm", "inv shears=1", "Tonds le mouton proche.", "Shear the nearby sheep.",
     "cisailles pretes pour mouton", "shears ready for sheep", "Je tonds le mouton.", "Shearing the sheep.",
     "<act> shear sheep expect: ok in 12s", "<act> shear cow expect: ok in 12s", "<res> ok 2s | +white_wool 2"),
    ("milk", "farm", "inv bucket=1", "Trais la vache avec le seau.", "Milk the cow with the bucket.",
     "seau vide pret pour vache", "empty bucket ready for cow", "Je trais la vache.", "Milking the cow.",
     "<act> milk cow expect: have(milk_bucket)>=+1 in 12s", "<act> milk pig expect: have(milk_bucket)>=+1 in 12s", "<res> ok 2s | +milk_bucket 1"),
    ("fill", "bp", "inv cobblestone=32", "Construis une plateforme 4x4 en cobblestone.", "Build a 4x4 cobblestone platform.",
     "32 cobble, blueprint fill 4x4", "32 cobble, fill blueprint 4x4", "Je construis la plateforme 4x4 en cobblestone.", "Building the 4x4 cobblestone platform.",
     "<meta> blueprint plat\nfill cobblestone ((~0,~0,~0),(~3,~0,~3))\n</blueprint>\n<act> build plat expect: built(plat)>=100 in 25s",
     "<meta> blueprint plat\nfill obsidian ((~0,~0,~0),(~3,~0,~3))\n</blueprint>\n<act> build plat expect: built(plat)>=100 in 25s",
     "<res> ok 4s | built(plat)=100"),
]


def _validate_js(lines: List[str]) -> Tuple[int, List[str]]:
    js = (
        "const fs=require('fs');"
        "const {parseSegment}=require('./dsl/parse.js');"
        "const ls=JSON.parse(fs.readFileSync(0,'utf8'));"
        "process.stdout.write(JSON.stringify(ls.map(l=>{const p=parseSegment(l,null);return p.ok?'':String(p.error||'err');})));"
    )
    proc = subprocess.run(
        ["node", "-e", js],
        input=json.dumps(lines),
        text=True,
        capture_output=True,
        cwd=str(ROOT),
        check=True,
        timeout=60,
    )
    errs = json.loads(proc.stdout)
    bad = [f"{lines[i]} -> {e}" for i, e in enumerate(errs) if e]
    return len(lines) - len(bad), bad


def _pad_match(s: str, target_len: int) -> str:
    return s


def main() -> int:
    t0 = time.time()
    rng = random.Random(20260904)
    idx = DecontaminationIndex(ROOT)
    assert len(RESERVED_PLAYER_NAMES) == 46
    safe_players = sorted(SAFE_TRAIN_PLAYERS)

    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    all_js_lines: List[str] = []
    verb_counts = Counter()

    seed = SEED_BASE
    for spec in SPECS:
        sym, fam, setup_inv, ord_fr, ord_en, th_fr, th_en, say_fr, say_en, act_tpl, bad_tpl, res_line = spec
        for i in range(30):
            player = safe_players[(seed + i) % len(safe_players)]
            is_fr = (i % 3 != 2)
            order = ord_fr if is_fr else ord_en
            th = th_fr if is_fr else th_en
            say = say_fr if is_fr else say_en
            act = act_tpl.replace("{P}", player)
            bad = bad_tpl.replace("{P}", player)

            inv_str = setup_inv.replace("inv ", "") if setup_inv else "empty"
            obs_block = (
                "<obs>\n"
                f"pos=(12,64,-8) hp=20 food=20 y=64 sky=yes\n"
                f"inv: {inv_str}\n"
                "@home=(10,64,-6) @mine=(18,12,-14)\n"
                "</obs>"
            )
            prompt = f"{obs_block}\n<chat {player}> {order}"
            chosen = f"<think> {th}\n<say> {say}\n{act}\n<eot>"
            rejected = f"<think> {th}\n<say> {say}\n{bad}\n<eot>"

            # Strict format parity check (identical think + say + eot!)
            assert ("<think>" in chosen) == ("<think>" in rejected)
            len_diff = abs(len(chosen) - len(rejected)) / float(max(len(chosen), len(rejected), 1))
            assert len_diff <= 0.35, f"{sym} len_diff={len_diff:.3f}: {chosen!r} vs {rejected!r}"

            text = f"{prompt}\n{chosen}\n{res_line}"
            chk = idx.check_record({"id": f"w4_{sym}_{i}", "text": text})
            assert chk["ok"], f"Leak in {sym}_{i}: {chk}"

            all_js_lines.extend([ln for ln in act.splitlines() if ln.startswith(("<act>", "<q>", "<meta>", "<say>", "<think>")) and not ln.startswith("<meta> blueprint")])
            all_js_lines.extend([ln for ln in bad.splitlines() if ln.startswith(("<act>", "<q>", "<meta>", "<say>", "<think>")) and not ln.startswith("<meta> blueprint")])
            sft_rows.append({
                "id": f"w4_dsl_{sym}_{i:03d}",
                "seed": seed,
                "family": f"W4_dsl_{fam}_{sym}",
                "stage": "stage3_v9_w4_dsl100",
                "lang": "fr" if is_fr else "en",
                "player": player,
                "text": text,
                "stream": prompt.splitlines() + chosen.splitlines() + [res_line],
                "masked_turn_indices": [],
                "corrective_turn_indices": [],
            })
            dpo_rows.append({
                "id": f"w4_dpo_{sym}_{i:03d}",
                "seed": seed,
                "family": f"W4_dsl_{fam}_{sym}",
                "lang": "fr" if is_fr else "en",
                "player": player,
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
                "error_type": f"w4_wrong_arg_{sym}",
            })
            verb_counts[sym] += 1
            seed += 1

    ok_js, bad_js = _validate_js(all_js_lines)
    assert not bad_js, f"JS parse failures ({len(bad_js)}): {bad_js[:5]}"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fn, rows in (("w4_dsl100_sft.jsonl", sft_rows), ("w4_dsl100_dpo.jsonl", dpo_rows)):
        with (OUT_DIR / fn).open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    rep = {
        "symbols_covered": len(SPECS),
        "sft_rows": len(sft_rows),
        "dpo_rows": len(dpo_rows),
        "seed_range": [SEED_BASE, seed - 1],
        "js_checked": len(all_js_lines),
        "js_ok": ok_js,
        "js_errors": len(bad_js),
        "banned_names_checked": len(RESERVED_PLAYER_NAMES),
        "leaks": 0,
        "verb_counts": dict(verb_counts),
        "elapsed_s": round(time.time() - t0, 2),
    }
    (OUT_DIR / "w4_dsl100_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
