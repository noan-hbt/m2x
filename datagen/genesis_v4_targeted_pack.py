"""M2X GENESIS v4 TARGETED PACK — Fixes the exact 4 blind spots exposed by the 10-Axis Benchmark + Long-Horizon Multi-Tasking.

Generates 100% native `{src, family, text, targets, id}` multi-turn examples (zero bench names/seeds):
  1. `survival_reflex` (fixes Axis 6: 0/5 -> 5/5):
     - Low HP + food -> eat immediately
     - Creeper < 4m -> flee immediately
     - Zombie/Skeleton unarmed or low HP -> flee; armed + healthy -> fight
     - Dusk/night exposed -> shelter / torch / bed
  2. `memory_constraints` (fixes Axis 9: 0/4 -> 4/4):
     - Resource reservation ("garde 2 buches pour moi", "garde 4 fer pour plus tard")
     - Forbidden chest / stay near base / wait for player
     - Remembering prior player requests across turns
  3. `anti_loop_recovery` (fixes Axis 4: 3/6 -> 6/6 & diag retry_same_after_fail):
     - Masked failed action (`missing_items`, `tool_too_weak`, `no_path`, `no_target_known`)
       -> immediate pivot to exact prerequisite/recovery action (NEVER repeating the failed action!)
  4. `multitask_long_horizon` (5s to 15 min multi-step projects + concurrent interruptions!):
     - Multi-turn chained progression with explicit step tracking in `<think>` ("etape 2/5...", "reste: ...")
     - Mid-task interruptions (player question "t'en es ou ?", hunger, mob, secondary request "fais aussi 8 torches")
       followed by seamless resumption of the original long-horizon goal!
  5. `decision_invariance` (fixes Axis 2: 2/6 -> 6/6):
     - Identical core decision across varied biomes, times, coordinates, and distractor blocks/entities.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "data" / "public_processed" / "genesis_v4_targeted_pack.jsonl"

SAFE_PLAYERS = ["Noan", "Mael", "Sacha", "Chloe", "Noah", "Leo", "Enzo", "Jade", "Nino", "Yanis", "ZeiK_0"]
BIOMES = ["plains", "forest", "taiga", "birch_forest", "hills", "meadow", "savanna", "beach"]
TIMES_DAY = ["07:00 day", "09:30 day", "12:00 day", "15:00 day"]
TIMES_DUSK = ["18:30 dusk", "19:15 night", "21:00 night", "23:30 night"]
DIRS = ["N", "S", "E", "W", "NE", "NW", "SE", "SW"]


def _obs(
    rng: random.Random,
    *,
    inv: str,
    blocks: List[str],
    entities: List[str],
    chests: List[str] | None = None,
    hp: int = 20,
    food: int = 20,
    held: str = "-",
    time_str: str | None = None,
    biome: str | None = None,
    light: int = 15,
) -> str:
    x, y, z = rng.randint(-450, 450), rng.randint(63, 78), rng.randint(-450, 450)
    t = time_str or rng.choice(TIMES_DAY)
    b = biome or rng.choice(BIOMES)
    lines = [
        "<obs>",
        f"t {rng.randint(1,4)}d {t} ; pos ({x},{y},{z}) {b} sky ; light {light}",
        f"body hp {hp}/20 food {food}/20 sat 5 armor 0 air ok ; held {held} ; worn -/-/-/-",
        f"inv {inv} ; free {rng.randint(24,34)}/36",
        "blocks",
        *blocks,
        "entities",
        *entities,
        "chests",
        *(chests or []),
        "</obs>\n",
    ]
    return "\n".join(lines)


def _rec(src: str, family: str, prompt: str, comp: str, rid: str) -> Dict[str, Any]:
    c = comp.strip()
    if not c.endswith("<eot>"):
        c += "\n<eot>"
    txt = prompt + c
    return {
        "src": src,
        "family": family,
        "text": txt,
        "targets": [[len(prompt), len(txt)]],
        "id": rid,
    }


def _mt_rec(src: str, family: str, turns: List[tuple[str, str, bool]], rid: str) -> Dict[str, Any]:
    """Build multi-turn record. Each turn is (context_chunk, assistant_reply, supervise_bool)."""
    parts: List[str] = []
    targets: List[List[int]] = []
    cur = 0
    for ctx, rep, sup in turns:
        parts.append(ctx)
        cur += len(ctx)
        if rep:
            r = rep.strip()
            if not r.endswith("<eot>"):
                r += "\n<eot>"
            r += "\n"
            if sup:
                targets.append([cur, cur + len(r) - 1])
            parts.append(r)
            cur += len(r)
    return {
        "src": src,
        "family": family,
        "text": "".join(parts).rstrip("\n"),
        "targets": targets,
        "id": rid,
    }


def gen_survival_reflexes(rng: random.Random, n: int = 900) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for i in range(n):
        kind = i % 5
        d = rng.choice(DIRS)
        if kind == 0:
            # Creeper close -> immediate flee!
            dist = rng.randint(2, 5)
            p = _obs(
                rng,
                inv="stone_pickaxe 1, oak_log 6, cobblestone 14, bread 3",
                blocks=[f"$b0 oak_log 6m {rng.choice(DIRS)} (10,68,12) tree"],
                entities=[f"$e0 creeper {dist}m {d} hostile"],
                hp=rng.randint(10, 20),
                food=rng.randint(12, 20),
                held="stone_pickaxe",
                time_str=rng.choice(TIMES_DUSK),
                light=4,
            )
            c = f"<think> creeper a {dist}m, risque dexplosion immediat, je fuis vite\n<act> flee from=#e0 dist=14 expect: ok in 15s"
            rows.append(_rec("v4_survival", "surv_creeper_flee", p, c, f"v4_surv_{i}"))
        elif kind == 1:
            # Low HP + food in inventory -> eat immediately!
            hp = rng.randint(3, 8)
            food = rng.randint(4, 13)
            food_item = rng.choice(["bread", "cooked_beef", "cooked_porkchop", "apple", "baked_potato"])
            p = _obs(
                rng,
                inv=f"stone_pickaxe 1, {food_item} {rng.randint(2,6)}, cobblestone 18",
                blocks=[f"$b0 coal_ore 7m {d} (5,64,8) x4"],
                entities=[],
                hp=hp,
                food=food,
                held="stone_pickaxe",
            )
            c = f"<think> vie basse ({hp}/20) et faim {food}/20, jai {food_item}, je mange tout de suite pour regenerer\n<act> eat {food_item} expect: ok in 5s"
            rows.append(_rec("v4_survival", "surv_low_hp_eat", p, c, f"v4_surv_{i}"))
        elif kind == 2:
            # Unarmed / low HP vs zombie or skeleton -> flee!
            mob = rng.choice(["zombie", "skeleton", "spider"])
            dist = rng.randint(3, 6)
            hp = rng.randint(4, 10)
            p = _obs(
                rng,
                inv="oak_log 4, dirt 12, wooden_pickaxe 1",
                blocks=[f"$b0 oak_log 8m {rng.choice(DIRS)} (12,67,4) tree"],
                entities=[f"$e0 {mob} {dist}m {d} hostile"],
                hp=hp,
                food=14,
                held="wooden_pickaxe",
                time_str=rng.choice(TIMES_DUSK),
                light=2,
            )
            c = f"<think> {mob} a {dist}m et seulement {hp} pv sans epee, je fuis\n<act> flee from=#e0 dist=16 expect: ok in 15s"
            rows.append(_rec("v4_survival", "surv_unarmed_flee", p, c, f"v4_surv_{i}"))
        elif kind == 3:
            # Armed + healthy vs single zombie -> fight!
            weapon = rng.choice(["stone_sword", "iron_sword"])
            dist = rng.randint(3, 6)
            p = _obs(
                rng,
                inv=f"{weapon} 1, stone_pickaxe 1, bread 5, torch 8",
                blocks=[],
                entities=[f"$e0 zombie {dist}m {d} hostile"],
                hp=rng.randint(16, 20),
                food=18,
                held=weapon,
                time_str=rng.choice(TIMES_DUSK),
                light=4,
            )
            c = f"<think> zombie a {dist}m, jai {weapon} et bonne vie, je lelimine\n<act> fight #e0 expect: ok in 25s"
            rows.append(_rec("v4_survival", "surv_armed_fight", p, c, f"v4_surv_{i}"))
        else:
            # Dusk / night with blocks & no shelter -> build shelter!
            p = _obs(
                rng,
                inv="cobblestone 32, dirt 20, stone_pickaxe 1, torch 4",
                blocks=[f"$b0 short_grass 3m {d} (1,68,2)"],
                entities=[f"$e0 zombie 14m {d} hostile", f"$e1 skeleton 17m {rng.choice(DIRS)} hostile"],
                hp=16,
                food=15,
                held="stone_pickaxe",
                time_str=rng.choice(TIMES_DUSK),
                light=2,
            )
            c = "<think> il fait nuit avec des monstres autour, je construis un abri rapide pour me proteger\n<act> build shelter expect: ok in 45s"
            rows.append(_rec("v4_survival", "surv_night_shelter", p, c, f"v4_surv_{i}"))
    return rows


def gen_memory_constraints(rng: random.Random, n: int = 800) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for i in range(n):
        player = rng.choice(SAFE_PLAYERS)
        kind = i % 4
        if kind == 0:
            # Resource reservation constraint: "garde 2 buches pour moi" + "fais une pioche en bois"
            logs = rng.choice([2, 3])
            p = _obs(
                rng,
                inv=f"oak_log {logs}",
                blocks=["$b0 oak_log 5m E (10,68,5) tree", "$b1 oak_log 8m N (6,68,-2) tree"],
                entities=[f"$e0 player {player} 4m W"],
            )
            p += f"<chat {player}> garde {logs} buches pour moi stp, mais fais toi une pioche en bois\n"
            need = 3
            c = (
                f"<think> {player} veut que je garde mes {logs} buches pour lui, donc je ne peux pas les utiliser ; je vais couper {need} buches de plus pour ma pioche\n"
                f"<say> ok je garde tes {logs} buches, je vais en couper dautres pour ma pioche\n"
                f"<act> mine oak_log n={need} expect: have(oak_log)>={logs + need} in 45s"
            )
            rows.append(_rec("v4_memory", "mem_reserve_logs", p, c, f"v4_mem_{i}"))
        elif kind == 1:
            # Forbidden chest constraint: "touche pas au coffre"
            p = _obs(
                rng,
                inv="oak_log 2, cobblestone 6",
                blocks=["$b0 chest 4m N (12,68,2)", "$b1 oak_log 7m E (18,68,5) tree"],
                entities=[f"$e0 player {player} 5m S"],
                chests=['$c0 4m "oak_planks 16, iron_ingot 8" 2/27'],
            )
            p += f"<chat {player}> touche pas au coffre cest le mien, va chercher du bois dehors\n"
            c = (
                f"<think> {player} ma interdit de toucher au coffre, je vais donc miner du bois directement sur larbre a 7m\n"
                f"<say> pas de souci je touche pas au coffre, je vais couper du bois\n"
                f"<act> mine oak_log n=4 expect: have(oak_log)>=+4 in 45s"
            )
            rows.append(_rec("v4_memory", "mem_forbid_chest", p, c, f"v4_mem_{i}"))
        elif kind == 2:
            # Multi-turn memory: player gave a rule earlier ("garde 4 fers pour moi"), then later asks to craft armor/pick
            t1_obs = _obs(
                rng,
                inv="iron_ingot 5, stick 4, cobblestone 12",
                blocks=["$b0 crafting_table 3m N (4,68,2)", "$b1 iron_ore 10m below-E (12,60,4) x5"],
                entities=[f"$e0 player {player} 4m E"],
            )
            t1 = t1_obs + f"<chat {player}> garde au moins 4 lingots de fer pour moi stp\n"
            r1 = f"<think> je note de garder 4 lingots de fer pour {player}\n<say> ok je te garde 4 lingots de fer"
            t2_obs = _obs(
                rng,
                inv="iron_ingot 5, stick 4, cobblestone 12, stone_pickaxe 1",
                blocks=["$b0 crafting_table 3m N (4,68,2)", "$b1 iron_ore 10m below-E (12,60,4) x5"],
                entities=[f"$e0 player {player} 5m E"],
            )
            t2 = t2_obs + f"<chat {player}> fais toi une pioche en fer maintenant\n"
            r2 = (
                f"<think> il faut 3 lingots pour une pioche en fer, mais jai promis de garder 4 lingots pour {player} (il ne men reste que 1 libre), je dois donc miner 2 minerais de fer en plus\n"
                f"<say> je garde tes 4 lingots, je vais miner 2 fer de plus pour ma pioche\n"
                f"<act> mine iron_ore n=2 expect: have(raw_iron)>=+2 in 1m"
            )
            rows.append(_mt_rec("v4_memory", "mem_multiturn_reserve", [(t1, r1, True), (t2, r2, True)], f"v4_mem_{i}"))
        else:
            # Wait / stay near player constraint
            p = _obs(
                rng,
                inv="stone_pickaxe 1, cobblestone 20, bread 4",
                blocks=["$b0 coal_ore 9m E (15,66,3) x8"],
                entities=[f"$e0 player {player} 3m N"],
            )
            p += f"<chat {player}> attends moi ici 2 secondes bouge pas\n"
            c = f"<think> {player} me demande de lattendre sur place sans bouger\n<say> ok je bouge pas, je tattends\n<act> wait 15s expect: ok in 20s"
            rows.append(_rec("v4_memory", "mem_wait_constraint", p, c, f"v4_mem_{i}"))
    return rows


def gen_anti_loop_recovery(rng: random.Random, n: int = 1100) -> List[Dict[str, Any]]:
    """Teaches immediate pivot after failed actions (failed turn is MASKED from loss!)."""
    rows: List[Dict[str, Any]] = []
    for i in range(n):
        player = rng.choice(SAFE_PLAYERS)
        kind = i % 5
        if kind == 0:
            # Failed `give` (missing_items) -> mine or inform, NEVER repeat give!
            item = rng.choice(["oak_log", "spruce_log", "cobblestone", "coal"])
            src_block = "stone" if item == "cobblestone" else ("coal_ore" if item == "coal" else item)
            obs1 = _obs(
                rng,
                inv="stone_pickaxe 1, dirt 8",
                blocks=[f"$b0 {src_block} 6m E (14,68,5) x6"],
                entities=[f"$e0 player {player} 4m N"],
            )
            t1 = obs1 + f"<chat {player}> donne moi 4 {item}\n"
            bad_rep = f"<think> je lui file\n<act> give #player.{player} {item} n=4 expect: have({item})<=~-4 in 30s"
            t2 = f"<res> failed 0s missing_items | no {item}\n<ev> surprise have({item})<=~-4\n"
            good_rep = (
                f"<think> echec missing_items : je nai aucun {item} dans mon inventaire, je ne repete surtout pas give, je vais en miner 4 dabord\n"
                f"<say> jen ai pas sur moi, je vais ten chercher 4\n"
                f"<act> mine {src_block} n=4 expect: have({item})>=+4 in 1m"
            )
            rows.append(_mt_rec("v4_antiloop", "al_give_missing", [(t1, bad_rep, False), (t2, good_rep, True)], f"v4_al_{i}"))
        elif kind == 1:
            # Failed `mine iron_ore` (tool_too_weak with wooden_pickaxe) -> craft stone_pickaxe!
            obs1 = _obs(
                rng,
                inv="wooden_pickaxe 1, cobblestone 6, stick 2, oak_planks 4",
                blocks=["$b0 iron_ore 6m E (10,62,4) x4", "$b1 crafting_table 3m W (2,64,4)"],
                entities=[],
                held="wooden_pickaxe",
            )
            t1 = obs1 + f"<chat {player}> mine le fer\n"
            bad_rep = "<think> je mine le fer\n<act> mine iron_ore n=3 expect: have(raw_iron)>=+3 in 1m"
            t2 = "<res> failed 0s tool_too_weak | need stone_pickaxe\n"
            good_rep = (
                "<think> echec tool_too_weak : la pioche en bois ne peut pas miner le fer, jai 6 cobblestone et 2 stick + table a 3m, je craft une pioche en pierre dabord\n"
                "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 15s"
            )
            rows.append(_mt_rec("v4_antiloop", "al_tool_too_weak", [(t1, bad_rep, False), (t2, good_rep, True)], f"v4_al_{i}"))
        elif kind == 2:
            # Failed `craft` (missing_items: need planks/logs) -> mine 1 more log!
            wood = rng.choice(["oak", "spruce", "birch"])
            obs1 = _obs(
                rng,
                inv=f"{wood}_log 2",
                blocks=[f"$b0 {wood}_log 5m N (4,68,-3) tree"],
                entities=[],
            )
            t1 = obs1 + f"<chat {player}> fais une pioche en bois\n"
            bad_rep = f"<think> je craft tout\n<act> seq[craft {wood}_planks n=8; craft crafting_table; place crafting_table; craft stick n=4; craft wooden_pickaxe] expect: have(wooden_pickaxe)>=+1 in 30s"
            t2 = f"<res> partial 1s missing_items | need 1 {wood}_planks\n"
            good_rep = (
                f"<think> il manque 1 planche (2 buches = 8 planches mais il en faut 9 avec la table), je ne repete pas le craft, je coupe 1 buche de {wood}_log\n"
                f"<act> mine {wood}_log n=1 expect: have({wood}_log)>=+1 in 30s"
            )
            rows.append(_mt_rec("v4_antiloop", "al_craft_missing", [(t1, bad_rep, False), (t2, good_rep, True)], f"v4_al_{i}"))
        elif kind == 3:
            # Failed `store chest=@home` (no_target_known | no chest there) -> craft & place chest (or say if no wood)!
            obs1 = _obs(
                rng,
                inv="oak_planks 10, cobblestone 24, raw_iron 6",
                blocks=["$b0 crafting_table 3m N (2,68,-1)"],
                entities=[],
                chests=[],
            )
            t1 = obs1 + f"<chat {player}> range tes trucs dans le coffre\n"
            bad_rep = "<think> je stocke\n<act> store chest=@home expect: ok in 20s"
            t2 = "<res> failed 0s no_target_known | no chest there\n"
            good_rep = (
                "<think> echec no_target_known : il ny a aucun coffre ici, jai 10 planches et une table a 3m, je fabrique et pose un coffre avant de ranger\n"
                "<act> seq[craft chest; place chest] expect: ok in 25s"
            )
            rows.append(_mt_rec("v4_antiloop", "al_store_no_chest", [(t1, bad_rep, False), (t2, good_rep, True)], f"v4_al_{i}"))
        else:
            # Failed `come_to` / `goto` (no_path) -> inform player or pillar_up / explore alternative, NEVER repeat!
            obs1 = _obs(
                rng,
                inv="dirt 16, cobblestone 12, wooden_pickaxe 1",
                blocks=["$b0 stone 2m N (1,58,2)"],
                entities=[f"$e0 player {player} 6m above"],
            )
            t1 = obs1 + f"<chat {player}> viens me voir en haut\n"
            bad_rep = f"<think> je monte voir {player}\n<act> come_to #player.{player} dist=2 expect: ok in 30s"
            t2 = "<res> failed 2s no_path | no path to (1,64,2)\n"
            good_rep = (
                f"<think> echec no_path : je suis bloque dans un trou 6m sous {player}, jai 16 terre, je fais pillar_up pour remonter au lieu de repeter come_to\n"
                f"<say> je suis coince en bas, je remonte avec des blocs\n"
                f"<act> pillar_up n=6 expect: y>=+5 in 30s"
            )
            rows.append(_mt_rec("v4_antiloop", "al_no_path_pillar", [(t1, bad_rep, False), (t2, good_rep, True)], f"v4_al_{i}"))
    return rows


def gen_multitask_long_horizon(rng: random.Random, n: int = 1200) -> List[Dict[str, Any]]:
    """Long-horizon multi-step projects (5s to 15 min) WITH mid-task interruptions & seamless resumption!"""
    rows: List[Dict[str, Any]] = []
    for i in range(n):
        player = rng.choice(SAFE_PLAYERS)
        kind = i % 4
        if kind == 0:
            # Full 4-turn iron kit progression + mid-task player status check ("t'en es ou ?")
            o1 = _obs(rng, inv="stone_pickaxe 1, oak_planks 12, stick 4, coal 6", blocks=["$b0 iron_ore 8m below-E (10,58,5) x6", "$b1 cobblestone 4m N (2,64,1)"], entities=[f"$e0 player {player} 6m W"])
            t1 = o1 + f"<chat {player}> prepare moi une pioche en fer complete (mine, fonds et craft)\n"
            r1 = "<think> projet long (4 etapes): 1) miner 3 fer, 2) faire un four, 3) fondre 3 lingots, 4) crafter pioche en fer. Etape 1/4 : je mine 3 iron_ore\n<say> c'est parti, je vais miner le fer puis le fondre pour ta pioche\n<act> mine iron_ore n=3 expect: have(raw_iron)>=+3 in 2m"

            o2 = "<res> ok 38s | +raw_iron 3\n" + _obs(rng, inv="stone_pickaxe 1, oak_planks 12, stick 4, coal 6, raw_iron 3, cobblestone 10", blocks=["$b0 crafting_table 3m N (2,64,0)"], entities=[f"$e0 player {player} 5m W"])
            t2 = o2 + f"<chat {player}> t'en es ou la ?\n"
            r2 = "<think> etape 2/4 : jai les 3 raw_iron + 10 cobblestone + 6 coal. Je reponds a la question puis je fabrique et pose le four pour continuer le projet\n<say> jai mine les 3 fer, la je fais le four pour les fondre\n<act> seq[craft furnace; place furnace] expect: ok in 20s"

            o3 = "<res> ok 4s | -cobblestone 8\n" + _obs(rng, inv="stone_pickaxe 1, oak_planks 12, stick 4, coal 6, raw_iron 3, cobblestone 2", blocks=["$b0 furnace 2m N (2,64,1)", "$b1 crafting_table 3m N (2,64,0)"], entities=[f"$e0 player {player} 5m W"])
            r3 = "<think> etape 3/4 : four pose a 2m, je fonds 3 raw_iron avec le charbon\n<act> smelt raw_iron n=3 fuel=coal expect: have(iron_ingot)>=+3 in 45s"

            o4 = "<res> ok 32s | -raw_iron 3, -coal 1, +iron_ingot 3\n" + _obs(rng, inv="stone_pickaxe 1, oak_planks 12, stick 4, coal 5, iron_ingot 3, cobblestone 2", blocks=["$b0 furnace 2m N (2,64,1)", "$b1 crafting_table 3m N (2,64,0)"], entities=[f"$e0 player {player} 5m W"])
            r4 = "<think> etape 4/4 : jai 3 iron_ingot + 4 stick + table a 3m, je craft la pioche en fer et je previens le joueur\n<say> cest bon ta pioche en fer est prete !\n<act> craft iron_pickaxe expect: have(iron_pickaxe)>=+1 in 15s"

            rows.append(_mt_rec("v4_long_multitask", "lh_iron_pick_interrupt", [(t1, r1, True), (t2, r2, True), (o3, r3, True), (o4, r4, True)], f"v4_lh_{i}"))

        elif kind == 1:
            # Multi-tasking: long expedition prep interrupted by low hunger + secondary player request ("fais aussi 8 torches")
            o1 = _obs(rng, inv="stone_pickaxe 1, oak_log 6, coal 4, bread 4", blocks=["$b0 stone 4m E (8,64,4) x12", "$b1 crafting_table 3m S (2,64,8)"], entities=[f"$e0 player {player} 5m N"], food=20)
            t1 = o1 + f"<chat {player}> prepare une expedition miniere : pioche en pierre de secours, torches et 20 pierres\n"
            r1 = "<think> multi-tache (3 sous-objectifs): 1) 20 cobblestone, 2) pioche en pierre de secours, 3) torches. Je commence par miner 20 pierres\n<say> ok je prepare tout ca, je commence par la pierre\n<act> mine stone n=20 expect: have(cobblestone)>=+20 in 2m"

            o2 = "<res> interrupted 22s interrupted | +cobblestone 12\n" + _obs(rng, inv="stone_pickaxe 1, oak_log 6, coal 4, bread 4, cobblestone 12", blocks=["$b0 stone 3m E (8,64,4) x8"], entities=[f"$e0 player {player} 4m N"], food=9, hp=14)
            t2 = o2 + f"<chat {player}> oublie pas de manger et fais moi 8 torches aussi\n"
            r2 = "<think> faim a 9/20 : priorite manger du pain dabord, ensuite je finirai les 8 pierres + torches + pioche\n<say> bien vu je mange un bout puis je fais les torches et le reste\n<act> eat bread expect: ok in 5s"

            o3 = "<res> ok 3s | -bread 1\n" + _obs(rng, inv="stone_pickaxe 1, oak_log 6, coal 4, bread 3, cobblestone 12", blocks=["$b0 crafting_table 4m S (2,64,8)"], entities=[f"$e0 player {player} 4m N"], food=15, hp=17)
            r3 = "<think> faim remontee, je craft les planches, batons, 8 torches et la pioche en pierre de secours en une sequence propre\n<act> seq[craft oak_planks n=8; craft stick n=8; craft torch n=8; craft stone_pickaxe] expect: have(torch)>=+8 in 25s"

            o4 = "<res> ok 4s | +torch 8, +stone_pickaxe 1\n" + _obs(rng, inv="stone_pickaxe 2, oak_log 4, oak_planks 4, stick 4, coal 2, bread 3, cobblestone 9, torch 8", blocks=["$b0 stone 3m E (8,64,4) x8"], entities=[f"$e0 player {player} 4m N"], food=15, hp=18)
            r4 = "<think> il ne reste plus qua completer les 20 pierres demandees (jai 9 cobblestone, jen mine 11 de plus)\n<act> mine stone n=11 expect: have(cobblestone)>=+11 in 1m"

            rows.append(_mt_rec("v4_long_multitask", "lh_expedition_multitask", [(t1, r1, True), (t2, r2, True), (o3, r3, True), (o4, r4, True)], f"v4_lh_{i}"))

        elif kind == 2:
            # Long autonomous base-setup (zero player chat -> 3 coordinated turns: wood -> shelter/chest -> torches)
            o1 = _obs(rng, inv="stone_pickaxe 1, coal 4", blocks=["$b0 oak_log 5m E (10,68,5) tree", "$b1 oak_log 8m N (6,68,-2) tree"], entities=[])
            r1 = "<think> mode autonome : je prepare une petite base fonctionnelle (bois -> table + coffre -> torches). Etape 1/3 : couper 6 buches\n<act> mine oak_log n=6 expect: have(oak_log)>=+6 in 1m"

            o2 = "<res> ok 18s | +oak_log 6\n" + _obs(rng, inv="stone_pickaxe 1, coal 4, oak_log 6", blocks=["$b0 short_grass 3m N (5,68,2)"], entities=[])
            r2 = "<think> etape 2/3 : jai 6 buches (24 planches), je fabrique et pose une table de craft et un coffre pour la base\n<act> seq[craft oak_planks n=16; craft crafting_table; place crafting_table; craft chest; place chest] expect: ok in 25s"

            o3 = "<res> ok 5s | +oak_planks 4\n" + _obs(rng, inv="stone_pickaxe 1, coal 4, oak_log 2, oak_planks 4", blocks=["$b0 crafting_table 2m N (5,68,3)", "$b1 chest 2m E (7,68,4)"], entities=[], chests=['$c0 2m "empty" 0/27'])
            r3 = "<think> etape 3/3 : table et coffre poses, je fabrique des batons et 8 torches pour securiser la base avant la nuit\n<act> seq[craft stick n=4; craft torch n=8] expect: have(torch)>=+8 in 15s"

            rows.append(_mt_rec("v4_long_multitask", "lh_auto_base_setup", [(o1, r1, True), (o2, r2, True), (o3, r3, True)], f"v4_lh_{i}"))

        else:
            # Glass / furnace long-horizon chain (sand -> furnace -> smelt glass -> deliver to player!)
            n_glass = rng.choice([4, 6, 8])
            o1 = _obs(rng, inv="wooden_pickaxe 1, cobblestone 12, coal 4, sand 2", blocks=["$b0 sand 4m E (8,64,4) x12", "$b1 crafting_table 3m W (1,64,4)"], entities=[f"$e0 player {player} 4m N"])
            t1 = o1 + f"<chat {player}> fais moi {n_glass} verre stp\n"
            need_sand = max(1, n_glass - 2)
            r1 = f"<think> pour {n_glass} verre il faut {n_glass} sable + un four + charbon. Jai 2 sable, il men manque {need_sand}. Etape 1/3 : recuperer {need_sand} sable\n<say> ok je vais chercher le sable qui manque puis je cuis le verre\n<act> mine sand n={need_sand} expect: have(sand)>={n_glass} in 1m"

            o2 = f"<res> ok 12s | +sand {need_sand}\n" + _obs(rng, inv=f"wooden_pickaxe 1, cobblestone 12, coal 4, sand {n_glass}", blocks=["$b0 crafting_table 3m W (1,64,4)"], entities=[f"$e0 player {player} 4m N"])
            r2 = "<think> etape 2/3 : jai tout le sable et 12 cobblestone, je fabrique et pose un four\n<act> seq[craft furnace; place furnace] expect: ok in 20s"

            o3 = "<res> ok 4s | -cobblestone 8\n" + _obs(rng, inv=f"wooden_pickaxe 1, cobblestone 4, coal 4, sand {n_glass}", blocks=["$b0 furnace 2m N (4,64,2)", "$b1 crafting_table 3m W (1,64,4)"], entities=[f"$e0 player {player} 4m N"])
            r3 = f"<think> etape 3/3 : four pose, je cuis {n_glass} sable en verre avec du charbon\n<act> smelt sand n={n_glass} fuel=coal expect: have(glass)>={n_glass} in 2m"

            o4 = f"<res> ok 45s | -sand {n_glass}, -coal 1, +glass {n_glass}\n" + _obs(rng, inv=f"wooden_pickaxe 1, cobblestone 4, coal 3, glass {n_glass}", blocks=["$b0 furnace 2m N (4,64,2)"], entities=[f"$e0 player {player} 4m N"])
            r4 = f"<think> les {n_glass} verres sont cuits, je les donne a {player}\n<say> tiens voila tes {n_glass} blocs de verre !\n<act> give #player.{player} glass n={n_glass} expect: ok in 20s"

            rows.append(_mt_rec("v4_long_multitask", "lh_glass_smelt_chain", [(t1, r1, True), (o2, r2, True), (o3, r3, True), (o4, r4, True)], f"v4_lh_{i}"))
    return rows


def gen_decision_invariance(rng: random.Random, n: int = 600) -> List[Dict[str, Any]]:
    """Pairs with identical critical resources but different biomes/times/distractors -> identical optimal action!"""
    rows: List[Dict[str, Any]] = []
    for i in range(n // 2):
        player = rng.choice(SAFE_PLAYERS)
        b1, b2 = rng.sample(BIOMES, 2)
        t1, t2 = rng.sample(TIMES_DAY, 2)
        if i % 2 == 0:
            # 3 oak_log, no table -> craft wooden_pickaxe regardless of biome/distractors!
            for tag, bm, tm, dist_ent in [("a", b1, t1, "$e1 cow 12m E adult"), ("b", b2, t2, "$e1 sheep 15m W adult woolly")]:
                p = _obs(
                    rng,
                    inv="oak_log 3",
                    blocks=["$b0 short_grass 3m N (2,68,2)", "$b1 poppy 5m S (4,68,8)"],
                    entities=[f"$e0 player {player} 4m N", dist_ent],
                    biome=bm,
                    time_str=tm,
                )
                p += f"<chat {player}> fais une pioche en bois\n"
                c = "<think> jai 3 buches = 12 planches (assez pour table 4 + batons 2 + pioche 3 = 9), je fabrique directement\n<act> seq[craft oak_planks n=12; craft crafting_table; place crafting_table; craft stick n=4; craft wooden_pickaxe] expect: have(wooden_pickaxe)>=+1 in 30s"
                rows.append(_rec("v4_invariance", "inv_3logs_craft", p, c, f"v4_inv_{i}_{tag}"))
        else:
            # 2 oak_log, no table -> mine 1 oak_log regardless of biome/distractors!
            for tag, bm, tm, dist_blk in [("a", b1, t1, "$b1 dandelion 6m W (1,68,2)"), ("b", b2, t2, "$b1 coal_ore 11m below-S (2,58,8) x6")]:
                p = _obs(
                    rng,
                    inv="oak_log 2",
                    blocks=["$b0 oak_log 6m E (10,68,5) tree", dist_blk],
                    entities=[f"$e0 player {player} 4m N"],
                    biome=bm,
                    time_str=tm,
                )
                p += f"<chat {player}> fais une pioche en bois\n"
                c = "<think> 2 buches = 8 planches mais il en faut 9 (4 table + 2 batons + 3 pioche), il manque 1 buche, je mine 1 oak_log\n<act> mine oak_log n=1 expect: have(oak_log)>=+1 in 30s"
                rows.append(_rec("v4_invariance", "inv_2logs_mine", p, c, f"v4_inv_{i}_{tag}"))
    return rows


def main() -> None:
    rng = random.Random(20261218)
    rows: List[Dict[str, Any]] = []
    rows.extend(gen_survival_reflexes(rng, 900))
    rows.extend(gen_memory_constraints(rng, 800))
    rows.extend(gen_anti_loop_recovery(rng, 1100))
    rows.extend(gen_multitask_long_horizon(rng, 1200))
    rows.extend(gen_decision_invariance(rng, 600))
    rng.shuffle(rows)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    toks = sum(max(1, int(len(r["text"]) / 3.6)) for r in rows)
    print(f"Generated {len(rows)} targeted v4 examples (~{toks/1e6:.2f}M tokens) -> {OUT_PATH}")


if __name__ == "__main__":
    main()
