"""Data engine: exact Minecraft 1.21.11 knowledge records from `sim/data/mc.json` (design §5.1).

Generates verified French/English Q&A and fact cards (recipes, multi-item craft math, smelting, fuel math,
block drops & required tools, food/weapon/armor comparisons, mobs, stack sizes, tags) for the `knowledge` pool
(`data/know/*.jsonl`, `kind: "text"` in `sft/mix.json`).

    sim/.venv/Scripts/python datagen/knowledge.py --out ../m2x/data/know/mc_knowledge_v1.jsonl

v2 (DATA_V2.md §4, beyond recipes, French): mobs, animals/breeding, villagers, ore layers, tool tiers/durability,
fastest tools, light levels, food rankings, enchantments, potions, biomes and curated survival mechanics
(`mc_facts.py`). Exact values come from `sim/data/mc.json` and minecraft-data 1.21.11 (`node_modules/minecraft-data`).

    sim/.venv/Scripts/python datagen/knowledge.py --v2      # -> data/know/mc_knowledge_v2.jsonl
"""
import argparse
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MC = json.load(open(os.path.join(ROOT, "sim", "data", "mc.json"), encoding="utf-8"))

SLOTS_FR = ["casque", "plastron", "jambieres", "bottes"]


def fmt_in(ins):
    return ", ".join(f"{n} {it}" for it, n in ins)


def generate(seed=42):
    rng = random.Random(seed)
    rows = []
    idx = 0

    def add(kind, text):
        nonlocal idx
        idx += 1
        rows.append(dict(family="knowledge", task=dict(kind=kind, seed=seed + idx), ok=True, text=text))

    # 1. Recipes (all unique recipes + batch-quantity math variants)
    seen_out = {}
    for r in MC["recipes"]:
        out = r["out"]
        seen_out[out] = seen_out.get(out, 0) + 1
        if seen_out[out] > 3:
            continue
        need = fmt_in(r["in"])
        where = "sur une table de craft (3x3)" if r["table"] else "dans linventaire (2x2)"
        q = rng.choice([
            f"Recette Minecraft 1.21 : comment craft {r['n']} {out} ?",
            f"Quest-ce quil faut pour fabriquer {out} ?",
            f"Comment fabriquer {out} dans Minecraft ?",
            f"Minecraft crafting recipe for {out}:",
        ])
        a = f"Pour {r['n']} {out}, il faut {need} ({where})."
        add("recipe", f"{q}\n{a}")
        # Scaled batch math card for common multi-craft recipes
        if seen_out[out] == 1 and r["n"] <= 8:
            mult = rng.choice([2, 3, 4, 8])
            scaled = fmt_in([(it, n * mult) for it, n in r["in"]])
            add("recipe_math", f"Combien dingredients faut-il pour craft {r['n'] * mult} {out} ?\n"
                               f"Il faut {scaled} ({where}, soit {mult} crafts de {r['n']}).")

    # 2. Smelting / blast / smoker + fuel math
    for inp, out, is_food, is_ore in MC["smelt"]:
        extra = " (2x plus rapide au fumoir / smoker)" if is_food else (" (2x plus rapide au haut fourneau / blast_furnace)" if is_ore else "")
        q = rng.choice([
            f"Que donne {inp} dans un four ?",
            f"Comment obtenir {out} par cuisson ?",
            f"Quel bloc ou four utiliser pour cuire {inp} ?",
        ])
        add("smelt", f"{q}\nCuire {inp} donne {out}{extra}.")
        qty = rng.choice([8, 12, 16, 24, 32, 64])
        coals = math.ceil(qty / 8)
        add("smelt_math", f"Combien de charbon (coal) faut-il pour cuire {qty} {inp} en {out} ?\n"
                          f"Un charbon cuit 8 objets, donc il faut {coals} charbon{'s' if coals > 1 else ''} pour {qty} {inp}.")

    # 3. Fuels + comparisons
    fuels = MC["fuel"]
    for item, n in fuels:
        add("fuel", f"Combustible Minecraft : 1 {item} permet de cuire {n} objets dans un four.")
    for _ in range(120):
        (a, na), (b, nb) = rng.sample(fuels, 2)
        if na == nb:
            continue
        best = a if na > nb else b
        add("fuel_cmp", f"Quel combustible dure le plus longtemps entre {a} et {b} ?\n"
                        f"{best} ({max(na, nb)} objets contre {min(na, nb)}).")

    # 4. Block drops, hardness & harvest tools
    for b in MC["blocks"]:
        name = b["name"]
        if not b["diggable"] and b["hardness"] < 0:
            add("block", f"Le bloc {name} est incassable en survie (hardness -1).")
            continue
        drops = ", ".join(
            f"{d[0]} ({d[2]}" + (f"-{d[3]}" if d[3] != d[2] else "") + (f", {round(d[1]*100)}%" if d[1] < 0.99 else "") + ")"
            for d in b["drops"]
        ) or "rien (sans Silk Touch)"
        tools = ", ".join(b["harvest"][:5]) if b["harvest"] else "nimporte quel outil ou a la main"
        if b["harvest"] or (b["drops"] and any(d[0] != name for d in b["drops"])):
            add("block", f"Bloc {name} (durete {b['hardness']}) : lache {drops}. Outil requis : {tools}.")
            if b["harvest"]:
                add("harvest", f"Quel outil minimum faut-il pour recolter {name} ?\n"
                               f"Il faut un outil parmi : {tools} (durete {b['hardness']}).")
        elif b["solid"] and b["hardness"] > 0 and rng.random() < 0.35:
            add("block", f"Bloc {name} : solide, durete {b['hardness']}, lache {drops}.")

    # 5. Food + comparisons
    foods = MC["food"]
    for name, pts, sat_ratio in foods:
        add("food", f"Nourriture {name} : restaure {pts} points de faim (ratio saturation {sat_ratio}).")
    for _ in range(180):
        (a, pa, sa), (b, pb, sb) = rng.sample(foods, 2)
        if pa == pb and sa == sb:
            continue
        best = a if (pa, sa) > (pb, sb) else b
        add("food_cmp", f"Quelle nourriture nourrit le mieux entre {a} et {b} ?\n"
                        f"{best} ({a}: {pa} faim / sat {sa} ; {b}: {pb} faim / sat {sb}).")

    # 6. Weapons + comparisons + hits to kill mobs
    weapons = MC["weapons"]
    mobs = MC["mobs"]
    for name, dmg, aps in weapons:
        add("weapon", f"Arme/outil {name} : {dmg} degats par coup, {aps} coups/s (DPS {round(dmg * aps, 1)}).")
    for _ in range(150):
        (a, da, aa), (b, db, ab) = rng.sample(weapons, 2)
        dps_a, dps_b = round(da * aa, 1), round(db * ab, 1)
        best = a if dps_a >= dps_b else b
        add("weapon_cmp", f"Entre {a} et {b}, lequel a le meilleur DPS ?\n"
                          f"{best} ({a}: {da} degats, {dps_a} DPS ; {b}: {db} degats, {dps_b} DPS).")
    for wname, dmg, _ in weapons:
        for mname, hp, _, _, hostile, _ in mobs:
            hits = math.ceil(hp / dmg)
            add("combat_math", f"Combien de coups de {wname} faut-il pour tuer un {mname} ({hp} PV) ?\n"
                               f"Environ {hits} coups ({dmg} degats par coup).")

    # 7. Armor + comparisons
    armors = MC["armor"]
    for name, slot, pts in armors:
        add("armor", f"Armure {name} ({SLOTS_FR[slot]}) : donne +{pts} points darmure.")
    for _ in range(120):
        (a, sa, pa), (b, sb, pb) = rng.sample(armors, 2)
        if pa == pb:
            continue
        best = a if pa > pb else b
        add("armor_cmp", f"Entre {a} et {b}, lequel protege le mieux ?\n"
                         f"{best} (+{max(pa, pb)} armure contre +{min(pa, pb)}).")

    # 8. Mobs
    for name, hp, dmg, spd, hostile, drops in mobs:
        kind_s = "hostile" if hostile else "passif"
        dr = ", ".join(f"{it} ({lo}-{hi})" for it, lo, hi in drops)
        add("mob", f"Mob {name} ({kind_s}) : {hp} PV, {dmg} degats, vitesse {spd} m/s. Loots : {dr}.")

    # 9. Stack sizes (all non-64 items + sample of 64)
    for it in MC["items"]:
        if it["stack"] in (1, 16) or rng.random() < 0.15:
            add("stack", f"Taille de pile de {it['name']} : {it['stack']} par slot dinventaire.")

    # 10. Item & block tags
    for tag, members in sorted(MC.get("item_tags", {}).items()):
        if 2 <= len(members) <= 30:
            ex = ", ".join(members[:8]) + ("..." if len(members) > 8 else "")
            add("tag", f"Tag dobjet tag:{tag} ({len(members)} membres) : ex. {ex}.")
    for tag, members in sorted(MC.get("block_tags", {}).items()):
        if 2 <= len(members) <= 30:
            ex = ", ".join(members[:8]) + ("..." if len(members) > 8 else "")
            add("tag", f"Tag de bloc tag:{tag} ({len(members)} membres) : ex. {ex}.")

    return rows


# ------------------------------------------------------------------ v2: beyond recipes (DATA_V2.md §4)

MCD = os.path.join(ROOT, "node_modules", "minecraft-data", "minecraft-data", "data", "pc", "1.21.11")


def _mcd(name):
    return json.load(open(os.path.join(MCD, name + ".json"), encoding="utf-8"))


TIERS = ["wooden", "stone", "copper", "iron", "golden", "diamond", "netherite"]
TIER_FR = {"wooden": "en bois", "stone": "en pierre", "copper": "en cuivre", "iron": "en fer", "golden": "en or",
           "diamond": "en diamant", "netherite": "en netherite", "leather": "en cuir", "chainmail": "en mailles",
           "turtle": "de tortue"}

# biome notes (vanilla 1.21): what matters to a survival player
BIOME_NOTES = {
    "plains": "terrain plat, villages, chevaux, ânes, vaches, moutons, cochons et poules",
    "sunflower_plains": "comme les plaines, avec des tournesols qui pointent toujours vers l'est",
    "forest": "beaucoup de chênes et de bouleaux, des loups, bon endroit pour le bois",
    "flower_forest": "plein de fleurs (teintures), des abeilles et des lapins",
    "birch_forest": "bouleaux, abeilles",
    "dark_forest": "chênes noirs et grands champignons, sombre même le jour donc des monstres ; manoirs des bois",
    "pale_garden": "chênes pâles et grinceurs (creaking) la nuit",
    "taiga": "épicéas, loups, renards, baies sucrées, villages de taïga",
    "snowy_taiga": "épicéas enneigés, renards blancs, loups",
    "old_growth_spruce_taiga": "épicéas géants et podzol, loups et renards",
    "old_growth_pine_taiga": "pins géants, podzol, blocs de pierre moussue",
    "jungle": "arbres géants, melons, cacao, ocelots, perroquets, temples de la jungle",
    "bamboo_jungle": "bambous et pandas",
    "sparse_jungle": "jungle clairsemée, melons et cacao",
    "desert": "sable, cactus, canne à sucre près de l'eau, husks à la place des zombies, villages et temples du désert, dromadaires",
    "savanna": "acacias, chevaux, lamas, tatous, villages de savane",
    "savanna_plateau": "plateau de savane avec acacias, lamas et chevaux",
    "badlands": "terre cuite colorée, beaucoup plus d'or (jusqu'à Y=256), puits de mine en surface, tatous",
    "wooded_badlands": "badlands avec des chênes sur les hauteurs, or abondant",
    "eroded_badlands": "pics de terre cuite, or abondant",
    "swamp": "eau sombre, nénuphars, slimes la nuit, cabanes de sorcière, argile",
    "mangrove_swamp": "palétuviers, boue, grenouilles, embourbés",
    "mushroom_fields": "mycélium, champimeuhs, aucun monstre n'y apparaît en surface",
    "meadow": "prairie de montagne avec abeilles, lapins, ânes ; villages possibles",
    "cherry_grove": "cerisiers roses, abeilles, cochons, lapins",
    "grove": "forêt enneigée de montagne, loups, renards, lapins",
    "snowy_slopes": "pentes de neige poudreuse (on s'y enfonce sans bottes en cuir), chèvres, lapins",
    "frozen_peaks": "sommets de glace compacte, chèvres",
    "jagged_peaks": "pics enneigés, chèvres, émeraudes et beaucoup de fer en hauteur",
    "stony_peaks": "pics de pierre et de calcite, émeraudes et fer en hauteur",
    "windswept_hills": "collines de pierre, émeraudes, lamas",
    "windswept_gravelly_hills": "gravier en surface (silex), émeraudes",
    "windswept_forest": "collines boisées d'épicéas",
    "windswept_savanna": "savane aux reliefs déchiquetés",
    "snowy_plains": "neige, igloos, lapins, vagabonds (strays) à la place des squelettes, villages enneigés",
    "ice_spikes": "pics de glace compacte, vagabonds",
    "beach": "sable, tortues, épaves et trésors enfouis à proximité",
    "snowy_beach": "plage enneigée",
    "stony_shore": "côte rocheuse",
    "river": "eau douce, saumons, argile, canne à sucre sur les berges, noyés",
    "frozen_river": "rivière gelée",
    "ocean": "noyés, dauphins, épaves, ruines sous-marines",
    "deep_ocean": "monuments sous-marins (gardiens), noyés",
    "warm_ocean": "récifs de corail, poissons tropicaux, poissons-globes",
    "lukewarm_ocean": "poissons tropicaux, dauphins",
    "cold_ocean": "saumons, morues, ruines",
    "frozen_ocean": "icebergs, ours polaires, vagabonds",
    "lush_caves": "grottes souterraines avec mousse, baies lumineuses, argile, axolotls, azalées en surface au-dessus",
    "dripstone_caves": "stalactites et stalagmites (dangereuses en tombant), beaucoup de cuivre, noyés",
    "deep_dark": "tout au fond (vers Y=-51), sculk, cités antiques et le warden ; marche accroupi",
    "nether_wastes": "netherrack, lave, ghasts, piglins zombifiés, piglins, cubes de magma ; quartz et or du Nether",
    "soul_sand_valley": "sable des âmes qui ralentit, ghasts, squelettes, endermen, feu bleu ; fossiles",
    "crimson_forest": "champignons carmin, hoglins et piglins ; source de nourriture (hoglins)",
    "warped_forest": "champignons biscornus, endermen ; le biome le plus sûr du Nether",
    "basalt_deltas": "basalte, pierre noire, cubes de magma, ghasts ; terrain difficile",
    "the_end": "l'île principale de l'End avec le dragon et les piliers d'obsidienne",
    "end_highlands": "îles extérieures de l'End avec chorus, cités de l'End et shulkers",
}


def pl(fr):
    """plural of a French mob/animal name like 'poisson d'argent (silverfish)' -> 'poissons d'argent (silverfish)'"""
    head, _, tail = fr.partition(" (")
    w = head.split(" ")
    irr = {"cheval": "chevaux", "œil": "yeux"}
    w[0] = irr.get(w[0], w[0] if w[0].endswith(("s", "x")) else w[0] + "s")
    if len(w) > 1 and w[1] not in ("d'argent", "de", "des", "du") and not w[1].startswith(("d'", "de")):
        w[1] = w[1] if w[1].endswith(("s", "x")) else w[1] + "s"
    return " ".join(w) + (" (" + tail if tail else "")


def cap(s):
    return s[0].upper() + s[1:]


def generate_v2(seed=42):
    """French, exact knowledge beyond recipes: mobs, animals, villagers, ores, tools, light, food, enchanting,
    potions, biomes, survival/combat/world/Nether/End/farming/redstone/building facts."""
    import mc_facts as F
    rng = random.Random(seed)
    rows = []
    idx = 0

    def add(kind, q, a, src="mc.json"):
        nonlocal idx
        idx += 1
        rows.append(dict(family="knowledge", task=dict(kind=kind, seed=seed + 100000 + idx, src=src), ok=True,
                         text=f"{q}\n{a}"))

    pick = rng.choice
    items = {x["name"]: x for x in _mcd("items")}
    blocks = {b["name"]: b for b in MC["blocks"]}
    weapons = {w[0]: (w[1], w[2]) for w in MC["weapons"]}

    # 1. hostile/neutral mobs (curated) + hits to kill with common weapons (mc.json damage)
    for name, fr, hp, att, where, drops, danger, how in F.MOBS:
        hp_s = f"{hp} PV ({hp / 2:g} cœurs)" if isinstance(hp, int) else f"{hp} PV"
        nm = fr if f"({name})" in fr or fr == name else f"{fr} ({name})"
        add("mob_card", pick([f"Parle-moi du mob {fr}.", f"C'est quoi le mob {nm} ?", f"Que sais-tu du mob {name} ?"]),
            f"{cap(nm)} : {att}, {hp_s}. Où : {where}. Butin : {drops}. {cap(danger)}.", "curated")
        add("mob_hp", pick([f"Combien de vie a le mob {fr} ?", f"Combien de PV a le mob {name} ?"]), f"{cap(nm)} : {hp_s}.", "curated")
        add("mob_where", pick([f"Où trouver des {pl(fr)} ?", f"Où apparaît le mob {fr} ?"]), f"{cap(nm)} : {where}.", "curated")
        add("mob_drop", pick([f"Que lâche le mob {fr} ?", f"Qu'est-ce qu'on récupère en tuant des {pl(fr)} ?", f"Quel est le butin du mob {name} ?"]),
            f"{cap(nm)} : {drops}.", "curated")
        add("mob_fight", pick([f"Comment tuer le mob {fr} ?", f"Comment se débarrasser des {pl(fr)} ?", f"Conseil pour combattre le mob {fr} ?"]),
            f"{cap(how)}. À savoir : {danger}.", "curated")
        if isinstance(hp, int) and hp >= 8 and name not in ("creaking",):
            for w in rng.sample(["wooden_sword", "stone_sword", "iron_sword", "diamond_sword", "netherite_sword", "iron_axe", "diamond_axe"], 2):
                dmg, _ = weapons[w]
                add("mob_hits", f"Combien de coups avec {w} pour tuer le mob {fr} ?",
                    f"{cap(nm)} : {hp} PV, et {w} fait {dmg} dégâts par coup chargé, donc {math.ceil(hp / dmg)} coups sans armure "
                    f"ni enchantement (plus avec des coups non chargés, moins avec des coups critiques).")

    # 2. animals (curated)
    for name, fr, hp, food, use in F.ANIMALS:
        if not food.startswith("ne se reproduit") and not food.startswith("se reproduisent"):
            add("breed", pick([f"Comment reproduire des {pl(fr)} ?", f"Avec quoi on fait se reproduire les {name} ?", f"Quelle nourriture pour faire un bébé {fr} ?"]),
                f"Donne {food} à deux {pl(fr)} adultes : un petit naît.", "curated")
        elif food.startswith("se reproduisent"):
            add("breed", f"Comment reproduire des {pl(fr)} ?", f"Les {pl(fr)} {food}.", "curated")
        nm = fr if f"({name})" in fr or fr == name else f"{fr} ({name})"
        add("animal", pick([f"À quoi servent les {pl(fr)} ?", f"Que faut-il savoir sur l'animal {nm} ?"]),
            f"{cap(nm)} : {hp} PV. {cap(use)}.", "curated")

    # 3. villagers (curated)
    for prof, fr, ws, trades in F.VILLAGERS:
        add("villager_job", pick([f"Quel poste de travail pour un {fr} ?", f"Comment avoir un villageois {fr} ?"]),
            f"{cap(fr)} ({prof}) a pour poste de travail un {ws}. Pose un {ws} libre près d'un villageois sans métier.", "curated")
        add("villager_ws", f"Quel métier donne un {ws} à un villageois ?", f"Un villageois sans métier qui prend un {ws} devient {fr} ({prof}).", "curated")
        add("villager_trade", pick([f"Que vend un {fr} ?", f"Quels échanges propose le {fr} ?"]), f"{cap(fr)} : {trades}.", "curated")

    # 4. ores: Y levels (curated, matches sim/src/gen.rs ranges) + minimum pickaxe (checked against mc.json)
    for name, fr, y0, y1, best, note, tool in F.ORES:
        b = blocks.get(name)
        if b:
            tiers = [t for t in TIERS if f"{t}_pickaxe" in b["harvest"] and t != "golden"]
            assert tiers and tiers[0] == tool.split("_")[0], (name, tiers, tool)
        add("ore_y", pick([f"À quel niveau Y trouver {name} ({fr}) ?", f"Où miner pour trouver {name} ?", f"Quelle couche pour miner {name} ({fr}) ?"]),
            f"{name} ({fr}) se trouve de Y={y0} à Y={y1}, le plus souvent {best}. {note[0].upper() + note[1:]}.", "curated")
        add("ore_tool", f"Quelle pioche faut-il pour miner {name} ({fr}) ?",
            f"Au minimum une pioche {TIER_FR[tool.split('_')[0]]} ({tool}). Avec une pioche trop faible le bloc casse sans rien donner.")
    for t in ["wooden", "stone", "iron", "diamond"]:
        ok_ = [n for n, *_ in F.ORES if n in blocks and f"{t}_pickaxe" in blocks[n]["harvest"]]
        add("pickaxe_tier", f"Qu'est-ce qu'on peut miner avec une pioche {TIER_FR[t]} ?",
            f"Avec une pioche {TIER_FR[t]} on récolte : " + ", ".join(ok_) + "."
            + (" Pas le fer, le cuivre ni le lapis : il faut au moins une pioche en pierre." if t == "wooden" else "")
            + (" Pour l'obsidienne et les débris antiques, il faut une pioche en diamant." if t in ("stone", "iron") else ""))

    # 5. tools & armor: durability (minecraft-data), mining speed (mc.json), damage (mc.json)
    for t in TIERS:
        d = items.get(f"{t}_pickaxe", {}).get("maxDurability")
        sp = blocks["stone"]["tools"].get(f"{t}_pickaxe")
        if d:
            add("durability", pick([f"Combien de blocs peut casser une pioche {TIER_FR[t]} ?", f"Quelle est la durabilité des outils {TIER_FR[t]} ?"]),
                f"Les outils {TIER_FR[t]} ont {d} points de durabilité : environ {d} blocs cassés (2 points par coup quand on frappe un mob avec un outil). "
                f"Vitesse de minage x{sp:g}." + (" L'or est très rapide mais s'use vite." if t == "golden" else ""))
    for it in ["bow", "crossbow", "shield", "trident", "mace", "shears", "fishing_rod", "flint_and_steel", "elytra", "turtle_helmet"]:
        d = items[it].get("maxDurability")
        add("durability", f"Quelle est la durabilité d'un objet {it} ?", f"{it} a {d} points de durabilité. Solidité (unbreaking) et Raccommodage (mending) le font durer plus longtemps.")
    SLOTS2 = ["casque", "plastron", "jambières", "bottes"]
    for mat in ["leather", "copper", "chainmail", "iron", "golden", "diamond", "netherite"]:
        parts = [(n, s, p) for n, s, p in MC["armor"] if n.startswith(mat + "_")]
        if not parts:
            continue
        tot = sum(p for _, _, p in parts)
        dur = {n: items[n].get("maxDurability") for n, _, _ in parts if n in items}
        add("armor_set", pick([f"Combien de protection donne une armure complète {TIER_FR[mat]} ?", f"L'armure {TIER_FR[mat]}, ça protège combien ?"]),
            f"Une armure complète {TIER_FR[mat]} donne {tot} points d'armure sur 20 ("
            + ", ".join(f"{SLOTS2[s]} {p}" for n, s, p in sorted(parts, key=lambda x: x[1])) + "). Durabilité : "
            + ", ".join(f"{SLOTS2[s]} {dur.get(n)}" for n, s, p in sorted(parts, key=lambda x: x[1])) + ".")
    best = sorted(((n, d * a) for n, (d, a) in weapons.items()), key=lambda x: -x[1])
    add("weapon_rank", "Quelle est la meilleure arme de corps à corps en survie ?",
        "En dégâts par seconde : " + ", ".join(f"{n} ({v:.1f})" for n, v in best[:6]) +
        ". Les haches frappent plus fort par coup mais plus lentement ; les épées sont meilleures en DPS et contre les groupes.")

    # 5b. fastest tool for non-pickaxe blocks (mc.json `tools`); colour variants skipped (white_ kept)
    TOOL_FR = {"axe": "une hache", "shovel": "une pelle", "hoe": "une houe", "shears": "des cisailles", "sword": "une épée"}
    colors = ("orange_", "magenta_", "light_blue_", "yellow_", "lime_", "pink_", "gray_", "light_gray_", "cyan_",
              "purple_", "blue_", "brown_", "green_", "red_", "black_")
    shape_n = {}
    for b in MC["blocks"]:
        kinds = sorted(set(k.split("_")[-1] for k in b["tools"]))
        if not kinds or "pickaxe" in kinds or b["name"].startswith(colors) or "potted" in b["name"] or b["name"].endswith("_wall_sign"):
            continue
        shape = b["name"]
        for w in ("dark_oak", "pale_oak", "oak", "spruce", "birch", "jungle", "acacia", "mangrove", "cherry", "bamboo", "crimson", "warped"):
            shape = shape.replace(w, "W")
        shape_n[shape] = shape_n.get(shape, 0) + 1
        if shape != b["name"] and shape_n[shape] > 2:  # 2 wood species per shape is enough
            continue
        tools = " ou ".join(TOOL_FR[k] for k in kinds)
        need = f" Sans {TOOL_FR[kinds[0]].split(' ', 1)[1]} adapté(e), il ne donne rien." if b["harvest"] else " Il se casse aussi à la main, juste plus lentement."
        add("best_tool", pick([f"Quel outil pour casser {b['name']} plus vite ?", f"Avec quoi on casse {b['name']} ?"]),
            f"{b['name']} se casse plus vite avec {tools} (dureté {b['hardness']:g}).{need}")

    # 6. light sources (mc.json)
    skip = {"light", "end_gateway", "end_portal", "lava_cauldron", "wall_torch", "redstone_wall_torch", "soul_wall_torch", "copper_wall_torch"}
    for b in MC["blocks"]:
        if b["light"] > 0 and b["name"] not in skip and not b["name"].startswith(("waxed_", "exposed_", "weathered_", "oxidized_")):
            note = " Assez pour empêcher les monstres d'apparaître autour." if b["light"] >= 10 else ""
            add("light", pick([f"Quelle lumière donne {b['name']} ?", f"Est-ce que {b['name']} éclaire ?"]),
                f"{b['name']} émet une lumière de niveau {b['light']} (sur 15).{note}")
    lights = sorted(((b["name"], b["light"]) for b in MC["blocks"] if b["light"] >= 14 and b["name"] not in skip
                     and not b["name"].startswith(("waxed_", "exposed_", "weathered_", "oxidized_"))), key=lambda x: -x[1])
    add("light", "Quels blocs éclairent le plus ?", "Lumière 15 : " + ", ".join(n for n, l in lights if l == 15)
        + ". Lumière 14 : " + ", ".join(n for n, l in lights if l == 14) + ".")

    # 7. food (mc.json): rankings and counts; v1 already has per-food cards
    foods = [(n, p, s) for n, p, s in MC["food"] if not n.endswith("_bucket")]
    by_sat = sorted(foods, key=lambda f: -(f[1] + f[2]))
    add("food_rank", "Quels sont les aliments les plus nourrissants ?",
        "Faim + saturation : " + ", ".join(f"{n} ({p:g} faim, {s:g} sat.)" for n, p, s in by_sat[:8]) + ".")
    for n, p, s in foods:
        if p >= 4 and not n.startswith(("enchanted", "golden_apple", "rotten", "poisonous", "pufferfish", "chorus", "spider")):
            k = math.ceil(20 / p)
            add("food_count", f"Combien de {n} manger pour remplir une barre de faim vide ?",
                f"{n} rend {p:g} points de faim, il en faut {k} pour passer de 0 à 20 (et il donne {s:g} de saturation).")

    # 8. enchantments (minecraft-data levels/compat) + French names
    for e in _mcd("enchantments"):
        fr, eff = F.ENCH_FR.get(e["name"], (e["displayName"], ""))
        nm = fr if f"({e['name']})" in fr or e["name"] in fr.lower() else f"{fr} ({e['name']})"
        cat = F.ENCH_CAT_FR.get(e["category"], e["category"])
        ex = [F.ENCH_FR.get(x, (x,))[0] for x in e["exclude"]]
        src = "seulement par livres (villageois, coffres, pêche), pas à la table" if e["treasureOnly"] else "à la table d'enchantement, par livres ou échanges"
        add("enchant", pick([f"À quoi sert l'enchantement {fr} ?", f"Que fait {e['name']} ?", f"C'est quoi {fr} ({e['name']}) ?"]),
            f"{nm} : {cap(eff)}. Va sur : {cat}. Niveau max {e['maxLevel']}. Obtention : {src}."
            + (f" Incompatible avec {', '.join(ex)}." if ex else "") + (" C'est une malédiction." if e["curse"] else ""))
        add("enchant_max", f"Quel est le niveau maximum de {fr} ?", f"{nm} va jusqu'au niveau {e['maxLevel']}.")

    # 9. potions (curated)
    for fr, ing, dur, eff in F.POTIONS:
        add("potion", pick([f"Comment faire une potion de {fr} ?", f"Quel ingrédient pour la potion de {fr} ?"]),
            f"Potion étrange (fiole d'eau + verrue du Nether) + {ing} dans l'alambic. Effet : {eff}. Durée : {dur}.", "curated")

    # 10. biomes (minecraft-data dimension/temperature + curated notes)
    for b in _mcd("biomes"):
        n = b["name"]
        if n not in BIOME_NOTES:
            continue
        dim = {"overworld": "l'Overworld", "nether": "le Nether", "end": "l'End"}[b["dimension"]]
        wx = ("il neige au lieu de pleuvoir" if b["temperature"] < 0.15 else ("il ne pleut jamais" if not b["has_precipitation"] else "il peut pleuvoir"))
        if b["dimension"] != "overworld":
            wx = "pas de météo"
        add("biome", pick([f"Qu'est-ce qu'on trouve dans le biome {n} ?", f"Parle-moi du biome {n}.", f"Le biome {n}, c'est comment ?"]),
            f"Biome de {dim} (température {b['temperature']:g}, {wx}) : {BIOME_NOTES[n]}.", "curated")

    # 11. curated mechanics facts
    for dom, pairs in F.FACTS.items():
        for q, a in pairs:
            add("fact_" + dom, q, a, "curated")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--v2", action="store_true", help="beyond-recipes French facts -> mc_knowledge_v2.jsonl")
    args = ap.parse_args()
    if args.out is None:
        args.out = os.path.join(ROOT, "data", "know", "mc_knowledge_v2.jsonl" if args.v2 else "mc_knowledge_v1.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    rows = generate_v2(args.seed) if args.v2 else generate(args.seed)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} knowledge items -> {args.out}")


if __name__ == "__main__":
    main()
