"""Data engine: exact Minecraft 1.21.11 knowledge records from `sim/data/mc.json` (design §5.1).

Generates verified French/English Q&A and fact cards (recipes, multi-item craft math, smelting, fuel math,
block drops & required tools, food/weapon/armor comparisons, mobs, stack sizes, tags) for the `knowledge` pool
(`data/know/*.jsonl`, `kind: "text"` in `sft/mix.json`).

    sim/.venv/Scripts/python datagen/knowledge.py --out ../m2x/data/know/mc_knowledge_v1.jsonl
"""
import argparse
import json
import math
import os
import random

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "know", "mc_knowledge_v1.jsonl"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    rows = generate(args.seed)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} knowledge items -> {args.out}")


if __name__ == "__main__":
    main()
