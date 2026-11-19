"""Data engine: exact Minecraft 1.21.11 knowledge records from `sim/data/mc.json` (design §5.1).

Generates verified French/English fact cards (recipes, smelting, fuel, block drops & required tools, food,
weapons, armor, mobs, stack sizes) for the `knowledge` pool (`data/know/*.jsonl`, `kind: "text"` in `sft/mix.json`).

    sim/.venv/Scripts/python datagen/knowledge.py --out ../m2x/data/know/mc_knowledge_v1.jsonl
"""
import argparse
import json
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

    # 1. Recipes (deduplicated per output, keep up to 2 variants per item)
    seen_out = {}
    for r in MC["recipes"]:
        out = r["out"]
        seen_out[out] = seen_out.get(out, 0) + 1
        if seen_out[out] > 2:
            continue
        need = fmt_in(r["in"])
        where = "sur une table de craft (3x3)" if r["table"] else "dans linventaire (2x2)"
        q = rng.choice([
            f"Recette Minecraft 1.21 : comment craft {r['n']} {out} ?",
            f"Quest-ce quil faut pour fabriquer {out} ?",
            f"Minecraft crafting recipe for {out}:",
        ])
        a = f"Pour {r['n']} {out}, il faut {need} ({where})."
        add("recipe", f"{q}\n{a}")

    # 2. Smelting / blast / smoker
    for inp, out, is_food, is_ore in MC["smelt"]:
        extra = " (rapide au fumoir / smoker)" if is_food else (" (rapide au haut fourneau / blast_furnace)" if is_ore else "")
        q = rng.choice([
            f"Que donne {inp} dans un four ?",
            f"Comment obtenir {out} par cuisson ?",
        ])
        add("smelt", f"{q}\nCuire {inp} donne {out}{extra}.")

    # 3. Fuels
    for item, n in MC["fuel"]:
        add("fuel", f"Combustible Minecraft : 1 {item} permet de cuire {n} objets dans un four.")

    # 4. Block drops & harvest tools (notable blocks: ores, stone, logs, glass, gravel, etc.)
    for b in MC["blocks"]:
        name = b["name"]
        if not b["diggable"] and b["hardness"] < 0:
            add("block", f"Le bloc {name} est incassable en survie (hardness -1).")
            continue
        if not (b["harvest"] or b["drops"] and any(d[0] != name for d in b["drops"])):
            continue
        drops = ", ".join(
            f"{d[0]} ({d[2]}" + (f"-{d[3]}" if d[3] != d[2] else "") + (f", {round(d[1]*100)}%" if d[1] < 0.99 else "") + ")"
            for d in b["drops"]
        ) or "rien (sans Silk Touch)"
        tools = ", ".join(b["harvest"][:4]) if b["harvest"] else "nimporte quel outil ou main"
        add("block", f"Bloc {name} (durete {b['hardness']}) : lache {drops}. Outil requis : {tools}.")

    # 5. Food
    for name, pts, sat_ratio in MC["food"]:
        add("food", f"Nourriture {name} : restaure {pts} points de faim (ratio saturation {sat_ratio}).")

    # 6. Weapons
    for name, dmg, aps in MC["weapons"]:
        add("weapon", f"Arme/outil {name} : {dmg} degats par coup, {aps} coups/s (DPS {round(dmg * aps, 1)}).")

    # 7. Armor
    for name, slot, pts in MC["armor"]:
        add("armor", f"Armure {name} ({SLOTS_FR[slot]}) : donne +{pts} points darmure.")

    # 8. Mobs
    for name, hp, dmg, spd, hostile, drops in MC["mobs"]:
        kind_s = "hostile" if hostile else "passif"
        dr = ", ".join(f"{it} ({lo}-{hi})" for it, lo, hi in drops)
        add("mob", f"Mob {name} ({kind_s}) : {hp} PV, {dmg} degats, vitesse {spd} m/s. Loots : {dr}.")

    # 9. Stack sizes (non-64 items: 16 or 1)
    special_stacks = [it for it in MC["items"] if it["stack"] in (1, 16)]
    rng.shuffle(special_stacks)
    for it in special_stacks[:120]:
        add("stack", f"Taille de pile de {it['name']} : {it['stack']} par slot dinventaire.")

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
