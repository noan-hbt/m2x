"""Data engine: real Minecraft 1.21 pro player knowledge, tactics, techniques, and best practices via Luna.

Complements the raw `mc.json` database cards (`knowledge.py`) with genuine Minecraft player know-how:
mining layers & safety, day-1 speed progression, PvE combat mechanics (crits, shield, creeper kiting, endermen),
Nether/End rules, base lighting & architecture taste, enchanting/villagers/farms, inventory/chest habits,
and multiplayer server etiquette.

Written into `data/know/mc_guides_v1.jsonl` (`kind: "text"` in `sft/mix.json`).

    sim/.venv/Scripts/python datagen/mc_guides.py --out ../m2x/data/know/mc_guides_v1.jsonl
"""
import argparse
import asyncio
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "teacher"))
from client import Req, TEACHERS, Teacher  # noqa: E402

TOPICS = [
    ("mining_layers", "Couches de minage Minecraft 1.21 (diamant y=-58/-59, fer y=16 et montagnes, charbon y=95+, cuivre y=48, or y=-16/badlands, redstone/lapis), branch mining espacé de 2-3 blocs, grottes vs tunnels"),
    ("mining_safety", "Bonnes pratiques de sécurité sous terre : jamais creuser sous ses pieds ni au-dessus de sa tête, seau d'eau en hotbar contre la lave, torches toujours du même côté pour retrouver la sortie, boucher la lave, gravier/sable"),
    ("early_game", "Progression pro jour 1 : 3 bûches → pioche bois → 3 cobble direct (zapper les autres outils en bois), hache en pierre pour les gros dégâts, charbon de bois si pas de charbon, lit avant la nuit, bouclier (1 seul lingot de fer) avant l'armure"),
    ("combat_pve", "Techniques de combat PvE Minecraft 1.21 : coups critiques en retombant d'un saut (x1.5), gestion du cooldown d'attaque, sprint-hit + recul contre les creepers, bouclier contre squelettes, plafond de 2 blocs et regarder les pieds contre les Endermen, épée vs hache"),
    ("survival_reflex", "Réflexes de survie pro : MLG seau d'eau, seau d'eau pour monter un mur ou éteindre le feu, porte/bloc de magma pour respirer sous l'eau, pillaring rapide contre un groupe de mobs, saturation (steak/porc cuit/carottes dorées) pour régénérer vite"),
    ("nether", "Bonnes pratiques Nether : toujours porter une pièce d'armure en or contre les Piglins, ne pas ouvrir de coffre ni miner d'or devant eux, construire en cobble (résiste aux Ghasts), noter les coordonnées du portail (rapport x8 avec l'Overworld), ne JAMAIS poser/cliquer un lit dans le Nether, portail au seau d'eau + lave"),
    ("end_dragon", "Préparation et combat de l'End : yeux d'Ender, seau d'eau, citrouille sculptée optionnelle, casser les cristaux (arc/boules de neige/piliers), perles d'Ender en sécurité, lits pour le one-cycle, jamais dormir dans l'End"),
    ("building_taste", "Bonnes pratiques de construction Minecraft : éclairer à lumière > 0 (règle spawn 1.18+), palette sobre de 3-5 blocs cohérents, profondeur de façade (piliers décalés, fenêtres en retrait, rebords), toits en pente avec débord de 1 bloc, intégration au terrain"),
    ("storage_base", "Organisation de base et salle des coffres : trier par grandes catégories (pierre/blocs, bois, minerais, loots mobs, outils/bouffe), panneaux/cadres, fours/haut-fourneau/fumoir dédiés, coffre d'entrée vide-poches, lit sécurisé et spawn posé"),
    ("enchant_villagers", "Enchantements et villageois : 15 bibliothèques à 1 bloc d'écart pour le niveau 30, Fortune III (minerais) vs Silk Touch (pierre/verre/transporter des minerais), Mending/Unbreaking III via bibliothécaires, enclume et coût XP"),
    ("farms_food", "Fermes et ressources renouvelables : irrigation eau (4 blocs autour), élevage vaches (cuir + steak) et moutons (laine), replanter les pousses d'arbres, canne à sucre pour le papier/bibliothèques, ferme à fer basique"),
    ("multiplayer_etiquette", "Savoir-vivre et jeu d'équipe sur serveur Minecraft : ne jamais casser la base d'un joueur sans accord, reboucher les trous de creeper, replanter les arbres près de la base, partager les coffres communs, prévenir avant de dormir ou d'aller explorer loin, aider un pote en galère"),
    ("situations_decisions", "Décisions concrètes de joueur Minecraft en situation critique : inventaire plein loin de la base, nuit qui tombe sans lit, 3 cœurs dans une grotte avec des diamants, creeper près des coffres, pioche qui casse au fond de la mine"),
    ("redstone_utility", "Techniques utiles simples : comparateur/entonnoir (hopper) pour four automatique, ascenseur à bulles (soul sand / magma), composteur pour poudre d'os, bateau pour déplacer des mobs ou piéger un Enderman, lit/cloche de village"),
]

SYSTEM = (
    "Tu es un joueur Minecraft Java 1.21 expérimenté qui rédige des fiches courtes de bonnes pratiques, techniques "
    "et conseils concrets pour apprendre à un joueur à bien jouer à Minecraft (pas un manuel robotique, pas de ton "
    "d'assistant IA). Style direct, clair, concret, en français naturel. Chaque fiche = une question ou situation "
    "concrète de joueur suivie d'une réponse précise et utile (2 à 4 phrases max, faits exacts Minecraft 1.21.11)."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "cards": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "q": {"type": "string"},
                    "a": {"type": "string"},
                },
                "required": ["q", "a"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["cards"],
    "additionalProperties": False,
}


async def generate(cards_per_topic=25, seed=800000):
    model, effort = TEACHERS["language"]
    reqs = []
    for tid, desc in TOPICS:
        user_p = (
            f"Thème : {tid} — {desc}.\n"
            f"Écris {cards_per_topic} fiches variées (questions de joueur, réflexes, pièges à éviter, astuces pro, "
            f"décisions en situation réelle). Pas de doublons, faits exacts Minecraft Java 1.21."
        )
        reqs.append((tid, Req(model=model, effort=effort, system=SYSTEM, user=user_p, schema=SCHEMA)))

    print(f"calling {model} ({effort}) for {len(reqs)} topic batches ({len(reqs) * cards_per_topic} guides)...", flush=True)
    async with Teacher() as t:
        resps = await asyncio.gather(*(t.ask(r) for _, r in reqs), return_exceptions=True)

    rows = []
    idx = 0
    quota = {}
    for (tid, _), resp in zip(reqs, resps):
        if isinstance(resp, Exception):
            print(f"  WARN {tid}: {resp}", flush=True)
            continue
        if resp.quota:
            quota = resp.quota
        for c in (resp.json or {}).get("cards", []):
            q, a = (c.get("q") or "").strip(), (c.get("a") or "").strip()
            if not q or not a or "<" in q or "<" in a:
                continue
            idx += 1
            rows.append(dict(
                family="knowledge",
                task=dict(kind=f"guide_{tid}", seed=seed + idx),
                ok=True,
                text=f"{q}\n{a}",
            ))
    print(f"generated {len(rows)} Minecraft pro guide cards, quota={quota}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "know", "mc_guides_v1.jsonl"))
    ap.add_argument("--per-topic", type=int, default=25)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    rows = asyncio.run(generate(cards_per_topic=args.per_topic))
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} guides -> {args.out}")


if __name__ == "__main__":
    main()
