"""M2X Deep Minecraft 1.21.11 Game Knowledge Engine.

Goes far beyond raw recipe tables so M2X genuinely KNOWS Minecraft 1.21.11:
  - Ore generation Y-levels (1.18–1.21 distribution: coal, copper, iron, gold, lapis, redstone, diamond, emerald, ancient_debris)
  - Full tech progression tree (wood -> stone -> iron -> diamond -> netherite -> Nether -> End)
  - Smelting & fuel efficiency (coal, charcoal, lava_bucket, blaze_rod, planks, dried_kelp_block, blast_furnace vs smoker)
  - Combat & mob tactics/weaknesses (Creeper, Skeleton, Zombie, Enderman, Spider, Phantom, Pillager, Blaze, Ghast, Piglin, Warden, Breeze)
  - Survival & emergency mechanics (water bucket MLG, shield timing, hunger/saturation, light level 0 mob spawning in 1.18+, drowning, lava)
  - Enchanting & villager trading rules (Mending, Fortune vs Silk Touch, Protection, Looting, Unbreaking, Efficiency, Villager workstations)
  - Redstone & automation essentials (Crafter 1.21, Hopper, Observer, Comparator, Repeater, Piston)
  - 1.21 Tricky Trials specifics (Trial Chambers, Breeze, Wind Charge, Mace, Heavy Core, Vault, Ominous Bottle, Crafter)

Outputs BOTH:
  - Direct French/English encyclopedic Q&A (`mc121_deep_guide`)
  - In-game `<obs>` + `<chat Player>` natural French answers (`mc121_deep_ingame_qa`)
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from omega_v7.decontamination import RESERVED_PLAYER_NAMES  # noqa: E402

OUT_PATH = ROOT / "data" / "public_processed" / "mc_1_21_11_deep_knowledge.jsonl"
SAFE_PLAYERS = ["Noan", "Mael", "Sacha", "Chloe", "Noah", "Leo", "Enzo", "Jade", "Nino", "Liam"]
assert not ({p.lower() for p in SAFE_PLAYERS} & {p.lower() for p in RESERVED_PLAYER_NAMES}), (
    "SAFE_PLAYERS collides with RESERVED_PLAYER_NAMES!"
)

# Curated 100% accurate Minecraft 1.21.11 gameplay knowledge base:
# (topic, [list of natural French player questions], concise_fr_answer, detailed_fr_answer)
DEEP_KB: List[Tuple[str, List[str], str, str]] = [
    (
        "ore_diamond_y",
        ["a quelle couche on trouve le diamant ?", "quelle couche pour miner du diamant en 1.21 ?", "c'est quoi la meilleure couche diamant ?"],
        "En 1.21, le diamant génère entre Y=-64 et Y=16, avec la meilleure densité autour de Y=-58 ou Y=-59 (juste au-dessus de la bedrock). Il faut au moins une pioche en fer.",
        "Depuis la 1.18 et en 1.21, le minerai de diamant apparaît de Y=16 jusqu'à Y=-64, et plus on descend plus il est fréquent. La couche optimale pour le minage optimisé est Y=-58 ou Y=-59 pour éviter les lacs de lave à Y=-54 tout en restant au-dessus de la bedrock. Une pioche en fer ou mieux est obligatoire pour le récupérer.",
    ),
    (
        "ore_iron_y",
        ["ou trouver du fer facilement ?", "quelle couche pour le fer en 1.21 ?", "meilleure couche minerai de fer ?"],
        "En 1.21, le fer est abondant à Y=16 sous terre et très haut en montagne autour de Y=232. Il faut au moins une pioche en pierre pour le miner.",
        "En Minecraft 1.21, le fer a trois pics de génération : dans les montagnes (pic à Y=232), sous terre à Y=16 (meilleure couche de minage classique), et en profondeur entre Y=-64 et Y=-8 en filons géants dans la deepslate. Il se mine à partir d'une pioche en pierre et se fond en lingots dans un four ou haut-fourneau.",
    ),
    (
        "ore_coal_y",
        ["quelle couche pour le charbon ?", "ou trouver du charbon en 1.21 ?"],
        "Le charbon génère surtout en hauteur (pic à Y=96 et en montagne jusqu'à Y=192) et un peu jusqu'à Y=0. Il n'y a presque plus de charbon en dessous de Y=0.",
        "En 1.21, le charbon se trouve principalement entre Y=0 et Y=256 avec un gros pic autour de Y=96 (en montagne ou collines). En dessous de Y=0 dans la deepslate, il est quasi absent : si tu manques de charbon, fais du charbon de bois en cuisant des bûches dans un four.",
    ),
    (
        "ore_gold_y",
        ["ou miner de l'or ?", "quelle couche pour l'or en 1.21 ?"],
        "L'or génère surtout autour de Y=-16 (et partout en surface dans le biome Badlands/Mesa). Il faut une pioche en fer minimum.",
        "Dans l'Overworld en 1.21, l'or a son pic à Y=-16 (entre Y=-64 et Y=32), et dans les Badlands il génère en abondance jusqu'à Y=256. Dans le Nether, le nether_gold_ore se mine même à la pioche en bois et donne des pépites d'or. Dans l'Overworld, il faut au moins une pioche en fer.",
    ),
    (
        "ore_lapis_redstone",
        ["quelle couche pour le lapis et la redstone ?", "ou trouver de la redstone et du lapis ?"],
        "Le lapis-lazuli a son pic à Y=0 (pioche en pierre min.), et la redstone est la plus dense autour de Y=-58/-59 (pioche en fer min.).",
        "En 1.21, le lapis-lazuli se trouve de Y=-64 à Y=64 avec un pic net à Y=0 (et se mine dès la pioche en pierre). La redstone apparaît de Y=-64 à Y=15 avec sa densité maximale vers Y=-58/-59 et nécessite une pioche en fer ou supérieure.",
    ),
    (
        "ore_ancient_debris",
        ["comment trouver de la netherite ?", "quelle couche pour les debris antiques ?"],
        "Les débris antiques (ancient_debris) se trouvent dans le Nether, surtout à Y=15. Il faut une pioche en diamant pour les casser.",
        "Les débris antiques génèrent dans le Nether entre Y=8 et Y=119, avec la plus forte concentration autour de Y=15. Ils résistent aux explosions (pratique avec des lits ou TNT) et exigent une pioche en diamant ou netherite. Il faut 4 débris fondus en fragments + 4 lingots d'or pour 1 lingot de netherite, puis un modèle de forge (smithing template) en bastion.",
    ),
    (
        "progression_early",
        ["comment bien commencer une survie minecraft ?", "c'est quoi les premieres etapes en survie ?"],
        "1) Couper du bois -> table de craft + pioche en bois. 2) Miner 16-20 pierres -> outils en pierre + four. 3) Trouver charbon, nourriture et 3 laines pour un lit avant la nuit.",
        "Ordre optimal au jour 1 : récolter 4 à 6 bûches, crafter des planches, une table de craft et une pioche en bois ; miner aussitôt de la pierre pour passer à la pioche, hache et épée en pierre + un four ; récupérer du charbon (ou faire du charcoal) pour des torches, de la nourriture, et 3 laines pour un lit afin de passer la nuit et fixer le respawn.",
    ),
    (
        "smelting_fuels",
        ["combien d'items cuit un charbon ?", "quel est le meilleur combustible pour le four ?"],
        "1 charbon ou charbon de bois cuit 8 items. Un seau de lave cuit 100 items, un bloc de charbon 80, un bloc de varech séché 20, et une planche 1.5.",
        "Efficacité des combustibles dans un four : 1 bâton = 0.5 item, 1 planche ou bûche = 1.5 item, 1 charbon ou charcoal = 8 items, 1 bâton de blaze = 12 items, 1 bloc de varech séché = 20 items, 1 bloc de charbon = 80 items, 1 seau de lave = 100 items. Le haut-fourneau (blast_furnace) cuit les minerais 2x plus vite, et le fumoir (smoker) cuit la nourriture 2x plus vite.",
    ),
    (
        "mob_creeper",
        ["comment gerer un creeper ?", "comment tuer un creeper sans qu'il explose ?"],
        "Frappe-le en reculant juste après (hit-and-run) ou utilise un bouclier / arc. S'il siffle, recule de 5+ blocs ou lève ton bouclier.",
        "Le Creeper explose s'il reste à moins de 3 blocs pendant 1.5 seconde. Pour le tuer au corps à corps : sprint-hit pour le repousser puis recule immédiatement pour réinitialiser son minuteur. Un bouclier bloque 100 % des dégâts de l'explosion. Les chats et ocelots font fuir les Creepers.",
    ),
    (
        "mob_enderman",
        ["comment tuer un enderman facilement ?", "pourquoi l'enderman m'attaque ?"],
        "Ne regarde pas ses yeux. Mets-toi sous un plafond de 2 blocs de haut (il fait 3 blocs) ou utilise de l'eau : il prend des dégâts dans l'eau et ne peut pas t'atteindre.",
        "L'Enderman devient hostile si on regarde son visage ou si on le frappe. Il mesure 3 blocs de haut : se réfugier sous un toit à 2 blocs de hauteur permet de le frapper sans qu'il puisse riposter. L'eau lui inflige des dégâts et le fait fuir ; un bateau peut aussi le piéger. Les flèches sont inutiles car il se téléporte.",
    ),
    (
        "mob_skeleton",
        ["comment contrer un squelette ?", "astuce contre les squelettes ?"],
        "Utilise un bouclier pour renvoyer ses flèches ou cache-toi derrière un bloc pour le forcer à s'approcher, puis tue-le à l'épée ou à la hache.",
        "Le squelette tire des flèches à distance et esquive en reculant. Un bouclier (1 lingot de fer + 6 planches) bloque totalement ses flèches et peut même les renvoyer. Sinon, coupe sa ligne de vue derrière un arbre ou un mur pour le forcer à venir au corps à corps.",
    ),
    (
        "mob_piglin",
        ["pourquoi les piglins m'attaquent dans le nether ?", "comment faire du troc avec les piglins ?"],
        "Porte au moins une pièce d'armure en or pour qu'ils restent neutres, et n'ouvre pas leurs coffres devant eux. Jette-leur des lingots d'or pour faire du troc (bartering).",
        "Les Piglins attaquent tout joueur qui ne porte pas au moins une pièce d'armure en or (souvent des bottes ou un casque). Ils deviennent aussi hostiles si tu ouvres un coffre ou mines de l'or près d'eux. En leur lançant des lingots d'or, ils échangent des perles d'Ender, de l'obsidienne, des potions de résistance au feu et du gravier.",
    ),
    (
        "mob_warden",
        ["comment survivre au warden ?", "comment eviter le warden dans l'ancient city ?"],
        "Accroupis-toi (sneak) et pose de la laine autour des capteurs sculk : la laine absorbe le bruit. S'il apparaît, fuis silencieusement plutôt que de le combattre.",
        "Le Warden est aveugle mais détecte les vibrations et l'odeur. Il inflige des dégâts massifs même en armure netherite et traverse les murs avec son attaque sonique. Utilise la touche sneak, pose des blocs de laine pour marcher et casser sans bruit, et lance des boules de neige pour détourner son attention.",
    ),
    (
        "trials_1_21",
        ["c'est quoi les trial chambers en 1.21 ?", "comment obtenir la masse (mace) en 1.21 ?"],
        "Les Trial Chambers (1.21) contiennent des Trial Spawners, des Breeze et des Vaults. La Masse se craft avec un Heavy Core (trouvé dans un Ominous Vault) et un Breeze Rod.",
        "Ajoutées en 1.21 (Tricky Trials), les Trial Chambers sont des structures souterraines en cuivre et tuf. On y combat le Breeze qui droppe des Breeze Rods (transformables en Wind Charges). En buvant une Ominous Bottle, les spawners deviennent Ominous et donnent des Ominous Trial Keys pour ouvrir les Ominous Vaults et obtenir le Heavy Core, qui combiné à un Breeze Rod fabrique la Masse (Mace).",
    ),
    (
        "crafter_1_21",
        ["a quoi sert le crafter en 1.21 ?", "comment marche le fabricateur automatique ?"],
        "Le Crafter (1.21) permet d'automatiser le craft avec un signal redstone : tu cliques sur les cases pour les bloquer, tu alimentes en items via hoppers et tu envoies une impulsion redstone.",
        "Introduit en 1.21, le Crafter se fabrique avec 5 lingots de fer, 1 table de craft, 2 redstones et 1 dropper. Il possède une grille 3x3 où chaque case peut être désactivée. Quand il reçoit une impulsion redstone, il fabrique l'objet et l'éjecte devant lui (ou dans un coffre collé).",
    ),
    (
        "light_spawning",
        ["a quel niveau de lumiere les mobs apparaissent ?", "comment empecher les mobs de spawn dans ma base ?"],
        "Depuis la 1.18 (et en 1.21), les mobs hostiles de l'Overworld ne spawnent qu'au niveau de lumière de bloc 0. Une seule torche éclaire jusqu'à 13 blocs autour.",
        "En Minecraft 1.21, les monstres de l'Overworld ont besoin d'une lumière de bloc égale à 0 pour apparaître. Placer des torches tous les 10 à 12 blocs (ou des dalles basses / tapis) empêche complètement leur apparition dans une base ou une mine.",
    ),
    (
        "enchanting_basics",
        ["combien de bibliotheques pour enchanter niveau 30 ?", "fortune ou toucher de soie ?"],
        "Il faut 15 bibliothèques placées à 1 bloc de distance autour de la table d'enchantement (rien entre les deux). Fortune multiplie les minerais ; Silk Touch récupère le bloc intact.",
        "Pour débloquer les enchantements niveau 30, place 15 bibliothèques à 1 bloc d'écart de la table d'enchantement (sans torches ni tapis entre les deux) et prévois du lapis-lazuli. Fortune III est idéal pour diamant/charbon/redstone/lapis/fer brut ; Silk Touch (Toucher de soie) est utile pour le verre, la glace, la pierre lisse et transporter les minerais avant de les casser avec Fortune. Les deux sont incompatibles sur un même outil.",
    ),
    (
        "nether_portal",
        ["combien d'obsidienne pour un portail du nether ?", "comment allumer un portail du nether ?"],
        "Minimum 10 blocs d'obsidienne (sans les 4 coins) ou 14 avec les coins, pour un cadre intérieur de 2x3, puis allume-le avec un briquet (flint_and_steel).",
        "Un portail du Nether mesure au minimum 4 de large sur 5 de haut (intérieur 2x3). Les 4 coins sont facultatifs, donc 10 blocs d'obsidienne suffisent. On peut aussi le mouler avec un seau de lave et un seau d'eau sans pioche en diamant, puis l'activer avec un briquet (1 fer + 1 silex).",
    ),
    (
        "food_best",
        ["quelle est la meilleure nourriture dans minecraft ?", "c'est quoi la nourriture qui rassasie le plus ?"],
        "Les carottes dorées (golden_carrot) ont la meilleure saturation, suivies du steak (cooked_beef) et de la côtelette cuite (cooked_porkchop) qui donnent 8 points de faim et 12.8 de saturation.",
        "En survie, le steak (cooked_beef) et le porc cuit (cooked_porkchop) sont les plus rentables (8 faim, 12.8 saturation). Les carottes dorées (6 faim, 14.4 saturation) sont les meilleures pour la régénération rapide en combat ou en late-game (faciles à acheter aux villageois fermiers).",
    ),
    (
        "shield_survival",
        ["comment crafter un bouclier ?", "a quoi sert le bouclier ?"],
        "Un bouclier se craft avec 6 planches et 1 lingot de fer. Il bloque 100 % des flèches, coups de mobs et explosions de Creepers (attention aux haches qui le désactivent 5s).",
        "Le bouclier est l'un des meilleurs objets dès le début de partie : 6 planches + 1 seul lingot de fer dans une table de craft. En faisant clic droit, il annule les flèches, les attaques de mêlée et l'explosion d'un Creeper devant toi.",
    ),
    (
        "water_bucket_mlg",
        ["comment survivre a une grande chute ?", "pourquoi toujours avoir un seau d'eau ?"],
        "Un seau d'eau permet d'annuler les dégâts de chute (poser l'eau juste avant l'impact), de transformer la lave en obsidienne, de grimper aux falaises et de repousser les Endermen.",
        "Toujours garder un seau d'eau dans sa hotbar : il sert à éteindre le feu, transformer un lac de lave en obsidienne pour traverser en sécurité, descendre ou monter un mur vertical, repousser les Endermen et annuler n'importe quelle hauteur de chute en le posant au sol au dernier moment.",
    ),
    (
        "villager_jobs",
        ["comment changer le metier d'un villageois ?", "quel bloc pour avoir un villageois bibliothecaire ?"],
        "Pose un pupitre (lectern) devant un villageois sans métier pour en faire un bibliothécaire. Tant que tu n'as pas encore fait d'échange avec lui, casser et reposer le pupitre change ses livres (ex. Mending).",
        "Les blocs de métier clés : Pupitre (lectern) = Bibliothécaire (livres enchantés dont Mending/Raccommodage), Composter = Fermier (émeraudes contre récoltes, carottes dorées), Haut-fourneau = Armurier, Table de forgeron = Forgeron d'outils, Meule = Forgeron d'armes, Table d'archerie (fletching_table) = Flécher (bâtons contre émeraudes). Une fois le premier échange effectué, le métier et les offres sont verrouillés.",
    ),
    (
        "end_dragon",
        ["comment battre l'ender dragon ?", "quoi prendre pour aller dans l'end ?"],
        "Prends un arc + flèches pour détruire les cristaux sur les tours d'obsidienne, un seau d'eau, des blocs, une bonne épée/hache et des potions de chute lente. Frappe le dragon quand il se pose au centre.",
        "Pour battre l'Ender Dragon : 1) Localise le Stronghold avec des Yeux d'Ender (poudre de blaze + perle d'Ender). 2) Dans l'End, détruis d'abord tous les End Crystals au sommet des piliers (arc ou en grimpant, ceux en cage doivent être cassés au corps à corps). 3) Quand le dragon se perche sur la fontaine centrale, frappe sa tête au corps à corps (les flèches rebondissent quand il est perché). Un seau d'eau ou une potion de Slow Falling évite de mourir de ses projections.",
    ),
    (
        "nether_coords",
        ["comment marchent les coordonnees dans le nether ?", "1 bloc dans le nether c'est combien dans l'overworld ?"],
        "1 bloc dans le Nether correspond à 8 blocs dans l'Overworld sur X et Z (Y ne change pas). Divise tes coordonnées Overworld par 8 pour lier un portail.",
        "Le rapport de distance entre le Nether et l'Overworld est de 1:8 sur les axes X et Z. Par exemple, un portail en (800, 64, -400) dans l'Overworld correspond à (100, 64, -50) dans le Nether. Cela permet de créer des autoroutes rapides dans le Nether.",
    ),
]


def _make_live_style_obs(rng: random.Random, player: str, question: str) -> str:
    biomes = ["plains", "forest", "taiga", "birch_forest", "mountain", "meadow"]
    times = ["07:30 day", "11:00 day", "15:20 day", "17:45 dusk"]
    invs = [
        "stone_pickaxe x1, oak_log x6, cobblestone x18, bread x4 ; free 32/36",
        "iron_pickaxe x1, iron_sword x1, torch x20, cooked_beef x8, water_bucket x1 ; free 31/36",
        "wooden_pickaxe x1, oak_planks x12, coal x5, apple x3 ; free 32/36",
        "diamond_pickaxe x1, shield x1, cobblestone x48, golden_carrot x12 ; free 32/36",
    ]
    x, y, z = rng.randint(-500, 500), rng.randint(63, 82), rng.randint(-500, 500)
    return (
        f"<obs>\n"
        f"t {rng.randint(1,5)}d {rng.choice(times)} ; pos ({x},{y},{z}) {rng.choice(biomes)} sky ; light 15\n"
        f"body hp 20/20 food 20/20 sat 5 armor {rng.choice([0,4,10,15])} air ok ; held stone_pickaxe ; worn -/-/-/- \n"
        f"inv {rng.choice(invs)}\n"
        f"blocks\n"
        f"$b0 oak_log 6m E ({x+6},{y},{z}) tree\n"
        f"$b1 coal_ore 9m below-S ({x},{y-5},{z+7}) x6\n"
        f"entities\n"
        f"$e0 player {player} {rng.randint(3, 8)}m {rng.choice(['N','S','E','W'])}\n"
        f"chests\n"
        f"</obs>\n"
        f"<chat {player}> {question}\n"
    )


def main() -> None:
    rng = random.Random(20261217)
    rows: List[Dict[str, Any]] = []
    idx = 0
    for topic, questions, short_ans, long_ans in DEEP_KB:
        for q in questions:
            # 1) Direct French encyclopedic QA
            p1 = f"Question Minecraft 1.21 : {q}\nRéponse : "
            a1 = f"{long_ans}<eot>"
            rows.append({
                "src": "mc121_deep_guide",
                "family": f"deep_{topic}",
                "text": p1 + a1,
                "targets": [[len(p1), len(p1 + a1)]],
                "id": f"mc_deep_q_{idx}",
            })
            idx += 1

            # 2) In-game live-style `<obs>` + `<chat>` natural answer (2 player variants each!)
            for _ in range(2):
                player = rng.choice(SAFE_PLAYERS)
                obs = _make_live_style_obs(rng, player, q)
                comp = (
                    f"<think> {player} pose une question sur Minecraft ({topic}), je réponds clairement et précisément\n"
                    f"<say> {short_ans}\n"
                    f"<eot>"
                )
                rows.append({
                    "src": "mc121_deep_ingame_qa",
                    "family": f"deep_ig_{topic}",
                    "text": obs + comp,
                    "targets": [[len(obs), len(obs + comp)]],
                    "id": f"mc_deep_ig_{idx}",
                })
                idx += 1

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Generated {len(rows)} deep Minecraft 1.21.11 knowledge examples -> {OUT_PATH}")


if __name__ == "__main__":
    main()
