"""Expanded, simulator-grounded station scenarios for the life family."""
import random

from families import NAMES, Script, pick, rand_time

KINDS = [
    "enchant", "enchant_low", "enchant_no_lapis", "enchant_choose", "enchant_no_table",
    "repair", "repair_self", "repair_no_anvil",
    "brew", "brew_multi", "brew_missing", "brew_no_stand",
    "stonecut", "stonecut_chain", "stonecut_no_cutter",
    "smith", "smith_no_table", "smith_missing",
]
WEIGHTS = {k: 1 for k in KINDS}
WEIGHTS.update({"enchant": 2, "repair": 2, "brew": 2, "stonecut": 2, "smith": 2})

ENCHANTABLE = [("iron_pickaxe", "pioche"), ("diamond_pickaxe", "pioche"), ("iron_sword", "epee"),
               ("diamond_sword", "epee"), ("bow", "arc"), ("iron_axe", "hache"), ("book", "livre")]
REPAIRABLE = [("iron_pickaxe", "pioche", "iron_ingot"), ("diamond_pickaxe", "pioche", "diamond")]
POTIONS = {"swiftness": ("sugar", "vitesse"), "healing": ("glistering_melon_slice", "soin"),
           "strength": ("blaze_powder", "force"), "fire_resistance": ("magma_cream", "resistance au feu"),
           "night_vision": ("golden_carrot", "vision nocturne")}
CUTS = [("stone", "stone_bricks", 1, "briques de pierre"), ("stone", "stone_slab", 2, "dalles de pierre"),
        ("stone", "stone_stairs", 1, "escaliers en pierre"), ("cobblestone", "cobblestone_stairs", 1, "escaliers en cobble"),
        ("cobblestone", "cobblestone_wall", 1, "murets en cobble"), ("cobblestone", "cobblestone_slab", 2, "dalles de cobble")]
SMITHABLE = [("diamond_pickaxe", "pioche"), ("diamond_sword", "epee"), ("diamond_chestplate", "plastron"),
             ("diamond_axe", "hache")]

ORDERS = {
    "enchant": ["enchante ma {fr} stp", "tu peux mettre un enchant sur la {fr} ?", "go enchante la {fr}",
                "jveux un enchant sur cette {fr}", "balance un enchant niveau {lvl} sur la {fr}", "la {fr} merite un enchant",
                "enchant la {fr} a la table", "tu me fais la {fr} enchantee vite fait", "mets un enchant sur mon outil", "enchant this {fr}",
                "la {fr} est vierge, fais le", "stp passe ma {fr} a la table"],
    "enchant_low": ["essaie le niveau 3 sur la {fr}", "prends le meilleur enchant possible pour ma {fr}", "enchante la {fr} au max",
                    "j ai pas beaucoup de niveaux mais tente un enchant", "slot 3 sur la {fr} si ca passe", "fais au mieux avec mes niveaux",
                    "tente un gros enchant sur la {fr}", "mets le meilleur slot dispo", "niveau trois go", "can you enchant my {fr}?",
                    "la {fr} prend le plus gros enchant possible", "vas y tente le slot 3"],
    "enchant_no_lapis": ["enchante la {fr}", "il faut un enchant sur cette {fr}", "tu peux faire un enchant vite fait", "mets un enchant stp",
                         "la {fr} attend son enchant", "enchant my {fr}", "vas a la table avec la {fr}", "j ai besoin d un enchant", "slot 1 sur l outil",
                         "tu sais enchante la {fr} ?", "fais briller la {fr}", "go table d enchant"],
    "enchant_choose": ["choisis l objet le plus utile a enchanter", "enchant un de mes outils, choisis lequel", "regarde mon inventaire et decide",
                       "quel item vaut le coup ? enchante le", "prends la pioche pour miner ou l epee, a toi de voir", "pick an item and enchant it",
                       "utilise le lapis sur le meilleur equipement", "j te laisse choisir l objet", "enchant ce qui manque le plus", "choisis entre arc et pioche",
                       "fais un choix malin pour l enchant", "a toi de voir quel outil enchanter"],
    "enchant_no_table": ["fais un enchant sur ma {fr}", "on a pas de table, debrouille toi pour en faire une", "fabrique la table d enchant si t as les trucs",
                         "il manque la table enchant, tu peux la crafter ?", "mets ma {fr} a la table", "enchant this item", "on devrait avoir une table ici",
                         "pose une table et enchante la {fr}", "la table est absente, regle ca", "fais l enchant meme sans table", "une table d enchant stp",
                         "installe la table puis enchante"],
    "repair": ["repare ma {fr} a l enclume", "la {fr} est abimee, retape la", "fais un petit repair de la {fr}", "repare cet outil avec le materiau adapte",
               "l enclume t attend, repare la {fr}", "ma {fr} va bientot casser, repare la", "can you fix my {fr}?", "remets un peu de durabilite sur la {fr}",
               "repare ma {fr} stp", "la {fr} fatigue, un coup d enclume", "outil use = repare le", "repare avec un lingot si possible"],
    "repair_self": ["mon outil est presque casse, repare le toi meme", "la pioche va lacher, pense a la reparer", "surveille l usure et repare l outil", "autonome: repare l outil abime",
                    "j ai vu la durabilite baisser, fais le necessaire", "outil low hp, repair it", "repare ta pioche avant qu elle casse", "occupe toi de l outil use",
                    "pas besoin d attendre que ca casse", "la hache est en fin de vie", "check ton equipement et repare", "si c est trop use passe a l enclume"],
    "repair_no_anvil": ["repare la {fr}", "y a pas d enclume ici, peux tu en faire une", "craft une enclume si t as assez de fer puis repare", "l enclume manque, vois si tu peux la fabriquer",
                        "va reparer la {fr} a l enclume", "outil abime et pas d enclume", "on a besoin de l enclume pour ce repair", "fais une enclume puis remets la pioche d aplomb",
                        "repair my tool", "t as de quoi craft une enclume ?", "repare ca si la station est faisable", "pas de station: trouve une solution"],
    "brew": ["brasse des potions de {fr}", "fais {n} potions de {fr}", "on a besoin de potion de {fr}", "lance un brassage de {fr}", "prepare {n} potions stp",
             "brew {n} {fr} potions", "tu peux faire de la {fr} en potion ?", "brasse ca a l alambic", "go potion de {fr}", "j ai besoin de {n} fioles de {fr}",
             "fais une potion de {fr} pour la sortie", "l alambic est libre, brasse"],
    "brew_multi": ["prepare des potions de {fr} et {other}", "brasse {fr} puis {other} pour le Nether", "fais des potions de {fr} et {other}",
                   "we need {fr} and {other} potions", "on part miner, fais {fr} et {other}", "brasse deux sortes: {fr} puis {other}",
                   "prepare de la {fr} puis de la {other}", "fais des potions de {fr} et {other} stp", "j ai besoin de deux types: {fr} et {other}",
                   "brasse {fr} et {other} avant le depart", "prepare {fr} et {other} pour le voyage", "fais une potion de {fr} puis une de {other}"],
    "brew_missing": ["brasse des potions de {fr}", "il manque un ingredient, vois si tu peux le trouver", "on a plus de verrue du nether, arrange ca si possible",
                     "fais une potion de {fr} avec ce qu on a", "ingredient manquant? dis moi lequel", "try brewing {fr}", "prepare des potions, check les ingredients",
                     "l alambic attend", "fais les potions meme si on doit miner un ingredient", "il nous faut de la {fr}", "cherche ce qui manque au brassage",
                     "brasse la potion demandee"],
    "brew_no_stand": ["brasse une potion de {fr}", "l alambic manque, craft en un si possible", "on a les ingredients mais pas de stand", "fabrique l alambic puis brasse",
                      "il faut un brewing stand ici", "pas d alambic, tu peux en poser un ?", "brew {fr}", "installe la station de potion", "cherche un alambic ou craft le",
                      "fais la potion si tu peux", "manque la station de brassage", "brasse apres avoir regle la station"],
    "stonecut": ["taille {n} {fr} stp", "fais des {fr} au tailleur", "convertis la pierre en {fr}", "j ai besoin de {n} {fr}", "stonecut un peu de roche en {fr}",
                 "passe {n} blocs au tailleur", "fabrique les {fr} pour le mur", "taille cette pierre", "tu peux faire des {fr} ?", "du stone en {fr} stp",
                 "go tailleur", "taille {n} fois pour avoir des {fr}"],
    "stonecut_chain": ["smelt le cobble en pierre puis taille des briques", "chaine four puis tailleur pour faire des briques", "transforme la roche: cuisson puis stonecut",
                       "j ai du cobble, sors moi des stone bricks", "smelt puis stonecut", "fais des dalles: cuis la pierre si besoin", "on a du cobble, prepare les escaliers",
                       "de cobble a stone bricks en passant par le four", "can you smelt and stonecut this?", "enchaÃ®ne les etapes jusqu aux briques", "passe par smelt puis tailleur",
                       "il me faut de la stone taille, pars du cobble"],
    "stonecut_no_cutter": ["taille la pierre en {fr}", "le tailleur manque, craft le si possible", "fais un tailleur et coupe la pierre", "pas de stonecutter, tu peux en faire un ?",
                           "fabrique la station puis taille {fr}", "stonecut {fr}", "il nous faut un tailleur ici", "pose un tailleur pour les dalles", "fais les {fr} au tailleur",
                           "manque la station, trouve de quoi la crafter", "installe le stonecutter", "taille ca si la station est faisable"],
    "smith": ["passe ma {fr} en netherite", "upgrade la {fr} a la table de forge", "ameliore cet item en netherite", "forge une netherite {fr}",
              "smith ma {fr} stp", "transforme la pioche diamant", "upgrade my diamond gear", "mets le lingot et le modele sur la {fr}", "fais l upgrade netherite",
              "table de forge: upgrade la {fr}", "j ai un modele, ameliore la {fr}", "go netherite pour la {fr}"],
    "smith_no_table": ["upgrade la {fr} en netherite", "la table de forge manque, craft en une si possible", "fabrique la station et ameliore la pioche",
                       "pas de smithing table, fais en une", "il faut une table de forge", "smith mon item", "pose la station puis upgrade", "on a le modele et le lingot mais pas la table",
                       "table absente: vois si tu peux la crafter", "ameliore ma {fr}", "craft smithing table puis upgrade", "termine l upgrade si possible"],
    "smith_missing": ["ameliore la {fr} en netherite", "on a pas le lingot, dis le ou trouve en un", "cherche le modele de forge manquant", "upgrade la pioche diamant si le matos suffit",
                      "il manque un composant de netherite", "smith this gear", "fais le point sur ce qui manque", "passe la {fr} en netherite", "pas de template? explique",
                      "termine l upgrade avec les ressources dispo", "j ai besoin du plastron netherite", "tu peux upgrader sans tous les composants ?"],
}

THINKS = [
    "la fiche montre {lvl} niveaux et {lapis} lapis, je choisis un slot abordable",
    "sans lapis la table ne consomme rien, je dois le signaler clairement",
    "je regarde quel outil est present avant de choisir quoi enchanter",
    "l objet a deja un enchant, la table le refuserait",
    "l enclume est a {dist} blocs, je peux reparer si l outil est use et que j ai un niveau",
    "je ne repare pas un outil intact: le sim refuse cette action",
    "la durabilite est basse, le materiau doit correspondre a l outil",
    "pour brasser il faut verrue, ingredient, combustible et bouteilles d eau",
    "plusieurs potions se font en actions distinctes avec leurs ingredients respectifs",
    "sans verrue je ne peux pas improviser la recette, je dis ce qui manque",
    "le tailleur doit etre proche et la recette accepte {src} vers {out}",
    "j ai du cobble; pour obtenir de la stone il faut le cuire avant le tailleur",
    "une entree de tailleur donne {amount} sortie(s), je calcule le nombre d entrees",
    "l upgrade demande diamant, lingot, template et table de forge",
    "la table absente est craftable seulement si les composants de recette sont la",
    "j annonce le blocage au lieu de pretendre que la recette a marche",
]
THOUGHTS = {
    "enchant": ["j ai {lvl} niveaux et {lapis} lapis, je prends le slot {slot} pour cette {fr}", "la {fr} est dans l inventaire et la table est a {dist} blocs",
               "le slot {slot} demande assez de niveaux et autant de lapis", "je verifie que la {fr} n a pas deja d enchant avant d agir",
               "je garde un slot coherent avec mes {lvl} niveaux", "la table est visible a {dist} blocs, le lapis est bien la",
               "je choisis la {fr}, elle est enchantable", "le slot 1 coute peu, le slot {slot} monte davantage", "j ai le lapis necessaire pour le slot choisi",
               "la fiche confirme {lvl} niveaux, je lance l enchant sur la {fr}"],
    "enchant_low": ["j ai {lvl} niveaux seulement, le slot 3 risque de depasser mon niveau", "je prends le slot 1 pour rester sous mes {lvl} niveaux",
                    "le lapis est la mais les niveaux limitent le choix", "slot 1 coute un niveau, c est le seul choix sur", "je ne tente pas un cout de trois niveaux avec {lvl}",
                    "la table est proche, je choisis un enchant abordable", "la {fr} est presente et sans enchant", "le meilleur choix valide ici est le slot 1",
                    "je regarde le niveau avant de cliquer le slot", "pas assez d xp pour le slot 3, je prends le premier"],
    "enchant_no_lapis": ["la fiche montre zero lapis et {lvl} niveaux, impossible de payer un slot", "je vois la table mais pas de lapis dans l inventaire",
                         "sans lapis le sim refuserait l enchant, je le dis", "le niveau est suffisant, le materiau lapis manque", "je ne gaspille pas de tour sur une recette impossible",
                         "il faut miner lapis ore ou en recuperer avant", "l outil est la, le lapis manque", "la table seule ne suffit pas pour enchanter",
                         "je n annonce pas un enchant qui n a pas eu lieu", "j explique le blocage et ou trouver le lapis"],
    "enchant_choose": ["je compare les outils visibles: la {fr} sera la plus utile pour la prochaine tache", "je choisis la {fr}, elle est dans l inventaire et enchantable",
                       "la pioche sert a miner, je lui donne la priorite", "j ai {lvl} niveaux et {lapis} lapis pour le choix", "je prends un outil vierge pour ne pas perdre le lapis",
                       "l arc ou la pioche: la {fr} aidera le plus ici", "je regarde les items presentes avant de choisir", "la table est a {dist} blocs, je peux faire cet enchant",
                       "je reserve les niveaux et choisis une seule piece", "le choix est fait: j enchante la {fr}"],
    "enchant_no_table": ["la table manque mais j ai les quatre obsidiennes, deux diamants et un livre", "les composants de la recette sont la, je peux crafter la table",
                         "je pose une table de craft puis fabrique la table d enchant", "apres craft je place la station a cote", "il faut les trois composants de recette et je les ai",
                         "je ne lance pas enchant avant que la table existe", "l outil et le lapis attendront la station", "la recette consomme le livre, pas l outil choisi",
                         "la table craft est a portee pour l enchant suivant", "j installe la station puis je verifie les niveaux"],
    "repair": ["la pioche est usee par le minage et l enclume est a {dist} blocs", "j ai {lvl} niveaux et le materiau correspondant est dans l inventaire",
               "le materiau de reparation correspond a cette pioche, je le consomme a l enclume", "je verifie qu elle est abimee avant de payer un niveau",
               "la station est proche et le lingot est bon pour cet outil", "je restaure de la durabilite sans remplacer la pioche",
               "je garde le bon outil et utilise un seul materiau", "l enclume et les niveaux sont necessaires pour le repair",
               "je ne tente pas une reparation sans usure", "l outil a servi, le lingot peut le remettre en etat"],
    "repair_self": ["je viens de miner avec la pioche, je la passe a l enclume avant de continuer", "la fiche montre mon outil et le lingot adapte",
                    "je gere l usure tout seul tant que l enclume et l xp sont la", "la reparation coute un niveau, j en ai {lvl}",
                    "je ne laisse pas la pioche se casser en plein minage", "je controle l outil avant de reprendre la tache", "le materiau correspond a la pioche choisie",
                    "j ai use l outil pendant le minage, l enclume est visible a {dist} blocs", "un repair maintenant evite de perdre l outil plus tard",
                    "je garde la pioche au lieu d en fabriquer une autre"],
    "repair_no_anvil": ["l enclume manque, mais j ai trois blocs de fer et quatre lingots pour la recette", "je peux craft l enclume avec les composants presents",
                        "je pose une table de craft, fabrique l enclume, puis repare", "l outil est d abord use au minage, la reparation sera utile",
                        "je n essaie pas repair tant que la station n est pas posee", "les lingots suffisent aussi pour reparer apres le craft",
                        "la recette coute trois blocs et quatre lingots", "je place l enclume dans un espace libre a proximite", "apres installation je verifie la durabilite",
                        "la station se fabrique ici, les materiaux sont dans mon sac"],
    "brew": ["j ai des bouteilles d eau, de la verrue et {fr} comme ingredient", "l alambic est a {dist} blocs et le combustible est la",
             "la recette de {fr} passe par la verrue du nether", "je brasse {amount} bouteille(s) en une fois", "le blaze powder alimente l alambic",
             "je verifie ingredient et bouteilles avant de lancer", "une potion demande un ingredient specifique et la verrue", "je fais la quantite demandee sans depasser les ingredients",
             "l alambic et l eau sont visibles sur la fiche", "je lance la recette de {fr} avec le stock disponible"],
    "brew_multi": ["je brasse la premiere recette puis je change d ingredient pour l autre potion", "chaque potion utilise sa propre verrue et son ingredient",
                    "j ai les bouteilles et le combustible pour les deux passages", "je ne melange pas les ingredients des deux recettes", "l alambic est a {dist} blocs",
                    "la premiere potion est faite, je passe a la seconde", "je controle le stock avant chaque brassage", "les deux types demandent deux actions distinctes",
                    "je garde une bouteille pour la deuxieme recette", "je brasse deux potions avec les ingredients presents"],
    "brew_missing": ["la verrue du nether manque dans l inventaire, la recette est bloquee", "sans nether wart je ne peux pas faire cette potion",
                     "l alambic est la mais un ingredient manque", "je dois trouver de la verrue avant de lancer", "je nomme l ingredient manquant au joueur",
                     "le sim refuserait le brassage, je ne le pretend pas reussi", "les autres composants ne remplacent pas la verrue", "pas de potion tant que l ingredient ne revient pas",
                     "je peux proposer de recuperer la verrue au Nether", "je signale le manque au lieu d envoyer une action inutile"],
    "brew_no_stand": ["l alambic manque, j ai trois cobbles et une blaze rod pour le craft", "je fabrique d abord la station avec les composants presents",
                       "la recette demande une table de craft, je la pose", "apres craft je place l alambic et brasse", "je garde le combustible et les ingredients pour la potion",
                       "la station sera a portee apres placement", "les trois cobbles et la blaze rod font un brewing stand", "pas de brassage avant la pose de l alambic",
                       "l eau est proche et les bouteilles sont pretes", "je commence par resoudre le manque de station"],
    "stonecut": ["la recette accepte {src} et produit {out}, le tailleur est a {dist} blocs", "chaque entree donne {amount} sortie(s), je calcule le nombre de blocs",
                 "j ai assez de {src} pour la quantite demandee", "je taille au tailleur plutot que de gaspiller la recette", "le bloc {out} est bien une sortie valide",
                 "je verifie le stock avant d envoyer la taille", "la station est visible dans la fiche", "je transforme {src} en {out}",
                 "la quantite d entrees donne au moins le nombre de sorties demandees", "je lance la recette connue du tailleur"],
    "stonecut_chain": ["j ai {amount} cobbles, le four et le charbon sont la pour faire la stone", "je cuis le cobble puis taille la stone en briques",
                       "le four est a proximite et le tailleur aussi", "chaque cobble donne une stone pour la deuxieme etape", "je cuis seulement la quantite dont j ai besoin",
                       "la recette de stone bricks prend une stone par sortie", "le charbon suffit pour la cuisson", "apres smelt je verifie la stone avant de tailler",
                       "je garde les etapes dans l ordre four puis tailleur", "j enchaine cuisson et taille avec les stations visibles"],
    "stonecut_no_cutter": ["le tailleur manque, j ai trois pierres et un lingot pour le fabriquer", "je pose la table de craft puis fais le stonecutter",
                            "les materiaux suffisent a la recette de la station", "je place le tailleur avant de lancer la taille", "je garde la pierre restante pour fabriquer la sortie",
                            "la station sera proche une fois posee", "sans tailleur la taille echouerait", "je regle d abord l absence de station",
                            "j ai bien les trois pierres et le lingot de fer", "apres craft je taille la recette demandee"],
    "smith": ["j ai le diamant, le lingot de netherite et le template d upgrade", "la table de forge est a {dist} blocs", "je passe {fr} en netherite avec le modele requis",
              "le template sera consomme avec le lingot", "je verifie les trois composants avant l upgrade", "la recette accepte cette piece en diamant",
              "l item cible est present dans l inventaire", "la station de forge est visible sur la fiche", "je garde le meme type d outil apres upgrade",
              "je lance l upgrade netherite complet"],
    "smith_no_table": ["la table de forge manque mais les quatre planches et deux lingots sont la", "je fabrique la station avant l upgrade",
                       "je pose la table de craft puis smithing table", "le template et le lingot netherite restent pour l upgrade", "je place la station dans une case libre",
                       "apres la pose je verifie le diamant et le template", "la recette de la table est faisable avec mon inventaire", "pas de smith avant la station",
                       "j ai les composants de forge et ceux de la station", "je regle l absence de table puis j upgrade"],
    "smith_missing": ["le template d upgrade manque, je ne peux pas faire la recette", "j ai le lingot mais sans modele la forge refusera",
                      "il faut diamant, lingot et template ensemble", "je dis exactement quel composant manque", "pas d upgrade netherite sans le modele",
                      "je ne lance pas une action vouee a echouer", "la table est presente, le souci vient du materiel", "il faut recuperer le template d abord",
                      "je ne peux pas remplacer le modele par un autre item", "j annonce le blocage honnetement"],
}

_THINK_EXTRA = {
    "enchant": ["ma {fr} est la bonne, j ai {lvl} niveaux et {lapis} lapis", "je donne un enchant a ma {fr} avant de repartir"],
    "enchant_low": ["avec {lvl} niveaux et {lapis} lapis, je tente un enchant leger", "je garde ma {fr}, un petit enchant vaut mieux que rien"],
    "enchant_no_lapis": ["j ai {lvl} niveaux mais 0 lapis, l enchant attendra", "ma {fr} est prete, il me manque juste le lapis"],
    "enchant_choose": ["j ai {lvl} niveaux et {lapis} lapis, la {fr} me servira le plus", "je choisis la {fr} pour la prochaine sortie"],
    "enchant_no_table": ["les 2 diamants, 4 obsidiennes et le livre sont la", "je pose la table puis j enchante ma {fr} avec {lapis} lapis"],
    "repair": ["ma {fr} a servi {amount} fois, je la remets en etat", "j ai {lvl} niveaux et le bon materiau pour la {fr}"],
    "repair_self": ["apres {amount} blocs mines, ma {fr} a besoin d un coup d enclume", "j ai {lvl} niveaux, je repare ma {fr} avant de continuer"],
    "repair_no_anvil": ["j ai 3 blocs de fer et 4 lingots pour l enclume, puis je retape ma {fr}", "ma {fr} a servi {amount} fois, je m occupe de son usure"],
    "brew": ["je brasse {amount} bouteilles de {fr} avec l ingredient adapte", "j ai les fioles et le combustible pour {amount} potions de {fr}"],
    "brew_multi": ["je prepare {amount} fioles, puis je change de potion", "les deux potions auront chacune leur ingredient"],
    "brew_missing": ["il y a {amount} fioles mais 0 verrue du Nether, pas de {fr}", "je n ai pas la verrue; {amount} bouteilles restent vides"],
    "brew_no_stand": ["j ai 3 cobbles et 1 blaze rod pour poser l alambic", "les {amount} fioles de {fr} attendent la station"],
    "stonecut": ["j ai {amount} blocs de {src}; je les taille en {out}", "il me faut {amount} {fr}, le tailleur est a {dist} blocs"],
    "stonecut_chain": ["je cuis {amount} cobbles puis taille la pierre en {out}", "j ai {amount} charbons pour faire la pierre avant la taille"],
    "stonecut_no_cutter": ["3 pierres et 1 lingot suffisent pour poser le tailleur", "je taille {amount} blocs en {out} pour avoir {fr}"],
    "smith": ["j ai le diamant, 1 lingot et le modele pour ma {fr}", "je garde ma {fr} et la passe en netherite"],
    "smith_no_table": ["4 planches et 2 lingots font la table de forge", "je pose la station puis passe ma {fr} en netherite"],
    "smith_missing": ["la table est la, mais le modele d upgrade manque", "sans le template, ma {fr} reste en diamant"],
}
REPAIR_START_THOUGHTS = {
    "repair": ["je mine {mine_n} blocs avec la {fr}, puis je verifie son usure", "je fais {mine_n} blocs a la pioche avant de la remettre en etat",
               "je vais miner {mine_n} blocs, ensuite je passe la {fr} a l enclume", "la {fr} va travailler sur {mine_n} blocs, je la retape apres",
               "je mine {mine_n} blocs avec cette {fr} et je m occupe de sa durabilite", "encore {mine_n} blocs a miner avant de reparer la {fr}",
               "je prends la {fr} pour {mine_n} blocs, puis un coup d enclume", "je vais user un peu la {fr} sur {mine_n} blocs et la reparer",
               "apres {mine_n} blocs de pierre, je repasse la {fr} a l enclume", "je mine {mine_n} blocs avec ma {fr} et je la retape ensuite",
               "la {fr} travaille sur {mine_n} blocs, je verifie apres", "je fais {mine_n} blocs avec la {fr}, puis je lui rends de la durabilite"],
    "repair_self": ["je vais miner {mine_n} blocs avec la {fr} et gerer son usure ensuite", "je fais {mine_n} blocs a la pioche, je m occupe de l outil apres",
                    "je prends la {fr} pour {mine_n} blocs, puis je la retape sans attendre", "apres {mine_n} blocs, je verifierai si la {fr} doit passer a l enclume",
                    "je mine {mine_n} blocs et je garde un oeil sur ma {fr}", "la {fr} va casser de la pierre sur {mine_n} blocs, je gere la suite",
                    "je fais {mine_n} blocs avec ma {fr}, puis je m occupe de sa durabilite", "je pars miner {mine_n} blocs et je retape la {fr} avant de continuer",
                    "je vais faire {mine_n} blocs a la pioche, l enclume est juste la", "ma {fr} va servir sur {mine_n} blocs, je la repare ensuite",
                    "je mine {mine_n} blocs, puis je verifie ma {fr} avant de repartir", "je prends soin de la {fr} apres {mine_n} blocs mines"],
    "repair_no_anvil": ["je mine {mine_n} blocs avec la {fr}, puis je lui trouve une solution", "je fais {mine_n} blocs avant de remettre ma {fr} en etat",
                        "la {fr} travaille sur {mine_n} blocs, ensuite je m occupe du manque d enclume", "je vais miner {mine_n} blocs puis reparer la {fr}",
                        "apres {mine_n} blocs, je fabrique ce qu il faut pour retaper la {fr}", "je prends la {fr} pour {mine_n} blocs, je reglerai sa durabilite apres",
                        "je mine {mine_n} blocs avec la {fr}; il faudra une enclume ensuite", "la {fr} fait {mine_n} blocs puis je lui rends sa durabilite",
                        "je fais {mine_n} blocs a la pioche, puis je m occupe de la station", "ma {fr} va servir sur {mine_n} blocs avant la reparation",
                        "je mine {mine_n} blocs, apres je regle l enclume et la {fr}", "je vais user la {fr} sur {mine_n} blocs puis la retaper"],
}
for _kind, _extra in _THINK_EXTRA.items():
    THOUGHTS[_kind].extend(_extra)
    THOUGHTS[_kind][:] = [x.replace("slot", "niveau").replace("recette", "preparation").replace("entree", "bloc") for x in THOUGHTS[_kind]]
SAYS = {
    "enchant": ["ta {fr} a recu {enchant}", "{enchant} est pose sur la {fr}, prete a miner", "j ai enchante la {fr} avec {enchant}",
                "la {fr} est amelioree avec {enchant}; le lapis a ete consomme", "{enchant} est maintenant sur ta {fr}", "ta {fr} a {enchant} pour la sortie",
                "enchant termine: {enchant} sur la {fr}", "la {fr} a {enchant}, garde-la pour miner"],
    "enchant_low": ["la {fr} a pris {enchant} au cout modeste", "j ai choisi {enchant}, ca passe avec tes niveaux", "ta {fr} est enchantee avec {enchant} sans vider ton xp",
                    "{enchant} est pose sur la {fr}", "j ai ameliore la {fr} avec {enchant} et tes {lvl} niveaux", "la {fr} a {enchant}, son petit boost est fait",
                    "l enchant {enchant} est sur la {fr}, avec seulement {lvl} niveaux depenses", "la {fr} est prete avec {enchant}, ton xp est encore la"],
    "enchant_no_lapis": ["je n ai pas pu enchanter la {fr}: il y a 0 lapis", "la {fr} attendra, il faut du lapis pour payer", "pas d enchant cette fois, ton sac a 0 lapis",
                         "j ai {lvl} niveaux mais aucun lapis pour la table", "ramene du lapis et je m occupe de la {fr}", "la table est prete, mais sans lapis la {fr} reste nue",
                         "0 lapis dans le sac, donc pas d enchant sur la {fr}", "tes {lvl} niveaux ne remplacent pas le lapis pour la {fr}"],
    "enchant_choose": ["j ai choisi la {fr} et lui ai mis {enchant}", "la {fr} m a semble utile, elle a maintenant {enchant}", "c est la {fr} qui a recu {enchant}",
                       "j ai pris la {fr} dans ton equipement et pose {enchant}", "la {fr} est amelioree avec {enchant} pour la prochaine sortie", "j ai choisi la {fr} et enchante avec {enchant}",
                       "j ai compare tes outils et {enchant} est sur la {fr}", "la {fr} etait le meilleur choix; elle a {enchant}"],
    "enchant_no_table": ["j ai pose la table puis mis {enchant} sur ta {fr}", "la table est installee et {enchant} est sur la {fr}", "ta {fr} a {enchant}; la station est juste a cote",
                         "les 2 diamants et 4 obsidiennes ont servi a la table; ta {fr} a {enchant}", "j ai regle la station et pose {enchant} sur la {fr}", "la {fr} a {enchant}, table d enchant posee",
                         "la table est prete et {enchant} est sur la {fr}", "j ai utilise le livre et les 2 diamants, ta {fr} a {enchant}"],
    "repair": ["ta {fr} est reparee, tu peux repartir miner", "j ai remis ta {fr} en etat avec le bon materiau", "l enclume a retape la {fr}",
               "la {fr} a retrouve de la durabilite", "j ai garde ta {fr}, elle ne va pas casser tout de suite", "reparation faite: ta {fr} est de nouveau utile",
               "ta {fr} est remise d aplomb, garde un oeil dessus", "j ai repare la {fr} avant qu elle lache"],
    "repair_self": ["j ai repare ma {fr} apres {mine_n} blocs mines", "ma {fr} est retapee, je peux continuer", "j ai pris le temps de reparer la {fr} avant qu elle casse",
                    "la {fr} a retrouve de la durabilite apres le minage", "outil repare apres {mine_n} blocs, je reprends", "j ai garde ma {fr}, elle est de nouveau utilisable",
                    "l enclume a remis ma {fr} en etat", "j ai gere l usure de la {fr}, on continue"],
    "repair_no_anvil": ["j ai fabrique l enclume puis repare ta {fr}", "ta {fr} est remise en etat, l enclume est posee", "j ai utilise 3 blocs de fer et 4 lingots pour la station, puis repare",
                         "l enclume est prete et ta {fr} a retrouve de la durabilite", "j ai resolu le manque de station et retape la {fr}", "ta {fr} est reparee, tu peux repartir",
                         "la {fr} ne va plus lacher tout de suite", "station installee, reparation terminee sur la {fr}"],
    "brew": ["j ai brasse {n} potion(s) de {fr}", "tes {n} fioles de {fr} sont pretes", "{n} potion(s) de {fr} dans ton sac, c est fait",
             "j ai prepare {n} potions de {fr} pour la sortie", "les {n} bouteilles de {fr} sont brassees", "tu as {n} potion(s) de {fr} en plus",
             "brassage termine: {n} fioles de {fr}", "j ai laisse {n} potion(s) de {fr} dans l inventaire"],
    "brew_multi": ["j ai brasse {n} potion(s) de {fr} et 1 de {other}", "tes {n} fioles de {fr} et 1 de {other} sont pretes", "{n} de {fr} et 1 de {other} dans ton sac",
                   "les deux brassages sont faits: {n} {fr}, puis 1 {other}", "tu as {n} potions de {fr} et 1 de {other}", "j ai garde {n} fioles de {fr} et 1 de {other}",
                   "deux sortes pretes: {n} de {fr} et 1 {other}", "brassage termine: {n} {fr} et 1 {other}"],
    "brew_missing": ["je n ai pas brasse: 0 verrue du Nether, il en faut pour commencer", "il manque la verrue du Nether, tes fioles sont restees intactes",
                     "pas de potion de {fr}: il n y a aucune verrue du Nether", "ramene de la verrue et je brasse les potions de {fr}",
                     "l ingredient qui bloque est la verrue du Nether", "j ai verifie: zero verrue, donc pas de potion de {fr}",
                     "les fioles attendent; il manque la verrue du Nether", "je ne peux pas faire {fr} sans verrue du Nether"],
    "brew_no_stand": ["j ai pose l alambic puis brasse {n} potion(s) de {fr}", "la station est installee, tes {n} potions de {fr} sont pretes",
                       "{n} fioles de {fr} sont brassees, l alambic est pose", "j ai gere le brassage et le manque d alambic", "tu as tes {n} potions de {fr} pour le voyage",
                       "station posee, brassage fini: {n} de {fr}", "l alambic est la et les potions de {fr} aussi", "brassage termine, {n} potion(s) de {fr}"],
    "stonecut": ["j ai taille {n} {fr} pour ta construction", "tes {n} {fr} sont prets pour le mur", "j ai transforme la pierre en {n} {fr}",
                 "voila {n} {fr} pour l escalier", "le tailleur a sorti {n} {fr}", "{n} {fr} sont dans ton sac", "j ai taille juste ce qu il faut: {n} {fr}", "tes blocs de {fr} sont prets"],
    "stonecut_chain": ["j ai cuit le cobble puis taille {n} {fr}", "la pierre est sortie du four et {n} {fr} sont prets", "j ai fait la cuisson puis le tailleur: {n} {fr}",
                       "ton cobble est devenu {n} {fr} apres cuisson", "j ai enchaine four et taille, {n} {fr} pour construire", "{n} {fr} tailles a partir du cobble",
                       "la transformation est faite: {n} {fr}", "j ai converti le cobble en {n} {fr}"],
    "stonecut_no_cutter": ["j ai pose le tailleur et taille {n} {fr}", "la station est construite, tes {n} {fr} sont prets", "j ai fabrique le tailleur puis sorti {n} {fr}",
                           "{n} {fr} tailles, le tailleur reste sur place", "j ai regle le manque de station et fait tes blocs", "le tailleur est pose, voila {n} {fr}",
                           "ta construction a ses {n} {fr}", "tailleur installe et {n} {fr} dans ton sac"],
    "smith": ["ta {fr} est passee en netherite", "l upgrade est faite sur la {fr}", "j ai garde ta {fr} et l ai renforcee en netherite",
              "la {fr} netherite est prete pour le Nether", "ton materiel a ete ameliore: {fr} en netherite", "la table a forge a fait son travail sur la {fr}",
              "ta {fr} est plus solide, upgrade terminee", "j ai passe la {fr} en netherite"],
    "smith_no_table": ["j ai fabrique la table de forge puis passe ta {fr} en netherite", "la station est posee et l upgrade de la {fr} est faite", "ta {fr} est en netherite, table installee",
                       "j ai resolu le manque de table; ta {fr} est amelioree", "upgrade terminee sur la {fr}, la station reste la", "la forge est prete et ta {fr} aussi",
                       "ta {fr} a son upgrade netherite", "table posee, {fr} renforcee pour le Nether"],
    "smith_missing": ["pas d upgrade: il manque le template netherite", "la table est la, mais le modele d upgrade manque", "il me faut le template pour passer ta {fr} en netherite",
                      "ta {fr} reste en diamant, le modele n est pas dans le sac", "sans le template je ne peux pas finir l upgrade", "il manque le modele netherite, pas la station",
                      "ramene le template et je renforce ta {fr}", "l upgrade de la {fr} attend son template"],
}

# Each request names the outcome. M2X inspects the inventory and handles a
# missing station or ingredient; the player does not prescribe the recovery.
ORDERS.update({
    "enchant": ["enchante ma {fr} stp", "tu peux donner un enchant a la {fr} ?", "vas-y, fais briller ma {fr}",
                "jveux un enchant sur cette {fr}", "mets un enchant sur ma {fr} pour miner", "la {fr} est vierge, occupe t en",
                "enchant my {fr}, please", "stp ameliore ma {fr} avant la sortie", "un enchant pour ma {fr}, vite fait",
                "tu me prepares la {fr} pour le combat ?", "la {fr} a besoin d un enchant, merci", "go, enchante la {fr}"],
    "enchant_low": ["essaie d enchanter ma {fr} avec mon xp", "fais au mieux pour ma {fr}, j ai peu de niveaux",
                    "tente un enchant raisonnable sur la {fr}", "mets un petit enchant sur mon outil stp", "can you enchant my {fr} with what I have?",
                    "j ai que {lvl} niveaux, améliore quand meme la {fr}", "choisis un enchant qui passe pour ma {fr}", "la {fr} merite un enchant meme modeste",
                    "pas beaucoup d xp, fais le meilleur enchant possible", "enchant la {fr} sans me ruiner en niveaux", "un enchant abordable sur la {fr}", "vas-y tente pour la {fr}"],
    "enchant_no_lapis": ["fais un enchant sur ma {fr}", "j ai besoin d une {fr} enchantee pour miner", "tu peux ameliorer ma {fr} ?",
                         "enchante mon outil avant qu on parte", "give my {fr} an enchant, please", "ma {fr} ferait mieux le boulot avec un enchant",
                         "mets un enchant sur la {fr} stp", "j aimerais un enchant pour cette {fr}", "peux tu booster ma {fr} ?",
                         "la {fr} est prete pour un enchant", "enchant la {fr} si tu peux", "un enchant sur ma {fr}, merci"],
    "enchant_choose": ["choisis ce qui aidera le plus et enchante le", "regarde mes outils et ameliore le plus utile", "decide toi meme quel objet enchanter",
                       "mon equipement a besoin d un enchant, choisis", "pick the most useful tool and enchant it", "a toi de voir quel outil merite un enchant",
                       "utilise le lapis sur l objet qui servira le plus", "choisis entre mes outils et enchante le bon", "j te laisse choisir quoi ameliorer",
                       "quel objet m aidera le plus a miner ? enchante le", "fais un choix malin et donne un enchant a l outil", "regarde mon sac et enchante un objet utile"],
    "enchant_no_table": ["je veux un enchant sur ma {fr}", "prepare ma {fr} pour la prochaine sortie avec un enchant", "enchant my tool before we go",
                         "j aimerais utiliser ma {fr} enchantee", "tu peux me faire un enchant pour ma {fr} ?", "ameliore ma {fr} pour miner",
                         "un enchant sur ma {fr}, gere ca", "ma {fr} a besoin d un enchant avant le combat", "fais briller ma {fr} stp",
                         "j ai besoin d un outil enchante", "mets un enchant sur cette {fr} quand tu peux", "occupe toi de l enchant de ma {fr}"],
    "repair": ["repare ma {fr} stp", "ma {fr} est bien usee, remets la en etat", "can you fix my {fr}?",
               "j ai encore besoin de ma {fr}, repare la", "retape ma {fr} avant qu elle casse", "un coup d enclume pour ma {fr} svp",
               "ma {fr} fatigue, rends lui de la durabilite", "repare cet outil avec ce qu il faut", "la {fr} va lacher, sauve la",
               "tu peux remettre ma {fr} d aplomb ?", "j en ai marre de changer de pioche, repare celle la", "repare ma {fr} pour la sortie"],
    "repair_self": ["", "", "", "", "", "", "", "", "", "", "", ""],
    "repair_no_anvil": ["repare ma {fr}, j en ai besoin pour miner", "ma {fr} est abimee, remets la en etat", "fix my {fr} before it breaks",
                        "rends un peu de vie a ma {fr} stp", "je veux garder cette {fr}, repare la", "retape mon outil avant la prochaine sortie",
                        "ma {fr} ne tiendra pas longtemps comme ca", "repare la {fr} avec le materiau qui va bien", "sauve ma pioche, elle est usee",
                        "peux tu restaurer ma {fr} ?", "un repair pour ma {fr} maintenant", "remets ma {fr} en etat de marche"],
    "brew": ["fais {n} potions de {fr}", "brasse moi de la {fr} pour la sortie", "prepare {n} fioles de {fr} stp",
             "we need {n} {fr} potions", "on part bientot, fais des potions de {fr}", "j ai besoin de {n} potions de {fr}",
             "brasse des fioles de {fr} pour miner", "tu me fais une potion de {fr} ?", "des potions de {fr}, ca serait pratique",
             "prepare de quoi boire: {n} potions de {fr}", "lance des potions de {fr} pour le combat", "brasse {n} fois de la {fr}"],
    "brew_multi": ["prepare des potions de {fr} et {other}", "brasse {fr} puis {other} pour le Nether", "fais des potions de {fr} et {other}",
                   "we need {fr} and {other} potions", "on part miner, fais {fr} et {other}", "brasse deux sortes: {fr} puis {other}",
                   "prepare de la {fr} puis de la {other}", "fais des potions de {fr} et {other} stp", "j ai besoin de deux types: {fr} et {other}",
                   "brasse {fr} et {other} avant le depart", "prepare {fr} et {other} pour le voyage", "fais une potion de {fr} puis une de {other}"],
    "brew_missing": ["brasse des potions de {fr} pour la sortie", "j ai besoin de {n} fioles de {fr}", "prepare de la {fr} pour le combat",
                     "can you brew {fr} potions for me?", "on manque de potions de {fr}, fais en", "brasse une potion de {fr} stp",
                     "j aimerais des potions de {fr} avant le Nether", "fais nous de la {fr} a boire", "prepare {n} potions de {fr} pour miner",
                     "des fioles de {fr} nous seraient utiles", "tu peux brasser de la {fr} ?", "on part bientot, il nous faut de la {fr}"],
    "brew_no_stand": ["brasse moi {n} potions de {fr}", "on part au Nether, prepare de la {fr}", "j ai besoin de potions de {fr} pour le combat",
                       "make {n} {fr} potions for our trip", "fais des fioles de {fr} avant qu on parte", "prepare une potion de {fr} pour moi",
                       "brasse {n} potions de {fr} stp", "on a soif de potions de {fr} haha", "j aimerais de la {fr} en bouteille",
                       "des potions de {fr} nous aideraient beaucoup", "tu peux preparer de la {fr} ?", "fais moi des potions de {fr} pour miner"],
    "stonecut": ["taille moi {n} {fr} stp", "j ai besoin de {n} {fr} pour construire", "fais des {fr} pour mon mur",
                  "stonecut {n} into {fr}, please", "taille de la pierre en {fr} pour les marches", "prepare {n} {fr} pour la maison",
                  "tu peux faire des {fr} avec ce bloc ?", "il me faut des {fr} pour finir le toit", "taille {n} blocs en {fr}",
                  "fais moi des {fr} avant la nuit", "convertis cette pierre en {fr} pour mon escalier", "taille assez de blocs pour {n} {fr}"],
    "stonecut_chain": ["j ai du cobble, sors moi des {fr} pour construire", "pars de mon cobble et fais des {fr}", "turn this cobble into {fr} for me",
                       "on a besoin de {fr}, utilise la pierre qu on a", "fais des {fr} a partir du cobble", "prepare des {fr} avec les cailloux",
                       "transforme le cobble en {fr} pour construire", "il me faut des {fr}, debrouille toi avec le stock", "fais des {fr} pour la maison stp",
                       "j ai que du cobble, je veux des {fr}", "fabrique des {fr} depuis les cailloux", "sors moi de la pierre taillee en {fr}"],
    "stonecut_no_cutter": ["taille moi {n} {fr} pour ma construction", "j ai besoin de {fr} pour finir la maison", "make {fr} for the stairs, please",
                           "prepare des {fr} avec la pierre du coffre", "taille des blocs pour le mur stp", "il me faut {n} {fr} pour le toit",
                           "tu peux me fabriquer des {fr} ?", "fais des marches en {fr} avant la nuit", "taille cette pierre pour mon escalier",
                           "j aimerais des {fr} pour la terrasse", "transforme mes blocs en {fr}", "sors assez de {fr} pour construire"],
    "smith": ["passe ma {fr} en netherite stp", "upgrade ma {fr} avant le Nether", "make my {fr} netherite, please",
              "j ai besoin de ma {fr} en netherite", "ameliore ma {fr} pour le combat", "forge mon equipement en netherite",
              "tu peux passer cette {fr} au niveau netherite ?", "ma {fr} merite une upgrade", "renforce ma {fr} pour la suite",
              "transforme ma {fr} diamant en netherite", "upgrade ma {fr} quand tu peux", "je veux garder ma {fr}, passe la en netherite"],
    "smith_no_table": ["passe ma {fr} diamant en netherite", "ameliore mon equipement pour le Nether", "upgrade my {fr} to netherite",
                       "j aimerais une {fr} en netherite", "renforce ma {fr} avant le boss", "fais l upgrade netherite de ma {fr}",
                       "ma {fr} est prete pour le netherite", "tu peux ameliorer ma {fr} ?", "forge une version netherite de ma {fr}",
                       "upgrade ma {fr}, le Nether nous attend", "passe cette {fr} a la netherite stp", "j ai besoin d une meilleure {fr} pour combattre"],
    "smith_missing": ["passe ma {fr} diamant en netherite", "j ai besoin d une {fr} en netherite pour le Nether", "upgrade my {fr} please",
                      "ameliore ma {fr} avant le combat", "je veux une {fr} netherite", "renforce ma {fr} pour la suite",
                      "tu peux faire l upgrade de ma {fr} ?", "ma {fr} diamant doit passer en netherite", "forge mon outil en netherite stp",
                      "upgrade ma {fr}, on part bientot", "j aimerais garder ma {fr} mais en mieux", "passe mon equipement en netherite"],
})


def life_stations_sample(rng, seed):
    kind = rng.choices(KINDS, [WEIGHTS[k] for k in KINDS])[0]
    t = dict(family="life_stations", kind=kind, seed=seed, who=pick(rng, NAMES), auto=rng.random() < .2)
    base = kind.split("_")[0]
    if base == "enchant":
        t["item"] = pick(rng, ENCHANTABLE)
        t["lvl"] = rng.randint(5, 30) if kind == "enchant" else rng.randint(1, 2) if kind == "enchant_low" else rng.randint(2, 8)
        t["slot"] = rng.randint(1, 3)
    elif base == "repair":
        t["item"] = pick(rng, REPAIRABLE)
    elif base == "brew":
        t["potion"] = pick(rng, list(POTIONS)); t["n"] = rng.randint(1, 3)
        t["other_potion"] = pick(rng, [p for p in POTIONS if p != t["potion"]])
    elif base == "stonecut":
        t["cut"] = pick(rng, CUTS); t["n"] = rng.randint(2, 8)
    else:
        t["item"] = pick(rng, SMITHABLE)
    if kind == "enchant_no_lapis": t["lvl"] = rng.randint(8, 30)
    if kind == "enchant_choose":
        t["alternatives"] = [t["item"], ("bow", "arc")]
        t["item"] = pick(rng, t["alternatives"])
    if kind in ("repair", "repair_self", "repair_no_anvil"):
        t["mine_n"] = rng.randint(4, 14)
    if kind == "stonecut_chain":
        t["cut"] = pick(rng, [c for c in CUTS if c[0] == "stone"])
        t["n"] = rng.randint(2, 12)
    # A self-maintenance task is triggered by visible wear created in the
    # scenario; it never needs a chat instruction.
    t["auto"] = True if kind == "repair_self" else t["auto"]
    t["auto"] = False if kind in ("enchant_low", "enchant_no_lapis", "repair_no_anvil", "brew_missing", "smith_missing") else t["auto"]
    return t


def _orders(task, rng):
    k = task["kind"]
    base = k.split("_")[0]
    kw = {"fr": task.get("item", (None, "outil"))[1], "lvl": task.get("lvl", 3), "n": task.get("n", 2)}
    if base == "brew":
        kw["fr"] = POTIONS[task["potion"]][1]
        if k == "brew_multi": kw["other"] = POTIONS[task["other_potion"]][1]
    if base == "stonecut": kw["fr"] = task["cut"][3]
    if k == "repair_self": return ""
    phrase = pick(rng, ORDERS[k]).format(**kw)
    phrase = _genderize(phrase, task.get("item", (None, ""))[1])
    return _singularize(phrase, task.get("n", 2))


def _genderize(text, noun):
    """Fix French determiners whose form depends on the sampled item."""
    if noun == "epee":
        return text.replace("ma epee", "mon epee").replace("ta epee", "ton epee").replace("la epee", "l'epee")
    if noun not in ("arc", "livre", "outil", "plastron"):
        return text
    forms = [(f"ma {noun}", f"mon {noun}"), (f"ta {noun}", f"ton {noun}"),
             (f"une {noun}", f"un {noun}"), (f"d une {noun}", f"d un {noun}"),
             (f"d'une {noun}", f"d'un {noun}")]
    article = f"l'{noun}" if noun.startswith(("a", "e", "i", "o", "u")) or noun == "outil" else f"le {noun}"
    forms.extend(((f"la {noun}", article),
                  (f"cette {noun}", f"cet {noun}" if article.startswith("l'") else f"ce {noun}")))
    for old, new in forms:
        text = text.replace(old, new)
    subject_forms = (f"le {noun}", f"l'{noun}", f"mon {noun}", f"ton {noun}", f"ce {noun}", f"cet {noun}")
    adjective_pairs = (("reste nue", "reste nu"), ("est prete", "est pret"),
                       ("est enchantee", "est enchante"), ("est amelioree", "est ameliore"),
                       ("est abimee", "est abime"), ("est reparee", "est repare"),
                       ("est fatiguee", "est fatigue"), ("elle a maintenant", "il a maintenant"),
                       ("utile, elle", "utile, il"))
    for subject in subject_forms:
        for feminine, masculine in adjective_pairs:
            text = text.replace(f"{subject} {feminine}", f"{subject} {masculine}")
    return text


def _singularize(text, count):
    if count != 1:
        return text
    for plural in ("potions", "fioles", "blocs", "potion(s)"):
        singular = "potion" if plural.startswith("potion") else plural[:-1]
        text = text.replace(f"1 {plural}", f"1 {singular}")
    return text.replace("tes 1 fiole", "ta fiole")


class StationsBrain(Script):
    def say_end(self, line=None):
        if self.task["auto"]: return ""
        self.final = line or pick(self.rng, SAYS[self.task["kind"]])
        return ""

    def _say_text(self, state):
        t, k = self.task, self.task["kind"]
        item = t.get("item", ("iron_pickaxe", "pioche"))
        ctx = {"fr": item[1], "lvl": t.get("lvl", state.get("xp_level", 0)), "n": t.get("n", 1),
               "mine_n": t.get("mine_n", 0), "other": "autre potion", "enchant": "un enchant"}
        if k.startswith("brew"):
            ctx["fr"] = POTIONS[t["potion"]][1]
            ctx["other"] = POTIONS[t.get("other_potion", t["potion"])][1]
        if k.startswith("stonecut"):
            cut = t["cut"]
            ctx["fr"] = cut[3]
            ctx["n"] = -(-t["n"] // cut[2]) * cut[2]
        # The simulator chooses the enchantment; report its actual name when
        # the final observation exposes it, otherwise name the enchanted item.
        if k.startswith("enchant") and k not in ("enchant_no_lapis",):
            traits = state.get("item_traits", [])
            for trait in traits:
                if trait.get("item") == item[0] and trait.get("enchantments"):
                    ench = trait["enchantments"][0]
                    name = ench[0].replace("_", " ") if isinstance(ench, (list, tuple)) else str(ench)
                    if isinstance(ench, (list, tuple)) and len(ench) > 1:
                        name = f"{name} {ench[1]}"
                    self.final = self.final.replace("{enchant}", name)
                    break
        line = self.final.format(**ctx)
        gender_noun = "" if k.startswith(("brew", "stonecut")) else item[1]
        return _singularize(_genderize(line, gender_noun), ctx["n"])

    def step(self, s, stream):
        if getattr(self, "final", None):
            tail = stream[-500:] if isinstance(stream, str) else "\n".join(map(str, stream[-8:]))
            if "<res> ok" in tail or "<res> partial" in tail or self.task.get("blocked"):
                line, self.final = self.final, None
                self.final = line
                line = self._say_text(s)
                self.final = None
                return f"<say> {line}"
        t, k, i, inv = self.task, self.task["kind"], self.i, s["inv"]
        base = k.split("_")[0]
        if k == "enchant_choose": item = t["item"][0]
        else: item = t.get("item", ("iron_pickaxe", "pioche"))[0]
        if base == "enchant":
            if k == "enchant_no_lapis":
                if i == 0:
                    line=pick(self.rng, SAYS[k]).format(fr=t["item"][1], lvl=t["lvl"]); t["blocked"] = True
                    line = _genderize(line, t["item"][1])
                    return f"<think> {self.th('enchant_no_lapis', lvl=t['lvl'], lapis=0, dist=2, src='stone', out='lapis', amount=1, fr=t['item'][1])}\n<say> {line}"
                return None
            if k == "enchant_no_table" and i == 0:
                line = self.th(k, lvl=t["lvl"], lapis=inv.get("lapis_lazuli", 0), dist=2, src="stone", out="stone_bricks", amount=1, fr=t["item"][1])
                return f"<think> {line}\n<act> seq[place crafting_table; craft enchanting_table; place enchanting_table] expect: ok in 30s"
            if k == "enchant_no_table" and i == 1:
                line = self.th(k, lvl=t["lvl"], lapis=inv.get("lapis_lazuli", 0), dist=2, src="stone", out="stone_bricks", amount=1, fr=t["item"][1])
                return f"<think> {line}\n<act> enchant {item} level=1 expect: ok in 15s" + self.say_end()
            if k == "enchant_low" and i == 0:
                self.final = pick(self.rng, SAYS[k])
                line = self.th(k, lvl=t["lvl"], lapis=inv.get("lapis_lazuli", 0), dist=2, src="stone", out="stone_bricks", amount=1, slot=3, fr=t["item"][1])
                return f"<think> {line}\n<act> enchant {item} level=3 expect: ok in 15s"
            if k == "enchant_low" and i == 1:
                line = f"le choix a trois niveaux depasse mes {t['lvl']}, je tente l enchant le moins couteux"
                return f"<think> {line}\n<act> enchant {item} level=1 expect: ok in 15s"
            if i == 0:
                slot = min(t["slot"], 2 if t["lvl"] < 3 else 3)
                self.final = None
                line = self.th(k, lvl=t["lvl"], lapis=inv.get("lapis_lazuli", 0), dist=2, src="stone", out="stone_bricks", amount=1, slot=slot, fr=t["item"][1])
                return f"<think> {line}\n<act> enchant {item} level={slot} expect: ok in 15s" + ("" if self.final else self.say_end())
            return None
        if base == "repair":
            mat = t["item"][2]
            if i == 0:
                tool = "stone" if "pickaxe" in item else "tag:logs"
                line = pick(self.rng, REPAIR_START_THOUGHTS[k]).format(mine_n=t["mine_n"], fr=t["item"][1])
                line = _singularize(_genderize(line, t["item"][1]), t["mine_n"])
                return f"<think> {line}\n<act> mine {tool} n={t['mine_n']} expect: ok in 2m"
            if k == "repair_no_anvil" and i == 1:
                t["station_ready"] = True
                line = self.th(k, lvl=s.get("xp_level", 8), lapis=inv.get("lapis_lazuli", 0), dist=2, src="iron_block", out="anvil", amount=t["mine_n"], fr=t["item"][1])
                return f"<think> {line}\n<act> seq[place crafting_table; craft anvil; place anvil] expect: ok in 30s"
            if k == "repair_no_anvil" and i == 2:
                line = self.th(k, lvl=s.get("xp_level", 8), lapis=inv.get("lapis_lazuli", 0), dist=2, src="iron_block", out="anvil", amount=t["mine_n"], fr=t["item"][1])
                return f"<think> {line}\n<act> repair {item} with={mat} expect: ok in 15s" + self.say_end()
            if i == 1:
                return f"<think> {self.th(k, lvl=s.get('xp_level', 5), lapis=inv.get('lapis_lazuli', 0), dist=2, src='stone', out='stone_bricks', amount=t.get('mine_n', 8), fr=t['item'][1])}\n<act> repair {item} with={mat} expect: ok in 15s" + self.say_end()
            return None
        if base == "brew":
            potion = t["potion"]
            if k == "brew_missing":
                line = pick(self.rng, SAYS[k]).format(fr=POTIONS[t["potion"]][1], n=t["n"]); t["blocked"] = True
                return f"<think> {self.th(k, lvl=0, lapis=0, dist=2, src='nether_wart', out='potion', amount=t['n'], fr=POTIONS[t['potion']][1])}\n<say> {line}" if i == 0 else None
            if i == 0:
                if k == "brew_no_stand" and not t.get("station_ready"):
                    x,y,z=t["at"]; t["station_ready"] = True
                    line = self.th(k, lvl=0, lapis=0, dist=2, src="cobblestone", out="brewing_stand", amount=t["n"], fr=POTIONS[potion][1])
                    return f"<think> {line}\n<act> seq[place crafting_table; craft brewing_stand; place brewing_stand] expect: ok in 30s"
                return f"<think> {self.th(k, lvl=0, lapis=0, dist=2, src='nether_wart', out='potion', amount=t['n'], fr=POTIONS[potion][1])}\n<act> brew {potion} n={t['n']} expect: ok in 90s" + ("" if k == "brew_multi" else self.say_end())
            if k == "brew_no_stand" and i == 1:
                line = self.th(k, lvl=0, lapis=0, dist=2, src="nether_wart", out="potion", amount=t["n"], fr=POTIONS[potion][1])
                return f"<think> {line}\n<act> brew {potion} n={t['n']} expect: ok in 90s" + self.say_end()
            if k == "brew_multi" and i == 1:
                line = self.th(k, lvl=0, lapis=0, dist=2, src="nether_wart", out="potion", amount=1, fr=POTIONS[t["other_potion"]][1])
                return f"<think> {line}\n<act> brew {t['other_potion']} n=1 expect: ok in 90s" + self.say_end()
            if i == 1:
                return None
            return None
        if base == "stonecut":
            src, out, per, fr = t["cut"]
            if k == "stonecut_chain":
                if i == 0: return f"<think> j ai {t['n']} cobbles et assez de charbon, je cuis la quantite utile\n<act> smelt cobblestone n={t['n']} fuel=coal expect: have(stone)>=+{t['n']} in 2m"
                if i == 1: src, out, per, fr = t["cut"]
            if k == "stonecut_no_cutter" and i == 0:
                x,y,z=t["at"]; t["station_ready"] = True
                line = self.th(k, lvl=0, lapis=0, dist=2, src="stone", out="stonecutter", amount=3, fr=fr)
                return f"<think> {line}\n<act> seq[place crafting_table; craft stonecutter; place stonecutter] expect: ok in 30s"
            if k == "stonecut_no_cutter" and i == 1:
                src,out,per,fr=t["cut"]; count=-(-t["n"]//per)
                line = self.th(k, lvl=0, lapis=0, dist=2, src=src, out=out, amount=count, fr=fr)
                return f"<think> {line}\n<act> stonecut {src} {out} n={count} expect: have({out})>=+{count*per} in 30s" + self.say_end()
            if i == 0 or (k == "stonecut_chain" and i == 1):
                count = -(-t["n"] // per)
                return f"<think> {self.th(k, lvl=0, lapis=0, dist=2, src=src, out=out, amount=count, fr=fr)}\n<act> stonecut {src} {out} n={count} expect: have({out})>=+{count * per} in 30s" + self.say_end()
            return None
        if base == "smith":
            if i == 0:
                if k == "smith_no_table":
                    x,y,z=t["at"]
                    line = self.th(k, lvl=0, lapis=0, dist=2, src="oak_planks", out="smithing_table", amount=1, fr=t["item"][1])
                    return f"<think> {line}\n<act> seq[place crafting_table; craft smithing_table; place smithing_table] expect: ok in 30s"
            if k == "smith_no_table" and i == 1:
                line = self.th(k, lvl=0, lapis=0, dist=2, src="diamond", out="netherite", amount=1, fr=t["item"][1])
                return f"<think> {line}\n<act> smith {item} netherite_ingot expect: have({item.replace('diamond','netherite')})>=1 in 15s" + self.say_end()
            if k == "smith_missing":
                if i == 0:
                    t["blocked"] = True
                    line = self.th(k, lvl=0, lapis=0, dist=2, src="diamond", out="netherite", amount=1, fr=t["item"][1])
                    return f"<think> {line}\n<say> {pick(self.rng, SAYS[k]).format(fr=t['item'][1])}"
                return None
            if i == 0:
                return f"<think> {self.th(k, lvl=0, lapis=0, dist=2, src='diamond', out='netherite', amount=1, fr=t['item'][1])}\n<act> smith {item} netherite_ingot expect: have({item.replace('diamond', 'netherite')})>=1 in 15s" + self.say_end()
            return None
        return None

    def th(self, key, **kw):
        kw.setdefault("fr", "outil"); kw.setdefault("slot", 1); kw.setdefault("niveau", kw["slot"]); kw.setdefault("amount", 1)
        kw.setdefault("lvl", 0); kw.setdefault("lapis", 0); kw.setdefault("dist", 2); kw.setdefault("src", "pierre"); kw.setdefault("out", "blocs")
        if key.startswith("enchant"):
            fact = f"j ai {kw['lvl']} niveaux et {kw['lapis']} lapis pour ma {kw['fr']}"
        elif key.startswith("repair"):
            fact = f"j ai {kw['lvl']} niveaux et viens de miner {kw['amount']} blocs avec la {kw['fr']}"
        elif key.startswith("brew"):
            wart = 0 if key == "brew_missing" else 3
            fact = f"j ai {kw['amount']} fioles de {kw['fr']} et {wart} verrue du Nether"
        elif key.startswith("stonecut"):
            fact = f"j ai {kw['amount']} blocs de {kw['src']} pour obtenir {kw['out']}"
        elif key == "smith_missing":
            fact = f"j ai 1 diamant et 1 lingot, mais 0 template d upgrade pour la {kw['fr']}"
        else:
            fact = f"j ai 1 diamant, 1 lingot et le modele pour la {kw['fr']}"
        thought = pick(self.rng, THOUGHTS.get(key, THINKS)).format(**kw)
        return _singularize(_genderize(f"{fact}; {thought}", kw["fr"]), kw["amount"])


def life_stations_scenario(task):
    rng = random.Random(task["seed"] + 93); k = task["kind"]; base = k.split("_")[0]
    setup = [dict(cmd="time", t=rand_time(rng, False)), dict(cmd="peaceful", on=True), dict(cmd="spawning", on=False)]
    give = lambda item, n=1: setup.append(dict(cmd="give", item=item, n=n))
    order = _orders(task, rng)
    task["order"] = order
    prompt = [] if task["auto"] or not order else [f"<chat {task['who']}> {order}"]
    pre_do, post = [], None
    if base == "enchant":
        if k == "enchant_no_table" and task["item"][0] == "book": task["item"] = pick(rng, ENCHANTABLE[:-1])
        give(task["item"][0]); give("lapis_lazuli", 8 if k != "enchant_no_lapis" else 0)
        setup.append(dict(cmd="xp", level=task["lvl"]))
        if k == "enchant_choose":
            for alt, _ in task["alternatives"]:
                if alt != task["item"][0]: give(alt)
        if k == "enchant_no_table":
            give("crafting_table"); give("obsidian",4); give("diamond",2); give("book")
        def post(w):
            x,y,z = w.state()["pos"]; task["at"]=(x,y,z)
            if k != "enchant_no_table": w.setup(cmd="setblock", block="enchanting_table", pos=[x-2,y,z])
        check = (lambda s,s0,ep: True) if k == "enchant_no_lapis" else lambda s,s0,ep: any(x.get("enchantments") for x in s.get("item_traits",[]))
    elif base == "repair":
        item, fr, mat = task["item"]; give(item); give(mat, 3); give("cooked_beef", 4)
        if k == "repair_no_anvil":
            give("crafting_table"); give("iron_block",3); give("iron_ingot",4)
        setup.append(dict(cmd="xp", level=8))
        pre_do = []
        def post(w):
            x,y,z=w.state()["pos"]; task["at"]=(x,y,z)
            if k != "repair_no_anvil": w.setup(cmd="setblock",block="anvil",pos=[x-2,y,z])
        check = lambda s,s0,ep: ep.m["act_ok"] >= (3 if k == "repair_no_anvil" else 2)
    elif base == "brew":
        potion = task["potion"]; ing = POTIONS[potion][0]
        give("potion", task["n"] + (1 if k == "brew_multi" else 0)); give("nether_wart", 3 if k != "brew_missing" else 0); give(ing, 3); give("blaze_powder", 4)
        if k == "brew_multi": give(POTIONS[task["other_potion"]][0],1); give("potion",1)
        if k == "brew_no_stand": give("crafting_table"); give("cobblestone",3); give("blaze_rod")
        def post(w):
            x,y,z=w.state()["pos"]; task["at"]=(x,y,z)
            if k != "brew_no_stand": w.setup(cmd="setblock",block="brewing_stand",pos=[x-2,y,z])
            w.setup(cmd="setblock",block="water",pos=[x-1,y-1,z])
        check = (lambda s,s0,ep: True) if k == "brew_missing" else lambda s,s0,ep: ep.m["act_ok"] >= (2 if k in ("brew_multi", "brew_no_stand") else 1)
    elif base == "stonecut":
        src,out,per,fr=task["cut"]
        give(src, max(12, task["n"]+2))
        if k == "stonecut_chain": give("cobblestone",task["n"]); give("coal",task["n"])
        if k == "stonecut_no_cutter": give("crafting_table"); give("stone",3); give("iron_ingot")
        def post(w):
            x,y,z=w.state()["pos"]; task["at"]=(x,y,z)
            if k != "stonecut_no_cutter": w.setup(cmd="setblock",block="stonecutter",pos=[x-2,y,z])
            if k == "stonecut_chain": w.setup(cmd="setblock",block="furnace",pos=[x-1,y,z])
        check=lambda s,s0,ep: s["inv"].get(task["cut"][1],0)>=task["n"] if k=="stonecut_chain" else s["inv"].get(out,0)>=-(-task["n"]//per)*per
    else:
        item,fr=task["item"]; give(item); give("netherite_ingot")
        if k != "smith_missing": give("netherite_upgrade_smithing_template")
        if k == "smith_no_table": give("crafting_table"); give("oak_planks",4); give("iron_ingot",2)
        def post(w):
            x,y,z=w.state()["pos"]; task["at"]=(x,y,z)
            if k != "smith_no_table": w.setup(cmd="setblock",block="smithing_table",pos=[x-2,y,z])
        check=(lambda s,s0,ep: True) if k == "smith_missing" else lambda s,s0,ep: s["inv"].get(item.replace("diamond","netherite"),0)>=1
    return dict(name=f"life_stations_{k}_{task['seed']}",seed=task["seed"],setup=setup,post_setup=post,pre_do=pre_do,prompt=prompt,
                check=check,max_turns=8,max_sim_s=900,max_wall_s=60,check_at_start=False)


def life_stations_brain(w, task, rng): return StationsBrain(w, task, rng)

FAMILIES = {"life_stations": (3, life_stations_sample, life_stations_scenario, life_stations_brain)}

