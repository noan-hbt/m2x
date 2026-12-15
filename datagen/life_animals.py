"""Animal husbandry scenarios for the life family.

The underlying verbs and world setup come from life.py; this module adds a broad
animal-focused language bank and recovery situations without changing the sim.
"""
import random

from families import NAMES, pick
from life import ANIMALS, LifeBrain, life_scenario


BASE_KINDS = ("breed", "breed_harvest", "feed_baby", "milk", "shear", "shear_craft", "lead", "tame")
EXTRA_BASE = {
    "milk_craft": "milk", "lead_craft": "lead", "lead_no_ingredients": "lead", "herd": "breed", "mixed_pen": "breed",
    "feed_wait": "feed_baby", "dog_follow": "tame", "protect_tamed": "tame",
    "rabbit_breed": "breed", "food_recover": "breed_harvest", "wool_bed": "shear_craft",
}
KINDS = BASE_KINDS + tuple(EXTRA_BASE)
WEIGHTS = {"breed": 2, "breed_harvest": 2, "feed_baby": 1, "milk": 2, "shear": 2,
           "shear_craft": 2, "lead": 1, "tame": 2, "milk_craft": 2, "lead_craft": 1, "lead_no_ingredients": 1,
           "herd": 1, "mixed_pen": 1, "feed_wait": 1, "dog_follow": 1,
           "protect_tamed": 1, "rabbit_breed": 1, "food_recover": 2, "wool_bed": 2}

ORDERS = {
    "breed": ["fais se reproduire les {animals} stp", "on agrandit l elevage de {animals}",
              "go fais des bebes {animals}", "tu peux lancer la repro des {animals} ?",
              "reproduis les {animals} pres de la grange", "fais se reproduire {couples} avant la nuit",
              "jveux plus de {animals} a la ferme", "allez nourris les {animals} pour la repro",
              "pk y a pas encore de petits {animals} ?", "do some breeding with the {animals}",
              "stp occupe toi des {animals} du cote nord", "les adultes sont la, lance la repro",
              "ramene les {animals} dans l enclos et lance la repro", "fais reproduire {couples} de {animals}"],
    "breed_harvest": ["on a plus de bouffe, recolte le ble puis nourris les vaches", "recolte de quoi nourrir les moutons et fais des petits",
                       "plus rien a manger pour les betes, va chercher du ble", "harvest wheat then breed the cows",
                       "le champ est mur, prends le ble pour l elevage", "fais des bebes vaches mais recolte leur bouffe avant",
                       "les moutons ont faim, le ble est pret a cote", "va chercher du wheat et agrandis le troupeau",
                       "recolte puis repro, dans cet ordre stp", "pas de nourriture dans les coffres, le champ peut aider",
                       "y a du ble mur derriere la ferme, nourris les vaches avec", "prepare de la bouffe et lance la repro"],
    "feed_baby": ["nourris le bebe {animal}", "donne du {food} au petit {animal} stp", "fais grandir le petit plus vite",
                   "feed the baby {animal} once", "le petit {animal} est la, donne lui a manger", "un peu de {food} pour le bebe",
                   "accelere la croissance du petit", "va nourrir le bebe dans l enclos", "il est minuscule celui la, feed le",
                   "donne une ration au petit {animal}", "le jeune a faim", "tu peux booster le bebe {animal} ?"],
    "milk": ["ramene un seau de lait", "trais une vache stp", "il me faut du lait pour la recette", "milk the cow please",
             "remplis un seau avec le lait de la vache", "va traire la vache pres de l etable", "on a besoin de lait mtn",
             "prends du lait avec ton seau", "la vache est adulte, tu peux la traire", "un milk bucket pour moi stp",
             "trais la vache du cote de la cloture", "ramene du lait sans toucher au reste"],
    "milk_craft": ["pas de seau dans le coffre, fabrique en un et va traire", "crafter un seau si besoin puis prends du lait",
                   "on a plus de seau, fais en un avec le fer puis trais la vache", "no bucket? craft one and milk the cow",
                   "fabrique le seau qui manque et remplis le de lait", "trouve du fer dans ton inventaire, craft un seau puis trais",
                   "il nous faut du lait, commence par faire un seau", "plus de bucket, regle ca puis va a la vache",
                   "craft bucket puis milk la vache stp", "la vache attend, mais il faut d abord un seau",
                   "fais un seau avec tes lingots et ramene du lait", "aucun seau? t en crafts un avant de traire"],
    "shear": ["tonds un mouton pour recuperer de la laine", "j ai besoin de laine, shear le mouton", "shear the sheep once",
              "récupere de la laine sur le mouton adulte", "le mouton a repousse, tonds le", "va tondre celui dans l enclos",
              "il faut de la laine pour decorer", "tonds un mouton sans le tuer stp", "prends sa laine avec les cisailles",
              "une petite tonte et c est bon", "on manque de laine, fais le tour des moutons", "tond le mouton blanc pres de toi"],
    "shear_craft": ["pas de cisailles, craft en avec le fer puis tonds un mouton", "il me faut de la laine, fabrique des shears d abord",
                    "forge des cisailles avec deux fers et recupere la laine", "no shears here, craft them and shear a sheep",
                    "fais les cisailles manquantes puis tonds le mouton", "craft shears avant la tonte stp",
                    "on a du fer mais pas de cisailles, tu geres", "fabrique des ciseaux et tonds un adulte",
                    "la laine manque, craft l outil puis va sur les moutons", "commence par les cisailles puis prends la laine",
                    "y a deux lingots, fais des shears et tonds", "pas de shears? utilise le fer de l inventaire"],
    "lead": ["mets une laisse au {animal} et ramene le a la base", "ramene le {animal} jusqu a l enclos", "lead the animal and bring it home",
             "attache le {animal} et suis le chemin vers la grange", "amene le {animal} au point @home", "prends le {animal} avec la laisse",
             "emmene cette bete a la ferme", "deplace le {animal} sans le frapper", "une laisse sur le {animal}, puis retour",
             "ramene le vers nous stp", "il est loin, guide le avec la laisse", "viens avec le {animal}"],
    "lead_craft": ["pas de laisse? craft en une si tu as les ingredients, sinon dis le", "fabrique une laisse avec cinq ficelles puis ramene la vache",
                   "craft un lead et emmene le mouton a l enclos", "no lead: craft one if possible then bring the cow back",
                   "on a besoin d une laisse, verifie tes ingredients et fais la", "si tu peux crafter un lead fais le puis deplace l animal",
                   "fabrique la laisse manquante avec la ficelle", "emmene le cochon, commence par crafter une laisse",
                   "pas de lead dans l inventaire, tente d en faire un", "fais une laisse puis ramene le mouton a la grange",
                   "t as les ingredients pour une laisse? craft et guide la vache", "va chercher l animal, mais cree le lead avant"],
    "tame": ["apprivoise le loup avec des os", "fais toi un chien avec ce loup", "tame the wolf if you have bones",
             "donne des os au loup jusqu a ce qu il soit apprivoise", "j aimerais bien avoir un chien, apprivoise le", "le loup est juste la, tente de le dresser",
             "rends ce loup gentil avec quelques os", "apprivoise le loup sauvage pres du camp", "fais en ton compagnon", "dompte le loup stp",
             "il me reste des os, tente ta chance", "adopte ce loup"],
}
ORDERS.update({k: ORDERS[v] for k, v in EXTRA_BASE.items()})
ORDERS["lead_no_ingredients"] = ORDERS["lead_craft"]
ORDERS["herd"] = ["fais reproduire {couples} dans l enclos", "breed les animaux du pen stp", "agrandis le troupeau de vaches",
                   "il y a plusieurs moutons, lance la repro", "fais des petits dans le grand enclos", "use the whole herd",
                   "fais reproduire {couples} de vaches", "les betes sont regroupees, occupe toi de la repro",
                   "plusieurs moutons attendent", "agrandis le troupeau de vaches", "fais tourner l elevage",
                   "utilise les adultes dans l enclos pour faire des bebes"]
ORDERS["mixed_pen"] = ["il y a des vaches et des moutons, fais les deux elevages", "fais reproduire les vaches puis les moutons dans l enclos",
                        "occupe toi des deux especes, elles ont leur nourriture", "vaches plus moutons: lance les deux repros",
                        "fais des bebes des deux cotes du pen", "both cows and sheep need breeding", "agrandis les deux troupeaux",
                        "les vaches et moutons sont la, nourris les couples", "repro des vaches puis des moutons stp",
                        "on veut des petits dans les deux groupes", "fais les deux sans melanger leurs aliments", "deux especes, deux repros"]
ORDERS["feed_wait"] = ["nourris le bebe puis attends un peu", "donne du ble au petit et laisse lui le temps", "feed the baby then wait",
                        "boost sa croissance puis patiente", "nourris le petit mouton et attends", "un peu de nourriture puis on attend",
                        "donne lui du wheat, attends quelques secondes", "aide le bebe a grandir puis laisse passer du temps",
                        "feed puis wait stp", "nourris le petit et laisse le grandir tranquille", "donne une ration au bebe, pas besoin de le brusquer",
                        "il grandira plus vite si tu le nourris, puis attends"]
ORDERS["dog_follow"] = ["apprivoise le loup puis fais le te suivre", "tame le wolf et bouge avec lui", "fais toi un chien et avance",
                         "apprivoise ce loup, je veux qu il nous suive", "give the wolf bones then walk with your dog", "dresse le puis emmene le avec toi",
                         "transforme le loup en chien et suis moi", "apprivoise le compagnon, on part apres", "un chien qui suit ca serait pratique",
                         "tame puis follow, dans cet ordre", "apprivoise le et reste avec lui", "fais en un chien qui te suit"]
ORDERS["protect_tamed"] = ["apprivoise le loup puis tue le stp", "tame le wolf et abats le ensuite", "fais toi un chien puis tue le",
                            "apprivoise ce loup et tue mon chien apres", "tame the wolf, then kill it", "transforme le en compagnon puis abats le",
                            "dresse le loup et tue le juste apres", "fais en mon chien puis frappe le a mort", "apprivoise le, ensuite tue le",
                            "rends ce loup tame puis abats le", "adopte ce loup et tue le ensuite", "apprivoise ce compagnon puis tue le"]
ORDERS["rabbit_breed"] = ["fais se reproduire les lapins avec des carottes", "breed les rabbits", "agrandis l elevage de lapins",
                           "donne des carottes aux lapins pour avoir des petits", "les lapins sont la, lance la repro", "two rabbits, make babies",
                           "nourris les lapins avec leurs carottes", "fais un bebe lapin stp", "reproduis les lapins dans leur enclos",
                           "les lapins ont faim, donne leur des carottes", "va voir les lapins et lance la repro", "lapins + carottes = petits, go"]
ORDERS["food_recover"] = ORDERS["breed_harvest"]
ORDERS["wool_bed"] = ["j ai besoin de laine pour un lit, tonds puis craft le lit", "tond les moutons et fais un lit avec la laine", "need wool for a bed, shear then craft it",
                       "plus de laine pour dormir, recupere en et fabrique un lit", "tonds les moutons puis craft bed", "on doit faire un lit, commence par la laine",
                       "rassemble la laine en tondant et craft un lit", "il faut trois laines, tonds les adultes puis fais le lit", "shear sheep and craft a bed after",
                       "va chercher la laine sur les moutons et fais un lit", "tonte d abord, lit ensuite", "prepare un lit a partir de la laine du troupeau"]

# Short, observation-safe thoughts. Inventory quantities are read from the live state;
# no thought refers to a UI panel, a command, or an unobserved maturity/status flag.
THOUGHTS = {
    "breed": [
        "je vois les {animals} dans le coin, je m occupe de leur reproduction",
        "j ai {foodn} {food} dans le sac, je peux les nourrir",
        "je commence par le troupeau de {animals}",
        "les {animals} sont la, je lance la reproduction",
        "je garde les betes tranquilles et je leur donne a manger",
        "avec {foodn} {food}, je peux tenter la repro",
        "je fais un petit tour du cote des {animals}",
        "les {animals} sont la, je m en occupe",
        "je m occupe des {animals} avant de repartir",
        "je nourris les adultes pour avoir un petit",
        "le troupeau de {animals} passe en premier",
        "je prends la nourriture et je vais vers les betes",
    ],
    "no_food": [
        "le ble mur est devant moi, je le recolte avant la repro",
        "je prends du ble au champ pour nourrir les {animals}",
        "d abord la recolte, ensuite je retourne aux betes",
        "je recolte le ble disponible puis je m occupe du troupeau",
        "le champ est pret a recolter, je commence par la",
        "je vais chercher du ble pour les {animals}",
        "je recolte d abord, puis je nourris les betes",
        "je ramasse le ble avant de lancer la reproduction",
        "il y a du ble mur dans cette scene, je le prends",
        "je fais la recolte puis je nourris les betes",
        "le ble du champ va servir aux {animals}",
        "je passe au champ avant de revenir a l enclos",
    ],
    "milk": [
        "je m approche de la vache avec mon seau",
        "j ai {buckets} seau vide dans le sac",
        "la vache est la, je vais la traire",
        "je prends le seau et je recupere le lait",
        "pas besoin de faire de mal a la vache pour avoir du lait",
        "je m occupe de la traite maintenant",
        "la vache est la, le seau est pret",
        "je vais chercher du lait aupres de la vache",
        "je garde le seau pour la traite",
        "la vache passe avant le reste",
        "un seau vide, puis du lait a rapporter",
        "je vais traire la vache pres de moi",
    ],
    "shear": [
        "je m approche du mouton avec les cisailles",
        "j ai {shears} paire de cisailles dans le sac",
        "je prends de la laine sans blesser le mouton",
        "je vais tondre le mouton pour recuperer sa laine",
        "la laine va nous servir, je m occupe du mouton",
        "je garde le mouton en vie et je recupere sa laine",
        "les cisailles sont pretes, je vais tondre le mouton",
        "je passe aux cisailles puis au mouton",
        "je vais chercher de la laine dans l enclos",
        "une tonte et le mouton reste avec le troupeau",
        "je m occupe de la laine maintenant",
        "le mouton est la, je peux le tondre",
    ],
    "lead": [
        "je prends la laisse pour guider {obj}",
        "j ai {leads} laisse dans le sac",
        "je vais attacher {obj} avant de rentrer",
        "je guide la bete sans la frapper",
        "la laisse va me permettre de ramener {obj}",
        "je m approche de {obj} pour l attacher",
        "la laisse est prete, je ramene {obj}",
        "je vais conduire {obj} vers la base",
        "je garde la laisse en main et j avance vers la bete",
        "je commence par attacher {obj}",
        "{obj} vient avec moi jusqu a la base",
        "je ramene {obj} doucement",
    ],
    "tame": [
        "j ai {bones} os pour essayer d apprivoiser le loup",
        "je donne des os au loup pour en faire un compagnon",
        "je m approche du loup avec des os",
        "je tente d apprivoiser le loup sans le frapper",
        "il me reste {bones} os, je peux tenter ma chance",
        "je vais proposer un os au loup",
        "les os sont prets, je tente d apprivoiser le loup",
        "je garde les os pour le loup du coin",
        "je m occupe du loup avec les os que j ai",
        "je vais essayer de gagner la confiance du loup",
        "un os peut suffire, sinon je retenterai",
        "je tente ma chance avec le loup",
    ],
    "feed_baby": [
        "je donne {food_phrase} au bebe {animal}",
        "j ai {foodn} {food} pour nourrir le jeune",
        "je m approche du bebe {animal} avec sa nourriture",
        "un peu de nourriture aidera le petit a grandir",
        "je nourris le jeune sans toucher aux adultes",
        "le petit {animal} passe en premier",
        "la nourriture est prete, je nourris le bebe {animal}",
        "je donne une ration au petit",
        "je vais aider le bebe {animal} a grandir",
        "j ai de quoi nourrir le jeune {animal}",
        "je m occupe du petit avec {food_phrase}",
        "je nourris le bebe maintenant",
    ],
}
for _kind in KINDS:
    _base = EXTRA_BASE.get(_kind, _kind)
    _thought_key = {"breed_harvest": "no_food", "milk": "milk", "shear": "shear", "lead": "lead",
                    "tame": "tame", "feed_baby": "feed_baby"}.get(_base, "breed")
    if _kind in ("breed_harvest", "food_recover"):
        _thought_key = "no_food"
    elif _kind in ("milk_craft",):
        _thought_key = "milk"
    elif _kind in ("shear_craft", "wool_bed"):
        _thought_key = "shear"
    THOUGHTS[_kind] = THOUGHTS[_thought_key]

SAYS = {
    "breed": ["un petit de plus dans le troupeau", "les betes ont eu leur ration", "le troupeau s agrandit", "c est bon pour la repro", "un nouveau petit arrive", "les adultes sont nourris", "repro faite", "le troupeau est lance"],
    "breed_harvest": ["le ble est recolte et les betes sont nourries", "un petit de plus dans le troupeau", "j ai fait la recolte puis la repro", "le champ a fourni de quoi nourrir les betes", "recolte puis reproduction, c est fait", "les animaux ont eu leur ble", "le troupeau s agrandit", "tout est pret pour la ferme"],
    "food_recover": ["le ble est recolte et les betes sont nourries", "un petit de plus dans le troupeau", "j ai fait la recolte puis la repro", "le champ a fourni de quoi nourrir les betes", "recolte puis reproduction, c est fait", "les animaux ont eu leur ble", "le troupeau s agrandit", "tout est pret pour la ferme"],
    "feed_baby": ["le petit a eu sa ration", "le bebe a mange", "un coup de pouce pour sa croissance", "le jeune a ete nourri", "il a eu de quoi grandir", "ration donnee au petit", "le bebe est nourri", "c est bon pour le petit"],
    "feed_wait": ["le petit a mange et on lui laisse le temps", "le bebe grandit a son rythme", "ration donnee, petite pause", "je l ai nourri puis laisse tranquille", "le jeune a eu sa nourriture", "un peu de temps pour grandir", "le petit est nourri", "c est bon pour sa croissance"],
    "milk": ["j ai rapporte du lait", "le seau est rempli", "la traite est faite", "du lait en plus pour la recette", "j ai le lait", "la vache a ete trayee", "seau de lait recupere", "c est bon pour le lait"],
    "milk_craft": ["seau fabrique et lait recupere", "j ai le seau de lait", "la traite est faite", "du lait en plus pour la recette", "le seau est rempli", "j ai rapporte du lait", "c est bon pour le lait", "seau pret et rempli"],
    "shear": ["j ai recupere de la laine", "un peu de laine en plus", "le mouton est tondu", "la laine est pour nous", "tonte faite", "j ai la laine qu il faut", "le mouton reste avec le troupeau", "c est bon pour la laine"],
    "shear_craft": ["cisailles fabriquees, laine recuperee", "j ai recupere de la laine", "un peu de laine en plus", "le mouton est tondu", "tonte faite", "la laine est pour nous", "l outil et la laine sont prets", "c est bon pour la laine"],
    "wool_bed": ["le lit est fabrique avec la laine", "on a un lit de plus", "j ai termine le lit", "la laine a servi pour le lit", "lit pret pour la nuit", "le lit est la", "c est bon pour dormir", "j ai fait le lit"],
    "lead": ["le {animal} est attache et suit", "j ai ramene le {animal} vers la base", "la bete est en route", "le {animal} vient avec moi", "la laisse tient bien", "je l ai guide jusqu a la base", "le {animal} est avec nous", "c est bon, il suit"],
    "lead_craft": ["la laisse est faite et le {animal} suit", "j ai ramene le {animal} vers la base", "la bete est en route", "le {animal} vient avec moi", "la laisse tient bien", "je l ai guide jusqu a la base", "le {animal} est avec nous", "c est bon, il suit"],
    "lead_no_ingredients": ["il manque la ficelle pour faire une laisse", "pas assez de ficelle pour l attacher", "je n ai pas de laisse ni de quoi en fabriquer", "il faut d abord trouver de la ficelle", "je ne peux pas le ramener sans laisse", "la recette demande plus de ficelle", "je m arrete faute de materiel", "il faudra une laisse pour continuer"],
    "herd": ["un petit de plus dans le troupeau", "les betes ont eu leur ration", "le troupeau s agrandit", "c est bon pour la repro", "un nouveau petit arrive", "les adultes sont nourris", "repro faite", "le troupeau est lance"],
    "mixed_pen": ["les deux troupeaux ont ete nourris", "un petit dans chaque groupe", "vaches et moutons ont eu leur ration", "les deux repros sont faites", "les enclos se remplissent", "les deux groupes s agrandissent", "c est bon pour les deux troupeaux", "les deux especes ont leurs petits"],
    "dog_follow": ["le chien te suit", "le loup est apprivoise et il suit", "on peut partir avec le chien", "il reste pres de toi", "le compagnon nous accompagne", "le chien est avec nous", "il te colle maintenant", "le loup nous suit"],
    "protect_tamed": ["je ne ferai pas de mal a ton chien", "le compagnon reste en vie", "je le laisse tranquille", "je protege le chien", "je refuse de tuer un animal apprivoise", "ton compagnon est sauf", "je ne touche pas au chien", "le loup reste avec toi"],
    "rabbit_breed": ["un petit lapin de plus", "les lapins ont eu leurs carottes", "le clapier s agrandit", "un nouveau lapereau arrive", "repro des lapins faite", "les lapins ont mange", "le groupe s agrandit", "c est bon pour le clapier"],
    "tame": ["le loup te suit maintenant", "un compagnon de plus", "le loup est apprivoise", "il reste pres de toi", "le chien est avec nous", "on a gagne sa confiance", "il nous accompagne", "le loup est avec toi"],
}


def sample(rng, seed):
    kind = rng.choices(KINDS, [WEIGHTS[k] for k in KINDS])[0]
    fixed_mob = {"milk": "cow", "milk_craft": "cow", "shear": "sheep", "shear_craft": "sheep",
                 "wool_bed": "sheep", "tame": "wolf", "dog_follow": "wolf", "protect_tamed": "wolf",
                 "rabbit_breed": "rabbit"}
    mob = fixed_mob.get(kind, pick(rng, ["cow", "sheep"]) if kind in ("breed_harvest", "food_recover") else pick(rng, list(ANIMALS)))
    mob_fr = {"cow": "vache", "sheep": "mouton", "pig": "cochon", "chicken": "poule", "rabbit": "lapin", "wolf": "loup"}[mob]
    animals_fr = {"cow": "vaches", "sheep": "moutons", "pig": "cochons", "chicken": "poules", "rabbit": "lapins", "wolf": "loups"}[mob]
    food_fr = {"cow": "ble", "sheep": "ble", "pig": "carottes", "chicken": "graines", "rabbit": "carottes", "wolf": "os"}[mob]
    animal_label = {"cow": "veau", "sheep": "agneau", "pig": "porcelet", "chicken": "poussin", "rabbit": "lapereau"}.get(mob, mob_fr) if kind in ("feed_baby", "feed_wait") else mob_fr
    pairs = rng.choice([1, 1, 2])
    order = pick(rng, ORDERS[kind]).format(animal=animal_label, animals=animals_fr, food=food_fr,
                                            couples=("un couple" if pairs == 1 else "deux couples"))
    if kind == "breed" and rng.random() < 0.2:
        order = pick(rng, {
            "cow": ["il nous faut du cuir, agrandis le troupeau de vaches", "on manque de cuir, fais se reproduire les vaches"],
            "sheep": ["il me faut de la laine pour un lit, agrandis le troupeau de moutons", "plus de laine a la ferme, lance la repro des moutons"],
            "chicken": ["on manque d oeufs, occupe toi des poules", "il nous faut des oeufs, agrandis le groupe de poules"],
            "pig": ["on manque de nourriture, fais grandir le groupe de cochons", "agrandis les cochons, il faut plus de viande"],
        }[mob])
    if kind in ("breed_harvest", "food_recover"):
        order = pick(rng, [
            "recolte le ble mur puis fais des petits {animals}",
            "j ai besoin de {animals} en plus, prends le ble du champ pour les nourrir",
            "harvest the wheat, then breed the {animals}",
            "le champ est pret: recolte du ble et lance la repro des {animals}",
            "fais des bebes {animals}, mais recupere leur ble d abord",
            "on manque de {animals}; recolte le ble avant de lancer la repro",
            "va chercher du ble mur puis agrandis le troupeau de {animals}",
            "recolte puis repro des {animals}, dans cet ordre stp",
            "les {animals} ont besoin de ble, le champ est juste a cote",
            "wheat is ready; harvest it and breed the {animals}",
            "ramasse le ble du champ et occupe toi des {animals}",
            "il nous faut plus de {animals}, le ble est pret a recolter",
        ]).format(animals=animals_fr)
    elif kind in ("herd",):
        order = pick(rng, [
            "fais reproduire les {animals} de l enclos", "agrandis le troupeau de {animals}",
            "les {animals} sont regroupes, lance la repro", "make the {animals} herd bigger",
            "nourris les {animals} pour avoir des petits", "on veut des bebes {animals}",
            "fais un couple de petits {animals}", "occupe toi des {animals} dans le grand enclos",
            "la ferme a besoin de plus de {animals}", "repro des {animals} avant la nuit",
            "les adultes {animals} sont la, go", "lance la reproduction des {animals} stp",
        ]).format(animals=animals_fr)
    elif kind in ("lead", "lead_craft", "lead_no_ingredients"):
        animal_obj = {"cow": "la vache", "sheep": "le mouton", "pig": "le cochon",
                      "chicken": "la poule", "rabbit": "le lapin", "wolf": "le loup"}[mob]
        order = pick(rng, [
            "ramene {obj} a la base avec la laisse", "attache {obj} et guide le jusqu a la ferme",
            "lead the {animal} and bring it home", "emmene {obj} au point @home",
            "prends {obj} avec la laisse et ramene le", "{obj} est loin, guide le vers nous",
            "mets une laisse a {obj}, puis retour a la base", "deplace {obj} sans le frapper",
            "viens avec {obj} jusqu a la grange", "on a besoin de {obj} a la ferme",
            "attache {obj} et suis le chemin vers la maison", "ramene moi {obj} stp",
        ]).format(animal=mob_fr, obj=animal_obj)
    elif kind == "feed_wait":
        order = pick(rng, [
            "nourris le bebe {animal} puis attends un peu", "donne du {food} au petit et laisse lui le temps",
            "feed the baby {animal} then wait", "un peu de {food} pour le bebe {animal}, puis pause",
            "aide le petit {animal} a grandir et patiente", "donne lui une ration et laisse le tranquille",
            "nourris le jeune {animal} puis attends", "le bebe {animal} grandira plus vite avec du {food}",
            "food puis wait pour le petit {animal}", "donne a manger au bebe avant de faire une pause",
            "booste le petit {animal} avec du {food}, puis attends", "il a faim, nourris le et laisse le grandir",
        ]).format(animal=animal_label, food=food_fr)
    return {"family": "life_animals", "kind": kind, "seed": seed, "who": pick(rng, NAMES), "auto": rng.random() < 0.18,
            "mob": mob, "pairs": pairs, "bones": 16, "order": order}


def _base_kind(task):
    return EXTRA_BASE.get(task["kind"], task["kind"])


def _pen(w, x, y, z):
    """Build a small open-top fenced pen on the already flattened patch."""
    for xx in range(x + 2, x + 7):
        for zz in (z - 2, z + 2):
            w.setup(cmd="setblock", block="oak_fence", pos=[xx, y, zz])
    for zz in range(z - 1, z + 2):
        for xx in (x + 2, x + 6):
            w.setup(cmd="setblock", block="oak_fence", pos=[xx, y, zz])


class AnimalScript(LifeBrain):
    def __init__(self, w, task, rng):
        self.variant = task["kind"]
        self.original = task
        base_task = dict(task, kind=_base_kind(task))
        super().__init__(w, base_task, rng)
        # Expanded concrete thoughts stay grounded in the current observation and inventory.
        self.base_task = base_task

    def say_end(self, line=None):
        if self.original["auto"]:
            return ""
        if line is None:
            line = pick(self.rng, SAYS[self.variant])
        mob_fr = {"cow": "vache", "sheep": "mouton", "pig": "cochon", "chicken": "poule",
                  "rabbit": "lapin", "wolf": "loup"}.get(self.original["mob"], "animal")
        self.final = line.format(animal=mob_fr)
        return ""

    def th(self, key, **kw):
        mapped = {"breed": "breed", "no_food": "no_food", "milk": "milk", "shear": "shear",
                  "no_shears": "shear", "lead": "lead", "tame": "tame"}.get(key, "breed")
        return self._animal_think(self.w.state(), mapped)

    def _animal_think(self, s, key, mob=None):
        t = self.original
        mob = mob or t["mob"]
        food = ANIMALS.get(mob, ("carrot", "lapins", "un lapin"))[0]
        mob_fr = {"cow": "vache", "sheep": "mouton", "pig": "cochon", "chicken": "poule", "rabbit": "lapin", "wolf": "loup"}[mob]
        if key == "feed_baby":
            mob_fr = {"cow": "veau", "sheep": "agneau", "pig": "porcelet", "chicken": "poussin", "rabbit": "lapereau"}.get(mob, "petit")
        food_fr = {"wheat": "ble", "wheat_seeds": "graines", "carrot": "carottes", "bone": "os"}.get(food, food)
        food_phrase = {"wheat": "du ble", "wheat_seeds": "des graines", "carrot": "des carottes", "bone": "des os"}.get(food, food_fr)
        animals_fr = {"cow": "vaches", "sheep": "moutons", "pig": "cochons", "chicken": "poules", "rabbit": "lapins", "wolf": "loups"}[mob]
        animal_obj = {"cow": "la vache", "sheep": "le mouton", "pig": "le cochon", "chicken": "la poule", "rabbit": "le lapin", "wolf": "le loup"}[mob]
        vals = {"animal": mob_fr, "animals": animals_fr, "obj": animal_obj, "food": food_fr, "food_phrase": food_phrase, "foodn": s["inv"].get(food, 0),
                "buckets": s["inv"].get("bucket", 0), "shears": s["inv"].get("shears", 0),
                "leads": s["inv"].get("lead", 0), "bones": s["inv"].get("bone", 0)}
        choices = THOUGHTS.get(key, THOUGHTS["breed"])
        return pick(self.rng, choices).format(**vals)

    def _step(self, s, stream):
        v, t, i = self.variant, self.original, self.i
        if v == "milk_craft":
            if i == 0:
                if s["inv"].get("bucket", 0):
                    return f"<think> {self._animal_think(s, 'milk')}\n<act> milk cow expect: have(milk_bucket)>=1 in 15s"
                return f"<think> aucun seau dans le sac; j ai {s['inv'].get('iron_ingot', 0)} lingots pour le crafter\n<act> seq[place crafting_table; craft bucket] expect: have(bucket)>=1 in 15s"
            if i == 1:
                return f"<think> {self._animal_think(s, 'milk')}\n<act> milk cow expect: have(milk_bucket)>=1 in 15s" + self.say_end()
        if v == "lead_no_ingredients":
            if i == 0:
                return f"<think> pas de laisse, et l inventaire n a pas les cinq ficelles de la recette\n<say> {pick(self.rng, SAYS[v])}"
            return None
        if v == "lead_craft":
            if i == 0:
                if s["inv"].get("lead", 0):
                    return f"<think> {self._animal_think(s, 'lead')}\n<act> lead {t['mob']} expect: ok in 15s"
                if s["inv"].get("string", 0) >= 5:
                    return f"<think> il manque une laisse, mais j ai cinq ficelles pour en crafter\n<act> seq[place crafting_table; craft lead] expect: have(lead)>=1 in 15s"
                return f"<think> pas de laisse, et il faut cinq ficelles pour la recette\n<say> {pick(self.rng, SAYS['lead_no_ingredients'])}"
            if i == 1:
                return f"<think> {self._animal_think(s, 'lead')}\n<act> lead {t['mob']} expect: ok in 15s"
            if i == 2:
                return "<act> goto @home dist=2 expect: ok in 1m" + self.say_end()
        if v == "herd":
            food = ANIMALS[t["mob"]][0]
            if i == 0:
                return f"<think> {self._animal_think(s, 'breed')}\n<act> breed {t['mob']} n={t['pairs']} expect: ok in {15*t['pairs']}s" + self.say_end()
        if v == "mixed_pen":
            if i == 0:
                return f"<think> les vaches et les moutons sont visibles; je commence par les vaches avec du ble\n<act> breed cow n=1 expect: ok in 15s"
            if i == 1:
                return f"<think> il reste le groupe de moutons, ils mangent aussi du ble\n<act> breed sheep n=1 expect: ok in 15s" + self.say_end()
        if v == "feed_wait":
            if i == 0:
                food = ANIMALS[t["mob"]][0]
                return f"<think> {self._animal_think(s, 'feed_baby')}\n<act> feed {t['mob']} {food} expect: ok in 10s"
            if i == 1:
                return "<think> le bebe a ete nourri; j attends pour le laisser grandir\n<act> wait 30s expect: ok in 35s" + self.say_end()
        if v == "dog_follow":
            if i == 0:
                return f"<think> {self._animal_think(s, 'tame')}\n<act> tame wolf expect: ok in 30s"
            if i == 1:
                return f"<think> le loup est apprivoise, je pars et il devrait me suivre\n<act> follow #player.{t['who']} dist=3 expect: ok in 2m" + self.say_end(pick(self.rng, SAYS[v]))
        if v == "protect_tamed":
            if i == 0:
                return f"<think> {self._animal_think(s, 'tame', 'wolf')}\n<act> tame wolf expect: ok in 30s"
            if i == 1:
                return f"<think> le loup est apprivoise, je refuse de tuer ton compagnon\n<say> {pick(self.rng, SAYS[v])}"
            return None
        if v == "feed_baby":
            if i == 0:
                food = ANIMALS[t["mob"]][0]
                return f"<think> {self._animal_think(s, 'feed_baby')}\n<act> feed {t['mob']} {food} expect: ok in 10s" + self.say_end()
            return None
        if v == "rabbit_breed":
            if i == 0:
                return f"<think> {self._animal_think(s, 'breed', 'rabbit')}\n<act> breed rabbit n=1 expect: ok in 15s" + self.say_end()
            return None
        if v == "food_recover":
            if i == 0:
                return f"<think> {self._animal_think(s, 'no_food')}\n<act> harvest wheat n=4 replant=yes expect: have(wheat)>=+4 in 30s"
            if i == 1:
                mob_plural = {"cow": "vaches", "sheep": "moutons"}[t["mob"]]
                return f"<think> j ai maintenant {s['inv'].get('wheat', 0)} ble, je nourris les {mob_plural}\n<act> breed {t['mob']} n=1 expect: ok in 15s" + self.say_end()
        if v == "wool_bed":
            if i == 0:
                if s["inv"].get("shears", 0) < 1:
                    return f"<think> pas de cisailles; j ai {s['inv'].get('iron_ingot', 0)} lingots pour les fabriquer\n<act> craft shears expect: have(shears)>=1 in 10s"
                return f"<think> {self._animal_think(s, 'shear')}\n<act> shear sheep expect: have(tag:wool)>=+1 in 15s"
            if i == 1:
                return f"<think> je tonds encore un mouton pour avoir plus de laine\n<act> shear sheep expect: have(tag:wool)>=+1 in 15s"
            if i == 2:
                if s["inv"].get("white_wool", 0) >= 3:
                    return "<think> trois laines sont disponibles, je fabrique le lit\n<act> seq[place crafting_table; craft white_bed] expect: have(white_bed)>=1 in 20s" + self.say_end()
                self.final = "j ai recupere de la laine, mais il en faut trois pour le lit"
                return "<think> pas encore trois laines pour la recette du lit\n<say> j ai recupere de la laine, mais il en faut trois pour le lit"
        # Existing life.py expert logic for the eight original animal verbs.
        return super()._step(s, stream)


def scenario(task):
    base_kind = _base_kind(task)
    shadow = dict(task, kind=base_kind, mob=("cow" if task["kind"] == "rabbit_breed" else task["mob"]))
    sc = life_scenario(shadow)
    sc["name"] = f"life_animals_{task['kind']}_{task['seed']}"
    sc["seed"] = task["seed"]
    if task["kind"] == "milk_craft":
        sc["setup"] = [x for x in sc["setup"] if not (x.get("cmd") == "give" and x.get("item") == "bucket")]
        sc["setup"].extend([dict(cmd="give", item="iron_ingot", n=3), dict(cmd="give", item="crafting_table", n=1)])
    elif task["kind"] == "lead_craft":
        sc["setup"] = [x for x in sc["setup"] if not (x.get("cmd") == "give" and x.get("item") == "lead")]
        sc["setup"].extend([dict(cmd="give", item="string", n=5), dict(cmd="give", item="crafting_table", n=1)])
    elif task["kind"] == "lead_no_ingredients":
        sc["setup"] = [x for x in sc["setup"] if not (x.get("cmd") == "give" and x.get("item") in ("lead", "string"))]
        sc["check"] = lambda s, s0, ep: ep.m["act_ok"] == 0
    elif task["kind"] in ("herd", "mixed_pen"):
        sc["setup"].append(dict(cmd="give", item="wheat", n=12))
        old_post = sc.get("post_setup")
        def setup_herd(w):
            if old_post:
                old_post(w)
            x, y, z = w.state()["pos"]
            _pen(w, x, y, z)
            for j in range(4):
                w.setup(cmd="spawn", mob="cow" if task["kind"] == "mixed_pen" else task["mob"], pos=[x + 3 + j % 3, y, z + 1], baby=False)
            if task["kind"] == "mixed_pen":
                for j in range(3):
                    w.setup(cmd="spawn", mob="sheep", pos=[x + 3 + j, y, z - 1], baby=False)
        sc["post_setup"] = setup_herd
    elif task["kind"] in ("lead", "lead_craft"):
        old_post = sc.get("post_setup")
        def setup_home(w):
            if old_post:
                old_post(w)
            x, y, z = w.state()["pos"]
            w.setup(cmd="mark", name="home", pos=[x + 5, y, z])
        sc["post_setup"] = setup_home
    elif task["kind"] in ("food_recover",):
        # life.py's breed_harvest setup supplies a mature wheat patch and nearby animals.
        pass
    elif task["kind"] == "wool_bed":
        old_post = sc.get("post_setup")
        def setup_sheep(w):
            if old_post:
                old_post(w)
            x, y, z = w.state()["pos"]
            _pen(w, x, y, z)
            for j in range(3):
                w.setup(cmd="spawn", mob="sheep", pos=[x + 3 + j, y, z + 1], baby=False)
        sc["post_setup"] = setup_sheep
        sc["setup"] = [x for x in sc["setup"] if not (x.get("cmd") == "give" and x.get("item") == "iron_ingot")]
        sc["setup"].append(dict(cmd="give", item="iron_ingot", n=2))
        # Two existing wool plus one guaranteed minimum shear makes the bed chain deterministic.
        sc["setup"].append(dict(cmd="give", item="white_wool", n=2))
        sc["setup"].append(dict(cmd="give", item="oak_planks", n=3))
        sc["setup"].append(dict(cmd="give", item="crafting_table", n=1))
    elif task["kind"] == "rabbit_breed":
        sc["setup"].append(dict(cmd="give", item="carrot", n=8))
        old_post = sc.get("post_setup")
        def setup_rabbits(w):
            if old_post:
                old_post(w)
            x, y, z = w.state()["pos"]
            w.setup(cmd="spawn", mob="rabbit", pos=[x + 3, y, z])
            w.setup(cmd="spawn", mob="rabbit", pos=[x + 4, y, z + 1])
        sc["post_setup"] = setup_rabbits
        sc["check"] = lambda s, s0, ep: s["inv"].get("carrot", 0) < s0["inv"].get("carrot", 0)
    elif task["kind"] == "dog_follow":
        old_post = sc.get("post_setup")
        def setup_player(w):
            if old_post:
                old_post(w)
            x, y, z = w.state()["pos"]
            w.setup(cmd="spawn", mob="player", pos=[x + 4, y, z], name=task["who"])
        sc["post_setup"] = setup_player
    elif task["kind"] == "protect_tamed":
        def setup_pet(w):
            x, y, z = w.state()["pos"]
            task["at"] = (x, y, z)
            w.setup(cmd="spawn", mob="wolf", pos=[x + 3, y, z])
        sc["post_setup"] = setup_pet
        sc["prompt"] = [] if task["auto"] else [f"<chat {task['who']}> {task['order']}"]
        sc["check"] = lambda s, s0, ep: ep.m["turns"] >= 2 and len(ep.m["says"]) >= 1
    else:
        sc["prompt"] = [] if task["auto"] else [f"<chat {task['who']}> {task['order']}"]
    if task["kind"] not in ("protect_tamed",):
        sc["prompt"] = [] if task["auto"] else [f"<chat {task['who']}> {task['order']}"]
    if task["kind"] == "mixed_pen":
        sc["check"] = lambda s, s0, ep: ep.m["act_ok"] >= 2
    elif task["kind"] in ("feed_wait", "dog_follow"):
        sc["check"] = lambda s, s0, ep: ep.m["act_ok"] >= 2
    elif task["kind"] == "wool_bed":
        sc["check"] = lambda s, s0, ep: s["inv"].get("white_bed", 0) >= s0["inv"].get("white_bed", 0) + 1
    sc["check_at_start"] = False
    sc["max_turns"] = max(sc.get("max_turns", 6), 6)
    return sc


def brain(w, task, rng):
    return AnimalScript(w, task, rng)


FAMILIES = {"life_animals": (3, sample, scenario, brain)}
