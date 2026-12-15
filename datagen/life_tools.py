"""Tool use and environmental danger episodes for the life family."""
import random
import re

from families import NAMES, Script, pick, rand_time

KINDS = ["shoot", "shoot_craft_bow", "shoot_craft_arrows", "target_flees",
         "extinguish_bucket", "extinguish_water", "water_bucket_save", "shield",
         "bucket_fill", "bucket_pour", "bucket_cycle", "ignite_fire", "lava_scoop", "lava_detour"]
WEIGHTS = {k: 1 for k in KINDS}

FR_MOB = {"chicken": "poulet", "pig": "cochon", "cow": "vache", "sheep": "mouton"}
FR_GENDER = {"poulet": "m", "cochon": "m", "vache": "f", "mouton": "m"}


def accord_mob(text, mob):
    """Replace any bank animal with this episode's target and preserve French agreement."""
    target = FR_MOB[mob]
    def fix(match):
        article = match.group(1).lower()
        current = match.group(2).lower()
        indefinite = article in ("un", "une")
        if FR_GENDER[target] == "f":
            article = "une" if indefinite else "la"
        else:
            article = "un" if indefinite else "le"
        return f"{article} {target}"
    text = re.sub(r"\b(le|la|un|une) (poulet|cochon|vache|mouton)\b", fix, text, flags=re.I)
    if FR_GENDER[target] == "f":
        text = text.replace("qu'il s'eloigne", "qu'elle s'eloigne").replace("avant qu'il parte", "avant qu'elle parte")
        text = text.replace(f"{target} est mort", f"{target} est morte")
        text = text.replace(f"{target} est tombe", f"{target} est tombee")
    else:
        text = text.replace("qu'elle s'eloigne", "qu'il s'eloigne").replace("avant qu'elle parte", "avant qu'il parte")
    return text

# Twelve natural order forms for every kind. The orders stay in the domain of the
# scenario so that the generated text never promises a different task.
ORDER_BASE = {
    "shoot": ["tire sur le {mob} avec l'arc", "abats le {mob} de loin stp", "vise le {mob} et tire",
              "le {mob} est la, descends le a l'arc", "can you shoot the {mob}?", "go fleche le {mob}",
              "tue le {mob} a distance", "un coup d'arc sur le {mob}", "occupe toi du {mob} au bow",
              "stp tire sur le {mob}", "le {mob} nous gene, elimine le", "vite, le {mob} s'enfuit !"],
    "shoot_craft_bow": ["pas d'arc, craft en un puis tire sur le {mob}", "fabrique un arc avec ces materiaux et chasse le {mob}",
              "on a pas de bow, fais en un et vise le {mob}", "craft un arc puis abats le {mob}",
              "plus d'arc ici, tu peux en faire un et tirer sur le {mob} ?", "prepare un arc avant de shooter le {mob}",
              "fais l'arc qui manque et descends le {mob}", "sans arc on fait rien, craft puis tire sur le {mob}",
              "make a bow then shoot the {mob}", "fabrique un arc stp, le {mob} est devant", "arc a crafter puis {mob} a abattre", "craft bow et vise le {mob}"],
    "shoot_craft_arrows": ["j'ai plus de fleches, craft en et tire sur le {mob}", "fabrique des fleches avant de viser le {mob}",
              "plus de fleche, fais en quatre et descends le {mob}", "craft des arrows puis shoote le {mob}",
              "il manque les fleches, prepare en puis tire sur le {mob}", "sans fleches pas de tir, fabrique en pour le {mob}",
              "fais des fleches avec le silex les batons et les plumes, puis vise le {mob}", "on a zero arrow, craft et tire sur le {mob}",
              "make arrows and shoot the {mob}", "fabrique des fleches stp le {mob} approche", "des fleches d'abord, le {mob} apres", "craft arrows puis abats le {mob}"],
    "target_flees": ["la cible bouge, suis le {mob} et tire quand tu peux", "le {mob} se barre, garde le en vue et tire", "rattrape le {mob} qui fuit puis shoote", "vise le {mob} meme s'il se deplace", "shoot the moving {mob}", "il court le {mob}, tire avant qu'il parte", "poursuis la cible et tire a l'arc", "ne le laisse pas filer, descends le {mob}", "la cible fuit vers l'est, tire sur le {mob}", "go go le {mob} s'enfuit", "arc en main et vise le {mob} mobile", "rattrape et abats le {mob} stp"],
    "extinguish_bucket": ["je suis en feu, eteins moi avec le seau d'eau", "vite utilise l'eau pour eteindre le feu", "extinguish moi stp je brule", "pose l'eau a mes pieds pour m'eteindre", "I'm on fire, use the water bucket", "au secours je brule, vide le seau", "j'ai pris feu, arrose le sol sous moi", "eteins le feu avec le seau", "water bucket maintenant je brule", "je suis en flammes, utilise le seau", "mets de l'eau pour arreter le feu", "vite le feu me fait mal, eteins moi"],
    "extinguish_water": ["je brule, la mare est juste a cote, saute dedans", "eteins toi dans l'eau proche", "je suis en feu, rejoins la source d'eau", "run dans l'eau pour eteindre les flammes", "I'm burning, get into the nearby water", "fonce dans l'eau a cote pour stopper le feu", "pas de seau mais y a de l'eau, va dedans", "cours jusqu'a l'eau pour t'eteindre", "la mare est la, plonge dedans je brule", "eteins le feu en entrant dans l'eau", "vite dans l'eau, tu brules", "va a la source voisine pour eteindre le feu"],
    "water_bucket_save": ["tu vas tomber, clutch avec le seau d'eau", "pose l'eau sous toi avant de toucher le sol", "falling! sauve toi avec le water bucket", "seau d'eau sous les pieds maintenant", "chute en cours, fais le clutch", "mets l'eau en bas pour annuler la chute", "utilise water_bucket_save", "je tombe, place l'eau pour amortir", "water clutch vite", "sauve la chute avec le seau", "pose de l'eau sous toi en tombant", "attention la chute, bucket clutch"],
    "shield": ["le squelette tire, bloque avec le bouclier face au nord", "shield contre les fleches du squelette", "leve ton bouclier vers le squelette", "protege toi des tirs avec le bouclier", "skeleton archer, shield up", "bloque les fleches devant toi", "mets le bouclier face au squelette", "tiens bon et protege toi", "le squelette est au nord, bloque", "utilise le shield contre ses tirs", "defends toi au bouclier", "pare les fleches du skeleton"],
    "bucket_fill": ["remplis le seau, comme ca on pourra bloquer la lave", "prends cette source d'eau, la lave coupe le sentier", "scoop the water, on en aura besoin contre la lave", "ramasse de l'eau pour proteger l'entree de la lave ensuite", "remplis ton seau a la source, on doit retenir la lave apres", "prends un seau d'eau pour faire barriere a la lave", "utilise le seau sur l'eau, la lave approche du chemin", "collecte cette source pour bloquer la lave ensuite", "prends cette eau pour garder la lave loin du camp", "remplis le seau ici, il y a de la lave a cote", "seau vide sur la source, la lave barre le passage", "recupere l'eau pour proteger le sentier de la lave"],
    "bucket_pour": ["vide ton seau a cote de la lave pour bloquer le passage", "mets l'eau pres de la lave, elle coupe le chemin", "pose l'eau juste a droite de la lave pour nous proteger", "verse le seau au bord du sentier, la lave est juste a cote", "vide ton seau entre nous et la lave", "mets cette eau pres de la lave avant qu'on passe", "pose une source a cote de la lave pour faire barriere", "water next to the lava, elle bloque le chemin", "vide le seau sur le bord de la lave pour securiser le passage", "depose l'eau a cote de la lave, le camp est derriere", "mets l'eau entre le chemin et la lave", "vas-y vide ton seau pres de la lave pour qu'on passe"],
    "bucket_cycle": ["prends l'eau de la mare puis vide ton seau pres de la lave pour bloquer le chemin", "remplis a la source et pose l'eau a cote de la lave", "va chercher de l'eau puis fais une barriere pres de la lave", "scoop water puis pose-la a cote de la lave, le sentier est coupe", "remplis ton seau dans la mare et deverse l'eau entre nous et la lave", "fais un aller-retour a la source pour proteger le passage de la lave", "prends l'eau la-bas puis vide le seau au bord de la lave", "remplis a la mare et pose l'eau a droite de la lave", "remplis le seau puis vide-le pres de la lave, elle approche du camp", "va chercher l'eau et mets-la devant la lave pour qu'on passe", "charge ton seau a la source puis bloque la lave sur le sentier", "ramasse l'eau de la mare et vide-la a cote de la lave"],
    "ignite_fire": ["allume un feu pres du camp avant la nuit pour reperer le chemin", "allume un repere lumineux au bord du sentier, il va faire nuit", "la nuit tombe, fais un feu pres de l'entree pour qu'on la retrouve", "mets une flamme pres du camp pour voir le chemin dans le noir", "allume un feu a cote du sentier, le soleil se couche", "light a fire by camp so we can see the path tonight", "craque le briquet pres de la base, il fait deja sombre", "allume un feu pres du camp, on va perdre le chemin dans le noir", "fais un repere lumineux au bord du sentier avant la nuit", "un feu pres de la base nous aidera a retrouver l'entree dans le noir", "allume un feu a l'entree, la nuit arrive", "fais une flamme pres du camp pour nous orienter ce soir"],
    "lava_scoop": ["la lave bloque le passage, recupere la source au seau", "ramasse la lave devant toi pour liberer le chemin", "scoop the lava so we can pass", "retire cette source de lave avec le seau", "lave devant nous, prends la avec ton bucket", "utilise un seau vide sur la lave", "enleve la lave du chemin au seau", "prends la source de lave", "vide la case de lave en la ramassant", "attention lave, collecte la au seau", "le passage est bloque par la lave, retire la", "prends la lave dans un seau"],
    "lava_detour": ["la lave barre le chemin, contourne par la droite", "ne traverse pas la lave, passe autour", "detourne cette source pour rejoindre l'autre cote", "there is lava ahead, go around it", "le passage est dangereux, fais le tour", "longe la lave sans marcher dedans", "contourne la lave et avance jusqu'au point", "trouve un chemin autour de la lave", "fais un petit detour pour eviter la lave", "attention a la lave, passe sur le cote", "rejoins l'autre bord sans toucher la lave", "va jusqu'au repere en contournant le bloc de lave"],
}

THOUGHTS = {
    "shoot": ["j'ai un arc et {arrows} fleches; le {mob} est a 6 blocs", "le cochon est a portee, je peux l'atteindre a l'arc", "je vois le mouton a quelques blocs et j'ai des fleches", "la vache est proche, autant tirer avant qu'elle s'eloigne", "le poulet est juste devant moi, mon arc est pret", "j'ai assez de fleches pour abattre ce {mob}", "le {mob} est a six blocs, je garde l'arc en main", "la ligne est degagee jusqu'au {mob}, je tire", "mon arc et mes fleches sont la; ce cochon est a portee", "je tire maintenant tant que le {mob} reste pres"],
    "shoot_craft_bow": ["j'ai trois batons et trois ficelles, il manque seulement l'arc", "la table de craft et les composants sont prets pour fabriquer l'arc", "le {mob} est proche mais j'ai les materiaux pour faire un arc", "pas d'arc dans l'inventaire; les ingredients sont la", "les ficelles et batons suffisent pour la recette", "je fabrique l'arc puis je garde la cible a portee", "la recette de l'arc consomme trois ficelles et trois batons", "une fois l'arc fait, je tire sur le {mob}", "je garde les fleches fournies pour tirer apres le craft", "je ne gaspille pas de fleches avant d'avoir l'arc"],
    "shoot_craft_arrows": ["le compteur de fleches est a zero mais silex, baton et plume sont la", "la recette donne quatre fleches, j'en fabrique", "l'arc est present, il ne manque que les munitions", "j'ai tout pour crafter les fleches une fois la table posee", "je produis les fleches d'abord, puis je vise le {mob}", "une recette consomme un silex, un baton et une plume", "le {mob} est a portee, mais je dois fabriquer les munitions", "je verifie que la fabrication a bien donne des fleches", "les ingredients sont en inventaire", "apres le craft je peux tirer sans changer de cible"],
    "target_flees": ["le {frmob} est a six blocs et bouge, je tire avant qu'il s'eloigne", "je vois le {frmob} filer devant moi, l'arc est deja pret", "j'ai des fleches; le {frmob} est encore a portee", "le {frmob} part vers le champ, je tente le tir maintenant", "la cible bouge mais reste a quelques blocs", "je garde le {frmob} en vue le temps d'une fleche", "il me reste {arrows} fleches et le {frmob} est proche", "je tire vite, le {frmob} s'eloigne", "l'arc est equipe, le {frmob} n'a pas encore quitte ma portee", "je peux encore atteindre le {frmob} avant qu'il disparaisse"],
    "extinguish_bucket": ["je brule et j'ai un seau d'eau, je dois m'eteindre", "les flammes me blessent; l'eau du seau va les stopper", "j'ai de l'eau en main, je l'utilise pendant que je brule", "je perds des coeurs dans le feu, le seau est mon salut", "le feu me consume encore, heureusement j'ai de l'eau", "je brule; un seau plein peut eteindre les flammes", "il me reste peu de vie et le seau contient de l'eau", "je suis en feu, je vide l'eau pour arreter la douleur", "les flammes sont toujours sur moi, j'ai de quoi les eteindre", "je n'ai pas le temps d'attendre, l'eau du seau m'eteindra"],
    "extinguish_water": ["j'ai pris feu mais une source est a moins de huit blocs", "pas de seau requis si je peux entrer dans l'eau", "je rejoins la mare la plus proche", "l'eau eteint le feu au contact", "je vais directement vers la source visible", "chaque seconde de feu fait perdre un point de vie", "je saute dans l'eau au lieu de chercher un objet", "la source est proche et accessible", "je suis encore en feu, je ne traine pas", "une fois dans l'eau les flammes s'arretent"],
    "water_bucket_save": ["je suis au dessus d'un sol sec et j'ai un seau d'eau", "la hauteur suffit pour proteger l'atterrissage avec le seau", "water_bucket_save place l'eau sous moi avant l'impact", "le bloc d'atterrissage est sec et solide", "je ne dois pas utiliser un seau vide pour cette chute", "l'eau amortit l'atterrissage puis le seau devient vide", "je suis au-dessus d'une surface solide", "la position d'atterrissage est connue, j'utilise le clutch", "je garde le seau pour l'impact", "je confirme que le point d'arrivee est sec"],
    "shield": ["le squelette est au nord, le bouclier couvre le nord dans ce simulateur", "je tiens le bouclier pendant cinq secondes", "je reste tourne vers la menace", "les fleches viennent de devant", "je ne lance pas d'attaque, je bloque les tirs", "le bouclier est bien dans mon inventaire", "le squelette hostile peut tirer pendant l'action", "je limite la garde a quelques secondes", "le nord correspond a l'avant pour le bouclier", "je regarde mes points de vie apres le blocage"],
    "bucket_fill": ["remplis le seau vide avec l'eau devant toi pour bloquer la lave", "prends cette source d'eau, la lave coupe le sentier", "scoop the water, la lave est juste a cote du passage", "ramasse de l'eau pour proteger l'entree de la lave", "remplis ton seau a la source, on doit retenir la lave", "prends un seau d'eau pour faire barriere a la lave", "utilise le seau sur l'eau, la lave approche du chemin", "collecte cette source pour bloquer la lave", "prends cette eau pour garder la lave loin du camp", "remplis le seau ici, il y a de la lave a cote", "seau vide sur la source, la lave barre le passage", "recupere l'eau pour proteger le sentier de la lave"],
    "bucket_pour": ["vide ton seau a cote de la lave pour bloquer le passage", "mets l'eau pres de la lave, elle coupe le chemin", "pose l'eau juste a droite de la lave pour nous proteger", "verse le seau au bord du sentier, la lave est juste a cote", "vide ton seau entre nous et la lave", "mets cette eau pres de la lave avant qu'on passe", "pose une source a cote de la lave pour faire barriere", "water next to the lava, elle bloque le chemin", "vide le seau sur le bord de la lave pour securiser le passage", "depose l'eau a cote de la lave, le camp est derriere", "mets l'eau entre le chemin et la lave", "vas-y vide ton seau pres de la lave pour qu'on passe"],
    "bucket_cycle": ["prends l'eau de la mare puis vide ton seau pres de la lave pour bloquer le chemin", "remplis a la source et pose l'eau a cote de la lave", "va chercher de l'eau puis fais une barriere pres de la lave", "scoop water puis pose-la a cote de la lave, le sentier est coupe", "remplis ton seau dans la mare et deverse l'eau entre nous et la lave", "fais un aller-retour a la source pour proteger le passage de la lave", "prends l'eau la-bas puis vide le seau au bord de la lave", "remplis a la mare et pose l'eau a droite de la lave", "remplis le seau puis vide-le pres de la lave, elle approche du camp", "va chercher l'eau et mets-la devant la lave pour qu'on passe", "charge ton seau a la source puis bloque la lave sur le sentier", "ramasse l'eau de la mare et vide-la a cote de la lave"],
    "ignite_fire": ["allume un feu pres du camp avant la nuit pour reperer le chemin", "allume un repere lumineux au bord du sentier, il va faire nuit", "la nuit tombe, fais un feu pres de l'entree pour qu'on la retrouve", "mets une flamme pres du camp pour voir le chemin dans le noir", "allume un feu a cote du sentier, le soleil se couche", "light a fire by camp so we can see the path tonight", "craque le briquet pres de la base, il fait deja sombre", "allume un feu pres du camp, on va perdre le chemin dans le noir", "fais un repere lumineux au bord du sentier avant la nuit", "un feu pres de la base nous aidera a retrouver l'entree dans le noir", "allume un feu a l'entree, la nuit arrive", "fais une flamme pres du camp pour nous orienter ce soir"],
    "lava_scoop": ["le seau vide peut retirer une source de lave", "je cible exactement la source devant moi", "la case de lave est au niveau du sol", "use bucket remplace la lave par de l'air", "le resultat est un lava_bucket", "je retire la source avant de passer", "la lave ciblee est a portee", "je n'entre pas dans la lave", "le seau ne sera plus vide apres l'action", "je garde mes distances avec le liquide"],
    "lava_detour": ["la lave occupe une seule case sur le trajet direct", "le couloir autour reste libre et plat", "je contourne le liquide au lieu de marcher dedans", "le point d'arrivee est de l'autre cote", "la lave peut blesser au contact", "je prends le chemin lateral libre", "le sim cherche un chemin autour des blocs dangereux", "la destination est a cinq blocs vers l'est", "je garde mes pieds hors de la lave", "je verifie que le trajet termine au repere"],
}

# The sampler selects from twelve concrete, in-world thoughts for every kind.
THOUGHTS["shoot"].extend(["le {frmob} est a six blocs, mon arc peut l'atteindre", "j'ai {arrows} fleches, je peux tenter le tir sur ce {frmob}"])
THOUGHTS["shoot_craft_bow"].extend(["les trois ficelles et les trois batons me permettent de faire un arc", "je fabrique l'arc maintenant, le {frmob} est a six blocs"])
THOUGHTS["shoot_craft_arrows"].extend(["le silex, le baton et la plume donnent quatre fleches", "je n'ai plus de fleches; les ingredients sont la et le {frmob} est proche"])
THOUGHTS["target_flees"].extend(["le {frmob} s'eloigne, je tire pendant qu'il est encore a six blocs", "j'ai {arrows} fleches et le {frmob} traverse toujours mon champ de tir"])
THOUGHTS["extinguish_bucket"].extend(["je brule encore; le seau plein peut eteindre les flammes", "les flammes me font perdre de la vie, je vide l'eau du seau"])
THOUGHTS["extinguish_water"].extend(["je brule et la mare est a deux blocs, j'y cours", "je peux rejoindre l'eau devant moi avant de perdre trop de vie"])
THOUGHTS["water_bucket_save"].extend(["je tombe de douze blocs vers un sol sec, je pose l'eau dessous", "le seau est plein et le sol en bas est solide, je peux amortir la chute"])
THOUGHTS["shield"].extend(["les fleches viennent du nord et mon bouclier peut les bloquer", "j'ai un bouclier en main, je le leve face au squelette"])
THOUGHTS["bucket_fill"].extend(["la source d'eau est a deux blocs et mon seau est vide", "je ramasse cette eau pour arroser le champ ensuite"])
THOUGHTS["bucket_pour"].extend(["le seau est plein; je pose l'eau pres du champ pour arroser", "la lave bloque le sentier, une source d'eau entre nous la retiendra"])
THOUGHTS["bucket_cycle"].extend(["je prends l'eau de la mare puis la pose pres des cultures assoiffees", "la lave barre le passage; je remplis ici puis vide l'eau devant elle"])
THOUGHTS["ignite_fire"].extend(["le chemin sera noir bientot, ce feu pres du camp me servira de repere", "les feuilles seches bouchent l'entree, je les brule pour degager le passage"])
THOUGHTS["bucket_fill"] = [
    "la lave touche le sentier et mon seau est vide, je prends l'eau pour faire barriere",
    "la source est a deux blocs; l'eau me servira a retenir la lave pres du chemin",
    "je vois la lave a cote du passage, je remplis le seau pour la bloquer",
    "le seau est vide et la lave approche du camp, je ramasse cette source",
    "je prends l'eau de la mare pour la poser pres de la lave",
    "la source est devant moi, elle peut proteger l'entree de la lave",
    "la lave coupe le sentier; je remplis le seau avant de m'en approcher",
    "j'ai un seau vide, cette eau me permettra de faire une barriere",
    "la source est proche et la lave juste a cote du chemin, je prends l'eau",
    "je ramasse cette eau pour garder la lave loin du camp",
    "la mare est a portee; je prends de quoi bloquer la lave",
    "le passage est coupe par la lave, je remplis le seau pour le proteger",
]
THOUGHTS["water_bucket_save"] = [
    "je tombe de douze blocs vers un sol sec, je pose l'eau dessous",
    "le seau est plein et le sol en bas est solide, je peux amortir la chute",
    "je suis au-dessus d'un sol sec, l'eau va ralentir mon atterrissage",
    "la chute est haute et j'ai un seau plein pour me sauver",
    "je garde le seau d'eau pour le poser juste avant de toucher le sol",
    "le sol est sec sous moi, je peux y placer l'eau pendant la chute",
    "je tombe vers une surface solide, l'eau peut amortir le choc",
    "mon seau est plein, je l'utilise pour ne pas perdre de vie en bas",
    "j'ai douze blocs de chute et de l'eau pour amortir l'impact",
    "la surface en bas est libre, je pose l'eau pour survivre",
    "je descends vite vers le sol, mon seau d'eau peut amortir la chute",
    "je vois le sol sec en dessous, je peux placer l'eau avant l'impact",
]
THOUGHTS["lava_scoop"] = [
    "la source de lave est a deux blocs et mon seau est vide",
    "la lave coupe le sentier, je la ramasse pour degager le passage",
    "je peux retirer cette source sans mettre les pieds dedans",
    "le seau vide est en main et la lave est juste devant",
    "la lave bloque la route, je la prends dans mon seau",
    "je reste a distance et ramasse la source de lave devant moi",
    "le chemin est coupe par la lave, je l'enleve au seau",
    "j'ai un seau vide pour recuperer cette lave",
    "la source est proche, je la ramasse avant de passer",
    "je retire la lave qui barre notre sentier",
    "le seau peut contenir cette source, je n'ai pas besoin d'y entrer",
    "la lave est devant le passage, je la collecte pour liberer la route",
]
THOUGHTS["bucket_pour"] = [
    "la lave est juste a cote, je pose l'eau entre elle et le sentier",
    "le seau est plein; cette source va faire barriere pres de la lave",
    "je vois la lave a droite du chemin, je vide l'eau juste a cote",
    "la lave bloque le passage, je pose l'eau pour proteger le sentier",
    "je garde la lave loin du camp en posant cette eau a cote",
    "le chemin longe la lave, une source ici nous protege pour passer",
    "j'ai un seau plein et la lave touche le passage, je vide l'eau pres d'elle",
    "je pose cette eau au bord du sentier pour faire barriere a la lave",
    "la lave est devant le camp, je mets l'eau entre elle et l'entree",
    "la source d'eau va separer le chemin de la lave",
    "je verse l'eau a cote de la lave pour securiser notre passage",
    "la lave coupe le sentier; je pose l'eau juste a cote pour la retenir",
]
THOUGHTS["bucket_cycle"] = [
    "la lave coupe le sentier; je prends l'eau puis la pose juste a cote",
    "je remplis le seau a la source pour faire une barriere pres de la lave",
    "l'eau de la mare va proteger le passage ou la lave touche le chemin",
    "je ramasse cette source puis je la pose entre le camp et la lave",
    "la lave barre la route, je fais l'aller-retour avec le seau pour la retenir",
    "je remplis ici puis vide l'eau pres de la lave qui bloque le sentier",
    "le seau est vide et la lave est proche, je prends de l'eau pour la barriere",
    "je rapporte l'eau de la mare au bord du passage de lave",
    "l'entree du camp est pres de la lave, je pose l'eau pour la proteger",
    "je prends l'eau a deux blocs puis la verse a cote de la lave",
    "la lave coupe le chemin, cette eau va separer le sentier du danger",
    "je fais un aller-retour a la mare pour poser l'eau pres de la lave",
]
THOUGHTS["ignite_fire"] = [
    "la nuit tombe et le chemin est sombre, ce feu pres du camp servira de repere",
    "il va faire nuit; je place une flamme pres du sentier pour le retrouver",
    "le camp est deja sombre, un feu a l'entree nous guidera",
    "le soleil se couche, j'allume un repere pres du chemin",
    "j'ai le briquet et la nuit arrive, je veux voir le sentier",
    "la nuit approche, une flamme pres de la base rendra l'entree visible",
    "je ne vois presque plus le chemin, ce feu va baliser le camp",
    "il fait sombre autour du camp, j'allume le feu au bord du sentier",
    "la nuit tombe bientot et le camp est noir, je fais un repere lumineux",
    "un feu pres de l'entree nous aidera a retrouver la base dans le noir",
    "le sentier disparait dans l'obscurite, je l'eclaire avec le briquet",
    "j'allume une flamme pres du camp pour nous orienter cette nuit",
]
THOUGHTS["shield"] = [
    "le squelette tire du nord, mon bouclier couvre cette direction",
    "je tiens un bouclier et les fleches viennent de face",
    "les tirs du squelette arrivent du nord, je bloque maintenant",
    "le squelette est a huit blocs devant moi, je leve le bouclier",
    "je garde le bouclier leve tant que le squelette tire",
    "les fleches approchent de face, mon bouclier peut les arreter",
    "j'ai encore tous mes coeurs et le bouclier est en main",
    "le squelette tire depuis le nord, je lui fais face et me protege",
    "je peux bloquer les fleches avec le bouclier que je porte",
    "les tirs viennent de devant, je maintiens ma garde quelques secondes",
    "le squelette me vise, le bouclier doit encaisser ses fleches",
    "je leve mon bouclier vers le squelette avant son prochain tir",
]
THOUGHTS["shoot_craft_bow"] = [
    "j'ai trois ficelles et trois batons pour fabriquer un arc",
    "le {frmob} est a six blocs, je fabrique un arc avant de tirer",
    "les materiaux de l'arc sont dans mon sac et le {frmob} est proche",
    "sans arc je ne peux pas tirer; j'ai les ficelles et les batons",
    "je fabrique l'arc avec mes trois ficelles et mes trois batons",
    "le {frmob} attend a portee pendant que je fais l'arc",
    "j'ai deja des fleches, il me manque seulement l'arc",
    "la table et les composants sont la, je peux faire l'arc",
    "les trois ficelles et batons suffisent pour l'arc",
    "je fais l'arc maintenant puis je tire sur le {frmob}",
    "mon arc manque, mais les composants sont prets dans l'inventaire",
    "le {frmob} est a six blocs et j'ai de quoi fabriquer un arc",
]
THOUGHTS["shoot_craft_arrows"] = [
    "je n'ai plus de fleches, mais le silex, le baton et la plume sont la",
    "l'arc est en main, il me manque les fleches pour le {frmob}",
    "le silex, le baton et la plume permettent de faire des fleches",
    "je fabrique des fleches avant de tirer sur le {frmob}",
    "le {frmob} est a six blocs, j'ai l'arc et les composants des fleches",
    "il me faut des fleches; j'ai un silex, un baton et une plume",
    "je peux faire quatre fleches avec les composants dans mon sac",
    "j'ai l'arc mais pas de munitions, les ingredients sont la",
    "les composants sont prets, je fais les fleches puis je tire",
    "le {frmob} est proche et les ingredients des fleches sont dans mon sac",
    "un silex, un baton et une plume me donneront des fleches",
    "je fabrique des fleches, mon arc est deja pret pour le {frmob}",
]
THOUGHTS["extinguish_bucket"] = [
    "je brule et mon seau contient de l'eau, je dois m'eteindre",
    "les flammes me blessent; le seau plein peut les arreter",
    "j'ai de l'eau dans le seau et le feu est toujours sur moi",
    "je brule encore, je vide l'eau pour stopper les flammes",
    "le feu me touche, l'eau que je porte peut m'eteindre",
    "je suis en feu et j'ai un seau plein pour me sauver",
    "les flammes ne sont pas parties, j'utilise l'eau du seau",
    "mon seau d'eau est pret, je m'eteins avant de perdre plus de vie",
    "je brule encore; l'eau du seau va calmer les flammes",
    "j'ai un seau plein pendant que le feu me consume",
    "je vide l'eau que je porte pour arreter de bruler",
    "le feu est toujours sur moi et le seau contient de l'eau",
]
THOUGHTS["target_flees"] = [
    "le {frmob} est a six blocs et bouge, je tire avant qu'il s'eloigne",
    "je vois le {frmob} filer devant moi, l'arc est deja pret",
    "j'ai des fleches; le {frmob} est encore a portee",
    "le {frmob} part vers le champ, je tente le tir maintenant",
    "le {frmob} court a quelques blocs, je tire pendant qu'il est proche",
    "je garde le {frmob} en vue le temps de tirer une fleche",
    "il me reste {arrows} fleches et le {frmob} est proche",
    "je tire vite, le {frmob} s'eloigne",
    "l'arc est equipe, le {frmob} n'a pas quitte ma portee",
    "je peux encore atteindre le {frmob} avant qu'il disparaisse",
    "le {frmob} court devant moi, j'ai l'arc et des fleches",
    "le {frmob} s'eloigne mais reste a portee de mon arc",
]
THOUGHTS["lava_detour"] = [
    "la lave est deux blocs devant moi, le passage lateral reste libre",
    "le sol est degage a droite, je contourne la lave",
    "je garde mes pieds loin de la lave et passe par le cote libre",
    "la lave barre le chemin direct, je prends le passage a droite",
    "le chemin lateral rejoint l'autre cote sans toucher la lave",
    "je fais le tour de la lave par le passage degage",
    "le passage a cote de la lave est libre, je le suis",
    "je peux atteindre l'autre cote en contournant la lave",
    "la lave est devant, je passe sur le sol libre a droite",
    "je longe la lave sans marcher dessus pour rejoindre le chemin",
    "le passage libre contourne la lave et rejoint le repere",
    "je prends le chemin de cote pour eviter la lave",
]
THOUGHTS["lava_scoop"].extend(["la lave est devant moi et le seau vide peut la ramasser", "je retire cette source pour liberer le chemin sans marcher dedans"])
THOUGHTS["lava_detour"].extend(["le bloc de lave barre tout droit, le passage a droite est libre", "je contourne la lave pour rejoindre le chemin de l'autre cote"])

# Keep the learner-facing thoughts in French; the simulator's English identifiers stay in actions only.
_THINK_REPLACEMENTS = {
    "water_bucket": "seau d'eau", "lava_bucket": "seau de lave", "flint_and_steel": "briquet", "crafting_table": "table de craft",
    "use bucket": "seau vide", "use water_bucket": "seau d'eau", "shoot": "tirer", "arrow": "fleche",
    "bow": "arc", "string": "ficelle", "stick": "baton", "flint": "silex", "feather": "plume",
    "skeleton": "squelette", "chicken": "poulet", "pig": "cochon", "cow": "vache", "sheep": "mouton",
    "le sim cherche un chemin autour des blocs dangereux": "le passage lateral est libre, je contourne la lave",
    "la cible n'est pas un joueur, le tir est permis": "j'ai un arc et le {frmob} est a portee",
    "le feu dure encore, l'action extinguish peut me sauver": "je brule encore, l'eau du seau peut m'eteindre",
    "je ne vise pas le joueur": "le feu sera au-dessus du sol, loin du camp",
    "coordonnees absolues lues dans la fiche": "la source est juste devant moi",
    "la case indiquee": "la source d'eau devant moi", "la case libre": "l'espace libre pres du sol",
    "la case contient bien un liquide": "je vois l'eau devant moi",
}

for _kind, _lines in THOUGHTS.items():
    THOUGHTS[_kind] = [line.replace("{mob}", "{frmob}") for line in _lines]

SAY = {
    "shoot": ["le {frmob} est tombe en quelques fleches", "j'ai abattu le {frmob}, il me reste des fleches", "le {frmob} est mort, je peux avancer", "le {frmob} est au sol, c'etait rapide", "plus de {frmob} devant nous", "c est fait, le {frmob} est tombe", "j'ai touche le {frmob} et garde des fleches", "la cible est morte, c'etait bien un {frmob}"],
    "shoot_craft_bow": ["arc fabrique et {frmob} a terre, il me reste des fleches", "le {frmob} est tombe, l'arc a bien servi", "j'ai fait l'arc puis couche le {frmob}", "le {frmob} est mort, je garde l'arc", "arc pret, cible au sol", "le {frmob} est tombe apres deux tirs", "j'ai abattu le {frmob} avec l'arc fabrique", "arc crafte, le {frmob} est tombe"],
    "shoot_craft_arrows": ["j'ai fabrique des fleches puis abattu le {frmob}", "le {frmob} est tombe, il reste des fleches", "le {frmob} est mort et les munitions sont faites", "j'ai fait quatre fleches puis abattu le {frmob}", "le tir est passe, j'ai encore des fleches", "la cible est au sol, c'etait le {frmob}", "j'ai fait les fleches et couche le {frmob}", "le {frmob} est mort, on peut repartir"],
    "target_flees": ["le {frmob} est tombe pendant sa course", "j'ai touche le {frmob} avant qu'il s'eloigne", "le {frmob} est mort en deux fleches", "le {frmob} est tombe, il me reste des fleches", "le {frmob} est au sol malgre sa fuite", "j'ai abattu le {frmob} avant qu'il parte", "le {frmob} est tombe pendant qu'il fuyait", "cible au sol, le chemin est libre"],
    "extinguish_bucket": ["eteint, mon seau est vide maintenant", "les flammes sont parties, j'ai perdu un peu de vie", "ouf, le seau m'a sorti du feu", "je ne brule plus, je peux repartir", "feu eteint, il faudra remplir le seau", "that was close, les flammes sont stoppees", "je suis sain et sauf, l'eau a fait le boulot", "plus de feu sur moi, seau vide"],
    "extinguish_water": ["je suis entre dans l'eau, les flammes sont eteintes", "eteint, la mare m'a sauve", "je ne brule plus, la source est juste la", "ouf, j'ai rejoint l'eau a temps", "les flammes ont cesse au contact de l'eau", "c est bon je brule plus, je repars", "je suis trempe mais le feu est parti", "l'eau m'a eteint avant que je tombe"],
    "water_bucket_save": ["atterrissage amorti, mon seau est vide", "j'ai pose l'eau sous moi et garde mes coeurs", "chute rattrapee, le seau a fait le travail", "je suis tombe sur le sol sans me tuer", "le clutch a marche, j'ai encore toute ma vie", "eau posee juste a temps, je suis sauf", "j'ai amorti la chute, plus de seau plein", "fall saved, je suis en bas"],
    "shield": ["les fleches ont tape le bouclier, je suis presque intact", "j'ai bloque les tirs du squelette", "le bouclier a tenu, je peux avancer", "plus de fleches ne me touchent", "j'ai garde le bouclier leve face aux tirs", "le squelette m'a rate pendant la garde", "je suis encore en forme apres les tirs", "shield up, aucun gros degat"],
    "bucket_fill": ["j'ai rempli le seau, on peut maintenant bloquer la lave", "la source est ramassee pour proteger le sentier", "j'ai de l'eau pour faire barriere a la lave", "seau plein, je peux m'approcher du passage", "l'eau est dans mon seau pour eloigner la lave", "water collected, je vais proteger le chemin", "la mare a rempli mon seau, la lave est juste a cote", "j'ai pris de l'eau pour bloquer la lave"],
    "bucket_pour": ["j'ai pose l'eau a cote de la lave pour proteger le passage", "la source est au bord du sentier, la lave est retenue", "j'ai vide le seau entre le chemin et la lave", "l'eau est posee pres de la lave, on peut passer", "seau vide, j'ai fait une barriere au bord du chemin", "l'eau separe maintenant le sentier de la lave", "j'ai pose l'eau a cote de la lave pour securiser l'entree", "la source est pres de la lave, le passage est protege"],
    "bucket_cycle": ["j'ai rempli puis pose l'eau a cote de la lave", "la source est au bord du passage, la lave est retenue", "j'ai rapporte l'eau pour faire barriere a la lave", "l'eau est posee entre le sentier et la lave", "seau vide apres avoir protege le chemin", "j'ai rempli a la mare puis pose l'eau pres de la lave", "l'entree est protegee par l'eau que j'ai ramenee", "cycle fini, j'ai pose l'eau a cote de la lave"],
    "ignite_fire": ["le feu eclaire le sentier, on verra le chemin cette nuit", "le repere lumineux est allume pres du chemin", "la flamme pres de l'entree nous guidera", "le camp est visible dans le noir maintenant", "le feu balise le sentier pour cette nuit", "the path is lit, on retrouvera le camp", "la base est plus facile a retrouver", "j'ai allume un repere pres du camp"],
    "lava_scoop": ["j'ai ramasse la lave, le passage est degage", "la source a disparu et j'ai un seau de lave", "la lave est dans le seau, je peux passer", "j'ai retire le danger sans marcher dedans", "le chemin est libere", "lava collected, je garde mes distances", "la source n'est plus devant nous", "j'ai la lave en seau, le sol est libre"],
    "lava_detour": ["j'ai contourne la lave et rejoint l'autre cote", "le detour etait libre, je suis passe", "je suis arrive au dela de la lave", "j'ai garde mes pieds loin du liquide", "la lave est derriere moi", "chemin contourne, aucun degat", "je suis passe par le cote sans toucher la lave", "on est de l'autre cote"],
}


def life_tools_sample(rng, seed):
    k = rng.choices(KINDS, [WEIGHTS[x] for x in KINDS])[0]
    mob = pick(rng, ["chicken", "pig", "cow", "sheep"])
    order_i = rng.randrange(12)
    who = pick(rng, NAMES)
    auto = rng.random() < .2
    return dict(family="life_tools", kind=k, seed=seed, who=who,
                auto=auto, mob=mob,
                arrows=rng.randint(2, 8), order_i=order_i,
                thought_i=order_i % len(THOUGHTS[k]),
                order=accord_mob(ORDER_BASE[k][order_i].format(mob=FR_MOB[mob]), mob) if not auto else None)


class ToolsBrain(Script):
    def reset(self):
        super().reset()
        self.final = None

    def say_end(self):
        if not self.task["auto"]:
            self.final = accord_mob(pick(self.rng, SAY[self.task["kind"]]).format(frmob=FR_MOB[self.task["mob"]]), self.task["mob"])
        return ""

    def step(self, s, stream):
        t, k, i = self.task, self.task["kind"], self.i
        x, y, z = t.get("at", s["pos"])
        mob = t["mob"]
        if i == 0:
            if k == "shoot":
                act = f"shoot {mob} n=3 expect: ok in 20s"
                th = f"{t['arrows']} fleches, un arc et un {mob} visible"
            elif k == "shoot_craft_bow":
                act = "seq[place crafting_table; craft bow; shoot " + mob + " n=3] expect: ok in 1m"
                th = "j'ai les trois ficelles et batons pour fabriquer un arc avant le tir"
            elif k == "shoot_craft_arrows":
                act = "seq[place crafting_table; craft arrow n=1; shoot " + mob + " n=3] expect: ok in 1m"
                th = "l'arc est la, je fabrique quatre fleches avec le silex, le baton et la plume"
            elif k == "target_flees":
                act = f"shoot {mob} n=3 expect: ok in 25s"
                th = "la cible bouge; je garde la ligne de vue et je tire tant qu'elle reste a portee"
            elif k == "extinguish_bucket":
                act, th = "extinguish expect: ok in 5s", "je brule et j'ai de l'eau en seau, je m'eteins maintenant"
            elif k == "extinguish_water":
                act, th = "extinguish expect: ok in 15s", "je brule mais la source d'eau est toute proche"
            elif k == "water_bucket_save":
                act, th = "water_bucket_save expect: ok in 5s", "je tombe vers un sol sec, le seau d'eau amortit l'impact"
            elif k == "shield":
                act, th = "shield dur=5s expect: ok in 6s", "le squelette tire du nord, je bloque avec le bouclier"
            elif k == "bucket_fill":
                act, th = f"use bucket on=({x+2},{y-1},{z}) expect: have(water_bucket)>=+1 in 10s", "la source d'eau est devant moi, je remplis le seau"
            elif k == "bucket_pour":
                act, th = f"use water_bucket on=({x+2},{y-1},{z}) expect: have(bucket)>=+1 in 10s", "j'ai un seau d'eau, je le verse sur la case libre au-dessus du sol"
            elif k == "bucket_cycle":
                act = f"seq[use bucket on=({x+2},{y-1},{z}); use water_bucket on=({x+2},{y-1},{z+1})] expect: have(bucket)>=+1 in 20s"
                th = "je remplis le seau a la source puis je vide l'eau sur le support voisin"
            elif k == "ignite_fire":
                act, th = f"use flint_and_steel on=({x+2},{y-1},{z}) expect: ok in 10s", "le bloc a une face solide et la case au-dessus est libre, j'allume le feu"
            elif k == "lava_detour":
                act, th = f"goto ({x+5},{y},{z}) expect: ok in 30s", "la lave bloque le trajet direct, le couloir reste libre sur le cote alors je contourne"
            else:
                act, th = f"use bucket on=({x+2},{y-1},{z}) expect: have(lava_bucket)>=+1 in 10s", "la source de lave est devant, je la retire sans entrer dedans"
            th = THOUGHTS[k][t["thought_i"]].format(mob=FR_MOB[mob], frmob=FR_MOB[mob], arrows=t["arrows"])
            for old, new in _THINK_REPLACEMENTS.items():
                th = th.replace(old, new)
            for animal in FR_MOB.values():
                th = th.replace(animal, FR_MOB[mob])
            th = accord_mob(th, mob)
            return f"<think> {th}\n<act> {act}" + self.say_end()
        if self.final:
            line, self.final = self.final, None
            state = self.w.state()
            inv = state.get("inv", {})
            k = t["kind"]
            completed = {
                "shoot": state.get("stats", {}).get("kills", 0) >= 1,
                "shoot_craft_bow": state.get("stats", {}).get("kills", 0) >= 1,
                "shoot_craft_arrows": state.get("stats", {}).get("kills", 0) >= 1,
                "target_flees": state.get("stats", {}).get("kills", 0) >= 1,
                "extinguish_bucket": state.get("fire", 0) == 0,
                "extinguish_water": state.get("fire", 0) == 0,
                "water_bucket_save": inv.get("bucket", 0) >= 1,
                "shield": state.get("hp", 0) >= 18,
                "bucket_fill": inv.get("water_bucket", 0) >= 1,
                "bucket_pour": inv.get("bucket", 0) >= 1,
                "bucket_cycle": inv.get("bucket", 0) >= 1,
                "ignite_fire": "<res> ok" in str(stream)[-500:],
                "lava_scoop": inv.get("lava_bucket", 0) >= 1,
                "lava_detour": abs(state.get("pos", [0])[0] - (t.get("at", [0])[0] + 5)) <= 1,
            }.get(k, False)
            if "<res> ok" in str(stream)[-500:] and completed:
                return f"<say> {line}"
        return None


def life_tools_scenario(task):
    k, rng = task["kind"], random.Random(task["seed"] + 511)
    setup = [dict(cmd="time", t=rand_time(rng, k == "ignite_fire")), dict(cmd="peaceful", on=True), dict(cmd="spawning", on=False)]
    give = lambda item, n=1: setup.append(dict(cmd="give", item=item, n=n))
    post = None
    def clear_lane(w, x, y, z, x1=None):
        x1 = x + 10 if x1 is None else x1
        w.setup(cmd="fill", **{"from":[x-2,y,z-2],"to":[x1,y+3,z+2],"block":"air"})
        w.setup(cmd="fill", **{"from":[x-2,y-1,z-2],"to":[x1,y-1,z+2],"block":"stone"})
    if k in ("shoot", "target_flees"):
        give("bow"); give("arrow", task["arrows"])
        def post(w):
            x,y,z=w.state()["pos"]; task["at"]=(x,y,z)
            clear_lane(w,x,y,z)
            w.setup(cmd="spawn", mob=task["mob"], pos=[x+6,y,z], aggro=(k=="target_flees"))
        check=lambda s,s0,ep: s["stats"].get("kills",0)>=1
    elif k == "shoot_craft_bow":
        give("string",3); give("stick",3); give("arrow",4); give("crafting_table")
        def post(w):
            x,y,z=w.state()["pos"]; task["at"]=(x,y,z)
            clear_lane(w,x,y,z)
            w.setup(cmd="spawn", mob=task["mob"], pos=[x+6,y,z])
        check=lambda s,s0,ep: s["stats"].get("kills",0)>=1
    elif k == "shoot_craft_arrows":
        give("bow"); give("flint"); give("stick"); give("feather"); give("crafting_table")
        def post(w):
            x,y,z=w.state()["pos"]; task["at"]=(x,y,z)
            clear_lane(w,x,y,z)
            w.setup(cmd="spawn", mob=task["mob"], pos=[x+6,y,z])
        check=lambda s,s0,ep: s["stats"].get("kills",0)>=1
    elif k == "extinguish_bucket":
        give("water_bucket"); setup.append(dict(cmd="fire", seconds=8)); check=lambda s,s0,ep:s.get("fire",0)==0 and ep.m["act_ok"]>=1
    elif k == "extinguish_water":
        def post(w):
            x,y,z=w.state()["pos"]; task["at"]=(x,y,z)
            clear_lane(w,x,y,z,x+4)
            w.setup(cmd="setblock",block="water",pos=[x+2,y,z])
        setup.append(dict(cmd="fire",seconds=8)); check=lambda s,s0,ep:s.get("fire",0)==0 and ep.m["act_ok"]>=1
    elif k == "water_bucket_save":
        give("water_bucket")
        def post(w):
            x,y,z=w.state()["pos"]; task["at"]=(x,y,z)
            w.setup(cmd="fill", **{"from":[x,y+2,z],"to":[x,y+2,z],"block":"stone"})
            w.setup(cmd="fill", **{"from":[x,y+3,z],"to":[x,y+11,z],"block":"air"})
            w.setup(cmd="tp",pos=[x,y+12,z])
        check=lambda s,s0,ep:s["inv"].get("bucket",0)>=1 and ep.m["act_ok"]>=1
    elif k == "shield":
        give("shield"); setup.append(dict(cmd="peaceful",on=False)); setup.append(dict(cmd="hp",v=20))
        def post(w):
            x,y,z=w.state()["pos"]; task["at"]=(x,y,z)
            w.setup(cmd="spawn",mob="skeleton",pos=[x,y,z-8],aggro=True)
        check=lambda s,s0,ep:s["hp"]>=s0["hp"]-2 and ep.m["act_ok"]>=1
    elif k in ("bucket_fill", "bucket_cycle", "lava_scoop"):
        give("bucket")
        liquid="lava" if k=="lava_scoop" else "water"
        def post(w):
            x,y,z=w.state()["pos"]; task["at"]=(x,y,z)
            clear_lane(w,x,y,z,x+4)
            w.setup(cmd="setblock",block=liquid,pos=[x+2,y-1,z])
            if k=="bucket_cycle":
                w.setup(cmd="setblock",block="stone",pos=[x+2,y-1,z+1])
                w.setup(cmd="setblock",block="lava",pos=[x+3,y,z+1])
            elif k=="bucket_fill": w.setup(cmd="setblock",block="lava",pos=[x+3,y,z])
        out="lava_bucket" if k=="lava_scoop" else "water_bucket"
        check=lambda s,s0,ep:s["inv"].get("bucket",0)>=1 if k=="bucket_cycle" else s["inv"].get(out,0)>=1
    elif k == "bucket_pour":
        give("water_bucket")
        def post(w):
            x,y,z=w.state()["pos"]; task["at"]=(x,y,z)
            clear_lane(w,x,y,z,x+4)
            w.setup(cmd="setblock",block="stone",pos=[x+2,y-1,z])
            w.setup(cmd="setblock",block="lava",pos=[x+3,y,z])
        check=lambda s,s0,ep:s["inv"].get("bucket",0)>=1
    elif k == "ignite_fire":
        give("flint_and_steel")
        def post(w):
            x,y,z=w.state()["pos"]; task["at"]=(x,y,z)
            clear_lane(w,x,y,z,x+4)
            w.setup(cmd="setblock",block="stone",pos=[x+2,y-1,z])
        check=lambda s,s0,ep:ep.m["act_ok"]>=1
    elif k == "lava_detour":
        def post(w):
            x,y,z=w.state()["pos"]; task["at"]=(x,y,z)
            clear_lane(w,x,y,z,x+7)
            w.setup(cmd="setblock",block="lava",pos=[x+2,y,z])
        check=lambda s,s0,ep:ep.m["act_ok"]>=1 and abs(s["pos"][0]-(task["at"][0]+5))<=1
    order = None if task["auto"] else task["order"]
    prompt=[f"<chat {task['who']}> {order}"] if order else []
    return dict(name=f"life_tools_{k}_{task['seed']}",seed=task["seed"],setup=setup,post_setup=post,
                prompt=prompt,check=check,max_turns=5,max_sim_s=180,max_wall_s=60,check_at_start=False)


def life_tools_brain(w, task, rng):
    return ToolsBrain(w, task, rng)


FAMILIES = {"life_tools": (1, life_tools_sample, life_tools_scenario, life_tools_brain)}
