"""Crop work and foraging episodes with observations, plans and measured replies."""
import random

from families import NAMES, Script, pick, rand_time
from life import HOES, SEEDS, _flat


WEIGHTS = {
    "till_plant": 3, "harvest": 3, "harvest_bread": 2, "bonemeal": 2,
    "cane": 2, "plant_no_hoe": 2, "no_water": 1, "expand_field": 2,
    "replant_only": 2, "hungry_bread": 2, "partial_harvest": 1,
    "immature_crop": 2, "pumpkin_melon": 1, "berries": 1,
    "mushrooms": 1, "seedless": 1,
}
PLANTING = {"till_plant", "plant_no_hoe", "no_water", "expand_field"}
BREAD = {"harvest_bread", "hungry_bread"}
RIPEN = {"bonemeal", "immature_crop"}
FORAGE = {
    "pumpkin_melon": ("pumpkin", "melon"),
    "berries": ("sweet_berry_bush",),
    "mushrooms": ("brown_mushroom", "red_mushroom"),
    "seedless": ("tall_grass",),
}
# Display names and corresponding inventory gains.
FORAGE_NAMES = {
    "pumpkin": ("la citrouille", "pumpkin", "citrouille"),
    "melon": ("la pasteque", "melon_slice", "tranche de pasteque"),
    "sweet_berry_bush": ("le buisson de baies", "sweet_berries", "baie"),
    "brown_mushroom": ("le champignon brun", "brown_mushroom", "champignon brun"),
    "red_mushroom": ("le champignon rouge", "red_mushroom", "champignon rouge"),
    "tall_grass": ("la touffe d herbe haute", "wheat_seeds", "graine de ble"),
}
CROP_NAMES = {
    "wheat": ("ble", "graines de ble", "de ble", 7),
    "carrots": ("carottes", "carottes", "de carottes", 7),
    "potatoes": ("pommes de terre", "pommes de terre", "de pommes de terre", 7),
    "beetroots": ("betteraves", "graines de betterave", "de betteraves", 3),
}
HOE_NAMES = dict(zip(HOES, ("houe en bois", "houe en pierre", "houe en fer")))
NUMBERS = ("zero", "un", "deux", "trois", "quatre", "cinq", "six")
DIRECTIONS = ((1, 0, "vers l est"), (-1, 0, "vers l ouest"),
              (0, 1, "vers le sud"), (0, -1, "vers le nord"))


def bank(lines):
    return tuple(line.strip() for line in lines.strip().splitlines())


ORDERS = {
    "till_plant": bank("""
        tu peux me faire un rang {of} pres de l eau stp
        plante {word} {seeds} au bord du bassin
        vsy laboure le coin et plante {crop}
        fais une petite parcelle {of} ici
        on en manque, lance une culture {of}
        sors la houe et mets ca en terre
        ce bout de terre est libre si tu veux planter {crop}
        mets moi {word} {seeds} en terre stp
        go un rang {of} a cote de la flotte
        jai de la place pour {crop} au bord du bassin
        semis {of} ici stp, la houe est deja la
        prepare un coin pour faire pousser {crop}
    """),
    "harvest": bank("""
        recolte {n} plants {of} stp
        prends {n} plants murs et resseme apres
        vsy prends un peu {of} dans le champ
        tu peux ramasser ce qui est mur par ici
        jai besoin {of}, le champ est pret
        moissonne {n} plants et remets de quoi faire pousser
        go un tour de recolte au champ
        ramene moi {crop} si c est pret
        pioche dans les plants murs, le reste attendra
        le champ donne deja, ramasse de quoi remplir les poches
        cueille {n} plants {of} et replante derriere
        on a enfin du mur, fais une recolte stp
    """),
    "harvest_bread": bank("""
        recolte le ble et fais {bread} stp
        tu peux nous faire du pain avec le ble du champ
        need bread, le ble est pret a couper
        prends le ble mur puis passe a la table
        fais une fournee avec ce qui pousse la
        vsy moissonne un peu et fais du pain
        il nous faut {bread}, le champ devrait suffire
        jai plus de pain, prends du ble au champ stp
        du ble frais en pain ca nous irait bien
        go ble puis pain, on va bientot repartir
        sors nous du pain avec cette recolte
        {bread} pour la route stp, prends le ble ici
    """),
    "hungry_bread": bank("""
        fais du pain avec le ble et mange, ta faim est basse
        t as presque plus de faim, moissonne et mange du pain
        vsy prends du ble et fais toi du pain a manger
        recolte le ble puis mange un des pains que tu fais
        go champ puis pain, faut que tu manges
        fais toi une fournee et prends de quoi remonter ta faim
        mange du pain stp, y a du ble mur pour en faire
        avant de repartir, recolte de quoi te faire du pain a manger
        ta barre est vide ou presque, ble puis pain puis tu manges
        fais {bread} avec la recolte et mange en un
        t attends quoi pour te faire du pain avec le champ et manger
        pause bouffe, prends le ble et mange le pain que tu fais
    """),
    "bonemeal": bank("""
        mets de la poudre d os sur le plant puis recolte
        donne un coup de pouce a {crop} avec la poudre d os
        poudre d os sur ce plant et ramasse des que c est mur
        tu peux faire murir ce plant avec la poudre d os stp
        vsy engraisse le plant et cueille apres
        jai besoin {of}, on a de la poudre d os pour accelerer
        booste ce plant avec la poudre d os puis prends la recolte
        un peu de poudre d os et on pourra recolter
        go poudre d os sur le plant, recolte quand c est pret
        le plant est presque pret, aide le a finir avec la poudre
        stp fais le murir a la poudre avant de ramasser
        utilise la poudre d os pour debloquer la recolte de ce plant
    """),
    "cane": bank("""
        plante la canne a sucre au bord de l eau
        mets {word} cannes a sucre sur les cases de sable
        fais nous un coin pour faire pousser la canne
        sugar cane by the water please
        pose la canne contre l eau stp
        on va avoir besoin de sucre, plante de la canne
        t as du sable juste a cote du bassin, plante la canne la
        go canne a sucre au bord de la flotte
        mets les tiges en terre pres de l eau
        plante {word} tiges de canne au bord du bassin
        lance une mini ferme de canne a sucre ici
        garde la canne au ras de l eau quand tu la plantes
    """),
    "plant_no_hoe": bank("""
        fabrique une houe en bois et plante {crop} stp
        ya pas de houe, fais en une puis plante ici
        avec ces planches et ces batons tu peux faire une houe et semer
        craft une houe vite fait et mets {word} {seeds} en terre
        monte la houe en bois avant de faire le rang
        go houe en bois puis semis {of}
        on a de quoi bricoler la houe, lance la parcelle apres
        prends les planches pour te faire une houe puis plante
        att il manque la houe, fais la avant les semis
        tu peux te faire une houe et lancer {crop} au bord de l eau
        seance bricolage puis jardin, faut la houe pour semer
        fais toi l outil en bois et mets {crop} en terre
    """),
    "no_water": bank("""
        remplis le seau puis arrose le rang avant de planter
        va chercher de l eau au bassin avant de planter {crop}
        le champ est sec, rapporte une source et seme apres
        seau vide dans tes affaires, remplis le pour irriguer ici
        faut mettre de l eau a cote du rang puis planter
        stp deplace l eau du bassin vers le champ avant les semis
        prends de la flotte au seau et lance {crop} juste a cote
        on a la terre mais pas l eau, regle ca avant de semer
        remplis le seau a la source, vide le pres du rang puis plante
        go irriguer le coin et planter {word} {seeds}
        ramene l eau au champ avant de sortir les semences
        le seau est vide, fais un aller retour avant les semis
    """),
    "expand_field": bank("""
        rajoute un rang {of} a cote du champ
        plante {word} {seeds} de plus a cote du rang deja fait
        agrandis le champ, on va en manquer au prochain repas
        add a new row beside the old one please
        tu peux allonger la ferme avec {crop} au bord de l eau
        le champ est rikiki, fais lui un rang en plus
        laisse les anciens plants et plante {crop} a cote
        go une rangee en plus au bassin
        y a de la place a cote des plants, mets y {crop}
        fais une extension avec {word} {seeds} stp
        garde l ancien rang, ajoute de quoi recolter plus tard
        on va etre juste en reserves, plante un nouveau rang
    """),
    "replant_only": bank("""
        recolte {n} plants puis replante les cases stp
        garde la ferme en route, ramasse et resemme derriere
        reprends {crop} et relance les semis dans les trous
        prends le mur et remets un plant partout ou tu passes
        on aura encore besoin {of}, replante en recoltant
        harvest and replant please
        fais tourner le champ, ramasse puis resseme
        prendrais bien {crop} mais garde le champ plante stp
        vsy recolte et remets direct quelque chose en terre
        recolte {n} plants {of} et remets les dans le rang
        passe au champ stp, que ca repousse apres ton passage
        tu peux prendre du mur si tu fais repartir les plants derriere
    """),
    "partial_harvest": bank("""
        coupe juste {n} plants {of} et laisse le reste
        recolte {n} plants murs, garde les autres pour plus tard
        juste {n} plants stp, on va pas vider le rang
        fais une mini recolte de {n} plants et laisse le reste
        prends {n} plants au champ, il en faut encore demain
        vsy prends {n} plants {of}, les autres restent en terre
        touche a {n} plants seulement, jai besoin du reste apres
        {n} plants ca me suffit, laisse le reste tranquille
        tu peux cueillir {n} plants {of} et garder le reste sur pied
        go {n} plants, le reste on verra apres
        garde le gros du champ, ramasse {n} plants
        il me faut juste la recolte de {n} plants, laisse les autres
    """),
    "immature_crop": bank("""
        attends que le plant murisse et recolte apres
        ne cueille pas tout de suite, laisse le plant finir
        laisse pousser et ramasse quand c est mur stp
        le plant est encore jeune, patiente avant de le prendre
        tu peux le recolter quand il aura fini de grandir
        let it grow first, then harvest it
        pas touche tant qu il est pas mur, apres tu peux cueillir
        laisse lui le temps, on a pas besoin de poudre
        attends un peu puis regarde si tu peux le ramasser
        le plant est encore vert, prends le quand ca change
        fais la recolte quand le plant sera pret, on est pas presses
        laisse ce plant murir tout seul avant de cueillir
    """),
    "pumpkin_melon": bank("""
        ramasse {target} stp
        casse {target} pres de toi
        vsy prends {target} pour la reserve
        tu peux prendre {target} du coin
        recolte {target} ici en passant
        on garde {target} pour plus tard, ramasse
        go chercher {target} devant le champ
        juste {target} stp, le reste peut attendre
        jai besoin du fruit, prends {target}
        recup {target} pendant qu on est la
        prends {target} avant de partir
        je prendrais bien ce qui tombe de {target}
    """),
    "berries": bank("""
        ramasse les baies stp
        casse le buisson et prends les fruits
        vsy prends les fruits rouges d ici
        on a trouve des baies, tu les ramasses
        un peu de baies pour la route ca serait bien
        recup les fruits sur le buisson la
        tu peux vider ce buisson stp
        go baies, on s en servira en chemin
        casse ce plant de baies avant qu on parte
        prends ce que donne le buisson
        get those berries please
        il nous faudrait un peu a grignoter, prends les baies
    """),
    "mushrooms": bank("""
        ramasse {target} stp
        tu peux prendre {target} qui pousse ici
        vsy recup {target} pour la reserve
        casse {target} par terre
        prends juste {target} et on repart
        jai envie de faire de la soupe, ramasse {target}
        go chercher {target}, il est juste a cote
        avant de bouger tu me prends {target}
        prends {target} en passant stp
        le champi la, tu peux le ramasser
        on garde {target} pour cuisiner plus tard
        cueille {target} et laisse les alentours tranquilles
    """),
    "seedless": bank("""
        jai plus de graines, tente cette touffe d herbe
        casse l herbe haute et regarde si y a des graines
        cherche de quoi semer dans l herbe juste la
        stp essaie de trouver des graines dans cette touffe
        pas de ble a resemer, tente l herbe haute
        vsy casse cette herbe et vois ce qui tombe
        on va avoir besoin de semences, regarde dans l herbe
        try that tall grass for seeds
        go casser la touffe, avec un peu de bol y a une graine
        tu peux tenter l herbe haute pour les semis
        plus de graines, essaye avec l herbe par terre
        regarde si la touffe donne de quoi planter du ble
    """),
}

THOUGHTS = {
    "hoe": bank("""
        pas de houe, jai {planks} planches et {sticks} batons pour en faire une
        avec {planks} planches et {sticks} batons je peux bricoler la houe
        il me manque la houe, les {planks} planches vont servir
        je prends les {sticks} batons pour le manche de la houe
        autant monter une houe en bois pour ces {total} cases
        jai la table et {planks} planches, je commence par la houe
        les {seeds} attendront le temps de fabriquer la houe
        avant les {total} semis il me faut une houe en bois
    """),
    "fill": bank("""
        jai {stock} seau vide, je le remplis au bassin
        d abord je prends l eau avec le seau vide
        il faut un seau plein pour arroser ces {total} cases
        la terre est seche ici, je vais remplir le seau
        je prends l eau du bassin avant de planter {crop}
        le seau est vide, il va servir a ramener l eau du bassin
        le rang {of} a besoin d eau, je passe au bassin
        je peux prendre une source au bassin pour les {total} semis
    """),
    "pour": bank("""
        je vide le seau plein dans le trou a cote du rang
        maintenant que jai l eau je la pose pres des {total} cases
        le seau est plein, le trou au bord du champ est libre
        je mets la source au milieu du rang {of}
        jai mon eau, je la verse la ou elle atteindra les {total} cases
        je ramene la source ici, juste au bord des semis
        le trou est pret pour l eau du seau
        une source ici et le rang {of} aura de l eau a cote
    """),
    "till": bank("""
        je passe la {hoe} sur {n} cases {plot}
        {n} cases a retourner pour ce rang {of}
        la {hoe} va servir, je prepare {n} cases
        je commence par retourner la terre {plot}, {n} cases
        encore {n} cases de terre a labourer pour {crop}
        le bout {plot} est libre, je laboure sur {n} cases
        je sors ma {hoe} pour preparer les semis {of}
        je laisse le bord du bassin libre et je laboure {n} cases
    """),
    "plant": bank("""
        la terre est prete, je mets {n} {seeds} en terre
        jai {stock} {seeds}, j en mets {n} dans ce rang
        je plante {n} {seeds} {plot}
        la houe a fait son taf, place aux {n} semis {of}
        les {n} cases labourees peuvent recevoir {crop}
        je prends {n} sur mes {stock} {seeds} pour ce bout de rang
        {n} semis {of} dans les cases que je viens de preparer
        je peux mettre {n} {seeds} sur la terre retournee
    """),
    "harvest": bank("""
        je prends {n} plants murs {of} et je replante
        le champ est pret, je fais {n} plants puis je resseme
        je peux recolter {n} plants {of} sur ce rang
        je prends {n} plants {of}, de quoi ressemer juste apres
        je recolte {n} plants {of} maintenant que le rang est mur
        je passe sur {n} plants murs et je remets de quoi repousser
        je commence par les {n} plants murs les plus proches
        je prends {n} plants et je relance les semis {of}
        les plants {of} sont prets, je resseme apres la cueillette
        je ramasse sur {n} cases, elles vont toutes repartir
    """),
    "replant": bank("""
        {n} plants a cueillir, je resseme dans chaque trou
        je veux garder le rang {of}, je replante en passant
        je cueille sur {n} cases et je les remets en culture
        les semis repartent sur les {n} cases de la recolte
        je remets un plant {of} chaque fois que j en prends un
        je fais {n} plants murs en gardant le rang en production
        je laisse pousser de nouveau apres ces {n} plants
        le rang ne doit pas rester vide apres la recolte {of}
        {n} plants a prendre et autant a remettre en terre
        je ramasse {crop} et je relance la pousse sur ces {n} cases
    """),
    "partial": bank("""
        je prends juste {n} plants {of}, le reste reste en terre
        {n} plants et je m arrete, y en aura encore pour apres
        je laisse {left} plants sur pied en prenant les {n} plus proches
        petite recolte de {n} plants {of}, inutile de prendre les autres
        le reste du rang peut attendre, je cueille sur {n} cases
        je coupe {n} plants, les {left} autres restent pour plus tard
        je limite la recolte {of} a {n} plants
        de quoi depanner avec {n} plants et il en reste {left}
        je prends ma part, {n} plants sur le rang {of}
        ces {n} plants suffisent, les {left} autres peuvent attendre
    """),
    "bread_harvest": bank("""
        {n} plants de ble murs pour la prochaine fournee
        je moissonne {n} plants de ble avant de passer a la table
        le ble pour le pain est la, je prends {n} plants
        de quoi lancer les pains en cueillant {n} plants de ble
        je prends le ble sur {n} cases et je resseme derriere
        d abord les {n} plants murs, ensuite le pain
        je laisse repartir le ble apres avoir recolte ces {n} plants
        la fournee commence avec {n} plants de ble au champ
    """),
    "hungry_harvest": bank("""
        jai {food} de faim, je prends {n} plants de ble pour manger
        vite du ble, avec {food} de faim je ferais bien du pain
        a {food} de faim je vais chercher de quoi faire du pain
        je moissonne {n} plants, jai besoin d un repas
        faut manger, le ble est mur et jen prends sur {n} cases
        il me reste {food} de faim, le champ est pret pour du pain
        {n} plants de ble devraient m aider a remonter ma faim
        jai {food} de faim, autant faire du pain avec le ble mur
    """),
    "table": bank("""
        je pose la table pour faire {bread}
        la table est dans mon sac, je la mets a cote du champ
        je sors la table pour la fournee de {bread}
        il me faut la table pour assembler le ble
        la table va me servir pour ce pain
        je prepare la table pour la fournee
        je pose la table ici, le ble sera a portee
        jai de quoi installer la table pour le pain
    """),
    "craft": bank("""
        jai {stock} ble, je peux faire {bread}
        avec {stock} ble je lance {bread}
        je passe a la table, {stock} ble pour {bread}
        le ble est en poche, je fais {bread}
        a la table je transforme {used} ble en {bread}
        la recolte suffit pour {bread}, je passe a la table
        {used} ble pour la fournee, ca donne {bread}
        je prends {used} sur mes {stock} ble pour {bread}
    """),
    "eat": bank("""
        jai {food} de faim, je mange un des pains
        le pain est pret, je prends une bouchee maintenant
        ma faim est a {food}, je mange du pain
        je garde {left} en poche et je mange le premier
        avec {food} de faim je prends un pain tout de suite
        la fournee est la, un pain pour remonter ma faim
        je mange un pain et je garde {left} pour plus tard
        {food} de faim, je prends un pain avant de repartir
    """),
    "fertilize": bank("""
        le plant est a {age}/{max_age}, je mets de la poudre d os
        avec {stock} poudre d os en poche je peux aider ce plant
        encore {left} stades pour le plant {of}, un coup de poudre
        le plant {of} est presque mur, je prends la poudre d os
        a {age}/{max_age} le plant a juste besoin d un petit coup de poudre
        je mets une poudre d os sur ce plant {of}
        {age}/{max_age}, je peux pousser la croissance avec la poudre d os
        je prends une des {stock} poudres d os pour finir la pousse
    """),
    "wait": bank("""
        le plant est a {age}/{max_age}, je lui laisse un peu de temps
        plus qu un stade pour {crop}, je patiente a cote
        a {age}/{max_age} il lui faut encore un moment au soleil
        je laisse le plant {of} finir sa pousse avant de le prendre
        le plant n est pas encore mur, je reviens dessus dans un moment
        j attends qu il passe de {age}/{max_age} a maturite
        l eau est la, je laisse le plant {of} pousser tranquille
        je laisse passer {minutes} avant de regarder le plant a nouveau
    """),
    "ripe": bank("""
        le plant {of} est mur, je le prends et je resseme
        la pousse est a {max_age}/{max_age}, je peux enfin recolter
        je cueille ce plant mur et je le remets en culture
        c est mur pour {crop}, je peux cueillir
        ce plant est pret, je reprends la case apres la recolte
        {max_age}/{max_age}, je prends la recolte et je replante
        je peux ramasser le plant {of} et relancer la pousse
        la maturite est bonne, je recolte sur cette case et je resseme
    """),
    "scan": bank("""
        je regarde si le plant {of} a fini de pousser
        je verifie la maturite avant de prendre la recolte
        voyons si le plant est passe a {max_age}/{max_age}
        je jette un oeil au plant avant de sortir les graines
        je regarde si la pousse a atteint son dernier stade
        un coup d oeil au plant {of} avant la recolte
        je regarde ou en est la pousse {of}
        je veux voir si le plant est enfin mur
    """),
    "cane": bank("""
        jai {stock} cannes, jen plante {n} sur le sable
        je mets {n} tiges sur les cases qui touchent l eau
        je laisse l eau en place et je plante {n} cannes sur la berge
        {n} tiges de canne tiennent sur le sable contre le bassin
        je prends {n} cannes a sucre pour les mettre au bord de l eau
        la canne peut pousser sur ce sable au ras de l eau
        je pose {n} des {stock} cannes juste contre l eau
        les {n} cases au bord de la source sont bonnes pour la canne
        je mets {n} tiges dans le sable en suivant la berge
        jai de la canne pour les {n} cases juste contre le bassin
    """),
    "pumpkin_melon": bank("""
        je vois {target} a {span}, je la casse
        je prends {target} {direction}, tout pres
        {target} est tout pres, je la ramasse au passage
        a {span} jai {target} pour la reserve
        je peux casser {target} sans toucher aux autres blocs
        je prends ce qui tombe quand je casse {target}
        je vais chercher {target} a {span}
        {target} est a portee, je la casse maintenant
        je casse {target} qui est a {span} de moi
        le fruit est juste a cote, je ramasse {target}
    """),
    "berries": bank("""
        le buisson est a {span}, je prends ses baies
        je casse le buisson pour ramasser les fruits
        le buisson est juste la {direction}, je peux prendre les baies
        a {span} jai de quoi ramasser des baies
        je vais voir combien ce buisson me donne
        je prends les baies sur le buisson a {span}
        je prends de quoi grignoter sur ce buisson
        le buisson est a portee, je le casse pour les baies
        je peux ramasser des baies sur ce buisson tout proche
        je prends les fruits de ce buisson, y a pas loin a faire
    """),
    "mushrooms": bank("""
        je vois {target} a {span}, je le prends
        {target} est juste la {direction}, je le ramasse
        je cueille {target} sur le sol devant moi
        a {span} jai {target} pour la reserve
        je prends {target} en laissant les alentours tranquilles
        le sol est libre autour, je prends {target}
        je vais chercher {target}, il est a {span}
        {target} est a portee, je le casse et je le ramasse
        je peux prendre {target}, ca fera du stock pour la soupe
        le champignon est juste a {span}, je le cueille
    """),
    "seedless": bank("""
        jai {stock} graines de ble, je tente la touffe a {span}
        je suis a court de graines, cette herbe peut en donner
        je casse l herbe haute et je vois si une graine tombe
        a {span} la touffe vaut le coup pour les graines
        jai rien pour semer, je regarde dans l herbe haute
        je peux tenter cette touffe avant de chercher plus loin
        pas une graine en poche, je casse l herbe {direction}
        avec un peu de bol la touffe a {span} donne une graine
        jai rien a semer, je tente l herbe a {span}
        je vais voir si cette touffe me donne de quoi planter du ble
    """),
}

KIND_THOUGHTS = {
    "plant_no_hoe": {
        "till": bank("""
            jai la houe en bois maintenant, je laboure {n} cases
            la houe que je viens de faire va servir sur ces {n} cases
            la houe est montee, je retourne la terre pour les semis {of}
            allez on essaie la nouvelle houe sur {n} cases
            le bois a servi, jai ma houe pour preparer le rang {of}
            l outil est pret, je commence par {n} cases pres du bassin
            je sors la houe toute neuve pour preparer {n} cases
            jai de quoi retourner ces {n} cases maintenant
        """),
        "plant": bank("""
            la nouvelle houe a fait son taf, je plante {n} {seeds}
            apres le bricolage et le labour je mets {n} {seeds} en terre
            les {n} cases sont pretes, je range la houe et je plante
            jai retourne ce bout de rang, je peux semer {n} cases
            je prends {n} {seeds} pour les cases que ma houe a ouvertes
            jai encore {stock} {seeds}, je peux en planter {n} ici
            le sol est laboure, je prends {n} sur mes {stock} {seeds}
            jai la terre prete pour lancer {n} semis {of} maintenant
        """),
    },
    "no_water": {
        "till": bank("""
            la source est en place, je laboure {n} cases a cote
            je laisse la source dans son trou et je prepare {n} cases
            avec l eau ici je peux sortir la {hoe} pour le rang {of}
            le seau est vide, place a la {hoe} sur {n} cases
            jai amene l eau, je retourne la terre pour {n} semis
            je passe la {hoe} sur {n} cases a cote de la nouvelle source
            je garde les {n} cases pres de l eau que je viens de verser
            la source est au milieu du rang, je laboure sur {n} cases
        """),
        "plant": bank("""
            avec l eau en place et la terre prete je plante {n} {seeds}
            je mets {n} {seeds} a cote de la source que jai ramenee
            jai {stock} {seeds}, jen prends {n} pour le rang irrigue
            {n} semis {of} sur le rang qui a son eau maintenant
            la source est la, je mets les {n} semis dans la terre labouree
            jardin arrose, je sors {n} {seeds} pour ce bout de rang
            je prends {n} sur mes {stock} {seeds} et je plante pres de la source
            le coin a de l eau et {n} cases pretes pour les semis
        """),
    },
    "expand_field": {
        "till": bank("""
            je laboure {n} nouvelles cases sans toucher au rang en place
            la rangee a cote est deja plantee, la {hoe} passe ici
            jai {n} cases libres a preparer dans le nouveau rang
            le premier rang reste comme il est, je retourne la terre a cote
            je prends la {hoe} pour ajouter {n} cases aux semis {of}
            je laisse la source entre les rangs et je laboure {n} cases
            a cote des vieux plants je prepare {n} cases pour les suivants
            le champ a de la place, je retourne {n} cases de plus
        """),
        "plant": bank("""
            {n} semis {of} a cote du premier rang
            je mets {n} {seeds} dans la nouvelle rangee
            jai {stock} {seeds}, jen utilise {n} pour agrandir le champ
            le vieux rang est toujours la, je plante {n} cases juste a cote
            les {n} cases de plus sont pretes, je peux planter
            je prends {n} {seeds} pour les cases que je viens d ajouter
            je prolonge le champ avec {n} semis {of} sur la terre fraiche
            jai de quoi planter les {n} cases du nouveau rang
        """),
    },
    "hungry_bread": {
        "table": bank("""
            jai {food} de faim, je pose la table pour faire {bread}
            le ble est la, faut juste sortir la table pour mon repas
            je pose la table tout de suite, jai besoin de manger
            la table est dans le sac, je la pose pour faire les pains
            a {food} de faim je traine pas, je sors la table
            je pose la table ici, je pourrai manger apres la fournee
            la table d abord et j aurai de quoi manger
            jai le ble sur moi, je pose la table pour faire {bread}
        """),
        "craft": bank("""
            jai {food} de faim et {stock} ble, je fais {bread}
            avec {used} ble j aurai {bread} et je pourrai manger
            je fais mes pains maintenant, la faim est a {food}
            {stock} ble en poche, je fais {bread} pour pouvoir manger
            je lance {bread} a la table, jen mangerai un de suite
            jai de quoi faire {bread}, jen garde un pour ma faim
            il me faut {used} ble pour {bread}, jai de quoi faire le repas
            a {food} de faim je passe tout de suite du ble au pain
        """),
    },
}

SAYS = {
    "till_plant": bank("""
        jai plante {planted} {seeds} au bord du bassin
        le rang {of} est plante sur {planted} cases
        ca pousse sur {planted} cases maintenant, jai mis {crop}
        {planted} semis {of} le long de l eau, c est bon
        jai mis les {planted} {seeds} en terre
        la parcelle {of} est lancee, {planted} semis
        {planted} cases de {crop} plantees juste a cote de l eau
        le long du bassin t as {planted} nouveaux semis {of}
    """),
    "plant_no_hoe": bank("""
        jai fait la houe en bois et plante {planted} {seeds}
        la houe est dans le sac, le rang {of} compte {planted} semis
        la houe a servi sur {planted} cases, elles sont toutes plantees
        bricolage termine, jai mis {planted} {seeds} en terre
        {planted} semis {of} avec la houe que je viens de faire
        jme suis fait la houe et le rang {of} est lance sur {planted} cases
        jai garde la houe en bois, y a {planted} semis {of} en terre
        l outil en bois est fait, {planted} cases plantees au bord de l eau
    """),
    "no_water": bank("""
        jai amene l eau au rang et plante {planted} {seeds}
        la source est a cote des {planted} semis {of}
        jai vide le seau pres du champ, {planted} cases sont plantees
        t as l eau et {planted} nouveaux semis sur le rang
        seau vide de nouveau, son eau est au pied des {planted} semis
        jai deplace l eau et mis {planted} {seeds} en terre
        le rang a sa source et {planted} semis {of} juste a cote
        jai plante {planted} cases {of} le long de la nouvelle source
    """),
    "expand_field": bank("""
        jai ajoute {planted} semis {of} a cote du premier rang
        ton ancien rang est intact, {planted} semis de plus a cote
        la ferme a {planted} cases de plus avec des semis {of}
        jai plante {planted} {seeds} dans le nouveau rang
        le nouveau rang {of} est en place sur {planted} cases
        {planted} cases en plus du cote du bassin, le vieux rang reste
        jai etendu la parcelle {of} de {planted} cases
        t as {planted} nouveaux semis {of} a cote des anciens
    """),
    "harvest": bank("""
        jai ramasse {gain}, le rang peut repousser
        je ramene {gain} du champ
        {gain} en poche, jai replante sur {cut} cases
        le tour au champ a donne {gain}
        {cut} plants recoltes et replantes, ca donne {gain}
        jai pris {gain} en remettant les plants derriere
        jai {gain} de plus, les {cut} cases sont replantees
        ca nous fait {gain} de la recolte
    """),
    "replant_only": bank("""
        les {cut} cases sont ressemees, jai {gain} de plus
        jai ramasse {gain} et remis un plant dans chaque trou
        les {cut} plants repartent, jai garde {gain} de la recolte
        jai replante au fur et a mesure, bilan {gain}
        t as toujours ton rang, et moi jai {gain} en plus
        jai remis en terre les {cut} cases et ramene {gain}
        {gain} recoltes, aucune des cases cueillies reste vide
        le champ repousse deja sur les {cut} cases, ca donne {gain}
    """),
    "partial_harvest": bank("""
        je me suis arrete a {cut} plants, jai ramene {gain}
        jai pris {gain} et laisse {left} plants en terre
        juste {cut} plants touches, ca nous fait {gain}
        reste {left} plants pour plus tard, jai {gain} sur moi
        jai pris ma part sur {cut} cases, le reste est la
        petit tour de {cut} plants, {gain} dans le sac
        jai ramasse {gain} sur les {cut} plants demandes
        jai laisse {left} plants sur pied, bilan {gain}
    """),
    "harvest_bread": bank("""
        jai fait {made} avec le ble du champ
        la fournee de {made} est dans mon sac
        le champ a donne {gain} et jen ai tire {made}
        t as {made} de plus pour la route
        jai moissonne sur {cut} cases, ca nous donne {made}
        {made} faits avec la recolte de {gain}
        jai {made} sur moi, le rang de ble est replante
        avec le ble de ces {cut} plants jai pu faire {made}
    """),
    "hungry_bread": bank("""
        jai fait {made}, jen ai mange un et il reste {remaining}
        il reste {remaining}, jai mange le premier
        la recolte a donne {made}, jai mange et ma faim est a {food}
        jai encore {remaining} avec moi apres en avoir mange un
        jai mange un des pains, maintenant jai {food} de faim
        {made} avec le ble du champ, un mange et {remaining} en poche
        pause bouffe faite, il reste {remaining} de la fournee
        jai remonte ma faim a {food}, et jai {remaining} pour apres
    """),
    "bonemeal": bank("""
        une poudre d os et jai pu ramasser {gain}
        jai fait murir le plant, il a donne {gain}
        la poudre a suffi, jai recolte {gain} et replante
        {gain} de plus apres avoir aide le plant a murir
        jai utilise une poudre et le plant a donne {gain}
        le plant a muri grace a la poudre, jai {gain} en poche
        jai repris {gain} sur le plant que jai engraisse
        jai ramasse {gain}, le plant repart sur la meme case
    """),
    "immature_crop": bank("""
        le plant a fini de murir, jai ramasse {gain}
        jai attendu avant de prendre {gain}
        jai laisse pousser tranquillement, ca a donne {gain}
        le plant etait mur quand je lai pris, jai {gain}
        apres l attente jai pu recolter {gain} et ressemer
        pas eu besoin de poudre, le plant a donne {gain}
        jai laisse le dernier stade passer et ramasse {gain}
        la pousse a fini au soleil, je ramene {gain}
    """),
    "cane": bank("""
        jai plante {canes} sur la berge
        t as {canes} qui poussent au bord de l eau
        le sable autour de l eau porte {canes} maintenant
        {canes} plantees la ou le sable touche l eau
        jai mis {canes} a cote de la source
        le coin a sucre est lance avec {canes}
        jai pose {canes} contre la flotte
        ca fait {canes} en terre au bord du bassin
    """),
    "pumpkin_melon": bank("""
        jai casse {target} et ramasse {gain}
        de ce fruit je ramene {gain}
        {gain} dans le sac, jai pris juste {target}
        jai {gain} pour la reserve apres l avoir cassee
        {target} a donne {gain}
        jai ramasse {gain} la ou etait {target}
        jai tout ramasse pour ce fruit, ca fait {gain}
        jte ramene {gain} de ce fruit
    """),
    "berries": bank("""
        le buisson a donne {gain}
        jai ramasse {gain} pour la route
        tiens, jai {gain} de plus en poche
        jai casse le buisson et recupere {gain}
        jai trouve {gain} sur le buisson d ici
        ca nous fait {gain} a grignoter
        je repars avec {gain} du buisson
        compte {gain} de plus pour le trajet
    """),
    "mushrooms": bank("""
        jai ramasse {gain}
        jai {gain} pour la reserve
        je ramene {gain} pour la soupe
        cueilli sur place, ca fait {gain} en poche
        {gain} ramasse, on peut repartir
        jai mis {gain} de cote
        jai recupere {gain} et laisse les alentours tranquilles
        ajoute {gain} au stock pour la cuisine
    """),
    "seedless": bank("""
        jai casse la touffe, resultat {gain}
        cote semis ca donne {gain} avec cette herbe
        avec la touffe de la jai recupere {gain}
        je reviens de l herbe haute avec {gain}
        cette touffe a donne {gain} pour le ble
        bilan de la touffe, {gain}
        jai tente l herbe, jai trouve {gain}
        la touffe est cassee, jai {gain} de plus
    """),
}
NO_SEEDS = bank("""
    jai casse la touffe, aucune graine de ble cette fois
    rien a semer, la touffe a rien donne
    jai tente l herbe haute, zero graine dans le sac
    pas de bol, cette touffe avait pas de graines de ble
    toujours a sec de graines, rien dans cette herbe
    jai casse l herbe mais jai rien trouve pour le ble
    la touffe est cassee, je reste sans graines
    cette herbe donne rien, faudra tenter une autre touffe
""")


def amount(n, singular, plural=None):
    return f"{n} {singular if n == 1 else plural or singular + 's'}"


def pos(p):
    return "(" + ",".join(map(str, p)) + ")"


def seq(actions):
    return actions[0] if len(actions) == 1 else "seq[" + "; ".join(actions) + "]"


def life_farm_sample(rng, seed):
    kind = rng.choices(list(WEIGHTS), list(WEIGHTS.values()))[0]
    crop = SEEDS[0] if kind in BREAD else pick(rng, SEEDS)
    n = rng.randint(2, 5)
    task = dict(family="life_farm", kind=kind, seed=seed, who=pick(rng, NAMES),
                auto=rng.random() < .2, crop=crop, hoe=pick(rng, HOES), n=n)
    if kind == "partial_harvest":
        task["n"] = rng.randint(1, 3)
    elif kind in RIPEN:
        task["n"] = 1
    elif kind in BREAD:
        task["bread"] = rng.randint(2 if kind == "hungry_bread" else 1, 2)
        task["n"] = 3 * task["bread"] + rng.randrange(3)
    elif kind == "cane":
        task["n"] = rng.randint(2, 4)
    elif kind in FORAGE:
        task["block"] = pick(rng, FORAGE[kind])
        task["n"] = 1
    return task


def life_farm_scenario(task):
    kind, n = task["kind"], task["n"]
    seed, crop, _, _ = task["crop"]
    fr, seeds, of, max_age = CROP_NAMES[crop]
    rng = random.Random(task["seed"] + 77)
    dx, dz, direction = pick(rng, DIRECTIONS)
    setup = [dict(cmd="time", t=rand_time(rng, False)), dict(cmd="peaceful", on=True),
             dict(cmd="spawning", on=False)]
    layout = {}

    def give(item, count=1):
        setup.append(dict(cmd="give", item=item, n=count))

    if kind in PLANTING:
        give(seed, n + rng.randrange(7))
        if kind == "plant_no_hoe":
            task["hoe"] = "wooden_hoe"
            give("oak_planks", rng.randint(2, 5))
            give("stick", rng.randint(2, 5))
            give("crafting_table")
        else:
            give(task["hoe"])
        if kind == "no_water":
            give("bucket")
    elif kind in BREAD:
        give("crafting_table")
        setup.append(dict(cmd="food", v=rng.randint(2, 6) if kind == "hungry_bread" else rng.randint(9, 18)))
    elif kind == "bonemeal":
        give("bone_meal", rng.randint(1, 8))
    elif kind == "cane":
        give("sugar_cane", n + rng.randrange(4))

    ready = n if kind in BREAD else n + rng.randint(1, 3)
    if kind in RIPEN:
        ready = 1
    age = max_age - (rng.randint(1, 2) if kind == "bonemeal" else 1)
    if kind in ("immature_crop", "cane") or kind in FORAGE:
        reach = rng.randint(1, 3)
    else:
        reach = 2
    water_time = rng.choice((105, 110, 115))
    layout.update(age=age, ready=ready, direction=direction, distance=reach, wait=water_time)

    def post_setup(w):
        x, y, z = w.state()["pos"]

        def tile(along, across=0, dy=-1):
            return x + dx * along - dz * across, y + dy, z + dz * along + dx * across

        def set_at(block, p, **kwargs):
            w.setup(cmd="setblock", block=block, pos=p, **kwargs)

        if kind in FORAGE:
            _flat(w, x - 3, y, z - 3, x + 3, z + 3)
            layout["target"] = tile(reach, dy=0)
            set_at(task["block"], layout["target"])
            return

        far = reach + max(n, ready) + 1
        corners = [tile(a, b) for a in (-3, far) for b in (-2, 2)]
        _flat(w, min(p[0] for p in corners), y, min(p[2] for p in corners),
              max(p[0] for p in corners), max(p[2] for p in corners),
              top="sand" if kind == "cane" else "grass_block")
        middle = reach + (n - 1) // 2
        layout["water"] = tile(middle, 1)
        layout["beds"] = [tile(reach + i) for i in range(n)]
        if kind == "cane":
            for i in range(n):
                set_at("water", tile(reach + i, 1))
        elif kind == "no_water":
            layout["source"] = tile(-3, -1)
            set_at("water", layout["source"])
            set_at("air", layout["water"])
        else:
            set_at("water", layout["water"])

        if kind == "expand_field":
            for i in range(n):
                set_at("farmland", tile(reach + i, 2))
                set_at(crop, tile(reach + i, 2, 0), age=max_age)
        elif kind not in PLANTING and kind != "cane":
            for i in range(ready):
                set_at("farmland", tile(reach + i))
                set_at(crop, tile(reach + i, dy=0), age=age if kind in RIPEN else max_age)
            layout["target"] = tile(reach, dy=0)
            if kind == "immature_crop":
                # A trunk above the cleared plot can still block natural growth.
                px, py, pz = layout["target"]
                w.setup(cmd="fill", block="air", **{"from": [px, py + 1, pz], "to": [px, 191, pz]})

    context = dict(crop=fr, of=of, seeds=seeds, n=n, word=NUMBERS[n] if n < len(NUMBERS) else n,
                   bread=amount(task.get("bread", 0), "pain"))
    if kind in FORAGE:
        context["target"] = FORAGE_NAMES[task["block"]][0]
    task["order"] = "" if task["auto"] else pick(rng, ORDERS[kind]).format(**context)

    stages = []
    if kind in PLANTING:
        if kind == "plant_no_hoe":
            stages.append(("hoe", n))
        elif kind == "no_water":
            stages.extend((("fill", n), ("pour", n)))
        # A long row can be worked in two sections, without walking back and forth along it.
        if n > 2 and rng.random() < .45:
            first = n // 2
            stages.extend((("till", first), ("plant", first), ("till", n - first), ("plant", n - first)))
        else:
            stages.extend((("till", n), ("plant", n)))
    elif kind in BREAD:
        separate_table = rng.choice((True, False))
        if separate_table and kind == "harvest_bread":
            stages.append(("table", n))
        stages.append(("hungry_harvest" if kind == "hungry_bread" else "bread_harvest", n))
        if separate_table and kind == "hungry_bread":
            stages.append(("table", n))
        stages.append(("craft", task["bread"]))
        if kind == "hungry_bread":
            stages.append(("eat", 1))
    elif kind in RIPEN:
        stages.extend((("fertilize" if kind == "bonemeal" else "wait", 1), ("ripe", 1)))
    elif kind == "cane" or kind in FORAGE:
        stages.append((kind, n))
    else:
        stage = {"replant_only": "replant", "partial_harvest": "partial"}.get(kind, "harvest")
        stages.append((stage, n))

    # The phases are also used by the evaluator, so reaching an intermediate stock
    # or completing only the preparatory turn cannot count as success.
    task["stages"] = stages
    task["layout"] = layout

    def check(s, s0, ep):
        return ep.m["act_ok"] == len(stages) and ep.m["invalid"] == 0

    return dict(name=f"life_farm_{kind}_{task['seed']}", seed=task["seed"], setup=setup,
                post_setup=post_setup, prompt=[] if task["auto"] else [f"<chat {task['who']}> {task['order']}"],
                check=check, max_turns=len(stages) + 2, max_sim_s=240, max_wall_s=60,
                check_at_start=False)


HARVEST_STAGES = {"harvest", "replant", "partial", "bread_harvest", "hungry_harvest", "ripe"}
FAILED_STAGES = {
    "hoe": "la houe", "fill": "le seau plein", "pour": "l eau au champ", "till": "le labour",
    "plant": "les semis", "table": "la pose de la table", "craft": "le pain", "eat": "le repas",
    "wait": "l attente", "fertilize": "la poudre d os", "cane": "la plantation de canne",
    "pumpkin_melon": "le fruit", "berries": "les baies", "mushrooms": "le champignon",
    "seedless": "l herbe haute",
}


class FarmBrain(Script):
    def reset(self):
        super().reset()
        self.before = {}
        self.used_thoughts = set()
        self.planted = self.cut = self.gain = self.made = 0
        self.missing = None
        self.phase = 0
        self.pending = None
        self.scanned = False

    def step(self, s, stream):
        t = self.task
        stages, layout, kind = t["stages"], t["layout"], t["kind"]
        seed, crop, drop, _ = t["crop"]
        fr, seeds, of, max_age = CROP_NAMES[crop]
        inv = s["inv"]
        food = int(s["food"])
        target, gather_item, gather_fr = FORAGE_NAMES.get(t.get("block"), ("", "", ""))
        product = {"wheat": "ble", "carrots": "carotte", "potatoes": "pomme de terre",
                   "beetroots": "betterave"}[crop]
        product_plural = {"wheat": "ble", "potatoes": "pommes de terre"}.get(crop)
        if gather_item:
            product, product_plural = gather_fr, {
                "melon": "tranches de pasteque", "brown_mushroom": "champignons bruns",
                "red_mushroom": "champignons rouges", "tall_grass": "graines de ble",
            }.get(t["block"])
        if self.pending:
            previous, count = self.pending
            self.pending = None
            result = next((l for l in reversed(stream) if l.startswith("<res>")), "")
            ok = result.startswith("<res> ok ")
            if previous in ("plant", "cane"):
                item = seed if previous == "plant" else "sugar_cane"
                self.planted += self.before.get(item, 0) - inv.get(item, 0)
            elif previous in HARVEST_STAGES or gather_item:
                item = gather_item or drop
                self.gain += inv.get(item, 0) - self.before.get(item, 0)
                if ok and previous in HARVEST_STAGES:
                    self.cut += count
            elif previous == "craft":
                self.made += inv.get("bread", 0) - self.before.get("bread", 0)
            if not ok:
                self.missing = "jai pas pu finir " + FAILED_STAGES.get(previous, "la recolte")

        if self.missing or self.phase >= len(stages):
            if t["auto"]:
                return None
            self.done = True
            if self.missing:
                done = []
                if self.planted:
                    done.append(f"{self.planted} cases plantees")
                if self.gain:
                    done.append(f"{amount(self.gain, product, product_plural)} en poche")
                if self.made:
                    done.append(f"{amount(self.made, 'pain')} faits")
                return f"<say @{t['who']}> " + (", ".join(done) + " mais " if done else "") + self.missing
            gain = amount(self.gain, product, product_plural)
            lines = NO_SEEDS if kind == "seedless" and not self.gain else SAYS[kind]
            line = pick(self.rng, lines).format(
                planted=self.planted, of=of, crop=fr, seeds=seeds, cut=self.cut, gain=gain, target=target,
                left=layout["ready"] - self.cut, made=amount(self.made, "pain"), food=food,
                remaining=amount(inv.get("bread", 0), "pain"), canes=amount(self.planted, "canne", "cannes"))
            return f"<say @{t['who']}> {line}"

        stage, n = stages[self.phase]
        values = dict(n=n, total=t["n"], crop=fr, seeds=seeds, of=of, hoe=HOE_NAMES[t["hoe"]],
                      plot="a cote de l ancien rang" if kind == "expand_field" else "pres du bassin",
                      food=food, target=target, span=amount(layout["distance"], "bloc"),
                      direction=layout["direction"],
                      age=layout["age"],
                      max_age=max_age, left=layout["ready"] - n)
        if stage == "ripe":
            if not self.scanned:
                self.scanned = True
                thought = pick(self.rng, THOUGHTS["scan"]).format(**values)
                return f"<think> {thought}\n<q> scan radius=6"
            scan = next((l for l in reversed(stream) if l.startswith("<res q")), "")
            if f"{pos(layout['target'])} age {max_age}/{max_age}" not in scan:
                if t["auto"]:
                    return None
                self.done = True
                return f"<say @{t['who']}> le plant est encore trop jeune, jai laisse la recolte en terre"
        if stage in ("till", "plant"):
            beds = layout["beds"][self.planted:self.planted + n]
            if stage == "till":
                action = seq([f"use {t['hoe']} on={pos(p)}" for p in beds]) + f" expect: ok in {8 + 3 * n}s"
            else:
                values["stock"] = inv.get(seed, 0)
                area = pos(beds[0]) if n == 1 else f"({pos(beds[0])},{pos(beds[-1])})"
                action = f"plant {seed} at={area} expect: have({seed})<=~-{n} in {6 + 3 * n}s"
        elif stage in HARVEST_STAGES:
            replant = "no" if stage == "partial" else "yes"
            action = f"harvest {crop} n={n} replant={replant} expect: have({drop})>=+{n} in {10 + 4 * n}s"
        elif stage == "hoe":
            values.update(planks=inv.get("oak_planks", 0), sticks=inv.get("stick", 0))
            action = "seq[place crafting_table; craft wooden_hoe] expect: have(wooden_hoe)>=1 in 15s"
        elif stage == "fill":
            values["stock"] = inv.get("bucket", 0)
            action = f"use bucket on={pos(layout['source'])} expect: have(water_bucket)>=1 in 12s"
        elif stage == "pour":
            action = f"use water_bucket on={pos(layout['water'])} expect: have(bucket)>=1 in 12s"
        elif stage == "table":
            values["bread"] = amount(t["bread"], "pain")
            action = "place crafting_table expect: have(crafting_table)<=~-1 in 10s"
        elif stage == "craft":
            values.update(stock=inv.get("wheat", 0), used=3 * n, bread=amount(n, "pain"))
            craft = f"craft bread n={n}"
            if inv.get("crafting_table", 0):
                craft = seq(["place crafting_table", craft])
            action = f"{craft} expect: have(bread)>=+{n} in 15s"
        elif stage == "eat":
            values["left"] = amount(inv.get("bread", 0) - 1, "pain")
            action = "eat food=bread expect: have(bread)<=~-1 in 8s"
        elif stage == "fertilize":
            values.update(stock=inv.get("bone_meal", 0), left=max_age - layout["age"])
            action = f"bonemeal {pos(layout['target'])} expect: have(bone_meal)<=~-1 in 10s"
        elif stage == "wait":
            values["minutes"] = "pres de deux minutes"
            wait = layout["wait"]
            action = f"wait {wait}s expect: ok in {wait + 3}s"
        elif stage == "cane":
            values["stock"] = inv.get("sugar_cane", 0)
            area = f"({pos(layout['beds'][0])},{pos(layout['beds'][-1])})"
            action = f"plant sugar_cane at={area} expect: have(sugar_cane)<=~-{n} in {6 + 3 * n}s"
        else:
            values["stock"] = inv.get(gather_item, 0)
            expect = "ok" if kind == "seedless" else f"have({gather_item})>=+1"
            position = pos(layout["target"])
            block = t["block"]
            ref = next((line.split()[0] for chunk in stream for line in chunk.splitlines()
                        if line.startswith("$b") and line.split()[1] == block
                        and position in line), None)
            target_arg = ref or f"{block} near={position}"
            action = f"mine {target_arg} n=1 expect: {expect} in 12s"

        templates = KIND_THOUGHTS.get(kind, {}).get(stage, THOUGHTS[stage])
        choices = [text for text in templates if (stage, text) not in self.used_thoughts]
        text = pick(self.rng, choices)
        self.used_thoughts.add((stage, text))
        self.before = inv
        self.pending = stage, n
        self.phase += 1
        return f"<think> {text.format(**values)}\n<act> {action}"


def life_farm_brain(w, task, rng):
    return FarmBrain(w, task, rng)


FAMILIES = {"life_farm": (2, life_farm_sample, life_farm_scenario, life_farm_brain)}
