"""Social interactions and rare social/movement actions for the life family."""
import random

from families import NAMES, Script, entities, pick, rand_time


KINDS = ["follow", "mine_stop", "look_player", "give_player", "wait_player", "avoid_mob",
         "retreat_mob", "attack_order", "whisper_player", "say_named", "mood_event", "conflict"]
WEIGHT = {k: 1 for k in KINDS}
WEIGHT["give_player"] = WEIGHT["mine_stop"] = 2
ITEMS = ["bread", "torch", "oak_planks", "cobblestone", "iron_ingot", "apple", "dirt", "coal"]
MOBS = ["zombie", "skeleton", "spider"]
FR_MOB = {"zombie": "zombie", "skeleton": "squelette", "spider": "araignee"}
DISTANCES = [2, 3, 4, 5, 6]
QUANTITIES = [1, 2, 3, 4, 5, 6]

ORDERS = {
    "follow": ["suis moi jusqu'a la colline", "viens avec moi stp", "colle moi pendant que je mine", "suis moi deux minutes",
        "reste derriere moi", "on bouge, tu me suis", "follow me jusqu'a la base", "viens dans mon sillage",
        "sui moi jusque la", "tu peux me suivre un peu ?", "accompagne moi au village", "marche avec moi",
        "reste a moins de {dist} blocs de moi", "suis moi a {dist} blocs, pas plus", "viens, garde {dist} blocs", "on part, suis le rythme"],
    "look_player": ["regarde moi", "tourne la tete vers moi stp", "mate ce que je te montre", "regarde dans ma direction", "check moi deux secondes",
        "fixe le joueur", "regarde ici", "tourne toi vers moi stp", "look at me", "regarde ou je suis", "leve les yeux vers moi",
        "tu peux me regarder ?", "vise ma position du regard", "regarde moi la", "regarde vers moi sans bouger", "tourne toi de mon cote"],
    "give_player": ["file moi {n} {item}", "donne {n} {item} stp", "passe moi {item} x{n}", "j'ai besoin de {n} {item}",
        "tu peux me donner {n} {item} ?", "envoie {n} {item}", "balance {n} {item} stp", "garde le reste et donne {n} {item}",
        "il me manque {n} {item}", "could you give me {n} {item}?", "passe {n} {item} a moi", "donne moi juste {n} {item}",
        "t'aurais {n} {item} pour moi", "transfere moi {n} {item} stp", "il me faut juste {n} {item}", "tu peux m'en passer {n} ?"],
    "wait_player": ["attends moi ici", "patiente que j'arrive", "reste la deux secondes je te rejoins", "attends moi au point de depart",
        "wait for me ici", "bouge pas, j'arrive", "attends un peu avant de repartir", "reste sur place le temps que je revienne",
        "pause ici et attends moi", "attend moi la stp", "ne pars pas sans moi", "attends que je sois a cote", "reste la je reviens",
        "patiente ici", "garde ma place un instant", "reste la, j'arrive bientot"],
    "avoid_mob": ["evite {the_mob}", "garde tes distances avec {the_mob}", "ne t'approche pas {of_mob}", "reste loin du mob",
        "avoid {the_mob} stp", "contourne {the_mob}", "eloigne toi {of_mob}", "fais gaffe et evite {the_mob}",
        "passe de l'autre cote", "laisse ce mob tranquille et tiens toi a distance", "ecarte toi {of_mob}", "ne fonce pas sur {the_mob}",
        "reste a plus de {dist} blocs du mob", "garde {the_mob} a distance", "passe au large du mob", "evite le coin ou est {the_mob}"],
    "retreat_mob": ["recule loin {of_mob}", "fuis {the_mob}", "eloigne toi {of_mob}", "decroche du combat", "get back loin {of_mob}",
        "barre toi du coin", "replie toi sans frapper", "recule de quelques blocs", "deguerpis d'ici", "prends tes distances avec {the_mob}",
        "degage de la zone {of_mob}", "fais retraite", "recule face au mob", "sors de portee", "decroche et recule", "prends un peu de recul"],
    "attack_order": ["attaque {the_mob}", "tape {the_mob} une fois", "frappe le mob", "va cogner le mob", "attack {the_mob}",
        "donne un coup a cette bestiole", "attaque le mob devant toi", "donne un coup d'epee", "vas y frappe la cible", "fonce sur le mob",
        "un coup sur {the_mob} stp", "attaque cette cible", "frappe {the_mob} un coup", "frappe le mob qui approche",
        "mets un coup sur {the_mob}", "attaque le mob avec ton epee"],
    "whisper_player": ["envoie moi un mp avec {msg}", "chuchote moi ca: {msg}", "whisper this to me: {msg}",
        "message prive pour moi stp: {msg}", "dis moi juste en prive: {msg}", "mp moi ca stp: {msg}",
        "envoie moi ca en prive: {msg}", "psst dis moi ca a part: {msg}", "ecris moi ca en whisper: {msg}",
        "je t'ai demande un mp, mets {msg}", "tu peux me passer ca en prive: {msg} ?", "je veux garder ca en mp: {msg}",
        "envoie moi un msg prive: {msg}", "chuchote juste {msg}", "fais moi un petit mp: {msg}", "renvoie moi ca en prive: {msg}"],
    "say_named": ["reponds moi: {msg}", "dis moi juste {msg}", "ecris moi {msg}", "reponds a mon message avec {msg}",
        "reply to me with {msg}", "reponds moi direct stp: {msg}", "tu peux m'envoyer ca: {msg}",
        "dis moi ca stp: {msg}", "tu peux me repondre avec ca: {msg} ?", "tu m'ecris ca vite fait: {msg}",
        "reponds moi juste ca: {msg}", "fais moi signe avec {msg}", "reponds seulement {msg}",
        "att j'ai pas vu, renvoie moi {msg}", "ecris moi juste ca: {msg}", "ping moi avec {msg}"],
}

CONFLICT_ORDERS = {
    "follow": ("suis moi ... non attends reste la", "viens avec moi, ah non bouge pas",
               "suis moi stp, en fait attends ici", "on bouge, euh nan reste ou t'es"),
    "attack": ("eloigne toi {of_mob}, non attaque", "recule, finalement tape {the_mob}",
               "evite {the_mob}, ah non mets un coup", "laisse {the_mob}, attends nan frappe"),
    "give": ("passe moi des {stock} ... laisse tomber, garde ca", "j'aurais besoin de {stock}, ah non c bon garde ca",
             "file moi ca si t'as du stock de {stock}, euh non garde tout", "donne moi des {stock}, attends nan j'en ai trouve"),
    "wait": ("attends moi, finalement rejoins moi", "reste la, bon tu peux venir a moi",
             "attends sur place ... non viens me voir", "bouge pas, ah si viens jusqu'ici"),
    "look": ("viens ici, non regarde moi", "rejoins moi, attends regarde juste par ici",
             "viens me voir ... nan leve juste les yeux vers moi", "recule, ah non tourne toi vers moi"),
}

FR_ITEM = {
    "bread": ("pain", "pains"),
    "torch": ("torche", "torches"),
    "oak_planks": ("planche de chene", "planches de chene"),
    "cobblestone": ("bloc de pierre", "blocs de pierre"),
    "iron_ingot": ("lingot de fer", "lingots de fer"),
    "apple": ("pomme", "pommes"),
    "dirt": ("bloc de terre", "blocs de terre"),
    "coal": ("charbon", "charbons"),
}

THINK = {
    "follow": {
        "start": (
            "{who} est a {dist} blocs, je reste dans le coin",
            "je garde environ {keep} blocs entre {who} et moi",
            "je me cale sur {who} avec {keep} blocs d'ecart",
            "{who} est a {dist} blocs, je garde le contact",
            "je garde {who} en vue, a {keep} blocs environ",
            "je fais la route avec {who}, sans trop coller",
            "{dist} blocs jusqu'a {who}, je reste dans les parages",
            "je reste avec {who} en gardant un peu d'espace",
            "je prends {who} comme repere, a {dist} blocs d'ici",
            "je garde {who} en vue pendant le trajet",
        ),
        "end": (
            "je suis reste pres de {who} pendant une minute",
            "{who} est a {dist} blocs maintenant, je reste dans le coin",
            "ca fait une minute que je garde {who} en vue",
            "je termine a {dist} blocs de {who}",
            "je suis toujours dans les parages de {who}",
            "une minute plus tard, je suis encore avec {who}",
            "me voila a {dist} blocs de {who}, je reste la",
            "je suis assez pres de {who}, a {dist} blocs",
        ),
    },
    "mine_stop": {
        "start": (
            "je sors la {tool} pour miner {material}",
            "je m'attaque a {material} avec ma {tool}",
            "avec ma {tool}, je vise {goal}",
            "je prends la {tool} et je m'y mets",
            "je pars miner {material}, la {tool} est prete",
            "je garde la {tool} en main pour {material}",
            "je peux deja recuperer {material} avec la {tool}",
            "allez, je commence par miner {material}",
            "je vais faire un peu de stock de {stock}",
            "je commence a casser {material} a la {tool}",
        ),
        "end": (
            "{who} dit stop, j'ai deja {loot}",
            "je pose la pioche, je garde {loot}",
            "j'arrete la, j'ai ramasse {loot}",
            "{loot} avant le stop de {who}, ca fera l'affaire",
            "je laisse le reste en place, j'ai {loot}",
            "bien vu le stop, {loot} dans le sac",
            "{who} veut que je m'arrete, je ramasse rien de plus",
            "encore la pioche en main et deja {loot}, je m'arrete",
            "je m'en tiens a {loot}, {who} vient de dire stop",
            "je laisse les autres blocs, j'ai {loot} sur moi",
        ),
    },
    "look_player": {
        "start": (
            "{who} est a {dist} blocs, je regarde par la",
            "je cherche {who} du regard a {dist} blocs",
            "je tourne la tete vers {who}",
            "je regarde vers {who} depuis ici",
            "a {dist} blocs, je peux voir {who} d'ici",
            "je repere {who}, je tourne juste la tete",
            "{who} est tout pres, a {dist} blocs",
            "je leve les yeux vers {who}, a {dist} blocs",
            "je garde les pieds ici et je regarde vers {who}",
            "je jette un oeil du cote de {who}",
        ),
        "end": (
            "voila, j'ai les yeux sur {who}",
            "{who} est toujours a {dist} blocs, je reste la",
            "je vois bien {who} depuis ici",
            "j'ai {who} en vue a {dist} blocs",
            "je me suis tourne vers {who}",
            "je garde {who} en vue sans avancer",
            "{who} est juste la, je peux rester ici",
            "j'ai repere {who} sans quitter ma place",
        ),
    },
    "give_player": {
        "start": (
            "j'ai {have_item}, je peux en passer {n} a {who}",
            "{who} est a {dist} blocs, je peux partager {gift}",
            "je sors {gift} pour {who}",
            "j'ai {have_item}, il y en a assez pour {who}",
            "je mets {gift} de cote pour {who}",
            "je passe {gift} a {who} et je garde le reste",
            "{gift} pour {who}, ca rentre dans mon stock",
            "j'en ai {have}, je peux proposer {gift} a {who}",
            "{who} est a {dist} blocs, je prends {gift} dans mon sac",
            "j'ai {have_item} sur moi, je partage avec {who}",
        ),
        "end": (
            "{who} a recu {gift}, j'ai encore {have_item}",
            "j'ai passe {gift} a {who}",
            "ca y est, {who} a {gift}",
            "il me reste {have_item} apres le don a {who}",
            "{gift} de moins dans le sac, c'est pour {who}",
            "{who} a sa part, je garde {have_item}",
            "j'ai donne {gift}, je range le reste",
            "les {n} pour {who} sont partis, il me reste {have_item}",
            "{gift} chez {who}, le reste dans mon sac",
            "encore {have_item} pour moi, nickel",
        ),
    },
    "wait_player": {
        "start": (
            "je reste la {secs} secondes",
            "je fais une pause ici, {secs} secondes",
            "je peux patienter {secs} secondes sur place",
            "je garde ma place encore {secs} secondes",
            "je bouge pas pendant {secs} secondes",
            "je reste dans le coin, petite pause de {secs} secondes",
            "je m'arrete ici pour {secs} secondes",
            "je prends {secs} secondes avant de repartir",
            "je laisse passer {secs} secondes ici",
            "je reste sur ce bloc {secs} secondes",
        ),
        "end": (
            "{who} est la, a {dist} blocs",
            "je vois {who} a {dist} blocs maintenant",
            "voila {who}, l'attente est finie",
            "{who} est tout pres, je peux bouger",
            "apres {secs} secondes, voila {who}",
            "je peux repartir, {who} est a cote",
            "je viens de voir {who} a {dist} blocs",
            "{who} m'a retrouve ici, ca y est",
        ),
    },
    "avoid_mob": {
        "start": (
            "{the_mob} est a {mob_dist} blocs, je passe ailleurs",
            "je laisse de l'espace entre moi et {the_mob}",
            "je vois {the_mob} a {mob_dist} blocs, je m'ecarte",
            "je garde mes distances avec {the_mob}",
            "a {mob_dist} blocs {of_mob}, je fais un detour",
            "je prends le large avant de croiser {the_mob}",
            "je laisse {the_mob} tranquille et je m'eloigne",
            "je change de chemin, {the_mob} est tout pres",
            "je fais un crochet loin {of_mob}",
            "je vois {the_mob}, je passe par un autre coin",
        ),
        "end": (
            "j'ai fait le detour, {the_mob} est {where_mob}",
            "je me suis ecarte {of_mob}, je garde un oeil",
            "{the_mob} est {where_mob} maintenant, ca me va",
            "j'ai laisse {the_mob} de cote",
            "je reste prudent, {the_mob} est {where_mob}",
            "j'ai pris un autre chemin pour eviter {the_mob}",
            "je regarde ou en est {the_mob} apres le detour",
            "je garde ce chemin, {the_mob} est {where_mob}",
        ),
    },
    "retreat_mob": {
        "start": (
            "{the_mob} est a {mob_dist} blocs, je recule",
            "je decroche, {the_mob} est trop pres",
            "je repars dans l'autre sens, loin {of_mob}",
            "je prends du recul, {mob_dist} blocs c'est peu",
            "je sors du coin avant que {the_mob} arrive sur moi",
            "je mets de l'espace entre moi et {the_mob}",
            "je fais demi-tour, {the_mob} est a {mob_dist} blocs",
            "je me tire, j'ai {the_mob} a {mob_dist} blocs",
            "je recule avant de me faire coincer par {the_mob}",
            "je m'eloigne {of_mob} au plus vite",
        ),
        "end": (
            "j'ai recule, {the_mob} est {where_mob}",
            "je regarde derriere, {the_mob} est {where_mob}",
            "j'ai fait demi-tour pour m'eloigner {of_mob}",
            "je souffle, {the_mob} est {where_mob} maintenant",
            "je garde mes distances, {the_mob} est {where_mob}",
            "je garde {the_mob} a l'oeil apres le repli",
            "je suis revenu en arriere, {the_mob} est {where_mob}",
            "le repli est fait, je surveille {the_mob}",
        ),
    },
    "attack_order": {
        "start": (
            "je m'approche {of_mob}, a {mob_dist} blocs",
            "{the_mob} est a {mob_dist} blocs, je sors l'epee",
            "j'ai l'epee en fer, je peux frapper {the_mob}",
            "je ferme l'ecart avec {the_mob} pour frapper",
            "je tente un coup d'epee sur {the_mob}",
            "{mob_dist} blocs a couvrir avant de toucher {the_mob}",
            "je fonce sur {the_mob} avec mon epee",
            "je prends l'epee en main, {the_mob} est juste la",
            "je vais au contact {of_mob} pour porter un coup",
            "je cale mon coup sur {the_mob}, a {mob_dist} blocs",
        ),
        "end": (
            "j'ai touche {the_mob} avec l'epee",
            "le coup a porte sur {the_mob}",
            "mon coup est passe, j'ai touche {the_mob}",
            "{the_mob} a pris mon coup d'epee",
            "j'ai reussi a me rapprocher assez pour frapper {the_mob}",
            "j'ai place un coup sur {the_mob}",
            "un coup d'epee sur {the_mob}, ca c'est fait",
            "j'ai pu atteindre {the_mob} avec mon epee",
        ),
    },
    "whisper_player": {
        "invite": (
            "je propose a {who} de faire equipe en prive",
            "{who} est a {dist} blocs, je demande en mp si on se rejoint",
            "je demande a {who} ou on peut se retrouver",
            "je tente un mp a {who} pour jouer ensemble",
            "{who} est tout pres, je vois si on peut se grouper",
            "j'ecris a {who} pour voir si on peut faire route ensemble",
            "je demande en prive si {who} veut faire equipe",
            "je regarde si je peux faire un bout de chemin avec {who}",
        ),
        "start": (
            "je glisse ca a {who} en prive",
            "je garde ca entre {who} et moi",
            "je passe un petit mp a {who}",
            "je dis ca juste a {who}",
            "{who} est a {dist} blocs, je passe par un mp",
            "je chuchote ca a {who}",
            "un mot a {who} en prive et c'est bon",
            "je peux le dire a {who} sans faire du bruit",
            "j'ecris a {who} pour garder ca entre nous",
            "je fais signe a {who} en mp",
        ),
        "end": (
            "le mp est parti vers {who}",
            "j'ai envoye le petit mot a {who}",
            "{who} a son mp, je laisse la suite",
            "j'ai passe ca en prive a {who}",
            "c'est parti en prive pour {who}",
            "j'ai fait signe a {who} en mp",
            "mon message pour {who} vient de partir",
            "j'ai ecrit a {who}, ca reste entre nous",
        ),
    },
    "say_named": {
        "invite": (
            "je demande a {who} si on peut jouer ensemble",
            "{who} est a {dist} blocs, je propose qu'on se rejoigne",
            "je vois si {who} veut faire route ensemble",
            "je demande a {who} ou on peut se retrouver",
            "{who} passe dans le coin, je vois si on peut faire equipe",
            "j'ai {who} en vue, je demande ou on se rejoint",
            "je vois {who} a {dist} blocs, je propose de faire equipe",
            "je fais signe a {who} pour qu'on se regroupe",
        ),
        "start": (
            "j'ecris juste a {who}",
            "je fais un signe a {who}",
            "{who} est a {dist} blocs, je dis ca directement",
            "je passe un mot a {who}",
            "je dis ca pour {who}",
            "j'adresse mon petit mot a {who}",
            "{who} est dans le coin, je peux ecrire directement",
            "un petit mot pour {who}, ca suffit",
            "je garde le message court pour {who}",
            "je glisse un mot a {who} qui est a {dist} blocs",
        ),
    },
    "mood_event": {
        "start": (
            "{who} me parle de {topic}, {feeling}",
            "{topic}, {feeling}",
            "quand {who} parle de {topic}, {feeling}",
            "{feeling} en pensant a {topic}",
            "ah, {topic} dont parle {who}, {feeling}",
            "avec {topic}, {feeling}",
            "en parlant de {topic} avec {who}, {feeling}",
            "rien qu'en entendant parler de {topic}, {feeling}",
            "bon, {topic}, {feeling}",
            "en repensant a {topic}, {feeling}",
        ),
    },
    "conflict": {
        "start": (
            "{who} change d'avis, {plan}",
            "ah, {who} se ravise, {plan}",
            "ok pour la suite, {plan}",
            "bon ca change, {plan}",
            "je reprends avec la correction de {who}, {plan}",
            "{who} vient de preciser, {plan}",
            "j'avais compris le debut, mais {plan}",
            "petit changement de plan, {plan}",
            "je laisse tomber la premiere idee, {plan}",
            "j'ecoute la fin du message de {who}, {plan}",
        ),
        "end": (
            "{done}, le changement est fait",
            "voila pour {who}, {done}",
            "{done}, comme {who} vient de demander",
            "ok, {done}",
            "{who} a change d'avis et {done}",
            "nickel, {done}",
            "{done}, je reste sur ce plan",
            "c'est regle, {done}",
        ),
    },
}

SAYS = {
    "follow": (
        "je suis encore a cote", "je reste dans le coin", "je suis la derriere",
        "tkt je suis pas loin", "je te vois toujours", "jsuis juste a cote",
        "je reste avec toi", "c bon je suis tout pres",
    ),
    "mine_stop": (
        "ok je pose la pioche", "dac je laisse le reste", "c bon j ai arrete",
        "je touche plus aux blocs", "ok je garde juste ce que j ai pris",
        "j ai coupe le minage", "ca marche j en casse plus", "ok stop, {loot} dans le sac",
    ),
    "look_player": (
        "vas y je regarde", "ok je te vois", "j ai les yeux par la", "je regarde de ton cote",
        "c bon je t ai en vue", "ouais je regarde", "je te vois d ici", "ok tourne vers toi",
    ),
    "give_player": (
        "tiens {gift} pour toi", "voila pour toi, {gift}", "c bon t as ce qu il faut",
        "et hop {gift}", "tiens ca devrait te depanner", "voila c pour toi",
        "j t ai file {gift}", "c est bon t as ta part",
    ),
    "wait_player": (
        "ah te voila", "tkt j ai attendu la", "nickel on peut bouger", "slt {who} je suis la",
        "ouais j ai pas bouge", "j etais juste la", "ok on peut y aller", "c bon je suis toujours la",
    ),
    "avoid_mob": (
        "j ai fait le detour", "j ai laisse {the_mob} tranquille", "c bon je suis passe a l ecart",
        "j ai pris un autre chemin", "j ai evite {the_mob}", "je me suis ecarte du coin",
        "je l ai contourne", "je me suis decale pour passer",
    ),
    "retreat_mob": (
        "j ai recule", "c bon je me suis replie", "j ai fait demi tour", "j ai pris du recul",
        "je me suis tire de la", "je suis reparti en arriere", "j ai decroche", "je me suis eloigne {of_mob}",
    ),
    "attack_order": (
        "je lui ai mis un coup", "j ai touche {the_mob}", "j ai reussi a placer un coup",
        "mon coup est passe", "c bon j ai frappe {the_mob}", "j ai mis un coup d epee",
        "le coup a porte", "j ai pu taper {the_mob}",
    ),
    "whisper_player": (
        "mp parti", "c bon c est envoye en prive", "je t ai repondu en mp", "j ai chuchote ca",
        "petit mot envoye en prive", "c est fait en mp", "ouais je t ai ecrit en prive", "regarde tes mp",
    ),
}

CONFLICT_SAYS = {
    "follow": ("ok je bouge pas", "je suis reste sur place", "jsuis toujours la", "tkt j ai attendu",
               "je suis au meme endroit", "dac je reste la", "je suis encore ici", "ok j ai pas bouge"),
    "attack": ("j ai mis un coup", "c bon j ai touche {the_mob}", "ouais j ai tape",
               "le coup est parti", "j ai donne un coup d epee", "j ai reussi a frapper {the_mob}", "le coup a porte sur {the_mob}",
               "ca y est j ai frappe {the_mob}"),
    "give": ("ok je garde tout", "tkt je garde ca", "bon je range {have_item}", "ca bouge pas de mon sac",
             "dac je garde mon stock", "c bon j ai rien donne", "ouais ca reste avec moi", "ok je garde mes {have_item}"),
    "wait": ("ok jsuis la", "j ai avance jusqu a toi", "me voila a {dist} blocs", "c bon je t ai rejoint",
             "ca y est je suis pres de toi", "je suis juste la", "tkt je suis venu", "voila je suis a cote"),
    "look": ("ok je te vois", "je regarde par la", "je te vois d ici", "ouais j ai regarde",
             "c bon je te regarde", "jsuis toujours ici je te vois", "je suis tourne vers toi", "je regarde de ton cote"),
}

MISSING_MOB = (
    "je ne vois plus {the_mob}", "je cherche {the_mob} du regard, rien",
    "{the_mob} a disparu de ma vue", "j'ai perdu {the_mob} de vue",
    "je ne trouve pas {the_mob} dans le coin", "je n'ai plus {the_mob} en vue",
    "je ne repere rien autour de moi", "je regarde encore, je ne vois pas {the_mob}",
)

HURT_THINK = (
    "{the_mob} m'a touche, j'ai {hp} points de vie",
    "aie, ca me laisse {hp} points de vie",
    "j'ai pris un coup, je suis a {hp} points de vie",
    "{hp} points de vie apres ce coup, je fais gaffe",
    "je sens le coup {of_mob}, {hp} points de vie",
    "aie, {the_mob} a reussi a me toucher",
    "coup pris, il me reste {hp} points de vie",
    "j'ai perdu de la vie en croisant {the_mob}",
)

HURT_SAYS = (
    "aie j ai pris un coup au passage", "j ai pris une claque aussi", "aie ca m a coute un peu de vie",
    "jme suis fait toucher", "aie ca pique", "j ai pris un coup au passage",
    "j ai quand meme pris un coup", "ouf j ai perdu un peu de vie",
)

AUTO_MESSAGES = (
    "yo t es dans le coin pour jouer ?", "tu veux qu on fasse route ensemble ?",
    "salut on se rejoint ou ?", "yo on se retrouve par ou ?", "ca te dit qu on fasse equipe ?",
    "on se rejoint dans le coin ?", "yo je peux venir avec toi ?", "t es chaud pour faire equipe ?",
)


MESSAGES = ["j'arrive", "bien joue", "je suis a la base", "attends moi", "merci pour le coup de main", "on se retrouve au village",
            "le coffre est pret", "on repart", "c'est bon pour moi", "viens voir", "j'ai fini", "a tout de suite"]
MOOD_EVENTS = [("j'ai fini le pont", "proud", .7, "la reussite"), ("mince, j'ai perdu mon stuff", "disgusted", .8, "la perte"),
    ("on a trouve des diamants", "hyped", .8, "la decouverte"), ("ce creeper m'a surpris", "worried", .7, "le danger"),
    ("merci pour le cadeau", "happy", .7, "le cadeau"), ("encore la pluie, c'est nul", "annoyed", .6, "la pluie"),
    ("j'attends depuis longtemps", "bored", .6, "l'attente"), ("on a gagne le combat", "proud", .7, "la victoire"),
    ("aie, je me suis fait toucher", "frustrated", .7, "la blessure"), ("j'adore cette base", "amused", .6, "la base"),
    ("quelle galere cette nuit", "worried", .7, "la nuit"), ("je suis content de te voir", "happy", .7, "les retrouvailles"),
    ("on a rate le coffre", "frustrated", .7, "l'echec"), ("ce village est incroyable", "amused", .6, "le village")]
MOOD_TEXT = {
    "la reussite": ("la fin du pont", "ca fait plaisir", (
        "gg pour le pont", "propre t as fini le pont", "enfin !! gg", "bien joue pour le pont",
        "ah nickel il est fini", "t as gere sur le pont", "gg ca c est fait", "carre le pont",
    )),
    "la perte": ("son stuff perdu", "ca me fout le seum", (
        "ah merde ton stuff", "aie le seum", "rip le stuff", "ah deg pour ton stuff",
        "ah non la galere", "ca fout le seum pour ton stuff", "ouch dur de perdre ca", "mince, pas le stuff",
    )),
    "la decouverte": ("ces diamants", "j'ai trop envie de voir ca", (
        "DES DIAMANTS gg !!", "let s go les diamants", "oh bien vu les diamants !!", "grosse trouvaille gg",
        "oh trop bien", "mais oui les diamants !!", "nice ca", "des diamants enfin !!",
    )),
    "le danger": ("ce creeper", "je me mefie", (
        "aie fais gaffe autour", "sale surprise ca", "ah ouais ca surprend", "garde un oeil la dessus",
        "ouf ca arrive vite ces trucs", "ah chaud fais gaffe", "aie le coup de flip", "garde tes distances si tu le revois",
    )),
    "le cadeau": ("ce cadeau", "ca me fait plaisir", (
        "avec plaisir", "de rien ca me fait plaisir", "tkt ca me fait plaisir", "pas de souci",
        "de rien !", "content que ca serve", "mais de rien", "tkt c est pour toi",
    )),
    "la pluie": ("cette pluie", "j'en ai marre aussi", (
        "pff encore la pluie", "ouais relou cette pluie", "marre de ce temps", "ras le bol de la flotte",
        "ca s arrete jamais ou quoi", "la flotte encore et toujours", "vivement que ca s arrete", "quelle poisse ce temps",
    )),
    "l'attente": ("cette attente", "je trouve le temps long aussi", (
        "ouais ca commence a faire long", "ca traine de ouf", "ouais c est interminable", "ouais on tourne en rond",
        "la pause dure la", "ouais c long", "encore a attendre pff", "ca fait un bail ouais",
    )),
    "la victoire": ("cette victoire", "je suis fier de nous", (
        "gg on a gere", "propre ce combat", "on l a fait !!", "bien joue a nous", "gg belle victoire",
        "on a assure la", "let s go c gagne", "on s en est bien sortis",
    )),
    "la blessure": ("ce coup", "ca m'enerve un peu", (
        "aie fais gaffe", "oh mince t as pris cher ?", "aie ca pique", "quelle galere ces coups",
        "ca va t as encore de la vie ?", "mince prends un peu de recul", "aie chaud ca va ?", "pas cool ce coup",
    )),
    "la base": ("cette base", "ca me fait sourire", (
        "ouais elle a du style", "j avoue elle est chouette", "ouais le coin est cool", "elle est propre cette base",
        "en vrai moi aussi", "ouais elle est trop bien", "j aime bien l ambiance ici", "on est bien ici",
    )),
    "la nuit": ("cette nuit", "je suis encore sur mes gardes", (
        "ouais quelle nuit", "j avoue c etait chaud", "on fait gaffe la prochaine fois", "ouais ca m a bien stresse",
        "pas envie de refaire ca", "ouais la galere", "sacree nuit ouais", "j espere que la prochaine sera plus calme",
    )),
    "les retrouvailles": ("nos retrouvailles", "ca me fait plaisir aussi", (
        "pareil ca fait plaisir", "ah te revoila !", "yo content de te revoir", "trop bien que tu sois la",
        "ouais moi aussi !", "hey ca fait plaisir", "ca fait un bail !", "re ! ca va ?",
    )),
    "l'echec": ("ce coffre rate", "ca me frustre aussi", (
        "ah mince le coffre", "deg pour le coffre", "aie rate de peu ?", "dommage pour le coffre",
        "on retentera", "ca fout le seum pour le coffre", "ah zut je le voulais bien", "on aura peut etre le prochain",
    )),
    "le village": ("ce village", "j'aime bien le coin aussi", (
        "ouais il est trop beau", "j avoue le village est chouette", "pas mal du tout ce village", "ouais joli coin",
        "je comprends pourquoi tu kiffes", "en vrai il est cool", "ouais il a du charme", "j aime bien aussi",
    )),
}


def life_social_sample(rng, seed):
    kind = rng.choices(KINDS, [WEIGHT[k] for k in KINDS])[0]
    names = rng.sample(NAMES, 3)
    t = dict(family="life_social", kind=kind, seed=seed, who=names[0], other=names[1], third=names[2],
             auto=rng.random() < .18, pdist=rng.randint(4, 14), dist=pick(rng, DISTANCES), keep=pick(rng, DISTANCES))
    if kind == "give_player":
        t.update(item=pick(rng, ITEMS), n=pick(rng, QUANTITIES), have=0)
        t["have"] = t["n"] + rng.randint(1, 9)
    if kind in ("avoid_mob", "retreat_mob", "attack_order"):
        t["mob"] = pick(rng, MOBS)
        t["radius"] = pick(rng, [8, 10, 12, 16])
        t["dist"] = t["radius"]
    if kind == "follow":
        t["keep"] = t["dist"]
    if kind in ("whisper_player", "say_named"):
        t["msg"] = pick(rng, AUTO_MESSAGES if t["auto"] else MESSAGES)
    if kind == "wait_player":
        t["secs"] = rng.randint(5, 15)
    if kind == "mine_stop":
        t.update(block=pick(rng, ["stone", "coal_ore"]), n=pick(rng, [32, 40, 48, 64]), stop_s=rng.randint(3, 8))
        t["drop"] = "cobblestone" if t["block"] == "stone" else "coal"
    if kind == "mood_event":
        t["event"], t["emotion"], t["intensity"], t["why"] = pick(rng, MOOD_EVENTS)
    if kind == "conflict":
        t["auto"] = False
        t["target_kind"] = pick(rng, ["follow", "attack", "give", "wait", "look"])
        t["mob"], t["item"], t["n"] = pick(rng, MOBS), pick(rng, ITEMS), pick(rng, [1, 2, 4])
    if not t["auto"] or kind == "mood_event":
        t["order"] = t["event"] if kind == "mood_event" else _order(rng, t)
    else:
        t["order"] = ""
    return t


def _mob_words(mob):
    label = FR_MOB[mob]
    if label == "araignee":
        return {"the_mob": "l'araignee", "of_mob": "de l'araignee"}
    return {"the_mob": f"le {label}", "of_mob": f"du {label}"}


def _order(rng, t):
    if t["kind"] == "mine_stop":
        if t["block"] == "stone":
            return pick(rng, ["mine de la pierre et arrete quand je dis stop", "ramene de la cobble puis pause a mon signal",
                "mine {n} blocs de pierre, stop si je te le demande", "mine stone jusqu'a ce que je dise stop", "casse de la pierre, stop au prochain message",
                "mine des blocs de pierre et attends mon stop", "fais de la cobble puis arrete quand je dis pause", "mine un stock de pierre, ecoute le chat"]).format(**t)
        return pick(rng, ["mine du charbon, je te dirai quand stopper", "cherche du charbon pendant que je reviens", "mine coal, stop quand je reviens",
            "peux tu miner du charbon puis t'arreter sur demande", "mine un stock de charbon, ecoute le chat", "mine du charbon et stop sur pause",
            "mine {n} blocs de charbon, stop si je te le demande", "mine coal_ore, je t'interromps si besoin", "go cherche du charbon, je dirai stop"]).format(**t)
    values = dict(t)
    if "mob" in t:
        values.update(_mob_words(t["mob"]))
    if t["kind"] == "conflict":
        if t["target_kind"] == "give":
            values["stock"] = FR_ITEM[t["item"]][1]
        return pick(rng, CONFLICT_ORDERS[t["target_kind"]]).format(**values)
    if t["kind"] == "give_player":
        values["item"] = FR_ITEM[t["item"]][t["n"] != 1]
    return pick(rng, ORDERS[t["kind"]]).format(**values)


def _item_amount(item, n):
    return f"{n} {FR_ITEM[item][n != 1]}"


class LifeSocial(Script):
    def step(self, s, stream):
        t, k, rng = self.task, self.task["kind"], self.rng
        if self.i > 1:
            return None

        start = self.i == 0
        chats = [line for line in stream if line.startswith("<chat ")]
        result = next((line for line in reversed(stream) if line.startswith("<res> ")), "")
        has_reply = bool(chats)
        visible = entities(self.w)
        target = next((e for e in visible if e["kind"] == "player" and e["name"] == t["who"]), None)
        mob = next((e for e in visible if e["kind"] == t.get("mob") and e["dist"] < 30), None)
        values = {"who": t["who"]}
        if target:
            values["dist"] = target["dist"]
        if t.get("mob"):
            values.update(_mob_words(t["mob"]))
            values["where_mob"] = f"a {mob['dist']} blocs" if mob else "hors de vue"
            if mob:
                values["mob_dist"] = mob["dist"]

        def render(templates):
            return pick(rng, templates).format(**values)

        def thought(stage):
            return f"<think> {render(THINK[k][stage])}"

        def act(action, stage="start"):
            return f"{thought(stage)}\n<act> {action}"

        def finish(replies=None):
            line = thought("end")
            if has_reply:
                line += f"\n<say> {render(SAYS[k] if replies is None else replies)}"
            return line

        if k == "mood_event":
            if not start:
                return None
            values["topic"], values["feeling"], replies = MOOD_TEXT[t["why"]]
            return f"{thought('start')}\n<say> {render(replies)}"

        if k == "say_named":
            if start and target:
                stage = "start" if has_reply else "invite"
                return f"{thought(stage)}\n<say @{t['who']}> {t['msg']}"
            return None

        if k == "whisper_player":
            if start and target:
                stage = "start" if has_reply else "invite"
                return act(f"""whisper #player.{t['who']} "{t['msg']}" expect: ok in 2s""", stage)
            return finish() if result.startswith("<res> ok ") else None

        if k == "mine_stop":
            stone = t["block"] == "stone"
            if start:
                values.update(tool="pioche en pierre" if stone else "pioche en fer",
                              material="de la pierre" if stone else "du charbon",
                              stock="pierre" if stone else "charbon",
                              goal=_item_amount(t["drop"], t["n"]))
                return act(f"mine {t['block']} n={t['n']} expect: have({t['drop']})>=+{t['n']} in 5m")
            if result.startswith("<res> interrupted "):
                values["loot"] = _item_amount(t["drop"], s["inv"].get(t["drop"], 0))
                return finish()
            return None

        if k == "wait_player":
            values["secs"] = t["secs"]
            if start:
                return act(f"wait {t['secs']}s expect: ok in {t['secs'] + 1}s")
            return finish() if target and result.startswith("<res> ok ") else None

        if k in ("follow", "look_player", "give_player"):
            if not target:
                return None
            if k == "follow":
                values["keep"] = t["keep"]
                action = f"follow #player.{t['who']} dist={t['keep']} expect: ok in 1m"
            elif k == "look_player":
                action = f"look #player.{t['who']} expect: ok in 2s"
            else:
                item, n = t["item"], t["n"]
                have = s["inv"].get(item, 0)
                values.update(n=n, have=have, gift=_item_amount(item, n), have_item=_item_amount(item, have))
                action = f"give #player.{t['who']} {item} n={n} expect: have({item})<=~-{n} in 30s"
            if start:
                return act(action)
            return finish() if result.startswith("<res> ok ") else None

        if k == "conflict":
            variant = t["target_kind"]
            replies = CONFLICT_SAYS[variant]
            if variant == "give":
                have = s["inv"].get(t["item"], 0)
                stock = _item_amount(t["item"], have)
                values.update(plan=f"je garde mes {stock}", have_item=stock)
                if start:
                    return f"{thought('start')}\n<say> {render(replies)}" if has_reply else thought("start")
                return None
            if variant == "attack":
                values.update(plan=f"je tente un coup sur {values['the_mob']}",
                              done=f"j'ai frappe {values['the_mob']}")
                action = f"attack #{t['mob']} expect: ok in 15s"
                if start and not mob:
                    return f"<think> {render(MISSING_MOB)}"
            elif variant == "follow":
                values.update(plan="je reste ici six secondes", done="j'ai attendu ici")
                action = "wait 6s expect: ok in 7s"
            elif variant == "wait":
                if not target:
                    return None
                values.update(plan=f"je rejoins {t['who']}", done=f"je suis a {target['dist']} blocs de {t['who']}")
                action = f"come_to #player.{t['who']} dist={t['dist']} expect: ok in 30s"
            else:
                values.update(plan=f"je regarde vers {t['who']}", done=f"je regarde vers {t['who']}")
                action = f"look #player.{t['who']} expect: ok in 2s"
            if start:
                return act(action)
            return finish(replies) if result.startswith("<res> ok ") else None

        if k in ("avoid_mob", "retreat_mob", "attack_order"):
            if start:
                if not mob:
                    return f"<think> {render(MISSING_MOB)}"
                if k == "avoid_mob":
                    return act(f"avoid #{t['mob']} radius={t['radius']} timeout=30s expect: ok in 35s")
                if k == "retreat_mob":
                    return act("retreat expect: ok in 45s")
                return act(f"attack #{t['mob']} expect: ok in 15s")
            if result.startswith("<res> ok "):
                if any(line.startswith("<ev> hurt ") for line in stream):
                    values["hp"] = f"{s['hp']:g}"
                    line = f"{thought('end')}\n<think> {render(HURT_THINK)}"
                    if has_reply:
                        line += f"\n<say> {render(SAYS[k])}, {render(HURT_SAYS)}"
                    return line
                return finish()
        return None


def life_social_scenario(task):
    k, seed = task["kind"], task["seed"]
    rng = random.Random(seed + 881)
    hostile = k in ("avoid_mob", "retreat_mob", "attack_order") or (k == "conflict" and task["target_kind"] == "attack")
    setup = [dict(cmd="time", t=rand_time(rng, hostile)), dict(cmd="peaceful", on=not hostile), dict(cmd="spawning", on=False)]
    if k == "give_player":
        setup.append(dict(cmd="give", item=task["item"], n=task["have"]))
    if hostile:
        setup.append(dict(cmd="give", item="iron_sword", n=1))
    if k == "mine_stop":
        setup += [dict(cmd="give", item="stone_pickaxe" if task["block"] == "stone" else "iron_pickaxe", n=1),
                  dict(cmd="interrupts", hurt=False, hostile=0)]
    if k == "conflict" and task["target_kind"] == "give":
        setup.append(dict(cmd="give", item=task["item"], n=task["n"] + 2))

    def post(w):
        x, y, z = w.state()["pos"]
        w.setup(cmd="fill", **{"from": [x - 2, y - 1, z - 2], "to": [x + 12, y - 1, z + 8], "block": "grass_block"})
        w.setup(cmd="fill", **{"from": [x - 2, y, z - 2], "to": [x + 12, y + 6, z + 8], "block": "air"})
        if k != "wait_player":
            w.setup(cmd="spawn", mob="player", pos=[x + task.get("pdist", 6), y, z], name=task["who"])
        if k in ("whisper_player", "say_named", "conflict", "give_player"):
            w.setup(cmd="spawn", mob="player", pos=[x + 8, y, z + 2], name=task["other"])
            if k in ("conflict", "give_player"):
                w.setup(cmd="spawn", mob="player", pos=[x + 4, y, z - 2], name=task["third"])
        if hostile:
            w.setup(cmd="spawn", mob=task["mob"], pos=[x + 5, y, z + 1], aggro=False)
        if k == "mine_stop":
            for dx in range(2, 8):
                for dz in range(-1, 2):
                    for dy in range(-1, 2):
                        block = task["block"] if dy < 0 else "stone"
                        w.setup(cmd="setblock", pos=[x + dx, y + dy, z + dz], block=block)

    prompt = [] if task.get("auto") or k == "mood_event" else [f"<chat {task['who']}> {task['order']}"]
    if k == "conflict" and not prompt:
        prompt = [f"<chat {task['who']}> {_order(rng, task)}"]
    if k == "mood_event":
        prompt = ["<mood neutral 0.0>", f"<chat {task['who']}> {task['event']}", f"<mood {task['emotion']} {task['intensity']:.1f}>"]
    state = {"armed": False, "sent": False, "arrived": False}
    def inject(ep, w):
        if k == "mine_stop":
            if not state["armed"]:
                state["armed"] = True
                w.setup(cmd="probe", on=True, at=w.state()["t"] + task["stop_s"] * 20)
                return []
            if not state["sent"] and ep.m["turns"] >= 1:
                state["sent"] = True
                w.setup(cmd="probe", on=False)
                return [f"<chat {task['who']}> stop, arrete de miner maintenant"]
        if k == "wait_player" and not state["arrived"] and ep.m["turns"] >= 1:
            state["arrived"] = True
            x, y, z = w.state()["pos"]
            w.setup(cmd="spawn", mob="player", pos=[x + 2, y, z], name=task["who"])
            return [f"<chat {task['who']}> je suis la, merci d'avoir attendu"]
        return []

    def check(s, s0, ep):
        stream = "\n".join(str(c) for c in ep.stream)
        if k == "follow": return "<act> follow" in stream and ep.m["act_ok"] >= 1 and ep.m["turns"] >= 2
        if k == "mine_stop": return "<res> interrupted" in stream and "<chat " + task["who"] + "> stop" in stream and "<say>" in stream
        if k == "look_player": return ep.m["act_ok"] >= 1 and ep.m["turns"] >= 2
        if k == "give_player": return any(f"<ev> gave {task['n']} {task['item']}" in c for c in ep.stream) and ep.m["turns"] >= 2
        if k == "wait_player": return "<act> wait" in stream and "<say>" in stream and any(e["kind"] == "player" and e["name"] == task["who"] and e["dist"] <= 3 for e in entities(ep.w))
        if k in ("avoid_mob", "retreat_mob", "attack_order"): return ep.m["act_ok"] >= 1 and ep.m["turns"] >= 2
        if k == "whisper_player": return ep.m["act_ok"] >= 1 and ep.m["turns"] >= 2 and task["msg"] in stream
        if k == "say_named": return f"<say @{task['who']}> {task['msg']}" in stream
        if k == "mood_event": return f"<mood {task['emotion']} {task['intensity']:.1f}>" in stream
        if k == "conflict": return "<say>" in stream or ("<act>" in stream and ep.m["turns"] >= 2)

    return dict(name=f"life_social_{k}_{seed}", seed=seed, setup=setup, post_setup=post, prompt=prompt, inject=inject,
                check=check, max_turns=6 if k == "mine_stop" else 4, max_sim_s=500, max_wall_s=60, max_idle=2,
                after_success=False)


def life_social_brain(w, task, rng):
    return LifeSocial(w, task, rng)


FAMILIES = {"life_social": (2, life_social_sample, life_social_scenario, life_social_brain)}
