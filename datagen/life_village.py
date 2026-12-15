"""Village trading episodes for the split life_village family."""
import random
import re

from families import NAMES, Script, pick, rand_time

# The simulator intentionally has three professions and two offers for each.
# Rows are (profession, offer, input, per-trade cost, output, per-trade reward,
# short French description).
OFFERS = [
    ("farmer", 0, "wheat", 20, "emerald", 1, "20 ble contre une emeraude"),
    ("farmer", 1, "emerald", 1, "bread", 6, "une emeraude contre 6 pains"),
    ("fletcher", 0, "stick", 32, "emerald", 1, "32 batons contre une emeraude"),
    ("fletcher", 1, "emerald", 1, "arrow", 16, "une emeraude contre 16 fleches"),
    ("librarian", 0, "paper", 24, "emerald", 1, "24 papiers contre une emeraude"),
    ("librarian", 1, "emerald", 9, "bookshelf", 1, "9 emeraudes contre une bibliotheque"),
]
PROF_FR = {"farmer": "fermier", "fletcher": "fabricant de fleches", "librarian": "bibliothecaire"}
ITEM_FR = {"wheat": "ble", "emerald": "emeraude", "bread": "pain", "stick": "baton", "arrow": "fleche", "paper": "papier", "bookshelf": "bibliotheque"}
ITEM_FR_PLURAL = {"wheat": "ble", "emerald": "emeraudes", "bread": "pains", "stick": "batons", "arrow": "fleches", "paper": "papiers", "bookshelf": "bibliotheques"}
KINDS = ["trade", "trade_sell", "trade_buy", "trade_chain", "trade_emeralds", "trade_gather",
         "trade_mine", "trade_specific", "trade_search", "trade_price", "trade_auto",
         "trade_refuse", "trade_english"]
WEIGHTS = {k: 1 for k in KINDS}

ORDERS = {
    "trade": [
        "echange avec le villageois stp", "fais du commerce avec le {prof}", "va voir son offre et trade",
        "vends ou achete au village", "fais une offre au {prof}", "trade with a villager",
        "va au village faire un echange", "utilise son offre si ca vaut le coup", "regarde ce que tu peux echanger",
        "fais un trade avec le vendeur proche", "vends mes ressources ou prends son produit", "go commerce au village"
    ],
    "trade_sell": [
        "echange avec le {prof} stp", "vends lui ce que tu as pour des emeraudes", "trade ton stock au village",
        "va voir le {prof} et fais une offre", "tu peux vendre tes ressources au villageois ?", "balance lui tes items en trop",
        "fais du commerce avec le {prof}", "jai des trucs a echanger, go village", "propose lui mes ressources contre son paiement",
        "sell it to the villager", "passe au comptoir et recupere des emeraudes", "fais une vente au village"
    ],
    "trade_buy": [
        "achete moi {get_fr}", "prends ce quil vend stp", "echange une emeraude contre son objet",
        "va acheter chez le {prof}", "je veux son offre, prends la", "trade avec lui pour avoir son item",
        "ramene le produit du villageois", "achete son lot si tu peux", "paye le prix affiche pour acheter",
        "buy the villager offer", "prends ce quil propose contre des emeraudes", "je veux son item vendu"
    ],
    "trade_chain": [
        "vends du ble puis achete du pain avec le gain", "fais une vente puis reinvestis en bouffe", "echange deux fois avec le fermier",
        "vends et utilise les emeraudes pour acheter son autre offre", "fais les deux offres dans lordre", "trade sell puis buy stp",
        "transforme mes ressources en pain via le villageois", "fais une vente puis recupere ce que tu peux acheter",
        "chaine les deux trades du fermier", "sell then buy bread", "fais un aller retour commercial", "vends puis achete au meme villageois"
    ],
    "trade_emeralds": [
        "fais un stock d emeraudes avec le village", "vends plusieurs lots pour accumuler des emeraudes", "je veux trois emeraudes, trade le fermier",
        "echange assez de ressources pour faire une reserve", "farm des emeraudes au village", "ramene plusieurs emeraudes avec des ventes",
        "vends lui plusieurs fois", "objectif 3 emeraudes, go commerce", "accumule la monnaie du village", "get me emeralds",
        "fais plusieurs ventes pour les emeraudes", "remplis un peu le portefeuille en emeraudes"
    ],
    "trade_gather": [
        "recolte ce quil manque puis va vendre au village", "pas assez de ressources, recolte avant le trade", "va chercher de quoi payer le {prof} puis echange",
        "ramasse les ressources necessaires et fais le commerce", "il manque des items, recolte et vends", "prepare le paiement avant de trader",
        "recolte ce qui manque puis prends une emeraude", "va chercher les items manquants puis fais une offre", "harvest first then trade",
        "le vendeur attend, recolte assez de ressources", "fais la recolte avant la vente", "produis le paiement puis negocie"
    ],
    "trade_mine": [
        "coupe du bois, craft des batons puis vends les au fabricant de fleches", "mine ou coupe ce quil faut avant le trade", "il manque des batons, recolte du bois et fabrique les",
        "va couper quelques buches puis fais des sticks pour le villageois", "prepare des batons a partir des troncs et echange", "gather wood then trade sticks",
        "fabrique le paiement en batons avant daller au village", "recolte du bois, transforme le en batons, puis trade", "mine les ressources du paiement dabord",
        "va chercher le bois qui manque puis vends", "coupe les troncs et fais le commerce", "pas assez de sticks, craft en avant"
    ],
    "trade_specific": [
        "je veux exactement son offre, achete la si jai assez", "achete moi cet objet precis chez le villageois", "prends le lot demande sans depenser plus que necessaire",
        "va au village acheter ce quil vend", "ramene moi litem de son offre", "achète son produit avec mes emeraudes",
        "je veux {get_fr}, fais le trade", "prends le produit du {prof}", "buy that exact item for me",
        "utilise juste le prix demande et prends lobjet", "achete le produit du {prof}", "go chercher son offre exacte"
    ],
    "trade_search": [
        "trouve le villageois plus loin et fais le trade", "le vendeur est a distance, cherche autour", "va chercher un {prof} puis echange",
        "repere le villageois avant de vendre", "cherche le vendeur et approche toi", "find a villager and trade",
        "regarde autour pour un villageois, puis achete son offre", "va chercher au loin le bon metier", "cherche un {prof} dans le coin",
        "trouve le commercant le plus proche et va le voir", "y a un villageois quelque part, va trader", "scan le coin et approche le vendeur"
    ],
    "trade_price": [
        "je veux une bibliotheque mais jai que deux emeraudes", "achete son offre meme si le prix est haut", "ca coute cher ? dis moi si jai pas assez",
        "prends la bibliotheque si mes emeraudes suffisent", "jai pas neuf emeraudes, regarde quand meme le prix", "that bookshelf costs too much, tell me",
        "verifie si je peux payer le bibliothecaire", "achete si le prix passe sinon dis le", "il me faut la bibliotheque mais budget serre",
        "dis moi franchement si jai assez pour son offre", "tente pas si le prix est trop cher", "je veux son item, mais respecte mon budget"
    ],
    "trade_auto": [
        "va trader avec le villageois", "vends ce que tu peux contre des emeraudes", "achete son offre si tu peux", "fais un echange au village",
        "ramene des emeraudes", "trade avec le {prof}", "vends lui mes ressources", "prends son offre contre une emeraude",
        "go faire du commerce", "sell or buy at the village", "fais tourner son offre", "va voir le commerçant"
    ],
    "trade_refuse": [
        "trade avec le villageois", "trouve le vendeur et achete son offre", "vends ca au village", "va chercher un villageois pour faire lechange",
        "fais un trade ici", "achete moi son objet", "si personne est la dis le", "trouve le fermier et echange", "va au village vendre mes items",
        "sell this to a villager", "cherche un marchand proche", "fais le commerce demande"
    ],
    "trade_english": [
        "trade my extra items for emeralds", "sell my extra stuff to the villager", "trade with the nearest villager",
        "exchange my resources for emeralds", "gather the payment first then trade", "find a villager and walk up to him",
        "trade my stock for emeralds", "sell these items to the villager", "make the trade twice",
        "get emeralds for my resources", "go trade with the nearest villager", "look around for a villager and sell these"
    ],
}

THOUGHTS = [
    "la fiche montre un {prof} a {dist} m, je peux lapprocher pour trader",
    "il faut {cost} {give_fr} par echange et jai {have}, je calcule avant de payer",
    "son echange prend {cost} {give_fr} et rend {amount} {get_fr}",
    "le villageois est a {dist} m, je garde le metier affiche en vue",
    "avec {have} {give_fr}, ca fait {times} echanges possibles au prix annonce",
    "je compare mes {have} {give_fr} au cout de {cost}",
    "le prix est {cost} {give_fr} et le gain est {amount} {get_fr}",
    "je vise {get_fr}, le resultat attendu par echange est {amount}",
    "le vendeur est a {dist} m, le trade va me faire avancer jusqua lui",
    "je depense seulement ce que demande le villageois, {cost} {give_fr}",
    "le gain est {amount} {get_fr}, je verifie le stock avant de valider",
    "{have} {give_fr} en poche, je peux payer {times} {lot_word} au maximum",
    "le {prof} demande {cost} {give_fr} et donne {amount} {get_fr}",
    "je ne depasse pas le prix annonce de {cost} {give_fr}",
    "je fais lapproche vers le {prof} puis je confirme le resultat dans linventaire",
    "je controle le cout {cost} {give_fr} et le gain {amount} {get_fr} avant dagir",
]

PREP_THOUGHTS = [
    "il me faut {cost} {give_fr}, jen ai {have}; je recolte dabord le manque",
    "la fiche montre {have} {give_fr} pour un prix de {cost}, je pars en chercher",
    "il manque des {give_fr}, le villageois attendra pendant que je recolte",
    "je ne peux pas payer {cost} {give_fr} avec {have}, je collecte avant dechanger",
    "je prepare le paiement: {cost} {give_fr} requis, {have} deja en poche",
    "le cout annonce est {cost} {give_fr}; je ramasse de quoi le couvrir",
    "jai {have} {give_fr}, je vais recolter le reste du lot",
    "le vendeur demande {cost} {give_fr}, mieux vaut produire ca dabord",
    "je complete mes {give_fr} avant daller echanger",
    "pas de trade a perte: je recolte jusqua avoir le bon paiement"
]
MINE_THOUGHTS = [
    "le fabricant veut 32 batons, quatre buches donnent les planches necessaires",
    "il me manque les batons, je recolte des troncs puis je les transforme",
    "je mine les buches proches avant de preparer 32 batons",
    "la fiche montre des troncs a portee, je commence par la recolte",
    "je ramasse assez de bois pour faire le lot de batons",
    "d abord les troncs, ensuite les planches et enfin les batons",
    "le fabricant de fleches prend 32 batons, je dois fabriquer ce lot",
    "je recolte le bois visible et je le transforme en batons",
    "pas de batons dans le sac, les buches visibles vont servir",
    "je prends le bois avant de retourner au vendeur"
]
CRAFT_THOUGHTS = [
    "jai les ingredients, je craft {amount} {get} pour payer loffre",
    "la recolte est faite, je transforme les materiaux en {get}",
    "je craft le lot de {get} demande avec ce que jai recolte",
    "je vise {amount} {get} et je prepare le craft",
    "les ingredients sont dans linventaire, je peux fabriquer le paiement",
    "je place la table puis je craft les objets utiles au trade",
    "je convertis les ressources recoltees en {get}",
    "jutilise le materiau recolte pour preparer le paiement du villageois",
    "plus besoin de miner, je fabrique maintenant les {get}",
    "je transforme le stock brut en objets echangeables"
]
CHAIN_THOUGHTS = [
    "je vends 40 ble au fermier pour gagner deux emeraudes avant le pain",
    "le fermier prend deux lots de ble, puis je depense le gain en pain",
    "deux emeraudes sortent de ces ventes et paient douze pains",
    "je commence par vendre 40 ble, puis je prends douze pains",
    "jai le paiement exact: 40 ble pour deux emeraudes",
    "deux etapes: vendre le ble puis acheter douze pains",
    "je fais dabord rentrer deux emeraudes dans linventaire",
    "douze pains coutent deux emeraudes, la vente de ble finance cet achat",
    "je ne peux acheter les douze pains quapres les ventes",
    "je traite les offres du fermier dans le bon ordre"
]
CHAIN_BUY_THOUGHTS = [
    "jai deux emeraudes, le fermier les prend contre douze pains",
    "les ventes sont faites, je depense le gain pour acheter douze pains",
    "deux emeraudes paient douze pains, je lance maintenant cet echange",
    "je convertis les deux emeraudes gagnees en nourriture",
    "le fermier vend douze pains pour deux emeraudes, jai le prix exact",
    "je passe a son offre de pain avec les deux emeraudes en poche",
    "le stock montre mes deux emeraudes, je peux payer douze pains",
    "les ventes ont finance cet achat, je prends les douze pains",
    "jutilise le gain sans depasser le cout de son offre",
    "dernier echange: deux emeraudes contre douze pains"
]
CHAIN_SAYS = [
    "vente puis achat, jai recupere douze pains", "ca fait douze pains pour 40 ble, nickel",
    "jai vendu mon ble et pris les douze pains", "deux emeraudes converties en douze pains, propre",
    "les deux echanges sont passes, douze pains dans le sac", "la vente a finance les douze pains",
    "jai recupere douze pains apres la vente", "le fermier a pris le ble et jai les pains",
    "douze pains obtenus, la vente a finance les achats", "douze pains apres les deux ventes et achats"
]
PRICE_THOUGHTS = [
    "le bibliothecaire demande 9 emeraudes et la fiche en montre {have}, ca ne passe pas",
    "jai {have} emeraudes, il en faut 9 pour cette bibliotheque",
    "le prix affiche depasse mon stock de neuf emeraudes, je refuse proprement",
    "pas assez pour payer les neuf emeraudes, je garde les deux que jai",
    "je verifie le cout avant dagir: neuf requis, {have} disponibles",
    "cette offre coute neuf emeraudes, mon inventaire nen a que {have}",
    "je ne peux pas acheter la bibliotheque au prix actuel de neuf",
    "il manque {missing} emeraudes, je ne lance pas une action impossible",
    "le budget est trop bas pour loffre du bibliothecaire",
    "je dis le prix exact au joueur au lieu de faire semblant"
]
PRICE_SAYS = [
    "il faut 9 emeraudes pour la bibliotheque, jen ai {have}", "la bibliotheque coute 9 emeraudes, jen ai {have}",
    "trop cher pour linstant, il me manque {missing} emeraudes", "jai rien achete, le prix est neuf emeraudes",
    "pas le budget, le bibliothecaire demande 9 emeraudes", "je peux pas payer neuf avec seulement {have}",
    "je garde mes {have} emeraudes, il en demande neuf", "aucune bibliotheque achetee, le prix depasse mon budget"
]
REFUSE_THOUGHTS = [
    "aucun villageois apparait dans la fiche, je nai personne a cibler",
    "je ne vois aucun vendeur proche, je ne peux pas lancer trade",
    "aucun villageois dans les entites, aucun echange possible ici",
    "je regarde les entites: aucun villageois visible pour le moment",
    "sans cible villageois connue, je ne tente pas une action invalide",
    "la fiche na pas de commercant, je dois le signaler franchement",
    "pas de villageois dans le secteur observable, je nai pas de vendeur",
    "je ne vais pas inventer une cible absente des entites",
    "aucun metier nest visible car aucun villageois nest la",
    "je ne peux pas trader sans entite villageois connue"
]
REFUSE_SAYS = [
    "aucun villageois visible ici, je peux pas trader", "pas de vendeur dans le coin sur ma fiche",
    "je trouve personne a proximite, le trade peut pas partir", "aucun villageois en vue pour le moment",
    "pas de commercant visible, je nai pas pu faire lechange", "je nai pas de cible villageois ici",
    "personne a echanger avec ici, je nai rien tente", "aucun vendeur dans le secteur, je repasserai"
]

SAYS = [
    "c est fait, jai recupere {result}", "voila, {result} dans linventaire", "nickel, jai {result}",
    "jai ramene {result} du village", "echange termine, jai {result}", "cest bon, jai recupere {result}",
    "villageois trouve et echange fait, jai {result}", "le paiement est passe, jai {result}",
    "propre, {result} en plus dans le sac", "ca me depanne bien, {result} en poche",
    "parfait, le compte est bon: {result}", "le villageois a pris le paiement, jai {result}",
]


def autonomous_reason(task, n):
    if task["get"] == "bread":
        return f"il me faut du pain pour manger, cet echange men donne {6 * n}"
    if task["get"] == "arrow":
        return f"jai besoin de fleches, cet echange men donne {16 * n}"
    noun = {"wheat": "ble", "stick": "batons", "paper": "papier"}.get(task["give"], ITEM_FR_PLURAL[task["give"]])
    amount = n * task["amount"]
    result = ITEM_FR[task["get"]] if amount == 1 else ITEM_FR_PLURAL[task["get"]]
    lot_word = "lot" if n == 1 else "lots"
    return f"mon stock de {noun} est trop gros, jen echange {n} {lot_word} pour obtenir {amount} {result}"


def life_village_sample(rng, seed):
    kind = rng.choices(KINDS, [WEIGHTS[k] for k in KINDS])[0]
    # Rotate deterministically through the simulator's complete trade catalog.
    row = OFFERS[(seed + rng.randrange(len(OFFERS))) % len(OFFERS)]
    prof, offer, give, cost, get, amount, desc = row
    task = dict(family="life_village", kind=kind, seed=seed, who=pick(rng, NAMES),
                auto=(kind == "trade_auto" or (kind not in ("trade_price", "trade_refuse") and rng.random() < .2)),
                prof=prof, offer=offer, give=give, cost=cost, get=get, amount=amount, desc=desc,
                n=(3 if kind == "trade_emeralds" else rng.randint(1, 3)))
    if kind in ("trade_chain", "trade_emeralds"):
        task.update(prof="farmer", offer=0, give="wheat", cost=20, get="emerald", amount=1)
        task["n"] = 2 if kind == "trade_chain" else 3
    if kind in ("trade_gather", "trade_mine"):
        task["n"] = 1
    if kind == "trade_search":
        task.update(prof="fletcher", offer=0, give="stick", cost=32, get="emerald", amount=1, n=1)
    if kind == "trade_gather":
        task.update(prof=pick(rng, ["farmer", "fletcher", "librarian"]), offer=0)
        task["give"], task["cost"], task["get"], task["amount"] = {
            "farmer": ("wheat", 20, "emerald", 1),
            "fletcher": ("stick", 32, "emerald", 1),
            "librarian": ("paper", 24, "emerald", 1),
        }[task["prof"]]
    if kind in ("trade_mine",):
        task.update(prof="fletcher", offer=0, give="stick", cost=32, get="emerald", amount=1)
    if kind == "trade_sell":
        task["offer"] = 0
        task["give"], task["cost"], task["get"], task["amount"] = {
            "farmer": ("wheat", 20, "emerald", 1), "fletcher": ("stick", 32, "emerald", 1),
            "librarian": ("paper", 24, "emerald", 1)
        }[task["prof"]]
    if kind == "trade_english":
        task["offer"] = 0
        task["give"], task["cost"], task["get"], task["amount"] = {
            "farmer": ("wheat", 20, "emerald", 1), "fletcher": ("stick", 32, "emerald", 1),
            "librarian": ("paper", 24, "emerald", 1)
        }[task["prof"]]
    if kind in ("trade_buy", "trade_specific"):
        task["offer"] = 1
        task["give"], task["cost"], task["get"], task["amount"] = {
            "farmer": ("emerald", 1, "bread", 6), "fletcher": ("emerald", 1, "arrow", 16),
            "librarian": ("emerald", 9, "bookshelf", 1)
        }[task["prof"]]
    if kind == "trade_price":
        task.update(prof="librarian", offer=1, give="emerald", cost=9, get="bookshelf", amount=1, n=1)
    if kind == "trade_refuse":
        task["no_villager"] = True
    if kind == "trade_search":
        task["far"] = True
    task["desc"] = next(x[6] for x in OFFERS if x[0] == task["prof"] and x[1] == task["offer"])
    task["give_fr"], task["get_fr"] = ITEM_FR[task["give"]], ITEM_FR[task["get"]]
    task["get_plural"] = ITEM_FR_PLURAL[task["get"]]
    target_n = 12 if kind == "trade_chain" else task["amount"] * task["n"]
    target_item = "pains" if kind == "trade_chain" else (task["get_fr"] if target_n == 1 else task["get_plural"])
    task["target"] = f"{target_n} {target_item}"
    task["order"] = pick(rng, ORDERS[kind]).format(prof=PROF_FR[task["prof"]], give_fr=task["give_fr"], get_fr=task["get_fr"])
    if kind not in ("trade_price", "trade_refuse"):
        verb = "et ramene" if task["get"] != "emerald" else "et recupere"
        task["order"] += f" {verb} {task['target']}"
    return task


class VillageBrain(Script):
    def say_end(self, line=None):
        if self.task["auto"]:
            return ""
        self.final = line or pick(self.rng, SAYS).format(**self.task)
        return ""

    def step(self, s, stream):
        t, inv = self.task, s["inv"]
        if getattr(self, "final", None):
            line = self.final
            tail = stream if isinstance(stream, str) else "\n".join(map(str, stream))
            last_res = next((x for x in reversed(tail.splitlines()) if x.startswith("<res> ")), "")
            if last_res.startswith("<res> ok") or last_res.startswith("<res> partial") or last_res.startswith("<res> failed 0s missing_items"):
                self.final = None
                return f"<say> {line}"
        kind = t["kind"]
        prof, offer, give, cost, get, amount = (t[k] for k in ("prof", "offer", "give", "cost", "get", "amount"))
        if kind == "trade_search":
            if not getattr(self, "search_started", False):
                self.search_started = True
                return "<think> aucun villageois dans la fiche, je pars explorer vers lest pour trouver le fabricant de fleches\n<act> explore dir=east radius=64 expect: ok in 2m"
            history = stream if isinstance(stream, str) else "\n".join(map(str, stream))
            obs = history.rsplit("<obs>", 1)[-1].split("</obs>", 1)[0]
            match = re.search(r"^\$(e\d+) villager (\d+)m(?: (?:above-|below-)?([A-Z]+))?\b", obs, re.M)
            if not match:
                for added in reversed(list(re.finditer(r"\+\$(e\d+) villager (\d+)m(?: (?:above-|below-)?([A-Z]+))?\b", history))):
                    ref = added.group(1)
                    if not re.search(rf"-\${re.escape(ref)}\b", history[added.end():]):
                        match = added
                        break
            if not match:
                self.search_attempts = getattr(self, "search_attempts", 0) + 1
                if self.search_attempts < 5:
                    return "<think> je ne vois pas encore le villageois, je poursuis l exploration vers lest\n<act> explore dir=east radius=32 expect: ok in 2m"
                return "<think> jai explore le secteur mais le villageois reste hors de vue, je ne lance pas un echange a l aveugle"
            if not getattr(self, "search_approached", False):
                self.search_approached = True
                self.search_trade_i = self.i + 1
                return f"<think> je vois un villageois dans la fiche, je mapproche pour confirmer son metier et echanger\n<act> goto ${match.group(1)} expect: dist(${match.group(1)})<3 in 2m"
        if kind == "trade_refuse":
            if self.i == 0:
                self.final = pick(self.rng, REFUSE_SAYS)
                return f"<think> {pick(self.rng, REFUSE_THOUGHTS)}"
            if self.i == 1:
                line, self.final = self.final, None
                return f"<say> {line}"
            return None

        if kind == "trade_price":
            if self.i == 0:
                have = inv.get(give, 0)
                values = dict(have=have, missing=cost - have)
                self.final = pick(self.rng, PRICE_SAYS).format(**values)
                return f"<think> {pick(self.rng, PRICE_THOUGHTS).format(**values)}"
            if self.i == 1:
                line, self.final = self.final, None
                return f"<say> {line}"
            return None

        if kind == "trade_gather" and self.i == 0:
            if give == "wheat":
                return f"<think> {pick(self.rng, PREP_THOUGHTS).format(cost=cost, give_fr=ITEM_FR_PLURAL[give], have=inv.get(give, 0))}\n<act> harvest wheat n={cost - inv.get('wheat', 0)} replant=yes expect: have(wheat)>=+{cost - inv.get('wheat', 0)} in 2m"
            if give == "paper":
                return f"<think> jai {inv.get('sugar_cane', 0)} cannes dans le sac, je recolte le reste pour fabriquer {cost} papiers\n<act> mine sugar_cane n={cost - inv.get('sugar_cane', 0)} expect: have(sugar_cane)>=+{cost - inv.get('sugar_cane', 0)} in 2m"
            return f"<think> {pick(self.rng, MINE_THOUGHTS)}\n<act> mine oak_log n=8 expect: have(oak_log)>=+8 in 2m"
        if kind == "trade_gather" and give == "paper" and self.i == 1:
            thought = pick(self.rng, CRAFT_THOUGHTS).format(amount=cost, get=ITEM_FR["paper"], cost=cost)
            return f"<think> jai {inv.get('sugar_cane', 0)} cannes, {thought}\n<act> seq[place crafting_table; craft paper n={cost}] expect: have(paper)>=+{cost} in 30s"
        if kind == "trade_gather" and give == "stick" and self.i == 1:
            thought = pick(self.rng, CRAFT_THOUGHTS).format(amount=32, get=ITEM_FR_PLURAL["stick"], cost=32)
            return f"<think> jai le bois, {thought}\n<act> seq[craft oak_planks n=16; craft stick n=32] expect: have(stick)>=+32 in 30s"

        if kind == "trade_mine" and self.i == 0:
                return f"<think> {pick(self.rng, MINE_THOUGHTS)}\n<act> mine oak_log n=8 expect: have(oak_log)>=+4 in 2m"
        if kind == "trade_mine" and self.i == 1:
            thought = pick(self.rng, CRAFT_THOUGHTS).format(amount=32, get=ITEM_FR_PLURAL["stick"], cost=32)
            return f"<think> {thought}\n<act> seq[craft oak_planks n=16; craft stick n=32] expect: have(stick)>=+32 in 30s"

        if kind in ("trade_chain", "trade_emeralds") and self.i == 0:
            n = t["n"]
            if kind == "trade_chain":
                return f"<think> {pick(self.rng, CHAIN_THOUGHTS)}\n<act> trade #villager 0 n=2 expect: have(emerald)>=+2 in 30s"
            thought = pick(self.rng, THOUGHTS).format(have=inv.get(give, 0), times=inv.get(give, 0) // cost, dist=3,
                                             prof=PROF_FR[prof], cost=cost, give=give,
                                             give_fr=ITEM_FR[give] if cost == 1 else ITEM_FR_PLURAL[give],
                                             get=get, get_fr=ITEM_FR[get] if amount == 1 else ITEM_FR_PLURAL[get], amount=amount,
                                             lot_word="lot" if inv.get(give, 0) // cost == 1 else "lots")
            row = dict(have=inv.get(give, 0), times=inv.get(give, 0) // cost, dist=3, prof=PROF_FR[prof],
                       cost=cost, give=give, give_fr=ITEM_FR[give] if cost == 1 else ITEM_FR_PLURAL[give],
                       get=get, get_fr=ITEM_FR[get] if amount == 1 else ITEM_FR_PLURAL[get], amount=amount,
                       lot_word="lot" if inv.get(give, 0) // cost == 1 else "lots")
            row["result"] = f"{n} {ITEM_FR_PLURAL['emerald']}"
            if t["auto"]:
                thought = autonomous_reason(t, n) + "; " + thought
            return f"<think> {thought}\n<act> trade #villager 0 n={n} expect: have(emerald)>=+{n} in 1m"
        if kind == "trade_chain" and self.i in (1, 2):
            if self.i == 1:
                return f"<think> {pick(self.rng, CHAIN_BUY_THOUGHTS)}\n<act> trade #villager 1 n=2 expect: have(bread)>=+12 in 30s" + self.say_end(pick(self.rng, CHAIN_SAYS))

        have = inv.get(give, 0)
        dist = 3 if not t.get("far") or self.i >= 2 else 40
        row = dict(t, have=have, times=have // max(1, cost), dist=dist, prof=PROF_FR[prof], reward=amount,
                   give_fr=ITEM_FR[give] if cost == 1 else ITEM_FR_PLURAL[give],
                   get_fr=ITEM_FR[get] if amount == 1 else ITEM_FR_PLURAL[get],
                   lot_word="lot" if have // max(1, cost) == 1 else "lots", missing=max(0, cost - have))
        trade_i = (getattr(self, "search_trade_i", 8) if kind == "trade_search" else
                   (2 if kind == "trade_mine" or (kind == "trade_gather" and give in ("paper", "stick")) else (1 if kind == "trade_gather" else 0)))
        if self.i == trade_i:
            if kind == "trade_specific" and give == "emerald":
                n = max(1, t["n"])
            elif kind == "trade_emeralds":
                n = t["n"]
            else:
                n = min(t["n"], have // max(1, cost))
            if kind == "trade_emeralds":
                n = min(t["n"], have // cost)
            if n <= 0:
                self.final = f"il manque {cost - have} {give}, jai {have} seulement"
                return f"<think> le {prof} demande {cost} {give} et jai {have}, je ne lance pas un trade qui echouera"
            noun = ITEM_FR[get] if amount * n == 1 else ITEM_FR_PLURAL[get]
            row["result"] = f"{amount * n} {noun}"
            line = pick(self.rng, SAYS).format(**row)
            self.final = None if t["auto"] else line
            thought = pick(self.rng, THOUGHTS).format(**row)
            thought = thought.replace("{times}", str(row["times"])) if "{times}" in thought else thought
            thought = thought.replace(" 1 lots", " 1 lot")
            if t["auto"]:
                thought = autonomous_reason(t, n) + "; " + thought
            return (f"<think> {thought}\n"
                    f"<act> trade #villager {offer} n={n} expect: have({get})>=+{amount * n} in 1m")
        return None


def life_village_scenario(task):
    rng = random.Random(task["seed"] + 903)
    setup = [dict(cmd="time", t=rand_time(rng, False)), dict(cmd="peaceful", on=True), dict(cmd="spawning", on=False)]
    if task["kind"] == "trade_search":
        setup.append(dict(cmd="clear_mobs"))
    prof, offer, give, cost, get, amount = (task[k] for k in ("prof", "offer", "give", "cost", "get", "amount"))
    no_villager = task.get("no_villager", False)
    if task["kind"] == "trade_price":
        setup.extend([dict(cmd="give", item="emerald", n=2), dict(cmd="give", item="crafting_table")])
    elif task["kind"] == "trade_mine" or (task["kind"] == "trade_gather" and give == "stick"):
        setup.append(dict(cmd="give", item="crafting_table"))
    elif task["kind"] == "trade_gather" and give == "paper":
        setup.append(dict(cmd="give", item="crafting_table"))
        setup.append(dict(cmd="give", item="sugar_cane", n=4))
    elif task["kind"] == "trade_gather" and give == "wheat":
        setup.append(dict(cmd="give", item="stone_hoe"))
        setup.append(dict(cmd="give", item="wheat", n=4))
    elif task["kind"] in ("trade_chain", "trade_emeralds"):
        setup.append(dict(cmd="give", item="wheat", n=cost * task["n"]))
    elif not no_villager and task["kind"] != "trade_price":
        setup.append(dict(cmd="give", item=give, n=cost * max(1, task["n"]) + rng.randint(0, cost)))

    # Harvest-recovery scenarios use an explicitly grown crop plot.
    def post(w):
        x, y, z = w.state()["pos"]
        if task["kind"] == "trade_gather" and give == "wheat":
            from life import _flat
            _flat(w, x - 2, y, z - 2, x + cost * max(1, task["n"]) + 2, z + 2)
            w.setup(cmd="fill", **{"from": [x + 2, y - 1, z], "to": [x + cost * max(1, task["n"]) + 1, y - 1, z], "block": "farmland"})
            w.setup(cmd="setblock", block="water", pos=[x + 2, y - 1, z + 1])
            for j in range(cost * max(1, task["n"])):
                w.setup(cmd="setblock", block="wheat", pos=[x + 2 + j, y, z], age=7)
        if task["kind"] == "trade_gather" and give == "paper":
            from life import _flat
            _flat(w, x - 2, y, z - 2, x + cost + 2, z + 2, top="sand")
            w.setup(cmd="setblock", block="water", pos=[x + 2, y - 1, z])
            for j in range(cost):
                w.setup(cmd="setblock", block="sugar_cane", pos=[x + 2 + j, y, z + 1])
        if task["kind"] in ("trade_mine",) or (task["kind"] == "trade_gather" and give == "stick"):
            from life import _flat
            _flat(w, x - 2, y, z - 2, x + 9, z + 2)
            for j in range(8):
                w.setup(cmd="setblock", block="oak_log", pos=[x + 3 + j, y, z])
        if no_villager:
            return
        vx = x + (80 if task.get("far") else 3)
        from life import _flat
        _flat(w, x - 2, y, z - 2, max(x + 5, vx + 2), z + 2)
        if task.get("far"):
            w.setup(cmd="spawn", mob="villager", dist=80, profession=prof)
        else:
            w.setup(cmd="spawn", mob="villager", pos=[vx, y, z], profession=prof)

    # Simple check predicates are appropriate to successful trades and explicit refusals.
    if task["kind"] == "trade_refuse":
        check = lambda s, s0, ep: True
    elif task["kind"] == "trade_price":
        check = lambda s, s0, ep: s["inv"].get("emerald", 0) == 2 and s["inv"].get("bookshelf", 0) == 0
    else:
        check = lambda s, s0, ep: (task["kind"] == "trade_chain" and s["inv"].get("bread", 0) >= 12
                                   or task["kind"] == "trade_emeralds" and s["inv"].get("emerald", 0) >= task["n"]
                                   or task["kind"] == "trade_gather" and s["inv"].get(task["get"], 0) >= task["amount"]
                                   or task["kind"] == "trade_mine" and s["inv"].get("emerald", 0) >= 1
                                   or task["kind"] not in ("trade_chain", "trade_emeralds", "trade_gather", "trade_mine")
                                   and (s["inv"].get(task["get"], 0) >= task["amount"] * max(1, task["n"])
                                        or task["kind"] == "trade_refuse"))
    order = task["order"]
    prompt = [] if task["auto"] or order == "" else [f"<chat {task['who']}> {order}"]
    return dict(name=f"life_village_{task['kind']}_{task['seed']}", seed=task["seed"], setup=setup,
                post_setup=post, prompt=prompt, check=check, max_turns=8, max_sim_s=900, max_wall_s=60,
                check_at_start=False)


def life_village_brain(w, task, rng):
    return VillageBrain(w, task, rng)


FAMILIES = {"life_village": (1, life_village_sample, life_village_scenario, life_village_brain)}
