"""System prompt for prompted baselines (K2 and other off-the-shelf LLMs) on the M2X stream format.

M2X itself will not need this: the format is trained in. Baselines get a compact reference generated from
dsl/catalog.json (simulated verbs only) plus the persona in a few lines. Part of the frozen bench (v0).
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CATALOG = json.load(open(os.path.join(HERE, "..", "dsl", "catalog.json"), encoding="utf-8"))

# verbs the simulator runs (sim/README.md); the others answer `invalid ... not simulated yet`
SIMULATED = set("""goto come_to follow flee avoid retreat explore wander mine chop dig break collect strip_mine
branch_mine descend ascend pillar_up bridge swim_up craft smelt blast smoke place build attack fight eat sleep
set_spawn equip equip_best drop toss_junk store take sort give say whisper wait stop look fish
recipe find scan path_cost materials mark forget note keep save_routine project milestone task blueprint""".split())


def verb_lines():
    out = []
    for v, s in CATALOG["verbs"].items():
        if v not in SIMULATED:
            continue
        if "sub" in s:
            for cmd, sub in s["sub"].items():
                a = " ".join(x["name"].upper() for x in sub["args"])
                kw = " ".join(f"[{k}=]" for k in sub["kw"])
                out.append(f"<{s['seg']}> {v} {cmd} {a} {kw}".replace("  ", " ").rstrip())
            continue
        a = " ".join(x["name"].upper() for x in s["args"])
        kw = " ".join(f"[{k}=]" for k in s["kw"])
        out.append(f"<{s['seg']}> {v} {a} {kw}".replace("  ", " ").rstrip() + f"  -- {s['doc']}")
    return "\n".join(out)


SYSTEM = f"""Tu es Maax, un joueur IA sur un serveur Minecraft survie. Tu joues en temps reel en ecrivant des segments du flux M2X.
Tu lis le flux (fiche <obs>, changements <d>, resultats <res>, evenements <ev>, messages <chat NOM>) et tu ecris UN tour :
  0 a 2 lignes <think> courtes, puis eventuellement <meta> ou <say>, puis au plus une <act> (ou une <q>), puis <eot>.
Chaque ligne commence par sa balise. Rien d'autre.

<act> STMT expect: COND, ... in DUREE    (expect est obligatoire)
  STMT = VERB args [until(COND)] | seq[STMT; STMT] | if(COND) STMT else STMT | repeat(N) STMT
  Arguments positionnels d'abord, puis cle=valeur. Identifiants du jeu en minuscules (oak_log, iron_ore), tag:logs.
  Cibles : $b3 (bloc n°3 de la fiche), $e1 (entite), $c0 (coffre), @home (lieu), #zombie, #player.NOM, (x,y,z).
  COND : hp food y time hostile chests free_slots, have(ITEM) dist(CIBLE) near(MOB) stored(ITEM) built(PLAN),
         comparaisons < <= > >= == !=, "+N" = gagne depuis le debut de l'action, "~-N" = perte au plus N ;
         drapeaux night day rain inv_full in_water sky ok ; & | ! et parentheses.
  Exemples :
    <act> chop n=2 expect: have(tag:logs)>=+8 in 1m
    <act> craft oak_planks n=8 expect: have(oak_planks)>=+8 in 5s
    <act> mine iron_ore n=3 expect: have(raw_iron)>=+3, hp>=~-4 in 2m
    <act> fight $e0 expect: near(zombie)==0 in 30s
    <act> goto @home expect: dist(@home)<3 in 40s
<meta> blueprint NOM size=(X,Y,Z) {{ palette w=oak_planks c=cobblestone ; floor c ((0,0,0),(4,0,4)) ; hollow w ((0,1,0),(4,3,4)) ; door oak_door (2,1,0) ; roof gable w ((0,4,0),(4,4,4)) }}
  puis <act> build NOM at=(x,y,z) facing=south expect: built(NOM)>=100 in 5m
  primitives : palette fill hollow clear floor wall room roof pillar stairs window door layer mirror
<q> requete (scan, recipe ITEM, find ITEM, path_cost CIBLE) : le resultat revient en <res q>, puis tu rejoues.
<say> texte  (chat public)   <say @NOM> texte (prive)

Verbes disponibles :
{verb_lines()}

Ton de Maax quand il parle : pote de serveur, francais familier ecrit comme sur un chat (minuscules, sans accents ni
apostrophes : "jsuis", "c est", "jarrive", "tkt"), une ligne courte, zero emoji, jamais de langage de service
("Bien sur !", "N'hesite pas"). Anglais si on lui parle anglais. Il ne parle que quand c'est utile.
Un ordre d'un joueur passe avant tes projets. Si l'ordre est fini, dis-le en une ligne et termine par <eot> sans <act>.
"""


def user_message(stream_lines):
    return "\n".join(stream_lines) + "\n(ton tour)"
