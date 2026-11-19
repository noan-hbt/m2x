"""Data v2, track E: filter the Odyssey Minecraft Q&A dataset (DATA_V2.md §4).

Source: `Aiwensile2/Minecraft_QA-pairs_Instruction_Dataset` (CC BY-NC-SA 3.0, wiki-derived), file
`data/ext/odyssey/qa.json` (not versioned). Three stages, each resumable:

    # 1. rules: editions/versions/history, technical (NBT, ids, commands...), people/marketing, mods,
    #    removed or non-Java things, junk answers, near-duplicates -> data/ext/odyssey/rules_{keep,drop}.jsonl
    sim/.venv/Scripts/python datagen/ext_filter.py rules
    # 2. local judge (K2 on llama-server :8090, LoRA forced to 0 per request) -> data/ext/odyssey/judge.jsonl
    #    (append-only progress file: rerun the same command to resume)
    sim/.venv/Scripts/python datagen/ext_filter.py judge [--limit 500]
    #    or on a GPU (Colab A100, transformers): ext_filter.py judge-hf --limit 40000 --sample --keep1
    # 3. export kept pairs -> data/know/odyssey_v1.jsonl (+ domain counts)
    sim/.venv/Scripts/python datagen/ext_filter.py export
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.request
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ODY = os.path.join(ROOT, "data", "ext", "odyssey")
SRC = os.path.join(ODY, "qa.json")
KEEP = os.path.join(ODY, "rules_keep.jsonl")
DROP = os.path.join(ODY, "rules_drop.jsonl")
JUDGE = os.path.join(ODY, "judge.jsonl")
OUT = os.path.join(ROOT, "data", "know", "odyssey_v1.jsonl")
MC = json.load(open(os.path.join(ROOT, "sim", "data", "mc.json"), encoding="utf-8"))

# ---------------------------------------------------------------- stage 1: rules

def rx(*parts):
    return re.compile("|".join(parts), re.I)

RULES = [
    ("edition", rx(r"\bbedrock\b", r"pocket edition", r"\bPE\b", r"console edition", r"legacy console", r"\bLCE\b",
                   r"education edition", r"\beducation\b", r"\bplaystation\b", r"\bps[345]\b", r"\bxbox", r"nintendo",
                   r"\bswitch edition", r"\bwii ?u\b", r"\b3ds\b", r"new nintendo", r"\bvita\b", r"windows 10 edition",
                   r"minecraft dungeons", r"\blegends\b", r"minecraft earth", r"story mode", r"\bspin-?off", r"china edition",
                   r"\bpi edition\b", r"raspberry", r"\bTU\d", r"\bCU\d", r"\bpatch \d", r"other editions?",
                   r"\bjava and bedrock\b", r"\bpreview\b", r"\bbeta\b", r"\balpha\b", r"\bindev\b", r"\binfdev\b",
                   r"\bclassic\b", r"marketplace", r"\bminecoins?\b", r"\badd-?ons?\b", r"\bexperimental\b",
                   r"\bexperiments?\b", r"\bupcoming\b", r"\bplanned\b", r"\bunused\b", r"\bjoke\b", r"april fools?",
                   r"\b(?:holiday|festive|mash-?up|skin|texture) packs?\b", r"\bminecraft live\b")),
    ("version", rx(r"\b1\.\d{1,2}(?:\.\d+)?\b", r"\b\d{2}w\d{2}[a-z]\b", r"-pre\d", r"pre-?release", r"\bsnapshot",
                   r"release candidate", r"\brc\d", r"\bversions?\b", r"\bupdate\b", r"\bupdated\b", r"\bpatch(?:ed)?\b",
                   r"\bhistory\b", r"\bhistorical", r"\b(?:was|were|been|got) (?:first )?(?:added|introduced|removed|renamed|changed|reverted|replaced|fixed)",
                   r"\bfirst (?:added|introduced|appeared)", r"\bprior to\b", r"\bpreviously\b", r"\bformerly\b",
                   r"\bno longer\b", r"\bused to (?:be|have|drop|spawn|generate|appear|exist)\b", r"\boriginally\b", r"\brenamed\b", r"\bbug\b",
                   r"\bMC-\d+", r"\bglitch", r"\bdevelopment\b", r"\bin development\b", r"\bold worlds?\b",
                   r"\b(?:20(?:09|1\d|2[0-4]))\b", r"\bchanges? (?:made|in)\b", r"\bwhen did\b", r"\bwhen was\b")),
    ("technical", rx(r"\bnbt\b", r"\bjson\b", r"data ?values?", r"block ?states?", r"\bmetadata\b", r"\bdamage value",
                     r"\bIDs?\b", r"\bidentifier", r"minecraft:", r"namespaced", r"\bcommands?\b", r"/(?:give|summon|setblock|fill|tp|execute|data|effect|enchant|gamerule|kill|clone|locate|particle|playsound|scoreboard|tag|function|loot|item|attribute)\b",
                     r"command block", r"resource ?packs?", r"data ?packs?", r"\btextures?\b", r"\bsounds? (?:effects?|events?|files?)\b", r"\bwhat sounds?\b", r"\bsounds? (?:does|do|is|are|made)\b",
                     r"\bsubtitles?\b", r"\bmodels?\b", r"\brender", r"\bparticles?\b", r"\bF3\b", r"debug", r"\bhitbox",
                   r"\bfile\b", r"\bfolder\b", r"\.png\b", r"\.json\b", r"\bjar\b", r"\bserver\.properties", r"\bgamerules?\b",
                     r"\bloot tables?\b", r"(?<!name )\btags?\b", r"\bentity data\b", r"\bitem data\b", r"\bblock entity\b",
                     r"allowed values", r"\bfield\b", r"\bboolean\b", r"\binteger\b", 
                     r"\btranslation key", r"\bcomponents?\b", r"\bpredicate", r"\bcriteria\b", 
                     r"\bspawn weight", r"\btotal weight", r"\bweight of\b", r"\bpack size", r"\bspawn cost",
                     r"\bstructure blocks?\b", r"\bjigsaw\b", r"\bstructure void\b", r"\bbarrier blocks?\b", r"\blight block\b",
                     r"\bdebug stick\b", r"\bspectator\b", r"\bcreative\b", r"\badventure mode\b", r"\bhardcore\b",
                     r"\bsuperflat\b", r"\bseed\b", r"\bworld ?gen(?:eration)? settings?\b", 
                     r"\bopengl\b", r"\bjava\b(?! edition)", r"\bshader", r"\bfps\b", r"\bpixel")),
    ("meta", rx(r"\bnotch\b", r"\bjeb\b", r"\bjens\b", r"bergensten", r"persson", r"\bdinnerbone\b", r"\bmojang\b",
                r"\bmicrosoft\b", r"\bdevelopers?\b", r"\bnovels?\b", r"\bbooks? series\b", r"\bmovie\b", r"\bfilm\b",
                r"\bmerch", r"\blego\b", r"\bminecon\b", r"\bmob vote\b", r"\bvote\b", r"\btrailer\b", r"\byoutube",
                r"\btwitter\b", r"\breddit\b", r"\bachievements?\b", r"\btroph(?:y|ies)\b", r"\bgamerscore\b",
                r"\bcapes?\b", r"\bsoundtrack\b", r"\bC418\b", r"\bdisc\b(?! fragment)", r"\bcomposer\b", r"\bartist\b",
                r"\bcharacter\b", r"\bguy\b", r"\bsteve\b", r"\balex\b", r"\bherobrine\b", r"\bwiki\b", r"\bfandom\b",
                r"\bcommunity\b", r"\bfan\b", r"\btrivia\b", r"\bgallery\b", r"\bscreenshots?\b", r"\bsplash",
                r"\bmenu screen\b", r"\btitle screen\b", r"\bcredits\b", r"\bend poem\b", r"\bsales\b", 
                r"\bvideo\b", r"\btutorial world\b", r"\bmini ?games?\b", r"\bbattle\b(?! axe)",
                r"\btumble\b", r"\bglide\b", r"\brealms\b", r"\bfeatured servers?\b", r"\bmarketing\b", r"\bpromot")),
    ("offtopic", rx(r"\bmini-?games?\b", r"\bskywars\b", r"\bskyblock\b", r"\bmanhunt\b", r"\bpvp\b", r"\bhosting\b",
                    r"\bGB\b", r"\blauncher\b", r"\bhamachi\b", r"\bdropbox\b", r"\blinux\b",
                    r"\bmac ?os\b", r"card game", r"\bminicraft\b", r"rubydung", r"\bnarrator\b", r"far lands", r"\badvancements?\b",
                    r"\boptions? menu", r"\bsettings\b", r"\bspeedrun", r"^[^\n]*\"[A-Z][^\"\n]{2,}\"", r"seasonal forest",
                    r"potion of small", r"missing dimension", r"sky dimension", r"\bnurse\b", r"\bdoctors?\b", r"\betho\b",
                    r"\btracks?\b(?! of)", r"\bmusic\b", r"\bkeyboard\b", r"\bmouse\b", r"\bcontroller\b", r"\bkey ?bind",
                    r"\bmultiplayer server", r"\bserver software", r"\blan\b", r"\bport forward", r"\bmap ?making\b",
                    r"\bcustom maps?\b", r"\bparkour maps?\b", r"\bplanes?\b", r"\btom stone\b", r"\bdate of birth\b",
                    r"\bborn\b", r"\bemployee", r"\bstaff\b", r"\bteam\b(?! of)", r"\bstudio\b")),
    ("mods", rx(r"\bmods?\b", r"\bmodded\b", r"\bforge\b", r"\bfabric\b", r"\boptifine\b", r"\bbukkit\b", r"\bspigot\b",
                r"\bplugins?\b", r"\bhypixel\b", r"\bmodpack")),
    ("nonjava", rx(r"glow ?sticks?", r"\bcompounds?\b", r"\belement (?:\d+|constructor)\b", r"compound creator", r"chemistry", r"\bbaloons?\b", r"\bballoons?\b",
                   r"\bsparklers?\b", r"underwater torch", r"underwater tnt", r"\bheat block\b", r"\bice bomb\b",
                   r"\bcamera\b", r"\bportfolio\b", r"\bchalkboard", r"\ballow block\b", r"\bdeny block\b",
                   r"\bborder block\b", r"\binfo_?update", r"\breserved6\b", r"nether reactor", r"glowing obsidian",
                   r"\brose\b(?! bush)", r"cyan flower",r"\brub(?:y|ies)\b", r"\bquiver\b", r"sculk jaw",
                   r"potato bud", r"\bcorruption\b",r"\bnether ?reactor",
                   r"\bagent\b", r"\bnpc\b", r"\bcode builder\b", r"\blab table\b", r"\bmaterial reducer\b",
                   r"\bmoobloom\b", r"\bglare\b", r"\biceologer\b", r"\bfirefl(?:y|ies)\b(?! bush)", 
                   r"\btechnoblade\b", r"\bsulfur", r"\bbiome vote", r"\bpenguin", r"\bsniffer egg vote",
                   r"\bwildfire\b", r"\bgreat hunger\b", r"\bfriendly wither\b", r"\bcolored torch",
                   r"\bhard(?:ened)? glass\b", r"\bunderwater\s+tnt\b", r"\bmagnesium\b", r"\bsodium\b", r"\bcerium\b",
                   r"\bsalt\b", r"\bbleach\b", r"\bslate\b", r"\bdiscs? fragments? 5\b")),
]

# biome names that do not exist in 1.21 (renamed/removed 1.13-1.18); current names come from minecraft-data
OLD_BIOMES = ["birch forest hills", "modified jungle", "jungle edge", "jungle hills", "snowy tundra", "snowy mountains",
              "giant tree taiga", "giant spruce taiga", "mountain edge", "extreme hills", "wooded mountains",
              "gravelly mountains", "shattered savanna", "badlands plateau", "wooded badlands plateau",
              "modified badlands", "desert hills", "desert lakes", "taiga hills", "snowy taiga hills",
              "snowy taiga mountains", "taiga mountains", "dark forest hills", "tall birch", "swamp hills",
              "mushroom field shore", "stone shore", "deep warm ocean", "flower forest hills", "wooded hills",
              "bamboo jungle hills", "giant tree taiga hills", "mesa", "ice plains", "cold beach", "roofed forest",
              "mega taiga", "sunflower plains", "savanna plateau", "nether wastes"]  # nether wastes kept below
OLD_BIOMES = [b for b in OLD_BIOMES if b not in ("nether wastes", "sunflower plains", "savanna plateau")]
RX_OLD_BIOME = re.compile(r"\b(?:" + "|".join(re.escape(b) for b in OLD_BIOMES) + r")\b", re.I)

RX_JUNK_A = re.compile(r"^(?:n/?a|none|unknown|yes|no|true|false|-|\?|not specified|not mentioned|it depends)\.?$", re.I)
RX_VAGUE = re.compile(r"as (?:specified|described|mentioned|shown|listed) in the|according to the (?:table|text|guide|article|passage|page|section)|"
                      r"(?:the|this) (?:table|article|passage|section|page|text|guide) (?:above|below)?|"
                      r"\bthe guide\b|\bin the guide\b|\bdescribed in\b|\bmentioned (?:above|earlier)|"
                      r"\bthe author\b|\bthe document\b|\bthe tutorial\b|\bthe image\b|\bthe diagram\b|\bthe schematic\b|"
                      r"\bthe design\b|\bthis design\b|\bthe (?:above|following) (?:build|contraption|farm)\b|\bas an ai\b", re.I)
RX_PLATFORM_Q = re.compile(r"\b(?:java|edition|editions)\b", re.I)


def norm(s):
    return re.sub(r"[^a-z0-9 ]+", "", s.lower()).strip()


def qkey(q):
    """near-dup key for questions: lowercase, no stop words, sorted bag of content words"""
    w = [x for x in norm(q).split() if x not in STOP]
    return " ".join(sorted(set(w)))


STOP = set("a an the in of to for is are was were do does did can could how what which why when where who whom "
           "minecraft game player players you your it its be by on with and or as at from that this there".split())


def rule_reason(q, a):
    if not isinstance(q, str) or not isinstance(a, str):
        return "nan"
    q, a = q.strip(), a.strip()
    if len(q) < 12 or len(a) < 1:
        return "short"
    t = q + "\n" + a
    for name, r in RULES:
        if r.search(t):
            return name
    if RX_OLD_BIOME.search(t):
        return "old_biome"
    if RX_VAGUE.search(t):
        return "vague"
    if RX_JUNK_A.match(a):
        yesno = re.match(r"^(?:is|are|can|could|do|does|did|will|would|should|has|have|was|were)\b", q, re.I)
        statement = not q.endswith("?") and re.match(r"^(?:true|false)\.?$", a, re.I)
        if not (yesno or statement):
            return "junk_answer"
    if len(a) > 1500:
        return "too_long"
    return None


def stage_rules(args):
    data = json.load(open(SRC, encoding="utf-8"))
    seen_q, seen_k, seen_a = set(), set(), Counter()
    reasons = Counter()
    nk = 0
    with open(KEEP, "w", encoding="utf-8") as fk, open(DROP, "w", encoding="utf-8") as fd:
        for i, x in enumerate(data):
            q, a = x.get("instruction"), x.get("output")
            why = rule_reason(q, a)
            if why is None:
                nq = norm(q)
                k = qkey(q)
                na = norm(a)[:200]
                if nq in seen_q:
                    why = "dup_q"
                elif k in seen_k:
                    why = "near_dup_q"
                elif len(na) > 40 and seen_a[na] >= 2:
                    why = "dup_a"
            reasons[why or "keep"] += 1
            rec = {"i": i, "q": q.strip() if isinstance(q, str) else q, "a": a.strip() if isinstance(a, str) else a}
            if why:
                rec["why"] = why
                fd.write(json.dumps(rec, ensure_ascii=False) + "\n")
            else:
                seen_q.add(norm(q)); seen_k.add(qkey(q)); seen_a[norm(a)[:200]] += 1
                tf = re.match(r"^(true|false|yes|no)\.?$", rec["a"], re.I)
                if tf:  # normalise TRUE/FALSE answers; statements become explicit true/false questions
                    w = tf.group(1).lower()
                    if rec["q"].endswith("?"):
                        rec["a"] = {"true": "Yes.", "false": "No.", "yes": "Yes.", "no": "No."}[w]
                    else:
                        rec["q"] = "True or false: " + rec["q"]
                        rec["a"] = {"true": "True.", "false": "False.", "yes": "True.", "no": "False."}[w]
                rec["dom"] = domain(q, a)
                fk.write(json.dumps(rec, ensure_ascii=False) + "\n")
                nk += 1
    print(f"total {len(data)} keep {nk}")
    for k, v in reasons.most_common():
        print(f"  {k:12s} {v}")


# ---------------------------------------------------------------- domains (for the report)

DOMAINS = [
    ("nether_end", r"\bnether|\bend\b|ender dragon|\bshulker|\bend city|elytra|\bportal|\bpiglin|\bghast|\bblaze|wither|bastion|fortress|chorus|\bstrider|hoglin|soul sand|ancient debris|netherite|crimson|warped|basalt"),
    ("villagers", r"villager|\btrad(?:e|ing)\b|\bemerald|\bwandering trader|\bprofession|\bjob site|\bworkstation|\bpillager|\braid|\billager|\bvindicator|\bevoker|\bravager|\bwitch hut"),
    ("enchanting", r"enchant|\banvil|\bgrindstone|\bmending|\bunbreaking|\bfortune|silk touch|\bsharpness|\bprotection\b|\bbookshel|\bexperience|\bxp\b|\bcurse"),
    ("potions", r"\bpotion|\bbrew|\bnether wart|\bsplash|\blingering|\beffect|\bpoison|\bregeneration|\bfire resistance|\bwater breathing|\binvisibility|\bstrength\b|\bslowness|\bweakness|\bblaze powder|\bcauldron"),
    ("redstone", r"redstone|\bpiston|\brepeater|\bcomparator|\bobserver|\bhopper|\bdispenser|\bdropper|\blever\b|\bpressure plate|\btripwire|\bdaylight|\bminecart|\brail|\btnt\b|\btarget block|\bsculk sensor|\bnote block|\bclock\b|\bcircuit|\bgate\b"),
    ("farming", r"\bfarm|\bcrop|\bwheat|\bseeds?\b|\bcarrot|\bpotato|\bbeetroot|\bmelon|\bpumpkin|\bsugar cane|\bbamboo|\bcactus|\bcocoa|\bbone meal|\bcompost|\bhoe\b|\bfarmland|\bsapling|\bkelp|\bsweet berr|\bmushroom|\bflower|\bbee\b|\bbees\b|\bhoney"),
    ("animals", r"\bbreed|\btam(?:e|ed|ing)\b|\bhorse|\bdonkey|\bmule|\bllama|\bwolf|\bwolves|\bdog\b|\bcat\b|\bcats\b|\bocelot|\bparrot|\bcow|\bsheep|\bpig\b|\bpigs\b|\bchicken|\brabbit|\bfox|\bturtle|\baxolotl|\bgoat|\bfrog|\bcamel|\bsniffer|\barmadillo|\bpanda|\bpolar bear|\bdolphin|\bfish\b|\bfishing|\bsquid|\blead\b|\bsaddle|\banimal"),
    ("combat", r"\bsword|\baxe\b|\bbow\b|\bcrossbow|\btrident|\bmace\b|\bshield|\barmor|\barmour|\bcritical|\bdamage|\battack|\bknockback|\bdefen|\bfight|\bkill|\bcombat|\barrow"),
    ("mobs", r"\bmobs?\b|\bzombie|\bskeleton|\bcreeper|\bspider|\benderman|\bslime|\bwitch\b|\bphantom|\bdrowned|\bhusk|\bstray|\bguardian|\bsilverfish|\bwarden|\bbreeze|\bbogged|\bhostile|\bspawn|\bgolem|\bboss"),
    ("ores_mining", r"\bore\b|\bores\b|\bmining|\bmine\b|\bdiamond|\biron\b|\bgold\b|\bcopper|\bcoal\b|\blapis|\bemerald ore|\bpickaxe|\bdeepslate|\bcave|\bravine|\bgeode|\bamethyst|\bobsidian|\bbedrock|\bmineshaft|\bstrip"),
    ("biomes_structures", r"\bbiome|\bvillage|\bstructure|\bdungeon|\bstronghold|\btemple|\bpyramid|\bmonument|\bmansion|\bshipwreck|\bruin|\boutpost|\bigloo|\btrail ruin|\btrial chamber|\bancient city|\bdesert|\bjungle|\bswamp|\btaiga|\bsavanna|\bbadlands|\bocean|\bmountain|\bplains|\bforest|\bsnow|\bmeadow|\bcherry|\bmangrove|\bdeep dark|\bexplor|\bmap\b|\bcompass"),
    ("survival", r"\bhunger|\bfood|\beat\b|\beating|\bsaturation|\bhealth|\bheal|\bsleep|\bbed\b|\bnight|\bspawn point|\brespawn|\bfall damage|\blava|\bdrown|\bfire\b|\bburn|\blight level|\btorch|\bsurviv|\bdeath|\bdie\b|\bstarv|\bweather|\brain\b|\bthunder"),
    ("building_storage", r"\bbuild|\bhouse|\bbase\b|\bwall|\broof|\bstairs?\b|\bslabs?\b|\bdoor|\bfence|\bglass|\bconcrete|\bterracotta|\bwool|\bchest|\bbarrel|\bshulker box|\bstorage|\binventory|\bladder|\bdecorat|\bpaint|\bitem frame|\bbanner|\bsign\b|\bcarpet|\bbricks?\b|\bstone\b|\bwood|\bplanks|\blog\b|\blogs\b"),
    ("crafting_items", r"\bcraft|\brecipe|\bsmelt|\bfurnace|\bsmoker|\bblast furnace|\bstonecutter|\bsmithing|\bloom|\bcartography|\bfuel|\bingot|\bnugget|\bstick|\bstring|\bleather|\bpaper|\bbucket|\bshears|\bflint|\bclock|\bcompass|\bspyglass|\bbrush"),
]
DOMAINS = [(n, re.compile(p, re.I)) for n, p in DOMAINS]


def domain(q, a):
    for n, r in DOMAINS:
        if r.search(q):
            return n
    for n, r in DOMAINS:
        if r.search(a):
            return n
    return "other"


# ---------------------------------------------------------------- stage 2: local judge

JUDGE_SYS = (
    "You check Minecraft question/answer pairs before they are used to teach a bot that plays Minecraft Java "
    "Edition 1.21 in survival mode with human friends. Reply with one letter.\n"
    "A = useful: a correct, self-contained fact or tip a survival player can act on (mobs, combat, food, mining, "
    "ores, biomes, structures, farming, animals, villagers, enchanting, potions, Nether, End, redstone, building, "
    "crafting, storage).\n"
    "B = wrong or doubtful: the answer is false for Java 1.21, contradicts itself, invents things, or does not "
    "answer the question.\n"
    "C = useless: trivia, history, appearance only, sounds, technical/data details, creative/commands, other "
    "editions, unclear or too vague to act on."
)
LETTERS = ["A", "B", "C"]
URL = os.environ.get("M2X_LLAMA", "http://127.0.0.1:8090")
NO_LORA = [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.0}]


def post(path, body, timeout=120):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


# few-shot examples (fixed, so the whole prefix stays in the server's prompt cache)
SHOTS = [
    ("How do you make a cake?", "Craft 3 milk buckets, 2 sugar, 1 egg and 3 wheat on a crafting table. The buckets are returned empty.", "A"),
    ("What is the hitbox width of a spider?", "1.4 blocks", "C"),
    ("Do skeletons burn in sunlight?", "No, skeletons are immune to sunlight and never catch fire.", "B"),
    ("What happens if you hit a zombie villager with a splash potion of weakness and give it a golden apple?", "It is cured and turns back into a villager after a few minutes; cured villagers give big trade discounts.", "A"),
    ("Who designed the fox?", "The fox was designed by the Mojang art team.", "C"),
    ("What tool is needed to mine obsidian?", "Any pickaxe can mine obsidian.", "B"),
    ("Why should you not dig straight down?", "You can fall into a cave, lava or a deep drop. Dig a staircase instead.", "A"),
    ("What is the purpose of a lodestone in relation to compasses?", "It plays an important role with compasses, as described in its section.", "C"),
]


def fmt_pair(q, a):
    return f"Question: {q}\nAnswer: {a}\n\nLetter (A, B or C):"


SHOT_MSGS = [m for q, a, v in SHOTS for m in ({"role": "user", "content": fmt_pair(q, a)}, {"role": "assistant", "content": v})]


def judge_one(q, a):
    a = a if len(a) <= 900 else a[:900] + "..."
    body = {
        "messages": [{"role": "system", "content": JUDGE_SYS}] + SHOT_MSGS + [{"role": "user", "content": fmt_pair(q, a)}],
        "max_tokens": 1, "temperature": 0, "grammar": 'root ::= "A" | "B" | "C"',
        "logprobs": True, "top_logprobs": 5, "lora": NO_LORA, "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    r = post("/v1/chat/completions", body)
    ch = r["choices"][0]
    tok = ch["message"]["content"].strip()[:1]
    probs = {}
    try:
        for t in ch["logprobs"]["content"][0]["top_logprobs"]:
            s = t["token"].strip()
            if s in LETTERS and s not in probs:
                probs[s] = round(2.718281828 ** t["logprob"], 4)
    except (KeyError, IndexError, TypeError):
        pass
    return tok, probs


def stage_judge(args):
    done = set()
    if os.path.exists(JUDGE):
        for line in open(JUDGE, encoding="utf-8"):
            try:
                done.add(json.loads(line)["i"])
            except Exception:
                pass
    todo = []
    for line in open(KEEP, encoding="utf-8"):
        r = json.loads(line)
        if r["i"] not in done:
            todo.append(r)
    if args.sample:  # spread the measured subset across the file
        step = max(1, len(todo) // args.limit)
        todo = todo[::step]
    if args.limit:
        todo = todo[:args.limit]
    print(f"done {len(done)}, to judge {len(todo)}", flush=True)
    t0 = time.time()
    n = 0
    with open(JUDGE, "a", encoding="utf-8") as f:
        for r in todo:
            for attempt in range(5):
                try:
                    tok, probs = judge_one(r["q"], r["a"])
                    break
                except Exception as e:  # server busy/restarted: back off and retry
                    print("err", e, flush=True)
                    time.sleep(5 * (attempt + 1))
            else:
                print("giving up (server down?)"); return
            f.write(json.dumps({"i": r["i"], "v": tok, "p": probs}) + "\n")
            n += 1
            if n % 200 == 0:
                f.flush()
                dt = time.time() - t0
                print(f"{n}/{len(todo)} {n/dt:.2f}/s eta {(len(todo)-n)/(n/dt)/3600:.2f} h", flush=True)
    dt = time.time() - t0
    print(f"judged {n} in {dt:.0f}s ({n/max(dt,1e-9):.2f}/s)")


# ---------------------------------------------------------------- stage 2b: same judge on a GPU with transformers

def k2_prompt(sys_msg, shots, q, a):
    """K2 chat format by hand (chat_template.jinja), low effort, empty thinking: same text as the template."""
    a = a if len(a) <= 900 else a[:900] + "..."
    out = ["<|ifm|begin_of_text|><|ifm|im_start|>system\n" + sys_msg + "<|ifm|im_end|>"]
    for sq, sa, sv in shots:
        out.append("<|ifm|im_start|>user\n" + fmt_pair(sq, sa) + "<|ifm|im_end|>")
        out.append("<|ifm|im_start|>assistant\n<ifm|think_faster>\n</ifm|think_faster>" + sv + "<|ifm|im_end|>")
    out.append("<|ifm|im_start|>user\n" + fmt_pair(q, a) + "<|ifm|im_end|>")
    out.append("<|ifm|im_start|>assistant\n<ifm|think_faster>\n</ifm|think_faster>")
    return "".join(out)


def stage_judge_hf(args):
    """GPU judge (Colab A100): P(A/B/C) of the next token, softmax over the three letters only.
    Writes the same judge.jsonl as `judge` (resumable, append-only). Note: the export threshold 0.6 was calibrated
    on the llama-server Q4 judge; bf16 here gives close but not identical probabilities."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    done = set()
    if os.path.exists(JUDGE):
        for line in open(JUDGE, encoding="utf-8"):
            try:
                done.add(json.loads(line)["i"])
            except Exception:
                pass
    todo = [r for r in (json.loads(l) for l in open(KEEP, encoding="utf-8")) if r["i"] not in done]
    if args.sample and args.limit:
        import random
        random.Random(0).shuffle(todo)
    if args.limit:
        todo = todo[:max(0, args.limit - (len(done) if args.sample else 0))]
    print(f"done {len(done)}, to judge {len(todo)}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, trust_remote_code=True,
                                                 device_map="cuda").eval()
    ids = [tok.encode(x, add_special_tokens=False) for x in LETTERS]
    assert all(len(x) == 1 for x in ids), ids
    ids = [x[0] for x in ids]
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    todo.sort(key=lambda r: len(r["q"]) + min(len(r["a"]), 900))
    t0 = time.time()
    n = 0
    with open(JUDGE, "a", encoding="utf-8") as f, torch.inference_mode():
        for b in range(0, len(todo), args.batch):
            rows = todo[b:b + args.batch]
            enc = tok([k2_prompt(JUDGE_SYS, SHOTS, r["q"], r["a"]) for r in rows], return_tensors="pt",
                      padding=True, add_special_tokens=False).to("cuda")
            try:
                out = model(**enc, logits_to_keep=1) if args.keep1 else model(**enc)
            except TypeError:                   # custom modeling code without logits_to_keep
                args.keep1 = False
                out = model(**enc)
            lg = out.logits[:, -1, ids].float().softmax(-1).cpu().tolist()
            for r, p in zip(rows, lg):
                pr = {L: round(x, 4) for L, x in zip(LETTERS, p)}
                f.write(json.dumps({"i": r["i"], "v": max(pr, key=pr.get), "p": pr}) + "\n")
            n += len(rows)
            if (b // args.batch) % 20 == 0:
                f.flush()
                dt = time.time() - t0
                print(f"{n}/{len(todo)} {n/dt:.1f}/s eta {(len(todo)-n)/(n/dt)/60:.1f} min", flush=True)
    print(f"judged {n} in {time.time()-t0:.0f}s")


# ---------------------------------------------------------------- stage 3: export

def load_judge():
    v = {}
    if os.path.exists(JUDGE):
        for line in open(JUDGE, encoding="utf-8"):
            try:
                r = json.loads(line)
                v[r["i"]] = r
            except Exception:
                pass
    return v


def p_a(j):
    """P(A) renormalised over the three letters (the raw top-k mass also holds non-letter tokens)."""
    s = sum(j["p"].values())
    return j["p"].get("A", 0.0) / s if s else (1.0 if j["v"] == "A" else 0.0)


def accept(j, thr):
    return j is not None and p_a(j) >= thr


RX_BENCH = re.compile(r"\b(?:Lina|Tomy|Sam|Kev)\b")  # names reserved for the frozen bench (memory/bench-frozen.md)


def stage_export(args):
    import random
    jv = load_judge()
    dom_keep, dom_all = Counter(), Counter()
    n = nbench = 0
    kept_s, drop_s = [], []
    with open(args.out, "w", encoding="utf-8") as f:
        for line in open(KEEP, encoding="utf-8"):
            r = json.loads(line)
            j = jv.get(r["i"])
            if j is None:
                continue
            dom_all[r["dom"]] += 1
            ok = accept(j, args.thr)
            (kept_s if ok else drop_s).append({"p": round(p_a(j), 3), "dom": r["dom"], "q": r["q"], "a": r["a"]})
            if not ok:
                continue
            if RX_BENCH.search(r["q"] + " " + r["a"]):
                nbench += 1
                continue
            dom_keep[r["dom"]] += 1
            n += 1
            f.write(json.dumps({"family": "knowledge", "task": {"kind": "odyssey_" + r["dom"], "seed": 500000 + r["i"],
                                "src": "odyssey"}, "ok": True, "text": f"{r['q']}\n{r['a']}"}, ensure_ascii=False) + "\n")
    rng = random.Random(0)
    for name, s in (("sample_kept.jsonl", kept_s), ("sample_dropped.jsonl", drop_s)):
        with open(os.path.join(ODY, name), "w", encoding="utf-8") as f:
            for x in rng.sample(s, min(200, len(s))):
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"exported {n} (judged {len(jv)}, thr {args.thr}, bench-name rows dropped {nbench}) -> {args.out}")
    for d, c in dom_all.most_common():
        print(f"  {d:18s} {dom_keep[d]:6d} / {c}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["rules", "judge", "judge-hf", "export"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sample", action="store_true", help="judge: spread --limit items across the file")
    ap.add_argument("--thr", type=float, default=0.6, help="export: min renormalised P(A)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--model", default="IFM/K2-Horizon-3.7B", help="judge-hf: HF id or local path")
    ap.add_argument("--batch", type=int, default=32, help="judge-hf: prompts per forward pass")
    ap.add_argument("--keep1", action="store_true", help="judge-hf: pass logits_to_keep=1 (saves memory)")
    args = ap.parse_args()
    {"rules": stage_rules, "judge": stage_judge, "judge-hf": stage_judge_hf, "export": stage_export}[args.stage](args)


if __name__ == "__main__":
    main()
