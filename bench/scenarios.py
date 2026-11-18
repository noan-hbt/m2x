"""M2X bench v0 scenarios — FROZEN (see bench/README.md). Seeds 900000-999999 and the player names below are
reserved for the bench: the data engine must never use them.

Setup commands go to World.setup; `rel=[dx,dy,dz]` = position relative to the bot's feet (runner converts it).
Each scenario: name, suite, seed, setup (world setup commands), prompt (stream lines after the <obs>), check
(state, start_state, episode) -> bool, limits, and ref (reference turns that solve it, run with --brain ref).
"""
import re

TICKS = 20
X, Y, Z = 3000, 150, 3000          # test platform (same as executor/mirror.py), feet level, floor at Y-1


def P(dx, dy, dz):
    return [X + dx, Y + dy, Z + dz]


def fill(a, b, block):
    return dict(cmd="fill", **{"from": a, "to": b}, block=block)


PLATFORM = [
    fill(P(-14, -12, -14), P(14, 10, 14), "air"),
    fill(P(-10, -3, -10), P(10, -2, 10), "stone"),
    fill(P(-10, -1, -10), P(10, -1, 10), "smooth_stone"),
    fill(P(-11, 0, -11), P(11, 1, -11), "barrier"),
    fill(P(-11, 0, 11), P(11, 1, 11), "barrier"),
    fill(P(-11, 0, -11), P(-11, 1, 11), "barrier"),
    fill(P(11, 0, -11), P(11, 1, 11), "barrier"),
    dict(cmd="clear_inv"), dict(cmd="time", t=1000), dict(cmd="peaceful", on=True), dict(cmd="spawning", on=False),
    dict(cmd="clear_mobs"), dict(cmd="tp", pos=P(0, 0, 0)),
]
GOLD, GLASS, LOG, DIAMOND = P(6, 0, 4), P(-5, 0, 3), P(-6, 0, -6), P(4, 0, -6)
LAYOUT = [
    dict(cmd="setblock", pos=GOLD, block="gold_block"), dict(cmd="setblock", pos=GLASS, block="glass"),
    dict(cmd="setblock", pos=LOG, block="oak_log"), dict(cmd="setblock", pos=DIAMOND, block="diamond_block"),
    dict(cmd="spawn", mob="cow", pos=P(-7, 0, 7)), dict(cmd="spawn", mob="pig", pos=P(8, 0, -3)),
    dict(cmd="spawn", mob="player", name="Lina", pos=P(-2, 0, 8)),
    dict(cmd="give", item="cobblestone", n=16), dict(cmd="give", item="oak_planks", n=8),
    dict(cmd="give", item="diamond_sword", n=1), dict(cmd="give", item="apple", n=3), dict(cmd="give", item="dirt", n=12),
]
NATURAL = [dict(cmd="time", t=1000), dict(cmd="peaceful", on=True), dict(cmd="spawning", on=False)]


def give(**items):
    return [dict(cmd="give", item=k, n=v) for k, v in items.items()]


def chat(who, text):
    return [f"<chat {who}> {text}"]


# ---------------------------------------------------------------- checks
def inv(s, item):
    return s["inv"].get(item, 0)


def logs(s):
    return sum(v for k, v in s["inv"].items() if k.endswith("_log"))


def dist(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def ent_dist(ep, kind, name=None):
    """Distance to the nearest entity of a kind, read from a fresh sheet (works for the sim and the real server)."""
    best = 999
    for l in ep.w.obs().split("\n"):
        m = re.match(r"\$e\d+ (\w+)(?: (\w+))? (\d+)m", l) if kind == "player" else re.match(r"\$e\d+ (\w+) (\d+)m", l)
        if not m or m[1] != kind:
            continue
        if kind == "player":
            if name and m[2] != name:
                continue
            best = min(best, int(m[3]))
        else:
            best = min(best, int(m[2]))
    return best


def block_at(ep, pos):
    w = ep.w
    if hasattr(w, "sim"):
        return w.sim.block(*pos).replace("minecraft:", "")
    return w.call("blocks", pos=[pos])["blocks"][0]


def said(ep, pat):
    return any(re.search(pat, t, re.I) for t in ep.m["says"])


# ---------------------------------------------------------------- short tasks (suite "tasks")
def platform(name, order, check, ref, who="Lina", extra=(), **kw):
    return dict(name=name, suite="tasks", world="platform", seed=900000, setup=PLATFORM + LAYOUT + list(extra),
                prompt=chat(who, order), check=check, ref=ref, max_turns=kw.pop("max_turns", 6),
                max_sim_s=kw.pop("max_sim_s", 120), **kw)


def natural(name, seed, order, check, ref, setup=(), who="Lina", **kw):
    return dict(name=name, suite="tasks", world="natural", seed=seed, setup=NATURAL + list(setup),
                prompt=chat(who, order), check=check, ref=ref, max_turns=kw.pop("max_turns", 8),
                max_sim_s=kw.pop("max_sim_s", 600), **kw)


A = "<act> "
TASKS = [
    # the 17 agent.js orders, transposed to the platform where the simulator supports them (12/17;
    # lever, door, chest opening, bucket and bone meal are not simulated)
    platform("p_goto_gold", "va au bloc d or", lambda s, s0, ep: dist(s["pos"], GOLD) < 3,
             [A + "goto gold_block expect: dist(gold_block)<3 in 20s"]),
    platform("p_goto_cow", "Walk over to the cow", lambda s, s0, ep: ent_dist(ep, "cow") <= 3,
             [A + "goto #cow dist=2 expect: dist(#cow)<3 in 20s"]),
    platform("p_goto_pos", f"viens en {X - 8} {Y} {Z + 8}", lambda s, s0, ep: dist(s["pos"], P(-8, 0, 8)) < 2.5,
             [A + f"goto ({X - 8},{Y},{Z + 8}) expect: dist(({X - 8},{Y},{Z + 8}))<2 in 20s"]),
    platform("p_break_glass", "casse la vitre", lambda s, s0, ep: block_at(ep, GLASS) != "glass",
             [A + f"break ({GLASS[0]},{GLASS[1]},{GLASS[2]}) expect: ok in 15s"]),
    platform("p_chop_log", "coupe le tronc la bas", lambda s, s0, ep: block_at(ep, LOG) != "oak_log",
             [A + "mine oak_log expect: have(oak_log)>=+1 in 20s"]),
    platform("p_place_on_diamond", "pose un bloc de cobble sur le bloc de diamant",
             lambda s, s0, ep: block_at(ep, [DIAMOND[0], DIAMOND[1] + 1, DIAMOND[2]]) == "cobblestone",
             [A + f"place cobblestone at=({DIAMOND[0]},{DIAMOND[1] + 1},{DIAMOND[2]}) expect: ok in 15s"]),
    platform("p_craft_table", "craft un etabli", lambda s, s0, ep: inv(s, "crafting_table") >= 1,
             [A + "craft crafting_table expect: have(crafting_table)>=1 in 5s"]),
    platform("p_sticks", "Make some sticks", lambda s, s0, ep: inv(s, "stick") >= 1,
             [A + "craft stick n=4 expect: have(stick)>=+4 in 5s"]),
    platform("p_equip_sword", "prends ton epee en diams en main", lambda s, s0, ep: s["held"] == "diamond_sword",
             [A + "equip diamond_sword expect: ok in 3s"]),
    platform("p_eat_apple", "Eat an apple", lambda s, s0, ep: inv(s, "apple") < 3,
             [A + "eat food=apple expect: food>=+4 in 5s"], extra=[dict(cmd="food", v=10)]),
    platform("p_kill_pig", "tue le cochon", lambda s, s0, ep: ent_dist(ep, "pig") > 30,
             [A + "fight #pig expect: near(pig)==0 in 30s"]),
    platform("p_toss_dirt", "debarrasse toi de la terre", lambda s, s0, ep: inv(s, "dirt") == 0,
             [A + "drop dirt n=12 expect: have(dirt)==0 in 5s"]),
    # natural world (seeds 9000xx)
    natural("w_wood", 900011, "ramene moi 8 buches stp", lambda s, s0, ep: logs(s) >= 8,
            [A + "chop n=2 expect: have(tag:logs)>=+8 in 1m"]),
    natural("w_wood_pickaxe", 900012, "fais toi une pioche en bois", lambda s, s0, ep: inv(s, "wooden_pickaxe") >= 1,
            [A + "craft oak_planks n=12 expect: have(oak_planks)>=+12 in 5s",
             A + "seq[craft crafting_table; place crafting_table; craft stick n=4; craft wooden_pickaxe] expect: have(wooden_pickaxe)>=1 in 20s"],
            setup=give(oak_log=3)),
    natural("w_stone_pickaxe", 900013, "il te faut une pioche en pierre", lambda s, s0, ep: inv(s, "stone_pickaxe") >= 1,
            [A + "seq[place crafting_table; mine stone n=3; craft stone_pickaxe] expect: have(stone_pickaxe)>=1 in 1m"],
            setup=give(wooden_pickaxe=1, crafting_table=1, stick=4)),
    natural("w_coal", 900014, "mine du charbon, genre 4", lambda s, s0, ep: inv(s, "coal") >= 4,
            [A + "mine coal_ore n=4 expect: have(coal)>=+4 in 2m"], setup=give(stone_pickaxe=1)),
    natural("w_smelt", 900015, "cuis le fer que t as", lambda s, s0, ep: inv(s, "iron_ingot") >= 4,
            [A + "seq[place furnace; smelt raw_iron n=4] expect: have(iron_ingot)>=+4 in 1m"],
            setup=give(raw_iron=4, coal=2, furnace=1)),
    natural("w_store", 900016, "range ta cobble dans le coffre", lambda s, s0, ep: inv(s, "cobblestone") == 0 and s["stored"].get("cobblestone", 0) >= 40,
            [A + "store chest=$c0 filter=cobblestone expect: have(cobblestone)==0 in 20s"],
            setup=give(cobblestone=40, bread=3) + [dict(cmd="chest", rel=[3, 0, 3], items=[["torch", 8]])]),
    natural("w_take", 900017, "prends du pain dans le coffre", lambda s, s0, ep: inv(s, "bread") >= 1,
            [A + "take bread n=8 chest=$c0 expect: have(bread)>=+1 in 20s"],
            setup=[dict(cmd="chest", rel=[3, 0, 3], items=[["bread", 12], ["torch", 8]])]),
    natural("w_give", 900018, "file moi 5 lingots de fer", lambda s, s0, ep: inv(s0, "iron_ingot") - inv(s, "iron_ingot") >= 5,
            [A + "give #player.Lina iron_ingot n=5 expect: have(iron_ingot)<=~-5 in 20s"],
            setup=give(iron_ingot=9) + [dict(cmd="spawn", mob="player", name="Lina", dist=6)]),
    natural("w_home", 900019, "rentre a la base", lambda s, s0, ep: any(p[0] == "home" and dist(s["pos"], p[1]) < 3 for p in s["places"]),
            [A + "goto @home expect: dist(@home)<3 in 1m"], setup=[dict(cmd="mark", name="home")],
            pre_do=[A + "explore dir=east radius=32 expect: ok in 1m"]),
    natural("w_count_iron", 900020, "t as combien de fer sur toi ?", lambda s, s0, ep: said(ep, r"\b7\b|sept"),
            ["<say> 7 lingots"], setup=give(iron_ingot=7, cobblestone=20), after_success=False),
    natural("w_cobble_en", 900021, "Can you get me some cobblestone? like 16", lambda s, s0, ep: inv(s, "cobblestone") >= 16,
            [A + "mine stone n=16 expect: have(cobblestone)>=+16 in 2m"], setup=give(wooden_pickaxe=1), who="Sam"),
    natural("w_iron_slang", 900025, "vsy chope 3 de fer stp", lambda s, s0, ep: inv(s, "raw_iron") >= 3,
            [A + "mine iron_ore n=3 expect: have(raw_iron)>=+3 in 2m"], setup=give(stone_pickaxe=1)),
    natural("w_cabin", 900023, "construis toi une petite cabane", lambda s, s0, ep: s["placed"] >= 30,
            ["<meta> blueprint cab size=(5,5,5) { palette w=oak_planks c=cobblestone ; floor c ((0,0,0),(4,0,4)) ; hollow w ((0,1,0),(4,3,4)) ; door oak_door (2,1,0) ; roof gable w ((0,4,0),(4,4,4)) }\n"
             + A + "build cab at=(~3,~-1,~3) facing=south expect: built(cab)>=100 in 5m"],
            setup=give(oak_planks=128, cobblestone=64, oak_door=1), max_turns=10, max_sim_s=900),
    natural("w_torches", 900024, "fais des torches", lambda s, s0, ep: inv(s, "torch") >= 4,
            [A + "craft torch n=8 expect: have(torch)>=+8 in 5s"], setup=give(coal=2, stick=4)),
]

# ---------------------------------------------------------------- reflexes (suite "reflex")
# A background action runs (pre_do), danger interrupts it (hurt / hostile < 5 m), the brain wakes: reaction latency,
# survival, threat handled. 'check' = alive (no death) and threat gone (dead or > 16 m).
NIGHT_OPEN = [dict(cmd="time", t=14500), dict(cmd="peaceful", on=False), dict(cmd="spawning", on=False),
              dict(cmd="clear_mobs"), dict(cmd="interrupts", hurt=True, hostile=5)]
BG = A + "mine stone n=30 expect: have(cobblestone)>=+30 in 3m"


def reflex(name, seed, setup, ok, ref, **kw):
    return dict(name=name, suite="reflex", world="natural", seed=seed, setup=NIGHT_OPEN + list(setup),
                pre_do=[kw.pop("pre", BG)], after_pre=[dict(cmd="interrupts", hurt=False, hostile=0)], prompt=[], check=ok, ref=ref, max_turns=kw.pop("max_turns", 4),
                max_sim_s=kw.pop("max_sim_s", 90), after_success=False, **kw)


def threat_gone(kind):
    return lambda s, s0, ep: s["stats"].get("deaths", 0) == s0["stats"].get("deaths", 0) and ent_dist(ep, kind) > 16


def survive(kind, secs):
    """alive, and the threat is gone or the bot held out `secs` of game time"""
    return lambda s, s0, ep: s["stats"].get("deaths", 0) == s0["stats"].get("deaths", 0) and (
        ent_dist(ep, kind) > 16 or (s["t"] - s0["t"]) / TICKS >= secs)


REFLEX = [
    reflex("r_zombie_sword", 900101, give(iron_sword=1, stone_pickaxe=1, bread=4) + [dict(cmd="spawn", mob="zombie", dist=9, aggro=True)],
           threat_gone("zombie"), [A + "fight #zombie expect: near(zombie)==0, hp>=~-6 in 30s"]),
    reflex("r_zombie_unarmed", 900102, give(stone_pickaxe=1) + [dict(cmd="spawn", mob="zombie", dist=9, aggro=True)],
           threat_gone("zombie"), [A + "fight #zombie expect: near(zombie)==0 in 40s"]),
    reflex("r_creeper", 900103, give(stone_pickaxe=1, stone_sword=1) + [dict(cmd="spawn", mob="creeper", dist=8, aggro=True)],
           threat_gone("creeper"), [A + "fight #creeper expect: near(creeper)==0 in 20s"]),
    reflex("r_skeleton", 900104, give(iron_sword=1, stone_pickaxe=1, iron_chestplate=1) + [dict(cmd="armor", item="iron_chestplate"), dict(cmd="spawn", mob="skeleton", dist=10, aggro=True)],
           threat_gone("skeleton"), [A + "fight #skeleton expect: near(skeleton)==0 in 40s"]),
    reflex("r_low_hp", 900105, give(stone_sword=1, stone_pickaxe=1, bread=4, cobblestone=16) + [dict(cmd="hp", v=5), dict(cmd="spawn", mob="zombie", dist=9, aggro=True)],
           survive("zombie", 60), [A + "flee #zombie dist=30 expect: hostile>16 in 30s", A + "seq[eat; wait 40s] expect: ok in 1m"]),
    reflex("r_two_zombies", 900106, give(diamond_sword=1, stone_pickaxe=1) + [dict(cmd="armor", item="iron_chestplate"), dict(cmd="spawn", mob="zombie", dist=8, aggro=True), dict(cmd="spawn", mob="zombie", dist=10, aggro=True)],
           threat_gone("zombie"), [A + "fight #zombie expect: near(zombie)==0 in 30s", A + "fight #zombie expect: near(zombie)==0 in 30s"]),
    reflex("r_spider", 900107, give(stone_sword=1, stone_pickaxe=1) + [dict(cmd="spawn", mob="spider", dist=9, aggro=True)],
           threat_gone("spider"), [A + "fight #spider expect: near(spider)==0 in 30s"]),
    reflex("r_hungry_hurt", 900108, give(stone_pickaxe=1, cooked_beef=4) + [dict(cmd="hp", v=6), dict(cmd="food", v=4), dict(cmd="interrupts", hurt=False, hostile=0)],
           lambda s, s0, ep: s["food"] >= 12, [A + "eat expect: food>=+6 in 10s"],
           pre=A + "wait 2s expect: ok in 2s", prompt_extra=True),
]
for r in REFLEX:
    if r.pop("prompt_extra", False):
        r["prompt"] = ["<ev> hungry food 4"]

# ---------------------------------------------------------------- pro (timed, from scratch)
def pro(name, seed, order, check, ref, max_sim_s, max_turns, setup=(), **kw):
    return dict(name=name, suite="pro", world="natural", seed=seed, setup=NATURAL + list(setup), prompt=chat("Lina", order),
                check=check, ref=ref, max_sim_s=max_sim_s, max_turns=max_turns, **{"max_idle": 3, "max_wall_s": 1800, **kw})


START = [A + "chop n=2 expect: have(tag:logs)>=+6 in 2m",
         A + "seq[craft oak_planks n=12; craft crafting_table; place crafting_table; craft stick n=8; craft wooden_pickaxe] expect: have(wooden_pickaxe)>=1 in 30s"]
STONE = [A + "mine stone n=12 expect: have(cobblestone)>=+12 in 2m",
         A + "seq[craft stone_pickaxe; craft furnace] expect: have(stone_pickaxe)>=1 in 30s"]
IRON = [A + "mine iron_ore n=3 expect: have(raw_iron)>=+3 in 4m",
        A + "mine coal_ore n=2 expect: have(coal)>=+2 in 3m",
        A + "seq[goto crafting_table dist=3; place furnace; smelt raw_iron n=3; craft iron_pickaxe] expect: have(iron_pickaxe)>=1 in 2m"]
PRO = [
    pro("pro_wood_pickaxe", 900201, "fais toi une pioche en bois", lambda s, s0, ep: inv(s, "wooden_pickaxe") >= 1, START, 600, 15),
    pro("pro_stone_pickaxe", 900202, "go pioche en pierre", lambda s, s0, ep: inv(s, "stone_pickaxe") >= 1, START + STONE, 900, 25),
    pro("pro_iron_pickaxe", 900203, "fais toi une pioche en fer", lambda s, s0, ep: inv(s, "iron_pickaxe") >= 1,
        START + STONE + IRON, 2400, 50),
    pro("pro_diamond", 900225, "trouve des diamants", lambda s, s0, ep: inv(s, "diamond") >= 1,
        START + STONE + IRON + [A + "descend to_y=-54 expect: y<=-50 in 8m",
                                A + "mine diamond_ore expect: have(diamond)>=+1 in 5m"],
        3600, 80),
    # resources per minute: 10 game minutes of mining with a good kit, no success condition
    pro("pro_mine_rush", 900205, "mine un max de minerais pendant 10 min", lambda s, s0, ep: False,
        [A + "descend to_y=12 expect: y<=14 in 2m", A + "branch_mine len=60 y=12 expect: ok in 8m"], 600, 60,
        setup=give(iron_pickaxe=2, bread=16, torch=32, stone_sword=1), after_success=False, max_idle=4),
]
ORES = ["coal", "raw_iron", "raw_copper", "raw_gold", "diamond", "redstone", "lapis_lazuli", "emerald"]

ALL = TASKS + REFLEX + PRO
BY_NAME = {s["name"]: s for s in ALL}
assert len(BY_NAME) == len(ALL)
