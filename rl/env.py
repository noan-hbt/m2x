"""Vectorized RL environment over the M2X simulator (no LLM).

The agent picks one macro-action from a fixed menu (DSL lines run by the Rust sim) and gets
reward for first-time achievements along the tech tree (wood -> stone -> iron -> diamond).

    env = VecEnv(n=64, seed=0)
    obs = env.reset()                 # np.ndarray [n, OBS_DIM]
    obs, rew, done, info = env.step(actions)
"""
import json, math, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "dsl"))
# m2x_sim is built into sim/.venv; append so the running venv (torch) keeps priority.
sys.path.append(os.path.join(ROOT, "sim", ".venv", "Lib", "site-packages"))
import parse  # noqa: E402
import m2x_sim  # noqa: E402

EXP = " expect: ok in 600s"
WOODS = ["oak", "birch", "spruce", "jungle", "acacia", "dark_oak", "cherry", "mangrove", "pale_oak"]

# --- action menu -------------------------------------------------------------------------------
# Each entry: (name, dsl or callable(state, obs_text) -> dsl|None). None = invalid -> no-op penalty.


def _planks(st, _):
    for w in WOODS:
        if st["inv"].get(f"{w}_log", 0) > 0:
            return f"craft {w}_planks n=4"
    return None


def _hostile(st, txt):
    for typ in HOSTILES:
        if re.search(rf"^\$e\d+ {typ} ", txt, re.M):
            return typ
    return None


def _fight_hostile(st, txt):
    t = _hostile(st, txt)
    return f"fight #{t}" if t else None


def _flee_hostile(st, txt):
    t = _hostile(st, txt)
    return f"flee #{t} dist=20" if t else None


def _bed(st, _):
    return "sleep" if st.get("night") else None


ACTIONS = [
    # gathering
    ("mine_log", "mine tag:logs n=4"),
    ("mine_stone", "mine stone n=4"),
    ("mine_deepslate", "mine deepslate n=4"),
    ("mine_coal", "mine tag:coal_ores n=3"),
    ("mine_iron", "mine tag:iron_ores n=3"),
    ("mine_gold", "mine tag:gold_ores n=3"),
    ("mine_diamond", "mine tag:diamond_ores n=2"),
    ("mine_redstone", "mine tag:redstone_ores n=2"),
    ("mine_sand", "mine sand n=4"),
    ("mine_table", "mine crafting_table"),
    ("mine_furnace", "mine furnace"),
    # movement
    ("explore", "explore"),
    ("descend_12", "descend to_y=12"),
    ("descend_m54", "descend to_y=-54"),
    ("shaft_m54", "descend to_y=-54 mode=shaft"),
    ("ascend", "ascend"),
    ("branch_mine", "branch_mine len=24 spacing=3"),
    ("strip_n", "strip_mine north len=24"),
    ("strip_e", "strip_mine east len=24"),
    # crafting
    ("craft_planks", _planks),
    ("craft_stick", "craft stick n=4"),
    ("craft_table", "craft crafting_table"),
    ("craft_wood_pick", "craft wooden_pickaxe"),
    ("craft_wood_sword", "craft wooden_sword"),
    ("craft_stone_pick", "craft stone_pickaxe"),
    ("craft_stone_sword", "craft stone_sword"),
    ("craft_stone_axe", "craft stone_axe"),
    ("craft_furnace", "craft furnace"),
    ("craft_torch", "craft torch n=4"),
    ("craft_iron_pick", "craft iron_pickaxe"),
    ("craft_iron_sword", "craft iron_sword"),
    ("craft_iron_helmet", "craft iron_helmet"),
    ("craft_iron_chest", "craft iron_chestplate"),
    ("craft_iron_legs", "craft iron_leggings"),
    ("craft_iron_boots", "craft iron_boots"),
    ("craft_shield", "craft shield"),
    ("craft_bucket", "craft bucket"),
    ("craft_bed", "craft white_bed"),
    ("craft_gold_apple", "craft golden_apple"),
    ("craft_dia_pick", "craft diamond_pickaxe"),
    ("craft_dia_sword", "craft diamond_sword"),
    ("craft_dia_helmet", "craft diamond_helmet"),
    ("craft_dia_chest", "craft diamond_chestplate"),
    ("craft_dia_legs", "craft diamond_leggings"),
    ("craft_dia_boots", "craft diamond_boots"),
    # stations / smelting
    ("place_table", "place crafting_table"),
    ("place_furnace", "place furnace"),
    ("place_bed", "place white_bed"),
    ("smelt_iron", "smelt raw_iron n=3"),
    ("smelt_gold", "smelt raw_gold n=3"),
    ("cook_beef", "smelt beef n=3"),
    ("cook_pork", "smelt porkchop n=3"),
    ("cook_mutton", "smelt mutton n=3"),
    ("cook_chicken", "smelt chicken n=3"),
    # survival / combat
    ("eat", "eat"),
    ("sleep", _bed),
    ("equip_best", "equip_best"),
    ("fight_hostile", _fight_hostile),
    ("flee_hostile", _flee_hostile),
    ("hunt_cow", "fight #cow"),
    ("hunt_pig", "fight #pig"),
    ("hunt_sheep", "fight #sheep"),
    ("hunt_chicken", "fight #chicken"),
    ("wait", "wait 20s"),
]
N_ACTIONS = len(ACTIONS)
HOSTILES = ["creeper", "zombie", "skeleton", "spider"]
PASSIVES = ["cow", "pig", "sheep", "chicken"]

# --- observation -------------------------------------------------------------------------------
ITEMS = [
    "logs", "planks", "stick", "crafting_table", "wooden_pickaxe", "wooden_sword", "cobblestone",
    "cobbled_deepslate", "stone_pickaxe", "stone_sword", "stone_axe", "coal", "furnace", "torch", "raw_iron",
    "iron_ingot", "iron_pickaxe", "iron_sword", "iron_helmet", "iron_chestplate", "iron_leggings", "iron_boots",
    "shield", "bucket", "raw_gold", "gold_ingot", "apple", "golden_apple", "diamond", "diamond_pickaxe",
    "diamond_sword", "diamond_helmet", "diamond_chestplate", "diamond_leggings", "diamond_boots", "white_wool",
    "white_bed", "beef", "porkchop", "mutton", "chicken", "cooked_beef", "cooked_porkchop", "cooked_mutton",
    "cooked_chicken", "rotten_flesh", "redstone", "sand",
]
SEEN_BLOCKS = {  # obs block name regex -> feature slot
    "log": r"_log$", "stone": r"^stone$", "deepslate": r"^deepslate$", "coal": r"coal_ore$",
    "iron": r"iron_ore$", "gold": r"gold_ore$", "diamond": r"diamond_ore$", "redstone": r"redstone_ore$",
    "sand": r"^sand$", "water": r"^water$", "lava": r"^lava$", "table": r"^crafting_table$", "furnace": r"^furnace$",
}
STATUSES = ["ok", "failed", "interrupted", "invalid", "noop", "died"]
OBS_DIM = len(ITEMS) + 2 * len(SEEN_BLOCKS) + 2 * (len(HOSTILES) + len(PASSIVES)) + 12 + len(STATUSES) + N_ACTIONS

# --- achievements (first time only) -------------------------------------------------------------
# name -> (reward, test(state_inv_max)) ; tier rewards grow along the tech tree
ACH = [
    ("log", 1, lambda h: h["logs"] >= 1), ("planks", 1, lambda h: h["planks"] >= 1),
    ("stick", 1, lambda h: h["stick"] >= 1), ("crafting_table", 1, lambda h: h["crafting_table"] >= 1),
    ("wooden_pickaxe", 2, lambda h: h["wooden_pickaxe"] >= 1), ("wooden_sword", 1, lambda h: h["wooden_sword"] >= 1),
    ("cobblestone", 2, lambda h: h["cobblestone"] + h["cobbled_deepslate"] >= 1),
    ("stone_pickaxe", 3, lambda h: h["stone_pickaxe"] >= 1), ("stone_sword", 2, lambda h: h["stone_sword"] >= 1),
    ("coal", 2, lambda h: h["coal"] >= 1), ("furnace", 3, lambda h: h["furnace"] >= 1),
    ("torch", 2, lambda h: h["torch"] >= 1), ("raw_iron", 4, lambda h: h["raw_iron"] >= 1),
    ("iron_ingot", 5, lambda h: h["iron_ingot"] >= 1), ("iron_pickaxe", 8, lambda h: h["iron_pickaxe"] >= 1),
    ("iron_sword", 5, lambda h: h["iron_sword"] >= 1), ("shield", 4, lambda h: h["shield"] >= 1),
    ("bucket", 4, lambda h: h["bucket"] >= 1),
    ("iron_armor_1", 5, lambda h: h["iron_helmet"] + h["iron_chestplate"] + h["iron_leggings"] + h["iron_boots"] >= 1),
    ("iron_armor_4", 10, lambda h: min(h["iron_helmet"], h["iron_chestplate"], h["iron_leggings"], h["iron_boots"]) >= 1),
    ("raw_gold", 4, lambda h: h["raw_gold"] >= 1), ("gold_ingot", 4, lambda h: h["gold_ingot"] >= 1),
    ("diamond", 15, lambda h: h["diamond"] >= 1), ("diamond_pickaxe", 20, lambda h: h["diamond_pickaxe"] >= 1),
    ("diamond_sword", 15, lambda h: h["diamond_sword"] >= 1),
    ("diamond_armor_1", 15, lambda h: h["diamond_helmet"] + h["diamond_chestplate"] + h["diamond_leggings"] + h["diamond_boots"] >= 1),
    ("diamond_armor_4", 40, lambda h: min(h["diamond_helmet"], h["diamond_chestplate"], h["diamond_leggings"], h["diamond_boots"]) >= 1),
    ("food", 1, lambda h: h["beef"] + h["porkchop"] + h["mutton"] + h["chicken"] >= 1),
    ("cooked_food", 3, lambda h: h["cooked_beef"] + h["cooked_porkchop"] + h["cooked_mutton"] + h["cooked_chicken"] >= 1),
    ("bed", 4, lambda h: h["white_bed"] >= 1),
]
ACH_NAMES = [a[0] for a in ACH]
DEATH_PENALTY = 10.0
NOOP_PENALTY = 0.02


def item_counts(inv):
    h = {k: 0 for k in ITEMS}
    for k, v in inv.items():
        if k.endswith("_log") or k.endswith("_wood"):
            h["logs"] += v
        elif k.endswith("_planks"):
            h["planks"] += v
        elif k in h:
            h[k] += v
    return h


_ast_cache = {}


def to_ast(dsl):
    a = _ast_cache.get(dsl)
    if a is None:
        p = parse.parse_segment("<act> " + dsl + EXP, None)
        a = json.dumps(p["ast"]) if p["ok"] else ""
        _ast_cache[dsl] = a
    return a or None


# validate static actions once
for _n, _a in ACTIONS:
    if isinstance(_a, str) and to_ast(_a) is None:
        raise SystemExit(f"bad DSL in menu: {_n}: {parse.parse_segment('<act> ' + _a + EXP, None)}")

_ent_re = re.compile(r"^\$e\d+ (\w+) (\d+)m", re.M)
_blk_re = re.compile(r"^\$b\d+ (\w+) (\d+)m [^(]*\((-?\d+),(-?\d+),(-?\d+)\)(?: x(\d+))?", re.M)


class VecEnv:
    def __init__(self, n=64, seed=0, max_steps=300, max_days=3.0):
        self.n, self.seed0, self.max_steps = n, seed, max_steps
        self.max_ticks = int(max_days * 24000)
        self.next_seed = seed
        self.sims = m2x_sim.VecSim([self._new_seed() for _ in range(n)])
        self.steps = np.zeros(n, np.int32)
        self.got = [set() for _ in range(n)]
        self.t0 = [0] * n
        self.last_status = ["ok"] * n
        self.last_action = [-1] * n
        self.deaths0 = [0] * n
        self.ep_ret = np.zeros(n, np.float32)
        self.ep_seed = [0] * n
        self.hist = [[] for _ in range(n)]
        self.record = True
        self._states = [None] * n
        self._texts = [""] * n

    def _new_seed(self):
        s = self.next_seed
        self.next_seed += 1
        return s

    def _refresh(self, idx):
        texts = self.sims.obs()
        for i in idx:
            self._texts[i] = texts[i]
            self._states[i] = json.loads(self.sims.get(i).state())

    def _reset_one(self, i):
        self.ep_seed[i] = self._new_seed()
        self.sims.set(i, m2x_sim.Sim(self.ep_seed[i]))
        self.hist[i] = []
        self.steps[i] = 0
        self.got[i] = set()
        self.last_status[i] = "ok"
        self.last_action[i] = -1
        self.ep_ret[i] = 0

    def reset(self):
        for i in range(self.n):
            self._reset_one(i)
        self._refresh(range(self.n))
        for i in range(self.n):
            self.t0[i] = self._states[i]["t"]
            self.deaths0[i] = self._states[i]["stats"].get("deaths", 0)
        return np.stack([self._featurize(i) for i in range(self.n)])

    def _featurize(self, i):
        st, txt = self._states[i], self._texts[i]
        f = []
        h = item_counts(st["inv"])
        f += [math.log1p(h[k]) / 3 for k in ITEMS]
        near = {k: 99.0 for k in SEEN_BLOCKS}
        cnt = {k: 0 for k in SEEN_BLOCKS}
        blk_part = txt.split("\nblocks", 1)[-1].split("\nentities", 1)[0]
        for m in _blk_re.finditer(blk_part):
            name, d = m.group(1), float(m.group(2))
            for k, rx in SEEN_BLOCKS.items():
                if re.search(rx, name):
                    near[k] = min(near[k], d)
                    cnt[k] += int(m.group(6) or 1)
        for k in SEEN_BLOCKS:
            f += [1.0 if near[k] < 99 else 0.0, 1.0 - min(near[k], 64) / 64]
        ent = {k: 99.0 for k in HOSTILES + PASSIVES}
        ent_part = txt.split("\nentities", 1)[-1]
        for m in _ent_re.finditer(ent_part):
            if m.group(1) in ent:
                ent[m.group(1)] = min(ent[m.group(1)], float(m.group(2)))
        for k in HOSTILES + PASSIVES:
            f += [1.0 if ent[k] < 99 else 0.0, 1.0 - min(ent[k], 32) / 32]
        y = st["pos"][1]
        tod = st["tod"] % 24000 / 24000
        armor = sum(1 for a in st["armor"] if a)
        f += [st["hp"] / 20, st["food"] / 20, st["sat"] / 20, math.sin(2 * math.pi * tod),
              math.cos(2 * math.pi * tod), 1.0 if st["night"] else 0.0, min(st["hostile"], 32) / 32,
              (y - 64) / 64, 1.0 if y < 16 else 0.0, st["light"] / 15, armor / 4,
              (st["t"] - self.t0[i]) / self.max_ticks]
        f += [1.0 if self.last_status[i] == s else 0.0 for s in STATUSES]
        a = [0.0] * N_ACTIONS
        if self.last_action[i] >= 0:
            a[self.last_action[i]] = 1.0
        f += a
        return np.asarray(f, np.float32)

    def action_dsl(self, i, a):
        spec = ACTIONS[a][1]
        dsl = spec(self._states[i], self._texts[i]) if callable(spec) else spec
        return to_ast(dsl) if dsl else None

    def step(self, actions):
        segs = [self.action_dsl(i, int(a)) for i, a in enumerate(actions)]
        outs = self.sims.run(segs)
        self._refresh(range(self.n))
        rew = np.zeros(self.n, np.float32)
        done = np.zeros(self.n, bool)
        infos = [None] * self.n
        for i in range(self.n):
            st = self._states[i]
            self.steps[i] += 1
            self.last_action[i] = int(actions[i])
            if outs[i] is None:
                self.last_status[i] = "noop"
                res = "noop"
                rew[i] -= NOOP_PENALTY
            else:
                o = json.loads(outs[i])
                res = o.get("res") or o.get("status", "")
                self.last_status[i] = o.get("status", "ok") if o.get("status") in STATUSES else "failed"
                if o.get("status") != "ok":
                    rew[i] -= NOOP_PENALTY
            h = item_counts(st["inv"])
            for name, r, test in ACH:
                if name not in self.got[i] and test(h):
                    self.got[i].add(name)
                    rew[i] += r
            if self.record:
                self.hist[i].append([ACTIONS[int(actions[i])][0], res, round(float(rew[i]), 2)])
            died = st["stats"].get("deaths", 0) > self.deaths0[i]
            if died:
                self.last_status[i] = "died"
                rew[i] -= DEATH_PENALTY
            self.ep_ret[i] += rew[i]
            if died or self.steps[i] >= self.max_steps or st["t"] - self.t0[i] >= self.max_ticks:
                done[i] = True
                infos[i] = {"ret": float(self.ep_ret[i]), "len": int(self.steps[i]), "died": died,
                            "ach": sorted(self.got[i]), "days": (st["t"] - self.t0[i]) / 24000,
                            "seed": self.ep_seed[i], "hist": self.hist[i]}
        obs = []
        reset_idx = [i for i in range(self.n) if done[i]]
        for i in reset_idx:
            self._reset_one(i)
        if reset_idx:
            self._refresh(reset_idx)
            for i in reset_idx:
                self.t0[i] = self._states[i]["t"]
                self.deaths0[i] = self._states[i]["stats"].get("deaths", 0)
        for i in range(self.n):
            obs.append(self._featurize(i))
        return np.stack(obs), rew, done, infos
