"""Writes catalog.json (source of truth for verbs). Edit here, then run: python make_catalog.py"""
import json
import os


def V(seg, family, args=(), kw=None, doc=""):
    a = []
    for s in args:
        n, t = s.split(":", 1)
        a.append({"name": n, "type": t})
    return {"seg": seg, "family": family, "args": a, "kw": kw or {}, "doc": doc}


def E(*xs):
    return {"enum": list(xs)}


def A(*specs):
    return [{"name": s.split(":")[0], "type": s.split(":")[1]} for s in specs]


verbs = {
    # movement
    "goto": V("act", "movement", ["target:target"], {"dist": "num"}, "path to a target, ends within dist (default 1)"),
    "follow": V("act", "movement", ["target:entity"], {"dist": "num"}, "keep within dist of an entity until stopped"),
    "flee": V("act", "movement", ["from:target"], {"dist": "num"}, "run away until dist (default 16) from the target"),
    "explore": V("act", "movement", [], {"dir": "dir", "radius": "int", "prefer": "prefer"}, "walk into unseen terrain"),
    "descend": V("act", "movement", [], {"to_y": "int", "mode": E("stairs", "shaft")}, "dig down (stairs by default)"),
    "ascend": V("act", "movement", [], {"to_y": "int"}, "staircase up (to open sky by default)"),
    "pillar_up": V("act", "movement", ["n:int"], {"block": "block"}, "jump-place n blocks under itself"),
    "bridge": V("act", "movement", ["dir:dir", "n:int"], {"block": "block"}, "sneak-place a bridge n blocks"),
    "swim_up": V("act", "movement", [], {}, "swim to the surface"),
    "look": V("act", "movement", ["target:target"], {}, "turn the head toward a target"),
    "wander": V("act", "movement", [], {"radius": "int"}, "random walk nearby"),
    # gathering
    "mine": V("act", "gathering", ["block:blockref"], {"n": "int", "near": "target", "tool": "item"},
              "find and mine n blocks (default 1), collects drops"),
    "chop": dict(V("act", "gathering", [], {"n": "int", "species": "block", "at": "blockref"},
                   "DEPRECATED (2026-11-19): use `mine <species>_log n=` ; kept only to parse old/bench streams"),
                 deprecated=True),
    "strip_mine": V("act", "gathering", ["dir:dir"], {"len": "int", "y": "int"}, "straight 1x2 tunnel"),
    "branch_mine": V("act", "gathering", [], {"len": "int", "spacing": "int", "y": "int"}, "main tunnel with side branches"),
    "dig": V("act", "gathering", ["area:box"], {}, "clear every block in a cuboid"),
    "break": V("act", "gathering", ["at:posset"], {}, "break the block(s) at positions or refs"),
    "collect": V("act", "gathering", ["item:item"], {"radius": "int"}, "pick up dropped items"),
    "harvest": V("act", "gathering", ["crop:block"], {"n": "int", "replant": E("yes", "no")}, "harvest grown crops"),
    "fish": V("act", "gathering", [], {"n": "int"}, "fish with a rod"),
    "shear": V("act", "gathering", ["target:mob"], {}, "shear a sheep"),
    "milk": V("act", "gathering", ["target:mob"], {}, "fill a bucket with milk"),
    # craft
    "craft": V("act", "craft", ["item:item"], {"n": "int"}, "craft n items (default 1), uses a nearby crafting table when needed"),
    "smelt": V("act", "craft", ["input:item"], {"n": "int", "fuel": "item"}, "furnace"),
    "blast": V("act", "craft", ["input:item"], {"n": "int", "fuel": "item"}, "blast furnace"),
    "smoke": V("act", "craft", ["input:item"], {"n": "int", "fuel": "item"}, "smoker"),
    "enchant": V("act", "craft", ["item:item"], {"level": "int"}, "enchanting table, level = slot 1-3"),
    "repair": V("act", "craft", ["item:item"], {"with": "item"}, "anvil or grindstone"),
    "brew": V("act", "craft", ["potion:name"], {"n": "int"}, "brewing stand"),
    "stonecut": V("act", "craft", ["input:item", "output:item"], {"n": "int"}, "stonecutter"),
    "smith": V("act", "craft", ["base:item", "addition:item"], {"template": "item"}, "smithing table"),
    "trade": V("act", "craft", ["with:entity", "offer:int"], {"n": "int"}, "villager trade, offer = index in the trade list"),
    # world
    "place": V("act", "world", ["block:block"], {"at": "posset", "face": "dir"}, "place block(s)"),
    "use": V("act", "world", ["item:item"], {"on": "target"},
             "right-click: hold item (air = empty hand) and use it on a block/entity"),
    "build": V("act", "world", ["plan:plan"], {"at": "pos", "facing": "dir"}, "build a saved blueprint, origin at `at`"),
    # combat / survival
    "attack": V("act", "combat", ["target:mob"], {}, "one hit"),
    "fight": V("act", "combat", ["target:mob"], {}, "melee until the target dies or until()"),
    "shoot": V("act", "combat", ["target:mob"], {"n": "int"}, "bow/crossbow"),
    "shield": V("act", "combat", [], {"dur": "duration"}, "raise the shield"),
    "retreat": V("act", "combat", [], {"to": "target"}, "back off from the fight (to a target or away)"),
    "avoid": V("act", "combat", ["target:mob"], {"radius": "int"}, "keep away from it while doing other things, until stopped"),
    "eat": V("act", "combat", [], {"food": "item"}, "eat (best food by default)"),
    "sleep": V("act", "combat", [], {"at": "target"}, "use a bed"),
    "equip_best": V("act", "combat", [], {"slot": E("armor", "weapon", "tool")}, "equip best gear"),
    "set_spawn": V("act", "combat", [], {"at": "target"}, "set respawn point (bed / anchor)"),
    "water_bucket_save": V("act", "combat", [], {}, "place water under itself while falling"),
    "extinguish": V("act", "combat", [], {}, "put out fire on itself"),
    # inventory
    "equip": V("act", "inventory", ["item:item"], {"slot": E("hand", "offhand", "head", "chest", "legs", "feet")}, "hold or wear"),
    "drop": V("act", "inventory", ["item:item"], {"n": "int"}, "throw items"),
    "store": V("act", "inventory", [], {"chest": "chest", "filter": "item_list", "keep": "item_list"}, "put items into a chest"),
    "take": V("act", "inventory", ["item:item"], {"n": "int", "chest": "chest"}, "take items from a chest"),
    "sort": V("act", "inventory", [], {"chest": "chest"}, "compact the inventory, or sort a chest"),
    "toss_junk": V("act", "inventory", [], {"keep": "item_list"}, "drop items not on the keep list"),
    # farm
    "plant": V("act", "farm", ["seed:item"], {"at": "posset"}, "plant on farmland"),
    "bonemeal": V("act", "farm", ["target:target"], {}, "use bone meal"),
    "breed": V("act", "farm", ["target:mob"], {"n": "int"}, "feed pairs of animals"),
    "lead": V("act", "farm", ["target:mob"], {}, "attach a lead"),
    "tame": V("act", "farm", ["target:mob"], {}, "tame (wolf, cat, horse...)"),
    "feed": V("act", "farm", ["target:mob", "item:item"], {}, "give food to an animal"),
    # social (also usable inside seq)
    "say": V("act", "social", ["text:text"], {}, "public chat"),
    "whisper": V("act", "social", ["to:entity", "text:text"], {}, "private message"),
    "give": V("act", "social", ["to:entity", "item:item"], {"n": "int"}, "walk to a player and toss items"),
    "come_to": V("act", "social", ["to:entity"], {"dist": "num"}, "go next to a player"),
    # meta actions
    "wait": V("act", "meta", ["dur:duration"], {}, "do nothing"),
    "stop": V("act", "meta", [], {}, "stop the running action"),
    # queries <q>
    "recall": V("q", "query", ["query:query"], {"n": "int"}, "relevant memories"),
    "find": V("q", "query", ["item:item"], {"in": E("chests", "world", "any"), "n": "int"},
              "known chests / places holding or having it"),
    "recipe": V("q", "query", ["item:item"], {}, "recipes (like the recipe book)"),
    "scan": V("q", "query", [], {"radius": "int", "filter": "query"}, "visible blocks and entities around"),
    "materials": V("q", "query", ["plan:plan"], {}, "materials of a blueprint and what is missing"),
    "path_cost": V("q", "query", ["target:target"], {}, "distance, estimated time, obstacles"),
    # meta <meta>
    "note": V("meta", "memory", ["text:text"], {"key": "name"}, "long-term memory line"),
    "mark": V("meta", "memory", ["name:name"], {"at": "target"}, "remember a place as @name (here by default)"),
    "forget": V("meta", "memory", ["key:name"], {}, "delete a note, place, routine or blueprint"),
    "keep": V("meta", "memory", ["items:item_list"], {}, "set the keep list (toss_junk)"),
    "save_routine": V("meta", "memory", ["name:name", "body:stmt"], {}, "save a statement, run it with `routine name`"),
    "project": {"seg": "meta", "family": "project", "doc": "persistent project stack", "sub": {
        "new": {"args": A("name:name"), "kw": {"goal": "text"}},
        "focus": {"args": A("name:name"), "kw": {}},
        "done": {"args": A("name:name"), "kw": {}},
        "drop": {"args": A("name:name"), "kw": {"reason": "text"}}}},
    "milestone": {"seg": "meta", "family": "project", "doc": "milestones of a project; done_when checked by code", "sub": {
        "add": {"args": A("name:name", "text:text"), "kw": {"project": "name", "done_when": "cond"}},
        "done": {"args": A("name:name"), "kw": {}}}},
    "task": {"seg": "meta", "family": "project", "doc": "small free-form tasks", "sub": {
        "add": {"args": A("text:text"), "kw": {"project": "name"}},
        "done": {"args": A("i:int"), "kw": {}}}},
}


def P(args=(), kw=None, doc="", req=()):
    v = V("prim", "blueprint", args, kw, doc)
    if req:
        v["req_kw"] = list(req)
    return v


prims = {
    "palette": {"seg": "prim", "family": "blueprint", "args": [], "kw": {}, "doc": "KEY=BLOCK pairs, KEY = one letter a-z"},
    "fill": P(["block:pblock", "box:box"], {}, "solid cuboid"),
    "hollow": P(["block:pblock", "box:box"], {}, "shell: floor, walls, ceiling"),
    "clear": P(["box:box"], {}, "air"),
    "floor": P(["block:pblock", "box:box"], {}, "fill with a single-height box"),
    "wall": P(["block:pblock", "from:pos", "to:pos"], {"h": "int"}, "vertical wall between two points, h blocks high", ["h"]),
    "room": P(["block:pblock", "box:box"], {"floor": "pblock", "door": "dir", "roof": E("flat", "gable", "hip", "none")},
              "walls + floor + roof + door gap"),
    "roof": P(["style:roofstyle", "block:pblock", "box:box"], {"axis": E("x", "z"), "overhang": "int"}, "roof over the box"),
    "pillar": P(["block:pblock", "at:pos"], {"h": "int"}, "column", ["h"]),
    "stairs": P(["block:pblock", "from:pos", "to:pos"], {}, "staircase, one block up per step"),
    "window": P(["block:pblock", "box:box"], {}, "replace with the window block"),
    "door": P(["block:pblock", "at:pos"], {"facing": "dir"}, "door, 2 high"),
    "layer": P(["rows:rows"], {"y": "int"},
               "top-down grid: one string per z row (north->south), one char per x; letter = palette key, . = air, _ = keep",
               ["y"]),
    "mirror": P(["axis:axis"], {}, "mirror everything before it around the plan's middle"),
}

types = {
    "item": "item id or tag:<item tag>", "block": "block id or tag:<block tag>", "blockref": "block, tag or $b ref",
    "pblock": "block id or palette key (inside a blueprint)", "mob": "mob kind (zombie) or entity",
    "entity": "#kind, #player.NAME or $e ref", "chest": "$c ref, $b ref, @place or pos",
    "target": "pos | @place | #entity | $ref | front | below | above | block/item id or tag (nearest known)",
    "pos": "(x,y,z), coords absolute or ~relative", "posset": "pos | [pos,...] | box | $b ref | front | below | above",
    "box": "((x,y,z),(x,y,z)) inclusive", "dir": "north | south | east | west | up | down", "axis": "x | z",
    "roofstyle": "flat | gable | hip", "rows": "[\"...\", ...]", "int": "integer", "num": "integer or decimal",
    "duration": "30s, 2m, 1h", "text": "\"quoted string\"", "query": "\"quoted string\" or a bare name",
    "name": "new identifier [a-z0-9_]", "plan": "name of a saved blueprint",
    "prefer": "unexplored | biome id | block id or tag",
    "item_list": "item or [item,...]", "cond": "condition", "stmt": "statement, takes the rest of the line",
}

cat = {
    "version": "3.0",
    "types": types,
    "action_kw": {"timeout": "duration", "max": "int"},
    "flags": ["night", "day", "rain", "thunder", "inv_full", "idle", "in_water", "in_lava", "on_fire", "sky", "ok"],
    "metrics": ["hp", "food", "sat", "xp", "armor", "air", "y", "light", "time", "free_slots", "hostile", "chests"],
    "arg_metrics": {"have": "item", "dist": "target", "near": "mob", "stored": "item", "built": "plan"},
    "cmps": ["<=", ">=", "==", "!=", "<", ">"],
    "dirs": ["north", "south", "east", "west", "up", "down"],
    "spots": ["front", "below", "above"],
    "ref_caps": {"b": 64, "e": 32, "c": 64},
    "moods": ["neutral", "surprised", "happy", "hyped", "proud", "annoyed", "frustrated", "disgusted", "worried",
              "bored", "amused"],
    "segments": {
        "code": ["<sys>", "</sys>", "<world>", "</world>", "<obs>", "</obs>", "<d>", "<res>", "<res q>", "<chat", "<ev>", "<mood"],
        "model": ["<think>", "<act>", "<q>", "<meta>", "<say>", "<say @", "<eot>"]},
    "results": ["ok", "partial", "failed", "interrupted", "invalid"],
    "causes": ["no_target_known", "no_path", "unreachable", "timeout", "missing_items", "missing_tool", "tool_too_weak",
               "inventory_full", "until", "interrupted", "danger", "died", "invalid", "server_refused"],
    "verbs": verbs,
    "prims": prims,
}

if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "catalog.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(cat, f, indent=1)
    print(len(verbs), "verbs", len(prims), "prims")
