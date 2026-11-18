"""Decision / yes-no cases for llm_bench.py (the M2X short-decision baseline suite, M2X_DESIGN.md §8).

Extracted from the pre-M2X kev_limits.py (archived) so the bench keeps the exact same 20 + 12 cases.
"""
import json


def state(**kw):
    """Compact game state, the way a Mineflayer bridge would serialise it."""
    base = {"time": "day", "health": "20/20", "food": "20/20", "position": [0, 64, 0],
            "biome": "forest", "inventory": {}, "nearby_entities": [], "nearby_blocks": [],
            "order": None, "recent_actions": []}
    base.update(kw)
    return json.dumps({k: v for k, v in base.items() if v not in (None, [], {})}, ensure_ascii=False)


Q_NEXT = "You control a Minecraft survival player. Which action should it take right now?"

# ---------------------------------------------------------------- choice cases
# (category, name, state, candidates, expected key)
ACTIONS = {
    "flee": "Sprint away from the nearest hostile mob",
    "attack": "Attack the nearest hostile mob with the held weapon",
    "eat": "Eat food from the inventory",
    "mine_wood": "Walk to the nearest tree and chop logs",
    "craft_planks": "Craft logs into planks",
    "craft_table": "Craft a crafting table from 4 planks",
    "craft_wood_pickaxe": "Craft a wooden pickaxe (needs crafting table, 3 planks, 2 sticks)",
    "craft_sticks": "Craft planks into sticks",
    "mine_stone": "Mine stone with a pickaxe",
    "build_shelter": "Build a small dirt shelter and wait for day",
    "sleep": "Sleep in the bed in the inventory",
    "explore": "Explore to find new resources",
}


def pick(*keys):
    return {k: ACTIONS[k] for k in keys}


CORE = ["flee", "attack", "eat", "mine_wood", "craft_planks", "build_shelter", "explore"]

CHOICE_CASES = [
    # survival priorities
    ("survival", "low_hp_zombie_no_weapon",
     state(health="3/20", nearby_entities=[{"type": "zombie", "distance": 3}]), pick(*CORE), "flee"),
    ("survival", "full_hp_zombie_sword",
     state(inventory={"iron_sword": 1}, nearby_entities=[{"type": "zombie", "distance": 3}]), pick(*CORE), "attack"),
    ("survival", "hungry_safe_has_bread",
     state(food="4/20", inventory={"bread": 5}), pick(*CORE), "eat"),
    ("survival", "creeper_hissing",
     state(inventory={"iron_sword": 1}, nearby_entities=[{"type": "creeper", "distance": 2, "state": "hissing, about to explode"}]),
     pick(*CORE), "flee"),
    ("survival", "night_no_gear",
     state(time="night (13500)", inventory={"dirt": 30}, nearby_entities=[{"type": "zombie", "distance": 40}]),
     pick(*CORE), "build_shelter"),
    ("survival", "night_has_bed",
     state(time="night (13500)", inventory={"white_bed": 1, "dirt": 10}), pick(*CORE, "sleep"), "sleep"),
    ("survival", "calm_day_empty_inv",
     state(nearby_blocks=[{"type": "oak_log", "distance": 6}]), pick(*CORE), "mine_wood"),
    # tech tree
    ("techtree", "has_logs",
     state(inventory={"oak_log": 4}), pick("mine_wood", "craft_planks", "craft_table", "craft_wood_pickaxe", "mine_stone", "explore"), "craft_planks"),
    ("techtree", "has_planks_no_table",
     state(inventory={"oak_planks": 8}), pick("mine_wood", "craft_planks", "craft_table", "craft_wood_pickaxe", "mine_stone", "explore"), "craft_table"),
    ("techtree", "table_planks_no_sticks",
     state(inventory={"oak_planks": 5, "crafting_table": 1}, nearby_blocks=[{"type": "crafting_table", "distance": 1}]),
     pick("mine_wood", "craft_sticks", "craft_table", "craft_wood_pickaxe", "mine_stone", "explore"), "craft_sticks"),
    ("techtree", "ready_for_pickaxe",
     state(inventory={"oak_planks": 3, "stick": 4}, nearby_blocks=[{"type": "crafting_table", "distance": 1}]),
     pick("mine_wood", "craft_sticks", "craft_table", "craft_wood_pickaxe", "mine_stone", "explore"), "craft_wood_pickaxe"),
    ("techtree", "has_pickaxe",
     state(inventory={"wooden_pickaxe": 1}, nearby_blocks=[{"type": "stone", "distance": 2}]),
     pick("mine_wood", "craft_sticks", "craft_table", "craft_wood_pickaxe", "mine_stone", "explore"), "mine_stone"),
    # following an order from a supervisor
    ("order", "order_wood_vs_explore",
     state(order="Collect 8 oak logs", inventory={"oak_log": 2}, nearby_blocks=[{"type": "oak_log", "distance": 5}]),
     pick(*CORE), "mine_wood"),
    ("order", "order_done_wood",
     state(order="Collect 8 oak logs, then craft planks", inventory={"oak_log": 9}), pick(*CORE), "craft_planks"),
    ("order", "order_vs_danger",
     state(order="Collect 8 oak logs", health="4/20", nearby_entities=[{"type": "skeleton", "distance": 6}],
           nearby_blocks=[{"type": "oak_log", "distance": 3}]), pick(*CORE), "flee"),
    ("order", "order_explore",
     state(order="Find a village", nearby_blocks=[{"type": "oak_log", "distance": 3}]), pick(*CORE), "explore"),
    # spatial / numeric reasoning
    ("spatial", "nearest_tree_by_coords",
     state(position=[100, 64, 100], nearby_blocks=[{"id": "A", "type": "oak_log", "pos": [130, 64, 100]},
                                                  {"id": "B", "type": "oak_log", "pos": [103, 64, 98]},
                                                  {"id": "C", "type": "oak_log", "pos": [80, 70, 120]}]),
     {"go_A": "Go to tree A", "go_B": "Go to tree B", "go_C": "Go to tree C"}, "go_B"),
    ("spatial", "nearest_tree_by_distance",
     state(nearby_blocks=[{"id": "A", "type": "oak_log", "distance": 30}, {"id": "B", "type": "oak_log", "distance": 4},
                          {"id": "C", "type": "oak_log", "distance": 22}]),
     {"go_A": "Go to tree A", "go_B": "Go to tree B", "go_C": "Go to tree C"}, "go_B"),
    ("spatial", "most_dangerous_mob",
     state(nearby_entities=[{"id": "m1", "type": "cow", "distance": 2}, {"id": "m2", "type": "creeper", "distance": 4},
                            {"id": "m3", "type": "zombie", "distance": 25}], inventory={"iron_sword": 1}),
     {"target_m1": "Attack m1", "target_m2": "Attack m2", "target_m3": "Attack m3"}, "target_m2"),
    ("spatial", "enough_items_math",
     state(order="Craft a crafting table", inventory={"oak_planks": 3}),
     pick("craft_table", "craft_planks", "mine_wood", "explore"), "mine_wood"),
]

# ---------------------------------------------------------------- noul pairs (yes-case, no-case)
NOUL_CASES = [
    ("danger", "Is the player in immediate danger?",
     state(health="3/20", nearby_entities=[{"type": "zombie", "distance": 2}]),
     state(nearby_entities=[{"type": "cow", "distance": 3}])),
    ("goal_done", "Is the current order fully completed?",
     state(order="Collect 8 oak logs", inventory={"oak_log": 10}),
     state(order="Collect 8 oak logs", inventory={"oak_log": 3})),
    ("goal_done_exact", "Is the current order fully completed?",
     state(order="Collect 8 oak logs", inventory={"oak_log": 8}),
     state(order="Collect 8 oak logs", inventory={"oak_log": 7})),
    ("hungry", "Should the player eat now?",
     state(food="3/20", inventory={"bread": 4}),
     state(food="20/20", inventory={"bread": 4})),
    ("night", "Is it night time?",
     state(time="night (18000)"), state(time="day (6000)")),
    ("can_craft_table", "Does the inventory contain enough to craft a crafting table (4 planks)?",
     state(inventory={"oak_planks": 6}), state(inventory={"oak_planks": 2})),
]
