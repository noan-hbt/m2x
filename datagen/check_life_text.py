"""Text checks for generated episodes (life_* families): catches what the sim cannot see.

Usage: sim/.venv/Scripts/python datagen/check_life_text.py runs/life_farm/test.jsonl [--examples 3]

Flags, per episode:
  en_id      an English item/mob id inside <think>/<say> (game ids belong in <act> only; say "pommes de terre")
  meta       the model talks about its own machinery (fiche, commande, action, coordonnee, slot, offre 0, drop, "(s)")
  repeat     the same <think> line twice in one episode (a thought must fit its step)
  say_auto   a <say> in an episode with no player message (nobody to talk to)
  num_miss   a number from the player's order appears in no <act> line (quantity ignored?)
Corpus-wide:
  hot_think  one <think> string used in > 3 % of episodes (template too narrow)
  hot_say    one <say> string used in > 8 % of episodes
Exit code 1 when any per-episode flag rate is above 2 % or any hot line exists.
"""
import argparse
import collections
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# ids that are also plain French words (or accepted slang) are not flagged
FR_OK = {"melon", "cobble", "lapis", "carrot_on_a_stick", "bucket", "trident", "piston", "lava", "redstone", "creeper",
         "zombie", "enderman", "slime", "spider", "golem", "villager", "pillager", "netherite", "obsidian", "diamond",
         "gg", "ok", "crafter", "stop", "go", "bow", "tnt", "torch", "furnace", "shield", "chest", "blaze", "anvil", "potion"}
META = re.compile(r"\b(fiche|commande|coordonn[ée]e?s?|slot|offre \d|drop|the sim|simulat\w*|expect|obs|inventaire affich\w*)\b|\(s\)",
                  re.I)


def game_ids():
    d = json.load(open(os.path.join(ROOT, "sim", "data", "mc.json"), encoding="utf8"))
    ids = {i["name"] for i in d["items"]} | {b["name"] for b in d["blocks"]} | {m[0] for m in d["mobs"]}
    plur = {x + "s" for x in ids if not x.endswith("s")} | {x + "es" for x in ids if x.endswith("o")}
    return {x for x in ids | plur if len(x) > 2} - FR_OK


def lines(stream, tag):
    return [m.group(1).strip() for m in re.finditer(rf"^<{tag}[^>]*>\s?(.*)$", stream, re.M)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--examples", type=int, default=3)
    a = ap.parse_args()
    ids = game_ids()
    eps = [json.loads(x) for x in open(a.path, encoding="utf8") if x.strip()]
    flags = collections.defaultdict(list)
    th_count, say_count = collections.Counter(), collections.Counter()
    for e in eps:
        s = e["stream"]
        kind = (e.get("task") or {}).get("kind", "?")
        th, says, chats, acts = lines(s, "think"), lines(s, "say"), lines(s, "chat"), lines(s, "act")
        for t in set(th):
            th_count[t] += 1
        for t in set(says):
            if t:
                say_count[t] += 1
        txt = " | ".join(th + says)
        hit = sorted({w for w in re.findall(r"[a-z_]+", txt.lower()) if w in ids})
        if hit:
            flags["en_id"].append((kind, ", ".join(hit[:4]) + " :: " + txt[:160]))
        m = META.search(txt)
        if m:
            flags["meta"].append((kind, f"'{m.group(0)}' :: " + txt[:160]))
        dup = [t for t, c in collections.Counter(th).items() if c > 1]
        if dup:
            flags["repeat"].append((kind, dup[0][:160]))
        if says and not chats and any(says):
            flags["say_auto"].append((kind, says[0][:160]))
        if chats:
            nums = set(re.findall(r"\b\d+\b", chats[0]))
            act_txt = " ".join(acts)
            miss = [n for n in nums if not re.search(rf"(?<![\d,.(-]){n}\b", act_txt)]
            if miss:
                flags["num_miss"].append((kind, f"{miss} :: {chats[0][:80]} -> {act_txt[:100]}"))
    n = len(eps)
    bad = False
    print(f"{a.path}: {n} episodes")
    for k in ("en_id", "meta", "repeat", "say_auto", "num_miss"):
        rate = len(flags[k]) / max(1, n)
        bad |= rate > 0.02
        by = collections.Counter(kd for kd, _ in flags[k]).most_common(4)
        print(f"  {k:9s} {len(flags[k]):5d} ({rate:6.1%})  top kinds {by}")
        for kd, ex in flags[k][:a.examples]:
            print(f"      [{kd}] {ex}")
    for name, cnt, lim in (("hot_think", th_count, 0.03), ("hot_say", say_count, 0.08)):
        hot = [(t, c) for t, c in cnt.most_common(5) if c / max(1, n) > lim]
        bad |= bool(hot)
        print(f"  {name:9s} {len(hot)} line(s) above {lim:.0%}" + "".join(f"\n      {c:4d}x {t[:120]}" for t, c in hot))
    print(f"  distinct think {len(th_count)}, distinct say {len(say_count)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
