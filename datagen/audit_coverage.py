"""Coverage audit: what M2X can learn from the current data, and what is missing.

    python datagen/audit_coverage.py [--glob "data/gen/*.jsonl"] [--out results/coverage.md]

Sections: recipes (plannable by the Expert from scratch vs used in data), verbs (DSL catalog vs implemented in
sim / executor vs used), behaviour stats over all episodes (first acts, wood obsession, chat replies, thoughts,
results, situations), and suspicious episodes (order with no reaction, etc.).
"""
import argparse
import collections
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "dsl"))
from expert import MC, RECIPES, SMELT, SOURCES, Unplannable, canon, plan  # noqa: E402
from parse import VERBS  # noqa: E402

HOSTILE = {"zombie", "skeleton", "creeper", "spider", "husk", "drowned", "stray", "witch", "enderman", "slime",
           "cave_spider", "phantom", "pillager", "zombie_villager"}
WOOD = re.compile(r"_(log|planks)$")


def implemented():
    src = open(os.path.join(ROOT, "sim", "src", "actions.rs"), encoding="utf-8").read()
    sim = set(re.findall(r'"([a-z_]+)"\s*(?:\|[^=]*)?=>', src))
    for m in re.findall(r'((?:"[a-z_]+"\s*\|\s*)+"[a-z_]+")\s*=>', src):
        sim |= set(re.findall(r'"([a-z_]+)"', m))
    js = open(os.path.join(ROOT, "executor", "executor.js"), encoding="utf-8").read()
    ex = set(re.findall(r"case '([a-z_]+)'", js))
    return sim, ex


def parse_inv(line):
    inv = {}
    body = line[4:].split(";")[0].strip()
    if body == "-":
        return inv
    for part in body.split(","):
        p = part.strip().rsplit(" ", 1)
        if len(p) == 2 and p[1].isdigit():
            inv[p[0]] = int(p[1])
    return inv


def act_verbs(act):
    """Verbs inside one <act> line (top verb + verbs inside seq/if/routine bodies)."""
    body = act.split(" expect:")[0]
    return re.findall(r"(?:^|[;{(]\s*|\bthen\s+|\bseq\s+)([a-z_]+)\b", body)


def recipes_section(used_craft, used_smelt):
    outs = sorted({r["out"] for r in MC["recipes"]})
    ok, bad = [], collections.Counter()
    why = {}
    for it in outs:
        try:
            plan({}, it, 1)
            ok.append(it)
        except Unplannable as e:
            m = re.search(r"no way to get (\S+)", str(e))
            k = m.group(1) if m else "recursion"
            bad[k] += 1
            why[it] = k
        except Exception as e:   # noqa: BLE001
            bad[type(e).__name__] += 1
            why[it] = type(e).__name__
    L = ["## Recettes", "",
         f"- Objets fabricables dans mc.json : **{len(outs)}**",
         f"- Planifiables par l'Expert depuis un inventaire vide : **{len(ok)}** ({len(ok) / len(outs):.0%})",
         f"- Fabriqués au moins une fois dans les données : **{len(used_craft)}** "
         f"({len(used_craft & set(outs))} distincts parmi les recettes)",
         f"- Fondus dans les données : {dict(used_smelt.most_common())}",
         f"- Planifiables mais jamais vus : **{len(set(ok) - used_craft)}**", "",
         "Ressources de base qui bloquent le plus de recettes (aucune source dans `expert.SOURCES`/`SMELT`) :", "",
         "| ressource manquante | recettes bloquées |", "|---|---|"]
    for k, n in bad.most_common(30):
        L.append(f"| {k} | {n} |")
    imp = ["bucket", "shield", "bed", "white_bed", "iron_pickaxe", "iron_sword", "iron_axe", "iron_helmet",
           "iron_chestplate", "iron_leggings", "iron_boots", "diamond_pickaxe", "diamond_sword", "bow", "arrow",
           "fishing_rod", "shears", "flint_and_steel", "compass", "clock", "map", "furnace", "blast_furnace",
           "smoker", "chest", "barrel", "ladder", "oak_door", "oak_fence", "oak_stairs", "oak_slab", "torch",
           "lantern", "bread", "cake", "golden_apple", "glass", "glass_pane", "bookshelf", "enchanting_table",
           "anvil", "hopper", "rail", "minecart", "boat", "oak_boat", "stone_bricks", "campfire", "composter",
           "crafting_table", "paper", "book", "bowl", "mushroom_stew", "lead", "painting", "item_frame",
           "armor_stand", "brewing_stand", "cauldron", "iron_bars", "iron_door", "redstone_torch", "lever",
           "piston", "tnt", "shield", "leather_chestplate", "white_wool", "chain"]
    L += ["", "Recettes importantes en survie :", "", "| objet | planifiable | vu dans les données | bloqué par |",
          "|---|---|---|---|"]
    for it in dict.fromkeys(imp):
        if it not in outs and it not in SMELT:
            L.append(f"| {it} | (pas dans mc.json) | | |")
            continue
        L.append(f"| {it} | {'oui' if it in ok else 'non'} | {'oui' if it in used_craft else '**non**'} | "
                 f"{why.get(it, '')} |")
    return L, set(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default=os.path.join(ROOT, "data", "gen", "*.jsonl"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "coverage.md"))
    a = ap.parse_args()

    files = sorted(glob.glob(a.glob))
    per_file = {}
    verbs, first_act, crafted, smelted = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    res_codes, fams, kinds = collections.Counter(), collections.Counter(), collections.Counter()
    thinks, says, chats = collections.Counter(), collections.Counter(), collections.Counter()
    sit = collections.Counter()
    chop_total = chop_with_wood = 0
    chat_turns = chat_replied = 0
    after_fail = after_fail_same = after_fail_chop = 0
    no_react, no_react_ex = 0, []
    n_ep = n_turns = 0
    ep_len = collections.Counter()
    for f in files:
        ne = 0
        for line in open(f, encoding="utf-8"):
            try:
                ep = json.loads(line)
            except json.JSONDecodeError:
                continue
            s = ep.get("stream") or chr(10).join(ep.get("windows") or [])
            if not s:
                continue
            ne += 1
            n_ep += 1
            fams[ep.get("family", "?")] += 1
            kinds[f"{ep.get('family', '?')}/{(ep.get('task') or {}).get('kind', '-')}"] += 1
            lines = s.split("\n")
            inv, acts, last_res, prev_act = {}, [], None, None
            pending_chat = False
            turn_has_say = turn_has_act = False
            had_chat = False
            ep_acts = ep_says = 0
            night = hostile = hungry = False
            for x in lines:
                if x.startswith("inv "):
                    inv = parse_inv(x)
                elif x.startswith("t ") and (" night" in x or " dusk" in x):
                    night = True
                elif x.startswith("body "):
                    m = re.search(r"food (\d+)", x)
                    if m and int(m.group(1)) <= 8:
                        hungry = True
                elif x.startswith("$e"):
                    if x.split()[1] in HOSTILE:
                        hostile = True
                elif x.startswith("<chat "):
                    chats[x.split(">", 1)[1].strip()[:60]] += 1
                    pending_chat = True
                    had_chat = True
                elif x.startswith("<think>"):
                    thinks[x[7:].strip()] += 1
                elif x.startswith("<say>"):
                    says[x[5:].strip()[:60]] += 1
                    turn_has_say = True
                    ep_says += 1
                elif x.startswith("<act>"):
                    act = x[5:].strip()
                    vs = act_verbs(act)
                    for v in vs:
                        verbs[v] += 1
                    for m in re.finditer(r"\bcraft ([a-z_]+)", act):
                        crafted[m.group(1)] += 1
                    for m in re.finditer(r"\b(?:smelt|blast|smoke) ([a-z_]+)", act):
                        smelted[m.group(1)] += 1
                    top = vs[0] if vs else "?"
                    if top == "say":
                        turn_has_say = True
                    if not acts:
                        first_act[top] += 1
                    if top == "chop":
                        chop_total += 1
                        if sum(n for k, n in inv.items() if WOOD.search(k)) >= 4:
                            chop_with_wood += 1
                    if last_res and last_res.split()[0] in ("failed", "partial", "invalid"):
                        after_fail += 1
                        if prev_act == act:
                            after_fail_same += 1
                        if top == "chop" and (prev_act or "").split()[0] != "chop":
                            after_fail_chop += 1
                    acts.append(act)
                    prev_act = act
                    turn_has_act = True
                    ep_acts += 1
                elif x.startswith("<res>"):
                    r = x[5:].strip()
                    last_res = r
                    m = re.match(r"(\w+)\s+\S+\s+(\w+)", r)
                    res_codes[(r.split() or ["?"])[0] + ("/" + m.group(2) if m and r.split()[0] != "ok" else "")] += 1
                elif x.startswith("<eot>"):
                    n_turns += 1
                    if pending_chat:
                        chat_turns += 1
                        chat_replied += turn_has_say
                        pending_chat = False
                    turn_has_say = turn_has_act = False
            ep_len[min(50, len(acts)) // 5 * 5] += 1
            sit["nuit/crépuscule"] += night
            sit["hostile visible"] += hostile
            sit["faim (food<=8)"] += hungry
            sit["avec chat joueur"] += had_chat
            sit["sans aucun chat"] += not had_chat
            sit["au moins un échec"] += any(r for r in [last_res] if r and r.split()[0] != "ok") or "<res> failed" in s
            sit["interrompu"] += "<res> interrupted" in s
            sit["mort"] += bool(ep.get("deaths"))
            if had_chat and ep_acts == 0 and ep_says == 0:
                no_react += 1
                if len(no_react_ex) < 8:
                    no_react_ex.append(f"{os.path.basename(f)} {ep.get('family')}/{(ep.get('task') or {}).get('kind', '-')}"
                                       f" : « {[l for l in lines if l.startswith('<chat')][0][:90]} »")
        per_file[os.path.basename(f)] = ne

    sim_v, ex_v = implemented()
    rec_L, plannable = recipes_section(set(crafted), smelted)

    L = ["# Audit de couverture des données M2X", "",
         f"Fichiers : {len(files)} — épisodes : **{n_ep:,}** — tours : **{n_turns:,}**", "",
         "| fichier | épisodes |", "|---|---|"]
    L += [f"| {k} | {v:,} |" for k, v in per_file.items()]
    L += [""] + rec_L
    tot = sum(verbs.values())
    L += ["", "## Verbes", "",
          f"Catalogue DSL : {len(VERBS)} verbes. Implémentés sim : {len(set(VERBS) & sim_v)}, exécuteur : "
          f"{len(set(VERBS) & ex_v)}.", "",
          "| verbe | sim | exécuteur | occurrences | part |", "|---|---|---|---|---|"]
    for v in sorted(VERBS, key=lambda v: -verbs[v]):
        L.append(f"| {v} | {'✓' if v in sim_v else '✗'} | {'✓' if v in ex_v else '✗'} | {verbs[v]:,} | "
                 f"{verbs[v] / max(1, tot):.1%} |")
    L += ["", "## Première action des épisodes", "", "| verbe | épisodes | part |", "|---|---|---|"]
    fa = sum(first_act.values())
    L += [f"| {k} | {n:,} | {n / fa:.1%} |" for k, n in first_act.most_common(15)]
    L += ["", "## Obsession du bois", "",
          f"- `chop` = {verbs['chop'] / max(1, tot):.1%} des verbes, {first_act['chop'] / max(1, fa):.1%} des premières actions",
          f"- `chop` alors qu'il a déjà ≥4 bûches/planches : **{chop_with_wood:,} / {chop_total:,}** "
          f"({chop_with_wood / max(1, chop_total):.0%})",
          f"- Actions juste après un échec : {after_fail:,} — même action répétée : {after_fail_same:,} "
          f"({after_fail_same / max(1, after_fail):.0%}) — bascule vers `chop` : {after_fail_chop:,} "
          f"({after_fail_chop / max(1, after_fail):.0%})"]
    L += ["", "## Dialogue", "",
          f"- Tours qui suivent un message joueur : {chat_turns:,} — avec réponse (`<say>`) : {chat_replied:,} "
          f"({chat_replied / max(1, chat_turns):.0%})",
          f"- Messages joueur distincts : {len(chats):,} / {sum(chats.values()):,}",
          f"- `<say>` distincts : {len(says):,} / {sum(says.values()):,}",
          f"- Épisodes avec message mais **aucune action ni parole** : {no_react:,}"]
    L += [f"  - {e}" for e in no_react_ex]
    L += ["", "Messages joueur les plus fréquents :", ""]
    L += [f"- {n:,} × « {k} »" for k, n in chats.most_common(15)]
    L += ["", "## Pensées", "",
          f"- `<think>` : {sum(thinks.values()):,}, distinctes : {len(thinks):,} "
          f"({len(thinks) / max(1, sum(thinks.values())):.0%})", "", "Les plus fréquentes :", ""]
    L += [f"- {n:,} × « {k[:80]} »" for k, n in thinks.most_common(20)]
    L += ["", "## Résultats d'actions", "", "| résultat | n |", "|---|---|"]
    L += [f"| {k} | {n:,} |" for k, n in res_codes.most_common(25)]
    L += ["", "## Situations (part des épisodes)", "", "| situation | épisodes | part |", "|---|---|---|"]
    L += [f"| {k} | {n:,} | {n / max(1, n_ep):.1%} |" for k, n in sit.items()]
    L += ["", "## Longueur (nombre d'actions par épisode)", "", "| actions | épisodes |", "|---|---|"]
    L += [f"| {k}{'+' if k == 50 else f'-{k + 4}'} | {n:,} |" for k, n in sorted(ep_len.items())]
    L += ["", "## Familles / sous-types", "", "| famille/type | épisodes |", "|---|---|"]
    L += [f"| {k} | {n:,} |" for k, n in kinds.most_common()]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[:12]))
    print("->", a.out)


if __name__ == "__main__":
    main()
