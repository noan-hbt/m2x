"""M2X Public & Minecraft 1.21.11 Knowledge Dataset Pipeline.

Downloads high-signal, ungated public datasets from Hugging Face via Parquet API
(zero extra dependencies beyond `requests` + `pyarrow`) AND extracts 100% exact
Minecraft 1.21.11 encyclopedic knowledge from `node_modules/minecraft-data`.

Outputs clean native `{src, family, text, targets, id}` JSONL files into
`data/public_processed/`:
  1. `mc_1_21_11_exact_knowledge.jsonl`   — 100% exact 1.21.11 recipes, blocks/tools,
                                            foods, enchantments, mobs, biomes (FR + in-game `<obs>` QA)
  2. `hf_minecraft_wiki_qa.jsonl`         — Filtered survival/gameplay QA from
                                            `lparkourer10/minecraft-wiki` + `Delta-Vector/Hydrus-Minecraft-QA`
  3. `hf_minecraft_wiki_articles.jsonl`   — Clean gameplay passages from
                                            `KoalaBrainResearcher/Minecraft-Wiki-2023`
  4. `hf_agent_tool_calling.jsonl`        — Strict argument grounding & multi-turn tool use from
                                            `lockon/xlam-function-calling-60k` +
                                            `NousResearch/hermes-function-calling-v1`
  5. `hf_french_and_reasoning.jsonl`      — Real French multi-turn dialogues (`OpenAssistant/oasst2` FR)
                                            + short reasoning/math (`HuggingFaceTB/smol-smoltalk`)

Strictly excludes all 30 reserved benchmark/demo names and reserved bench seeds
via `omega_v7/decontamination.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
import urllib.parse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from omega_v7.decontamination import (  # noqa: E402
    RESERVED_PLAYER_NAMES,
    find_reserved_player_names,
    find_reserved_seeds_in_text,
)

RAW_DIR = ROOT / "data" / "public_raw"
OUT_DIR = ROOT / "data" / "public_processed"
MC_DATA_DIR = (
    ROOT / "node_modules" / "minecraft-data" / "minecraft-data" / "data" / "pc" / "1.21.11"
)
# Fallback to 1.21.9 or 1.21.4 for files missing in 1.21.11 (minecraft-data uses dataPaths inheritance)
MC_DATA_ROOT = ROOT / "node_modules" / "minecraft-data" / "minecraft-data" / "data"

BANNED_PLAYERS = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)
SAFE_PLAYERS = ["Noan", "Mael", "Sacha", "Chloe", "Noah", "Leo", "Enzo", "Jade", "Nino", "Liam"]
assert not ({p.lower() for p in SAFE_PLAYERS} & BANNED_PLAYERS), (
    "SAFE_PLAYERS collides with BANNED_PLAYERS!"
)

# Reject wiki/QA junk unrelated to Java survival gameplay
MC_JUNK_RE = re.compile(
    r"(education edition|bedrock edition|pocket edition|xbox 360|playstation 3|wii u|"
    r"minecraft dungeons|minecraft legends|minecraft earth|story mode|franchise|"
    r"merchandise|lego minecraft|movie|film|youtube|twitch|snapshot \d\dw\d\d|"
    r"java edition classic|indev|infdev|alpha v|beta 1\.|category:|plainlinks|<div|<table|\{\{|\[\[file:)",
    re.IGNORECASE,
)

MC_GOOD_RE = re.compile(
    r"(craft|recipe|smelt|furnace|blast furnace|smoker|pickaxe|axe|shovel|sword|hoe|bow|crossbow|"
    r"shield|armor|helmet|chestplate|leggings|boots|enchant|anvil|brewing|potion|redstone|piston|"
    r"hopper|observer|repeater|comparator|villager|trade|iron|diamond|netherite|gold|copper|coal|"
    r"emerald|lapis|quartz|obsidian|nether|end|stronghold|fortress|bastion|ancient city|trial chamber|"
    r"biome|mob|creeper|skeleton|zombie|enderman|blaze|ghast|wither|warden|piglin|pillager|ravager|"
    r"food|hunger|saturation|heal|health|damage|durability|mine|mining|farm|crop|wheat|torch|light|"
    r"chest|bed|respawn|compass|map|elytra|trident|mace|breeze|crafter|beacon|conduit)",
    re.IGNORECASE,
)

HTML_TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")


def _clean_text(s: str) -> str:
    s = HTML_TAG_RE.sub(" ", s or "")
    s = WS_RE.sub(" ", s).strip()
    return s


def _dedup_hash(s: str) -> str:
    return hashlib.sha1(s.lower().strip().encode("utf-8", errors="ignore")).hexdigest()[:16]


def _approx_tokens(text: str) -> int:
    return max(1, int(len(text) / 3.6))


def _load_mc_json(filename: str) -> Any:
    """Resolve minecraft-data JSON following version fallback (1.21.11 -> 1.21.9 -> 1.21.4 -> 1.21)."""
    for ver in ["1.21.11", "1.21.9", "1.21.8", "1.21.6", "1.21.5", "1.21.4", "1.21.3", "1.21.1", "1.21"]:
        p = MC_DATA_ROOT / "pc" / ver / filename
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def _download_hf_parquets(dataset_id: str, max_files: int = 2, split_pref: str = "train") -> List[Path]:
    """Download up to `max_files` parquet shards for a Hugging Face dataset (cached in RAW_DIR)."""
    safe_name = dataset_id.replace("/", "__")
    ds_dir = RAW_DIR / safe_name
    ds_dir.mkdir(parents=True, exist_ok=True)

    q = urllib.parse.quote(dataset_id, safe="")
    url = f"https://datasets-server.huggingface.co/parquet?dataset={q}"
    r = requests.get(url, timeout=30, headers={"User-Agent": "m2x-data/1.0"})
    r.raise_for_status()
    pfiles = r.json().get("parquet_files", [])
    if not pfiles:
        return []

    # Prefer requested split
    filtered = [f for f in pfiles if f.get("split") == split_pref] or pfiles
    selected = filtered[:max_files]
    local_paths: List[Path] = []

    for i, pf in enumerate(selected):
        fname = f"{pf.get('config','default')}_{pf.get('split','train')}_{i:03d}.parquet"
        fname = re.sub(r"[^a-zA-Z0-9._-]", "_", fname)
        out_p = ds_dir / fname
        if out_p.exists() and out_p.stat().st_size > 1024:
            local_paths.append(out_p)
            continue
        print(f"  [DL] {dataset_id} -> {fname} ({pf.get('size', 0)/1e6:.1f} MB)...", flush=True)
        with requests.get(pf["url"], stream=True, timeout=120, headers={"User-Agent": "m2x-data/1.0"}) as resp:
            resp.raise_for_status()
            tmp = out_p.with_suffix(".part")
            with tmp.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        fh.write(chunk)
            tmp.replace(out_p)
        local_paths.append(out_p)
    return local_paths


def _make_ingame_qa_obs(rng: random.Random, player: str, question: str) -> str:
    biomes = ["plains", "forest", "taiga", "birch_forest", "hills", "meadow"]
    times = ["day", "noon", "afternoon", "dusk"]
    inv_opts = [
        "oak_log x4, cobblestone x12, stone_pickaxe x1, bread x5",
        "iron_pickaxe x1, torch x16, cooked_beef x6, oak_planks x12",
        "wooden_pickaxe x1, stick x4, coal x6, apple x3",
        "stone_sword x1, stone_pickaxe x1, cobblestone x24, crafting_table x1",
    ]
    x, y, z = rng.randint(-200, 200), rng.randint(63, 78), rng.randint(-200, 200)
    obs = (
        f"<obs>\n"
        f"pos ({x},{y},{z}) biome={rng.choice(biomes)} time={rng.choice(times)} hp=20/20 food=20/20\n"
        f"inv {rng.choice(inv_opts)}\n"
        f"entities\n"
        f"$e0 player {player} {rng.randint(3, 9)}m {rng.choice(['N','S','E','W'])}\n"
        f"chests\n"
        f"</obs>\n"
        f"<chat {player}> {question}\n"
    )
    return obs


# ---------------------------------------------------------------------------
# 1. EXACT MINECRAFT 1.21.11 KNOWLEDGE (recipes, tools, blocks, foods, mobs, enchants)
# ---------------------------------------------------------------------------
def build_mc_1_21_11_knowledge(rng: random.Random) -> List[Dict[str, Any]]:
    print("[1/5] Building exact Minecraft 1.21.11 Knowledge from local minecraft-data...", flush=True)
    items = _load_mc_json("items.json") or []
    recipes = _load_mc_json("recipes.json") or {}
    blocks = _load_mc_json("blocks.json") or []
    foods = _load_mc_json("foods.json") or []
    enchantments = _load_mc_json("enchantments.json") or []
    entities = _load_mc_json("entities.json") or []
    biomes = _load_mc_json("biomes.json") or []

    id_to_item = {it["id"]: it for it in items}
    records: List[Dict[str, Any]] = []
    idx = 0

    # A) Exact Crafting Recipes (both direct knowledge AND in-game French QA!)
    q_templates_fr = [
        "comment on craft {dn} ?",
        "c'est quoi la recette pour {dn} ?",
        "il faut quoi pour fabriquer {dn} ?",
        "tu sais comment on fait {dn} dans minecraft ?",
        "dis moi comment craft {dn} stp",
    ]
    for out_id_str, rlist in recipes.items():
        out_id = int(out_id_str)
        out_item = id_to_item.get(out_id)
        if not out_item or not rlist:
            continue
        r0 = rlist[0]
        counts: Counter[str] = Counter()
        needs_table = False
        if "inShape" in r0 and r0["inShape"]:
            shape = r0["inShape"]
            if len(shape) > 2 or any(len(row) > 2 for row in shape):
                needs_table = True
            for row in shape:
                for cell in row:
                    if cell is None:
                        continue
                    cid = cell["id"] if isinstance(cell, dict) else cell
                    if cid in id_to_item:
                        counts[id_to_item[cid]["name"]] += 1
        elif "ingredients" in r0 and r0["ingredients"]:
            if len(r0["ingredients"]) > 4:
                needs_table = True
            for ing in r0["ingredients"]:
                cid = ing["id"] if isinstance(ing, dict) else ing
                if cid in id_to_item:
                    counts[id_to_item[cid]["name"]] += 1
        if not counts:
            continue
        out_count = r0.get("result", {}).get("count", 1)
        out_name = out_item["name"]
        out_disp = out_item.get("displayName", out_name)
        ing_str = ", ".join(f"{n}x {k}" for k, n in counts.most_common())
        table_fr = "avec une table de craft (3x3)" if needs_table else "directement dans l'inventaire (2x2) ou sur une table de craft"

        # Format 1: Direct factual knowledge (matching v3c `knowledge` style)
        fact_q = f"Question Minecraft 1.21 : Quelle est la recette exacte pour fabriquer {out_name} ({out_disp}) ?\nRéponse : "
        fact_a = f"Pour fabriquer {out_count}x {out_name} ({out_disp}), il faut : {ing_str}, {table_fr}.<eot>"
        txt = fact_q + fact_a
        records.append({
            "src": "mc121_knowledge_recipe",
            "family": "mc_recipe",
            "text": txt,
            "targets": [[len(fact_q), len(txt)]],
            "id": f"mc121_rec_{idx}",
        })
        idx += 1

        # Format 2: In-game `<obs>` + `<chat>` French Q&A (35% of recipes -> teaches Maax to answer players!)
        if rng.random() < 0.45:
            player = rng.choice(SAFE_PLAYERS)
            q_fr = rng.choice(q_templates_fr).format(dn=out_disp.lower())
            prompt = _make_ingame_qa_obs(rng, player, q_fr)
            comp = (
                f"<think> {player} demande la recette de {out_name} : {ing_str} -> {out_count}x ({'table 3x3' if needs_table else '2x2 ok'})\n"
                f"<say> Pour {out_disp.lower()} (x{out_count}), il te faut {ing_str}, {table_fr}.\n"
                f"<eot>"
            )
            full = prompt + comp
            records.append({
                "src": "mc121_ingame_qa",
                "family": "mc_ingame_recipe_qa",
                "text": full,
                "targets": [[len(prompt), len(full)]],
                "id": f"mc121_igrec_{idx}",
            })
            idx += 1

    # B) Blocks & Harvest Tool Requirements (crucial so Maax knows exact tool tiers!)
    for b in blocks:
        bname = b.get("name", "")
        bdisp = b.get("displayName", bname)
        ht = b.get("harvestTools")
        mat = b.get("material", "")
        hardness = b.get("hardness")
        if not ht and hardness is None:
            continue
        if ht:
            tool_names = [id_to_item[int(tid)]["name"] for tid in ht.keys() if int(tid) in id_to_item]
            tool_names = sorted(set(tool_names))[:6]
            if not tool_names:
                continue
            q = f"Question Minecraft 1.21 : Quel outil faut-il pour miner et récupérer {bname} ({bdisp}) ?\nRéponse : "
            a = f"Pour récolter {bname} ({bdisp}, dureté {hardness}), il faut utiliser un outil compatible : {', '.join(tool_names)}. Sans le bon niveau d'outil, le bloc ne dropppa rien.<eot>"
            txt = q + a
            records.append({
                "src": "mc121_knowledge_block",
                "family": "mc_harvest_tool",
                "text": txt,
                "targets": [[len(q), len(txt)]],
                "id": f"mc121_blk_{idx}",
            })
            idx += 1

            # In-game QA for ores & key survival blocks
            if any(k in bname for k in ("ore", "obsidian", "ancient_debris", "stone", "deepslate", "copper", "iron", "gold", "diamond", "emerald", "redstone", "lapis")):
                player = rng.choice(SAFE_PLAYERS)
                prompt = _make_ingame_qa_obs(rng, player, f"avec quelle pioche on peut miner {bdisp.lower()} ?")
                comp = (
                    f"<think> {bname} demande un outil parmi {', '.join(tool_names[:4])}\n"
                    f"<say> Pour récupérer {bdisp.lower()}, il faut au minimum : {', '.join(tool_names[:3])}.\n"
                    f"<eot>"
                )
                full = prompt + comp
                records.append({
                    "src": "mc121_ingame_qa",
                    "family": "mc_ingame_tool_qa",
                    "text": full,
                    "targets": [[len(prompt), len(full)]],
                    "id": f"mc121_igblk_{idx}",
                })
                idx += 1

    # C) Foods (hunger & saturation — helps survival decisions!)
    for f in foods:
        fname = f.get("name", "")
        fdisp = f.get("displayName", fname)
        fp = f.get("foodPoints", 0)
        sat = f.get("saturation", 0)
        q = f"Question Minecraft 1.21 : Combien de faim et de saturation restaure {fname} ({fdisp}) ?\nRéponse : "
        a = f"{fname} ({fdisp}) restaure {fp} points de faim et {sat:.1f} points de saturation.<eot>"
        txt = q + a
        records.append({
            "src": "mc121_knowledge_food",
            "family": "mc_food",
            "text": txt,
            "targets": [[len(q), len(txt)]],
            "id": f"mc121_food_{idx}",
        })
        idx += 1

    # D) Enchantments (max level, category, exclusions)
    for e in enchantments:
        ename = e.get("name", "")
        edisp = e.get("displayName", ename)
        max_lvl = e.get("maxLevel", 1)
        cat = e.get("category", "")
        excl = e.get("exclude", [])
        excl_str = f" Incompatible avec : {', '.join(excl)}." if excl else ""
        q = f"Question Minecraft 1.21 : À quoi s'applique l'enchantement {ename} ({edisp}) et quel est son niveau max ?\nRéponse : "
        a = f"L'enchantement {ename} ({edisp}) va jusqu'au niveau {max_lvl} et s'applique à la catégorie '{cat}'.{excl_str}<eot>"
        txt = q + a
        records.append({
            "src": "mc121_knowledge_enchant",
            "family": "mc_enchant",
            "text": txt,
            "targets": [[len(q), len(txt)]],
            "id": f"mc121_ench_{idx}",
        })
        idx += 1

    # E) Mobs / Entities & Biomes
    for ent in entities:
        if ent.get("type") not in ("mob", "hostile", "passive", "animal", "water_creature", "ambient"):
            continue
        ename = ent.get("name", "")
        edisp = ent.get("displayName", ename)
        etype = ent.get("type", "")
        ecat = ent.get("category", "")
        q = f"Question Minecraft 1.21 : Quel type de créature est {ename} ({edisp}) ?\nRéponse : "
        a = f"{ename} ({edisp}) est une entité de type '{etype}' (catégorie : {ecat}).<eot>"
        txt = q + a
        records.append({
            "src": "mc121_knowledge_mob",
            "family": "mc_mob",
            "text": txt,
            "targets": [[len(q), len(txt)]],
            "id": f"mc121_mob_{idx}",
        })
        idx += 1

    for bm in biomes:
        bname = bm.get("name", "")
        bdisp = bm.get("displayName", bname)
        dim = bm.get("dimension", "overworld")
        cat = bm.get("category", "")
        q = f"Question Minecraft 1.21 : Dans quelle dimension trouve-t-on le biome {bname} ({bdisp}) ?\nRéponse : "
        a = f"Le biome {bname} ({bdisp}, catégorie '{cat}') se trouve dans la dimension {dim}.<eot>"
        txt = q + a
        records.append({
            "src": "mc121_knowledge_biome",
            "family": "mc_biome",
            "text": txt,
            "targets": [[len(q), len(txt)]],
            "id": f"mc121_bm_{idx}",
        })
        idx += 1

    print(f"  -> mc_1_21_11_exact_knowledge: {len(records)} examples", flush=True)
    return records


# ---------------------------------------------------------------------------
# 2. HUGGING FACE MINECRAFT WIKI & QA (filtered survival/gameplay knowledge)
# ---------------------------------------------------------------------------
def build_hf_minecraft_qa(rng: random.Random, max_rows: int = 35000) -> List[Dict[str, Any]]:
    print("[2/5] Downloading & filtering HF Minecraft Wiki QA datasets...", flush=True)
    records: List[Dict[str, Any]] = []
    seen = set()

    # Source 2a: lparkourer10/minecraft-wiki (87.9k rows)
    try:
        pfiles = _download_hf_parquets("lparkourer10/minecraft-wiki", max_files=1)
        for pf in pfiles:
            tbl = pq.read_table(pf, columns=["url", "question", "answer"])
            urls = tbl["url"].to_pylist()
            qs = tbl["question"].to_pylist()
            ans = tbl["answer"].to_pylist()
            idxs = list(range(len(qs)))
            rng.shuffle(idxs)
            kept = 0
            for i in idxs:
                q = _clean_text(str(qs[i] or ""))
                a = _clean_text(str(ans[i] or ""))
                u = str(urls[i] or "")
                if len(q) < 15 or len(a) < 25 or len(a) > 900:
                    continue
                if MC_JUNK_RE.search(q) or MC_JUNK_RE.search(a) or MC_JUNK_RE.search(u):
                    continue
                if not (MC_GOOD_RE.search(q) or MC_GOOD_RE.search(a)):
                    continue
                h = _dedup_hash(q)
                if h in seen:
                    continue
                seen.add(h)
                prompt = f"Minecraft Knowledge Q: {q}\nA: "
                comp = f"{a}<eot>"
                txt = prompt + comp
                records.append({
                    "src": "hf_mc_wiki_qa",
                    "family": "mc_wiki_qa",
                    "text": txt,
                    "targets": [[len(prompt), len(txt)]],
                    "id": f"hf_mcw_{kept}",
                })
                kept += 1
                if kept >= max_rows // 2:
                    break
            print(f"  -> lparkourer10/minecraft-wiki kept: {kept}", flush=True)
    except Exception as e:
        print(f"  [WARN] lparkourer10/minecraft-wiki failed: {e}", flush=True)

    # Source 2b: Delta-Vector/Hydrus-Minecraft-QA (94.8k rows)
    try:
        pfiles = _download_hf_parquets("Delta-Vector/Hydrus-Minecraft-QA", max_files=1)
        for pf in pfiles:
            tbl = pq.read_table(pf, columns=["conversations"])
            convs = tbl["conversations"].to_pylist()
            idxs = list(range(len(convs)))
            rng.shuffle(idxs)
            kept = 0
            for i in idxs:
                c = convs[i]
                if not isinstance(c, list) or len(c) < 2:
                    continue
                q = _clean_text(str(c[0].get("value", "")))
                a = _clean_text(str(c[1].get("value", "")))
                if len(q) < 15 or len(a) < 25 or len(a) > 900:
                    continue
                if MC_JUNK_RE.search(q) or MC_JUNK_RE.search(a):
                    continue
                if not (MC_GOOD_RE.search(q) or MC_GOOD_RE.search(a)):
                    continue
                h = _dedup_hash(q)
                if h in seen:
                    continue
                seen.add(h)
                prompt = f"Minecraft Knowledge Q: {q}\nA: "
                comp = f"{a}<eot>"
                txt = prompt + comp
                records.append({
                    "src": "hf_hydrus_mc_qa",
                    "family": "mc_hydrus_qa",
                    "text": txt,
                    "targets": [[len(prompt), len(txt)]],
                    "id": f"hf_hyd_{kept}",
                })
                kept += 1
                if kept >= max_rows // 2:
                    break
            print(f"  -> Delta-Vector/Hydrus-Minecraft-QA kept: {kept}", flush=True)
    except Exception as e:
        print(f"  [WARN] Delta-Vector/Hydrus-Minecraft-QA failed: {e}", flush=True)

    print(f"  -> Total hf_minecraft_wiki_qa: {len(records)} examples", flush=True)
    return records


# ---------------------------------------------------------------------------
# 3. HUGGING FACE MINECRAFT WIKI ARTICLES (deep survival/mechanics explanations)
# ---------------------------------------------------------------------------
def build_hf_minecraft_wiki_articles(rng: random.Random, max_rows: int = 8000) -> List[Dict[str, Any]]:
    print("[3/5] Downloading & cleaning KoalaBrainResearcher/Minecraft-Wiki-2023...", flush=True)
    records: List[Dict[str, Any]] = []
    seen = set()
    try:
        pfiles = _download_hf_parquets("KoalaBrainResearcher/Minecraft-Wiki-2023", max_files=1)
        for pf in pfiles:
            tbl = pq.read_table(pf, columns=["title", "text", "section"])
            titles = tbl["title"].to_pylist()
            texts = tbl["text"].to_pylist()
            sections = tbl["section"].to_pylist()
            idxs = list(range(len(titles)))
            rng.shuffle(idxs)
            for i in idxs:
                title = _clean_text(str(titles[i] or ""))
                sec = _clean_text(str(sections[i] or ""))
                body = _clean_text(str(texts[i] or ""))
                if not title or len(body) < 120 or len(body) > 1400:
                    continue
                if sec.lower() in ("history", "trivia", "gallery", "issues", "references", "achievements", "advancements", "sounds", "data values", "video"):
                    continue
                if MC_JUNK_RE.search(title) or MC_JUNK_RE.search(body):
                    continue
                if not (MC_GOOD_RE.search(title) or MC_GOOD_RE.search(body)):
                    continue
                h = _dedup_hash(title + "|" + sec)
                if h in seen:
                    continue
                seen.add(h)
                sec_lbl = f" ({sec})" if sec and sec != "None" else ""
                prompt = f"Minecraft Encyclopedia — Explain: {title}{sec_lbl}\n"
                comp = f"{body}<eot>"
                txt = prompt + comp
                records.append({
                    "src": "hf_mc_wiki_article",
                    "family": "mc_wiki_article",
                    "text": txt,
                    "targets": [[len(prompt), len(txt)]],
                    "id": f"hf_mcwa_{len(records)}",
                })
                if len(records) >= max_rows:
                    break
    except Exception as e:
        print(f"  [WARN] Minecraft-Wiki-2023 failed: {e}", flush=True)
    print(f"  -> Total hf_minecraft_wiki_articles: {len(records)} examples", flush=True)
    return records


# ---------------------------------------------------------------------------
# 4. AGENT / TOOL-USE DISCIPLINE (xLAM-60k + Hermes Function Calling v1)
# ---------------------------------------------------------------------------
def build_hf_agent_tool_calling(rng: random.Random, max_xlam: int = 12000, max_hermes: int = 5000) -> List[Dict[str, Any]]:
    print("[4/5] Downloading & converting Agent / Function-Calling datasets...", flush=True)
    records: List[Dict[str, Any]] = []

    # 4a: lockon/xlam-function-calling-60k
    try:
        pfiles = _download_hf_parquets("lockon/xlam-function-calling-60k", max_files=1)
        for pf in pfiles:
            tbl = pq.read_table(pf, columns=["query", "answers", "tools"])
            queries = tbl["query"].to_pylist()
            answers = tbl["answers"].to_pylist()
            tools = tbl["tools"].to_pylist()
            idxs = list(range(len(queries)))
            rng.shuffle(idxs)
            kept = 0
            for i in idxs:
                q = str(queries[i] or "").strip()
                a = str(answers[i] or "").strip()
                t = str(tools[i] or "").strip()
                if not q or not a or not t or len(t) > 3500 or len(a) > 1200:
                    continue
                prompt = f"<tools>\n{t}\n</tools>\n<user> {q}\n"
                comp = f"<tool_call> {a}\n<eot>"
                txt = prompt + comp
                records.append({
                    "src": "hf_xlam_tools",
                    "family": "agent_tool_call",
                    "text": txt,
                    "targets": [[len(prompt), len(txt)]],
                    "id": f"hf_xlam_{kept}",
                })
                kept += 1
                if kept >= max_xlam:
                    break
            print(f"  -> xlam-function-calling-60k kept: {kept}", flush=True)
    except Exception as e:
        print(f"  [WARN] xlam failed: {e}", flush=True)

    # 4b: NousResearch/hermes-function-calling-v1 (multi-turn tool use & recovery)
    try:
        pfiles = _download_hf_parquets("NousResearch/hermes-function-calling-v1", max_files=2)
        kept = 0
        for pf in pfiles:
            tbl = pq.read_table(pf, columns=["conversations"])
            convs = tbl["conversations"].to_pylist()
            idxs = list(range(len(convs)))
            rng.shuffle(idxs)
            for i in idxs:
                c = convs[i]
                if not isinstance(c, list) or len(c) < 2:
                    continue
                parts: List[str] = []
                targets: List[List[int]] = []
                cur = 0
                for turn in c:
                    frm = str(turn.get("from", ""))
                    val = str(turn.get("value", "")).strip()
                    if not val:
                        continue
                    if frm in ("gpt", "assistant"):
                        seg = f"<assistant>\n{val}\n<eot>\n"
                        targets.append([cur, cur + len(seg)])
                    else:
                        seg = f"<{frm}>\n{val}\n"
                    parts.append(seg)
                    cur += len(seg)
                full = "".join(parts)
                if not targets or len(full) > 6500:
                    continue
                records.append({
                    "src": "hf_hermes_tools",
                    "family": "agent_multiturn_tools",
                    "text": full,
                    "targets": targets,
                    "id": f"hf_hermes_{kept}",
                })
                kept += 1
                if kept >= max_hermes:
                    break
            if kept >= max_hermes:
                break
        print(f"  -> hermes-function-calling-v1 kept: {kept}", flush=True)
    except Exception as e:
        print(f"  [WARN] hermes failed: {e}", flush=True)

    return records


# ---------------------------------------------------------------------------
# 5. NATURAL FRENCH DIALOGUES (OASST2 FR) + SHORT REASONING (SmolTalk)
# ---------------------------------------------------------------------------
def build_hf_french_and_reasoning(rng: random.Random, max_smol: int = 8000) -> List[Dict[str, Any]]:
    print("[5/5] Downloading & converting OASST2 (FR) + SmolTalk reasoning...", flush=True)
    records: List[Dict[str, Any]] = []

    # 5a: OpenAssistant/oasst2 -> extract ALL natural French conversation threads!
    try:
        pfiles = _download_hf_parquets("OpenAssistant/oasst2", max_files=2)
        msgs: Dict[str, Dict[str, Any]] = {}
        children: Dict[str, List[str]] = defaultdict(list)
        roots: List[str] = []
        for pf in pfiles:
            tbl = pq.read_table(pf, columns=["message_id", "parent_id", "text", "role", "lang", "rank", "deleted"])
            d = tbl.to_pydict()
            for i in range(len(d["message_id"])):
                if d["lang"][i] != "fr" or d["deleted"][i]:
                    continue
                mid = d["message_id"][i]
                pid = d["parent_id"][i]
                msgs[mid] = {
                    "text": str(d["text"][i] or "").strip(),
                    "role": str(d["role"][i] or ""),
                    "rank": d["rank"][i] if d["rank"][i] is not None else 99,
                }
                if not pid:
                    roots.append(mid)
                else:
                    children[pid].append(mid)

        # Follow best-ranked branch per French root
        kept = 0
        for rid in roots:
            parts: List[str] = []
            targets: List[List[int]] = []
            cur = 0
            node = rid
            depth = 0
            while node and node in msgs and depth < 8:
                m = msgs[node]
                txt = m["text"]
                if not txt:
                    break
                if m["role"] == "assistant":
                    seg = f"<assistant>\n{txt}\n<eot>\n"
                    targets.append([cur, cur + len(seg)])
                else:
                    seg = f"<user>\n{txt}\n"
                parts.append(seg)
                cur += len(seg)
                ch = [c for c in children.get(node, []) if c in msgs]
                if not ch:
                    break
                ch.sort(key=lambda cid: msgs[cid]["rank"])
                node = ch[0]
                depth += 1
            full = "".join(parts)
            if targets and 80 < len(full) < 6000:
                records.append({
                    "src": "hf_oasst2_fr",
                    "family": "french_natural_dialogue",
                    "text": full,
                    "targets": targets,
                    "id": f"hf_oasst_fr_{kept}",
                })
                kept += 1
        print(f"  -> OASST2 French threads kept: {kept}", flush=True)
    except Exception as e:
        print(f"  [WARN] OASST2 failed: {e}", flush=True)

    # 5b: HuggingFaceTB/smol-smoltalk (1 shard -> concise reasoning & math)
    try:
        pfiles = _download_hf_parquets("HuggingFaceTB/smol-smoltalk", max_files=1)
        kept = 0
        for pf in pfiles:
            tbl = pq.read_table(pf, columns=["messages", "source"])
            ms_list = tbl["messages"].to_pylist()
            srcs = tbl["source"].to_pylist()
            idxs = list(range(len(ms_list)))
            rng.shuffle(idxs)
            for i in idxs:
                src = str(srcs[i] or "")
                # Focus on reasoning, math, instruction following, concise helpfulness
                if any(k in src.lower() for k in ("code", "python", "java")):
                    continue
                ms = ms_list[i]
                if not isinstance(ms, list) or len(ms) < 2:
                    continue
                parts: List[str] = []
                targets: List[List[int]] = []
                cur = 0
                for turn in ms:
                    role = str(turn.get("role", ""))
                    val = str(turn.get("content", "")).strip()
                    if not val:
                        continue
                    if role == "assistant":
                        seg = f"<assistant>\n{val}\n<eot>\n"
                        targets.append([cur, cur + len(seg)])
                    else:
                        seg = f"<{role}>\n{val}\n"
                    parts.append(seg)
                    cur += len(seg)
                full = "".join(parts)
                if targets and 100 < len(full) < 4000:
                    records.append({
                        "src": "hf_smoltalk_reason",
                        "family": "general_reasoning",
                        "text": full,
                        "targets": targets,
                        "id": f"hf_smol_{kept}",
                    })
                    kept += 1
                    if kept >= max_smol:
                        break
        print(f"  -> smol-smoltalk kept: {kept}", flush=True)
    except Exception as e:
        print(f"  [WARN] smol-smoltalk failed: {e}", flush=True)

    return records


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> Tuple[int, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    toks = 0
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            txt = r.get("text", "")
            if find_reserved_player_names(txt) or find_reserved_seeds_in_text(txt):
                continue
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            kept += 1
            toks += _approx_tokens(txt)
    return kept, toks


def main() -> None:
    t0 = time.time()
    rng = random.Random(20261216)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    stats: Dict[str, Any] = {}

    mc121 = build_mc_1_21_11_knowledge(rng)
    n, t = _write_jsonl(OUT_DIR / "mc_1_21_11_exact_knowledge.jsonl", mc121)
    stats["mc_1_21_11_exact_knowledge"] = {"rows": n, "approx_tokens": t}

    mc_qa = build_hf_minecraft_qa(rng, max_rows=35000)
    n, t = _write_jsonl(OUT_DIR / "hf_minecraft_wiki_qa.jsonl", mc_qa)
    stats["hf_minecraft_wiki_qa"] = {"rows": n, "approx_tokens": t}

    mc_art = build_hf_minecraft_wiki_articles(rng, max_rows=8000)
    n, t = _write_jsonl(OUT_DIR / "hf_minecraft_wiki_articles.jsonl", mc_art)
    stats["hf_minecraft_wiki_articles"] = {"rows": n, "approx_tokens": t}

    tools = build_hf_agent_tool_calling(rng, max_xlam=12000, max_hermes=5000)
    n, t = _write_jsonl(OUT_DIR / "hf_agent_tool_calling.jsonl", tools)
    stats["hf_agent_tool_calling"] = {"rows": n, "approx_tokens": t}

    fr_re = build_hf_french_and_reasoning(rng, max_smol=8000)
    n, t = _write_jsonl(OUT_DIR / "hf_french_and_reasoning.jsonl", fr_re)
    stats["hf_french_and_reasoning"] = {"rows": n, "approx_tokens": t}

    total_rows = sum(v["rows"] for v in stats.values())
    total_toks = sum(v["approx_tokens"] for v in stats.values())
    summary = {
        "total_rows": total_rows,
        "total_approx_tokens": total_toks,
        "elapsed_sec": round(time.time() - t0, 1),
        "datasets": stats,
    }
    (OUT_DIR / "public_datasets_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== PUBLIC & KNOWLEDGE DATASETS READY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
