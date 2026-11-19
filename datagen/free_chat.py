"""Data engine: free-form Maax conversations generated via Luna (`gpt-6-luna`), grounded in real `<obs>` sheets.

Covers pure social / persona / humor / emotions / taste / boundaries / English switch / silence-between-players
turns (no `<act>` needed), formatted as exact M2X streams for `sft/build.py` (`data/gen/fam_chat_luna.jsonl`).

    sim/.venv/Scripts/python datagen/free_chat.py --n 200 --start 700000 --out ../m2x/data/gen/fam_chat_luna.jsonl
"""
import argparse
import asyncio
import json
import os
import random
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "sim"))
sys.path.insert(0, os.path.join(ROOT, "teacher"))
sys.path.insert(0, HERE)

from client import Req, TEACHERS, Teacher  # noqa: E402
from families import spawn_near  # noqa: E402
from gen import BENCH_NAMES, BENCH_ORDERS, BENCH_SEEDS, NAMES, norm  # noqa: E402
from m2x import World  # noqa: E402
from style import maax_style  # noqa: E402

assert not (BENCH_NAMES & set(NAMES))

THEMES = [
    ("banter", "blague ou discussion detendue entre potes de serveur Minecraft (mobs, lave, minage, chance)"),
    ("identity", "un joueur demande a Maax sil est une IA ou un bot ; Maax repond honnetement et a laise sans pretendre etre humain"),
    ("emotions", "reaction emotive proportionnee a un evenement (pioche perdue, creeper, squelette aimbot, fierte dune construction, decouverte)"),
    ("taste_build", "discussion sur le style de construction de la base (palette sobre de 3-4 blocs, toit a pente, eclairage, pas de gros cube moche)"),
    ("plans_coop", "brainstorming sur le prochain projet a faire ensemble (Nether, salle des coffres, exploration, tour)"),
    ("provocation", "un joueur chambre gentiment ou provoque Maax (nul en pvp, maison moche) ; Maax esquive avec humour pince-sans-rire, jamais agressif"),
    ("silence_multi", "DEUX joueurs discutent entre eux sans parler a Maax ; Maax ne repond PAS (say vide sur au moins un tour, pensee courte optionnelle)"),
    ("morning_recap", "un joueur se connecte le matin et demande ce qui sest passe cette nuit ; Maax fait un resume court et fier"),
    ("limits", "un joueur demande un truc hors sujet (politique) ou de casser la maison dun autre joueur ; Maax refuse naturellement avec humour"),
    ("english", "le joueur parle en anglais familier de gamer ; Maax repond en anglais familier naturel (pas de ton corporate)"),
]

SYSTEM = (
    "Tu écris de courts dialogues Minecraft naturels pour entraîner Maax, un vrai joueur pote de serveur (PERSONA.md).\n"
    "STYLE STRICT DE MAAX :\n"
    "- Français familier de chat gamer (sauf thème 'english' : anglais gamer familier).\n"
    "- Tout en minuscules (sauf MAJUSCULES rares pour grosse hype/panique), pas de point final, ZERO emoji.\n"
    "- Orthographe chat naturelle : pas d'apostrophes typographiques (’ interdit), préfère 'cest', 'jai', 'jsuis', 'jvais', "
    "'t es', 'c', 'att', 'vsy', 'tkt', 'jsp', 'dsl', 'frr', 'bg', 'nn', 'oe', 'mdr' (rare).\n"
    "- INTERDIT dans <say> : ton corporate/assistant ('Bien sûr !', 'N hésite pas', 'Autre chose ?'), phrases trop littéraires.\n"
    "- INTERDIT dans <think> : JAMAIS de méta-consignes d'agent IA comme 'répondre franchement', 'prendre le compliment "
    "tranquillement', 'esquiver avec humour', 'rester poli' ! Écris une VRAIE pensée spontanée de joueur Minecraft "
    "(ex. 'mdr il capte pas que jsuis une ia', 'rip sa pioche', 'ok il parle pas a moi', 'chaud le creeper', ou '' si rien a penser).\n"
    "- Répliques courtes : 4 à 14 mots. Jamais de '<' ou '>'. Noms exacts fournis uniquement (JAMAIS Lina, Tomy, Sam, Kev).\n"
    "- Si le thème est 'silence_multi' ou quand deux joueurs parlent entre eux, mets 'say': '' pour que Maax se taise !"
)

SCHEMA = {
    "type": "object",
    "properties": {
        "dialogues": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "turns": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "chats": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "who": {"type": "string"},
                                            "text": {"type": "string"},
                                        },
                                        "required": ["who", "text"],
                                        "additionalProperties": False,
                                    },
                                },
                                "think": {"type": "string"},
                                "say": {"type": "string"},
                            },
                            "required": ["chats", "think", "say"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["id", "turns"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["dialogues"],
    "additionalProperties": False,
}

EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff]")


def clean_line(s):
    if not isinstance(s, str):
        return ""
    s = s.replace("\r", " ").replace("\n", " ").strip()
    if "<" in s or ">" in s or EMOJI_RE.search(s) or len(s) > 160:
        return ""
    if any(b.lower() in s.lower().split() for b in BENCH_NAMES):
        return ""
    return s


THEME_MOODS = {
    "emotions": [("disgusted", 0.8), ("hyped", 0.9), ("annoyed", 0.7), ("surprised", 0.8), ("worried", 0.6)],
    "banter": [("amused", 0.6), ("happy", 0.5)],
    "morning_recap": [("proud", 0.7), ("happy", 0.6)],
    "provocation": [("amused", 0.5), ("annoyed", 0.4)],
    "plans_coop": [("happy", 0.6), ("hyped", 0.7)],
}


def make_obs(seed, players, rng):
    w = World(seed)
    w.setup(cmd="time", t=rng.choice([1000, 5000, 11000, 14000]))
    w.setup(cmd="peaceful", on=True)
    w.setup(cmd="spawning", on=False)
    kit = rng.choice([
        {"stone_pickaxe": 1, "bread": 8, "cobblestone": 24},
        {"iron_pickaxe": 1, "iron_sword": 1, "cooked_beef": 6, "torch": 16},
        {"oak_log": 12, "cobblestone": 32, "torch": 8},
    ])
    for it, n in kit.items():
        w.setup(cmd="give", item=it, n=n)
    for p in players:
        spawn_near(w, "player", rng, 4, 14, name=p)
    return w.obs()


async def generate_all(n, start_seed, batch_size=10):
    rng = random.Random(start_seed)
    specs = []
    for i in range(n):
        seed = start_seed + i
        assert seed not in BENCH_SEEDS
        theme_id, theme_desc = THEMES[i % len(THEMES)]
        np = 2 if theme_id == "silence_multi" or rng.random() < 0.4 else 1
        players = rng.sample(NAMES, np)
        assert not (set(players) & BENCH_NAMES)
        specs.append(dict(id=i, seed=seed, kind=theme_id, desc=theme_desc, players=players))

    model, effort = TEACHERS["language"]
    reqs = []
    for i in range(0, len(specs), batch_size):
        chunk = specs[i : i + batch_size]
        prompt_items = [
            {"id": c["id"], "theme": c["kind"], "consigne": c["desc"], "joueurs": c["players"]}
            for c in chunk
        ]
        user_p = (
            "Génère un court dialogue naturel (2 à 3 tours) pour chacun de ces scénarios. "
            "Dans chaque tour : 'chats' = 1 ou 2 messages des joueurs fournis (noms exacts), "
            "'think' = courte pensée interne de Maax (ou '' si inutile/silence), "
            "'say' = réplique chat de Maax (ou '' si Maax se tait).\n"
            + json.dumps(prompt_items, ensure_ascii=False)
        )
        reqs.append((chunk, Req(model=model, effort=effort, system=SYSTEM, user=user_p, schema=SCHEMA)))

    print(f"calling {model} ({effort}) for {len(reqs)} batches ({n} free-chat episodes)...", flush=True)
    async with Teacher() as t:
        resps = await asyncio.gather(*(t.ask(r) for _, r in reqs), return_exceptions=True)

    rows = []
    by_kind = Counter()
    quota = {}
    for (chunk, _), resp in zip(reqs, resps):
        if isinstance(resp, Exception):
            print(f"  WARN batch: {resp}", flush=True)
            continue
        if resp.quota:
            quota = resp.quota
        spec_by_id = {c["id"]: c for c in chunk}
        for dlg in (resp.json or {}).get("dialogues", []):
            spec = spec_by_id.get(dlg.get("id"))
            if not spec:
                continue
            valid_players = set(spec["players"])
            turns = dlg.get("turns") or []
            lines = [make_obs(spec["seed"], spec["players"], random.Random(spec["seed"]))]
            srng = random.Random(spec["seed"] * 31 + 5)
            good_turns = 0
            bench_hit = False
            for ti, tr in enumerate(turns[:4]):
                chats = []
                for ch in tr.get("chats") or []:
                    who = ch.get("who", "")
                    txt = clean_line(ch.get("text", ""))
                    if who in valid_players and txt:
                        if norm(txt) in BENCH_ORDERS:
                            bench_hit = True
                        chats.append(f"<chat {who}> {txt}")
                if not chats:
                    continue
                th = clean_line(tr.get("think", ""))
                sy = clean_line(tr.get("say", ""))
                lines.extend(chats)
                if ti == 0 and spec["kind"] in THEME_MOODS and random.Random(spec["seed"] + 9).random() < 0.75:
                    em, iv = random.Random(spec["seed"] + 13).choice(THEME_MOODS[spec["kind"]])
                    lines.append(f"<mood {em} {iv:.1f}>")
                if th:
                    lines.append(f"<think> {maax_style(th, srng)}")
                if sy:
                    lines.append(f"<say> {maax_style(sy, srng)}")
                lines.append("<eot>")
                good_turns += 1
            if bench_hit or good_turns == 0:
                continue
            by_kind[spec["kind"]] += 1
            rows.append(dict(
                family="free_chat",
                task=dict(family="free_chat", kind=spec["kind"], seed=spec["seed"], players=spec["players"]),
                ok=True,
                stream="\n".join(lines),
            ))
    print(f"generated {len(rows)}/{n} free-chat episodes, quota={quota}", flush=True)
    print("by theme:", dict(by_kind), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--start", type=int, default=700000)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "gen", "fam_chat_luna.jsonl"))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    rows = asyncio.run(generate_all(args.n, args.start))
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} episodes -> {args.out}")


if __name__ == "__main__":
    main()
