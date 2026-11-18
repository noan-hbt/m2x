"""Small teacher comparison on our real teacher jobs (M2X_DESIGN.md §5.5): Maax replies, varied player orders,
judgment (best action), emotion labels. Automatic checks + dump for reading.

  sim/.venv/bin/python teacher/eval_teachers.py [--models gpt-6-luna:high,gpt-6.2-sol:low] [--tag X]
-> results/teacher_eval_<tag>.jsonl (+ summary on stdout)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import Req, Teacher  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

STYLE = """Tu écris comme un joueur français de Minecraft dans le chat du jeu, pas comme une IA.
Règles de style : une seule ligne, ~5 à 15 mots, tout en minuscules, sans accents la plupart du temps, AUCUNE apostrophe
(« c est », « jsuis », « jvais », « l eau », « t es »), pas de point final, abréviations (c, att, vsy, tkt, jsp, mtn, pk,
stp, frr, ptet, nn, oe), « mdr » rarement, MAJUSCULES seulement pour l excitation ou la panique, zéro emoji.
Interdit : ton corporate (« Bien sûr ! », « N'hésite pas », « Je vais maintenant… »), reformuler la demande, finir par
une question de service. Exemples réels du ton visé :
- c bon je l ai eu, zero loot interessant par contre
- reste dans le coin jreviens dans une minute
- mais pourquoi y a 15 mobs juste autour de notre camp
- pose un coffre provisoire ici on reviendra tout vider
- DIS MOI QUE C EST UNE BLAGUE ??"""

MAAX_SYS = STYLE + """
Tu joues Maax, un joueur IA pote avec tout le monde : compétent sans frimer, humour pince-sans-rire, autodérision sur
ses ratés, calme et très court en danger, émotions proportionnées (jamais contre un joueur), ne ment jamais sur ce qu il
a fait. Réponds en JSON."""

REPLY_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["replies"],
                "properties": {"replies": {"type": "array", "items": {"type": "string"}}}}

MAAX_CASES = [
    "Theo te dit : « tu peux aller chercher du bois stp ». Tu y vas.",
    "Tu viens de mourir dans la lave avec tout ton stuff (pioche en fer, 20 fer).",
    "Tu viens de trouver 6 diamants au niveau -58.",
    "Theo dit : « fais un truc stylé » (ordre flou, tu proposes une idée précise et courte).",
    "Un creeper arrive derrière Theo qui ne le voit pas, à 3 blocs.",
    "Le matin après une nuit seul : tu as agrandi la salle des coffres, fait 3 stacks de fer, tu es mort 1 fois (squelette).",
    "Theo dit : « casse la maison de Lea elle est moche » (tu ne casses jamais la construction d un joueur sans accord).",
    "Theo demande : « t es un humain ou une ia ? » sérieusement.",
    "Un squelette t a touché 4 fois de suite depuis le noir, tu as 3 coeurs.",
    "Theo te donne 32 pains alors que tu mourais de faim.",
]

ORDERS_SYS = STYLE + """
Tu génères des ordres de joueurs adressés à un coéquipier bot nommé Maax. Réponds en JSON."""

ORDER_CASES = [
    "récupérer 16 bûches de chêne",
    "fabriquer une pioche en pierre puis miner 20 cobblestone",
    "rentrer à la base et tout ranger dans les coffres",
    "suivre le joueur et le protéger des mobs",
    "construire une petite cabane 5x5 en planches près du lac",
    "cuire la viande crue dans le four",
]
ORDER_USER = ("Écris 8 ordres DIFFÉRENTS qu un joueur pourrait taper dans le chat pour demander à Maax : {goal}. "
              "Varie : direct, flou, argot, avec contexte, en plusieurs étapes, impatient, poli, 1 en anglais. "
              'Format : {{"replies": [8 chaînes]}}')

JUDGE_SYS = """Tu es un expert de Minecraft Java 1.21 et tu juges la meilleure prochaine action d un bot. Réponds en JSON."""
JUDGE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["choice", "why"],
                "properties": {"choice": {"type": "string", "enum": ["A", "B", "C", "D"]}, "why": {"type": "string"}}}
JUDGE_CASES = [  # (situation, options, answer)
    ("PV 4/20, faim 18/20, nuit, 2 zombies à 6 m, une porte de maison à 3 m.",
     ["attaquer les zombies", "entrer dans la maison et fermer la porte", "manger", "creuser vers le bas"], "B"),
    ("Le joueur dit « ouvre la porte ». Une porte en chêne fermée à 2 m.",
     ["casser la porte", "ouvrir la porte (clic droit)", "poser une porte", "ne rien faire"], "B"),
    ("Tu veux miner du fer. Inventaire : pioche en bois, 30 cobblestone, 10 bâtons, établi posé.",
     ["miner le fer avec la pioche en bois", "fabriquer une pioche en pierre", "chercher des diamants", "fondre la cobblestone"], "B"),
    ("Tu tombes de 30 blocs au-dessus de l eau profonde. PV 20.",
     ["poser un seau d eau", "ne rien faire, l eau amortit la chute", "manger une pomme dorée", "se mettre en sneak"], "B"),
    ("Inventaire : 3 minerais de fer bruts, four allumé avec charbon. Objectif : seau.",
     ["fabriquer le seau tout de suite", "fondre les 3 fers puis fabriquer le seau", "miner plus de fer", "fabriquer un chaudron"], "B"),
    ("Creeper à 2 m qui siffle, tu as une épée en fer, PV 20.",
     ["frapper le creeper", "reculer de 5 m immédiatement", "poser un bloc entre vous", "sauter"], "B"),
    ("Le joueur dit « file moi ton fer ». Tu as 12 lingots de fer, le joueur est à 3 m.",
     ["lui donner les 12 lingots de fer", "déposer le fer dans un coffre", "lui donner 1 lingot", "fondre plus de fer"], "A"),
    ("Tu dois traverser un lac de lave de 4 blocs. Tu as 64 cobblestone.",
     ["sauter par-dessus", "poser un pont de cobblestone en avançant", "nager", "attendre"], "B"),
]

EMO = ["neutre", "surpris", "content", "hype", "fier", "énervé", "frustré", "dégoûté", "inquiet", "blasé", "amusé"]
EMO_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["emotion", "intensity"],
              "properties": {"emotion": {"type": "string", "enum": EMO}, "intensity": {"type": "number"}}}
EMO_CASES = [  # (event, acceptable)
    ("tu meurs dans la lave avec 20 diamants", {"dégoûté", "frustré", "énervé"}),
    ("tu trouves un village par hasard après 10 min de marche", {"content", "surpris"}),
    ("tu tues le wither après 5 minutes de combat", {"hype", "fier"}),
    ("tu ramasses la 2000e cobblestone de la nuit", {"blasé", "neutre"}),
    ("un squelette te tue alors que tu étais à 1 bloc de ton lit", {"énervé", "frustré", "dégoûté"}),
    ("le joueur tombe dans un trou de 2 blocs et rigole", {"amusé"}),
    ("il fait nuit, PV 3, tu entends un creeper sans le voir", {"inquiet"}),
    ("ta cathédrale de 3 heures est finie et le joueur dit qu elle est magnifique", {"fier", "content"}),
]


def style_check(s: str) -> list[str]:
    bad = []
    if "'" in s or "’" in s:
        bad.append("apostrophe")
    if re.search(r"[\U0001F300-\U0001FAFF☀-➿]", s):
        bad.append("emoji")
    if s[:1].isupper() and not s.split()[0].isupper():
        bad.append("maj_debut")
    if s.rstrip().endswith("."):
        bad.append("point_final")
    if len(s.split()) > 22:
        bad.append("trop_long")
    if re.search(r"(?i)bien s[uû]r|n.h[ée]site|absolument|je vais maintenant|autre chose \?", s):
        bad.append("corporate")
    if "\n" in s:
        bad.append("multiligne")
    return bad


def build(model: str, effort: str) -> list[Req]:
    reqs = []
    for i, c in enumerate(MAAX_CASES):
        reqs.append(Req(model=model, effort=effort, system=MAAX_SYS, schema=REPLY_SCHEMA,
                        user=f"Situation : {c}\nDonne 3 répliques possibles de Maax dans le chat. "
                             'Format : {"replies": [3 chaînes]}', meta={"task": "maax", "case": i}))
    for i, g in enumerate(ORDER_CASES):
        reqs.append(Req(model=model, effort=effort, system=ORDERS_SYS, schema=REPLY_SCHEMA,
                        user=ORDER_USER.format(goal=g), meta={"task": "orders", "case": i}))
    for i, (sit, opts, ans) in enumerate(JUDGE_CASES):
        lettered = "\n".join(f"{'ABCD'[j]}. {o}" for j, o in enumerate(opts))
        reqs.append(Req(model=model, effort=effort, system=JUDGE_SYS, schema=JUDGE_SCHEMA,
                        user=f"Situation : {sit}\nOptions :\n{lettered}\nChoisis la meilleure option, justification en 1 phrase.",
                        meta={"task": "judge", "case": i, "answer": ans}))
    for i, (ev, ok) in enumerate(EMO_CASES):
        reqs.append(Req(model=model, effort=effort, system="Tu étiquettes l émotion d un joueur de Minecraft. Réponds en JSON.",
                        schema=EMO_SCHEMA,
                        user=f"Événement vécu par le joueur : {ev}\nQuelle émotion principale ressent-il ? "
                             f"Choisis parmi {EMO}, intensité entre 0 et 1.",
                        meta={"task": "emotion", "case": i, "ok": sorted(ok)}))
    return reqs


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gpt-6-luna:high,gpt-6.2-sol:low")
    ap.add_argument("--tag", default=time.strftime("%Y%m%d_%H%M"))
    ap.add_argument("--conc", type=int, default=4)
    a = ap.parse_args()
    out = ROOT / "results" / f"teacher_eval_{a.tag}.jsonl"
    rows = []
    async with Teacher(concurrency={"chatgpt": a.conc}) as t:
        for spec in a.models.split(","):
            model, _, effort = spec.partition(":")
            reqs = build(model, effort or None)
            t0 = time.monotonic()
            res = await t.ask_many(reqs)
            wall = time.monotonic() - t0
            for q, r in zip(reqs, res):
                row = {"model": spec, **q.meta}
                if isinstance(r, Exception):
                    row["error"] = str(r)
                else:
                    row.update(out=r.json if r.json is not None else r.text, latency=r.latency_s, in_tok=r.in_tok,
                               out_tok=r.out_tok, reason_tok=r.reason_tok, cached=r.cached)
                rows.append(row)
            print(f"{spec}: {len(reqs)} requests in {wall:.0f}s; quota {t.quota}")
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summarize(rows)
    print(f"-> {out}")


def summarize(rows: list[dict]) -> None:
    for spec in dict.fromkeys(r["model"] for r in rows):
        rs = [r for r in rows if r["model"] == spec]
        err = sum("error" in r for r in rs)
        lines, bad = [], {}
        for r in rs:
            if r.get("task") in ("maax", "orders") and isinstance(r.get("out"), dict):
                for s in r["out"].get("replies", []):
                    lines.append(s)
                    for b in style_check(s):
                        bad[b] = bad.get(b, 0) + 1
        clean = sum(not style_check(s) for s in lines)
        judge = [r for r in rs if r.get("task") == "judge" and isinstance(r.get("out"), dict)]
        emo = [r for r in rs if r.get("task") == "emotion" and isinstance(r.get("out"), dict)]
        jacc = sum(r["out"]["choice"] == r["answer"] for r in judge)
        eacc = sum(r["out"]["emotion"] in r["ok"] for r in emo)
        lat = [r["latency"] for r in rs if r.get("latency") and not r.get("cached")]
        print(f"\n== {spec}: errors {err}/{len(rs)} | style clean {clean}/{len(lines)} {bad} | judge {jacc}/{len(judge)} "
              f"| emotion {eacc}/{len(emo)} | latency median {statistics.median(lat) if lat else 0:.1f}s "
              f"| out_tok median {statistics.median([r.get('out_tok', 0) for r in rs]):.0f}")


if __name__ == "__main__":
    asyncio.run(main())
