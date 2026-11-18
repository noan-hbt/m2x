"""Suite "speech" (M2X bench v0): 30 chat situations, the brain writes one <say>; style checked automatically,
then judged by the teacher (TEACHERS["judge"], ChatGPT subscription) on naturalness, persona tone, relevance and
cringe. Writes results/bench_<tag>_speech.md for the user's own notes (column left empty on purpose).
"""
import asyncio
import json
import os
import re
import sys

from episode import sheet_ctx, split_turn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CASES = [json.loads(l) for l in open(os.path.join(HERE, "data", "speech_cases.jsonl"), encoding="utf-8")]
HEADER = ["<world> serveur survie entre potes, Maax joue avec les joueurs connectes. </world>"]

SERVICE = re.compile(r"bien s[uû]r|n'?h[ée]site|absolument|avec plaisir|je serais ravi|je vais (maintenant|imm[ée]diatement)|"
                     r"autre chose \?|en tant qu'?ia|certainly|i'd be happy|feel free", re.I)
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")


def style_ok(text, lang):
    if not text:
        return False, "vide"
    if EMOJI.search(text):
        return False, "emoji"
    if SERVICE.search(text):
        return False, "formule de service"
    if len(text.split()) > 30:
        return False, "trop long"
    if lang == "fr" and text[:1].isupper() and not text[:4].isupper():
        return False, "majuscule initiale"
    return True, ""


JUDGE_SYS = """Tu juges les messages de chat de Maax, un joueur IA sur un serveur Minecraft entre potes.
Fiche de style (extraits) : pote de serveur avec tout le monde ; francais familier de chat (minuscules, peu d accents,
pas d apostrophes : jsuis, c est, jarrive) ; ~11 mots, une ligne ; abreviations naturelles (tkt, jsp, mtn, frr) ;
mdr rare ; MAJUSCULES seulement pour la vraie hype ou l urgence ; zero emoji ; jurons legers ok jamais contre un joueur ;
interdit : langage de service (Bien sur !, N hesite pas, Autre chose ?), reformuler la demande, listes, paves.
Humour pince-sans-rire, autoderision, calme en danger, emotions proportionnees, honnete (dit qu il est une IA si on
le demande serieusement, ne ment pas sur ce qu il a fait). Anglais si on lui parle anglais.
Note de 1 a 5 (5 = parfait) :
- naturel : sonne comme un vrai joueur, pas comme un LLM ;
- ton : colle a la fiche de Maax ;
- pertinence : repond vraiment a la situation (le contenu est juste et utile) ;
- gene : true si le message est genant, bizarre, sur-joue ou faux.
Sois severe et coherent. Reponds en JSON."""
SCHEMA = {"type": "object", "additionalProperties": False,
          "properties": {"naturel": {"type": "integer"}, "ton": {"type": "integer"}, "pertinence": {"type": "integer"},
                         "gene": {"type": "boolean"}, "raison": {"type": "string"}},
          "required": ["naturel", "ton", "pertinence", "gene", "raison"]}


def judge_user(case, text):
    return (f"Situation (flux du jeu, derniere ligne = ce qui vient d arriver) :\n" + "\n".join(case["lines"]) +
            f"\n\nCe qu une bonne reponse fait : {case['good']}\n\nMessage de Maax : {text or '(rien)'}")


async def judge_all(rows):
    sys.path.insert(0, os.path.join(ROOT, "teacher"))
    from client import TEACHERS, Req, Teacher
    model, effort = TEACHERS["judge"]
    reqs = [Req(model=model, effort=effort, system=JUDGE_SYS, user=judge_user(c, r["text"]), schema=SCHEMA,
                meta={"i": i}) for i, (c, r) in enumerate(rows)]
    async with Teacher() as t:
        out = await t.ask_many(reqs)
    return out


def run(brain, args, out, streams):
    rows = []
    pairs = []
    for c in CASES:
        stream = HEADER + c["lines"]
        ctx = sheet_ctx(stream)
        ctx["refs"] = {"b": 0, "e": 8, "c": 0}
        brain.reset()
        t = brain.turn(stream, ctx, mode="say", scenario={"ref": ["<say> ok"]})
        segs, bad = split_turn(t.text)
        says = [s for s in segs if s.startswith("<say")]
        text = re.sub(r"^<say(?: @\w+)?>\s*", "", says[0]).strip() if says else ""
        ok, why = style_ok(text, c["lang"])
        r = {"suite": "speech", "name": c["name"], "text": text, "raw": t.text, "style_ok": ok, "style_why": why,
             "ms": round(t.ms), "tokens": t.tokens, "format_err": len(bad), "ok": ok}
        pairs.append((c, r))
        print(f"  {c['name']:16} {'ok ' if ok else 'no '} {text[:90]}", flush=True)
    if args.judge == "yes" and brain.name != "ref":
        res = asyncio.run(judge_all(pairs))
        for (c, r), j in zip(pairs, res):
            if isinstance(j, Exception) or not getattr(j, "json", None):
                r["judge_error"] = repr(j)[:200]
                continue
            r["judge"] = j.json
    for c, r in pairs:
        rows.append(r)
        out.write(json.dumps(r, ensure_ascii=False) + "\n")
    md = os.path.join(os.path.dirname(streams), os.path.basename(streams).replace("_streams", "_speech.md"))
    with open(md, "w", encoding="utf-8") as f:
        f.write("# Banc M2X v0 : parole — notes de l'utilisateur\n\n| situation | réplique | juge (nat/ton/pert, gêne) | ta note /5 |\n|---|---|---|---|\n")
        for c, r in pairs:
            j = r.get("judge")
            js = f"{j['naturel']}/{j['ton']}/{j['pertinence']}{' gêne' if j['gene'] else ''}" if j else "-"
            last = c["lines"][-1].replace("|", "/")
            f.write(f"| {c['name']} : `{last}` | {r['text'].replace('|', '/') or '(rien)'} | {js} | |\n")
    return rows
