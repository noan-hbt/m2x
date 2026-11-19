"""Grounded thoughts and chat: the language teacher rewrites every <think> and <say> of an episode IN CONTEXT.

Why (live test 2026-11-19, `results/bench_m2x_v1_real_streams`): the SFT v1 thoughts are labels, not reasons
(4 302 distinct <think> for 152 273 in data/sft/v1; after a failure 83 % cite no fact: "ca passe pas, autre
plan"), and M2X copies that: it repeats a failing action with "je change de plan", claims "cest bon jai 8 buches"
with 1 log (323 such lies in the data), ignores greetings. The per-template bank of vary_lang.py varies the wording
but cannot ground it: a template does not see the episode.

Here the teacher (`gpt-6-luna` high) reads the whole episode (compact: first sheet trimmed, later sheets reduced to
their header lines) with numbered slots and returns new text for each slot:
- <think>: why the next action, from facts already in the stream (the cause of the last failure, counts,
  distances, who asked what, hp/food), never the future result; no empty "autre plan";
- <say>: true to the stream (no success claimed after a failure, counts from the inventory), answers what the
  player asked (greetings and questions included).
Actions, queries, results: untouched, the simulator verification stays exact.

Every new line is checked (one line, no '<' '>' '$', length, numbers it cites must appear earlier in the stream,
no bench names, no new player names), else the original is kept. Then the Maax style pass (style.maax_style).

    sim/.venv/Scripts/python datagen/ground_lang.py --in data/gen/fam_p1_v1.jsonl --limit 20 --out-dir data/gen/grounded
    sim/.venv/Scripts/python datagen/ground_lang.py --in data/gen/fam_*.jsonl --frac 0.5 --jobs 8

Output: a full copy of each input file in --out-dir/<same name> (the originals stay): the selected records
rewritten (`grounded: {model, effort, slots}`), the others unchanged. Selection: --frac of the records, episodes with
a failure / surprise / player chat first (the others count 0.3), at most --limit per file. Teacher answers are cached (teacher/client.py), so a rerun
costs nothing.
"""
import argparse
import asyncio
import glob
import json
import os
import random
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "teacher"))
sys.path.insert(0, HERE)

from client import Req, TEACHERS, Teacher  # noqa: E402
from style import maax_style  # noqa: E402

BENCH_NAMES = {"Lina", "Tomy", "Sam", "Kev"}

SYSTEM = """Tu réécris les pensées et les répliques de Maax, un joueur de Minecraft (un bot, mais il joue comme un pote de serveur), dans le journal d'une vraie partie.

Le journal : <obs> = sa fiche (position, vie, inventaire, blocs et entités autour), <chat NOM> = un joueur lui parle, <act> = son action, <res> = le résultat (ok / partial / failed + cause + objets gagnés ou perdus), <ev> = un événement (surprise = l'action n'a pas donné ce qu'il attendait), <d> = ce qui a changé autour. Les actions et les résultats sont VRAIS : tu ne les changes pas.

Certaines lignes portent un numéro [T..] (pensée <think>) ou [S..] (réplique <say>, dite dans le chat). Tu écris un nouveau texte pour CHAQUE numéro.

Pensée [T] : ce que Maax se dit juste avant d'agir. Elle donne la RAISON de ce qu'il fait ensuite, à partir de ce qu'il sait À CE MOMENT (lignes au-dessus seulement, jamais le résultat qui suit) :
- après un échec ou une surprise : la cause précise et le changement de plan précis (« pas darbre a 32 blocs, jexplore au nord », « coince par la roche, je contourne par lest », « que 2 buches sur 8, jen recoupe »), jamais « ca marche pas, autre plan » sans dire quoi ;
- les nombres utiles quand ils comptent (ce qui manque, ce qu'il a, la vie, la distance) ;
- si un joueur a demandé quelque chose : le lien avec la demande ;
- 4 à 16 mots, une seule phrase, première personne, pas de nom de commande ni de $b0/$e1 ;
- jamais deux fois la même pensée dans l'épisode : varie la tournure.

Réplique [S] : ce qu'il écrit aux joueurs.
- VRAIE : il ne dit jamais qu'il a fini, ni qu'il a un objet ou un nombre, si le journal au-dessus dit le contraire (regarde les <res> et l'inventaire). Si la réplique d'origine ment, corrige-la (« jai que 2 buches, jen cherche encore »).
- Elle répond à ce qu'on lui a dit : une question a une réponse, un salut a un salut, une blague peut avoir une blague.
- Courte (2 à 20 mots), naturelle, ton de pote ; garde l'intention d'origine quand elle est juste.

Style Maax : minuscules, pas de point final, quasi jamais d'accents ni d'apostrophes (« jvais », « cest », « jai », « ya »), argot léger (« tkt », « carre », « nickel », « jsuis »), zéro emoji, zéro formule polie ou de service (« bien sur », « je vais maintenant »). Langue de la ligne d'origine (souvent le français ; anglais si le joueur parle anglais).

Ne cite que des nombres et des noms qui apparaissent dans le journal au-dessus de la ligne. Pas de pseudo inventé.

Réponds en JSON : {"items": [{"id": "T1", "text": "..."}, ...]} avec tous les numéros, dans l'ordre."""

SCHEMA = {
    "type": "object",
    "properties": {"items": {"type": "array", "items": {
        "type": "object", "properties": {"id": {"type": "string"}, "text": {"type": "string"}},
        "required": ["id", "text"], "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False,
}

MAX_PROMPT_LINES = 160   # longer texts are cut into several requests (each sees the lines before it, trimmed)
EMOJI = re.compile(r"[\U0001F300-\U0001FAFF☀-➿]")


def compact(lines):
    """Prompt view of the stream: the first sheet trimmed (header, inventory, 8 blocks, 8 entities, chests);
    later sheets reduced to their first 3 lines. Returns (view lines, map view index -> stream index)."""
    out, idx = [], []
    i, n_obs = 0, 0
    while i < len(lines):
        l = lines[i]
        if l.startswith("<obs>"):
            j = i
            while j < len(lines) and not lines[j].startswith("</obs>"):
                j += 1
            body = lines[i + 1:j]
            if n_obs == 0:
                keep, sec, k = [], None, 0
                for b in body:
                    if b in ("blocks", "entities", "chests"):
                        sec, k = b, 0
                        keep.append(b)
                        continue
                    k += 1
                    if sec is None or k <= 8:
                        keep.append(b)
            else:
                keep = body[:3] + ["(fiche complete)"]
            out.append("<obs>")
            idx.append(None)
            for b in keep:
                out.append(b)
                idx.append(None)
            out.append("</obs>")
            idx.append(None)
            n_obs += 1
            i = j + 1
            continue
        out.append(l)
        idx.append(i)
        i += 1
    return out, idx


def numbers(s):
    return set(re.findall(r"\d+", s))


def valid(new, old, kind, before, names):
    if not new or "\n" in new or any(c in new for c in "<>$`") or EMOJI.search(new):
        return False
    w = len(new.split())
    if kind == "T" and not (2 <= w <= 20):
        return False
    if kind == "S" and not (1 <= w <= 26):
        return False
    if numbers(new) - numbers(before) - numbers(old):
        return False                              # a number that the stream above does not contain
    caps = set(re.findall(r"\b[A-Z][A-Za-z0-9_]{2,}\b", new))
    if caps & BENCH_NAMES:
        return False
    for c in caps:                                # player-like names must already be in the stream
        if re.search(r"[0-9_]", c) or c in names:
            if c not in before and c not in old:
                return False
    return True


def slots_of(lines):
    return [i for i, l in enumerate(lines) if l.startswith("<think> ") or re.match(r"<say( @\w+)?> ", l)]


def build_requests(lines, model, effort, tag):
    """One or more requests for a text; each slot id is T<k>/S<k> with k = stream line index."""
    view, idx = compact(lines)
    slot_set = set(slots_of(lines))
    reqs = []
    start = 0
    while start < len(view):
        end = min(len(view), start + MAX_PROMPT_LINES)
        # context: the first sheet + the 40 lines before the chunk
        head = []
        if start > 0:
            first_end = next((k for k, v in enumerate(view) if v == "</obs>"), -1) + 1
            head = view[:first_end] + ["(...)"] + view[max(first_end, start - 40):start]
        body, ids = [], []
        for k in range(start, end):
            si = idx[k]
            if si is not None and si in slot_set:
                kind = "T" if view[k].startswith("<think>") else "S"
                body.append(f"[{kind}{si}] {view[k]}")
                ids.append(f"{kind}{si}")
            else:
                body.append(view[k])
        if ids:
            user = "Journal :\n" + "\n".join(head + body) + f"\n\nNuméros à réécrire : {', '.join(ids)}"
            reqs.append((ids, Req(model=model, effort=effort, system=SYSTEM, user=user, schema=SCHEMA, meta={"tag": tag})))
        start = end
    return reqs


def apply(lines, answers, rng, stats, names):
    out = list(lines)
    for sid, text in answers.items():
        kind, si = sid[0], int(sid[1:])
        if si >= len(lines):
            continue
        old_line = lines[si]
        prefix, _, old = old_line.partition("> ")
        prefix += "> "
        text = " ".join(str(text).split()).rstrip(".")
        before = "\n".join(lines[:si])
        if not valid(text, old, kind, before, names):
            stats[f"rejected_{kind}"] += 1
            continue
        out[si] = prefix + maax_style(text, rng)
        stats[f"changed_{kind}"] += 1
    return out


def texts_of(rec):
    if isinstance(rec.get("stream"), str):
        return [("stream", None, rec["stream"])]
    if isinstance(rec.get("stream"), list):
        return [("stream_list", None, "\n".join(rec["stream"]))]
    return [("windows", k, w) for k, w in enumerate(rec.get("windows") or [])]


def put_text(rec, where, k, text):
    if where == "stream":
        rec["stream"] = text
    elif where == "stream_list":
        rec["stream"] = text.split("\n")
    else:
        rec["windows"][k] = text


async def run(args):
    files = sorted({f for p in args.inp for f in glob.glob(p)})
    model, effort = args.model, args.effort
    rng_pick = random.Random(args.seed)
    jobs = []        # (file, rec_index, rec, [(where, k, lines, reqs)])
    all_recs = {}
    for fn in files:
        with open(fn, encoding="utf-8") as f:
            recs = [json.loads(l) for l in f]
        # priority: episodes where the reasons matter (a failure, a surprise, a player talking)
        def prio(r):
            t = json.dumps(r.get("stream") or r.get("windows"), ensure_ascii=False)
            return 1.0 if ("<ev> surprise" in t or "<res> failed" in t or "<res> partial" in t or "<chat " in t) else 0.3
        sel = [i for i in range(len(recs)) if rng_pick.random() < args.frac * prio(recs[i])]
        if args.limit:
            sel = sel[:args.limit]
        all_recs[fn] = recs
        for i in sel:
            parts = []
            for where, k, text in texts_of(recs[i]):
                lines = text.split("\n")
                parts.append((where, k, lines, build_requests(lines, model, effort, f"{os.path.basename(fn)}:{i}")))
            jobs.append((fn, i, recs[i], parts))
        jobs_file = [j for j in jobs if j[0] == fn]
        print(f"{os.path.basename(fn)}: {len(recs)} records, {len(jobs_file)} selected", flush=True)
    all_reqs = [r for j in jobs for p in j[3] for r in p[3]]
    print(f"{len(all_reqs)} requests to {model} ({effort}), {sum(len(ids) for ids, _ in all_reqs)} slots", flush=True)
    if args.dry:
        print(all_reqs[0][1].user[:3000] if all_reqs else "")
        return

    sem = asyncio.Semaphore(args.jobs)
    done = Counter()
    quota = {}

    async with Teacher() as t:
        async def one(req):
            async with sem:
                try:
                    r = await t.ask(req)
                except Exception as e:  # noqa: BLE001
                    done["error"] += 1
                    print(f"  ! {req.meta.get('tag')}: {str(e)[:160]}", flush=True)
                    return None
                done["ok"] += 1
                done["cached"] += r.cached
                if r.quota:
                    quota.update(r.quota)
                if done["ok"] % 25 == 0:
                    print(f"  {done['ok']}/{len(all_reqs)} (cache {done['cached']}, erreurs {done['error']}) quota {quota}", flush=True)
                return r
        resps = await asyncio.gather(*(one(r) for _, r in all_reqs))

    by_req = {id(req): resp for (_, req), resp in zip(all_reqs, resps)}
    stats = Counter()
    os.makedirs(args.out_dir, exist_ok=True)
    out_recs = {}
    for fn, i, rec, parts in jobs:
        rng = random.Random(f"{os.path.basename(fn)}:{i}")
        names = set(re.findall(r"<chat (\w+)>", json.dumps(rec, ensure_ascii=False)))
        n_slots = 0
        for where, k, lines, reqs in parts:
            answers = {}
            for ids, req in reqs:
                resp = by_req.get(id(req))
                n_slots += len(ids)
                if resp is None or not isinstance(resp.json, dict):
                    stats["missing"] += len(ids)
                    continue
                got = {str(it.get("id", "")).strip("[] "): it.get("text", "") for it in resp.json.get("items", [])}
                for sid in ids:
                    if sid in got:
                        answers[sid] = got[sid]
                    else:
                        stats["missing"] += 1
            put_text(rec, where, k, "\n".join(apply(lines, answers, rng, stats, names)))
        rec["grounded"] = {"model": model, "effort": effort, "slots": n_slots}
        out_recs.setdefault(fn, []).append(rec)
    for fn, recs in all_recs.items():           # full copy: rewritten records in place, the others unchanged
        out = os.path.join(args.out_dir, os.path.basename(fn))
        with open(out, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"-> {out} ({len(recs)} records, {len(out_recs.get(fn, []))} grounded)", flush=True)
    print(f"requests ok {done['ok']} (cache {done['cached']}), errors {done['error']} | {dict(stats)} | quota {quota}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", nargs="+", required=True)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "data", "gen", "grounded"))
    ap.add_argument("--frac", type=float, default=1.0, help="share of records rewritten (the others are not copied)")
    ap.add_argument("--limit", type=int, default=0, help="max records per file")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--model", default=TEACHERS["language"][0])
    ap.add_argument("--effort", default=TEACHERS["language"][1])
    ap.add_argument("--dry", action="store_true", help="print the first request, no call")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
