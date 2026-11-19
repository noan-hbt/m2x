"""Language variation pass using the M2X language teacher (`gpt-6-luna` via `teacher/client.py`).

Instead of calling the teacher once per episode (thousands of calls), we extract the most frequent unique
`<think>`, `<say>`, and `<chat>` template lines across the generated simulator-verified JSONL pools, ask Luna
in compact JSON-schema batches for 10-12 natural French variations aligned with `PERSONA.md`, validate every
variant (no `<`, no newlines, no emojis, no bench names/orders, preserves numbers & `@places`), and apply
deterministic per-episode substitution to the pools.

Every Maax `<think>`/`<say>` also gets the persona style pass (`style.maax_style`: mostly no accents/apostrophes).
`--offline` applies the cached bank only (0 teacher call).

Never touches `<act>`, `<q>`, `<meta>`, `<obs>`, `<d>`, `<res>`, or `<ev>`: simulator verification stays 100% exact.

    sim/.venv/Scripts/python datagen/vary_lang.py --in ../m2x/data/gen/fam_v2.jsonl ../m2x/data/gen/expert_v1.jsonl ../m2x/data/gen/sessions_v1.jsonl ../m2x/data/gen/nights_v1.jsonl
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
sys.path.insert(0, os.path.join(ROOT, "teacher"))
sys.path.insert(0, HERE)

from client import Req, TEACHERS, Teacher  # noqa: E402
from gen import BENCH_NAMES, BENCH_ORDERS, norm  # noqa: E402
from style import maax_style  # noqa: E402

SYSTEM_MAAX = (
    "Tu écris des variations courtes en français naturel pour Maax, un pote de serveur Minecraft (voir PERSONA.md). "
    "Règles STRICTES : tout en minuscules (sauf panique/hype rare), pas de point final, zéro emoji, pas de formule "
    "corporate/polie ('Bien sûr', 'Je vais maintenant'), style chat joueur naturel ('tkt', 'carre', 'nickel', 'jsuis', "
    "'jvais', 'jarrive', 'cest', 'vsy', 'frr'). Une seule ligne courte (3 à 14 mots), JAMAIS de caractère '<' ou '>'. "
    "Conserve EXACTEMENT tous les nombres, noms d'objets/mobs, @lieux et pseudos présents dans la phrase d'origine."
)

SYSTEM_PLAYER = (
    "Tu écris des variations courtes en français naturel de messages de joueurs Minecraft sur un serveur entre potes. "
    "Style chat familier (minuscules, abréviations naturelles 'stp', 't es', 'tu peux', 'vsy', pas de point final, zéro emoji). "
    "Une seule ligne courte, JAMAIS de caractère '<' ou '>'. "
    "Conserve EXACTEMENT tous les nombres, noms d'objets/mobs, @lieux et pseudos présents dans la phrase d'origine."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "src": {"type": "string"},
                    "alts": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["src", "alts"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}

EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff]")


def valid_alt(src, alt, kind):
    if not isinstance(alt, str):
        return False
    alt = alt.strip()
    if not alt or len(alt) > 140 or "\n" in alt or "<" in alt or ">" in alt:
        return False
    if EMOJI_RE.search(alt):
        return False
    if any(b.lower() in alt.lower().split() for b in BENCH_NAMES):
        return False
    if kind == "chat" and norm(alt) in BENCH_ORDERS:
        return False
    # Preserve all numbers and @places
    if sorted(re.findall(r"-?\d+", src)) != sorted(re.findall(r"-?\d+", alt)):
        return False
    if sorted(re.findall(r"@\w+", src)) != sorted(re.findall(r"@\w+", alt)):
        return False
    return True


def collect_templates(paths, max_per_kind=100, min_count=3):
    """Collect the most frequent unique <think>, <say>, and <chat> bodies across JSONL files."""
    counts = {"think": Counter(), "say": Counter(), "chat": Counter()}
    for path in paths:
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                texts = [rec["stream"]] if "stream" in rec else (rec.get("windows") or [])
                for txt in texts:
                    for l in txt.split("\n"):
                        if l.startswith("<think> "):
                            counts["think"][l[8:].strip()] += 1
                        elif l.startswith("<say> "):
                            counts["say"][l[6:].strip()] += 1
                        elif l.startswith("<chat "):
                            _, _, body = l.partition("> ")
                            if body:
                                counts["chat"][body.strip()] += 1
    out = {}
    for k, c in counts.items():
        # skip lines with dynamic coordinates or many numbers (keep reusable templates)
        picks = [s for s, n in c.most_common(max_per_kind * 3) if n >= min_count and len(re.findall(r"-?\d+", s)) <= 1]
        out[k] = picks[:max_per_kind]
    return out


async def fetch_variations(templates, bank_path, n_alts=8, batch_size=12):
    bank = json.load(open(bank_path, encoding="utf-8")) if os.path.exists(bank_path) else {"think": {}, "say": {}, "chat": {}}
    model, effort = TEACHERS["language"]
    reqs = []
    for kind, lines in templates.items():
        missing = [s for s in lines if s not in bank.get(kind, {})]
        for i in range(0, len(missing), batch_size):
            chunk = missing[i : i + batch_size]
            sys_p = SYSTEM_PLAYER if kind == "chat" else SYSTEM_MAAX
            role_fr = {"think": "pensées internes courtes (<think>)", "say": "répliques chat de Maax (<say>)",
                       "chat": "messages de joueurs (<chat>)"}[kind]
            user_p = (
                f"Donne {n_alts} variations naturelles et variées en français pour chacune de ces {role_fr}. "
                f"Retourne un JSON {{\"items\": [{{\"src\": \"...\", \"alts\": [...]}}]}} avec exactement les mêmes 'src'.\n"
                + json.dumps(chunk, ensure_ascii=False)
            )
            reqs.append((kind, chunk, Req(model=model, effort=effort, system=sys_p, user=user_p, schema=SCHEMA)))

    if not reqs:
        print("all templates already cached in bank")
        return bank

    print(f"calling {model} ({effort}) for {len(reqs)} batches ({sum(len(c) for _, c, _ in reqs)} templates)...", flush=True)
    async with Teacher() as t:
        resps = await asyncio.gather(*(t.ask(r) for _, _, r in reqs), return_exceptions=True)

    ok_batches, quota = 0, {}
    for (kind, chunk, _), resp in zip(reqs, resps):
        if isinstance(resp, Exception):
            print(f"  WARN batch {kind}: {resp}", flush=True)
            continue
        ok_batches += 1
        if resp.quota:
            quota = resp.quota
        data = resp.json or {}
        for item in data.get("items", []):
            src = item.get("src", "").strip()
            if src not in chunk:
                continue
            alts = [a.strip() for a in item.get("alts", []) if valid_alt(src, a, kind)]
            if src not in alts:
                alts.insert(0, src)
            bank.setdefault(kind, {})[src] = list(dict.fromkeys(alts))

    os.makedirs(os.path.dirname(os.path.abspath(bank_path)), exist_ok=True)
    with open(bank_path, "w", encoding="utf-8") as f:
        json.dump(bank, f, ensure_ascii=False, indent=1)
    print(f"done: {ok_batches}/{len(reqs)} batches ok, quota={quota}, saved -> {bank_path}", flush=True)
    return bank


def rewrite_text(txt, bank, rng, stats):
    out = []
    for l in txt.split("\n"):
        if l.startswith("<think> "):
            body = l[8:].strip()
            alts = bank["think"].get(body)
            if alts and len(alts) > 1:
                body = rng.choice(alts)
                stats["think"] += 1
            out.append(f"<think> {maax_style(body, rng)}")
        elif l.startswith("<say> "):
            body = l[6:].strip()
            alts = bank["say"].get(body)
            if alts and len(alts) > 1:
                body = rng.choice(alts)
                stats["say"] += 1
            out.append(f"<say> {maax_style(body, rng)}")
        elif l.startswith("<chat "):
            head, sep, body = l.partition("> ")
            if sep:
                b = body.strip()
                alts = bank["chat"].get(b)
                if alts and len(alts) > 1:
                    b = rng.choice(alts)
                    stats["chat"] += 1
                out.append(f"{head}> {b}")
            else:
                out.append(l)
        else:
            out.append(l)
    return "\n".join(out)


def apply_bank(paths, bank):
    for path in paths:
        if not os.path.exists(path):
            continue
        stats = Counter()
        tmp = path + ".tmp"
        n = 0
        with open(path, encoding="utf-8") as fin, open(tmp, "w", encoding="utf-8") as fout:
            for i, line in enumerate(fin):
                rec = json.loads(line)
                rng = random.Random(rec.get("task", {}).get("seed", i) * 31 + 7)
                if "stream" in rec:
                    rec["stream"] = rewrite_text(rec["stream"], bank, rng, stats)
                if "windows" in rec:
                    rec["windows"] = [rewrite_text(w, bank, rng, stats) for w in rec["windows"]]
                rec["lang_varied"] = True
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
        os.replace(tmp, path)
        print(f"rewrote {n} records in {os.path.basename(path)}: {dict(stats)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inputs", nargs="+", required=True)
    ap.add_argument("--bank", default=os.path.join(HERE, "lang_bank_luna.json"))
    ap.add_argument("--max-per-kind", type=int, default=80)
    ap.add_argument("--alts", type=int, default=8)
    ap.add_argument("--offline", action="store_true", help="never call the teacher: apply the cached bank (+ style) only")
    ap.add_argument("--style-only", action="store_true", help="only the Maax style pass (for lots already varied)")
    args = ap.parse_args()
    if args.style_only:
        apply_bank(args.inputs, {"think": {}, "say": {}, "chat": {}})
        return
    templates = collect_templates(args.inputs, max_per_kind=args.max_per_kind)
    bank = json.load(open(args.bank, encoding="utf-8")) if os.path.exists(args.bank) else {"think": {}, "say": {}, "chat": {}}
    missing = {k: sum(s not in bank.get(k, {}) for s in v) for k, v in templates.items()}
    print("templates selected:", {k: len(v) for k, v in templates.items()}, "missing from bank:", missing, flush=True)
    if not args.offline:
        bank = asyncio.run(fetch_variations(templates, args.bank, n_alts=args.alts))
    apply_bank(args.inputs, bank)


if __name__ == "__main__":
    main()
