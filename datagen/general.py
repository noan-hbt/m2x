"""Data v2, track F: general text replay so the model keeps K2's ordinary abilities (DATA_V2.md §1, 7 %).

Source: K2-Horizon's own SFT mix, `IFM/TxT360-3efforts` (CC BY 4.0), low-effort splits (short `think_faster`
reasoning, close to what M2X should do). Download a few shards first (not versioned, ~230 MB each):

    mkdir -p data/ext/txt360 && cd data/ext/txt360
    curl -L -o chat_low-00000-of-00004.parquet https://huggingface.co/datasets/IFM/TxT360-3efforts/resolve/main/chat/low-00000-of-00004.parquet
    curl -L -o instructions-with-constraints_low-00000-of-00003.parquet https://huggingface.co/datasets/IFM/TxT360-3efforts/resolve/main/instructions-with-constraints/low-00000-of-00003.parquet
    sim/.venv/bin/python datagen/general.py [--chars 11e6]     # -> data/general/txt360_v1.jsonl

Each record is rendered in K2's native chat format (same tokens as its chat template, low effort), so this replay
looks exactly like what K2 was trained on. Filters: single- or multi-turn user/assistant only (no tools/system),
English or French, total length 300-6 000 characters, no bench names, exact-duplicate prompts removed. French is
oversampled (all French rows kept first), then English fills the character budget.
"""
import argparse
import glob
import json
import os
import random
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "data", "ext", "txt360")
OUT = os.path.join(ROOT, "data", "general", "txt360_v1.jsonl")

RX_BENCH = re.compile(r"\b(?:Lina|Tomy|Sam|Kev)\b")
FR = set("le la les des une est pas que qui pour dans avec sur vous nous je tu il elle mais ou donc car ce cette "
         "sont être avoir fait plus très bien comme".split())
EN = set("the and is are of to in that it for with you this be on not as have was but what can".split())
# Spanish / Italian / Portuguese share "la", "que", "il", "con"... with French: words that are NOT French
OTHER = set("el los las del y es por para como más pero este esta también muy hola gracias usted puedo "
            "della che è sono gli delle nel questo anche perché più degli alla di per una sulla "
            "não uma com os em mais você obrigado".split())
RX_WORD = re.compile(r"[a-zàâçéèêëîïôûùüÿœñãõòì']+", re.I)


def lang(text):
    w = RX_WORD.findall(text[:2000].lower())
    if len(w) < 20:
        return None
    fr = sum(x in FR for x in w) / len(w)
    en = sum(x in EN for x in w) / len(w)
    other = sum(x in OTHER for x in w) / len(w)
    if other > 0.03 or "¿" in text or "¡" in text:
        return None
    if fr > 0.08 and fr > en:
        return "fr"
    if en > 0.08 and en > fr:
        return "en"
    if sum(c.isascii() for c in text[:2000]) / max(1, len(text[:2000])) > 0.97 and en > 0.04:
        return "en"
    return None


def render(msgs):
    """K2 chat format (chat_template.jinja), low effort: think_faster block before each assistant answer."""
    out = []
    for m in msgs:
        if m["role"] == "user":
            out.append("<|ifm|im_start|>user\n" + m["content"] + "<|ifm|im_end|>")
        else:
            th = m.get("think_faster") or ""
            out.append("<|ifm|im_start|>assistant\n<ifm|think_faster>\n" + th + "</ifm|think_faster>"
                       + m["content"] + "<|ifm|im_end|>")
    return "".join(out)


def rows():
    import pyarrow.parquet as pq
    for path in sorted(glob.glob(os.path.join(SRC, "*.parquet"))):
        sub = os.path.basename(path).split("_low")[0]
        t = pq.read_table(path, columns=["messages"])
        for i, s in enumerate(t.column("messages").to_pylist()):
            yield sub, i, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chars", type=float, default=11e6, help="character budget (~2.5 chars/token)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    cand = {"fr": [], "en": []}
    seen = set()
    skipped = {}
    for sub, i, s in rows():
        try:
            msgs = json.loads(s)
        except Exception:
            continue
        why = None
        if not msgs or any(m.get("role") not in ("user", "assistant") or not isinstance(m.get("content"), str)
                           for m in msgs) or msgs[-1]["role"] != "assistant":
            why = "roles"
        else:
            text = render(msgs)
            if not 300 <= len(text) <= 6000:
                why = "length"
            elif RX_BENCH.search(text):
                why = "bench_name"
            else:
                key = msgs[0]["content"].strip().lower()[:300]
                if key in seen:
                    why = "dup"
                else:
                    lg = lang(msgs[0]["content"] + " " + msgs[-1]["content"])
                    if lg is None:
                        why = "lang"
                    else:
                        seen.add(key)
                        cand[lg].append((sub, i, text))
        if why:
            skipped[why] = skipped.get(why, 0) + 1
    rng.shuffle(cand["fr"])
    rng.shuffle(cand["en"])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    tot = 0
    n = {"fr": 0, "en": 0}
    with open(args.out, "w", encoding="utf-8") as f:
        for lg in ("fr", "en"):
            for sub, i, text in cand[lg]:
                if tot >= args.chars:
                    break
                f.write(json.dumps({"family": "general", "task": {"kind": f"txt360_{sub}_{lg}", "seed": i, "src": "txt360"},
                                    "ok": True, "text": text}, ensure_ascii=False) + "\n")
                tot += len(text)
                n[lg] += 1
    print(f"candidates fr {len(cand['fr'])} en {len(cand['en'])}; skipped {skipped}")
    print(f"wrote fr {n['fr']} + en {n['en']} rows, {tot/1e6:.1f} M chars -> {args.out}")


if __name__ == "__main__":
    main()
