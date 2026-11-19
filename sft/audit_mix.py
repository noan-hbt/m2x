"""Distribution of a built SFT set: tokens per source, actions, wood share, first actions, episode length.

    python sft/audit_mix.py data/sft/final/train.jsonl [--out results/mix_final.md]

The "wood" columns count log gathering (`chop`, `mine *_log`, `mine tag:logs`): SFT v1 had 19 % of episodes starting
with wood and the model cut wood in a loop; the target is <= 5 % (datagen/quality.py `wood_first`).
"""
import argparse
import collections as C
import json
import re

WOOD = re.compile(r"<act> (?:repeat\(\d+\) )?(?:seq\[)?(?:chop\b|mine (?:\w+_log|tag:logs)\b)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--out")
    a = ap.parse_args()
    tok, n, acts, wood, first, firstw, chop = C.Counter(), C.Counter(), C.Counter(), C.Counter(), C.Counter(), C.Counter(), C.Counter()
    verbs, lens = C.Counter(), C.defaultdict(list)
    for line in open(a.path, encoding="utf-8"):
        r = json.loads(line)
        s = r["src"]
        tok[s] += r["tok"]
        n[s] += 1
        A = [l for l in r["text"].split("\n") if l.startswith("<act>")]
        acts[s] += len(A)
        lens[s].append(len(A))
        wood[s] += sum(1 for x in A if WOOD.match(x))
        chop[s] += sum(1 for x in A if re.match(r"<act> (seq\[)?chop", x))
        for x in A:
            verbs[re.sub(r"^<act> (seq\[|repeat\(\d+\) )?", "", x).split()[0].rstrip(";]")] += 1
        if A:
            first[s] += 1
            firstw[s] += bool(WOOD.match(A[0]))
    T, TA = sum(tok.values()), max(1, sum(acts.values()))
    out = [f"# Répartition de `{a.path}`", "", f"**{T / 1e6:.1f} M tokens**, {sum(n.values()):,} échantillons, {TA:,} actions.", "",
           "| source | échantillons | tokens | part | actions | actions/éch. (méd.) | % actions bois | % 1re action bois |",
           "|---|---|---|---|---|---|---|---|"]
    for s in sorted(tok, key=lambda k: -tok[k]):
        L = sorted(lens[s])
        out.append(f"| {s} | {n[s]:,} | {tok[s] / 1e6:.2f} M | {100 * tok[s] / T:.1f} % | {acts[s]:,} | {L[len(L) // 2] if L else 0} | "
                   f"{100 * wood[s] / max(1, acts[s]):.1f} % | {100 * firstw[s] / max(1, first[s]):.1f} % |")
    out += ["", f"- bois : **{100 * sum(wood.values()) / TA:.1f} %** des actions, **{100 * sum(firstw.values()) / max(1, sum(first.values())):.1f} %** "
            f"des premières actions ; `chop` : {sum(chop.values())}", "", "Verbes les plus fréquents : " +
            ", ".join(f"`{v}` {100 * c / TA:.1f} %" for v, c in verbs.most_common(15))]
    text = "\n".join(out) + "\n"
    print(text)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text)


if __name__ == "__main__":
    main()
