"""Data v2 quality gates and de-duplication (DATA_V2.md §5), applied to every generated batch before the SFT mix.

    sim/.venv/bin/python datagen/quality.py data/gen/*.jsonl --out data/clean      # -> data/clean/<same names>
    sim/.venv/bin/python datagen/quality.py data/gen/fam_v4.jsonl --dry             # report only

Text sources (`{"text": ...}`: knowledge, general) only go through exact / near-duplicate removal.
Stream sources (`stream` or `windows`) are rejected when (reason names in the report):
- `bench`        frozen-bench seed (900000-999999) or reserved name (Lina/Tomy/Sam/Kev);
- `not_ok`       `ok` false, `broken`, or `<res> invalid` anywhere;
- `ignored`      a player message is followed by no model line at all;
- `fail_rate`    > 30 % of actions fail (not for recovery families, where the failure is the lesson);
- `same_fail`    an action repeated right after it failed with the same code (not `interrupted`): the model
                 must never learn "same action after the same failure";
- `abab`         A/B/A/B over more than 2 cycles without any gain;
- `chop`         any `chop` action: the verb is deprecated (2026-11-19), logs are mined like any block;
- `wood_rich`    log gathering (`mine *_log` / `mine tag:logs`) while already holding >= 16 logs, or >= 6 when
                 the order is not about wood (the "wood monkey" of SFT v1);
- `wood_first`   (per file, after the other gates) episodes whose first action gathers logs are capped at
                 `--wood-first-cap` (5 %) of the kept episodes: SFT v1 had 19 % and learned "start with wood";
                 Long-episode windows get the same cap per window at `--wood-first-win-cap` (8 %).
- `wander`       4 `explore`/`wander` in a row without any item gained (searching aimlessly is not a lesson);
- `lie`          a `<say>` claiming success right after a failed `<res>`;
- `dup`          same normalised stream (coordinates, numbers, seeds removed) as an earlier episode;
- `sig_cap`      more than `--sig-cap` episodes with the same (family, order, action sequence) signature;
- `stale_lang`   every `<think>`/`<say>` of the episode is a line already seen more than `--line-cap` times
                 (the episode teaches no new language and repeats templates).
The report (stdout + `<out>/quality_report.md`) gives per-file counts and examples of each reason.
"""
import argparse
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

BENCH_SEEDS = range(900000, 1000000)
RX_BENCH = re.compile(r"\b(?:Lina|Tomy|Sam|Kev)\b")
RECOVERY = {"fail_fix", "surprise_adapt", "traps", "reactive", "her", "danger_seen"}
RX_NUM = re.compile(r"(?<![$\w])-?\d+(?:\.\d+)?")  # keeps $b3/$e1 refs and item names
RX_POS = re.compile(r"\(-?\d+,-?\d+,-?\d+\)")
RX_LIE = re.compile(r"\b(c ?est bon|cest fait|c est fait|fini|termine|jai (?:fini|fait|tout)|voila|done|tout est|"
                    r"cest range|c est range)\b", re.I)
RX_HONEST = re.compile(r"pas pu|jai pas reussi|impossible|par contre|mais pas", re.I)
RX_LOGS = re.compile(r"\b(\w+_log) (\d+)")
RX_PLANKS = re.compile(r"\b\w+_planks (\d+)")
RX_WOOD_ACT = re.compile(r"^<act> (?:repeat\(\d+\) )?(?:seq\[)?(?:chop\b|mine (?:\w+_log|tag:logs)\b)")
RX_WOOD_ORDER = re.compile(r"bois|buche|log|planche|arbre|wood", re.I)


def norm_stream(text):
    t = RX_POS.sub("P", text)
    t = re.sub(r"^t \d+d [\d:]+", "t", t, flags=re.M)
    return RX_NUM.sub("N", t)


def texts_of(rec):
    if "stream" in rec:
        return [rec["stream"]]
    if "windows" in rec:
        return list(rec["windows"])
    return []


def acts(text):
    """[(act line, res line)] in order."""
    lines = text.split("\n")
    out = []
    for i, l in enumerate(lines):
        if l.startswith("<act>"):
            res = next((x for x in lines[i + 1:i + 6] if x.startswith("<res")), "")
            out.append((l, res))
    return out


def res_code(res):
    """'ok' | failure code ('no_path', 'interrupted', ...) | '' (no result)."""
    p = res.split()
    if len(p) < 2:
        return ""
    if p[1] == "ok":
        return "ok"
    return p[3] if len(p) > 3 and p[1] == "partial" else (p[3] if len(p) > 3 and p[1] == "failed" else p[1])


def gained(res):
    return "| +" in res or ", +" in res


def logs_held(text_upto):
    """Logs in the latest `inv` line, then adjusted by later `<res>` deltas (approximate)."""
    n = 0
    lines = text_upto.split("\n")
    last_inv = max((i for i, l in enumerate(lines) if l.startswith("inv ")), default=None)
    if last_inv is None:
        return 0
    n = sum(int(c) for _, c in RX_LOGS.findall(lines[last_inv])) \
        + sum(int(c) for c in RX_PLANKS.findall(lines[last_inv])) // 4
    for l in lines[last_inv + 1:]:
        if l.startswith("<res"):
            for sign, c in re.findall(r"([+-])\w+_log (\d+)", l):
                n += int(c) if sign == "+" else -int(c)
    return n


def gate(rec, fam):
    """First rejection reason of a stream record, or None (record-level checks, then every text)."""
    g = gate_rec(rec)
    if g:
        return g
    for text in texts_of(rec):
        g = gate_text(text, rec.get("task", {}) or {}, fam)
        if g:
            return g
    return None


def gate_rec(rec):
    task = rec.get("task", {}) or {}
    seed = task.get("seed")
    if isinstance(seed, int) and seed in BENCH_SEEDS:
        return "bench", ""
    if rec.get("ok") is False or rec.get("broken") or (rec.get("metrics") or {}).get("broken"):
        return "not_ok", ""
    return None


def gate_text(text, task, fam):
    """First rejection reason of one stream or window, or None."""
    if RX_BENCH.search(text):
        return "bench", RX_BENCH.search(text).group(0)
    if "<res> invalid" in text:
        return "not_ok", "invalid"
    lines = text.split("\n")
    # ignored message: the order (or a message naming Maax) with no model line before the next <chat> or the
    # end. Chat between other players may rightly get silence, so only addressed messages are checked.
    order = str(task.get("order") or "").strip().lower()
    for i, l in enumerate(lines):
        if l.startswith("<chat"):
            msg = l.split(">", 1)[-1].strip().lower()
            if not (msg == order or "maax" in msg):
                continue
            j = i + 1
            while j < len(lines) and not lines[j].startswith(("<think>", "<act>", "<say", "<q>", "<meta>", "<chat")):
                j += 1
            if j >= len(lines) or lines[j].startswith("<chat"):
                return "ignored", l[:80]
    a = acts(text)
    codes = [res_code(r) for _, r in a]
    real = [c for c in codes if c]
    if fam not in RECOVERY and len(real) >= 4:
        bad = sum(c not in ("ok", "interrupted") for c in real)
        if bad / len(real) > 0.30:
            return "fail_rate", f"{bad}/{len(real)}"
    for k in range(1, len(a)):
        c = codes[k - 1]
        if c and c not in ("ok", "interrupted") and a[k][0] == a[k - 1][0] and codes[k] == c:
            return "same_fail", f"{a[k][0][:60]} -> {c}"
    seq = [x for x, _ in a]
    for k in range(len(a) - 5):
        w = seq[k:k + 6]
        if w[0] == w[2] == w[4] and w[1] == w[3] == w[5] and w[0] != w[1] \
                and not any(gained(r) for _, r in a[k:k + 6]):
            return "abab", f"{w[0][:40]} / {w[1][:40]}"
    run = 0
    for x, rr in a:
        run = run + 1 if re.match(r"<act> (explore|wander)\b", x) and not gained(rr) else 0
        if run >= 4:
            return "wander", x[:60]
    pos = 0
    for i, l in enumerate(lines):
        if l.startswith("<act>") and re.match(r"<act> (?:repeat\(\d+\) )?(?:seq\[)?chop\b", l):
            return "chop", l[:60]
        if RX_WOOD_ACT.match(l):
            held = logs_held("\n".join(lines[:i]))
            if held >= 16 or (held >= 6 and not RX_WOOD_ORDER.search(order)):
                return "wood_rich", f"{held} logs: {l[:60]}"
        if l.startswith("<say") and RX_LIE.search(l) and not task.get("her_from"):  # HER: goal = what was got
            if RX_HONEST.search(l):          # reports what failed ("par contre X jai pas pu"): not a lie
                continue
            prev = next((x for x in reversed(lines[max(0, i - 8):i]) if x.startswith("<res") and not x.startswith("<res q")), None)
            if prev is not None and res_code(prev) not in ("ok", "", "interrupted") and not lines[i - 1].startswith("<chat"):
                # the claim follows a failure with no new order in between
                between = lines[lines.index(prev, max(0, i - 8)):i]
                if not any(x.startswith("<act>") for x in between):
                    return "lie", f"{prev[:50]} || {l[:60]}"
    return None


def wood_first(rec):
    for text in texts_of(rec):
        for l, _ in acts(text):
            return bool(RX_WOOD_ACT.match(l))
    return False


def signature(rec, fam):
    task = rec.get("task", {}) or {}
    order = task.get("order") or task.get("label") or task.get("kind") or task.get("item") or ""
    seq = []
    for text in texts_of(rec):
        for l, _ in acts(text):
            seq.append(RX_NUM.sub("N", RX_POS.sub("P", l.split(" expect:")[0])))
    return (fam, RX_NUM.sub("N", str(order).lower()), tuple(seq))


def lang_lines(rec):
    out = []
    for text in texts_of(rec):
        for l in text.split("\n"):
            if l.startswith(("<think>", "<say")):
                out.append(l.split(">", 1)[-1].strip().lower())
    return out


def near_key(text):
    t = re.sub(r"\W+", " ", text.lower())
    return " ".join(t.split()[:40])


def run(paths, out_dir, dry, sig_cap, line_cap, seed, wood_cap=0.05, win_cap=0.08):
    rng = random.Random(seed)
    report = []
    seen_stream, seen_text = set(), set()
    sig_n = Counter()
    line_n = Counter()
    total = Counter()
    for path in paths:
        recs = []
        bad_json = 0
        for line in open(path, encoding="utf-8"):
            try:
                recs.append(json.loads(line))
            except Exception:
                bad_json += 1
        order = list(range(len(recs)))
        rng.shuffle(order)            # caps keep a random subset, not the first seeds
        keep = [False] * len(recs)
        why = Counter()
        ex = defaultdict(list)
        for i in order:
            r = recs[i]
            fam = r.get("family") or (r.get("task") or {}).get("family") or os.path.basename(path).split("_")[0]
            if "text" in r and not texts_of(r):
                k = near_key(r["text"])
                if not r["text"].strip():
                    why["empty"] += 1
                    continue
                if RX_BENCH.search(r["text"]) and fam != "general":
                    why["bench"] += 1
                    continue
                if k in seen_text:
                    why["dup"] += 1
                    continue
                seen_text.add(k)
                keep[i] = True
                continue
            if "windows" in r:
                # long episodes: gate each training window; a bad window is blanked (kept as "" so the window
                # index, used by sft/build.py for compaction masking, stays right); duplicates per window
                g = gate_rec(r)
                wins = list(r["windows"])
                if not g:
                    for k, w in enumerate(wins):
                        gw = gate_text(w, r.get("task", {}) or {}, fam)
                        nw = hash(norm_stream(w))
                        if gw or nw in seen_stream:
                            why["win_" + (gw[0] if gw else "dup")] += 1
                            if gw and len(ex["win_" + gw[0]]) < 3:
                                ex["win_" + gw[0]].append(f"{fam} seed {(r.get('task') or {}).get('seed')} win {k}: {gw[1]}")
                            wins[k] = ""
                        else:
                            seen_stream.add(nw)
                    why["win_kept"] += sum(1 for w in wins if w)
                    if not any(wins):
                        g = ("all_windows", "")
                if g:
                    why[g[0]] += 1
                    continue
                r["windows"] = wins
                keep[i] = True
                continue
            g = gate(r, fam)
            if g:
                why[g[0]] += 1
                if len(ex[g[0]]) < 3:
                    ex[g[0]].append(f"{fam} seed {(r.get('task') or {}).get('seed')}: {g[1]}")
                continue
            ns = hash(norm_stream("\n".join(texts_of(r))))
            if ns in seen_stream:
                why["dup"] += 1
                continue
            sig = signature(r, fam)
            if sig_n[sig] >= sig_cap:
                why["sig_cap"] += 1
                continue
            ll = lang_lines(r)
            if ll and all(line_n[x] >= line_cap for x in ll):
                why["stale_lang"] += 1
                continue
            seen_stream.add(ns)
            sig_n[sig] += 1
            for x in ll:
                line_n[x] += 1
            keep[i] = True
        # long episodes: same cap per training window (a window starting with logs), at --wood-first-win-cap,
        # looser because a project from an empty inventory does start with wood
        wins_all = [(i, k) for i in order if keep[i] and "windows" in recs[i]
                    for k, w in enumerate(recs[i]["windows"]) if w]
        wwf = [(i, k) for i, k in wins_all if wood_first({"stream": recs[i]["windows"][k]})]
        for i, k in wwf[int(win_cap * len(wins_all)):]:
            recs[i]["windows"][k] = ""
            why["win_wood_first"] += 1
            why["win_kept"] -= 1
            if not any(recs[i]["windows"]):
                keep[i] = False
        wf = [i for i in order if keep[i] and "stream" in recs[i] and wood_first(recs[i])]
        allowed = int(wood_cap * sum(1 for i in order if keep[i] and "stream" in recs[i]))
        for i in wf[allowed:]:
            keep[i] = False
            why["wood_first"] += 1
        n_keep = sum(keep)
        total["in"] += len(recs)
        total["keep"] += n_keep
        for k, v in why.items():
            total[k] += v
        line = f"{os.path.basename(path)}: {n_keep}/{len(recs)} kept" + (f", bad json {bad_json}" if bad_json else "") \
            + "; " + ", ".join(f"{k} {v}" for k, v in why.most_common())
        print(line, flush=True)
        report.append("- " + line)
        for k, xs in ex.items():
            for x in xs:
                report.append(f"  - `{k}` {x}")
        if not dry:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, os.path.basename(path)), "w", encoding="utf-8") as f:
                for i, r in enumerate(recs):
                    if keep[i]:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ = f"TOTAL {total['keep']}/{total['in']} kept; " + ", ".join(f"{k} {v}" for k, v in total.most_common()
                                                                   if k not in ("in", "keep"))
    print(summ)
    top = [f"  - {n}× « {x[:70]} »" for x, n in line_n.most_common(15)]
    if not dry:
        with open(os.path.join(out_dir, "quality_report.md"), "w", encoding="utf-8") as f:
            f.write("# Rapport qualité (datagen/quality.py)\n\n" + summ + "\n\n" + "\n".join(report)
                    + f"\n\nLignes de langage les plus fréquentes (gardées, plafond {line_cap}) :\n" + "\n".join(top) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "clean"))
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--sig-cap", type=int, default=20, help="max episodes per (family, order, action sequence)")
    ap.add_argument("--line-cap", type=int, default=150, help="a think/say line seen this often no longer counts as new")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wood-first-win-cap", type=float, default=0.08,
                    help="max share of kept long-episode windows starting with logs")
    ap.add_argument("--wood-first-cap", type=float, default=0.05, help="max share of kept episodes starting with logs")
    args = ap.parse_args()
    run(args.paths, args.out, args.dry, args.sig_cap, args.line_cap, args.seed, args.wood_first_cap,
        args.wood_first_win_cap)


if __name__ == "__main__":
    sys.exit(main())
