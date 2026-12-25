"""M2X OMEGA v9 Wave 3 — Pillar 7 Cross-Wave DPO Shortcut Red-Teamer.

Audits any DPO JSONL pool (default: `data/omega_v9_w2/mix/v9_w2_dpo_pool.jsonl`)
for residual spurious shortcuts:
  - `c_longer_frac`, `r_longer_frac`, `eq_frac`
  - char/word length distributions (`mean`, `std`, `p50`, `p90`, `mean_abs_delta_chars`)
  - `<think>`, `<say>`, `<meta>`, `<q>` structural parity
  - punctuation asymmetry (`!`, `.`, `,`, `;`, `:`, `?`)
  - FR / EN lexical asymmetry
  - exact & normalized near-duplicate prompts
  - **5-fold CV pure-Python pairwise logistic classifier** trained ONLY on surface features
    (target: verify closeness to 50% random chance!) + per-feature single-stump accuracy
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

DEFAULT_POOL = ROOT / "data" / "omega_v9_w2" / "mix" / "v9_w2_dpo_pool.jsonl"
DEFAULT_OUT = ROOT / "data" / "omega_v9_w3" / "p7" / "w12_shortcut_audit.json"

_FR_STOP = frozenset({
    "je", "tu", "il", "nous", "vous", "le", "la", "les", "un", "une", "des", "du",
    "de", "et", "est", "pas", "pour", "dans", "sur", "avec", "mon", "ma", "mes",
    "j", "c", "ce", "d", "l", "mais", "donc", "faut", "dois", "vais", "ai", "en",
})
_EN_STOP = frozenset({
    "i", "you", "he", "we", "the", "a", "an", "of", "and", "is", "not", "for",
    "in", "on", "with", "my", "this", "that", "but", "so", "need", "must", "will",
    "have", "to", "before", "after", "now", "already", "missing", "from", "at",
})
_WORD_RE = re.compile(r"[a-zA-Z0-9_']+")
_DIGIT_RE = re.compile(r"\d")
_WS_RE = re.compile(r"\s+")

FEATURE_NAMES: Tuple[str, ...] = (
    "char_len",
    "word_len",
    "has_think",
    "has_say",
    "has_meta",
    "has_q",
    "cnt_excl",
    "cnt_dot",
    "cnt_comma",
    "cnt_semi",
    "cnt_colon",
    "cnt_qmark",
    "cnt_digit",
    "fr_hits",
    "en_hits",
)


def _norm_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", text or "").lower()
    return _WS_RE.sub(" ", s).strip()


def _extract_surface_features(text: str) -> List[float]:
    s = text or ""
    low = s.lower()
    words = _WORD_RE.findall(low)
    fr_hits = sum(1 for w in words if w in _FR_STOP)
    en_hits = sum(1 for w in words if w in _EN_STOP)
    return [
        float(len(s.strip())),
        float(len(words)),
        1.0 if "<think>" in s else 0.0,
        1.0 if "<say" in s else 0.0,
        1.0 if "<meta>" in s else 0.0,
        1.0 if "<q>" in s else 0.0,
        float(s.count("!")),
        float(s.count(".")),
        float(s.count(",")),
        float(s.count(";")),
        float(s.count(":")),
        float(s.count("?")),
        float(len(_DIGIT_RE.findall(s))),
        float(fr_hits),
        float(en_hits),
    ]


def _dist_stats(vals: Sequence[float]) -> Dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0, "p50": 0.0, "p90": 0.0, "min": 0.0, "max": 0.0}
    sv = sorted(float(v) for v in vals)
    n = len(sv)
    return {
        "mean": round(statistics.mean(sv), 3),
        "std": round(statistics.pstdev(sv), 3),
        "p50": round(sv[n // 2], 3),
        "p90": round(sv[min(n - 1, int(0.9 * n))], 3),
        "min": round(sv[0], 3),
        "max": round(sv[-1], 3),
    }


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        e = math.exp(-min(50.0, z))
        return 1.0 / (1.0 + e)
    e = math.exp(max(-50.0, z))
    return e / (1.0 + e)


def _train_eval_surface_classifiers(
    diffs: Sequence[List[float]],
    *,
    n_folds: int = 5,
    epochs: int = 25,
    lr: float = 0.08,
    l2: float = 1e-2,
    seed: int = 20260930,
) -> Dict[str, Any]:
    """Pairwise logistic regression on `phi(A) - phi(B)` with randomly flipped labels.

    If no surface shortcut exists, 5-fold CV accuracy stays near `0.50`!
    """
    n = len(diffs)
    if n < 20:
        return {"cv_logreg_acc": 0.5, "stump_best_feature": None, "stump_best_acc": 0.5, "stump_accs": {}}

    d = len(diffs[0])
    rng = random.Random(seed)
    # Build balanced (+/-1) labeled examples: x_i = sign_i * (phi(c) - phi(r))
    indices = list(range(n))
    rng.shuffle(indices)
    xs: List[List[float]] = []
    ys: List[float] = []
    for k, i in enumerate(indices):
        sgn = 1.0 if (k % 2 == 0) else -1.0
        xs.append([sgn * v for v in diffs[i]])
        ys.append(1.0 if sgn > 0.0 else 0.0)

    # Single-feature zero-threshold stump accuracy (sign(phi_j(c) - phi_j(r)))
    stump_accs: Dict[str, float] = {}
    best_feat = ""
    best_acc = 0.5
    for j, fname in enumerate(FEATURE_NAMES):
        pos = sum(1 for row in diffs if row[j] > 0.0)
        neg = sum(1 for row in diffs if row[j] < 0.0)
        ties = n - pos - neg
        acc_pos = (pos + 0.5 * ties) / float(n)
        acc_neg = (neg + 0.5 * ties) / float(n)
        acc = max(acc_pos, acc_neg)
        direction = "chosen>rejected" if acc_pos >= acc_neg else "chosen<rejected"
        stump_accs[fname] = round(acc, 4)
        if acc > best_acc:
            best_acc = acc
            best_feat = f"{fname} ({direction})"

    # 5-fold CV standardized logistic regression (pure Python, fast for 20k x 15)
    fold_accs: List[float] = []
    all_weights: List[List[float]] = []
    fold_size = max(1, n // n_folds)
    for f in range(n_folds):
        vs = f * fold_size
        ve = n if f == n_folds - 1 else min(n, vs + fold_size)
        tr_idx = list(range(0, vs)) + list(range(ve, n))
        va_idx = list(range(vs, ve))
        if not tr_idx or not va_idx:
            continue

        # Standardize features on train fold only (no leakage)
        stds = [1.0] * d
        for j in range(d):
            ss = sum(xs[i][j] * xs[i][j] for i in tr_idx) / float(len(tr_idx))
            stds[j] = math.sqrt(ss) if ss > 1e-12 else 1.0

        w = [0.0] * d
        b = 0.0
        n_tr = float(len(tr_idx))
        for _ in range(epochs):
            grad = [0.0] * d
            gb = 0.0
            for i in tr_idx:
                xi = xs[i]
                z = b
                for j in range(d):
                    z += w[j] * (xi[j] / stds[j])
                err = _sigmoid(z) - ys[i]
                gb += err
                for j in range(d):
                    grad[j] += err * (xi[j] / stds[j])
            for j in range(d):
                w[j] -= lr * (grad[j] / n_tr + l2 * w[j])
            b -= lr * (gb / n_tr)

        correct = 0
        for i in va_idx:
            xi = xs[i]
            z = b
            for j in range(d):
                z += w[j] * (xi[j] / stds[j])
            pred = 1.0 if z >= 0.0 else 0.0
            if pred == ys[i]:
                correct += 1
        fold_accs.append(correct / float(len(va_idx)))
        all_weights.append(w)

    mean_cv = sum(fold_accs) / float(max(1, len(fold_accs)))
    mean_w = {
        FEATURE_NAMES[j]: round(sum(fw[j] for fw in all_weights) / float(max(1, len(all_weights))), 4)
        for j in range(d)
    }
    return {
        "cv_folds": len(fold_accs),
        "cv_logreg_acc": round(mean_cv, 4),
        "cv_fold_accs": [round(a, 4) for a in fold_accs],
        "excess_above_random": round(mean_cv - 0.5, 4),
        "stump_best_feature": best_feat or None,
        "stump_best_acc": round(best_acc, 4),
        "stump_accs": stump_accs,
        "mean_std_weights": mean_w,
    }


def audit_dpo_shortcuts(pairs: Sequence[Dict[str, Any]], *, max_cls_rows: int = 25000) -> Dict[str, Any]:
    n = len(pairs)
    if n == 0:
        return {"count": 0}

    c_chars: List[float] = []
    r_chars: List[float] = []
    c_words: List[float] = []
    r_words: List[float] = []
    abs_deltas: List[float] = []
    len_ratios: List[float] = []
    c_long = 0
    r_long = 0
    eq_len = 0

    tag_parity = Counter()
    tag_c = Counter()
    tag_r = Counter()
    punct_c = Counter()
    punct_r = Counter()
    fr_c_tot = 0
    en_c_tot = 0
    fr_r_tot = 0
    en_r_tot = 0
    lang_mismatch = 0

    exact_prompts: Counter[str] = Counter()
    near_prompts: Counter[str] = Counter()
    by_source: Dict[str, List[Tuple[int, int, bool]]] = defaultdict(list)
    diffs: List[List[float]] = []

    for idx, p in enumerate(pairs):
        cs = str(p.get("chosen", ""))
        rs = str(p.get("rejected", ""))
        pr = str(p.get("prompt", ""))
        src = str(p.get("source") or "unknown")

        fc = _extract_surface_features(cs)
        fr = _extract_surface_features(rs)
        if idx < max_cls_rows:
            diffs.append([a - b for a, b in zip(fc, fr)])

        lc, lr_ = int(fc[0]), int(fr[0])
        c_chars.append(lc)
        r_chars.append(lr_)
        c_words.append(fc[1])
        r_words.append(fr[1])
        abs_deltas.append(abs(lc - lr_))
        len_ratios.append(abs(lc - lr_) / float(max(1, lc, lr_)))
        if lc > lr_:
            c_long += 1
        elif lr_ > lc:
            r_long += 1
        else:
            eq_len += 1

        for tname, tidx in (("think", 2), ("say", 3), ("meta", 4), ("q", 5)):
            hc, hr = fc[tidx] > 0.5, fr[tidx] > 0.5
            if hc:
                tag_c[tname] += 1
            if hr:
                tag_r[tname] += 1
            if hc == hr:
                tag_parity[tname] += 1
        by_source[src].append((lc, lr_, (fc[2] > 0.5) == (fr[2] > 0.5)))

        for pname, pidx in (("!", 6), (".", 7), (",", 8), (";", 9), (":", 10), ("?", 11)):
            punct_c[pname] += fc[pidx]
            punct_r[pname] += fr[pidx]

        fr_c_tot += fc[13]
        en_c_tot += fc[14]
        fr_r_tot += fr[13]
        en_r_tot += fr[14]
        c_is_fr = fc[13] > fc[14]
        r_is_fr = fr[13] > fr[14]
        if c_is_fr != r_is_fr:
            lang_mismatch += 1

        hp = hashlib.sha1(pr.strip().encode("utf-8", errors="replace")).hexdigest()
        exact_prompts[hp] += 1
        # Near-duplicate key: normalized prompt stripped of digits
        np_key = re.sub(r"\d+", "#", _norm_text(pr))[:400]
        near_prompts[hashlib.sha1(np_key.encode("utf-8")).hexdigest()] += 1

    dup_exact = sum(c - 1 for c in exact_prompts.values() if c > 1)
    dup_near = sum(c - 1 for c in near_prompts.values() if c > 1)

    source_summary: Dict[str, Any] = {}
    for src, rows in sorted(by_source.items(), key=lambda kv: -len(kv[1])):
        sn = len(rows)
        sc_long = sum(1 for a, b, _ in rows if a > b)
        st_par = sum(1 for _, _, ok in rows if ok)
        sm_delta = sum(abs(a - b) for a, b, _ in rows) / float(sn)
        source_summary[src] = {
            "count": sn,
            "c_longer_frac": round(sc_long / float(sn), 4),
            "think_parity_frac": round(st_par / float(sn), 4),
            "mean_abs_delta_chars": round(sm_delta, 2),
        }

    cls_report = _train_eval_surface_classifiers(diffs)
    return {
        "count": n,
        "c_longer_frac": round(c_long / float(n), 4),
        "r_longer_frac": round(r_long / float(n), 4),
        "eq_len_frac": round(eq_len / float(n), 4),
        "mean_abs_delta_chars": round(sum(abs_deltas) / float(n), 3),
        "len_ratio_diff_mean": round(sum(len_ratios) / float(n), 4),
        "len_ratio_diff_max": round(max(len_ratios), 4),
        "chosen_char_len": _dist_stats(c_chars),
        "rejected_char_len": _dist_stats(r_chars),
        "chosen_word_len": _dist_stats(c_words),
        "rejected_word_len": _dist_stats(r_words),
        "tag_parity": {t: round(tag_parity[t] / float(n), 4) for t in ("think", "say", "meta", "q")},
        "tag_chosen_frac": {t: round(tag_c[t] / float(n), 4) for t in ("think", "say", "meta", "q")},
        "tag_rejected_frac": {t: round(tag_r[t] / float(n), 4) for t in ("think", "say", "meta", "q")},
        "punctuation_mean_diff_c_minus_r": {
            p: round((punct_c[p] - punct_r[p]) / float(n), 4) for p in ("!", ".", ",", ";", ":", "?")
        },
        "punctuation_mean_c": {p: round(punct_c[p] / float(n), 4) for p in ("!", ".", ",", ";", ":", "?")},
        "punctuation_mean_r": {p: round(punct_r[p] / float(n), 4) for p in ("!", ".", ",", ";", ":", "?")},
        "lang_asymmetry": {
            "fr_hits_chosen_mean": round(fr_c_tot / float(n), 4),
            "fr_hits_rejected_mean": round(fr_r_tot / float(n), 4),
            "en_hits_chosen_mean": round(en_c_tot / float(n), 4),
            "en_hits_rejected_mean": round(en_r_tot / float(n), 4),
            "fr_en_flip_frac": round(lang_mismatch / float(n), 4),
        },
        "prompt_duplication": {
            "unique_exact_prompts": len(exact_prompts),
            "exact_dup_pairs": dup_exact,
            "exact_dup_frac": round(dup_exact / float(n), 4),
            "unique_near_prompts": len(near_prompts),
            "near_dup_pairs": dup_near,
            "near_dup_frac": round(dup_near / float(n), 4),
        },
        "surface_shortcut_classifier": cls_report,
        "by_source": source_summary,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Audit combined DPO pools for spurious surface shortcuts.")
    ap.add_argument("--input", type=Path, default=DEFAULT_POOL)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    pairs: List[Dict[str, Any]] = []
    with args.input.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                pairs.append(json.loads(line))
    report = audit_dpo_shortcuts(pairs)
    report["input_path"] = str(args.input)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "count": report["count"],
        "c_longer_frac": report["c_longer_frac"],
        "mean_abs_delta_chars": report["mean_abs_delta_chars"],
        "think_parity": report["tag_parity"]["think"],
        "cv_logreg_acc": report["surface_shortcut_classifier"]["cv_logreg_acc"],
        "stump_best_feature": report["surface_shortcut_classifier"]["stump_best_feature"],
        "stump_best_acc": report["surface_shortcut_classifier"]["stump_best_acc"],
        "exact_dup_frac": report["prompt_duplication"]["exact_dup_frac"],
        "near_dup_frac": report["prompt_duplication"]["near_dup_frac"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
