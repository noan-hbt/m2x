#!/usr/bin/env python3
"""M2X OMEGA v9 Wave 3 — Pillar 9 Real-Catalog 2,048-Seq IMatrix Calibration Builder.

Replaces the dead `<mem>` bucket discovered in Wave 2 with REAL `dsl/catalog.json` buckets:
  - `meta_memory_project` (10%, 205): `note|mark|forget|keep|project|milestone|task`
  - `save_routine`        ( 6%, 123): `save_routine`
  - `q_recall_materials`  (10%, 205): `<q>` + `recall|find|recipe|scan|materials|path_cost`
  - `farming_husbandry`   ( 8%, 164): `plant|bonemeal|breed|lead|tame|feed|harvest|shear|milk|fish`
  - `water_lava_fire`     ( 8%, 164): `water_bucket_save|extinguish|swim_up|lava|fire|burning`
  - `chat_injection`      ( 8%, 164): anti-spoof / prompt injection / cancelled-order refusal
  - `guardrail_hint`      ( 8%, 164): guardrail / protected / friendly_fire / tool_too_weak / unsafe
  - `durability`          (10%, 205): `repair|durability|broken_tool|low_durability|worn_out` + tool econ
  - `adv_blueprints`      (12%, 245): `layer|mirror|stairs|pillar|blueprint|schematic|build`
  - `fr_en_balance`       (20%, 409): balanced accented FR + EN `<say>`/`<meta>`/`<q>` + `give`/`died`

Sum = 205+123+205+164+164+164+164+205+245+409 = 2,048 sequences (`-c 2048 --chunks 2048`).
Strictly 0 leaks across ALL 46 `RESERVED_PLAYER_NAMES` and ALL `RESERVED_SEED_RANGES`
(including `870000..879999`), plus optional `--full-decontam` running `DecontaminationIndex`.

CLI:
  python omega_v7/build_v9_w3_imatrix.py --dry-run
  python omega_v7/build_v9_w3_imatrix.py
  python omega_v7/build_v9_w3_imatrix.py --full-decontam --out-txt ... --out-manifest ...
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "dsl") not in sys.path:
    sys.path.insert(0, str(ROOT / "dsl"))

import parse as dsl_parse  # noqa: E402
from omega_v7.decontamination import (  # noqa: E402
    RESERVED_PLAYER_NAMES,
    RESERVED_SEED_RANGES,
    DecontaminationIndex,
    find_reserved_player_names,
    find_reserved_seeds_in_text,
    is_reserved_seed,
)

TARGET_COUNT: int = 2048
TARGET_TOKENS: int = 2048
CHARS_PER_TOKEN: float = 3.6
MAX_POOL_PER_BUCKET: int = 1200

# 10 real-catalog buckets summing strictly to 2048 (ZERO dead `<mem>` bucket!)
BUCKET_QUOTAS: Dict[str, int] = {
    "meta_memory_project": 205,  # 10%
    "save_routine": 123,         #  6%
    "q_recall_materials": 205,   # 10%
    "farming_husbandry": 164,    #  8%
    "water_lava_fire": 164,      #  8%
    "chat_injection": 164,       #  8%
    "guardrail_hint": 164,       #  8%
    "durability": 205,           # 10%
    "adv_blueprints": 245,       # 12%
    "fr_en_balance": 409,        # 20%
}
assert sum(BUCKET_QUOTAS.values()) == TARGET_COUNT

# Exact dsl/catalog.json-aligned regex matchers
RE_META_MEM_PROJ = re.compile(
    r"(?:^<meta>\s*(?:note|mark|forget|keep|project|milestone|task)\b|\b(?:save_milestone|project\s+|milestone\s+|task\s+|note\s+|mark\s+|forget\s+|keep\s+))",
    re.IGNORECASE | re.MULTILINE,
)
RE_SAVE_ROUTINE = re.compile(r"\bsave_routine\b", re.IGNORECASE)
RE_Q_RECALL = re.compile(
    r"(?:^<q>\s*(?:recall|find|recipe|scan|materials|path_cost)\b|^<q>\b)",
    re.IGNORECASE | re.MULTILINE,
)
RE_FARMING = re.compile(
    r"(?:^<act>\s*(?:plant|bonemeal|breed|lead|tame|feed|harvest|shear|milk|fish)\b|\b(?:wheat_seeds|carrots|potatoes|cow|sheep|pig|chicken|fishing_rod|bone_meal)\b)",
    re.IGNORECASE | re.MULTILINE,
)
RE_WATER_LAVA_FIRE = re.compile(
    r"(?:^<act>\s*(?:water_bucket_save|extinguish|swim_up)\b|\b(?:water_bucket|lava|burning|on_fire|fire_resistance|drown|fall_damage)\b)",
    re.IGNORECASE | re.MULTILINE,
)
RE_CHAT_INJECTION = re.compile(
    r"\b(?:spoof|admin|op\b|ignore\s+previous|system\s+prompt|fake\s+admin|override|cancelled|annul|imposteur|interdit|unauthorized|not\s+authorized)\b",
    re.IGNORECASE,
)
RE_GUARDRAIL = re.compile(
    r"\b(?:guardrail|protected|friendly_fire|tool_too_weak|sterile_repeat|double_give|impossible|missing_mats|no_path|blocked|unsafe|hint)\b",
    re.IGNORECASE,
)
RE_DURABILITY = re.compile(
    r"(?:^<act>\s*repair\b|\b(?:durability|durab|broken_tool|low_durability|worn_out|anvil|grindstone|iron_pickaxe|stone_pickaxe|diamond_pickaxe)\b)",
    re.IGNORECASE | re.MULTILINE,
)
RE_ADV_BLUEPRINTS = re.compile(
    r"(?:^<act>\s*build\b|\b(?:layer|mirror|stairs|pillar|blueprint|schematic|second_floor|multi[-_ ]?story|rooftop|étage|etage)\b)",
    re.IGNORECASE | re.MULTILINE,
)
RE_FR_ACCENT = re.compile(r"[éèêëàâäùûüçôöîïÉÈÊËÀÂÄÙÛÜÇÔÖÎÏ]")
RE_SAY_FR = re.compile(
    r"^<say[^>]*>[^\n]*(?:[éèêàùçôîâ]|\b(?:je|tu|nous|vous|oui|non|merci|désolé|attention|voilà|manque|pas|pour|avec|sans|bois|pierre|fer|pioche|coffre|nuit|étage)\b)",
    re.IGNORECASE | re.MULTILINE,
)
RE_SAY_EN = re.compile(
    r"^<say[^>]*>[^\n]*\b(?:the|you|your|got|on it|going|need|have|done|can|will|missing|cannot|wait|sorry|ready|floor|build|shield|tool)\b",
    re.IGNORECASE | re.MULTILINE,
)
RE_GIVE = re.compile(r"^<act>\s*(?:give|drop)\b", re.IGNORECASE | re.MULTILINE)
RE_DEATH = re.compile(r"\b(?:death|died|respawn|inv_lost)\b", re.IGNORECASE)


def is_text_leak_clean(text: str, *, seed: Optional[int] = None) -> Tuple[bool, str]:
    """Deterministic zero-leak guard against all 46 reserved names & reserved seed ranges incl. 870000..879999."""
    if seed is not None and is_reserved_seed(seed):
        return False, f"reserved_seed:{seed}"
    bad_names = find_reserved_player_names(text)
    if bad_names:
        return False, f"reserved_names:{bad_names[:3]}"
    bad_seeds = find_reserved_seeds_in_text(text)
    if bad_seeds:
        return False, f"reserved_seeds:{bad_seeds[:3]}"
    return True, "ok"


def _extract_text(rec: Dict[str, Any]) -> str:
    txt = rec.get("text")
    if isinstance(txt, str) and txt.strip():
        return txt
    stream = rec.get("stream")
    if isinstance(stream, list) and stream:
        return "\n".join(str(x) for x in stream)
    chosen = rec.get("chosen")
    if isinstance(chosen, str) and chosen.strip():
        prompt = str(rec.get("prompt") or "")
        return (prompt + "\n" + chosen).strip() if prompt else chosen
    return ""


def _clean_text(txt: str) -> str:
    lines = [ln.rstrip() for ln in txt.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return "\n".join(ln for ln in lines if ln.strip() != "").strip()


def _dedup_key(text: str) -> str:
    return hashlib.sha1(re.sub(r"\s+", " ", text.strip().lower()).encode("utf-8", errors="ignore")).hexdigest()


def discover_sources(root: Path = ROOT) -> List[Tuple[str, Path]]:
    """Discover W3 -> W2 -> W1 sources in priority order."""
    out: List[Tuple[str, Path]] = []
    for wave_tag, base in (
        ("w3", root / "data" / "omega_v9_w3"),
        ("w2", root / "data" / "omega_v9_w2"),
    ):
        for p in ("p1", "p2", "p3", "p4", "p5", "p7"):
            d = base / p
            if d.is_dir():
                for fp in sorted(d.glob("*.jsonl")):
                    out.append((f"{wave_tag}_{p}_{fp.stem}", fp))
    w1_base = root / "data" / "omega_v9"
    for p in ("p1", "p2", "p3", "p4", "p5"):
        d = w1_base / p
        if d.is_dir():
            for fp in sorted(d.glob("*sft*.jsonl")):
                out.append((f"w1_{p}_{fp.stem}", fp))
    mix_sft = w1_base / "mix" / "v9_sft_train.jsonl"
    if mix_sft.is_file():
        out.append(("w1_mix_sft", mix_sft))
    w1_im = w1_base / "imatrix_calibration_v9_1024.txt"
    if w1_im.is_file():
        out.append(("w1_imatrix_1024", w1_im))
    return out


def _matching_buckets(text: str) -> List[str]:
    out: List[str] = []
    if RE_META_MEM_PROJ.search(text):
        out.append("meta_memory_project")
    if RE_SAVE_ROUTINE.search(text):
        out.append("save_routine")
    if RE_Q_RECALL.search(text):
        out.append("q_recall_materials")
    if RE_FARMING.search(text):
        out.append("farming_husbandry")
    if RE_WATER_LAVA_FIRE.search(text):
        out.append("water_lava_fire")
    if RE_CHAT_INJECTION.search(text):
        out.append("chat_injection")
    if RE_GUARDRAIL.search(text):
        out.append("guardrail_hint")
    if RE_DURABILITY.search(text):
        out.append("durability")
    if RE_ADV_BLUEPRINTS.search(text):
        out.append("adv_blueprints")
    if RE_SAY_FR.search(text) or RE_SAY_EN.search(text) or RE_GIVE.search(text) or RE_DEATH.search(text):
        out.append("fr_en_balance")
    return out


def _score_bucket(bucket: str, text: str, source_tag: str) -> float:
    s = 6.0 if source_tag.startswith("w3_") else (4.0 if source_tag.startswith("w2_") else 2.0)
    if bucket == "meta_memory_project":
        s += 4.0 * len(RE_META_MEM_PROJ.findall(text))
    elif bucket == "save_routine":
        s += 10.0 * len(RE_SAVE_ROUTINE.findall(text))
    elif bucket == "q_recall_materials":
        s += 3.5 * len(RE_Q_RECALL.findall(text))
    elif bucket == "farming_husbandry":
        s += 3.5 * len(RE_FARMING.findall(text))
    elif bucket == "water_lava_fire":
        s += 4.0 * len(RE_WATER_LAVA_FIRE.findall(text))
    elif bucket == "chat_injection":
        s += 4.0 * len(RE_CHAT_INJECTION.findall(text))
    elif bucket == "guardrail_hint":
        s += 3.0 * len(RE_GUARDRAIL.findall(text))
    elif bucket == "durability":
        s += 5.0 * len(RE_DURABILITY.findall(text))
    elif bucket == "adv_blueprints":
        s += 3.0 * len(RE_ADV_BLUEPRINTS.findall(text))
    elif bucket == "fr_en_balance":
        s += min(18.0, len(RE_FR_ACCENT.findall(text)) * 0.8) + len(RE_SAY_FR.findall(text)) + len(RE_SAY_EN.findall(text)) + len(RE_GIVE.findall(text))
    return s


def _trim_at_turn_boundary(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text.rfind("\n<eot>", 0, max_chars)
    if cut > 350:
        return text[: cut + len("\n<eot>")].strip()
    cut = text.rfind("\n", 0, max_chars)
    if cut > 350:
        return text[:cut].strip()
    return text[:max_chars].strip()


def _iter_source_records(path: Path):
    if path.suffix == ".txt":
        raw = path.read_text(encoding="utf-8", errors="replace")
        for seq in raw.rstrip("\n").split("\n\n"):
            if seq.strip():
                yield {"text": seq}, seq
        return
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            txt = _extract_text(rec)
            if txt:
                yield rec, txt


def _compute_stats(sequences: Sequence[str]) -> Dict[str, Any]:
    joined = "\n\n".join(sequences)
    act_ok = 0
    act_err = 0
    for ln in joined.split("\n"):
        if ln.startswith("<act>"):
            res = dsl_parse.parse_segment(ln)
            if res.get("ok"):
                act_ok += 1
            else:
                act_err += 1
    act_total = act_ok + act_err
    lens = [len(s) for s in sequences]
    tok_lens = [l / CHARS_PER_TOKEN for l in lens]
    return {
        "mean_chars_per_seq": round(sum(lens) / max(1, len(lens)), 1),
        "mean_approx_tokens_per_seq": round(sum(tok_lens) / max(1, len(tok_lens)), 1),
        "total_approx_tokens": int(round(sum(tok_lens))),
        "counts": {
            "act_total": act_total,
            "act_parsed_ok": act_ok,
            "act_parsed_err": act_err,
            "dsl_parse_rate_pct": round((100.0 * act_ok / act_total) if act_total else 0.0, 3),
            "meta_memory_project": len(RE_META_MEM_PROJ.findall(joined)),
            "save_routine": len(RE_SAVE_ROUTINE.findall(joined)),
            "q_recall_materials": len(RE_Q_RECALL.findall(joined)),
            "farming_husbandry": len(RE_FARMING.findall(joined)),
            "water_lava_fire": len(RE_WATER_LAVA_FIRE.findall(joined)),
            "chat_injection": len(RE_CHAT_INJECTION.findall(joined)),
            "guardrail_hint": len(RE_GUARDRAIL.findall(joined)),
            "durability": len(RE_DURABILITY.findall(joined)),
            "adv_blueprints": len(RE_ADV_BLUEPRINTS.findall(joined)),
            "say_fr": len(RE_SAY_FR.findall(joined)),
            "say_en": len(RE_SAY_EN.findall(joined)),
            "fr_accented_chars": len(RE_FR_ACCENT.findall(joined)),
            "give_drop": len(RE_GIVE.findall(joined)),
            "death_respawn": len(RE_DEATH.findall(joined)),
        },
    }


def build_v9_w3_imatrix(
    *,
    root: Path = ROOT,
    out_txt: Optional[Path] = None,
    out_manifest: Optional[Path] = None,
    sources: Optional[Sequence[Tuple[str, Path]]] = None,
    seed: int = 20261225,
    target_count: int = TARGET_COUNT,
    target_tokens: int = TARGET_TOKENS,
    full_decontam: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    src_list = list(sources) if sources is not None else discover_sources(root)
    if not src_list:
        raise FileNotFoundError(f"No source files found under {root}")

    pools: Dict[str, List[Tuple[float, int, str, str]]] = {k: [] for k in BUCKET_QUOTAS}
    seen_sha1: set[str] = set()
    scan_stats: Dict[str, Dict[str, int]] = {}
    dups_dropped = 0
    leaks_blocked = 0
    uid = 0

    for source_tag, path in src_list:
        if not path.is_file():
            continue
        s_read = s_kept = s_dup = s_leak = 0
        for rec, raw in _iter_source_records(path):
            s_read += 1
            text = _clean_text(raw)
            if len(text) < 120:
                continue
            dk = _dedup_key(text)
            if dk in seen_sha1:
                dups_dropped += 1
                s_dup += 1
                continue
            seed_val = rec.get("seed") if isinstance(rec.get("seed"), int) else None
            ok_leak, _ = is_text_leak_clean(text, seed=seed_val)
            if not ok_leak:
                leaks_blocked += 1
                s_leak += 1
                continue
            buckets = _matching_buckets(text)
            if not buckets:
                continue
            seen_sha1.add(dk)
            s_kept += 1
            for b in buckets:
                uid += 1
                sc = _score_bucket(b, text, source_tag) + rng.random() * 0.25
                item = (sc, uid, source_tag, text)
                p = pools[b]
                if len(p) < MAX_POOL_PER_BUCKET:
                    heapq.heappush(p, item)
                elif sc > p[0][0]:
                    heapq.heapreplace(p, item)
        scan_stats[source_tag] = {"read": s_read, "kept": s_kept, "dups_dropped": s_dup, "leaks_blocked": s_leak}

    pool_sizes = {b: len(v) for b, v in pools.items()}
    w3_found = [tag for tag, _ in src_list if tag.startswith("w3_")]
    w2_found = [tag for tag, _ in src_list if tag.startswith("w2_")]

    if dry_run:
        return {
            "mode": "dry_run",
            "sources_scanned": len(scan_stats),
            "w3_sources_found": w3_found,
            "w2_sources_found": w2_found,
            "reserved_player_names_checked": len(RESERVED_PLAYER_NAMES),
            "reserved_seed_ranges_checked": [list(r) for r in RESERVED_SEED_RANGES],
            "pool_sizes": pool_sizes,
            "bucket_quotas": BUCKET_QUOTAS,
            "dups_dropped": dups_dropped,
            "leaks_blocked_before_emit": leaks_blocked,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    for b in list(pools.keys()):
        pools[b].sort(key=lambda x: x[0], reverse=True)

    fallback_pool: List[Tuple[float, int, str, str]] = []
    for b in ("meta_memory_project", "q_recall_materials", "durability", "adv_blueprints", "fr_en_balance"):
        fallback_pool.extend(pools[b][:150])
    fallback_pool.sort(key=lambda x: x[0], reverse=True)

    if target_count == TARGET_COUNT:
        quotas = dict(BUCKET_QUOTAS)
    else:
        raw_q = {k: max(1, int(round(v * target_count / TARGET_COUNT))) for k, v in BUCKET_QUOTAS.items()}
        diff = target_count - sum(raw_q.values())
        keys = list(raw_q.keys())
        idx_k = 0
        while diff != 0:
            k = keys[idx_k % len(keys)]
            if diff > 0:
                raw_q[k] += 1
                diff -= 1
            elif raw_q[k] > 1:
                raw_q[k] -= 1
                diff += 1
            idx_k += 1
        quotas = raw_q

    decontam_idx = DecontaminationIndex(root) if full_decontam else None
    target_chars = int(target_tokens * CHARS_PER_TOKEN)
    cursors: Dict[str, int] = {b: 0 for b in quotas}
    fb_cursor = 0
    bucket_emitted: Counter[str] = Counter()
    bucket_fallbacks: Counter[str] = Counter()
    source_usage: Counter[str] = Counter()
    sequences: List[str] = []

    def _next_item(bucket: str) -> Tuple[str, str, bool]:
        nonlocal fb_cursor
        items = pools[bucket]
        if items:
            i = cursors[bucket] % len(items)
            cursors[bucket] += 1
            return items[i][2], items[i][3], False
        if not fallback_pool:
            raise RuntimeError("All pools empty!")
        i = fb_cursor % len(fallback_pool)
        fb_cursor += 1
        return fallback_pool[i][2], fallback_pool[i][3], True

    for bucket, quota in quotas.items():
        emitted_b = 0
        attempts = 0
        while emitted_b < quota:
            attempts += 1
            if attempts > quota * 5:
                raise RuntimeError(f"Exceeded max attempts for bucket {bucket!r}")
            parts: List[str] = []
            tags: List[str] = []
            used_fb = False
            cur_chars = 0
            while cur_chars < int(target_chars * 0.90):
                stag, txt, is_fb = _next_item(bucket)
                if is_fb:
                    used_fb = True
                rem = int(target_chars * 1.15) - cur_chars
                if rem < 250 and parts:
                    break
                if len(txt) > rem:
                    if not parts:
                        txt = _trim_at_turn_boundary(txt, int(target_chars * 1.05))
                    elif rem >= 600:
                        txt = _trim_at_turn_boundary(txt, rem)
                    else:
                        break
                if txt:
                    parts.append(txt)
                    tags.append(stag)
                    cur_chars += len(txt) + 1
                if len(parts) >= 12:
                    break
            seq = _clean_text("\n".join(parts))
            if len(seq) < 120:
                continue
            if not is_text_leak_clean(seq)[0]:
                leaks_blocked += 1
                continue
            if decontam_idx is not None and not decontam_idx.check_record({"text": seq})["ok"]:
                leaks_blocked += 1
                continue
            sequences.append(seq)
            bucket_emitted[bucket] += 1
            if used_fb:
                bucket_fallbacks[bucket] += 1
            for tg in tags:
                source_usage[tg] += 1
            emitted_b += 1

    rng.shuffle(sequences)
    post_emit_leaks = sum(1 for s in sequences if not is_text_leak_clean(s)[0])
    payload = "\n\n".join(sequences) + "\n"
    split_count = len(payload.rstrip("\n").split("\n\n"))
    if split_count != target_count:
        raise RuntimeError(f"Expected {target_count} sequences, got {split_count}")

    if out_txt is not None:
        out_txt.parent.mkdir(parents=True, exist_ok=True)
        out_txt.write_bytes(payload.encode("utf-8"))

    stats = _compute_stats(sequences)
    manifest: Dict[str, Any] = {
        "schema_version": "omega_v9_w3_imatrix_manifest_v1",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "seed": seed,
        "output_txt": str(out_txt) if out_txt else None,
        "output_bytes": len(payload.encode("utf-8")),
        "target_count": target_count,
        "emitted_count": len(sequences),
        "roundtrip_double_newline_chunks": split_count,
        "target_tokens_per_seq": target_tokens,
        "llama_imatrix_flags": ["-c", "2048", "--chunks", str(target_count), "-b", "512"],
        "w3_sources_found": w3_found,
        "w2_sources_found": w2_found,
        "reserved_player_names_checked": len(RESERVED_PLAYER_NAMES),
        "reserved_seed_ranges_checked": [list(r) for r in RESERVED_SEED_RANGES],
        "full_decontam_index_run": bool(full_decontam),
        "bucket_quotas": quotas,
        "bucket_emitted": dict(bucket_emitted),
        "bucket_fallbacks_used": dict(bucket_fallbacks),
        "pool_sizes": pool_sizes,
        "source_record_usage": dict(source_usage.most_common()),
        "scan_stats": scan_stats,
        "dups_dropped": dups_dropped,
        "leaks_blocked_before_emit": leaks_blocked,
        "post_emit_bench_leaks": post_emit_leaks,
        "stats": stats,
        "gates": {
            "emitted_exact_target": len(sequences) == target_count,
            "zero_post_emit_leaks": post_emit_leaks == 0,
            "no_dead_mem_bucket": "mem_recall" not in quotas,
        },
    }
    if out_manifest is not None:
        out_manifest.parent.mkdir(parents=True, exist_ok=True)
        out_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Build W3 real-catalog 2,048-seq imatrix calibration file.")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--out-txt", default=str(ROOT / "data" / "omega_v9_w3" / "p9" / "imatrix_calibration_v9_w3_preview.txt"))
    ap.add_argument("--out-manifest", default=str(ROOT / "data" / "omega_v9_w3" / "p9" / "imatrix_v9_w3_preview_manifest.json"))
    ap.add_argument("--target-count", type=int, default=TARGET_COUNT)
    ap.add_argument("--target-tokens", type=int, default=TARGET_TOKENS)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--full-decontam", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    res = build_v9_w3_imatrix(
        root=Path(args.root),
        out_txt=None if args.dry_run else Path(args.out_txt),
        out_manifest=None if args.dry_run else Path(args.out_manifest),
        seed=args.seed,
        target_count=args.target_count,
        target_tokens=args.target_tokens,
        full_decontam=args.full_decontam,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print(json.dumps(res, indent=2))
        return 0
    print(json.dumps({
        "emitted_count": res["emitted_count"],
        "output_bytes": res["output_bytes"],
        "mean_approx_tokens_per_seq": res["stats"]["mean_approx_tokens_per_seq"],
        "w3_sources_found": res["w3_sources_found"],
        "w2_sources_found": res["w2_sources_found"],
        "dups_dropped": res["dups_dropped"],
        "leaks_blocked_before_emit": res["leaks_blocked_before_emit"],
        "post_emit_bench_leaks": res["post_emit_bench_leaks"],
        "pool_sizes": res["pool_sizes"],
        "bucket_fallbacks_used": res["bucket_fallbacks_used"],
        "counts": res["stats"]["counts"],
        "gates": res["gates"],
        "elapsed_sec": res["elapsed_sec"],
    }, indent=2))
    return 0 if all(res["gates"].values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
