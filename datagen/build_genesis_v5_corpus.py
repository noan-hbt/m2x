"""M2X GENESIS v5 CORPUS BUILDER — Fast Multi-Process Orchestrator (Colab CPU & Local).

Builds the complete M2X Genesis v5 SFT corpus (`train.jsonl`, `val.jsonl`, `corpus_stats.json`)
combining ONLY verified Minecraft Rust-sim data + exact MC 1.21.11 knowledge + clean French dialogue:
  - Tier-1 Rust generators (`gen.py` all families + `life*`, `longtask.py`, `her.py`, `sessions.py`)
  - Fixed `genesis_multiturn_pro_engine.py` (closed-loop multi-turn chains + autonomous initiatives)
  - Fixed `genesis_v2_factory.py` (counterfactuals, backward deps, preserved `<mem>` constraints)
  - New `genesis_v5_factory.py` (all 7 high-priority Rust-verified multi-turn families)
  - Exact Minecraft 1.21.11 `knowledge.py --v2` (+ v1 recipes/smelting/combat math)
  - Clean French dialogue (`OASST2 FR` via HF if available, fallback to `data/persona/chat_corpus_fr.txt` + `free_chat.py`)

Hard Guarantees:
  - ZERO English Wiki / xLAM / Hermes bloat
  - ZERO forbidden bench seeds (`810000..819999`, `900000..999999`)
  - ZERO forbidden player names (`Lina, Tomy, Sam, Kev, Camille, Remy, Eva, Lucas, Clara, Paul, Emma, Alice, Bob`)
  - 100.000% `dsl/parse.py` valid DSL, 0 `<say>` after `<act>`, 0 fabricated `<obs>`, 0 `same_fail`
  - <= 3.5% no-act gameplay turns
  - Stratified train/val split by `(family, seed)` (ZERO seed overlap)

Usage:
    sim/.venv/Scripts/python.exe datagen/build_genesis_v5_corpus.py --scale small --jobs 4 --out-dir data/genesis_v5_small
    sim/.venv/Scripts/python.exe datagen/build_genesis_v5_corpus.py --scale medium --jobs 8 --out-dir data/genesis_v5_medium
    sim/.venv/Scripts/python.exe datagen/build_genesis_v5_corpus.py --scale full --jobs 16 --out-dir data/genesis_v5_full
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dsl"))
sys.path.insert(0, str(ROOT / "datagen"))

import parse  # noqa: E402
import v5_gate  # noqa: E402

SCALE_PROFILES: Dict[str, Dict[str, Any]] = {
    "tiny": {
        "target_tokens": 180_000,
        "v5_per_family": 6,
        "pro_mt_seeds": 8,
        "v2_seeds": 10,
        "tier1_get": 15,
        "tier1_base": 20,
        "tier1_priority": 20,
        "tier1_life": 12,
        "tier1_longtask": 15,
        "tier1_her": 15,
        "tier1_sessions": 2,
        "tier1_director": 0,
    },
    "small": {
        "target_tokens": 5_000_000,
        "v5_per_family": 220,
        "pro_mt_seeds": 180,
        "v2_seeds": 220,
        "tier1_get": 600,
        "tier1_base": 900,
        "tier1_priority": 800,
        "tier1_life": 500,
        "tier1_longtask": 600,
        "tier1_her": 500,
        "tier1_sessions": 20,
        "tier1_director": 0,
    },
    "medium": {
        "target_tokens": 25_000_000,
        "v5_per_family": 1100,
        "pro_mt_seeds": 750,
        "v2_seeds": 900,
        "tier1_get": 3000,
        "tier1_base": 4500,
        "tier1_priority": 3500,
        "tier1_life": 2500,
        "tier1_longtask": 3500,
        "tier1_her": 2500,
        "tier1_sessions": 80,
        "tier1_director": 0,
    },
    "full": {
        "target_tokens": 55_000_000,
        "v5_per_family": 2400,
        "pro_mt_seeds": 1500,
        "v2_seeds": 1800,
        "tier1_get": 7000,
        "tier1_base": 10000,
        "tier1_priority": 8000,
        "tier1_life": 6000,
        "tier1_longtask": 8000,
        "tier1_her": 6000,
        "tier1_sessions": 160,
        "tier1_director": 0,
    },
    "ultra": {
        "target_tokens": 75_000_000,
        "v5_per_family": 2800,
        "pro_mt_seeds": 2000,
        "v2_seeds": 2200,
        "tier1_get": 9000,
        "tier1_base": 14000,
        "tier1_priority": 11000,
        "tier1_life": 9000,
        "tier1_longtask": 10000,
        "tier1_her": 8000,
        "tier1_sessions": 350,
        "tier1_director": 140,
    },
}

# Token budget shares across the 6 clean pillars (ZERO English Wiki / xLAM / Hermes bloat!)
PILLAR_SHARES = {
    "v5_factory": 0.28,
    "pro_mt": 0.12,
    "gen_v2": 0.08,
    "tier1_rust": 0.38,
    "knowledge_mc121": 0.08,
    "french_dialogue": 0.06,
}

MAX_CHARS = 16000
MAX_NO_ACT_RATIO = 0.035
MAX_WOOD_FIRST_RATIO = 0.08

MODEL_TAGS = ("<think>", "<meta>", "<say>", "<say @", "<q>", "<act>", "<eot>")
HIST_TAG_RE = re.compile(r"</?history_masked>\s*")
WORLD_NO_MEM_RE = re.compile(r"^<world>\s*\n(?:(?!<mem>)[\s\S])*?</world>\s*", re.MULTILINE)


def _approx_tokens(text: str) -> int:
    return max(1, int(len(text) / 3.6))


def _run_py(script: Path, args: List[str], label: str) -> bool:
    cmd = [sys.executable, str(script)] + args
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    t0 = time.time()
    print(f"  [run] {label}: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
    dt = time.time() - t0
    if proc.returncode != 0:
        print(f"  [WARN] {label} exited {proc.returncode} in {dt:.1f}s: {proc.stderr[-300:]}", flush=True)
        return False
    print(f"  [ok]  {label} finished in {dt:.1f}s", flush=True)
    return True


def _extract_turn_spans(lines: List[str], masked_turns: Optional[set[int]] = None, ctx_until: int = 0) -> Tuple[str, List[List[int]]]:
    """Convert stream lines -> (text, supervised char target spans), masking masked_turns."""
    masked = masked_turns or set()
    targets: List[List[int]] = []
    pos = 0
    turn_i = 0
    in_obs = False
    in_turn = False
    cur_start = 0
    for idx, raw in enumerate(lines):
        n = len(raw) + 1
        s = raw.strip()
        if s == "<obs>":
            in_obs = True
        elif s == "</obs>":
            in_obs = False
        elif not in_obs and s.startswith(MODEL_TAGS):
            # Ignore scenario-injected <act>/<meta> (pre_do / director pre_project: not followed by <eot>)
            if s.startswith(("<act>", "<meta>")) and not in_turn:
                has_eot = False
                for nxt in lines[idx + 1 :]:
                    ns = nxt.strip()
                    if ns == "<eot>":
                        has_eot = True
                        break
                    if not ns.startswith(MODEL_TAGS):
                        break
                if not has_eot:
                    pos += n
                    continue
            if not in_turn:
                in_turn = True
                cur_start = pos
            if s == "<eot>":
                if idx >= ctx_until and turn_i not in masked:
                    targets.append([cur_start, pos + n])
                turn_i += 1
                in_turn = False
        pos += n
    return "\n".join(lines) + "\n", targets


def _truncate_window_to_max_chars(lines: List[str], max_chars: int = MAX_CHARS) -> List[str]:
    """Truncate a long session/director window cleanly at the last complete turn boundary <= max_chars."""
    total = sum(len(l) + 1 for l in lines)
    if total <= max_chars:
        return lines
    in_obs = False
    in_world = False
    in_turn = False
    seen_eot = False
    cur_chars = 0
    best_cut = 0
    for idx, raw in enumerate(lines):
        s = raw.strip()
        cur_chars += len(raw) + 1
        if cur_chars > max_chars:
            break
        if s == "<world>":
            in_world = True
        elif s == "</world>":
            in_world = False
        elif s == "<obs>":
            in_obs = True
        elif s == "</obs>":
            in_obs = False
        elif not in_obs and not in_world:
            if s == "<eot>":
                in_turn = False
                seen_eot = True
                best_cut = idx + 1
            elif s.startswith(MODEL_TAGS):
                if s.startswith(("<act>", "<meta>")) and not in_turn:
                    has_eot = False
                    for nxt in lines[idx + 1 :]:
                        ns = nxt.strip()
                        if ns == "<eot>":
                            has_eot = True
                            break
                        if not ns.startswith(MODEL_TAGS):
                            break
                    if has_eot:
                        in_turn = True
                else:
                    in_turn = True
            elif seen_eot and not in_turn:
                # Safe to include trailing <res>/<ev>/<d> lines after <eot>
                best_cut = idx + 1
    return lines[:best_cut] if best_cut > 0 else lines


def _validate_and_inspect_gameplay(text: str, seed: Any, masked_turns: set[int]) -> Optional[Dict[str, Any]]:
    """Strict per-record gate identical to v5_gate.py. Returns metrics dict if valid, else None."""
    if not text or len(text) > MAX_CHARS:
        return None
    if v5_gate.is_forbidden_seed(seed):
        return None
    if v5_gate.FORBIDDEN_NAME_RE.search(text):
        return None
    if "<res> invalid" in text:
        return None

    lines = text.splitlines()
    # 1) Check every <obs> block
    i = 0
    has_obs = False
    while i < len(lines):
        if lines[i].strip() == "<obs>":
            has_obs = True
            j = i + 1
            while j < len(lines) and lines[j].strip() != "</obs>":
                j += 1
            if j >= len(lines):
                return None
            if v5_gate._check_obs_block(lines[i + 1 : j]) is not None:
                return None
            i = j + 1
            continue
        i += 1

    # 2) Check every <act>, <meta>, <q> via dsl/parse.py + track same_fail
    ctx: Dict[str, Any] = {}
    act_res: List[Tuple[str, str]] = []
    for idx, raw_l in enumerate(lines):
        l = raw_l.strip()
        if l.startswith(("<act>", "<meta>", "<q>")):
            r = parse.parse_segment(l, ctx if l.startswith("<meta>") else None)
            if not r["ok"]:
                return None
            if l.startswith("<meta>"):
                parse.apply_meta(ctx, r["ast"]["stmt"])
        if l.startswith("<act>"):
            res_l = ""
            for k in range(idx + 1, min(len(lines), idx + 6)):
                cand = lines[k].strip()
                if cand.startswith("<res>"):
                    res_l = cand
                    break
                if cand.startswith(("<obs>", "<chat", "<act>")):
                    break
            act_res.append((l, res_l))

    for k in range(1, len(act_res)):
        pa, pr = act_res[k - 1]
        ca, cr = act_res[k]
        c1, c2 = v5_gate._res_code(pr), v5_gate._res_code(cr)
        if pa == ca and c1 and c1 == c2 and c1 not in ("ok", "interrupted"):
            return None

    # 3) Check turn order (0 say-after-act), wood_first, no_act
    turns = v5_gate._split_turns(lines)
    first_sup_act: Optional[str] = None
    sup_turns = 0
    no_act_turns = 0
    for ti, turn in enumerate(turns):
        seen_aq = False
        has_action = False
        for tl in turn:
            if tl.startswith(("<act>", "<q>")):
                seen_aq = True
                has_action = True
                if tl.startswith("<act>") and ti not in masked_turns and first_sup_act is None:
                    first_sup_act = tl
            elif tl.startswith("<meta>"):
                has_action = True
            elif tl.startswith(("<say>", "<say @")) and seen_aq:
                return None
        if has_obs and ti not in masked_turns:
            sup_turns += 1
            if not has_action:
                no_act_turns += 1

    wood_first = bool(first_sup_act and v5_gate.WOOD_FIRST_RE.match(first_sup_act))
    return {
        "has_obs": has_obs,
        "wood_first": wood_first,
        "sup_turns": sup_turns,
        "no_act_turns": no_act_turns,
    }


def _normalize_record(rec: Dict[str, Any], src: str, fallback_idx: int) -> List[Dict[str, Any]]:
    """Convert any generator JSONL record into 0..N unified validated SFT records."""
    out: List[Dict[str, Any]] = []
    task = rec.get("task") or {}
    fam = str(rec.get("family") or task.get("family") or src)
    seed = rec.get("seed")
    if seed is None:
        seed = task.get("seed", fallback_idx)
    if not isinstance(seed, int):
        seed = fallback_idx
    if rec.get("ok") is False:
        return []
    if isinstance(rec.get("metrics"), dict) and rec["metrics"].get("broken"):
        return []

    # Case A: v5_factory / pro_mt native format (text + targets or stream)
    if "stream" in rec and isinstance(rec["stream"], list):
        masked = set(rec.get("masked_turn_indices") or [])
        text, targets = _extract_turn_spans([str(x) for x in rec["stream"]], masked)
        if not targets:
            return []
        meta = _validate_and_inspect_gameplay(text, seed, masked)
        if meta is None:
            return []
        out.append({
            "id": str(rec.get("id") or f"{src}_{fam}_{seed}_{fallback_idx}"),
            "src": src,
            "family": fam,
            "seed": seed,
            "ok": True,
            "text": text,
            "targets": targets,
            "masked_turn_indices": sorted(masked),
            "_meta": meta,
        })
        return out

    # Case B: gen.py / her.py / longtask.py string `stream`
    if "stream" in rec and isinstance(rec["stream"], str) and rec["stream"].strip():
        lines = rec["stream"].rstrip("\n").splitlines()
        text, targets = _extract_turn_spans(lines)
        if not targets:
            return []
        meta = _validate_and_inspect_gameplay(text, seed, set())
        if meta is None:
            return []
        out.append({
            "id": str(rec.get("id") or f"{src}_{fam}_{seed}_{fallback_idx}"),
            "src": src,
            "family": fam,
            "seed": seed,
            "ok": True,
            "text": text,
            "targets": targets,
            "masked_turn_indices": [],
            "_meta": meta,
        })
        return out

    # Case C: sessions.py and director.py `windows` (+ `turns`)
    if "windows" in rec and isinstance(rec["windows"], list):
        for wi, win in enumerate(rec["windows"]):
            if not isinstance(win, str) or not win.strip():
                continue
            lines = _truncate_window_to_max_chars(win.rstrip("\n").splitlines(), MAX_CHARS)
            ctx_until = next((i + 1 for i, l in enumerate(lines) if l.strip() == "</obs>"), 0) if wi > 0 else 0
            text, targets = _extract_turn_spans(lines, ctx_until=ctx_until)
            if not targets:
                continue
            meta = _validate_and_inspect_gameplay(text, seed, set())
            if meta is None:
                continue
            out.append({
                "id": f"{src}_{fam}_{seed}_w{wi}",
                "src": src,
                "family": fam,
                "seed": seed,
                "ok": True,
                "text": text,
                "targets": targets,
                "masked_turn_indices": [],
                "_meta": meta,
            })
        return out

    # Case D: genesis_v2_factory (`prompt` + `completion`) — PRESERVE <mem> constraints!
    if "prompt" in rec and "completion" in rec:
        prompt = str(rec["prompt"])
        # Strip generic <world> ONLY if it does NOT contain <mem>!
        if "<mem>" not in prompt:
            prompt = WORLD_NO_MEM_RE.sub("", prompt)
        prompt = HIST_TAG_RE.sub("", prompt).strip() + "\n"
        comp = str(rec["completion"]).strip()
        if not comp.endswith("<eot>"):
            comp += "\n<eot>"
        comp += "\n"
        text = prompt + comp
        t_start = len(prompt)
        t_end = len(text)
        masked = {0} if rec.get("mask_failed_history") else set()
        meta = _validate_and_inspect_gameplay(text, seed, masked)
        if meta is None:
            return []
        out.append({
            "id": str(rec.get("scenario_id") or f"{src}_{fam}_{seed}_{fallback_idx}"),
            "src": src,
            "family": fam,
            "seed": seed,
            "ok": True,
            "text": text,
            "targets": [[t_start, t_end]],
            "masked_turn_indices": sorted(masked),
            "_meta": meta,
        })
        return out

    # Case E: pro_mt (`text` + `targets`) or plain text (knowledge / french_dialogue)
    if isinstance(rec.get("text"), str) and rec["text"].strip():
        text = rec["text"].rstrip("\n") + "\n"
        if v5_gate.is_forbidden_seed(seed) or v5_gate.FORBIDDEN_NAME_RE.search(text):
            return []
        if len(text) > MAX_CHARS:
            return []
        if "<obs>" in text:
            masked = set(rec.get("masked_turn_indices") or [])
            targets = rec.get("targets")
            if not targets:
                text, targets = _extract_turn_spans(text.rstrip("\n").splitlines(), masked)
            if not targets:
                return []
            meta = _validate_and_inspect_gameplay(text, seed, masked)
            if meta is None:
                return []
            out.append({
                "id": str(rec.get("id") or f"{src}_{fam}_{seed}_{fallback_idx}"),
                "src": src,
                "family": fam,
                "seed": seed,
                "ok": True,
                "text": text,
                "targets": targets,
                "masked_turn_indices": sorted(masked),
                "_meta": meta,
            })
            return out
        # Non-gameplay text (knowledge or French dialogue)
        targets = rec.get("targets") or [[0, len(text)]]
        out.append({
            "id": str(rec.get("id") or f"{src}_{fam}_{seed}_{fallback_idx}"),
            "src": src,
            "family": fam,
            "seed": seed,
            "ok": True,
            "text": text,
            "targets": targets,
            "masked_turn_indices": [],
            "_meta": {"has_obs": False, "wood_first": False, "sup_turns": 0, "no_act_turns": 0},
        })
        return out

    return []


def _load_pool(paths: List[Path], src: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    idx = 0
    for p in paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                idx += 1
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rows.extend(_normalize_record(rec, src, idx))
    return rows


def _build_clean_french_dialogue(work_dir: Path, target_tokens: int, offline: bool = False) -> Path:
    """Build clean French dialogue pool (OASST2 FR if HF available, fallback to chat_corpus_fr.txt + free_chat)."""
    out_p = work_dir / "french_dialogue_fr.jsonl"
    rows: List[Dict[str, Any]] = []
    rng = random.Random(7002026)
    safe_players = (
        "Noan", "Alex", "Hugo", "Theo", "Maya", "Jade", "Leo", "Enzo",
        "Nina", "Milo", "Sara", "Mathis", "Chloe", "Nathan", "Jules", "Ines",
    )

    # 1) Include existing free_chat.py output if available
    free_chat_cand = ROOT / "data" / "gen" / "fam_chat_luna.jsonl"
    if free_chat_cand.exists():
        with free_chat_cand.open("r", encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if line.strip():
                    rec = json.loads(line)
                    txt = rec.get("stream") or rec.get("text") or ""
                    if txt and not v5_gate.FORBIDDEN_NAME_RE.search(txt):
                        rows.append({"family": "french_free_chat", "seed": 700000 + i, "ok": True, "text": txt})

    # 2) Try OASST2 French via HuggingFace `datasets` (ONLY clean French dialogue, zero English bloat!)
    if not offline and target_tokens > 100_000:
        try:
            from datasets import load_dataset  # type: ignore

            print("  [fr] Loading OpenAssistant/oasst2 (French subset)...", flush=True)
            ds = load_dataset("OpenAssistant/oasst2", split="train")
            by_id: Dict[str, Dict[str, Any]] = {}
            for item in ds:
                if item.get("lang") == "fr" and not item.get("deleted"):
                    by_id[item["message_id"]] = item
            seed_i = 710000
            for mid, msg in by_id.items():
                if msg.get("role") != "assistant":
                    continue
                pid = msg.get("parent_id")
                parent = by_id.get(pid) if pid else None
                if not parent or parent.get("role") != "prompter":
                    continue
                q_txt = (parent.get("text") or "").strip()
                a_txt = (msg.get("text") or "").strip()
                if not q_txt or not a_txt or len(q_txt) + len(a_txt) > 3500:
                    continue
                if v5_gate.FORBIDDEN_NAME_RE.search(q_txt + " " + a_txt):
                    continue
                if "<obs>" in q_txt or "<act>" in a_txt:
                    continue
                who = rng.choice(safe_players)
                text = f"<chat {who}> {q_txt}\n<say> {a_txt}\n<eot>\n"
                t_start = len(f"<chat {who}> {q_txt}\n")
                rows.append({
                    "family": "oasst2_fr",
                    "seed": seed_i,
                    "ok": True,
                    "text": text,
                    "targets": [[t_start, len(text)]],
                })
                seed_i += 1
                if len(rows) >= 8000:
                    break
            print(f"  [fr] Loaded {len(rows)} clean OASST2 FR pairs", flush=True)
        except Exception as e:
            print(f"  [fr] OASST2 FR unavailable ({type(e).__name__}), using local chat_corpus_fr.txt fallback", flush=True)

    # 3) Local French Minecraft chat corpus fallback / enrichment (`data/persona/chat_corpus_fr.txt`)
    corpus_p = ROOT / "data" / "persona" / "chat_corpus_fr.txt"
    if corpus_p.exists():
        raw_lines = [
            l.strip() for l in corpus_p.read_text(encoding="utf-8").splitlines()
            if l.strip() and not v5_gate.FORBIDDEN_NAME_RE.search(l)
        ]
        # Pair consecutive natural French lines into short 2-3 turn gamer exchanges
        replies = (
            "ouais carrement, on se cale ca vite fait",
            "tkt j'arrive dans deux secondes",
            "grave, c'est propre comme idee",
            "mdr ca marche, je note",
            "nickel, on fait ca des que je finis",
            "oe pas de souci, dis moi si t'as besoin d'un coup de main",
            "ah bien vu, heureusement que tu le dis",
            "vsy je suis chaud, on y va ensemble",
            "tranquille, je gere ca juste apres",
            "top, merci pour l'info",
            "ok recu, je reste dans le coin",
            "ca roule, on se rejoint la bas",
        )
        seed_i = 720000
        for i in range(0, len(raw_lines), 2):
            chunk = raw_lines[i : i + 2]
            if not chunk:
                continue
            p1 = rng.choice(safe_players)
            q_line = chunk[0]
            a_line = chunk[1] if len(chunk) > 1 else rng.choice(replies)
            text = f"<chat {p1}> {q_line}\n<say> {a_line}\n<eot>\n"
            t_start = len(f"<chat {p1}> {q_line}\n")
            rows.append({
                "family": "persona_chat_fr",
                "seed": seed_i,
                "ok": True,
                "text": text,
                "targets": [[t_start, len(text)]],
            })
            seed_i += 1

    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return out_p


def _generate_all_pools(work_dir: Path, prof: Dict[str, Any], jobs: int, offline: bool, skip_existing: bool) -> Dict[str, List[Path]]:
    work_dir.mkdir(parents=True, exist_ok=True)
    pools: Dict[str, List[Path]] = defaultdict(list)

    # 1) New Genesis v5 Factory (7 Rust-verified families, seeds 500000..599999)
    v5_out = work_dir / "v5_factory.jsonl"
    if not (skip_existing and v5_out.exists() and v5_out.stat().st_size > 0):
        _run_py(
            ROOT / "datagen" / "genesis_v5_factory.py",
            ["--n-per-family", str(prof["v5_per_family"]), "--start-seed", "500000", "--jobs", str(jobs), "--out", str(v5_out)],
            "genesis_v5_factory",
        )
    pools["v5_factory"].append(v5_out)

    # 2) Fixed Genesis Multi-Turn Pro Engine (seeds 210000..299999)
    pro_dir = work_dir / "pro_mt"
    pro_out = pro_dir / "genesis_pro_multiturn.jsonl"
    if not (skip_existing and pro_out.exists() and pro_out.stat().st_size > 0):
        _run_py(
            ROOT / "datagen" / "genesis_multiturn_pro_engine.py",
            ["--n-seeds", str(prof["pro_mt_seeds"]), "--out-dir", str(pro_dir)],
            "genesis_multiturn_pro_engine",
        )
    pools["pro_mt"].append(pro_out)

    # 3) Fixed Genesis v2 Factory (seeds 110000..199999, preserving <mem>!)
    v2_dir = work_dir / "gen_v2"
    v2_train = v2_dir / "genesis_v2_sft_train.jsonl"
    v2_val = v2_dir / "genesis_v2_sft_val.jsonl"
    if not (skip_existing and v2_train.exists() and v2_train.stat().st_size > 0):
        _run_py(
            ROOT / "datagen" / "genesis_v2_factory.py",
            ["--n-seeds", str(prof["v2_seeds"]), "--out-dir", str(v2_dir)],
            "genesis_v2_factory",
        )
    pools["gen_v2"].extend([v2_train, v2_val])

    # 4) ALL Tier-1 Rust generators (gen.py + longtask + her + sessions) with STRICT safe seeds
    t1_dir = work_dir / "tier1"
    t1_dir.mkdir(parents=True, exist_ok=True)
    tier1_jobs: List[Tuple[str, Path, List[str], Path]] = [
        (
            "tier1_get",
            ROOT / "datagen" / "gen.py",
            ["--family", "get", "--catalog", "v2", "--n", str(prof["tier1_get"]), "--start", "300000", "--jobs", str(jobs)],
            t1_dir / "t1_get.jsonl",
        ),
        (
            "tier1_base",
            ROOT / "datagen" / "gen.py",
            ["--family", "survival,get_danger,utility,meta_q,social,storage,combat,multi,build,tactics", "--n", str(prof["tier1_base"]), "--start", "340000", "--jobs", str(jobs)],
            t1_dir / "t1_base.jsonl",
        ),
        (
            "tier1_priority",
            ROOT / "datagen" / "gen.py",
            ["--family", "refs,reflex_fast,traps,memory,surprise_adapt,fail_fix,danger_seen,hunger_solo,chat_mid,reactive", "--n", str(prof["tier1_priority"]), "--start", "420000", "--jobs", str(jobs)],
            t1_dir / "t1_priority.jsonl",
        ),
        (
            "tier1_life",
            ROOT / "datagen" / "gen.py",
            ["--family", "life,life_farm,life_animals,life_village,life_stations,life_tools,life_social", "--n", str(prof["tier1_life"]), "--start", "820000", "--jobs", str(jobs)],
            t1_dir / "t1_life.jsonl",
        ),
        (
            "tier1_longtask",
            ROOT / "datagen" / "longtask.py",
            ["--n", str(prof["tier1_longtask"]), "--start", "600000", "--jobs", str(jobs)],
            t1_dir / "t1_longtask.jsonl",
        ),
        (
            "tier1_her",
            ROOT / "datagen" / "her.py",
            ["--n", str(prof["tier1_her"]), "--start", "320000", "--jobs", str(jobs)],
            t1_dir / "t1_her.jsonl",
        ),
        (
            "tier1_sessions",
            ROOT / "datagen" / "sessions.py",
            ["--n", str(prof["tier1_sessions"]), "--start", "100000", "--jobs", str(jobs)],
            t1_dir / "t1_sessions.jsonl",
        ),
    ]
    if prof.get("tier1_director", 0) > 0:
        tier1_jobs.append(
            (
                "tier1_director",
                ROOT / "datagen" / "director.py",
                ["--n", str(prof["tier1_director"]), "--start", "200000", "--hours", "8", "--jobs", str(jobs)],
                t1_dir / "t1_director.jsonl",
            )
        )
    for label, script, cli_args, out_f in tier1_jobs:
        if not script.exists():
            continue
        if not (skip_existing and out_f.exists() and out_f.stat().st_size > 0):
            if out_f.exists():
                out_f.unlink()
            _run_py(script, cli_args + ["--out", str(out_f)], label)
        if out_f.exists():
            pools["tier1_rust"].append(out_f)

    # 5) Minecraft 1.21.11 Knowledge (`knowledge.py --v2` + v1)
    know_v2 = work_dir / "mc_knowledge_v2.jsonl"
    know_v1 = work_dir / "mc_knowledge_v1.jsonl"
    if not (skip_existing and know_v2.exists() and know_v2.stat().st_size > 0):
        _run_py(ROOT / "datagen" / "knowledge.py", ["--v2", "--seed", "42", "--out", str(know_v2)], "knowledge_v2")
    if not (skip_existing and know_v1.exists() and know_v1.stat().st_size > 0):
        _run_py(ROOT / "datagen" / "knowledge.py", ["--seed", "43", "--out", str(know_v1)], "knowledge_v1")
    for kp in (know_v2, know_v1):
        if kp.exists() and kp.stat().st_size > 0:
            pools["knowledge_mc121"].append(kp)

    # 6) Clean French dialogue (OASST2 FR + local chat_corpus_fr.txt + free_chat)
    fr_budget = int(prof["target_tokens"] * PILLAR_SHARES["french_dialogue"])
    fr_out = _build_clean_french_dialogue(work_dir, fr_budget, offline=offline)
    pools["french_dialogue"].append(fr_out)

    return pools


def _sample_budget(
    rows: List[Dict[str, Any]],
    budget_tokens: int,
    rng: random.Random,
    max_repeats: int = 3,
) -> Tuple[List[Dict[str, Any]], int]:
    if not rows or budget_tokens <= 0:
        return [], 0
    pool = list(rows)
    selected: List[Dict[str, Any]] = []
    toks = 0
    for _ in range(max_repeats):
        rng.shuffle(pool)
        for r in pool:
            t = _approx_tokens(r["text"])
            if toks + t > budget_tokens and selected:
                return selected, toks
            selected.append(r)
            toks += t
            if toks >= budget_tokens:
                return selected, toks
    return selected, toks


def _enforce_gameplay_caps(rows: List[Dict[str, Any]], rng: random.Random) -> List[Dict[str, Any]]:
    """Enforce <= 3.5% no-act gameplay turns and <= 8% wood-first episodes."""
    non_gp = [r for r in rows if not r["_meta"]["has_obs"]]
    gp = [r for r in rows if r["_meta"]["has_obs"]]
    if not gp:
        return rows

    # 1) Cap wood-first gameplay episodes to <= MAX_WOOD_FIRST_RATIO
    wood_gp = [r for r in gp if r["_meta"]["wood_first"]]
    other_gp = [r for r in gp if not r["_meta"]["wood_first"]]
    max_wood = max(1, int(len(other_gp) * MAX_WOOD_FIRST_RATIO / max(0.01, 1.0 - MAX_WOOD_FIRST_RATIO)))
    if len(wood_gp) > max_wood:
        rng.shuffle(wood_gp)
        wood_gp = wood_gp[:max_wood]
    gp = other_gp + wood_gp

    # 2) Cap no-act gameplay turns to <= MAX_NO_ACT_RATIO (3.5%)
    total_sup = sum(r["_meta"]["sup_turns"] for r in gp)
    total_no_act = sum(r["_meta"]["no_act_turns"] for r in gp)
    if total_sup > 0 and (total_no_act / total_sup) > MAX_NO_ACT_RATIO:
        pure_no_act = [r for r in gp if r["_meta"]["no_act_turns"] > 0 and r["_meta"]["no_act_turns"] == r["_meta"]["sup_turns"]]
        mixed_no_act = [r for r in gp if 0 < r["_meta"]["no_act_turns"] < r["_meta"]["sup_turns"]]
        act_only = [r for r in gp if r["_meta"]["no_act_turns"] == 0]
        rng.shuffle(pure_no_act)
        rng.shuffle(mixed_no_act)
        kept = list(act_only)
        cur_sup = sum(r["_meta"]["sup_turns"] for r in kept)
        cur_na = 0
        for cand in mixed_no_act + pure_no_act:
            ns = cur_sup + cand["_meta"]["sup_turns"]
            nna = cur_na + cand["_meta"]["no_act_turns"]
            if ns > 0 and (nna / ns) <= MAX_NO_ACT_RATIO:
                kept.append(cand)
                cur_sup, cur_na = ns, nna
        gp = kept

    return non_gp + gp


def _stratified_split_by_family_seed(
    rows: List[Dict[str, Any]],
    rng: random.Random,
    val_ratio: float = 0.05,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Stratified train/val split grouped by (family, seed) — ZERO seed overlap across splits."""
    # Group by (family, seed)
    by_fam: Dict[str, Dict[int, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_fam[r["family"]][r["seed"]].append(r)

    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    for fam in sorted(by_fam):
        seed_groups = list(by_fam[fam].items())
        rng.shuffle(seed_groups)
        n_groups = len(seed_groups)
        if n_groups < 4:
            for _, grp in seed_groups:
                train_rows.extend(grp)
            continue
        n_val = max(1, min(30, int(round(n_groups * val_ratio))))
        for _, grp in seed_groups[:n_val]:
            val_rows.extend(grp)
        for _, grp in seed_groups[n_val:]:
            train_rows.extend(grp)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    return train_rows, val_rows


def _strip_private(rec: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in rec.items() if not k.startswith("_")}


def build_corpus(
    out_dir: Path,
    scale: str = "small",
    jobs: int = 4,
    work_dir: Optional[Path] = None,
    offline: bool = False,
    skip_existing: bool = False,
    max_tokens_override: Optional[int] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    rng = random.Random(202605)
    prof = dict(SCALE_PROFILES[scale])
    if max_tokens_override is not None:
        prof["target_tokens"] = max_tokens_override
    target_tokens = prof["target_tokens"]

    wdir = work_dir or (out_dir / "_work_pools")
    print(f"=== M2X Genesis v5 Corpus Builder (scale={scale}, target~{target_tokens/1e6:.2f}M tok, jobs={jobs}) ===", flush=True)
    pool_paths = _generate_all_pools(wdir, prof, jobs=jobs, offline=offline, skip_existing=skip_existing)

    # Load, validate, dedup, and budget-sample each pillar
    all_selected: List[Dict[str, Any]] = []
    pillar_stats: Dict[str, Any] = {}
    global_seen_hashes: set[str] = set()

    for pillar, share in PILLAR_SHARES.items():
        raw_rows = _load_pool(pool_paths.get(pillar, []), src=pillar)
        # Dedup exact texts within/across pillars
        deduped: List[Dict[str, Any]] = []
        for r in raw_rows:
            h = hashlib.sha1(r["text"].encode("utf-8")).hexdigest()
            if h not in global_seen_hashes:
                global_seen_hashes.add(h)
                deduped.append(r)
        budget = int(target_tokens * share)
        max_rep = 1 if pillar in ("tier1_rust", "knowledge_mc121") else 2
        sel, toks = _sample_budget(deduped, budget, rng, max_repeats=max_rep)
        all_selected.extend(sel)
        pillar_stats[pillar] = {
            "pool_valid_rows": len(deduped),
            "selected_rows": len(sel),
            "approx_tokens": toks,
        }
        print(f"  [pool] {pillar:18s}: valid={len(deduped):6d} -> selected={len(sel):6d} (~{toks/1e6:.3f}M tok)", flush=True)

    # Enforce <= 3.5% no-act gameplay turns and <= 8% wood-first
    capped = _enforce_gameplay_caps(all_selected, rng)
    train_rows, val_rows = _stratified_split_by_family_seed(capped, rng, val_ratio=0.05)

    # Verify zero (family, seed) overlap between train and val
    tr_keys = {(r["family"], r["seed"]) for r in train_rows}
    va_keys = {(r["family"], r["seed"]) for r in val_rows}
    assert len(tr_keys & va_keys) == 0, f"Train/val (family, seed) overlap: {len(tr_keys & va_keys)}"

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"

    with train_path.open("w", encoding="utf-8") as ft:
        for r in train_rows:
            ft.write(json.dumps(_strip_private(r), ensure_ascii=False) + "\n")
    with val_path.open("w", encoding="utf-8") as fv:
        for r in val_rows:
            fv.write(json.dumps(_strip_private(r), ensure_ascii=False) + "\n")

    # Run hard verification gate on BOTH train.jsonl and val.jsonl!
    gate_report = v5_gate.check_file([train_path, val_path])

    src_counts = Counter(r["src"] for r in train_rows)
    fam_counts = Counter(r["family"] for r in train_rows)
    train_toks = sum(_approx_tokens(r["text"]) for r in train_rows)
    val_toks = sum(_approx_tokens(r["text"]) for r in val_rows)

    stats = {
        "scale": scale,
        "target_tokens": target_tokens,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "approx_train_tokens": train_toks,
        "approx_val_tokens": val_toks,
        "train_mb": round(train_path.stat().st_size / (1024 * 1024), 2),
        "val_mb": round(val_path.stat().st_size / (1024 * 1024), 2),
        "zero_family_seed_overlap": True,
        "elapsed_s": round(time.time() - t0, 2),
        "pillars": pillar_stats,
        "train_rows_by_src": dict(src_counts.most_common()),
        "train_rows_by_family": dict(fam_counts.most_common()),
        "v5_gate": {
            "passed": gate_report["passed"],
            "hard_failures": gate_report["hard_failures"],
            "total_dsl_lines": gate_report["total_dsl_lines"],
            "invalid_dsl_count": gate_report["invalid_dsl_count"],
            "invalid_rate_pct": gate_report["invalid_rate_pct"],
            "say_after_act_count": gate_report["say_after_act_count"],
            "fabricated_obs_count": gate_report["fabricated_obs_count"],
            "forbidden_seed_count": gate_report["forbidden_seed_count"],
            "forbidden_name_count": gate_report["forbidden_name_count"],
            "same_fail_count": gate_report["same_fail_count"],
            "wood_first_pct": gate_report["wood_first_pct"],
            "no_act_pct": gate_report["no_act_pct"],
        },
    }
    stats_path = out_dir / "corpus_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== M2X GENESIS v5 CORPUS COMPLETE ===", flush=True)
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)
    if not gate_report["passed"]:
        raise RuntimeError(f"v5_gate FAILED on built corpus: {gate_report['hard_failures']}")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="M2X Genesis v5 Multi-Process Corpus Builder")
    ap.add_argument("--scale", choices=("tiny", "small", "medium", "full", "ultra"), default="small")
    ap.add_argument("--jobs", type=int, default=max(1, min(8, os.cpu_count() or 2)))
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "genesis_v5_corpus")
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--offline", action="store_true", help="Skip HuggingFace OASST2 FR download, use local French corpus")
    ap.add_argument("--skip-existing", action="store_true", help="Reuse non-empty intermediate pools in work-dir")
    ap.add_argument("--max-tokens", type=int, default=None, help="Optional token budget override")
    args = ap.parse_args()

    build_corpus(
        out_dir=args.out_dir,
        scale=args.scale,
        jobs=args.jobs,
        work_dir=args.work_dir,
        offline=args.offline,
        skip_existing=args.skip_existing,
        max_tokens_override=args.max_tokens,
    )


if __name__ == "__main__":
    main()
