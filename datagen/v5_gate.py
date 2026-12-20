"""M2X Genesis v5 Hard Verification Gate (`datagen/v5_gate.py`).

Strict zero-tolerance verification CLI for any M2X Genesis JSONL dataset:
  - 100% `dsl/parse.py` `parse_segment()` OK on EVERY `<act>`, `<meta>`, `<q>` (`invalid_rate == 0.000%`)
  - 0 `<say>` after `<act>` (or `<q>`) in any turn
  - 0 fabricated `<obs>` (checks `t `, `body `, `inv `, `blocks`, forbids `biome=` and `<item> xN` in `inv`)
  - 0 `<res> invalid` lines
  - 0 forbidden bench seeds (`900000..999999`, `810000..819999`, `750000..759999`, `850000..859999`, `3918172127`)
  - 0 forbidden bench player names (all 30 reserved names from `omega_v7/decontamination.py`)
  - 0 `same_fail` loops (same `<act>` failing consecutively with the same failure code)
  - Reports `wood_first %`, `no_act %`, `same_fail` count, `max_template_repeat`, token estimate, family counts.
  - Exits non-zero (1) if ANY hard gate fails.

Usage:
    sim/.venv/Scripts/python.exe datagen/v5_gate.py --input data/genesis_v5_smoke/v5_factory.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dsl"))
import parse  # noqa: E402
from omega_v7.decontamination import (  # noqa: E402
    RESERVED_PLAYER_NAMES,
    RESERVED_SEED_RANGES,
    find_reserved_player_names,
    find_reserved_seeds_in_text,
    is_reserved_seed,
)

FORBIDDEN_NAMES = RESERVED_PLAYER_NAMES
FORBIDDEN_NAME_RE = re.compile(r"\b(?:" + "|".join(FORBIDDEN_NAMES) + r")\b", re.IGNORECASE)

WOOD_FIRST_RE = re.compile(r"^<act>\s+(?:repeat\(\d+\)\s+)?(?:seq\[)?(?:chop\b|mine\s+(?:\w+_log|tag:logs)\b)")
INV_FABRICATED_RE = re.compile(r"\b[a-z][a-z0-9_]*\s+x\d+\b")
BIOME_EQ_RE = re.compile(r"\bbiome=")

MODEL_PREFIXES = ("<think>", "<meta>", "<say>", "<say @", "<q>", "<act>", "<eot>")


def is_forbidden_seed(seed: Any) -> bool:
    return is_reserved_seed(seed)


def extract_texts(rec: Dict[str, Any]) -> List[str]:
    """Extract all stream/text blocks from any supported M2X JSONL record format."""
    if isinstance(rec.get("stream"), list):
        return ["\n".join(str(x) for x in rec["stream"])]
    if isinstance(rec.get("stream"), str) and rec["stream"].strip():
        return [rec["stream"]]
    if isinstance(rec.get("windows"), list):
        return [str(w) for w in rec["windows"] if str(w).strip()]
    if "prompt" in rec and ("completion" in rec or "chosen" in rec):
        comp = rec.get("completion", rec.get("chosen", ""))
        return [str(rec["prompt"]).rstrip("\n") + "\n" + str(comp).rstrip("\n")]
    if isinstance(rec.get("text"), str) and rec["text"].strip():
        return [rec["text"]]
    return []


def _res_code(res_line: str) -> str:
    parts = res_line.split()
    if len(parts) < 2:
        return ""
    if parts[1] == "ok":
        return "ok"
    if parts[1] in ("failed", "partial", "interrupted") and len(parts) >= 4:
        return parts[3]
    return parts[1]


def _check_obs_block(obs_lines: List[str]) -> Optional[str]:
    joined = "\n".join(obs_lines)
    if BIOME_EQ_RE.search(joined):
        return "fabricated_obs: contains 'biome='"
    has_t = any(l.startswith("t ") for l in obs_lines)
    has_body = any(l.startswith("body ") for l in obs_lines)
    has_inv = any(l.startswith("inv ") for l in obs_lines)
    has_blocks = any(l.strip() == "blocks" for l in obs_lines)
    if not (has_t and has_body and has_inv and has_blocks):
        missing = [k for k, ok in (("t ", has_t), ("body ", has_body), ("inv ", has_inv), ("blocks", has_blocks)) if not ok]
        return f"fabricated_obs: missing sections {missing}"
    for l in obs_lines:
        if l.startswith("inv ") and INV_FABRICATED_RE.search(l):
            return f"fabricated_obs: invalid inv format ({l[:80]})"
    return None


def _split_turns(lines: List[str]) -> List[List[str]]:
    """Group consecutive model segment lines into model turns."""
    turns: List[List[str]] = []
    cur: List[str] = []
    in_obs = False
    for raw in lines:
        line = raw.strip()
        if line == "<obs>":
            in_obs = True
            if cur:
                turns.append(cur)
                cur = []
            continue
        if line == "</obs>":
            in_obs = False
            continue
        if in_obs:
            continue
        if line.startswith(MODEL_PREFIXES):
            cur.append(line)
            if line == "<eot>":
                turns.append(cur)
                cur = []
        else:
            if cur:
                turns.append(cur)
                cur = []
    if cur:
        turns.append(cur)
    return turns


def check_file(paths: List[Path], max_errors: int = 15) -> Dict[str, Any]:
    total_records = 0
    total_chars = 0
    total_dsl_lines = 0
    invalid_dsl_count = 0
    say_after_act_count = 0
    fabricated_obs_count = 0
    res_invalid_count = 0
    forbidden_seed_count = 0
    forbidden_name_count = 0
    same_fail_count = 0

    gameplay_episodes = 0
    wood_first_episodes = 0
    gameplay_turns = 0
    no_act_turns = 0

    template_counter: Counter[str] = Counter()
    family_counter: Counter[str] = Counter()
    error_samples: List[str] = []

    def add_err(msg: str) -> None:
        if len(error_samples) < max_errors:
            error_samples.append(msg)

    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                total_records += 1
                rec = json.loads(raw_line)
                fam = str(rec.get("family") or (rec.get("task") or {}).get("family") or rec.get("src") or "unknown")
                family_counter[fam] += 1

                # Seed checks
                for cand_seed in (rec.get("seed"), (rec.get("task") or {}).get("seed")):
                    if is_forbidden_seed(cand_seed):
                        forbidden_seed_count += 1
                        add_err(f"{path.name}:{line_no} forbidden_seed={cand_seed}")

                texts = extract_texts(rec)
                masked_turns = set(rec.get("masked_turn_indices") or [])

                for text in texts:
                    total_chars += len(text)

                    # Embedded reserved seeds check in text
                    for embedded_seed in find_reserved_seeds_in_text(text):
                        forbidden_seed_count += 1
                        add_err(f"{path.name}:{line_no} forbidden_seed_in_text={embedded_seed}")

                    # Forbidden player names check (all 30 reserved names, NFKC + accent-folded, vanilla MC safe)
                    bad_names = find_reserved_player_names(text)
                    if bad_names:
                        forbidden_name_count += 1
                        add_err(f"{path.name}:{line_no} forbidden_name={bad_names[0]!r}")

                    lines = text.splitlines()
                    has_obs = any(l.strip() == "<obs>" for l in lines)

                    # 1) Check every <obs>...</obs> block
                    i = 0
                    while i < len(lines):
                        if lines[i].strip() == "<obs>":
                            j = i + 1
                            while j < len(lines) and lines[j].strip() != "</obs>":
                                j += 1
                            if j >= len(lines):
                                fabricated_obs_count += 1
                                add_err(f"{path.name}:{line_no} unclosed <obs> block")
                                break
                            obs_err = _check_obs_block(lines[i + 1 : j])
                            if obs_err:
                                fabricated_obs_count += 1
                                add_err(f"{path.name}:{line_no} {obs_err}")
                            i = j + 1
                            continue
                        i += 1

                    # 2) Check <res> invalid and DSL segments line by line
                    ctx: Dict[str, Any] = {}
                    act_res_pairs: List[Tuple[str, str]] = []
                    for idx, raw_l in enumerate(lines):
                        l = raw_l.strip()
                        if l.startswith("<res> invalid"):
                            res_invalid_count += 1
                            add_err(f"{path.name}:{line_no} res_invalid: {l[:100]}")
                        if l.startswith(("<act>", "<meta>", "<q>")):
                            total_dsl_lines += 1
                            r = parse.parse_segment(l, ctx if l.startswith("<meta>") else None)
                            if not r["ok"]:
                                invalid_dsl_count += 1
                                add_err(f"{path.name}:{line_no} invalid_dsl ({r['error']}): {l[:110]}")
                            elif l.startswith("<meta>"):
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
                            act_res_pairs.append((l, res_l))

                    # 3) Check same_fail loops
                    for k in range(1, len(act_res_pairs)):
                        prev_a, prev_r = act_res_pairs[k - 1]
                        cur_a, cur_r = act_res_pairs[k]
                        c1, c2 = _res_code(prev_r), _res_code(cur_r)
                        if prev_a == cur_a and c1 and c1 == c2 and c1 not in ("ok", "interrupted"):
                            same_fail_count += 1
                            add_err(f"{path.name}:{line_no} same_fail ({c1}): {cur_a[:90]}")

                    # 4) Turn-level checks: say-after-act, wood_first, no_act, template repeat
                    turns = _split_turns(lines)
                    first_supervised_act: Optional[str] = None
                    for ti, turn in enumerate(turns):
                        seen_act_or_q = False
                        turn_has_action = False
                        for tl in turn:
                            if tl.startswith(("<act>", "<q>")):
                                seen_act_or_q = True
                                turn_has_action = True
                                if tl.startswith("<act>") and ti not in masked_turns and first_supervised_act is None:
                                    first_supervised_act = tl
                            elif tl.startswith("<meta>"):
                                turn_has_action = True
                            elif tl.startswith(("<say>", "<say @")):
                                if seen_act_or_q:
                                    say_after_act_count += 1
                                    add_err(f"{path.name}:{line_no} say_after_act in turn {ti}: {tl[:90]}")
                                if ti not in masked_turns:
                                    template_counter[tl] += 1
                            elif tl.startswith("<think>") and ti not in masked_turns:
                                template_counter[tl] += 1
                        if has_obs and ti not in masked_turns:
                            gameplay_turns += 1
                            if not turn_has_action:
                                no_act_turns += 1

                    if has_obs:
                        gameplay_episodes += 1
                        if first_supervised_act and WOOD_FIRST_RE.match(first_supervised_act):
                            wood_first_episodes += 1

    invalid_rate_pct = round(100.0 * invalid_dsl_count / max(1, total_dsl_lines), 4)
    wood_first_pct = round(100.0 * wood_first_episodes / max(1, gameplay_episodes), 2)
    no_act_pct = round(100.0 * no_act_turns / max(1, gameplay_turns), 2)
    top_repeats = template_counter.most_common(5)
    max_template_repeat = top_repeats[0][1] if top_repeats else 0

    hard_failures = []
    if invalid_dsl_count > 0:
        hard_failures.append(f"invalid_dsl_count={invalid_dsl_count}")
    if say_after_act_count > 0:
        hard_failures.append(f"say_after_act_count={say_after_act_count}")
    if fabricated_obs_count > 0:
        hard_failures.append(f"fabricated_obs_count={fabricated_obs_count}")
    if res_invalid_count > 0:
        hard_failures.append(f"res_invalid_count={res_invalid_count}")
    if forbidden_seed_count > 0:
        hard_failures.append(f"forbidden_seed_count={forbidden_seed_count}")
    if forbidden_name_count > 0:
        hard_failures.append(f"forbidden_name_count={forbidden_name_count}")
    if same_fail_count > 0:
        hard_failures.append(f"same_fail_count={same_fail_count}")

    return {
        "passed": len(hard_failures) == 0,
        "hard_failures": hard_failures,
        "files": [str(p) for p in paths],
        "total_records": total_records,
        "total_dsl_lines": total_dsl_lines,
        "invalid_dsl_count": invalid_dsl_count,
        "invalid_rate_pct": invalid_rate_pct,
        "say_after_act_count": say_after_act_count,
        "fabricated_obs_count": fabricated_obs_count,
        "res_invalid_count": res_invalid_count,
        "forbidden_seed_count": forbidden_seed_count,
        "forbidden_name_count": forbidden_name_count,
        "same_fail_count": same_fail_count,
        "gameplay_episodes": gameplay_episodes,
        "wood_first_pct": wood_first_pct,
        "gameplay_turns": gameplay_turns,
        "no_act_pct": no_act_pct,
        "max_template_repeat": max_template_repeat,
        "top_repeated_lines": [{"line": k, "count": v} for k, v in top_repeats],
        "approx_tokens_3_6": int(total_chars / 3.6),
        "approx_tokens_4_0": total_chars // 4,
        "families": dict(family_counter.most_common()),
        "error_samples": error_samples,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="M2X Genesis v5 Hard Verification Gate")
    ap.add_argument("--input", nargs="+", required=True, type=Path, help="One or more JSONL files to verify")
    ap.add_argument("--max-no-act-pct", type=float, default=None, help="Optional hard cap on no_act_pct")
    ap.add_argument("--max-wood-first-pct", type=float, default=None, help="Optional hard cap on wood_first_pct")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON report")
    args = ap.parse_args()

    rep = check_file(args.input)
    if args.max_no_act_pct is not None and rep["no_act_pct"] > args.max_no_act_pct:
        rep["passed"] = False
        rep["hard_failures"].append(f"no_act_pct={rep['no_act_pct']}>{args.max_no_act_pct}")
    if args.max_wood_first_pct is not None and rep["wood_first_pct"] > args.max_wood_first_pct:
        rep["passed"] = False
        rep["hard_failures"].append(f"wood_first_pct={rep['wood_first_pct']}>{args.max_wood_first_pct}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if not rep["passed"]:
        print(f"\n[V5 GATE FAILED] {rep['hard_failures']}", file=sys.stderr)
        sys.exit(1)
    print("\n[V5 GATE PASSED] 0 invalid DSL, 0 say-after-act, 0 fabricated obs, 0 bench leaks, 0 same_fail!")


if __name__ == "__main__":
    main()
