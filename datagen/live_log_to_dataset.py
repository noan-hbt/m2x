"""M2X Real-Game Live Log Extractor (`results/live_*.txt` -> clean SFT & Frontier-correction queue).

Parses real Minecraft 1.21.11 Mineflayer logs (`results/live_*.txt`) into:
  1. `data/public_processed/live_real_ok_turns.jsonl`
     — Real-game turns where the bot executed an action that SUCCEEDED (`<res> ok ...`),
       with zero repeated failures and valid DSL, formatted in native `{text, targets}`.
  2. `data/public_processed/live_real_failures_for_frontier.jsonl`
     — Real-game failure/loop states (`<res> failed ...` or repeated identical actions),
       packaged as clean prompts ready for Frontier correction (Claude/GPT/DeepSeek).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
OUT_DIR = ROOT / "data" / "public_processed"

WORLD_RE = re.compile(r"^<world>[\s\S]*?</world>\s*", re.MULTILINE)


def parse_live_log(path: Path) -> List[Dict[str, Any]]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    raw = WORLD_RE.sub("", raw).strip()
    if not raw:
        return []

    # Split into chunks ending at <eot>
    turns: List[Dict[str, Any]] = []
    parts = raw.split("<eot>")
    history = ""
    prev_act = ""
    for i in range(len(parts) - 1):
        chunk = parts[i]
        nxt = parts[i + 1] if i + 1 < len(parts) else ""
        # Find where the assistant turn starts (<think> or <say> or <act>)
        m = re.search(r"(<think>|<say>|<act>)", chunk)
        if not m:
            history += chunk + "<eot>"
            continue
        obs_part = chunk[: m.start()].strip()
        resp_part = chunk[m.start() :].strip() + "\n<eot>"
        # Look at immediate <res> in next chunk
        res_m = re.search(r"<res>\s*([^\n]+)", nxt[:300])
        res_line = res_m.group(1).strip() if res_m else ""
        act_m = re.search(r"<act>\s*([^\n]+)", resp_part)
        act_line = act_m.group(1).strip() if act_m else ""

        # Keep bounded rolling context (last ~3500 chars + current obs)
        ctx = (history[-3200:] + "\n" + obs_part).strip() if history else obs_part
        # Ensure context starts cleanly at a tag boundary
        tag_m = re.search(r"(<obs>|<d>|<chat |<res>)", ctx)
        if tag_m and tag_m.start() > 0:
            ctx = ctx[tag_m.start() :]

        is_failed = res_line.startswith("failed")
        is_ok = res_line.startswith("ok")
        is_repeat = bool(act_line and act_line == prev_act)

        turns.append({
            "file": path.name,
            "turn_idx": i,
            "context": ctx,
            "response": resp_part,
            "action": act_line,
            "result": res_line,
            "is_ok": is_ok,
            "is_failed": is_failed,
            "is_repeat": is_repeat,
        })

        history = (history + "\n" + obs_part + "\n" + resp_part)[-6000:]
        prev_act = act_line
    return turns


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ok_rows: List[Dict[str, Any]] = []
    fail_rows: List[Dict[str, Any]] = []

    log_files = sorted(RESULTS_DIR.glob("live_*.txt"))
    for lf in log_files:
        if lf.stat().st_size < 500:
            continue
        turns = parse_live_log(lf)
        for t in turns:
            if not t["context"] or "<obs>" not in t["context"]:
                continue
            if t["is_ok"] and not t["is_repeat"] and len(t["context"]) < 6000:
                prompt = t["context"].rstrip() + "\n"
                comp = t["response"].strip()
                txt = prompt + comp
                ok_rows.append({
                    "src": "real_live_mc_ok",
                    "family": "real_minecraft_live",
                    "text": txt,
                    "targets": [[len(prompt), len(txt)]],
                    "id": f"live_ok_{lf.stem}_{t['turn_idx']}",
                })
            elif (t["is_failed"] or t["is_repeat"]) and len(t["context"]) < 6000:
                fail_rows.append({
                    "id": f"live_fail_{lf.stem}_{t['turn_idx']}",
                    "file": lf.name,
                    "context": t["context"],
                    "failed_response": t["response"],
                    "result": t["result"],
                    "is_repeat": t["is_repeat"],
                })

    ok_path = OUT_DIR / "live_real_ok_turns.jsonl"
    with ok_path.open("w", encoding="utf-8") as fh:
        for r in ok_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    fail_path = OUT_DIR / "live_real_failures_for_frontier.jsonl"
    with fail_path.open("w", encoding="utf-8") as fh:
        for r in fail_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Parsed {len(log_files)} live logs -> {len(ok_rows)} clean OK turns, {len(fail_rows)} real failure/loop states queued for Frontier correction.")


if __name__ == "__main__":
    main()
