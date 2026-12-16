"""M2X GENESIS — Multi-Frontier Teacher Orchestrator (Codex + Claude Code + Command Code).

Coordinates 3 Frontier LLM teachers in parallel on non-overlapping shards of
`data/genesis_v2/genesis_v2_frontier_prompts.jsonl`:
  1. GPT 6.2 Sol (medium)    via `codex exec -m gpt-6.2-sol -c model_reasoning_effort=medium`
  2. Claude Sonnet 5.5 (med) via `claude -p --model sonnet --effort medium`
  3. DeepSeek V4.1 Flash     via `commandcode -p -m deepseek/deepseek-v4.1-flash --skip-onboarding --no-session`

Each teacher processes compact batches of 5 prompts, outputs strict JSON objects
`{prompt_id, best, subopt, trap}`, and EVERY resulting response is verified in the
Rust simulator via `frontier_teacher_bridge.py` before entering `data/genesis_v2/`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "genesis_v2"
PROMPTS_FILE = DATA_DIR / "genesis_v2_frontier_prompts.jsonl"

SYSTEM_BRIEF = """Tu es un professeur expert Minecraft 1.21 / M2X DSL++.
Pour chaque scenario fourni, produis EXACTEMENT un objet JSON dans un tableau JSON valide (sans markdown inutile autour, ou dans un bloc ```json ... ```).
Chaque objet doit avoir les cles exactes:
  - "prompt_id": string (exactement celui du scenario)
  - "best": string (reponse optimale M2X: optionnel <think> court + <act> DSL valide ou <say> FR naturel + <eot>)
  - "subopt": string (reponse valide mais moins efficace + <eot>)
  - "trap": string (erreur plausible: ressource inventee, action impossible, ou rupture de contrainte + <eot>)

Regles DSL++ M2X strictes:
  - Verbes valides: mine, craft, smelt, place, eat, equip, attack, flee, move, follow, goto, explore, store, take, give, sleep, use, wait, scan
  - Format: <act> craft iron_pickaxe expect: have(iron_pickaxe)>=+1 in 15s
  - Sequences: <act> seq[craft oak_planks n=8; craft crafting_table; place crafting_table] expect: ...
  - Si la demande est ambigue/contradictoire/protegee par un engagement M4, repondre en francais naturel dans <say> (sans <act> destructeur) + <eot>.
  - Ne jamais inventer d'objet absent de l'inventaire dans "best".
"""


def _extract_json_list(raw: str) -> List[Dict[str, Any]]:
    raw = raw.strip()
    if not raw:
        return []
    # Strip markdown code fences if present
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", raw)
    candidates = fenced + [raw]
    for cand in candidates:
        cand = cand.strip()
        # Try direct parse
        try:
            obj = json.loads(cand)
            if isinstance(obj, list):
                return [x for x in obj if isinstance(x, dict)]
            if isinstance(obj, dict):
                return [obj]
        except Exception:
            pass
        # Try extracting outermost [...]
        s = cand.find("[")
        e = cand.rfind("]")
        if s != -1 and e > s:
            try:
                obj = json.loads(cand[s : e + 1])
                if isinstance(obj, list):
                    return [x for x in obj if isinstance(x, dict)]
            except Exception:
                pass
    # Fallback: parse line-by-line JSON objects
    out: List[Dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    out.append(obj)
            except Exception:
                pass
    return out


def _build_batch_prompt(batch: List[Dict[str, Any]]) -> str:
    items = []
    for r in batch:
        items.append({
            "prompt_id": r["prompt_id"],
            "family": r["family"],
            "prompt": r["prompt"],
        })
    return (
        SYSTEM_BRIEF
        + "\nVoici le lot de scenarios (reponds uniquement par un tableau JSON de meme longueur):\n"
        + json.dumps(items, ensure_ascii=False, indent=2)
    )


def _run_codex(prompt_text: str, timeout_s: int = 240) -> Tuple[int, str, str]:
    exe = shutil.which("codex.cmd") or shutil.which("codex") or "codex"
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as out_f:
        out_path = Path(out_f.name)
    try:
        cmd = [
            exe,
            "exec",
            "-m", "gpt-6.2-sol",
            "-c", "model_reasoning_effort=medium",
            "-s", "read-only",
            "-o", str(out_path),
            "-",
        ]
        proc = subprocess.run(
            cmd,
            input=prompt_text,
            text=True,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            cwd=str(ROOT),
        )
        content = out_path.read_text(encoding="utf-8", errors="replace") if out_path.exists() else ""
        if not content.strip():
            content = proc.stdout
        return proc.returncode, content, proc.stderr[-500:]
    finally:
        out_path.unlink(missing_ok=True)


def _run_claude(prompt_text: str, timeout_s: int = 240) -> Tuple[int, str, str]:
    exe = shutil.which("claude") or "claude"
    cmd = [
        exe,
        "-p",
        "--model", "sonnet",
        "--effort", "medium",
        "--output-format", "text",
        "--restricted",
    ]
    proc = subprocess.run(
        cmd,
        input=prompt_text,
        text=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
        cwd=str(ROOT),
    )
    return proc.returncode, proc.stdout, proc.stderr[-500:]


def _run_commandcode(prompt_text: str, timeout_s: int = 240) -> Tuple[int, str, str]:
    exe = shutil.which("commandcode.cmd") or shutil.which("commandcode") or "commandcode"
    cmd = [
        exe,
        "-p",
        "-m", "deepseek/deepseek-v4.1-flash",
        "--skip-onboarding",
        "--no-session",
        "--max-turns", "1",
        "--output-format", "text",
    ]
    proc = subprocess.run(
        cmd,
        input=prompt_text,
        text=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
        cwd=str(ROOT),
    )
    return proc.returncode, proc.stdout, proc.stderr[-500:]


def run_teacher_shard(
    teacher_name: str,
    shard: List[Dict[str, Any]],
    out_path: Path,
    batch_size: int = 5,
) -> Dict[str, Any]:
    runner = {
        "codex_gpt62sol": _run_codex,
        "claude_sonnet55": _run_claude,
        "deepseek_v41flash": _run_commandcode,
    }[teacher_name]

    t0 = time.perf_counter()
    by_id = {r["prompt_id"]: r for r in shard}
    written = 0
    errors: List[str] = []

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fo:
        for i in range(0, len(shard), batch_size):
            batch = shard[i : i + batch_size]
            prompt_text = _build_batch_prompt(batch)
            try:
                rc, stdout, stderr = runner(prompt_text)
                parsed = _extract_json_list(stdout)
                if not parsed:
                    errors.append(f"batch_{i}: rc={rc} empty_parse stderr={stderr[:160]}")
                    continue
                for item in parsed:
                    pid = str(item.get("prompt_id", ""))
                    src = by_id.get(pid)
                    if not src:
                        continue
                    best = str(item.get("best", "")).strip()
                    if not best:
                        continue
                    rec = {
                        "prompt_id": pid,
                        "teacher": teacher_name,
                        "family": src["family"],
                        "seed": src["seed"],
                        "prompt": src["prompt"],
                        "best": best,
                        "subopt": str(item.get("subopt", "")).strip(),
                        "trap": str(item.get("trap", "")).strip(),
                    }
                    fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fo.flush()
                    written += 1
                print(f"[{teacher_name}] batch {i//batch_size + 1}/{(len(shard)+batch_size-1)//batch_size} -> +{len(parsed)} parsed (total={written})", flush=True)
            except Exception as exc:
                errors.append(f"batch_{i}: {type(exc).__name__}: {exc}")
                print(f"[{teacher_name}] batch {i//batch_size + 1} ERROR: {exc}", flush=True)

    return {
        "teacher": teacher_name,
        "assigned": len(shard),
        "written": written,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "errors": errors[:5],
        "out_path": str(out_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Orchestrate 3 Frontier Teachers in parallel")
    ap.add_argument("--prompts", type=Path, default=PROMPTS_FILE)
    ap.add_argument("--limit", type=int, default=60, help="Total prompts across 3 teachers (default 60 = 20 each)")
    ap.add_argument("--batch-size", type=int, default=5)
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.prompts.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = rows[: args.limit]
    n = len(rows)
    s1 = rows[0 : n // 3]
    s2 = rows[n // 3 : 2 * n // 3]
    s3 = rows[2 * n // 3 :]

    jobs = [
        ("codex_gpt62sol", s1, DATA_DIR / "frontier_raw_codex_gpt62sol.jsonl"),
        ("claude_sonnet55", s2, DATA_DIR / "frontier_raw_claude_sonnet55.jsonl"),
        ("deepseek_v41flash", s3, DATA_DIR / "frontier_raw_deepseek_v41flash.jsonl"),
    ]

    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(run_teacher_shard, name, sh, out_p, args.batch_size) for name, sh, out_p in jobs]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    # Combine raw outputs into one file for Rust simulator verification
    combined_raw = DATA_DIR / "frontier_raw_all_teachers.jsonl"
    total_raw = 0
    with combined_raw.open("w", encoding="utf-8") as fc:
        for _, _, p in jobs:
            if p.exists():
                for line in p.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        fc.write(line + "\n")
                        total_raw += 1

    summary = {
        "total_prompts": n,
        "total_raw_generated": total_raw,
        "teachers": results,
        "combined_raw": str(combined_raw),
    }
    (DATA_DIR / "frontier_orchestration_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
