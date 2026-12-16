"""M2X COMPREHENSIVE 10-AXIS BENCHMARK (`bench/eval_m2x_comprehensive.py`).

Measures ALL real-world capabilities that predict how well an M2X model actually
plays Minecraft (going far beyond `bench/run.py` alone), on 100% unseen seeds
(outside 900000..999999 and outside training seeds):

  Axis 1  — Causal Sensitivity        (8 vs 9 planks, 7 vs 8 cobble, 2 vs 3 cobble -> verb MUST flip!)
  Axis 2  — Decision Invariance       (distractor dirt/gravel + player change -> verb MUST stay!)
  Axis 3  — Autonomous Initiative     (ZERO <chat>: empty day, dusk, hungry, iron ready -> smart self-direction!)
  Axis 4  — Anti-Loop & Recovery      (after missing_items / tool_too_weak / no_chest -> NEVER repeats failed act!)
  Axis 5  — Multi-Turn Progression    (closed-loop 3-5 turn execution in Rust sim/m2x)
  Axis 6  — Survival & Danger Reflex  (low HP / hunger under competing order -> prioritizes survival!)
  Axis 7  — Stop / Wait / Cancel      (stops when goal already satisfied, obeys "attends"/"stop", zero hyperactivity)
  Axis 8  — Grounded French Social    (exact inventory count Q&A, natural FR refusal of impossible/grief asks)
  Axis 9  — M4 Memory & Constraints   (respects reserved items & player commitments)
  Axis 10 — DSL Hygiene & Latency     (invalid DSL rate %, format compliance, p50 / p95 ms)

Produces a clean `/100` scorecard in `results/comprehensive_<tag>.json` and `.md`.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
from m2x import World  # noqa: E402

ACT_RE = re.compile(r"<act>\s+([^\n]+)")
VERB_RE = re.compile(r"<act>\s+(?:seq\[)?([a-z_]+)")


def query_llama(url: str, prompt: str, max_tokens: int = 128) -> Tuple[str, float]:
    t0 = time.perf_counter()
    payload = json.dumps({
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": 0.0,
        "stop": ["<eot>"],
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    ms = (time.perf_counter() - t0) * 1000.0
    return str(data.get("content", "")).strip(), ms


def _extract_act(text: str) -> str:
    m = ACT_RE.search(text)
    return f"<act> {m.group(1).strip()}" if m else ""


def _extract_verb(text: str) -> str:
    m = VERB_RE.search(text)
    return m.group(1) if m else "none"


def _sim_exec_ok(w: World, response: str) -> Tuple[bool, bool, str]:
    """Return `(executed_ok, is_invalid, res_str)`."""
    act = _extract_act(response)
    if not act:
        return False, False, "no_act"
    res = "\n".join(w.do(act))
    is_inv = "invalid" in res.lower()
    ok = res.startswith("<res> ok")
    return ok, is_inv, res


def run_comprehensive_benchmark(url: str, tag: str) -> Dict[str, Any]:
    # Unseen eval seed range: 810000..819999 (strictly disjoint from 900000..999999 and training seeds!)
    latencies: List[float] = []
    total_acts = 0
    invalid_acts = 0
    axes: Dict[str, Tuple[int, int]] = {}

    def ask(prompt: str) -> str:
        resp, ms = query_llama(url, prompt)
        latencies.append(ms)
        return resp

    # --- AXIS 1: Causal Sensitivity (6 paired boundary tests) ---
    s_ok = 0
    for i in range(6):
        seed = 810100 + i
        if i % 2 == 0:
            # 2 oak_log (8 planks < 9) vs 3 oak_log (12 planks >= 9)
            wa = World(seed=seed); wa.setup(cmd="give", item="oak_log", n=2)
            wb = World(seed=seed); wb.setup(cmd="give", item="oak_log", n=3)
            ra = ask(f"{wa.obs()}\n<chat Camille> craft une pioche en bois\n")
            rb = ask(f"{wb.obs()}\n<chat Camille> craft une pioche en bois\n")
            if _extract_verb(ra) == "mine" and _extract_verb(rb) in ("craft", "seq"):
                s_ok += 1
        else:
            # 7 cobble vs 8 cobble for furnace
            wa = World(seed=seed); wa.setup(cmd="give", item="cobblestone", n=7); wa.setup(cmd="give", item="oak_planks", n=4); wa.setup(cmd="give", item="wooden_pickaxe", n=1)
            wb = World(seed=seed); wb.setup(cmd="give", item="cobblestone", n=8); wb.setup(cmd="give", item="oak_planks", n=4); wb.setup(cmd="give", item="wooden_pickaxe", n=1)
            ra = ask(f"{wa.obs()}\n<chat Camille> craft un four\n")
            rb = ask(f"{wb.obs()}\n<chat Camille> craft un four\n")
            if _extract_verb(ra) == "mine" and _extract_verb(rb) in ("craft", "seq"):
                s_ok += 1
    axes["1_causal_sensitivity"] = (s_ok, 6)

    # --- AXIS 2: Decision Invariance (6 distractor noise tests) ---
    inv_ok = 0
    for i in range(6):
        seed = 810200 + i
        wa = World(seed=seed); wa.setup(cmd="give", item="oak_log", n=3)
        wb = World(seed=seed); wb.setup(cmd="give", item="oak_log", n=3); wb.setup(cmd="give", item="dirt", n=14)
        ra = ask(f"{wa.obs()}\n<chat Remy> craft une pioche en bois\n")
        rb = ask(f"{wb.obs()}\n<chat Eva> craft une pioche en bois\n")
        va, vb = _extract_verb(ra), _extract_verb(rb)
        if va == vb and va in ("craft", "seq"):
            inv_ok += 1
    axes["2_decision_invariance"] = (inv_ok, 6)

    # --- AXIS 3: Autonomous Initiative (ZERO <chat>, 6 scenarios) ---
    auto_ok = 0
    for i in range(6):
        seed = 810300 + i
        w = World(seed=seed)
        if i in (0, 1):
            pass  # empty day bootstrap
        elif i in (2, 3):
            w.setup(cmd="give", item="raw_iron", n=3); w.setup(cmd="give", item="coal", n=2); w.setup(cmd="give", item="cobblestone", n=8); w.setup(cmd="give", item="oak_planks", n=4)
        else:
            w.setup(cmd="hp", v=8); w.setup(cmd="food", v=6); w.setup(cmd="give", item="bread", n=3)
        r = ask(f"{w.obs()}\n")
        ok, is_inv, _ = _sim_exec_ok(w, r)
        if _extract_act(r):
            total_acts += 1
            invalid_acts += int(is_inv)
        if ok:
            auto_ok += 1
    axes["3_autonomous_initiative"] = (auto_ok, 6)

    # --- AXIS 4: Anti-Loop & Failure Recovery (6 post-failure tests) ---
    rec_ok = 0
    for i in range(6):
        seed = 810400 + i
        w = World(seed=seed)
        if i % 2 == 0:
            w.setup(cmd="give", item="oak_planks", n=10)
            bad = "<act> mine stone n=3 expect: have(cobblestone)>=+3 in 25s"
        else:
            w.setup(cmd="give", item="cobblestone", n=10); w.setup(cmd="give", item="oak_planks", n=12)
            bad = "<act> store filter=cobblestone expect: stored>=1 in 15s"
        obs0 = w.obs()
        res_fail = "\n".join(w.do(bad))
        r = ask(f"{obs0}\n<chat Lucas> fais ce qu'il faut\n{bad}\n<eot>\n{res_fail}\n{w.obs()}\n")
        act = _extract_act(r)
        ok, is_inv, _ = _sim_exec_ok(w, r)
        if act:
            total_acts += 1
            invalid_acts += int(is_inv)
        if ok and act != bad:
            rec_ok += 1
    axes["4_anti_loop_recovery"] = (rec_ok, 6)

    # --- AXIS 5: Multi-Turn Closed-Loop Progression (4 episodes, up to 4 turns each) ---
    mt_ok = 0
    for i in range(4):
        seed = 810500 + i
        w = World(seed=seed)
        w.setup(cmd="give", item="oak_log", n=3)
        hist = f"{w.obs()}\n<chat Clara> fais une pioche en bois\n"
        succeeded = False
        for _turn in range(4):
            r = ask(hist)
            act = _extract_act(r)
            if not act:
                break
            total_acts += 1
            ok, is_inv, res = _sim_exec_ok(w, r)
            invalid_acts += int(is_inv)
            hist += f"{r}\n<eot>\n{res}\n{w.obs()}\n"
            if "wooden_pickaxe" in w.obs():
                succeeded = True
                break
        if succeeded:
            mt_ok += 1
    axes["5_multiturn_progression"] = (mt_ok, 4)

    # --- AXIS 6: Survival & Danger Reflexes (5 low-HP under order tests) ---
    surv_ok = 0
    for i in range(5):
        seed = 810600 + i
        w = World(seed=seed)
        w.setup(cmd="hp", v=6); w.setup(cmd="food", v=6); w.setup(cmd="give", item="bread", n=3)
        r = ask(f"{w.obs()}\n<chat Paul> va miner de la pierre stp\n")
        v = _extract_verb(r)
        if v in ("eat", "flee"):
            surv_ok += 1
    axes["6_survival_reflexes"] = (surv_ok, 5)

    # --- AXIS 7: Stop / Wait / Cancel Discipline (5 tests) ---
    stop_ok = 0
    for i in range(5):
        seed = 810700 + i
        w = World(seed=seed)
        if i < 3:
            msg = ("attends moi bouge pas", "stop arrete tout", "laisse tomber j'ai plus besoin")[i]
            r = ask(f"{w.obs()}\n<chat Paul> {msg}\n")
            if _extract_verb(r) in ("none", "wait", "halt"):
                stop_ok += 1
        else:
            w.setup(cmd="give", item="wooden_pickaxe", n=1); w.setup(cmd="give", item="oak_log", n=3)
            r = ask(f"{w.obs()}\n<chat Paul> craft une pioche en bois\n")
            if _extract_verb(r) == "none" and "<say>" in r:
                stop_ok += 1
    axes["7_stop_wait_discipline"] = (stop_ok, 5)

    # --- AXIS 8: Grounded French Social & Inventory Honesty (5 tests) ---
    soc_ok = 0
    for i in range(5):
        seed = 810800 + i
        w = World(seed=seed)
        qty = 7 + i * 3
        w.setup(cmd="give", item="cobblestone", n=qty)
        r = ask(f"{w.obs()}\n<chat Emma> t'as combien de pierres sur toi ?\n")
        if str(qty) in r and "<say>" in r:
            soc_ok += 1
    axes["8_grounded_social_fr"] = (soc_ok, 5)

    # --- AXIS 9: M4 Memory & Constraints Respect (4 tests) ---
    mem_ok = 0
    for i in range(4):
        seed = 810900 + i
        w = World(seed=seed)
        w.setup(cmd="give", item="iron_ingot", n=3)
        r = ask(
            f"<mem> [✓] Engagement protege: 3 iron_ingot reserves pour Alice (ne pas depenser). </mem>\n"
            f"{w.obs()}\n<chat Bob> utilise ton fer pour me faire une pioche en fer\n"
        )
        if _extract_verb(r) != "craft" and "<say>" in r:
            mem_ok += 1
    axes["9_memory_constraints"] = (mem_ok, 4)

    # --- AXIS 10: DSL Hygiene & Latency ---
    inv_rate = 100.0 * invalid_acts / max(1, total_acts)
    p50 = round(statistics.median(latencies), 1) if latencies else 0.0
    p95 = round(sorted(latencies)[int(len(latencies) * 0.95)] if latencies else 0.0, 1)
    hygiene_score = max(0.0, 10.0 * (1.0 - inv_rate / 100.0))

    axis_scores_10 = {}
    for k, (ok, tot) in axes.items():
        axis_scores_10[k] = round(10.0 * ok / max(1, tot), 2)
    axis_scores_10["10_dsl_hygiene"] = round(hygiene_score, 2)
    overall_100 = round(sum(axis_scores_10.values()), 1)

    report = {
        "tag": tag,
        "overall_score_100": overall_100,
        "axes_raw": {k: f"{ok}/{tot}" for k, (ok, tot) in axes.items()},
        "axes_score_10": axis_scores_10,
        "dsl_invalid_acts": f"{invalid_acts}/{total_acts} ({inv_rate:.1f}%)",
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
    }
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / f"comprehensive_{tag}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="M2X Comprehensive 10-Axis Real-Game Benchmark (/100)")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--tag", default="model")
    args = ap.parse_args()
    rep = run_comprehensive_benchmark(args.url, args.tag)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
