"""Smoke test of the multi-player session generator (datagen/sessions.py).

    sim/.venv/Scripts/python datagen/test_sessions.py          # ~5-10 s
"""
import os
import random
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gen import BENCH_NAMES, BENCH_SEEDS  # noqa: E402
from sessions import run_one, session_sample  # noqa: E402

N = 16


def main():
    rng = random.Random(42)
    tasks = []
    for i in range(N):
        # ensure we cover 0, 1, 2, 3 players deterministically
        np = [0, 1, 2, 3][i % 4]
        t = session_sample(rng, 650000 + i, hours=1.5, n_players=np)
        tasks.append(t)
    assert not any(t["seed"] in BENCH_SEEDS for t in tasks)
    assert not any(set(t["players"]) & BENCH_NAMES for t in tasks)

    crashes, invalid, fmt_err, broken = 0, 0, 0, 0
    orders_done, orders_tot, proact, silences = 0, 0, 0, 0
    with Pool(max(1, min(N, (os.cpu_count() or 2)))) as pool:
        for r, data in pool.imap(run_one, [(t, True) for t in tasks]):
            if "crash" in r:
                crashes += 1
                print(f"CRASH seed {r['seed']}: {r['crash']}")
                continue
            invalid += r["invalid"]
            fmt_err += r["format_err"]
            broken += int(r["broken"])
            orders_done += r["orders_done"]
            orders_tot += r["orders_total"]
            proact += r["proactive_says"]
            silences += r["silences"]
            # verify output schema expected by SFT / wake-head builders
            assert data["family"] == "session"
            assert "task" in data and "ok" in data
            assert isinstance(data["windows"], list) and len(data["windows"]) >= 1
            assert isinstance(data["turns"], list) and len(data["turns"]) >= 1
            assert isinstance(data["labels"], list)

    print(
        f"sessions {N}: crashes={crashes}, broken={broken}, invalid={invalid}, fmt_err={fmt_err}, "
        f"orders={orders_done}/{orders_tot}, proact={proact}, silences={silences}"
    )
    assert crashes == 0, "crashes in sessions"
    assert invalid == 0, "invalid DSL lines in sessions"
    assert fmt_err == 0, "format errors in sessions"
    assert broken == 0, "broken sessions"
    assert orders_done > 0, "no player orders completed"
    assert proact > 0, "no proactive messages emitted"
    assert silences > 0, "no silence labels recorded"
    print("OK")


if __name__ == "__main__":
    main()
