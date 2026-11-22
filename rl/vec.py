"""Multi-process wrapper: splits the worlds over W worker processes, each owning an env.VecEnv.

Same interface as env.VecEnv (reset, step, n, next_seed get/set) so ppo.py can use either.
The bottleneck of a single VecEnv is Python (JSON + featurize) on one core; W workers scale it.
"""
import multiprocessing as mp
import os

import numpy as np

SEED_STRIDE = 1_000_000_000  # each worker draws seeds from its own range


def _worker(conn, n, seed, kw):
    os.environ.setdefault("RAYON_NUM_THREADS", "2")
    import env as E
    v = E.VecEnv(n=n, seed=seed, **kw)
    while True:
        cmd, arg = conn.recv()
        if cmd == "reset":
            conn.send(v.reset())
        elif cmd == "step":
            conn.send(v.step(arg))
        elif cmd == "get_seed":
            conn.send(v.next_seed)
        elif cmd == "set_seed":
            v.next_seed = arg
            conn.send(None)
        elif cmd == "close":
            conn.close()
            return


class ProcVecEnv:
    def __init__(self, n=128, workers=8, seed=0, **kw):
        assert n % workers == 0, "envs must be a multiple of workers"
        self.n, self.w, self.per = n, workers, n // workers
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for i in range(workers):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, self.per, seed + i * SEED_STRIDE, kw), daemon=True)
            p.start()
            self.conns.append(a); self.procs.append(p)

    @property
    def next_seed(self):
        for c in self.conns:
            c.send(("get_seed", None))
        return [c.recv() for c in self.conns]

    @next_seed.setter
    def next_seed(self, seeds):
        if not isinstance(seeds, list):  # checkpoint from a single-process run: fresh disjoint ranges
            seeds = [seeds + i * SEED_STRIDE for i in range(self.w)]
        for c, s in zip(self.conns, seeds):
            c.send(("set_seed", s))
        for c in self.conns:
            c.recv()

    def reset(self):
        for c in self.conns:
            c.send(("reset", None))
        return np.concatenate([c.recv() for c in self.conns])

    def step(self, actions):
        for i, c in enumerate(self.conns):
            c.send(("step", actions[i * self.per:(i + 1) * self.per]))
        res = [c.recv() for c in self.conns]
        obs = np.concatenate([r[0] for r in res])
        rew = np.concatenate([r[1] for r in res])
        done = np.concatenate([r[2] for r in res])
        infos = [x for r in res for x in r[3]]
        return obs, rew, done, infos

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)
