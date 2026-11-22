"""PPO (CleanRL style) on the M2X simulator: learn to play Minecraft from scratch, no LLM.

    sft/.venv/Scripts/python rl/ppo.py --tag run1 --envs 128 --steps 20000000

Outputs in rl/runs/<tag>/: log.jsonl (one line per update), ckpt.pt (latest), ckpt_<M>M.pt (milestones),
episodes.jsonl (best / sampled episodes with seed + action history, for replays and video).
"""
import argparse, json, os, random, sys, time
from collections import Counter, deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import env as E  # noqa: E402

# torch is imported lazily so spawned env workers (rl/vec.py) stay light.


def make_policy(obs_dim, n_act, hid=256):
    import torch.nn as nn

    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(nn.Linear(obs_dim, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh())
            self.pi = nn.Linear(hid, n_act)
            self.v = nn.Linear(hid, 1)
            nn.init.orthogonal_(self.pi.weight, 0.01)
            nn.init.zeros_(self.pi.bias)

        def forward(self, x):
            h = self.body(x)
            return self.pi(h), self.v(h).squeeze(-1)

    return Policy()


def main():
    import torch
    import torch.nn as nn
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run1")
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--rollout", type=int, default=64)
    ap.add_argument("--steps", type=float, default=2e7)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=2048)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--max-days", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--workers", type=int, default=1, help="env processes (rl/vec.py)")
    args = ap.parse_args()

    out = os.path.join(HERE, "runs", args.tag)
    os.makedirs(out, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    # env seeds well away from the frozen bench range (900000-999999)
    kw = dict(max_steps=args.max_steps, max_days=args.max_days)
    seed0 = 10_000_000 + args.seed * 1_000_000
    if args.workers > 1:
        from vec import ProcVecEnv
        env = ProcVecEnv(n=args.envs, workers=args.workers, seed=seed0, **kw)
    else:
        env = E.VecEnv(n=args.envs, seed=seed0, **kw)
    pol = make_policy(E.OBS_DIM, E.N_ACTIONS).to(dev)
    opt = torch.optim.Adam(pol.parameters(), lr=args.lr, eps=1e-5)
    done_steps, upd = 0, 0
    elapsed0 = 0.0
    ck = os.path.join(out, "ckpt.pt")
    if args.resume and os.path.exists(ck):
        s = torch.load(ck, map_location=dev)
        pol.load_state_dict(s["pol"]); opt.load_state_dict(s["opt"])
        done_steps, upd = s["steps"], s["upd"]
        elapsed0 = s.get("elapsed_min", 0.0)
        env.next_seed = s.get("next_seed", env.next_seed)
        print(f"resumed at {done_steps} steps")

    T, N = args.rollout, args.envs
    obs_b = torch.zeros(T, N, E.OBS_DIM, device=dev)
    act_b = torch.zeros(T, N, dtype=torch.long, device=dev)
    logp_b = torch.zeros(T, N, device=dev)
    rew_b = torch.zeros(T, N, device=dev)
    done_b = torch.zeros(T, N, device=dev)
    val_b = torch.zeros(T, N, device=dev)

    obs = torch.tensor(env.reset(), device=dev)
    nxt_done = torch.zeros(N, device=dev)
    recent = deque(maxlen=500)
    best_ret = -1e9
    log = open(os.path.join(out, "log.jsonl"), "a", encoding="utf-8")
    epf = open(os.path.join(out, "episodes.jsonl"), "a", encoding="utf-8")
    next_milestone = (done_steps // 1_000_000 + 1) * 1_000_000
    t_start = time.time()

    while done_steps < args.steps:
        t0 = time.time()
        for t in range(T):
            obs_b[t] = obs; done_b[t] = nxt_done
            with torch.no_grad():
                logits, v = pol(obs)
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
            act_b[t] = a; logp_b[t] = dist.log_prob(a); val_b[t] = v
            o, r, d, infos = env.step(a.cpu().numpy())
            rew_b[t] = torch.tensor(r, device=dev)
            obs = torch.tensor(o, device=dev)
            nxt_done = torch.tensor(d, dtype=torch.float32, device=dev)
            for inf in infos:
                if inf:
                    recent.append(inf)
                    keep = inf["ret"] > best_ret or random.random() < 0.002
                    if keep:
                        best_ret = max(best_ret, inf["ret"])
                        epf.write(json.dumps({"steps": done_steps, "best": inf["ret"] >= best_ret, **inf}) + "\n")
                        epf.flush()
        done_steps += T * N
        t_roll = time.time() - t0

        # GAE
        with torch.no_grad():
            _, nv = pol(obs)
            adv = torch.zeros_like(rew_b)
            last = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nd = 1.0 - (nxt_done if t == T - 1 else done_b[t + 1])
                nval = nv if t == T - 1 else val_b[t + 1]
                delta = rew_b[t] + args.gamma * nval * nd - val_b[t]
                last = delta + args.gamma * args.lam * nd * last
                adv[t] = last
            ret = adv + val_b

        b_obs, b_act, b_logp = obs_b.reshape(-1, E.OBS_DIM), act_b.reshape(-1), logp_b.reshape(-1)
        b_adv, b_ret = adv.reshape(-1), ret.reshape(-1)
        idx = np.arange(T * N)
        stats = Counter()
        for _ in range(args.epochs):
            np.random.shuffle(idx)
            for s in range(0, len(idx), args.minibatch):
                mb = idx[s:s + args.minibatch]
                logits, v = pol(b_obs[mb])
                dist = torch.distributions.Categorical(logits=logits)
                lp = dist.log_prob(b_act[mb])
                ratio = (lp - b_logp[mb]).exp()
                a_mb = b_adv[mb]
                a_mb = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)
                pg = torch.max(-a_mb * ratio, -a_mb * ratio.clamp(1 - args.clip, 1 + args.clip)).mean()
                vl = 0.5 * ((v - b_ret[mb]) ** 2).mean()
                ent = dist.entropy().mean()
                loss = pg + 0.5 * vl - args.ent * ent
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(pol.parameters(), 0.5)
                opt.step()
                stats["pg"] += pg.item(); stats["vl"] += vl.item(); stats["ent"] += ent.item(); stats["n"] += 1
        upd += 1

        # logging
        ach = Counter(a for e in recent for a in e["ach"])
        n_ep = max(1, len(recent))
        top_actions = Counter(E.ACTIONS[i][0] for i in act_b.reshape(-1).tolist()).most_common(10)
        rec = {"upd": upd, "steps": done_steps, "sps": round(T * N / (time.time() - t0)),
               "roll_s": round(t_roll, 1), "ret": round(float(np.mean([e["ret"] for e in recent])) if recent else 0, 2),
               "died": round(float(np.mean([e["died"] for e in recent])) if recent else 0, 3),
               "len": round(float(np.mean([e["len"] for e in recent])) if recent else 0, 1),
               "ent": round(stats["ent"] / stats["n"], 3), "vl": round(stats["vl"] / stats["n"], 3),
               "ach": {k: round(ach[k] / n_ep, 3) for k in E.ACH_NAMES if ach[k]},
               "top": top_actions, "n_act": T * N, "best": round(best_ret, 1), "elapsed_min": round(elapsed0 + (time.time() - t_start) / 60, 1),
               "n_ep": len(recent)}
        log.write(json.dumps(rec) + "\n"); log.flush()
        hi = [k for k in E.ACH_NAMES if ach[k] / n_ep > 0.05]
        print(f"[{done_steps/1e6:6.2f}M] ret {rec['ret']:6.2f} died {rec['died']:.2f} len {rec['len']:5.1f} "
              f"ent {rec['ent']:.2f} sps {rec['sps']} | top ach: {hi[-4:]}", flush=True)

        state = {"pol": pol.state_dict(), "opt": opt.state_dict(), "steps": done_steps, "upd": upd,
                 "next_seed": env.next_seed, "elapsed_min": rec["elapsed_min"], "args": vars(args), "obs_dim": E.OBS_DIM, "n_act": E.N_ACTIONS,
                 "actions": [a[0] for a in E.ACTIONS]}
        if upd % 10 == 0:
            torch.save(state, ck + ".tmp"); os.replace(ck + ".tmp", ck)
        if done_steps >= next_milestone:
            torch.save(state, os.path.join(out, f"ckpt_{next_milestone // 1_000_000}M.pt"))
            next_milestone += 1_000_000
    torch.save(state, ck)


if __name__ == "__main__":
    main()
