"""Play a trained PPO policy (rl/ppo.py) in the real Minecraft server through the executor (bot Maax).

Safe while training runs: it loads a copy of the checkpoint and only reads rl/env.py.

    # server first: cd server && java -Xmx2G -jar server.jar nogui
    sft/.venv/Scripts/python rl/play_real.py --tag run1 [--ckpt ckpt.pt] [--steps 300] [--greedy] [--fresh]

- same observation (rl/env.py VecEnv._featurize) and action menu as in the simulator;
- bossbar = step, last achievement, score; action bar = action + result (for filming);
- log: rl/runs/<tag>/real_<time>.jsonl (one line per step) + summary on stdout.
"""
import argparse, json, os, shutil, sys, time, types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "executor"))
sys.path.insert(0, os.path.join(ROOT, "bench"))
import env as E  # noqa: E402
from client import Real  # noqa: E402
from viewer import View  # noqa: E402


def load_policy(path):
    import torch
    from ppo import make_policy
    tmp = path + ".play_copy"
    for _ in range(5):  # the trainer may be writing it: copy, then load the copy
        try:
            shutil.copyfile(path, tmp)
            s = torch.load(tmp, map_location="cpu")
            break
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(1.0)
    else:
        raise SystemExit(f"cannot load {path}: {err}")
    os.remove(tmp)
    pol = make_policy(E.OBS_DIM, E.N_ACTIONS)
    pol.load_state_dict(s["pol"])
    pol.eval()
    return pol, s.get("steps", 0)


def main():
    import torch
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run1")
    ap.add_argument("--ckpt", default="ckpt.pt", help="file in rl/runs/<tag>/ (ckpt.pt = latest)")
    ap.add_argument("--steps", type=int, default=300, help="max actions (training episodes: 300)")
    ap.add_argument("--max-days", type=float, default=3.0)
    ap.add_argument("--greedy", action="store_true", help="most likely action (default: sample, as in training)")
    ap.add_argument("--fresh", action="store_true", help="empty inventory, full health/food before starting")
    ap.add_argument("--spot", default="", help="X,Z: put the bot on the ground there first (/spreadplayers)")
    ap.add_argument("--port", type=int, default=25570)
    ap.add_argument("--keep-going", action="store_true", help="do not stop at the first death")
    args = ap.parse_args()

    run = os.path.join(HERE, "runs", args.tag)
    pol, trained = load_policy(os.path.join(run, args.ckpt))
    print(f"policy {args.tag}/{args.ckpt} at {trained / 1e6:.2f}M steps")

    w = Real(port=args.port, log=sys.stderr)
    view = View(echo=False, quiet=True)
    view.live_start(w)
    if args.fresh:
        w.reset()
    if args.spot:
        x, z = map(int, args.spot.split(","))
        if not w.surface([(x, z)]):
            print("warning: could not place the bot at", args.spot)

    st = w.state()
    ns = types.SimpleNamespace(_states=[st], _texts=[w.obs()], t0=[st["t"]], max_ticks=int(args.max_days * 24000),
                               last_status=["ok"], last_action=[-1])
    deaths0 = st["stats"].get("deaths", 0)
    got, score = [], 0.0
    names = [a[0] for a in E.ACTIONS]
    logf = open(os.path.join(run, f"real_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"), "w", encoding="utf-8")
    view.boss(f"RL {trained / 1e6:.1f}M pas · départ", "white")

    for step in range(args.steps):
        obs = torch.tensor(E.VecEnv._featurize(ns, 0)).unsqueeze(0)
        with torch.no_grad():
            logits, v = pol(obs)
        a = int(logits.argmax(-1)) if args.greedy else int(torch.distributions.Categorical(logits=logits).sample())
        spec = E.ACTIONS[a][1]
        dsl = spec(ns._states[0], ns._texts[0]) if callable(spec) else spec
        t0 = time.time()
        if dsl is None:
            status, res = "noop", "noop"
        else:
            view.bar_text(f"{step + 1}: {names[a]} …", "aqua")
            try:
                lines = w.do("<act> " + dsl + E.EXP)
                out = w.last or {}
                status = out.get("status", "ok")
                res = next((l for l in lines if l.startswith("<res")), "\n".join(lines))[:200]
            except RuntimeError as e:
                status, res = "invalid", f"error {e}"
        st = w.state()
        ns._states[0], ns._texts[0] = st, w.obs()
        ns.last_action[0] = a
        ns.last_status[0] = status if status in E.STATUSES else "failed"
        h = E.item_counts(st["inv"])
        new = []
        for name, r, test in E.ACH:
            if name not in got and test(h):
                got.append(name)
                new.append(name)
                score += r
        died = st["stats"].get("deaths", 0) > deaths0
        ok = status == "ok"
        view.bar_text(f"{step + 1}: {names[a]} → {res.replace('<res> ', '')}", "green" if ok else "red")
        if new:
            view.tell("★ " + ", ".join(new), "gold", bold=True)
        view.boss(f"RL {trained / 1e6:.1f}M · action {step + 1} · score {score:.0f} · {got[-1] if got else '-'}",
                  "red" if died else "green" if new else "blue")
        rec = dict(step=step + 1, action=names[a], dsl=dsl, status=status, res=res, new=new, v=round(float(v), 2),
                   sec=round(time.time() - t0, 1), hp=st["hp"], food=st["food"], pos=st["pos"])
        logf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        logf.flush()
        print(f"{step + 1:3d} {names[a]:<18} {status:<8} {res[:90]}" + (f"  ★ {', '.join(new)}" if new else ""), flush=True)
        if died:
            print("died")
            view.tell("✘ mort", "red", bold=True)
            if not args.keep_going:
                break
            deaths0 = st["stats"].get("deaths", 0)
        if st["t"] - ns.t0[0] >= ns.max_ticks:
            break

    print(f"\nscore {score:.0f} · achievements: {', '.join(got)}")
    logf.close()
    w.close()


if __name__ == "__main__":
    main()
