r"""
Train a PPO agent to play a ViZDoom scenario.

Collects rollouts from N parallel Doom instances, updates the policy with PPO, and logs
the running episode return so you can watch it learn. Saves periodic checkpoints, the
final model, a reward curve (PNG), and the raw log (CSV).

  python train.py                         # defend_the_center, ~2M steps
  python train.py --scenario deadly_corridor --steps 4000000
"""
import os
import csv
import time
import argparse

import numpy as np
import torch

from doom_env import VecDoom, STACK
from ppo import PPO


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="defend_the_center")
    p.add_argument("--steps", type=int, default=2_000_000)   # total env steps
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--rollout", type=int, default=128)       # steps per env per update
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--out", default="runs")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = os.path.join(args.out, args.scenario)
    os.makedirs(run_dir, exist_ok=True)

    vec = VecDoom(args.num_envs, args.scenario, seed=args.seed)
    agent = PPO(STACK, vec.num_actions, device, lr=args.lr)

    N, T = args.num_envs, args.rollout
    obs = vec.reset()                                        # (N, STACK, 84, 84)
    updates = args.steps // (N * T)
    ep_returns, log_rows = [], []
    t0 = time.time()

    print(f"device={device}  scenario={args.scenario}  actions={vec.num_actions}  "
          f"envs={N}  rollout={T}  updates={updates}")

    for u in range(1, updates + 1):
        # ---- collect a rollout ----
        b_obs = np.zeros((T, N, STACK, 84, 84), np.uint8)
        b_act = np.zeros((T, N), np.int64)
        b_logp = np.zeros((T, N), np.float32)
        b_val = np.zeros((T, N), np.float32)
        b_rew = np.zeros((T, N), np.float32)
        b_done = np.zeros((T, N), np.float32)

        for t in range(T):
            ot = torch.as_tensor(obs, device=device)
            a, logp, v = agent.net.act(ot)
            a = a.cpu().numpy(); logp = logp.cpu().numpy(); v = v.cpu().numpy()
            nobs, rew, done, finished = vec.step(a)
            b_obs[t], b_act[t], b_logp[t], b_val[t] = obs, a, logp, v
            b_rew[t], b_done[t] = rew, done
            obs = nobs
            ep_returns.extend(finished)

        with torch.no_grad():
            last_v = agent.net.forward(torch.as_tensor(obs, device=device))[1].cpu().numpy()
        adv, ret = agent.gae(b_rew, b_val, b_done, last_v)

        # ---- flatten (T,N,...) -> (T*N,...) and update ----
        flat = lambda x: x.reshape(T * N, *x.shape[2:])
        stats = agent.update(flat(b_obs), flat(b_act), flat(b_logp), flat(adv), flat(ret))

        # ---- log ----
        steps = u * N * T
        recent = ep_returns[-100:]
        mean_ret = float(np.mean(recent)) if recent else float("nan")
        sps = int(steps / (time.time() - t0))
        log_rows.append((steps, mean_ret, stats["entropy"], stats["v_loss"]))
        if u % 2 == 0 or u == 1:
            print(f"  upd {u:4d}/{updates}  steps {steps:>9,}  "
                  f"ep_ret(100) {mean_ret:7.2f}  ent {stats['entropy']:.3f}  "
                  f"vloss {stats['v_loss']:.3f}  {sps} sps")
        if u % 10 == 0:
            torch.save(agent.net.state_dict(), os.path.join(run_dir, "model.pt"))
            _plot(log_rows, run_dir, args.scenario)      # refresh curve so long runs are monitorable
            with open(os.path.join(run_dir, "log.csv"), "w", newline="") as f:
                w = csv.writer(f); w.writerow(["steps", "ep_return", "entropy", "v_loss"]); w.writerows(log_rows)
        # keep numbered snapshots (~every 250K steps) so training progression can be replayed
        if steps // 250_000 != (steps - N * T) // 250_000:
            ck = os.path.join(run_dir, "checkpoints"); os.makedirs(ck, exist_ok=True)
            torch.save(agent.net.state_dict(), os.path.join(ck, f"step_{steps//1000:04d}k.pt"))

    # ---- save model, log, reward curve ----
    torch.save(agent.net.state_dict(), os.path.join(run_dir, "model.pt"))
    with open(os.path.join(run_dir, "log.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["steps", "ep_return", "entropy", "v_loss"]); w.writerows(log_rows)
    _plot(log_rows, run_dir, args.scenario)
    vec.close()
    print(f"done in {(time.time()-t0)/60:.1f} min -> {run_dir}")


def _plot(rows, run_dir, scenario):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[plot skipped: {e}]"); return
    steps = [r[0] for r in rows]; ret = [r[1] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(np.array(steps) / 1e6, ret, color="tab:red", lw=2)
    ax.set_xlabel("environment steps (millions)")
    ax.set_ylabel("episode return (mean of last 100)")
    ax.set_title(f"PPO learning to play Doom — {scenario}")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(run_dir, "reward_curve.png"), dpi=130)
    print(f"saved reward_curve.png")


if __name__ == "__main__":
    main()
