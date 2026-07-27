r"""
Long, resumable, pausable PPO training -- built for multi-day runs on a shared machine.

Checkpoints the FULL training state (weights, optimizer, step count, logs) every few
minutes, so it can stop and resume without losing progress. Three ways it stops cleanly:

  * you create a STOP file (pause.bat)      -> checkpoints and exits
  * it passes the --until time (e.g. 07:00) -> checkpoints and exits (for night-only runs)
  * it reaches --steps                       -> done

Resume with --resume and it picks up exactly where it left off.

  python train_long.py --resume                       # continue E1M1
  python train_long.py --resume --until 07:00         # run, stop at 7am (night mode)
"""
import os
import csv
import time
import argparse
from datetime import datetime

import numpy as np
import torch

from doom_env import VecDoom, STACK
from doom_e1m1 import make_e1m1
from ppo import PPO


def _now_past(until):
    """True once the local clock is at/after HH:MM (same day)."""
    if not until:
        return False
    h, m = map(int, until.split(":"))
    now = datetime.now()
    return (now.hour, now.minute) >= (h, m) and now.hour < 12  # morning cutoff for night runs


def save_ckpt(path, agent, step, log_rows):
    tmp = path + ".tmp"
    torch.save({"model": agent.net.state_dict(), "opt": agent.opt.state_dict(),
                "step": step, "log_rows": log_rows}, tmp)
    os.replace(tmp, path)                                   # atomic


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="e1m1")
    p.add_argument("--steps", type=int, default=60_000_000)  # target (weeks of night runs)
    p.add_argument("--num-envs", type=int, default=12)       # lower -> lighter on the CPU
    p.add_argument("--rollout", type=int, default=128)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--until", default="")                    # HH:MM local time to stop (night mode)
    p.add_argument("--out", default="runs")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = os.path.join(args.out, args.run)
    os.makedirs(run_dir, exist_ok=True)
    ckpt_path = os.path.join(run_dir, "ckpt.pt")
    stop_file = os.path.join(run_dir, "STOP")
    if os.path.exists(stop_file):
        os.remove(stop_file)                                # a fresh launch clears an old pause flag

    vec = VecDoom(args.num_envs, seed=0, env_factory=make_e1m1)
    agent = PPO(STACK, vec.num_actions, device, lr=args.lr)

    start_step, log_rows = 0, []
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        agent.net.load_state_dict(ck["model"]); agent.opt.load_state_dict(ck["opt"])
        start_step = ck["step"]; log_rows = ck.get("log_rows", [])
        print(f"resumed from {ckpt_path} at step {start_step:,}")

    N, T = args.num_envs, args.rollout
    obs = vec.reset()
    ep_returns = []
    step = start_step
    t0 = time.time()
    last_ckpt = time.time()
    print(f"device={device}  run={args.run}  actions={vec.num_actions}  envs={N}  "
          f"target={args.steps:,}  until={args.until or 'none'}")

    def collect_and_update():
        nonlocal obs, step
        b_obs = np.zeros((T, N, STACK, 84, 84), np.uint8)
        b_act = np.zeros((T, N), np.int64); b_logp = np.zeros((T, N), np.float32)
        b_val = np.zeros((T, N), np.float32); b_rew = np.zeros((T, N), np.float32)
        b_done = np.zeros((T, N), np.float32)
        for t in range(T):
            a, logp, v = agent.net.act(torch.as_tensor(obs, device=device))
            a = a.cpu().numpy(); logp = logp.cpu().numpy(); v = v.cpu().numpy()
            nobs, rew, done, finished = vec.step(a)
            b_obs[t], b_act[t], b_logp[t], b_val[t] = obs, a, logp, v
            b_rew[t], b_done[t] = rew, done
            obs = nobs; ep_returns.extend(finished)
        with torch.no_grad():
            last_v = agent.net.forward(torch.as_tensor(obs, device=device))[1].cpu().numpy()
        adv, ret = agent.gae(b_rew, b_val, b_done, last_v)
        flat = lambda x: x.reshape(T * N, *x.shape[2:])
        stats = agent.update(flat(b_obs), flat(b_act), flat(b_logp), flat(adv), flat(ret))
        step += N * T
        return stats

    u = 0
    while step < args.steps:
        stats = collect_and_update(); u += 1
        recent = ep_returns[-100:]
        mret = float(np.mean(recent)) if recent else float("nan")
        if u % 5 == 0:
            sps = int((step - start_step) / (time.time() - t0))
            print(f"  step {step:>11,}  ep_ret(100) {mret:8.2f}  ent {stats['entropy']:.3f}  "
                  f"{sps} sps  {datetime.now():%H:%M}", flush=True)
        # ---- checkpoint every ~3 minutes ----
        if time.time() - last_ckpt > 180:
            log_rows.append((step, mret, stats["entropy"], stats["v_loss"]))
            save_ckpt(ckpt_path, agent, step, log_rows)
            _plot(log_rows, run_dir)
            with open(os.path.join(run_dir, "log.csv"), "w", newline="") as f:
                csv.writer(f).writerows([["steps", "ep_return", "entropy", "v_loss"], *log_rows])
            last_ckpt = time.time()
        # ---- clean-stop conditions ----
        if os.path.exists(stop_file):
            print("STOP file found -> pausing.", flush=True); break
        if _now_past(args.until):
            print(f"reached --until {args.until} -> stopping for the day.", flush=True); break

    log_rows.append((step, float(np.mean(ep_returns[-100:])) if ep_returns else float("nan"), 0, 0))
    save_ckpt(ckpt_path, agent, step, log_rows)
    _plot(log_rows, run_dir)
    vec.close()
    print(f"stopped at step {step:,} ({(time.time()-t0)/60:.1f} min this run). resume with --resume")


def _plot(rows, run_dir):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception:
        return
    r = [x for x in rows if x[1] == x[1]]                   # drop NaNs
    if len(r) < 2:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot([x[0] / 1e6 for x in r], [x[1] for x in r], color="tab:red", lw=1.8)
    ax.set_xlabel("environment steps (millions)"); ax.set_ylabel("shaped episode return (mean of last 100)")
    ax.set_title("PPO learning E1M1 — Knee-Deep in the Dead (easy)"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(run_dir, "reward_curve.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
