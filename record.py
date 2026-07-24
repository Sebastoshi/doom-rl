r"""
Record the trained agent playing -- an MP4 and a looping GIF for the write-up.

Loads a checkpoint, plays a handful of episodes greedily (well, sampled -- Doom is
stochastic and a little exploration looks more natural), and writes the raw game
frames to video. This is what goes on the website: the agent playing, no live
inference plumbing required.

  python record.py                                  # defend_the_center
  python record.py --scenario deadly_corridor --episodes 4
"""
import os
import argparse

import numpy as np
import torch
import imageio.v2 as imageio

from doom_env import DoomEnv, STACK, FRAME_SKIP
from ppo import ActorCritic
import vizdoom as vzd


def high_res_frame(game):
    """Grab the current full-colour screen for a nice-looking recording."""
    st = game.get_state()
    if st is None:
        return None
    buf = st.screen_buffer                      # (3, H, W) in CRCGCB
    return np.transpose(buf, (1, 2, 0))         # -> (H, W, 3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="defend_the_center")
    p.add_argument("--episodes", type=int, default=6)
    p.add_argument("--fps", type=int, default=35)
    p.add_argument("--out", default="media")
    args = p.parse_args()

    run_dir = os.path.join("runs", args.scenario)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # env for the policy (downsampled obs) + colour frames for the video
    env = DoomEnv(args.scenario)
    env.game.set_screen_format(vzd.ScreenFormat.CRCGCB)      # colour for recording
    env.game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
    env.game.init(); env.game.close(); env.game.init()

    net = ActorCritic(STACK, env.num_actions).to(device)
    net.load_state_dict(torch.load(os.path.join(run_dir, "model.pt"), map_location=device))
    net.eval()

    frames, returns = [], []
    for ep in range(args.episodes):
        obs = env.reset(); done = False; ep_ret = 0.0
        while not done:
            fr = high_res_frame(env.game)
            if fr is not None:
                frames.append(fr)
            with torch.no_grad():
                a, _, _ = net.act(torch.as_tensor(obs[None], device=device))
            obs, r, done = env.step(int(a.item()))
            ep_ret += r
        returns.append(ep_ret)
        print(f"  episode {ep+1}: return {ep_ret:.1f}")
    env.close()

    mp4 = os.path.join(args.out, f"{args.scenario}.mp4")
    gif = os.path.join(args.out, f"{args.scenario}.gif")
    imageio.mimwrite(mp4, frames, fps=args.fps, quality=8)
    # smaller, looping gif (every 2nd frame, capped length) for the web
    imageio.mimwrite(gif, frames[::2][:600], fps=args.fps // 2, loop=0)
    print(f"mean return over {args.episodes} eps: {np.mean(returns):.1f}")
    print(f"saved -> {mp4}  and  {gif}  ({len(frames)} frames)")


if __name__ == "__main__":
    main()
