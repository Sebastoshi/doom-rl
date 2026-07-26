r"""
Record the trained agent playing -- an MP4 and a looping GIF for the write-up.

Loads a checkpoint and plays a few episodes. The game renders in COLOUR at a decent
resolution (that's the video), and the policy's grayscale 84x84 / 4-frame-stack input
is derived from those colour frames in Python each step -- so one game gives both the
nice recording and the observation the network was trained on. No live-inference
plumbing: this is just the agent playing, captured to video.

  python record.py                                  # defend_the_center
  python record.py --scenario deadly_corridor --episodes 4
"""
import os
import argparse

import numpy as np
import torch
import imageio.v2 as imageio
import vizdoom as vzd

from doom_env import STACK, FRAME_SKIP, RES, _resize, ACTION_SETS
from ppo import ActorCritic


def to_obs_frame(rgb):
    """Colour (H, W, 3) -> grayscale, downsized (84, 84) uint8 for the policy."""
    gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.uint8)
    return _resize(gray)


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

    game = vzd.DoomGame()
    game.load_config(os.path.join(vzd.scenarios_path, f"{args.scenario}.cfg"))
    game.set_window_visible(False)
    game.set_screen_format(vzd.ScreenFormat.RGB24)               # (H, W, 3) colour
    game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
    game.init()
    n = game.get_available_buttons_size()
    if args.scenario in ACTION_SETS:                     # curated combined-button actions
        actions = [[1 if i in combo else 0 for i in range(n)] for combo in ACTION_SETS[args.scenario]]
    else:
        actions = np.eye(n, dtype=np.uint8).tolist()
    num_actions = len(actions)

    net = ActorCritic(STACK, num_actions).to(device)
    net.load_state_dict(torch.load(os.path.join(run_dir, "model.pt"), map_location=device))
    net.eval()

    frames, returns = [], []
    for ep in range(args.episodes):
        game.new_episode()
        rgb = game.get_state().screen_buffer
        stack = np.repeat(to_obs_frame(rgb)[None], STACK, axis=0)  # (STACK, 84, 84)
        ep_ret = 0.0
        while not game.is_episode_finished():
            frames.append(rgb.copy())
            with torch.no_grad():
                a, _, _ = net.act(torch.as_tensor(stack[None], device=device))
            ep_ret += game.make_action(actions[int(a.item())], FRAME_SKIP)
            st = game.get_state()
            if st is not None:
                rgb = st.screen_buffer
                stack = np.roll(stack, -1, axis=0)
                stack[-1] = to_obs_frame(rgb)
        returns.append(ep_ret)
        print(f"  episode {ep+1}: return {ep_ret:.1f}")
    game.close()

    mp4 = os.path.join(args.out, f"{args.scenario}.mp4")
    gif = os.path.join(args.out, f"{args.scenario}.gif")
    imageio.mimwrite(mp4, frames, fps=args.fps, quality=8)
    imageio.mimwrite(gif, frames[::2][:600], fps=max(args.fps // 2, 10), loop=0)
    print(f"mean return over {args.episodes} eps: {np.mean(returns):.1f}  "
          f"(best {np.max(returns):.0f})")
    print(f"saved -> {mp4}  and  {gif}  ({len(frames)} frames)")


if __name__ == "__main__":
    main()
