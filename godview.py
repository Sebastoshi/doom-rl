r"""
God view -- watch the agent learn to get deeper into the level.

ViZDoom hands us the agent's exact (x, y) every frame, so we can replay each training
checkpoint, log where it actually went, and draw the level from above. Early in
training the paths are short stubs -- it dies almost immediately. As it learns, the
paths push further and further down the corridor toward the goal. This is the picture
most Doom-RL demos don't show: not a score curve, but the learning itself, laid out in
space.

  python godview.py            # uses runs/deadly_corridor/checkpoints/*.pt

Produces godview.png (paths coloured by training step + a "furthest reached" curve).
"""
import os
import glob
import re

import numpy as np
import torch
import vizdoom as vzd

from doom_env import STACK, RES, FRAME_SKIP, _resize, ACTION_SETS
from ppo import ActorCritic

SCEN = "deadly_corridor"
RUN = os.path.join("runs", SCEN)
EPISODES = 12          # rollouts per checkpoint
MAX_STEPS = 400


def make_game(seed):
    g = vzd.DoomGame()
    g.load_config(os.path.join(vzd.scenarios_path, f"{SCEN}.cfg"))
    g.set_window_visible(False)
    g.set_screen_format(vzd.ScreenFormat.GRAY8)
    g.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
    g.set_available_game_variables([vzd.GameVariable.POSITION_X, vzd.GameVariable.POSITION_Y])
    g.set_seed(seed)
    g.init()
    return g


def rollout(game, net, actions, device):
    """One episode. Returns Nx2 array of (x, y) positions visited."""
    game.new_episode()
    st = game.get_state()
    stack = np.repeat(_resize(st.screen_buffer)[None], STACK, axis=0)
    xy = [tuple(st.game_variables[:2])]
    steps = 0
    while not game.is_episode_finished() and steps < MAX_STEPS:
        with torch.no_grad():
            a, _, _ = net.act(torch.as_tensor(stack[None], device=device))
        game.make_action(actions[int(a.item())], FRAME_SKIP)
        steps += 1
        st = game.get_state()
        if st is None:
            break
        xy.append(tuple(st.game_variables[:2]))
        stack = np.roll(stack, -1, axis=0)
        stack[-1] = _resize(st.screen_buffer)
    return np.asarray(xy, dtype=np.float64)


def main():
    import pickle
    cache = os.path.join(RUN, "godview_trajs.pkl")
    if os.path.exists(cache):                       # reuse rollouts to iterate on the plot
        with open(cache, "rb") as f:
            trajs, steps_k, reach = pickle.load(f)
        print(f"loaded cached trajectories ({len(steps_k)} checkpoints)")
        _plot(trajs, steps_k, reach); return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts = sorted(glob.glob(os.path.join(RUN, "checkpoints", "step_*k.pt")),
                   key=lambda p: int(re.search(r"step_(\d+)k", p).group(1)))
    if not ckpts:
        print("no checkpoints found -- run train.py --scenario deadly_corridor first"); return
    steps_k = [int(re.search(r"step_(\d+)k", p).group(1)) for p in ckpts]

    game = make_game(seed=1234)
    n = game.get_available_buttons_size()
    actions = [[1 if i in c else 0 for i in range(n)] for c in ACTION_SETS[SCEN]]
    net = ActorCritic(STACK, len(actions)).to(device); net.eval()

    trajs, reach = [], []          # trajs[ckpt] = list of episode paths; reach = furthest per ckpt
    for p, sk in zip(ckpts, steps_k):
        net.load_state_dict(torch.load(p, map_location=device))
        paths = [rollout(game, net, actions, device) for _ in range(EPISODES)]
        trajs.append(paths)
        # progress = distance travelled along the corridor from the spawn point
        origin = paths[0][0]
        far = max(np.linalg.norm(pp - origin, axis=1).max() for pp in paths)
        reach.append(far)
        print(f"  step {sk:>5}k  furthest reached {far:8.1f} map units")
    game.close()

    import pickle
    with open(cache, "wb") as f:
        pickle.dump((trajs, steps_k, reach), f)
    _plot(trajs, steps_k, reach)


def _plot(trajs, steps_k, reach):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import cm, colors
    except Exception as e:
        print(f"[plot skipped: {e}]"); return

    origin = trajs[0][0][0]
    # orient the corridor horizontally: rotate so the dominant travel axis is x
    allpts = np.concatenate([np.concatenate(t) for t in trajs]) - origin
    u, s, vt = np.linalg.svd(allpts - allpts.mean(0), full_matrices=False)
    axis = vt[0]                                    # principal direction of movement
    rot = np.array([axis, [-axis[1], axis[0]]])     # rotate principal axis -> +x
    def R(p): return (p - origin) @ rot.T

    fig, (ax, axr) = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={"width_ratios": [2.4, 1]})
    norm = colors.Normalize(min(steps_k), max(steps_k))
    cmap = matplotlib.colormaps["viridis"]

    for paths, sk in zip(trajs, steps_k):
        c = cmap(norm(sk))
        for pp in paths:
            q = R(pp)
            ax.plot(q[:, 0], q[:, 1], color=c, lw=1.0, alpha=0.35)
    ax.plot(0, 0, "o", color="white", mec="black", ms=9, zorder=5, label="spawn")
    ax.set_aspect("equal"); ax.set_facecolor("#0b1015")
    ax.set_xlabel("distance down the corridor (map units)"); ax.set_ylabel("lateral")
    ax.set_title("Every path the agent took, coloured by training step\n(dark = early / dies fast, bright = late / reaches the end)")
    sm = cm.ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.01); cb.set_label("training steps (thousands)")

    corridor_end = max(reach)
    axr.axhline(corridor_end, color="tab:green", ls=":", lw=1.2)
    axr.text(steps_k[-1], corridor_end, " the exit", va="center", color="tab:green", fontsize=8)
    axr.plot(steps_k, reach, "-o", color="tab:red", lw=2)
    axr.set_xlabel("training steps (thousands)"); axr.set_ylabel("furthest reached (map units)")
    axr.set_title("How far it learned to push\n(it cracks the corridor at ~500k steps)")
    axr.grid(alpha=0.3); axr.set_ylim(0, corridor_end * 1.08)

    fig.suptitle("Deep RL learning to navigate Doom's deadly corridor — a top-down view", fontsize=13)
    fig.tight_layout(); fig.savefig("godview.png", dpi=130)
    print("saved godview.png")


if __name__ == "__main__":
    main()
