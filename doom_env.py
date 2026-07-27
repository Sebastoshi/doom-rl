r"""
A thin, fast ViZDoom environment for reinforcement learning.

Wraps a ViZDoom scenario into the usual reset()/step() interface an RL loop needs,
with the standard pixel-control preprocessing: grayscale, downsample to 84x84, and a
4-frame stack so the agent can see motion. Frame-skip (action repeat) makes each
decision cover several game tics, which is both faster and easier to learn from.

Deliberately does NOT use a gymnasium wrapper -- talking to ViZDoom directly keeps the
dependency surface tiny and the observation pipeline explicit. `VecDoom` runs several
game instances at once (Doom is cheap on CPU) to keep the GPU policy fed.

Default scenario: defend_the_center -- the agent stands in the middle of a circular
room while monsters close in from every side, and must turn and shoot to survive.
Reward: +1 per kill, -1 on death (from the scenario cfg). A clean, legible task.
"""
import os

import numpy as np
import vizdoom as vzd

DEFAULT_SCENARIO = "defend_the_center"
FRAME_SKIP = 4          # tics each chosen action is repeated
STACK = 4               # frames stacked into one observation
RES = (84, 84)          # downsampled observation size (H, W)

# Curated discrete action sets. Movement scenarios need COMBINED buttons (advance while
# shooting / turning), which a plain one-hot-per-button set can't express. Each action is
# a list of button indices to press together. A scenario not listed falls back to one
# action per available button (fine for the turret-style defend_the_center).
#   deadly_corridor buttons: [L, R, ATTACK, FWD, BACK, TURN_L, TURN_R]  (indices 0..6)
ACTION_SETS = {
    "deadly_corridor": [[3], [3, 2], [3, 5], [3, 6], [2], [5], [6], [4]],
    #                    fwd  fwd+atk fwd+TL fwd+TR  atk  TL   TR   back
}
# per-scenario reward scaling to keep PPO's value targets well-conditioned
REWARD_SCALE = {"deadly_corridor": 0.01}


def _resize(gray):
    """Nearest-neighbour downsample a (H, W) uint8 frame to RES, no extra deps."""
    h, w = gray.shape
    yi = (np.arange(RES[0]) * h // RES[0])
    xi = (np.arange(RES[1]) * w // RES[1])
    return gray[yi][:, xi]


class DoomEnv:
    """Single ViZDoom instance. Observation: uint8 (STACK, 84, 84). Discrete actions."""

    def __init__(self, scenario=DEFAULT_SCENARIO, seed=0):
        game = vzd.DoomGame()
        game.load_config(os.path.join(vzd.scenarios_path, f"{scenario}.cfg"))
        game.set_window_visible(False)
        game.set_screen_format(vzd.ScreenFormat.GRAY8)
        game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
        game.set_seed(seed)
        game.init()
        self.game = game
        n = game.get_available_buttons_size()
        if scenario in ACTION_SETS:                       # curated combined-button actions
            self.actions = [[1 if i in combo else 0 for i in range(n)]
                            for combo in ACTION_SETS[scenario]]
        else:                                             # one discrete action per button
            self.actions = np.eye(n, dtype=np.uint8).tolist()
        self.num_actions = len(self.actions)
        self.reward_scale = REWARD_SCALE.get(scenario, 1.0)
        self._stack = np.zeros((STACK, *RES), dtype=np.uint8)

    def _obs(self):
        st = self.game.get_state()
        frame = st.screen_buffer if st is not None else np.zeros((120, 160), np.uint8)
        return _resize(frame)

    def reset(self):
        self.game.new_episode()
        f = self._obs()
        self._stack[:] = f                       # fill the stack with the first frame
        return self._stack.copy()

    def step(self, action):
        reward = self.game.make_action(self.actions[action], FRAME_SKIP) * self.reward_scale
        done = self.game.is_episode_finished()
        if not done:
            f = self._obs()
            self._stack = np.roll(self._stack, -1, axis=0)
            self._stack[-1] = f
        return self._stack.copy(), float(reward), done

    def close(self):
        self.game.close()


class VecDoom:
    """A vector of DoomEnvs stepped in PARALLEL threads, with auto-reset.

    ViZDoom's make_action / new_episode are C++ calls that release the GIL, so a
    thread pool steps all instances concurrently across CPU cores -- the difference
    between ~10 and ~100+ steps/sec here.
    """

    def __init__(self, num_envs=8, scenario=DEFAULT_SCENARIO, seed=0, env_factory=None):
        from concurrent.futures import ThreadPoolExecutor
        # env_factory(seed) lets other tasks (e.g. the full E1M1 level) reuse this runner
        make = env_factory if env_factory is not None else (lambda s: DoomEnv(scenario, seed=s))
        self.envs = [make(seed + i) for i in range(num_envs)]
        self.num_envs = num_envs
        self.num_actions = self.envs[0].num_actions
        self.ep_return = np.zeros(num_envs, dtype=np.float64)  # running episode reward
        self.pool = ThreadPoolExecutor(max_workers=num_envs)

    def reset(self):
        return np.stack(list(self.pool.map(lambda e: e.reset(), self.envs)))

    def _step_one(self, i, action):
        o, r, d = self.envs[i].step(int(action))
        if d:
            o = self.envs[i].reset()                 # auto-reset (also GIL-releasing)
        return o, r, d

    def step(self, actions):
        results = list(self.pool.map(lambda ia: self._step_one(*ia), enumerate(actions)))
        obs, rews, dones, finished = [], [], [], []
        for i, (o, r, d) in enumerate(results):
            self.ep_return[i] += r
            if d:
                finished.append(self.ep_return[i])   # completed-episode return
                self.ep_return[i] = 0.0
            obs.append(o); rews.append(r); dones.append(d)
        return (np.stack(obs), np.asarray(rews, np.float32),
                np.asarray(dones, np.float32), finished)

    def close(self):
        self.pool.shutdown(wait=False)
        for e in self.envs:
            e.close()
