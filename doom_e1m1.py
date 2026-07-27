r"""
E1M1 -- "Knee-Deep in the Dead", the real first level of Doom, on easy (skill 1).

A big jump from the toy scenarios: a full 3D level with almost no built-in reward.
To make it learnable we shape a DENSE reward from the state ViZDoom exposes --
kills, pickups, secrets, health/armor -- plus the one that really matters for a maze:
an EXPLORATION bonus for entering map cells it hasn't visited this episode, and a large
bonus for reaching the exit. Runs the freely-distributable shareware DOOM1.WAD.

  from doom_e1m1 import make_e1m1
  vec = VecDoom(16, env_factory=make_e1m1)   # reuses the threaded runner in doom_env
"""
import os

import numpy as np
import vizdoom as vzd

from doom_env import STACK, FRAME_SKIP, RES, _resize

WAD = os.path.join(os.path.dirname(__file__), "wads_DOOM1.WAD")

# combined-button actions over [FWD, BACK, MLEFT, MRIGHT, TURNL, TURNR, ATTACK, USE, SPEED]
E1M1_ACTIONS = [
    [0], [0, 8],            # forward, run forward
    [0, 6], [6],            # forward+shoot, shoot
    [0, 4], [0, 5],         # forward + turn L / R
    [4], [5],               # turn L / R in place
    [7], [0, 7],            # use, forward+use  (doors / switches / lifts)
    [2], [3],               # strafe L / R
    [1],                    # back
]
GRID = 96.0                 # map units per exploration cell


class E1M1Env:
    """Full-level Doom with a shaped, exploration-driven reward. DoomEnv-compatible API."""

    def __init__(self, seed=0, skill=1):
        g = vzd.DoomGame()
        g.set_doom_game_path(WAD)
        g.set_doom_map("E1M1")
        g.set_doom_skill(skill)
        g.set_mode(vzd.Mode.PLAYER)
        g.set_episode_timeout(3500)
        g.set_window_visible(False)
        g.set_screen_format(vzd.ScreenFormat.GRAY8)
        g.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
        for b in (vzd.Button.MOVE_FORWARD, vzd.Button.MOVE_BACKWARD, vzd.Button.MOVE_LEFT,
                  vzd.Button.MOVE_RIGHT, vzd.Button.TURN_LEFT, vzd.Button.TURN_RIGHT,
                  vzd.Button.ATTACK, vzd.Button.USE, vzd.Button.SPEED):
            g.add_available_button(b)
        for v in (vzd.GameVariable.HEALTH, vzd.GameVariable.ARMOR, vzd.GameVariable.KILLCOUNT,
                  vzd.GameVariable.ITEMCOUNT, vzd.GameVariable.SECRETCOUNT,
                  vzd.GameVariable.POSITION_X, vzd.GameVariable.POSITION_Y):
            g.add_available_game_variable(v)
        g.set_seed(seed)
        g.init()
        self.game = g
        self.actions = [[1 if i in c else 0 for i in range(9)] for c in E1M1_ACTIONS]
        self.num_actions = len(self.actions)
        self._stack = np.zeros((STACK, *RES), np.uint8)

    def _frame(self):
        st = self.game.get_state()
        f = st.screen_buffer if st is not None else np.zeros((120, 160), np.uint8)
        return _resize(f)

    def reset(self):
        self.game.new_episode()
        v = self.game.get_state().game_variables            # [HP, ARM, KILLS, ITEMS, SECRETS, X, Y]
        self._prev = v
        self._visited = {(int(v[5] // GRID), int(v[6] // GRID))}
        f = self._frame(); self._stack[:] = f
        return self._stack.copy()

    def step(self, action):
        self.game.make_action(self.actions[action], FRAME_SKIP)
        done = self.game.is_episode_finished()
        r = -0.002                                          # tiny time cost -> favour progress
        if not done:
            v = self.game.get_state().game_variables
            p = self._prev
            r += 1.0 * max(v[2] - p[2], 0.0)                # kill
            r += 0.5 * max(v[3] - p[3], 0.0)                # item pickup
            r += 3.0 * max(v[4] - p[4], 0.0)                # secret
            r += 0.03 * (v[0] - p[0])                       # health delta (pickup +, damage -)
            r += 0.03 * max(v[1] - p[1], 0.0)               # armor gain
            cell = (int(v[5] // GRID), int(v[6] // GRID))
            if cell not in self._visited:
                self._visited.add(cell); r += 0.2          # exploration novelty
            self._prev = v
            f = self._frame()
            self._stack = np.roll(self._stack, -1, axis=0); self._stack[-1] = f
        elif not self.game.is_player_dead():
            r += 20.0                                       # reached the exit alive
        return self._stack.copy(), float(r), done

    def close(self):
        self.game.close()


def make_e1m1(seed=0):
    return E1M1Env(seed=seed)
