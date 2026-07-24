r"""
Proximal Policy Optimization (PPO) with a convolutional actor-critic -- from scratch.

A compact, transparent PPO: the same algorithm behind most modern game-playing agents,
written out rather than imported so every piece is visible. A shared Nature-CNN encodes
the stacked frames; two heads produce the action distribution (policy) and a state-value
estimate (critic). Training uses the clipped surrogate objective, Generalized Advantage
Estimation (GAE), an entropy bonus for exploration, and value-function regression.

  collect T steps across N parallel envs  ->  compute returns/advantages with GAE
  ->  several epochs of minibatch SGD on the clipped PPO loss  ->  repeat.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def _orthogonal(m, gain=np.sqrt(2)):
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(m.weight, gain)
        nn.init.constant_(m.bias, 0.0)


class ActorCritic(nn.Module):
    """Nature-CNN trunk -> policy logits + value. Input: uint8 (N, STACK, 84, 84)."""

    def __init__(self, in_ch, num_actions):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 512), nn.ReLU(),
        )
        self.pi = nn.Linear(512, num_actions)
        self.v = nn.Linear(512, 1)
        self.conv.apply(_orthogonal)
        _orthogonal(self.pi, gain=0.01)          # small policy init -> near-uniform start
        _orthogonal(self.v, gain=1.0)

    def features(self, obs_uint8):
        return self.conv(obs_uint8.float() / 255.0)

    def forward(self, obs_uint8):
        h = self.features(obs_uint8)
        return self.pi(h), self.v(h).squeeze(-1)

    @torch.no_grad()
    def act(self, obs_uint8):
        logits, value = self.forward(obs_uint8)
        dist = Categorical(logits=logits)
        a = dist.sample()
        return a, dist.log_prob(a), value

    def evaluate(self, obs_uint8, actions):
        logits, value = self.forward(obs_uint8)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), value


class PPO:
    def __init__(self, in_ch, num_actions, device,
                 lr=2.5e-4, gamma=0.99, lam=0.95, clip=0.2,
                 epochs=4, minibatches=4, ent_coef=0.01, vf_coef=0.5, max_grad=0.5):
        self.net = ActorCritic(in_ch, num_actions).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr, eps=1e-5)
        self.device = device
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.epochs, self.minibatches = epochs, minibatches
        self.ent_coef, self.vf_coef, self.max_grad = ent_coef, vf_coef, max_grad

    def _t(self, x):
        return torch.as_tensor(x, device=self.device)

    def gae(self, rewards, values, dones, last_value):
        """Generalized Advantage Estimation. Shapes: [T, N]. Returns adv, returns."""
        T, N = rewards.shape
        adv = np.zeros((T, N), dtype=np.float32)
        gae = np.zeros(N, dtype=np.float32)
        for t in reversed(range(T)):
            next_v = last_value if t == T - 1 else values[t + 1]
            mask = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * next_v * mask - values[t]
            gae = delta + self.gamma * self.lam * mask * gae
            adv[t] = gae
        return adv, adv + values

    def update(self, obs, actions, logp_old, advantages, returns):
        """One PPO update from a flattened rollout (batch dim = T*N)."""
        obs = self._t(obs); actions = self._t(actions)
        logp_old = self._t(logp_old); returns = self._t(returns)
        adv = self._t(advantages)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        B = obs.shape[0]
        mb = B // self.minibatches
        idx = np.arange(B)
        stats = {"pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "clipfrac": 0.0}
        for _ in range(self.epochs):
            np.random.shuffle(idx)
            for s in range(0, B, mb):
                b = idx[s:s + mb]
                logp, ent, value = self.net.evaluate(obs[b], actions[b])
                ratio = torch.exp(logp - logp_old[b])
                s1 = ratio * adv[b]
                s2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * adv[b]
                pi_loss = -torch.min(s1, s2).mean()
                v_loss = 0.5 * (returns[b] - value).pow(2).mean()
                ent_loss = ent.mean()
                loss = pi_loss + self.vf_coef * v_loss - self.ent_coef * ent_loss
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad)
                self.opt.step()
                with torch.no_grad():
                    stats["pi_loss"] += pi_loss.item()
                    stats["v_loss"] += v_loss.item()
                    stats["entropy"] += ent_loss.item()
                    stats["clipfrac"] += ((ratio - 1).abs() > self.clip).float().mean().item()
        n = self.epochs * self.minibatches
        return {k: v / n for k, v in stats.items()}
