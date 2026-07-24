# Deep RL plays Doom

A from-scratch **PPO** agent that learns to play **Doom** (via [ViZDoom](https://github.com/Farama-Foundation/ViZDoom))
from raw pixels — the classic deep-reinforcement-learning setup, written out rather
than pulled from a library so every piece is visible.

![reward curve](runs/defend_the_center/reward_curve.png)

The agent sees only the screen (grayscale, 84×84, 4 frames stacked so it can perceive
motion) and chooses actions to maximize reward. On **`defend_the_center`** it starts by
flailing and dying instantly, and learns to stand its ground, track monsters as they
close in, and turn-and-shoot to survive — reward climbing from ≈ −1 (die immediately)
to a competent fighter.

## What's here

| file | role |
|---|---|
| `doom_env.py` | ViZDoom wrapper — preprocessing, frame-stack, frame-skip; `VecDoom` steps N instances in parallel threads (ViZDoom releases the GIL → ~10× throughput) |
| `ppo.py` | PPO from scratch — a Nature-CNN actor-critic, clipped surrogate objective, GAE, entropy bonus |
| `train.py` | the training loop — parallel rollouts → PPO updates → reward curve + checkpoints |
| `record.py` | load a checkpoint and record the agent playing (MP4 + looping GIF) |

## Run it

```bash
pip install -r requirements.txt          # vizdoom, torch (CUDA), numpy, imageio, matplotlib
python train.py                          # defend_the_center, ~1.5M steps
python record.py                         # writes media/defend_the_center.mp4 + .gif
```

Trains on a single GPU (developed on a GTX 1080). Other scenarios work too —
`--scenario deadly_corridor`, `health_gathering`, `defend_the_line`, etc.

## The method, briefly

- **Observation** — the raw framebuffer, grayscaled and downsized to 84×84, with the
  last 4 frames stacked so a single input carries velocity information.
- **Policy/value** — a shared 3-layer convolutional trunk (the "Nature CNN") feeds a
  softmax over actions and a scalar state-value estimate.
- **PPO** — collect a short rollout from 16 parallel games, estimate advantages with
  GAE(λ), then do a few epochs of minibatch SGD on the clipped policy objective plus a
  value-regression and entropy term. The clip keeps each update from moving the policy
  too far, which is what makes PPO stable.

## What this is and isn't

A clean, self-contained implementation for learning and demonstration — not a
state-of-the-art speedrun. The point is a transparent, working deep-RL agent you can
read end to end: pixels in, Doom-playing policy out.
