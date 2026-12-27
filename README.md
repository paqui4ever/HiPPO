# tp-ppo — Discrete and Continuous PPO (Group 14)

PyTorch implementation of **Proximal Policy Optimization (PPO)** for `MountainCar-v0`, the environment assigned to Group 14. The agent observes position and velocity and chooses between pushing left, not pushing, or pushing right. It receives −1 per step and has a 200-step limit, so a less negative return means it reached the goal sooner. [Assignment](tp_ppo.pdf) · [Gymnasium](https://gymnasium.farama.org/v0.29.0/environments/classic_control/mountain_car/)

## Part 1 · MountainCar-v0 Implementation

1. **Rollout.** The actor and critic are separate MLPs, each with two hidden layers of 64 units and `Tanh` activation. With the policy fixed, the actor samples actions from a categorical distribution for 16 steps across each of the 16 environments. For each transition, the normalized observation, action, log-probability, reward, and critic estimate are stored.
2. **Advantage with GAE.** TD errors and their sums with decay `gamma * gae_lambda` are computed backward. When the goal is reached, the next-state value is zero. When truncated by the time limit, the value of the episode's final observation is bootstrapped. In both cases, the GAE trace is cut so the next episode does not affect the advantage.
3. **Ratio and clipping.** In each minibatch, `ratio = exp(new_log_prob - rollout_log_prob)` is computed. The actor maximizes the minimum of `ratio * advantage` and `clip(ratio, 1 - ε, 1 + ε) * advantage`, with `ε = 0.2`. The rollout is reused for four epochs with minibatches of 64 transitions.
4. **Critic.** The regression target is `advantage + rollout_value` and remains fixed across all four epochs. Mean squared error is optimized with configurable value clipping.

We use `gamma=0.99`, `gae_lambda=0.98`, and running observation normalization with the environment's original rewards. The checkpoint saves the normalization statistics, and evaluation uses them frozen. [Lecture 10](docs/referencias/slides/RELUBA-clase-10.pptx) · [CleanRL](https://docs.cleanrl.dev/rl-algorithms/ppo/) · [Huang et al. (2022)](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) · [RL Baselines3 Zoo hyperparameters](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml)

## Installation

The project supports Python 3.10 to 3.12. It uses Gymnasium 1.2.3 to include `Reacher-v5`. Training explicitly configures vectorized `SAME_STEP` autoreset, uses `final_obs` for bootstrapping, and logs the raw return of each episode. [Autoreset in Gymnasium](https://farama.org/Vector-Autoreset-Mode)

With `uv` installed, run this command from the project root in PowerShell. To work with MountainCar only, you can omit `--extra experimentos`.

```powershell
uv sync --locked --python 3.12 --extra experimentos
```

## Usage

### 1. Train

```powershell
uv run --locked ppo.py --seed 1 --run-name mountaincar_seed1
```

With the default settings, 3,906 rollouts of 256 transitions are executed, for a total of 999,936 steps within the 1,000,000-step budget. Each run writes a checkpoint to `checkpoints/` and logs to `runs/`. Use a different name for each run to avoid mixing logs.

```powershell
uv run --locked tensorboard --logdir runs
```

### 2. Watch the agent play

```powershell
uv run --locked evaluate.py --checkpoint checkpoints/mountaincar_seed1.pt --episodes 3 --render
```

By default, evaluation chooses the most likely action. With `--stochastic`, it samples actions from the policy reproducibly using `--seed`.

### 3. Evaluate and plot comparison curve

```powershell
uv run --locked evaluate.py --checkpoint checkpoints/mountaincar_seed1.pt --episodes 50 --seed 100 --plot-run runs/mountaincar_seed1
```

## MountainCar-v0 Results

In the initial experiment, three models were trained on CPU with seeds 1, 2, and 3 and 999,936 steps per run (Python 3.12, PyTorch 2.15.0, Gymnasium 0.29.1). Each row uses the same 50 initial states, with evaluation seeds from 100 to 149. The standard deviation is computed over the returns of those episodes. The original checkpoints can also be evaluated with the current version of the project.

| Model | Policy | Mean return ± std | Episodes reaching the goal |
|---|---|---:|---:|
| PPO, seed 1 | Deterministic | −110.08 ± 25.09 | 50/50 |
| PPO, seed 2 | Deterministic | −107.08 ± 22.98 | 50/50 |
| PPO, seed 3 | Deterministic | −117.04 ± 29.25 | 50/50 |
| PPO, seed 1 | Stochastic | −110.32 ± 24.60 | 50/50 |
| Pretrained SB3 | Deterministic | −108.18 ± 22.71 | 50/50 |

For the last row, the SB3 checkpoint was loaded with Stable-Baselines3 2.3.2, and the observation normalization from its `vec_normalize.pkl` file was applied with frozen statistics. Actions were then selected with `predict(..., deterministic=True)`. [SB3 model and files, revision `8204e23`](https://huggingface.co/sb3/ppo-MountainCar-v0/tree/8204e23)

All three of our agents reached the goal in every evaluation episode. Seed 2 needed 1.1 fewer steps on average than the reference model, and seed 3 needed 8.9 more steps.

Seed 1 training was repeated with Gymnasium 1.2.3. The new checkpoint scored −110.12 ± 26.60 and reached the goal in 50/50 episodes under the same protocol.

The figure shows training with seed 1. Its moving average rises from −200 at the start to −113.96 over the last 50 training episodes. The orange line and band indicate the metric published by SB3 (−108.20 ± 8.16). [SB3 model card](https://huggingface.co/sb3/ppo-MountainCar-v0)

![PPO episode return curve and training diagnostics with seed 1](docs/mountaincar_seed1.png)

## Part 1.1 · MiniGrid-DoorKey-5x5-v0

The agent must pick up the key, open the door, and reach the green tile. We use the full 5×5 map, encoded as binary channels for wall, key, goal, agent, door, and open door. We add orientation and a flag indicating whether the agent is carrying the key. The seven actions and the environment reward are preserved; the reward is only given upon reaching the goal and decreases with the number of steps. The actor is categorical, as in MountainCar, and its objective includes an entropy bonus of 0.01 to encourage exploration. [MiniGrid DoorKey](https://minigrid.farama.org/environments/minigrid/DoorKeyEnv/)

~~~powershell
uv run --locked --extra experimentos ppo.py --env-id MiniGrid-DoorKey-5x5-v0 --seed 1 --run-name doorkey_seed1
uv run --locked --extra experimentos evaluate.py --checkpoint checkpoints/doorkey_seed1.pt --random-env MiniGrid-DoorKey-5x5-v0 --episodes 100 --seed 100 --plot-run runs/doorkey_seed1
~~~

CPU training with seed 1 and 499,712 steps. All policies in the table were evaluated on the same 100 boards, with seeds from 100 to 199.

| Policy | Mean return ± std | Episodes solved | Mean steps |
|---|---:|---:|---:|
| Deterministic PPO | 0.965 ± 0.006 | 100/100 | 9.9 |
| Stochastic PPO | 0.964 ± 0.007 | 100/100 | 10.0 |
| Uniform random | 0.036 ± 0.117 | 9/100 | 242.6 |

Mean return rose from 0.098 in the first 50 training episodes to 0.964 in the last 50. The orange band corresponds to the return published by SB3, 0.97 ± 0.01, obtained in its own evaluation. [SB3 reference model](https://huggingface.co/sb3/ppo-MiniGrid-DoorKey-5x5-v0)

![PPO return curve and diagnostics on MiniGrid-DoorKey-5x5-v0](docs/doorkey_seed1.png)

## Part 2 · Option B · Reacher-v5

We chose Reacher to study how PPO changes when the action space shifts from discrete to continuous. The arm receives two torques in the interval `[-1, 1]`. Each episode changes the target position and lasts 50 steps. The reward penalizes the distance from the fingertip to the target and the control effort. We report the return and the distance at the end of the episode. [Gymnasium Reacher](https://gymnasium.farama.org/environments/mujoco/reacher/)

The actor learns the mean of a diagonal Gaussian as a function of the observation and a trainable log standard deviation per joint. To compute the PPO ratio, the Gaussian sample and its joint log-probability are stored. The simulator receives the action clipped to the valid range. In deterministic evaluation, the actor's mean is applied. The rollout, GAE, and critic loss computation are the same as for discrete actions. [CleanRL, continuous PPO](https://docs.cleanrl.dev/rl-algorithms/ppo/#ppo_continuous_actionpy)

~~~powershell
uv run --locked --extra experimentos ppo.py --env-id Reacher-v5 --seed 1 --run-name reacher_seed1
uv run --locked --extra experimentos evaluate.py --checkpoint checkpoints/reacher_seed1.pt --random-env Reacher-v5 --episodes 100 --seed 100 --plot-run runs/reacher_seed1
~~~

CPU training with seed 1 and 999,424 steps. Evaluation uses seeds 100 to 199 for each policy. A final distance of up to 5 cm was used as the proximity threshold.

| Policy | Mean return ± std | Mean final distance ± std | Within 5 cm |
|---|---:|---:|---:|
| Deterministic PPO | −4.043 ± 1.565 | 2.48 ± 1.63 cm | 91/100 |
| Stochastic PPO | −4.124 ± 1.561 | 2.52 ± 1.65 cm | 90/100 |
| Uniform random | −42.801 ± 3.558 | 18.29 ± 8.37 cm | 5/100 |

Mean return rose from −59.76 in the first 50 training episodes to −4.05 in the last 50.

![Continuous PPO return curve and diagnostics on Reacher-v5](docs/reacher_seed1.png)

To watch an episode, run `evaluate.py` with the corresponding checkpoint, `--episodes 1 --render`, and the `experimentos` extra.
