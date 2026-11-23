"""PPO discreto y continuo con rollouts vectorizados."""

from __future__ import annotations

import argparse
import os
import random
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical, Independent, Normal
from torch.utils.tensorboard import SummaryWriter

from environments import DOORKEY, REACHER, make_env


@dataclass
class Args:
    env_id: str = "MountainCar-v0"
    seed: int = 1
    total_timesteps: int = 1_000_000
    learning_rate: float = 3e-4
    num_envs: int = 16
    num_steps: int = 16
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.98
    num_minibatches: int = 4
    update_epochs: int = 4
    norm_adv: bool = True
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    normalize_obs: bool = True
    bootstrap_truncation: bool = True
    torch_deterministic: bool = True
    cuda: bool = False
    save_dir: str = "checkpoints"
    run_name: str = ""

    @property
    def batch_size(self) -> int:
        return self.num_envs * self.num_steps


ENV_DEFAULTS = {
    DOORKEY: {
        "total_timesteps": 500_000,
        "num_steps": 128,
        "num_minibatches": 8,
        "gae_lambda": 0.95,
        "ent_coef": 0.01,
        "normalize_obs": False,
        "clip_vloss": False,
    },
    REACHER: {
        "num_steps": 128,
        "num_minibatches": 16,
        "gae_lambda": 0.95,
        "update_epochs": 10,
        "clip_vloss": False,
    },
}


def parse_args() -> Args:
    defaults = asdict(Args())
    parser = argparse.ArgumentParser(description="Entrenar PPO con acciones discretas o continuas")
    for field_name, default_val in defaults.items():
        flag = f"--{field_name.replace('_', '-')}"
        if isinstance(default_val, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS)
        else:
            parser.add_argument(flag, type=type(default_val), default=argparse.SUPPRESS)
    overrides = vars(parser.parse_args())
    env_id = overrides.get("env_id", defaults["env_id"])
    args = Args(**(defaults | ENV_DEFAULTS.get(env_id, {}) | overrides))
    if min(args.num_envs, args.num_steps, args.num_minibatches, args.update_epochs) < 1:
        parser.error(
            "--num-envs, --num-steps, --num-minibatches y --update-epochs deben ser positivos"
        )
    if args.num_minibatches > args.batch_size:
        parser.error("--num-minibatches no puede superar num_envs * num_steps")
    if args.total_timesteps < args.batch_size:
        parser.error("--total-timesteps debe alcanzar para al menos un rollout completo")
    return args


class RunningMeanStd:
    """Normalizador incremental de observaciones (media y varianza por dimension)."""

    def __init__(self, shape: tuple[int, ...], epsilon: float = 1e-4) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray) -> None:
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count

        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        normed = (x - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(normed, -clip, clip).astype(np.float32)

    def state_dict(self) -> dict[str, object]:
        return {"mean": self.mean, "var": self.var, "count": float(self.count)}


def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    """Actor-Critico con capas ocultas Tanh e inicializacion ortogonal."""

    def __init__(self, obs_dim: int, act_dim: int) -> None:
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        self.actor = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, act_dim), std=0.01),
        )

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x)

    def distribution(self, x: torch.Tensor) -> Categorical | Independent:
        return Categorical(logits=self.actor(x))

    def get_action_and_value(
        self, x: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        policy = self.distribution(x)
        if action is None:
            action = policy.sample()
        return action, policy.log_prob(action), policy.entropy(), self.critic(x)


class ContinuousAgent(Agent):
    """Gaussiana diagonal con media dependiente del estado y desvío entrenable."""

    def __init__(self, obs_dim: int, act_dim: int) -> None:
        super().__init__(obs_dim, act_dim)
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def distribution(self, x: torch.Tensor) -> Independent:
        return Independent(Normal(self.actor(x), self.log_std.exp()), 1)


def build_agent(obs_space: gym.spaces.Space, action_space: gym.spaces.Space) -> Agent:
    if not isinstance(obs_space, gym.spaces.Box) or len(obs_space.shape) != 1:
        raise ValueError("PPO requiere observaciones Box unidimensionales")
    if isinstance(action_space, gym.spaces.Discrete):
        return Agent(obs_space.shape[0], int(action_space.n))
    if isinstance(action_space, gym.spaces.Box) and len(action_space.shape) == 1:
        return ContinuousAgent(obs_space.shape[0], action_space.shape[0])
    raise ValueError("PPO admite acciones Discrete o Box unidimensionales")


def set_seed(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = deterministic


def main() -> None:
    args = parse_args()
    set_seed(args.seed, args.torch_deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    if device.type == "cpu":
        # La MLP y los minibatches son chicos. Paralelizarlos cuesta más que calcularlos.
        torch.set_num_threads(1)

    run_name = args.run_name or f"{args.env_id}__ppo__seed{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n"
        + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()),
    )

    # 1. Entornos vectorizados y normalizacion de observaciones
    # SAME_STEP devuelve la observación del reset y conserva la final en infos.
    envs = gym.vector.SyncVectorEnv(
        [lambda: make_env(args.env_id) for _ in range(args.num_envs)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    obs_shape = envs.single_observation_space.shape
    action_space = envs.single_action_space
    action_shape = action_space.shape
    action_dtype = torch.long if isinstance(action_space, gym.spaces.Discrete) else torch.float32
    obs_rms = RunningMeanStd(obs_shape) if args.normalize_obs else None

    def norm_obs(raw: np.ndarray, update: bool = False) -> np.ndarray:
        if obs_rms is None:
            return raw.astype(np.float32)
        if update:
            obs_rms.update(raw)
        return obs_rms.normalize(raw)

    agent = build_agent(envs.single_observation_space, action_space).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    # Buffers del rollout
    obs = torch.zeros((args.num_steps, args.num_envs) + obs_shape, device=device)
    actions = torch.zeros(
        (args.num_steps, args.num_envs) + action_shape, dtype=action_dtype, device=device
    )
    logprobs = torch.zeros((args.num_steps, args.num_envs), device=device)
    rewards = torch.zeros((args.num_steps, args.num_envs), device=device)
    dones = torch.zeros((args.num_steps, args.num_envs), device=device)
    values = torch.zeros((args.num_steps, args.num_envs), device=device)

    global_step = 0
    start_time = time.time()
    raw_obs, _ = envs.reset(seed=args.seed)
    next_obs = torch.tensor(norm_obs(raw_obs, update=True), device=device)
    next_done = torch.zeros(args.num_envs, device=device)
    num_updates = args.total_timesteps // args.batch_size
    recent_returns: deque[float] = deque(maxlen=50)
    episode_returns = np.zeros(args.num_envs)
    episode_lengths = np.zeros(args.num_envs, dtype=int)

    for update in range(1, num_updates + 1):
        if args.anneal_lr:
            frac = 1.0 - (update - 1.0) / num_updates
            optimizer.param_groups[0]["lr"] = frac * args.learning_rate

        # 2. Rollout: recolectar num_steps transiciones en num_envs entornos
        for step in range(args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            raw_next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
            next_done_np = np.logical_or(terminations, truncations)
            rewards[step] = torch.tensor(reward, dtype=torch.float32, device=device)

            # Bootstrap del valor cuando un episodio se trunca por TimeLimit (sin terminar)
            truncated_only = np.flatnonzero(truncations & ~terminations)
            if args.bootstrap_truncation and truncated_only.size:
                final_obs_np = norm_obs(np.stack(infos["final_obs"][truncated_only]))
                with torch.no_grad():
                    final_obs = torch.tensor(final_obs_np, device=device)
                    terminal_values = agent.get_value(final_obs).flatten()
                rewards[step, truncated_only] += args.gamma * terminal_values

            next_obs = torch.tensor(norm_obs(raw_next_obs, update=True), device=device)
            next_done = torch.tensor(next_done_np, dtype=torch.float32, device=device)

            # La métrica usa recompensas crudas, antes de sumar el bootstrap.
            episode_returns += reward
            episode_lengths += 1
            for idx in np.flatnonzero(next_done_np):
                recent_returns.append(float(episode_returns[idx]))
                writer.add_scalar("charts/episodic_return", episode_returns[idx], global_step)
                writer.add_scalar("charts/episodic_length", episode_lengths[idx], global_step)
                episode_returns[idx] = 0
                episode_lengths[idx] = 0

        # 3. GAE hacia atrás. La máscara corta la traza al terminar o truncar.
        # En un truncamiento, la recompensa ya incluye gamma * V(observación final).
        with torch.no_grad():
            next_value = agent.get_value(next_obs).flatten()
            advantages = torch.zeros_like(rewards, device=device)
            lastgaelam = 0.0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = (
                    delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                )
            returns = advantages + values  # Target fijo del crítico para todas las épocas.

        # Aplanar batch (num_steps * num_envs, ...)
        b_obs = obs.reshape((-1,) + obs_shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + action_shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # 4. Optimizacion PPO: ratio, clip y perdida del critico
        b_inds = np.arange(args.batch_size)
        clipfracs = []
        for _ in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for mb_inds in np.array_split(b_inds, args.num_minibatches):
                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    b_obs[mb_inds], b_actions[mb_inds]
                )
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs.append(((ratio - 1.0).abs() > args.clip_coef).float().mean().item())

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv and len(mb_inds) > 1:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (
                        mb_advantages.std() + 1e-8
                    )

                # Perdida de politica (clipped surrogate objective)
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(
                    ratio, 1 - args.clip_coef, 1 + args.clip_coef
                )
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Perdida del critico (MSE con value clipping opcional)
                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds], -args.clip_coef, args.clip_coef
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + args.vf_coef * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

        # Metricas de diagnostico
        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
        sps = int(global_step / (time.time() - start_time))

        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("losses/clipfrac", float(np.mean(clipfracs)), global_step)
        writer.add_scalar("losses/explained_variance", float(explained_var), global_step)
        writer.add_scalar("charts/SPS", sps, global_step)

        if update % max(1, num_updates // 20) == 0 or update == num_updates:
            mean_ret = np.mean(recent_returns) if recent_returns else float("nan")
            print(
                f"update={update}/{num_updates} step={global_step} "
                f"mean_return(50)={mean_ret:.2f} sps={sps}"
            )

    envs.close()
    writer.close()

    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = Path(args.save_dir) / f"{run_name}.pt"
    torch.save(
        {
            "model_state_dict": agent.state_dict(),
            "obs_rms": obs_rms.state_dict() if obs_rms is not None else None,
            "args": vars(args),
            "run_name": run_name,
        },
        ckpt_path,
    )
    print(f"Checkpoint guardado en: {ckpt_path}")


if __name__ == "__main__":
    main()
