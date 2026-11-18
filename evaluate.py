"""Evaluacion, visualizacion en vivo y graficos comparativos para PPO en MountainCar-v0."""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from ppo import Agent

# Referencia publicada en Hugging Face: sb3/ppo-MountainCar-v0 (1,000,000 timesteps)
SB3_REF_MEAN = -108.20
SB3_REF_STD = 8.16


def normalize_obs(obs: np.ndarray, obs_rms: dict | None, clip: float = 10.0) -> np.ndarray:
    if obs_rms is None:
        return obs.astype(np.float32)
    normed = (obs - obs_rms["mean"]) / np.sqrt(obs_rms["var"] + 1e-8)
    return np.clip(normed, -clip, clip).astype(np.float32)


def evaluate_checkpoint(
    checkpoint_path: str,
    episodes: int,
    seed: int,
    stochastic: bool,
    render: bool,
) -> tuple[list[float], list[int]]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved_args = ckpt["args"]
    env_id = saved_args["env_id"]
    obs_rms = ckpt.get("obs_rms")

    render_mode = "human" if render else None
    env = gym.make(env_id, render_mode=render_mode)
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(env.action_space.n)

    agent = Agent(obs_dim, act_dim)
    agent.load_state_dict(ckpt["model_state_dict"])
    agent.eval()

    returns: list[float] = []
    lengths: list[int] = []

    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep)
            done = False
            ep_return = 0.0
            ep_length = 0

            while not done:
                obs_t = torch.tensor(normalize_obs(obs, obs_rms), dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    logits = agent.actor(obs_t)
                    if stochastic:
                        action = torch.distributions.Categorical(logits=logits).sample().item()
                    else:
                        action = int(torch.argmax(logits, dim=-1).item())

                obs, reward, terminated, truncated, _ = env.step(action)
                ep_return += float(reward)
                ep_length += 1
                done = terminated or truncated

            returns.append(ep_return)
            lengths.append(ep_length)
            if render:
                print(f"Episodio {ep + 1}/{episodes}: retorno={ep_return:.1f}, pasos={ep_length}")
    finally:
        env.close()

    mean_r = float(np.mean(returns))
    std_r = float(np.std(returns))
    mean_l = float(np.mean(lengths))
    print(f"\nEvaluacion ({episodes} episodios, deterministic={not stochastic}):")
    print(f"  Nuestro PPO : {mean_r:.2f} +/- {std_r:.2f} (pasos promedio: {mean_l:.1f})")
    print(f"  SB3 Ref     : {SB3_REF_MEAN:.2f} +/- {SB3_REF_STD:.2f} (sb3/ppo-MountainCar-v0)")
    return returns, lengths


def plot_tensorboard_run(run_dir: str, out_path: str | None, show: bool) -> None:
    acc = EventAccumulator(run_dir)
    acc.Reload()
    tags = set(acc.Tags().get("scalars", []))

    if "charts/episodic_return" not in tags:
        raise RuntimeError(f"No se encontro 'charts/episodic_return' en {run_dir}")

    ret_events = acc.Scalars("charts/episodic_return")
    steps = np.array([e.step for e in ret_events])
    rets = np.array([e.value for e in ret_events])

    window = min(50, len(rets))
    smooth = np.convolve(rets, np.ones(window) / window, mode="valid") if window > 1 else rets
    smooth_steps = steps[window - 1 :] if window > 1 else steps

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.plot(steps, rets, alpha=0.2, color="tab:blue", label="Retorno por episodio")
    ax.plot(smooth_steps, smooth, color="tab:blue", linewidth=2, label=f"Media movil ({window})")
    ax.axhline(SB3_REF_MEAN, color="tab:orange", linestyle="--", label="SB3 Ref (-108.20)")
    ax.axhspan(
        SB3_REF_MEAN - SB3_REF_STD,
        SB3_REF_MEAN + SB3_REF_STD,
        color="tab:orange",
        alpha=0.15,
        label="SB3 +/- std (8.16)",
    )
    ax.set_title("MountainCar-v0: Retorno episodico")
    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Retorno")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax2 = axes[1]
    if "losses/value_loss" in tags:
        evs = acc.Scalars("losses/value_loss")
        ax2.plot([e.step for e in evs], [e.value for e in evs], color="tab:blue", label="Value loss", alpha=0.8)
    ax2.set_title("Diagnosticos de entrenamiento")
    ax2.set_xlabel("Timesteps")
    ax2.set_ylabel("Value loss", color="tab:blue")
    ax2.grid(alpha=0.3)

    ax2_r = ax2.twinx()
    for tag, label, color in [
        ("losses/policy_loss", "Policy loss", "tab:orange"),
        ("losses/clipfrac", "Clip fraction", "tab:green"),
    ]:
        if tag in tags:
            evs = acc.Scalars(tag)
            ax2_r.plot([e.step for e in evs], [e.value for e in evs], color=color, label=label, alpha=0.8)
    ax2_r.set_ylabel("Policy loss / Clip fraction")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper right")

    fig.tight_layout()
    target = Path(out_path) if out_path else Path(run_dir) / "learning_curve.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150)
    print(f"Grafico guardado en: {target}")
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluar, ver jugar y graficar PPO")
    parser.add_argument("--checkpoint", type=str, default="", help="Ruta al archivo .pt guardado")
    parser.add_argument("--episodes", type=int, default=20, help="Cantidad de episodios")
    parser.add_argument("--seed", type=int, default=100, help="Semilla inicial de evaluacion")
    parser.add_argument("--stochastic", action="store_true", help="Muestrear acciones en vez de argmax")
    parser.add_argument("--render", action="store_true", help="Abrir ventana para ver jugar al agente")
    parser.add_argument("--plot-run", type=str, default="", help="Directorio runs/<run_name> de TensorBoard")
    parser.add_argument("--out", type=str, default="", help="Ruta de salida para el grafico PNG")
    parser.add_argument("--show", action="store_true", help="Mostrar grafico en pantalla")
    args = parser.parse_args()

    if not args.checkpoint and not args.plot_run:
        parser.error("Especifica --checkpoint y/o --plot-run")

    if args.checkpoint:
        evaluate_checkpoint(
            checkpoint_path=args.checkpoint,
            episodes=args.episodes,
            seed=args.seed,
            stochastic=args.stochastic,
            render=args.render,
        )

    if args.plot_run:
        plot_tensorboard_run(
            run_dir=args.plot_run,
            out_path=args.out or None,
            show=args.show,
        )


if __name__ == "__main__":
    main()
