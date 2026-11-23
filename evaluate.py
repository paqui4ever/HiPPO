"""Evaluación, visualización en vivo y gráficos de entrenamiento."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import SCALARS, EventAccumulator

from environments import DOORKEY, REACHER, make_env
from ppo import ContinuousAgent, build_agent

# Media y desvío publicados en las fichas de modelos de SB3.
SB3_REFERENCES = {
    "MountainCar-v0": (-108.20, 8.16),
    DOORKEY: (0.97, 0.01),
}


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
    if episodes < 1:
        raise ValueError("La cantidad de episodios debe ser positiva")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved_args = ckpt["args"]
    env_id = saved_args["env_id"]
    obs_rms = ckpt.get("obs_rms")
    action_rng = torch.Generator().manual_seed(seed)

    with make_env(env_id, render_mode="human" if render else None) as env:
        agent = build_agent(env.observation_space, env.action_space)
        agent.load_state_dict(ckpt["model_state_dict"])
        agent.eval()

        @torch.inference_mode()
        def predict(obs: np.ndarray) -> int | np.ndarray:
            obs_t = torch.from_numpy(normalize_obs(obs, obs_rms)).unsqueeze(0)
            output = agent.actor(obs_t)
            if isinstance(agent, ContinuousAgent):
                if stochastic:
                    output = torch.normal(output, agent.log_std.exp(), generator=action_rng)
                return output.squeeze(0).numpy()
            if stochastic:
                return torch.multinomial(output.softmax(dim=-1), 1, generator=action_rng).item()
            return output.argmax(dim=-1).item()

        policy = "estocástica" if stochastic else "determinista"
        return evaluate_episodes(env, env_id, predict, episodes, seed, render, f"PPO {policy}")


def evaluate_episodes(
    env: gym.Env,
    env_id: str,
    predict: Callable[[np.ndarray], int | np.ndarray],
    episodes: int,
    seed: int,
    render: bool,
    label: str,
) -> tuple[list[float], list[int]]:
    returns: list[float] = []
    lengths: list[int] = []
    terminations = 0
    final_distances: list[float] = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        ep_return = 0.0
        ep_length = 0
        while True:
            obs, reward, terminated, truncated, _ = env.step(predict(obs))
            ep_return += float(reward)
            ep_length += 1
            if terminated or truncated:
                break

        returns.append(ep_return)
        lengths.append(ep_length)
        terminations += int(terminated)
        if env_id == REACHER:
            # Reacher-v5 codifica la diferencia planar punta-objetivo al final del vector.
            final_distances.append(float(np.linalg.norm(obs[-2:])))
        if render:
            print(f"Episodio {ep + 1}/{episodes}: retorno={ep_return:.3f}, pasos={ep_length}")

    mean_r = float(np.mean(returns))
    std_r = float(np.std(returns))
    mean_l = float(np.mean(lengths))
    print(f"\n{label} · {env_id} · {episodes} episodios")
    print(f"  Retorno medio: {mean_r:.3f} ± {std_r:.3f} ({mean_l:.1f} pasos en promedio)")
    if env_id in SB3_REFERENCES:
        mean_ref, std_ref = SB3_REFERENCES[env_id]
        print(f"  Meta: {terminations}/{episodes} episodios")
        print(f"  SB3 publicado: {mean_ref:.2f} ± {std_ref:.2f} (sb3/ppo-{env_id})")
    if final_distances:
        distances = np.asarray(final_distances) * 100
        print(f"  Distancia final: {distances.mean():.2f} ± {distances.std():.2f} cm")
        print(f"  A 5 cm o menos de la meta: {np.count_nonzero(distances <= 5)}/{episodes} episodios")
    return returns, lengths


def plot_tensorboard_run(run_dir: str, out_path: str | None, show: bool) -> None:
    acc = EventAccumulator(run_dir, size_guidance={SCALARS: 0})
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
    # El registro existente guarda env_id en la tabla Markdown de hiperparámetros.
    hyperparameters = "hyperparameters/text_summary"
    env_id = ""
    if hyperparameters in acc.Tags().get("tensors", []):
        summary = acc.Tensors(hyperparameters)[0].tensor_proto.string_val[0].decode("utf-8")
        for line in summary.splitlines():
            if line.startswith("|env_id|"):
                env_id = line.split("|")[2]
                break
    if env_id in SB3_REFERENCES:
        mean_ref, std_ref = SB3_REFERENCES[env_id]
        ax.axhline(
            mean_ref, color="tab:orange", linestyle="--", label="Media publicada de SB3"
        )
        ax.axhspan(
            mean_ref - std_ref,
            mean_ref + std_ref,
            color="tab:orange",
            alpha=0.15,
            label="SB3 ± un desvío estándar",
        )
    ax.set_title(f"Retorno por episodio · {env_id}" if env_id else "Retorno por episodio")
    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Retorno")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax2 = axes[1]
    if "losses/value_loss" in tags:
        evs = acc.Scalars("losses/value_loss")
        ax2.plot([e.step for e in evs], [e.value for e in evs], color="tab:blue", label="Value loss", alpha=0.8)
    ax2.set_title("Diagnósticos de entrenamiento")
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
    parser.add_argument("--random-env", help="Entorno para evaluar una política aleatoria")
    parser.add_argument("--episodes", type=int, default=20, help="Cantidad de episodios")
    parser.add_argument("--seed", type=int, default=100, help="Semilla inicial de evaluacion")
    parser.add_argument("--stochastic", action="store_true", help="Muestrear acciones de la política")
    parser.add_argument("--render", action="store_true", help="Abrir ventana para ver jugar al agente")
    parser.add_argument("--plot-run", type=str, default="", help="Directorio runs/<run_name> de TensorBoard")
    parser.add_argument("--out", type=str, default="", help="Ruta de salida para el grafico PNG")
    parser.add_argument("--show", action="store_true", help="Mostrar grafico en pantalla")
    args = parser.parse_args()

    if not (args.checkpoint or args.random_env or args.plot_run):
        parser.error("Especificá --checkpoint, --random-env y/o --plot-run")
    if (args.checkpoint or args.random_env) and args.episodes < 1:
        parser.error("--episodes debe ser positivo")

    if args.checkpoint:
        evaluate_checkpoint(
            checkpoint_path=args.checkpoint,
            episodes=args.episodes,
            seed=args.seed,
            stochastic=args.stochastic,
            render=args.render,
        )

    if args.random_env:
        with make_env(args.random_env, render_mode="human" if args.render else None) as env:
            space = env.unwrapped.action_space
            space.seed(args.seed)
            evaluate_episodes(
                env,
                args.random_env,
                lambda _: space.sample(),
                args.episodes,
                args.seed,
                args.render,
                "Política aleatoria",
            )

    if args.plot_run:
        plot_tensorboard_run(
            run_dir=args.plot_run,
            out_path=args.out or None,
            show=args.show,
        )


if __name__ == "__main__":
    main()
