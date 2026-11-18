# tp-ppo — Implementación mínima de PPO (Grupo 14)

Implementación minimalista y comentada de **Proximal Policy Optimization (PPO)** sobre `MountainCar-v0` (grupo par), siguiendo [`cleanrl/ppo.py`](https://docs.cleanrl.dev/rl-algorithms/ppo/), *The 37 Implementation Details of PPO* (Huang et al., 2022) y los hiperparámetros afinados de `rl-baselines3-zoo` (`hyperparams/ppo.yml`).

## Estructura

- `pyproject.toml`: dependencias mínimas (`torch`, `gymnasium[classic-control]==0.29.1`, `numpy<2`, `tensorboard`, `matplotlib`).
- `ppo.py`: entrenamiento PPO autocontenido con bloques explícitos:
  1. Entornos vectorizados (`SyncVectorEnv`) + normalización incremental de observaciones (`RunningMeanStd`).
  2. Actor-Crítico MLP (`64 -> 64`, `Tanh`) con inicialización ortogonal.
  3. Recolección de rollouts (`num_envs=16`, `num_steps=16`) y bootstrap de truncamientos por `TimeLimit`.
  4. Cálculo de ventajas con **GAE** (`gamma=0.99`, `gae_lambda=0.98`).
  5. Actualización PPO con **ratio**, **clipped surrogate objective** (`clip_coef=0.2`), pérdida del **crítico** y logging en **TensorBoard**.
- `evaluate.py`: evaluación numérica, visualización en vivo con `pygame` (`--render`) y generación de curvas comparativas desde TensorBoard.

## Instalación

Requiere Python `3.10–3.12` (por compatibilidad con `gymnasium==0.29.1`) y `uv`:

```bash
python -m uv sync --python 3.12
```

## Uso

### 1. Entrenar

```bash
.\.venv\Scripts\python.exe ppo.py --seed 1 --run-name mountaincar_seed1
```

Para inspeccionar las métricas en TensorBoard:

```bash
.\.venv\Scripts\tensorboard.exe --logdir runs
```

### 2. Ver jugar al agente

```bash
.\.venv\Scripts\python.exe evaluate.py --checkpoint checkpoints/mountaincar_seed1.pt --episodes 3 --render
```

*(Usar `--stochastic` para muestrear acciones en vez de elegir la acción `argmax` determinística.)*

### 3. Evaluar y graficar curva comparativa

```bash
.\.venv\Scripts\python.exe evaluate.py --checkpoint checkpoints/mountaincar_seed1.pt --episodes 50 --seed 100 --plot-run runs/mountaincar_seed1
```

## Resultados observados (`MountainCar-v0`, 1.000.000 timesteps)

Evaluación sobre 50 episodios (`seed=100`):

| Modelo | Retorno medio ± desvío |
|---|---|
| Nuestro PPO (determinístico) | `-105.78 ± 22.11` |
| Nuestro PPO (estocástico) | `-111.72 ± 27.21` |
| Referencia `sb3/ppo-MountainCar-v0` | `-108.20 ± 8.16` |
