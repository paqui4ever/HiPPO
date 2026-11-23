# tp-ppo — PPO discreto y continuo (Grupo 14)

Implementación de **Proximal Policy Optimization (PPO)** en PyTorch para `MountainCar-v0`, el entorno asignado al grupo 14. El agente observa posición y velocidad y elige entre empujar a la izquierda, dejar de empujar o empujar a la derecha. Recibe −1 por paso y tiene un límite de 200 pasos, así que un retorno menos negativo indica que llegó antes a la meta. [Enunciado](tp_ppo.pdf) · [Gymnasium](https://gymnasium.farama.org/v0.29.0/environments/classic_control/mountain_car/)

## Punto 1 · Implementación en MountainCar-v0

1. **Rollout.** El actor y el crítico son MLP separadas, con dos capas ocultas de 64 unidades y activación `Tanh`. Con la política fija, el actor muestrea acciones de una distribución categórica durante 16 pasos en cada uno de los 16 entornos. Por cada transición se guardan la observación normalizada, la acción, su log-probabilidad, la recompensa y la estimación del crítico.
2. **Ventaja con GAE.** Se calculan hacia atrás los errores TD y sus sumas con decaimiento `gamma * gae_lambda`. Al alcanzar la meta, el valor del estado siguiente es cero. Al truncar por el límite de tiempo, se incorpora el valor de la última observación del episodio. En ambos casos se corta la traza de GAE para que el siguiente episodio no afecte la ventaja.
3. **Ratio y clipping.** En cada minibatch se calcula `ratio = exp(log_prob_nueva - log_prob_rollout)`. El actor maximiza el mínimo entre `ratio * ventaja` y `clip(ratio, 1 - ε, 1 + ε) * ventaja`, con `ε = 0.2`. Se reutiliza el rollout durante cuatro épocas con minibatches de 64 transiciones.
4. **Crítico.** El objetivo de regresión es `ventaja + valor_rollout` y se mantiene fijo durante las cuatro épocas. Se optimiza el error cuadrático con recorte de valor configurable.

Se usan `gamma=0.99`, `gae_lambda=0.98` y normalización incremental de observaciones con las recompensas originales del entorno. El checkpoint guarda las estadísticas de normalización y la evaluación las usa congeladas. [Clase 10](docs/referencias/slides/RELUBA-clase-10.pptx) · [CleanRL](https://docs.cleanrl.dev/rl-algorithms/ppo/) · [Huang et al. (2022)](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) · [Hiperparámetros de RL Baselines3 Zoo](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml)

## Instalación

El proyecto admite Python 3.10 a 3.12. Usa Gymnasium 1.2.3 para incluir `Reacher-v5`. El entrenamiento configura explícitamente el autoreset vectorizado `SAME_STEP`, usa `final_obs` para el bootstrap y registra el retorno crudo de cada episodio. [Autoreset en Gymnasium](https://farama.org/Vector-Autoreset-Mode)

Con `uv` instalado, ejecutá este comando desde la raíz del proyecto en PowerShell. Para trabajar solo con MountainCar podés omitir `--extra experimentos`.

```powershell
uv sync --locked --python 3.12 --extra experimentos
```

## Uso

### 1. Entrenar

```powershell
uv run --locked ppo.py --seed 1 --run-name mountaincar_seed1
```

Con los valores predeterminados se ejecutan 3.906 rollouts de 256 transiciones, para un total de 999.936 pasos dentro del presupuesto de 1.000.000. Cada corrida escribe un checkpoint en `checkpoints/` y logs en `runs/`. Usá un nombre distinto para cada corrida para evitar mezclar logs.

```powershell
uv run --locked tensorboard --logdir runs
```

### 2. Ver jugar al agente

```powershell
uv run --locked evaluate.py --checkpoint checkpoints/mountaincar_seed1.pt --episodes 3 --render
```

La evaluación elige por defecto la acción más probable. Con `--stochastic`, muestrea acciones de la política de forma reproducible con `--seed`.

### 3. Evaluar y graficar curva comparativa

```powershell
uv run --locked evaluate.py --checkpoint checkpoints/mountaincar_seed1.pt --episodes 50 --seed 100 --plot-run runs/mountaincar_seed1
```

## Resultados en MountainCar-v0

En el experimento inicial se entrenaron tres modelos en CPU, con semillas 1, 2 y 3 y 999.936 pasos por corrida (Python 3.12, PyTorch 2.15.0, Gymnasium 0.29.1). Cada fila usa los mismos 50 estados iniciales, con semillas de evaluación de 100 a 149. El desvío estándar se calcula sobre los retornos de esos episodios. Los checkpoints originales también se pueden evaluar con la versión actual del proyecto.

| Modelo | Política | Retorno medio ± desvío | Episodios que llegaron a la meta |
|---|---|---:|---:|
| PPO, semilla 1 | Determinista | −110,08 ± 25,09 | 50/50 |
| PPO, semilla 2 | Determinista | −107,08 ± 22,98 | 50/50 |
| PPO, semilla 3 | Determinista | −117,04 ± 29,25 | 50/50 |
| PPO, semilla 1 | Estocástica | −110,32 ± 24,60 | 50/50 |
| SB3 preentrenado | Determinista | −108,18 ± 22,71 | 50/50 |

Para la última fila se cargó el checkpoint de SB3 con Stable-Baselines3 2.3.2 y se aplicó la normalización de observaciones de su archivo `vec_normalize.pkl` con estadísticas congeladas. Después se eligió la acción con `predict(..., deterministic=True)`. [Modelo y archivos de SB3, revisión `8204e23`](https://huggingface.co/sb3/ppo-MountainCar-v0/tree/8204e23)

Los tres agentes propios llegaron a la meta en todos los episodios de evaluación. La semilla 2 necesitó en promedio 1,1 pasos menos que el modelo de referencia y la semilla 3 necesitó 8,9 pasos más.

Con Gymnasium 1.2.3 se repitió el entrenamiento de la semilla 1. El nuevo checkpoint obtuvo −110,12 ± 26,60 y llegó a la meta en 50/50 episodios con el mismo protocolo.

La figura muestra el entrenamiento con semilla 1. Su media móvil pasa de −200 al inicio a −113,96 en los últimos 50 episodios del entrenamiento. La línea y la banda naranjas indican la métrica publicada por SB3 (−108,20 ± 8,16). [Ficha del modelo de SB3](https://huggingface.co/sb3/ppo-MountainCar-v0)

![Curva de retorno por episodio y diagnósticos de entrenamiento de PPO con semilla 1](docs/mountaincar_seed1.png)

## Punto 1.1 · MiniGrid-DoorKey-5x5-v0

El agente tiene que recoger la llave, abrir la puerta y llegar a la casilla verde. Usamos el mapa completo de 5×5, codificado en canales binarios de pared, llave, meta, agente, puerta y puerta abierta. Agregamos la orientación y un indicador de si lleva la llave. Se conservan las siete acciones y la recompensa del entorno, que llega únicamente al alcanzar la meta y decrece con la cantidad de pasos. El actor es categórico, como en MountainCar, y su objetivo incluye un bono de entropía de 0,01 para favorecer la exploración. [MiniGrid DoorKey](https://minigrid.farama.org/environments/minigrid/DoorKeyEnv/)

~~~powershell
uv run --locked --extra experimentos ppo.py --env-id MiniGrid-DoorKey-5x5-v0 --seed 1 --run-name doorkey_seed1
uv run --locked --extra experimentos evaluate.py --checkpoint checkpoints/doorkey_seed1.pt --random-env MiniGrid-DoorKey-5x5-v0 --episodes 100 --seed 100 --plot-run runs/doorkey_seed1
~~~

Entrenamiento en CPU con semilla 1 y 499.712 pasos. Todas las políticas de la tabla se evaluaron sobre los mismos 100 tableros, con semillas de 100 a 199.

| Política | Retorno medio ± desvío | Episodios resueltos | Pasos medios |
|---|---:|---:|---:|
| PPO determinista | 0,965 ± 0,006 | 100/100 | 9,9 |
| PPO estocástica | 0,964 ± 0,007 | 100/100 | 10,0 |
| Aleatoria uniforme | 0,036 ± 0,117 | 9/100 | 242,6 |

El retorno medio pasó de 0,098 en los primeros 50 episodios de entrenamiento a 0,964 en los últimos 50. La banda naranja corresponde al retorno publicado por SB3, 0,97 ± 0,01, obtenido en su propia evaluación. [Modelo de referencia de SB3](https://huggingface.co/sb3/ppo-MiniGrid-DoorKey-5x5-v0)

![Curva de retorno y diagnósticos de PPO sobre MiniGrid-DoorKey-5x5-v0](docs/doorkey_seed1.png)

## Punto 2 · Opción B · Reacher-v5

Elegimos Reacher para estudiar cómo cambia PPO cuando la acción pasa de discreta a continua. El brazo recibe dos torques en el intervalo `[-1, 1]`. Cada episodio cambia la posición del objetivo y dura 50 pasos. La recompensa penaliza la distancia de la punta al objetivo y el esfuerzo de control. Reportamos el retorno y la distancia al final del episodio. [Gymnasium Reacher](https://gymnasium.farama.org/environments/mujoco/reacher/)

El actor aprende la media de una gaussiana diagonal en función de la observación y un log-desvío entrenable por articulación. Para calcular el ratio de PPO se guardan la muestra gaussiana y su log-probabilidad conjunta. El simulador recibe la acción recortada al intervalo válido. En evaluación determinista se aplica la media del actor. El rollout, GAE y el cálculo de la pérdida del crítico son los mismos que para las acciones discretas. [CleanRL, PPO continuo](https://docs.cleanrl.dev/rl-algorithms/ppo/#ppo_continuous_actionpy)

~~~powershell
uv run --locked --extra experimentos ppo.py --env-id Reacher-v5 --seed 1 --run-name reacher_seed1
uv run --locked --extra experimentos evaluate.py --checkpoint checkpoints/reacher_seed1.pt --random-env Reacher-v5 --episodes 100 --seed 100 --plot-run runs/reacher_seed1
~~~

Entrenamiento en CPU con semilla 1 y 999.424 pasos. La evaluación usa las semillas 100 a 199 para cada política. Se tomó una distancia final de hasta 5 cm como criterio de proximidad.

| Política | Retorno medio ± desvío | Distancia final media ± desvío | A 5 cm o menos |
|---|---:|---:|---:|
| PPO determinista | −4,043 ± 1,565 | 2,48 ± 1,63 cm | 91/100 |
| PPO estocástica | −4,124 ± 1,561 | 2,52 ± 1,65 cm | 90/100 |
| Aleatoria uniforme | −42,801 ± 3,558 | 18,29 ± 8,37 cm | 5/100 |

El retorno medio pasó de −59,76 en los primeros 50 episodios de entrenamiento a −4,05 en los últimos 50.

![Curva de retorno y diagnósticos de PPO continuo sobre Reacher-v5](docs/reacher_seed1.png)

Para ver un episodio, ejecutá `evaluate.py` con el checkpoint correspondiente, `--episodes 1 --render` y el extra `experimentos`.
