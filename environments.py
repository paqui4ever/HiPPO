"""Adaptación de observaciones y acciones para compartir el entrenador PPO."""

import gymnasium as gym
import numpy as np


DOORKEY = "MiniGrid-DoorKey-5x5-v0"
REACHER = "Reacher-v5"


class DoorKeyObservation(gym.ObservationWrapper):
    """Mapa completo con canales binarios y estado del agente."""

    def __init__(self, env: gym.Env) -> None:
        from minigrid.core.constants import OBJECT_TO_IDX, STATE_TO_IDX

        super().__init__(env)
        width, height, _ = env.observation_space["image"].shape
        self.object_ids = [OBJECT_TO_IDX[k] for k in ("wall", "key", "goal", "agent", "door")]
        self.open_state = STATE_TO_IDX["open"]
        self.direction_bits = np.eye(4, dtype=np.float32)
        map_features = width * height * (len(self.object_ids) + 1)
        self.observation_space = gym.spaces.Box(0, 1, (map_features + 5,), dtype=np.float32)

    def observation(self, obs: dict) -> np.ndarray:
        image = obs["image"]
        objects = image[..., 0, None] == self.object_ids
        open_door = objects[..., -1] & (image[..., 2] == self.open_state)
        direction = self.direction_bits[obs["direction"]]
        carrying_key = np.array([self.unwrapped.carrying is not None], dtype=np.float32)
        return np.concatenate((objects.ravel(), open_door.ravel(), direction, carrying_key))


def make_env(env_id: str, render_mode: str | None = None) -> gym.Env:
    if env_id == DOORKEY:
        # Importar MiniGrid registra sus entornos en Gymnasium.
        from minigrid.wrappers import FullyObsWrapper

        return DoorKeyObservation(FullyObsWrapper(gym.make(env_id, render_mode=render_mode)))

    env = gym.make(env_id, render_mode=render_mode)
    if isinstance(env.action_space, gym.spaces.Box):
        env = gym.wrappers.ClipAction(env)
    return env
