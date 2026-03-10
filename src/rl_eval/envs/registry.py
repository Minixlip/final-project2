from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import cv2
import gym as old_gym
import gymnasium as gym
import numpy as np
import procgen  # noqa: F401
import vizdoom.gymnasium_wrapper  # noqa: F401
from gymnasium import spaces
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecMonitor, VecTransposeImage

from rl_eval.config import ExperimentConfig


@dataclass(frozen=True)
class EnvironmentSpec:
    env_id: str
    source_id: str
    backend: str


ENVIRONMENT_SPECS: dict[str, EnvironmentSpec] = {
    "coinrun": EnvironmentSpec(env_id="coinrun", source_id="procgen:procgen-coinrun-v0", backend="procgen"),
    "doom_corridor": EnvironmentSpec(
        env_id="doom_corridor",
        source_id="VizdoomDeadlyCorridor-v1",
        backend="vizdoom",
    ),
    "jumper": EnvironmentSpec(env_id="jumper", source_id="procgen:procgen-jumper-v0", backend="procgen"),
}


def _convert_space(space: old_gym.Space) -> spaces.Space:
    if isinstance(space, old_gym.spaces.Box):
        return spaces.Box(low=space.low, high=space.high, shape=space.shape, dtype=space.dtype)
    if isinstance(space, old_gym.spaces.Discrete):
        return spaces.Discrete(space.n)
    raise TypeError(f"Unsupported Procgen space type: {type(space)!r}")


class OldGymCompatibilityWrapper(gym.Env[np.ndarray, int]):
    def __init__(self, env: old_gym.Env) -> None:
        super().__init__()
        self.env = env
        self.observation_space = _convert_space(env.observation_space)
        self.action_space = _convert_space(env.action_space)
        self.metadata = getattr(env, "metadata", {})

    @property
    def render_mode(self) -> str:
        return "rgb_array"

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        del options
        if seed is not None and hasattr(self.action_space, "seed"):
            self.action_space.seed(seed)
        try:
            observation = self.env.reset(seed=seed)
        except TypeError:
            observation = self.env.reset()
        if isinstance(observation, tuple):
            return observation
        return observation, {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        observation, reward, done, info = self.env.step(action)
        info = dict(info)
        truncated = bool(info.pop("TimeLimit.truncated", False))
        terminated = bool(done) and not truncated
        return observation, float(reward), terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if hasattr(self.env, "render"):
            return self.env.render()
        return None

    def close(self) -> None:
        self.env.close()


class ProcgenEpisodeWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, env_id: str) -> None:
        super().__init__(env)
        self.env_id = env_id
        self._episode_reward = 0.0
        self._episode_length = 0
        self._episode_success = 0
        self._started_at = time.perf_counter()
        self._last_frame: np.ndarray | None = None

    @property
    def render_mode(self) -> str:
        return "rgb_array"

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        self._episode_reward = 0.0
        self._episode_length = 0
        self._episode_success = 0
        self._started_at = time.perf_counter()
        observation, info = self.env.reset(seed=seed, options=options)
        self._last_frame = np.array(observation, copy=True)
        return observation, info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        observation, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        self._last_frame = np.array(observation, copy=True)
        self._episode_reward += float(reward)
        self._episode_length += 1
        if int(info.get("prev_level_complete", 0)) == 1:
            self._episode_success = 1
        info["success"] = self._episode_success
        if terminated or truncated:
            info["episode_metrics"] = {
                "episode_reward": self._episode_reward,
                "episode_length": self._episode_length,
                "success": self._episode_success,
                "duration_seconds": time.perf_counter() - self._started_at,
            }
        return observation, float(reward), terminated, truncated, info

    def render(self):
        if self._last_frame is None:
            return None
        return np.array(self._last_frame, copy=True)


class VizdoomEpisodeWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, env_id: str, resize_shape: tuple[int, int]) -> None:
        super().__init__(env)
        self.env_id = env_id
        self.resize_shape = resize_shape
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(resize_shape[1], resize_shape[0], 3),
            dtype=np.uint8,
        )
        self._episode_reward = 0.0
        self._episode_length = 0
        self._episode_success = 0
        self._started_at = time.perf_counter()
        self._last_frame: np.ndarray | None = None

    @property
    def render_mode(self) -> str:
        return "rgb_array"

    def _prepare_observation(self, observation: dict, info: dict) -> np.ndarray:
        screen = observation["screen"]
        health = float(observation["gamevariables"][0])
        info["health"] = health
        resized = cv2.resize(screen, self.resize_shape, interpolation=cv2.INTER_AREA)
        return resized.astype(np.uint8)

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        self._episode_reward = 0.0
        self._episode_length = 0
        self._episode_success = 0
        self._started_at = time.perf_counter()
        observation, info = self.env.reset(seed=seed, options=options)
        info = dict(info)
        prepared = self._prepare_observation(observation, info)
        self._last_frame = np.array(prepared, copy=True)
        return prepared, info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        observation, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        self._episode_reward += float(reward)
        self._episode_length += 1
        prepared = self._prepare_observation(observation, info)
        self._last_frame = np.array(prepared, copy=True)
        if (terminated or truncated) and info["health"] > 0:
            self._episode_success = 1
        info["success"] = self._episode_success
        if terminated or truncated:
            info["episode_metrics"] = {
                "episode_reward": self._episode_reward,
                "episode_length": self._episode_length,
                "success": self._episode_success,
                "duration_seconds": time.perf_counter() - self._started_at,
            }
        return prepared, float(reward), terminated, truncated, info

    def render(self):
        if self._last_frame is None:
            return None
        return np.array(self._last_frame, copy=True)


def get_environment_spec(env_id: str) -> EnvironmentSpec:
    try:
        return ENVIRONMENT_SPECS[env_id]
    except KeyError as exc:
        valid = ", ".join(sorted(ENVIRONMENT_SPECS))
        raise ValueError(f"Unsupported environment '{env_id}'. Expected one of: {valid}") from exc


def build_env(config: ExperimentConfig, seed: int, evaluation: bool = False) -> gym.Env:
    spec = get_environment_spec(config.env.id)
    if spec.backend == "procgen":
        start_level = config.env.eval_start_level if evaluation else config.env.train_start_level
        num_levels = config.env.eval_num_levels if evaluation else config.env.train_num_levels
        base_env = old_gym.make(
            spec.source_id,
            start_level=start_level,
            num_levels=num_levels,
            distribution_mode=config.env.distribution_mode,
        )
        env: gym.Env = OldGymCompatibilityWrapper(base_env)
        env = ProcgenEpisodeWrapper(env, env_id=config.env.id)
    else:
        base_env = gym.make(spec.source_id)
        env = VizdoomEpisodeWrapper(
            base_env,
            env_id=config.env.id,
            resize_shape=(config.env.resize_shape[0], config.env.resize_shape[1]),
        )
    env.reset(seed=seed)
    return env


def build_vec_env(
    config: ExperimentConfig,
    seed: int,
    evaluation: bool = False,
    num_envs: int | None = None,
):
    num_envs = num_envs or config.experiment.num_envs

    def make_env(rank: int) -> Callable[[], gym.Env]:
        return lambda: build_env(config, seed + rank, evaluation=evaluation)

    env = DummyVecEnv([make_env(rank) for rank in range(num_envs)])
    env = VecMonitor(env)
    env = VecTransposeImage(env)
    env = VecFrameStack(env, n_stack=config.experiment.frame_stack)
    return env
