from pathlib import Path

import numpy as np

from rl_eval.config import load_experiment_config
from rl_eval.envs.registry import build_env


BASE_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"


def test_env_reset_and_step_shapes():
    for env_id in ["coinrun", "doom_corridor", "jumper"]:
        config = load_experiment_config(BASE_CONFIG, env_id=env_id)
        env = build_env(config, seed=7, evaluation=False)
        observation, info = env.reset(seed=7)
        assert observation.shape == (64, 64, 3)
        assert observation.dtype == np.uint8
        observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert observation.shape == (64, 64, 3)
        assert isinstance(float(reward), float)
        assert "success" in info
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        env.close()

