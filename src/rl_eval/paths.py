from __future__ import annotations

from pathlib import Path

from rl_eval.config import ExperimentConfig


def experiment_root(config: ExperimentConfig) -> Path:
    return Path(config.output.root_dir) / config.experiment.name


def env_root(config: ExperimentConfig) -> Path:
    return experiment_root(config) / config.env.id


def seed_root(config: ExperimentConfig, seed: int) -> Path:
    return env_root(config) / f"seed_{seed}"


def ensure_run_dir(config: ExperimentConfig, seed: int) -> Path:
    run_dir = seed_root(config, seed)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "tensorboard").mkdir(parents=True, exist_ok=True)
    return run_dir


def comparison_root(config: ExperimentConfig) -> Path:
    path = experiment_root(config) / "comparison"
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_model_path(run_dir: Path, preferred_name: str = "best_model.zip") -> Path:
    preferred = run_dir / preferred_name
    if preferred.exists():
        return preferred
    fallback = run_dir / "model.zip"
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"No model checkpoint found in {run_dir}")

