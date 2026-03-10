from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import yaml


@dataclass
class ExperimentSection:
    name: str
    seeds: list[int]
    total_timesteps: int
    num_envs: int
    frame_stack: int
    checkpoint_freq: int
    device: str


@dataclass
class EnvSection:
    id: str
    distribution_mode: str
    train_start_level: int
    train_num_levels: int
    eval_start_level: int
    eval_num_levels: int
    resize_shape: list[int]


@dataclass
class PPOSection:
    learning_rate: float
    gamma: float
    gae_lambda: float
    clip_range: float
    ent_coef: float
    vf_coef: float
    n_steps: int
    batch_size: int
    n_epochs: int


@dataclass
class EvaluationSection:
    episodes: int
    eval_freq: int
    deterministic: bool
    convergence_fraction: float
    smoothing_window: int


@dataclass
class OutputSection:
    root_dir: str


@dataclass
class ExperimentConfig:
    experiment: ExperimentSection
    env: EnvSection
    ppo: PPOSection
    evaluation: EvaluationSection
    output: OutputSection
    config_sources: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def resolve_device(requested: str) -> str:
    requested = requested.lower()
    if requested == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return requested


def load_experiment_config(base_path: str | Path, env_id: str | None = None) -> ExperimentConfig:
    base_path = Path(base_path)
    merged = _load_yaml(base_path)
    sources = [str(base_path)]
    selected_env = env_id or merged.get("env", {}).get("id")

    if selected_env:
        env_path = base_path.with_name(f"{selected_env}.yaml")
        if env_path.exists():
            merged = _deep_merge(merged, _load_yaml(env_path))
            sources.append(str(env_path))

    config = ExperimentConfig(
        experiment=ExperimentSection(**merged["experiment"]),
        env=EnvSection(**merged["env"]),
        ppo=PPOSection(**merged["ppo"]),
        evaluation=EvaluationSection(**merged["evaluation"]),
        output=OutputSection(**merged["output"]),
        config_sources=sources,
    )
    config.experiment.device = resolve_device(config.experiment.device)
    return config


def save_config_snapshot(config: ExperimentConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config.to_dict(), handle, sort_keys=False)

