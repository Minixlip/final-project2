from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from torch.utils.tensorboard import SummaryWriter

from rl_eval.config import ExperimentConfig, load_experiment_config
from rl_eval.envs.registry import ENVIRONMENT_SPECS
from rl_eval.paths import seed_root


def _apply_export_overrides(config: ExperimentConfig, *, root_dir: str | None = None) -> ExperimentConfig:
    if root_dir:
        config.output.root_dir = root_dir
    return config


def export_run_to_tensorboard(
    config: ExperimentConfig,
    *,
    seed: int,
    output_subdir: str = "manual_export",
) -> Path:
    run_dir = seed_root(config, seed)
    metrics_path = run_dir / "metrics.csv"
    eval_history_path = run_dir / "eval_history.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics file: {metrics_path}")
    if not eval_history_path.exists():
        raise FileNotFoundError(f"Missing eval history file: {eval_history_path}")

    metrics = pd.read_csv(metrics_path)
    eval_history = pd.read_csv(eval_history_path)
    writer_dir = run_dir / "tensorboard" / output_subdir
    writer_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(writer_dir))

    try:
        for row in metrics.itertuples(index=False):
            step = int(row.timestep)
            writer.add_scalar("custom/episode_reward", float(row.episode_reward), step)
            writer.add_scalar("custom/episode_length", float(row.episode_length), step)
            writer.add_scalar("custom/episode_success", float(row.success), step)
            writer.add_scalar("custom/episode_duration_seconds", float(row.duration_seconds), step)

        best_mean_reward = float("-inf")
        for row in eval_history.itertuples(index=False):
            step = int(row.timestep)
            writer.add_scalar("eval/mean_reward", float(row.mean_reward), step)
            writer.add_scalar("eval/std_reward", float(row.std_reward), step)
            writer.add_scalar("eval/success_rate", float(row.success_rate), step)
            writer.add_scalar("eval/mean_episode_length", float(row.mean_episode_length), step)
            writer.add_scalar("eval/reward_variance", float(row.reward_variance), step)
            best_mean_reward = max(best_mean_reward, float(row.mean_reward))
            writer.add_scalar("eval/best_mean_reward", best_mean_reward, step)
    finally:
        writer.flush()
        writer.close()

    return writer_dir


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Backfill TensorBoard scalars from CSV artifacts.")
    parser.add_argument("--config", default="configs/base.yaml", help="Path to the base YAML config.")
    parser.add_argument("--env", default=None, choices=sorted(ENVIRONMENT_SPECS), help="Environment id to export.")
    parser.add_argument("--seed", type=int, required=True, help="Seed directory to export, for example 29.")
    parser.add_argument("--root-dir", default=None, help="Override artifact root directory.")
    parser.add_argument(
        "--output-subdir",
        default="manual_export",
        help="Subdirectory inside the run tensorboard folder for the exported events.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    config = load_experiment_config(args.config, env_id=args.env)
    config = _apply_export_overrides(config, root_dir=args.root_dir)
    output_dir = export_run_to_tensorboard(config, seed=args.seed, output_subdir=args.output_subdir)
    print(output_dir)


if __name__ == "__main__":
    main()
