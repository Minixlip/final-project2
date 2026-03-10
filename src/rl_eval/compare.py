from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from rl_eval.config import ExperimentConfig, load_experiment_config
from rl_eval.paths import comparison_root, experiment_root


def _load_metrics(experiment_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics_frames: list[pd.DataFrame] = []
    summary_rows: list[dict] = []
    for metrics_path in experiment_dir.glob("*/*/metrics.csv"):
        metrics_frames.append(pd.read_csv(metrics_path))
    for summary_path in experiment_dir.glob("*/*/summary.json"):
        with summary_path.open("r", encoding="utf-8") as handle:
            summary_rows.append(json.load(handle))
    if not metrics_frames:
        raise FileNotFoundError(f"No metrics.csv files found under {experiment_dir}")
    if not summary_rows:
        raise FileNotFoundError(f"No summary.json files found under {experiment_dir}")
    return pd.concat(metrics_frames, ignore_index=True), pd.DataFrame(summary_rows)


def _compute_convergence(frame: pd.DataFrame, smoothing_window: int, fraction: float) -> pd.DataFrame:
    rows = []
    grouped = frame.sort_values("timestep").groupby(["env_id", "seed"], sort=False)
    for (env_id, seed), group in grouped:
        smoothed = group["episode_reward"].rolling(window=smoothing_window, min_periods=1).mean()
        threshold = smoothed.max() * fraction
        matching = group.loc[smoothed >= threshold, "timestep"]
        convergence_step = int(matching.iloc[0]) if not matching.empty else int(group["timestep"].max())
        rows.append({"env_id": env_id, "seed": seed, "convergence_step": convergence_step})
    return pd.DataFrame(rows)


def _plot_reward_curves(metrics: pd.DataFrame, out_dir: Path, smoothing_window: int) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    for (env_id, seed), group in metrics.sort_values("timestep").groupby(["env_id", "seed"], sort=False):
        smoothed = group["episode_reward"].rolling(window=smoothing_window, min_periods=1).mean()
        ax.plot(group["timestep"], smoothed, alpha=0.35, label=f"{env_id}-seed{seed}")
    ax.set_title("Smoothed Training Reward")
    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Reward")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "reward_curves.png")
    plt.close(fig)


def _plot_bar(summary: pd.DataFrame, value_column: str, out_path: Path, title: str, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    yerr = summary[f"{value_column}_std"] if f"{value_column}_std" in summary.columns else None
    ax.bar(summary["env_id"], summary[value_column], yerr=yerr)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_comparison(config: ExperimentConfig) -> Path:
    experiment_dir = experiment_root(config)
    metrics, summaries = _load_metrics(experiment_dir)
    convergence = _compute_convergence(
        metrics,
        smoothing_window=config.evaluation.smoothing_window,
        fraction=config.evaluation.convergence_fraction,
    )
    merged = summaries.merge(convergence, on=["env_id", "seed"], how="left")
    aggregate = (
        merged.groupby("env_id", as_index=False)
        .agg(
            mean_reward=("mean_reward", "mean"),
            mean_reward_std=("mean_reward", "std"),
            success_rate=("success_rate", "mean"),
            success_rate_std=("success_rate", "std"),
            mean_episode_length=("mean_episode_length", "mean"),
            reward_variance=("reward_variance", "mean"),
            convergence_step=("convergence_step", "mean"),
            convergence_step_std=("convergence_step", "std"),
        )
        .fillna(0.0)
    )

    out_dir = comparison_root(config)
    metrics.to_csv(out_dir / "all_metrics.csv", index=False)
    merged.to_csv(out_dir / "all_eval_summaries.csv", index=False)
    aggregate.to_csv(out_dir / "summary.csv", index=False)

    _plot_reward_curves(metrics, out_dir, smoothing_window=config.evaluation.smoothing_window)
    _plot_bar(aggregate, "success_rate", out_dir / "success_rates.png", "Success Rate by Environment", "Success rate")
    _plot_bar(
        aggregate,
        "convergence_step",
        out_dir / "convergence_steps.png",
        "Convergence Step by Environment",
        "Timesteps",
    )
    _plot_bar(
        aggregate,
        "reward_variance",
        out_dir / "stability_variance.png",
        "Reward Variance by Environment",
        "Variance",
    )
    return out_dir


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate comparison outputs from all evaluation runs.")
    parser.add_argument("--config", default="configs/base.yaml", help="Path to the base YAML config.")
    parser.add_argument("--root-dir", default=None, help="Override artifact root directory.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    config = load_experiment_config(args.config)
    if args.root_dir:
        config.output.root_dir = args.root_dir
    run_comparison(config)


if __name__ == "__main__":
    main()

