from __future__ import annotations

import argparse

from stable_baselines3 import PPO

from rl_eval.config import ExperimentConfig, load_experiment_config
from rl_eval.envs.registry import ENVIRONMENT_SPECS, build_vec_env
from rl_eval.evaluation import run_policy_evaluation, summarise_rows, write_csv, write_json
from rl_eval.paths import resolve_model_path, seed_root


def _apply_evaluation_overrides(
    config: ExperimentConfig,
    *,
    root_dir: str | None = None,
    episodes: int | None = None,
    device: str | None = None,
    smoke_test: bool = False,
) -> ExperimentConfig:
    if root_dir:
        config.output.root_dir = root_dir
    if episodes is not None:
        config.evaluation.episodes = episodes
    if device is not None:
        config.experiment.device = device
    if smoke_test:
        config.evaluation.episodes = 2
    return config


def run_evaluation(
    config: ExperimentConfig,
    *,
    seeds: list[int] | None = None,
    model_name: str = "best_model.zip",
) -> list[dict]:
    results: list[dict] = []
    active_seeds = seeds or config.experiment.seeds
    for seed in active_seeds:
        run_dir = seed_root(config, seed)
        model_path = resolve_model_path(run_dir, preferred_name=model_name)
        eval_env = build_vec_env(config, seed=seed + 20_000, evaluation=True, num_envs=1)
        model = PPO.load(str(model_path), device=config.experiment.device)
        rows = run_policy_evaluation(
            model,
            eval_env,
            env_id=config.env.id,
            seed=seed,
            episodes=config.evaluation.episodes,
            deterministic=config.evaluation.deterministic,
        )
        write_csv(rows, run_dir / "eval.csv")
        summary = summarise_rows(rows)
        summary_payload = {"env_id": config.env.id, "seed": seed, "model_path": str(model_path), **summary}
        write_json(summary_payload, run_dir / "summary.json")
        results.append(summary_payload)
        eval_env.close()
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate PPO checkpoints for a selected environment.")
    parser.add_argument("--config", default="configs/base.yaml", help="Path to the base YAML config.")
    parser.add_argument("--env", default=None, choices=sorted(ENVIRONMENT_SPECS), help="Environment id to evaluate.")
    parser.add_argument("--seeds", nargs="*", type=int, help="Override the configured seed list.")
    parser.add_argument("--model-name", default="best_model.zip", help="Preferred model filename within each run dir.")
    parser.add_argument("--episodes", type=int, default=None, help="Override evaluation episode count.")
    parser.add_argument("--device", default=None, help="Override the evaluation device.")
    parser.add_argument("--root-dir", default=None, help="Override artifact root directory.")
    parser.add_argument("--smoke-test", action="store_true", help="Evaluate only 2 episodes per seed.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    config = load_experiment_config(args.config, env_id=args.env)
    config = _apply_evaluation_overrides(
        config,
        root_dir=args.root_dir,
        episodes=args.episodes,
        device=args.device,
        smoke_test=args.smoke_test,
    )
    run_evaluation(config, seeds=args.seeds, model_name=args.model_name)


if __name__ == "__main__":
    main()

