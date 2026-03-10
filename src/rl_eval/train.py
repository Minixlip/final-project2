from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO

from rl_eval.callbacks import TrainingArtifactsCallback
from rl_eval.config import ExperimentConfig, load_experiment_config, save_config_snapshot
from rl_eval.envs.registry import ENVIRONMENT_SPECS, build_vec_env
from rl_eval.paths import ensure_run_dir


def _apply_training_overrides(
    config: ExperimentConfig,
    *,
    root_dir: str | None = None,
    total_timesteps: int | None = None,
    device: str | None = None,
    smoke_test: bool = False,
) -> ExperimentConfig:
    if root_dir:
        config.output.root_dir = root_dir
    if total_timesteps is not None:
        config.experiment.total_timesteps = total_timesteps
    if device is not None:
        config.experiment.device = device
    if smoke_test:
        config.experiment.total_timesteps = 1024
        config.experiment.checkpoint_freq = 512
        config.experiment.num_envs = min(config.experiment.num_envs, 2)
        config.evaluation.eval_freq = 512
        config.evaluation.episodes = 2
    return config


def run_training(
    config: ExperimentConfig,
    *,
    seeds: list[int] | None = None,
) -> list[Path]:
    run_dirs: list[Path] = []
    active_seeds = seeds or config.experiment.seeds
    for seed in active_seeds:
        run_dir = ensure_run_dir(config, seed)
        save_config_snapshot(config, run_dir / "config_resolved.yaml")
        train_env = build_vec_env(config, seed=seed, evaluation=False)
        eval_env = build_vec_env(config, seed=seed + 10_000, evaluation=True, num_envs=1)
        try:
            model = PPO(
                "CnnPolicy",
                train_env,
                verbose=1,
                learning_rate=config.ppo.learning_rate,
                gamma=config.ppo.gamma,
                gae_lambda=config.ppo.gae_lambda,
                clip_range=config.ppo.clip_range,
                ent_coef=config.ppo.ent_coef,
                vf_coef=config.ppo.vf_coef,
                n_steps=config.ppo.n_steps,
                batch_size=config.ppo.batch_size,
                n_epochs=config.ppo.n_epochs,
                device=config.experiment.device,
                tensorboard_log=str(run_dir / "tensorboard"),
                seed=seed,
            )

            callback = TrainingArtifactsCallback(
                env_id=config.env.id,
                seed=seed,
                run_dir=run_dir,
                eval_env=eval_env,
                eval_episodes=config.evaluation.episodes,
                deterministic=config.evaluation.deterministic,
                checkpoint_freq=config.experiment.checkpoint_freq,
                eval_freq=config.evaluation.eval_freq,
                verbose=1,
            )
            model.learn(
                total_timesteps=config.experiment.total_timesteps,
                callback=callback,
                tb_log_name=f"{config.env.id}_seed_{seed}",
                progress_bar=False,
            )
            model.save(str(run_dir / "model.zip"))
            if not (run_dir / "best_model.zip").exists():
                model.save(str(run_dir / "best_model.zip"))
            run_dirs.append(run_dir)
        finally:
            train_env.close()
            eval_env.close()
    return run_dirs


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train PPO on a selected environment.")
    parser.add_argument("--config", default="configs/base.yaml", help="Path to the base YAML config.")
    parser.add_argument("--env", default=None, choices=sorted(ENVIRONMENT_SPECS), help="Environment id to train.")
    parser.add_argument("--seeds", nargs="*", type=int, help="Override the configured seed list.")
    parser.add_argument("--device", default=None, help="Override the resolved training device.")
    parser.add_argument("--total-timesteps", type=int, default=None, help="Override total timesteps.")
    parser.add_argument("--root-dir", default=None, help="Override artifact root directory.")
    parser.add_argument("--smoke-test", action="store_true", help="Run a 1024-step verification job.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    config = load_experiment_config(args.config, env_id=args.env)
    config = _apply_training_overrides(
        config,
        root_dir=args.root_dir,
        total_timesteps=args.total_timesteps,
        device=args.device,
        smoke_test=args.smoke_test,
    )
    run_training(config, seeds=args.seeds)


if __name__ == "__main__":
    main()
