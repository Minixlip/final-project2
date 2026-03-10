from __future__ import annotations

import csv
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback

from rl_eval.evaluation import run_policy_evaluation, summarise_rows, write_json


class TrainingArtifactsCallback(BaseCallback):
    def __init__(
        self,
        *,
        env_id: str,
        seed: int,
        run_dir: Path,
        eval_env,
        eval_episodes: int,
        deterministic: bool,
        checkpoint_freq: int,
        eval_freq: int,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        self.env_id = env_id
        self.seed = seed
        self.run_dir = run_dir
        self.eval_env = eval_env
        self.eval_episodes = eval_episodes
        self.deterministic = deterministic
        self.checkpoint_freq = checkpoint_freq
        self.eval_freq = eval_freq
        self.last_checkpoint = 0
        self.last_eval = 0
        self.best_mean_reward = float("-inf")
        self.metrics_handle = None
        self.metrics_writer = None
        self.eval_history_handle = None
        self.eval_history_writer = None
        self.last_episode_metrics = None

    def _on_training_start(self) -> None:
        metrics_path = self.run_dir / "metrics.csv"
        self.metrics_handle = metrics_path.open("w", newline="", encoding="utf-8")
        self.metrics_writer = csv.DictWriter(
            self.metrics_handle,
            fieldnames=[
                "env_id",
                "seed",
                "timestep",
                "episode_reward",
                "episode_length",
                "success",
                "duration_seconds",
            ],
        )
        self.metrics_writer.writeheader()

        eval_history_path = self.run_dir / "eval_history.csv"
        self.eval_history_handle = eval_history_path.open("w", newline="", encoding="utf-8")
        self.eval_history_writer = csv.DictWriter(
            self.eval_history_handle,
            fieldnames=[
                "env_id",
                "seed",
                "timestep",
                "episodes",
                "mean_reward",
                "std_reward",
                "success_rate",
                "mean_episode_length",
                "reward_variance",
            ],
        )
        self.eval_history_writer.writeheader()

    def _log_episode_metrics(self) -> None:
        for info in self.locals.get("infos", []):
            metrics = info.get("episode_metrics")
            if not metrics:
                continue
            self.last_episode_metrics = metrics
            self.metrics_writer.writerow(
                {
                    "env_id": self.env_id,
                    "seed": self.seed,
                    "timestep": self.num_timesteps,
                    "episode_reward": metrics["episode_reward"],
                    "episode_length": metrics["episode_length"],
                    "success": metrics["success"],
                    "duration_seconds": metrics["duration_seconds"],
                }
            )
            self.logger.record("custom/last_episode_reward", float(metrics["episode_reward"]))
            self.logger.record("custom/last_episode_length", float(metrics["episode_length"]))
            self.logger.record("custom/last_episode_success", float(metrics["success"]))
            self.logger.record("custom/last_episode_duration_seconds", float(metrics["duration_seconds"]))
        self.metrics_handle.flush()

    def _run_eval(self, force: bool = False) -> None:
        if not force and self.num_timesteps - self.last_eval < self.eval_freq:
            return
        rows = run_policy_evaluation(
            self.model,
            self.eval_env,
            env_id=self.env_id,
            seed=self.seed,
            episodes=self.eval_episodes,
            deterministic=self.deterministic,
        )
        summary = summarise_rows(rows)
        summary_row = {"env_id": self.env_id, "seed": self.seed, "timestep": self.num_timesteps, **summary}
        self.eval_history_writer.writerow(summary_row)
        self.eval_history_handle.flush()
        self.logger.record("eval/mean_reward", summary["mean_reward"])
        self.logger.record("eval/std_reward", summary["std_reward"])
        self.logger.record("eval/success_rate", summary["success_rate"])
        self.logger.record("eval/mean_episode_length", summary["mean_episode_length"])
        self.logger.record("eval/reward_variance", summary["reward_variance"])
        if summary["mean_reward"] > self.best_mean_reward:
            self.best_mean_reward = summary["mean_reward"]
            self.model.save(str(self.run_dir / "best_model.zip"))
            write_json(summary_row, self.run_dir / "best_model_summary.json")
        self.logger.record("eval/best_mean_reward", self.best_mean_reward)
        self.logger.dump(step=self.num_timesteps)
        self.last_eval = self.num_timesteps

    def _save_checkpoint(self) -> None:
        if self.num_timesteps - self.last_checkpoint < self.checkpoint_freq:
            return
        checkpoint_path = self.run_dir / "checkpoints" / f"checkpoint_{self.num_timesteps}.zip"
        self.model.save(str(checkpoint_path))
        self.last_checkpoint = self.num_timesteps

    def _on_step(self) -> bool:
        self._log_episode_metrics()
        self._save_checkpoint()
        self._run_eval()
        return True

    def _on_training_end(self) -> None:
        self._run_eval(force=True)
        if self.metrics_handle:
            self.metrics_handle.close()
        if self.eval_history_handle:
            self.eval_history_handle.close()
