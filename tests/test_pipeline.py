from pathlib import Path

import pandas as pd

from rl_eval.compare import run_comparison
from rl_eval.config import load_experiment_config
from rl_eval.evaluate import run_evaluation
from rl_eval.play import run_playback
from rl_eval.tensorboard_export import export_run_to_tensorboard
from rl_eval.train import _apply_training_overrides, run_training


BASE_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"


def test_smoke_training_and_evaluation_pipeline(tmp_path):
    for env_id in ["coinrun", "doom_corridor", "jumper"]:
        config = load_experiment_config(BASE_CONFIG, env_id=env_id)
        config = _apply_training_overrides(config, root_dir=str(tmp_path), smoke_test=True, device="cpu")
        config.experiment.seeds = [7]
        run_training(config)
        summaries = run_evaluation(config, model_name="best_model.zip")
        assert summaries
        run_dir = tmp_path / config.experiment.name / env_id / "seed_7"
        playback_stats = run_playback(
            config,
            seed=7,
            episodes=1,
            fps=5,
            display=False,
            save_video=str(run_dir / "preview.mp4"),
        )
        assert playback_stats
        export_dir = export_run_to_tensorboard(config, seed=7)
        assert export_dir.exists()
        assert any(export_dir.iterdir())
        assert (run_dir / "model.zip").exists()
        assert (run_dir / "best_model.zip").exists()
        assert (run_dir / "metrics.csv").exists()
        assert (run_dir / "eval.csv").exists()
        assert (run_dir / "summary.json").exists()
        assert (run_dir / "preview.mp4").exists()


def test_comparison_outputs_from_synthetic_data(tmp_path):
    config = load_experiment_config(BASE_CONFIG)
    config.output.root_dir = str(tmp_path)
    experiment_dir = tmp_path / config.experiment.name
    for env_id in ["coinrun", "doom_corridor", "jumper"]:
        run_dir = experiment_dir / env_id / "seed_7"
        run_dir.mkdir(parents=True, exist_ok=True)
        metrics = pd.DataFrame(
            [
                {"env_id": env_id, "seed": 7, "timestep": 100, "episode_reward": 1.0, "episode_length": 10, "success": 0, "duration_seconds": 0.1},
                {"env_id": env_id, "seed": 7, "timestep": 200, "episode_reward": 2.0, "episode_length": 11, "success": 1, "duration_seconds": 0.2},
                {"env_id": env_id, "seed": 7, "timestep": 300, "episode_reward": 3.0, "episode_length": 12, "success": 1, "duration_seconds": 0.3},
            ]
        )
        metrics.to_csv(run_dir / "metrics.csv", index=False)
        (run_dir / "summary.json").write_text(
            '{"env_id": "%s", "seed": 7, "mean_reward": 2.0, "std_reward": 0.5, "success_rate": 0.5, "mean_episode_length": 11.0, "reward_variance": 0.67}'
            % env_id,
            encoding="utf-8",
        )
    out_dir = run_comparison(config)
    assert (out_dir / "summary.csv").exists()
    assert (out_dir / "reward_curves.png").exists()
    assert (out_dir / "success_rates.png").exists()
    assert (out_dir / "convergence_steps.png").exists()
    assert (out_dir / "stability_variance.png").exists()
