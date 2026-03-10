from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
from stable_baselines3 import PPO

from rl_eval.config import ExperimentConfig, load_experiment_config
from rl_eval.envs.registry import ENVIRONMENT_SPECS, build_vec_env
from rl_eval.paths import resolve_model_path, seed_root


def _apply_playback_overrides(
    config: ExperimentConfig,
    *,
    root_dir: str | None = None,
    device: str | None = None,
) -> ExperimentConfig:
    if root_dir:
        config.output.root_dir = root_dir
    if device is not None:
        config.experiment.device = device
    return config


def _open_video_writer(path: Path, width: int, height: int, fps: int) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))


def run_playback(
    config: ExperimentConfig,
    *,
    seed: int,
    model_name: str = "best_model.zip",
    episodes: int = 1,
    fps: int = 30,
    display: bool = True,
    save_video: str | None = None,
) -> list[dict]:
    run_dir = seed_root(config, seed)
    model_path = resolve_model_path(run_dir, preferred_name=model_name)
    vec_env = build_vec_env(config, seed=seed + 30_000, evaluation=True, num_envs=1)
    model = PPO.load(str(model_path), device=config.experiment.device)

    stats: list[dict] = []
    observations = vec_env.reset()
    window_name = f"{config.env.id} playback"
    delay_ms = max(1, int(1000 / max(fps, 1)))
    writer = None

    try:
        while len(stats) < episodes:
            actions, _ = model.predict(observations, deterministic=config.evaluation.deterministic)
            observations, rewards, dones, infos = vec_env.step(actions)
            del rewards, dones
            frames = vec_env.get_images()
            frame = frames[0] if frames else None

            if frame is not None:
                bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                if writer is None and save_video:
                    writer = _open_video_writer(Path(save_video), width=frame.shape[1], height=frame.shape[0], fps=fps)
                if writer is not None:
                    writer.write(bgr_frame)
                if display:
                    cv2.imshow(window_name, bgr_frame)
                    key = cv2.waitKey(delay_ms)
                    if key == 27:
                        break

            info = infos[0]
            if "episode_metrics" not in info:
                continue

            metrics = info["episode_metrics"]
            stats.append(
                {
                    "env_id": config.env.id,
                    "seed": seed,
                    "episode_index": len(stats),
                    "episode_reward": float(metrics["episode_reward"]),
                    "episode_length": int(metrics["episode_length"]),
                    "success": int(metrics["success"]),
                    "duration_seconds": float(metrics["duration_seconds"]),
                    "model_path": str(model_path),
                }
            )
    finally:
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()
        vec_env.close()
        time.sleep(0.1)

    return stats


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Play a trained PPO policy and optionally record it to MP4.")
    parser.add_argument("--config", default="configs/base.yaml", help="Path to the base YAML config.")
    parser.add_argument("--env", default=None, choices=sorted(ENVIRONMENT_SPECS), help="Environment id to play.")
    parser.add_argument("--seed", type=int, required=True, help="Seed directory to load from, for example 29.")
    parser.add_argument("--model-name", default="best_model.zip", help="Preferred model filename within the run dir.")
    parser.add_argument("--episodes", type=int, default=1, help="How many episodes to play.")
    parser.add_argument("--fps", type=int, default=30, help="Playback speed for the preview window and video.")
    parser.add_argument("--device", default=None, help="Override the playback device.")
    parser.add_argument("--root-dir", default=None, help="Override artifact root directory.")
    parser.add_argument("--save-video", default=None, help="Optional MP4 output path.")
    parser.add_argument("--no-display", action="store_true", help="Disable the OpenCV preview window.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    config = load_experiment_config(args.config, env_id=args.env)
    config = _apply_playback_overrides(config, root_dir=args.root_dir, device=args.device)
    stats = run_playback(
        config,
        seed=args.seed,
        model_name=args.model_name,
        episodes=args.episodes,
        fps=args.fps,
        display=not args.no_display,
        save_video=args.save_video,
    )
    for row in stats:
        print(row)


if __name__ == "__main__":
    main()
