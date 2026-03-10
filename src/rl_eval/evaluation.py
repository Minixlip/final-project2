from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pandas as pd


def run_policy_evaluation(model, vec_env, env_id: str, seed: int, episodes: int, deterministic: bool) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    observations = vec_env.reset()
    while len(rows) < episodes:
        actions, _ = model.predict(observations, deterministic=deterministic)
        observations, rewards, dones, infos = vec_env.step(actions)
        del rewards, dones
        info = infos[0]
        if "episode_metrics" not in info:
            continue
        metrics = info["episode_metrics"]
        rows.append(
            {
                "env_id": env_id,
                "seed": seed,
                "episode_index": len(rows),
                "episode_reward": float(metrics["episode_reward"]),
                "episode_length": int(metrics["episode_length"]),
                "success": int(metrics["success"]),
                "duration_seconds": float(metrics["duration_seconds"]),
            }
        )
    return rows


def summarise_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    frame = pd.DataFrame(rows)
    reward_variance = float(frame["episode_reward"].var(ddof=0)) if not frame.empty else 0.0
    return {
        "episodes": int(len(frame)),
        "mean_reward": float(frame["episode_reward"].mean()),
        "std_reward": float(frame["episode_reward"].std(ddof=0)),
        "success_rate": float(frame["success"].mean()),
        "mean_episode_length": float(frame["episode_length"].mean()),
        "reward_variance": reward_variance,
    }


def write_csv(rows: list[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(payload: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

