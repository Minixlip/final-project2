# RL Evaluation Project

This project trains and compares a single PPO agent across three game-like research environments:

- `coinrun` via Procgen
- `doom_corridor` via ViZDoom `VizdoomDeadlyCorridor-v1`
- `jumper` via Procgen

## Install

```powershell
python -m pip install -e .
```

## Train

```powershell
python -m rl_eval.train --env coinrun
python -m rl_eval.train --env doom_corridor
python -m rl_eval.train --env jumper
```

## Evaluate

```powershell
python -m rl_eval.evaluate --env coinrun
python -m rl_eval.evaluate --env doom_corridor
python -m rl_eval.evaluate --env jumper
```

## Compare

```powershell
python -m rl_eval.compare
```

## Play A Model

The trained `coinrun` checkpoints are stored under `artifacts\multi_env_ppo\coinrun\seed_<seed>`. To play the saved best model in a preview window:

```powershell
python -m rl_eval.play --env coinrun --seed 29
```

To save the playback to MP4 without opening a window:

```powershell
python -m rl_eval.play --env coinrun --seed 29 --no-display --save-video artifacts\multi_env_ppo\coinrun\seed_29\coinrun_best.mp4
```

## TensorBoard

Each run writes TensorBoard events under the per-seed `tensorboard` directory. Example:

```powershell
tensorboard --logdir artifacts\multi_env_ppo\coinrun
```

This shows the default Stable-Baselines3 training curves plus the custom `eval/*` and `custom/*` scalars written by the training callback.

If you already trained a run before the custom TensorBoard logging was added, backfill the CSV artifacts into TensorBoard events first:

```powershell
python -m rl_eval.tensorboard_export --env coinrun --seed 29
tensorboard --logdir artifacts\multi_env_ppo\coinrun\seed_29\tensorboard
```

## Smoke Runs

Use the smoke flag to verify the pipeline without running the full million-step jobs:

```powershell
python -m rl_eval.train --env coinrun --smoke-test
python -m rl_eval.evaluate --env coinrun --smoke-test
pytest
```
