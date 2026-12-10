# Autonomous Parking Agent — Unity ML-Agents (Deep RL)

Bachelor's thesis project in Computer Science (University of Pisa, Oct 2023): *"Il Machine Learning Applicato al Parcheggio Automatico"*, supervised by Prof. Vincenzo Lomonaco.

## Overview
Trains autonomous parking agents in parallelized 3D Unity environments for both **perpendicular (L-shaped)** and **parallel** parking with static obstacles and a dynamic moving-vehicle spawner (`CarSpawner`).

- **Agent & Sensors (`Assets/`):** 3D continuous action space (steering, throttle, reverse), stacked speed observations, and a 180° `RayPerceptionSensor3D` (6 rays per direction, length 7).
- **Training Pipeline (`trainer_settings.yaml`, `Demos/`):** 3-layer MLP (`264` hidden units) trained with **PPO** (`batch_size=1024`, `buffer_size=5120`, `lr=3.5e-4`, `gamma=0.95`) combined with **GAIL** (`strength=0.3`) and **Behavioral Cloning** (`strength=0.4`, 750k steps) from recorded demonstrations using Python, PyTorch, and headless multi-env Unity builds.
- **Ablation Results (`results/` — 50M steps per run, TensorBoard):**
  - **Perpendicular parking:** `546.7` smoothed cumulative reward (PPO + GAIL/BC) vs. `147.9` (pure PPO without demonstrations).
  - **Parallel parking:** `~1300` cumulative reward (PPO + GAIL/BC) vs. `669.1` (pure PPO without demonstrations).
