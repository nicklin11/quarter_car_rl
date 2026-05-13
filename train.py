from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
os.environ.setdefault("ROCR_VISIBLE_DEVICES", "")

import numpy as np
import torch
from stable_baselines3 import PPO, TD3
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from quarter_car_rl.env import QuarterCarChaosEnv
from quarter_car_rl.reporting import write_json
from quarter_car_rl.scenarios import get_scenario, scenario_to_dict
from quarter_car_rl.visualize import plot_phase_portraits


def make_env(scenario):
    def _init():
        return Monitor(
            QuarterCarChaosEnv(
                params=scenario.resolved_params(),
                dt=scenario.dt,
                max_episode_steps=scenario.max_episode_steps,
            )
        )

    return _init


def build_model(algo: str, env):
    device = "cpu"
    if algo.upper() == "TD3":
        action_noise = NormalActionNoise(mean=np.zeros(1), sigma=0.1 * np.ones(1))
        return TD3("MlpPolicy", env, verbose=1, action_noise=action_noise, device=device)
    return PPO("MlpPolicy", env, verbose=1, device=device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["PPO", "TD3"], default="PPO")
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--save-path", type=str, default="quarter_car_rl/quarter_car_rl_results/model.zip")
    parser.add_argument("--scenario", type=str, default="baseline-chaos")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument(
        "--plot-save-path",
        type=str,
        default="quarter_car_rl_results/phase_portrait.png",
    )
    parser.add_argument("--show-plot", action="store_true")
    args = parser.parse_args()

    scenario = get_scenario(args.scenario)
    n_envs = 4
    vec_env = SubprocVecEnv([make_env(scenario) for _ in range(n_envs)])
    model = build_model(args.algo, vec_env)
    model.learn(total_timesteps=args.timesteps)

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(save_path))
    metadata_path = save_path.parent / f"{save_path.name}.meta.json"
    write_json(
        metadata_path,
        {
            "algorithm": args.algo,
            "timesteps": args.timesteps,
            "scenario": scenario_to_dict(scenario),
        },
    )

    if args.plot:
        eval_env = QuarterCarChaosEnv(
            params=scenario.resolved_params(),
            dt=scenario.dt,
            max_episode_steps=scenario.max_episode_steps,
        )
        plot_path = plot_phase_portraits(
            model,
            eval_env,
            save_path=args.plot_save_path,
            show=args.show_plot,
            initial_state=scenario.resolved_initial_state(),
        )
        if plot_path is not None:
            print(f"Saved phase portrait to {plot_path}")
    print(f"Trained on scenario: {scenario.name}")


if __name__ == "__main__":
    main()
