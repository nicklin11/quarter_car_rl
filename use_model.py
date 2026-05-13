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
from stable_baselines3 import PPO, TD3

from quarter_car_rl.env import QuarterCarChaosEnv
from quarter_car_rl.experiment import (
    compare_runs,
    export_artifact_manifest,
    export_comparison,
    run_baseline,
    run_controlled,
)
from quarter_car_rl.scenarios import get_scenario
from quarter_car_rl.visualize import plot_comparison_phase_portraits, plot_phase_portraits, rollout


def load_model(algo: str, model_path: str | Path):
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    if algo.upper() == "TD3":
        return TD3.load(str(model_path), device="cpu")
    return PPO.load(str(model_path), device="cpu")


def print_rollout_summary(
    model,
    env: QuarterCarChaosEnv,
    steps: int,
    deterministic: bool,
) -> None:
    states, actions = rollout(env, model=model, steps=steps, deterministic=deterministic)
    final_state = states[-1]

    print(f"Rollout steps: {len(actions)}")
    print(f"Final state: {np.array2string(final_state, precision=5)}")
    if len(actions) > 0:
        print(
            "Action range: "
            f"[{actions.min():.5f}, {actions.max():.5f}], mean={actions.mean():.5f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load a trained quarter-car RL model and run basic evaluation.",
    )
    parser.add_argument("--algo", choices=["PPO", "TD3"], default="PPO")
    parser.add_argument("--model-path", type=str, default="quarter_car_rl/quarter_car_rl_results/model.zip")
    parser.add_argument("--scenario", type=str, default="baseline-chaos")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument(
        "--plot-save-path",
        type=str,
        default="quarter_car_rl/loaded_model_phase_portrait.png",
    )
    parser.add_argument("--show-plot", action="store_true")
    parser.add_argument("--plot-steps", type=int, default=2000)
    parser.add_argument("--rollout-steps", type=int, default=200)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()

    scenario = get_scenario(args.scenario)
    model = load_model(args.algo, args.model_path)
    env = QuarterCarChaosEnv(
        params=scenario.resolved_params(),
        dt=scenario.dt,
        max_episode_steps=scenario.max_episode_steps,
    )

    print(f"Loaded {args.algo} model from {Path(args.model_path).resolve()}")
    baseline = run_baseline(scenario, steps=args.rollout_steps, plot=args.plot, show_plot=args.show_plot)
    print("Baseline metrics:", baseline.metrics.to_dict())
    if not args.baseline_only:
        controlled = run_controlled(
            model,
            scenario,
            steps=args.rollout_steps,
            plot=args.plot,
            show_plot=args.show_plot,
            deterministic=not args.stochastic,
        )
        print_rollout_summary(
            model,
            env,
            steps=args.rollout_steps,
            deterministic=not args.stochastic,
        )
        baseline_states = np.load(baseline.states_path) if baseline.states_path else None
        controlled_states = np.load(controlled.states_path) if controlled.states_path else None
        comparison_plot_path = None
        if args.plot and baseline_states is not None and controlled_states is not None:
            comparison_plot_path = plot_comparison_phase_portraits(
                baseline_states,
                controlled_states,
                save_path=Path("quarter_car_rl/quarter_car_rl_results") / scenario.name / "comparison" / "comparison_phase_portrait.png",
                show=args.show_plot,
            )
        comparison = compare_runs(baseline, controlled)
        comparison_path = Path("quarter_car_rl/quarter_car_rl_results") / scenario.name / "comparison" / "comparison_summary.json"
        export_comparison(comparison, comparison_path)
        export_artifact_manifest(
            scenario.name,
            [
                {"name": "baseline_summary", "path": baseline.states_path},
                {"name": "controlled_summary", "path": controlled.states_path},
                {"name": "comparison_summary", "path": str(comparison_path)},
                {"name": "comparison_plot", "path": str(comparison_plot_path) if comparison_plot_path else None},
            ],
        )
        print("Controlled metrics:", controlled.metrics.to_dict())
        print("Quality results:", comparison.quality_results)
        print("Conclusion:", comparison.conclusion)

    if args.plot:
        plot_path = plot_phase_portraits(
            model,
            env,
            steps=args.plot_steps,
            save_path=args.plot_save_path,
            show=args.show_plot,
            initial_state=scenario.resolved_initial_state(),
        )
        if plot_path is not None:
            print(f"Saved phase portrait to {plot_path}")


if __name__ == "__main__":
    main()
