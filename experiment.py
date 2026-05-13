from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from quarter_car_rl.env import QuarterCarChaosEnv
from quarter_car_rl.metrics import RunMetrics, summarize_run
from quarter_car_rl.quality import evaluate_quality_suite
from quarter_car_rl.reporting import (
    ComparisonSummary,
    RunSummary,
    comparison_artifact_dir,
    export_manifest,
    export_summary,
)
from quarter_car_rl.scenarios import Scenario, get_scenario, scenario_to_dict
from quarter_car_rl.visualize import rollout, plot_phase_portraits, plot_comparison_phase_portraits


def _make_env(scenario: Scenario) -> QuarterCarChaosEnv:
    return QuarterCarChaosEnv(
        params=scenario.resolved_params(),
        dt=scenario.dt,
        max_episode_steps=scenario.max_episode_steps,
        k1=1.0,
        k2=0.01,
    )


def _summary_path(base_dir: Path, name: str) -> Path:
    return base_dir / f"{name}.json"


def run_baseline(
    scenario: Scenario | str | None = None,
    *,
    save_artifacts: bool = True,
    base_dir: str | Path | None = None,
    plot: bool = True,
    show_plot: bool = False,
    steps: int | None = None,
) -> RunSummary:
    scenario = get_scenario(scenario)
    env = _make_env(scenario)
    steps = scenario.max_episode_steps if steps is None else steps
    t0 = perf_counter()
    states, actions = rollout(env, model=None, steps=steps, initial_state=scenario.resolved_initial_state())
    duration = perf_counter() - t0
    metrics = summarize_run(states, actions, dt=scenario.dt)
    artifact_dir = comparison_artifact_dir(scenario.name, base_dir=base_dir or Path("quarter_car_rl/quarter_car_rl_results"))
    plot_path = None
    states_path = None
    actions_path = None
    if save_artifacts:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        states_path = str(export_array(artifact_dir / "baseline_states.npy", states))
        actions_path = str(export_array(artifact_dir / "baseline_actions.npy", actions))
        if plot:
            plot_path = str(
                plot_phase_portraits(
                    model=None,
                    env=env,
                    steps=steps,
                    save_path=artifact_dir / "baseline_phase_portrait.png",
                    show=show_plot,
                    initial_state=scenario.resolved_initial_state(),
                )
            )
        export_summary(
            RunSummary(
                scenario=scenario_to_dict(scenario),
                mode="baseline",
                metrics=metrics,
                states_path=states_path,
                actions_path=actions_path,
                plot_path=plot_path,
                metadata={"duration_seconds": duration},
            ),
            _summary_path(artifact_dir, "baseline_summary"),
        )
    return RunSummary(
        scenario=scenario_to_dict(scenario),
        mode="baseline",
        metrics=metrics,
        states_path=states_path,
        actions_path=actions_path,
        plot_path=plot_path,
        metadata={"duration_seconds": duration},
    )


def run_controlled(
    model,
    scenario: Scenario | str | None = None,
    *,
    save_artifacts: bool = True,
    base_dir: str | Path | None = None,
    plot: bool = True,
    show_plot: bool = False,
    deterministic: bool = True,
    steps: int | None = None,
) -> RunSummary:
    scenario = get_scenario(scenario)
    env = _make_env(scenario)
    steps = scenario.max_episode_steps if steps is None else steps
    t0 = perf_counter()
    states, actions = rollout(
        env,
        model=model,
        steps=steps,
        deterministic=deterministic,
        initial_state=scenario.resolved_initial_state(),
    )
    duration = perf_counter() - t0
    metrics = summarize_run(states, actions, dt=scenario.dt)
    artifact_dir = comparison_artifact_dir(scenario.name, base_dir=base_dir or Path("quarter_car_rl/quarter_car_rl_results"))
    plot_path = None
    states_path = None
    actions_path = None
    if save_artifacts:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        states_path = str(export_array(artifact_dir / "controlled_states.npy", states))
        actions_path = str(export_array(artifact_dir / "controlled_actions.npy", actions))
        if plot:
            plot_path = str(
                plot_phase_portraits(
                    model=model,
                    env=env,
                    steps=steps,
                    save_path=artifact_dir / "controlled_phase_portrait.png",
                    show=show_plot,
                    initial_state=scenario.resolved_initial_state(),
                )
            )
        export_summary(
            RunSummary(
                scenario=scenario_to_dict(scenario),
                mode="controlled",
                metrics=metrics,
                states_path=states_path,
                actions_path=actions_path,
                plot_path=plot_path,
                metadata={"duration_seconds": duration, "deterministic": deterministic},
            ),
            _summary_path(artifact_dir, "controlled_summary"),
        )
    return RunSummary(
        scenario=scenario_to_dict(scenario),
        mode="controlled",
        metrics=metrics,
        states_path=states_path,
        actions_path=actions_path,
        plot_path=plot_path,
        metadata={"duration_seconds": duration, "deterministic": deterministic},
    )


def compare_runs(
    baseline: RunSummary,
    controlled: RunSummary,
    *,
    robustness_score: float | None = None,
    conclusion: str | None = None,
) -> ComparisonSummary:
    quality_results = {
        name: result.to_dict()
        for name, result in evaluate_quality_suite(
            baseline.metrics,
            controlled.metrics,
            robustness_score=robustness_score,
        ).items()
    }
    if conclusion is None:
        improvement = 0.0
        if baseline.metrics.oscillation_score > 0:
            improvement = (
                baseline.metrics.oscillation_score - controlled.metrics.oscillation_score
            ) / baseline.metrics.oscillation_score
        conclusion = (
            "Controlled run reduced oscillation score by "
            f"{improvement:.1%}."
            if improvement > 0
            else "Controlled run did not improve the oscillation score."
        )
    return ComparisonSummary(
        scenario=baseline.scenario,
        baseline=baseline,
        controlled=controlled,
        quality_results=quality_results,
        conclusion=conclusion,
    )


def export_comparison(summary: ComparisonSummary, path: str | Path) -> Path:
    return export_summary(summary, path)


def export_array(path: str | Path, data: np.ndarray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(data))
    return path


def export_artifact_manifest(
    scenario_name: str,
    records: list[dict[str, Any]],
    base_dir: str | Path | None = None,
) -> Path:
    artifact_dir = comparison_artifact_dir(scenario_name, base_dir=base_dir or Path("quarter_car_rl/quarter_car_rl_results"))
    artifact_dir.mkdir(parents=True, exist_ok=True)
    return export_manifest(records, artifact_dir / "manifest.json")

