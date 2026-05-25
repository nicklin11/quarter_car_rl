from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from quarter_car_rl.env import DEFAULT_PARAMS, static_equilibrium


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    description: str
    params: dict[str, float] = field(default_factory=dict)
    initial_state: np.ndarray | None = None
    dt: float = 0.01
    max_episode_steps: int = 2000
    control_limit: float = 1.0

    def resolved_params(self) -> dict[str, float]:
        merged = dict(DEFAULT_PARAMS)
        merged.update(self.params)
        return merged

    def resolved_initial_state(self) -> np.ndarray:
        if self.initial_state is not None:
            return np.asarray(self.initial_state, dtype=np.float32)
        return static_equilibrium(self.resolved_params())


SCENARIOS: dict[str, Scenario] = {
    "baseline-chaos": Scenario(
        name="baseline-chaos",
        description="Chaotic quarter-car benchmark (high amplitude road excitation, low damping)",
        initial_state=[-0.02, 0.0, 0.3, 0.0],
    ),
    "gentle-perturbation": Scenario(
        name="gentle-perturbation",
        description="Mild excitation benchmark, out-of-distribution mild",
        params={"d0": 0.04, "omega": 5.5},
        initial_state=[-0.02, 0.0, 0.3, 0.0],
    ),
    "strong-perturbation": Scenario(
        name="strong-perturbation",
        description="Strong excitation benchmark, out-of-distribution hard",
        params={"d0": 0.10, "omega": 8.0},
        initial_state=[-0.02, 0.0, 0.3, 0.0],
    ),
}


def list_scenarios() -> list[Scenario]:
    return list(SCENARIOS.values())


def get_scenario(name: str | Scenario | None = None) -> Scenario:
    if isinstance(name, Scenario):
        return name
    if name is None:
        return SCENARIOS["baseline-chaos"]
    try:
        return SCENARIOS[name]
    except KeyError as exc:
        available = ", ".join(sorted(SCENARIOS))
        raise KeyError(f"Unknown scenario '{name}'. Available: {available}") from exc


def scenario_to_dict(scenario: Scenario) -> dict[str, Any]:
    return {
        "name": scenario.name,
        "description": scenario.description,
        "params": dict(scenario.resolved_params()),
        "initial_state": scenario.resolved_initial_state().tolist(),
        "dt": scenario.dt,
        "max_episode_steps": scenario.max_episode_steps,
        "control_limit": scenario.control_limit,
    }
