from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class RunMetrics:
    displacement_rms: float
    velocity_rms: float
    displacement_peak: float
    control_rms: float
    control_effort: float
    oscillation_score: float
    tire_deflection_rms: float
    tire_off_fraction: float
    finite: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _safe_array(values) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return np.zeros(1, dtype=float)
    return arr


def displacement_rms(states: np.ndarray) -> float:
    arr = _safe_array(states)
    return float(np.sqrt(np.mean(arr[:, 0] ** 2)))


def velocity_rms(states: np.ndarray) -> float:
    arr = _safe_array(states)
    return float(np.sqrt(np.mean(arr[:, 2] ** 2)))


def displacement_peak(states: np.ndarray) -> float:
    arr = _safe_array(states)
    return float(np.max(np.abs(arr[:, 0])))


def control_rms(actions: np.ndarray) -> float:
    arr = _safe_array(actions)
    return float(np.sqrt(np.mean(arr**2))) if arr.size else 0.0


def control_effort(actions: np.ndarray, dt: float = 1.0) -> float:
    arr = _safe_array(actions)
    if arr.size == 0:
        return 0.0
    return float(np.sum(arr**2) * dt)


def oscillation_score(states: np.ndarray) -> float:
    arr = _safe_array(states)
    return float(displacement_rms(arr) + 0.5 * velocity_rms(arr) + 0.25 * displacement_peak(arr))


def tire_deflection_rms(states: np.ndarray, z2_star: float = 0.0) -> float:
    """СКО отклонения прогиба шины от статического положения равновесия z2*.

    Метрика road-holding: чем меньше, тем устойчивее контакт колеса.
    """
    arr = _safe_array(states)
    return float(np.sqrt(np.mean((arr[:, 1] - z2_star) ** 2)))


def tire_off_fraction(states: np.ndarray) -> float:
    """Доля шагов, при которых колесо отрывается от дороги (z_2 >= 0).

    В принятой модели контакт описывается условием z_2 < 0 (β = β_0).
    При z_2 >= 0 жёсткость контакта обнуляется — потеря сцепления.
    """
    arr = _safe_array(states)
    return float(np.mean(arr[:, 1] >= 0.0))


def summarize_run(
    states: np.ndarray,
    actions: np.ndarray | None = None,
    dt: float = 1.0,
    z2_star: float = 0.0,
) -> RunMetrics:
    actions_arr = np.asarray(actions if actions is not None else [], dtype=float)
    finite = bool(np.all(np.isfinite(states)) and np.all(np.isfinite(actions_arr)))
    return RunMetrics(
        displacement_rms=displacement_rms(states),
        velocity_rms=velocity_rms(states),
        displacement_peak=displacement_peak(states),
        control_rms=control_rms(actions_arr),
        control_effort=control_effort(actions_arr, dt=dt),
        oscillation_score=oscillation_score(states),
        tire_deflection_rms=tire_deflection_rms(states, z2_star=z2_star),
        tire_off_fraction=tire_off_fraction(states),
        finite=finite,
    )
