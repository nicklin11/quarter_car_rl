from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

from quarter_car_rl.metrics import RunMetrics


RESULTS_DIR = Path("quarter_car_rl/quarter_car_rl_results")


def ensure_results_dir(base_dir: str | Path = RESULTS_DIR) -> Path:
    path = Path(base_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def scenario_artifact_dir(scenario_name: str, base_dir: str | Path = RESULTS_DIR) -> Path:
    return ensure_results_dir(base_dir) / scenario_name


def comparison_artifact_dir(scenario_name: str, base_dir: str | Path = RESULTS_DIR) -> Path:
    return scenario_artifact_dir(scenario_name, base_dir=base_dir) / "comparison"


def write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")
    return path


@dataclass(slots=True)
class RunSummary:
    scenario: dict[str, Any]
    mode: str
    metrics: RunMetrics
    states_path: str | None = None
    actions_path: str | None = None
    plot_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "mode": self.mode,
            "metrics": self.metrics.to_dict(),
            "states_path": self.states_path,
            "actions_path": self.actions_path,
            "plot_path": self.plot_path,
            "metadata": self.metadata,
        }


@dataclass(slots=True)
class ComparisonSummary:
    scenario: dict[str, Any]
    baseline: RunSummary
    controlled: RunSummary | None
    quality_results: dict[str, Any] = field(default_factory=dict)
    conclusion: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "baseline": self.baseline.to_dict(),
            "controlled": None if self.controlled is None else self.controlled.to_dict(),
            "quality_results": self.quality_results,
            "conclusion": self.conclusion,
        }


def export_summary(summary: RunSummary | ComparisonSummary, path: str | Path) -> Path:
    return write_json(path, summary.to_dict())


def export_manifest(records: list[dict[str, Any]], path: str | Path) -> Path:
    return write_json(path, {"artifacts": records})
