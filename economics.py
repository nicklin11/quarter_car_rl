from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any


@dataclass(frozen=True, slots=True)
class EconomicInputs:
    labor_hours: float
    compute_hours: float
    artifact_count: int
    report_pages: int
    estimated_rate_per_hour: float = 1500.0
    estimated_compute_rate_per_hour: float = 50.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class EconomicSummary:
    labor_cost: float
    compute_cost: float
    total_cost: float
    inputs: EconomicInputs

    def to_dict(self) -> dict[str, Any]:
        return {
            "labor_cost": self.labor_cost,
            "compute_cost": self.compute_cost,
            "total_cost": self.total_cost,
            "inputs": self.inputs.to_dict(),
        }


def estimate_economic_summary(inputs: EconomicInputs) -> EconomicSummary:
    labor_cost = inputs.labor_hours * inputs.estimated_rate_per_hour
    compute_cost = inputs.compute_hours * inputs.estimated_compute_rate_per_hour
    total_cost = labor_cost + compute_cost
    return EconomicSummary(
        labor_cost=labor_cost,
        compute_cost=compute_cost,
        total_cost=total_cost,
        inputs=inputs,
    )

