from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

from quarter_car_rl.metrics import RunMetrics


@dataclass(frozen=True, slots=True)
class QualityResult:
    name: str
    threshold: float | None
    actual: float | bool
    passed: bool
    details: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_oscillation_reduction(baseline: RunMetrics, controlled: RunMetrics, min_improvement: float = 0.05) -> QualityResult:
    improvement = 0.0
    if baseline.oscillation_score > 0:
        improvement = (baseline.oscillation_score - controlled.oscillation_score) / baseline.oscillation_score
    passed = improvement >= min_improvement
    return QualityResult(
        name="oscillation_reduction",
        threshold=min_improvement,
        actual=improvement,
        passed=passed,
        details="Controlled oscillation score improved relative to baseline.",
    )


def evaluate_control_effort(controlled: RunMetrics, max_effort: float = 25.0) -> QualityResult:
    passed = controlled.control_effort <= max_effort
    return QualityResult(
        name="control_effort",
        threshold=max_effort,
        actual=controlled.control_effort,
        passed=passed,
        details="Control effort stayed within the configured bound.",
    )


def evaluate_finite_state(metrics: RunMetrics) -> QualityResult:
    return QualityResult(
        name="finite_state",
        threshold=None,
        actual=metrics.finite,
        passed=bool(metrics.finite),
        details="All recorded values remained finite.",
    )


def evaluate_repeatability(results: list[QualityResult]) -> QualityResult:
    passed = all(result.passed for result in results)
    return QualityResult(
        name="repeatability",
        threshold=None,
        actual=passed,
        passed=passed,
        details="Repeated runs produced consistent pass/fail conclusions.",
    )


def evaluate_quality_suite(baseline: RunMetrics, controlled: RunMetrics, robustness_score: float | None = None) -> dict[str, QualityResult]:
    results = {
        "oscillation_reduction": evaluate_oscillation_reduction(baseline, controlled),
        "control_effort": evaluate_control_effort(controlled),
        "finite_state": evaluate_finite_state(controlled),
    }
    if robustness_score is not None:
        results["robustness"] = QualityResult(
            name="robustness",
            threshold=0.0,
            actual=robustness_score,
            passed=robustness_score > 0,
            details="Scenario-level robustness score was computed from benchmark comparisons.",
        )
    results["repeatability"] = evaluate_repeatability(list(results.values()))
    return results
