from dataclasses import dataclass
import math

from src.batch_evaluator import DatasetEvaluation
from src.ticket_analysis_evaluator import EvaluationResult

@dataclass
class RegressionPolicy:
    max_mean_score_drop: float = 0.02
    max_acceptance_rate_drop: float = 0.05
    max_critical_failures: int = 0
    max_regressed_cases: int = 0

    def __post_init__(self):
        for name in ("max_mean_score_drop", "max_acceptance_rate_drop"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number between 0 and 1")
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")

        for name in ("max_critical_failures", "max_regressed_cases"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be a non-negative integer")
            if value < 0:
                raise ValueError(f"{name} must be a non-negative integer")

@dataclass
class RegressionResult:
    regressed_cases: list[str]
    improved_cases: list[str]
    new_critical_cases: list[str]
    violations: list[str]
    passed: bool = False
    mean_score_delta: float = 0
    acceptance_rate_delta: float = 0
    critical_failures_delta: int = 0


class RegressionEvaluator:
    policy: RegressionPolicy

    def __init__(self, policy: RegressionPolicy):
        self.policy = policy
        pass

    def eval(self, baseline: DatasetEvaluation, candidate: DatasetEvaluation) -> RegressionResult:
        if (baseline.total_cases != candidate.total_cases):
            raise Exception("The two evaluations contains differents ammount of cases")

        keys_results_baseline: set[str] = set(baseline.results.keys())
        keys_results_candidate: set[str] = set(candidate.results.keys())

        if (keys_results_baseline != keys_results_candidate):
            raise Exception("The two evaluations contain differents results")

        if (len(keys_results_baseline) == 0):
            raise Exception("The evaluations batches are empty")

        result = RegressionResult(regressed_cases=[], improved_cases=[], new_critical_cases=[], violations=[])

        result.mean_score_delta = candidate.mean_score - baseline.mean_score
        result.acceptance_rate_delta = candidate.acceptance_rate - baseline.acceptance_rate
        result.critical_failures_delta = candidate.critical_failures - baseline.critical_failures

        for key_result in keys_results_baseline:
            result_baseline: EvaluationResult = baseline.results[key_result]
            result_candidate: EvaluationResult = candidate.results[key_result]

            if (result_baseline.critical_failure == False and result_candidate.critical_failure):
                result.new_critical_cases.append(key_result)

            if (result_baseline.passed == False and result_candidate.passed):
                result.improved_cases.append(key_result)

            if (result_baseline.passed and result_candidate.passed == False):
                result.regressed_cases.append(key_result)


        result.violations = []
        mean_score_drop = -result.mean_score_delta
        if (
            mean_score_drop > self.policy.max_mean_score_drop
            and not math.isclose(
                mean_score_drop,
                self.policy.max_mean_score_drop,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        ):
            result.violations.append("MEAN_SCORE_DROP_EXCEEDED")

        acceptance_rate_drop = -result.acceptance_rate_delta
        if (
            acceptance_rate_drop > self.policy.max_acceptance_rate_drop
            and not math.isclose(
                acceptance_rate_drop,
                self.policy.max_acceptance_rate_drop,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        ):
            result.violations.append("ACCEPTANCE_RATE_DROP_EXCEEDED")
        if (candidate.critical_failures > self.policy.max_critical_failures):
            result.violations.append("CRITICAL_FAILURES_EXCEEDED")
        if (len(result.regressed_cases) > self.policy.max_regressed_cases):
            result.violations.append("REGRESSED_CASES_EXCEEDED")

        result.passed = len(result.violations) == 0

        return result

    pass
