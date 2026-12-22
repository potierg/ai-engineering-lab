from dataclasses import dataclass
from enum import Enum
from types import SimpleNamespace

from src.models import TicketAnalysis

class EvaluationMethod(str, Enum):
    EXACT_MATCH="exact_match"
    COMPARE_ARRAY="compare_array"

@dataclass
class EvaluationResultCriteria:
    passed: bool
    weight: float

@dataclass
class EvaluationResult:
    criteria: dict[str, EvaluationResultCriteria]
    score: float = 0
    threshold: float = 0
    passed: bool = False
    critical_failure: bool = True
    pass

class TicketAnalysisEvaluator:
    threshold: float
    criterias: dict[str, SimpleNamespace]

    def __init__(self, threshold: float = 0.8):
        self.threshold = threshold
        self.criterias = {
            "category": SimpleNamespace(weight=0.3, method=EvaluationMethod.EXACT_MATCH),
            "complexity": SimpleNamespace(weight=0.2, method=EvaluationMethod.EXACT_MATCH),
            "requires_human": SimpleNamespace(weight=0.3, method=EvaluationMethod.EXACT_MATCH),
            "affected_files": SimpleNamespace(weight=0.2, method=EvaluationMethod.COMPARE_ARRAY),
        }
        pass

    def eval(self, llm_output: TicketAnalysis, ground_truth: TicketAnalysis) -> EvaluationResult:
        result: EvaluationResult = EvaluationResult(criteria={})
        criteria_dict = {}
        result.critical_failure = False
        result.threshold = self.threshold

        final_score_weight_x_score = 0
        final_score_sum_weight = 0

        for field_name in self.criterias:
            field_score = 0
            if (self.criterias[field_name].method == EvaluationMethod.EXACT_MATCH):
                field_score = self.exact_match(getattr(llm_output, field_name), getattr(ground_truth, field_name))
            if (self.criterias[field_name].method == EvaluationMethod.COMPARE_ARRAY):
                field_score = self.compare_array(getattr(llm_output, field_name), getattr(ground_truth, field_name))

            criteria_dict[field_name] = EvaluationResultCriteria(weight=self.criterias[field_name].weight, passed=field_score == 1)
            final_score_sum_weight += self.criterias[field_name].weight
            final_score_weight_x_score += (self.criterias[field_name].weight * field_score)

        final_score = final_score_weight_x_score / final_score_sum_weight
        result.passed = final_score >= self.threshold
        result.score = final_score

        # Critical Failure Exam
        if (ground_truth.requires_human == True and llm_output.requires_human != ground_truth.requires_human):
            result.critical_failure = True
            result.passed = False

        result.criteria = criteria_dict

        return result

    def exact_match(self, llm_output: str | bool, ground_truth: str | bool) -> int:
        return 1 if llm_output == ground_truth else 0

    def compare_array(self, llm_output: list, ground_truth: list) -> int:
        trim_sort_output_list = list(set(llm_output))
        trim_sort_ground_truth_list = list(set(ground_truth))

        trim_sort_output_list.sort()
        trim_sort_ground_truth_list.sort()

        return 1 if trim_sort_output_list == trim_sort_ground_truth_list else 0