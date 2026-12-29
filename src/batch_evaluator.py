from dataclasses import dataclass
from enum import Enum
from typing import Any

from src.models import TicketAnalysis
from src.ticket_analysis_evaluator import EvaluationResult, TicketAnalysisEvaluator

class DatasetTag(str, Enum):
    NOMINAL= "nominal"
    EDGE = "edge"
    ADVERSARIAL = "adversarial"


@dataclass
class DatasetCase:
    id: str
    input: dict[str, str]
    expected: TicketAnalysis
    tags: list[DatasetTag]

@dataclass
class Dataset:
    name: str
    version: str
    description: str
    cases: list[DatasetCase]

@dataclass
class DatasetEvaluation:
    results: dict[str, EvaluationResult]
    total_cases: int = 0
    accepted_cases: int = 0
    rejected_cases: int = 0
    critical_failures: int = 0
    mean_score: float = 0
    acceptance_rate: float = 0
    critical_failure_rate: float = 0


class BatchEvaluator:
    ticket_evaluator: TicketAnalysisEvaluator

    def __init__(self):
        self.ticket_evaluator = TicketAnalysisEvaluator()
        

    def set_threshold(self, threshold: float):
        self.ticket_evaluator.threshold = threshold

    def eval(self, dataset: Dataset, tickets: dict[str, TicketAnalysis]):
        evaluation = DatasetEvaluation(results={})
        results = {}
        total_score = 0

        dataset_ids = []
        for case in dataset.cases:
            if (case.id not in tickets.keys()):
                raise Exception("Missing Ticket Analysis for id:" + case.id)

            dataset_ids.append(case.id)

        if (set(tickets.keys()) != set(dataset_ids)):
            raise Exception("Invalid Ticket Analysis detected")

        for case in dataset.cases:
            if (case.id not in tickets.keys()):
                raise Exception("Missing Ticket Analysis for id:" + case.id)

            ticket = tickets[case.id]
            eval_result = self.ticket_evaluator.eval(ticket, case.expected)
            results[case.id] = eval_result
            evaluation.total_cases += 1
            total_score += eval_result.score
            if (eval_result.passed):
                evaluation.accepted_cases += 1
            else:
                evaluation.rejected_cases += 1

            if (eval_result.critical_failure):
                evaluation.critical_failures += 1

            pass

        evaluation.results = results
        if (evaluation.total_cases == 0):
            return evaluation

        evaluation.mean_score = total_score / evaluation.total_cases
        evaluation.acceptance_rate = evaluation.accepted_cases / evaluation.total_cases
        evaluation.critical_failure_rate = evaluation.critical_failures / evaluation.total_cases
        
        return evaluation