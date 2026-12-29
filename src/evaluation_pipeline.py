from dataclasses import dataclass
import dataclasses
import json

from src.batch_evaluator import BatchEvaluator, Dataset, DatasetEvaluation
from src.fixture_loader import Fixture
from src.models import _json_default
from src.regression_evaluator import RegressionEvaluator, RegressionPolicy, RegressionResult

@dataclass
class EvaluationPipelineFixture:
    total_cases: int = 0
    mean_score: float = 0.0
    acceptance_rate: float = 0.0
    critical_failures: int = 0

@dataclass
class EvaluationPipelineResult:
    policy: RegressionPolicy
    baseline: None | EvaluationPipelineFixture = None
    candidate: None | EvaluationPipelineFixture = None
    regression: None | RegressionResult = None

    baseline_version: str = ""
    candidate_version: str = ""
    dataset_version: str = ""

    def to_json(self, indent: bool = False):
        return json.dumps(dataclasses.asdict(self), ensure_ascii=False, indent=4 if indent==True else None, default=_json_default)

class EvaluationPipeline:

    policy: RegressionPolicy;

    def __init__(self):
        self.policy = RegressionPolicy()

    def set_policy(self, policy: RegressionPolicy):
        self.policy = policy

    def eval(self, dataset: Dataset, baseline: Fixture, candidate: Fixture) -> EvaluationPipelineResult:
        if (baseline.dataset_version != candidate.dataset_version):
            raise Exception("The dataset version doesn't match between the 2 fixtures")

        if (baseline.dataset_version != dataset.version):
            raise Exception("The dataset version doesn't match the 2 fixtures")

        rapport: EvaluationPipelineResult = EvaluationPipelineResult(
            policy=self.policy,
            baseline_version=baseline.version,
            candidate_version=candidate.version,
            dataset_version=dataset.version
        )

        batch_evaluator = BatchEvaluator()

        baseline_dataset_eval: DatasetEvaluation = batch_evaluator.eval(dataset, baseline.results)
        rapport.baseline = EvaluationPipelineFixture(
            total_cases=baseline_dataset_eval.total_cases,
            mean_score=baseline_dataset_eval.mean_score,
            acceptance_rate=baseline_dataset_eval.acceptance_rate,
            critical_failures=baseline_dataset_eval.critical_failures
        )
        candidate_dataset_eval: DatasetEvaluation = batch_evaluator.eval(dataset, candidate.results)
        rapport.candidate = EvaluationPipelineFixture(
            total_cases=candidate_dataset_eval.total_cases,
            mean_score=candidate_dataset_eval.mean_score,
            acceptance_rate=candidate_dataset_eval.acceptance_rate,
            critical_failures=candidate_dataset_eval.critical_failures
        )

        regression = RegressionEvaluator(rapport.policy).eval(baseline_dataset_eval, candidate_dataset_eval)
        rapport.regression = regression
        return rapport