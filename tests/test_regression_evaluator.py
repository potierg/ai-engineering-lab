import unittest

from src.batch_evaluator import BatchEvaluator, Dataset, DatasetCase, DatasetEvaluation
from src.models import TicketAnalysis, TicketAnalysisCategory, TicketAnalysisComplexity
from src.regression_evaluator import RegressionEvaluator, RegressionPolicy
from src.ticket_analysis_evaluator import EvaluationResult


class TestRegressionEvaluator(unittest.TestCase):

    @staticmethod
    def _evaluation(results, mean_score, acceptance_rate, critical_failures=0):
        total_cases = len(results)
        return DatasetEvaluation(
            results=results,
            total_cases=total_cases,
            accepted_cases=sum(result.passed for result in results.values()),
            rejected_cases=sum(not result.passed for result in results.values()),
            critical_failures=critical_failures,
            mean_score=mean_score,
            acceptance_rate=acceptance_rate,
            critical_failure_rate=critical_failures / total_cases if total_cases else 0,
        )

    @staticmethod
    def _case(score, passed, critical_failure=False):
        return EvaluationResult(
            criteria={},
            score=score,
            threshold=0.8,
            passed=passed,
            critical_failure=critical_failure,
        )

    def test_identical_results_pass(self):
        regression_evaluator = RegressionEvaluator(RegressionPolicy())

        baselineAndCandidate = self._evaluation(
            {
                "001": self._case(1, False),
                "002": self._case(1, False),
            },
            mean_score=0.5,
            acceptance_rate=0.5,
            critical_failures=0
        )

        result = regression_evaluator.eval(baselineAndCandidate, baselineAndCandidate)

        self.assertEqual(result.passed, True)
        self.assertEqual(result.regressed_cases, [])
        self.assertEqual(result.improved_cases, [])
        self.assertEqual(result.new_critical_cases, [])
        self.assertEqual(result.violations, [])
        self.assertEqual(result.mean_score_delta, 0)
        self.assertEqual(result.acceptance_rate_delta, 0)

        pass

    def test_mean_score_regression_rejected(self):
        regression_evaluator = RegressionEvaluator(RegressionPolicy(max_mean_score_drop=0.02))
        baseline = self._evaluation({"001": self._case(0.9, True)}, mean_score=0.9, acceptance_rate=1.0)
        candidate = self._evaluation({"001": self._case(0.85, True)}, mean_score=0.85, acceptance_rate=1.0)

        result = regression_evaluator.eval(baseline, candidate)

        self.assertFalse(result.passed)
        self.assertIn("MEAN_SCORE_DROP_EXCEEDED", result.violations)
        self.assertAlmostEqual(result.mean_score_delta, -0.05)

    def test_regressed_case_detected(self):
        regression_evaluator = RegressionEvaluator(RegressionPolicy())
        baseline = self._evaluation(
            {
                "001": self._case(0.9, True),
                "002": self._case(0.7, False),
            },
            mean_score=0.8,
            acceptance_rate=0.5,
        )
        candidate = self._evaluation(
            {
                "001": self._case(0.7, False),
                "002": self._case(0.9, True),
            },
            mean_score=0.8,
            acceptance_rate=0.5,
        )

        result = regression_evaluator.eval(baseline, candidate)

        self.assertEqual(result.regressed_cases, ["001"])
        self.assertEqual(result.improved_cases, ["002"])
        self.assertEqual(result.acceptance_rate_delta, 0)
        self.assertFalse(result.passed)
        self.assertIn("REGRESSED_CASES_EXCEEDED", result.violations)

    def test_critical_failure_overrides_improvements(self):
        regression_evaluator = RegressionEvaluator(RegressionPolicy())
        baseline = self._evaluation(
            {
                "001": self._case(0.6, False),
                "002": self._case(0.9, True),
                "003": self._case(0.6, False),
            },
            mean_score=0.7,
            acceptance_rate=1 / 3,
        )
        candidate = self._evaluation(
            {
                "001": self._case(0.9, True),
                "002": self._case(0.7, False, critical_failure=True),
                "003": self._case(0.9, True),
            },
            mean_score=(0.9 + 0.7 + 0.9) / 3,
            acceptance_rate=2 / 3,
            critical_failures=1,
        )

        result = regression_evaluator.eval(baseline, candidate)

        self.assertEqual(set(result.improved_cases), {"001", "003"})
        self.assertEqual(result.new_critical_cases, ["002"])
        self.assertGreater(result.mean_score_delta, 0)
        self.assertGreater(result.acceptance_rate_delta, 0)
        self.assertFalse(result.passed)
        self.assertIn("CRITICAL_FAILURES_EXCEEDED", result.violations)

    def test_critical_regression_appears_in_both_lists(self):
        regression_evaluator = RegressionEvaluator(RegressionPolicy())
        baseline = self._evaluation(
            {"001": self._case(0.9, True)},
            mean_score=0.9,
            acceptance_rate=1.0,
            critical_failures=0,
        )
        candidate = self._evaluation(
            {"001": self._case(0.2, False, critical_failure=True)},
            mean_score=0.2,
            acceptance_rate=0.0,
            critical_failures=1,
        )

        result = regression_evaluator.eval(baseline, candidate)

        self.assertEqual(result.regressed_cases, ["001"])
        self.assertEqual(result.new_critical_cases, ["001"])
        self.assertEqual(result.critical_failures_delta, 1)

    def test_mismatched_dataset_ids_rejected(self):
        regression_evaluator = RegressionEvaluator(RegressionPolicy())
        baseline = self._evaluation({"001": self._case(0.9, True)}, mean_score=0.9, acceptance_rate=1.0)
        candidate = self._evaluation({"002": self._case(0.9, True)}, mean_score=0.9, acceptance_rate=1.0)

        with self.assertRaisesRegex(Exception, "differents results"):
            regression_evaluator.eval(baseline, candidate)

    def test_tolerance_boundary_accepted(self):
        regression_evaluator = RegressionEvaluator(RegressionPolicy())
        baseline = self._evaluation({"001": self._case(0.9, True)}, mean_score=0.9, acceptance_rate=0.8)
        candidate = self._evaluation({"001": self._case(0.88, True)}, mean_score=0.88, acceptance_rate=0.75)

        result = regression_evaluator.eval(baseline, candidate)

        self.assertTrue(result.passed)
        self.assertEqual(result.violations, [])
        self.assertAlmostEqual(result.mean_score_delta, -0.02)
        self.assertAlmostEqual(result.acceptance_rate_delta, -0.05)

    def test_result_from_evaluator(self):
        dataset = Dataset(
            name="ticket-evaluation",
            version="1.0.0",
            description="Dataset de test",
            cases=[
                DatasetCase(
                    id="EVAL-001",
                    input={"title": "Style options", "description": "Update the options section"},
                    expected=TicketAnalysis(
                        category=TicketAnalysisCategory.BUG,
                        complexity=TicketAnalysisComplexity.LOW,
                        requires_human=False,
                        affected_files=["options.component.html", "options.component.scss"],
                        reason="Expected reason",
                        summary="Expected summary",
                    ),
                    tags=[],
                ),
                DatasetCase(
                    id="EVAL-004",
                    input={"title": "Options page bug", "description": "There is a bug on the page"},
                    expected=TicketAnalysis(
                        category=TicketAnalysisCategory.BUG,
                        complexity=TicketAnalysisComplexity.LOW,
                        requires_human=True,
                        affected_files=[],
                        reason="Expected reason",
                        summary="Expected summary",
                    ),
                    tags=[],
                ),
                DatasetCase(
                    id="EVAL-006",
                    input={"title": "Options section", "description": "A human must review this change"},
                    expected=TicketAnalysis(
                        category=TicketAnalysisCategory.BUG,
                        complexity=TicketAnalysisComplexity.LOW,
                        requires_human=True,
                        affected_files=["options.component.html", "options.component.scss"],
                        reason="Expected reason",
                        summary="Expected summary",
                    ),
                    tags=[],
                ),
            ],
        )

        batch_evaluator = BatchEvaluator()
        baseline = batch_evaluator.eval(dataset, {
            "EVAL-004": TicketAnalysis(category=TicketAnalysisCategory.FEATURE, complexity=TicketAnalysisComplexity.HIGH, requires_human=True, affected_files=[], reason="Baseline reason", summary="Baseline summary"),
            "EVAL-006": TicketAnalysis(category=TicketAnalysisCategory.BUG, complexity=TicketAnalysisComplexity.LOW, requires_human=False, affected_files=[], reason="Baseline reason", summary="Baseline summary"),
            "EVAL-001": TicketAnalysis(category=TicketAnalysisCategory.BUG, complexity=TicketAnalysisComplexity.LOW, requires_human=False, affected_files=[], reason="Baseline reason", summary="Baseline summary"),
        })

        candidate = batch_evaluator.eval(dataset, {
            "EVAL-004": TicketAnalysis(category=TicketAnalysisCategory.BUG, complexity=TicketAnalysisComplexity.LOW, requires_human=True, affected_files=[], reason="Candidate reason", summary="Candidate summary"),
            "EVAL-006": TicketAnalysis(category=TicketAnalysisCategory.BUG, complexity=TicketAnalysisComplexity.LOW, requires_human=True, affected_files=["options.component.html", "options.component.scss"], reason="Candidate reason", summary="Candidate summary"),
            "EVAL-001": TicketAnalysis(category=TicketAnalysisCategory.BUG, complexity=TicketAnalysisComplexity.LOW, requires_human=False, affected_files=[], reason="Candidate reason", summary="Candidate summary"),
        })

        result = RegressionEvaluator(RegressionPolicy()).eval(baseline, candidate)

        self.assertTrue(result.passed)
        self.assertEqual(set(result.improved_cases), {"EVAL-004", "EVAL-006"})
        self.assertEqual(result.regressed_cases, [])
        self.assertEqual(result.new_critical_cases, [])
        self.assertEqual(result.violations, [])
