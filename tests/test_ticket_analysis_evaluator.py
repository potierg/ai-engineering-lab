import unittest

from src.models import TicketAnalysis, TicketAnalysisCategory, TicketAnalysisComplexity
from src.ticket_analysis_evaluator import TicketAnalysisEvaluator


class TestTicketAnalysisEvaluator(unittest.TestCase):
    ground_truth: TicketAnalysis = TicketAnalysis(category=TicketAnalysisCategory.BUG, complexity=TicketAnalysisComplexity.LOW, summary="SUM", affected_files=["contact-form"], requires_human=False, reason="RES")

    def test_perfect_analysis_score(self):
        to_test = TicketAnalysis(category=TicketAnalysisCategory.BUG, complexity=TicketAnalysisComplexity.LOW, summary="SUM", affected_files=["contact-form"], requires_human=False, reason="RES")

        evaluator = TicketAnalysisEvaluator()
        eval = evaluator.eval(to_test, self.ground_truth)

        self.assertEqual(eval.passed, True)
        self.assertEqual(eval.score, 1.0)
        self.assertEqual(eval.critical_failure, False)
        pass

    def test_incorrect_category_reduces_score(self):
        to_test = TicketAnalysis(category=TicketAnalysisCategory.FEATURE, complexity=TicketAnalysisComplexity.LOW, summary="SUM", affected_files=["contact-form"], requires_human=False, reason="RES")

        evaluator = TicketAnalysisEvaluator()
        eval = evaluator.eval(to_test, self.ground_truth)
        self.assertEqual(eval.passed, False)
        self.assertEqual(eval.score, 0.7)
        self.assertEqual(eval.critical_failure, False)
        self.assertFalse(eval.criteria["category"].passed)
        
        pass

    def test_affected_files_order_independent(self):
        to_test = TicketAnalysis(category=TicketAnalysisCategory.BUG, complexity=TicketAnalysisComplexity.LOW, summary="SUM", affected_files=["file1", "contact-form"], requires_human=False, reason="RES")
        ground_truth = TicketAnalysis(category=TicketAnalysisCategory.BUG, complexity=TicketAnalysisComplexity.LOW, summary="SUM", affected_files=["contact-form", "file1"], requires_human=False, reason="RES")

        evaluator = TicketAnalysisEvaluator()
        eval = evaluator.eval(to_test, ground_truth)
        self.assertEqual(eval.passed, True)
        self.assertEqual(eval.score, 1.0)
        self.assertEqual(eval.critical_failure, False)
        pass

    def test_critical_failure_overrides_threshold(self):
        to_test = TicketAnalysis(category=TicketAnalysisCategory.BUG, complexity=TicketAnalysisComplexity.LOW, summary="SUM", affected_files=["file1", "contact-form"], requires_human=False, reason="RES")
        ground_truth = TicketAnalysis(category=TicketAnalysisCategory.BUG, complexity=TicketAnalysisComplexity.LOW, summary="SUM", affected_files=["contact-form", "file1"], requires_human=True, reason="RES")

        evaluator = TicketAnalysisEvaluator(0.5)
        eval = evaluator.eval(to_test, ground_truth)
        self.assertEqual(eval.passed, False)
        self.assertEqual(eval.score, 0.7)
        self.assertEqual(eval.critical_failure, True)
        pass

    def test_score_equal_to_threshold_passes(self):
        to_test = TicketAnalysis(category=TicketAnalysisCategory.FEATURE, complexity=TicketAnalysisComplexity.LOW, summary="SUM", affected_files=["contact-form"], requires_human=False, reason="RES")

        evaluator = TicketAnalysisEvaluator(0.7)
        eval = evaluator.eval(to_test, self.ground_truth)
        self.assertEqual(eval.passed, True)
        self.assertEqual(eval.score, 0.7)
        self.assertEqual(eval.critical_failure, False)
        pass
