import unittest
from src.models import ModelConfig
from src.budget_manager import BudgetManager


modelConfig = ModelConfig("lab-model-v1", 32000, 8000, 2, 10)
budgetManager = BudgetManager()

class TestBudgetManager(unittest.TestCase):

    def test_scenario_A(self):
        cost = budgetManager.check(10000, 2000, modelConfig, 0.10)
        self.assertTrue(cost.allowed)
        self.assertEqual(cost.estimated_input_tokens, 10000)
        self.assertEqual(cost.requested_output_tokens, 2000)
        self.assertEqual(cost.estimated_max_cost_usd, 0.04)
        self.assertIsNone(cost.reason)

    def test_scenario_B(self):
        cost = budgetManager.check(30000, 4000, modelConfig, 1)
        self.assertFalse(cost.allowed)
        self.assertEqual(cost.estimated_input_tokens, 30000)
        self.assertEqual(cost.requested_output_tokens, 4000)
        self.assertEqual(cost.estimated_max_cost_usd, 0.1)
        self.assertEqual(cost.reason, "Exceed Context Window Limit (max: 32000 tokens).")

    def test_scenario_C(self):
        cost = budgetManager.check(5000, 9000, modelConfig, 1)
        self.assertFalse(cost.allowed)
        self.assertEqual(cost.estimated_input_tokens, 5000)
        self.assertEqual(cost.requested_output_tokens, 9000)
        self.assertEqual(cost.estimated_max_cost_usd, 0.09999999999999999)
        self.assertEqual(cost.reason, "Exceed Model Max Output Token Limit (max: 8000 tokens).")

    def test_scenario_D(self):
        cost = budgetManager.check(10000, 5000, modelConfig, 0.05)
        self.assertFalse(cost.allowed)
        self.assertEqual(cost.estimated_input_tokens, 10000)
        self.assertEqual(cost.requested_output_tokens, 5000)
        self.assertEqual(cost.estimated_max_cost_usd, 0.07)
        self.assertEqual(cost.reason, "The total cost exceed the budget allowed")

    def test_scenario_E(self):
        cost = budgetManager.check(24000, 8000, modelConfig, 0.128)
        self.assertTrue(cost.allowed)
        self.assertEqual(cost.estimated_input_tokens, 24000)
        self.assertEqual(cost.requested_output_tokens, 8000)
        self.assertEqual(cost.estimated_max_cost_usd, 0.128)
        self.assertIsNone(cost.reason)

    def test_scenario_F(self):
        cost = budgetManager.check(10000, 2000, modelConfig, 0)
        self.assertFalse(cost.allowed)
        self.assertEqual(cost.estimated_input_tokens, 10000)
        self.assertEqual(cost.requested_output_tokens, 2000)
        self.assertEqual(cost.estimated_max_cost_usd, 0.04)
        self.assertEqual(cost.reason, "The total cost exceed the budget allowed")

    def test_scenario_G(self):
        cost = budgetManager.check(-100, 2000, modelConfig, 1)
        self.assertTrue(cost.allowed)
        self.assertEqual(cost.estimated_input_tokens, 0)
        self.assertEqual(cost.requested_output_tokens, 2000)
        self.assertEqual(cost.estimated_max_cost_usd, 0.02)
        self.assertIsNone(cost.reason)
