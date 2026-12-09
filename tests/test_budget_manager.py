from decimal import Decimal
import unittest
from src.models import ModelConfig
from src.budget_manager import BudgetManager


modelConfig = ModelConfig("lab-model-v1", 32000, 8000, Decimal("2"), Decimal("10"))
budgetManager = BudgetManager()

class TestBudgetManager(unittest.TestCase):

    def test_scenario_A(self):
        cost = budgetManager.check(10000, 2000, modelConfig, 0.10)
        self.assertTrue(cost.allowed)
        self.assertEqual(cost.estimated_input_tokens, 10000)
        self.assertEqual(cost.requested_output_tokens, 2000)
        self.assertEqual(cost.estimated_max_cost_usd, Decimal("0.04"))
        self.assertIsNone(cost.reason)

    def test_scenario_B(self):
        cost = budgetManager.check(30000, 4000, modelConfig, 1)
        self.assertFalse(cost.allowed)
        self.assertEqual(cost.estimated_input_tokens, 30000)
        self.assertEqual(cost.requested_output_tokens, 4000)
        self.assertEqual(cost.estimated_max_cost_usd, Decimal("0.1"))
        self.assertEqual(cost.reason, "Exceed Context Window Limit (max: 32000 tokens).")

    def test_scenario_C(self):
        cost = budgetManager.check(5000, 9000, modelConfig, 1)
        self.assertFalse(cost.allowed)
        self.assertEqual(cost.estimated_input_tokens, 5000)
        self.assertEqual(cost.requested_output_tokens, 9000)
        self.assertEqual(cost.estimated_max_cost_usd, Decimal("0.10"))
        self.assertEqual(cost.reason, "Exceed Model Max Output Token Limit (max: 8000 tokens).")

    def test_scenario_D(self):
        cost = budgetManager.check(10000, 5000, modelConfig, 0.05)
        self.assertFalse(cost.allowed)
        self.assertEqual(cost.estimated_input_tokens, 10000)
        self.assertEqual(cost.requested_output_tokens, 5000)
        self.assertEqual(cost.estimated_max_cost_usd, Decimal("0.07"))
        self.assertEqual(cost.reason, "The total cost exceed the budget allowed")

    def test_scenario_E(self):
        cost = budgetManager.check(24000, 8000, modelConfig, 0.128)
        self.assertTrue(cost.allowed)
        self.assertEqual(cost.estimated_input_tokens, 24000)
        self.assertEqual(cost.requested_output_tokens, 8000)
        self.assertEqual(cost.estimated_max_cost_usd, Decimal("0.128"))
        self.assertIsNone(cost.reason)

    def test_scenario_F(self):
        cost = budgetManager.check(10000, 2000, modelConfig, 0)
        self.assertFalse(cost.allowed)
        self.assertEqual(cost.estimated_input_tokens, 10000)
        self.assertEqual(cost.requested_output_tokens, 2000)
        self.assertEqual(cost.estimated_max_cost_usd, Decimal("0.04"))
        self.assertEqual(cost.reason, "The total cost exceed the budget allowed")

    def test_scenario_G(self):
        with self.assertRaisesRegex(Exception, "Invalid input values"):
            budgetManager.check(-100, 2000, modelConfig, 1)

    def test_calculate_max_output_tokens(self):
        modelConfig = ModelConfig("lab-model-v1", 50000, 8000, Decimal("2"), Decimal("10"))
        max_output_token = budgetManager.calculate_max_output_tokens(10000, 5000, modelConfig, Decimal("1"))
        self.assertEqual(max_output_token, 5000)


    def test_calculate_max_output_tokens_chalenge(self):
        modelConfig = ModelConfig("lab-model-v1", 32000, 8000, Decimal("2"), Decimal("10"))
        max_output_token = budgetManager.calculate_max_output_tokens(28000, 8000, modelConfig, Decimal("0.09"))
        self.assertEqual(max_output_token, 3400)

        modelConfig = ModelConfig("lab-model-v1", 31000, 8000, Decimal("2"), Decimal("10"))
        max_output_token = budgetManager.calculate_max_output_tokens(28000, 8000, modelConfig, Decimal("0.09"))
        self.assertEqual(max_output_token, 3000)

        modelConfig = ModelConfig("lab-model-v1", 36000, 8000, Decimal("2"), Decimal("10"))
        max_output_token = budgetManager.calculate_max_output_tokens(14000, 5000, modelConfig, Decimal("1"))
        self.assertEqual(max_output_token, 5000)
        
        modelConfig = ModelConfig("lab-model-v1", 36000, 8000, Decimal("2"), Decimal("10"))
        max_output_token = budgetManager.calculate_max_output_tokens(14000, 9000, modelConfig, Decimal("0.1"))
        self.assertEqual(max_output_token, 7200)
        
        modelConfig = ModelConfig("lab-model-v1", 29000, 8000, Decimal("2"), Decimal("10"))
        max_output_token = budgetManager.calculate_max_output_tokens(26000, 13000, modelConfig, Decimal("1"))
        self.assertEqual(max_output_token, 3000)
        