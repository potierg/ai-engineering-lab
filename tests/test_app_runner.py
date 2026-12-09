import unittest
from unittest.mock import MagicMock

from src.main import App
from src.models import ModelConfig

class TestAppRunner(unittest.TestCase):
    def test_runner_not_execute_generate_if_cost_too_high(self):
        app = App()
        app.set_requested_output_token(10000)
        app.set_limit_cost_per_request(0.01)
        app.set_model_config(ModelConfig("gpt-5.4", 20000, 2000, 10, 15))

        prompt = "This prompt is not gonna work";

        passed = app.verify_cost(prompt)
        self.assertFalse(passed)

        app.generate_response = MagicMock(return_value=1)

        res = app.execute(prompt)
        self.assertEqual(res, 1)
        app.generate_response.assert_not_called()