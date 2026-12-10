import unittest
from unittest.mock import MagicMock

from src.main import App
from src.models import ModelConfig

class TestAppRunner(unittest.TestCase):
    def test_runner_not_execute_generate_if_cost_too_high(self):
        app = App()
        app.set_requested_output_token(10000)
        app.set_limit_cost_per_request(0.01)
        app.set_input_budget(24000)
        app.set_model_config(ModelConfig("gpt-5.4", 20000, 2000, 10, 15))

        prompt = "This prompt is not gonna work";

        passed = app.verify_cost(prompt)
        self.assertFalse(passed)

        app.generate_response = MagicMock(return_value=1)

        res = app.execute(prompt)
        self.assertEqual(res, 1)
        app.generate_response.assert_not_called()


    def test_runner_not_execute_generate_if_context_too_big(self):
        app = App()
        app.set_requested_output_token(10000)
        app.set_limit_cost_per_request(0.01)
        app.set_input_budget(30)
        app.set_model_config(ModelConfig("gpt-5.4", 30000, 20, 10, 15))

        prompt = "This prompt is not gonna work. The context will be too big for allowed any transaction";

        passed = app.verify_cost(prompt)
        self.assertFalse(passed)

        app.generate_response = MagicMock(return_value=1)

        res = app.execute(prompt)
        self.assertEqual(res, 1)
        app.generate_response.assert_not_called()

    def test_runner_execute_generate_with_correct_context(self):
        app = App()
        app.set_requested_output_token(100)
        app.set_limit_cost_per_request(0.01)
        app.set_input_budget(24000)
        app.set_model_config(ModelConfig("gpt-5.4", 30000, 2000, 10, 15))

        prompt_to_send = "This prompt is gonna work. The context will be allowed any transaction";

        passed = app.verify_cost(prompt_to_send)
        self.assertTrue(passed)

        app.generate_response = MagicMock(return_value=0)

        res = app.execute(prompt_to_send)
        self.assertEqual(res, 0)
        # app.generate_response.assert_called()
        app.generate_response.assert_called_with("[system]\nRépond à l'instruction suivante:\n[user]\nThis prompt is gonna work. The context will be allowed any transaction\n")

        self.assertEqual(app.model_config.name, "gpt-5.4")
        self.assertEqual(app.requested_output_token, 100)
