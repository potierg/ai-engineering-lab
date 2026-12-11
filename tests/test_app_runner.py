import json
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from src.main import App
from src.models import ModelConfig

class TestAppRunner(unittest.TestCase):
    def test_runner_not_execute_generate_if_cost_too_high(self):

        client = MagicMock()

        app = App(client, ModelConfig("gpt-5.4", 20000, 2000, 10, 15), 10000, 0.01, 24000)
        app.generate_response = MagicMock()

        prompt = "This prompt is not gonna work";

        passed = app.verify_cost(prompt)
        self.assertFalse(passed)

        res = app.execute(prompt)
        self.assertEqual(res, 1)
        app.generate_response.assert_not_called()


    def test_runner_not_execute_generate_if_context_too_big(self):
        client = MagicMock()

        app = App(client, ModelConfig("gpt-5.4", 30000, 20, 10, 15), 10000, 0.01, 30)
        app.generate_response = MagicMock()

        prompt = "This prompt is not gonna work. The context will be too big for allowed any transaction";

        passed = app.verify_cost(prompt)
        self.assertFalse(passed)

        res = app.execute(prompt)
        self.assertEqual(res, 1)
        app.generate_response.assert_not_called()

    def test_runner_execute_generate_with_correct_context(self):
        client = MagicMock()
        client.responses.create = MagicMock(return_value=SimpleNamespace(
            model="test",
            usage=SimpleNamespace(
                input_tokens=0,
                output_tokens=0,
            ),
            output_text="OK",
            status="completed"
        ))

        app = App(client, ModelConfig("gpt-5.4", 30000, 2000, 10, 15), 100, 0.01, 24000)
        app.generate_response = MagicMock(return_value=0)

        prompt_to_send = "This prompt is gonna work. The context will be allowed any transaction";

        passed = app.verify_cost(prompt_to_send)
        self.assertTrue(passed)

        res = app.execute(prompt_to_send)
        self.assertEqual(res, 0)
        app.generate_response.assert_called_with("[system]\nRépond à l'instruction suivante:\n[user]\nThis prompt is gonna work. The context will be allowed any transaction\n")

        self.assertEqual(app.model_config.name, "gpt-5.4")
        self.assertEqual(app.requested_output_token, 100)


    def test_runner_scenario_A(self):
        client = MagicMock()
        client.responses.create = MagicMock(return_value=SimpleNamespace(
            model="test",
            usage=SimpleNamespace(
                input_tokens=12,
                output_tokens=24,
            ),
            output_text="OK",
            status="completed"
        ))

        app = App(client, ModelConfig("gpt-5.4", 30000, 2000, 10, 15), 100, 0.01, 24000)
        prompt_to_send = "This prompt is gonna work. The context will be allowed any transaction";

        app.execute(prompt_to_send)
        client.responses.create.assert_called_once_with(model="gpt-5.4", input="[system]\nRépond à l'instruction suivante:\n[user]\nThis prompt is gonna work. The context will be allowed any transaction\n", max_output_tokens=100)

        res = app.get_results()

        actual = json.loads(res.to_json())
        duration_ms = actual.pop("duration_ms")
        self.assertIsInstance(duration_ms, (int, float))
        self.assertGreaterEqual(duration_ms, 0)
        self.assertEqual(actual, {
            "model": "test",
            "response": "OK",
            "usage": {"input_token": 12, "output_token": 24, "total_token": 36},
            "status": "success",
            "error": None,
            "metrics": {
                "original_input_tokens": 27,
                "selected_input_tokens": 27,
                "excluded_items_count": 0,
                "token_savings": 0,
                "token_savings_percent": 0.0,
            },
        })
