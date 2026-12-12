import json
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from src.models import CodeReviewResult, ContextItem, ContextRole, ModelConfig, TicketAnalysis
from src.runner import Runner

class TestAppRunner(unittest.TestCase):
    def test_runner_not_execute_generate_if_cost_too_high(self):

        client = MagicMock()

        app = Runner(client, ModelConfig("gpt-5.4", 20000, 2000, 10, 15), 10000, 0.01, 24000)
        app._generate_response = MagicMock()

        prompt = "This prompt is not gonna work";

        passed = app._verify_cost(prompt)
        self.assertFalse(passed)

        res = app.execute_prompt(prompt)
        self.assertEqual(res, 1)
        app._generate_response.assert_not_called()


    def test_runner_not_execute_generate_if_context_too_big(self):
        client = MagicMock()

        app = Runner(client, ModelConfig("gpt-5.4", 30000, 20, 10, 15), 10000, 0.01, 30)
        app._generate_response = MagicMock()

        prompt = "This prompt is not gonna work. The context will be too big for allowed any transaction";

        passed = app._verify_cost(prompt)
        self.assertFalse(passed)

        res = app.execute_prompt(prompt)
        self.assertEqual(res, 1)
        app._generate_response.assert_not_called()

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

        app = Runner(client, ModelConfig("gpt-5.4", 30000, 2000, 10, 15), 100, 0.01, 24000)
        app._generate_response = MagicMock(return_value=0)

        prompt_to_send = "This prompt is gonna work. The context will be allowed any transaction";

        passed = app._verify_cost(prompt_to_send)
        self.assertTrue(passed)

        res = app.execute_prompt(prompt_to_send)
        self.assertEqual(res, 0)
        app._generate_response.assert_called_with("[system]\nRépond à l'instruction suivante:\n[user]\nThis prompt is gonna work. The context will be allowed any transaction\n", None)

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

        app = Runner(client, ModelConfig("gpt-5.4", 30000, 2000, 10, 15), 100, 0.01, 24000)
        prompt_to_send = "This prompt is gonna work. The context will be allowed any transaction";

        app.execute_prompt(prompt_to_send)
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
            "structured_object": None,
            "metrics": {
                "original_input_tokens": 27,
                "selected_input_tokens": 27,
                "excluded_items_count": 0,
                "token_savings": 0,
                "token_savings_percent": 0.0,
            },
        })


    ticket_payload_string = json.dumps({
        "title": "Submit button remains disabled after form correction",
        "description": "Un utilisateur remplit un formulaire Angular. Après avoir corrigé une adresse email invalide, le bouton de soumission reste désactivé malgré un formulaire apparemment valide.",
        "files": [
            "src/app/contact/contact-form.component.ts",
            "src/app/contact/contact-form.component.html",
            "src/app/contact/contact-form.component.spec.ts",
        ],
        "acceptance_criterion": "le bouton doit être activé lorsque tous les champs sont valides.",
    }, ensure_ascii=False)
    ticket_context = (
        ContextItem("instruction", ContextRole.SYSTEM, "Retourne une analyse structuré du ticket suivant", 100, True),
        ContextItem("context", ContextRole.TICKET, ticket_payload_string, 100, True),
        ContextItem("request", ContextRole.USER, "Aucune modification de code n'est demandée. Analyse uniquement le ticket.", 100, True)
    )

    def test_structured_object_valid(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])

        client = MagicMock()
        client.responses.parse = MagicMock(return_value=SimpleNamespace(
            model="test-model",
            status="completed",
            incomplete_details=None,
            output_parsed=ticket,
            usage=SimpleNamespace(
                input_tokens=400,
                output_tokens=182,
            )
        ))

        app = Runner(client, ModelConfig("gpt-5.4", 30000, 2000, 10, 15), 100, 0.01, 24000)
        app.execute_context(self.ticket_context, TicketAnalysis)

        self.assertIsNone(app.get_results().error)
        self.assertEqual(app.get_results().status, "success")
        self.assertEqual(app.get_results().structured_object, ticket)

        pass

    def test_structured_object_none(self):
        client = MagicMock()
        client.responses.parse = MagicMock(return_value=SimpleNamespace(
            model="test-model",
            status="completed",
            incomplete_details=None,
            output_parsed=None,
            usage=SimpleNamespace(
                input_tokens=400,
                output_tokens=182,
            )
        ))

        app = Runner(client, ModelConfig("gpt-5.4", 30000, 2000, 10, 15), 100, 0.01, 24000)
        app.execute_context(self.ticket_context, TicketAnalysis)

        self.assertIsNotNone(app.get_results().error)
        self.assertEqual(app.get_results().status, "providerFailure")
        self.assertEqual(app.get_results().error.message, "OpenAi return null structured object")
        self.assertIsNone(app.get_results().structured_object)

        pass

    def test_structured_object_refused_by_llm(self):
        client = MagicMock()
        client.responses.parse = MagicMock(return_value=SimpleNamespace(
            model="test-model",
            status="completed",
            incomplete_details=None,
            output=[
                SimpleNamespace(
                    id="msg_1234567890",
                    type="message",
                    role="assistant",
                    content=[
                        SimpleNamespace(
                            type="refusal",
                            refusal="I'm sorry, I cannot assist with that request."
                        )
                    ]
                )
            ],
            usage=SimpleNamespace(
                input_tokens=400,
                output_tokens=182,
            )
        ))

        app = Runner(client, ModelConfig("gpt-5.4", 30000, 2000, 10, 15), 100, 0.01, 24000)
        app.execute_context(self.ticket_context, TicketAnalysis)

        self.assertIsNotNone(app.get_results().error)
        self.assertEqual(app.get_results().status, "providerFailure")
        self.assertEqual(app.get_results().error.message, "OpenAi refuse to process the request (type: refusal)")
        self.assertEqual(app.get_results().error.cause, "I'm sorry, I cannot assist with that request.")

    def test_structured_object_return_incomplete(self):
        client = MagicMock()
        client.responses.parse = MagicMock(return_value=SimpleNamespace(
            model="test-model",
            status="incomplete",
            incomplete_details=SimpleNamespace(reason="max_output_tokens"),
            usage=SimpleNamespace(
                input_tokens=400,
                output_tokens=182,
            )
        ))

        app = Runner(client, ModelConfig("gpt-5.4", 30000, 2000, 10, 15), 100, 0.01, 24000)
        app.execute_context(self.ticket_context, TicketAnalysis)

        self.assertIsNotNone(app.get_results().error)
        self.assertEqual(app.get_results().status, "providerFailure")
        self.assertEqual(app.get_results().error.message, "OpenAi return an incomplete response")
        self.assertEqual(app.get_results().error.cause, "max_output_tokens")

    def test_refuse_generate_response(self):
        client = MagicMock()

        app = Runner(client, ModelConfig("gpt-5.4", 30, 20, 10, 15), 100, 0.01, 24)
        app.execute_context(self.ticket_context, TicketAnalysis)

        self.assertIsNotNone(app.get_results().error)
        self.assertEqual(app.get_results().status, "contextManagerError")
        self.assertEqual(app.get_results().error.message, "Context Manager Denied")
        self.assertIsNone(app.get_results().structured_object)
        self.assertIsNone(app.get_results().response)

        pass

    def test_second_result_is_diff(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])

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

        app = Runner(client, ModelConfig("gpt-5.4", 100, 20, 10, 15), 10, 0.01, 24000)
        app.execute_prompt("Test")

        self.assertIsNone(app.get_results().error)
        self.assertEqual(app.get_results().status, "success")
        self.assertEqual(app.get_results().response, "OK")

        app.execute_context(self.ticket_context, TicketAnalysis)

        self.assertIsNotNone(app.get_results().error)
        self.assertEqual(app.get_results().status, "costExceed")
        self.assertEqual(app.get_results().error.message, "The cost exceed the limit for one request")


    def test_code_review(self):
        code_review = CodeReviewResult(approved=True, summary="Test", issues=[])
        ticket_payload_string = json.dumps({
            "title": "Submit button remains disabled after form correction",
            "description": "Un utilisateur remplit un formulaire Angular. Après avoir corrigé une adresse email invalide, le bouton de soumission reste désactivé malgré un formulaire apparemment valide.",
            "files": [
                "src/app/contact/contact-form.component.ts",
                "src/app/contact/contact-form.component.html",
                "src/app/contact/contact-form.component.spec.ts",
            ],
            "acceptance_criterion": "le bouton doit être activé lorsque tous les champs sont valides.",
        }, ensure_ascii=False)

        client = MagicMock()
        client.responses.parse = MagicMock(return_value=SimpleNamespace(
            model="test-model",
            status="completed",
            incomplete_details=None,
            output_parsed=code_review,
            usage=SimpleNamespace(
                input_tokens=400,
                output_tokens=182,
            )
        ))

        app = Runner(client, ModelConfig("gpt-5.4", 30000, 2000, 10, 15), 100, 0.01, 24000)
        app.execute_context(self.ticket_context, CodeReviewResult)

        self.assertIsNone(app.get_results().error)
        self.assertEqual(app.get_results().status, "success")
        self.assertEqual(app.get_results().structured_object, code_review)
