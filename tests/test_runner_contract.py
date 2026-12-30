from contextlib import redirect_stdout
from decimal import Decimal
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

import openai

from src.main import App
from src.models import ContextItem, ContextRole, ModelConfig, TicketAnalysis, _json_default
from src.llm_runner import LLMRunner

from src.tools.tools_registry import ToolsRegistry
from src.tools.build_tools import BuildTools
from src.tools.ticket_tools import TicketTools

class TestRunnerContract(unittest.TestCase):

    client = MagicMock()
    model = "gpt-5.4"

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
    ticket_context_item = tuple([
        ContextItem("instruction", ContextRole.SYSTEM, "Retourne une analyse structuré du ticket suivant", 100, True),
        ContextItem("context", ContextRole.TICKET, ticket_payload_string, 100, True),
        ContextItem("request", ContextRole.USER, "Aucune modification de code n'est demandée. Analyse uniquement le ticket.", 100, True)
    ])

    tool_registry: ToolsRegistry = ToolsRegistry()
    tool_registry.register(TicketTools().get_ticket_definition())
    tool_registry.register(BuildTools().get_build_status_definition())

    def test_prompt_success(self):
        app = App(LLMRunner(self.client, 
                ModelConfig(self.model, 32000, 8000, Decimal("2"), Decimal("10")),
                2000,
                Decimal("0.10"),
                24000)
            )
        app.runner.client.responses.create = MagicMock(return_value=SimpleNamespace(
            id="resp_00001",
            model="test",
            usage=SimpleNamespace(
                input_tokens=0,
                output_tokens=0,
            ),
            output_text="OK",
            status="completed"
        ))
        output = io.StringIO()

        with redirect_stdout(output):
            code = app.execute_prompt("Test")

        self.assertEqual(code, 0)
        object_response = json.loads(output.getvalue())

        self.assertEqual(object_response['status'], "success")
        self.assertIsNone(object_response['structured_object'])
        self.assertEqual(object_response['response'], "OK")
        self.assertIsNone(object_response['error'])
        self.assertIsNotNone(object_response['metrics'])
        self.assertIsNotNone(object_response['usage'])
        
        pass

    def test_structured_object_success(self):
        app = App(LLMRunner(self.client, 
                ModelConfig(self.model, 32000, 8000, Decimal("2"), Decimal("10")),
                2000,
                Decimal("0.10"),
                24000)
            )

        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])
        app.runner.client.responses.parse = MagicMock(return_value=SimpleNamespace(
            id="resp_00001",
            model="test-model",
            status="completed",
            incomplete_details=None,
            output_parsed=ticket,
            usage=SimpleNamespace(
                input_tokens=400,
                output_tokens=182,
            )
        ))
        output = io.StringIO()

        with redirect_stdout(output):
            code = app.execute_ticket_analysis(self.ticket_context_item)
        self.assertEqual(code, 0)
        object_response = json.loads(output.getvalue())

        ticket_json = json.dumps(ticket, ensure_ascii=False, default=_json_default)

        self.assertEqual(object_response['status'], "success")
        self.assertEqual(object_response['structured_object'], json.loads(ticket_json))
        self.assertIsNone(object_response['response'])
        self.assertIsNone(object_response['error'])
        self.assertIsNotNone(object_response['metrics'])
        self.assertIsNotNone(object_response['usage'])

        pass

    def test_structured_object_fake_success(self):
        app = App(LLMRunner(self.client, 
                ModelConfig(self.model, 32000, 8000, Decimal("2"), Decimal("10")),
                2000,
                Decimal("0.10"),
                24000)
            )

        app.runner.client.responses.parse = MagicMock(return_value=SimpleNamespace(
            id="resp_00001",
            model="test-model",
            status="completed",
            incomplete_details=None,
            output_parsed=None,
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
        output = io.StringIO()

        with redirect_stdout(output):
            code = app.execute_ticket_analysis(self.ticket_context_item)
        self.assertEqual(code, 1)
        object_response = json.loads(output.getvalue())

        self.assertEqual(object_response['status'], "providerFailure")
        self.assertIsNone(object_response['structured_object'])
        self.assertIsNone(object_response['response'])
        self.assertIsNotNone(object_response['error'])
        self.assertEqual(object_response['error']['message'], "OpenAi refuse to process the request (type: refusal)")
        self.assertEqual(object_response['error']['cause'], "I'm sorry, I cannot assist with that request.")
        self.assertIsNotNone(object_response['metrics'])
        self.assertIsNotNone(object_response['usage'])

    def test_budget_not_allowed(self):
        app = App(LLMRunner(self.client, 
                ModelConfig(self.model, 10, 8, Decimal("2"), Decimal("10")),
                20,
                Decimal("0.10"),
                24000)
            )
        app.runner.client.responses.create = MagicMock()
        app.runner.client.responses.parse = MagicMock()

        output = io.StringIO()

        with redirect_stdout(output):
            code = app.execute_prompt("Test a prompt who exceed the budget")
        self.assertEqual(code, 1)
        object_response = json.loads(output.getvalue())

        app.runner.client.responses.create.assert_not_called()
        app.runner.client.responses.parse.assert_not_called()

        self.assertEqual(object_response['status'], "costExceed")
        self.assertIsNone(object_response['structured_object'])
        self.assertIsNone(object_response['response'])
        self.assertIsNotNone(object_response['error'])
        self.assertEqual(object_response['error']['message'], "The cost exceed the limit for one request")
        self.assertIsNotNone(object_response['metrics'])
        self.assertEqual(object_response['usage'], {
            'input_token': 0,
            'output_token': 0,
            'total_token': 0,
            'usd_input_cost': 0.0,
            'usd_output_cost': 0.0,
            'usd_cost': 0.0,
        })

        pass

    def test_provider_exception(self):
        app = App(LLMRunner(self.client, 
                ModelConfig(self.model, 32000, 8000, Decimal("2"), Decimal("10")),
                2000,
                Decimal("0.10"),
                24000)
            )

        app.runner.client.responses.create = MagicMock(side_effect=openai.APITimeoutError(
            request=MagicMock()
        ))

        output = io.StringIO()

        with redirect_stdout(output):
            code = app.execute_prompt("Test a prompt")

        self.assertEqual(code, 1)
        object_response = json.loads(output.getvalue())

        self.assertEqual(object_response['status'], "transportFailure")
        self.assertIsNone(object_response['structured_object'])
        self.assertIsNone(object_response['response'])
        self.assertIsNotNone(object_response['error'])
        self.assertEqual(object_response['error']['message'], "Timeout, the response take to many time.")
        self.assertIsNotNone(object_response['metrics'])
        self.assertEqual(object_response['usage'], {
            'input_token': 0,
            'output_token': 0,
            'total_token': 0,
            'usd_input_cost': 0.0,
            'usd_output_cost': 0.0,
            'usd_cost': 0.0,
        })


    def test_success_then_fail(self):

        app = App(LLMRunner(self.client, 
                ModelConfig(self.model, 30, 10, Decimal("2"), Decimal("10")),
                10,
                Decimal("0.10"),
                24000)
            )
        app.runner.client.responses.create = MagicMock(return_value=SimpleNamespace(
            model="test",
            usage=SimpleNamespace(
                input_tokens=0,
                output_tokens=0,
            ),
            output_text="OK",
            status="completed"
        ))

        output = io.StringIO()

        with redirect_stdout(output):
            code = app.execute_prompt("Test a prompt")
        self.assertEqual(code, 0)

        output = io.StringIO()

        with redirect_stdout(output):
            code = app.execute_prompt("Test a prompt who exceed the budget")
        self.assertEqual(code, 1)

        object_response = json.loads(output.getvalue())

        self.assertEqual(object_response['status'], "costExceed")
        self.assertIsNone(object_response['structured_object'])
        self.assertIsNone(object_response['response'])
        self.assertIsNotNone(object_response['error'])
        self.assertEqual(object_response['error']['message'], "The cost exceed the limit for one request")
        self.assertIsNotNone(object_response['metrics'])
        self.assertEqual(object_response['usage'], {
            'input_token': 0,
            'output_token': 0,
            'total_token': 0,
            'usd_input_cost': 0.0,
            'usd_output_cost': 0.0,
            'usd_cost': 0.0,
        })

    pass


    def test_ticket_analysis_by_id(self):
        app = App(LLMRunner(self.client, 
                ModelConfig(self.model, 3000, 100, Decimal("2"), Decimal("10")),
                100,
                Decimal("0.10"),
                24000)
            )
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])
        app.runner.client.responses.parse = MagicMock(side_effect=[
            SimpleNamespace(
                id="resp_00001",
                model="test-model",
                status="completed",
                incomplete_details=None,
                output=[
                    SimpleNamespace(
                        type= "function_call",
                        id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                        call_id= "call_unLAR8MvFNptuiZK6K6HCy5k",
                        name= "get_ticket",
                        arguments="{\"ticket_id\":\"DEMO-142\"}",
                        status="completed"
                    )
                ],
                usage=SimpleNamespace(
                    input_tokens=400,
                    output_tokens=182,
                )
            ),
            SimpleNamespace(
                id="resp_00002",
                model="test-model",
                status="completed",
                incomplete_details=None,
                output_parsed=ticket,
                usage=SimpleNamespace(
                    input_tokens=400,
                    output_tokens=182,
                )
            )
        ])

        output = io.StringIO()
        with redirect_stdout(output):
            code = app.execute_ticket_analysis_with_ticket_id("DEMO-142")
        self.assertEqual(code, 0)

        object_response = json.loads(output.getvalue())
        ticket_json = json.dumps(ticket, ensure_ascii=False, default=_json_default)

        self.assertEqual(object_response['status'], "success")
        self.assertEqual(object_response['structured_object'], json.loads(ticket_json))
        self.assertIsNone(object_response['response'])
        self.assertIsNone(object_response['error'])
        self.assertIsNotNone(object_response['metrics'])
        self.assertIsNotNone(object_response['usage'])
