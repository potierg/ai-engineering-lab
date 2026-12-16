from contextlib import redirect_stderr, redirect_stdout
from decimal import Decimal
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from src.llm_runner import LLMRunner
from src.main import App
from src.models import ModelConfig, TicketAnalysis
from src.tools.ticket_tools import TicketTools

class TestAppTicketRunner(unittest.TestCase):
    model = "gpt-5.4"

    allowed_tools = ["get_ticket"]

    def setUp(self):
        self.client = MagicMock()
        self.app = App(LLMRunner(self.client,
            ModelConfig(self.model, 3000, 100, Decimal("2"), Decimal("10")),
            100,
            Decimal("0.10"),
            24000)
        )

    def test_get_ticket_success(self):
        self.app.ticket_orchestrator.llm_runner.client.responses.create = MagicMock(return_value=SimpleNamespace(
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
        ))

        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])
        self.app.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(return_value=SimpleNamespace(
            id="resp_00002",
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
            code = self.app.execute_ticket_analysis_with_ticket_id("DEMO-142")

        self.app.ticket_orchestrator.llm_runner.client.responses.create.assert_called_once_with(model="gpt-5.4", tools=self.app.ticket_orchestrator.tool_registry.get_schemas(self.allowed_tools), input='[system]\nRetrieve ticket DEMO-142 and explain its priority, current status and affected component.Use the available tool to retrieve the ticket.\n', max_output_tokens=100, parallel_tool_calls=False)
        self.app.ticket_orchestrator.llm_runner.client.responses.parse.assert_called_once_with(model="gpt-5.4", input=[{'type': 'function_call_output', 'call_id': 'call_unLAR8MvFNptuiZK6K6HCy5k', 'output': '{"id": "DEMO-142", "title": "Submit button remains disabled", "description": ["The submit button remains disabled", "after correcting an invalid email."], "priority": "high", "status": "open", "component": "contact-form"}'}, {'role': 'user', 'content': "Répond à l'instruction suivante:"}], previous_response_id='resp_00001', text_format=TicketAnalysis, max_output_tokens=100)

        self.assertEqual(code, 0)

        self.assertIsNone(self.app.ticket_orchestrator.results.error)
        self.assertEqual(self.app.ticket_orchestrator.results.status, "success")
        self.assertEqual(self.app.ticket_orchestrator.results.structured_object, ticket)

        pass

    def test_get_ticket_not_found(self):
        self.app.ticket_orchestrator.llm_runner.client.responses.create = MagicMock(return_value=SimpleNamespace(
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
                    arguments="{\"ticket_id\":\"DEMO-999\"}",
                    status="completed"
                )
            ],
            usage=SimpleNamespace(
                input_tokens=400,
                output_tokens=182,
            )
        ))

        self.app.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock()

        output = io.StringIO()
        with redirect_stderr(output):
            code = self.app.execute_ticket_analysis_with_ticket_id("DEMO-999")
        self.assertEqual(code, 1)
        self.assertEqual(output.getvalue(), "An error happend in: get_ticket -> (Ticket DEMO-999 introuvable)")

        self.app.ticket_orchestrator.llm_runner.client.responses.create.assert_called_once_with(model="gpt-5.4", tools=self.app.ticket_orchestrator.tool_registry.get_schemas(self.allowed_tools), input='[system]\nRetrieve ticket DEMO-999 and explain its priority, current status and affected component.Use the available tool to retrieve the ticket.\n', max_output_tokens=100, parallel_tool_calls=False)
        self.app.ticket_orchestrator.llm_runner.client.responses.parse.assert_not_called()

        self.assertIsNotNone(self.app.ticket_orchestrator.results.error)
        self.assertEqual(self.app.ticket_orchestrator.results.status, "error")
        self.assertIsNone(self.app.ticket_orchestrator.results.structured_object)

        pass

    def test_tool_call_success(self):
        self.app.ticket_orchestrator.llm_runner.client.responses.create = MagicMock(return_value=SimpleNamespace(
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
        ))

        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])
        self.app.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(return_value=SimpleNamespace(
            id="resp_00002",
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
            code = self.app.execute_ticket_analysis_with_ticket_id("DEMO-142")

        self.app.ticket_orchestrator.llm_runner.client.responses.create.assert_called_once_with(model="gpt-5.4", tools=self.app.ticket_orchestrator.tool_registry.get_schemas(self.allowed_tools), input='[system]\nRetrieve ticket DEMO-142 and explain its priority, current status and affected component.Use the available tool to retrieve the ticket.\n', max_output_tokens=100, parallel_tool_calls=False)
        self.app.ticket_orchestrator.llm_runner.client.responses.parse.assert_called_once_with(model="gpt-5.4", input=[{'type': 'function_call_output', 'call_id': 'call_unLAR8MvFNptuiZK6K6HCy5k', 'output': '{"id": "DEMO-142", "title": "Submit button remains disabled", "description": ["The submit button remains disabled", "after correcting an invalid email."], "priority": "high", "status": "open", "component": "contact-form"}'}, {'role': 'user', 'content': "Répond à l'instruction suivante:"}], previous_response_id='resp_00001', text_format=TicketAnalysis, max_output_tokens=100)

        self.assertEqual(code, 0)

        self.assertIsNone(self.app.ticket_orchestrator.results.error)
        self.assertEqual(self.app.ticket_orchestrator.results.status, "success")
        self.assertEqual(self.app.ticket_orchestrator.results.structured_object, ticket)

    def test_unknown_tool_refused(self):
        self.app.ticket_orchestrator.llm_runner.client.responses.create = MagicMock(return_value=SimpleNamespace(
            id="resp_00001",
            model="test-model",
            status="completed",
            incomplete_details=None,
            output=[
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                    call_id= "call_unLAR8MvFNptuiZK6K6HCy5k",
                    name= "get_ticket_by_id",
                    arguments="{\"ticket_id\":\"DEMO-142\"}",
                    status="completed"
                )
            ],
            usage=SimpleNamespace(
                input_tokens=400,
                output_tokens=182,
            )
        ))

        self.app.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock()

        output = io.StringIO()
        with redirect_stderr(output):
            code = self.app.execute_ticket_analysis_with_ticket_id("DEMO-142")
        self.assertEqual(code, 1)
        self.assertEqual(output.getvalue(), "Unauthaurized tool requested: get_ticket_by_id")

        self.app.ticket_orchestrator.llm_runner.client.responses.create.assert_called_once_with(model="gpt-5.4", tools=self.app.ticket_orchestrator.tool_registry.get_schemas(self.allowed_tools), input='[system]\nRetrieve ticket DEMO-142 and explain its priority, current status and affected component.Use the available tool to retrieve the ticket.\n', max_output_tokens=100, parallel_tool_calls=False)
        self.app.ticket_orchestrator.llm_runner.client.responses.parse.assert_not_called()

        self.assertIsNotNone(self.app.ticket_orchestrator.results.error)
        self.assertEqual(self.app.ticket_orchestrator.results.error.message, "Unauthaurized tool requested: get_ticket_by_id")
        self.assertEqual(self.app.ticket_orchestrator.results.status, "error")
        self.assertIsNone(self.app.ticket_orchestrator.results.structured_object)
        pass

    def test_invalid_arguments(self):
        self.app.ticket_orchestrator.llm_runner.client.responses.create = MagicMock(return_value=SimpleNamespace(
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
                    arguments="{\"id\":\"DEMO-142\"}",
                    status="completed"
                )
            ],
            usage=SimpleNamespace(
                input_tokens=400,
                output_tokens=182,
            )
        ))

        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])
        self.app.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(return_value=SimpleNamespace(
            id="resp_00002",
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
        with redirect_stderr(output):
            code = self.app.execute_ticket_analysis_with_ticket_id("DEMO-142")
        self.assertEqual(code, 1)

        self.app.ticket_orchestrator.llm_runner.client.responses.create.assert_called_once_with(model="gpt-5.4", tools=self.app.ticket_orchestrator.tool_registry.get_schemas(self.allowed_tools), input='[system]\nRetrieve ticket DEMO-142 and explain its priority, current status and affected component.Use the available tool to retrieve the ticket.\n', max_output_tokens=100, parallel_tool_calls=False)
        self.app.ticket_orchestrator.llm_runner.client.responses.parse.assert_not_called()

        self.assertEqual(self.app.ticket_orchestrator.results.status, "error")
        self.assertIsNotNone(self.app.ticket_orchestrator.results.error)
        self.assertIsNone(self.app.ticket_orchestrator.results.structured_object)
        pass

    def test_registered_authorized_tool(self):
        self.app.ticket_orchestrator.llm_runner.client.responses.create = MagicMock(return_value=SimpleNamespace(
            id="resp_00001",
            model="test-model",
            status="completed",
            incomplete_details=None,
            output=[
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                    call_id= "call_unLAR8MvFNptuiZK6K6HCy5k",
                    name= "get_build_status",
                    arguments="{\"build_id\":\"BUILD-42\"}",
                    status="completed"
                )
            ],
            usage=SimpleNamespace(
                input_tokens=400,
                output_tokens=182,
            )
        ))

        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])
        self.app.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(return_value=SimpleNamespace(
            id="resp_00002",
            model="test-model",
            status="completed",
            incomplete_details=None,
            output_parsed=ticket,
            usage=SimpleNamespace(
                input_tokens=400,
                output_tokens=182,
            )
        ))

        self.app.ticket_orchestrator.allowed_tools = ["get_build_status", "get_ticket"]

        code = self.app.execute_ticket_analysis_with_ticket_id("DEMO-142")

        self.app.ticket_orchestrator.llm_runner.client.responses.create.assert_called_once_with(model="gpt-5.4", tools=self.app.ticket_orchestrator.tool_registry.get_schemas(["get_build_status", "get_ticket"]), input='[system]\nRetrieve ticket DEMO-142 and explain its priority, current status and affected component.Use the available tool to retrieve the ticket.\n', max_output_tokens=100, parallel_tool_calls=False)
        self.app.ticket_orchestrator.llm_runner.client.responses.parse.assert_called_once_with(model="gpt-5.4", input=[{'type': 'function_call_output', 'call_id': 'call_unLAR8MvFNptuiZK6K6HCy5k', 'output': '{"id": "BUILD-42", "status": "failed", "branch": "feature/contact-form", "failed_tests": 2}'}, {'role': 'user', 'content': "Répond à l'instruction suivante:"}], previous_response_id='resp_00001', text_format=TicketAnalysis, max_output_tokens=100)

        self.assertEqual(code, 0)
        pass

    def test_registered_but_unauthorized_tool(self):
        self.app.ticket_orchestrator.llm_runner.client.responses.create = MagicMock(return_value=SimpleNamespace(
            id="resp_00001",
            model="test-model",
            status="completed",
            incomplete_details=None,
            output=[
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                    call_id= "call_unLAR8MvFNptuiZK6K6HCy5k",
                    name= "get_build_status",
                    arguments="{\"build_id\":\"BUILD-42\"}",
                    status="completed"
                )
            ],
            usage=SimpleNamespace(
                input_tokens=400,
                output_tokens=182,
            )
        ))

        self.app.ticket_orchestrator.tool_registry.definitions["get_build_status"] = MagicMock()

        output = io.StringIO()
        with redirect_stderr(output):
            code = self.app.execute_ticket_analysis_with_ticket_id("DEMO-142")
        self.assertEqual(code, 1)
        self.assertEqual(output.getvalue(), "Unauthaurized tool requested: get_build_status")

        self.app.ticket_orchestrator.tool_registry.definitions['get_build_status'].function.assert_not_called()
        pass

    def test_multiple_tool_calls_refused(self):
        self.app.ticket_orchestrator.llm_runner.client.responses.create = MagicMock(return_value=SimpleNamespace(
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
                ),
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abf262dd1a1332096610f474011cc0",
                    call_id= "call_unLAR8MvFNptuiFZdqDCy5k",
                    name= "get_build_status",
                    arguments="{\"build_id\":\"BUILD-42\"}",
                    status="completed"
                )
            ],
            usage=SimpleNamespace(
                input_tokens=400,
                output_tokens=182,
            )
        ))

        self.app.ticket_orchestrator.tool_registry.definitions["get_ticket"] = MagicMock()
        self.app.ticket_orchestrator.tool_registry.definitions["get_build_status"] = MagicMock()

        output = io.StringIO()
        with redirect_stderr(output):
            code = self.app.execute_ticket_analysis_with_ticket_id("DEMO-142")
        self.assertEqual(code, 1)
        self.assertEqual(output.getvalue(), "Error: too many call to tools")

        self.app.ticket_orchestrator.tool_registry.definitions["get_ticket"].assert_not_called()
        self.app.ticket_orchestrator.tool_registry.definitions["get_build_status"].assert_not_called()


    def test_invalid_arguments_stop_workflow(self):
        self.app.ticket_orchestrator.llm_runner.client.responses.create = MagicMock(return_value=SimpleNamespace(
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
                    arguments="{\"ticket_id\": 142}",
                    status="completed"
                )
            ],
            usage=SimpleNamespace(
                input_tokens=400,
                output_tokens=182,
            )
        ))

        self.app.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock()

        ticket_tool = TicketTools()
        ticket_tool.get_ticket = MagicMock()
        self.app.ticket_orchestrator.tool_registry.definitions.pop("get_ticket")
        self.app.ticket_orchestrator.tool_registry.register(ticket_tool.get_ticket_definition())

        output = io.StringIO()
        with redirect_stdout(output):
            code = self.app.execute_ticket_analysis_with_ticket_id("DEMO-142")
        self.assertEqual(code, 1)

        response = json.loads(output.getvalue())

        self.assertEqual(response["status"], "error")
        self.assertIsNotNone(response["error"])
        self.assertEqual(response["error"]["message"], "Invalid parameters sent to tool: get_ticket")

        self.app.ticket_orchestrator.llm_runner.client.responses.parse.assert_not_called()
        self.app.ticket_orchestrator.tool_registry.definitions["get_ticket"].function.assert_not_called()
        pass