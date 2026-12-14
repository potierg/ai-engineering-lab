from contextlib import redirect_stderr, redirect_stdout
from decimal import Decimal
import io
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from src.main import TICKETS, App
from src.models import ModelConfig, TicketAnalysis
from src.runner import Runner
from src.ticket_tools import TicketTools


class TestAppTicketRunner(unittest.TestCase):
    client = MagicMock()
    model = "gpt-5.4"
    ticket_tools = TicketTools(dict([]))
    app = App(Runner(client, 
        ModelConfig(model, 3000, 100, Decimal("2"), Decimal("10")),
        100,
        Decimal("0.10"),
        24000)
    )

    def test_get_ticket_success(self):
        self.app.runner.client.responses.create = MagicMock(return_value=SimpleNamespace(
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
        self.app.runner.client.responses.parse = MagicMock(return_value=SimpleNamespace(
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

        self.app.runner.client.responses.create.assert_called_once_with(model="gpt-5.4", tools=self.ticket_tools.get_tools_schema(), input='[system]\nRetrieve ticket DEMO-142 and explain its priority, current status and affected component.Use the available tool to retrieve the ticket.\n', max_output_tokens=100, parallel_tool_calls=False)
        self.app.runner.client.responses.parse.assert_called_once_with(model="gpt-5.4", input=[{'type': 'function_call_output', 'call_id': 'call_unLAR8MvFNptuiZK6K6HCy5k', 'output': '{"id": "DEMO-142", "title": "Submit button remains disabled", "description": ["The submit button remains disabled", "after correcting an invalid email."], "priority": "high", "status": "open", "component": "contact-form"}'}, {'role': 'user', 'content': "Répond à l'instruction suivante:"}], previous_response_id='resp_00001', text_format=TicketAnalysis, max_output_tokens=100)

        self.assertEqual(code, 0)

        self.assertIsNone(self.app.results.error)
        self.assertEqual(self.app.results.status, "success")
        self.assertEqual(self.app.results.structured_object, ticket)

        pass

    def test_get_ticket_not_found(self):
        self.app.runner.client.responses.create = MagicMock(return_value=SimpleNamespace(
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

        self.app.runner.client.responses.parse = MagicMock()

        output = io.StringIO()
        with redirect_stderr(output):
            code = self.app.execute_ticket_analysis_with_ticket_id("DEMO-999")
        self.assertEqual(code, 1)
        self.assertEqual(output.getvalue(), "TicketNotFound('Ticket DEMO-999 introuvable')")

        self.app.runner.client.responses.create.assert_called_once_with(model="gpt-5.4", tools=self.ticket_tools.get_tools_schema(), input='[system]\nRetrieve ticket DEMO-999 and explain its priority, current status and affected component.Use the available tool to retrieve the ticket.\n', max_output_tokens=100, parallel_tool_calls=False)
        self.app.runner.client.responses.parse.assert_not_called()

        self.assertIsNotNone(self.app.results.error)
        self.assertEqual(self.app.results.status, "error")
        self.assertIsNone(self.app.results.structured_object)

        pass

    def test_tool_call_success(self):
        self.app.runner.client.responses.create = MagicMock(return_value=SimpleNamespace(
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
        self.app.runner.client.responses.parse = MagicMock(return_value=SimpleNamespace(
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

        self.app.runner.client.responses.create.assert_called_once_with(model="gpt-5.4", tools=self.ticket_tools.get_tools_schema(), input='[system]\nRetrieve ticket DEMO-142 and explain its priority, current status and affected component.Use the available tool to retrieve the ticket.\n', max_output_tokens=100, parallel_tool_calls=False)
        self.app.runner.client.responses.parse.assert_called_once_with(model="gpt-5.4", input=[{'type': 'function_call_output', 'call_id': 'call_unLAR8MvFNptuiZK6K6HCy5k', 'output': '{"id": "DEMO-142", "title": "Submit button remains disabled", "description": ["The submit button remains disabled", "after correcting an invalid email."], "priority": "high", "status": "open", "component": "contact-form"}'}, {'role': 'user', 'content': "Répond à l'instruction suivante:"}], previous_response_id='resp_00001', text_format=TicketAnalysis, max_output_tokens=100)

        self.assertEqual(code, 0)

        self.assertIsNone(self.app.results.error)
        self.assertEqual(self.app.results.status, "success")
        self.assertEqual(self.app.results.structured_object, ticket)

    def test_unknown_tool_refused(self):
        self.app.runner.client.responses.create = MagicMock(return_value=SimpleNamespace(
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

        self.app.runner.client.responses.parse = MagicMock()

        output = io.StringIO()
        with redirect_stderr(output):
            code = self.app.execute_ticket_analysis_with_ticket_id("DEMO-142")
        self.assertEqual(code, 1)
        self.assertEqual(output.getvalue(), "Request invalid tool: get_ticket_by_id")

        self.app.runner.client.responses.create.assert_called_once_with(model="gpt-5.4", tools=self.ticket_tools.get_tools_schema(), input='[system]\nRetrieve ticket DEMO-142 and explain its priority, current status and affected component.Use the available tool to retrieve the ticket.\n', max_output_tokens=100, parallel_tool_calls=False)
        self.app.runner.client.responses.parse.assert_not_called()

        self.assertIsNotNone(self.app.results.error)
        self.assertEqual(self.app.results.error.message, "Request invalid tool: get_ticket_by_id")
        self.assertEqual(self.app.results.status, "error")
        self.assertIsNone(self.app.results.structured_object)
        pass

    def test_invalid_arguments(self):
        self.app.runner.client.responses.create = MagicMock(return_value=SimpleNamespace(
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
        self.app.runner.client.responses.parse = MagicMock(return_value=SimpleNamespace(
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
        self.assertEqual(output.getvalue(), "Invalid parameters format for the tool: get_ticket")

        self.app.runner.client.responses.create.assert_called_once_with(model="gpt-5.4", tools=self.ticket_tools.get_tools_schema(), input='[system]\nRetrieve ticket DEMO-142 and explain its priority, current status and affected component.Use the available tool to retrieve the ticket.\n', max_output_tokens=100, parallel_tool_calls=False)
        self.app.runner.client.responses.parse.assert_not_called()

        self.assertEqual(self.app.results.status, "error")
        self.assertIsNotNone(self.app.results.error)
        self.assertIsNone(self.app.results.structured_object)
        pass
    