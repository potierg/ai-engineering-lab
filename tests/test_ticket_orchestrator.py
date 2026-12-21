from contextlib import redirect_stderr, redirect_stdout
from decimal import Decimal
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import _Call, MagicMock, patch

from src.llm_runner import LLMRunner
from src.main import App
from src.models import ModelConfig, TicketAnalysis
from src.ticket_orchestrator import TicketOrchestrator
from src.tools.build_tools import BuildTools
from src.tools.ticket_tools import TICKETS, TicketTools
from src.tools.tools_registry import ToolsRegistry

def get_input(call: _Call) -> list[dict[str, str]]:
    inputs = call.kwargs.get("input", [])
    if not isinstance(inputs, list):
        return {}

    return {
        item["call_id"]: json.loads(item["output"])["id"]
        for item in inputs
        if isinstance(item, dict)
        and item.get("type") == "function_call_output"
    }

class TestTicketOrchestrator(unittest.TestCase):
    model = "gpt-5.4"
    allowed_tools = ["get_ticket"]
    ticket_orchestrator: TicketOrchestrator

    def setUp(self):
        client = MagicMock()
        tool_registry = ToolsRegistry()
        tool_registry.register(TicketTools().get_ticket_definition())
        tool_registry.register(BuildTools().get_build_status_definition())

        self.ticket_orchestrator = TicketOrchestrator(LLMRunner(client,
            ModelConfig(self.model, 3000, 100, Decimal("2"), Decimal("10")),
            100,
            Decimal("0.10"),
            24000), tool_registry)

    def test_get_ticket_success(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])
        self.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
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

        code = self.ticket_orchestrator.execute_ticket_analysis_with_ticket_id("DEMO-142")
        self.assertEqual(code, 0)

        parse_mock = self.ticket_orchestrator.llm_runner.client.responses.parse
        calls = parse_mock.call_args_list

        self.assertEqual(
            [
                (
                    call.kwargs.get("model"),
                    call.kwargs.get("previous_response_id"),
                    get_input(call)
                )
                for call in calls
            ],
            [
                ("gpt-5.4", None, {}),
                ("gpt-5.4", "resp_00001", {"call_unLAR8MvFNptuiZK6K6HCy5k": "DEMO-142"}),
            ],
        )


        self.assertIsNone(self.ticket_orchestrator.results.error)
        self.assertEqual(self.ticket_orchestrator.results.status, "success")
        self.assertEqual(self.ticket_orchestrator.results.get_structured_object(), ticket)

        pass

    def test_get_ticket_not_found(self):
        self.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(return_value=SimpleNamespace(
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

        output = io.StringIO()
        with redirect_stderr(output):
            code = self.ticket_orchestrator.execute_ticket_analysis_with_ticket_id("DEMO-999")
        self.assertEqual(code, 1)
        self.assertEqual(output.getvalue(), "An error happend in: get_ticket -> (Ticket DEMO-999 introuvable)")

        self.ticket_orchestrator.llm_runner.client.responses.parse.assert_called_once_with(model="gpt-5.4", tools=self.ticket_orchestrator.tool_registry.get_schemas(self.allowed_tools), input='[system]\nRetrieve ticket DEMO-999 and explain its priority, current status and affected component.Use the available tool to retrieve the ticket.\n', max_output_tokens=100, parallel_tool_calls=False)

        self.assertIsNotNone(self.ticket_orchestrator.results.error)
        self.assertEqual(self.ticket_orchestrator.results.status, "error")
        self.assertIsNone(self.ticket_orchestrator.results.get_structured_object())

        pass

    def test_tool_call_success(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])
        self.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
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

        code = self.ticket_orchestrator.execute_ticket_analysis_with_ticket_id("DEMO-142")

        parse_mock = self.ticket_orchestrator.llm_runner.client.responses.parse
        calls = parse_mock.call_args_list

        self.assertEqual(
            [
                (
                    call.kwargs.get("model"),
                    call.kwargs.get("previous_response_id"),
                    get_input(call)
                )
                for call in calls
            ],
            [
                ("gpt-5.4", None, {}),
                ("gpt-5.4", "resp_00001", {"call_unLAR8MvFNptuiZK6K6HCy5k": "DEMO-142"}),
            ],
        )

        self.assertEqual(code, 0)

        self.assertIsNone(self.ticket_orchestrator.results.error)
        self.assertEqual(self.ticket_orchestrator.results.status, "success")
        self.assertEqual(self.ticket_orchestrator.results.get_structured_object(), ticket)

    def test_unknown_tool_refused(self):
        self.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(return_value=SimpleNamespace(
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

        output = io.StringIO()
        with redirect_stderr(output):
            code = self.ticket_orchestrator.execute_ticket_analysis_with_ticket_id("DEMO-142")
        self.assertEqual(code, 1)
        self.assertEqual(output.getvalue(), "Unauthaurized tool requested: get_ticket_by_id")

        self.ticket_orchestrator.llm_runner.client.responses.parse.assert_called_once_with(model="gpt-5.4", tools=self.ticket_orchestrator.tool_registry.get_schemas(self.allowed_tools), input='[system]\nRetrieve ticket DEMO-142 and explain its priority, current status and affected component.Use the available tool to retrieve the ticket.\n', max_output_tokens=100, parallel_tool_calls=False)

        self.assertIsNotNone(self.ticket_orchestrator.results.error)
        self.assertEqual(self.ticket_orchestrator.results.error.message, "Unauthaurized tool requested: get_ticket_by_id")
        self.assertEqual(self.ticket_orchestrator.results.status, "error")
        self.assertIsNone(self.ticket_orchestrator.results.get_structured_object())
        pass

    def test_invalid_arguments(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])
        self.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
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
                        arguments="{\"id\":\"DEMO-142\"}",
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

        code = self.ticket_orchestrator.execute_ticket_analysis_with_ticket_id("DEMO-142")
        self.assertEqual(code, 1)

        parse_mock = self.ticket_orchestrator.llm_runner.client.responses.parse
        calls = parse_mock.call_args_list

        self.assertEqual(
            [
                (
                    call.kwargs.get("model"),
                    call.kwargs.get("previous_response_id"),
                    get_input(call)
                )
                for call in calls
            ],
            [
                ("gpt-5.4", None, {})
            ],
        )

        self.assertEqual(self.ticket_orchestrator.results.status, "error")
        self.assertIsNotNone(self.ticket_orchestrator.results.error)
        self.assertIsNone(self.ticket_orchestrator.results.get_structured_object())
        pass

    def test_registered_authorized_tool(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])
        self.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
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
                        name= "get_build_status",
                        arguments="{\"build_id\":\"BUILD-42\"}",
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

        self.ticket_orchestrator.allowed_tools = ["get_build_status", "get_ticket"]

        code = self.ticket_orchestrator.execute_ticket_analysis_with_ticket_id("DEMO-142")

        parse_mock = self.ticket_orchestrator.llm_runner.client.responses.parse
        calls = parse_mock.call_args_list

        self.assertEqual(
            [
                (
                    call.kwargs.get("model"),
                    call.kwargs.get("previous_response_id"),
                    get_input(call)
                )
                for call in calls
            ],
            [
                ("gpt-5.4", None, {}),
                ('gpt-5.4', 'resp_00001', {'call_unLAR8MvFNptuiZK6K6HCy5k': 'BUILD-42'})
            ],
        )

        self.assertEqual(code, 0)
        pass

    def test_registered_but_unauthorized_tool(self):
        self.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(return_value=SimpleNamespace(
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

        self.ticket_orchestrator.tool_registry.definitions["get_build_status"] = MagicMock()

        output = io.StringIO()
        with redirect_stderr(output):
            code = self.ticket_orchestrator.execute_ticket_analysis_with_ticket_id("DEMO-142")
        self.assertEqual(code, 1)
        self.assertEqual(output.getvalue(), "Unauthaurized tool requested: get_build_status")

        self.ticket_orchestrator.tool_registry.definitions['get_build_status'].function.assert_not_called()
        pass

    def test_multiple_tool_calls_refused(self):
        self.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(return_value=SimpleNamespace(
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

        tool_registry: ToolsRegistry = ToolsRegistry()
        ticket_tool = TicketTools()
        ticket_tool.get_ticket = MagicMock(return_value=TICKETS['DEMO-142'])
        tool_registry.register(ticket_tool.get_ticket_definition())
        build_tool = BuildTools()
        build_tool.get_build_status = MagicMock()
        tool_registry.register(build_tool.get_build_status_definition())
        self.ticket_orchestrator.tool_registry = tool_registry

        output = io.StringIO()
        with redirect_stderr(output):
            code = self.ticket_orchestrator.execute_ticket_analysis_with_ticket_id("DEMO-142")
        self.assertEqual(code, 1)
        self.assertEqual(output.getvalue(), "Error: too many call to tools")

        ticket_tool.get_ticket.assert_not_called()
        build_tool.get_build_status.assert_not_called()


    def test_invalid_arguments_stop_workflow(self):
        self.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(return_value=SimpleNamespace(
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

        ticket_tool = TicketTools()
        ticket_tool.get_ticket = MagicMock()
        self.ticket_orchestrator.tool_registry.definitions.pop("get_ticket")
        self.ticket_orchestrator.tool_registry.register(ticket_tool.get_ticket_definition())
        
        output = io.StringIO()
        with redirect_stderr(output):
            code = self.ticket_orchestrator.execute_ticket_analysis_with_ticket_id("DEMO-142")
        self.assertEqual(code, 1)

        self.assertEqual(self.ticket_orchestrator.get_results().status, "error")
        self.assertIsNotNone(self.ticket_orchestrator.get_results().error)
        self.assertEqual(self.ticket_orchestrator.get_results().error.message, "Invalid parameters sent to tool: get_ticket")

        self.ticket_orchestrator.llm_runner.client.responses.parse.assert_called_once()
        self.ticket_orchestrator.tool_registry.definitions["get_ticket"].function.assert_not_called()
        pass


