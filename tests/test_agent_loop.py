

from contextlib import redirect_stdout
from decimal import Decimal
import io
import json
from types import SimpleNamespace
import unittest
from unittest import mock
from unittest.mock import _Call, MagicMock, call

from src.llm_runner import LLMRunner
from src.main import App
from src.models import ModelConfig, StopReason, TicketAnalysis
from src.ticket_orchestrator import AgentConfig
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

class Mockable():
    def mock_llm_response(self, id, output_text, output_parsed, output, complete: bool = True) -> SimpleNamespace:
        return SimpleNamespace(
            id=id,
            model="test-model",
            status="completed" if complete else "incomplete",
            incomplete_details=None,
            output=output,
            output_parsed=output_parsed,
            output_text=output_text,
            usage=SimpleNamespace(
                input_tokens=400,
                output_tokens=182,
            )
        )

class TestAgentLoop(unittest.TestCase):
    model = "gpt-5.4"
    allowed_tools = ["get_ticket", "get_build_status"]

    def setUp(self):
        self.client = MagicMock()
        self.app = App(LLMRunner(self.client,
            ModelConfig(self.model, 3000, 100, Decimal("2"), Decimal("10")),
            100,
            Decimal("0.10"),
            24000)
        )

    def test_multi_turn_success(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])
        self.app.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
            Mockable().mock_llm_response("resp-001", None, None, [
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                    call_id= "call_unLAR8MvFNptuiZK6K6HCy5k",
                    name= "get_ticket",
                    arguments="{\"ticket_id\":\"DEMO-142\"}",
                    status="completed"
                )
            ]),
            Mockable().mock_llm_response("resp-002", None, None, [
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                    call_id= "call_unLAR8MvFNptuiZK6K6HCy5k",
                    name= "get_build_status",
                    arguments="{\"build_id\":\"BUILD-42\"}",
                    status="completed"
                )
            ]),
            Mockable().mock_llm_response("resp-003", None, ticket, None)
        ])

        output = io.StringIO()
        with redirect_stdout(output):
            code = self.app.run_loop_analysis("DEMO-142")
        response = json.loads(output.getvalue())

        self.assertEqual(response["status"], "success")
        self.assertIsNone(response["error"])

        self.assertEqual(response["agent"]['llm_calls'], 3)
        self.assertEqual(response["agent"]['tool_executions'], 2)

        self.assertIsNotNone(response["structured_object"])

        self.assertEqual(self.app.ticket_orchestrator.results.last_llm_result().structured_object, ticket)
        self.assertEqual(code, 0)

    def test_response_ids_propagated(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])
        self.app.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
            Mockable().mock_llm_response("resp-001", None, None, [
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                    call_id= "call_001",
                    name= "get_ticket",
                    arguments="{\"ticket_id\":\"DEMO-142\"}",
                    status="completed"
                )
            ]),
            Mockable().mock_llm_response("resp-002", None, None, [
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                    call_id= "call_002",
                    name= "get_build_status",
                    arguments="{\"build_id\":\"BUILD-42\"}",
                    status="completed"
                )
            ]),
            Mockable().mock_llm_response("resp-003", None, ticket, None)
        ])

        output = io.StringIO()
        with redirect_stdout(output):
            code = self.app.run_loop_analysis("DEMO-142")
        self.assertEqual(code, 0)

        parse_mock = self.app.ticket_orchestrator.llm_runner.client.responses.parse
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
                ("gpt-5.4", "resp-001", {"call_001": "DEMO-142"}),
                ("gpt-5.4", "resp-002", {"call_002": "BUILD-42"}),
            ],
        )

    def test_max_llm_calls(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])

        self.app.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
            Mockable().mock_llm_response("resp-001", None, None, [
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                    call_id= "call_001",
                    name= "get_ticket",
                    arguments="{\"ticket_id\":\"DEMO-142\"}",
                    status="completed"
                )
            ]),
            Mockable().mock_llm_response("resp-002", None, None, [
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                    call_id= "call_002",
                    name= "get_build_status",
                    arguments="{\"build_id\":\"BUILD-42\"}",
                    status="completed"
                )
            ]),
            Mockable().mock_llm_response("resp-003", None, ticket, None)
        ])

        output = io.StringIO()
        with redirect_stdout(output):
            code = self.app.ticket_orchestrator.run_loop_analysis("DEMO-142", ["get_ticket", "get_build_status"], AgentConfig(2, 2))
        self.assertEqual(code, 1)

        response = json.loads(output.getvalue())

        self.assertEqual(response["status"], "error")
        self.assertIsNotNone(response["error"])

        self.assertEqual(response["agent"]['llm_calls'], 2)
        self.assertEqual(response["agent"]['tool_executions'], 2)
        self.assertEqual(response["agent"]['stop_reason'], StopReason.MAX_LLM_CALLS)

        self.assertIsNone(response["structured_object"])

        parse_mock = self.app.ticket_orchestrator.llm_runner.client.responses.parse
        calls = parse_mock.call_args_list
        self.assertEqual(len(calls), 2)

        pass

    def test_max_tool_executions(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])

        self.app.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
            Mockable().mock_llm_response("resp-001", None, None, [
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                    call_id= "call_001",
                    name= "get_ticket",
                    arguments="{\"ticket_id\":\"DEMO-142\"}",
                    status="completed"
                )
            ]),
            Mockable().mock_llm_response("resp-002", None, None, [
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                    call_id= "call_002",
                    name= "get_build_status",
                    arguments="{\"build_id\":\"BUILD-42\"}",
                    status="completed"
                )
            ]),
            Mockable().mock_llm_response("resp-003", None, ticket, None)
        ])

        tool_registry: ToolsRegistry = ToolsRegistry()
        ticket_tool = TicketTools()
        ticket_tool.get_ticket = MagicMock(return_value=TICKETS['DEMO-142'])
        tool_registry.register(ticket_tool.get_ticket_definition())
        build_tool = BuildTools()
        build_tool.get_build_status = MagicMock()
        tool_registry.register(build_tool.get_build_status_definition())
        self.app.ticket_orchestrator.tool_registry = tool_registry

        output = io.StringIO()
        with redirect_stdout(output):
            code = self.app.ticket_orchestrator.run_loop_analysis("DEMO-142", ["get_ticket", "get_build_status"], AgentConfig(2, 1))
        self.assertEqual(code, 1)

        response = json.loads(output.getvalue())

        self.assertEqual(response["status"], "error")
        self.assertIsNotNone(response["error"])

        self.assertEqual(response["agent"]['llm_calls'], 2)
        self.assertEqual(response["agent"]['tool_executions'], 1)
        self.assertEqual(response["agent"]['stop_reason'], StopReason.MAX_TOOL_EXECUTIONS)

        self.assertIsNone(response["structured_object"])

        build_tool.get_build_status.assert_not_called()

        pass

    def test_budget_exceeded_during_loop(self):
        self.app.ticket_orchestrator.limit_cost_agent = Decimal("0.001")

        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])

        self.app.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
            Mockable().mock_llm_response("resp-001", None, None, [
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                    call_id= "call_001",
                    name= "get_ticket",
                    arguments="{\"ticket_id\":\"DEMO-142\"}",
                    status="completed"
                )
            ]),
            Mockable().mock_llm_response("resp-002", None, None, [
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                    call_id= "call_002",
                    name= "get_build_status",
                    arguments="{\"build_id\":\"BUILD-42\"}",
                    status="completed"
                )
            ]),
            Mockable().mock_llm_response("resp-003", None, ticket, None)
        ])

        tool_registry: ToolsRegistry = ToolsRegistry()
        ticket_tool = TicketTools()
        ticket_tool.get_ticket = MagicMock(return_value=TICKETS['DEMO-142'])
        tool_registry.register(ticket_tool.get_ticket_definition())
        build_tool = BuildTools()
        build_tool.get_build_status = MagicMock()
        tool_registry.register(build_tool.get_build_status_definition())
        self.app.ticket_orchestrator.tool_registry = tool_registry

        output = io.StringIO()
        with redirect_stdout(output):
            code = self.app.ticket_orchestrator.run_loop_analysis("DEMO-142", ["get_ticket", "get_build_status"], AgentConfig(3, 5))

        ticket_tool.get_ticket.assert_called()
        build_tool.get_build_status.assert_not_called()

        response = json.loads(output.getvalue())

        self.assertEqual(code, 1)
        self.assertEqual(response["status"], "error")
        self.assertIsNotNone(response["error"])

        self.assertEqual(response["agent"]['llm_calls'], 1)
        self.assertEqual(response["agent"]['tool_executions'], 1)
        self.assertEqual(response["agent"]['stop_reason'], StopReason.BUDGET_EXCEEDED)

        self.assertIsNone(response["structured_object"])

        parse_mock = self.app.ticket_orchestrator.llm_runner.client.responses.parse
        calls = parse_mock.call_args_list
        self.assertEqual(len(calls), 1)

        pass

    def test_unauthorized_tool_on_second_turn(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])

        self.app.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
            Mockable().mock_llm_response("resp-001", None, None, [
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                    call_id= "call_001",
                    name= "get_ticket",
                    arguments="{\"ticket_id\":\"DEMO-142\"}",
                    status="completed"
                )
            ]),
            Mockable().mock_llm_response("resp-002", None, None, [
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                    call_id= "call_002",
                    name= "get_build_status",
                    arguments="{\"build_id\":\"BUILD-42\"}",
                    status="completed"
                )
            ]),
            Mockable().mock_llm_response("resp-003", None, ticket, None)
        ])

        tool_registry: ToolsRegistry = ToolsRegistry()
        ticket_tool = TicketTools()
        ticket_tool.get_ticket = MagicMock(return_value=TICKETS['DEMO-142'])
        tool_registry.register(ticket_tool.get_ticket_definition())
        build_tool = BuildTools()
        build_tool.get_build_status = MagicMock()
        tool_registry.register(build_tool.get_build_status_definition())
        self.app.ticket_orchestrator.tool_registry = tool_registry

        output = io.StringIO()
        with redirect_stdout(output):
            code = self.app.ticket_orchestrator.run_loop_analysis("DEMO-142", ["get_ticket"], AgentConfig(3, 5))
        self.assertEqual(code, 1)

        ticket_tool.get_ticket.assert_called()
        build_tool.get_build_status.assert_not_called()

        response = json.loads(output.getvalue())

        self.assertEqual(response["status"], "error")
        self.assertIsNotNone(response["error"])

        self.assertEqual(response["agent"]['llm_calls'], 2)
        self.assertEqual(response["agent"]['tool_executions'], 1)
        self.assertEqual(response["agent"]['stop_reason'], StopReason.UNAUTHORIZED_TOOL)

        self.assertIsNone(response["structured_object"])

        parse_mock = self.app.ticket_orchestrator.llm_runner.client.responses.parse
        calls = parse_mock.call_args_list
        self.assertEqual(len(calls), 2)

        pass

    def test_invalid_arguments_on_second_turn(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])

        self.app.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
            Mockable().mock_llm_response("resp-001", None, None, [
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                    call_id= "call_001",
                    name= "get_ticket",
                    arguments="{\"ticket_id\":\"DEMO-142\"}",
                    status="completed"
                )
            ]),
            Mockable().mock_llm_response("resp-002", None, None, [
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                    call_id= "call_002",
                    name= "get_build_status",
                    arguments="{\"build_id_invalid\":\"BUILD-42\"}",
                    status="completed"
                )
            ]),
            Mockable().mock_llm_response("resp-003", None, ticket, None)
        ])

        tool_registry: ToolsRegistry = ToolsRegistry()
        ticket_tool = TicketTools()
        ticket_tool.get_ticket = MagicMock(return_value=TICKETS['DEMO-142'])
        tool_registry.register(ticket_tool.get_ticket_definition())
        build_tool = BuildTools()
        build_tool.get_build_status = MagicMock()
        tool_registry.register(build_tool.get_build_status_definition())
        self.app.ticket_orchestrator.tool_registry = tool_registry

        output = io.StringIO()
        with redirect_stdout(output):
            code = self.app.ticket_orchestrator.run_loop_analysis("DEMO-142", ["get_ticket", "get_build_status"], AgentConfig(3, 5))
        self.assertEqual(code, 1)

        response = json.loads(output.getvalue())

        ticket_tool.get_ticket.assert_called()
        build_tool.get_build_status.assert_not_called()

        self.assertEqual(response["status"], "error")
        self.assertIsNotNone(response["error"])

        self.assertEqual(response["agent"]['llm_calls'], 2)
        self.assertEqual(response["agent"]['tool_executions'], 1)
        self.assertEqual(response["agent"]['stop_reason'], StopReason.INVALID_TOOL_ARGUMENTS)

        self.assertIsNone(response["structured_object"])

        parse_mock = self.app.ticket_orchestrator.llm_runner.client.responses.parse
        calls = parse_mock.call_args_list
        self.assertEqual(len(calls), 2)

        pass

    def test_incomplete_response_stops_loop(self):
        self.app.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
            Mockable().mock_llm_response("resp-001", None, None, [
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                    call_id= "call_001",
                    name= "get_ticket",
                    arguments="{\"ticket_id\":\"DEMO-142\"}",
                    status="completed"
                )
            ]),
            Mockable().mock_llm_response("resp-002", None, None, [], False)
        ])

        tool_registry: ToolsRegistry = ToolsRegistry()
        ticket_tool = TicketTools()
        ticket_tool.get_ticket = MagicMock(return_value=TICKETS['DEMO-142'])
        tool_registry.register(ticket_tool.get_ticket_definition())
        build_tool = BuildTools()
        build_tool.get_build_status = MagicMock()
        tool_registry.register(build_tool.get_build_status_definition())
        self.app.ticket_orchestrator.tool_registry = tool_registry

        output = io.StringIO()
        with redirect_stdout(output):
            code = self.app.ticket_orchestrator.run_loop_analysis("DEMO-142", ["get_ticket", "get_build_status"], AgentConfig(3, 5))
        self.assertEqual(code, 1)

        ticket_tool.get_ticket.assert_called()
        build_tool.get_build_status.assert_not_called()

        response = json.loads(output.getvalue())

        self.assertEqual(response["status"], "providerFailure")
        self.assertIsNotNone(response["error"])

        self.assertEqual(response["agent"]['llm_calls'], 2)
        self.assertEqual(response["agent"]['tool_executions'], 1)
        self.assertEqual(response["agent"]['stop_reason'], StopReason.INCOMPLETE_RESPONSE)

        self.assertIsNone(response["structured_object"])

        parse_mock = self.app.ticket_orchestrator.llm_runner.client.responses.parse
        calls = parse_mock.call_args_list
        self.assertEqual(len(calls), 2)

        parse_mock = self.app.ticket_orchestrator.llm_runner.client.responses.parse
        calls = parse_mock.call_args_list
        self.assertEqual(len(calls), 2)

        pass

    def test_agent_state_reset(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])
        self.app.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
            Mockable().mock_llm_response("resp-001", None, None, [
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                    call_id= "call_unLAR8MvFNptuiZK6K6HCy5k",
                    name= "get_ticket",
                    arguments="{\"ticket_id\":\"DEMO-142\"}",
                    status="completed"
                )
            ]),
            Mockable().mock_llm_response("resp-002", None, None, [
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                    call_id= "call_unLAR8MvFNptuiZK6K6HCy5k",
                    name= "get_build_status",
                    arguments="{\"build_id\":\"BUILD-42\"}",
                    status="completed"
                )
            ]),
            Mockable().mock_llm_response("resp-003", None, ticket, None),
            Mockable().mock_llm_response("resp-001", None, None, [
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                    call_id= "call_001",
                    name= "get_ticket",
                    arguments="{\"ticket_id\":\"DEMO-142\"}",
                    status="completed"
                )
            ]),
            Mockable().mock_llm_response("resp-002", None, None, [], False)
        ])

        output = io.StringIO()
        with redirect_stdout(output):
            code = self.app.run_loop_analysis("DEMO-142")
        self.assertEqual(code, 0)
        response = json.loads(output.getvalue())

        self.assertEqual(response["status"], "success")
        self.assertIsNone(response["error"])

        self.assertEqual(response["usage"]['input_token'], 1200)
        self.assertEqual(response["usage"]['output_token'], 546)

        self.assertEqual(response["agent"]['llm_calls'], 3)
        self.assertEqual(response["agent"]['tool_executions'], 2)


        output = io.StringIO()
        with redirect_stdout(output):
            code = self.app.run_loop_analysis("DEMO-142")
        self.assertEqual(code, 1)

        response = json.loads(output.getvalue())

        self.assertEqual(response["status"], "providerFailure")
        self.assertIsNotNone(response["error"])

        self.assertEqual(response["agent"]['llm_calls'], 2)
        self.assertEqual(response["agent"]['tool_executions'], 1)
        self.assertEqual(response["agent"]['stop_reason'], StopReason.INCOMPLETE_RESPONSE)

        self.assertEqual(response["usage"]['input_token'], 800)
        self.assertEqual(response["usage"]['output_token'], 364)

        self.assertIsNone(response["structured_object"])

        pass

    def test_final_response_without_tool(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])
        self.app.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
            Mockable().mock_llm_response("resp-003", None, ticket, None),
        ])

        output = io.StringIO()
        with redirect_stdout(output):
            code = self.app.run_loop_analysis("DEMO-142")
        self.assertEqual(code, 0)
        response = json.loads(output.getvalue())

        self.assertEqual(response["status"], "success")
        self.assertIsNone(response["error"])
        self.assertEqual(response["agent"]['llm_calls'], 1)
        self.assertEqual(response["agent"]['tool_executions'], 0)
        self.assertIsNone(response["error"])
        self.assertEqual(self.app.ticket_orchestrator.results.last_llm_result().structured_object, ticket)


    def test_same_handler_call_once(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])
        self.app.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
            Mockable().mock_llm_response("resp-001", None, None, [
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                    call_id= "call_unLAR8MvFNptuiZK6K6HCy5k",
                    name= "get_ticket",
                    arguments="{\"ticket_id\":\"DEMO-142\"}",
                    status="completed"
                )
            ]),
            Mockable().mock_llm_response("resp-002", None, None, [
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                    call_id= "call_unLAR8MvFNptuiZK6K6HCy5k",
                    name= "get_ticket",
                    arguments="{\"ticket_id\":\"DEMO-142\"}",
                    status="completed"
                )
            ]),
            Mockable().mock_llm_response("resp-003", None, None, [
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                    call_id= "call_001",
                    name= "get_build_status",
                    arguments="{\"build_id\":\"BUILD-42\"}",
                    status="completed"
                )
            ]),
            Mockable().mock_llm_response("resp-004", None, ticket, None),
        ])

        output = io.StringIO()
        with redirect_stdout(output):
            code = self.app.run_loop_analysis("DEMO-142")
        self.assertEqual(code, 0)

        self.assertEqual(self.app.ticket_orchestrator.results.execution_metrics.tool_calls, 2)