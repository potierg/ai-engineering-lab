

from contextlib import redirect_stdout
from decimal import Decimal
import io
import json
from types import SimpleNamespace
import unittest
from unittest import mock
from unittest.mock import _Call, MagicMock, call, patch

from src.llm_runner import LLMRunner
from src.main import App
from src.models import ModelConfig, StopReason, TicketAnalysis
from src.ticket_orchestrator import AgentConfig, TicketOrchestrator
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

    def test_multi_turn_success(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])
        self.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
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

        code = self.ticket_orchestrator.run_loop_analysis("DEMO-142", self.allowed_tools, AgentConfig(Decimal("0.5"), 5, 3))
        self.assertEqual(code, 0)

        self.assertEqual(self.ticket_orchestrator.results.to_output_format().status, "success")
        self.assertIsNone(self.ticket_orchestrator.results.to_output_format().error)

        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.llm_calls, 3)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.tool_executions, 2)

        self.assertIsNotNone(self.ticket_orchestrator.results.to_output_format().structured_object)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().structured_object, ticket)

    def test_response_ids_propagated(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])
        self.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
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

        code = self.ticket_orchestrator.run_loop_analysis("DEMO-142", self.allowed_tools, AgentConfig(Decimal("0.5"), 5, 3))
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
                ("gpt-5.4", "resp-001", {"call_001": "DEMO-142"}),
                ("gpt-5.4", "resp-002", {"call_002": "BUILD-42"}),
            ],
        )

    def test_max_llm_calls(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])

        self.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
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

        code = self.ticket_orchestrator.run_loop_analysis("DEMO-142", self.allowed_tools, AgentConfig(Decimal("0.5"), 2, 2))
        self.assertEqual(code, 1)

        self.assertEqual(self.ticket_orchestrator.results.to_output_format().status, "error")
        self.assertIsNotNone(self.ticket_orchestrator.results.to_output_format().error)

        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.llm_calls, 2)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.tool_executions, 2)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.stop_reason, StopReason.MAX_LLM_CALLS)

        self.assertIsNone(self.ticket_orchestrator.results.to_output_format().structured_object)

        parse_mock = self.ticket_orchestrator.llm_runner.client.responses.parse
        calls = parse_mock.call_args_list
        self.assertEqual(len(calls), 2)

        pass

    def test_max_tool_executions(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])

        self.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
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
        self.ticket_orchestrator.tool_registry = tool_registry


        code = self.ticket_orchestrator.run_loop_analysis("DEMO-142", self.allowed_tools, AgentConfig(Decimal("0.5"), 2, 1))
        self.assertEqual(code, 1)

        self.assertEqual(self.ticket_orchestrator.results.to_output_format().status, "error")
        self.assertIsNotNone(self.ticket_orchestrator.results.to_output_format().error)

        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.llm_calls, 2)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.tool_executions, 1)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.stop_reason, StopReason.MAX_TOOL_EXECUTIONS)

        self.assertIsNone(self.ticket_orchestrator.results.to_output_format().structured_object)

        build_tool.get_build_status.assert_not_called()

        pass

    def test_budget_exceeded_during_loop(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])

        self.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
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
        self.ticket_orchestrator.tool_registry = tool_registry

        code = self.ticket_orchestrator.run_loop_analysis("DEMO-142", self.allowed_tools, AgentConfig(Decimal("0.003"), 3, 5))
        self.assertEqual(code, 1)

        ticket_tool.get_ticket.assert_called()
        build_tool.get_build_status.assert_not_called()

        self.assertEqual(self.ticket_orchestrator.results.to_output_format().status, "error")
        self.assertIsNotNone(self.ticket_orchestrator.results.to_output_format().error)

        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.llm_calls, 1)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.tool_executions, 1)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.stop_reason, StopReason.BUDGET_EXCEEDED)

        self.assertIsNone(self.ticket_orchestrator.results.to_output_format().structured_object)

        parse_mock = self.ticket_orchestrator.llm_runner.client.responses.parse
        calls = parse_mock.call_args_list
        self.assertEqual(len(calls), 1)

        pass

    def test_unauthorized_tool_on_second_turn(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])

        self.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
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
        self.ticket_orchestrator.tool_registry = tool_registry


        code = self.ticket_orchestrator.run_loop_analysis("DEMO-142", ["get_ticket"], AgentConfig(Decimal("0.5"), 3, 5))
        self.assertEqual(code, 1)

        ticket_tool.get_ticket.assert_called()
        build_tool.get_build_status.assert_not_called()

        self.assertEqual(self.ticket_orchestrator.results.to_output_format().status, "error")
        self.assertIsNotNone(self.ticket_orchestrator.results.to_output_format().error)

        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.llm_calls, 2)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.tool_executions, 1)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.stop_reason, StopReason.UNAUTHORIZED_TOOL)

        self.assertIsNone(self.ticket_orchestrator.results.to_output_format().structured_object)

        parse_mock = self.ticket_orchestrator.llm_runner.client.responses.parse
        calls = parse_mock.call_args_list
        self.assertEqual(len(calls), 2)

        pass

    def test_invalid_arguments_on_second_turn(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])

        self.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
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
        self.ticket_orchestrator.tool_registry = tool_registry

        code = self.ticket_orchestrator.run_loop_analysis("DEMO-142", self.allowed_tools, AgentConfig(Decimal("0.5"), 3, 5))
        self.assertEqual(code, 1)

        ticket_tool.get_ticket.assert_called()
        build_tool.get_build_status.assert_not_called()

        self.assertEqual(self.ticket_orchestrator.results.to_output_format().status, "error")
        self.assertIsNotNone(self.ticket_orchestrator.results.to_output_format().error)

        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.llm_calls, 2)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.tool_executions, 1)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.stop_reason, StopReason.INVALID_TOOL_ARGUMENTS)

        self.assertIsNone(self.ticket_orchestrator.results.to_output_format().structured_object)

        parse_mock = self.ticket_orchestrator.llm_runner.client.responses.parse
        calls = parse_mock.call_args_list
        self.assertEqual(len(calls), 2)

        pass

    def test_incomplete_response_stops_loop(self):
        self.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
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
        self.ticket_orchestrator.tool_registry = tool_registry

        code = self.ticket_orchestrator.run_loop_analysis("DEMO-142", self.allowed_tools, AgentConfig(Decimal("0.5"), 3, 5))
        self.assertEqual(code, 1)

        ticket_tool.get_ticket.assert_called()
        build_tool.get_build_status.assert_not_called()

        self.assertEqual(self.ticket_orchestrator.results.to_output_format().status, "providerFailure")
        self.assertIsNotNone(self.ticket_orchestrator.results.to_output_format().error)

        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.llm_calls, 2)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.tool_executions, 1)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.stop_reason, StopReason.INCOMPLETE_RESPONSE)

        self.assertIsNone(self.ticket_orchestrator.results.to_output_format().structured_object)

        parse_mock = self.ticket_orchestrator.llm_runner.client.responses.parse
        calls = parse_mock.call_args_list
        self.assertEqual(len(calls), 2)

        parse_mock = self.ticket_orchestrator.llm_runner.client.responses.parse
        calls = parse_mock.call_args_list
        self.assertEqual(len(calls), 2)

        pass

    def test_agent_state_reset(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])
        self.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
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

        code = self.ticket_orchestrator.run_loop_analysis("DEMO-142", self.allowed_tools, AgentConfig(Decimal("0.5"), 5, 3))
        self.assertEqual(code, 0)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().status, "success")
        self.assertIsNone(self.ticket_orchestrator.results.to_output_format().error)

        self.assertEqual(self.ticket_orchestrator.results.to_output_format().usage.input_token, 1200)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().usage.output_token, 546)

        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.llm_calls, 3)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.tool_executions, 2)


        code = self.ticket_orchestrator.run_loop_analysis("DEMO-142", self.allowed_tools, AgentConfig(Decimal("0.5"), 5, 3))
        self.assertEqual(code, 1)

        self.assertEqual(self.ticket_orchestrator.results.to_output_format().status, "providerFailure")
        self.assertIsNotNone(self.ticket_orchestrator.results.to_output_format().error)

        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.llm_calls, 2)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.tool_executions, 1)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.stop_reason, StopReason.INCOMPLETE_RESPONSE)

        self.assertEqual(self.ticket_orchestrator.results.to_output_format().usage.input_token, 800)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().usage.output_token, 364)

        self.assertIsNone(self.ticket_orchestrator.results.to_output_format().structured_object)

        pass

    def test_final_response_without_tool(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])
        self.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
            Mockable().mock_llm_response("resp-003", None, ticket, None),
        ])

        code = self.ticket_orchestrator.run_loop_analysis("DEMO-142", self.allowed_tools, AgentConfig(Decimal("0.5"), 5, 3))
        self.assertEqual(code, 0)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().status, "success")
        self.assertIsNone(self.ticket_orchestrator.results.to_output_format().error)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.llm_calls, 1)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.tool_executions, 0)
        self.assertIsNone(self.ticket_orchestrator.results.to_output_format().error)
        self.assertEqual(self.ticket_orchestrator.results.last_llm_result().structured_object, ticket)


    def test_same_handler_call_twice(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])
        self.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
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

        code = self.ticket_orchestrator.run_loop_analysis("DEMO-142", self.allowed_tools, AgentConfig(Decimal("0.5"), 5, 3))
        self.assertEqual(code, 1)

        self.assertEqual(self.ticket_orchestrator.results.execution_metrics.tool_calls, 1)


    def test_deadline_exceeded_before_llm_call(self):
        self.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
            Mockable().mock_llm_response("resp-001", None, None, [
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                    call_id= "call_unLAR8MvFNptuiZK6K6HCy5k",
                    name= "get_ticket",
                    arguments="{\"ticket_id\":\"DEMO-142\"}",
                    status="completed"
                )
            ])
        ])

        with patch("src.llm_client.perf_counter") as mock_time_client:
            with patch("src.ticket_orchestrator.perf_counter") as mock_time_tool:
                mock_time_client.side_effect = [0, 10]
                mock_time_tool.side_effect = [0, 0, 25, 35]
                code = self.ticket_orchestrator.run_loop_analysis("DEMO-142", self.allowed_tools, AgentConfig(Decimal("0.5"), 5, 3, 30))

        self.assertEqual(code, 1)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.llm_calls, 1)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.tool_executions, 1)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.stop_reason, "deadline_exceeded")

        self.assertEqual(self.ticket_orchestrator.results.to_output_format().status, "error")
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().error.cause, "DeadlineExceeded")

        pass

    def test_deadline_exceeded_before_tool_execution(self):
        self.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
            Mockable().mock_llm_response("resp-001", None, None, [
                SimpleNamespace(
                    type= "function_call",
                    id= "fc_67ca09c6bedc8190a7abfec07b1a1332096610f474011cc0",
                    call_id= "call_unLAR8MvFNptuiZK6K6HCy5k",
                    name= "get_ticket",
                    arguments="{\"ticket_id\":\"DEMO-142\"}",
                    status="completed"
                )
            ])
        ])

        with patch("src.llm_client.perf_counter") as mock_time:
            mock_time.side_effect = [0, 35]
            code = self.ticket_orchestrator.run_loop_analysis("DEMO-142", self.allowed_tools, AgentConfig(Decimal("0.5"), 5, 3, 30))

        self.assertEqual(code, 1)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.llm_calls, 1)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.tool_executions, 0)
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().agent.stop_reason, "deadline_exceeded")

        self.assertEqual(self.ticket_orchestrator.results.to_output_format().status, "error")
        self.assertEqual(self.ticket_orchestrator.results.to_output_format().error.cause, "DeadlineExceeded")

        pass

# Test logger

    def is_json(self, myjson):
        try:
            json.loads(myjson)
        except ValueError as e:
            return False
        return True

    def mock_success_ticket(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])
        self.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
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

    def mock_budget_exceed(self):
        ticket = TicketAnalysis(category="bug", complexity="medium", summary="Test", requires_human=False, reason="Reason", affected_files=[])

        self.ticket_orchestrator.llm_runner.client.responses.parse = MagicMock(side_effect=[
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
        self.ticket_orchestrator.tool_registry = tool_registry

        self.ticket_orchestrator.run_loop_analysis("DEMO-142", self.allowed_tools, AgentConfig(Decimal("0.003"), 3, 5))


    def test_structured_logs_are_valid_json(self):
        self.mock_success_ticket()

        with self.assertLogs("ai_agent", level="INFO") as captured:
            self.ticket_orchestrator.run_loop_analysis("DEMO-142", self.allowed_tools, AgentConfig(Decimal("0.5"), 5, 3))
            pass

        records = captured.records
        for record in records:
            self.assertEqual(self.is_json(record.getMessage()), True)
            object_record = json.loads(record.getMessage())
            self.assertIsNotNone(object_record['timestamp'])
            self.assertIsNotNone(object_record['level'])
            self.assertIsNotNone(object_record['run_id'])
            self.assertIsNotNone(object_record['event'])
        pass

    def test_run_id_is_consistent(self):
        self.mock_success_ticket()

        with self.assertLogs("ai_agent", level="INFO") as captured:
            self.ticket_orchestrator.run_loop_analysis("DEMO-142", self.allowed_tools, AgentConfig(Decimal("0.5"), 5, 3))
            pass

        records = captured.records
        run_id = json.loads(records[0].getMessage())['run_id']
        for record in records:
            object_record = json.loads(record.getMessage())
            self.assertEqual(object_record['run_id'], run_id)
        pass

    def test_run_id_changes_between_analyses(self):
        self.mock_success_ticket()
        
        with self.assertLogs("ai_agent", level="INFO") as captured:
            self.ticket_orchestrator.run_loop_analysis("DEMO-142", self.allowed_tools, AgentConfig(Decimal("0.5"), 5, 3))
            pass
        records = captured.records
        run_id = json.loads(records[0].getMessage())['run_id']

        self.mock_success_ticket()
        
        with self.assertLogs("ai_agent", level="INFO") as captured:
            self.ticket_orchestrator.run_loop_analysis("DEMO-142", self.allowed_tools, AgentConfig(Decimal("0.5"), 5, 3))
            pass
        records = captured.records
        second_run_id = json.loads(records[0].getMessage())['run_id']

        self.assertNotEqual(run_id, second_run_id)
        pass

    def test_success_event_sequence(self):
        self.mock_success_ticket()

        with self.assertLogs("ai_agent", level="INFO") as captured:
            self.ticket_orchestrator.run_loop_analysis("DEMO-142", self.allowed_tools, AgentConfig(Decimal("0.5"), 5, 3))
            pass

        print(self.ticket_orchestrator.results.execution_metrics)

        records = captured.records

        events = [
            (
                json.loads(record.getMessage())['level'],
                json.loads(record.getMessage())['event'],
            )
            for record in records
        ]

        self.assertEqual(len(records), 12)
        self.assertEqual(tuple(events), (
            ('INFO', 'agent_started'),
            ('INFO', 'llm_started'),
            ('INFO', 'llm_completed'),
            ('INFO', 'tool_started'),
            ('INFO', 'tool_completed'),
            ('INFO', 'llm_started'),
            ('INFO', 'llm_completed'),
            ('INFO', 'tool_started'),
            ('INFO', 'tool_completed'),
            ('INFO', 'llm_started'),
            ('INFO', 'llm_completed'),
            ('INFO', 'agent_completed')
        ))

    def test_budget_stop_is_logged(self):

        with self.assertLogs("ai_agent", level="INFO") as captured:
            self.mock_budget_exceed()
            pass

        records = captured.records

        events = [
            (
                json.loads(record.getMessage())['level'],
                json.loads(record.getMessage())['event'],
            )
            for record in records
        ]

        self.assertEqual(len(records), 7)
        self.assertEqual(tuple(events), (
            ('INFO', 'agent_started'),
            ('INFO', 'llm_started'),
            ('INFO', 'llm_completed'),
            ('INFO', 'tool_started'),
            ('INFO', 'tool_completed'),
            ('INFO', 'llm_started'),
            ('INFO', 'agent_stopped')
        ))

        print()
        self.assertEqual(json.loads(records[6].getMessage())['infos']['stop_reason'], "budget_exceeded")
        pass

