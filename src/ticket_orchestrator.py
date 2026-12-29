from dataclasses import dataclass
from decimal import Decimal
import sys
from time import perf_counter
from typing import Any

from src.llm_client import LLMClientGenerateParameter
from src.llm_runner import LLMRunner, LLMRunnerExecuteParameters
from src.models import AppRunnerResult, ContextItem, ContextRole, OutputContract, StopReason, TicketAnalysis, ToolCall
from src.ticket_orchestrator_looger import TicketOrchestratorLogger
from src.tools.tools_registry import InvalidToolArguments, ToolEntity, ToolExecutionError, ToolsRegistry, InvalidTool


@dataclass
class AgentConfig:
    global_budget: Decimal
    max_llm_calls: int
    max_tool_executions: 3
    max_execution_seconds: float = 60.0

class TicketOrchestrator:
    llm_runner: LLMRunner
    tool_registry: ToolsRegistry
    allowed_tools = ["get_ticket"]
    results: AppRunnerResult
    startTime: float = 0
    log_enabled: bool = False
    logs: TicketOrchestratorLogger
    agent_stopped = False

    def __init__(self, llm_runner: LLMRunner, tool_registry: ToolsRegistry):
        self.agent_stopped = True
        self.llm_runner = llm_runner
        self.tool_registry = tool_registry
        self.logs = TicketOrchestratorLogger()
        pass

    def start(self):
        self.agent_stopped = False
        self.results = AppRunnerResult()
        self.startTime = perf_counter()
        if (self.log_enabled):
            self.logs = TicketOrchestratorLogger()
            self.logs.agent_started()
        pass

    def stop(self, reason: StopReason):
        if (self.log_enabled):
            self.logs.agent_stopped(reason, self.results.to_final_log())
        self.results.agent_stop(reason)
        self.agent_stopped = True
        pass

    def end(self):
        end = perf_counter()
        self.results.set_duration_ms((end - self.startTime) * 1000)
        if (self.agent_stopped == False and self.log_enabled):
            self.logs.agent_completed(self.results.to_final_log())
        self.results.usage.calculate_cost(self.llm_runner.model_config)
        pass

    def run_loop_analysis(self, ticket_id: str, allowed_tools: list[str], agent_config: AgentConfig, prompt: str | None = None) -> int:
        self.log_enabled = True
        self.start()

        remain_llm_call = agent_config.max_llm_calls
        remain_tool_call = agent_config.max_tool_executions
        remain_budget = agent_config.global_budget

        context_items = tuple([
            ContextItem("instruction", ContextRole.SYSTEM, "Retrieve ticket and explain its " \
            "priority, current status and affected component." \
            "Use the available tool to retrieve the ticket." if prompt == None else prompt, 100, True),
            ContextItem("ticket_id", ContextRole.SYSTEM, "Ticket Id : " + ticket_id, 100, True)
        ])

        if (self.results.get_running_time_sec() > agent_config.max_execution_seconds):
            self.stop(StopReason.DEADLINE_EXCEEDED)
            return 1
        
        if (0 != self._run_llm(LLMClientGenerateParameter(tools_list=self.tool_registry.get_schemas(allowed_tools), parallel_tool_calls=False, structured_type=TicketAnalysis), False, context_items, None, remain_budget)):
            return 1

        remain_llm_call -= 1
        remain_budget -= self.results.last_llm_result().cost_usage.total_token_cost


        # AGENT LOOP
        while (True):
            tools_output = []

            if (self.results.get_structured_object() != None):
                break

            if (self.results.get_running_time_sec() > agent_config.max_execution_seconds):
                self.stop(StopReason.DEADLINE_EXCEEDED)
                return 1

            if (self.results.get_count_tools_to_call() > 0):
                if (remain_tool_call <= 0):
                    self.stop(StopReason.MAX_TOOL_EXECUTIONS)
                    return 1

                if (self.results.get_count_tools_to_call() > 1):
                    self.stop(StopReason.TOO_MANY_TOOLS_REQUESTED)
                    break

                tools_output = self._run_tools(self.results.get_tools_to_call(), allowed_tools)
                if (tools_output == None):
                    break

                remain_tool_call -= 1

            if (remain_llm_call <= 0):
                self.stop(StopReason.MAX_LLM_CALLS)
                return 1

            if (remain_budget <= Decimal("0")):
                self.stop(StopReason.BUDGET_EXCEEDED)
                return 1

            if (self.results.get_running_time_sec() > agent_config.max_execution_seconds):
                self.stop(StopReason.DEADLINE_EXCEEDED)
                return 1

            if (0 != self._run_llm(LLMClientGenerateParameter(
                tools_list=self.tool_registry.get_schemas(allowed_tools),
                last_response_id=self.llm_runner.get_results().id,
                parallel_tool_calls=False,
                structured_type=TicketAnalysis,
                timeout=agent_config.max_execution_seconds - self.results.get_running_time_sec()
            ), True, None, tools_output, remain_budget)):
                return 1

            remain_llm_call -= 1
            remain_budget -= self.results.last_llm_result().cost_usage.total_token_cost

        self.end()
        return 0 if self.results.error == None else 1

    def execute_ticket_analysis(self, context_items: tuple[ContextItem]) -> int :
        self.start()
        result = self.llm_runner.execute(LLMRunnerExecuteParameters(context_items=context_items, llm_client_parameters=LLMClientGenerateParameter(structured_type=TicketAnalysis)))
        self.results.push_llm_result(self.llm_runner.get_results())

        self.end()
        return result

    def _run_llm(self, params: LLMClientGenerateParameter, inputs: bool = False, context_items = None, tools_output: None | list[Any] = [], budget: Decimal = Decimal("0")):
        request_last_response = self.results.get_llm_result(params.last_response_id)
        execute_llm_parameters = LLMRunnerExecuteParameters(
            context_items if inputs == False else None,
            "Répond à l'instruction suivante:" if inputs else None,
            tools_output if inputs else None,
            params,
            budget,
            0 if request_last_response == None else (request_last_response.usage.total_token)
        )

        call_nb = self.results.execution_metrics.llm_calls
        if (self.log_enabled):
            self.logs.llm_started(call_nb)
        result = self.llm_runner.execute(execute_llm_parameters)

        self.results.push_llm_result(self.llm_runner.get_results())

        if (self.results.last_llm_result().status == "budgetExceed"):
            self.stop(StopReason.BUDGET_EXCEEDED)
            self.end()
            return 1

        if self.results.last_llm_result().status != "success":
            self.stop(StopReason.INCOMPLETE_RESPONSE)
            self.end()
            return 1

        if result != 0:
            self.end()

        if (self.log_enabled):
            self.logs.llm_completed(call_nb, self.llm_runner.get_results().duration_ms, self.llm_runner.get_results().usage.total_token)
        return result

    def _run_tools(self, tools_to_call, allowed_tools: list[str] = []) -> list[Any] | None :
        tool_outputs = []

        for tool_function in tools_to_call:
            if (tool_function.name not in allowed_tools):
                sys.stderr.write("Unauthaurized tool requested: " + tool_function.name)
                self.results.mark_error("Unauthaurized tool requested: " + tool_function.name, "UnautorizedTool")
                self.stop(StopReason.UNAUTHORIZED_TOOL)
                return None

            try :
                parameters = self.tool_registry.validate_parameters(tool_function.name, tool_function.parameters).model_dump_json()
                tool_call = ToolCall(tool_function.name, parameters)

                if self.results.get_tool_call_by_id(tool_call.id) != None:
                    self.stop(StopReason.DUPLICATE_TOOL_CALL)
                    return None

                if (self.log_enabled):
                    self.logs.tool_started(tool_function.name)

                start = perf_counter()
                data: ToolEntity = self.tool_registry.resolve(tool_function.name, tool_function.parameters)
                end = perf_counter()

                if (self.log_enabled):
                    self.logs.tool_completed(tool_function.name, (end - start) * 1000)
                tool_call.set_results(data, (end - start) * 1000)

                self.results.add_tool_call(tool_call)
                tool_outputs.append({
                    "type": "function_call_output",
                    "call_id": tool_function.call_id,
                    "output": data.to_json(),
                })

            except TypeError as e:
                self.stop(StopReason.INVALID_TOOL_ARGUMENTS)
                sys.stderr.write("Invalid parameters format for the tool: " + tool_function.name + " -> (" + str(e) + ")")
                self.results.mark_error("Invalid parameters format for the tool: " + tool_function.name, "TypeError")
                return None

            except InvalidTool as e:
                self.stop(StopReason.TOOL_EXECUTION_ERROR)
                sys.stderr.write("Request uregistered tool: " + tool_function.name + " -> (" + str(e) + ")")
                self.results.mark_error("Request uregistered tool: " + tool_function.name, "InvalidTool")
                return None

            except InvalidToolArguments as e:
                self.stop(StopReason.INVALID_TOOL_ARGUMENTS)
                sys.stderr.write("Invalid parameters sent to tool: " + tool_function.name + " -> (" + str(e) + ")")
                self.results.mark_error("Invalid parameters sent to tool: " + tool_function.name, "InvalidToolArguments")
                return None

            except ToolExecutionError as e:
                self.stop(StopReason.TOOL_EXECUTION_ERROR)
                sys.stderr.write("An error happend in: " + tool_function.name + " -> (" + str(e) + ")")
                self.results.mark_error("An error happend in: " + tool_function.name, "ToolExecutionError")
                return None

            except Exception as e:
                self.stop(StopReason.TOOL_EXECUTION_ERROR)
                sys.stderr.write(repr(e))
                self.results.mark_error("Error", repr(e))
                return None

        return tool_outputs

    def execute_ticket_analysis_with_ticket_id(self, ticket_id: str) -> int:
        self.start()
        
        context_items = tuple([
            ContextItem("instruction", ContextRole.SYSTEM, "Retrieve ticket " + ticket_id +" and explain its " \
            "priority, current status and affected component." \
            "Use the available tool to retrieve the ticket.", 100, True)
        ])
        result = self.llm_runner.execute(LLMRunnerExecuteParameters(context_items=context_items, llm_client_parameters=LLMClientGenerateParameter(tools_list=self.tool_registry.get_schemas(self.allowed_tools), parallel_tool_calls=False)))
        self.results.push_llm_result(self.llm_runner.get_results())

        if (result != 0):
            self.end()
            return result

        tools_to_call = self.llm_runner.get_results().tools_call
        tool_outputs = []

        if len(tools_to_call) > 1:
            sys.stderr.write("Error: too many call to tools")
            self.results.mark_error("Error: too many call to tools", "ExceedToolCall")
            self.end()
            return 1

        tool_outputs = self._run_tools(tools_to_call, self.allowed_tools)

        if (tool_outputs == None):
            self.end()
            return 1

        if tool_outputs != None and len(tool_outputs) <= 0:
            self.results.mark_error("No ticket founded", "NoTicketToSend")
            self.end()
            return 1

        result = self.llm_runner.execute(LLMRunnerExecuteParameters(prompt="Répond à l'instruction suivante:", inputs=tool_outputs, llm_client_parameters= LLMClientGenerateParameter(last_response_id=self.llm_runner.get_results().id, structured_type=TicketAnalysis)))
        self.results.push_llm_result(self.llm_runner.get_results())

        self.end()
        return result

    def execute_ticket_analysis_with_ticket_id_no_tools_sent(self, ticket_id: str) -> int:
        self.start()
        context_items = tuple([
            ContextItem("instruction", ContextRole.SYSTEM, "Retrieve ticket " + ticket_id +" and explain its " \
            "priority, current status and affected component." \
            "Use the available tool to retrieve the ticket.", 100, True)
        ])

        result = self.llm_runner.execute(LLMRunnerExecuteParameters(context_items=context_items, llm_client_parameters=LLMClientGenerateParameter(tools_list=[])))
        self.results.push_llm_result(self.llm_runner.get_results())

        self.end()
        return result

    def execute_ticket_analysis_with_ticket_id_no_tools_used(self, ticket_id: str) -> int:
        self.start()
        context_items = tuple([
            ContextItem("instruction", ContextRole.SYSTEM, "Retrieve ticket " + ticket_id +" and explain its " \
            "priority, current status and affected component." \
            "Use the available tool to retrieve the ticket.", 100, True)
        ])
        result = self.llm_runner.execute(LLMRunnerExecuteParameters(context_items=context_items, llm_client_parameters=LLMClientGenerateParameter(tools_list=self.tool_registry.get_schemas(self.allowed_tools), tool_choice="none")))
        self.results.push_llm_result(self.llm_runner.get_results())

        self.end()
        return result

    def get_results(self) -> OutputContract:
        return self.results.to_output_format()

    def get_json_results(self, indent:bool = False) -> OutputContract:
        return self.results.to_json(indent)
