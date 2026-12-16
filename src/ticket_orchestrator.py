import sys
from time import perf_counter

from src.llm_client import LLMClientGenerateParameter
from src.llm_runner import LLMRunner
from src.models import AppRunnerResult, ContextItem, ContextRole, TicketAnalysis
from src.tools.tools_registry import InvalidToolArguments, ToolEntity, ToolExecutionError, ToolsRegistry, InvalidTool

class TicketOrchestrator:
    llm_runner: LLMRunner
    tool_registry: ToolsRegistry
    allowed_tools = ["get_ticket"]
    results: AppRunnerResult
    startTime: float = 0

    def __init__(self, llm_runner: LLMRunner, tool_registry: ToolsRegistry):
         self.llm_runner = llm_runner
         self.tool_registry = tool_registry
         pass

    def start(self):
        self.results = AppRunnerResult()
        self.startTime = perf_counter()
        pass

    def end(self):
        end = perf_counter()
        self.results.set_duration_ms((end - self.startTime) * 1000)
        pass

    def execute_ticket_analysis(self, context_items: tuple[ContextItem]) -> int :
        self.start()
        result = self.llm_runner.execute_context(context_items, LLMClientGenerateParameter(structured_type=TicketAnalysis))
        self.results.add_llm_result(self.llm_runner.get_results())

        self.end()
        self.print_results()
        return result

    def execute_ticket_analysis_with_ticket_id(self, ticket_id: str) -> int:
        self.start()
        
        context_items = tuple([
            ContextItem("instruction", ContextRole.SYSTEM, "Retrieve ticket " + ticket_id +" and explain its " \
            "priority, current status and affected component." \
            "Use the available tool to retrieve the ticket.", 100, True)
        ])
        result = self.llm_runner.execute_context(context_items, LLMClientGenerateParameter(tools_list=self.tool_registry.get_schemas(self.allowed_tools), parallel_tool_calls=False))
        self.results.add_llm_result(self.llm_runner.get_results())

        if (result != 0):
            self.print_results()
            return result

        tools_to_call = self.llm_runner.get_results().tools_call
        tool_outputs = []

        ticket_to_send = 0

        if len(tools_to_call) > 1:
            sys.stderr.write("Error: too many call to tools")
            self.results.mark_error("Error: too many call to tools", "ExceedToolCall")
            self.print_results()
            return 1

        for tool_function in tools_to_call:
            if (tool_function.name not in self.allowed_tools):
                sys.stderr.write("Unauthaurized tool requested: " + tool_function.name)
                self.results.mark_error("Unauthaurized tool requested: " + tool_function.name, "UnautorizedTool")
                self.print_results()
                return 1

            try :
                start = perf_counter()
                ticket: ToolEntity = self.tool_registry.resolve(tool_function.name, tool_function.parameters)
                ticket_json = ticket.to_json()
                end = perf_counter()

                self.results.add_tool_call((end - start) * 1000)
                tool_outputs.append({
                    "type": "function_call_output",
                    "call_id": tool_function.call_id,
                    "output": ticket_json,
                })
                ticket_to_send+=1

            except TypeError as e:
                sys.stderr.write("Invalid parameters format for the tool: " + tool_function.name + " -> (" + str(e) + ")")
                self.results.mark_error("Invalid parameters format for the tool: " + tool_function.name, "TypeError")
                self.print_results()
                return 1

            except InvalidTool as e:
                sys.stderr.write("Request uregistered tool: " + tool_function.name + " -> (" + str(e) + ")")
                self.results.mark_error("Request uregistered tool: " + tool_function.name, "InvalidTool")
                self.print_results()
                return 1

            except InvalidToolArguments as e:
                sys.stderr.write("Invalid parameters sent to tool: " + tool_function.name + " -> (" + str(e) + ")")
                self.results.mark_error("Invalid parameters sent to tool: " + tool_function.name, "InvalidToolArguments")
                self.print_results()
                return 1

            except ToolExecutionError as e:
                sys.stderr.write("An error happend in: " + tool_function.name + " -> (" + str(e) + ")")
                self.results.mark_error("An error happend in: " + tool_function.name, "ToolExecutionError")
                self.print_results()
                return 1

            except Exception as e:
                sys.stderr.write(repr(e))
                self.results.mark_error("Error", repr(e))
                pass

        if ticket_to_send <= 0:
            self.results.mark_error("No ticket founded", "NoTicketToSend")
            self.print_results()
            return 1

        result = self.llm_runner.execute_inputs("Répond à l'instruction suivante:", tool_outputs, LLMClientGenerateParameter(last_response_id=self.llm_runner.get_results().id, structured_type=TicketAnalysis))
        self.results.add_llm_result(self.llm_runner.get_results())

        self.end()
        self.print_results()
        return result

    def execute_ticket_analysis_with_ticket_id_no_tools_sent(self, ticket_id: str) -> int:
        self.start()
        context_items = tuple([
            ContextItem("instruction", ContextRole.SYSTEM, "Retrieve ticket " + ticket_id +" and explain its " \
            "priority, current status and affected component." \
            "Use the available tool to retrieve the ticket.", 100, True)
        ])
        result = self.llm_runner.execute_context(context_items, LLMClientGenerateParameter(tools_list=[]))
        self.results.add_llm_result(self.llm_runner.get_results())

        self.end()
        self.print_results()
        return result

    def execute_ticket_analysis_with_ticket_id_no_tools_used(self, ticket_id: str) -> int:
        self.start()
        context_items = tuple([
            ContextItem("instruction", ContextRole.SYSTEM, "Retrieve ticket " + ticket_id +" and explain its " \
            "priority, current status and affected component." \
            "Use the available tool to retrieve the ticket.", 100, True)
        ])
        result = self.llm_runner.execute_context(context_items, LLMClientGenerateParameter(tools_list=self.tool_registry.get_schemas(self.allowed_tools), tool_choice="none"))
        self.results.add_llm_result(self.llm_runner.get_results())

        self.end()
        self.print_results()
        return result

    def print_results(self):
        sys.stdout.write(self.results.to_json())
        pass
