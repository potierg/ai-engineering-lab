import dataclasses
from decimal import Decimal
import json
import logging
import os
import sys
from time import perf_counter

from dotenv import load_dotenv
from openai import OpenAI

from src.budget_manager import BudgetManager
from src.llm_client import LLMClientGenerateParameter
from src.models import AppRunnerResult, CodeReviewResult, ContextItem, ContextRole, LLMResult, ModelConfig, Ticket, TicketAnalysis, TicketPriority, TicketStatus
from src.runner import Runner

from src.ticket_tools import TicketTools

load_dotenv()

logger = logging.getLogger(__name__)
budgetManager = BudgetManager()

TICKETS: dict[str, Ticket] = {
    "DEMO-142": Ticket("DEMO-142", "Submit button remains disabled", ("The submit button remains disabled", "after correcting an invalid email."), TicketPriority.HIGH, TicketStatus.OPEN, "contact-form"),
    "DEMO-143": Ticket("DEMO-143", "Incorrect dashboard label", "A dashboard label contains a typo.", TicketPriority.LOW, TicketStatus.OPEN, "dashboard"),
}

class App:
    runner: Runner
    results: AppRunnerResult
    startTime: float = 0

    def __init__(self, runner: Runner):
        self.runner = runner
        pass

    def start(self):
        self.results = AppRunnerResult()
        self.startTime = perf_counter()
        pass

    def end(self):
        end = perf_counter()
        self.results.set_duration_ms((end - self.startTime) * 1000)
        pass

    def execute_prompt(self, prompt: str) -> int :
        self.start()
        result = self.runner.execute_prompt(prompt)
        self.results.add_llm_result(self.runner.get_results())

        self.end()
        self.print_results()
        return result

    def execute_ticket_analysis(self, context_items: tuple[ContextItem]) -> int :
        self.start()
        result = self.runner.execute_context(context_items, LLMClientGenerateParameter(structured_type=TicketAnalysis))
        self.results.add_llm_result(self.runner.get_results())

        self.end()
        self.print_results()
        return result

    def execute_ticket_analysis_with_ticket_id(self, ticket_id: str) -> int:
        self.start()
        tickets_tools = TicketTools(TICKETS)
        context_items = tuple([
            ContextItem("instruction", ContextRole.SYSTEM, "Retrieve ticket " + ticket_id +" and explain its " \
            "priority, current status and affected component." \
            "Use the available tool to retrieve the ticket.", 100, True)
        ])
        result = self.runner.execute_context(context_items, LLMClientGenerateParameter(tools_list=tickets_tools.get_tools_schema(), parallel_tool_calls=False))
        self.results.add_llm_result(self.runner.get_results())

        if (result != 0):
            self.print_results()
            return result

        tools_to_call = self.runner.get_results().tools_call
        tool_outputs = []

        ticket_to_send = 0

        for tool_function in tools_to_call:
            if ticket_to_send > 1:
                sys.stderr.write("Error: too many call to tools")
                self.results.mark_error("Error: too many call to tools", "ExceedToolCall")
                self.print_results()
                return 1

            if tool_function.name == "get_ticket":
                try :
                    start = perf_counter()
                    ticket: Ticket = tickets_tools.get_ticket(**tool_function.parameters)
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
                    sys.stderr.write("Invalid parameters format for the tool: " + tool_function.name)
                    self.results.mark_error("Invalid parameters format for the tool: " + tool_function.name, "TypeError")

                except Exception as e:
                    sys.stderr.write(repr(e))
                    self.results.mark_error("Error", repr(e))
                    pass

            else:
                sys.stderr.write("Request invalid tool: " + tool_function.name)
                self.results.mark_error("Request invalid tool: " + tool_function.name, "InvalidTool")
                self.print_results()
                return 1

        if ticket_to_send <= 0:
            self.results.mark_error("No ticket founded", "NoTicketToSend")
            self.print_results()
            return 1

        result = self.runner.execute_inputs("Répond à l'instruction suivante:", tool_outputs, LLMClientGenerateParameter(last_response_id=self.runner.get_results().id, structured_type=TicketAnalysis))
        self.results.add_llm_result(self.runner.get_results())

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
        result = self.runner.execute_context(context_items, LLMClientGenerateParameter(tools_list=[]))
        self.results.add_llm_result(self.runner.get_results())

        self.end()
        self.print_results()
        return result

    def execute_ticket_analysis_with_ticket_id_no_tools_used(self, ticket_id: str) -> int:
        self.start()
        tickets_tools = TicketTools(TICKETS)
        context_items = tuple([
            ContextItem("instruction", ContextRole.SYSTEM, "Retrieve ticket " + ticket_id +" and explain its " \
            "priority, current status and affected component." \
            "Use the available tool to retrieve the ticket.", 100, True)
        ])
        result = self.runner.execute_context(context_items, LLMClientGenerateParameter(tools_list=tickets_tools.get_tools_schema(), tool_choice="none"))
        self.results.add_llm_result(self.runner.get_results())

        self.end()
        self.print_results()
        return result

    def execute_code_review(self, context_items: tuple[ContextItem]) -> int :
        self.start()
        result = self.runner.execute_context(context_items, LLMClientGenerateParameter(structured_type=CodeReviewResult))
        self.results.add_llm_result(self.runner.get_results())

        self.end()
        self.print_results()
        return result

    def print_results(self):
        sys.stdout.write(self.results.to_json())
        pass

if __name__ == "__main__":
    key = os.getenv("OPENAI_API_KEY")
    if (key == None) :
        logger.exception("The OPENAI_API_KEY is not set in env vars")
        sys.exit(1)

    client = OpenAI(api_key=key, timeout=20.0, max_retries=2)

    model = os.getenv("MODEL")

    if (model == None) :
        logger.exception("The MODEL is not set in env vars")
        sys.exit(1)

    app = App(Runner(client,
            ModelConfig(model, 32000, 8000, Decimal("2"), Decimal("10")),
            2000,
            Decimal("0.10"),
            24000)
        )

    if len(sys.argv) < 2:
        sys.stderr.write("Scenario requis")
        sys.exit(0)

    scenario = sys.argv[1]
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

    if (scenario == "ticket_analysis"):
        result = app.execute_ticket_analysis(tuple([
            ContextItem("instruction", ContextRole.SYSTEM, "Retourne une analyse structuré du ticket suivant", 100, True),
            ContextItem("context", ContextRole.TICKET, ticket_payload_string, 100, True),
            ContextItem("request", ContextRole.USER, "Aucune modification de code n'est demandée. Analyse uniquement le ticket.", 100, True)
        ]))
        sys.exit(result)
        pass

    if (scenario == "ticket_analysis_by_id" and len(sys.argv) > 2):
        ticket_id = sys.argv[2]
        result = app.execute_ticket_analysis_with_ticket_id(ticket_id)
        sys.exit(result)
        pass

    if (scenario == "ticket_analysis_by_id_(test_no_tool)" and len(sys.argv) > 2):
        ticket_id = sys.argv[2]
        result = app.execute_ticket_analysis_with_ticket_id_no_tools_sent(ticket_id)
        sys.exit(result)
        pass

    if (scenario == "ticket_analysis_by_id_(test_no_tool_choice)" and len(sys.argv) > 2):
        ticket_id = sys.argv[2]
        result = app.execute_ticket_analysis_with_ticket_id_no_tools_used(ticket_id)
        sys.exit(result)
        pass

    if (scenario == "code_review"):
        result = app.execute_code_review(tuple([
            ContextItem("instruction", ContextRole.SYSTEM, "Retourne une analyse structuré du ticket suivant", 100, True),
            ContextItem("context", ContextRole.TICKET, ticket_payload_string, 100, True),
            ContextItem("request", ContextRole.USER, "Aucune modification de code n'est demandée. Analyse uniquement le ticket.", 100, True)
        ]))
        sys.exit(result)

    if (scenario == "prompt" and len(sys.argv) > 2):
        prompt = sys.argv[2];
        result = app.execute_prompt(prompt)
        sys.exit(result)

    sys.stderr.write("Scenario inconnu")
    sys.exit(1)
