from decimal import Decimal
import json
import logging
import os
import sys
from time import perf_counter

from dotenv import load_dotenv
from openai import OpenAI

from src.budget_manager import BudgetManager
from src.dataset_loader import DatasetLoader
from src.live_evaluation_runner import LiveEvaluationConfig, LiveEvaluationGenerateInput, LiveEvaluationRunner
from src.llm_client import LLMClientGenerateParameter
from src.models import AppRunnerResult, CodeReviewResult, ContextItem, ContextRole, ModelConfig, OutputContract
from src.llm_runner import LLMRunner, LLMRunnerExecuteParameters

from src.ticket_orchestrator import AgentConfig, TicketOrchestrator
from src.tools.build_tools import BuildTools
from src.tools.ticket_tools import TicketTools
from src.tools.tools_registry import ToolsRegistry

load_dotenv()

logger = logging.getLogger(__name__)
budgetManager = BudgetManager()

class App:
    runner: LLMRunner
    results: AppRunnerResult
    startTime: float = 0
    tool_registry: ToolsRegistry

    ticket_orchestrator: TicketOrchestrator

    def __init__(self, runner: LLMRunner):
        self.runner = runner
        self.tool_registry = ToolsRegistry()
        self.tool_registry.register(TicketTools().get_ticket_definition())
        self.tool_registry.register(BuildTools().get_build_status_definition())

        self.ticket_orchestrator = TicketOrchestrator(self.runner, self.tool_registry)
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
        result = self.runner.execute(LLMRunnerExecuteParameters(prompt=prompt))
        self.results.push_llm_result(self.runner.get_results())
        self.end()

        self.print_results(self.results.to_json())
        return result

    def run_loop_analysis(self, ticket_id: str) -> int:
        code = self.ticket_orchestrator.run_loop_analysis(ticket_id, ["get_ticket", "get_build_status"], AgentConfig(Decimal("0.5"), 5, 3))
        # print(self.ticket_orchestrator.logs.to_json())
        self.print_results(self.ticket_orchestrator.get_json_results())
        return code

    def execute_ticket_analysis(self, context_items: tuple[ContextItem]) -> int :
        code = self.ticket_orchestrator.execute_ticket_analysis(context_items)
        self.print_results(self.ticket_orchestrator.get_json_results())
        return code

    def execute_ticket_analysis_with_ticket_id(self, ticket_id: str) -> int:
        code = self.ticket_orchestrator.execute_ticket_analysis_with_ticket_id(ticket_id)
        self.print_results(self.ticket_orchestrator.get_json_results())
        return code

    def execute_ticket_analysis_with_ticket_id_no_tools_sent(self, ticket_id: str) -> int:
        code = self.ticket_orchestrator.execute_ticket_analysis_with_ticket_id_no_tools_sent(ticket_id)
        self.print_results(self.ticket_orchestrator.get_json_results())
        return code

    def execute_ticket_analysis_with_ticket_id_no_tools_used(self, ticket_id: str) -> int:
        code = self.ticket_orchestrator.execute_ticket_analysis_with_ticket_id_no_tools_used(ticket_id)
        self.print_results(self.ticket_orchestrator.get_json_results())
        return code

    def execute_code_review(self, context_items: tuple[ContextItem]) -> int :
        self.start()

        result = self.runner.execute(LLMRunnerExecuteParameters(context_items=context_items, llm_client_parameters=LLMClientGenerateParameter(structured_type=CodeReviewResult)))
        self.results.push_llm_result(self.runner.get_results())
        self.end()

        self.print_results(self.results.to_json())
        return result

    def print_results(self, output_formated: str):
        sys.stdout.write(output_formated)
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

    app = App(LLMRunner(client,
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

    if (scenario == "agent_ticket_analysis_by_id" and len(sys.argv) > 2):
        ticket_id = sys.argv[2]
        result = app.run_loop_analysis(ticket_id)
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

    if (scenario == "dataset" and len(sys.argv) > 2):
        file = sys.argv[2];
        dataset_loader = DatasetLoader()
        dataset = dataset_loader.load_file(file)
        print(dataset)
        sys.exit(0)

    if (scenario == "live-eval" and len(sys.argv) > 2):
        file = sys.argv[2];
        dataset_loader = DatasetLoader()
        dataset = dataset_loader.load_file(file)

        live_evaluator = LiveEvaluationRunner(client)
        live_evaluator.generate(LiveEvaluationGenerateInput(
            dataset=dataset,
            dataset_version="ticket-evaluation-v1",
            config=LiveEvaluationConfig(
                prompt="Test",
                prompt_version="prompt-v1",
                model=ModelConfig("gpt-5.4", 32000, 8000, Decimal("2"), Decimal("10"))
            ),
            output_file="artifacts/live-evaluations/prompt-v1.json"
        ))        
        sys.exit(0)

    sys.stderr.write("Scenario inconnu")
    sys.exit(1)
