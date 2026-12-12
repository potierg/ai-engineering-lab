from decimal import Decimal
import json
import logging
import os
import sys
import traceback
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from src.budget_manager import BudgetManager
from src.context_manager import ContextManager
from src.llm_client import LLMClient
from src.models import CodeReviewResult, ContextItem, ContextRole, LLMResult, LLMResultError, ModelConfig, TicketAnalysis
from src.token_counter import TokenCounter

load_dotenv()

logger = logging.getLogger(__name__)
budgetManager = BudgetManager()

class App:
    model_config: ModelConfig | None
    requested_output_token: int = 0
    limit_cost_per_request: Decimal = Decimal('0')
    token_counter: TokenCounter
    input_budget: int = 0
    metrics = {}
    llm_response: LLMResult | None = None

    def __init__(self, client, model_config: ModelConfig, requested_output_token: int, limit_cost_per_request: Decimal, input_budget: int):
        self.client = client
        self.model_config = model_config
        self.token_counter = TokenCounter(self.model_config.name)
        self.requested_output_token = requested_output_token
        self.limit_cost_per_request = limit_cost_per_request
        self.input_budget = input_budget

    def execute_prompt(self, prompt: str) :
        context_items: tuple[ContextItem] = (
            ContextItem("instruction", ContextRole.SYSTEM, "Répond à l'instruction suivante:", 100, True),
            ContextItem("description", ContextRole.USER, prompt, 100, True),
        )

        return self.execute_context(context_items)

    def execute_context(self, context_items: tuple[ContextItem], structured_type: Any = None):
        try :
            if self.model_config == None:
                logger.exception("Please config a model before execute")
                return 1


            context_manager = ContextManager(self.token_counter)
            result_context_manager = context_manager.build(context_items, self.input_budget)
            self.metrics = result_context_manager.metrics

            if (result_context_manager.allowed == False):
                self.generate_error_response("contextManagerError", "Context Manager Denied", result_context_manager.reason)
                return 1

            if (self.verify_cost(result_context_manager.content) == False):
                return 1

            return self.generate_response(result_context_manager.content, structured_type)

        except Exception as e:
            logger.exception("Une erreur est survenue" + (str(e) or repr(e)))
            logger.exception(traceback.format_exc())
            self.generate_error_response("appException", "Une erreur est survenue")
            return 1

    def verify_cost(self, context: str) -> bool:
        if (self.token_counter.is_valid() == False):
            self.generate_error_response("configError", "Token counter invalid")
            return False

        count = self.token_counter.count(context)
        cost = budgetManager.check(count, self.requested_output_token, self.model_config, self.limit_cost_per_request)
        if (cost.allowed == False):
            logger.exception("The cost exceed the limit for one request")
            self.generate_error_response("costExceed", "The cost exceed the limit for one request")
            return False

        return True

    def generate_error_response(self, status: str, message: str, cause: str | None = None) :
        self.llm_response: LLMResult = LLMResult()
        self.llm_response.status = status
        self.llm_response.error = LLMResultError(0, message, cause)
        self.llm_response.set_metrics(self.metrics)
        pass

    def generate_response(self, prompt: str, structured_type: Any = None) -> int :
        llm_client = LLMClient(self.client, self.model_config.name)
        self.llm_response: LLMResult = llm_client.generate(prompt, self.requested_output_token, structured_type)
        self.llm_response.set_metrics(self.metrics)
        
        if self.llm_response.error != None:
            return 1

        return 0

    def get_results(self) -> LLMResult:
        return self.llm_response



        
if __name__ == "__main__":

    model = os.getenv("MODEL")

    if (model == None) :
        logger.exception("The MODEL is not set in env vars")
        sys.exit(1)

    key = os.getenv("OPENAI_API_KEY")
    if (key == None) :
        logger.exception("The OPENAI_API_KEY is not set in env vars")
        sys.exit(1)

    client = OpenAI(api_key=key, timeout=20.0, max_retries=2)
    app = App(client, 
              ModelConfig(model, 32000, 8000, Decimal("2"), Decimal("10")),
              2000,
              Decimal("0.10"),
              24000)

    if (len(sys.argv) <= 1):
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

        result = app.execute_context((
            ContextItem("instruction", ContextRole.SYSTEM, "Retourne une analyse structuré du ticket suivant", 100, True),
            ContextItem("context", ContextRole.TICKET, ticket_payload_string, 100, True),
            ContextItem("request", ContextRole.USER, "Aucune modification de code n'est demandée. Analyse uniquement le ticket.", 100, True)
        ), TicketAnalysis)

        sys.stdout.write(app.get_results().to_json())


        result = app.execute_context((
            ContextItem("instruction", ContextRole.SYSTEM, "Retourne une analyse structuré du ticket suivant", 100, True),
            ContextItem("context", ContextRole.TICKET, ticket_payload_string, 100, True),
            ContextItem("request", ContextRole.USER, "Aucune modification de code n'est demandée. Analyse uniquement le ticket.", 100, True)
        ), CodeReviewResult)

        sys.stdout.write(app.get_results().to_json())

    else:
        prompt = sys.argv[1];
        result = app.execute_prompt(prompt)
        sys.stdout.write(app.get_results().to_json())

    sys.exit(result)