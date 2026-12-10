from decimal import Decimal
import json
import logging
import os
import sys
import traceback

from dotenv import load_dotenv
from openai import OpenAI

from src.budget_manager import BudgetManager
from src.context_manager import ContextManager
from src.llm_client import LLMClient
from src.models import ContextItem, ContextRole, LLMResult, ModelConfig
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

    def set_model_config(self, model_config: ModelConfig):
        self.model_config = model_config
        self.token_counter = TokenCounter(self.model_config.name)

    def set_requested_output_token(self, requested_output_token: int):
        self.requested_output_token = requested_output_token

    def set_limit_cost_per_request(self, limit_cost_per_request: Decimal):
        self.limit_cost_per_request = limit_cost_per_request

    def set_input_budget(self, input_budget: int):
        self.input_budget = input_budget

    def execute(self, prompt: str) :
        if self.model_config == None:
            logger.exception("Please config a model before execute")
            return 1

        try :
            context_items: list[ContextItem] = [
                ContextItem("instruction", ContextRole.SYSTEM, "Répond à l'instruction suivante:", 100, True),
                ContextItem("description", ContextRole.USER, prompt, 100, True),
            ]

            context_manager = ContextManager(self.token_counter)
            result_context_manager = context_manager.build(context_items, self.input_budget)
            self.metrics = result_context_manager.metrics

            def get_obj_dict(obj):
                return obj.__dict__

            if (result_context_manager.allowed == False):
                return 1

            if (self.verify_cost(result_context_manager.content) == False):
                return 1

            return self.generate_response(result_context_manager.content)

        except Exception as e:
            logger.exception("Une erreur est survenue" + (str(e) or repr(e)))
            logger.exception(traceback.format_exc())
            return 1

    def verify_cost(self, context: str) -> bool:
        if (self.token_counter.is_valid() == False):
            return False

        count = self.token_counter.count(context)
        cost = budgetManager.check(count, self.requested_output_token, self.model_config, self.limit_cost_per_request)
        if (cost.allowed == False):
            logger.exception("The cost exceed the limit for one request")
            return False

        return True

    def generate_response(self, prompt: str) :
        key = os.getenv("OPENAI_API_KEY")
        if (key == None) :
            logger.exception("The OPENAI_API_KEY is not set in env vars")
            return 1

        client = OpenAI(api_key=key, timeout=20.0, max_retries=2)

        llm_client = LLMClient(client, self.model_config.name)
        llm_response: LLMResult = llm_client.generate(prompt, self.requested_output_token)

        llm_response.set_metrics(self.metrics)
        sys.stdout.write(llm_response)

        if llm_response.error != None:
            return 1

        return 0
        
if __name__ == "__main__":

    if (len(sys.argv) <= 1):
        sys.stderr.write("The prompt is missing\n")
        sys.exit(1)

    prompt = sys.argv[1];
    app = App()
    model = os.getenv("MODEL")

    if (model == None) :
        logger.exception("The MODEL is not set in env vars")
        sys.exit(1)

    app.set_model_config(ModelConfig(model, 32000, 8000, Decimal("2"), Decimal("10")))
    app.set_requested_output_token(2000)
    app.set_limit_cost_per_request(Decimal("0.10"))
    app.set_input_budget(24000)
    sys.exit(app.execute(prompt))
