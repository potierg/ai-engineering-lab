from decimal import Decimal
import json
import logging
import traceback

from src.budget_manager import BudgetManager
from src.context_manager import ContextManager
from src.llm_client import LLMClient, LLMClientGenerateParameter
from src.models import ContextItem, ContextRole, LLMResult, LLMResultError, ModelConfig
from src.token_counter import TokenCounter

logger = logging.getLogger(__name__)
budgetManager = BudgetManager()

class LLMRunner:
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

    def execute_prompt(self, prompt: str, parameters: LLMClientGenerateParameter | None = None) :
        context_items: tuple[ContextItem] = (
            ContextItem("instruction", ContextRole.SYSTEM, "Répond à l'instruction suivante:", 100, True),
            ContextItem("description", ContextRole.USER, prompt, 100, True),
        )

        return self.execute_context(context_items, parameters)

    def execute_context(self, context_items: tuple[ContextItem], parameters: LLMClientGenerateParameter | None = None):
        try :
            if self.model_config == None:
                logger.exception("Please config a model before execute")
                return 1


            context_manager = ContextManager(self.token_counter)
            result_context_manager = context_manager.build(context_items, self.input_budget)
            self.metrics = result_context_manager.metrics

            if (result_context_manager.allowed == False):
                self._generate_error_response("contextManagerError", "Context Manager Denied", result_context_manager.reason)
                return 1

            if (self._verify_cost(result_context_manager.content) == False):
                return 1

            return self._generate_response(result_context_manager.content, parameters)

        except Exception as e:
            logger.exception("Une erreur est survenue" + (str(e) or repr(e)))
            logger.exception(traceback.format_exc())
            self._generate_error_response("appException", "Une erreur est survenue: " + (str(e) or repr(e)))
            return 1

    def execute_inputs(self, prompt: str, inputs: object, parameters: LLMClientGenerateParameter | None = None):
        try :
            if self.model_config == None:
                logger.exception("Please config a model before execute")
                return 1

            context_items: tuple[ContextItem] = (
                ContextItem("instruction", ContextRole.USER, prompt, 100, True),
                ContextItem("input", ContextRole.INPUT, json.dumps(inputs), 100, True),
            )

            context_manager = ContextManager(self.token_counter)
            result_context_manager = context_manager.build(context_items, self.input_budget)
            self.metrics = result_context_manager.metrics

            if (result_context_manager.allowed == False):
                self._generate_error_response("contextManagerError", "Context Manager Denied", result_context_manager.reason)
                return 1

            if (self._verify_cost(result_context_manager.content) == False):
                return 1

            parameters.inputs = inputs
            return self._generate_response(prompt, parameters)

        except Exception as e:
            logger.exception("Une erreur est survenue" + (str(e) or repr(e)))
            logger.exception(traceback.format_exc())
            self._generate_error_response("appException", "Une erreur est survenue: " + (str(e) or repr(e)))
            return 1


    def get_results(self) -> LLMResult:
        return self.llm_response

    def _verify_cost(self, context: str) -> bool:
        if (self.token_counter.is_valid() == False):
            self._generate_error_response("configError", "Token counter invalid")
            return False

        count = self.token_counter.count(context)
        cost = budgetManager.check(count, self.requested_output_token, self.model_config, self.limit_cost_per_request)
        if (cost.allowed == False):
            logger.exception("The cost exceed the limit for one request")
            self._generate_error_response("costExceed", "The cost exceed the limit for one request")
            return False

        return True

    def _generate_error_response(self, status: str, message: str, cause: str | None = None) :
        self.llm_response: LLMResult = LLMResult()
        self.llm_response.model = self.model_config.name
        self.llm_response.status = status
        self.llm_response.error = LLMResultError(0, message, cause)
        self.llm_response.set_metrics(self.metrics)


    def _generate_response(self, prompt: str, parameters: LLMClientGenerateParameter | None = None) -> int :
        llm_client = LLMClient(self.client, self.model_config.name)
        self.llm_response: LLMResult = llm_client.generate(prompt, self.requested_output_token, parameters)
        self.llm_response.set_metrics(self.metrics)
        self.llm_response.set_token_cost(self.model_config)
        self.llm_response.llm_api_called = True
        
        if self.llm_response.error != None:
            return 1

        return 0
