from dataclasses import dataclass
from decimal import Decimal
import json
import logging
import traceback

from src.budget_manager import BudgetManager, BudgetManagerCost
from src.context_manager import ContextManager
from src.llm_client import LLMClient, LLMClientGenerateParameter
from src.models import ContextItem, ContextRole, LLMResult, LLMResultError, ModelConfig
from src.token_counter import TokenCounter

logger = logging.getLogger(__name__)
budgetManager = BudgetManager()

@dataclass
class LLMRunnerExecuteParameters:
    context_items: tuple[ContextItem] | None = None
    prompt: str | None = None
    inputs: object | None = None

    llm_client_parameters: LLMClientGenerateParameter | None = None
    budget: Decimal | None = None
    previous_context_tokens: int = 0

class LLMRunner:
    model_config: ModelConfig | None
    requested_output_token: int = 0
    limit_cost_per_request: Decimal = Decimal('0')
    token_counter: TokenCounter
    input_budget: int = 0
    metrics = {}
    llm_response: LLMResult | None = None

    def __init__(self, client, model_config: ModelConfig, requested_output_token: int = 2000, limit_cost_per_request: Decimal = Decimal("0.10"), input_budget: int = 24000):
        self.client = client
        self.model_config = model_config
        self.token_counter = TokenCounter(self.model_config.name)
        self.requested_output_token = requested_output_token
        self.limit_cost_per_request = limit_cost_per_request
        self.input_budget = input_budget

    def execute(self, parameters: LLMRunnerExecuteParameters):
        if (parameters.prompt and parameters.context_items == None and parameters.inputs == None):
            parameters.context_items = (
                ContextItem("instruction", ContextRole.SYSTEM, "Répond à l'instruction suivante:", 100, True),
                ContextItem("description", ContextRole.USER, parameters.prompt, 100, True),
            )

        try :
            if self.model_config == None:
                logger.exception("Please config a model before execute")
                return 1

            context_items = parameters.context_items

            if (parameters.prompt != None and parameters.inputs != None):
                context_items = (
                    ContextItem("instruction", ContextRole.USER, parameters.prompt, 100, True),
                    ContextItem("input", ContextRole.INPUT, json.dumps(parameters.inputs), 100, True),
                )
                parameters.llm_client_parameters.inputs = parameters.inputs

            context_manager = ContextManager(self.token_counter)
            result_context_manager = context_manager.build(context_items, self.input_budget)
            self.metrics = result_context_manager.metrics

            if (result_context_manager.allowed == False):
                self._generate_error_response("contextManagerError", "Context Manager Denied", result_context_manager.reason)
                return 1

            if (self._verify_cost(result_context_manager.content, parameters).allowed == False):
                return 1

            return self._generate_response(result_context_manager.content, parameters.llm_client_parameters)

        except Exception as e:
            logger.exception("Une erreur est survenue" + (str(e) or repr(e)))
            logger.exception(traceback.format_exc())
            self._generate_error_response("appException", "Une erreur est survenue: " + (str(e) or repr(e)))
            return 1

    def get_results(self) -> LLMResult:
        return self.llm_response

    def _verify_cost(self, context: str, parameters: LLMRunnerExecuteParameters) -> BudgetManagerCost:
        if (self.token_counter.is_valid() == False):
            self._generate_error_response("configError", "Token counter invalid")
            return BudgetManagerCost(allowed=False, reason="Token counter invalid")

        input_token = 0
        # Tokens du contexte précédent
        input_token += parameters.previous_context_tokens

        # Tokenisation du nouveau contexte
        input_token += self.token_counter.count(text=context)

        # Tokenisation des schémas d'outils
        if (parameters.llm_client_parameters and parameters.llm_client_parameters.tools_list != None):
            input_token += self.token_counter.count(text=json.dumps(parameters.llm_client_parameters.tools_list))

        # Tokenisation du schéma Structured Output
        if (parameters.llm_client_parameters and parameters.llm_client_parameters.structured_type != None):
            input_token += self.token_counter.count(text=json.dumps(parameters.llm_client_parameters.structured_type.model_json_schema()))

        cost = budgetManager.check(input_token, self.requested_output_token, self.model_config, self.limit_cost_per_request)

        if (cost.allowed == False):
            logger.exception("The cost exceed the limit for one request")
            self._generate_error_response("costExceed", "The cost exceed the limit for one request")
            cost.reason = "costExceed"
            return cost

        # Request cost allowed but exceed the remaining_budget
        if (parameters.budget != None and cost.estimated_max_cost_usd > parameters.budget):
            logger.exception("The cost exceed the remain budget")
            self._generate_error_response("budgetExceed", "The cost exceed the remain budget")
            cost.reason = "budgetExceed"
            cost.allowed = False
            return cost

        return cost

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
