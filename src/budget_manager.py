from dataclasses import dataclass
from decimal import Decimal
from types import SimpleNamespace

from src.models import ModelConfig

@dataclass
class BudgetManagerCost:
    allowed: bool
    estimated_input_tokens: int = 0
    requested_output_tokens: int = 0
    estimated_max_cost_usd: Decimal = Decimal("0")
    reason: str | None = None

class BudgetManager:
    def check(self, input_tokens: int, max_output_token: int, config: ModelConfig, remaining_budget: Decimal) -> BudgetManagerCost:
        if (input_tokens < 0 or max_output_token < 0):
            raise Exception("Invalid input values")

        total_token: int = input_tokens + max_output_token
        cost_input: Decimal = (input_tokens * config.input_price_per_million) / 1000000
        cost_output: Decimal = (max_output_token * config.output_price_per_million) / 1000000
        max_cost = cost_input + cost_output

        allowed = True
        reason = None

        if (config.context_window < total_token):
            allowed = False
            reason = "Exceed Context Window Limit (max: " + str(config.context_window) + " tokens)."
        elif (config.max_output_tokens < max_output_token):
            allowed = False
            reason = "Exceed Model Max Output Token Limit (max: " + str(config.max_output_tokens) + " tokens)."
        elif (max_cost > remaining_budget):
            allowed = False
            reason = "The total cost exceed the budget allowed"


        return BudgetManagerCost(
            allowed=allowed,
            estimated_input_tokens= input_tokens,
            requested_output_tokens= max_output_token,
            estimated_max_cost_usd= max_cost,
            reason=reason
        )

    def calculate_max_output_tokens(
        self,
        input_tokens: int,
        requested_output_tokens: int,
        config: ModelConfig,
        remaining_budget: Decimal
    ) -> int:
        if (input_tokens < 0 or remaining_budget < Decimal("0")):
            raise Exception("Invalid input values")

        cost_input: Decimal = input_tokens * (config.input_price_per_million / 1000000) # 0.056
        max_output_price_per_million: Decimal = remaining_budget - cost_input # 0.034
        remaining_ouput_token_budget = max_output_price_per_million * (1000000 / config.output_price_per_million) # 3400

        remaining_context = config.context_window - input_tokens;

        max_ouput_token = min(requested_output_tokens, config.max_output_tokens, remaining_context, remaining_ouput_token_budget)
        return int(max(max_ouput_token, 0))
