from decimal import Decimal
from types import SimpleNamespace

from src.models import ModelConfig


class BudgetManager:
    def check(self, input_tokens: int, max_output_token: int, config: ModelConfig, remaining_budget: Decimal):
        if (input_tokens < 0):
            input_tokens = 0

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


        return SimpleNamespace(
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
        if (input_tokens < 0):
            input_tokens = 0

        cost_input: Decimal = (input_tokens * config.input_price_per_million) / 1000000
        max_output_price_per_million: Decimal = remaining_budget - cost_input
        max_ouput_token = max_output_price_per_million * 100000

        if (max_ouput_token > requested_output_tokens):
            return requested_output_tokens

        return max_ouput_token