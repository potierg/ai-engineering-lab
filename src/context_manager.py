import hashlib

from dataclasses import dataclass
from types import SimpleNamespace

from src.models import ContextBuildResult, ContextItem
from src.token_counter import TokenCounter

class ContextManager:
    token_counter: TokenCounter

    def __init__(self, token_counter: TokenCounter):
        self.token_counter = token_counter
        pass

    def build(self, items: list[ContextItem], max_input_tokens: int) -> ContextBuildResult:

        # Check input validity
        if (max_input_tokens < 0):
            raise ValueError("The max_input_tokens parameter cannot be negative")

        items_identifiers: list[str] = list(map(lambda x: x.identifier, items))
        unique_identifiers = set(items_identifiers)
        if (len(items_identifiers) != len(unique_identifiers)):
            raise ValueError("Duplicate identifiers founded in the items list")

        sorted_items = sorted(items, key=lambda tup:(tup.required, tup.priority), reverse=True)

        allowed = True
        reason = None
        selected_items: list[ContextItem] = []
        duplicate_items: list[ContextItem] = []
        budget_left = max_input_tokens

        content_hash_seen: set[str] = set([])
    
        for item in sorted_items:
            if budget_left < 0:
                break

            hash_content = item.role.value + "-" + item.content

            if item.required == False and hash_content in content_hash_seen:
                duplicate_items.append(item)
                continue

            content_hash_seen.add(hash_content)

            tmp_selected_items = list(selected_items)
            tmp_selected_items.append(item)

            tmp_content = self.assemble_content(tmp_selected_items)
            token_cost_with_assembly = self.token_counter.count(tmp_content)

            if (item.required and max_input_tokens < token_cost_with_assembly):
                allowed = False
                reason = "A required item cannot be selected"
                break

            if (max_input_tokens < token_cost_with_assembly):
                continue

            selected_items.append(item)
            budget_left = max_input_tokens - token_cost_with_assembly
            pass

        selected_items_identifiers = list(map(lambda x: x.identifier, selected_items))
        duplicate_items_identifiers = list(map(lambda x: x.identifier, duplicate_items))
        excluded_items: list[ContextItem] = []

        for item in items:
            if item.identifier not in selected_items_identifiers and item.identifier not in duplicate_items_identifiers:
                excluded_items.append(item)

        content = self.assemble_content(selected_items)
        input_token = self.token_counter.count(content)
        metrics = self.build_metrics(self.token_counter.count(self.assemble_content(items)), input_token, len(excluded_items))

        return ContextBuildResult(content, input_token, budget_left, tuple(selected_items), tuple(duplicate_items), tuple(excluded_items), allowed, reason, metrics)

    def build_metrics(self, original_input_tokens: int, selected_input_tokens: int, excluded_items_count: int) -> SimpleNamespace:

        token_savings = original_input_tokens - selected_input_tokens
        token_savings_percent = 0 if original_input_tokens == 0 else token_savings / original_input_tokens

        return SimpleNamespace(original_input_tokens=original_input_tokens, selected_input_tokens=selected_input_tokens, excluded_items_count=excluded_items_count, token_savings=token_savings, token_savings_percent=token_savings_percent)

    def assemble_content(self, items: list[ContextItem]) -> str:
        content = ""
        for item in items:
            content += "[" + item.role.value + "]\n"
            content += item.content + "\n"

        return content