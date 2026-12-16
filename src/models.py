from dataclasses import dataclass, field
import dataclasses
from decimal import Decimal
from enum import Enum
import json
import logging
from typing import Annotated, Any, Callable

from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger(__name__)

def _json_default(value):
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")

@dataclass
class ToolFunction:
    name: str
    call_id: str
    parameters: object

class ContextRole(Enum):
    SYSTEM = "system"
    USER = "user"
    TICKET = "ticket"
    HISTORY = "history"
    TOOL_RESULT = "tool_result"
    SOURCE_CODE = "source_code"
    INPUT = "input"

@dataclass
class ContextBuildMetrics:
    original_input_tokens: int
    selected_input_tokens: int
    excluded_items_count: int
    token_savings:int = 0
    token_savings_percent: float = 0

    def __init__(self, original_input_tokens, selected_input_tokens, excluded_items_count):
        self.original_input_tokens = original_input_tokens
        self.selected_input_tokens = selected_input_tokens
        self.excluded_items_count = excluded_items_count
        
        self.token_savings = original_input_tokens - selected_input_tokens
        self.token_savings_percent = 0 if original_input_tokens == 0 else self.token_savings / original_input_tokens


@dataclass(frozen=True)
class ContextItem:
    identifier: str
    role: ContextRole
    content: str
    priority: int
    required: bool

@dataclass(frozen=True)
class ContextBuildResult:
    content: str
    input_tokens: int
    budget_left: int
    selected_items: tuple[ContextItem]
    duplicate_items: tuple[ContextItem]
    excluded_items: tuple[ContextItem]
    allowed: bool
    reason: str | None
    metrics: ContextBuildMetrics | None

@dataclass
class LLMResultUsage:
    input_token: int = 0
    output_token: int = 0
    total_token: int = 0

    def __init__(self, openai_response = None):
        if (openai_response == None):
            return

        usage = openai_response.usage
        if usage is None:
            return

        self.input_token = usage.input_tokens
        self.output_token = usage.output_tokens
        self.total_token = self.input_token + self.output_token
        pass

@dataclass
class LLMResultError:
    code: int | None = None
    message: str | None = None
    cause: str | None = None

    def __init__(self, code: int | None, message: str, cause: str | None = None):
        self.code = code
        self.message = message
        self.cause = cause
        pass

@dataclass
class LLMResult:
    id: str = ""
    model: str = ""
    response: str | None = None
    structured_object: Any = None
    tools_call: list[ToolFunction] | None = None
    usage: LLMResultUsage | None = None
    duration_ms: float = 0

    status: str | None = None
    error: LLMResultError | None = None

    metrics: ContextBuildMetrics | None = None
    llm_api_called: bool = False

    def set_metrics(self, metrics: ContextBuildMetrics):
        self.metrics = metrics

    def set_result(self, openai_response):
        if hasattr(openai_response, 'id'):
            self.id = openai_response.id
        self.model = openai_response.model

        if (openai_response.usage != None):
            self.usage = LLMResultUsage(openai_response)

        if (hasattr(openai_response, 'output_text')):
            self.response = openai_response.output_text

        self.handle_common_response_status(openai_response)

        return

    def set_tools_result(self, openai_response):
        if hasattr(openai_response, 'id'):
            self.id = openai_response.id
        self.model = openai_response.model
        self.tools_call = list([])

        if (openai_response.usage != None):
            self.usage = LLMResultUsage(openai_response)

        if hasattr(openai_response, 'output'):
            for item in openai_response.output:
                if item.type == "function_call":
                    self.tools_call.append(ToolFunction(item.name, item.call_id, json.loads(item.arguments)))
            self.handle_common_response_status(openai_response)

        if (openai_response.status == "incomplete"):
            self.set_provider_error(200, "OpenAi return an incomplete response", openai_response)

        pass

    def set_structured_result(self, openai_response):
        if hasattr(openai_response, 'id'):
            self.id = openai_response.id
        self.model = openai_response.model

        if (openai_response.usage != None):
            self.usage = LLMResultUsage(openai_response)

        if hasattr(openai_response, 'output'):
            for output in openai_response.output:
                if output.type != "message":
                    continue

                for item in output.content:
                    if item.type == "refusal":
                        # If the model refuses to respond, you will get a refusal message
                        self.set_provider_error(200, "OpenAi refuse to process the request (type: refusal)", openai_response)
                        self.error.cause = item.refusal
                        return

        if hasattr(openai_response, 'output_parsed') and openai_response.output_parsed != None:
            self.structured_object = openai_response.output_parsed
            self.handle_common_response_status(openai_response)
        else:
            self.set_provider_error(200, "OpenAi return null structured object", openai_response)

        if (openai_response.status == "incomplete"):
            self.set_provider_error(200, "OpenAi return an incomplete response", openai_response)

        pass

    def handle_common_response_status(self, openai_response):
        if (openai_response.status == "failed" or openai_response.status == "cancelled"):
            self.set_provider_error(200, "OpenAi fail to process the request", openai_response)
            return

        if openai_response.status == "completed":
            self.status = "success"
            self.error = None
            return

        if (openai_response.status == "incomplete"):
            self.set_provider_error(200, "OpenAi return an incomplete response", openai_response)

    def set_duration_ms(self, duration_ms: float):
        self.duration_ms = duration_ms

    def set_error(self, code: int | None, message: str, cause: str | None = None):
        logger.exception(message)
        self.error = LLMResultError(code, message, cause)
        return

    def set_transport_error(self, code: int | None, message: str, cause: str | None = None):
        self.status = "transportFailure"
        self.set_error(code, message, cause)
        return

    def set_provider_error(self, code: int, message: str, openai_response):
        self.status = "providerFailure"

        if (hasattr(openai_response, 'incomplete_details') and openai_response.incomplete_details != None):
            self.set_error(code, message, openai_response.incomplete_details.reason)
        elif (hasattr(openai_response, 'error') and openai_response.error):
            errorMessage = openai_response.error.message or openai_response.error.code
            self.set_error(code, message, errorMessage)
        elif (hasattr(openai_response, 'output_text')):
            self.set_error(code, message, openai_response.output_text)
        else:
            self.set_error(code, message, "Unknown")
            

        return

    def print_response(self):
        if (self.status == "transportFailure"):
            print(json.dumps(dataclasses.asdict(self.error), indent=4, default=_json_default))
            pass

        print(json.dumps(dataclasses.asdict(self), indent=4, default=_json_default))

    def to_json(self):
        return json.dumps(dataclasses.asdict(self), ensure_ascii=False, default=_json_default)

def default_execution_metrics():
    return {
            "llm_calls": 0,
            "tool_calls": 0,
            "llm_duration_ms": 0,
            "tool_duration_ms": 0
        }

@dataclass
class ExecutionMetrics:
    llm_calls: int = 0
    tool_calls: int = 0
    llm_duration_ms: int = 0
    tool_duration_ms: int = 0

    def append_metrics(self, llm_calls, tool_calls, llm_duration_ms, tool_duration_ms):
        self.llm_calls += llm_calls
        self.tool_calls += tool_calls
        self.llm_duration_ms += llm_duration_ms
        self.tool_duration_ms += tool_duration_ms
        pass

@dataclass
class AppRunnerResult:
    usage: LLMResultUsage
    execution_metrics: ExecutionMetrics
    model: str = ""
    response: str | None = None
    structured_object: Any = None
    tools_call: list[ToolFunction] | None = None
    duration_ms: int = 0
    status: str | None = None
    error: LLMResultError | None = None
    metrics: ContextBuildMetrics | None = None

    def __init__(self):
        self.usage = LLMResultUsage()
        self.execution_metrics = ExecutionMetrics()
        self.metrics = ContextBuildMetrics(0, 0, 0)

    def add_llm_result(self, llm_result: LLMResult):
        self.model = llm_result.model
        self.response = llm_result.response
        self.structured_object = llm_result.structured_object
        self.tools_call = llm_result.tools_call
        self.status = llm_result.status
        self.error = llm_result.error

        self.metrics = ContextBuildMetrics(
            self.metrics.original_input_tokens + llm_result.metrics.original_input_tokens,
            self.metrics.selected_input_tokens + llm_result.metrics.selected_input_tokens,
            self.metrics.excluded_items_count + llm_result.metrics.excluded_items_count,
        )

        if llm_result.usage != None:
            self.usage.output_token += llm_result.usage.output_token
            self.usage.input_token += llm_result.usage.input_token
            self.usage.total_token = self.usage.output_token + self.usage.input_token

        self.execution_metrics.append_metrics(1 if llm_result.llm_api_called else 0, 0, llm_result.duration_ms, 0)

    def mark_error(self, message, cause):
        self.status = "error"
        self.error = LLMResultError(200, message, cause)

    def set_duration_ms(self, duration_ms):
        self.duration_ms = duration_ms

    def add_tool_call(self, duration_ms: int):
        self.execution_metrics.append_metrics(0, 1, 0, duration_ms)

    def to_json(self, indent=False):
        return json.dumps(dataclasses.asdict(self), ensure_ascii=False, indent=4 if indent==True else None, default=_json_default)

@dataclass
class ModelConfig:
    name: str
    context_window: int
    max_output_tokens: int
    input_price_per_million: Decimal
    output_price_per_million: Decimal

    def __init__(self, name: str, context_window: int, max_output_tokens: int, input_price_per_million: Decimal, output_price_per_million: Decimal):
        self.name = name
        self.context_window = context_window
        self.max_output_tokens = max_output_tokens
        self.input_price_per_million = input_price_per_million
        self.output_price_per_million = output_price_per_million
        pass

class Category(str, Enum):
    bug = "bug"
    feature = "feature"
    maintenance = "maintenance"


class TicketClassification(BaseModel):
    ticket_id: str = Field(..., frozen=True)
    category: Category
    confidence: float = Field(ge=0, le=1)
    summary: str = Field(min_length=1)


class TicketAnalysisCategory(str, Enum):
    BUG = "bug"
    FEATURE = "feature"
    MAINTENANCE = "maintenance"

class TicketAnalysisComplexity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

class TicketAnalysis(BaseModel):
    category: TicketAnalysisCategory
    complexity: TicketAnalysisComplexity
    summary: str = Field(min_length=1)
    affected_files: list[Annotated[str, Field(min_length=1)]]
    requires_human: bool
    reason: str = Field(min_length=1)

class CodeReviewResult(BaseModel):
    approved: bool = Field(default=False)
    issues: list[Annotated[str, Field(min_length=1)]]
    summary: str = Field(min_length=1)

class TicketPriority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

class TicketStatus(str, Enum):
    OPEN = "open"
    CLOSE = "close"

class ToolEntity:
    def to_json(self):
        return json.dumps(dataclasses.asdict(self), ensure_ascii=False, default=_json_default)

@dataclass
class Ticket(ToolEntity):
    id: str
    title: str
    description: str | list
    priority: TicketPriority
    status: TicketStatus
    component: str

class BuildStatus(str, Enum):
    SUCCESS = "success"
    FAILED = "failed"

@dataclass
class Build(ToolEntity):
    id: str
    status: BuildStatus
    branch: str
    failed_tests: int

@dataclass(frozen=True)
class ToolDefinition:
    name: str
    definition: dict[str, Any]
    function: Callable[..., Any]