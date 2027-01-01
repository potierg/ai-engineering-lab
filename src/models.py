from dataclasses import dataclass, field
import dataclasses
from decimal import Decimal
from enum import Enum
import json
import logging
from typing import Annotated, Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

def _json_default(value):
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Decimal):
        return float(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")

@dataclass
class ToolFunction:
    name: str
    call_id: str
    parameters: object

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

class ContextRole(Enum):
    SYSTEM = "system"
    USER = "user"
    TICKET = "ticket"
    HISTORY = "history"
    TOOL_RESULT = "tool_result"
    SOURCE_CODE = "source_code"
    INPUT = "input"
    TO_JUDGE = "to_judge"

class StopReason(str, Enum):
    SUCCESS = "success"
    MAX_LLM_CALLS = "max_llm_calls"
    MAX_TOOL_EXECUTIONS = "max_tool_execution"
    TOO_MANY_TOOLS_REQUESTED = "too_many_tools_requested"
    BUDGET_EXCEEDED = "budget_exceeded"
    UNAUTHORIZED_TOOL = "unauthorized_tool"
    INVALID_TOOL_ARGUMENTS = "invalid_tool_arguments"
    TOOL_EXECUTION_ERROR = "tool_execution_error"
    INCOMPLETE_RESPONSE = "incomplete_response"
    DUPLICATE_TOOL_CALL = "duplicate_tool_call"
    DEADLINE_EXCEEDED = "deadline_exceeded"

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

    usd_input_cost: Decimal = Decimal("0")
    usd_output_cost: Decimal = Decimal("0")
    usd_cost: Decimal = Decimal("0")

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

    def calculate_cost(self, model_config: ModelConfig):
        self.usd_input_cost = Decimal(model_config.input_price_per_million * Decimal(self.input_token / 1000000))
        self.usd_output_cost = Decimal(model_config.output_price_per_million * Decimal(self.output_token / 1000000))
        self.usd_cost = self.usd_input_cost + self.usd_output_cost

@dataclass
class LLMResultCostUsage:
    input_token_cost: Decimal = Decimal("0")
    output_token_cost: Decimal = Decimal("0")
    total_token_cost: Decimal = Decimal("0")

    def __init__(self, input_cost: Decimal, output_cost: Decimal):
        self.input_token_cost = input_cost
        self.output_token_cost = output_cost
        self.total_token_cost = self.input_token_cost + self.output_token_cost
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
    tools_call: list[ToolFunction] = field(default_factory=list)

    usage: LLMResultUsage | None = None
    cost_usage: LLMResultCostUsage | None = None
    duration_ms: float = 0

    status: str | None = None
    error: LLMResultError | None = None

    metrics: ContextBuildMetrics | None = None
    llm_api_called: bool = False

    def set_metrics(self, metrics: ContextBuildMetrics):
        self.metrics = metrics

    def set_token_cost(self, model_config: ModelConfig):
        if (self.usage == None):
            self.cost_usage = LLMResultCostUsage(Decimal("0"), Decimal("0"))
            return

        cost_input_token: Decimal = (model_config.input_price_per_million / 1000000) * self.usage.input_token
        cost_output_token: Decimal = (model_config.output_price_per_million / 1000000) * self.usage.output_token

        self.cost_usage = LLMResultCostUsage(cost_input_token, cost_output_token)


    # unique for create & parse
    def set_result(self, openai_response):
        if hasattr(openai_response, 'id'):
            self.id = openai_response.id
        self.model = openai_response.model

        self.response = None
        self.structured_object = None
        self.tools_call = []

        if (openai_response.usage != None):
            self.usage = LLMResultUsage(openai_response)

        if (hasattr(openai_response, 'output_text')):
            self.response = openai_response.output_text

        if hasattr(openai_response, 'output') and openai_response.output != None:
            for output in openai_response.output:
                if output.type == "function_call":
                    self.tools_call.append(ToolFunction(output.name, output.call_id, json.loads(output.arguments)))

                if output.type == "message":
                    for output in output.content:
                        if output.type == "refusal":
                            # If the model refuses to respond, you will get a refusal message
                            self.set_provider_error(200, "OpenAi refuse to process the request (type: refusal)", openai_response)
                            self.error.cause = output.refusal
                            return

        if hasattr(openai_response, 'output_parsed') and openai_response.output_parsed != None:
            self.structured_object = openai_response.output_parsed

        if (openai_response.status == "incomplete"):
            self.set_provider_error(200, "OpenAi return an incomplete response", openai_response)

        if (openai_response.status == "failed" or openai_response.status == "cancelled"):
            self.set_provider_error(200, "OpenAi fail to process the request", openai_response)
            return

        if openai_response.status == "completed":
            self.status = "success"
            self.error = None
            return

        return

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

    # def print_response(self):
    #     if (self.status == "transportFailure"):
    #         print(json.dumps(dataclasses.asdict(self.error), indent=4, default=_json_default))
    #         pass

    #     print(json.dumps(dataclasses.asdict(self), indent=4, default=_json_default))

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
    llm_duration_ms: float = 0
    tool_duration_ms: float = 0

    def append_metrics(self, llm_calls, tool_calls, llm_duration_ms, tool_duration_ms):
        self.llm_calls += llm_calls
        self.tool_calls += tool_calls
        self.llm_duration_ms += llm_duration_ms
        self.tool_duration_ms += tool_duration_ms
        pass

@dataclass
class AgentOutput:
    llm_calls: int
    tool_executions: int
    stop_reason: StopReason

@dataclass
class OutputContract:
    agent: AgentOutput
    usage: LLMResultUsage
    execution_metrics: ExecutionMetrics
    model: str
    response: str | None
    structured_object: dict[str, Any]
    tools_call: list[Any]
    duration_ms: int
    status: str
    error: LLMResultError | None
    metrics: ContextBuildMetrics | None = None

    def to_json():
        return 

class ToolCall:
    id: str
    name: str
    parameters: Any
    result: Any
    duration_ms: float = 0.0

    def __init__(self, name, parameters, ):
        json_parameters = json.dumps(parameters, sort_keys=True)
        self.id = name + "|" + json_parameters
        self.name = name
        self.parameters = parameters

    def set_results(self, result, duration_ms):
        self.result = result
        self.duration_ms = duration_ms

@dataclass
class AppRunnerResult:
    usage: LLMResultUsage
    execution_metrics: ExecutionMetrics
    llm_results: list[LLMResult]
    tool_calls: dict[str, ToolCall]

    model: str = ""
    duration_ms: float = 0.0
    status: str | None = None
    error: LLMResultError | None = None
    metrics: ContextBuildMetrics | None = None

    stop_reason: StopReason = StopReason.SUCCESS

    def __init__(self):
        self.usage = LLMResultUsage()
        self.execution_metrics = ExecutionMetrics()
        self.metrics = ContextBuildMetrics(0, 0, 0)
        self.llm_results = []
        self.tool_calls = dict([])

    def last_llm_result(self) -> LLMResult:
        if (len(self.llm_results) <= 0):
            raise Exception("No Results")

        return self.llm_results[len(self.llm_results) - 1]

    def get_llm_result(self, id: str | None) -> LLMResult | None:
        if (id == None or len(self.llm_results) <= 0):
            return None

        for result in self.llm_results:
            if (result.id == id):
                return result

        return None        

    def push_llm_result(self, llm_result: LLMResult):
        self.model = llm_result.model
        self.llm_results.append(llm_result)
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

    def agent_stop(self, reason: StopReason):
        self.stop_reason = reason

        if (reason == StopReason.MAX_LLM_CALLS):
            self.mark_error(
                "Maximum llm calls exceeded",
                "MaxLLMCallExceeded"
            )

        if (reason == StopReason.MAX_TOOL_EXECUTIONS):
            self.mark_error(
                "Maximum tool executions exceeded",
                "MaxToolExecutionsExceeded"
            )

        if (reason == StopReason.TOO_MANY_TOOLS_REQUESTED):
            self.mark_error(
                "More than one tool be requested in one time",
                "TooManyToolsRequested"
            )

        if (reason == StopReason.DUPLICATE_TOOL_CALL):
            self.mark_error(
                "Dublicate call to one tool with same parameters",
                "DuplicateToolCall"
            )

        if (reason == StopReason.BUDGET_EXCEEDED):
            self.mark_error(
                "Maximum cost exceeded",
                "BudgetExceeded"
            )

        if (reason == StopReason.DEADLINE_EXCEEDED):
            self.mark_error(
                "Maximum time exceeded",
                "DeadlineExceeded"
            )



    def mark_error(self, message, cause):
        self.status = "error"
        self.error = LLMResultError(200, message, cause)

    def set_duration_ms(self, duration_ms):
        self.duration_ms = duration_ms

    def add_tool_call(self, tool_call: ToolCall):
        self.execution_metrics.append_metrics(0, 1, 0, tool_call.duration_ms)
        self.tool_calls[tool_call.id] = tool_call

    def get_count_tools_to_call(self) -> int:
        return len(self.get_tools_to_call())

    def get_tools_to_call(self) -> int:
        return self.last_llm_result().tools_call

    def get_structured_object(self) -> Any:
        return self.last_llm_result().structured_object

    def get_text_response(self) -> str:
        return self.last_llm_result().response

    def get_tool_call_by_id(self, tool_call_id) -> ToolCall | None:
        return self.tool_calls.get(tool_call_id)

    def get_running_time_sec(self) -> float:
        return (self.execution_metrics.llm_duration_ms + self.execution_metrics.tool_duration_ms) / 1000

    def to_output_format(self) -> OutputContract:
        output_contract: OutputContract = OutputContract(
            AgentOutput(self.execution_metrics.llm_calls, self.execution_metrics.tool_calls, self.stop_reason),
            self.usage,
            self.execution_metrics,
            self.last_llm_result().model,
            self.last_llm_result().response,
            self.last_llm_result().structured_object,
            self.last_llm_result().tools_call,
            self.duration_ms,
            self.status,
            self.error,
            self.metrics
        )
        return output_contract

    # Recreate output Contract
    def to_json(self, indent=False):
        output_contract = self.to_output_format()
        return json.dumps(dataclasses.asdict(output_contract), ensure_ascii=False, indent=4 if indent==True else None, default=_json_default)

    def to_final_log(self) -> dict[str, Any]:
        return {
            "llm_calls": self.execution_metrics.llm_calls,
            "tool_executions": self.execution_metrics.tool_calls,
            "input_tokens": self.usage.input_token,
            "output_tokens": self.usage.output_token,
            "total_tokens": self.usage.total_token,
            "llm_duration_ms": self.execution_metrics.llm_duration_ms,
            "tool_duration_ms": self.execution_metrics.tool_duration_ms
        }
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

