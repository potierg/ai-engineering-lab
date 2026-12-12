# AI Engineering Lab

A small command-line client that sends text prompts or requests validated structured output from the OpenAI Responses API, then prints the result as JSON.

## Requirements

- Python 3.10 or later
- An OpenAI API key with access to the selected model

## Installation

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

## Configuration

Create a `.env` file in the repository root:

```dotenv
OPENAI_API_KEY=sk-your-api-key
MODEL=gpt-5.2
OUTPUT_TOKEN_LIMIT=1000
```

- `OPENAI_API_KEY`: your OpenAI API key. Required.
- `MODEL`: the model identifier available to your account. Required, and it must be recognized by `tiktoken` for CLI token counting.
- `OUTPUT_TOKEN_LIMIT`: fallback output-token limit used by `LLMClient.generate()` when no limit is passed to it. Defaults to `5000` if omitted. The command-line application passes its own output limit, so this setting does not change the CLI limit.

The command-line application's current model and budget settings are defined in `src/main.py`:

| Setting | Current value | Purpose |
| --- | ---: | --- |
| Model context window | `32000` tokens | Maximum combined estimated input and requested output tokens. |
| Input context budget | `24000` tokens | Maximum assembled input context considered by `ContextManager`. |
| Model maximum output | `8000` tokens | Highest output-token limit allowed for the configured model. |
| Input price | `$2` per million tokens | Used to estimate prompt cost. |
| Output price | `$10` per million tokens | Used to estimate output cost. |
| Requested output limit | `2000` tokens | Output limit passed to the Responses API by the CLI. |
| Per-request budget | `$0.10` | Maximum estimated cost allowed before sending a request. |

These values are currently set in code, not read from `.env`. Update the model configuration, input budget, requested output limit, and per-request budget in `src/main.py` to change them. The client uses a 20-second network timeout and retries API requests up to two times. Do not publish `.env` or include your API key in a prompt.

## Command-line usage

Run the module from the repository root with the virtual environment activated and provide a prompt for a text response:

```bash
python -m src.main "Explain what an API is in two sentences."
```

With `-m`, use the module name (`src.main`) without the `.py` extension. The prompt is passed as a single string. Quote it when it contains spaces or characters interpreted by the shell.

To read a prompt from a file:

```bash
python -m src.main "$(cat prompt.txt)"
```

The supplied string becomes the user item in the assembled context sent as the `input` field to `client.responses.create`. The request uses the model from `MODEL` and the CLI output limit (`2000` tokens by default, configured in `src/main.py`).

When run without a prompt, the CLI runs the built-in structured-output example in `src/main.py`. It sends a sample ticket and asks the API to parse the result as a `CodeReviewResult`. This is a fixed example; edit the ticket and schema argument in `src/main.py` to change it.

Before sending a CLI request, `App` builds a context from required items. `ContextManager` selects and assembles the input within the configured input budget, then `TokenCounter` estimates its tokens. `BudgetManager` checks that the assembled input plus requested output fit the model's context window, that the output limit does not exceed the model maximum, and that the estimated request cost stays within the per-request budget. Requests that fail these checks are not sent to the API. `ContextBuildResult` exposes context-selection metrics; the response JSON fields are described below.

## Context management

`ContextManager` selects and assembles text items before a request. Each `ContextItem` in `src.models` contains:

- `identifier`: a unique ID within the input list.
- `role`: a `ContextRole` such as `SYSTEM`, `USER`, `TICKET`, `HISTORY`, `TOOL_RESULT`, or `SOURCE_CODE`.
- `content`: the text to include.
- `priority`: the item's selection priority.
- `required`: whether the item must fit for the context to be allowed.

Call `ContextManager.build(items, max_input_tokens)` with a `TokenCounter` for the chosen model. The manager sorts a copy of the input list by required status and priority, assembles the selected content as role-tagged text, and continues considering later items when an optional item does not fit. An optional item with the same role and content as an earlier item is reported as a duplicate and not selected; required items are retained even when their content repeats. A negative token budget or duplicate identifier raises `ValueError`; if required content does not fit, the result has `allowed=False` and a reason.

The returned `ContextBuildResult` provides the exact assembled `content`, its `input_tokens`, `budget_left`, selected items, duplicate items, excluded items, the `allowed` decision, and an optional `reason`. Duplicate optional items are listed separately from items excluded because they did not fit. Its `metrics` include original and selected token counts, excluded item count, token savings, and the savings ratio (`token_savings_percent`, from `0` to `1`). Text mode creates two required items: a system instruction and the supplied prompt. The built-in structured example creates required system, ticket, and user instruction items. See [the context manager design notes](docs/day-04-design.md) for its invariants.

Example:

```python
from src.context_manager import ContextManager
from src.models import ContextItem, ContextRole
from src.token_counter import TokenCounter

items = [
    ContextItem("instruction", ContextRole.SYSTEM, "Answer clearly.", 100, True),
    ContextItem("question", ContextRole.USER, "What is an API?", 100, True),
    ContextItem("history", ContextRole.HISTORY, "Earlier conversation...", 20, False),
]
result = ContextManager(TokenCounter("gpt-5.2")).build(items, max_input_tokens=32000)

if result.allowed:
    print(result.content)
    print(result.metrics)
```

## Prompt format

In text mode, the prompt is free-form text. `ContextManager` wraps the CLI prompt in role-tagged text such as `[system]` and `[user]`; the API receives this assembled text in its `input` field, rather than a structured list of role messages. The client does not require JSON output. Include your instructions, context, and desired response format directly in the prompt.

Example:

```bash
python -m src.main "Summarize this text in three bullet points: Bees pollinate many plants..."
```

## JSON response

Standard output contains a JSON object. In text mode, a completed response has this shape:

```json
{
  "model": "gpt-5.2",
  "response": "An API lets two software applications communicate.",
  "structured_object": null,
  "usage": {
    "input_token": 18,
    "output_token": 12,
    "total_token": 30
  },
  "duration_ms": 842.6,
  "status": "success",
  "error": null,
  "metrics": {
    "original_input_tokens": 18,
    "selected_input_tokens": 18,
    "excluded_items_count": 0,
    "token_savings": 0,
    "token_savings_percent": 0.0
  }
}
```

Returned fields:

- `model`: the model that handled the request.
- `response`: the text returned by the model in text mode; `null` in structured mode.
- `structured_object`: the validated structured result in structured mode; `null` in text mode.
- `usage.input_token`, `usage.output_token`, `usage.total_token`: token counts. `total_token` is calculated by adding the input and output counts.
- `duration_ms`: request duration in milliseconds, including when a caught exception occurs.
- `status`: `success`, `providerFailure`, or `transportFailure`.
- `error`: `null` on success; otherwise an object with `code`, `message`, and `cause`.
- `metrics`: context-selection statistics when the request is sent through `App`; it is `null` when using `LLMClient` directly unless set by the caller.

A structured response puts the parsed model in `structured_object` and sets `response` to `null`:

```json
{
  "model": "gpt-5.2",
  "response": null,
  "structured_object": {
    "approved": false,
    "issues": ["The change has no test coverage."],
    "summary": "Add tests before merging."
  },
  "usage": {
    "input_token": 400,
    "output_token": 182,
    "total_token": 582
  },
  "duration_ms": 842.6,
  "status": "success",
  "error": null,
  "metrics": null
}
```

## Structured outputs

Pass a Pydantic `BaseModel` subclass as `structured_type` to use the Responses API `parse()` method. The SDK parses and validates the model output against that schema. Without `structured_type`, `LLMClient.generate()` uses `create()` and returns a text response.

The repository defines two schemas in `src.models`:

| Schema | Fields |
| --- | --- |
| `TicketAnalysis` | `category` (`bug`, `feature`, or `maintenance`), `complexity` (`low`, `medium`, or `high`), non-empty `summary`, `affected_files` (list of non-empty strings, defaults to an empty list), `requires_human` (defaults to `false`), and non-empty `reason`. |
| `CodeReviewResult` | `approved` (defaults to `false`), `issues` (list of non-empty strings, defaults to an empty list), and non-empty `summary`. |

Example using the client directly:

```python
from openai import OpenAI
from src.llm_client import LLMClient
from src.models import CodeReviewResult

client = OpenAI()
result = LLMClient(client, "gpt-5.2").generate(
    "Review this change and return its approval, issues, and a summary.",
    structured_type=CodeReviewResult,
)

if result.status == "success":
    print(result.structured_object.summary)
print(result.to_json())
```

`LLMResult.to_json()` serializes the validated Pydantic object under `structured_object`, including enum values as JSON strings. `App.execute_context(context_items, structured_type)` offers the same structured mode while applying the context and cost checks first. A refusal or incomplete response is returned with `status: "providerFailure"` and details in `error`.

### Budget estimate limitation for schemas

The pre-request budget check counts the assembled context text and uses the requested maximum output-token limit. It does not count the Pydantic schema passed as `text_format` to `responses.parse()`. For structured requests, the local input-token and cost estimate can therefore omit schema-related usage; it is not a guaranteed upper bound on the final cost. Larger schemas can increase this gap. After the request, use the API's returned `usage` values to inspect the actual input and output token counts.

## Incomplete responses and provider failures

If the API returns `incomplete`, `failed`, or `cancelled`, the client returns a result with `status: "providerFailure"`. `error.code` is set to `200`, `error.message` describes the state, and `error.cause` contains the reason provided by the API when available. In text mode, `response` retains the output text when available; structured mode may have no text response. A refusal in structured mode is also returned as a provider failure, with the refusal text in `error.cause`.

Example of an incomplete response:

```json
{
  "model": "gpt-5.2",
  "response": "The partial response...",
  "structured_object": null,
  "usage": {
    "input_token": 18,
    "output_token": 1000,
    "total_token": 1018
  },
  "duration_ms": 842.6,
  "status": "providerFailure",
  "error": {
    "code": 200,
    "message": "OpenAi return an incomplete response",
    "cause": "max_output_tokens"
  },
  "metrics": {
    "original_input_tokens": 18,
    "selected_input_tokens": 18,
    "excluded_items_count": 0,
    "token_savings": 0,
    "token_savings_percent": 0.0
  }
}
```

## API exceptions

Caught OpenAI exceptions are returned as JSON with `status: "transportFailure"` and an error object containing `code`, `message`, and `cause`:

| Exception | Code used | Returned message |
| --- | ---: | --- |
| `APITimeoutError` | `null` | `Timeout, the response take to many time.` |
| `APIConnectionError` | `null` | `The server could not be reached.` |
| `AuthenticationError` | HTTP status from the exception | `OpenAI authentification failed, check your API key in OPENAI_API_KEY and retry.` |
| `PermissionDeniedError` | HTTP status from the exception | `Permission Denied, make sure you have the right to execute this request` |
| `NotFoundError` | HTTP status from the exception | `Request Not Found.` |
| `ConflictError` | HTTP status from the exception | `Conflict detected.` |
| `UnprocessableEntityError` | HTTP status from the exception | `UnprocessableEntityError.` |
| `RateLimitError` | HTTP status from the exception | `A 429 status code was received; we should back off a bit.` |
| Other `APIStatusError` | HTTP status from the exception | `Another non-200-range status code was received.` |

`cause` is populated for conflict, unprocessable-entity, and other status errors when the client provides one; otherwise it is `null`. Unexpected exceptions are also caught and returned as a `transportFailure` with a generic message. Missing `MODEL` or `OPENAI_API_KEY` configuration is reported by the CLI, which exits with code `1`. A caught API error is printed as JSON and exits with code `1`.

## Using the client from Python

`LLMClient` accepts an OpenAI client and an explicit model name. Its `generate()` method takes the assembled prompt, an optional output-token limit, and an optional Pydantic model class for structured output. If the token limit is omitted, it uses `OUTPUT_TOKEN_LIMIT` (default `5000`):

```python
from openai import OpenAI
from src.llm_client import LLMClient

client = OpenAI()  # reads OPENAI_API_KEY from the environment
result = LLMClient(client, "gpt-4").generate("Hello!")
print(result.to_json())
```

To request parsed output, pass a schema with `structured_type`, as shown in [Structured outputs](#structured-outputs).

`TokenCounter` and `BudgetManager` can also be used directly:

```python
from decimal import Decimal

from src.budget_manager import BudgetManager
from src.models import ModelConfig
from src.token_counter import TokenCounter

config = ModelConfig(
    name="gpt-5.2",
    context_window=32000,
    max_output_tokens=8000,
    input_price_per_million=Decimal("2"),
    output_price_per_million=Decimal("10"),
)

input_tokens = TokenCounter(config.name).count("Hello!")
budget = BudgetManager().check(
    input_tokens=input_tokens,
    max_output_token=2000,
    config=config,
    remaining_budget=Decimal("0.10"),
)

if budget.allowed:
    print(f"Estimated maximum cost: ${budget.estimated_max_cost_usd}")
else:
    print(budget.reason)
```

`BudgetManager.calculate_max_output_tokens()` can calculate an output limit bounded by the requested limit, the model's output and context limits, and the remaining budget.

## Tests

Run the tests with:

```bash
python -m pytest -q
```

Run only the context manager tests, or a single scenario, with:

```bash
python -m pytest -s tests/test_context_manager.py
python -m pytest -s tests/test_context_manager.py::TestContextManager::test_scenario_A
```
